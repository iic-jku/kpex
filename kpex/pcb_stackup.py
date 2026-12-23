#
# --------------------------------------------------------------------------------
# SPDX-FileCopyrightText: 2024-2026 Martin Jan Köhler and Harald Pretl
# Johannes Kepler University, Institute for Integrated Circuits.
#
# This file is part of KPEX
# (see https://github.com/iic-jku/kpex).
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program. If not, see <http://www.gnu.org/licenses/>.
# SPDX-License-Identifier: GPL-3.0-or-later
# --------------------------------------------------------------------------------
#

"""Select a physical PCB technology dataset and place its plies on the PEX25D grid."""

from __future__ import annotations

from enum import Enum
from fractions import Fraction
from importlib.resources import files
import math
from pathlib import Path
import re
from typing import Final, Iterable, Optional, Set, Tuple, Union

from google.protobuf.json_format import ParseError

from kpex.gerber_job_stackup import gerber_job_stackup
from kpex.pex25d.format_version import FORMAT_VERSION_MAJOR, FORMAT_VERSION_MINOR
from kpex.plugin_api.v1.electrostatic_domain import grid_um
from kpex.plugin_api.v1.pex25d_scene_exporter import ExportError
from kpex.tech_catalog import _provenance
from kpex.tech_identity import message_sha256
from kpex.tech_info import TechDefError
from kpex.util.protobuf_json import parse_protobuf_json
from kpex_protobuf.kpex.pex25d import pex25d_capabilities_pb2 as capabilities
from kpex_protobuf.kpex.pex25d.pex25d_dielectric_pb2 import DIELECTRIC_KIND_SLAB
from kpex_protobuf.kpex.pex25d.pex25d_domain_pb2 import DomainBox
from kpex_protobuf.kpex.pex25d.pex25d_file_pb2 import PEX25DFile
from kpex_protobuf.kpex.pex25d.pex25d_ground_pb2 import ElectricalReference
from kpex_protobuf.kpex.pex25d.pex25d_units_pb2 import Units
from kpex_protobuf.kpex.tech.process_stack_pb2 import BoardStackValue
from kpex_protobuf.kpex.tech.tech_catalog_pb2 import BoardJobStackup, TechnologyDataset


class StackConflictPolicy(Enum):
    REJECT = 'reject'
    PREFER_JOB = 'prefer-job'
    PREFER_PRESET = 'prefer-preset'


# NOTE: by the names of the policies, which the settings of 'pex25d import' take, as their protobuf enum
_SELECT_POLICY: Final[str] = (f'select the stack conflict policy {StackConflictPolicy.PREFER_JOB.name} or '
                              f'{StackConflictPolicy.PREFER_PRESET.name} explicitly')


def available_board_stackups() -> Tuple[str, ...]:
    """Identifiers of standalone datasets shipped in the installed package."""
    return tuple(sorted(p.name.removesuffix('.pb.json') for p in files('kpex').joinpath('board_stacks').iterdir()
                        if p.is_file() and p.name.endswith('.pb.json')))


def _identifiers(values: Iterable[str], what: str) -> Set[str]:
    seen: Set[str] = set()
    for name in values:
        if not re.fullmatch(r'[A-Za-z0-9_.-]+', name) or name in seen:
            raise TechDefError(f'Invalid or duplicate {what} {name!r}')
        seen.add(name)
    return seen


def _check_value(item: BoardStackValue, sources: Set[str], what: str, *, minimum: Optional[float] = None):
    if not item.HasField('value') or not math.isfinite(item.value):
        raise TechDefError(f'{what} needs a finite value')
    if minimum is not None and (item.value < minimum or item.value == 0):
        raise TechDefError(f'Invalid {what}: {item.value:g}')
    if not item.source_ids or set(item.source_ids) - sources or len(set(item.source_ids)) != len(item.source_ids):
        raise TechDefError(f'{what} needs distinct known provenance source IDs')


def _validate(dataset: TechnologyDataset):
    if not dataset.HasField('process_stack') or dataset.process_stack.layers:
        raise TechDefError('Expected a standalone board process-stack dataset')
    _identifiers([dataset.id], 'board stack identifier')
    if not dataset.description.strip():
        raise TechDefError('Board stack needs a description')
    _provenance(dataset.provenance, dataset.id)
    sources = {source.id for source in dataset.provenance.sources}
    stack = dataset.process_stack.board_stackup
    if not stack.layers or not stack.material_scenarios:
        raise TechDefError('A board stack needs physical layers and material scenarios')
    for field in ('nominal_finished_thickness_um', 'job_finished_thickness_um'):
        if stack.HasField(field):
            _check_value(getattr(stack, field), sources, field, minimum=0)
    names = _identifiers((layer.name for layer in stack.layers), 'layer name')
    dielectric_names = {layer.name for layer in stack.layers if layer.HasField('dielectric_material')}
    preceding_top = None
    for index, layer in enumerate(stack.layers):
        refs = set(layer.material_source_ids)
        if not refs or refs - sources or len(refs) != len(layer.material_source_ids):
            raise TechDefError(f'{layer.name} material needs distinct known source IDs')
        _check_value(layer.z_um, sources, f'{layer.name} z_um')
        _check_value(layer.thickness_um, sources, f'{layer.name} thickness_um', minimum=0)
        bottom = Fraction(str(layer.z_um.value))
        if preceding_top is not None and preceding_top != bottom:
            raise TechDefError(f'{layer.name} does not meet the preceding layer at its declared z')
        preceding_top = bottom + Fraction(str(layer.thickness_um.value))
        if layer.HasField('copper'):
            if index and stack.layers[index - 1].HasField('copper'):
                raise TechDefError(f'Copper foils {stack.layers[index - 1].name} and {layer.name} '
                                   'need a dielectric between them')
            fill = layer.copper.clearance_dielectric_layer
            outside = index in (0, len(stack.layers) - 1)
            if (outside and fill) or (not outside and fill not in dielectric_names):
                raise TechDefError(f'{layer.name} needs air outside or a named inner clearance dielectric')
            if fill and f'{layer.name}.clearance' in names:
                raise TechDefError(f'{layer.name}.clearance is already a layer name')
        elif not layer.dielectric_material.strip():
            raise TechDefError(f'{layer.name} needs a copper or dielectric material')
    if not dielectric_names or not all(layer.HasField('copper') for layer in (stack.layers[0], stack.layers[-1])):
        raise TechDefError('A board stack needs laminate and outer copper on both faces')
    _identifiers((scenario.id for scenario in stack.material_scenarios), 'material scenario')
    for scenario in stack.material_scenarios:
        if set(scenario.relative_permittivity) != dielectric_names:
            raise TechDefError(f'{scenario.id} must give a permittivity for each dielectric layer')
        for layer_name, value in scenario.relative_permittivity.items():
            _check_value(value, sources, f'{layer_name} relative_permittivity', minimum=1)
        for side in ('top_mask', 'bottom_mask'):
            # A dataset may describe a bare laminate without coating parameters.
            if scenario.HasField(side):
                mask = getattr(scenario, side)
                if mask.HasField('base_thickness_um'):
                    _check_value(mask.base_thickness_um, sources, f'{side} base_thickness_um', minimum=0)
                _check_value(mask.relative_permittivity, sources, f'{side} relative_permittivity', minimum=1)
                _check_value(mask.over_copper_um, sources, f'{side} over_copper_um', minimum=0)
                _check_value(mask.over_laminate_um, sources, f'{side} over_laminate_um', minimum=0)


def load_board_stackup(preset: Union[str, Path], material_scenario: Optional[str], *,
                       job: Optional[Union[Path, bytes, BoardJobStackup]] = None, job_uri: Optional[str] = None,
                       conflicts: StackConflictPolicy = StackConflictPolicy.REJECT) -> TechnologyDataset:
    """Resolve a packaged identifier or external dataset path and one material scenario.

    Without a material scenario (None or empty), the stack's only one is selected.
    Optional job input contains layer measurements already registered to this stack.
    The returned dataset retains the evidence for the selected values and each conflict.
    """
    if not isinstance(conflicts, StackConflictPolicy):
        raise TechDefError(f'Unknown conflict policy {conflicts!r}')
    if isinstance(preset, Path):
        source = preset
    else:
        identifiers = available_board_stackups()
        if preset not in identifiers:
            raise TechDefError(f'Unknown board stack {preset!r}; available: {", ".join(identifiers)}')
        source = files('kpex').joinpath('board_stacks', f'{preset}.pb.json')
    try:
        dataset = parse_protobuf_json(source.read_text(encoding='utf-8'), TechnologyDataset())
    except (OSError, ParseError, ValueError, RecursionError) as exc:
        raise TechDefError(f'Cannot read board stack {source}: {exc}') from exc
    if isinstance(preset, str) and preset != dataset.id:
        raise TechDefError(f'Packaged stack {preset!r} contains dataset {dataset.id!r}')
    _validate(dataset)
    stack = dataset.process_stack.board_stackup
    scenarios = {s.id: s for s in stack.material_scenarios}
    if not material_scenario:
        if len(scenarios) > 1:
            raise TechDefError(f'Board stack {dataset.id} has several material scenarios, select one: '
                               f'{", ".join(scenarios)}')
        material_scenario, = scenarios
    if material_scenario not in scenarios:
        raise TechDefError(f'Unknown material scenario {material_scenario!r}; available: {", ".join(scenarios)}')
    selected = scenarios[material_scenario]
    del stack.material_scenarios[:]
    stack.material_scenarios.add().CopyFrom(selected)
    if job is not None:
        return with_board_job(dataset, job, job_uri=job_uri, conflicts=conflicts)
    if job_uri is not None:
        raise TechDefError('A separate job URI applies only to Gerber job bytes')
    return dataset


def with_board_job(selection: TechnologyDataset, job: Union[Path, bytes, BoardJobStackup], *,
                   job_uri: Optional[str] = None,
                   conflicts: StackConflictPolicy = StackConflictPolicy.REJECT) -> TechnologyDataset:
    """Reconcile a job against one selected scenario without changing the preset."""
    if not isinstance(conflicts, StackConflictPolicy):
        raise TechDefError(f'Unknown conflict policy {conflicts!r}')
    _validate(selection)
    dataset = TechnologyDataset()
    dataset.CopyFrom(selection)
    stack = dataset.process_stack.board_stackup
    if len(stack.material_scenarios) != 1:
        raise TechDefError('Choose one material scenario before applying a board job')
    if isinstance(job, bytes):
        if not job_uri:
            raise TechDefError('Gerber job bytes need a source URI')
        job = gerber_job_stackup(job, job_uri, stack)
    elif job_uri is not None:
        raise TechDefError('A separate job URI applies only to Gerber job bytes')
    if isinstance(job, Path):
        try:
            job = gerber_job_stackup(job.read_bytes(), job.resolve().as_uri(), stack)
        except OSError as exc:
            raise TechDefError(f'Cannot read Gerber job {job}: {exc}') from exc
    if not isinstance(job, BoardJobStackup):
        raise TechDefError('Expected a Gerber Job path, bytes or a registered BoardJobStackup')
    _apply_job(dataset, job, conflicts)
    _validate(dataset)
    return dataset


def _apply_job(dataset: TechnologyDataset, job: BoardJobStackup, policy: StackConflictPolicy):
    stack = dataset.process_stack.board_stackup
    scenario = stack.material_scenarios[0]
    source_id = job.source.id
    if source_id in {s.id for s in dataset.provenance.sources}:
        raise TechDefError(f'Job source ID {source_id!r} collides with preset provenance')
    dataset.provenance.sources.add().CopyFrom(job.source)
    _identifiers((entry.name for entry in job.layers), 'job layer')
    layers = {layer.name: layer for layer in stack.layers}

    def record(label: str, difference: str, reason: str, preset_sources: Iterable[str]):
        dataset.provenance.assumptions.add(id=f'job-{label}', description=difference, reason=reason,
            source_ids=list(dict.fromkeys([*preset_sources, source_id])))

    def measurement(value: float) -> str:
        # Keep distinct doubles distinguishable in diagnostics and in the
        # retained decision. Integral readings need no decimal suffix.
        return repr(value).removesuffix('.0')

    def choose(key: str, field: str, value: float, item: BoardStackValue):
        if not math.isfinite(value) or value <= 0 or (field == 'relative_permittivity' and value < 1):
            raise TechDefError(f'Invalid job value {key} {field} {value:g}')
        if value == item.value:
            item.source_ids.append(source_id)
            return
        difference = f'{key} {field}: job {measurement(value)}, preset {measurement(item.value)}'
        if policy == StackConflictPolicy.REJECT:
            raise TechDefError(f'{difference}; {_SELECT_POLICY}')
        record(f'{key}-{field}', difference, f'Explicit {policy.value} conflict policy', item.source_ids)
        if policy == StackConflictPolicy.PREFER_JOB:
            item.value = value
            item.source_ids[:] = [source_id]

    if job.HasField('finished_thickness_um'):
        requested = job.finished_thickness_um
        if not math.isfinite(requested) or requested <= 0:
            raise TechDefError(f'Invalid job finished board thickness {requested:g} µm')
        stack.job_finished_thickness_um.value = requested
        stack.job_finished_thickness_um.source_ids[:] = [source_id]
        nominal = stack.nominal_finished_thickness_um
        if nominal.HasField('value') and nominal.value != requested:
            difference = (f'Finished thickness: job {measurement(requested)} µm, '
                          f'nominal preset {measurement(nominal.value)} µm')
            if policy == StackConflictPolicy.REJECT:
                raise TechDefError(f'{difference}; {_SELECT_POLICY}')
            if policy == StackConflictPolicy.PREFER_JOB:
                measured = {l.name for l in job.layers if l.HasField('thickness_um')
                            or l.HasField('base_foil_thickness_um')}
                if measured != set(layers):
                    raise TechDefError(f'{difference}; {StackConflictPolicy.PREFER_JOB.name} requires a matching '
                                       f'stack with every ply thickness')
            record('finished-thickness', difference, f'Explicit {policy.value} selection; no rescaling of plies',
                   nominal.source_ids)

    for entry in job.layers:
        if entry.name not in layers:
            raise TechDefError(f'Job layer {entry.name!r} is absent from {dataset.id}')
        layer = layers[entry.name]
        if entry.HasField('dielectric_material'):
            material = entry.dielectric_material
            if layer.HasField('copper') or not material.strip():
                raise TechDefError(f'Invalid job dielectric material for {layer.name}')
            if layer.dielectric_material.casefold() != material.casefold():
                difference = f'{layer.name} material: job {material}, preset {layer.dielectric_material}'
                if policy == StackConflictPolicy.REJECT:
                    raise TechDefError(f'{difference}; choose a conflict policy')
                if policy == StackConflictPolicy.PREFER_JOB and not entry.HasField('relative_permittivity'):
                    raise TechDefError(f'{difference}; supply the permittivity for the changed material')
                record(f'{layer.name}-material', difference, f'Explicit {policy.value} conflict policy',
                       layer.material_source_ids)
                if policy == StackConflictPolicy.PREFER_JOB:
                    layer.dielectric_material = material
                    layer.material_source_ids[:] = [source_id]
            else:
                layer.material_source_ids.append(source_id)
        if entry.HasField('relative_permittivity'):
            if layer.HasField('copper'):
                raise TechDefError(f'Job gives a dielectric constant for copper {entry.name}')
            choose(entry.name, 'relative_permittivity', entry.relative_permittivity,
                   scenario.relative_permittivity[entry.name])
        if entry.HasField('base_foil_thickness_um'):
            base = entry.base_foil_thickness_um
            if not layer.HasField('copper') or entry.HasField('thickness_um') or not math.isfinite(base) or base <= 0:
                raise TechDefError(f'Invalid or ambiguous base foil thickness for {layer.name}')
            # A matching base-foil number does not verify the finished thickness.
            different = base != layer.thickness_um.value
            if different:
                choose(entry.name, 'thickness_um', base, layer.thickness_um)
            reason = ('Using base foil as effective thickness, excluding any added plating'
                      if different and policy == StackConflictPolicy.PREFER_JOB else 'Retaining effective preset thickness')
            record(f'{layer.name}-base-foil', f'Gerber Job specifies base foil of {measurement(base)} µm', reason,
                   layer.thickness_um.source_ids)
        if entry.HasField('thickness_um'):
            choose(entry.name, 'thickness_um', entry.thickness_um, layer.thickness_um)

    for side in ('top_mask', 'bottom_mask'):
        if not job.HasField(side):
            continue
        supplied = getattr(job, side)
        if not supplied.ListFields():
            continue
        if not scenario.HasField(side):
            raise TechDefError(f'Supply coating data for {side} before reconciling its job values')
        mask = getattr(scenario, side)
        if supplied.HasField('thickness_um'):
            # No universal conversion from unqualified coating thickness to the
            # independent over-copper and over-laminate values.
            if mask.HasField('base_thickness_um'):
                choose(side, 'base_thickness_um', supplied.thickness_um, mask.base_thickness_um)
            else:
                mask.base_thickness_um.value = supplied.thickness_um
                mask.base_thickness_um.source_ids.append(source_id)
        if supplied.HasField('relative_permittivity'):
            choose(side, 'relative_permittivity', supplied.relative_permittivity, mask.relative_permittivity)

    # Rebuild absolute elevations from the unchanged datum and selected thicknesses.
    # A job can change an inner foil and consequently move every layer above it.
    bottom = Fraction(str(stack.layers[0].z_um.value))
    evidence = list(stack.layers[0].z_um.source_ids)
    for layer in stack.layers:
        # A face may have independent elevation measurements. Replace its
        # evidence with the datum and selected plies only if it actually moved.
        if layer.z_um.value != float(bottom):
            layer.z_um.value = float(bottom)
            layer.z_um.source_ids[:] = evidence
        bottom += Fraction(str(layer.thickness_um.value))
        evidence = list(dict.fromkeys([*evidence, *layer.thickness_um.source_ids]))


def board_grid_coordinate(value_um: Fraction, grid: Fraction) -> int:
    """Reject physical interfaces that would move on conversion to the PEX25D grid."""
    if grid <= 0:
        raise TechDefError('The board grid must be positive')
    coordinate = value_um / grid
    if coordinate.denominator != 1 or not -(2**63) <= coordinate < 2**63:
        raise TechDefError(f'Board coordinate {value_um} µm cannot be represented on this grid')
    return int(coordinate)


def bare_board_file(selection: TechnologyDataset, units: Units, domain: DomainBox,
                    reference: ElectricalReference) -> PEX25DFile:
    """Build the material and metal profiles of a rectangular maskless coupon.

    Copper shapes and conductors are added to the returned file by the geometry
    producer. The supplied box sets the lateral extent of the laminate.
    """
    _validate(selection)
    stack = selection.process_stack.board_stackup
    if len(stack.material_scenarios) != 1:
        raise TechDefError('Choose one material scenario before building a coupon')
    scenario = stack.material_scenarios[0]
    try:
        grid = grid_um(units)
    except ExportError as exc:
        raise TechDefError(str(exc)) from exc

    file = PEX25DFile(format_version_major=FORMAT_VERSION_MAJOR, format_version_minor=FORMAT_VERSION_MINOR,
        units=units, domain_box=domain, electrical_reference=reference, required_capabilities=[
            capabilities.REQUIRED_CAPABILITY_FINITE_REFERENCE, capabilities.REQUIRED_CAPABILITY_DIELECTRIC_SLABS])
    file.background.name, file.background.permittivity = 'air', 1
    file.metadata.add(key='board_stack', value=selection.id)
    file.metadata.add(key='board_stack_sha256', value=message_sha256(selection))
    file.metadata.add(key='board_material_scenario', value=scenario.id)
    file.metadata.add(key='solder_mask', value='intentionally omitted on both faces')
    for layer in stack.layers:
        bottom = Fraction(str(layer.z_um.value))
        low = board_grid_coordinate(bottom, grid)
        high = board_grid_coordinate(bottom + Fraction(str(layer.thickness_um.value)), grid)
        if not domain.box.lower_left.z <= low < high <= domain.box.upper_right.z:
            raise TechDefError(f'Physical domain clips board layer {layer.name}')
        if layer.HasField('copper'):
            file.metals.add(name=layer.name, zlow=low, zhigh=high)
            material = layer.copper.clearance_dielectric_layer
            if not material:
                continue
            name = f'{layer.name}.clearance'
        else:
            name = material = layer.name
        slab = file.dielectrics.add(name=name, kind=DIELECTRIC_KIND_SLAB,
                                    permittivity=scenario.relative_permittivity[material].value)
        slab.slab.zlow, slab.slab.zhigh = low, high
    return file
