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

"""Typed fitted targets and fixed coefficient inputs and their proven technology-table bindings."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
import math
from typing import Iterable, List, Tuple, Union, TYPE_CHECKING

from .validation import CalibrationError, validate_identifier
from kpex_protobuf.kpex.calibration.patterns_pb2 import CalibrationPatternFamily
from kpex_protobuf.kpex.calibration.coefficients_pb2 import (
    CalibrationTarget, CalibrationFixedInput, LayerProfileBinding, SubstrateTarget, SidewallTarget,
)

from kpex_protobuf.kpex.tech.process_parasitics_pb2 import CapacitanceInfo

if TYPE_CHECKING:
    from .patterns import CalibrationPatternCase
    from ..tech_info import TechInfo


class CalibrationCoefficientKind(Enum):
    SUBSTRATE = auto()
    OVERLAP = auto()
    SIDEWALL = auto()
    SIDEOVERLAP = auto()


class CalibrationCoefficientRole(Enum):
    TARGET = auto()
    FIXED_INPUT = auto()


@dataclass(frozen=True)
class CalibrationCoefficientBinding:
    definition: Union[CalibrationTarget, CalibrationFixedInput]
    kind: CalibrationCoefficientKind
    bindings: Tuple[LayerProfileBinding, ...]
    role: CalibrationCoefficientRole

    @property
    def label(self) -> str:
        match self.role:
            case CalibrationCoefficientRole.TARGET:
                return 'Target'
            case CalibrationCoefficientRole.FIXED_INPUT:
                return 'Fixed input'
            case _:
                raise NotImplementedError(f'Coefficient label for role {self.role}')

    @property
    def binding_id(self) -> str:
        return self.definition.id

    @property
    def row_key(self) -> Tuple[CalibrationCoefficientKind, Tuple[str, ...]]:
        return self.kind, tuple(binding.canonical_layer for binding in self.bindings)


def read_targets(declarations: Iterable[CalibrationTarget]) -> Tuple[CalibrationCoefficientBinding, ...]:
    return _read_bindings(declarations, CalibrationCoefficientRole.TARGET)


def read_fixed_inputs(declarations: Iterable[CalibrationFixedInput]) -> Tuple[CalibrationCoefficientBinding, ...]:
    return _read_bindings(declarations, CalibrationCoefficientRole.FIXED_INPUT)


def _read_bindings(declarations: Iterable[Union[CalibrationTarget, CalibrationFixedInput]],
                   role: CalibrationCoefficientRole) -> Tuple[CalibrationCoefficientBinding, ...]:
    match role:
        case CalibrationCoefficientRole.TARGET:
            collection_name = 'targets'
        case CalibrationCoefficientRole.FIXED_INPUT:
            collection_name = 'fixed_inputs'
        case _:
            raise NotImplementedError(f'Reading coefficient declarations for role {role}')
    targets: List[CalibrationCoefficientBinding] = []
    identifiers = set()
    rows = set()
    for index, target in enumerate(declarations):
        where = f'{collection_name}[{index}]'
        validate_identifier(target.id, where + '.id')
        if target.id.casefold() in identifiers:
            raise CalibrationError(f"{where}.id repeats '{target.id}' ignoring case")
        identifiers.add(target.id.casefold())
        # Field-name reflection stays at the input boundary. Runtime dispatch is typed.
        if role == CalibrationCoefficientRole.TARGET and target.HasField('substrate'):
            kind = CalibrationCoefficientKind.SUBSTRATE
            bindings = (target.substrate.layer,)
            parameters = tuple(target.substrate.parameters)
            valid = (SubstrateTarget.AREA, SubstrateTarget.PERIMETER)
        elif target.HasField('overlap'):
            kind = CalibrationCoefficientKind.OVERLAP
            bindings = (target.overlap.top, target.overlap.bottom)
            parameters, valid = (), ()
        elif role == CalibrationCoefficientRole.TARGET and target.HasField('sidewall'):
            kind = CalibrationCoefficientKind.SIDEWALL
            bindings = (target.sidewall.layer,)
            parameters = tuple(target.sidewall.parameters)
            valid = (SidewallTarget.COEFFICIENT, SidewallTarget.OFFSET)
        elif role == CalibrationCoefficientRole.TARGET and target.HasField('sideoverlap'):
            kind = CalibrationCoefficientKind.SIDEOVERLAP
            bindings = (target.sideoverlap.edge, target.sideoverlap.receiver)
            parameters, valid = (), ()
        else:
            choices = 'overlap' if role == CalibrationCoefficientRole.FIXED_INPUT else 'substrate, overlap, sidewall or sideoverlap'
            raise CalibrationError(f'{where} must select {choices}')
        if valid and (not parameters or len(set(parameters)) != len(parameters)
                      or any(parameter not in valid for parameter in parameters)):
            options = 'AREA, PERIMETER' if kind == CalibrationCoefficientKind.SUBSTRATE else 'COEFFICIENT, OFFSET'
            raise CalibrationError(f'{where}.parameters must select unique values from {options}')
        if any(not binding.canonical_layer or not binding.process_profile for binding in bindings):
            raise CalibrationError(f'{where} needs nonempty canonical_layer and process_profile bindings')
        if len(bindings) == 2 and (bindings[0].canonical_layer == bindings[1].canonical_layer
                                  or bindings[0].process_profile == bindings[1].process_profile):
            raise CalibrationError(f'{where} needs two distinct canonical layers and process profiles')
        normalized = CalibrationCoefficientBinding(target, kind, bindings, role)
        if normalized.row_key in rows:
            raise CalibrationError(f'{where} duplicates a canonical table row; combine its declarations in one binding')
        rows.add(normalized.row_key)
        targets.append(normalized)
    return tuple(targets)


def validate_coefficient_declarations(targets: Tuple[CalibrationCoefficientBinding, ...],
                                      fixed_inputs: Tuple[CalibrationCoefficientBinding, ...]):
    """Keep fitted and fixed declarations disjoint across the complete pattern set."""
    target_ids = {target.binding_id.casefold() for target in targets}
    target_rows = {target.row_key for target in targets}
    for fixed_input in fixed_inputs:
        if fixed_input.binding_id.casefold() in target_ids:
            raise CalibrationError(f"Coefficient ID '{fixed_input.binding_id}' occurs in both targets and fixed_inputs")
        if fixed_input.row_key in target_rows:
            raise CalibrationError(f"Coefficient row for '{fixed_input.binding_id}' cannot be both fitted and fixed")


def validate_case_targets(case: CalibrationPatternCase, targets: Tuple[CalibrationCoefficientBinding, ...]):
    _validate_case_bindings(case, targets, case.target_ids, CalibrationCoefficientRole.TARGET)


def validate_case_fixed_inputs(case: CalibrationPatternCase, inputs: Tuple[CalibrationCoefficientBinding, ...]):
    _validate_case_bindings(case, inputs, case.fixed_input_ids, CalibrationCoefficientRole.FIXED_INPUT)


def _validate_case_bindings(case: CalibrationPatternCase, targets: Tuple[CalibrationCoefficientBinding, ...],
                            identifiers: Tuple[str, ...], role: CalibrationCoefficientRole):
    match role:
        case CalibrationCoefficientRole.TARGET:
            label = 'target'
        case CalibrationCoefficientRole.FIXED_INPUT:
            label = 'fixed input'
        case _:
            raise NotImplementedError(f'Validating pattern coefficient role {role}')

    by_id = {target.binding_id: target for target in targets}
    if len(set(identifiers)) != len(identifiers):
        raise CalibrationError(f"Pattern '{case.case_id}' repeats a {label} ID")
    for target_id in identifiers:
        target = by_id.get(target_id)
        if target is None:
            raise CalibrationError(f"Pattern '{case.case_id}' names unknown {label} '{target_id}'; "
                                   f"valid {label}s: {', '.join(sorted(by_id)) or 'none'}")
        profiles = tuple(binding.process_profile for binding in target.bindings)
        if role == CalibrationCoefficientRole.FIXED_INPUT and case.family != CalibrationPatternFamily.DIRECTIONAL_FRINGE:
            raise CalibrationError(f"Pattern '{case.case_id}' fixed input '{target_id}' requires directional fringe")
        match target.kind:
            case CalibrationCoefficientKind.SUBSTRATE:
                matches = profiles[0] in case.layers
            case CalibrationCoefficientKind.OVERLAP:
                matches = case.family in (CalibrationPatternFamily.PARALLEL_PLATES,
                                          CalibrationPatternFamily.DIRECTIONAL_FRINGE) and set(profiles) == set(case.layers)
                if matches and role == CalibrationCoefficientRole.TARGET and case.family == CalibrationPatternFamily.DIRECTIONAL_FRINGE:
                    receiver_start = case.width + case.lateral_offset
                    overlap_width = min(case.width, receiver_start + case.receiver_width) - max(0, receiver_start)
                    if overlap_width <= 0:
                        raise CalibrationError(f"Pattern '{case.case_id}' overlap target '{target_id}' requires "
                                               'positive overlap width; use fixed_inputs for a coefficient held constant')
            case CalibrationCoefficientKind.SIDEWALL:
                matches = case.family == CalibrationPatternFamily.PARALLEL_WIRES and profiles[0] == case.layers[0]
            case CalibrationCoefficientKind.SIDEOVERLAP:
                # Both edge-to-receiver and receiver-to-edge rows contribute to one measured A-B coupling.
                matches = (case.family in (CalibrationPatternFamily.DIRECTIONAL_FRINGE,
                                           CalibrationPatternFamily.PARALLEL_PLATES)
                           and set(profiles) == set(case.layers))
            case _:
                raise NotImplementedError(f'Pattern binding for target kind {target.kind} is not implemented')
        if not matches:
            raise CalibrationError(f"Pattern '{case.case_id}' does not match {label} '{target_id}' profiles or direction")


CoefficientRow = Union[CapacitanceInfo.SubstrateCapacitance, CapacitanceInfo.OverlapCapacitance,
                       CapacitanceInfo.SidewallCapacitance, CapacitanceInfo.SideOverlapCapacitance]


def validate_coefficient_rows(tech_info: TechInfo, targets: Tuple[CalibrationCoefficientBinding, ...]
                              ) -> Tuple[CoefficientRow, ...]:
    """Return the uniquely bound validated rows, in declaration order."""
    if not targets:
        return ()
    # Reuse the technology's GDS-checked explicit mapping; equal spelling is not proof.
    process_by_lvs = tech_info.process_layer_name_by_lvs_layer_name
    valid_bindings = {(layer.original_layer_name, process_by_lvs[layer.layer_info.name])
                      for layer in tech_info.tech.lvs_computed_layers
                      if layer.layer_info.name in process_by_lvs}
    profiles = {layer.name: layer for layer in tech_info.process_metal_layers}
    canonical_layers = {layer.name for layer in tech_info.tech.layers}
    tables = tech_info.tech.process_parasitics.capacitance
    resolved: List[CoefficientRow] = []
    for target in targets:
        for binding in target.bindings:
            if (binding.canonical_layer not in canonical_layers
                    or (binding.canonical_layer, binding.process_profile) not in valid_bindings):
                raise CalibrationError(f"{target.label} '{target.binding_id}' has no explicit validated mapping from "
                                       f"canonical layer '{binding.canonical_layer}' to profile '{binding.process_profile}'")
            if binding.process_profile not in profiles:
                raise CalibrationError(f"{target.label} '{target.binding_id}' requires a supported metal profile '{binding.process_profile}'")
        names = tuple(binding.canonical_layer for binding in target.bindings)
        match target.kind:
            case CalibrationCoefficientKind.SUBSTRATE:
                rows = [row for row in tables.substrates if row.layer_name == names[0]]
                values = [value for row in rows for value in (row.area_capacitance, row.perimeter_capacitance)]
            case CalibrationCoefficientKind.OVERLAP:
                rows = [row for row in tables.overlaps if (row.top_layer_name, row.bottom_layer_name) == names]
                values = [row.capacitance for row in rows]
                top, bottom = (profiles[binding.process_profile].metal_layer for binding in target.bindings)
                if top.z <= bottom.z + bottom.thickness:
                    raise CalibrationError(f"{target.label} '{target.binding_id}' needs top strictly above bottom with a nonzero dielectric gap")
            case CalibrationCoefficientKind.SIDEWALL:
                rows = [row for row in tables.sidewalls if row.layer_name == names[0]]
                values = [row.capacitance for row in rows]
                if any(not math.isfinite(row.offset) for row in rows):
                    raise CalibrationError(f"{target.label} '{target.binding_id}' has a nonfinite sidewall offset")
            case CalibrationCoefficientKind.SIDEOVERLAP:
                rows = [row for row in tables.sideoverlaps if (row.in_layer_name, row.out_layer_name) == names]
                values = [row.capacitance for row in rows]
            case _:
                raise NotImplementedError(f'Technology row resolution for target kind {target.kind} is not implemented')
        if len(rows) != 1:
            raise CalibrationError(f"{target.label} '{target.binding_id}' must resolve exactly one actual capacitance table row; found {len(rows)}")
        if any(not math.isfinite(value) or value < 0 for value in values):
            raise CalibrationError(f"{target.label} '{target.binding_id}' has invalid capacitance coefficients")
        resolved.append(rows[0])
    return tuple(resolved)
