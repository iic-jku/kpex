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

"""Compare both review scenarios with the same held-out solver measurements."""

from fractions import Fraction
from itertools import permutations
import math
from pathlib import Path
from typing import Dict, List, Set, Tuple

import klayout.db as kdb

from ..klayout.extraction_geometry import extraction_geometry_regions
from ..klayout.lvsdb_extractor import KLayoutExtractionContext, LVSDBError
from ..klayout.native_coordinates import is_supported_native_coordinate
from ..rcx25.extraction_results import NetCoupleKey
from ..rcx25.extractor import CExtractionTechError, RCX25Extractor
from ..rcx25.pex_mode import PEXMode
from ..rcx25.side_halo import edge_search_reach, side_halo_grid
from ..tech_info import TechInfo
from .fit_evidence import micrometers
from .qualification import QualificationEvaluation, charge_rows
from .validation import CalibrationError
from kpex_protobuf.kpex.calibration.coefficients_pb2 import (
    CalibrationTarget, HALO_NORMALIZED, LayerProfileBinding,
)
from kpex_protobuf.kpex.calibration.patterns_pb2 import (
    DIRECTIONAL_FRINGE, PARALLEL_PLATES, PARALLEL_WIRES, SUBSTRATE, VALIDATION,
)
from kpex_protobuf.kpex.calibration.production_comparison_pb2 import (
    CalibrationProductionComparison, GAP_HOLDOUT, GEOMETRY_HOLDOUT,
    LENGTH_HOLDOUT, OFFSET_HOLDOUT,
)
from kpex_protobuf.kpex.calibration.qualification_pb2 import CalibrationQualificationCaseResult
from kpex_protobuf.kpex.tech.tech_pb2 import ComputedLayerInfo


def _plate_layer(technology: TechInfo, binding: LayerProfileBinding) -> str:
    names = technology.lvs_layer_names_by_process_layer_name.get(binding.process_profile, [])
    regular = [name for name in names
               if technology.computed_layer_info_by_name[name].kind == ComputedLayerInfo.KIND_REGULAR
               and technology.computed_layer_info_by_name[name].original_layer_name == binding.canonical_layer]
    if len(regular) != 1:
        raise CalibrationError(f"Expected one regular LVS layer for '{binding.canonical_layer}' "
                               f"on '{binding.process_profile}', found {regular}")
    layer = regular[0]
    pair = technology.gds_pair_for_computed_layer_name[layer]
    if technology.canonical_layer_name_by_gds_pair.get(pair) != binding.canonical_layer:
        raise CalibrationError(f"Computed layer '{layer}' maps to a different capacitance table layer")
    return layer


def _plate_boxes(case: CalibrationQualificationCaseResult, halo_grid: Fraction) -> Dict[str, kdb.Box]:
    """Bound each drawn conductor and its edge search on the native grid."""
    dimensions = case.pattern.dimensions_grid
    family = case.pattern.family
    if family in (PARALLEL_PLATES, SUBSTRATE):
        x_bounds = {'A': (0, dimensions.width)}
        if family == PARALLEL_PLATES:
            x_bounds['B'] = (0, dimensions.width)
    elif family == PARALLEL_WIRES:
        x_bounds = {'A': (0, dimensions.width),
                    'B': (dimensions.width + dimensions.gap, 2 * dimensions.width + dimensions.gap)}
    elif family == DIRECTIONAL_FRINGE:
        receiver_left = dimensions.width + dimensions.lateral_offset
        x_bounds = {'A': (0, dimensions.width),
                    'B': (receiver_left, receiver_left + dimensions.receiver_width)}
    else:
        raise NotImplementedError(f"Production geometry for pattern family {family} is not implemented")
    x_edges = [coordinate for bounds in x_bounds.values() for coordinate in bounds]
    # Edge search reaches the first grid point outside the halo. Check every signed extent,
    # including a translated receiver's right edge, before constructing native KLayout boxes.
    margin = edge_search_reach(halo_grid)
    if any(not is_supported_native_coordinate(edge + direction * margin)
           for edge in (*x_edges, dimensions.length) for direction in (-1, 1)):
        raise CalibrationError(f"Case '{case.case_id}' with its side halo exceeds the KLayout coordinate range")
    return {name: kdb.Box(left, 0, right, dimensions.length) for name, (left, right) in x_bounds.items()}


def _predict(technology: TechInfo, bindings: Dict[str, LayerProfileBinding],
             case: CalibrationQualificationCaseResult, scale: bool, report_path: Path
             ) -> Dict[Tuple[str, str], float]:
    dbu = float(micrometers(1, case.units))
    side_halo_um = technology.tech.process_parasitics.side_halo
    if not math.isfinite(side_halo_um) or side_halo_um < 0:
        raise CalibrationError(f"Case '{case.case_id}' has an invalid technology side halo")
    bounds = _plate_boxes(case, side_halo_grid(side_halo_um, dbu))
    if set(bounds) != set(bindings):
        raise CalibrationError(f"Case '{case.case_id}' conductor bindings do not match its geometry")
    boxes = {name: (_plate_layer(technology, bindings[name]), kdb.Polygon(box), box.center())
             for name, box in bounds.items()}
    try:
        context = KLayoutExtractionContext.from_isolated_plates(technology, dbu, boxes)
        geometry = extraction_geometry_regions(context)
        extractor = RCX25Extractor(geometry=geometry, recorded_technology=None,
                                   pex_mode=PEXMode.CC, scale_ratio_to_fit_halo=scale,
                                   report_path=str(report_path), report_caps=False)
        capacitances_ff = extractor.extract().summarize().capacitances
    except (LVSDBError, CExtractionTechError, RuntimeError) as exc:
        raise CalibrationError(f"Case '{case.case_id}' failed KPEX/2.5D extraction: {exc}") from exc

    nets = {name: name for name in bindings}
    nets[case.pattern.measurement.reference.profile] = context.substrate_net_name
    branches = {(a, b): NetCoupleKey(nets[a], nets[b]).normed() for a, b in permutations(nets, 2)}
    if set(capacitances_ff).difference(branches.values()):
        raise CalibrationError(f"Case '{case.case_id}' produced unexpected KPEX/2.5D conductors")
    result = {}
    for pair, key in branches.items():
        # A completely shielded pair or a zero table entry can have no branch.
        value = capacitances_ff.get(key, 0.0) * 1e-15
        if not math.isfinite(value):
            raise CalibrationError(f"Case '{case.case_id}' has nonfinite {pair} coupling")
        result[pair] = value
    return result


def compare_production(evidence: QualificationEvaluation, base: TechInfo, candidate: TechInfo, scratch: Path,
                       additional_validation_case_ids: Set[str]) -> List[CalibrationProductionComparison]:
    """Compare production extraction on length and geometry holdouts, without fitted end terms."""
    cases = {case.case_id: case for case in evidence.report.cases}
    unknown = additional_validation_case_ids.difference(cases)
    if unknown:
        raise CalibrationError(f"Unknown additional validation cases: {', '.join(sorted(unknown))}")
    results = []
    for case in evidence.report.cases:
        family = case.pattern.family
        if family not in (PARALLEL_PLATES, PARALLEL_WIRES, SUBSTRATE, DIRECTIONAL_FRINGE):
            raise NotImplementedError(f"Production comparison for pattern family {family} is not implemented")
        if case.pattern.role != VALIDATION and case.case_id not in additional_validation_case_ids:
            continue
        reference = evidence.references[case.case_id]
        targets = {target.id: target for target in reference.run.preparation.targets}
        bindings = _case_bindings(case, targets)
        preparation = reference.run.preparation
        native = reference.evaluation.native_matrix
        comparison = CalibrationProductionComparison(
            units=case.units,
            boundary_conditions=native.boundary_conditions,
            domain_margin_grid=preparation.domain_margin_grid,
            technology_side_halo_um=preparation.technology_side_halo_um,
            fringe_scale_mode=preparation.fringe_scale_mode,
            solver=reference.run.manifest.solver,
            solver_options=reference.run.manifest.options,
            conductor_a=bindings['A'],
        )
        comparison.case.CopyFrom(case.pattern)
        if 'B' in bindings:
            comparison.conductor_b.CopyFrom(bindings['B'])
        if case.pattern.role == VALIDATION:
            comparison.validation_dimensions.append(
                LENGTH_HOLDOUT if family in (PARALLEL_WIRES, DIRECTIONAL_FRINGE) else GEOMETRY_HOLDOUT)
        if case.case_id in additional_validation_case_ids:
            if family not in (PARALLEL_WIRES, DIRECTIONAL_FRINGE):
                raise CalibrationError(f"Case '{case.case_id}' has no gap or offset to hold out")
            comparison.validation_dimensions.append(GAP_HOLDOUT if family == PARALLEL_WIRES else OFFSET_HOLDOUT)
        scale = preparation.fringe_scale_mode == HALO_NORMALIZED
        baseline = _predict(base, bindings, case, scale, scratch / 'base.rdb')
        proposed = _predict(candidate, bindings, case, scale, scratch / 'candidate.rdb')
        values = charge_rows(native)
        positions = {name: index for index, name in enumerate(native.conductor_ids)}
        expected_names = {*bindings, case.pattern.measurement.reference.profile}
        if set(positions) != expected_names:
            raise CalibrationError(f"Case '{case.case_id}' lacks a matching native conductor matrix")
        for (charge, excitation), base_f in baseline.items():
            solver_f = -float(values[positions[charge], positions[excitation]])
            candidate_f = proposed[charge, excitation]
            item = comparison.couplings.add(
                solver_coupling_f=solver_f, base_coupling_f=base_f, candidate_coupling_f=candidate_f,
                base_residual_f=base_f - solver_f, candidate_residual_f=candidate_f - solver_f,
                below_resolution=abs(solver_f) <= evidence.report.study.tolerance.absolute_floor_f)
            item.entry.charge_conductor_id = charge
            item.entry.excitation_conductor_id = excitation
            item.entry.derivation = case.primary_derivation
            changes = [delta for refinement in case.refinements for step in refinement.changes[-2:]
                       for delta in step.entries if delta.entry == item.entry]
            if changes:
                item.maximum_refinement_change_f = max(abs(delta.signed_delta_f) for delta in changes)
                item.numerical_allowance_f = changes[0].allowed_change_f
        results.append(comparison)
    return results


def _case_bindings(case: CalibrationQualificationCaseResult,
                   targets: Dict[str, CalibrationTarget]) -> Dict[str, LayerProfileBinding]:
    matches = []
    for target_id in case.pattern.target_ids:
        target = targets.get(target_id)
        if target is None:
            raise CalibrationError(f"Case '{case.case_id}' refers to missing target '{target_id}'")
        if case.pattern.family == PARALLEL_PLATES and target.HasField('overlap'):
            matches.append({'A': target.overlap.bottom, 'B': target.overlap.top})
        elif case.pattern.family == SUBSTRATE and target.HasField('substrate'):
            matches.append({'A': target.substrate.layer})
        elif case.pattern.family == PARALLEL_WIRES and target.HasField('sidewall'):
            matches.append({'A': target.sidewall.layer, 'B': target.sidewall.layer})
        elif case.pattern.family == DIRECTIONAL_FRINGE and target.HasField('sideoverlap'):
            edge, receiver = target.sideoverlap.edge, target.sideoverlap.receiver
            if edge.process_profile == case.pattern.layers[0] and receiver.process_profile == case.pattern.layers[1]:
                matches.append({'A': edge, 'B': receiver})
    if len(matches) != 1:
        raise CalibrationError(f"Case '{case.case_id}' needs one unambiguous production geometry binding")
    return matches[0]
