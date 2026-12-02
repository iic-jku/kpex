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

"""Fit edge-to-receiver and receiver-to-edge table rows from qualified evidence."""

from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from .artifacts import artifact_path, read_message, sha256_file, validate_output_directory, write_message
from .fit_evidence import (add_refinement_sensitivity, micrometers, qualified_couplings,
                           read_verified_qualification, validation_coordinates)
from .fringe_fit import (FringeFit, FringeGeometry, FringeModel, FringeObservation,
                         fit_fringe_series, predicted_slope)
from .fit_settings import FitSettingsComparison, require_available_coordinates
from .qualification import QualificationEvaluation
from .coefficient_bindings import read_targets, read_fixed_inputs, validate_coefficient_rows
from .validation import CalibrationError, validate_number
from ..pex25d.writer import format_exact
from ..tech_info import TechInfo
from ..version import __version__
from kpex_protobuf.kpex.calibration.patterns_pb2 import DIRECTIONAL_FRINGE, TRAINING
from kpex_protobuf.kpex.calibration.coefficients_pb2 import HALO_NORMALIZED, UNSCALED
from kpex_protobuf.kpex.calibration.fringe_fit_pb2 import (
    CalibrationFringeFitReport, CalibrationFringeFitResult, CalibrationFringeCrossSection,
    CalibrationFringeSensitivityLevel,
)
from kpex_protobuf.kpex.tech.tech_pb2 import Technology


def _observations(report: CalibrationFringeFitReport, evaluation: QualificationEvaluation
                  ) -> Tuple[List[FringeObservation], Dict[str, float], Dict[FringeGeometry, CalibrationFringeCrossSection], FringeModel]:
    observations, couplings_ba, exact_geometries = [], {}, {}
    settings = FitSettingsComparison()
    technologies: Dict[Path, Technology] = {}
    for case in evaluation.report.cases:
        reference = evaluation.references[case.case_id]
        pattern, run = reference.pattern, reference.run
        if pattern.family != DIRECTIONAL_FRINGE or len(pattern.target_ids) != 2 or len(pattern.fixed_input_ids) != 1:
            raise CalibrationError(f"Case '{case.case_id}' needs directional fringe, two fringe targets and one fixed overlap input")
        targets = [target for target in run.preparation.targets if target.id in pattern.target_ids]
        fringe_targets = [target for target in targets if target.HasField('sideoverlap')]
        overlaps = [item for item in run.preparation.fixed_inputs if item.id in pattern.fixed_input_ids
                    and item.HasField('overlap')]
        if len(fringe_targets) != 2 or len(overlaps) != 1:
            raise CalibrationError('Fringe fitting requires edge-to-receiver and receiver-to-edge targets and one fixed overlap input')
        by_direction = {(target.sideoverlap.edge.process_profile, target.sideoverlap.receiver.process_profile): target
                        for target in fringe_targets}
        layers = tuple(pattern.layers)
        if len(layers) != 2 or set(by_direction) != {layers, tuple(reversed(layers))}:
            raise CalibrationError('Fringe targets must describe both directions of the prepared layers')
        edge_to_receiver, receiver_to_edge = by_direction[layers], by_direction[tuple(reversed(layers))]
        overlap = overlaps[0]
        if ({overlap.overlap.top.process_profile, overlap.overlap.bottom.process_profile} != set(layers)
                or edge_to_receiver.sideoverlap.edge != receiver_to_edge.sideoverlap.receiver
                or edge_to_receiver.sideoverlap.receiver != receiver_to_edge.sideoverlap.edge
                or {binding.SerializeToString(deterministic=True) for binding in
                    (overlap.overlap.top, overlap.overlap.bottom)} !=
                   {binding.SerializeToString(deterministic=True) for binding in
                    (edge_to_receiver.sideoverlap.edge, edge_to_receiver.sideoverlap.receiver)}):
            raise CalibrationError('Fringe targets and fixed overlap input must use the same proven layer/profile bindings')
        run_root = artifact_path(run.root, run.collection.run_manifest.path).parent
        prepared_root = artifact_path(run_root, run.manifest.preparation.path).parent
        technology_path = run.artifact(artifact_path(prepared_root, 'technology.pb.json'))
        if technology_path not in technologies:
            technologies[technology_path] = read_message(technology_path, Technology())
        technology = technologies[technology_path]
        validate_coefficient_rows(TechInfo(technology, dielectric_filter=None),
                                  (*read_targets(targets), *read_fixed_inputs(overlaps)))
        row = next(row for row in technology.process_parasitics.capacitance.overlaps
                   if (row.top_layer_name, row.bottom_layer_name) ==
                      (overlap.overlap.top.canonical_layer, overlap.overlap.bottom.canonical_layer))
        overlap_f = row.capacitance * 1e-18
        mode = run.preparation.fringe_scale_mode
        if mode not in (HALO_NORMALIZED, UNSCALED):
            raise CalibrationError('Fringe fitting needs an explicit supported fringe scale mode')
        model = FringeModel(overlap_f, run.preparation.technology_side_halo_um, mode == HALO_NORMALIZED)
        dimensions = pattern.dimensions_grid
        exact = tuple(micrometers(value, run.preparation.units) for value in
                      (dimensions.width, dimensions.receiver_width, dimensions.lateral_offset))
        geometry = FringeGeometry(*(float(value) for value in exact))
        text = CalibrationFringeCrossSection(width_um=format_exact(exact[0]), receiver_width_um=format_exact(exact[1]),
                                             lateral_offset_um=format_exact(exact[2]))
        if exact_geometries.setdefault(geometry, text) != text:
            raise CalibrationError('Distinct cross sections collapse in the fitting numeric range')
        model.basis(geometry)
        options = run.manifest.options
        settings.check(case.case_id, {
            'edge_to_receiver_target': edge_to_receiver,
            'receiver_to_edge_target': receiver_to_edge,
            'fixed_overlap_input': overlap,
            'physical_stack_sha256': case.technology.physical_stack_sha256,
            'overlap_coefficient_f_per_um2': overlap_f,
            'measurement': pattern.measurement,
            'solver': run.manifest.solver,
            'threads_per_job': options.threads_per_job,
            'solver_controls': options.solver_controls,
            'domain_margin_um': micrometers(run.preparation.domain_margin_grid, run.preparation.units),
            'technology_side_halo_um': model.halo_um,
            'fringe_scale_mode': mode,
        })
        report.edge_to_receiver_target.CopyFrom(edge_to_receiver)
        report.receiver_to_edge_target.CopyFrom(receiver_to_edge)
        report.fixed_overlap_input.CopyFrom(overlap)
        report.overlap_coefficient_f_per_um2 = overlap_f
        report.physical_stack_sha256 = case.technology.physical_stack_sha256
        report.solver.CopyFrom(run.manifest.solver)
        report.technology_side_halo_um, report.fringe_scale_mode = model.halo_um, mode
        coupling_ab, couplings_ba[case.case_id] = qualified_couplings(case)
        observations.append(FringeObservation(case.case_id, pattern.role, geometry,
                                             float(micrometers(dimensions.length, case.units)), coupling_ab))
    return observations, couplings_ba, exact_geometries, model


def _record(result: CalibrationFringeFitResult, fit: FringeFit, observations: Sequence[FringeObservation],
            couplings_ba: Dict[str, float], geometries: Dict[FringeGeometry, CalibrationFringeCrossSection], model: FringeModel):
    result.edge_to_receiver_coefficient_f_per_um = fit.edge_to_receiver_coefficient_f_per_um
    result.receiver_to_edge_coefficient_f_per_um = fit.receiver_to_edge_coefficient_f_per_um
    result.condition_number = fit.condition_number
    result.diagnostics.extend(fit.diagnostics)
    roles = {section.geometry: section.role for section in fit.sections}
    for section in fit.sections:
        slope = predicted_slope(fit, section, model)
        result.cross_sections.add(
            geometry=geometries[section.geometry], role=section.role,
            distributed_coupling_f_per_um=section.distributed_coupling_f_per_um,
            predicted_distributed_coupling_f_per_um=slope, end_correction_f=section.end_correction_f,
            evaluation_length_um=section.evaluation_length_um,
            distributed_coupling_error_f=(slope - section.distributed_coupling_f_per_um) * section.evaluation_length_um,
            length_fit_condition_number=section.condition_number, edge_to_receiver_weight=section.edge_to_receiver_weight,
            receiver_to_edge_weight=section.receiver_to_edge_weight, overlap_width_um=section.overlap_width_um,
        )
    for item in observations:
        role = roles[item.geometry]
        samples = result.training_samples if item.role == TRAINING and role == TRAINING else result.validation_samples
        prediction = fit.predictions_f[item.case_id]
        samples.add(case_id=item.case_id, geometry=geometries[item.geometry], length_um=item.length_um,
                    length_role=item.role, cross_section_role=role, solver_coupling_ab_f=item.coupling_f,
                    solver_coupling_ba_f=couplings_ba[item.case_id], predicted_coupling_f=prediction,
                    residual_f=prediction - item.coupling_f)


def fit_qualified_fringe(study_path: Path, qualification_path: Path, output_dir: Path, budget_f: float,
                         validation_offsets_um: Sequence[str]) -> Tuple[Path, CalibrationFringeFitReport]:
    validate_number(budget_f, 'residual_budget_f', 0)
    offsets = validation_coordinates(validation_offsets_um, 'Validation offsets')
    validate_output_directory(output_dir)
    digest, evaluation = read_verified_qualification(study_path, qualification_path)
    require_available_coordinates(offsets,
        (micrometers(case.pattern.dimensions_grid.lateral_offset, case.units)
         for case in evaluation.report.cases), 'offsets')
    report = CalibrationFringeFitReport(schema_version=1, kpex_version=__version__,
        study_sha256=evaluation.report.study_sha256, qualification_sha256=digest, residual_budget_f=budget_f,
        validation_offsets_um=[format_exact(offset) for offset in offsets])
    for case in evaluation.report.cases:
        report.case_technologies[case.case_id].CopyFrom(case.technology)
    try:
        observations, couplings_ba, geometries, model = _observations(report, evaluation)
        float_offsets = [float(value) for value in offsets]
        fit = fit_fringe_series(observations, float_offsets, model, budget_f)
    except CalibrationError as exc:
        report.fit.diagnostics.append(str(exc))
    else:
        _record(report.fit, fit, observations, couplings_ba, geometries, model)
        reference_errors = {item.case_id: item.residual_f for item in report.fit.validation_samples}

        def refit(couplings: Dict[str, float], level: CalibrationFringeSensitivityLevel):
            alternate = [replace(item, coupling_f=couplings[item.case_id]) for item in observations]
            fit = fit_fringe_series(alternate, float_offsets, model, budget_f)
            if fit.diagnostics:
                raise CalibrationError('; '.join(fit.diagnostics))
            result = CalibrationFringeFitResult()
            _record(result, fit, alternate, couplings_ba, geometries, model)
            level.edge_to_receiver_coefficient_f_per_um = fit.edge_to_receiver_coefficient_f_per_um
            level.receiver_to_edge_coefficient_f_per_um = fit.receiver_to_edge_coefficient_f_per_um
            level.max_abs_training_residual_f = max(abs(item.residual_f) for item in result.training_samples)
            for item in result.validation_samples:
                level.validation_samples.add(case_id=item.case_id, solver_coupling_ab_f=item.solver_coupling_ab_f,
                    predicted_coupling_f=item.predicted_coupling_f, residual_f=item.residual_f,
                    residual_change_f=item.residual_f - reference_errors[item.case_id])

        add_refinement_sensitivity(report.refinement_sensitivity, report.fit.diagnostics, evaluation.report.cases,
                                   {item.case_id: item.coupling_f for item in observations}, report.solver.name, budget_f, refit)
    report.fit.status = CalibrationFringeFitResult.REJECTED if report.fit.diagnostics else CalibrationFringeFitResult.ACCEPTED
    if sha256_file(qualification_path) != digest:
        raise CalibrationError('Qualification report changed during fitting')
    output_dir.mkdir()
    try:
        return write_message(output_dir / 'fit-fringe.pb.json', report), report
    except CalibrationError:
        try:
            output_dir.rmdir()
        except OSError:
            pass
        raise
