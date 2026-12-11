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

"""Shared area, perimeter and constant fitting of qualified rectangular patterns."""

from dataclasses import replace
from enum import Enum, auto
from pathlib import Path
from typing import Dict, List, Tuple, Union

from ..common.artifacts import validate_output_directory
from .fit_report import sensitivity_sample, write_fit_report
from .fit_evidence import (add_refinement_sensitivity, micrometers, qualified_couplings,
                           qualified_substrate_couplings, read_verified_qualification)
from .rectangle_fit import RectangleFit, RectangleObservation, fit_rectangles, rectangle_parameter_response
from .qualification import QualificationEvaluation
from .validation import CalibrationError, validate_number
from ..version import __version__

from kpex_protobuf.kpex.calibration.overlap_fit_pb2 import (
    CalibrationOverlapFitReport, CalibrationOverlapFitResult, CalibrationOverlapSensitivityLevel,
)
from kpex_protobuf.kpex.calibration.patterns_pb2 import PARALLEL_PLATES, SUBSTRATE, TRAINING
from kpex_protobuf.kpex.calibration.coefficients_pb2 import CalibrationTarget, SubstrateTarget

from kpex_protobuf.kpex.calibration.substrate_fit_pb2 import (
    CalibrationSubstrateFitReport, CalibrationSubstrateFitResult, CalibrationSubstrateSensitivityLevel,
)


class RectangleFitFamily(Enum):
    OVERLAP = auto()
    SUBSTRATE = auto()


RectangleReport = Union[CalibrationOverlapFitReport, CalibrationSubstrateFitReport]
RectangleResult = Union[CalibrationOverlapFitResult, CalibrationSubstrateFitResult]
RectangleSensitivity = Union[CalibrationOverlapSensitivityLevel, CalibrationSubstrateSensitivityLevel]


def _plate_observations(report: RectangleReport, evaluation: QualificationEvaluation
                        ) -> Tuple[List[RectangleObservation], Dict[str, float]]:
    observations: List[RectangleObservation] = []
    coupling_ba_by_case: Dict[str, float] = {}
    first = evaluation.report.cases[0]
    first_run = evaluation.references[first.case_id].run
    report.physical_stack_sha256 = first.technology.physical_stack_sha256
    report.solver.CopyFrom(first_run.manifest.solver)
    report.measurement.CopyFrom(first.pattern.measurement)
    # Cases may come from preparations on different grids; compare lengths in micrometers.
    domain_margin_um = micrometers(first_run.preparation.domain_margin_grid, first_run.preparation.units)

    match report:
        case CalibrationSubstrateFitReport():
            substrate = True
        case CalibrationOverlapFitReport():
            substrate = False
        case _:
            raise NotImplementedError(f'Rectangle observations for {type(report).__name__}')
    for case in evaluation.report.cases:
        coupling_ab_f, coupling_ba_f = (qualified_substrate_couplings(case) if substrate else qualified_couplings(case))
        family = SUBSTRATE if substrate else PARALLEL_PLATES
        label = 'substrate' if substrate else 'overlap'
        if case.pattern.family != family or len(case.pattern.target_ids) != 1:
            raise CalibrationError(f"Case '{case.case_id}' needs {label} rectangles and one {label} target")
        run = evaluation.references[case.case_id].run
        target = next((item for item in run.preparation.targets if item.id == case.pattern.target_ids[0]), None)
        if substrate:
            valid = (isinstance(target, CalibrationTarget) and target.HasField('substrate')
                     and list(case.pattern.layers) == [target.substrate.layer.process_profile]
                     and set(target.substrate.parameters) == {SubstrateTarget.AREA, SubstrateTarget.PERIMETER})
            if not valid:
                raise CalibrationError(f"Case '{case.case_id}' needs a substrate target bound to its layer "
                                       'with both AREA and PERIMETER parameters')
        elif (not isinstance(target, CalibrationTarget) or not target.HasField('overlap')
                or list(case.pattern.layers) != [
                    target.overlap.bottom.process_profile, target.overlap.top.process_profile,
                ]):
            raise CalibrationError(f"Case '{case.case_id}' needs an overlap target bound to its bottom and top plates")
        if substrate:
            canonical_target = CalibrationTarget()
            canonical_target.CopyFrom(target)
            canonical_target.substrate.parameters[:] = [SubstrateTarget.AREA, SubstrateTarget.PERIMETER]
            target = canonical_target
        if case.case_id == first.case_id:
            report.target.CopyFrom(target)
        if (target != report.target
                or case.technology.physical_stack_sha256 != report.physical_stack_sha256
                or case.pattern.measurement != report.measurement or run.manifest.solver != report.solver
                or run.manifest.options.threads_per_job != first_run.manifest.options.threads_per_job
                or run.manifest.options.solver_controls != first_run.manifest.options.solver_controls
                or micrometers(run.preparation.domain_margin_grid, run.preparation.units) != domain_margin_um):
            raise CalibrationError(f"Case '{case.case_id}' does not share the {label} fit's target or reference settings")
        dimensions = case.pattern.dimensions_grid
        observations.append(RectangleObservation(case.case_id, case.pattern.role,
                                               float(micrometers(dimensions.width, case.units)),
                                               float(micrometers(dimensions.length, case.units)), coupling_ab_f))
        coupling_ba_by_case[case.case_id] = coupling_ba_f
    return observations, coupling_ba_by_case


def _substrate_parameter_response(result: Union[CalibrationSubstrateFitResult, CalibrationSubstrateSensitivityLevel],
                                   observations: List[RectangleObservation], fit: RectangleFit, budget_f: float
                                   ) -> List[str]:
    area, perimeter, constant = rectangle_parameter_response(observations, budget_f)
    result.area_capacitance_response_f_per_um2 = area
    result.perimeter_capacitance_response_f_per_um = perimeter
    result.constant_offset_response_f = constant
    # The nuisance intercept may be unresolved; only the two table coefficients
    # are proposed for calibration. These bounds are not confidence intervals.
    return [f'Substrate {name} coefficient is unresolved at the declared fit budget'
            for name, response, coefficient in [('area', area, fit.area_coupling_f_per_um2),
                                                 ('perimeter', perimeter, fit.perimeter_coupling_f_per_um)]
            if response >= abs(coefficient)]


def _record_fit(result: RectangleResult, observations: List[RectangleObservation],
                coupling_ba_by_case: Dict[str, float], fit: RectangleFit, budget_f: float):
    if isinstance(result, CalibrationSubstrateFitResult):
        result.area_capacitance_f_per_um2 = fit.area_coupling_f_per_um2
        result.perimeter_capacitance_f_per_um = fit.perimeter_coupling_f_per_um
        try:
            result.diagnostics.extend(_substrate_parameter_response(result, observations, fit, budget_f))
        except CalibrationError as exc:
            result.diagnostics.append(str(exc))
        if fit.perimeter_coupling_f_per_um < 0:
            result.diagnostics.append('The fitted substrate perimeter coefficient is negative')
    elif isinstance(result, CalibrationOverlapFitResult):
        result.area_coupling_f_per_um2 = fit.area_coupling_f_per_um2
        result.edge_coupling_f_per_um = fit.perimeter_coupling_f_per_um
    else:
        raise NotImplementedError(f'Record rectangle fit for {type(result).__name__}')
    result.constant_offset_f = fit.constant_offset_f
    result.condition_number = fit.condition_number
    if fit.area_coupling_f_per_um2 <= 0:
        result.diagnostics.append('The fitted area coefficient is nonpositive')
    for item in observations:
        prediction = fit.predictions_f[item.case_id]
        residual = prediction - item.coupling_f
        samples = result.training_samples if item.role == TRAINING else result.validation_samples
        samples.add(case_id=item.case_id, width_um=item.width_um, length_um=item.length_um,
                    solver_coupling_ab_f=item.coupling_f, solver_coupling_ba_f=coupling_ba_by_case[item.case_id],
                    predicted_coupling_f=prediction, residual_f=residual)
        if prediction < 0:
            result.diagnostics.append(f"Case '{item.case_id}' has negative predicted coupling")
        if abs(residual) > budget_f:
            result.diagnostics.append(f"Case '{item.case_id}' exceeds the declared residual budget")


def _add_sensitivity(report: RectangleReport, evaluation: QualificationEvaluation,
                     observations: List[RectangleObservation], fit: RectangleFit):
    reference_errors = {sample.case_id: sample.residual_f for sample in report.fit.validation_samples}

    def refit(couplings: Dict[str, float], level: RectangleSensitivity):
        alternate = [replace(item, coupling_f=couplings[item.case_id]) for item in observations]
        alternative_fit = fit_rectangles(alternate)
        diagnostics = []
        if isinstance(level, CalibrationSubstrateSensitivityLevel):
            level.area_capacitance_f_per_um2 = alternative_fit.area_coupling_f_per_um2
            level.area_capacitance_change_f_per_um2 = alternative_fit.area_coupling_f_per_um2 - fit.area_coupling_f_per_um2
            level.perimeter_capacitance_f_per_um = alternative_fit.perimeter_coupling_f_per_um
            level.perimeter_capacitance_change_f_per_um = alternative_fit.perimeter_coupling_f_per_um - fit.perimeter_coupling_f_per_um
            try:
                diagnostics.extend(_substrate_parameter_response(level, alternate, alternative_fit, report.residual_budget_f))
            except CalibrationError as exc:
                diagnostics.append(str(exc))
            if alternative_fit.area_coupling_f_per_um2 <= 0 or alternative_fit.perimeter_coupling_f_per_um < 0:
                diagnostics.append('Refinement fit has nonpositive area or negative perimeter capacitance')
        elif isinstance(level, CalibrationOverlapSensitivityLevel):
            level.area_coupling_f_per_um2 = alternative_fit.area_coupling_f_per_um2
            level.area_coupling_change_f_per_um2 = alternative_fit.area_coupling_f_per_um2 - fit.area_coupling_f_per_um2
        else:
            raise NotImplementedError(f'Refit rectangle sensitivity for {type(level).__name__}')
        training_residuals = []
        for item in alternate:
            prediction = alternative_fit.predictions_f[item.case_id]
            residual = prediction - item.coupling_f
            if item.role == TRAINING:
                training_residuals.append(abs(residual))
                continue
            level.validation_samples.append(sensitivity_sample(
                item.case_id, item.coupling_f, prediction, reference_errors[item.case_id],
            ))
        level.max_abs_training_residual_f = max(training_residuals)
        if diagnostics:
            raise CalibrationError('; '.join(diagnostics))

    add_refinement_sensitivity(
        report.refinement_sensitivity, report.fit.diagnostics, evaluation.report.cases,
        {item.case_id: item.coupling_f for item in observations}, report.solver.name, report.residual_budget_f,
        refit, pair=('A', report.measurement.reference.profile) if isinstance(report, CalibrationSubstrateFitReport) else ('A', 'B'),
    )


def fit_qualified_rectangles(study_path: Path, qualification_path: Path, output_dir: Path, budget_f: float,
                             family: RectangleFitFamily) -> Tuple[Path, RectangleReport]:
    """Fit one rectangle target and write a report without changing technology data.

    Verified evidence that cannot support the fit gives a rejected fit with its diagnostic.
    """
    validate_number(budget_f, 'residual_budget_f', 0)
    validate_output_directory(output_dir)
    qualification_sha256, evaluation = read_verified_qualification(study_path, qualification_path)
    report = build_rectangle_fit(evaluation, qualification_sha256, budget_f, family)
    label = family.name.lower()
    return write_fit_report(output_dir / f'fit-{label}.pb.json', report, qualification_path, qualification_sha256)


def build_rectangle_fit(evaluation: QualificationEvaluation, qualification_sha256: str, budget_f: float,
                        family: RectangleFitFamily) -> RectangleReport:
    """Apply the rectangle fit contract to an already verified qualification."""
    validate_number(budget_f, 'residual_budget_f', 0)
    match family:
        case RectangleFitFamily.OVERLAP:
            report_type = CalibrationOverlapFitReport
        case RectangleFitFamily.SUBSTRATE:
            report_type = CalibrationSubstrateFitReport
        case _:
            raise NotImplementedError(f'Rectangle fit for {family}')
    report = report_type(
        schema_version=1, kpex_version=__version__, study_sha256=evaluation.report.study_sha256,
        qualification_sha256=qualification_sha256, residual_budget_f=budget_f,
    )
    for case in evaluation.report.cases:
        report.case_technologies[case.case_id].CopyFrom(case.technology)
    try:
        observations, coupling_ba_by_case = _plate_observations(report, evaluation)
        fit = fit_rectangles(observations)
    except CalibrationError as exc:
        report.fit.status = report.fit.REJECTED
        report.fit.diagnostics.append(str(exc))
    else:
        _record_fit(report.fit, observations, coupling_ba_by_case, fit, budget_f)
        _add_sensitivity(report, evaluation, observations, fit)
        report.fit.status = (report.fit.REJECTED if report.fit.diagnostics
                             else report.fit.ACCEPTED)
    return report
