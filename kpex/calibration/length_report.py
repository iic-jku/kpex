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
"""Bind finite-length fits to independently verified solver evidence."""

from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

from .artifacts import sha256_file, validate_output_directory, write_message
from .fit_evidence import add_refinement_sensitivity, micrometers, qualified_couplings, read_verified_qualification
from .length_fit import LengthFitPolicy, LengthObservation, fit_length_series
from .qualification_evidence import QualificationMeasurement
from .validation import CalibrationError
from ..pex25d.writer import format_exact
from ..version import __version__

from kpex_protobuf.kpex.calibration.length_fit_pb2 import (
    CalibrationLengthFitReport, CalibrationLengthFitResult, CalibrationLengthSensitivityLevel,
    CalibrationLengthSeries,
)
from kpex_protobuf.kpex.calibration.patterns_pb2 import PARALLEL_PLATES, PARALLEL_WIRES
from kpex_protobuf.kpex.calibration.qualification_pb2 import CalibrationQualificationCaseResult
from kpex_protobuf.kpex.calibration.coefficients_pb2 import CalibrationTarget


def _series(reference: QualificationMeasurement) -> CalibrationLengthSeries:
    # Canonical exact decimals: equal serialized series have the same dimensions in micrometers.
    pattern = reference.pattern
    units = reference.run.preparation.units
    return CalibrationLengthSeries(
        physical_stack_sha256=reference.run.preparation.technology.physical_stack_sha256,
        pattern_family=pattern.family, layers=pattern.layers,
        width_um=format_exact(micrometers(pattern.dimensions_grid.width, units)),
        gap_um=format_exact(micrometers(pattern.dimensions_grid.gap, units)),
        measurement=pattern.measurement, solver=reference.run.manifest.solver,
    )


def _bound_targets(references: Iterable[QualificationMeasurement]) -> List[CalibrationTarget]:
    # A binding selects the table row a result is for, not what is measured.
    # Report each distinct target once, including different targets with one ID.
    bound: Dict[bytes, CalibrationTarget] = {}
    for reference in references:
        targets = {target.id: target for target in reference.run.preparation.targets}
        for name in reference.pattern.target_ids:
            bound.setdefault(targets[name].SerializeToString(deterministic=True), targets[name])
    return [bound[key] for key in sorted(bound, key=lambda key: (bound[key].id, key))]


def _observation(case: CalibrationQualificationCaseResult) -> Tuple[LengthObservation, float]:
    coupling_ab_f, coupling_ba_f = qualified_couplings(case)
    length_um = float(micrometers(case.pattern.dimensions_grid.length, case.units))
    observation = LengthObservation(case.case_id, case.pattern.role, length_um, coupling_ab_f)
    return observation, coupling_ba_f


def _add_refinement_sensitivity(
    result: CalibrationLengthFitResult, observations: List[LengthObservation],
    cases: Dict[str, CalibrationQualificationCaseResult],
    policy: LengthFitPolicy,
):
    reference_residuals = {item.case_id: item.residual_f for item in result.validation_samples}

    def refit(couplings: Dict[str, float], level: CalibrationLengthSensitivityLevel):
        fit = fit_length_series([replace(item, solver_coupling_f=couplings[item.case_id]) for item in observations],
                                policy)
        level.max_abs_training_residual_f = fit.max_abs_training_residual_f
        for item in fit.validation_samples:
            level.validation_samples.add(
                case_id=item.case_id, solver_coupling_ab_f=item.solver_coupling_f,
                predicted_coupling_f=item.predicted_coupling_f, residual_f=item.residual_f,
                residual_change_f=item.residual_f - reference_residuals[item.case_id],
            )

    add_refinement_sensitivity(
        result.refinement_sensitivity, result.diagnostics, [cases[item.case_id] for item in observations],
        {item.case_id: item.solver_coupling_f for item in observations}, result.series.solver.name,
        policy.residual_budget_f, refit,
    )


def fit_qualified_lengths(study_path: Path, qualification_path: Path, output_dir: Path, policy: LengthFitPolicy
                          ) -> Tuple[Path, CalibrationLengthFitReport]:
    """Recompute qualification before accepting its measurements for fitting."""
    validate_output_directory(output_dir)
    qualification_sha256, evaluation = read_verified_qualification(study_path, qualification_path)

    report = CalibrationLengthFitReport(
        schema_version=1, kpex_version=__version__, study_sha256=evaluation.report.study_sha256,
        qualification_sha256=qualification_sha256,
        residual_budget_f=policy.residual_budget_f,
        max_condition_number=policy.max_condition_number,
    )
    series_by_key: Dict[bytes, CalibrationLengthSeries] = {}
    grouped_cases: Dict[bytes, List[CalibrationQualificationCaseResult]] = defaultdict(list)
    cases = {case.case_id: case for case in evaluation.report.cases}
    for case in evaluation.report.cases:
        series = _series(evaluation.references[case.case_id])
        key = series.SerializeToString(deterministic=True)
        series_by_key.setdefault(key, series)
        grouped_cases[key].append(case)

    for key, series in series_by_key.items():
        members = grouped_cases[key]
        series.targets.extend(_bound_targets(evaluation.references[case.case_id] for case in members))
        result = report.fits.add(series=series, case_ids=[case.case_id for case in members])
        for case in members:
            result.case_technologies[case.case_id].CopyFrom(case.technology)
        observations, coupling_ba_by_case = [], {}
        try:
            if series.pattern_family not in (PARALLEL_PLATES, PARALLEL_WIRES):
                raise CalibrationError('A length fit requires parallel plates or parallel wires')
            target_ids = [target.id for target in series.targets]
            ambiguous = sorted({name for name in target_ids if target_ids.count(name) > 1})
            if ambiguous:
                raise CalibrationError('The cases bind different targets with the same ID: ' + ', '.join(ambiguous))
            settings = set()
            for case in members:
                run = evaluation.references[case.case_id].run
                options = run.manifest.options
                settings.add((micrometers(run.preparation.domain_margin_grid, run.preparation.units),
                              options.threads_per_job, options.solver_controls.SerializeToString(deterministic=True)))
                observation, coupling_ba_by_case[case.case_id] = _observation(case)
                observations.append(observation)
            if len(settings) != 1:
                raise CalibrationError('The cases use different reference numerical settings')
            fit = fit_length_series(observations, policy)
        except CalibrationError as exc:
            result.status = CalibrationLengthFitResult.REJECTED
            result.diagnostics.append(str(exc))
            continue

        result.distributed_coupling_f_per_um = fit.distributed_coupling_f_per_um
        result.end_correction_f = fit.end_correction_f
        result.condition_number = fit.condition_number
        result.zero_slope_constraint_active = fit.zero_slope_constraint_active
        result.validation_extends_training_range = fit.validation_extends_training_range
        result.diagnostics.extend(fit.diagnostics)
        for fitted_samples, samples in ((fit.training_samples, result.training_samples),
                                      (fit.validation_samples, result.validation_samples)):
            for item in fitted_samples:
                samples.add(
                    case_id=item.case_id, length_um=item.length_um, solver_coupling_ab_f=item.solver_coupling_f,
                    solver_coupling_ba_f=coupling_ba_by_case[item.case_id],
                    predicted_coupling_f=item.predicted_coupling_f, residual_f=item.residual_f,
                )
        _add_refinement_sensitivity(result, observations, cases, policy)
        result.status = (CalibrationLengthFitResult.REJECTED if result.diagnostics
                         else CalibrationLengthFitResult.ACCEPTED)
    if sha256_file(qualification_path) != qualification_sha256:
        raise CalibrationError('Qualification report changed during fitting')
    output_dir.mkdir()
    try:
        return write_message(output_dir / 'fit-length.pb.json', report), report
    except CalibrationError:
        try:
            output_dir.rmdir()
        except OSError:
            pass
        raise
