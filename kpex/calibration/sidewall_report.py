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

"""Fit one sidewall target from verified, numerically qualified length/gap studies."""

from dataclasses import replace
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import math
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from .artifacts import sha256_file, validate_output_directory, write_message
from .fit_evidence import add_refinement_sensitivity, micrometers, qualified_couplings, read_verified_qualification
from .qualification import QualificationEvaluation
from .sidewall_fit import SidewallFit, SidewallObservation, fit_sidewall_series
from .validation import CalibrationError
from ..pex25d.writer import format_exact
from ..rcx25.c.capacitance_integrals import sidewall_separation
from ..version import __version__
from kpex_protobuf.kpex.calibration.patterns_pb2 import PARALLEL_WIRES, TRAINING, VALIDATION
from kpex_protobuf.kpex.calibration.targets_pb2 import CalibrationTarget, SidewallTarget
from kpex_protobuf.kpex.calibration.sidewall_fit_pb2 import (
    CalibrationSidewallFitReport,
    CalibrationSidewallFitResult,
    CalibrationSidewallSensitivityLevel,
)


def validation_gaps(values: Sequence[str]) -> Tuple[Fraction, ...]:
    try:
        decimals = [Decimal(value) for value in values]
        if not decimals or any(
            not value.is_finite() or value <= 0 or abs(value.as_tuple().exponent) > 308 for value in decimals
        ):
            raise ValueError('outside positive finite range')
        gaps = tuple(Fraction(value) for value in decimals)
        floating = [float(value) for value in gaps]
        if any(not math.isfinite(value) or value <= 0 for value in floating) or len(set(floating)) != len(gaps):
            raise ValueError('duplicate gaps or outside distinct floating-point range')
        return tuple(sorted(gaps))
    except (InvalidOperation, ValueError, OverflowError) as exc:
        raise CalibrationError('Validation gaps must be distinct finite positive decimals in micrometers') from exc


def _observations(
    report: CalibrationSidewallFitReport, evaluation: QualificationEvaluation
) -> Tuple[List[SidewallObservation], Dict[str, float], Dict[float, str]]:
    observations, reverse, exact_gaps = [], {}, {}
    identities = set()
    for case in evaluation.report.cases:
        reference = evaluation.references[case.case_id]
        pattern, run = reference.pattern, reference.run
        if pattern.family != PARALLEL_WIRES or len(pattern.target_ids) != 1:
            raise CalibrationError(f"Case '{case.case_id}' needs parallel wires and one sidewall target")
        target = next(item for item in run.preparation.targets if item.id == pattern.target_ids[0])
        if (
            not target.HasField('sidewall')
            or set(target.sidewall.parameters) != {SidewallTarget.COEFFICIENT, SidewallTarget.OFFSET}
            or list(pattern.layers) != [target.sidewall.layer.process_profile] * 2
        ):
            raise CalibrationError('Sidewall fitting requires a matching target declaring COEFFICIENT and OFFSET')
        # Parameter order is not part of a target's physical identity.
        canonical_target = CalibrationTarget()
        canonical_target.CopyFrom(target)
        del canonical_target.sidewall.parameters[:]
        canonical_target.sidewall.parameters.extend(sorted(target.sidewall.parameters))
        width = micrometers(pattern.dimensions_grid.width, run.preparation.units)
        gap = micrometers(pattern.dimensions_grid.gap, run.preparation.units)
        gap_float = float(gap)
        gap_text = format_exact(gap)
        if gap_float <= 0 or not math.isfinite(gap_float) or exact_gaps.setdefault(gap_float, gap_text) != gap_text:
            raise CalibrationError('Distinct physical gaps cannot be represented in the fitting numeric range')
        if gap > Fraction(str(run.preparation.technology_side_halo_um)):
            raise CalibrationError(f"Case '{case.case_id}' gap exceeds the technology side halo")
        options = run.manifest.options
        identities.add(
            (
                canonical_target.SerializeToString(deterministic=True),
                case.technology.physical_stack_sha256,
                width,
                pattern.measurement.SerializeToString(deterministic=True),
                run.manifest.solver.SerializeToString(deterministic=True),
                options.threads_per_job,
                options.solver_controls.SerializeToString(deterministic=True),
                micrometers(run.preparation.domain_margin_grid, run.preparation.units),
                run.preparation.technology_side_halo_um,
                run.preparation.fringe_scale_mode,
            )
        )
        if len(identities) > 1:
            raise CalibrationError(
                'Cases do not share the sidewall target, width, physical stack or reference settings'
            )
        report.target.CopyFrom(canonical_target)
        report.physical_stack_sha256 = case.technology.physical_stack_sha256
        report.width_um = format_exact(width)
        report.solver.CopyFrom(run.manifest.solver)
        report.technology_side_halo_um = run.preparation.technology_side_halo_um
        report.fringe_scale_mode = run.preparation.fringe_scale_mode
        forward, reverse[case.case_id] = qualified_couplings(case)
        observations.append(
            SidewallObservation(
                case.case_id,
                pattern.role,
                gap_float,
                float(micrometers(pattern.dimensions_grid.length, run.preparation.units)),
                forward,
            )
        )
    return observations, reverse, exact_gaps


def _record(
    result: CalibrationSidewallFitResult,
    fit: SidewallFit,
    observations: Sequence[SidewallObservation],
    reverse: Dict[str, float],
    exact_gaps: Dict[float, str],
):
    result.coefficient_f = fit.coefficient_f
    result.separation_offset_um = fit.separation_offset_um
    result.condition_number = fit.condition_number
    result.diagnostics.extend(fit.diagnostics)
    gap_roles = {gap.gap_um: gap.role for gap in fit.gaps}
    for gap in fit.gaps:
        slope = fit.coefficient_f / sidewall_separation(gap.gap_um, fit.separation_offset_um)
        result.gaps.add(
            gap_um=exact_gaps[gap.gap_um],
            role=gap.role,
            distributed_coupling_f_per_um=gap.distributed_coupling_f_per_um,
            predicted_distributed_coupling_f_per_um=slope,
            end_correction_f=gap.end_correction_f,
            evaluation_length_um=gap.evaluation_length_um,
            distributed_coupling_error_f=(slope - gap.distributed_coupling_f_per_um) * gap.evaluation_length_um,
            length_fit_condition_number=gap.condition_number,
        )
    for item in observations:
        role = gap_roles[item.gap_um]
        samples = result.training_samples if item.role == TRAINING and role == TRAINING else result.validation_samples
        predicted = fit.predictions_f[item.case_id]
        samples.add(
            case_id=item.case_id,
            gap_um=exact_gaps[item.gap_um],
            length_um=item.length_um,
            length_role=item.role,
            gap_role=role,
            solver_coupling_f=item.coupling_f,
            reverse_solver_coupling_f=reverse[item.case_id],
            predicted_coupling_f=predicted,
            residual_f=predicted - item.coupling_f,
        )


def fit_qualified_sidewall(
    study_path: Path, qualification_path: Path, output_dir: Path, budget_f: float, validation_gaps_um: Sequence[str]
) -> Tuple[Path, CalibrationSidewallFitReport]:
    if not math.isfinite(budget_f) or budget_f <= 0:
        raise CalibrationError('The residual budget must be finite and positive')
    gaps = validation_gaps(validation_gaps_um)
    validate_output_directory(output_dir)
    qualification_sha256, evaluation = read_verified_qualification(study_path, qualification_path)
    report = CalibrationSidewallFitReport(
        schema_version=1,
        kpex_version=__version__,
        study_sha256=evaluation.report.study_sha256,
        qualification_sha256=qualification_sha256,
        residual_budget_f=budget_f,
        validation_gaps_um=[format_exact(gap) for gap in gaps],
    )
    for case in evaluation.report.cases:
        report.case_technologies[case.case_id].CopyFrom(case.technology)
    try:
        observations, reverse, exact_gaps = _observations(report, evaluation)
        if not set(report.validation_gaps_um).issubset(exact_gaps.values()):
            raise CalibrationError('A declared validation gap is absent from the physical study dimensions')
        float_gaps = [float(gap) for gap in gaps]
        fit = fit_sidewall_series(observations, float_gaps, budget_f)
    except CalibrationError as exc:
        report.fit.diagnostics.append(str(exc))
    else:
        _record(report.fit, fit, observations, reverse, exact_gaps)

        reference_errors = {item.case_id: item.residual_f for item in report.fit.validation_samples}

        def refit(couplings: Dict[str, float], level: CalibrationSidewallSensitivityLevel):
            alternate = [replace(item, coupling_f=couplings[item.case_id]) for item in observations]
            fit = fit_sidewall_series(alternate, float_gaps, budget_f)
            if fit.diagnostics:
                raise CalibrationError('; '.join(fit.diagnostics))
            result = CalibrationSidewallFitResult()
            _record(result, fit, alternate, reverse, exact_gaps)
            level.coefficient_f = fit.coefficient_f
            level.separation_offset_um = fit.separation_offset_um
            level.max_abs_training_residual_f = max(abs(item.residual_f) for item in result.training_samples)
            for item in result.validation_samples:
                level.validation_samples.add(
                    case_id=item.case_id,
                    solver_coupling_f=item.solver_coupling_f,
                    predicted_coupling_f=item.predicted_coupling_f,
                    residual_f=item.residual_f,
                    residual_change_f=item.residual_f - reference_errors[item.case_id],
                )

        add_refinement_sensitivity(
            report.refinement_sensitivity,
            report.fit.diagnostics,
            evaluation.report.cases,
            {item.case_id: item.coupling_f for item in observations},
            report.solver.name,
            budget_f,
            refit,
        )
    report.fit.status = (
        CalibrationSidewallFitResult.REJECTED if report.fit.diagnostics else CalibrationSidewallFitResult.ACCEPTED
    )
    if sha256_file(qualification_path) != qualification_sha256:
        raise CalibrationError('Qualification report changed during fitting')
    output_dir.mkdir()
    try:
        return write_message(output_dir / 'fit-sidewall.pb.json', report), report
    except CalibrationError:
        try:
            output_dir.rmdir()
        except OSError:
            pass
        raise
