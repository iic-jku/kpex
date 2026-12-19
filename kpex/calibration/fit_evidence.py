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
"""Qualification evidence shared by the capacitance fitters."""

from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import math
from pathlib import Path
from typing import (
    Callable, Dict, Iterable, Iterator, MutableSequence, Optional, Sequence, Tuple, Union, TYPE_CHECKING,
)

from ..common.artifacts import read_message, sha256_file
from .backend import qualification_backend
from .qualification import QualificationEvaluation, charge_rows, evaluate_qualification
from .validation import CalibrationError
from kpex_protobuf.kpex.calibration.fit_pb2 import CalibrationFitRefinementCoverage as Coverage
from kpex_protobuf.kpex.calibration.qualification_pb2 import (
    CalibrationQualificationCaseResult, CalibrationQualificationReport, CalibrationQualificationStatus as Status,
    CalibrationRefinementAxis as Axis, CalibrationRefinementLevel, CalibrationRefinementResult,
)
from kpex_protobuf.kpex.result.capacitance_matrix_pb2 import MaxwellCapacitanceMatrix as Matrix

if TYPE_CHECKING:
    from google.protobuf.internal.containers import RepeatedCompositeFieldContainer
    from google.protobuf.message import Message
    from kpex_protobuf.kpex.pex25d.pex25d_units_pb2 import Units


def validation_coordinates(values: Sequence[str], label: str, *, positive: bool = False) -> Tuple[Fraction, ...]:
    """Parse exact physical holdouts before reading potentially expensive evidence."""
    try:
        decimals = [Decimal(value) for value in values]
        if not decimals or any(not value.is_finite() or (positive and value <= 0)
                               or abs(value.as_tuple().exponent) > 308 for value in decimals):
            raise ValueError('outside finite range')
        exact = tuple(Fraction(value) for value in decimals)
        floating = [float(value) for value in exact]
        if (any(not math.isfinite(value) or (positive and value <= 0) for value in floating)
                or len(set(floating)) != len(exact)):
            raise ValueError('duplicate values or outside distinct floating-point range')
        return tuple(sorted(exact))
    except (InvalidOperation, ValueError, OverflowError) as exc:
        sign = 'positive ' if positive else ''
        raise CalibrationError(f'{label} must be distinct finite {sign}decimals in micrometers') from exc


def micrometers(grid_count: Union[int, Fraction], units: 'Units') -> Fraction:
    """Convert exactly from the grid units of a calibration preparation, which uses micrometers."""
    return grid_count * Fraction(units.grid_numerator, units.grid_denominator)


def qualified_couplings(case: CalibrationQualificationCaseResult) -> Tuple[float, float]:
    """Return the A/B and B/A coupling without changing the charge convention."""
    if case.status != Status.STABILIZED:
        raise CalibrationError(f"Case '{case.case_id}' is {Status.Name(case.status)}. "
                               'Fit requires all cases to be numerically stabilized')
    matrix = case.reference_matrix
    order = list(matrix.conductor_ids)
    if matrix.conductor_selection != Matrix.GROUNDED_PRINCIPAL_SUBMATRIX or sorted(order) != ['A', 'B']:
        raise CalibrationError(f"Case '{case.case_id}' requires a grounded A/B Maxwell matrix")
    if any({entry.charge_conductor_id, entry.excitation_conductor_id} == {'A', 'B'}
           for entry in case.unresolved_entries):
        raise CalibrationError(f"Case '{case.case_id}' A/B coupling is below qualification resolution")
    capacitance = charge_rows(matrix)
    a, b = order.index('A'), order.index('B')
    return -float(capacitance[a, b]), -float(capacitance[b, a])


def qualified_substrate_couplings(case: CalibrationQualificationCaseResult) -> Tuple[float, float]:
    """Use explicitly qualified native A/substrate entries, never the grounded diagonal."""
    if case.status != Status.STABILIZED:
        raise CalibrationError(f"Case '{case.case_id}' is {Status.Name(case.status)}. "
                               'Fit requires all cases to be numerically stabilized')
    reference = case.pattern.measurement.reference.profile
    pair = ('A', reference)
    matrix = case.reference_native_matrix
    order = list(matrix.conductor_ids)
    if (not reference or reference == 'A' or matrix.conductor_selection != Matrix.ALL_CONDUCTORS
            or sorted(order) != sorted(pair)):
        raise CalibrationError(f"Case '{case.case_id}' requires explicitly qualified native A/{reference} coupling")
    if any({entry.charge_conductor_id, entry.excitation_conductor_id} == set(pair)
           for entry in case.unresolved_entries):
        raise CalibrationError(f"Case '{case.case_id}' A/{reference} coupling is below qualification resolution")
    # The native matrix is stored only when explicitly selected. Check both directions
    # in every recorded change as well: a stable diagonal is insufficient evidence.
    directions = {pair, tuple(reversed(pair))}
    for refinement in case.refinements:
        for change in refinement.changes:
            entries = {(entry.entry.charge_conductor_id, entry.entry.excitation_conductor_id)
                       for entry in change.entries if entry.entry.derivation == case.primary_derivation}
            if not directions <= entries:
                raise CalibrationError(f"Case '{case.case_id}' lacks explicit A/{reference} refinement evidence")
    values = charge_rows(matrix)
    a, substrate = order.index('A'), order.index(reference)
    return -float(values[a, substrate]), -float(values[substrate, a])


def _ignore_eigensolver_roundoff(report: CalibrationQualificationReport):
    # Eigensolver output can differ across platforms even when the matrices and
    # every qualification decision are identical. The fit uses the recomputed
    # classification. Preserve violation checks and compare the actual matrices.
    for case in report.cases:
        diagnostics = [*case.reference_diagnostics,
                       *(diagnostic for refinement in case.refinements for level in refinement.levels
                         for diagnostic in level.matrix_diagnostics)]
        for diagnostic in diagnostics:
            if not math.isfinite(diagnostic.minimum_energy_eigenvalue_f):
                raise CalibrationError('Qualification report contains a nonfinite energy diagnostic')
            diagnostic.ClearField('minimum_energy_eigenvalue_f')


def _setting(axis: int, level: CalibrationRefinementLevel, units: 'Units') -> Fraction:
    # Qualification records the domain margin in the grid units of each case.
    # Fits compare it in micrometers, so equal margins agree across grids.
    value = Fraction(level.parameter_value)
    match axis:
        case Axis.DOMAIN_MARGIN:
            return micrometers(value, units)
        case (Axis.LINEAR_SOLVER_TOLERANCE | Axis.INITIAL_MESH_MAX_AREA | Axis.INITIAL_MESH_SIZE
              | Axis.ADAPTIVE_MESH_REFINEMENT | Axis.EXTERIOR_PADDING):
            return value
        case _:
            raise NotImplementedError(f'Fit setting of refinement axis {axis}')


def recent_couplings(refinement: CalibrationRefinementResult, reference_f: float, units: 'Units',
                     pair: Tuple[str, str], derivation: int
                     ) -> Dict[Fraction, float]:
    couplings = {}
    value_f = reference_f
    for level, step in zip(reversed(refinement.levels[-3:-1]), reversed(refinement.changes[-2:])):
        # The qualification deltas are in charge-row convention. Coupling is
        # minus the selected matrix entry, so walking backward adds its signed change.
        value_f += next(entry.signed_delta_f for entry in step.entries
                        if entry.entry.derivation == derivation
                        and (entry.entry.charge_conductor_id, entry.entry.excitation_conductor_id) == pair)
        couplings[_setting(refinement.axis, level, units)] = value_f
    return couplings


@dataclass(frozen=True)
class RefinementSettings:
    """Coverage and shared settings for a single axis in one fit.

    Settings are exact, with DOMAIN_MARGIN in micrometers.
    """

    axis: int
    coverage: int
    missing_case_ids: Tuple[str, ...]
    required: bool
    reference_parameter_value: Optional[Fraction] = None
    parameter_values: Tuple[Fraction, ...] = ()
    case_couplings: Dict[str, Dict[Fraction, float]] = field(default_factory=dict)
    diagnostic: str = ''

    @property
    def rejects_fit(self) -> bool:
        # Incomplete optional coverage is informational. Complete coverage still
        # has to supply the shared settings needed to evaluate sensitivity.
        return bool(self.diagnostic) and (self.required or self.coverage == Coverage.COMPLETE)


def refinement_settings(cases: Sequence[CalibrationQualificationCaseResult],
                        reference_couplings: Dict[str, float], solver_name: str,
                        pair: Tuple[str, str] = ('A', 'B')) -> Iterator[RefinementSettings]:
    """Describe every supported axis, using only the cases in this fit."""
    backend = qualification_backend(solver_name)
    supported = backend.supported_refinement_axes()
    required = backend.required_refinement_axes()
    if not cases:
        raise CalibrationError('Refinement sensitivity requires at least one case')
    for case in cases:
        if any(ref.axis not in supported for ref in case.refinements):
            raise CalibrationError(f"Case '{case.case_id}' contains an unsupported refinement axis")
    for axis in supported:
        refinements = {case.case_id: next((ref for ref in case.refinements if ref.axis == axis), None)
                       for case in cases}
        missing = tuple(case_id for case_id, ref in refinements.items() if ref is None)
        if missing:
            coverage = Coverage.NOT_PROVIDED if len(missing) == len(cases) else Coverage.PARTIAL
            yield RefinementSettings(axis, coverage, missing, axis in required,
                                     diagnostic='Sensitivity not evaluated: refinement evidence is missing for '
                                                + ', '.join(missing))
            continue
        couplings = {case.case_id: recent_couplings(refinements[case.case_id], reference_couplings[case.case_id],
                                                    case.units, pair, case.primary_derivation)
                     for case in cases}
        common = set.intersection(*(set(values) for values in couplings.values()))
        diagnostic = ('Fewer than two recent refinement settings are shared by every case' if len(common) < 2 else '')
        # Preserve recorded coarse-to-fine order; another backend's refinement
        # parameter need not decrease numerically.
        first, units = refinements[cases[0].case_id], cases[0].units
        ordered = tuple(value for value in (_setting(axis, level, units) for level in first.levels[-3:-1])
                        if value in common)
        yield RefinementSettings(axis, Coverage.COMPLETE, (), axis in required,
                                 _setting(axis, first.levels[-1], units), ordered, couplings, diagnostic)


def read_verified_qualification(study_path: Path, qualification_path: Path
                                ) -> Tuple[str, QualificationEvaluation]:
    """Recompute qualification and verify its saved report against the evidence."""
    qualification_sha256 = sha256_file(qualification_path)
    saved = read_message(qualification_path, CalibrationQualificationReport())
    evaluation = evaluate_qualification(study_path)
    if saved.qualification_method_version != evaluation.report.qualification_method_version:
        raise CalibrationError('Qualification method changed; rerun kpex calibrate qualify on the saved study '
                               'before fitting. Existing solver runs can be reused without solving again')
    # A package version change alone does not invalidate evidence produced by the same method.
    evaluation.report.kpex_version = saved.kpex_version
    _ignore_eigensolver_roundoff(saved)
    _ignore_eigensolver_roundoff(evaluation.report)
    if not saved.kpex_version or saved != evaluation.report:
        raise CalibrationError('Qualification report differs from the recomputed study and solver evidence')

    return qualification_sha256, evaluation


def refinement_residual_violation(max_abs_training_residual_f: float, validation_residuals_f: Iterable[float],
                                  budget_f: float) -> Optional[str]:
    maximum_f = max(max_abs_training_residual_f, max(abs(value) for value in validation_residuals_f))
    if maximum_f > budget_f:
        return f'Maximum absolute residual {maximum_f:.6g} F exceeds the declared budget {budget_f:.6g} F'
    return None


def add_refinement_sensitivity(sensitivities: 'RepeatedCompositeFieldContainer[Message]',
                               diagnostics: MutableSequence[str],
                               cases: Sequence[CalibrationQualificationCaseResult],
                               reference_couplings: Dict[str, float], solver_name: str, budget_f: float,
                               refit: Callable[[Dict[str, float], 'Message'], None],
                               pair: Tuple[str, str] = ('A', 'B')):
    """Refit at the recent refinement settings shared by all cases and check the residual budget.

    ``refit`` fits the couplings at one setting, keyed by case ID, and records the
    result in the given level of the fit's report, including the maximum absolute
    training residual and the residual of each validation sample. It raises a
    ``CalibrationError`` when the fit fails. Any samples already recorded by the
    model-specific refit are retained alongside the diagnostic.
    """
    for settings in refinement_settings(cases, reference_couplings, solver_name, pair):
        name = Axis.Name(settings.axis)
        sensitivity = sensitivities.add(axis=settings.axis, coverage=settings.coverage,
                                        missing_case_ids=settings.missing_case_ids, diagnostic=settings.diagnostic)
        if settings.rejects_fit:
            diagnostics.append(f'{name}: {settings.diagnostic}')
        if settings.reference_parameter_value is not None:
            sensitivity.reference_parameter_value = float(settings.reference_parameter_value)
        for value in settings.parameter_values:
            level = sensitivity.levels.add(parameter_value=float(value))
            try:
                refit({case_id: couplings[value] for case_id, couplings in settings.case_couplings.items()}, level)
            except CalibrationError as exc:
                level.diagnostic = str(exc)
            else:
                level.diagnostic = refinement_residual_violation(
                    level.max_abs_training_residual_f, (sample.residual_f for sample in level.validation_samples),
                    budget_f,
                ) or ''
            if level.diagnostic:
                diagnostics.append(f'{name} at {level.parameter_value:g}: {level.diagnostic}')
