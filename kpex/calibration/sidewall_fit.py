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

"""Fit the bounded sidewall separation model after finite-length separation."""

from dataclasses import dataclass
import math
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize_scalar

from .fit_sensitivity import parameter_response
from .length_fit import LengthFitPolicy, LengthObservation, fit_length_series
from .validation import CalibrationError
from ..rcx25.c.capacitance_integrals import sidewall_separation
from kpex_protobuf.kpex.calibration.patterns_pb2 import TRAINING, VALIDATION


@dataclass(frozen=True)
class SidewallObservation:
    case_id: str
    role: int  # Length role. Entire held-out gaps are selected separately.
    gap_um: float
    length_um: float
    coupling_f: float


@dataclass(frozen=True)
class SidewallGapFit:
    gap_um: float
    role: int  # Gap role, independent of each observation's length role.
    distributed_coupling_f_per_um: float
    end_correction_f: float
    condition_number: float
    evaluation_length_um: float
    weighting_length_um: float  # Longest training length; held-out geometry does not choose weights.
    slope_response_f_per_um: float


@dataclass(frozen=True)
class SidewallFit:
    coefficient_f: float  # Full facing-edge pair numerator, not one directed half.
    separation_offset_um: float
    condition_number: float
    gaps: Tuple[SidewallGapFit, ...]
    predictions_f: Dict[str, float]
    diagnostics: Tuple[str, ...]


def _coefficient_fit(training: Sequence[SidewallGapFit], budget_f: float
                     ) -> Tuple[float, float, float, Tuple[str, ...]]:
    # Eliminate the linear amplitude at each trial offset (variable projection):
    # Golub and Pereyra, SIAM J. Numer. Anal. 10 (1973), doi:10.1137/0710036.
    # t = 1/(1+offset/max_gap) compactifies the identifiable offset range to (0,2).
    # t=0 is the infinite-offset limit; t=2 clamps every gap and loses offset identity.
    gap_scale = max(item.gap_um for item in training)
    coupling_scale = max(item.distributed_coupling_f_per_um for item in training)
    length_scale = max(item.weighting_length_um for item in training)
    x = np.array([item.gap_um / gap_scale for item in training])
    y = np.array([item.distributed_coupling_f_per_um / coupling_scale for item in training])
    weights = np.array([item.weighting_length_um / length_scale for item in training])
    if np.any(x == 0) or np.any(y == 0) or np.any(weights == 0):
        raise CalibrationError('Sidewall data underflows normalized fitting coordinates')

    def objective(t: float) -> Tuple[float, float]:
        shape = 1 / np.maximum(1 + (x - 1) * t, x * t / 2)
        column = shape * weights
        amplitude = float(np.dot(column, y * weights) / np.dot(column, column))
        residual = (amplitude * shape - y) * weights
        return float(np.dot(residual, residual)), amplitude

    # Search each smooth interval separately, retaining the nonsmooth boundaries.
    # Subdivisions also supply independent starts; no initial PDK coefficient is used.
    boundaries = sorted({0.0, 2.0, *(float(1 / (1 - value / 2)) for value in x)})
    candidates = [(objective(value)[0], value) for value in boundaries]
    for first, last in zip(boundaries, boundaries[1:]):
        for low, high in zip(np.linspace(first, last, 9)[:-1], np.linspace(first, last, 9)[1:]):
            result = minimize_scalar(
                lambda t: objective(t)[0],
                bounds=(low, high),
                method='bounded',
                options={'xatol': 1e-14, 'maxiter': 200},
            )
            if not result.success or not math.isfinite(result.fun):
                raise CalibrationError('Sidewall offset optimization did not converge')
            candidates.append((float(result.fun), float(result.x)))
    minimum, t = min(candidates)
    roundoff = (32 * np.finfo(float).eps * max(1.0, float(np.linalg.norm(y * weights)))) ** 2
    if min(objective(0.0)[0], objective(2.0)[0]) <= minimum + roundoff or t <= 1e-10 or t >= 2 - 1e-10:
        raise CalibrationError('Sidewall coefficient and offset are not identifiable at the offset boundary')
    amplitude = objective(t)[1]
    coefficient = amplitude * coupling_scale * gap_scale / t
    offset = gap_scale * (1 / t - 1)
    if not math.isfinite(coefficient) or coefficient <= 0 or not math.isfinite(offset):
        raise CalibrationError('Sidewall coefficients exceed the positive finite fitting range')

    diagnostics = []
    # A locally well-conditioned minimum can coexist with a very different
    # clamped or infinite-offset fit. Compare both limiting models with the
    # candidate in capacitance units, on training gaps and lengths only.
    fitted = coefficient / (gap_scale * np.maximum(x + offset / gap_scale, x / 2))
    for endpoint, name in ((0.0, 'infinite-offset'), (2.0, 'fully clamped')):
        endpoint_amplitude = objective(endpoint)[1]
        alternative = endpoint_amplitude * coupling_scale / np.maximum(1 + (x - 1) * endpoint, x * endpoint / 2)
        largest_change = float(np.max(np.abs(alternative - fitted) * weights * length_scale))
        if largest_change <= budget_f:
            diagnostics.append(
                f'Sidewall coefficient and offset are not identifiable at the declared fit budget: '
                f'the {name} limit changes training predictions by at most {largest_change:.6g} F'
            )

    # A dimensionless, column-normalized local sensitivity matrix. At a clamp
    # boundary check both one-sided derivatives; never infer offset information
    # from a fully clamped experiment.
    denominator = np.array([sidewall_separation(item.gap_um, offset) / gap_scale for item in training])
    boundary = np.isclose(x + offset / gap_scale, x / 2, rtol=0, atol=1e-10)
    conditions = []
    for include_boundary in (False, True):
        active = (x + offset / gap_scale > x / 2) & ~boundary
        if include_boundary:
            active |= boundary
        design = np.column_stack((1 / denominator, -active.astype(float) / denominator**2)) * weights[:, None]
        norms = np.linalg.norm(design, axis=0)
        if np.any(norms == 0):
            raise CalibrationError('Sidewall offset is not identifiable from clamped gaps')
        singular = np.linalg.svd(design / norms, compute_uv=False)
        condition = float(singular[0] / singular[-1]) if singular[-1] > 0 else math.inf
        if not math.isfinite(condition) or condition > 1e8:
            raise CalibrationError(f'Sidewall coefficient and offset are not identifiable (condition {condition:g})')
        conditions.append(condition)
        bounds = np.array([item.slope_response_f_per_um for item in training]) * weights
        response = parameter_response(design, bounds)
        coefficient_response = float(response[0]) * gap_scale
        # Column two omits K/gap_scale; restore the offset's physical units.
        offset_response = float(response[1]) * gap_scale * gap_scale / coefficient
        if coefficient_response >= coefficient or offset_response >= offset + gap_scale / 2:
            diagnostic = ('Sidewall coefficient or offset is unresolved at the declared fit budget: '
                          'bounded training changes reach zero coefficient or the fully clamped offset')
            if diagnostic not in diagnostics:
                diagnostics.append(diagnostic)
    return coefficient, offset, max(conditions), tuple(diagnostics)


def fit_sidewall_series(
    observations: Sequence[SidewallObservation], validation_gaps_um: Sequence[float], budget_f: float
) -> SidewallFit:
    """Fit c(g)=K/max(g+offset,g/2), keeping entire validation gaps out of K/offset fitting.

    At each gap, C(L)=c(g)*L+end is fitted independently with held-out lengths.
    Gap errors are expressed in farads at that gap's longest sampled length.
    Numerical weighting scales are not statistical confidence bounds.
    """
    policy = LengthFitPolicy(budget_f, 1.0)
    if not validation_gaps_um or any(not math.isfinite(gap) or gap <= 0 for gap in validation_gaps_um):
        raise CalibrationError('At least one finite positive held-out gap is required')
    if len(set(validation_gaps_um)) != len(validation_gaps_um):
        raise CalibrationError('Held-out gaps must be distinct')
    grouped: Dict[float, List[SidewallObservation]] = {}
    identifiers = set()
    for item in observations:
        if not math.isfinite(item.gap_um) or item.gap_um <= 0:
            raise CalibrationError(f"Case '{item.case_id}' needs a finite positive gap")
        if item.case_id.casefold() in identifiers:
            raise CalibrationError('Sidewall case IDs must be unique ignoring case')
        identifiers.add(item.case_id.casefold())
        grouped.setdefault(item.gap_um, []).append(item)
    missing = set(validation_gaps_um) - grouped.keys()
    if missing:
        raise CalibrationError('Held-out gaps are absent from the study: ' + ', '.join(map(str, sorted(missing))))
    if len(grouped) - len(validation_gaps_um) < 3:
        raise CalibrationError('Sidewall fitting needs at least three training gaps and one held-out gap')
    gaps = []
    diagnostics = []
    for gap, members in sorted(grouped.items()):
        fit = fit_length_series(
            [LengthObservation(item.case_id, item.role, item.length_um, item.coupling_f) for item in members], policy
        )
        diagnostics.extend(f'Length fit at gap {gap:g} um is rejected: {reason}'
                           for reason in fit['diagnostics'])
        slope = fit['parameters']['c_infinite_f_per_um']
        if slope <= 0 and gap not in validation_gaps_um:
            raise CalibrationError(f'Length fit at gap {gap:g} um has no positive distributed coupling')
        training_length = max(item.length_um for item in members if item.role == TRAINING)
        if gap not in validation_gaps_um and slope * training_length <= budget_f:
            diagnostics.append(
                f'Sidewall coefficient is not identifiable at gap {gap:g} um: '
                'distributed coupling is unresolved at the declared fit budget'
            )
        gaps.append(
            SidewallGapFit(
                gap,
                VALIDATION if gap in validation_gaps_um else TRAINING,
                slope,
                fit['parameters']['c_end_f'],
                fit['sensitivity']['dimensionless_condition_number'],
                max(item.length_um for item in members),
                max(item.length_um for item in members if item.role == TRAINING),
                fit['sensitivity']['hypothetical_parameter_response']['c_infinite_f_per_um'],
            )
        )
    try:
        with np.errstate(over='raise', divide='raise', invalid='raise'):
            coefficient, offset, condition, sensitivity_diagnostics = _coefficient_fit(
                [gap for gap in gaps if gap.role == TRAINING], budget_f)
    except (ArithmeticError, np.linalg.LinAlgError, ValueError) as exc:
        raise CalibrationError(f'Sidewall coefficient fit exceeds the stable numeric range: {exc}') from exc
    predictions: Dict[str, float] = {}
    diagnostics.extend(sensitivity_diagnostics)
    for gap in gaps:
        slope = coefficient / sidewall_separation(gap.gap_um, offset)
        difference = (slope - gap.distributed_coupling_f_per_um) * gap.evaluation_length_um
        if not math.isfinite(difference):
            raise CalibrationError('Sidewall gap residual exceeds the finite numeric range')
        if abs(difference) > budget_f:
            diagnostics.append(
                f'Gap {gap.gap_um:g} um distributed-coupling error {difference:.6g} F exceeds '
                f'the declared budget {budget_f:.6g} F'
            )
        for item in grouped[gap.gap_um]:
            value = slope * item.length_um + gap.end_correction_f
            if not math.isfinite(value):
                raise CalibrationError('Sidewall prediction is outside the finite range')
            if value < 0:
                diagnostics.append(f"Case '{item.case_id}' has a negative predicted capacitance")
            predictions[item.case_id] = value
            if abs(value - item.coupling_f) > budget_f:
                diagnostics.append(f"Case '{item.case_id}' residual exceeds the declared budget {budget_f:.6g} F")
    return SidewallFit(coefficient, offset, condition, tuple(gaps), predictions, tuple(diagnostics))
