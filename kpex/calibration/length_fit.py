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

"""Separate distributed capacitance and finite ends with an explicit residual budget."""

from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Any, Sequence, Tuple

import numpy as np

from .validation import CalibrationError
from kpex_protobuf.kpex.calibration.patterns_pb2 import TRAINING, VALIDATION


@dataclass(frozen=True)
class LengthObservation:
    case_id: str
    role: int
    length_um: float
    solver_coupling_f: float


@dataclass(frozen=True)
class LengthFitPolicy:
    residual_budget_f: float
    max_condition_number: float = 1e8

    def __post_init__(self):
        for name in ('residual_budget_f', 'max_condition_number'):
            _number(getattr(self, name), name, positive=True)
        if self.max_condition_number < 1:
            raise CalibrationError('max_condition_number must be at least 1')


@dataclass(frozen=True)
class LengthFitSample:
    case_id: str
    length_um: float
    solver_coupling_f: float
    predicted_coupling_f: float
    residual_f: float


@dataclass(frozen=True)
class LengthFit:
    distributed_coupling_f_per_um: float
    end_correction_f: float
    condition_number: float
    zero_slope_constraint_active: bool
    training_samples: Tuple[LengthFitSample, ...]
    validation_samples: Tuple[LengthFitSample, ...]
    diagnostics: Tuple[str, ...]
    # Worst-case response of the unconstrained slope to independent training
    # perturbations bounded by residual_budget_f. This is not a confidence bound.
    slope_response_f_per_um: float
    validation_extends_training_range: bool

    @property
    def max_abs_training_residual_f(self) -> float:
        return max(abs(item.residual_f) for item in self.training_samples)


def _number(value: Any, name: str, *, positive: bool = False):
    try:
        valid = not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value) \
                and (value > 0 if positive else value >= 0)
    except OverflowError:
        valid = False
    if not valid:
        sign = 'positive' if positive else 'nonnegative'
        raise CalibrationError(f'{name} must be a finite {sign} number')


def _rescale(value: float, numerator: float, denominator: float = 1.0) -> float:
    # Avoid an overflowing or underflowing intermediate scale ratio when the final
    # coefficient is representable. There are only two fitted coefficients.
    try:
        result = float(Fraction(value) * Fraction(numerator) / Fraction(denominator))
    except (ValueError, OverflowError) as exc:
        raise CalibrationError('Length separation coefficients exceed finite numeric range') from exc
    if result == 0 and value != 0:
        raise CalibrationError('Length separation coefficient underflows finite numeric range')
    return result

def _samples(observations: Sequence[LengthObservation], slope: float, end: float) -> Tuple[LengthFitSample, ...]:
    result = []
    for item in observations:
        predicted = slope * item.length_um + end
        residual = predicted - item.solver_coupling_f
        if not math.isfinite(predicted) or not math.isfinite(residual):
            raise CalibrationError(f"Fit residual for '{item.case_id}' exceeds finite numeric range")
        result.append(LengthFitSample(item.case_id, item.length_um, item.solver_coupling_f, predicted, residual))
    return tuple(result)


def fit_length_series(observations: Sequence[LengthObservation], policy: LengthFitPolicy) -> LengthFit:
    """Fit C(L) = distributed_coupling_f_per_um * L + end_correction_f.

    At least three distinct training lengths and one independent held-out length
    are required. The slope is nonnegative; the signed end correction is unconstrained.
    Ordinary least squares treats all training observations equally. The explicit
    residual budget limits every training and held-out residual; it is not a
    statistical measurement uncertainty or an observation weight.
    """
    if not isinstance(policy, LengthFitPolicy):
        raise CalibrationError('policy must be a LengthFitPolicy')
    identifiers = set()
    lengths = set()
    for item in observations:
        if not isinstance(item, LengthObservation):
            raise CalibrationError('observations must contain LengthObservation values')
        if not isinstance(item.case_id, str) or not item.case_id or item.case_id.casefold() in identifiers:
            raise CalibrationError('Observation case IDs must be nonempty and unique ignoring case')
        identifiers.add(item.case_id.casefold())
        if item.role not in (TRAINING, VALIDATION):
            raise CalibrationError(f"Observation '{item.case_id}' role must be training or validation")
        _number(item.length_um, f'{item.case_id}.length_um', positive=True)
        _number(item.solver_coupling_f, f'{item.case_id}.solver_coupling_f')
        if item.length_um in lengths:
            raise CalibrationError('Every observation must use an independent, distinct length; repeated lengths '
                                   'cannot increase training information or enter the held-out set')
        lengths.add(item.length_um)
    training = sorted((item for item in observations if item.role == TRAINING), key=lambda item: item.length_um)
    validation = sorted((item for item in observations if item.role == VALIDATION), key=lambda item: item.length_um)
    if len(training) < 3 or not validation:
        raise CalibrationError('Length separation requires at least 3 independent training lengths '
                               'and 1 distinct held-out validation length')
    length_scale = max(item.length_um for item in training)
    capacitance_scale = max(item.solver_coupling_f for item in training) or policy.residual_budget_f
    x = np.array([item.length_um / length_scale for item in training], dtype=float)
    y = np.array([item.solver_coupling_f / capacitance_scale for item in training], dtype=float)
    if np.any(x == 0) or any(value == 0 and item.solver_coupling_f != 0 for value, item in zip(y, training)):
        raise CalibrationError('Input dynamic range underflows normalized fitting coordinates')
    design = np.column_stack((x, np.ones(len(training))))
    columns = np.array([math.hypot(*design[:, index]) for index in range(2)])
    normalized = design / columns
    try:
        solution, _, rank, singular = np.linalg.lstsq(normalized, y, rcond=None)
        inverse = np.linalg.pinv(normalized, rcond=np.finfo(float).eps * max(normalized.shape))
    except np.linalg.LinAlgError as exc:
        raise CalibrationError(f'NumPy length separation least-squares solve failed: {exc}') from exc
    condition = float(singular[0] / singular[-1]) if singular[-1] > 0 else math.inf
    if rank != 2 or not math.isfinite(condition) or condition > policy.max_condition_number:
        raise CalibrationError(f'Length separation is not identifiable: sensitivity rank {rank}/2, '
                               f'condition {condition:.6g}, allowed maximum {policy.max_condition_number:.6g}')
    scaled_slope, scaled_end = solution / columns
    slope = _rescale(float(scaled_slope), capacitance_scale, length_scale)
    end = _rescale(float(scaled_end), capacitance_scale)
    if slope < 0:
        slope = 0.0
        end = _rescale(float(np.mean(y)), capacitance_scale)
    if not math.isfinite(slope) or not math.isfinite(end):
        raise CalibrationError('Length separation coefficients exceed finite numeric range')
    training_samples = _samples(training, slope, end)
    validation_samples = _samples(validation, slope, end)
    reasons = []
    if any(abs(item.residual_f) > policy.residual_budget_f for item in training_samples):
        reasons.append('training_residual_exceeds_declared_budget')
    if any(abs(item.residual_f) > policy.residual_budget_f for item in validation_samples):
        reasons.append('held_out_residual_exceeds_declared_budget')
    if any(item.predicted_coupling_f < 0 for item in (*training_samples, *validation_samples)):
        reasons.append('negative_predicted_capacitance_in_observed_domain')
    response = float(np.sum(np.abs(inverse[0])) / columns[0])
    slope_response = _rescale(response, policy.residual_budget_f, length_scale)
    extrapolation = any(item.length_um < training[0].length_um or item.length_um > training[-1].length_um
                        for item in validation)
    return LengthFit(slope, end, condition, slope == 0, training_samples, validation_samples,
                     tuple(reasons), slope_response, extrapolation)
