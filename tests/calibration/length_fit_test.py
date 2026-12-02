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

"""Analytic algorithm tests, not field-solver qualification evidence."""

from dataclasses import FrozenInstanceError, replace
import math
from typing import List

import allure
import pytest

from kpex.calibration.length_fit import LengthFit, LengthFitPolicy, LengthFitSample, LengthObservation, fit_length_series
from kpex.calibration.validation import CalibrationError
from tests.common.numeric_assertions import approx


from kpex_protobuf.kpex.calibration.patterns_pb2 import TRAINING, VALIDATION
pytestmark = allure.parent_suite('Unit Tests')


def exact_series(slope: float = 2e-18, end: float = 1e-18) -> List[LengthObservation]:
    return [LengthObservation(f'length_{length}', VALIDATION if length == 8 else TRAINING,
                              float(length), slope * length + end)
            for length in (1, 2, 4, 8)]


@pytest.mark.parametrize('end', [-1e-18, 0.0, 1e-18])
def test_independent_affine_series_separates_signed_end_residual(end: float):
    result = fit_length_series(exact_series(end=end), LengthFitPolicy(1e-22))
    assert not result.diagnostics
    assert result.distributed_coupling_f_per_um == approx(2e-18, rel=1e-14)
    # The zero intercept suffers cancellation at the floating-point scale of
    # these ~1e-17 F samples; 1e-32 F bounds roundoff, not solver uncertainty.
    if end == 0:
        assert abs(result.end_correction_f) <= 1e-32
    else:
        assert result.end_correction_f == approx(end, rel=1e-14)
    assert result.validation_extends_training_range
    assert result.max_abs_training_residual_f < 1e-31
    assert max(abs(item.residual_f) for item in result.validation_samples) < 1e-31


def test_uniform_fit_agrees_with_independent_rational_solution():
    # Normal-equation sums give slope 5/2 and intercept 1/3. These numbers
    # independently check ordinary least squares without duplicating the SVD.
    data = [LengthObservation(str(i), TRAINING, float(i), y * 1e-15)
            for i, y in ((1, 3), (2, 5), (3, 8))]
    data.append(LengthObservation('held', VALIDATION, 4.0, (31 / 3) * 1e-15))
    result = fit_length_series(data, LengthFitPolicy(4e-16))
    assert result.distributed_coupling_f_per_um == approx(2.5e-15, rel=1e-14)
    assert result.end_correction_f == approx((1 / 3) * 1e-15, rel=1e-14)
    assert result.max_abs_training_residual_f == approx((1 / 3) * 1e-15, rel=1e-14)
    assert not result.diagnostics


def test_result_and_samples_are_immutable_typed_values():
    result = fit_length_series(exact_series(), LengthFitPolicy(1e-22))
    assert isinstance(result, LengthFit)
    assert isinstance(result.validation_samples[0], LengthFitSample)
    with pytest.raises(FrozenInstanceError):
        result.end_correction_f = 0
    with pytest.raises(FrozenInstanceError):
        result.validation_samples[0].solver_coupling_f = 0


@pytest.mark.parametrize('length,extrapolation', [
    (0.5, True), (math.nextafter(1.0, -math.inf), True),
    (math.nextafter(1.0, math.inf), False), (3.0, False),
    (math.nextafter(4.0, -math.inf), False), (math.nextafter(4.0, math.inf), True), (8.0, True),
])
def test_holdout_range_identifies_interpolation_and_extrapolation(length: float, extrapolation: bool):
    # Distinct held-out lengths may approach either training endpoint from
    # either side. Exactly equal endpoints are rejected as duplicate evidence.
    data = exact_series()
    data[-1] = replace(data[-1], length_um=length, solver_coupling_f=2e-18 * length + 1e-18)
    result = fit_length_series(data, LengthFitPolicy(1e-22))
    assert result.validation_extends_training_range is extrapolation
    assert not result.diagnostics


def test_holdout_is_never_used_to_fit_parameters():
    data = exact_series()
    data[-1] = replace(data[-1], solver_coupling_f=1e-12)
    result = fit_length_series(data, LengthFitPolicy(1e-22))
    assert result.distributed_coupling_f_per_um == approx(2e-18, rel=1e-14)
    assert result.end_correction_f == approx(1e-18, rel=1e-14)
    assert result.diagnostics == ('held_out_residual_exceeds_declared_budget',)


def test_nonlinear_training_residual_is_reported_as_model_inadequacy():
    data = [replace(item, solver_coupling_f=item.length_um ** 2 * 1e-18) for item in exact_series()]
    result = fit_length_series(data, LengthFitPolicy(1e-22))
    assert result.diagnostics
    assert 'training_residual_exceeds_declared_budget' in result.diagnostics


@pytest.mark.parametrize('change,acceptable', [(0.999999, True), (1.0, True), (1.000001, False)])
def test_declared_residual_budget_boundary_is_inclusive(change: float, acceptable: bool):
    # A constant zero training response is exactly representable; the holdout
    # difference is therefore the declared scale, without cancellation noise.
    data = exact_series(slope=0.0, end=0.0)
    data[-1] = replace(data[-1], solver_coupling_f=change * 1e-18)
    result = fit_length_series(data, LengthFitPolicy(1e-18))
    assert (not result.diagnostics) == acceptable


def test_negative_slope_activates_constraint_without_clipping_end():
    data = [replace(item, solver_coupling_f=(10 - item.length_um) * 1e-18) for item in exact_series()]
    result = fit_length_series(data, LengthFitPolicy(1e-22))
    assert result.distributed_coupling_f_per_um == 0
    assert result.end_correction_f == approx((23 / 3) * 1e-18, rel=1e-14)
    assert result.zero_slope_constraint_active
    assert result.diagnostics


def test_reordering_preserves_fit_and_report():
    data = exact_series()
    assert fit_length_series(data, LengthFitPolicy(1e-22)) == \
           fit_length_series(list(reversed(data)), LengthFitPolicy(1e-22))


@pytest.mark.parametrize('scale', [1e-90, 1e90])
def test_dimensional_scaling_does_not_change_condition_or_acceptance(scale: float):
    data = exact_series()
    scaled = [replace(item, length_um=item.length_um * scale, solver_coupling_f=item.solver_coupling_f * scale)
              for item in data]
    base = fit_length_series(data, LengthFitPolicy(1e-22))
    result = fit_length_series(scaled, LengthFitPolicy(1e-22 * scale))
    assert result.distributed_coupling_f_per_um == approx(base.distributed_coupling_f_per_um, rel=1e-13)
    assert result.end_correction_f == approx(base.end_correction_f * scale, rel=1e-13)
    assert result.condition_number == approx(base.condition_number)


@pytest.mark.parametrize('count', [0, 1, 2])
def test_insufficient_training_never_becomes_fit(count: int):
    data = exact_series()
    with pytest.raises(CalibrationError, match='at least 3'):
        fit_length_series(data[:count] + [data[-1]], LengthFitPolicy(1e-22))


def test_missing_holdout_never_becomes_fit():
    with pytest.raises(CalibrationError, match='held-out'):
        fit_length_series(exact_series()[:-1], LengthFitPolicy(1e-22))


@pytest.mark.parametrize('role', [TRAINING, VALIDATION])
def test_duplicate_length_is_not_independent_evidence(role: int):
    data = exact_series() + [LengthObservation('duplicate', role, 1.0, 3e-18)]
    with pytest.raises(CalibrationError, match='distinct length'):
        fit_length_series(data, LengthFitPolicy(1e-22))


def test_nearly_identical_lengths_are_numerically_unidentifiable():
    data = [LengthObservation(str(i), VALIDATION if i == 3 else TRAINING,
                              1.0 + i * 1e-12, 2e-18) for i in range(4)]
    with pytest.raises(CalibrationError, match='not identifiable'):
        fit_length_series(data, LengthFitPolicy(1e-22))


@pytest.mark.parametrize('field,value', [('length_um', 0), ('length_um', -1), ('length_um', math.inf),
                                        ('solver_coupling_f', -1e-18), ('solver_coupling_f', math.nan),
                                        ('solver_coupling_f', True),
                                        ('role', 'test'), ('case_id', '')])
def test_invalid_observations_fail_explicitly(field: str, value: object):
    data = exact_series()
    data[0] = replace(data[0], **{field: value})
    with pytest.raises(CalibrationError):
        fit_length_series(data, LengthFitPolicy(1e-22))


@pytest.mark.parametrize('value', [0, -1, math.nan, math.inf, True])
def test_invalid_positive_residual_budget_is_rejected(value: float):
    with pytest.raises(CalibrationError, match='residual_budget_f'):
        LengthFitPolicy(value)


def test_budget_sensitivity_retains_independent_analytic_bound():
    # For lengths 1,2,4 the slope sensitivities are -2/7,-1/14,5/14.
    # Their absolute sum bounds independent perturbations of each training
    # value by the fit budget. Sidewall and fringe rejection depend on this.
    result = fit_length_series(exact_series(), LengthFitPolicy(1e-22))
    assert result.slope_response_f_per_um == approx((5 / 7) * 1e-22, rel=1e-14)
    weak = fit_length_series(exact_series(), LengthFitPolicy(1e-12))
    assert weak.slope_response_f_per_um > weak.distributed_coupling_f_per_um
    assert weak.distributed_coupling_f_per_um == result.distributed_coupling_f_per_um


@pytest.mark.parametrize('direction,passes', [(-1, False), (0, True), (1, True)])
def test_condition_limit_boundary(direction: int, passes: bool):
    data = exact_series()
    condition = fit_length_series(data, LengthFitPolicy(1e-22)).condition_number
    limit = math.nextafter(condition, -math.inf if direction < 0 else math.inf) if direction else condition
    if passes:
        fit_length_series(data, LengthFitPolicy(1e-22, max_condition_number=limit))
    else:
        with pytest.raises(CalibrationError, match='not identifiable'):
            fit_length_series(data, LengthFitPolicy(1e-22, max_condition_number=limit))


@pytest.mark.parametrize('field,value', [('length_um', 10 ** 400), ('solver_coupling_f', 10 ** 400)])
def test_extreme_integer_input_has_domain_diagnostic(field: str, value: int):
    data = exact_series()
    data[0] = replace(data[0], **{field: value})
    with pytest.raises(CalibrationError, match='finite'):
        fit_length_series(data, LengthFitPolicy(1e-22))


def test_signed_end_cannot_make_observed_prediction_negative():
    data = exact_series(end=-1e-18)
    data[-1] = replace(data[-1], length_um=0.1, solver_coupling_f=0.1e-18)
    result = fit_length_series(data, LengthFitPolicy(1e-15))
    assert result.diagnostics
    assert result.diagnostics == ('negative_predicted_capacitance_in_observed_domain',)


def test_extreme_response_range_fails_instead_of_rounding_sample_to_zero():
    data = exact_series()
    data[0] = replace(data[0], solver_coupling_f=1e308)
    data[1] = replace(data[1], solver_coupling_f=5e-324)
    with pytest.raises(CalibrationError, match='dynamic range'):
        fit_length_series(data, LengthFitPolicy(1e-22))


@pytest.mark.parametrize('outside', [0.5, 8.0])
@pytest.mark.parametrize('outside_first', [False, True])
def test_any_extrapolated_holdout_marks_the_complete_fit(outside: float, outside_first: bool):
    # One interpolated observation must not hide another extrapolated observation,
    # regardless of input order or which end of the training interval it exceeds.
    validation = [LengthObservation('inside', VALIDATION, 3.0, 7e-18),
                  LengthObservation('outside', VALIDATION, outside, 2e-18 * outside + 1e-18)]
    if outside_first:
        validation.reverse()
    result = fit_length_series(exact_series()[:-1] + validation, LengthFitPolicy(1e-22))
    assert len(result.validation_samples) == 2
    assert result.validation_extends_training_range
    assert not result.diagnostics
