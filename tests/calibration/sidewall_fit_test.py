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

"""Independent inverse-separation references and parameter-identifiability boundaries."""

from dataclasses import replace
import math
from typing import List, Tuple

import pytest

from kpex.calibration.sidewall_fit import SidewallObservation, fit_sidewall_series
from kpex.calibration.validation import CalibrationError
from kpex_protobuf.kpex.calibration.patterns_pb2 import TRAINING, VALIDATION
from tests.common.numeric_assertions import approx


def observations(
    offset: float = 0.1,
    coefficient: float = 3e-17,
    gaps: Tuple[float, ...] = (0.2, 0.4, 0.8, 1.2),
    lengths: Tuple[float, ...] = (2, 4, 6, 8),
) -> List[SidewallObservation]:
    # The reference explicitly supplies the full-pair capacitance, independently
    # of the production sidewall integration and separation helpers.
    return [
        SidewallObservation(
            f'g{i}_l{j}',
            VALIDATION if j == 2 else TRAINING,
            gap,
            length,
            coefficient * length / (gap + offset if offset > -gap / 2 else gap / 2) + (1 + gap) * 1e-18,
        )
        for i, gap in enumerate(gaps)
        for j, length in enumerate(lengths)
    ]


@pytest.mark.parametrize('offset', [0.1, -0.15, -0.2 - 1e-6, -0.2, -0.2 + 1e-6])
def test_recovers_full_pair_coefficient_and_signed_offset(offset: float):
    fit = fit_sidewall_series(observations(offset), [1.2], 1e-20)
    assert not fit.diagnostics
    assert fit.coefficient_f == approx(3e-17, rel=2e-7)
    assert fit.separation_offset_um == pytest.approx(offset, abs=2e-8)
    assert all(value > 0 for value in fit.predictions_f.values())


def test_held_out_gap_does_not_influence_coefficients():
    original = observations()
    changed = [
        replace(item, coupling_f=item.coupling_f + 2e-17 * item.length_um) if item.gap_um == 1.2 else item
        for item in original
    ]
    first = fit_sidewall_series(original, [1.2], 1e-17)
    second = fit_sidewall_series(changed, [1.2], 1e-17)
    assert second.coefficient_f == first.coefficient_f
    assert second.separation_offset_um == first.separation_offset_um
    assert any('Gap 1.2' in message for message in second.diagnostics)


def test_length_holdouts_do_not_influence_coefficients():
    original = observations()
    changed = [
        replace(item, coupling_f=item.coupling_f + 1e-19) if item.role == VALIDATION else item for item in original
    ]
    first = fit_sidewall_series(original, [1.2], 1e-17)
    second = fit_sidewall_series(changed, [1.2], 1e-17)
    assert second.coefficient_f == first.coefficient_f
    assert second.separation_offset_um == first.separation_offset_um


@pytest.mark.parametrize('offset', [-1.0, -0.4, 0.0])
def test_nonidentifiable_offsets_are_rejected(offset: float):
    with pytest.raises(CalibrationError, match='identifiable'):
        fit_sidewall_series(observations(offset), [1.2], 1e-17)


@pytest.mark.parametrize('gaps', [[], [0.0], [-1.0], [math.inf], [math.nan], [1.2, 1.2], [1.3]])
def test_invalid_or_missing_validation_gaps(gaps: List[float]):
    with pytest.raises(CalibrationError):
        fit_sidewall_series(observations(), gaps, 1e-17)


@pytest.mark.parametrize('budget', [0.0, -1.0, math.nan, math.inf])
def test_invalid_budget(budget: float):
    with pytest.raises(CalibrationError):
        fit_sidewall_series(observations(), [1.2], budget)


def test_gap_and_length_minimums():
    with pytest.raises(CalibrationError, match='three training gaps'):
        fit_sidewall_series(observations(gaps=(0.2, 0.4, 1.2)), [1.2], 1e-17)
    with pytest.raises(CalibrationError, match='3 independent training lengths'):
        fit_sidewall_series(observations(lengths=(2, 4, 6)), [1.2], 1e-17)


def test_zero_coupling_and_repeated_case_ids():
    with pytest.raises(CalibrationError, match='positive distributed coupling'):
        fit_sidewall_series([replace(item, coupling_f=0) for item in observations()], [1.2], 1e-17)
    with pytest.raises(CalibrationError, match='unique'):
        fit_sidewall_series(observations() + observations()[:1], [1.2], 1e-17)


@pytest.mark.parametrize('scale', [1e-3, 1.0, 1e3])
def test_nearly_inverse_gap_data_cannot_choose_clamped_branch_within_budget(scale: float):
    # A 0.1% change at one gap must not certify half K and a large negative offset.
    data = observations(offset=0.0, coefficient=3e-17 * scale, gaps=(0.2, 0.4, 0.6, 0.8))
    data = [replace(item, coupling_f=item.coupling_f -
                    (3e-20 * scale * item.length_um / item.gap_um if item.gap_um == 0.8 else 0))
            for item in data]
    fit = fit_sidewall_series(data, [0.6], 1e-18 * scale)
    assert fit.coefficient_f == pytest.approx(1.5e-17 * scale, rel=1e-6, abs=0.0)
    assert any('fully clamped' in text and 'budget' in text for text in fit.diagnostics)
    assert len(fit.predictions_f) == len(data)
    # A much smaller budget really can resolve the perturbation in these synthetic data.
    resolved = fit_sidewall_series(data, [0.6], 1e-23 * scale)
    assert not resolved.diagnostics
    assert resolved.coefficient_f == fit.coefficient_f


def test_sidewall_resolution_uses_training_lengths_and_gaps_only():
    data = observations(offset=0.0, gaps=(0.2, 0.4, 0.6, 0.8))
    data = [replace(item, coupling_f=item.coupling_f -
                    (3e-20 * item.length_um / item.gap_um if item.gap_um == 0.8 else 0)) for item in data]
    first = fit_sidewall_series(data, [0.6], 1e-18)
    # A long held-out observation adds no training information, even though its signal grows.
    changed = [replace(item, length_um=80, coupling_f=(item.coupling_f - (1 + item.gap_um) * 1e-18)
                       * 80 / item.length_um + (1 + item.gap_um) * 1e-18)
               if item.role == VALIDATION else item for item in data]
    second = fit_sidewall_series(changed, [0.6], 1e-18)
    assert second.coefficient_f == first.coefficient_f
    assert any('fully clamped' in text and 'budget' in text for text in second.diagnostics)


def test_failed_held_out_length_retains_sidewall_fit():
    data = observations()
    baseline = fit_sidewall_series(data, [1.2], 1e-17)
    changed = [replace(item, coupling_f=item.coupling_f + 2e-17)
               if item.gap_um == 0.4 and item.role == VALIDATION else item for item in data]
    result = fit_sidewall_series(changed, [1.2], 1e-17)
    assert result.coefficient_f == baseline.coefficient_f
    assert result.separation_offset_um == baseline.separation_offset_um
    assert result.gaps == baseline.gaps
    assert len(result.predictions_f) == len(data)
    assert any('Length fit at gap 0.4' in text and 'held_out_residual' in text for text in result.diagnostics)


def test_held_out_gap_signal_does_not_decide_identifiability():
    result = fit_sidewall_series(observations(), [1.2], 2e-16)
    # The validation gap has less than 200 aF distributed capacitance; it is
    # evidence for prediction checking, not information used to identify K/offset.
    assert result.coefficient_f == pytest.approx(3e-17, rel=1e-6, abs=0.0)
    assert len(result.gaps) == 4 and len(result.predictions_f) == 16
    assert not any('not identifiable at gap 1.2' in text for text in result.diagnostics)



def test_unresolved_distributed_signal_keeps_available_gap_fits():
    fit = fit_sidewall_series(observations(coefficient=1e-22), [1.2], 1e-17)
    assert any('unresolved' in text for text in fit.diagnostics)
    assert len(fit.gaps) == 4 and len(fit.predictions_f) == 16



def test_zero_coupling_at_held_out_gap_is_retained_as_validation_evidence():
    data = observations()
    baseline = fit_sidewall_series(data, [1.2], 1e-17)
    changed = [replace(item, coupling_f=0.0) if item.gap_um == 1.2 else item for item in data]
    result = fit_sidewall_series(changed, [1.2], 1e-17)
    assert result.coefficient_f == baseline.coefficient_f
    assert result.separation_offset_um == baseline.separation_offset_um
    held = next(item for item in result.gaps if item.role == VALIDATION)
    assert held.distributed_coupling_f_per_um == 0.0
    assert len(result.predictions_f) == len(data)
    assert any('Gap 1.2' in text and 'exceeds' in text for text in result.diagnostics)



def test_large_offset_cannot_produce_an_accepted_fit():
    # Near the constant-coupling limit, roundoff may make the coefficient solve
    # fail outright. If it is calculable, its unresolved signal must reject it.
    try:
        fit = fit_sidewall_series(observations(1e12), [1.2], 1e-17)
    except CalibrationError as error:
        assert 'identifiable' in str(error)
    else:
        assert fit.diagnostics
