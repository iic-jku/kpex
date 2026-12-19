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

"""Capacitance integrals and shielding independent of native geometry operations."""

import math
import sys
from typing import List, Tuple

import allure
import pytest

from kpex.rcx25.c.capacitance_integrals import (
    _clipped_overlap_capacitance, _overlap_capacitance, _unshielded_fringe_intervals,
    fringe_alpha, fringe_capacitance, fringe_normalization, sidewall_capacitance,
)
from tests.common.cli_runner import run_python_script
from tests.common.numeric_assertions import approx

pytestmark = allure.parent_suite('Unit Tests')


@pytest.mark.parametrize('area,dbu,coefficient,expected', [
    (0, 0.125, 64.0, 0.0),
    (1, 0.125, 64.0, 0.001),
    (2, 0.125, 64.0, 0.002),
    (1_000_000, 0.001, 125.0, 0.125),
    (1_000_000, 0.002, 125.0, 0.5),
    (1_000_000, 0.002, 0.0, 0.0),
])
def test_unshielded_overlap_in_femtofarads(area: int, dbu: float, coefficient: float, expected: float):
    # Doubling the database unit at the same integer area quadruples the physical area.
    assert _overlap_capacitance(area, dbu, coefficient) == approx(expected)


def test_clipped_overlap_uses_the_original_area():
    # Keep the original denominator even when one of the parts is excluded.
    values = [_clipped_overlap_capacitance(3.0, 8, part) for part in (0, 1, 7, 8)]
    assert values == [0.0, 0.375, 2.625, 3.0]
    assert math.fsum(values[1:3]) == values[-1]


def test_overlap_retains_rounding_of_extraction():
    # With these inputs converting aF first or multiplying by a rounded area
    # fraction changes the last bit of the saved capacitance.
    assert _overlap_capacitance(5, 0.003, 12.3) == 5.535000000000001e-7
    assert _clipped_overlap_capacitance(11.0, 5, 3) == 6.6000000000000005


@pytest.mark.parametrize('near,far,expected', [
    (0, 0, []),
    (0, 1, [(0, 1)]),
    (0, 2, [(0, 1)]),
    (1, 7, []),
    (1, 8, [(7, 8)]),
    (1, 9, [(7, 8)]),
    (0, 11, [(0, 1), (7, 8), (10, 11)]),
])
def test_full_width_shields_leave_one_grid_gaps(near: int, far: int, expected: List[Tuple[int, int]]):
    # The first four shields form a continuous span even with a nested interval
    # and a touching endpoint. Do not lose the one-grid gaps on either side.
    shields = [(1, 4), (2, 3), (3, 5), (5, 7), (8, 10)]
    assert list(_unshielded_fringe_intervals(near, far, shields)) == expected


@pytest.mark.parametrize('scale', [False, True])
def test_shielded_fringe_and_missing_fraction_sum_to_full_halo(scale: bool):
    # At 1 µm and alpha = 1/µm the unscaled fraction is exactly one half.
    # Split the receiver at the shield boundaries before applying any cutoff.
    alpha = fringe_alpha(50.0)
    normalization = fringe_normalization(alpha, 4.0, scale)
    expected = 0.04 * (1.0 if scale else 2.0 * math.atan(4.0) / math.pi)
    (near, far), = _unshielded_fringe_intervals(0, 4000, [(0, 1000)])
    near_um, far_um = near * 0.001, far * 0.001
    visible = fringe_capacitance(1.0, near_um, near_um, far_um, far_um, alpha, 40.0, normalization)
    assert visible + 0.02 / normalization == approx(expected)


def test_reversing_a_slanted_sidewall_reverses_its_fractional_interval():
    # The gap crosses the fitted separation boundary. The first quarter is
    # the last quarter when the two endpoints exchange places.
    forward = sidewall_capacitance(2.0, 0.125, 0.625, 50.0, -0.125, 0, 0.25)
    reverse = sidewall_capacitance(2.0, 0.625, 0.125, 50.0, -0.125, 0.75, 1)
    assert forward == reverse == approx(0.2 * math.log(2.0))


HUGE = sys.float_info.max


@pytest.mark.parametrize('offset,separation', [
    (0.5, 1.0),
    (0.0, 0.5),
    (-0.1, 0.4),  # A legitimately negative fitted offset raises the capacitance.
    (-0.25, 0.25),  # At distance = -2 * offset both branches meet.
    (-0.3, 0.25),  # Beyond it, half the distance bounds the separation.
    (-HUGE, 0.25),
])
def test_parallel_sidewall_follows_its_signed_offset(offset: float, separation: float):
    # One directed edge carries half of the full pair coefficient: 50 aF * 1 µm / separation / 2.
    assert sidewall_capacitance(1.0, 0.5, 0.5, 50.0, offset) == approx(0.025 / separation)


def test_extreme_sidewall_offsets_stay_finite_and_bounded():
    # A huge offset leaves a vanishing but nonnegative capacitance, never NaN.
    assert 0.0 <= sidewall_capacitance(1.0, 0.5, 0.5, 50.0, HUGE) < 1e-300
    assert sidewall_capacitance(1.0, 0.25, 0.75, 50.0, HUGE) == 0.0
    # The most negative offset uses half the distance along the whole slanted gap: mean of 2/d over [0.25, 0.75].
    assert sidewall_capacitance(1.0, 0.25, 0.75, 50.0, -HUGE) == approx(0.1 * math.log(3.0))


@pytest.mark.parametrize('overlap', [0.0, math.ulp(0.0)])
@pytest.mark.parametrize('scale', [False, True])
def test_vanishing_overlap_coefficient_leaves_no_fringe(overlap: float, scale: bool):
    # The subnormal coefficient underflows to alpha = 0. Normalizing must not divide by that zero.
    alpha = fringe_alpha(overlap)
    assert fringe_capacitance(1.0, 0.0, 0.0, 1.0, 1.0, alpha, 40.0, fringe_normalization(alpha, 8.0, scale)) == 0.0


def test_largest_overlap_coefficient_confines_the_fringe_to_the_edge():
    # The fringe fraction saturates: a receiver at the edge gets the full 40 aF/µm, a distant one nothing.
    alpha = fringe_alpha(HUGE)
    normalization = fringe_normalization(alpha, 8.0, True)
    assert fringe_capacitance(1.0, 0.0, 0.0, 1.0, 1.0, alpha, 40.0, normalization) == approx(0.04)
    assert fringe_capacitance(1.0, 0.5, 0.5, 1.0, 1.0, alpha, 40.0, normalization) == 0.0


def test_overlap_without_klayout():
    check = run_python_script("""
import sys
sys.modules['klayout'] = None
from kpex.rcx25.c.capacitance_integrals import _clipped_overlap_capacitance, _overlap_capacitance
whole = _overlap_capacitance(16, 0.25, 500.0)
assert _clipped_overlap_capacitance(whole, 16, 4) == 0.125
""")
    assert check.returncode == 0, check.stderr


def test_edge_capacitance_and_shielding_without_klayout():
    check = run_python_script("""
import sys
sys.modules['klayout'] = None
from kpex.rcx25.c.capacitance_integrals import _unshielded_fringe_intervals, fringe_capacitance, sidewall_capacitance
assert sidewall_capacitance(1.0, 0.5, 0.5, 50.0, 0.0) == 0.05
assert list(_unshielded_fringe_intervals(0, 5, [(1, 3), (2, 4)])) == [(0, 1), (4, 5)]
assert fringe_capacitance(1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 40.0, 1.0) == 0.02
""")
    assert check.returncode == 0, check.stderr
