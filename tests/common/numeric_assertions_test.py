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

"""Small dimensional values need meaningful relative assertion tolerances (#660)."""

import math
from typing import Callable

import numpy as np
import pytest

from tests.common.numeric_assertions import approx


@pytest.mark.parametrize('expected', [3e-18, 3e-17, 7e-15, 1.004e-12, -3e-17])
@pytest.mark.parametrize('factor', [0.0, 0.5, 2.0])
def test_wrong_small_capacitance_is_not_hidden_by_absolute_tolerance(expected: float, factor: float):
    # Missing, halved and doubled couplings must fail in either matrix direction.
    assert expected * factor != approx(expected, rel=2e-7)


@pytest.mark.parametrize('expected', [1e-18, -1e-18, 1e-12, 1.0])
def test_relative_tolerance_has_the_same_meaning_at_each_scale(expected: float):
    tolerance = 0.125
    limit = expected * (1 + tolerance)
    inside = math.nextafter(limit, expected)
    outside = math.nextafter(limit, math.copysign(math.inf, expected))
    assert inside == approx(expected, rel=tolerance)
    # Use an exactly representable boundary to avoid rounding changing the test's premise.
    assert 1.125 == approx(1.0, rel=tolerance)
    assert outside != approx(expected, rel=tolerance)


def test_expected_zero_has_no_implicit_absolute_budget():
    assert 0.0 == approx(0.0)
    assert math.nextafter(0.0, 1.0) != approx(0.0)
    assert math.nextafter(0.0, -1.0) != approx(0.0)


@pytest.mark.parametrize('container', [list, tuple, np.array])
def test_each_matrix_entry_uses_relative_tolerance(container: Callable):
    expected = container([7e-15, -1e-15])
    assert container([7e-15, -1e-15]) == approx(expected)
    assert container([7e-15, 0.0]) != approx(expected)
    assert container([0.0, -1e-15]) != approx(expected)


def test_missing_intentional_capacitor_is_not_accepted():
    # A missing 1 pF Cintent must not compare equal to Cintent plus 4 fF parasitics.
    assert 4e-15 != approx(1.004e-12, rel=1e-14)
