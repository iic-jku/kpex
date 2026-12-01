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

"""Analytic bounds for a coupled two-parameter fit, independent of matrix inversion."""

import itertools

import numpy as np
import pytest

from kpex.calibration.fit_sensitivity import parameter_response


@pytest.mark.parametrize('budget', [1e-100, 1e-17, 1e100])
def test_response_includes_cancelling_parameter_changes_at_every_scale(budget: float):
    # y = a + b*x at x = 1, 1.5, 0.5. Directly, b = y[1]-y[2]
    # and a = mean(y)-b. Bounded input errors can add constructively in a
    # while b changes in the opposite direction: neither column alone sees it.
    design = np.array([[1.0, 1.0], [1.0, 1.5], [1.0, 0.5]])
    response = parameter_response(design, np.full(3, budget))
    assert response == pytest.approx([7 * budget / 3, 2 * budget], rel=1e-14, abs=0.0)
    observed = []
    for signs in itertools.product((-1, 1), repeat=3):
        values = np.array(signs, dtype=float)
        b = values[1] - values[2]
        a = sum(values) / 3 - b
        observed.append([abs(a), abs(b)])
    assert response / budget == pytest.approx(np.max(observed, axis=0), rel=1e-14, abs=0.0)


def test_parameter_units_do_not_change_resolution():
    design = np.array([[1.0, 1.0], [1.0, 1.5], [1.0, 0.5]])
    budget = np.full(3, 1e-17)
    original = parameter_response(design, budget)
    scales = np.array([1e-6, 1e12])
    transformed = parameter_response(design * scales, budget)
    assert transformed * scales == pytest.approx(original, rel=1e-14, abs=0.0)
