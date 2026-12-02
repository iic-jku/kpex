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

"""Boundary cases shared by calibration preparation, solving and fitting."""

import math
from pathlib import Path
from typing import Any, Callable, Dict

import pytest

from kpex.calibration.fringe_report import fit_qualified_fringe
from kpex.calibration.sidewall_report import fit_qualified_sidewall
from kpex.calibration.overlap_report import fit_qualified_overlap
from kpex.calibration.substrate_report import fit_qualified_substrate
from kpex.calibration.length_fit import LengthFitPolicy
from kpex.calibration.validation import CalibrationError, validate_identifier, validate_number


@pytest.mark.parametrize('inclusive', [False, True])
@pytest.mark.parametrize('value', [math.nextafter(0.0, -math.inf), 0.0, math.nextafter(0.0, math.inf)])
def test_lower_numeric_bound(value: float, inclusive: bool):
    # The smallest representable offsets distinguish strict and inclusive zero;
    # they must not be rounded to the same decision by a tolerance.
    accepted = value >= 0 if inclusive else value > 0
    if accepted:
        validate_number(value, 'value', 0, minimum_inclusive=inclusive)
    else:
        with pytest.raises(CalibrationError, match='value must be finite'):
            validate_number(value, 'value', 0, minimum_inclusive=inclusive)


@pytest.mark.parametrize('value', [math.nextafter(1.0, -math.inf), 1.0, math.nextafter(1.0, math.inf)])
def test_upper_numeric_bound_is_inclusive(value: float):
    if value <= 1:
        validate_number(value, 'value', 0, 1)
    else:
        with pytest.raises(CalibrationError, match='at most 1'):
            validate_number(value, 'value', 0, 1)


@pytest.mark.parametrize('value', [True, False, '1', None, math.nan, math.inf, -math.inf, 10 ** 400])
def test_invalid_numeric_classes_have_domain_errors(value: Any):
    # bool is an int subclass and huge Python integers overflow math.isfinite;
    # both must be diagnosed rather than accepted or leaked as runtime errors.
    with pytest.raises(CalibrationError, match='value must be finite'):
        validate_number(value, 'value', 0, minimum_inclusive=True)


@pytest.mark.parametrize('identifier,valid', [
    ('', False), ('a', True), ('A' * 64, True), ('A' * 65, False),
    ('0_a-Z', True), ('_a', False), ('-a', False), ('a/b', False), ('ä', False),
])
def test_identifier_length_and_alphabet(identifier: str, valid: bool):
    if valid:
        validate_identifier(identifier, 'Case ID')
    else:
        with pytest.raises(CalibrationError, match='Case ID must have 1–64 ASCII'):
            validate_identifier(identifier, 'Case ID')


@pytest.mark.parametrize('fit,extra', [
    (fit_qualified_overlap, {}), (fit_qualified_substrate, {}),
    (fit_qualified_sidewall, {'validation_gaps_um': ['0.2']}),
    (fit_qualified_fringe, {'validation_offsets_um': ['0.2']}),
])
@pytest.mark.parametrize('budget', [True, False, 'false', 10 ** 400, math.nan, math.inf, 0, -1])
def test_report_api_rejects_invalid_budget_before_reading_evidence(
        tmp_path: Path, fit: Callable[..., Any], extra: Dict[str, Any], budget: Any):
    # Python callers must get the same domain error as CLI validation. Missing
    # evidence ensures a boolean budget cannot silently proceed as one farad.
    output = tmp_path / 'output'
    with pytest.raises(CalibrationError, match='residual_budget_f must be finite, greater than 0'):
        fit(tmp_path / 'study', tmp_path / 'qualification', output, budget, **extra)
    assert not output.exists()


@pytest.mark.parametrize('limit', [0, 0.5, math.nextafter(1.0, -math.inf)])
def test_condition_bound_has_one_inclusive_diagnostic(limit: float):
    with pytest.raises(CalibrationError, match='max_condition_number must be finite, at least 1'):
        LengthFitPolicy(1e-18, max_condition_number=limit)
