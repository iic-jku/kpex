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

"""Shared calibration input validation and its domain error."""

import math
import re
from typing import Any, Optional


class CalibrationError(Exception):
    """A calibration request or its technology could not be prepared."""


def validate_identifier(value: str, where: str):
    if re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}', value) is None:
        raise CalibrationError(f'{where} must have 1–64 ASCII letters, digits, underscores or hyphens and start with a letter or digit')


def validate_number(value: Any, name: str, minimum: float, maximum: Optional[float] = None,
                    minimum_inclusive: bool = False):
    """Require a finite number above the lower bound and at most the optional upper bound.

    Booleans are not numerical option values. The lower bound is strict unless
    explicitly inclusive; an upper bound is always inclusive.
    """
    try:
        valid = (not isinstance(value, bool) and isinstance(value, (int, float))
                 and math.isfinite(value) and (value >= minimum if minimum_inclusive else value > minimum)
                 and (maximum is None or value <= maximum))
    except OverflowError:
        valid = False
    if not valid:
        relation = 'at least' if minimum_inclusive else 'greater than'
        bound = '' if maximum is None else f' and at most {maximum:g}'
        raise CalibrationError(f'{name} must be finite, {relation} {minimum:g}{bound}')
