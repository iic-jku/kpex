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


"""
Tests that need a tool are skipped without it, or fail where CI installs the tool: there, skipped tests would
hide that its installation broke
"""

import os
from typing import *

import pytest


def skip_or_fail(tool: str, reason: str) -> NoReturn:
    """
    Skips the test that needs the missing tool. With KPEX_TESTS_REQUIRE_<tool>=true, the test fails instead

    :param tool: as in the name of the variable, e.g. MAGIC
    :param reason: what is missing
    """
    variable = f'KPEX_TESTS_REQUIRE_{tool}'
    match os.environ.get(variable, 'false'):
        case 'true': pytest.fail(reason)
        case 'false': pytest.skip(reason)
        case value: raise ValueError(f"{variable} is {value!r} instead of 'true' or 'false'")


def outcome_of(function: Callable[[], Any]) -> Tuple[Optional[Type[BaseException]], str]:
    """
    For tests of such conditions. pytest.raises(pytest.fail.Exception) lets an unexpected skip pass, which would
    skip the test of the condition, too, instead of failing it

    :return: what the function ends a test with, and its message, None if the test goes on
    """
    try:
        function()
    except (pytest.skip.Exception, pytest.fail.Exception, ValueError) as exc:
        return type(exc), str(exc)
    return None, ''
