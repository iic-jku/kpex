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
Tests that need a tool are skipped without it, or fail where it is required
"""

from typing import *
from unittest import mock

import allure
import pytest

from tests.common.required_tools import outcome_of, skip_or_fail
from tests.conftest import pytest_runtest_setup

pytestmark = [allure.parent_suite('Unit Tests'), allure.tag('Tools')]

OUTCOMES = [(None, pytest.skip.Exception), ('false', pytest.skip.Exception), ('true', pytest.fail.Exception)]


def require(monkeypatch: pytest.MonkeyPatch, tool: str, value: Optional[str]):
    """
    :param value: of KPEX_TESTS_REQUIRE_<tool>, None if it isn't set
    """
    if value is None:
        monkeypatch.delenv(f'KPEX_TESTS_REQUIRE_{tool}', raising=False)
    else:
        monkeypatch.setenv(f'KPEX_TESTS_REQUIRE_{tool}', value)


@pytest.mark.parametrize('value, outcome', OUTCOMES)
def test_missing_tool(monkeypatch: pytest.MonkeyPatch, value: Optional[str], outcome: Type[BaseException]):
    require(monkeypatch, 'OTHER', 'true')
    require(monkeypatch, 'MAGIC', value)
    assert outcome_of(lambda: skip_or_fail('MAGIC', 'not installed')) == (outcome, 'not installed')


@pytest.mark.parametrize('value', ['', '1', 'True'])
def test_unknown_value_is_no_silent_skip(monkeypatch: pytest.MonkeyPatch, value: str):
    require(monkeypatch, 'MAGIC', value)
    assert outcome_of(lambda: skip_or_fail('MAGIC', 'not installed')) == (
        ValueError, f"KPEX_TESTS_REQUIRE_MAGIC is {value!r} instead of 'true' or 'false'")


def outcome_of_setup(marker: str, exe_path: Optional[str]) -> Tuple[Optional[Type[BaseException]], str]:
    """
    What pytest does before a test with the marker

    :param exe_path: the KLayout executable, None without one
    """
    item = mock.Mock(spec=pytest.Item)
    item.get_closest_marker.side_effect = {marker: getattr(pytest.mark, marker).mark}.get
    with mock.patch('tests.common.lvsdb_fixtures.klayout_exe_path', return_value=exe_path):
        return outcome_of(lambda: pytest_runtest_setup(item))


@pytest.mark.parametrize('value, outcome', OUTCOMES)
def test_missing_klayout_executable(monkeypatch: pytest.MonkeyPatch, value: Optional[str],
                                    outcome: Type[BaseException]):
    require(monkeypatch, 'KLAYOUT', value)
    assert outcome_of_setup('klayout_exe', None) == (outcome, 'needs the KLayout executable (KPEX_KLAYOUT_EXE)')


@pytest.mark.parametrize('marker, exe_path', [('klayout_exe', 'klayout'), ('slow', None)])
def test_runs_with_klayout_executable_or_without_the_marker(monkeypatch: pytest.MonkeyPatch, marker: str,
                                                            exe_path: Optional[str]):
    require(monkeypatch, 'KLAYOUT', 'true')
    assert outcome_of_setup(marker, exe_path) == (None, '')
