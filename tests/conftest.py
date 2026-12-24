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

"""Hooks shared by all tests."""

from __future__ import annotations

import multiprocessing
import sys
from typing import *

import pytest

FAILED = pytest.StashKey[bool]()


# NOTE: first, before the fixtures of the test, which may need the tool too
@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item: pytest.Item):
    """
    Skips tests with the markers klayout_exe and vacask without the tool, or fails them where it is required.
    By these markers, CI selects them for the job that has the tools
    """
    # NOTE: imports only for these tests, as this file also applies to the smoke tests, which test the installed kpex
    if item.get_closest_marker('klayout_exe') is not None:
        from tests.common.lvsdb_fixtures import klayout_exe_path
        from tests.common.required_tools import skip_or_fail
        if klayout_exe_path() is None:
            skip_or_fail('KLAYOUT', 'needs the KLayout executable (KPEX_KLAYOUT_EXE)')
    if item.get_closest_marker('vacask') is not None:
        from tests.common.required_tools import skip_or_fail
        from tests.common.vacask import VACASK_EXE
        if VACASK_EXE is None:
            skip_or_fail('VACASK', 'vacask is not on PATH')


# NOTE: innermost (trylast), so that the Allure plugin, which attaches the captured output of the teardown
#       report, sees the change
@pytest.hookimpl(hookwrapper=True, trylast=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo) -> Generator[None, Any, None]:
    """
    Drops the captured stdout of passing tests from their teardown report, so that the Allure report
    doesn't attach it: there it is the console copy of the log records, which the report attaches as the
    log (~25 MB per report); failing tests keep both
    """
    report: pytest.TestReport = (yield).get_result()
    if report.failed:
        item.stash[FAILED] = True
    elif report.when == 'teardown' and not item.stash.get(FAILED, False):
        report.sections = [(title, content) for title, content in report.sections
                           if not title.startswith('Captured stdout')]


# NOTE: last, as the fixtures of the test can still use processes
@pytest.hookimpl(trylast=True)
def pytest_runtest_teardown():
    """
    Ends the resource tracker of multiprocessing, a process that otherwise lives as long as the one that has started
    others, here pytest. On Linux, the tests of the resource guard would take it for one of their command
    """
    module = sys.modules.get('multiprocessing.resource_tracker', None)
    if module is None:
        return
    for process in multiprocessing.active_children():  # NOTE: of a failed test. The tracker would wait for their end
        process.kill()
        process.join()
    module._resource_tracker._stop()  # NOTE: does nothing if there is none. There is no public function for it
