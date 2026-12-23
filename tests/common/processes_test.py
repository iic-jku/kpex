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
from __future__ import annotations

import multiprocessing
import os
from pathlib import Path
import time
from typing import Callable, Dict, Optional
from unittest import mock

import allure
import pytest

from kpex.common import processes
from kpex.common.processes import ProcessError, results_of_processes, usable_core_count

pytestmark = [allure.parent_suite('Unit Tests'), allure.tag('Processes')]


# ------------------------------------------------------------------------------------- run in the processes


def squares(offset: int) -> Callable[[int], int]:
    def square(index: int) -> int:
        if index == 0:
            time.sleep(0.2)  # NOTE: so that the other process has the later results first
        return offset + index ** 2

    return square


def ending_at(last_index: int, exit_code: Optional[int]) -> Callable[[int], int]:
    """
    :param exit_code: None for an exception
    """
    def end(index: int) -> int:
        if index < last_index:
            return index
        if exit_code is None:
            raise ValueError('no such task')
        os._exit(exit_code)

    return end


# ----------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize('task_count,process_count', [
    (0, 2),
    (1, 2),  # fewer tasks than processes
    (7, 1),
    (7, 2),
])
def test_results_are_in_the_order_of_the_tasks(task_count: int, process_count: int):
    results = list(results_of_processes(squares, (100,), task_count, process_count))
    assert results == [100 + index ** 2 for index in range(task_count)]
    assert not multiprocessing.active_children()


@pytest.mark.parametrize('exit_code,reported_code', [(3, 3), (None, 1)])
def test_process_that_ends_early_is_an_error(exit_code: Optional[int], reported_code: int):
    # NOTE: a normal end of the other process, or results so far, must not hide it
    with pytest.raises(ProcessError, match=f"exit code {reported_code}"):
        list(results_of_processes(ending_at, (3, exit_code), task_count=5, process_count=2))
    assert not multiprocessing.active_children()


def test_no_process_outlives_an_error_of_the_caller():
    results = results_of_processes(squares, (0,), task_count=1000, process_count=2)
    assert next(results) == 0
    results.close()
    assert not multiprocessing.active_children()


@pytest.mark.parametrize('text_by_name,expected', [
    ({}, 8),  # e.g. on macOS and Windows
    ({'cpu.max': 'max 100000\n'}, 8),
    ({'cpu.max': '250000 100000\n'}, 2),
    ({'cpu.max': '50000 100000\n'}, 1),  # less than a core
    ({'cpu.max': '1600000 100000\n'}, 8),  # more than the cores
    ({'cpu.max': 'unknown\n'}, 8),
    ({'cpu/cpu.cfs_quota_us': '-1\n', 'cpu/cpu.cfs_period_us': '100000\n'}, 8),
    ({'cpu/cpu.cfs_quota_us': '300000\n', 'cpu/cpu.cfs_period_us': '100000\n'}, 3),
])
def test_usable_cores_are_within_the_limit_of_the_container(text_by_name: Dict[str, str], expected: int,
                                                            tmp_path: Path):
    (tmp_path / 'cpu').mkdir()
    for name, text in text_by_name.items():
        (tmp_path / name).write_text(text, encoding='utf-8')
    with mock.patch.object(processes, '_CGROUP', tmp_path), \
         mock.patch.object(os, 'sched_getaffinity', lambda pid: set(range(8)), create=True):
        assert usable_core_count() == expected


def test_usable_cores_without_affinity_are_those_of_the_machine(tmp_path: Path):
    with mock.patch.object(processes, '_CGROUP', tmp_path), mock.patch.object(processes, 'os') as system:
        del system.sched_getaffinity
        for count, expected in ((6, 6), (None, 1)):
            system.cpu_count.return_value = count
            assert usable_core_count() == expected
