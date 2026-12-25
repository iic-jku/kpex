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
from multiprocessing import resource_tracker, spawn
from multiprocessing.connection import Connection, wait
import os
from pathlib import Path
import shutil
import sys
import threading
import time
from typing import Any, Callable, Dict, Final, Iterator, List, Optional, Tuple, Type
from unittest import mock

import allure
import pytest

from kpex.common import processes
from kpex.common.processes import ProcessError, results_of_processes, usable_core_count

pytestmark = [allure.parent_suite('Unit Tests'), allure.tag('Processes')]

LARGE: Final[bytes] = b'0' * 10_000_000


# ------------------------------------------------------------------------------------- run in the processes


def squares(offset: int) -> Callable[[int], int]:
    def square(index: int) -> int:
        if index == 0:
            time.sleep(0.2)  # NOTE: so that the other process has the later results first
        return offset + index ** 2

    return square


def doubled() -> Callable[[bytes], bytes]:
    return lambda task: task * 2


def ending_at(last_index: int, exit_code: Optional[int]) -> Callable[[int], Any]:
    """
    :param exit_code: None for a result that can't be sent
    """
    def end(index: int) -> Any:
        if index < last_index:
            return index
        if exit_code is None:
            return lambda: index
        os._exit(exit_code)

    return end


class ErrorOfTask(Exception):
    """
    An error that can't be pickled, as its class takes other arguments than the message
    """
    def __init__(self, index: int, reason: str):
        super().__init__(f"task {index} fails: {reason}")


def failing_from(first_index: int, error_class: Type[Exception]) -> Callable[[int], int]:
    def fail(index: int) -> int:
        if index < first_index:
            time.sleep(0.2)  # NOTE: so that the other process fails before this result
            return index
        raise ErrorOfTask(index, 'too large') if error_class is ErrorOfTask else error_class(f"task {index} fails")

    return fail


def failing_at_once(error_by_index: Dict[int, Type[Exception]], path_of_failure: Path) -> Callable[[int], int]:
    """
    :param path_of_failure: of a file that tells the other tasks that the second one fails
    """
    def fail(index: int) -> int:
        if index == 1:
            path_of_failure.touch()
        else:
            while not path_of_failure.exists():
                time.sleep(0.01)
            time.sleep(0.6 if index == 0 else 0.3)  # NOTE: the failure has arrived by then. The first task is the last
        if index in error_by_index:
            raise error_by_index[index](f"task {index} fails")
        return index

    return fail


class ResultThatEndsItsProcess:
    """
    A result that is too large for the buffer of a pipe, whose process ends soon after it starts to send it
    """
    def __reduce__(self) -> Tuple[Any, ...]:
        threading.Timer(0.5, os._exit, (3,)).start()
        return bytes, (LARGE,)


def ending_while_sending(last_index: int) -> Callable[[int], Any]:
    return lambda index: index if index < last_index else ResultThatEndsItsProcess()


def without_results(results: Connection, *_: Any):
    """
    In place of the work of a process: breaks its pipe, but lives on
    """
    results.close()
    time.sleep(10)


# ----------------------------------------------------------------------------------------------------------


def unmakeable_from(first_index: int, made: List[int]) -> Iterator[int]:
    """
    :param made: gets the tasks as they are made
    """
    for index in range(first_index):
        made.append(index)
        yield index
    raise RuntimeError(f"task {first_index} can't be made")


def wait_for_all(connections: List[Connection]) -> List[Connection]:
    """
    In place of wait: the results of all processes arrive at once, that of the last task first
    """
    while len(wait(connections)) < len(connections):
        time.sleep(0.01)
    return connections[::-1]


@pytest.mark.parametrize('task_count,process_count', [
    (0, 2),
    (1, 2),  # fewer tasks than processes
    (7, 1),
    (7, 2),
])
def test_results_are_in_the_order_of_the_tasks(task_count: int, process_count: int):
    results = list(results_of_processes(squares, (100,), range(task_count), process_count))
    assert results == [100 + index ** 2 for index in range(task_count)]
    assert not multiprocessing.active_children()


# NOTE: neither fits into the buffer of a pipe, so a process that sends one must not get the next task meanwhile
def test_large_tasks_and_results_do_not_block_each_other():
    tasks = [bytes([index]) * 1_000_000 for index in range(6)]
    assert list(results_of_processes(doubled, (), tasks, process_count=2)) == [task * 2 for task in tasks]


def test_tasks_are_made_when_a_process_is_free():
    made: List[int] = []

    def tasks() -> Iterator[int]:
        for index in range(100):
            made.append(index)
            yield index

    results = results_of_processes(squares, (0,), tasks(), process_count=1)
    for index in range(5):
        assert next(results) == index ** 2
        assert len(made) <= index + 3  # that of the process, and the one after it
    results.close()
    assert not multiprocessing.active_children()


def test_error_while_a_task_is_made_ends_the_processes():
    def tasks() -> Iterator[int]:
        yield from range(3)
        raise ValueError('no more tasks')

    with pytest.raises(ValueError, match='no more tasks'):
        list(results_of_processes(squares, (0,), tasks(), process_count=2))
    assert not multiprocessing.active_children()


@pytest.mark.parametrize('exit_code,reported_code', [(3, 3), (None, 1)])
def test_process_that_ends_early_is_an_error(exit_code: Optional[int], reported_code: int):
    # NOTE: a normal end of the other process, or results so far, must not hide it
    with pytest.raises(ProcessError, match=f"exit code {reported_code}"):
        list(results_of_processes(ending_at, (3, exit_code), range(5), process_count=2))
    assert not multiprocessing.active_children()


# NOTE: the second task fails before the first one is done, and so may the third one
@pytest.mark.parametrize('error_class,raised_class,message', [
    (ValueError, ValueError, 'task 1 fails'),
    (ErrorOfTask, RuntimeError, 'ErrorOfTask: task 1 fails: too large'),
])
def test_error_of_a_task_is_raised_in_its_turn(error_class: Type[Exception], raised_class: Type[Exception],
                                               message: str):
    results = results_of_processes(failing_from, (1, error_class), range(5), process_count=2)
    assert next(results) == 0
    with pytest.raises(raised_class) as raised:
        next(results)
    assert str(raised.value) == message
    note, = raised.value.__notes__
    assert 'In another process' in note and 'in fail' in note  # NOTE: where it was raised
    assert not multiprocessing.active_children()


def test_error_of_a_task_is_not_hidden_by_a_later_one_that_cannot_be_made():
    made: List[int] = []
    results = results_of_processes(failing_from, (0, ValueError), unmakeable_from(2, made), process_count=1)
    with pytest.raises(ValueError, match='task 0 fails'):
        next(results)
    assert made == [0, 1]
    assert not multiprocessing.active_children()


# NOTE: when the second task has failed, the next one is made, but neither may it go to a process, nor may the one after
#       it be made. The first task is still at work then, and its result comes first. The third task ends its process:
#       it must not start with two processes, and with three, it is at work already
@pytest.mark.parametrize('process_count', [2, 3])
def test_error_of_a_task_is_not_hidden_by_later_ones(process_count: int, tmp_path: Path):
    made: List[int] = []
    results = results_of_processes(failing_at_once, ({1: ValueError, 2: MemoryError}, tmp_path / 'failure'),
                                   unmakeable_from(process_count + 1, made), process_count)
    assert next(results) == 0
    with pytest.raises(ValueError, match='task 1 fails'):
        next(results)
    assert made == list(range(process_count + 1))
    assert not multiprocessing.active_children()


# NOTE: for two processes, the result of the first task asks for further ones, and for three, one of them ends
@pytest.mark.parametrize('process_count', [2, 3])
def test_error_of_a_task_counts_before_what_arrives_with_it(process_count: int, tmp_path: Path):
    results = results_of_processes(failing_at_once, ({1: ValueError, 2: MemoryError}, tmp_path / 'failure'),
                                   unmakeable_from(process_count + 1, []), process_count)
    with mock.patch.object(processes, 'wait', wait_for_all):
        assert next(results) == 0
        with pytest.raises(ValueError, match='task 1 fails'):
            next(results)
    assert not multiprocessing.active_children()


@pytest.mark.parametrize('first_error,raised_class,message', [
    (KeyError, KeyError, 'task 0 fails'),
    (MemoryError, ProcessError, 'If the memory was short, use fewer'),
])
def test_error_of_an_earlier_task_counts_before_that_which_arrived_first(
        first_error: Type[Exception], raised_class: Type[Exception], message: str, tmp_path: Path):
    results = results_of_processes(failing_at_once, ({0: first_error, 1: ValueError}, tmp_path / 'failure'),
                                   range(5), process_count=2)
    with pytest.raises(raised_class, match=message):
        next(results)
    assert not multiprocessing.active_children()


def test_process_short_of_memory_is_an_error_that_advises_fewer():
    with pytest.raises(ProcessError, match='exit code 1. If the memory was short, use fewer'):
        list(results_of_processes(failing_from, (1, MemoryError), range(3), process_count=2))
    assert not multiprocessing.active_children()


def test_process_that_ends_while_it_sends_a_result_is_an_error():
    results = results_of_processes(ending_while_sending, (1,), range(2), process_count=1)
    assert next(results) == 0
    # NOTE: nobody receives the next result until the process has ended, so only the start of it arrives
    for process in multiprocessing.active_children():
        process.join()
    with pytest.raises(ProcessError, match='exit code 3'):
        next(results)
    assert not multiprocessing.active_children()


def test_process_that_lives_on_without_its_pipe_is_an_error():
    with mock.patch.object(processes, '_work', without_results), \
         mock.patch.object(processes, '_MAX_EXIT_SECONDS', 0.1), \
         pytest.raises(ProcessError, match='ended before its work was done. If'):
        list(results_of_processes(squares, (0,), range(1), process_count=1))
    assert not multiprocessing.active_children()


@pytest.mark.skipif(sys.platform == 'win32', reason='needs a program that ends at once, whatever its arguments')
def test_process_that_ends_while_it_starts_is_an_error():
    # NOTE: the arguments are too large for the buffer of a pipe, and the process ends without reading them.
    #       Whether it ends before or after start returns is a matter of time
    resource_tracker.ensure_running()  # NOTE: a process of the same program, which should be the right one
    python = spawn.get_executable()
    spawn.set_executable(shutil.which('false'))
    try:
        with pytest.raises(ProcessError, match='(?i)one of 2 processes'):
            list(results_of_processes(squares, (LARGE,), range(1), process_count=2))
    finally:
        spawn.set_executable(python)
    assert not multiprocessing.active_children()


def test_failure_to_start_second_process_ends_the_first():
    process_type = multiprocessing.get_context('spawn').Process
    start = process_type.start
    started: List[multiprocessing.process.BaseProcess] = []
    failure = OSError('process limit reached')

    def start_once(process: multiprocessing.process.BaseProcess):
        if started:
            raise failure
        start(process)
        started.append(process)

    tasks = iter(range(3))
    with mock.patch.object(process_type, 'start', start_once), \
         pytest.raises(ProcessError, match='Failed to start one of 2 processes: process limit reached') as raised:
        list(results_of_processes(squares, (0,), tasks, process_count=2))
    assert raised.value.__cause__ is failure
    assert started[0].exitcode is not None
    assert next(tasks) == 0


def test_no_process_outlives_an_error_of_the_caller():
    results = results_of_processes(squares, (0,), range(1000), process_count=2)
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
