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
Work split over processes of this Python interpreter
"""

from __future__ import annotations

import multiprocessing
from multiprocessing.connection import Connection, wait
import os
from pathlib import Path
import pickle
import signal
from typing import Any, Callable, Dict, Final, Iterator, Optional, Tuple, TypeVar

Result = TypeVar('Result')

_CGROUP: Final[Path] = Path('/sys/fs/cgroup')

_MAX_EXIT_SECONDS: Final[float] = 2.0  # from the end of the results of a process to its exit


class ProcessError(Exception):
    """
    A process ended before its work was done
    """


def _cgroup_core_limit(cgroup: Path) -> Optional[float]:
    """
    :param cgroup: the directory of the cgroup, in a container that of its own one
    :return: the cores' worth of time that the processes of the cgroup get, None without a limit
    """
    for names in (('cpu.max',), ('cpu/cpu.cfs_quota_us', 'cpu/cpu.cfs_period_us')):  # of cgroup v2 and v1
        try:
            quota, period = map(int, ' '.join((cgroup / name).read_text(encoding='utf-8') for name in names).split())
        except (OSError, ValueError):  # NOTE: v2 has 'max' without a limit
            continue
        if quota > 0 and period > 0:  # NOTE: v1 has -1 without a limit
            return quota / period
    return None


def usable_core_count() -> int:
    """
    :return: the cores that this process can use: those that it may run on, within the limit of its container
    """
    cores = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count() or 1
    limit = _cgroup_core_limit(_CGROUP)
    return cores if limit is None else max(1, min(cores, int(limit)))


def _work(results: Connection, preparation: Connection, next_task: Any, task_count: int):
    """
    What each process runs: the next task that no other one has, until there are none left

    :param preparation: gives the pickled function that prepares the work, with its arguments
    :param next_task: a number that the processes share (see multiprocessing.Value)
    """
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # NOTE: Ctrl-C is for the parent, which ends the processes
    prepare, arguments = pickle.loads(preparation.recv_bytes())
    function = prepare(*arguments)
    while True:
        with next_task.get_lock():
            task_index = next_task.value
            next_task.value += 1
        if task_index >= task_count:
            results.send(None)
            return
        results.send((task_index, function(task_index)))


def _error_of_ended_process(process: multiprocessing.process.BaseProcess, process_count: int) -> ProcessError:
    process.join(_MAX_EXIT_SECONDS)  # NOTE: for its exit code. It may even live on, if only its pipe is broken
    exit_code = '' if process.exitcode is None else f", with exit code {process.exitcode}"
    return ProcessError(f"One of {process_count} processes ended before its work was done{exit_code}. "
                        f"If the memory was short, use fewer")


def results_of_processes(prepare: Callable[..., Callable[[int], Result]],
                         arguments: Tuple[Any, ...],
                         task_count: int,
                         process_count: int) -> Iterator[Result]:
    """
    :param prepare: a function of a module, which each process imports anew. Called once in each with the arguments,
                    it returns what gives the result of a task by its index
    :return: the results in the order of the tasks, whichever processes have them
    :raise ProcessError: if a process doesn't start or ends early, e.g. as the system stops it for lack of memory
    """
    # NOTE: new processes rather than forks, which can block if this one has threads, and alike on all platforms
    context = multiprocessing.get_context('spawn')
    next_task = context.Value('q', 0)
    pickled_preparation = pickle.dumps((prepare, arguments), pickle.HIGHEST_PROTOCOL)  # NOTE: once for all
    process_by_connection: Dict[Connection, multiprocessing.process.BaseProcess] = {}
    preparation_by_connection: Dict[Connection, Connection] = {}
    try:
        for _ in range(process_count):
            receiver, sender = context.Pipe(duplex=False)
            preparation_receiver, preparation_sender = context.Pipe(duplex=False)
            # NOTE: without the preparation, as start can block forever on large arguments if the process ends
            #       before it has read them (in Python 3.12, which keeps its own copy of the reading end open)
            process = context.Process(target=_work, args=(sender, preparation_receiver, next_task, task_count),
                                      daemon=True)
            process_by_connection[receiver] = process
            preparation_by_connection[receiver] = preparation_sender
            try:
                process.start()
            except OSError as exc:
                raise ProcessError(f"Failed to start one of {process_count} processes: {exc}. "
                                   f"If the memory was short, use fewer") from exc
            finally:
                # NOTE: so that the other ends notice the end of the process
                sender.close()
                preparation_receiver.close()
        for receiver, preparation_sender in preparation_by_connection.items():
            try:
                preparation_sender.send_bytes(pickled_preparation)
            except OSError as exc:
                raise _error_of_ended_process(process_by_connection[receiver], process_count) from exc

        working = dict(process_by_connection)
        waiting: Dict[int, Result] = {}  # for those of the tasks before them
        task_index = 0
        while task_index < task_count:
            for receiver in wait(list(working)):
                try:
                    message = receiver.recv()
                except (EOFError, OSError) as exc:  # NOTE: OSError if it ends in the middle of a message
                    raise _error_of_ended_process(working[receiver], process_count) from exc
                if message is None:
                    del working[receiver]
                else:
                    waiting[message[0]] = message[1]
            while task_index in waiting:
                yield waiting.pop(task_index)
                task_index += 1
    finally:
        for receiver, process in process_by_connection.items():
            receiver.close()
            preparation_by_connection[receiver].close()
            if process.pid is not None:
                process.terminate()  # NOTE: those that are done have no work left, only their exit
                process.join()
