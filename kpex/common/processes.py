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

from dataclasses import dataclass
import multiprocessing
from multiprocessing.connection import Connection, wait
import os
from pathlib import Path
import pickle
import signal
import traceback
from typing import Any, Callable, Dict, Final, Iterable, Iterator, List, Optional, Tuple, TypeVar

Task = TypeVar('Task')
Result = TypeVar('Result')

_CGROUP: Final[Path] = Path('/sys/fs/cgroup')

_MAX_EXIT_SECONDS: Final[float] = 2.0  # from the end of the results of a process to its exit


class ProcessError(Exception):
    """
    A process ended before its work was done
    """


@dataclass(frozen=True)
class _Failure:
    """
    In place of the result of a task
    """
    error: Exception

    @classmethod
    def of(cls, error: Exception) -> _Failure:
        """
        :param error: that is being handled
        """
        try:
            pickle.loads(pickle.dumps(error))
        except Exception:  # NOTE: e.g. a TypeError, where its class takes other arguments than the message
            error = RuntimeError(f"{type(error).__name__}: {error}")
        error.add_note(f"In another process:\n{traceback.format_exc()}")  # NOTE: as no traceback can be pickled
        return cls(error)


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


def _work(results: Connection, tasks: Connection):
    """
    What each process runs: one task after the other, until there are none left

    :param tasks: gives the pickled function that prepares the work, with its arguments, then each pickled task
    """
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # NOTE: Ctrl-C is for the parent, which ends the processes
    prepare, arguments = pickle.loads(tasks.recv_bytes())
    function = prepare(*arguments)
    while True:
        try:
            pickled_task = tasks.recv_bytes()
        except EOFError:  # NOTE: also if the parent has ended
            return
        try:
            result = function(pickle.loads(pickled_task))
        except MemoryError:  # NOTE: ends the process, so that the parent advises to use fewer
            raise
        except Exception as exc:
            result = _Failure.of(exc)
        results.send(result)


def _error_of_ended_process(process: multiprocessing.process.BaseProcess, process_count: int) -> ProcessError:
    process.join(_MAX_EXIT_SECONDS)  # NOTE: for its exit code. It may even live on, if only its pipe is broken
    exit_code = '' if process.exitcode is None else f", with exit code {process.exitcode}"
    return ProcessError(f"One of {process_count} processes ended before its work was done{exit_code}. "
                        f"If the memory was short, use fewer")


def results_of_processes(prepare: Callable[..., Callable[[Task], Result]],
                         arguments: Tuple[Any, ...],
                         tasks: Iterable[Task],
                         process_count: int) -> Iterator[Result]:
    """
    :param prepare: a function of a module, which each process imports anew. Called once in each with the arguments,
                    it returns what gives the result of a task
    :param tasks: each goes to the next process that is free, and is only made shortly before that, so that they never
                  take memory all at once
    :return: the results in the order of the tasks, whichever processes have them. Where the function raises an
             exception for a task, so does this in its turn, as if there were no other process. No further task is
             made then
    :raise ProcessError: if a process doesn't start or ends early, e.g. as the system stops it for lack of memory
    """
    # NOTE: new processes rather than forks, which can block if this one has threads, and alike on all platforms
    context = multiprocessing.get_context('spawn')
    pickled_preparation = pickle.dumps((prepare, arguments), pickle.HIGHEST_PROTOCOL)  # NOTE: once for all
    pickled_tasks = enumerate(pickle.dumps(task, pickle.HIGHEST_PROTOCOL) for task in tasks)
    process_by_connection: Dict[Connection, multiprocessing.process.BaseProcess] = {}
    tasks_by_connection: Dict[Connection, Connection] = {}
    try:
        for _ in range(process_count):
            receiver, sender = context.Pipe(duplex=False)
            task_receiver, task_sender = context.Pipe(duplex=False)
            # NOTE: without the preparation, as start can block forever on large arguments if the process ends
            #       before it has read them (in Python 3.12, which keeps its own copy of the reading end open)
            process = context.Process(target=_work, args=(sender, task_receiver), daemon=True)
            process_by_connection[receiver] = process
            tasks_by_connection[receiver] = task_sender
            try:
                process.start()
            except OSError as exc:
                raise ProcessError(f"Failed to start one of {process_count} processes: {exc}. "
                                   f"If the memory was short, use fewer") from exc
            finally:
                # NOTE: so that the other ends notice the end of the process
                sender.close()
                task_receiver.close()

        def send(connection: Connection, message: bytes):
            try:
                tasks_by_connection[connection].send_bytes(message)
            except OSError as exc:
                raise _error_of_ended_process(process_by_connection[connection], process_count) from exc

        for receiver in process_by_connection:
            send(receiver, pickled_preparation)

        task_index_by_connection: Dict[Connection, int] = {}  # of the processes at work
        next_task = next(pickled_tasks, None)  # NOTE: ready before a process is free, which so needn't wait for it

        def send_next_task(connection: Connection):
            """
            :param connection: of a process that waits for it, as one that sends a large result would block, and so
                               would this one
            """
            nonlocal next_task
            if next_task is not None:
                task_index_by_connection[connection], message = next_task
                send(connection, message)
                next_task = next(pickled_tasks, None)

        for receiver in process_by_connection:
            send_next_task(receiver)
        waiting: Dict[int, Result] = {}  # for those of the tasks before them
        result_index = 0
        while task_index_by_connection:
            # NOTE: first all results that have arrived, in the order of the tasks. A further task could hide the
            #       failure of one of them, as making it can raise an error, and it can end its process
            free_connections: List[Connection] = []
            for receiver in sorted(wait(list(task_index_by_connection)), key=task_index_by_connection.__getitem__):
                try:
                    result = receiver.recv()
                except (EOFError, OSError) as exc:  # NOTE: OSError if it ends in the middle of a message
                    raise _error_of_ended_process(process_by_connection[receiver], process_count) from exc
                task_index = task_index_by_connection.pop(receiver)
                waiting[task_index] = result
                if isinstance(result, _Failure):  # NOTE: only the tasks before it matter now
                    next_task = None
                    task_index_by_connection = {connection: index
                                                for connection, index in task_index_by_connection.items()
                                                if index < task_index}
                    break
                free_connections.append(receiver)
            for receiver in free_connections:
                send_next_task(receiver)
            while result_index in waiting:
                result = waiting.pop(result_index)
                if isinstance(result, _Failure):
                    raise result.error
                yield result
                result_index += 1
    finally:
        for receiver, process in process_by_connection.items():
            receiver.close()
            tasks_by_connection[receiver].close()
            if process.pid is not None:
                process.terminate()  # NOTE: those that are done have no work left, only their exit
                process.join()
