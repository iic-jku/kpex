#
# --------------------------------------------------------------------------------
# SPDX-FileCopyrightText: 2024-2025 Martin Jan Köhler and Harald Pretl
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
"""Bounded process execution shared by solver backends.

The caller owns resource isolation. This runner limits elapsed time and stops
non-detached descendants on cancellation; it does not impose a memory limit.
"""

from dataclasses import dataclass
import math
import os
import signal
import subprocess
import sys
import threading
import time
from typing import Mapping, Optional, Sequence, Tuple

from ..log import subproc


@dataclass(frozen=True)
class SolverRunResult:
    arguments: Tuple[str, ...]
    returncode: Optional[int]
    duration_seconds: float


class SolverExecutionError(Exception):
    def __init__(self, message: str, *, result: SolverRunResult):
        super().__init__(message)
        self.result = result


class SolverTimeoutError(SolverExecutionError):
    """The process exceeded its deadline."""


class SolverCancelledError(SolverExecutionError):
    """The owner cancelled the process."""


def _stop_process(proc: subprocess.Popen, *, include_exited_group: bool = False):
    """Stop the owned process group, including non-detached solver children."""
    if proc.poll() is not None and not include_exited_group:
        proc.wait()
        return
    if os.name == 'posix':
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=0.2)
            except subprocess.TimeoutExpired:
                pass
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except PermissionError:
            # Darwin's killpg excludes zombies and can return EPERM when only
            # exited members remain (xnu/bsd/kern/kern_sig.c, killpg1). The
            # group belongs to this child; never suppress denial for a live
            # leader, or apply this Darwin teardown rule on other platforms.
            if sys.platform != 'darwin' or proc.poll() is None:
                raise
    elif proc.poll() is None:
        # Windows has no POSIX process groups. taskkill /T terminates descendants.
        subprocess.run(['taskkill', '/PID', str(proc.pid), '/T', '/F'],
                       stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, timeout=5, check=False)
        if proc.poll() is None:
            proc.kill()
    proc.wait()


def run_solver(arguments: Sequence[str], log_path: str, *, name: str,
               timeout_seconds: Optional[float] = None, cwd: Optional[str] = None,
               env: Optional[Mapping[str, str]] = None,
               cancel_event: Optional[threading.Event] = None) -> SolverRunResult:
    args = list(arguments)
    if not args or any(not isinstance(value, str) or not value or '\0' in value for value in args):
        raise ValueError('Solver arguments must be nonempty strings without NUL characters')
    if timeout_seconds is not None and (isinstance(timeout_seconds, bool)
            or not math.isfinite(timeout_seconds) or not 0 < timeout_seconds <= threading.TIMEOUT_MAX):
        raise ValueError('Solver timeout must be positive, finite and within the platform limit')
    if cancel_event is not None and cancel_event.is_set():
        raise SolverCancelledError(f'{name} cancelled before launch', result=SolverRunResult(tuple(args), None, 0))
    start = time.monotonic()
    timed_out = threading.Event()
    cancelled = threading.Event()
    finished = threading.Event()
    watchdog: Optional[threading.Thread] = None

    # Open the log first: an unwritable log must not leave a running solver.
    try:
        log_file = open(log_path, 'w', encoding='utf-8')
    except OSError as exc:
        result = SolverRunResult(tuple(args), None, time.monotonic() - start)
        raise SolverExecutionError(f'Could not open {name} log: {exc}', result=result) from exc
    proc: Optional[subprocess.Popen] = None
    try:
        with log_file as f:
            try:
                proc = subprocess.Popen(args,
                                        stdin=subprocess.DEVNULL,
                                        stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT,
                                        text=True,
                                        encoding='utf-8',
                                        errors='replace',
                                        cwd=cwd,
                                        env=env,
                                        start_new_session=os.name == 'posix')
            except OSError as exc:
                result = SolverRunResult(tuple(args), None, time.monotonic() - start)
                raise SolverExecutionError(f'Could not start {name}: {exc}', result=result) from exc

            def watch_process():
                while not finished.wait(0.02):
                    if cancel_event is not None and cancel_event.is_set():
                        cancelled.set()
                        _stop_process(proc, include_exited_group=True)
                        return
                    if timeout_seconds is not None and time.monotonic() - start >= timeout_seconds:
                        timed_out.set()
                        _stop_process(proc, include_exited_group=True)
                        return

            try:
                if timeout_seconds is not None or cancel_event is not None:
                    watchdog = threading.Thread(target=watch_process, daemon=True)
                    watchdog.start()
                while True:
                    line = proc.stdout.readline()
                    if not line:
                        break
                    f.write(line)
                    f.flush()
                    subproc(line.rstrip('\r\n'))
                proc.wait()
            finally:
                finished.set()
                if watchdog is not None and watchdog.ident is not None:
                    watchdog.join()
                try:
                    _stop_process(proc)
                finally:
                    proc.stdout.close()
    except OSError as exc:
        result = SolverRunResult(tuple(args), proc.returncode if proc is not None else None,
                                    time.monotonic() - start)
        raise SolverExecutionError(f'Could not capture {name} output: {exc}', result=result) from exc

    duration = time.monotonic() - start
    result = SolverRunResult(tuple(args), proc.returncode, duration)


    if cancelled.is_set():
        raise SolverCancelledError(f'{name} cancelled, see log file: {log_path}', result=result)
    if timed_out.is_set():
        raise SolverTimeoutError(
            f'{name} exceeded timeout of {timeout_seconds:g}s after {duration:.4g}s, '
            f'see log file: {log_path}', result=result)
    if proc.returncode != 0:
        raise SolverExecutionError(f'{name} failed with exit code {proc.returncode}; see log file: {log_path}', result=result)
    return result
