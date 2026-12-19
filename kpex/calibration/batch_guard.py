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

"""Supervise one worker as PID 1 of its dedicated Linux container."""

from contextlib import ExitStack, suppress
from datetime import datetime, timezone
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
import time
from types import FrameType
from typing import Final, Optional, Sequence, Tuple

from ..common.field_solver import THREAD_ENVIRONMENT_KEYS
from .resource_limits import check_memory_limit
from .validation import CalibrationError, validate_number

_PROC: Final[Path] = Path('/proc')
_START_FREE: Final[int] = 12 * 1024 ** 3
_STOP_FREE: Final[int] = 10 * 1024 ** 3
_INTERVAL: Final[float] = 0.2


def _processes() -> Tuple[Path, ...]:
    return tuple(path for path in _PROC.iterdir() if path.name.isdecimal())


def _sample_processes(group: str, cpu: int) -> Tuple[int, int]:
    # The solver starts its own session. The container's private PID namespace
    # covers it even if the worker has exited or a process has been reparented.
    pages = count = 0
    saw_guard = False
    for path in _processes():
        try:
            # proc_pid_stat(5), fields 3 (state) and 24 (RSS pages). A process
            # name can itself contain spaces and closing parentheses.
            fields = (path / 'stat').read_text(encoding='ascii', errors='replace').rpartition(')')[2].split()
            if len(fields) < 22 or not fields[21].isdecimal():
                raise CalibrationError(f'Cannot verify RSS for PID {path.name}')
            if fields[0] in ('Z', 'X'):
                continue
            if (path / 'cgroup').read_text(encoding='ascii') != group:
                raise CalibrationError(f'PID {path.name} left the verified cgroup')
            if os.sched_getaffinity(int(path.name)) != {cpu}:
                raise CalibrationError(f'PID {path.name} is not confined to CPU {cpu}')
            saw_guard |= path.name == '1'
            pages += int(fields[21])
            count += 1
        except (FileNotFoundError, ProcessLookupError):
            if path.exists():
                raise
            # Short-lived helpers can exit between enumeration and sampling.
    if not saw_guard:
        raise CalibrationError('Cannot account for PID 1 in the process sample')
    return count, pages * os.sysconf('SC_PAGE_SIZE')


def _stop(worker: subprocess.Popen):
    # The calibration worker handles KeyboardInterrupt by cancelling its
    # solver and saving checkpoints. Bound the grace period even on failure.
    if worker.poll() is None:
        worker.send_signal(signal.SIGINT)
        with suppress(subprocess.TimeoutExpired):
            worker.wait(timeout=1)
    for path in _processes():
        if int(path.name) > 1:
            with suppress(ProcessLookupError):
                os.kill(int(path.name), signal.SIGKILL)
    if worker.poll() is None:
        worker.wait(timeout=1)


class _Monitor:
    def __init__(self, output: Path, maximum_bytes: int):
        if os.getpid() != 1 or os.readlink(_PROC / 'self') != '1':
            raise CalibrationError('Guard must run as PID 1 in a private Linux PID namespace')
        cpus = os.sched_getaffinity(0)
        if len(cpus) != 1:
            raise CalibrationError('Guard requires exactly one CPU (--cpuset-cpus)')
        self.cpu, = cpus
        self.group = (_PROC / '1/cgroup').read_text(encoding='ascii')
        if not self.group.strip():
            raise CalibrationError('Cannot identify container cgroup')
        self.output = output
        self.memory = check_memory_limit(maximum_bytes=maximum_bytes, monitor_swap=True)
        # Preserve the pilot's 4 GiB RSS and 4.5 GiB working set stops at
        # 5 GiB. Scale both with the actual cap when the container is smaller.
        self.rss_limit = self.memory.limit_bytes * 4 // 5
        self.working_limit = self.memory.limit_bytes * 9 // 10
        self.oom_before = self.oom_after = self.memory.oom_kills()
        self.peak_rss = self.peak_working = self.peak_processes = 0
        self.samples = self.cancelled = 0

    def cancel(self, signum: int, frame: Optional[FrameType]):
        self.cancelled = signum

    def sample(self, *, idle: bool, startup: bool = False):
        count, rss = _sample_processes(self.group, self.cpu)
        working = self.memory.working_set_bytes()
        self.oom_after = self.memory.oom_kills()
        self.peak_rss = max(self.peak_rss, rss)
        self.peak_working = max(self.peak_working, working)
        self.peak_processes = max(self.peak_processes, count)
        self.samples += 1
        if self.oom_after != self.oom_before:
            raise CalibrationError('Cgroup OOM kill count changed')
        if rss > self.rss_limit:
            raise CalibrationError('Sampled process-tree RSS limit exceeded')
        if working > self.working_limit:
            raise CalibrationError('Cgroup working set limit exceeded')
        reserve = _START_FREE if startup else _STOP_FREE
        free = shutil.disk_usage(self.output).free
        if free < reserve:
            raise CalibrationError(f'Insufficient output space: {free} bytes free, {reserve} required')
        if idle and count != 1:
            raise CalibrationError(f'Expected PID 1 alone in private namespace, found {count} processes')
        if self.cancelled:
            raise CalibrationError(f'Cancelled by signal {self.cancelled}')

    def wait(self, worker: subprocess.Popen, deadline: float) -> int:
        while True:
            result = worker.poll()
            # A zero exit can mask an OOM-killed child or an orphaned solver.
            self.sample(idle=result is not None)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise CalibrationError('Wall-clock deadline exceeded')
            if result is not None:
                return result if result >= 0 else 128 - result
            with suppress(subprocess.TimeoutExpired):
                worker.wait(timeout=min(_INTERVAL, remaining))


def run_guarded(command: Sequence[str], output: Path, maximum_bytes: int, timeout_seconds: float) -> int:
    """Return zero only for clean worker completion and a successful final sample."""
    started = time.monotonic()
    try:
        output.mkdir(parents=True, exist_ok=True)
        receipt = (output / 'resources.txt').open('x', encoding='utf-8', buffering=1)
    except OSError as exc:
        print(f'Cannot record batch resources in {output}: {exc}', file=sys.stderr)
        return 1
    with receipt, ExitStack() as stack:
        worker = monitor = None
        status = None
        reason = 'interrupted'
        try:
            print('UTC start', datetime.now(timezone.utc).isoformat(), file=receipt)
            print('Command', shlex.join(command), file=receipt)
            print(f'Maximum {maximum_bytes} bytes, deadline {timeout_seconds} s, poll {_INTERVAL} s', file=receipt)
            print(f'Free output bytes required: startup {_START_FREE}, running {_STOP_FREE}', file=receipt)
            validate_number(timeout_seconds, 'timeout_seconds', 0)
            if not command or isinstance(command, str):
                raise CalibrationError('Expected nonempty worker argument sequence')
            log = stack.enter_context((output / 'worker.log').open('x', encoding='utf-8'))
            monitor = _Monitor(output, maximum_bytes)
            for sig in (signal.SIGTERM, signal.SIGINT):
                stack.callback(signal.signal, sig, signal.signal(sig, monitor.cancel))
            memory = monitor.memory
            print(f'CPU {monitor.cpu}, cgroup v{memory.version} hard limit {memory.limit_bytes} bytes', file=receipt)
            match memory.version:
                case 1:
                    print('Equal memory and memsw limits, swappiness 0, stop on sampled swap usage', file=receipt)
                case 2:
                    print('memory.swap.max=0', file=receipt)
                case _:
                    raise NotImplementedError(f'Cannot record swap controls for cgroup v{memory.version}')
            print(f'RSS limit {monitor.rss_limit}, working set limit {monitor.working_limit} bytes', file=receipt)
            threads = dict.fromkeys((*THREAD_ENVIRONMENT_KEYS, 'OMP_THREAD_LIMIT', 'BLIS_NUM_THREADS'), '1')
            print('Environment', *(f'{k}={v}' for k, v in threads.items()), file=receipt)
            monitor.sample(idle=True, startup=True)
            deadline = started + timeout_seconds
            if time.monotonic() >= deadline:
                raise CalibrationError('Wall-clock deadline exceeded before launch')
            worker = subprocess.Popen(command, env={**os.environ, **threads}, stdin=subprocess.DEVNULL,
                                      stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            status = monitor.wait(worker, deadline)
            reason = f'worker exit {worker.returncode}' if status else 'none'
        except (CalibrationError, OSError, ValueError) as exc:
            reason = str(exc)
        finally:
            if worker is not None and status is None:
                try:
                    _stop(worker)
                    monitor.oom_after = monitor.memory.oom_kills()
                except (CalibrationError, OSError, subprocess.TimeoutExpired) as exc:
                    reason += f', cleanup failed: {exc}'
            if monitor is not None:
                print(f'Samples {monitor.samples}, peak live processes {monitor.peak_processes}', file=receipt)
                print(f'Peak sampled process-tree RSS {monitor.peak_rss} bytes', file=receipt)
                print(f'Peak sampled cgroup working set {monitor.peak_working} bytes', file=receipt)
                print(f'OOM kills before {monitor.oom_before}, last {monitor.oom_after}', file=receipt)
            print(f'UTC end {datetime.now(timezone.utc).isoformat()}, elapsed {time.monotonic()-started:.3f} s',
                  file=receipt)
            print(f'Worker exit {worker.returncode if worker is not None else "not launched"}', file=receipt)
            print(f'Guard {reason}', file=receipt)
        return status if status is not None else 1
