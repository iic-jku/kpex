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

from contextlib import suppress
import os
from pathlib import Path
import shutil
import signal
import subprocess
from typing import Final, Optional, Sequence, Tuple

from ..common.memory_limits import ResourceLimitError, check_memory_limit
from ..common.resource_guard import Monitor, early_stop_limits, memory_control_lines, read_process, supervise


_PROC: Final[Path] = Path('/proc')
_START_FREE: Final[int] = 12 * 1024 ** 3
_STOP_FREE: Final[int] = 10 * 1024 ** 3


def _processes() -> Tuple[Path, ...]:
    return tuple(path for path in _PROC.iterdir() if path.name.isdecimal())


def _sample_processes(group: str, cpu: int) -> Tuple[int, int]:
    # The solver starts its own session. The container's private PID namespace
    # covers it even if the worker has exited or a process has been reparented.
    rss = count = 0
    saw_guard = False
    for path in _processes():
        try:
            process = read_process(path)
            if process is None:
                continue
            if (path / 'cgroup').read_text(encoding='ascii') != group:
                raise ResourceLimitError(f'PID {path.name} left the verified cgroup')
            if os.sched_getaffinity(process.pid) != {cpu}:
                raise ResourceLimitError(f'PID {path.name} is not confined to CPU {cpu}')
            saw_guard |= process.pid == 1
            rss += process.rss_bytes
            count += 1
        except (FileNotFoundError, ProcessLookupError):
            if path.exists():
                raise
            # Short-lived helpers can exit between enumeration and sampling.
    if not saw_guard:
        raise ResourceLimitError('Cannot account for PID 1 in the process sample')
    return count, rss


class _ContainerMonitor(Monitor):
    def __init__(self, output: Path, maximum_bytes: int):
        super().__init__()
        if os.getpid() != 1 or os.readlink(_PROC / 'self') != '1':
            raise ResourceLimitError('Guard must run as PID 1 in a private Linux PID namespace')
        cpus = os.sched_getaffinity(0)
        if len(cpus) != 1:
            raise ResourceLimitError('Guard requires exactly one CPU (--cpuset-cpus)')
        self.cpu, = cpus
        self.group = (_PROC / '1/cgroup').read_text(encoding='ascii')
        if not self.group.strip():
            raise ResourceLimitError('Cannot identify container cgroup')
        self.output = output
        self.memory = check_memory_limit(maximum_bytes=maximum_bytes, monitor_swap=True)
        # Preserve the pilot's 4 GiB RSS and 4.5 GiB working set stops at
        # 5 GiB. Scale both with the actual cap when the container is smaller.
        self.rss_limit, self.working_limit = early_stop_limits(self.memory.limit_bytes)
        self.oom_before = self.oom_after = self.memory.oom_kills()
        self.peak_rss = self.peak_working = self.peak_processes = 0

    def describe(self) -> Sequence[str]:
        return (f'CPU {self.cpu}', *memory_control_lines(self.memory),
                f'RSS limit {self.rss_limit}, working set limit {self.working_limit} bytes',
                f'Free output bytes required: startup {_START_FREE}, running {_STOP_FREE}')

    def sample(self, worker: Optional[subprocess.Popen]):
        count, rss = _sample_processes(self.group, self.cpu)
        working = self.memory.working_set_bytes()
        self.oom_after = self.memory.oom_kills()
        self.peak_rss = max(self.peak_rss, rss)
        self.peak_working = max(self.peak_working, working)
        self.peak_processes = max(self.peak_processes, count)
        self.samples += 1
        if self.oom_after != self.oom_before:
            raise ResourceLimitError('Cgroup OOM kill count changed')
        if rss > self.rss_limit:
            raise ResourceLimitError('Sampled process-tree RSS limit exceeded')
        if working > self.working_limit:
            raise ResourceLimitError('Cgroup working set limit exceeded')
        reserve = _START_FREE if worker is None else _STOP_FREE
        free = shutil.disk_usage(self.output).free
        if free < reserve:
            raise ResourceLimitError(f'Insufficient output space: {free} bytes free, {reserve} required')
        if (worker is None or worker.returncode is not None) and count != 1:
            raise ResourceLimitError(f'Expected PID 1 alone in private namespace, found {count} processes')
        self.check_cancelled()

    def stop(self, worker: subprocess.Popen):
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
        self.oom_after = self.memory.oom_kills()

    def summary(self) -> Sequence[str]:
        return (f'Samples {self.samples}, peak live processes {self.peak_processes}',
                f'Peak sampled process-tree RSS {self.peak_rss} bytes',
                f'Peak sampled cgroup working set {self.peak_working} bytes',
                f'OOM kills before {self.oom_before}, last {self.oom_after}')


def run_guarded(command: Sequence[str], output: Path, maximum_bytes: int, timeout_seconds: float) -> int:
    """Return zero only for clean worker completion and a successful final sample."""
    return supervise(command, output, lambda: _ContainerMonitor(output, maximum_bytes), timeout_seconds)
