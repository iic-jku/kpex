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

"""Run one command under a memory limit, a deadline and a disk reserve.

The command can be any program: a field solver, a mesher, a test run or KPEX
itself. The guard follows its entire process tree, including children in
sessions of their own, and stops all of it when a limit is exceeded.

How memory is limited depends on the platform:

- cgroup: the guard already runs under a finite hard limit, for example in a
  container started with --memory
- systemd: Linux without such a limit. The guard restarts itself in a
  transient scope of the user's systemd instance with a hard limit
- sampled: there is no hard limit, for example on macOS. The process tree can
  exceed the limit between two samples, so this has to be selected explicitly

The guard adds up the memory of the processes in the tree: on macOS their
physical footprint, which Activity Monitor shows and which includes memory that
macOS has compressed, and on Linux their RSS and swap.

macOS cannot assign a process to the command if it runs in a session of its own
and its parent exits before the guard has sampled it. Such a process is neither
limited nor stopped.
"""

from abc import ABC, abstractmethod
import argparse
from contextlib import ExitStack, suppress
import ctypes
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import StrEnum
import errno
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
from types import FrameType
from typing import Callable, Dict, Final, List, Optional, Sequence, Set, Tuple

from .field_solver import MAX_THREADS_PER_JOB, THREAD_ENVIRONMENT_KEYS
from .memory_limits import MemoryLimit, ResourceLimitError, check_memory_limit
from .numbers import number_violation

GUARD_FAILURE_STATUS: Final[int] = 125
_PROC: Final[Path] = Path('/proc')
_GIB: Final[int] = 1024 ** 3
_INTERVAL: Final[float] = 0.2
_GRACE_SECONDS: Final[float] = 1.0
_HOST_MEMORY_RESERVE: Final[int] = 2 * _GIB
_PR_SET_CHILD_SUBREAPER: Final[int] = 36  # prctl(2)
_RUSAGE_INFO_V0: Final[int] = 0  # <sys/resource.h>


class MemoryControl(StrEnum):
    AUTO = 'auto'
    CGROUP = 'cgroup'
    SYSTEMD = 'systemd'
    SAMPLED = 'sampled'


class MemoryMeasure(StrEnum):
    """The memory of a process that the guard limits, as resources.txt names it."""
    # RSS of proc_pid_stat(5) leaves out the pages that are swapped out, also those that zram or zswap compress.
    # VmSwap of proc_pid_status(5) adds them, except those of shared memory
    RSS_AND_SWAP = 'RSS and swap'
    # phys_footprint of proc_pid_rusage, which Activity Monitor and footprint(1) show. RSS leaves out the memory
    # that macOS has compressed (#1103)
    PHYSICAL_FOOTPRINT = 'physical footprint'


@dataclass(frozen=True)
class ProcessSample:
    pid: int
    parent: int
    group: int
    rss_bytes: int


def read_process(directory: Path) -> Optional[ProcessSample]:
    """Read one process below /proc, or None for a process that has already exited."""
    # proc_pid_stat(5), fields 3 to 5 (state, ppid, pgrp) and 24 (RSS pages). A
    # process name can itself contain spaces and closing parentheses.
    fields = (directory / 'stat').read_text(encoding='ascii', errors='replace').rpartition(')')[2].split()
    if len(fields) < 22 or not fields[21].isdecimal():
        raise ResourceLimitError(f'Cannot verify RSS for PID {directory.name}')
    if fields[0] in ('Z', 'X'):
        return None
    return ProcessSample(int(directory.name), int(fields[1]), int(fields[2]),
                         int(fields[21]) * os.sysconf('SC_PAGE_SIZE'))


def _linux_processes() -> List[ProcessSample]:
    samples = []
    for path in _PROC.iterdir():
        if path.name.isdecimal():
            # Processes can exit between enumeration and sampling.
            with suppress(FileNotFoundError, ProcessLookupError):
                sample = read_process(path)
                if sample is not None:
                    samples.append(sample)
    return samples


def _query(*command: str) -> str:
    try:
        return subprocess.run(command, check=True, capture_output=True, text=True, encoding='utf-8',
                              errors='replace', timeout=5).stdout
    except (OSError, subprocess.SubprocessError) as exc:
        raise ResourceLimitError(f'Cannot sample resources with {command[0]}: {exc}') from exc


def _darwin_processes() -> List[ProcessSample]:
    samples = []
    for line in _query('/bin/ps', '-axo', 'pid=,ppid=,pgid=,rss=,state=').splitlines():
        fields = line.split()
        if len(fields) != 5 or not all(field.isdecimal() for field in fields[:4]):
            raise ResourceLimitError(f'Cannot read process sample {line!r}')
        if not fields[4].startswith('Z'):
            pid, parent, group, kibibytes = map(int, fields[:4])
            samples.append(ProcessSample(pid, parent, group, kibibytes * 1024))
    return samples


def _processes() -> List[ProcessSample]:
    if sys.platform == 'linux':
        return _linux_processes()
    if sys.platform == 'darwin':
        return _darwin_processes()
    raise NotImplementedError(f'Process sampling on {sys.platform}')


def _memory_measure() -> MemoryMeasure:
    if sys.platform == 'linux':
        return MemoryMeasure.RSS_AND_SWAP
    if sys.platform == 'darwin':
        return MemoryMeasure.PHYSICAL_FOOTPRINT
    raise NotImplementedError(f'Memory measure on {sys.platform}')


def _linux_swap(pid: int) -> Optional[int]:
    """Bytes of a process that are swapped out, or None for a process that has exited."""
    try:
        status = (_PROC / str(pid) / 'status').read_text(encoding='ascii', errors='replace')
    except (FileNotFoundError, ProcessLookupError):
        return None
    match = re.search(r'^VmSwap:\s+(\d+) kB$', status, re.MULTILINE)
    if match is not None:
        return int(match[1]) * 1024
    # A process that has released its memory while exiting has no memory lines.
    if re.search(r'^Vm', status, re.MULTILINE) is None:
        return 0
    raise ResourceLimitError(f'Cannot verify swap for PID {pid}')


class _RusageInfoV0(ctypes.Structure):
    # struct rusage_info_v0 of <sys/resource.h>
    _fields_ = [('ri_uuid', ctypes.c_uint8 * 16), *((name, ctypes.c_uint64) for name in (
        'ri_user_time', 'ri_system_time', 'ri_pkg_idle_wkups', 'ri_interrupt_wkups', 'ri_pageins', 'ri_wired_size',
        'ri_resident_size', 'ri_phys_footprint', 'ri_proc_start_abstime', 'ri_proc_exit_abstime'))]


def _darwin_footprints(pids: Sequence[int]) -> List[int]:
    """Physical footprints of processes that are still running."""
    proc_pid_rusage = ctypes.CDLL(None, use_errno=True).proc_pid_rusage
    proc_pid_rusage.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.POINTER(_RusageInfoV0))
    footprints = []
    for pid in pids:
        info = _RusageInfoV0()
        if proc_pid_rusage(pid, _RUSAGE_INFO_V0, ctypes.byref(info)) == 0:
            footprints.append(info.ri_phys_footprint)
            continue
        error = ctypes.get_errno()
        # Also for a process of another user, which needs more rights.
        if error != errno.ESRCH:
            raise ResourceLimitError(f'Cannot verify the physical footprint of PID {pid}: {os.strerror(error)}')
    return footprints


def _tree_memory(tree: Sequence[ProcessSample]) -> int:
    """The memory of the processes, in the measure of the platform, without those that have exited since."""
    if sys.platform == 'linux':
        memory = 0
        for process in tree:
            swap = _linux_swap(process.pid)
            if swap is not None:
                memory += process.rss_bytes + swap
        return memory
    if sys.platform == 'darwin':
        return sum(_darwin_footprints([process.pid for process in tree]))
    raise NotImplementedError(f'Memory sampling on {sys.platform}')


def _available_memory() -> int:
    """Memory of the host, or of the virtual machine, that is available without swapping."""
    if sys.platform == 'linux':
        match = re.search(r'^MemAvailable:\s+(\d+) kB$', (_PROC / 'meminfo').read_text(encoding='ascii'), re.MULTILINE)
        scale = 1024
    elif sys.platform == 'darwin':
        match = re.search(r'memory free percentage:\s*(\d+)%', _query('/usr/bin/memory_pressure', '-Q'))
        scale = os.sysconf('SC_PHYS_PAGES') * os.sysconf('SC_PAGE_SIZE') // 100
    else:
        raise NotImplementedError(f'Memory sampling on {sys.platform}')
    if match is None:
        raise ResourceLimitError('Cannot determine the available memory')
    return int(match[1]) * scale


def early_stop_limits(limit_bytes: int) -> Tuple[int, int]:
    """Sampled process memory and working set at which to stop, before the kernel enforces a hard limit."""
    return limit_bytes * 4 // 5, limit_bytes * 9 // 10


class Monitor(ABC):
    """Samples the resources of one supervised command and stops its processes."""

    def __init__(self):
        self.cancelled = 0
        self.samples = 0

    def cancel(self, signum: int, frame: Optional[FrameType]):
        self.cancelled = signum

    def check_cancelled(self):
        if self.cancelled:
            raise ResourceLimitError(f'Cancelled by signal {self.cancelled}')

    @abstractmethod
    def describe(self) -> Sequence[str]:
        """The verified limits, for the receipt."""

    @abstractmethod
    def sample(self, worker: Optional[subprocess.Popen]):
        """Raise ResourceLimitError when a limit is exceeded or can no longer be verified."""

    @abstractmethod
    def stop(self, worker: subprocess.Popen):
        """Stop every process of the command."""

    @abstractmethod
    def summary(self) -> Sequence[str]:
        """The observed peaks, for the receipt."""


def memory_control_lines(memory: MemoryLimit) -> Sequence[str]:
    if memory.version == 1:
        controls = 'Equal memory and memsw limits, swappiness 0, stop on sampled swap usage'
    elif memory.version == 2:
        controls = 'memory.swap.max=0'
    else:
        raise NotImplementedError(f'Cannot record swap controls for cgroup v{memory.version}')
    return f'cgroup v{memory.version} hard limit {memory.limit_bytes} bytes', controls


class ProcessTreeMonitor(Monitor):
    """Follows the descendants of a command on Linux and macOS."""

    def __init__(self, output: Path, limit_bytes: int, minimum_free_bytes: int, memory: Optional[MemoryLimit]):
        super().__init__()
        self.output = output
        self.memory = memory
        self.minimum_free_bytes = minimum_free_bytes
        self.measure = _memory_measure()
        if memory is None:
            self.memory_limit, self.working_limit = limit_bytes, None
        else:
            self.memory_limit, self.working_limit = early_stop_limits(memory.limit_bytes)
            self.oom_before = self.oom_after = memory.oom_kills()
        self.limit_bytes = limit_bytes if memory is None else memory.limit_bytes
        self.groups: Optional[Set[int]] = None
        self.grace_seconds = _GRACE_SECONDS
        self.peak_memory = self.peak_working = self.peak_processes = 0
        if sys.platform == 'linux':
            # Adopt descendants whose parent exits, so that none can leave the tree.
            libc = ctypes.CDLL(None, use_errno=True)
            if libc.prctl(_PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) != 0:
                raise ResourceLimitError(f'Cannot adopt orphaned processes: {os.strerror(ctypes.get_errno())}')

    def _tree(self, worker: subprocess.Popen) -> List[ProcessSample]:
        if self.groups is None:
            # The command leads a group of its own from the launch on. This finds its
            # children even if it has exited before the first sample.
            self.groups = {worker.pid}
        processes = _processes()
        members: Dict[int, ProcessSample] = {}
        guard = os.getpid()
        while True:
            found = {process.pid: process for process in processes if process.pid not in members and (
                process.pid == worker.pid or process.parent in members or process.group in self.groups
                # The Linux samples need no helper process, so every child belongs to the command.
                or (sys.platform == 'linux' and process.parent == guard))}
            if not found:
                break
            members.update(found)
        # Without a subreaper, the group identifies children that outlive their
        # parent. Forget empty groups, as their numbers can be reused.
        self.groups = {process.group for process in members.values()} - {os.getpgrp()}
        return list(members.values())

    def describe(self) -> Sequence[str]:
        if self.memory is None:
            controls: Sequence[str] = (f'No hard memory limit, sampled limit {self.limit_bytes} bytes',)
        else:
            controls = memory_control_lines(self.memory)
        working = '' if self.working_limit is None else f', working set limit {self.working_limit}'
        return (*controls, f'Process-tree {self.measure} limit {self.memory_limit}{working} bytes',
                f'Free output bytes required: {self.minimum_free_bytes}',
                f'Available memory bytes required: startup {self.limit_bytes + _HOST_MEMORY_RESERVE}, '
                f'running {_HOST_MEMORY_RESERVE}')

    def sample(self, worker: Optional[subprocess.Popen]):
        finished = worker is not None and worker.poll() is not None
        tree = self._check_limits(worker)
        if finished:
            # Helpers may still be exiting when the command returns. Keep checking the
            # limits, as the kernel can kill a helper until the last one has gone.
            deadline = time.monotonic() + _GRACE_SECONDS
            while tree:
                if time.monotonic() >= deadline:
                    raise ResourceLimitError(f'Command left {len(tree)} processes running')
                time.sleep(0.02)
                tree = self._check_limits(worker)
        self.check_cancelled()

    def _check_limits(self, worker: Optional[subprocess.Popen]) -> List[ProcessSample]:
        # Read the OOM counter after the process table, so that it covers every
        # process that the table no longer has.
        tree = [] if worker is None else self._tree(worker)
        self.samples += 1
        self.peak_processes = max(self.peak_processes, len(tree))
        tree_memory = _tree_memory(tree)
        self.peak_memory = max(self.peak_memory, tree_memory)
        if self.memory is not None:
            working = self.memory.working_set_bytes()
            self.peak_working = max(self.peak_working, working)
            self.oom_after = self.memory.oom_kills()
            if self.oom_after != self.oom_before:
                raise ResourceLimitError('Cgroup OOM kill count changed')
            if working > self.working_limit:
                raise ResourceLimitError('Cgroup working set limit exceeded')
        if tree_memory > self.memory_limit:
            self._stop_at_once()
            raise ResourceLimitError(f'Sampled process-tree {self.measure} limit exceeded')
        required = _HOST_MEMORY_RESERVE + (self.limit_bytes if worker is None else 0)
        available = _available_memory()
        if available < required:
            self._stop_at_once()
            raise ResourceLimitError(f'Insufficient memory: {available} bytes available, {required} required')
        free = shutil.disk_usage(self.output).free
        if free < self.minimum_free_bytes:
            raise ResourceLimitError(f'Insufficient output space: {free} bytes free, '
                                     f'{self.minimum_free_bytes} required')
        return tree

    def _stop_at_once(self):
        # Without a hard limit, memory use could keep growing during the grace period.
        if self.memory is None:
            self.grace_seconds = 0

    def _kill_without_samples(self, worker: subprocess.Popen):
        # Reach at least the command and the groups of the last sample. Once only, as
        # the number of a group can be reused after its last process has gone.
        for group in self.groups or ():
            # macOS reports a group of zombies as a missing permission.
            with suppress(ProcessLookupError, PermissionError):
                os.killpg(group, signal.SIGKILL)
        self.groups = set()
        worker.kill()

    def stop(self, worker: subprocess.Popen):
        if worker.poll() is None and self.grace_seconds:
            # KPEX handles KeyboardInterrupt by cancelling its solver.
            worker.send_signal(signal.SIGINT)
            with suppress(subprocess.TimeoutExpired):
                worker.wait(timeout=self.grace_seconds)
        # Repeat, since a process can start another one while it is being stopped.
        deadline = time.monotonic() + 5 * _GRACE_SECONDS
        while True:
            tree: List[ProcessSample] = []
            failure = None
            try:
                tree = self._tree(worker)
            except (ResourceLimitError, OSError, ValueError) as exc:
                failure = exc
                self._kill_without_samples(worker)
            if not tree and failure is None:
                break
            if time.monotonic() >= deadline:
                if failure is not None:
                    raise ResourceLimitError(f'Cannot verify that all processes stopped: {failure}') from failure
                raise ResourceLimitError(f'Cannot stop PIDs {sorted(process.pid for process in tree)}')
            for process in tree:
                with suppress(ProcessLookupError):
                    os.kill(process.pid, signal.SIGKILL)
            worker.poll()
            time.sleep(0.02)
        worker.wait(timeout=_GRACE_SECONDS)
        if self.memory is not None:
            self.oom_after = self.memory.oom_kills()

    def summary(self) -> Sequence[str]:
        lines = [f'Samples {self.samples}, peak live processes {self.peak_processes}',
                 f'Peak sampled process-tree {self.measure} {self.peak_memory} bytes']
        if self.memory is not None:
            lines += [f'Peak sampled cgroup working set {self.peak_working} bytes',
                      f'OOM kills before {self.oom_before}, last {self.oom_after}']
        return lines


def _wait(worker: subprocess.Popen, monitor: Monitor, deadline: float) -> int:
    while True:
        result = worker.poll()
        # A zero exit can mask an OOM-killed child or an orphaned solver.
        monitor.sample(worker)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise ResourceLimitError('Wall-clock deadline exceeded')
        if result is not None:
            return result if result >= 0 else 128 - result
        with suppress(subprocess.TimeoutExpired):
            worker.wait(timeout=min(_INTERVAL, remaining))


def supervise(command: Sequence[str], output: Path, create_monitor: Callable[[], Monitor],
              timeout_seconds: float, *, threads: int = 1) -> int:
    """Return zero only for a clean exit of the command and a successful final sample.

    Writes the limits and observed peaks to resources.txt and the command's
    output to worker.log. Neither file may exist yet. Returns
    GUARD_FAILURE_STATUS if the guard refused to start the command or stopped it.
    """
    started = time.monotonic()
    try:
        output.mkdir(parents=True, exist_ok=True)
        receipt = (output / 'resources.txt').open('x', encoding='utf-8', buffering=1)
    except OSError as exc:
        print(f'Cannot record resources in {output}: {exc}', file=sys.stderr)
        return GUARD_FAILURE_STATUS
    with receipt, ExitStack() as stack:
        worker = monitor = None
        status = None
        reason = 'interrupted'
        try:
            print('UTC start', datetime.now(timezone.utc).isoformat(), file=receipt)
            print('Command', shlex.join(command), file=receipt)
            print(f'Deadline {timeout_seconds} s, poll {_INTERVAL} s', file=receipt)
            for violation in (number_violation(timeout_seconds, 'timeout_seconds', 0),
                              number_violation(threads, 'threads', 1, MAX_THREADS_PER_JOB, minimum_inclusive=True)):
                if violation is not None:
                    raise ResourceLimitError(violation)
            if not command or isinstance(command, str):
                raise ResourceLimitError('Expected nonempty worker argument sequence')
            log = stack.enter_context((output / 'worker.log').open('x', encoding='utf-8'))
            monitor = create_monitor()
            for sig in (signal.SIGTERM, signal.SIGINT):
                stack.callback(signal.signal, sig, signal.signal(sig, monitor.cancel))
            for line in monitor.describe():
                print(line, file=receipt)
            environment = dict.fromkeys((*THREAD_ENVIRONMENT_KEYS, 'OMP_THREAD_LIMIT', 'BLIS_NUM_THREADS'),
                                        str(threads))
            print('Environment', *(f'{k}={v}' for k, v in environment.items()), file=receipt)
            monitor.sample(None)
            deadline = started + timeout_seconds
            if time.monotonic() >= deadline:
                raise ResourceLimitError('Wall-clock deadline exceeded before launch')
            worker = subprocess.Popen(command, env={**os.environ, **environment}, stdin=subprocess.DEVNULL,
                                      stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            status = _wait(worker, monitor, deadline)
            reason = f'worker exit {worker.returncode}' if status else 'none'
        except (ResourceLimitError, OSError, ValueError) as exc:
            reason = str(exc)
        finally:
            if worker is not None and status is None:
                try:
                    monitor.stop(worker)
                except (ResourceLimitError, OSError, subprocess.TimeoutExpired) as exc:
                    reason += f', cleanup failed: {exc}'
            if monitor is not None:
                for line in monitor.summary():
                    print(line, file=receipt)
            print(f'UTC end {datetime.now(timezone.utc).isoformat()}, elapsed {time.monotonic()-started:.3f} s',
                  file=receipt)
            print(f'Worker exit {worker.returncode if worker is not None else "not launched"}', file=receipt)
            print(f'Guard {reason}', file=receipt)
        return status if status is not None else GUARD_FAILURE_STATUS


def _systemd_available() -> bool:
    # sd_booted(3), and a user instance to create the scope in.
    return (Path('/run/systemd/system').is_dir() and 'XDG_RUNTIME_DIR' in os.environ
            and shutil.which('systemd-run') is not None)


def select_memory_control(requested: MemoryControl, maximum_bytes: int) -> Tuple[MemoryControl, Optional[MemoryLimit]]:
    """Resolve AUTO to a hard limit, and verify the limit where the guard already runs under one."""
    if sys.platform not in ('linux', 'darwin'):
        raise ResourceLimitError(f'The resource guard supports Linux and macOS, not {sys.platform}')
    if requested == MemoryControl.SAMPLED:
        return requested, None
    if sys.platform != 'linux':
        raise ResourceLimitError('This platform has no hard memory limit for a process tree. For a small run, '
                                 f'select --memory-control {MemoryControl.SAMPLED}')
    if requested == MemoryControl.SYSTEMD:
        if not _systemd_available():
            raise ResourceLimitError('No systemd user instance is available to create a scope')
        return requested, None
    if requested in (MemoryControl.AUTO, MemoryControl.CGROUP):
        try:
            return MemoryControl.CGROUP, check_memory_limit(maximum_bytes=maximum_bytes, monitor_swap=True)
        except ResourceLimitError as exc:
            if requested == MemoryControl.CGROUP:
                raise
            if _systemd_available():
                return MemoryControl.SYSTEMD, None
            raise ResourceLimitError(
                f'{exc}\nNo systemd user instance is available to create a limit either. Start the container with '
                f'--memory and an equal --memory-swap, or select --memory-control {MemoryControl.SAMPLED} '
                'for a small run') from exc
    raise NotImplementedError(f'Memory control {requested!r}')


def _byte_count(text: str) -> int:
    match = re.fullmatch(r'([0-9]+)([KMGT]?)', text)
    if match is None or int(match[1]) == 0:
        raise argparse.ArgumentTypeError(f'expected a positive number of bytes with an optional binary suffix '
                                         f'K, M, G or T, got {text!r}')
    return int(match[1]) * 1024 ** ' KMGT'.index(match[2] or ' ')


def _scope_command(arguments: Sequence[str], maximum_bytes: int) -> List[str]:
    # The restarted guard verifies the limit from inside the scope.
    return ['systemd-run', '--user', '--scope', '--quiet', '--collect',
            '--property', f'MemoryMax={maximum_bytes}', '--property', 'MemorySwapMax=0', '--',
            sys.executable, '-m', 'kpex.common.resource_guard', '--memory-control', MemoryControl.CGROUP, *arguments]


def main(arguments: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog='python -m kpex.common.resource_guard', description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    parser.add_argument('--memory', type=_byte_count, required=True, metavar='BYTES',
                        help='limit for the whole process tree, for example 4G')
    parser.add_argument('--timeout', type=float, required=True, metavar='SECONDS', help='wall-clock deadline')
    parser.add_argument('--output', type=Path, required=True, metavar='DIRECTORY',
                        help='receives resources.txt and worker.log, which must not exist yet')
    parser.add_argument('--memory-control', type=MemoryControl, choices=list(MemoryControl),
                        default=MemoryControl.AUTO, help='default: %(default)s, a hard limit or an error')
    parser.add_argument('--minimum-free-disk', type=_byte_count, default=10 * _GIB, metavar='BYTES',
                        help='free space to keep on the output filesystem, default: 10G')
    parser.add_argument('--threads', type=int, default=1, help='OpenMP and BLAS threads, default: %(default)s')
    parser.add_argument('command', nargs='+', help='program and arguments, after --')
    args = parser.parse_args(arguments)
    try:
        control, memory = select_memory_control(args.memory_control, args.memory)
    except ResourceLimitError as exc:
        print(exc, file=sys.stderr)
        return GUARD_FAILURE_STATUS
    if control == MemoryControl.SYSTEMD:
        command = _scope_command(['--memory', str(args.memory), '--timeout', str(args.timeout),
                                  '--output', str(args.output), '--minimum-free-disk', str(args.minimum_free_disk),
                                  '--threads', str(args.threads), '--', *args.command], args.memory)
        os.execvp(command[0], command)
    status = supervise(args.command, args.output, lambda: ProcessTreeMonitor(
        args.output, args.memory, args.minimum_free_disk, memory), args.timeout, threads=args.threads)
    if status:
        print(f'Command did not complete, see {args.output / "resources.txt"} and {args.output / "worker.log"}',
              file=sys.stderr)
    return status


if __name__ == '__main__':
    sys.exit(main())
