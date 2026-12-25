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

"""The limits of the resource guard, with real process trees on Linux and macOS."""

import ctypes
import errno
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence
from unittest.mock import Mock

import pytest

from kpex.common import resource_guard
from kpex.common.memory_limits import MemoryLimit, ResourceLimitError
from kpex.common.resource_guard import (GUARD_FAILURE_STATUS, MemoryControl, MemoryMeasure, ProcessSample,
                                        ProcessTreeMonitor, select_memory_control)
from tests.common.guarded_command import SOURCE, guarded_command, run_guarded, supported_platform

GIB = 1024 ** 3
MIB = 1024 ** 2

SLEEP = 'import time; time.sleep(60)'
ALLOCATE = "import time; data = bytearray(600 * 1024 ** 2); data[::4096] = b'x' * len(data[::4096]); time.sleep(60)"
# What resources.txt calls the memory that the guard limits on this platform
MEASURE = {'linux': 'RSS and swap', 'darwin': 'physical footprint'}.get(sys.platform)
# Swaps out 64 MiB in chunks of 4 MiB, each right after writing to it, and prints RSS and swap in KiB after each
SWAP_OUT = """
import ctypes, mmap, re, sys, time
madvise = ctypes.CDLL(None, use_errno=True).madvise
madvise.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int)
chunk = 4 * 1024 ** 2
region = mmap.mmap(-1, 16 * chunk, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
view = memoryview(region)
start = ctypes.addressof(ctypes.c_char.from_buffer(region))
for offset in range(0, len(region), chunk):
    view[offset:offset + chunk:4096] = b'x' * (chunk // 4096)
    # MADV_PAGEOUT of madvise(2), which Python leaves out
    if madvise(start + offset, chunk, 21) != 0:
        sys.exit(f'Cannot page out: errno {ctypes.get_errno()}')
    with open('/proc/self/status', encoding='ascii') as status:
        print(*re.findall(r'^Vm(?:RSS|Swap):\\s+(\\d+) kB$', status.read(), re.MULTILINE), flush=True)
time.sleep(60)
"""


def _receipt(output: Path) -> str:
    return (output / 'resources.txt').read_text(encoding='utf-8')


def _in_new_session(code: str, pid_file: Path, *, wait: bool) -> str:
    # KPEX starts its solvers in sessions of their own, outside the group of the command.
    return ('import subprocess, sys, time\n'
            f'child = subprocess.Popen([sys.executable, "-c", {code!r}], start_new_session=True)\n'
            f'with open({str(pid_file)!r}, "w", encoding="utf-8") as stream:\n'
            '    stream.write(str(child.pid))\n'
            # Outlive a few samples, as macOS cannot assign an orphan it has never seen.
            + ('child.wait()\n' if wait else 'time.sleep(1)\n'))


def _assert_stopped(pid_file: Path):
    pid = int(pid_file.read_text(encoding='utf-8'))
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        state = subprocess.run(['ps', '-o', 'state=', '-p', str(pid)], capture_output=True, text=True,
                               encoding='utf-8').stdout.strip()
        if not state or state.startswith('Z'):
            return
        time.sleep(0.05)
    os.kill(pid, signal.SIGKILL)
    pytest.fail(f'PID {pid} is still running')


@supported_platform
@pytest.mark.parametrize('code, status', [('print("done")', 0), ('raise SystemExit(12)', 12),
                                          ('import os; os.kill(os.getpid(), 9)', 137)])
def test_returns_status_of_command(tmp_path: Path, code: str, status: int):
    result = run_guarded(tmp_path / 'run', sys.executable, '-c', code)
    assert result.returncode == status, result.stderr
    receipt = _receipt(tmp_path / 'run')
    assert f'No hard memory limit, sampled limit {300 * MIB} bytes\n' in receipt
    # Earlier receipts compare RSS with the limit (#1103). A short command can end before the first sample.
    assert f'Process-tree {MEASURE} limit {300 * MIB} bytes\n' in receipt
    assert re.search(f'^Peak sampled process-tree {MEASURE} [0-9]+ bytes$', receipt, re.MULTILINE), receipt
    if status == 0:
        assert (tmp_path / 'run/worker.log').read_text(encoding='utf-8') == 'done\n'
        assert _receipt(tmp_path / 'run').endswith('Guard none\n')


@supported_platform
@pytest.mark.parametrize('code, timeout, reason, peak_above', [
    # The guard stops the command only once a sample exceeds the limit of 300 MiB.
    (ALLOCATE, 30, f'Sampled process-tree {MEASURE} limit exceeded', 300 * MIB),
    # The command runs for the whole deadline, so the guard samples it.
    (SLEEP, 2, 'Wall-clock deadline exceeded', 0),
])
def test_limits_cover_solver_in_own_session(tmp_path: Path, code: str, timeout: float, reason: str, peak_above: int):
    pid_file = tmp_path / 'pid'
    result = run_guarded(tmp_path / 'run', sys.executable, '-c', _in_new_session(code, pid_file, wait=True),
                         timeout=timeout)
    assert result.returncode == GUARD_FAILURE_STATUS, result.stderr
    receipt = _receipt(tmp_path / 'run')
    assert f'Guard {reason}' in receipt
    peak, = re.findall(f'^Peak sampled process-tree {MEASURE} ([0-9]+) bytes$', receipt, re.MULTILINE)
    assert int(peak) > peak_above, receipt
    _assert_stopped(pid_file)


@pytest.mark.skipif(sys.platform != 'linux', reason='macOS cannot be made to compress the memory of a process')
def test_limit_counts_memory_that_is_swapped_out(tmp_path: Path):
    # #1103: RSS leaves out what is swapped out, also by zram or zswap, as on macOS what is compressed. The command
    # keeps its RSS below the limit of 48 MiB, while its RSS and swap exceed it before all 64 MiB are swapped out
    free_swap, = re.findall(r'^SwapFree:\s+(\d+) kB$', Path('/proc/meminfo').read_text(encoding='ascii'),
                            re.MULTILINE)
    if int(free_swap) * 1024 < 256 * MIB:
        pytest.skip(f'{free_swap} kB of free swap')
    result = run_guarded(tmp_path / 'run', sys.executable, '-c', SWAP_OUT, memory='48M', timeout=20)
    log = (tmp_path / 'run/worker.log').read_text(encoding='utf-8')
    if 'Cannot page out' in log:
        pytest.skip(log.strip())
    # The interrupt of the guard can add a traceback.
    resident = [int(rss) * 1024 for rss, _ in re.findall(r'^(\d+) (\d+)$', log, re.MULTILINE)]
    if not resident or max(resident) > 40 * MIB:
        pytest.skip(f'the kernel kept the memory resident: {log}')
    assert result.returncode == GUARD_FAILURE_STATUS, result.stderr
    receipt = _receipt(tmp_path / 'run')
    assert receipt.endswith('Guard Sampled process-tree RSS and swap limit exceeded\n'), f'{receipt}{log}'


@supported_platform
def test_memory_of_exited_process_is_left_out():
    # A process can exit between the process table and its memory, which then no longer counts.
    with subprocess.Popen([sys.executable, '-c', '']) as process:
        process.wait()
    assert resource_guard._tree_memory([ProcessSample(process.pid, os.getpid(), os.getpgrp(), GIB)]) == 0


def test_linux_adds_swap_to_rss_of_live_processes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(resource_guard, 'sys', SimpleNamespace(platform='linux'))
    monkeypatch.setattr(resource_guard, '_PROC', tmp_path)
    tree = [ProcessSample(10, 1, 10, MIB), ProcessSample(11, 10, 10, 0), ProcessSample(12, 10, 10, GIB)]
    # PID 11 has released its memory and lost all Vm fields. PID 12 has disappeared since the RSS sample.
    for pid, status in [(10, 'VmRSS:\t1024 kB\nVmSwap:\t  8 kB\n'), (11, 'State:\tZ (zombie)\n')]:
        directory = tmp_path / str(pid)
        directory.mkdir()
        (directory / 'status').write_text(status, encoding='ascii')
    assert resource_guard._tree_memory(tree) == MIB + 8 * 1024


@pytest.mark.parametrize('swap', ['', 'VmSwap:\t-1 kB', 'VmSwap:\t8 MB'])
def test_linux_requires_swap_accounting_while_memory_is_reported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                 swap: str):
    monkeypatch.setattr(resource_guard, '_PROC', tmp_path)
    (tmp_path / '10').mkdir()
    (tmp_path / '10/status').write_text(f'VmRSS:\t1024 kB\n{swap}\n', encoding='ascii')
    with pytest.raises(ResourceLimitError, match='Cannot verify swap for PID 10'):
        resource_guard._linux_swap(10)


@pytest.fixture
def darwin_query(monkeypatch: pytest.MonkeyPatch) -> Mock:
    monkeypatch.setattr(resource_guard, 'sys', SimpleNamespace(platform='darwin'))
    run = Mock()
    monkeypatch.setattr(resource_guard.subprocess, 'run', run)
    return run


def test_macos_process_table_omits_zombies_and_converts_rss_to_bytes(darwin_query: Mock):
    darwin_query.return_value.stdout = '  10   1  10  256 S+\n 11 10 11 0 Z+\n 12 10 11 512 R\n'
    assert resource_guard._processes() == [ProcessSample(10, 1, 10, 256 * 1024),
                                           ProcessSample(12, 10, 11, 512 * 1024)]


@pytest.mark.parametrize('row', ['11 10 11 256', '11 10 11 ? R'])
def test_macos_rejects_incomplete_process_table(darwin_query: Mock, row: str):
    darwin_query.return_value.stdout = f'10 1 10 256 S\n{row}\n'
    with pytest.raises(ResourceLimitError, match='Cannot read process sample'):
        resource_guard._processes()


@pytest.mark.parametrize('failure', [OSError('unavailable'), subprocess.TimeoutExpired('/bin/ps', 5)])
def test_macos_reports_failed_sampling_command(darwin_query: Mock, failure: Exception):
    darwin_query.side_effect = failure
    with pytest.raises(ResourceLimitError, match='Cannot sample resources with /bin/ps') as raised:
        resource_guard._processes()
    assert raised.value.__cause__ is failure


def test_macos_available_memory_uses_reported_percentage(darwin_query: Mock, monkeypatch: pytest.MonkeyPatch):
    configuration = {'SC_PHYS_PAGES': 100 * GIB // 16384, 'SC_PAGE_SIZE': 16384}
    monkeypatch.setattr(resource_guard.os, 'sysconf', configuration.__getitem__, raising=False)
    darwin_query.return_value.stdout = 'Pages free: 123\nSystem-wide memory free percentage: 7%\n'
    assert resource_guard._available_memory() == 7 * GIB
    darwin_query.return_value.stdout = 'Pages free: 123\n'
    with pytest.raises(ResourceLimitError, match='Cannot determine the available memory'):
        resource_guard._available_memory()


def test_macos_counts_footprints_and_only_skips_vanished_processes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                   darwin_query: Mock):
    darwin_query.return_value.stdout = '10 1 10 256 S\n11 10 11 512 R\n12 10 12 256 R\n'
    monkeypatch.setattr(resource_guard.os, 'getpgrp', lambda: 99, raising=False)

    def rusage(pid: int, flavor: int, pointer: ctypes.c_void_p) -> int:
        assert flavor == 0  # RUSAGE_INFO_V0
        if pid == 11:
            return -1
        info = ctypes.cast(pointer, ctypes.POINTER(resource_guard._RusageInfoV0)).contents
        info.ri_phys_footprint = {10: 4 * GIB, 12: 1}[pid]
        return 0

    monkeypatch.setattr(ctypes, 'CDLL', Mock(return_value=SimpleNamespace(proc_pid_rusage=rusage)))
    monkeypatch.setattr(ctypes, 'get_errno', lambda: errno.ESRCH)
    monitor = ProcessTreeMonitor(tmp_path, 4 * GIB, 0, None)
    worker = Mock(pid=10, poll=Mock(return_value=None))
    with pytest.raises(ResourceLimitError, match='physical footprint limit exceeded'):
        monitor.sample(worker)
    assert monitor.peak_memory == 4 * GIB + 1
    assert monitor.grace_seconds == 0

    monkeypatch.setattr(ctypes, 'get_errno', lambda: errno.EPERM)
    with pytest.raises(ResourceLimitError, match='Cannot verify the physical footprint of PID 11'):
        monitor.sample(worker)


@pytest.mark.skipif(sys.platform != 'darwin' or os.geteuid() == 0, reason='macOS hides the footprint of PID 1')
def test_physical_footprint_of_another_user_cannot_be_verified():
    # A process of another user in the tree, of which the guard cannot verify the memory
    with pytest.raises(ResourceLimitError, match='Cannot verify the physical footprint of PID 1: Operation not'):
        resource_guard._tree_memory([ProcessSample(1, 0, 1, MIB)])


@supported_platform
def test_success_does_not_hide_process_left_running(tmp_path: Path):
    pid_file = tmp_path / 'pid'
    result = run_guarded(tmp_path / 'run', sys.executable, '-c', _in_new_session(SLEEP, pid_file, wait=False))
    assert result.returncode == GUARD_FAILURE_STATUS, result.stderr
    assert 'Worker exit 0' in _receipt(tmp_path / 'run')
    assert 'Guard Command left 1 processes running' in _receipt(tmp_path / 'run')
    _assert_stopped(pid_file)


@supported_platform
def test_cancelling_guard_stops_command(tmp_path: Path):
    pid_file = tmp_path / 'pid'
    command = [sys.executable, '-c', _in_new_session(SLEEP, pid_file, wait=True)]
    with subprocess.Popen(guarded_command(tmp_path / 'run', *command), cwd=SOURCE, stderr=subprocess.PIPE, text=True,
                          encoding='utf-8') as guard:
        deadline = time.monotonic() + 20
        while not (pid_file.exists() and pid_file.read_text(encoding='utf-8')) and time.monotonic() < deadline:
            time.sleep(0.05)
        guard.send_signal(signal.SIGTERM)
        _, errors = guard.communicate(timeout=20)
    assert guard.returncode == GUARD_FAILURE_STATUS, errors
    assert 'Guard Cancelled by signal 15' in _receipt(tmp_path / 'run')
    _assert_stopped(pid_file)


@supported_platform
@pytest.mark.parametrize('options, reason', [
    ({'free': '1024T'}, 'Insufficient output space'),
    ({'memory': '1024T'}, 'Insufficient memory'),
    ({'timeout': 0}, 'timeout_seconds must be finite, greater than 0'),
    ({'timeout': float('nan')}, 'timeout_seconds must be finite, greater than 0'),
])
def test_does_not_start_without_resources(tmp_path: Path, options: Dict[str, object], reason: str):
    marker = tmp_path / 'started'
    result = run_guarded(tmp_path / 'run', sys.executable, '-c', f'import os; os.mkdir({str(marker)!r})', **options)
    assert result.returncode == GUARD_FAILURE_STATUS, result.stderr
    assert reason in _receipt(tmp_path / 'run')
    assert 'Worker exit not launched' in _receipt(tmp_path / 'run')
    assert not marker.exists()


@pytest.mark.parametrize('command', [[], 'worker --option'])
def test_invalid_worker_arguments_do_not_start_monitor(tmp_path: Path, command: Sequence[str]):
    create_monitor = Mock()
    assert resource_guard.supervise(command, tmp_path, create_monitor, 30) == GUARD_FAILURE_STATUS
    create_monitor.assert_not_called()
    assert 'Expected nonempty worker argument sequence' in _receipt(tmp_path)
    assert 'Worker exit not launched' in _receipt(tmp_path)


def test_linux_cannot_monitor_a_tree_without_adopting_orphans(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(resource_guard, 'sys', SimpleNamespace(platform='linux'))
    monkeypatch.setattr(ctypes, 'CDLL', Mock(return_value=Mock(prctl=Mock(return_value=-1))))
    monkeypatch.setattr(ctypes, 'get_errno', lambda: errno.EPERM)
    with pytest.raises(ResourceLimitError, match='Cannot adopt orphaned processes'):
        ProcessTreeMonitor(tmp_path, GIB, 0, None)


@supported_platform
def test_keeps_previous_receipt(tmp_path: Path):
    first = run_guarded(tmp_path, sys.executable, '-c', '')
    assert first.returncode == 0, first.stderr
    previous = _receipt(tmp_path)
    assert run_guarded(tmp_path, sys.executable, '-c', '').returncode == GUARD_FAILURE_STATUS
    assert _receipt(tmp_path) == previous


@pytest.fixture
def simulated_processes(monkeypatch: pytest.MonkeyPatch) -> List[ProcessSample]:
    """The process table that the monitor sees, for the order of events that real processes rarely have."""
    table: List[ProcessSample] = []
    # Do not make the test runner adopt orphans.
    monkeypatch.setattr(resource_guard.ctypes, 'CDLL', Mock(return_value=Mock(prctl=Mock(return_value=0))))
    monkeypatch.setattr(resource_guard, '_available_memory', lambda: 100 * GIB)
    monkeypatch.setattr(resource_guard, '_GRACE_SECONDS', 0.1)
    monkeypatch.setattr(resource_guard, '_processes', lambda: list(table))
    # The simulated processes have nothing swapped out or compressed, on any platform.
    monkeypatch.setattr(resource_guard, '_memory_measure', lambda: MemoryMeasure.RSS_AND_SWAP)
    monkeypatch.setattr(resource_guard, '_tree_memory', lambda tree: sum(process.rss_bytes for process in tree))
    # The group of the guard. Windows has no process groups.
    monkeypatch.setattr(resource_guard.os, 'getpgrp', lambda: 99, raising=False)
    return table


@pytest.mark.parametrize('excess', [0, 1])
@pytest.mark.parametrize('memory, limit', [
    # A sampled limit applies as it is. Under a hard limit the guard stops earlier, at 4/5 of it.
    (None, 5 * GIB),
    (MemoryLimit(Path('unused'), 2, 5 * GIB), 4 * GIB),
])
def test_memory_boundary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, simulated_processes: List[ProcessSample],
                         memory: Optional[MemoryLimit], limit: int, excess: int):
    monkeypatch.setattr(MemoryLimit, 'oom_kills', lambda self: 0)
    monkeypatch.setattr(MemoryLimit, 'working_set_bytes', lambda self: 0)
    # The solver 11 left the group of its parent 10. Process 12 is unrelated.
    simulated_processes += [ProcessSample(11, 10, 11, limit - MIB + excess), ProcessSample(10, 1, 10, MIB),
                            ProcessSample(12, 1, 12, GIB)]
    monitor = ProcessTreeMonitor(tmp_path, 5 * GIB, 0, memory)
    worker = Mock(pid=10, poll=Mock(return_value=None))
    if excess:
        with pytest.raises(ResourceLimitError, match='RSS and swap limit exceeded'):
            monitor.sample(worker)
    else:
        monitor.sample(worker)
    assert monitor.peak_memory == limit + excess
    assert monitor.peak_processes == 2


def test_cgroup_working_set_limit_uses_actual_cap(tmp_path: Path, simulated_processes: List[ProcessSample]):
    # The cgroup can be smaller than requested. Its working set excludes inactive file pages.
    simulated_processes.append(ProcessSample(10, 1, 10, MIB))
    (tmp_path / 'memory.events').write_text('oom_kill 0\n', encoding='ascii')
    (tmp_path / 'memory.stat').write_text(f'inactive_file {MIB}\n', encoding='ascii')
    monitor = ProcessTreeMonitor(tmp_path, 10 * GIB, 0, MemoryLimit(tmp_path, 2, 5 * GIB))
    assert f'cgroup v2 hard limit {5 * GIB} bytes' in monitor.describe()
    worker = Mock(pid=10, poll=Mock(return_value=None))
    limit = 9 * GIB // 2
    for excess in (-1, 0, 1):
        (tmp_path / 'memory.current').write_text(str(limit + MIB + excess), encoding='ascii')
        if excess > 0:
            with pytest.raises(ResourceLimitError, match='Cgroup working set limit exceeded'):
                monitor.sample(worker)
        else:
            monitor.sample(worker)
        assert monitor.peak_working == limit + excess
    # The kernel can still kill the worker between the last sample and shutdown.
    simulated_processes.clear()
    worker.poll.return_value = -9
    (tmp_path / 'memory.events').write_text('oom_kill 1\n', encoding='ascii')
    monitor.stop(worker)
    assert f'Peak sampled cgroup working set {limit + 1} bytes' in monitor.summary()
    assert 'OOM kills before 0, last 1' in monitor.summary()


@supported_platform
def test_receipt_of_command_that_ends_before_first_sample(tmp_path: Path, simulated_processes: List[ProcessSample]):
    # A short command can end before the guard sees it in the process table. Its peak is then zero.
    output = tmp_path / 'run'
    status = resource_guard.supervise([sys.executable, '-c', ''], output,
                                      lambda: ProcessTreeMonitor(output, GIB, 0, None), 30)
    receipt = _receipt(output)
    assert status == 0, receipt
    assert ', peak live processes 0\nPeak sampled process-tree RSS and swap 0 bytes\n' in receipt
    assert receipt.endswith('Guard none\n')


@pytest.mark.parametrize('kills', [0, 1])
def test_checks_limits_until_last_helper_is_gone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                 simulated_processes: List[ProcessSample], kills: int):
    # The command has returned 0 while its helper 11 still runs. The helper then exits by itself or is killed.
    simulated_processes.append(ProcessSample(11, 10, 10, MIB))
    oom_kills = 0

    def exit_helper(seconds: float):
        nonlocal oom_kills
        simulated_processes.clear()
        oom_kills = kills

    monkeypatch.setattr(resource_guard.time, 'sleep', exit_helper)
    monkeypatch.setattr(MemoryLimit, 'oom_kills', lambda self: oom_kills)
    monkeypatch.setattr(MemoryLimit, 'working_set_bytes', lambda self: 0)
    monitor = ProcessTreeMonitor(tmp_path, 5 * GIB, 0, MemoryLimit(Path('unused'), 2, 5 * GIB))
    worker = Mock(pid=10, poll=Mock(return_value=0))
    if kills:
        with pytest.raises(ResourceLimitError, match='OOM kill count changed'):
            monitor.sample(worker)
    else:
        monitor.sample(worker)
    assert not simulated_processes


def test_cleanup_reports_surviving_helpers_after_the_deadline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                              simulated_processes: List[ProcessSample]):
    # The worker is gone, but a helper remains in its process group after the cleanup deadline.
    simulated_processes.append(ProcessSample(11, 10, 10, MIB))
    monkeypatch.setattr(resource_guard.os, 'kill', Mock())
    monkeypatch.setattr(resource_guard, '_GRACE_SECONDS', 0)
    monitor = ProcessTreeMonitor(tmp_path, GIB, 0, None)
    with pytest.raises(ResourceLimitError, match=r'Cannot stop PIDs \[11\]'):
        monitor.stop(Mock(pid=10, poll=Mock(return_value=0)))


@pytest.mark.parametrize('platform', ['linux', 'darwin'])
def test_finds_child_of_command_that_exits_before_first_sample(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                               simulated_processes: List[ProcessSample],
                                                               platform: str):
    # Only the group 10 of the command still connects its child 11 to it. Process 12 is unrelated.
    monkeypatch.setattr(resource_guard, 'sys', SimpleNamespace(platform=platform))
    simulated_processes += [ProcessSample(11, 1, 10, MIB), ProcessSample(12, 1, 12, MIB)]
    monitor = ProcessTreeMonitor(tmp_path, GIB, 0, None)
    with pytest.raises(ResourceLimitError, match='Command left 1 processes running'):
        monitor.sample(Mock(pid=10, poll=Mock(return_value=0)))


@supported_platform
def test_stops_command_without_process_samples(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # The command ignores the interrupt, its solver runs in a session of its own.
    pid_file = tmp_path / 'pid'
    code = 'import signal\nsignal.signal(signal.SIGINT, signal.SIG_IGN)\n' + _in_new_session(SLEEP, pid_file, wait=True)
    monkeypatch.setattr(resource_guard.ctypes, 'CDLL', Mock(return_value=Mock(prctl=Mock(return_value=0))))
    monitor = ProcessTreeMonitor(tmp_path, GIB, 0, None)
    monitor.grace_seconds = 0.2
    with subprocess.Popen([sys.executable, '-c', code], start_new_session=True) as worker:
        try:
            deadline = time.monotonic() + 20
            while not (pid_file.exists() and pid_file.read_text(encoding='utf-8')) and time.monotonic() < deadline:
                time.sleep(0.05)
            assert len(monitor._tree(worker)) == 2
            monkeypatch.setattr(resource_guard, '_GRACE_SECONDS', 0.1)
            monkeypatch.setattr(resource_guard, '_processes', Mock(side_effect=OSError('process table unavailable')))
            with pytest.raises(ResourceLimitError, match='Cannot verify that all processes stopped: process table'):
                monitor.stop(worker)
            assert worker.returncode == -signal.SIGKILL
        finally:
            worker.kill()
    _assert_stopped(pid_file)


@pytest.mark.parametrize('platform, limited, systemd, requested, expected', [
    ('linux', True, True, 'auto', 'cgroup'),
    ('linux', False, True, 'auto', 'systemd'),
    ('linux', False, False, 'auto', None),
    ('linux', False, True, 'cgroup', None),
    ('linux', True, False, 'systemd', None),
    ('linux', True, True, 'systemd', 'systemd'),
    ('linux', True, True, 'sampled', 'sampled'),
    ('darwin', False, False, 'auto', None),
    ('darwin', False, False, 'cgroup', None),
    ('darwin', False, False, 'sampled', 'sampled'),
    ('win32', False, False, 'sampled', None),
])
def test_never_falls_back_to_sampling(monkeypatch: pytest.MonkeyPatch, platform: str, limited: bool, systemd: bool,
                                      requested: str, expected: Optional[str]):
    limit = MemoryLimit(Path('unused'), 2, GIB)
    check = Mock(return_value=limit) if limited else Mock(side_effect=ResourceLimitError('no hard limit'))
    monkeypatch.setattr(resource_guard, 'sys', SimpleNamespace(platform=platform))
    monkeypatch.setattr(resource_guard, 'check_memory_limit', check)
    monkeypatch.setattr(resource_guard, '_systemd_available', lambda: systemd)
    if expected is None:
        with pytest.raises(ResourceLimitError):
            select_memory_control(MemoryControl(requested), GIB)
    else:
        control, memory = select_memory_control(MemoryControl(requested), GIB)
        assert control == expected
        assert memory == (limit if expected == 'cgroup' else None)


def test_refused_memory_control_is_not_mistaken_for_status_of_command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                      capsys: pytest.CaptureFixture[str]):
    # Many programs return 2 themselves, for example for wrong arguments.
    launch = Mock()
    monkeypatch.setattr(resource_guard.subprocess, 'Popen', launch)
    monkeypatch.setattr(resource_guard, 'select_memory_control', Mock(side_effect=ResourceLimitError('no hard limit')))
    status = resource_guard.main(['--memory', '4G', '--timeout', '60', '--output', str(tmp_path / 'run'),
                                  '--', 'solver'])
    assert status == GUARD_FAILURE_STATUS
    assert 'no hard limit' in capsys.readouterr().err
    launch.assert_not_called()


def test_systemd_scope_is_verified_from_inside(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    execute = Mock(side_effect=SystemExit(0))
    monkeypatch.setattr(resource_guard.os, 'execvp', execute)
    monkeypatch.setattr(resource_guard, 'select_memory_control', lambda *args: (MemoryControl.SYSTEMD, None))
    with pytest.raises(SystemExit):
        resource_guard.main(['--memory', '4G', '--timeout', '60', '--output', str(tmp_path),
                             '--', 'solver', '--memory', '1'])
    command = execute.call_args.args[1]
    split = command.index('--')
    scope, restarted = command[:split], command[split + 1:]
    assert scope[0] == 'systemd-run'
    assert {f'MemoryMax={4 * GIB}', 'MemorySwapMax=0'} <= set(scope)
    # The guard inside the scope must insist on the limit, or it would start scopes forever.
    assert restarted[restarted.index('--memory-control') + 1] == 'cgroup'
    assert restarted[restarted.index('--') + 1:] == ['solver', '--memory', '1']


@pytest.fixture
def systemd_scope():
    """Skip without a systemd user instance. The CI job creates a scope itself, so that it cannot skip unnoticed."""
    if shutil.which('systemd-run') is None:
        pytest.skip('needs systemd')
    probe = subprocess.run(['systemd-run', '--user', '--scope', '--quiet', '--collect', 'true'], capture_output=True,
                           text=True, encoding='utf-8', errors='replace', timeout=30)
    if probe.returncode:
        pytest.skip(f'cannot create a systemd scope: {probe.stderr.strip()}')


@pytest.mark.parametrize('command, status, reasons', [
    # The solver runs in a session of its own, but must not leave the scope.
    (SLEEP.replace('60', '1'), 0, ['none']),
    # The allocation takes less time than one sampling interval, so usually only the kernel can stop it.
    (ALLOCATE, GUARD_FAILURE_STATUS, ['Cgroup OOM kill count changed', 'Cgroup working set limit exceeded',
                                      'Sampled process-tree RSS and swap limit exceeded']),
])
def test_systemd_scope_limits_memory(tmp_path: Path, systemd_scope: None, command: str, status: int,
                                     reasons: List[str]):
    pid_file = tmp_path / 'pid'
    result = run_guarded(tmp_path / 'run', sys.executable, '-c', _in_new_session(command, pid_file, wait=True),
                         memory='200M', control='systemd')
    assert result.returncode == status, result.stderr
    receipt = _receipt(tmp_path / 'run')
    assert f'cgroup v2 hard limit {200 * MIB} bytes\nmemory.swap.max=0\n' in receipt
    assert any(receipt.endswith(f'Guard {reason}\n') for reason in reasons), receipt
    _assert_stopped(pid_file)


@pytest.mark.parametrize('text, value', [('1', 1), ('300M', 300 * MIB), ('5G', 5 * GIB), ('0', None), ('0G', None),
                                         ('-1', None), ('1.5G', None), ('5g', None), ('', None)])
def test_byte_count(text: str, value: Optional[int]):
    if value is None:
        with pytest.raises(resource_guard.argparse.ArgumentTypeError):
            resource_guard._byte_count(text)
    else:
        assert resource_guard._byte_count(text) == value


def test_runs_without_installed_dependencies():
    # A compute server needs only Python and a checkout.
    result = subprocess.run([sys.executable, '-I', '-S', '-c', f'import sys; sys.path.insert(0, {str(SOURCE)!r}); '
                             'from kpex.common.resource_guard import main; main(["--help"])'],
                            capture_output=True, text=True, encoding='utf-8')
    assert result.returncode == 0, result.stderr
    assert '--memory-control' in result.stdout
