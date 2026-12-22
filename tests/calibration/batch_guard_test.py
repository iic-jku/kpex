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

"""Exercise the PID-1 supervisor against a private, simulated Linux process table."""

from pathlib import Path
import subprocess
from types import SimpleNamespace
from typing import Dict, Sequence, TextIO
from unittest.mock import Mock, call

import pytest

from kpex.calibration import batch_guard as guard
from kpex.common import resource_guard
from kpex.common.memory_limits import ResourceLimitError

GIB = 1024 ** 3


class Container:
    def __init__(self, path: Path, patch: pytest.MonkeyPatch):
        self.proc = path / 'proc'
        self.output = path / 'task'
        self.process(1)
        self.worker = Mock(returncode=None)
        self.worker.poll.side_effect = lambda: self.worker.returncode
        self.worker.wait.side_effect = self.finish
        self.launch = Mock(side_effect=self.start)
        self.memory = Mock(version=1, limit_bytes=5 * GIB)
        self.memory.working_set_bytes.return_value = 0
        self.memory.oom_kills.return_value = 2
        self.check = Mock(return_value=self.memory)
        self.os = Mock(environ={'OMP_NUM_THREADS': '9', 'PATH': '/bin'})
        self.os.getpid.return_value = 1
        self.os.readlink.return_value = '1'
        self.os.sched_getaffinity.return_value = {4}
        self.os.sysconf.return_value = 4096
        self.signals = Mock(SIGINT=2, SIGTERM=15, SIGKILL=9)
        self.free = Mock(return_value=SimpleNamespace(free=12 * GIB))
        self.clock = Mock(return_value=0)
        patch.setattr(guard, '_PROC', self.proc)
        patch.setattr(guard, 'os', self.os)
        patch.setattr(guard, 'signal', self.signals)
        patch.setattr(guard, 'shutil', SimpleNamespace(disk_usage=self.free))
        patch.setattr(guard, 'check_memory_limit', self.check)
        patch.setattr(guard.subprocess, 'Popen', self.launch)
        for name, value in (('os', self.os), ('signal', self.signals), ('time', SimpleNamespace(monotonic=self.clock))):
            patch.setattr(resource_guard, name, value)

    def process(self, pid: int, pages: int = 1, group: str = '1:memory:/', state: str = 'R'):
        directory = self.proc / str(pid)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / 'cgroup').write_text(group, encoding='ascii')
        # Separate sessions, with spaces and ')' in comm. RSS is field 24.
        (directory / 'stat').write_text(f'{pid} (a) b) {state} 1 {pid} {pid} ' + '0 ' * 17 + f'{pages} 0',
                                         encoding='ascii')

    def start(self, command: Sequence[str], *, stdout: TextIO, env: Dict[str, str], **kwargs: object) -> Mock:
        self.process(2)
        self.process(3)
        print(f"Worker threads {env['OMP_NUM_THREADS']}", file=stdout)
        return self.worker

    def finish(self, timeout: float, code: int = 0, detached: bool = False) -> int:
        self.process(2, state='Z')
        if not detached:
            self.process(3, state='Z')
        self.worker.returncode = code
        return code

    def run(self) -> int:
        return guard.run_guarded(['worker', '--task', 'plates'], self.output, 5 * GIB, 60)

    def receipt(self) -> str:
        return (self.output / 'resources.txt').read_text(encoding='utf-8')


@pytest.fixture
def container(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Container:
    return Container(tmp_path, monkeypatch)


@pytest.mark.parametrize('code, expected', [(0, 0), (12, 12), (-9, 137)])
def test_worker_result_and_complete_tree(container: Container, code: int, expected: int):
    container.worker.wait.side_effect = lambda timeout: container.finish(timeout, code)
    assert container.run() == expected
    container.check.assert_called_once_with(maximum_bytes=5 * GIB, monitor_swap=True)
    assert 'peak live processes 3' in container.receipt()
    assert 'process-tree RSS 12288 bytes' in container.receipt()
    assert f'Worker exit {code}' in container.receipt()
    assert (container.output / 'worker.log').read_text(encoding='utf-8') == 'Worker threads 1\n'
    env = container.launch.call_args.kwargs['env']
    assert env['PATH'] == '/bin'
    assert all(env[key] == '1' for key in ('OMP_NUM_THREADS', 'OMP_THREAD_LIMIT', 'OPENBLAS_NUM_THREADS',
                                           'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'))
    previous = container.receipt()
    assert container.run() != 0
    assert container.receipt() == previous
    container.launch.assert_called_once()


def test_thresholds_use_the_actual_container_limit(container: Container):
    # A smaller Docker cap should lower both stops. Exactly at the thresholds
    # (including the reserve during execution) the task can still complete.
    container.memory.limit_bytes = 5 * GIB // 2
    container.memory.version = 2
    container.memory.working_set_bytes.return_value = 9 * GIB // 4

    def launch(*args: object, **kwargs: object) -> Mock:
        worker = container.start(*args, **kwargs)
        container.process(3, pages=2 * GIB // 4096 - 2)
        container.free.return_value.free = 10 * GIB
        return worker

    container.launch.side_effect = launch
    assert container.run() == 0
    assert f'RSS limit {2 * GIB}, working set limit {9 * GIB // 4}' in container.receipt()
    assert 'memory.swap.max=0' in container.receipt()


@pytest.mark.parametrize('failure', ['pid', 'namespace', 'affinity', 'busy', 'cgroup', 'space', 'swap', 'deadline'])
def test_stop_before_launch(container: Container, failure: str):
    match failure:
        case 'pid':
            container.os.getpid.return_value = 2
        case 'namespace':
            container.os.readlink.return_value = '42'
        case 'affinity':
            container.os.sched_getaffinity.return_value = {1, 2}
        case 'busy':
            container.process(5)
        case 'cgroup':
            container.check.side_effect = ResourceLimitError('Cannot verify hard limit')
        case 'space':
            container.free.return_value.free -= 1
        case 'swap':
            container.memory.working_set_bytes.side_effect = ResourceLimitError('Unexpected swap')
        case 'deadline':
            container.clock.side_effect = (0, 60, 60)
        case _:
            raise NotImplementedError(f'Preflight fault {failure}')
    assert container.run() != 0
    assert 'Worker exit not launched' in container.receipt()
    container.launch.assert_not_called()
    container.os.kill.assert_not_called()


@pytest.mark.parametrize('fault, reason', [('rss', 'RSS limit'), ('working', 'working set limit'),
                                            ('group', 'left the verified cgroup'), ('deadline', 'deadline exceeded'),
                                            ('cpu', 'not confined to CPU'), ('stat', 'Cannot verify RSS'),
                                            ('swap', 'Unexpected swap'), ('disk', 'Insufficient output space'),
                                            ('signal', 'Cancelled by signal 15')])
def test_stop_while_running(container: Container, fault: str, reason: str):
    def launch(*args: object, **kwargs: object) -> Mock:
        worker = container.start(*args, **kwargs)
        match fault:
            case 'rss':
                # The worker alone is tiny. The detached solver breaches the cap.
                container.process(3, pages=4 * GIB // 4096)
            case 'working':
                container.memory.working_set_bytes.return_value = 9 * GIB // 2 + 1
            case 'group':
                container.process(3, group='1:memory:/other')
            case 'cpu':
                container.os.sched_getaffinity.side_effect = lambda pid: {5} if pid == 3 else {4}
            case 'stat':
                (container.proc / '3/stat').write_text('3 (truncated)', encoding='ascii')
            case 'deadline':
                container.clock.return_value = 60
            case 'swap':
                container.memory.working_set_bytes.side_effect = ResourceLimitError('Unexpected swap')
            case 'disk':
                container.free.return_value.free = 10 * GIB - 1
            case 'signal':
                container.signals.signal.call_args_list[0].args[1](15, None)
            case _:
                raise NotImplementedError(f'Runtime fault {fault}')
        return worker

    container.launch.side_effect = launch
    # Worker ignores cancellation. The guard must target both sessions.
    container.worker.wait.side_effect = subprocess.TimeoutExpired('worker', 1)
    assert container.run() != 0
    assert reason in container.receipt()
    container.worker.send_signal.assert_called_once_with(2)
    container.os.kill.assert_has_calls([call(2, 9), call(3, 9)], any_order=True)
    assert not any(c.args[0] == 1 for c in container.os.kill.call_args_list)


def test_graceful_exit_after_cancellation_is_not_success(container: Container):
    def wait(timeout: float) -> int:
        if not container.worker.send_signal.called:
            container.signals.signal.call_args_list[0].args[1](15, None)
            raise subprocess.TimeoutExpired('worker', timeout)
        return container.finish(timeout)

    container.worker.wait.side_effect = wait
    assert container.run() != 0
    container.worker.send_signal.assert_called_once_with(2)
    assert 'Worker exit 0' in container.receipt()
    assert 'Cancelled by signal 15' in container.receipt()


@pytest.mark.parametrize('fault', ['oom', 'orphan', 'swap'])
def test_fast_success_does_not_hide_final_failure(container: Container, fault: str):
    def finish(timeout: float) -> int:
        if fault == 'oom':
            container.memory.oom_kills.return_value += 1
        if fault == 'swap':
            container.memory.working_set_bytes.side_effect = ResourceLimitError('Unexpected swap')
        return container.finish(timeout, detached=fault == 'orphan')

    container.worker.wait.side_effect = finish
    assert container.run() != 0
    assert 'Worker exit 0' in container.receipt()
    if fault == 'orphan':
        container.os.kill.assert_any_call(3, 9)
    if fault == 'oom':
        assert 'OOM kills before 2, last 3' in container.receipt()
