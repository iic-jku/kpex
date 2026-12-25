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

"""Exercise Linux memory accounting without requiring a privileged test process."""

from pathlib import Path
import sys
from typing import Optional

import pytest

from kpex.calibration import make_workflow
from kpex.common import memory_limits
from kpex.common.memory_limits import ResourceLimitError, check_memory_limit


SWAP_HEADER = 'Filename\tType\tSize\tUsed\tPriority\n'


@pytest.fixture
def proc(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / 'proc'
    (root / 'self').mkdir(parents=True)
    (root / 'swaps').write_text(SWAP_HEADER, encoding='ascii')
    monkeypatch.setattr(memory_limits, '_PROC', root)
    return root


def _controller(directory: Path, version: int, limit: int = 4096):
    directory.mkdir(parents=True, exist_ok=True)
    if version == 1:
        files = {
            'memory.limit_in_bytes': str(limit), 'memory.memsw.limit_in_bytes': str(limit),
            'memory.swappiness': '0', 'memory.usage_in_bytes': '3072',
            'memory.stat': 'inactive_file 128\ntotal_inactive_file 512\nswap 0\ntotal_swap 0',
            'memory.oom_control': 'oom_kill_disable 0\nunder_oom 0\noom_kill 3',
        }
    else:
        files = {
            'memory.max': str(limit), 'memory.swap.max': '0', 'memory.current': '3072',
            'memory.stat': 'inactive_file 512', 'memory.events': 'max 5\noom 4\noom_kill 3',
        }
    for name, value in files.items():
        (directory / name).write_text(value + '\n', encoding='ascii')


def _mount_controller(proc: Path, version: int, root: str, member: str, relative: str) -> Path:
    mount = proc.parent / 'control groups'
    directory = mount / relative
    _controller(directory, version)
    membership = f'6:cpu,memory:{member}\n0::/other' if version == 1 else f'0::{member}'
    filesystem = 'cgroup cgroup rw,cpu,memory' if version == 1 else 'cgroup2 cgroup rw'
    target = mount.as_posix().replace(' ', r'\040')
    (proc / 'self/cgroup').write_text(f'7:pids:/other\n{membership}\n', encoding='ascii')
    (proc / 'self/mountinfo').write_text(
        '18 1 0:18 / /other ro - cgroup cgroup rw,pids\n'
        f'20 1 0:20 {root} {target} ro shared:1 - {filesystem}\n', encoding='utf-8')
    return directory


@pytest.mark.parametrize('version', [1, 2])
@pytest.mark.parametrize('root,member,relative', [
    ('/', '/', ''),                                  # private cgroup namespace
    ('/docker/id', '/docker/id/batch', 'batch'),     # subtree bind mount
    ('/', '/docker/id/batch', 'docker/id/batch'),    # host hierarchy
])
def test_reads_process_controller(proc: Path, version: int, root: str, member: str, relative: str):
    directory = _mount_controller(proc, version, root, member, relative)
    memory = check_memory_limit(maximum_bytes=4096)
    assert (memory.directory, memory.version, memory.limit_bytes) == (directory, version, 4096)
    assert memory.working_set_bytes() == 2560
    assert memory.oom_kills() == 3


@pytest.mark.parametrize('name,record,reason', [
    ('cgroup', '0:', 'Cannot identify the process cgroup'),
    ('cgroup', '7:pids:/other', 'Missing memory cgroup membership'),
    ('mountinfo', '20 1 0:20 / /sys/fs/cgroup ro', 'Invalid cgroup mount information'),
])
def test_incomplete_controller_information(proc: Path, name: str, record: str, reason: str):
    _mount_controller(proc, 2, '/', '/', '')
    (proc / 'self' / name).write_text(record, encoding='ascii')
    with pytest.raises(ResourceLimitError, match=reason):
        check_memory_limit()


@pytest.mark.parametrize('membership', ['0::/missing', '0::/../other', '8:memory:/\n0::/', '0::/\n0::/other'])
def test_does_not_fall_back_to_visible_limits(proc: Path, membership: str):
    mount = proc.parent / 'unified'
    _controller(mount, 2)
    (proc / 'self/cgroup').write_text(membership, encoding='ascii')
    (proc / 'self/mountinfo').write_text(f'20 1 0:20 / {mount.as_posix()} ro - cgroup2 cgroup rw\n', encoding='utf-8')
    with pytest.raises(ResourceLimitError):
        check_memory_limit()


@pytest.mark.parametrize('limit,maximum', [(0, 4096), (4097, 4096), (2 ** 63 - 4096, 2 ** 64 - 1)])
def test_v1_requires_positive_finite_limit_within_budget(proc: Path, limit: int, maximum: int):
    _controller(proc, 1, limit)
    with pytest.raises(ResourceLimitError, match='hard memory cap'):
        check_memory_limit(proc, maximum_bytes=maximum)


@pytest.mark.parametrize('version,name,value', [
    (1, 'memory.limit_in_bytes', None),
    (1, 'memory.memsw.limit_in_bytes', None), (1, 'memory.memsw.limit_in_bytes', '4097'),
    (1, 'memory.swappiness', None), (1, 'memory.swappiness', '1'),
    (1, 'memory.stat', 'swap 0'), (1, 'memory.stat', 'total_swap 1\nswap 0'),
    (1, 'memory.stat', 'total_swap 0\nswap 1'), (1, 'memory.stat', 'total_swap 1\ntotal_swap 0'),
    (2, 'memory.max', None), (2, 'memory.swap.max', None), (2, 'memory.swap.max', 'invalid'),
    (2, 'memory.swap.max', '1'),
])
def test_missing_or_unproven_memory_limits(proc: Path, version: int, name: str, value: Optional[str]):
    _controller(proc, version)
    if value is None:
        (proc / name).unlink()
    else:
        (proc / name).write_text(value, encoding='ascii')
    with pytest.raises(ResourceLimitError):
        check_memory_limit(proc)


@pytest.mark.parametrize('swaps', [None, '', SWAP_HEADER + '/swap file 1024 0 -2\n'])
def test_makefile_limits_require_disabled_host_swap_on_v1(proc: Path, swaps: Optional[str],
                                                         monkeypatch: pytest.MonkeyPatch,
                                                         capsys: pytest.CaptureFixture[str]):
    _mount_controller(proc, 1, '/docker/id', '/docker/id', '')
    if swaps is None:
        (proc / 'swaps').unlink()
    else:
        (proc / 'swaps').write_text(swaps, encoding='ascii')
    monkeypatch.setattr(sys, 'argv', ['make_workflow', 'limits', '--maximum-bytes', '4096'])
    with pytest.raises(SystemExit) as exc:
        make_workflow.main()
    assert exc.value.code == 2
    assert 'swaps' in capsys.readouterr().err


def test_limits_explains_how_to_enclose_make_when_proc_is_missing(
        proc: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    monkeypatch.setattr(sys, 'argv', ['make_workflow', 'limits', '--maximum-bytes', str(3 << 30)])
    with pytest.raises(SystemExit) as exc:
        make_workflow.main()
    assert exc.value.code == 2
    diagnostic = capsys.readouterr().err
    assert 'Cannot verify' in diagnostic
    assert '--memory=3g --memory-swap=3g' in diagnostic
    assert '--memory-swappiness=0' in diagnostic and 'host swap' in diagnostic


@pytest.mark.parametrize('reading,error', [
    ('total_swap 4096', 'total_swap=4096 bytes'), ('swap 0', 'Missing total_swap'),
])
def test_v1_rechecks_swap_on_every_sample(proc: Path, reading: str, error: str):
    _controller(proc, 1)
    (proc / 'swaps').write_text(SWAP_HEADER + '/swap file 1024 0 -2\n', encoding='ascii')
    stats = proc / 'memory.stat'
    stats.write_text('total_inactive_file 0\ntotal_swap 0\n', encoding='ascii')
    memory = check_memory_limit(proc, maximum_bytes=4097, monitor_swap=True)
    assert memory.working_set_bytes() == 3072
    stats.write_text(f'total_inactive_file 0\n{reading}\n', encoding='ascii')
    with pytest.raises(ResourceLimitError, match=error):
        memory.working_set_bytes()
    with pytest.raises(ResourceLimitError, match=error):
        check_memory_limit(proc, monitor_swap=True)


@pytest.mark.parametrize('version,events', [(1, 'memory.oom_control'), (2, 'memory.events')])
def test_missing_accounting_is_not_a_zero_sample(proc: Path, version: int, events: str):
    _controller(proc, version)
    memory = check_memory_limit(proc)
    (proc / events).write_text('oom 0\n', encoding='ascii')
    (proc / 'memory.stat').write_text('total_swap 0\n', encoding='ascii')
    with pytest.raises(ResourceLimitError, match='oom_kill'):
        memory.oom_kills()
    with pytest.raises(ResourceLimitError, match='inactive_file'):
        memory.working_set_bytes()
