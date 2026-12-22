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

"""Verify the current process's Linux memory controller before starting a solver."""

from dataclasses import dataclass
from mmap import PAGESIZE
from pathlib import Path, PurePosixPath
import re
import sys
from typing import Dict, Final, Literal, Optional, Tuple


DEFAULT_MEMORY_LIMIT_BYTES: Final[int] = 5 * 1024 ** 3
_PROC: Final[Path] = Path('/proc')


class ResourceLimitError(Exception):
    """A resource limit cannot be verified or enforced, or was exceeded."""


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding='utf-8')
    except (OSError, UnicodeError) as exc:
        raise ResourceLimitError(f'Cannot verify memory limits or accounting at {path}: {exc}') from exc


def _mount_path(value: str) -> str:
    # mountinfo escapes whitespace and backslashes as octal sequences.
    return re.sub(r'\\([0-7]{3})', lambda match: chr(int(match[1], 8)), value)


def _memory_controller() -> Tuple[Path, Literal[1, 2]]:
    # In a hybrid hierarchy only one controller owns memory. Never fall
    # back to the unified mount when the v1 controller is inaccessible.
    memberships: Dict[int, PurePosixPath] = {}
    version: Literal[1, 2]
    for line in _read(_PROC / 'self/cgroup').splitlines():
        fields = line.split(':', 2)
        if len(fields) != 3:
            raise ResourceLimitError('Cannot identify the process cgroup')
        hierarchy, controllers, group = fields
        if 'memory' in controllers.split(','):
            version = 1
        elif hierarchy == '0' and not controllers:
            version = 2
        else:
            continue
        path = PurePosixPath(group)
        if version in memberships or not path.is_absolute() or '..' in path.parts:
            raise ResourceLimitError(f'Invalid or ambiguous cgroup membership: {line}')
        memberships[version] = path

    version = 1 if 1 in memberships else 2
    if version not in memberships:
        raise ResourceLimitError('Missing memory cgroup membership')
    group_path = memberships[version]
    directories = set()
    for line in _read(_PROC / 'self/mountinfo').splitlines():
        before, _, after = line.partition(' - ')
        mount, filesystem = before.split(), after.split()
        if len(mount) < 6 or len(filesystem) < 3:
            raise ResourceLimitError('Invalid cgroup mount information')
        if version == 1:
            if filesystem[0] != 'cgroup' or 'memory' not in filesystem[2].split(','):
                continue
        elif filesystem[0] != 'cgroup2':
            continue
        # Both roots are relative to the process's cgroup namespace. A
        # Docker bind mount may already start at the container's cgroup.
        root = PurePosixPath(_mount_path(mount[3]))
        target = Path(_mount_path(mount[4]))
        if target.is_absolute() and '..' not in target.parts and group_path.is_relative_to(root):
            directories.add(target / group_path.relative_to(root))
    if len(directories) != 1:
        raise ResourceLimitError(f'Cannot identify a unique cgroup v{version} memory mount for {group_path}')
    return directories.pop(), version


def _number(path: Path) -> int:
    value = _read(path).strip()
    if not value.isascii() or not value.isdecimal():
        raise ResourceLimitError(f'Expected a finite nonnegative integer at {path}, got {value!r}')
    return int(value)


def _counters(path: Path) -> Dict[str, int]:
    counters = {}
    for line in _read(path).splitlines():
        fields = line.split()
        if len(fields) != 2 or not fields[1].isascii() or not fields[1].isdecimal() or fields[0] in counters:
            raise ResourceLimitError(f'Invalid cgroup accounting at {path}: {line!r}')
        counters[fields[0]] = int(fields[1])
    return counters


def _check_swap_usage(stats: Dict[str, int]):
    # Swappiness zero prevents swapping under local reclaim only. Global
    # reclaim can still swap pages without increasing the combined charge.
    # Check the whole subtree at startup and again on every sample.
    # https://docs.kernel.org/admin-guide/cgroup-v1/memory.html sections 2.4.1 and 5.3
    if 'total_swap' not in stats:
        raise ResourceLimitError('Missing total_swap in cgroup v1 memory.stat')
    for key in ('total_swap', 'swap'):
        if stats.get(key):
            raise ResourceLimitError(f'Observed cgroup v1 swap usage: {key}={stats[key]} bytes')


@dataclass(frozen=True)
class MemoryLimit:
    directory: Path
    version: Literal[1, 2]
    limit_bytes: int

    def working_set_bytes(self) -> int:
        """Estimate resident working set as usage less inactive file pages."""
        stats = _counters(self.directory / 'memory.stat')
        if self.version == 1:
            _check_swap_usage(stats)
            usage = _number(self.directory / 'memory.usage_in_bytes')
            inactive = 'total_inactive_file'
        else:
            usage = _number(self.directory / 'memory.current')
            inactive = 'inactive_file'
        if inactive not in stats:
            raise ResourceLimitError(f'Missing {inactive} in memory.stat')
        return max(0, usage - stats[inactive])

    def oom_kills(self) -> int:
        path = self.directory / ('memory.oom_control' if self.version == 1 else 'memory.events')
        counters = _counters(path)
        if 'oom_kill' not in counters:
            raise ResourceLimitError(f'Missing oom_kill in {path}')
        return counters['oom_kill']


def check_memory_limit(directory: Optional[Path] = None, maximum_bytes: int = DEFAULT_MEMORY_LIMIT_BYTES, *,
                       monitor_swap: bool = False) -> MemoryLimit:
    """Verify the current memory controller or an explicitly supplied directory.

    Only a guard that stops the worker on any failed working_set_bytes()
    sample may opt into monitored cgroup v1 operation with active host swap.
    """
    if directory is None:
        directory, version = _memory_controller()
    else:
        version = 1 if (directory / 'memory.limit_in_bytes').exists() else 2
    limit = _number(directory / ('memory.limit_in_bytes' if version == 1 else 'memory.max'))
    # v1 reports PAGE_COUNTER_MAX pages as a number even for unlimited groups.
    max_pages = sys.maxsize if sys.maxsize == 2 ** 31 - 1 else sys.maxsize // PAGESIZE
    if not 0 < limit <= maximum_bytes or (version == 1 and limit >= max_pages * PAGESIZE):
        raise ResourceLimitError(f'Solving requires a positive finite hard memory cap at most {maximum_bytes} bytes, '
                               f'got {limit}')
    if version == 1:
        combined = _number(directory / 'memory.memsw.limit_in_bytes')
        if combined != limit or _number(directory / 'memory.swappiness') != 0:
            raise ResourceLimitError('cgroup v1 requires equal memory and memory+swap limits and zero swappiness')
        _check_swap_usage(_counters(directory / 'memory.stat'))
        if (monitor_swap is not True
                and _read(_PROC / 'swaps').split() != ['Filename', 'Type', 'Size', 'Used', 'Priority']):
            raise ResourceLimitError('Unmonitored cgroup v1 requires disabled host swap verified by /proc/swaps')
    elif _number(directory / 'memory.swap.max') != 0:
        raise ResourceLimitError('cgroup v2 requires zero swap')
    return MemoryLimit(directory, version, limit)
