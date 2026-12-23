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

"""Commands under the sampled limits of the resource guard."""

from pathlib import Path
import subprocess
import sys
from typing import List

import pytest

SOURCE = Path(__file__).resolve().parents[2]

supported_platform = pytest.mark.skipif(sys.platform not in ('linux', 'darwin'),
                                        reason='the guard supports Linux and macOS')


def guarded_command(output: Path, *command: str, memory: str = '300M', timeout: float = 30,
                    free: str = '1M', control: str = 'sampled') -> List[str]:
    return [sys.executable, '-m', 'kpex.common.resource_guard', '--memory-control', control, '--memory', memory,
            '--timeout', str(timeout), '--minimum-free-disk', free, '--output', str(output), '--', *command]


def run_guarded(output: Path, *command: str, **options: object) -> subprocess.CompletedProcess:
    return subprocess.run(guarded_command(output, *command, **options), cwd=SOURCE, capture_output=True, text=True,
                          encoding='utf-8', timeout=60)
