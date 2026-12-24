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
Arguments that aren't UTF-8, e.g. a path with a Latin-1 name on Linux: Python reads such a byte as a surrogate,
which no protobuf message, JSON file or stream takes
"""

from __future__ import annotations

from pathlib import Path
from typing import *

import allure
import pytest

from kpex.kpex_cli import KpexCLI
from kpex.pex25d.diagnostics import ExitCode
from tests.common.cli_runner import run_cli


def argument(data: bytes) -> str:
    """
    :return: the argument as Python reads it on Linux. The report of the tests doesn't take it as parameter
    """
    return data.decode('utf-8', errors='surrogateescape')


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Encoding")
@pytest.mark.parametrize('argv, option, value', [
    ([b'extract', b'--pdk', b'sky130A', b'--2.5D', b'--layout', b'ch\xb5p.gds'], '--layout', r'ch\xb5p.gds'),
    ([b'extract', b'--pdk', b'sky130A', b'--2.5D', b'--lvsdb=ch\xb5p.lvsdb'], '--lvsdb', r'ch\xb5p.lvsdb'),
    ([b'--pdk', b'sky130A', b'--2.5D', b'--layout', b'ch\xb5p.gds'], '--layout', r'ch\xb5p.gds'),
    ([b'extract', b'--pdk', b'sky130A', b'--2.5D', b'--layout', b'chip.gds', b'--cut', b'A', b'--cut', b'B\xb5'],
     '--cut', r'B\xb5'),
    ([b'extract', b'--pdk', b'sky130A', b'--magic', b'--layout', b'chip.gds', b'--cell', b'ch\xb5p'],
     '--cell', r'ch\xb5p'),
    # NOTE: also one that the option converts, which must not see it
    ([b'extract', b'--pdk', b'sky130A', b'--2.5D', b'--layout', b'chip.gds', b'--halo', b'1\xb5'], '--halo', r'1\xb5'),
    ([b'pex25d', b'--pdk', b'sky130A', b'--layout', b'chip.gds', b'--out-file', b'\xb5.pex25d.pb'],
     '--out-file', r'\xb5.pex25d.pb'),
    ([b'calibrate', b'prepare', b'--pdk', b'sky130A', b'--patterns', b'\xb5.json', b'--out-dir', b'out'],
     '--patterns', r'\xb5.json'),
    ([b'technology', b'diff', b'base.pb.json', b'\xb5.pb.json'], 'CANDIDATE_CATALOG', r'\xb5.pb.json'),
], ids=['path', 'path after =', 'without subcommand', 'pattern', 'cell', 'number', 'pex25d', 'calibrate', 'positional'])
def test_argument_that_is_not_utf8_is_a_usage_error_naming_its_option(argv: List[bytes], option: str, value: str,
                                                                      tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('COLUMNS', '300')
    code, output = run_cli(KpexCLI().main, ['kpex', *map(argument, argv)])
    assert code == ExitCode.USAGE, ascii(output)
    errors = [line for line in output.splitlines() if ': error: argument ' in line]
    assert len(errors) == 1 and option in errors[0] and errors[0].endswith(f": '{value}' isn't UTF-8"), errors
    output.encode('utf-8')  # NOTE: what stdout does, also with the command line in front of the error
    assert list(tmp_path.iterdir()) == []


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Encoding")
def test_argument_in_utf8_reaches_its_option(tmp_path: Path):
    base = tmp_path / 'µ.pb.json'
    code, output = run_cli(KpexCLI().main, ['kpex', 'technology', 'diff', str(base), 'other.pb.json'])
    assert code != 0 and "isn't UTF-8" not in output and 'µ.pb.json' in output, output
