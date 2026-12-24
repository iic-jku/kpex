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
The command line tools write UTF-8, also where the locale has another encoding,
e.g. cp1252 of a pipe on Windows (here set by PYTHONIOENCODING)
"""

from __future__ import annotations

import itertools
from typing import *

import allure
import pytest

from kpex.pex25d.diagnostics import ExitCode
from kpex.util.stdio import is_utf8, printable
from tests.common.cli_runner import run_cli_process

CP1252_PIPE = {'PYTHONIOENCODING': 'cp1252', 'COLUMNS': '300'}  # NOTE: no line breaks within the texts


@allure.parent_suite("Unit Tests")
@allure.tag("CLI")
@pytest.mark.parametrize('module, argv, text', [
    ('kpex', ['extract', '-h'], "log_level ∈ {"),
    ('kpex.pex25d', ['-h'], "log_level ∈ {"),
    ('kpex.netlist', ['reduce', '-h'], "an integer ≥ 1"),
], ids=['kpex', 'pex25d', 'netlist'])
def test_help_in_utf8(module: str, argv: List[str], text: str):
    result = run_cli_process(module, argv, env=CP1252_PIPE)
    assert result.returncode == 0, result.stderr
    assert text in result.stdout, result.stderr


@allure.parent_suite("Unit Tests")
@allure.tag("CLI")
def test_messages_in_utf8(tmp_path):
    result = run_cli_process('kpex.netlist', ['reduce', str(tmp_path / 'line.spice'), '--ticer-max-degree', 'x'],
                             env=CP1252_PIPE)
    assert result.returncode == ExitCode.USAGE, result.stderr
    assert "must be an integer ≥ 1, got 'x'" in result.stderr


@allure.parent_suite("Unit Tests")
@allure.tag("CLI")
def test_printable_shows_only_bytes_that_are_not_utf_8_differently():
    assert printable('B\udcb5') == r'B\xb5'
    # Names of the netlists are shown as they are: escaped by KLayout, UTF-8, an escape of a byte that is ASCII
    for name in ('A', r'x\$1', r'\\', 'aµ', r'a\x41', 'xb5'):
        assert printable(name) == name
    assert printable(r'B\xb5') == r'B\\xb5'  # NOTE: only a name that looks like the first one


@allure.parent_suite("Unit Tests")
@allure.tag("CLI")
def test_printable_shows_different_names_differently():
    # All names of up to 6 characters that can be mistaken: of the characters of an escape and the byte itself
    names = [''.join(name) for length in range(7) for name in itertools.product('\\xb5\udcb5', repeat=length)]
    shown = {printable(name) for name in names}
    assert len(shown) == len(names) > 19000
    for text in shown:
        text.encode('utf-8')  # NOTE: any file takes it


@allure.parent_suite("Unit Tests")
@allure.tag("CLI")
def test_is_utf8_finds_every_other_byte():
    # NOTE: those of the first characters of 2, 3 and 4 bytes are UTF-8 too
    for name in ('', 'A', r'B\xb5', 'aµ', '\u0800', '\U00010000'):
        assert is_utf8(name)
    for byte in range(0x80, 0x100):
        assert not is_utf8(bytes([0x41, byte]).decode('utf-8', errors='surrogateescape'))
