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

"""``netlist annotate``: argument validation, exit codes, files written"""

from __future__ import annotations

from pathlib import Path
from typing import *

import allure
import pytest

from kpex.netlist.netlist_cli import NetlistCLI
from kpex.pex25d.diagnostics import ExitCode
from tests.common.cli_runner import assert_netlist_cli_loads_neither_klayout_nor_protobuf, run_cli
from tests.common.dspf import STACK_DSPF, STACK_SCHEMATIC

parent_suite = "Unit Tests"
tags = ("Netlist", "DSPF", "Back-Annotation", "CLI")


def run(*arguments: str) -> Tuple[int, str]:
    """The exit code and the output of netlist annotate (see run_cli)"""
    return run_cli(NetlistCLI().main, ['netlist', 'annotate', *arguments])


def write_inputs(tmp_path: Path, schematic: str = STACK_SCHEMATIC, dspf: str = STACK_DSPF) -> Tuple[Path, Path]:
    schematic_path = tmp_path / 'tb.spice'
    schematic_path.write_text(schematic, encoding='utf-8')
    dspf_path = tmp_path / 'stack.dspf'
    dspf_path.write_text(dspf, encoding='utf-8')
    return schematic_path, dspf_path


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
def test_writes_next_to_the_schematic_by_default(tmp_path: Path):
    # NOTE: the bytes of the schematic that are no UTF-8 stay as they are (e.g. of Latin-1)
    schematic_path, dspf_path = write_inputs(tmp_path)
    schematic_path.write_bytes(b'* caf\xe9\n' + schematic_path.read_bytes())
    code, output = run(str(schematic_path), '--dspf', str(dspf_path))
    assert code == ExitCode.OK, output
    annotated = (tmp_path / 'tb_annotated.spice').read_bytes()
    assert annotated.startswith(b'* caf\xe9\n')
    assert b'* Parasitics of stack.dspf (netlist annotate)\n' in annotated
    assert 'stack: 5 nets, 2 instances, 8 resistors, 2 capacitors' in output


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
@pytest.mark.parametrize('case', ['missing schematic', 'missing DSPF', 'output is the schematic',
                                  'output is the DSPF', 'no --dspf'])
def test_invalid_arguments_are_usage_errors(case: str, tmp_path: Path):
    schematic_path, dspf_path = write_inputs(tmp_path)
    arguments = {
        'missing schematic': [str(tmp_path / 'missing.spice'), '--dspf', str(dspf_path)],
        'missing DSPF': [str(schematic_path), '--dspf', str(tmp_path / 'missing.dspf')],
        'output is the schematic': [str(schematic_path), '--dspf', str(dspf_path), '-o', str(schematic_path)],
        'output is the DSPF': [str(schematic_path), '--dspf', str(dspf_path), '--out-netlist', str(dspf_path)],
        'no --dspf': [str(schematic_path)],
    }[case]
    code, output = run(*arguments)
    assert code == ExitCode.USAGE, output
    assert sorted(p.name for p in tmp_path.iterdir()) == ['stack.dspf', 'tb.spice']
    assert schematic_path.read_text(encoding='utf-8') == STACK_SCHEMATIC


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
@pytest.mark.parametrize('schematic, dspf, message', [
    (STACK_SCHEMATIC, STACK_DSPF.replace('R1 A N1:G 10', 'R1 A N1:G ten'),
     "Can't read the DSPF netlist"),
    ('* title\n+ X\n' + STACK_SCHEMATIC, STACK_DSPF,  # NOTE: the first line is the title of a deck with .end
     "Can't read the schematic"),
    (STACK_SCHEMATIC.replace('XN2 mid', 'XN3 mid'), STACK_DSPF,
     "instances the subcircuit stack has no element of: XN2"),
], ids=['DSPF netlist', 'schematic', 'mismatch'])
def test_unreadable_or_mismatching_netlists_are_errors(schematic: str, dspf: str, message: str, tmp_path: Path):
    schematic_path, dspf_path = write_inputs(tmp_path, schematic, dspf)
    code, output = run(str(schematic_path), '--dspf', str(dspf_path))
    assert code == ExitCode.DIAGNOSTIC_ERRORS, output
    assert message in output
    assert not (tmp_path / 'tb_annotated.spice').exists()


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
def test_loads_neither_klayout_nor_protobuf(tmp_path: Path):
    schematic_path, dspf_path = write_inputs(tmp_path)
    assert_netlist_cli_loads_neither_klayout_nor_protobuf(['netlist', 'annotate', str(schematic_path),
                                                           '--dspf', str(dspf_path)])
    assert_netlist_cli_loads_neither_klayout_nor_protobuf(['netlist', 'help', 'annotate'])
