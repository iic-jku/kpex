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
Names that aren't UTF-8 (e.g. of Latin-1) in the inputs of the extractions from an LVS database: those that nets,
devices and ports would have stop the run with an error that names them, the others don't matter (#1144)
"""

from __future__ import annotations

from pathlib import Path
import shutil
import sys
from typing import *
from unittest import mock

import allure
import klayout.db as kdb
import pytest

from kpex.kpex_cli import KpexCLI
from tests.common.cli_runner import run_cli, run_result
from tests.common.lvsdb_fixtures import DESIGNS_DIR, lvsdb_fixture_path
from tests.common.names_not_utf8 import write_gds_with_names, write_lvsdb_with_names

pytestmark = [
    allure.parent_suite("Unit Tests"),
    allure.tag("CLI", "Encoding"),
]

# NOTE: with a label on the drain of a transistor whose cell has none, and one with the labels in the subcell
CELL = 'cut_nfets_wired_in_top'
CELL_WITH_LABELS_IN_SUBCELL = 'nfet_li1_in_subcell'


def pattern_gds_path(cell: str) -> str:
    return f"{DESIGNS_DIR}/sky130A/test_patterns/{cell}.gds.gz"


def pattern_layout(cell: str) -> kdb.Layout:
    layout = kdb.Layout()
    layout.read(pattern_gds_path(cell))
    return layout


def pattern_lvsdb_path(cell: str) -> str:
    return lvsdb_fixture_path('sky130A', pattern_gds_path(cell))


def run_extraction(tmp_path: Path,
                   *options: str,
                   lvsdb_of_lvs: Optional[Path] = None,
                   command: str = 'extract') -> Tuple[int, str]:
    """
    :param lvsdb_of_lvs: what LVS writes, without which it must not run
    :return: the exit code and the output, which has to be UTF-8, as the log files and the result file
    """
    def run_lvs(*, lvsdb_path: str, **_: Any):
        assert lvsdb_of_lvs is not None, 'starts LVS'
        shutil.copyfile(lvsdb_of_lvs, lvsdb_path)

    with mock.patch.dict('os.environ', KPEX_KLAYOUT_EXE=sys.executable), \
            mock.patch('kpex.kpex_cli.check_tool_versions', return_value=True), \
            mock.patch('kpex.kpex_cli.LVSRunner.run_klayout_lvs', side_effect=run_lvs):
        code, output = run_cli(KpexCLI().main, ['kpex', command, '--pdk', 'sky130A', '--cache-lvs', 'n',
                                                '--out-dir', str(tmp_path / 'out'), *options])
    output.encode('utf-8')
    return code, output


def errors(tmp_path: Path) -> List[str]:
    result_path, = (tmp_path / 'out').glob('*/kpex_result.json')
    return run_result(result_path.parent)['errors']


@pytest.mark.parametrize('mode', ['CC', 'R', 'RC'])
@pytest.mark.parametrize('inputs, cell', [('layout', f'cell {CELL}'), ('lvsdb', f'cell {CELL} or one below it'),
                                          ('layout and lvsdb', f'cell {CELL}')])
def test_label_on_a_net_has_to_be_utf8(tmp_path: Path, inputs: str, cell: str, mode: str):
    names = {'D1': b'D\xb5'}
    gds = write_gds_with_names(pattern_layout(CELL), tmp_path / 'chip.gds', names)
    lvsdb = write_lvsdb_with_names(pattern_lvsdb_path(CELL), tmp_path / 'chip.lvsdb.gz', names)
    options = [option for name, path in (('layout', gds), ('lvsdb', lvsdb)) if name in inputs.split()
               for option in (f'--{name}', str(path))]
    code, _ = run_extraction(tmp_path, '--2.5D', '--mode', mode, *options, lvsdb_of_lvs=lvsdb)
    assert code == 1
    assert errors(tmp_path) == ["Labels on nets have to be UTF-8, but these aren't:\n"
                                rf"  - 'D\xb5' on layer 67/5 at 1.215,1 µm in the {cell}"]


def test_all_labels_that_are_not_utf8_are_named_with_their_cells(tmp_path: Path):
    # NOTE: also one that looks like the escape of another
    names = {'D': b'D\xb5', 'S': b'S\xe4\\xb5', 'SUBNFET': b'SUB\xfc'}
    gds = write_gds_with_names(pattern_layout(CELL_WITH_LABELS_IN_SUBCELL), tmp_path / 'chip.gds', names)
    lvsdb = write_lvsdb_with_names(pattern_lvsdb_path(CELL_WITH_LABELS_IN_SUBCELL), tmp_path / 'chip.lvsdb.gz',
                                   {name: names[name] for name in 'DS'})
    code, _ = run_extraction(tmp_path, '--2.5D', '--mode', 'CC', '--layout', str(gds), '--lvsdb', str(lvsdb))
    assert code == 1
    assert errors(tmp_path) == ["Labels on nets have to be UTF-8, but these aren't:\n"
                                "  - 'D\\xb5' on layer 67/5 at 0.8,1.145 µm in the cell SUB\\xfc\n"
                                "  - 'S\\xe4\\\\xb5' on layer 67/5 at 0.38,-0.175 µm in the cell SUB\\xfc"]


def test_label_on_a_net_has_to_be_utf8_for_pex25d(tmp_path: Path):
    lvsdb = write_lvsdb_with_names(pattern_lvsdb_path(CELL), tmp_path / 'chip.lvsdb.gz', {'D1': b'D\xb5'})
    code, output = run_extraction(tmp_path, '--lvsdb', str(lvsdb), '--out-file', str(tmp_path / 'chip.pex25d.pb'),
                                  command='pex25d')
    assert code == 1
    assert r"'D\xb5' on layer 67/5" in output


@pytest.mark.parametrize('cell, layer, x, y', [
    (CELL, (236, 7), 1.215, 1.0),  # on the metal, but on a layer that the LVS script doesn't read
    (CELL, (67, 5), 40.0, 40.0),   # beside the metal
    ('block', (67, 5), 9.0, 9.0),  # so also in the cell that is cut out below
])
@pytest.mark.parametrize('options', [[], ['--cut', 'block', '--out-pex-input', 'inputs.pb']])
def test_label_on_no_net_does_not_matter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                         cell: str, layer: Tuple[int, int], x: float, y: float, options: List[str]):
    monkeypatch.chdir(tmp_path)
    layout = pattern_layout(CELL)
    layout.cell(cell).shapes(layout.layer(*layer)).insert(kdb.DText('LABEL', kdb.DTrans(x, y)))
    # NOTE: nor do the names of the cells below the top cell
    gds = write_gds_with_names(layout, tmp_path / 'chip.gds', {'LABEL': b'\xb5'})
    code, output = run_extraction(tmp_path, '--2.5D', '--mode', 'RC', '--layout', str(gds),
                                  '--lvsdb', pattern_lvsdb_path(CELL), *options)
    assert code == 0, output


@pytest.mark.parametrize('cell_option', [[], ['--cell', CELL]])
@pytest.mark.parametrize('pattern', [None, 'bl*k', 'other'])
def test_names_of_subcells_do_not_have_to_be_utf8(tmp_path: Path, cell_option: List[str], pattern: Optional[str]):
    gds = write_gds_with_names(pattern_layout(CELL), tmp_path / 'chip.gds', {'block': b'bl\xf6k'})
    code, output = run_extraction(tmp_path, '--2.5D', '--mode', 'RC', '--layout', str(gds),
                                  '--lvsdb', pattern_lvsdb_path(CELL), *cell_option,
                                  *(['--cut', pattern] if pattern else []))
    if pattern == 'other':
        assert code == 1 and rf"--cut other: no such cell below {CELL}, which has: bl\xf6k" in output, output
    else:
        assert code == 0, output


@pytest.mark.parametrize('engine', ['--2.5D', '--magic'])
@pytest.mark.parametrize('with_cell_option', [False, True])
def test_name_of_the_top_cell_has_to_be_utf8(tmp_path: Path, engine: str, with_cell_option: bool):
    gds = write_gds_with_names(pattern_layout(CELL), tmp_path / 'chip.gds', {CELL: b'chip\xb5'})
    cell_option = ['--cell', b'chip\xb5'.decode('utf-8', errors='surrogateescape')] if with_cell_option else []
    code, output = run_extraction(tmp_path, engine, '--layout', str(gds), *cell_option)
    assert code == 1
    assert rf"The name of the cell 'chip\xb5' in {gds} has to be UTF-8" in output


def test_name_of_the_top_cell_of_an_lvs_database_has_to_be_utf8(tmp_path: Path):
    lvsdb = write_lvsdb_with_names(pattern_lvsdb_path(CELL), tmp_path / 'chip.lvsdb.gz', {CELL: b'chip\xb5'})
    code, output = run_extraction(tmp_path, '--2.5D', '--lvsdb', str(lvsdb))
    assert code == 1
    assert rf"The name of the cell 'chip\xb5' in {lvsdb} has to be UTF-8" in output


def test_candidates_of_the_top_cell_are_named_that_are_not_utf8(tmp_path: Path):
    layout = pattern_layout(CELL)
    layout.create_cell('OTHER')
    gds = write_gds_with_names(layout, tmp_path / 'chip.gds', {'OTHER': b'\xb5'})
    code, output = run_extraction(tmp_path, '--2.5D', '--layout', str(gds))
    assert code == 1
    assert rf"there are multiple: \xb5, {CELL}. Use --cell" in output


def write_schematic(tmp_path: Path, ports: bytes, elements: bytes, rest: bytes = b'') -> Path:
    path = tmp_path / 'chip.spice'
    path.write_bytes(b'.subckt ' + CELL.encode() + b' ' + ports + b'\n' + elements + b'\n.ends\n' + rest)
    return path


NFETS = (b'XM1 D1 G1 VSS sub sky130_fd_pr__nfet_01v8 L=0.15 W=2\n'
         b'XM2 D2 G2 VSS sub sky130_fd_pr__nfet_01v8 L=0.15 W=2')


@pytest.mark.parametrize('ports, elements, names', [
    (b'D1 G1 D2 \xb5 VSS', NFETS.replace(b'G2', b'\xb5'), [r"port '\xb5'"]),
    (b'D1 G1 D2 G2 VSS', NFETS.replace(b'XM1 D1', b'XM\xb5 n\xb5'), [r"net 'n\xb5'", r"device 'XM\xb5'"]),
    (b'D1 G1 D2 G2 VSS', b'X\xb5 D1 G1 D2 G2 VSS sub\n.ends\n.subckt sub D1 G1 D2 G2 VSS\n' + NFETS,
     [r"net 'X\xb5.sub'", r"device 'X\xb5.XM1'", r"device 'X\xb5.XM2'"]),
])
@pytest.mark.parametrize('lvsdb_option', [True, False], ids=['--lvsdb', '--layout'])
def test_names_of_the_schematic_have_to_be_utf8(tmp_path: Path, ports: bytes, elements: bytes, names: List[str],
                                                lvsdb_option: bool):
    # NOTE: before LVS, which can take long
    code, _ = run_extraction(tmp_path, '--2.5D', '--mode', 'RC', '--schematic',
                             str(write_schematic(tmp_path, ports, elements)),
                             *(['--lvsdb', pattern_lvsdb_path(CELL)] if lvsdb_option else
                               ['--layout', pattern_gds_path(CELL)]))
    assert code == 1
    assert errors(tmp_path) == [f"Names in the schematic have to be UTF-8, but these of the subcircuit {CELL} aren't:\n"
                                + '\n'.join(f"  - {name}" for name in names)]


@pytest.mark.parametrize('ports, elements, rest', [
    (b'D1 G1 D2 G2 VSS', b'* 1 \xb5m\n' + NFETS, b''),
    (b'D1 G1 D2 G2 VSS', NFETS, b'.subckt other\xb5 \xb5\nR\xb5 \xb5 0 1\n.ends\n'),
])
def test_other_text_of_the_schematic_does_not_matter(tmp_path: Path, ports: bytes, elements: bytes, rest: bytes):
    schematic = write_schematic(tmp_path, ports, elements, rest)
    code, output = run_extraction(tmp_path, '--2.5D', '--mode', 'RC', '--check', 'y',
                                  '--lvsdb', pattern_lvsdb_path(CELL), '--schematic', str(schematic))
    assert code == 0, output
    assert 'retained from layout' not in output


def test_problems_with_the_schematic_name_what_is_not_utf8(tmp_path: Path):
    # NOTE: a model names no net or device, but the messages of the comparisons have it
    schematic = write_schematic(tmp_path, b'D1 G1 D2 G2 VSS', NFETS + b'\nXM3 D1 G1 VSS sub model\xb5 L=0.15 W=2')
    _, output = run_extraction(tmp_path, '--2.5D', '--mode', 'RC', '--check', 'y', '--lvsdb', pattern_lvsdb_path(CELL),
                               '--schematic', str(schematic))
    assert r'models without a device mapping: model\xb5' in output
    assert r'  - model\xb5: XM3' in output
