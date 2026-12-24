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
kpex extract --magic with ports of separate nets that MAGIC joins, as a label of a subcell is on both nets
"""

from pathlib import Path
import shutil
from typing import *
from unittest import mock

import allure
import klayout.db as kdb
import pytest

from kpex.kpex_cli import KpexCLI
from kpex.netlist.spice_syntax import read_subcircuit_ports
from kpex.pdk_config import PDK
from tests.common.cli_runner import run_cli, run_result
from tests.common.magic import replaced_magic, skip_without_magic
from tests.common.pdk_test_config import PDKName, PDKTestConfig

pytestmark = [allure.parent_suite("Unit Tests"), allure.tag("CLI", "MAGIC", "Ports")]

MET1, MET1_PIN, MET1_LABEL = (68, 20), (68, 16), (68, 5)
# The layers from met1 down to a tap of the substrate, with half the size of their box (µm)
SUBSTRATE_TAP = {(67, 44): 0.085, (67, 20): 0.2, (66, 44): 0.085, (65, 44): 0.25, (94, 20): 0.4}


def write_layout(path: Path, subcell_labels: Tuple[Optional[str], Optional[str]], left_ports: Sequence[str]) -> Path:
    """
    Two separate met1 wires for sky130A, each of the cell chip and its subcell conn: the left one is tied to the
    substrate, the right one has port BL.

    :param subcell_labels: the label in the subcell of the left and of the right wire
    :param left_ports: the ports of the left wire
    """
    layout = kdb.Layout()
    layout.dbu = 0.005
    chip, conn = layout.create_cell('chip'), layout.create_cell('conn')
    chip.insert(kdb.DCellInstArray(conn, kdb.DTrans()))
    met1, pin, label = (layout.layer(*layer) for layer in (MET1, MET1_PIN, MET1_LABEL))
    for x, text in zip((0, 4), subcell_labels):
        conn.shapes(met1).insert(kdb.DBox(x, 0, x + 2, 1))
        if text is not None:
            conn.shapes(label).insert(kdb.DText(text, kdb.DTrans(x + 1, 0.2)))
    for x, ports in ((-3, left_ports), (5.5, ['BL'])):
        chip.shapes(met1).insert(kdb.DBox(x, 0, x + 3.5, 1))
        for i, port in enumerate(ports):
            chip.shapes(pin).insert(kdb.DBox(x + 0.1 + i, 0.1, x + 0.3 + i, 0.3))
            chip.shapes(label).insert(kdb.DText(port, kdb.DTrans(x + 0.2 + i, 0.2)))
    for layer, half in SUBSTRATE_TAP.items():
        chip.shapes(layout.layer(*layer)).insert(kdb.DBox(-1 - half, 0.5 - half, -1 + half, 0.5 + half))
    layout.write(str(path))
    return path


def extract(layout: Path, mode: str, *options: str, pdk: PDK = PDK.SKY130A,
            cell: str = 'chip') -> Tuple[int, str, Path]:
    """
    :return: the exit code, the output and the run directory
    """
    out = layout.parent / 'out'
    code, output = run_cli(KpexCLI().main, ['kpex', 'extract', '--pdk', str(pdk), '--magic', '--magic-mode', mode,
                                            '--layout', str(layout), '--cell', cell, '--out-dir', str(out),
                                            '--out-netlist', str(layout.parent / 'copy.spice'), *options])
    return code, output, out / f'{layout.stem}__{cell}'


def extract_with(ext: str, netlist: str, tmp_path: Path, *options: str) -> Tuple[int, str, Path]:
    """
    Runs the extraction with a replaced MAGIC, which writes the given files
    """
    layout = write_layout(tmp_path / 'chip.gds', ('bl', 'bl'), ['VSS'])
    with replaced_magic(PDK.SKY130A, 'chip', ext, netlist, pdk_root=tmp_path / 'pdks'):
        return extract(layout, 'RC', *options)


def test_joined_ports_fail_without_a_netlist(tmp_path: Path):
    code, output, run_dir = extract_with(
        'port "BL" 4 1100 0 1800 200 m1\nport "VSS" 3 -600 0 100 200 m1\n'
        'node "BL" 5 595.85 800 0 m1 0 0\nequiv "BL" "conn_0.bl"\n'
        'substrate "VSS" 5 0 -600 0 m1 0 0\nequiv "VSS" "conn_0.bl"\n',
        '.subckt chip BL\n.ends\n', tmp_path)
    assert code == 1, output
    assert "'BL', 'VSS'" in output and "label 'bl' of cell instance 'conn_0'" in output, output
    assert not (tmp_path / 'copy.spice').exists()
    assert list(run_dir.rglob('*.pex.spice')) == []
    assert [f['kind'] for f in run_result(run_dir)['files'] if 'netlist' in f['kind']] == []


# MAGIC 8.3.715 writes the bytes of the layout to the netlist and the extraction file, here Latin-1.
# NOTE: as bytes, since the Allure report of the CI has the parameters and can't write surrogates
@pytest.mark.parametrize('left_label,right_label,shorted_by', [
    pytest.param(b'a\xb5b', b'a\xb5b', r"label 'a\xb5b' of cell instance 'conn_0'", id='same byte'),
    pytest.param(b'a\xb5b', b'a\xb0b', None, id='other byte'),
    pytest.param(b'a\xb5b', br'a\xb5b', None, id='characters of the escape'),
])
def test_only_equal_labels_that_are_not_utf_8_join_ports(tmp_path: Path, left_label: bytes, right_label: bytes,
                                                         shorted_by: Optional[str]):
    left, right = (label.decode('utf-8', errors='surrogateescape') for label in (left_label, right_label))
    code, output, run_dir = extract_with(
        'port "B\udcb5" 4 1100 0 1800 200 m1\nport "VSS" 3 -600 0 100 200 m1\n'
        f'node "B\udcb5" 5 595.85 800 0 m1 0 0\nequiv "B\udcb5" "conn_0.{right}"\n'
        f'substrate "VSS" 5 0 -600 0 m1 0 0\nequiv "VSS" "conn_0.{left}"\n',
        '.subckt chip VSS B\udcb5\n.ends\n', tmp_path, '--magic-analyze', 'y')
    result = run_result(run_dir)
    if shorted_by is None:
        assert code == 0 and result['warnings'] == [], output
        assert (tmp_path / 'copy.spice').read_bytes() == b'.subckt chip VSS B\xb5\n.ends\n'
        assert [f['ports'] for f in result['files'] if 'netlist' in f['kind']] == [['VSS', r'B\xb5']] * 2
    else:
        assert code == 1 and not (tmp_path / 'copy.spice').exists(), output
        assert any(r"ports 'B\xb5', 'VSS', by " + shorted_by in e for e in result['errors']), output


@pytest.mark.parametrize('shorted', [False, True])
def test_ports_that_look_alike_are_told_apart(tmp_path: Path, shorted: bool):
    # The left one has the characters of the escape by which the byte B5 of the right one is shown
    left, right = r'B\xb5', 'B\udcb5'
    code, output, run_dir = extract_with(
        f'port "{right}" 4 1100 0 1800 200 m1\nport "{left}" 3 -600 0 100 200 m1\n'
        f'node "{right}" 5 595.85 800 0 m1 0 0\nequiv "{right}" "conn_0.bl"\n'
        f'substrate "{left}" 5 0 -600 0 m1 0 0\n' + (f'equiv "{left}" "conn_0.bl"\n' if shorted else ''),
        f'.subckt chip {left} {right}\n.ends\n', tmp_path)
    result = run_result(run_dir)
    if shorted:
        assert code == 1 and any(r"ports 'B\\xb5', 'B\xb5', by label 'bl'" in e for e in result['errors']), output
    else:
        assert code == 0 and result['warnings'] == [], output
        assert [f['ports'] for f in result['files'] if 'netlist' in f['kind']] == [[r'B\\xb5', r'B\xb5']] * 2


def test_joined_ports_are_reported_also_if_the_report_fails(tmp_path: Path):
    with mock.patch('kpex.kpex_cli.MagicLogAnalyzer.analyze', side_effect=RuntimeError('report fault')):
        code, output, run_dir = extract_with(
            'port "BL" 4 1100 0 1800 200 m1\nport "VSS" 3 -600 0 100 200 m1\n'
            'node "BL" 5 595.85 800 0 m1 0 0\nequiv "BL" "conn_0.bl"\n'
            'substrate "VSS" 5 0 -600 0 m1 0 0\nequiv "VSS" "conn_0.bl"\n',
            '.subckt chip BL\n.ends\n', tmp_path, '--magic-analyze', 'y')
    assert code == 1 and not (tmp_path / 'copy.spice').exists(), output
    errors = run_result(run_dir)['errors']
    assert len(errors) == 2 and 'report fault' in errors[0] and "ports 'BL', 'VSS'" in errors[1], output


def test_ports_of_one_net_are_only_warned_about(tmp_path: Path):
    code, output, run_dir = extract_with(
        'port "BL" 6 1100 0 1800 200 m1\nport "VNB" 5 -600 0 100 200 m1\nport "VSS" 4 -600 0 100 200 m1\n'
        'node "BL" 5 595.85 800 0 m1 0 0\n'
        'substrate "VNB" 5 0 -600 0 m1 0 0\nequiv "VNB" "VSS"\nequiv "VNB" "conn_0.bl"\n',
        '.subckt chip VSS BL\n.ends\n', tmp_path)
    assert code == 0, output
    assert (tmp_path / 'copy.spice').is_file()
    warnings = [w for w in run_result(run_dir)['warnings'] if 'VNB' in w]
    assert len(warnings) == 1 and "'VSS'" in warnings[0], output


@pytest.mark.parametrize('subcell_labels,left_ports,mode,ports,left_out', [
    # The modes with resistances don't rename labels of the net that is tied to the substrate (MAGIC 8.3.715)
    pytest.param(('bl', 'bl'), ['VSS'], 'RC', None, None, id='label on both nets, RC'),
    pytest.param(('bl', 'bl'), ['VSS'], 'R', None, None, id='label on both nets, R'),
    pytest.param(('bl', 'bl'), ['VSS'], 'CC', {'VSS', 'BL'}, None, id='label on both nets, CC'),
    pytest.param((None, 'bl'), ['VSS'], 'RC', {'VSS', 'BL'}, None, id='label on the right net only'),
    # The label has the name of the other port
    pytest.param(('BL', 'BL'), ['VSS'], 'RC', None, None, id='label like a port on both nets, RC'),
    pytest.param(('BL', 'BL'), ['VSS'], 'CC', {'VSS', 'BL'}, None, id='label like a port on both nets, CC'),
    pytest.param(('BL', None), ['VSS'], 'RC', {'VSS', 'BL'}, None, id='label like a port on the wrong net only'),
    # The other way round: the port has the name that the label gets by flattening
    pytest.param(('bl', 'bl'), ['conn_0.bl'], 'RC', None, None, id='port like a flattened label on both nets'),
    pytest.param((None, 'bl'), ['conn_0.bl'], 'RC', None, None, id='port like a flattened label on the other net'),
    pytest.param((None, 'bl'), ['conn_0.bl'], 'CC', {'BL', 'conn_0.bl'}, None, id='port like a flattened label, CC'),
    # In the top cell, it is a port of both nets: only the warning tells that something is wrong
    pytest.param((None, None), ['VSS', 'BL'], 'RC', {'BL'}, 'VSS', id='port of the other net in the top cell'),
    pytest.param((None, 'bl'), ['VSS', 'VNB'], 'RC', {'VSS', 'BL'}, 'VNB', id='two ports on one net'),
])
def test_magic_joins_nets_by_label(tmp_path: Path, subcell_labels: Tuple[Optional[str], Optional[str]],
                                   left_ports: Sequence[str], mode: str, ports: Optional[Set[str]],
                                   left_out: Optional[str]):
    """
    :param ports: the ports of the netlist, None if the extraction must fail
    :param left_out: the port that the netlist lacks, with a warning
    """
    skip_without_magic(PDK.SKY130A)
    code, output, run_dir = extract(write_layout(tmp_path / 'chip.gds', subcell_labels, left_ports), mode)
    netlist = tmp_path / 'copy.spice'
    if ports is None:
        assert code == 1, output
        joined = ', '.join(f"'{port}'" for port in ['BL', *left_ports])
        assert any(f"ports {joined}, by label" in e for e in run_result(run_dir)['errors']), output
        assert not netlist.exists()
    else:
        assert code == 0, output
        assert set(read_subcircuit_ports(str(netlist), 'chip')) == ports
        warnings = [w for w in run_result(run_dir)['warnings'] if 'leaves out port' in w]
        assert [f"'{left_out}'" in w for w in warnings] == ([] if left_out is None else [True]), output


@pytest.mark.parametrize('right_label,joined', [(b'a\xb5b', True), (br'a\xb5b', False)])
def test_magic_keeps_the_bytes_of_labels(tmp_path: Path, right_label: bytes, joined: bool):
    skip_without_magic(PDK.SKY130A)
    layout = write_layout(tmp_path / 'chip.gds', ('firstZ', 'second'), ['VSS'])
    content = layout.read_bytes()
    for placeholder, label in ((b'firstZ', b'a\xb5b'), (b'second', right_label)):
        assert content.count(placeholder) == 1
        content = content.replace(placeholder, label.ljust(6, b'\0'))  # NOTE: the records keep their length
    layout.write_bytes(content)
    code, output, _ = extract(layout, 'RC')
    assert code == (1 if joined else 0), output
    assert (tmp_path / 'copy.spice').exists() == (not joined)


@pytest.mark.parametrize('mode', ['RC', 'CC'])
def test_magic_shorts_no_ports_of_sram_array_unnoticed(tmp_path: Path, mode: str):
    # NOTE: the layout of #1115, whose netlist lacked bl[0] to bl[15]. The cell that ties the bulk to vss has
    #       the label bl also on vss. There are 32 of it, five levels below the array
    skip_without_magic(PDK.IHP_SG13G2)
    cell = 'SP6TArray_4X16BC_conn'
    design = Path(PDKTestConfig(PDKName.IHP_SG13G2).gds_path('sp6t_array_4x16'))
    schematic = design / f'{cell}.spi'
    code, _, run_dir = extract(Path(shutil.copy(design / f'{cell}.oas', tmp_path)), mode,
                               '--schematic', str(schematic), pdk=PDK.IHP_SG13G2, cell=cell)
    netlist = tmp_path / 'copy.spice'
    netlist_ports = read_subcircuit_ports(str(netlist), cell) if netlist.exists() else None
    ports = read_subcircuit_ports(str(schematic), cell)
    errors = run_result(run_dir)['errors']  # NOTE: the output has all of MAGIC's, which is too long for a message
    assert len(ports) == 38
    if mode == 'CC':
        assert code == 0 and netlist_ports is not None, errors
        assert sorted(netlist_ports) == sorted(ports)
    else:
        shorted = ', '.join(f"'{port}'" for port in sorted(p for p in ports if p.startswith('bl[') or p == 'vss'))
        assert not netlist.exists(), netlist_ports
        assert list(run_dir.rglob('*.pex.spice')) == []
        assert code == 1 and len(errors) == 1, errors
        assert f"ports {shorted}, by label 'bl' of cell instance" in errors[0], errors
