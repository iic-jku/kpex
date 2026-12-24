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
kpex extract --magic hands over the netlist that MAGIC has written, whatever becomes of the report of --magic-analyze
"""

from pathlib import Path
import shutil
from typing import *
from unittest import mock

import allure
import klayout.db as kdb
import klayout.rdb as rdb
import pytest

from kpex.kpex_cli import KpexCLI
from kpex.pdk_config import PDK
from tests.common.cli_runner import run_cli, run_result
from tests.common.magic import replaced_magic, skip_without_magic
from tests.common.pdk_test_config import PDKName, PDKTestConfig

pytestmark = [allure.parent_suite("Unit Tests"), allure.tag("CLI", "MAGIC", "Netlist")]

# Cut down from testdata/designs/ihp-sg13g2/test_patterns/cap_svaricap_nwell_guard_ring.gds.gz with MAGIC 8.3.715
EXTRACTION = '''port "G1" 1 436 48 437 49 m1
node "G1" 5 595.85 436 48 m1 0 0
device {device_type} sg13_hv_svaricap 436 48 437 49 w=783 l=60 "None" "G1" 1542 0 "well" 1726 93306,2748
'''
NETLIST = '.subckt chip G1\nN0 G1 well sg13_hv_svaricap w=3.915u l=0.3u\n.ends\n'


def extract(layout: Path, cell: str, *options: str) -> Tuple[int, str, Path]:
    """
    :return: the exit code, the output and the run directory. --out-netlist is copy.spice beside the layout
    """
    out = layout.parent / 'out'
    code, output = run_cli(KpexCLI().main, ['kpex', 'extract', '--pdk', 'ihp-sg13g2', '--magic', '--magic-mode', 'CC',
                                            '--layout', str(layout), '--cell', cell, '--out-dir', str(out),
                                            '--out-netlist', str(layout.parent / 'copy.spice'), *options])
    return code, output, out / f'{layout.stem}__{cell}'


@pytest.fixture
def layout(tmp_path: Path) -> Path:
    """A layout for a replaced MAGIC"""
    content = kdb.Layout()
    content.create_cell('chip').shapes(content.layer(8, 0)).insert(kdb.DBox(0, 0, 1, 1))
    path = tmp_path / 'chip.gds'
    content.write(str(path))
    return path


def netlists(run_dir: Path) -> List[str]:
    """
    :return: the kinds of the netlists in the result file
    """
    return [file['kind'] for file in run_result(run_dir)['files'] if 'netlist' in file['kind']]


@pytest.mark.parametrize('device_type', ['veriloga', 'memristor'])  # NOTE: the second one is none of MAGIC 8.3.715
def test_any_device_type_reaches_netlist_and_report(tmp_path: Path, layout: Path, device_type: str):
    ext = EXTRACTION.format(device_type=device_type)
    with replaced_magic(PDK.IHP_SG13G2, 'chip', ext, NETLIST, tmp_path / 'pdks'):
        code, output, run_dir = extract(layout, 'chip', '--magic-analyze', 'y')
    assert code == 0, output
    assert (tmp_path / 'copy.spice').read_text(encoding='utf-8') == NETLIST
    assert netlists(run_dir) == ['netlist', 'out_netlist']
    report = rdb.ReportDatabase('')
    report.load(str(next(run_dir.rglob('*_MAGIC_report.rdb.gz'))))
    categories = [c.name() for top in report.each_category() for sub in top.each_sub_category()
                  for c in sub.each_sub_category()]
    assert f'Type={device_type} Model=sg13_hv_svaricap' in categories


def test_netlist_arrives_without_the_report(tmp_path: Path, layout: Path):
    ext = EXTRACTION.format(device_type='bjt')
    with replaced_magic(PDK.IHP_SG13G2, 'chip', ext, NETLIST, tmp_path / 'pdks'), \
            mock.patch('kpex.kpex_cli.MagicLogAnalyzer.analyze', side_effect=RuntimeError('no report')), \
            pytest.raises(RuntimeError, match='no report'):  # NOTE: the run still fails, as the report was asked for
        extract(layout, 'chip', '--magic-analyze', 'y')
    assert (tmp_path / 'copy.spice').read_text(encoding='utf-8') == NETLIST
    result = run_result(tmp_path / 'out' / 'chip__chip')
    assert netlists(tmp_path / 'out' / 'chip__chip') == ['netlist', 'out_netlist']
    assert result['exit_code'] not in (0, None)


def test_joined_ports_leave_the_report_but_no_netlist(tmp_path: Path, layout: Path):
    joined = '''port "BL" 4 1100 0 1800 200 m1
port "VSS" 3 -600 0 100 200 m1
node "BL" 5 595.85 800 0 m1 0 0
equiv "BL" "conn_0.bl"
substrate "VSS" 5 0 -600 0 m1 0 0
equiv "VSS" "conn_0.bl"
'''
    with replaced_magic(PDK.IHP_SG13G2, 'chip', joined, '.subckt chip BL\n.ends\n', tmp_path / 'pdks'):
        code, output, run_dir = extract(layout, 'chip', '--magic-analyze', 'y')
    assert code == 1 and "ports 'BL', 'VSS'" in ' '.join(run_result(run_dir)['errors']), output
    assert not (tmp_path / 'copy.spice').exists() and netlists(run_dir) == []
    assert len(list(run_dir.rglob('*_MAGIC_report.rdb.gz'))) == 1  # NOTE: it shows where the ports are


def test_magic_extracts_varactors(tmp_path: Path):
    skip_without_magic(PDK.IHP_SG13G2)
    cell = 'cap_svaricap_nwell_guard_ring'
    layout = tmp_path / f'{cell}.gds.gz'
    shutil.copyfile(PDKTestConfig(PDKName.IHP_SG13G2).gds_path('test_patterns', layout.name), layout)
    code, output, run_dir = extract(layout, cell, '--magic-analyze', 'y')
    assert code == 0, output
    assert 'sg13_hv_svaricap' in (tmp_path / 'copy.spice').read_text(encoding='utf-8')
