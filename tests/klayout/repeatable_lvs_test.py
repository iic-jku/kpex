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
LVS of the same inputs gives the same LVS database and extracted netlist, whatever the load of the machine (#1040).

KLayout starts Ruby's garbage collector before an operation of the LVS script if 0.5 s have passed since the last time.
A pause in the script stands for the load, so that a test doesn't depend on the timing of the machine it runs on.
"""

from __future__ import annotations

from pathlib import Path
from typing import *

import allure
import klayout.db as kdb
import pytest

from kpex.klayout.lvs_runner import LVSRunner
from tests.common.lvsdb_fixtures import klayout_exe_path

# NOTE: the unused layers are temporary, KLayout reuses their indexes for later layers once they are collected
LVS_SCRIPT = """\
def pause(position)
  sleep(0.6) if position == {pause_position}
end

source($input)
report_lvs($report, true)
target_netlist($target_netlist, write_spice(true, false))
schematic($schematic)
deep

wire1 = input(1, 0)
wire2 = input(2, 0)
wire1.sized(0.01)
wire2.sized(0.01)
bottom = wire1.sized(0.02)
pause(1)
cut = wire1 & wire2
pause(2)
top = wire2.sized(0.02)

connect(bottom, cut)
connect(cut, top)
netlist
compare
"""


def lvs_outputs(pause_position: int, gds_path: Path, output_dir_path: Path) -> Tuple[str, str]:
    """
    :param pause_position: where the script pauses for longer than KLayout's interval between collections, 0 for nowhere
    :return: the LVS database and the extracted netlist
    """
    output_dir_path.mkdir()
    script_path = output_dir_path / 'wires.lvs'
    script_path.write_text(LVS_SCRIPT.format(pause_position=pause_position), encoding='utf-8')
    schematic_path = output_dir_path / 'schematic.spice'
    LVSRunner.write_dummy_schematic(str(schematic_path), 'wires')
    database_path = output_dir_path / 'wires.lvsdb'
    netlist_path = output_dir_path / 'wires.cir'
    LVSRunner.run_klayout_lvs(exe_path=klayout_exe_path(), lvs_script=str(script_path), gds_path=str(gds_path),
                              schematic_path=str(schematic_path), log_path=str(output_dir_path / 'lvs.log'),
                              lvsdb_path=str(database_path), netlist_path=str(netlist_path), verbose=False)
    database = database_path.read_text(encoding='utf-8')
    return database, netlist_path.read_text(encoding='utf-8')


# NOTE: slow, although it takes seconds, as only the job of CI that runs the slow tests has the KLayout executable
@pytest.mark.slow
@allure.parent_suite("Unit Tests")
@allure.tag("LVS", "KLayout")
def test_lvs_database_does_not_depend_on_pauses(tmp_path: Path):
    if klayout_exe_path() is None:
        pytest.skip('needs the KLayout executable (KPEX_KLAYOUT_EXE)')
    layout = kdb.Layout()
    top = layout.create_cell('wires')
    for layer in (1, 2):
        top.shapes(layout.layer(layer, 0)).insert(kdb.Box(0, 0, 1000, 1000))
    gds_path = tmp_path / 'wires.gds'
    layout.write(str(gds_path))

    without_pause, *with_pause = [lvs_outputs(position, gds_path, tmp_path / f"pause_{position}")
                                  for position in range(3)]
    assert without_pause[0].count(' layer(') == 3
    assert with_pause == [without_pause] * 2
