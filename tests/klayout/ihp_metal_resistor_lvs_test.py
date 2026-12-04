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

"""The metal resistors (lvsres) in the LVS database of ihp-sg13g2 (#691)."""

from __future__ import annotations

from typing import *

import allure
import klayout.db as kdb
import pytest

from tests.common.lvsdb_fixtures import lvsdb_fixture_path
from tests.common.pdk_test_config import PDKName, PDKTestConfig


@allure.parent_suite("Unit Tests")
@allure.tag("LVS", "IHP")
@pytest.mark.parametrize('cell_name, resistors', [
    # NOTE: one on each metal, the one on Metal5 outside of the markers of MIM, RF MIM and MOM caps (metal5_n_cap)
    pytest.param('res_lvsres_metal1_to_topmetal2',
                 [('res_metal1', 'M1'), ('res_metal2', 'M2'), ('res_metal3', 'M3'), ('res_metal4', 'M4'),
                  ('res_metal5', 'M5'), ('res_topmetal1', 'TM1'), ('res_topmetal2', 'TM2')],
                 id='metal1_to_topmetal2'),
    # NOTE: on Metal5 under a MIM (metal5_cap), in an RF MIM area under its MIM (metal5_rfcap) and beside it
    #       (metal5_rfcap_feed). None within a MOM marker (metal5_mom), where the deck extracts a MOM cap
    #       of the two pins under it
    pytest.param('res_lvsres_metal5_x3_mim_rfcmim',
                 [('res_metal5', 'FEED'), ('res_metal5', 'MIM'), ('res_metal5', 'RFCAP')],
                 id='metal5_mim_rfcmim'),
])
def test_metal_resistors_keep_their_terminals_apart(cell_name: str, resistors: List[Tuple[str, str]]):
    # The layers that split Metal5 at the markers of the caps for PEX kept the body of a metal resistor
    # (res_metal5), and joined both of its terminals into one net (#691). Each Metal5 resistor of the patterns
    # lies in another of these layers, so each one of them must leave the body out
    pdk = PDKTestConfig(PDKName.IHP_SG13G2)
    gds_path = pdk.gds_path('test_patterns', f"{cell_name}.gds.gz")
    database = kdb.LayoutVsSchematic()
    database.read(lvsdb_fixture_path(pdk.name, gds_path))
    terminal_nets = sorted(
        (device.device_class().name,
         sorted(device.net_for_terminal(terminal.id()).expanded_name()
                for terminal in device.device_class().terminal_definitions()))
        for device in database.netlist().top_circuit().each_device())
    assert terminal_nets == sorted((class_name, [f"{label}_A", f"{label}_B"]) for class_name, label in resistors)
