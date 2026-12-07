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
from collections import Counter

import allure
import pytest

from tests.common.pdk_test_config import PDKName, PDKTestConfig
from tests.rcx25.rcx25_test_helpers import RCX25Extraction
from kpex.rcx25.pex_mode import PEXMode


@allure.parent_suite("KPEX/2.5D IHP Schottky regressions")
@pytest.mark.parametrize('cell_name', ['schottky_nbl1_ring', 'schottky_nbl1_strap'])
def test_enclosing_tap_rings_do_not_short_schottky_terminals(cell_name: str):
    # Three diodes of multiplicity 1, 2 and 4, with a surrounding tap ring.
    # Straps join the rings in the second layout: their extent still must not
    # turn signal contacts into substrate contacts (#716).
    extraction = RCX25Extraction(PDKTestConfig(PDKName.IHP_SG13G2), PEXMode.CC, blackbox=False)
    database = extraction.read_lvsdb('schottky_sealring', f'{cell_name}.gds.gz')
    circuit = database.netlist().top_circuit()
    devices = [d for d in circuit.each_device() if d.device_class().name == 'schottky_nbl1']
    assert len(devices) == 7
    substrate = circuit.net_by_name('sub!')
    assert substrate is not None
    assert {d.net_for_terminal('C').expanded_name() for d in devices} == {substrate.expanded_name()}
    terminals = Counter((d.net_for_terminal('B').expanded_name(), d.net_for_terminal('E').expanded_name())
                        for d in devices)
    assert sorted(terminals.values()) == [1, 2, 4]
    signal_nets = {node for pair in terminals for node in pair}
    assert len(signal_nets) == 6
    assert substrate.expanded_name() not in signal_nets

    # Exercise writing the extracted circuit too: a successful CC run used to
    # silently short the terminals, rather than reporting an extraction failure.
    rows = extraction.written_device_lines('schottky_sealring', f'{cell_name}.gds.gz')
    schottky_rows = [row.split() for row in rows if 'schottky_nbl1' in row]
    assert len(schottky_rows) == 7
    assert len({node for row in schottky_rows for node in row[1:3]}) == 6
    assert {row[3] for row in schottky_rows} == {'sub!'}
