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
from __future__ import annotations

import allure

from kpex.rcx25.pex_mode import PEXMode
from tests.common.pdk_test_config import PDKName, PDKTestConfig
from tests.rcx25.rcx25_test_helpers import RCX25Extraction

parent_suite = "kpex/2.5D Extraction Tests [PDK ihp-sg13g2 | mode RC]"
tags = ("PEX", "2.5D")

pex_whiteboxed = RCX25Extraction(pdk=PDKTestConfig(PDKName.IHP_SG13G2), pex_mode=PEXMode.RC, blackbox=False)


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
def test_metal_of_the_substrate_net_keeps_its_capacitances_to_the_substrate():
    # Only the substrate joins A and B, by their p-taps, so their metal is the substrate net A,B.
    # The substrate is ideal, on the node of the net (A,B), apart from the other nodes of its resistor network,
    # which have the capacitances of the metal to the substrate, unlike capacitances within a net.
    # The one of the node A,B itself is on a single node (0.383 fF), and in CC mode, all of them are
    pex_whiteboxed.assert_expected_matches_obtained(
        'test_patterns', 'r_ptap_pair_m1_m2_pins_A_B.gds.gz',
        expected_csv_content="""Device;Net1;Net2;Capacitance [fF];Resistance [Ω]
C1;A;A,B;0.124;
C2;A,B;A,B.$1.Metal1;0.192;
C3;A,B;A,B.$3.Metal1;0.192;
C4;A,B;A,B.$4.Metal2;0.103;
C5;A,B;A,B.$5.Metal2;0.103;
C6;A,B;A,B.$6.Metal2;0.103;
C7;A,B;A,B.$7.Metal2;0.103;
C8;A,B;B;0.124;
R1;A;A,B.$4.Metal2;;0.587
R2;A;A,B.$5.Metal2;;0.587
R3;A,B;A,B.$1.Metal1;;1.467
R4;A,B;A,B.$3.Metal1;;1.467
R5;A,B;A,B.$4.Metal2;;9.0
R6;A,B;A,B.$6.Metal2;;9.0
R7;A,B.$1.Metal1;A,B.$5.Metal2;;9.0
R8;A,B.$3.Metal1;A,B.$7.Metal2;;9.0
R9;A,B.$6.Metal2;B;;0.587
R10;A,B.$7.Metal2;B;;0.587"""
    )
