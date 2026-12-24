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

from typing import *

import allure
import pytest

from kpex.rcx25.pex_mode import PEXMode
from tests.common.pdk_test_config import PDKName, PDKTestConfig
from tests.rcx25.rcx25_test_helpers import RCX25Extraction

parent_suite = "kpex/2.5D Extraction Tests [PDK gf180mcuD | mode CC]"
tags = ("PEX", "2.5D")

# Expectations use the pinned nominal OpenPDKs tables in the generator (#523).
# Overlap follows the area coefficient. Fringe uses its directional coefficient
# and the overlap-dependent spreading. Sidewall uses the full pair fit (#390)
# with the updated offset. Geometry and resistance values are unchanged.


pex_whiteboxed = RCX25Extraction(pdk=PDKTestConfig(PDKName.GF180MCUD), pex_mode=PEXMode.CC, blackbox=False)
pex_blackboxed = RCX25Extraction(pdk=PDKTestConfig(PDKName.GF180MCUD), pex_mode=PEXMode.CC, blackbox=True)


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
def test_mim_cap__whiteboxed():
    # The device model cap_mim_2f0_m4m5_noshield gives c_cox 1.99 fF/µm² * A + c_capsw 0.2383 fF/µm * P:
    #   5 µm x 5 µm:   49.75 fF + 4.77 fF  = 54.52 fF  (TOP1 - BOT1)
    #   20 µm x 10 µm: 398.0 fF + 14.30 fF = 412.30 fF (TOP2 - BOT2)
    pex_whiteboxed.assert_expected_matches_obtained(
        'test_patterns', 'cap_mim_m4m5.gds.gz',
        expected_csv_content="""Device;Net1;Net2;Capacitance [fF];Resistance [Ω]
C1;BOT1;BOT2;0.264;
C2;BOT1;SUB;0.845;
C3;BOT1;TOP1;54.685;
C4;BOT1;TOP2;0.034;
C5;BOT2;SUB;3.501;
C6;BOT2;TOP1;0.024;
C7;BOT2;TOP2;412.805;
C8;SUB;TOP1;0.455;
C9;SUB;TOP2;1.625;
C10;TOP1;TOP2;0.304;"""
    )


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
def test_mim_cap__blackboxed():
    # The black-box extraction keeps the plates of the MIM caps, FuseTop and the Metal4 under it (LVS layer metal4_cap),
    # as conductors, and leaves the capacitance between them to the device model: the overlap and the fringe
    # from the edge of FuseTop. So the other capacitances are the white-box ones, and between the plates,
    # the fringe between Metal5 and the Metal4 around the bottom plates is left.
    pex_blackboxed.assert_expected_matches_obtained(
        'test_patterns', 'cap_mim_m4m5.gds.gz',
        expected_csv_content="""Device;Net1;Net2;Capacitance [fF];Resistance [Ω]
C1;BOT1;BOT2;0.264;
C2;BOT1;SUB;0.845;
C3;BOT1;TOP1;0.296;
C4;BOT1;TOP2;0.034;
C5;BOT2;SUB;3.501;
C6;BOT2;TOP1;0.024;
C7;BOT2;TOP2;0.888;
C8;SUB;TOP1;0.455;
C9;SUB;TOP2;1.625;
C10;TOP1;TOP2;0.304;"""
    )


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
def test_well_diodes__blackboxed():
    # The well diodes of the PDK's KLayout pcells (2 µm x 4 µm, 3.3V), their models are diode_pw2dw, diode_dw2ps
    assert pex_blackboxed.written_device_lines('test_patterns', 'diode_pw2dw_dw2ps_03v3_w2_l4.gds.gz') == [
        'D$1 PW2DW_P PW2DW_N diode_pw2dw area=8e-12 pj=1.2e-05',
        'D$2 SUB DW2PS_N diode_dw2ps area=8e-12 pj=1.2e-05',
    ]


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
def test_plates_over_isolated_pwell_and_dnwell():
    # The isolated p-well (LVPWELL within DNWELL) is a net of its own, W by its p-tap, and so is the DNWELL
    # around it, D by its n-tap: the plates couple to the wells below them, their fringes to the other well
    # and, beyond the DNWELL, to the substrate (SUB). It was the substrate: A had 2.402 fF to it, B 2.172 fF (#337)
    # The taps of the wells are diffusion of the stack, which couples a bit more: `A`–`W` 2.125 fF, `D`–`W` 0.016 fF (#475)
    pex_whiteboxed.assert_expected_matches_obtained(
        'test_patterns', 'plates_m1_over_isolated_pwell_and_dnwell.gds.gz',
        expected_csv_content="""Device;Net1;Net2;Capacitance [fF];Resistance [Ω]
C1;A;B;0.089;
C2;A;D;0.207;
C3;A;SUB;0.087;
C4;A;W;2.125;
C5;B;D;1.715;
C6;B;SUB;0.317;
C7;B;W;0.155;
C8;D;SUB;0.013;
C9;D;W;0.016;
C10;SUB;W;0.004;"""
    )


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
def test_plates_over_isosub():
    # The isolated substrate (isosub) is the net ISO of its p-tap, also below the LVPWELL within it: the plate A over
    # it and B across its edge couple to it, and to the global substrate (VSS) beyond it, C and D to the wells within
    # it, the nwell (NW) and the DNWELL (DNW), with the same totals.
    # It was the global substrate: A had 2.459 fF to VSS, B 2.421 fF (#1143)
    pex_whiteboxed.assert_expected_matches_obtained(
        'test_patterns', 'plates_m1_over_isosub.gds.gz',
        expected_csv_content="""Device;Net1;Net2;Capacitance [fF];Resistance [Ω]
C1;A;C;0.039;
C2;A;ISO;2.309;
C3;A;NW;0.018;
C4;A;VSS;0.149;
C5;B;D;0.054;
C6;B;DNW;0.038;
C7;B;ISO;1.124;
C8;B;VSS;1.297;
C9;C;D;0.039;
C10;C;DNW;0.018;
C11;C;ISO;0.197;
C12;C;NW;2.147;
C13;C;VSS;0.066;
C14;D;DNW;2.147;
C15;D;ISO;0.179;
C16;D;NW;0.018;
C17;D;VSS;0.066;
C18;DNW;ISO;0.008;
C19;DNW;NW;0.004;
C20;DNW;VSS;0.008;
C21;ISO;NW;0.02;
C22;ISO;VSS;0.01;
C23;NW;VSS;0.005;"""
    )


def ldmos_pair_capacitances(device: str) -> Dict[Tuple[str, str], float]:
    rows = pex_blackboxed.written_netlist_rows('test_patterns', f"{device}_10v0_asym_pair_m1.gds.gz")
    return {(row['Net1'], row['Net2']): float(row['Capacitance [fF]']) for row in rows}


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
def test_ldpmos_has_the_capacitances_of_the_ldnmos_of_the_same_stack():
    # The same drawn pair, the LDPMOS within a DNWELL: the capacitances between their nets are the same, and the ones
    # of a net to the DNWELL ($6) and, beyond it, to the substrate add up to the ones of the LDNMOS to the substrate.
    # Without its drain COMP, the LDPMOS had gate–DNWELL 0.931 fF, not 0.548 fF, and D–S 0.066 fF, not 0.07 fF
    ldnmos = ldmos_pair_capacitances('nfet')
    ldpmos = ldmos_pair_capacitances('pfet')
    dnwell = '$6'
    for net in ('D', 'G1', 'G2', 'S1', 'S2'):
        assert ldpmos.pop((dnwell, net)) + ldpmos.pop((net, 'SUB')) == \
               pytest.approx(ldnmos.pop((net, 'SUB')), abs=0.002)
    assert ldpmos == ldnmos
