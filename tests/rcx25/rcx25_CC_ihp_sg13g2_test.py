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

from pathlib import Path
from unittest import mock

import allure
import pytest

from kpex.rcx25.pex_mode import PEXMode
from tests.common.numeric_assertions import approx
from tests.common.pdk_test_config import PDKName, PDKTestConfig
from tests.rcx25.rcx25_test_helpers import RCX25Extraction

parent_suite = "kpex/2.5D Extraction Tests [PDK ihp-sg13g2 | mode CC]"
tags = ("PEX", "2.5D")

# Nominal IHP coefficients include the corrected top oxide/passivation fits from
# IHP PR #1328 (14b1ab8), with full sidewall pair counting (#390). Layout geometry
# and MIM device-model values stay fixed; the parallel-wire test checks the fit independently.


pex_whiteboxed = RCX25Extraction(pdk=PDKTestConfig(PDKName.IHP_SG13G2), pex_mode=PEXMode.CC, blackbox=False)
pex_blackboxed = RCX25Extraction(pdk=PDKTestConfig(PDKName.IHP_SG13G2), pex_mode=PEXMode.CC, blackbox=True)


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
def test_mim_cap__whiteboxed():
    # The device model gives cap_carea 1.5 fF/µm² * 6.99 µm * 6.99 µm = 73.29 fF
    # plus CJSW 40 aF/µm * 27.96 µm = 1.12 fF, the fringe to the bottom plate (Metal5) around the top plate (MIM)
    # NOTE: the plates' nets have no labels, so their names ($1, $2, ...) depend on the LVS run
    rows = pex_whiteboxed.written_netlist_rows('sg13g2_pr__cmim', 'cmim.gds.gz')
    caps = [(('sub!' in (row['Net1'], row['Net2'])), float(row['Capacitance [fF]'])) for row in rows]
    assert sorted(cap for to_substrate, cap in caps if not to_substrate) == [74.786]  # between the plates
    assert sorted(cap for to_substrate, cap in caps if to_substrate) == [0.894, 1.389]  # top and bottom plate


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
def test_rf_mim_cap__whiteboxed():
    # The top plate of the rfcmim (MIM 7 µm x 7 µm, cap_carea 1.5 fF/µm² gives 73.5 fF) is a conductor,
    # like the one of the cmim: it was left out, as the deck's cmim_top leaves out the RF areas (#280),
    # and the plates had 2.7 fF between them
    rows = pex_whiteboxed.written_netlist_rows('sg13g2_pr__rfcmim', 'rfcmim.gds.gz')
    assert [float(row['Capacitance [fF]']) for row in rows
            if 'sub!' not in (row['Net1'], row['Net2'])] == [75.266]  # between the plates


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
def test_rf_mim_cap_over_m4_wire__whiteboxed():
    # The rfcmim of test_rf_mim_cap__whiteboxed, with a Metal4 wire D under it,
    # which its bottom plate (MINUS) shields from its top plate (PLUS)
    pex_whiteboxed.assert_expected_matches_obtained(
        'test_patterns', 'cap_rfcmim_w7u_l7u_over_m4_wire.gds.gz',
        expected_csv_content="""Device;Net1;Net2;Capacitance [fF];Resistance [Ω]
C1;D;MINUS;1.255;
C2;D;PLUS;0.078;
C3;D;sub!;1.715;
C4;MINUS;PLUS;75.266;
C5;MINUS;sub!;1.855;
C6;PLUS;sub!;1.414;"""
    )


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
def test_rf_mim_cap_over_m4_wire__blackboxed():
    # The plates of the rfcmim are conductors, so the capacitances to the wire D are the white-box ones.
    # Its model has the capacitance between the plates, and the one of its Metal5 (MINUS) to the substrate
    # (Cox, 2.39 fF here), its terminal bn, so these are left out: MINUS–PLUS is the TopMetal1 over the Metal5
    # around the MIM, MINUS–sub! the feed outside the PWellBlock, to the substrate and the Metal1 of the ptap ring.
    # Without the plates, D coupled to PLUS through the hole (0.366 fF), MINUS–PLUS had 0.758 fF more
    # from the cut edges of the Metal5, and MINUS had 1.529 fF to the substrate
    pex_blackboxed.assert_expected_matches_obtained(
        'test_patterns', 'cap_rfcmim_w7u_l7u_over_m4_wire.gds.gz',
        expected_csv_content="""Device;Net1;Net2;Capacitance [fF];Resistance [Ω]
C1;D;MINUS;1.255;
C2;D;PLUS;0.078;
C3;D;sub!;1.715;
C4;MINUS;PLUS;0.588;
C5;MINUS;sub!;0.425;
C6;PLUS;sub!;1.414;"""
    )


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
def test_mim_cap_over_m4_wire__whiteboxed():
    # The device model gives cap_carea 1.5 fF/µm² * 20 µm * 20 µm = 600 fF (MIM over Metal5)
    # plus CJSW 40 aF/µm * 80 µm = 3.2 fF, the fringe to the bottom plate around the top plate
    # (3.166 fF from MIM to Metal5 here). A–B has the fringe from TopMetal1 to the Metal5 around the MIM too (2.675 fF)
    pex_whiteboxed.assert_expected_matches_obtained(
        'test_patterns', 'cap_cmim_20um_x_20um_over_m4_wire.gds.gz',
        expected_csv_content="""Device;Net1;Net2;Capacitance [fF];Resistance [Ω]
C1;A;B;605.842;
C2;A;D;5.35;
C3;A;sub!;6.366;
C4;B;D;0.085;
C5;B;sub!;2.386;
C6;D;sub!;3.481;"""
    )


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
def test_mim_cap_over_m4_wire__blackboxed():
    # The plates of the MIM cap are conductors, the bottom plate shields the wire D and the substrate below it
    # from the top plate and the TopMetal1 above. Only the capacitance of the device model is left out, the overlap
    # of MIM over Metal5 and the fringe from its edge, so A–B is the fringe from TopMetal1 to the Metal5 around the MIM,
    # and the rest is the same as in white-box mode. Without the plates, D coupled to B through the hole (1.62 fF)
    pex_blackboxed.assert_expected_matches_obtained(
        'test_patterns', 'cap_cmim_20um_x_20um_over_m4_wire.gds.gz',
        expected_csv_content="""Device;Net1;Net2;Capacitance [fF];Resistance [Ω]
C1;A;B;2.675;
C2;A;D;5.35;
C3;A;sub!;6.366;
C4;B;D;0.085;
C5;B;sub!;2.386;
C6;D;sub!;3.481;"""
    )


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
@pytest.mark.slow
def test_mom_cap__whiteboxed():
    # The device model gives 0.915 fF/µm² (fingers on Metal2 … Metal4) * 10 µm * 25 µm = 228.75 fF
    pex_whiteboxed.assert_expected_matches_obtained(
        'test_patterns', 'cap_cmomf_w10u_l25u_m2_m4_m5_wire.gds.gz',
        expected_csv_content="""Device;Net1;Net2;Capacitance [fF];Resistance [Ω]
C1;MINUS;PLUS;235.99;
C2;MINUS;sub!;6.772;
C3;MINUS;X;1.719;
C4;PLUS;sub!;6.844;
C5;PLUS;X;1.79;
C6;X;sub!;1.303;"""
    )


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
@pytest.mark.slow
def test_mom_cap__blackboxed():
    # The fingers of the MOM cap are metal of its terminal nets, so --blackbox extracted their capacitance
    # on top of the device, whose model has it: 205.148 fF more between PLUS and MINUS (#211 §9).
    # The model has no substrate terminal, so the capacitances of the fingers to the substrate
    # and to the wire X across are extracted, the same as in white-box mode
    pex_blackboxed.assert_expected_matches_obtained(
        'test_patterns', 'cap_cmomf_w10u_l25u_m2_m4_m5_wire.gds.gz',
        expected_csv_content="""Device;Net1;Net2;Capacitance [fF];Resistance [Ω]
C1;MINUS;sub!;6.772;
C2;MINUS;X;1.719;
C3;PLUS;sub!;6.844;
C4;PLUS;X;1.79;
C5;X;sub!;1.303;"""
    )


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
def test_rf_mim_cap__blackboxed():
    # The rfcmim of the PDK's cell library (sg13g2_pr), its model is cap_rfcmim, with the substrate as 3rd terminal
    assert pex_blackboxed.written_device_lines('sg13g2_pr__rfcmim', 'rfcmim.gds.gz') == [
        'X$1 \\$5 \\$4 sub! cap_rfcmim w=7e-06 l=7e-06 m=1 wfeed=3e-06',
    ]


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
def test_single_plate_over_isolated_pwell():
    # The isolated p-well (the hole of the NWell ring $3 over nBuLay) is a net of its own, W by its p-tap:
    # the plate couples to it, only its fringe beyond the ring to the substrate (sub!).
    # It was the substrate: 2.496 fF of A to it, A–W 0.013 fF (#337)
    pex_whiteboxed.assert_expected_matches_obtained(
        'test_patterns', 'single_plate_6um_x_8um_m1_over_isolated_pwell.gds.gz',
        expected_csv_content="""Device;Net1;Net2;Capacitance [fF];Resistance [Ω]
C1;$3;A;0.274;
C2;$3;W;0.008;
C3;A;sub!;0.261;
C4;A;W;2.25;
C5;W;sub!;0.012;"""
    )


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
def test_plates_over_digisub():
    # The p-well within digiSub is the net DS of its p-tap: the plate A over it and B across its edge couple to it,
    # and to the substrate beyond it (VSS), C over the NWell within it (NW) and D over the isolated p-well within it
    # (ISO, in the NWell ring NR) only by their fringes, with the same totals.
    # It was the substrate: A had 2.71 fF to VSS, B 2.699 fF (#1149)
    pex_whiteboxed.assert_expected_matches_obtained(
        'test_patterns', 'plates_m1_over_digisub.gds.gz',
        expected_csv_content="""Device;Net1;Net2;Capacitance [fF];Resistance [Ω]
C1;A;C;0.036;
C2;A;DS;2.585;
C3;A;NW;0.022;
C4;A;VSS;0.131;
C5;B;D;0.025;
C6;B;DS;1.282;
C7;B;ISO;0.019;
C8;B;NR;0.035;
C9;B;VSS;1.417;
C10;C;D;0.022;
C11;C;DS;0.18;
C12;C;ISO;0.012;
C13;C;NR;0.016;
C14;C;NW;2.461;
C15;C;VSS;0.043;
C16;D;DS;0.06;
C17;D;ISO;2.512;
C18;D;NR;0.099;
C19;D;NW;0.007;
C20;D;VSS;0.043;
C21;DS;ISO;0.004;
C22;DS;NR;0.012;
C23;DS;NW;0.011;
C24;DS;VSS;0.008;
C25;ISO;NR;0.016;
C26;ISO;NW;0.002;
C27;ISO;VSS;0.005;
C28;NR;NW;0.001;
C29;NR;VSS;0.003;
C30;NW;VSS;0.004;"""
    )


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
def test_metal_of_the_substrate_net_has_no_capacitance_to_the_substrate():
    # Only the substrate joins A and B, by their p-taps, so their metal is the substrate net A,B, one node with it
    # (see test_metal_of_the_substrate_net_keeps_its_capacitances_to_the_substrate in RC mode)
    assert [row for row in pex_whiteboxed.written_netlist_rows('test_patterns', 'r_ptap_pair_m1_m2_pins_A_B.gds.gz')
            if row['Capacitance [fF]']] == []


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
def test_schematic_net_named_like_the_substrate_layer_is_a_net_of_its_own(tmp_path: Path):
    # The extraction names its substrate layer VSUBS, but the capacitances to the substrate are on the substrate net
    # (VSS, by its p-taps), so the internal net net1, named VSUBS in the schematic, keeps its capacitances (#707)
    gds_path = PDKTestConfig(PDKName.IHP_SG13G2).gds_path('sg13g2_a21o_1', 'sg13g2_a21o_1.gds.gz')
    schematic_path = Path(gds_path.replace('.gds.gz', '.spice'))
    renamed_schematic_path = tmp_path / 'sg13g2_a21o_1.spice'
    renamed_schematic_path.write_text(schematic_path.read_text(encoding='utf-8').replace('net1', 'VSUBS'),
                                      encoding='utf-8')
    capacitances = []
    for name, path in (('schematic', schematic_path), ('renamed', renamed_schematic_path)):
        with mock.patch('kpex.klayout.lvsdb_extractor.warning') as warning:
            cli = pex_blackboxed.run_kpex('sg13g2_a21o_1', 'sg13g2_a21o_1.gds.gz',
                                          extra_args=['--schematic', str(path), '--out-dir', str(tmp_path / name)])
        assert not [call for call in warning.call_args_list if 'Schematic net names retained' in call.args[0]]
        capacitances.append({frozenset((key.net1, key.net2)): capacitance
                             for key, capacitance in cli.rcx25_extraction_results.summarize().capacitances.items()})
    schematic_capacitances, renamed_capacitances = capacitances
    assert [r.substrate_net_name for r in cli.rcx25_extraction_results.cell_extraction_results.values()] == ['VSS']
    assert frozenset(('net1', 'VSS')) in schematic_capacitances
    assert renamed_capacitances == approx({frozenset('VSUBS' if net == 'net1' else net for net in key): capacitance
                                           for key, capacitance in schematic_capacitances.items()})
