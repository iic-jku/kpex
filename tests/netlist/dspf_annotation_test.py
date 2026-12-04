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

from typing import *

import allure
import pytest

from kpex.netlist.dspf_annotation import AnnotationError, AnnotationSummary, annotated_text
from kpex.netlist.dspf_reader import parse_dspf
from tests.common.dspf import STACK_DSPF, STACK_SCHEMATIC

parent_suite = "Unit Tests"
tags = ("Netlist", "DSPF", "Back-Annotation")


def annotated(schematic: str = STACK_SCHEMATIC, dspf: str = STACK_DSPF) -> str:
    return annotated_text(schematic, parse_dspf(dspf), 'stack.dspf')[0]


def one_device_netlists(element: str, terminals: str, model: str, pin_nets: str) -> Tuple[str, str]:
    """
    :param element: the element of the cell, e.g. M1, or XM1 of the instance M1
    :param terminals: the schematic's nets of its terminals, e.g. A A B B
    :param pin_nets: the nets of the pins of the instance in the order of the instance line, e.g. D=B G=A S=A B=B
    :return: the schematic and the DSPF netlist of the cell, each pin of the DSPF netlist with a resistor to its net
    """
    instance = element[1:] if element.startswith('X') else element
    pins = [tuple(pin_net.split('=')) for pin_net in pin_nets.split()]
    nets = sorted({net for _, net in pins})
    schematic = f".subckt cell {' '.join(nets)}\n{element} {terminals} {model}\n.ends\n"
    dspf = [f".SUBCKT cell {' '.join(nets)}"]
    for net in nets:
        dspf += [f"*|NET {net} 0", f"*|P ({net} X 0)"]
        dspf += [f"*|I ({instance}:{pin} {instance} {pin} X 0)" for pin, pin_net in pins if pin_net == net]
        dspf += [f"Rpar_{pin} {net} {instance}:{pin} 1" for pin, pin_net in pins if pin_net == net]
    dspf += ['* Instance Section', f"{element} {' '.join(f'{instance}:{pin}' for pin, _ in pins)} {model}", '.ENDS']
    return schematic, '\n'.join(dspf) + '\n'


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
def test_annotates_the_subcircuit_of_the_dspf_netlist():
    # NOTE: the drain of XN1 is on Y, its pin N1:S, as LVS exchanged D and S, its source on mid (N1:D).
    #       XN2 keeps the order of its pins, its source and bulk on VSS.
    #       mid, which has no node of its name in the DSPF netlist, is its first internal node.
    #       Vprobe, which the DSPF netlist has no instance of, stays on Y, as the subcircuit other does
    text, summary = annotated_text(STACK_SCHEMATIC, parse_dspf(STACK_DSPF), 'stack.dspf')
    assert text == """\
* testbench
.param w=1u
.subckt stack A B Y VSS
XN1 N1:S N1:G N1:D N1:B nmos w=w ad=1p as=2p
XN2 N2:D N2:G N2:S N2:B nmos w=w
Vprobe Y Yp 0
* Parasitics of stack.dspf (netlist annotate)
C1 A VSS 1e-15
R1 A N1:G 1e1
R2 B N2:G 2e1
C2 mid VSS 2e-15
R3 mid N1:D 1e0
R4 mid N2:D 2e0
R5 VSS N2:S 3e0
Rtie_1 VSS N2:B 1e-3
Rtie_2 VSS N1:B 1e-3
R6 Y N1:S 4e0
.ends
.subckt other A
XN1 A A A A nmos
.ends
X1 a b y 0 stack
.end
"""
    assert summary == AnnotationSummary(subcircuit_name='stack', net_count=5, instance_count=2,
                                        resistor_count=8, capacitor_count=2)


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
@pytest.mark.parametrize('element', ['M1', 'XM1'], ids=['M', 'X'])
@pytest.mark.parametrize('terminals, pin_nets, pins', [
    ('A A B B', 'D=A G=A S=B B=B', 'D G S B'),
    ('A A B B', 'D=B G=A S=A B=B', 'S G D B'),
    ('A G B B', 'D=B G=G S=A B=B', 'S G D B'),
    ('A G A B', 'D=A G=G S=A B=B', 'D G S B'),
], ids=['diode', 'diode, D and S exchanged', 'S tied to B, D and S exchanged', 'D and S on one net'])
def test_the_terminals_take_the_pins_in_their_order_but_drain_and_source_exchanged(element: str, terminals: str,
                                                                                   pin_nets: str, pins: str):
    # NOTE: LVS may exchange D and S of a MOS, but not G (or B): a terminal of a MOS whose gate is on the net
    #       of its drain (diode) or source must not take the pin of another terminal on that net.
    #       D and S on one net keep their order, the model of the schematic being that of the layout's
    #       (e.g. an asymmetric MOS, which LVS doesn't exchange)
    schematic, dspf = one_device_netlists(element, terminals, 'nmos', pin_nets)
    text = annotated_text(schematic, parse_dspf(dspf), 'cell.dspf')[0]
    assert f"{element} {' '.join(f'M1:{pin}' for pin in pins.split())} nmos\n" in text


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
def test_the_terminals_of_a_resistor_may_be_exchanged():
    # NOTE: LVS matches the terminals A and B of a resistor, capacitor or inductor either way
    schematic, dspf = one_device_netlists('XR1', 'P N', 'rsil', 'A=N B=P')
    assert 'XR1 R1:B R1:A rsil\n' in annotated_text(schematic, parse_dspf(dspf), 'cell.dspf')[0]


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
@pytest.mark.parametrize('element, terminals, model, pin_nets, message', [
    ('M1', 'A G B B', 'nmos', 'D=G G=A S=B B=B', 'M1 is on A G B B in the schematic, on G A B B'),
    ('XM1', 'A G B B', 'nmos', 'D=A G=G S=B B=A', 'XM1 is on A G B B in the schematic, on A G B A'),
    ('XD1', 'A C', 'dantenna', 'A=C C=A', 'XD1 is on A C in the schematic, on C A'),
], ids=['MOS, G and D exchanged', 'MOS, S and B exchanged', 'diode, A and C exchanged'])
def test_terminals_of_no_equivalent_pins_must_not_be_exchanged(element: str, terminals: str, model: str,
                                                               pin_nets: str, message: str):
    # NOTE: the nets match in another order, but the pins are no terminals LVS exchanges
    schematic, dspf = one_device_netlists(element, terminals, model, pin_nets)
    with pytest.raises(AnnotationError) as info:
        annotated_text(schematic, parse_dspf(dspf), 'cell.dspf')
    assert message in str(info.value)


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
@pytest.mark.parametrize('change, expected_line', [
    (('R1 A N1:G 10', 'R1 a N1:G 10'), 'R1 A N1:G 1e1'),
    (('R1 A N1:G 10', 'R1 A n1:g 10'), 'R1 A n1:g 1e1'),
    (('XN1 N1:D N1:G', 'XN1 n1:d N1:G'), 'XN1 N1:S N1:G n1:d N1:B nmos w=w ad=1p as=2p'),
    (('C2 mid:1 VSS', 'C2 MID:1 vss'), 'C2 mid VSS 2e-15'),
], ids=['net node', 'instance pin of a resistor', 'instance pin of an instance', 'internal node'])
def test_the_nodes_of_the_dspf_netlist_are_the_same_in_any_case(change: Tuple[str, str], expected_line: str):
    # NOTE: SPICE reads the nodes regardless of case: the nodes of the schematic's nets take its names,
    #       the others stay as written, which is the same netlist
    text = annotated(dspf=STACK_DSPF.replace(*change))
    assert text.casefold() == annotated().casefold()
    assert f"\n{expected_line}\n" in text


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
@pytest.mark.parametrize('ground', ['0', 'GND'])
def test_a_ground_node_of_the_dspf_netlist_is_ground(ground: str):
    # NOTE: no node of the schematic, though its subcircuit has ground (Cload)
    schematic = STACK_SCHEMATIC.replace('Vprobe Y Yp 0\n', 'Vprobe Y Yp 0\nCload Yp 0 1f\n')
    text = annotated(schematic, STACK_DSPF.replace('C1 A VSS', f"C1 A {ground}"))
    assert f"\nC1 A {ground} 1e-15\n" in text


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
def test_annotates_with_the_declared_delimiter_of_the_instance_pins():
    dspf = STACK_DSPF.replace(':', '.').replace('*|DSPF 1.5\n', '*|DSPF 1.5\n*|DELIMITER .\n')
    assert annotated(dspf=dspf) == annotated().replace('N1:', 'N1.').replace('N2:', 'N2.')


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
def test_names_regardless_of_case_as_the_schematic_writes_them():
    # NOTE: SPICE reads names regardless of case, the output has the schematic's
    schematic = STACK_SCHEMATIC.replace('.subckt stack A B Y VSS', '.SUBCKT Stack a b y vss') \
                               .replace('XN1 Y A mid VSS', 'xn1 y a MID vss') \
                               .replace('XN2 mid B VSS VSS', 'xn2 MID b vss vss')
    text = annotated(schematic)
    assert 'xn1 N1:S N1:G N1:D N1:B nmos' in text
    assert 'C2 MID vss 2e-15' in text
    assert 'R1 a N1:G 1e1' in text


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
def test_the_node_of_a_net_without_internal_node_is_its_first_instance_pin():
    # NOTE: the decision of the node that keeps the schematic's name: the one named after the net (A),
    #       else the first internal node (mid:1, see test_annotates_the_subcircuit_of_the_dspf_netlist),
    #       else the first instance pin
    dspf = STACK_DSPF.replace('*|S (mid:1)\nC2 mid:1 VSS 2e-15\nR3 mid:1 N1:D 1\nR4 mid:1 N2:D 2\n',
                              'C2 N2:D VSS 2e-15\nR3 N1:D N2:D 1\n')
    text = annotated(dspf=dspf)
    assert 'XN1 N1:S N1:G mid N1:B' in text
    assert 'XN2 N2:D N2:G N2:S N2:B' in text
    assert 'R3 mid N2:D 1e0' in text


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
@pytest.mark.parametrize('ground_net', ['VSUBS', 'vsubs'])
def test_a_ground_net_the_schematic_has_no_node_of_is_ground(ground_net: str):
    # NOTE: e.g. the substrate of KPEX, a port without label, which the schematic doesn't have, also in another case
    dspf = STACK_DSPF.replace('*|GROUND_NET VSS', f"*|GROUND_NET {ground_net}") \
                     .replace('.SUBCKT stack A B Y VSS', '.SUBCKT stack A B Y VSS VSUBS') \
                     .replace('C1 A VSS 1e-15', 'C1 A VSUBS 1e-15') \
                     .replace('* Instance Section', '*|NET VSUBS 1e-15\n*|P (VSUBS X 0)\n\n* Instance Section')
    text = annotated(dspf=dspf)
    assert 'C1 A 0 1e-15' in text
    assert '.subckt stack A B Y VSS\n' in text


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
@pytest.mark.parametrize('schematic_change, dspf_change, message', [
    (('', ''), ('.SUBCKT stack', '.SUBCKT stack2'),
     "The schematic has no subcircuits stack2 of the DSPF netlist, rather than one"),
    (('.subckt other A\n', '.subckt other A\n.subckt stack A\n.ends\n'), ('', ''),
     "The schematic has 2 subcircuits stack of the DSPF netlist, rather than one"),
    (('mid', 'm'), ('', ''),
     "nets the subcircuit stack has no node of: mid; XN1 is on Y A m VSS in the schematic, on ? A Y VSS"),
    (('XN2 mid B VSS VSS', 'XN3 mid B VSS VSS'), ('', ''),
     "instances the subcircuit stack has no element of: XN2"),
    (('XN2 mid B VSS VSS', 'XN2 mid B VSS Y'), ('', ''),
     "XN2 is on mid B VSS Y in the schematic, on mid B VSS VSS in the DSPF netlist"),
    (('XN2 mid B VSS VSS nmos w=w', 'XN2 mid B VSS nmos w=w'), ('', ''),
     "XN2 is on mid B VSS in the schematic, on mid B VSS VSS in the DSPF netlist"),
    (('', ''), ('XN2 N2:D N2:G N2:S N2:B nmos w=1e-06\n', ''),
     "instance pins of no line of the instance section: N2:B, N2:D, N2:G, N2:S"),
    (('Vprobe Y Yp 0', 'Vprobe Y N1:G 0'), ('', ''),
     "nodes of the DSPF netlist the schematic has as well: N1:G"),
    (('Vprobe Y Yp 0', 'Vprobe Y n1:g 0'), ('R1 A N1:G', 'R1 A N1:g'),
     "nodes of the DSPF netlist the schematic has as well: N1:g"),
    (('Vprobe Y Yp 0', 'r1 Y Yp 0'), ('', ''),
     "elements of the DSPF netlist the schematic has as well: R1"),
])
def test_what_does_not_match_is_an_error_that_lists_it(schematic_change: Tuple[str, str],
                                                        dspf_change: Tuple[str, str],
                                                        message: str):
    schematic = STACK_SCHEMATIC.replace(*schematic_change) if schematic_change[0] else STACK_SCHEMATIC
    dspf = STACK_DSPF.replace(*dspf_change) if dspf_change[0] else STACK_DSPF
    with pytest.raises(AnnotationError) as info:
        annotated(schematic, dspf)
    assert message in str(info.value)


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
def test_lists_every_mismatch_at_once():
    # NOTE: e.g. of a DSPF netlist without the schematic's names, which has them all
    schematic = STACK_SCHEMATIC.replace('XN1 Y A mid VSS', 'XM1 Y A n1 VSS').replace('XN2 mid B', 'XM2 n1 B')
    with pytest.raises(AnnotationError) as info:
        annotated(schematic)
    assert "nets the subcircuit stack has no node of: mid; " \
           "instances the subcircuit stack has no element of: XN1, XN2" in str(info.value)
