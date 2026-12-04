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
import pytest

from kpex.netlist.dspf_reader import DSPFReadError, parse_dspf
from kpex.netlist.dspf_writer import (
    MAX_LINE_LENGTH,
    DSPFElement,
    DSPFInstancePin,
    DSPFLocation,
    DSPFNet,
    DSPFNetlist,
    DSPFPin,
    dspf_lines,
    instance_pin_name,
)
from tests.common.dspf import STACK_DSPF, inverter_netlist

parent_suite = "Unit Tests"
tags = ("Netlist", "DSPF")


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
def test_reads_the_netlist_kpex_writes():
    netlist = inverter_netlist()
    assert parse_dspf('\n'.join(dspf_lines(netlist)) + '\n') == netlist


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
def test_joins_the_continuation_lines():
    # NOTE: a *| statement continues with *+, a SPICE line with +, beyond the maximum length of a line
    netlist = inverter_netlist()
    long_instance = 'M' + 'x' * MAX_LINE_LENGTH
    netlist.nets[0].instance_pins.append(DSPFInstancePin(instance_pin_name(long_instance, 'G'), long_instance, 'G'))
    netlist.instance_lines = ['XM1 M1:D M1:G M1:S M1:B nmos ' + ' '.join(f"p{i}=1e-06" for i in range(40)),
                              f"X{long_instance} {long_instance}:G nmos"]
    lines = dspf_lines(netlist)
    assert any(line.startswith('*+') for line in lines) and any(line.startswith('+') for line in lines)
    assert parse_dspf('\n'.join(lines)) == netlist


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
def test_reads_what_other_extractors_may_write():
    # NOTE: statements the model has no field of, comments, blank lines and end-of-line comments,
    #       pins without location, numbers with scale factors, the instance section in another case
    text = """\
*|DSPF 1.5
*|DESIGN "inv"
*|DATE "Fri Dec  4 2026"
*|VENDOR "commercial tool A"
* a comment
.SUBCKT inv A VSS

*|GROUND_NET VSS
*|NET A 1.5fF
*|P (A I 0.2f)
*|I (M1:G M1 G I 0.1f 1 2)
C1 A VSS 1.5f $ a comment
R1 A M1:G 12.5
* INSTANCE SECTION
XM1 M1:G M1:G VSS VSS nmos w=1u
.ENDS
"""
    assert parse_dspf(text) == DSPFNetlist(
        design='inv', program='', program_version='', subcircuit_name='inv', ports=['A', 'VSS'],
        ground_nets=['VSS'],
        nets=[DSPFNet(name='A', total_capacitance=1.5e-15,
                      pins=[DSPFPin('A')],
                      instance_pins=[DSPFInstancePin('M1:G', 'M1', 'G', DSPFLocation(1.0, 2.0))],
                      capacitors=[DSPFElement('C1', 'A', 'VSS', 1.5e-15)],
                      resistors=[DSPFElement('R1', 'A', 'M1:G', 12.5)])],
        instance_lines=['XM1 M1:G M1:G VSS VSS nmos w=1u'])


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
@pytest.mark.parametrize('delimiter', ['.', '/'])
def test_reads_the_instance_pins_with_the_declared_delimiter(delimiter: str):
    # NOTE: other extractors may declare another delimiter than KPEX's : (also the hierarchy divider /),
    #       the names of the nodes stay as written
    text = STACK_DSPF.replace(':', delimiter).replace('*|DSPF 1.5\n', f"*|DSPF 1.5\n*|DELIMITER {delimiter}\n")
    netlist = parse_dspf(text)
    default = parse_dspf(STACK_DSPF)
    assert [(p.node_name, p.instance_name, p.pin_name) for net in netlist.nets for p in net.instance_pins] == \
           [(p.node_name.replace(':', delimiter), p.instance_name, p.pin_name)
            for net in default.nets for p in net.instance_pins]
    assert netlist.instance_lines == [line.replace(':', delimiter) for line in default.instance_lines]


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
@pytest.mark.parametrize('text, line_number, message', [
    ('*+ (A X 0)\n', 1, '*+ continues no *| statement'),
    ('+ A\n', 1, '+ continues no SPICE line'),
    ('.SUBCKT inv A\n*|NET A 1e-15\n*|P A X 0\n.ENDS\n', 3, '*|P without parentheses'),
    ('.SUBCKT inv A\nR1 A B 1\n.ENDS\n', 2, 'R1 of no net'),
    ('.SUBCKT inv A\n*|NET A 1e-15\nXM1 A B nmos\n.ENDS\n', 3, 'no resistor or capacitor of the net A'),
    ('.SUBCKT inv A\n*|NET A 1e-15\nR1 A B 1k 2\n.ENDS\n', 3, 'no resistor or capacitor of the net A'),
    ('.SUBCKT inv A\n*|NET A many\n.ENDS\n', 2, 'the total capacitance many is no number'),
    ('.SUBCKT inv A\n*|NET A 1e-15\n*|I (M1.G M1 G X 0)\n.ENDS\n', 3, 'the instance pin M1.G is not M1:G'),
    ('*|DELIMITER .\n.SUBCKT inv A\n*|NET A 1e-15\n*|I (M1:G M1 G X 0)\n.ENDS\n', 4,
     'the instance pin M1:G is not M1.G'),
    ('*|DELIMITER\n.SUBCKT inv A\n.ENDS\n', 1, '*|DELIMITER of no single character'),
    ('*|DELIMITER ::\n.SUBCKT inv A\n.ENDS\n', 1, '*|DELIMITER of no single character'),
    ('*|DELIMITER :\n*|DELIMITER .\n.SUBCKT inv A\n.ENDS\n', 2, '*|DELIMITER after .SUBCKT or a second one'),
    ('.SUBCKT inv A\n*|DELIMITER .\n.ENDS\n', 2, '*|DELIMITER after .SUBCKT or a second one'),
    ('.SUBCKT inv A\n+ B\n* comment\n+ C\n*|NET A 1e-15\n*|P (A X\n*+ 0 1)\n.ENDS\n', 6,
     'a location of 1 coordinates'),
    ('.SUBCKT inv A\n*|NET A 1e-15\n', 2, 'no subcircuit'),
])
def test_rejects_what_is_no_dspf_netlist(text: str, line_number: int, message: str):
    # NOTE: the line of an error is the first of its statement, also after continuation lines (*|P of 6 … 7)
    with pytest.raises(DSPFReadError) as info:
        parse_dspf(text)
    assert info.value.line_number == line_number
    assert message in info.value.message
