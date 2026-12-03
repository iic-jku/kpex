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
import os
import tempfile
import unittest

import allure

from kpex.netlist.dspf_writer import (
    MAX_LINE_LENGTH,
    DSPFElement,
    DSPFInstancePin,
    DSPFLocation,
    DSPFNet,
    DSPFNetlist,
    DSPFPin,
    DSPFSubnode,
    dspf_lines,
    dspf_name,
    dspf_number,
    statement_lines,
    spice_lines,
    write_dspf,
)
from tests.common.dspf import assert_dspf_structure, read_dspf


def inverter() -> DSPFNetlist:
    """
    An inverter whose input A has a resistor and a capacitor to the output Y
    """
    tie = 1e-3
    return DSPFNetlist(
        design='inv',
        program='KPEX',
        program_version='1.2.3',
        subcircuit_name='inv',
        ports=['A', 'Y', 'VSS'],
        ground_nets=['VSS'],
        nets=[
            DSPFNet(name='A', total_capacitance=1.5e-15,
                    pins=[DSPFPin('A', DSPFLocation(0.5, -1.25))],
                    instance_pins=[DSPFInstancePin('M1', 'G', DSPFLocation(1.0, 2.0))],
                    subnodes=[DSPFSubnode('A:1')],
                    capacitors=[DSPFElement('Cext_1', 'A:1', 'VSS', 1e-15),
                                DSPFElement('Cext_2', 'A:1', 'Y', 5e-16)],
                    resistors=[DSPFElement('Rext_1', 'A', 'A:1', 12.5),
                               DSPFElement('Rext_2', 'A:1', 'M1:G', 3.0)]),
            DSPFNet(name='VSS', total_capacitance=1e-15,
                    pins=[DSPFPin('VSS')],
                    instance_pins=[DSPFInstancePin('M1', 'S'), DSPFInstancePin('M1', 'B')],
                    resistors=[DSPFElement('Rtie_1', 'VSS', 'M1:S', tie),
                               DSPFElement('Rtie_2', 'VSS', 'M1:B', tie)]),
            DSPFNet(name='Y', total_capacitance=5e-16,
                    pins=[DSPFPin('Y')],
                    instance_pins=[DSPFInstancePin('M1', 'D')],
                    resistors=[DSPFElement('Rtie_3', 'Y', 'M1:D', tie)]),
        ],
        instance_lines=['XM1 M1:D M1:G M1:S M1:B nmos w=1e-06 l=1.3e-07'])


@allure.parent_suite("Unit Tests")
@allure.tag("Netlist", "DSPF")
class DSPFWriterTest(unittest.TestCase):
    def test_netlist(self):
        # NOTE: the header without *|DATE, the ground net before the nets, the blocks in the order
        #       *|NET, *|P, *|I, *|S, capacitors, resistors, then the instance section
        expected = """\
*|DSPF 1.5
*|DESIGN "inv"
*|PROGRAM "KPEX"
*|VERSION "1.2.3"
*|DIVIDER /
*|DELIMITER :
*|BUSBIT []

.SUBCKT inv A Y VSS
*|GROUND_NET VSS

*|NET A 1.5e-15
*|P (A X 0 0.5 -1.25)
*|I (M1:G M1 G X 0 1 2)
*|S (A:1)
Cext_1 A:1 VSS 1e-15
Cext_2 A:1 Y 5e-16
Rext_1 A A:1 1.25e1
Rext_2 A:1 M1:G 3e0

*|NET VSS 1e-15
*|P (VSS X 0)
*|I (M1:S M1 S X 0)
*|I (M1:B M1 B X 0)
Rtie_1 VSS M1:S 1e-3
Rtie_2 VSS M1:B 1e-3

*|NET Y 5e-16
*|P (Y X 0)
*|I (M1:D M1 D X 0)
Rtie_3 Y M1:D 1e-3

* Instance Section
XM1 M1:D M1:G M1:S M1:B nmos w=1e-06 l=1.3e-07
.ENDS
"""
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = os.path.join(tmp_dir, 'inv.dspf')
            write_dspf(inverter(), path)
            with open(path, encoding='utf-8') as f:
                text = f.read()
        self.assertEqual(expected, text)
        assert_dspf_structure(read_dspf(text))

    def test_names(self):
        # NOTE: by the characters of a name: plain, DSPF's special ones (divider, delimiter, escape, brackets),
        #       those SPICE splits at or reads otherwise, and at the start, where SPICE reads $ as a comment
        cases = {
            'VDD': 'VDD',
            'vss$1': 'vss$1',
            'sub!': 'sub!',
            '_x': '_x',
            'n.3': 'n.3',
            '$5': '\\$5',
            '!b': '\\!b',
            'a/b': 'a\\/b',
            'a:b': 'a\\:b',
            'a\\b': 'a\\\\b',
            '/b': '\\/b',  # NOTE: escaped once
            'A,B': 'A|B',  # NOTE: as in the SPICE netlists of KPEX
            ',b': '\\|b',
            'x y': 'x\\x20y',
            'in-': 'in\\x2d',
            '(p': '\\x28p',
            'é': '\\xc3\\xa9',
            '': '',
        }
        for name, expected in cases.items():
            with self.subTest(name=name):
                self.assertEqual(expected, dspf_name(name))

    def test_bus_bits(self):
        # NOTE: the brackets of a bus bit are the bus-bit delimiters, other brackets are characters of the name
        cases = {
            'D[3]': 'D[3]',
            'D[3][12]': 'D[3][12]',
            'D[0]': 'D[0]',
            'a/b[3]': 'a\\/b[3]',
            'D[x]': 'D\\[x\\]',
            'D[]': 'D\\[\\]',
            'D[3]x': 'D\\[3\\]x',
            'a[b': 'a\\[b',
            '[3]': '\\[3\\]',  # NOTE: no bus without a name
        }
        for name, expected in cases.items():
            with self.subTest(name=name):
                self.assertEqual(expected, dspf_name(name))

    def test_numbers(self):
        # NOTE: exponential, as a *| statement reads 1.5F as femtofarads, with 12 significant digits,
        #       which drop the noise of floating-point sums
        cases = {
            0.0: '0e0',
            1.5e-15: '1.5e-15',
            1e-3: '1e-3',
            12.5: '1.25e1',
            1e6: '1e6',
            1.23456789012345e-15: '1.23456789012e-15',
            0.1 + 0.2: '3e-1',
            5e-324: '4.94065645841e-324',
        }
        for value, expected in cases.items():
            with self.subTest(value=value):
                self.assertEqual(expected, dspf_number(value))
                self.assertAlmostEqual(value, float(expected), delta=abs(value) * 1e-11)

    def test_line_length(self):
        # NOTE: just below, at and above the maximum length
        name = 'n' * (MAX_LINE_LENGTH - len('R1 ') - len(' b'))
        self.assertEqual([f"R1 {name} b"], spice_lines('R1', name, 'b'))
        self.assertEqual(MAX_LINE_LENGTH, len(spice_lines('R1', name, 'b')[0]))
        self.assertEqual([f"R1 {name}", '+ bc'], spice_lines('R1', name, 'bc'))
        self.assertEqual([f"R1 {name[1:]} bc"], spice_lines('R1', name[1:], 'bc'))

    def test_statement_continuation(self):
        net = 'n' * (MAX_LINE_LENGTH - len('*|NET '))
        self.assertEqual([f"*|NET {net}", '*+ 1e-15'], statement_lines('*|NET', net, '1e-15'))

    def test_longer_token_stays_whole(self):
        # NOTE: a name of up to 1024 characters is an identifier, a line can't split it
        name = 'n' * (MAX_LINE_LENGTH + 1)
        self.assertEqual(['*|NET', f"*+ {name}", '*+ 0e0'], statement_lines('*|NET', name, '0e0'))

    def test_wrapped_instance_line(self):
        # NOTE: an instance line, written as rendered, is wrapped like the other SPICE lines
        netlist = inverter()
        parameters = ' '.join(f"p{i}=1" for i in range(60))
        netlist.instance_lines = [f"XM1 M1:D M1:G M1:S M1:B nmos {parameters}"]
        lines = dspf_lines(netlist)
        start = lines.index('* Instance Section') + 1
        instance = lines[start:lines.index('.ENDS')]
        self.assertGreater(len(instance), 1)
        self.assertTrue(all(line.startswith('+ ') for line in instance[1:]))
        self.assertTrue(all(len(line) <= MAX_LINE_LENGTH for line in instance))
        self.assertEqual(netlist.instance_lines[0], ' '.join(instance).replace(' + ', ' '))


if __name__ == '__main__':
    unittest.main()
