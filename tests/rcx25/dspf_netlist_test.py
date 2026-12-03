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
import unittest

import allure
import klayout.db as kdb

from kpex.klayout.parasitic_device_classes import PARASITIC_CAPACITOR_CLASS_NAME, PARASITIC_RESISTOR_CLASS_NAME
from kpex.netlist.dspf_writer import DSPFLocation, DSPFNetlist, dspf_lines
from kpex.rcx25.dspf_netlist import INSTANCE_PIN_TIE_RESISTANCE, DSPFNetlistError, NodeLocations, dspf_netlist
from kpex.rcx25.extraction_results import ExtractionSummary
from tests.common.device_model_mappings import NMOS, device_models
from tests.common.dspf import DSPFFile, assert_dspf_structure, read_dspf


class RCNetlist:
    """
    A top circuit as RCX25NetlistExpander builds it: the devices of the LVS netlist on the nodes of the nets,
    and the extracted resistors and capacitors between the nodes
    """
    def __init__(self, port_names: Sequence[str]):
        self.netlist = kdb.Netlist()
        self.circuit = kdb.Circuit()
        self.circuit.name = 'TOP'
        self.netlist.add(self.circuit)
        self.nmos = kdb.DeviceClassMOS4Transistor()
        self.nmos.name = 'nmos'
        self.netlist.add(self.nmos)
        self.capacitor = kdb.DeviceClassCapacitor()
        self.capacitor.name = PARASITIC_CAPACITOR_CLASS_NAME
        self.netlist.add(self.capacitor)
        self.resistor = kdb.DeviceClassResistor()
        self.resistor.name = PARASITIC_RESISTOR_CLASS_NAME
        self.netlist.add(self.resistor)
        for name in port_names:
            self.circuit.connect_pin(self.circuit.create_pin(name), self.node(name))

    def node(self, name: str) -> kdb.Net:
        return self.circuit.net_by_name(name) or self.circuit.create_net(name)

    def mos(self, name: str, d: str, g: str, s: str, b: str):
        device = self.circuit.create_device(self.nmos, name)
        for terminal, node in (('D', d), ('G', g), ('S', s), ('B', b)):
            device.connect_terminal(terminal, self.node(node))
        device.set_parameter('W', 1.0)
        device.set_parameter('L', 0.13)

    def element(self, name: str, node_a: str, node_b: str, value: float):
        device_class, parameter = (self.capacitor, 'C') if name.startswith('C') else (self.resistor, 'R')
        device = self.circuit.create_device(device_class, name[1:])
        device.connect_terminal('A', self.node(node_a))
        device.connect_terminal('B', self.node(node_b))
        device.set_parameter(parameter, value)

    def dspf_netlist(self,
                     net_by_node: Dict[str, str],
                     node_locations: Optional[NodeLocations] = None) -> DSPFNetlist:
        return dspf_netlist(rc_netlist=self.netlist,
                            top_cell_name='TOP',
                            summary=ExtractionSummary(capacitances={}, resistances={}, net_by_node=net_by_node),
                            node_locations=node_locations or NodeLocations(by_node_name={}, by_device_terminal={}),
                            device_models=device_models(NMOS),
                            ground_net_name='VSS',
                            program='KPEX',
                            program_version='1.2.3')

    def dspf(self, net_by_node: Dict[str, str], node_locations: Optional[NodeLocations] = None) -> DSPFFile:
        dspf = read_dspf('\n'.join(dspf_lines(self.dspf_netlist(net_by_node, node_locations))) + '\n')
        assert_dspf_structure(dspf)
        return dspf


def ties(dspf: DSPFFile) -> Set[Tuple[str, str]]:
    return {(r.node_a, r.node_b) for r in dspf.resistors if r.value == INSTANCE_PIN_TIE_RESISTANCE}


@allure.parent_suite("Unit Tests")
@allure.tag("Netlist", "DSPF", "2.5D")
class DSPFNetlistTest(unittest.TestCase):
    @staticmethod
    def inverter_pair() -> RCNetlist:
        """
        Two NMOS whose drains are on one node of the net Y, without port. Their gates are on the net A:
        M1 on its own node of the resistor network, M2 on the port. Their sources and the bulk of M1
        are on the port of the ground net VSS, which has no resistor network. M2's bulk is on the net W,
        of no other node.
        """
        rc = RCNetlist(port_names=['A', 'VSS'])
        rc.mos('M1', d='Y.n2', g='A.n1', s='VSS', b='VSS')
        rc.mos('M2', d='Y.n2', g='A', s='VSS', b='W')
        rc.element('Rext_1', 'A', 'A.n1', 10.0)
        rc.element('Rext_2', 'Y.n2', 'Y.n3', 20.0)
        rc.element('Cext_1', 'A.n1', 'VSS', 1e-15)
        rc.element('Cext_2', 'A.n1', 'Y.n3', 2e-15)
        rc.element('Cext_3', 'Y.n3', 'VSS', 3e-15)
        return rc

    NET_BY_NODE = {'A': 'A', 'A.n1': 'A', 'Y.n2': 'Y', 'Y.n3': 'Y'}

    def test_nodes_of_instance_pins(self):
        # NOTE: by the node, whether it is a port and how many instance pins are on it:
        #         - a port: the instance pins are tied to it, also a single one (A, VSS)
        #         - no port, one instance pin: the node is the pin (A.n1, W, a net without resistor network)
        #         - no port, several instance pins: a subnode, the pins tied to it (Y.n2)
        #         - no port, no instance pin: a subnode (Y.n3)
        dspf = self.inverter_pair().dspf(self.NET_BY_NODE)
        self.assertEqual(['A', 'VSS'], dspf.ports)
        self.assertEqual(['VSS'], dspf.ground_nets)
        self.assertEqual(['A', 'VSS', 'W', 'Y'], list(dspf.nets))
        self.assertEqual({('A', 'M2:G'),
                          ('VSS', 'M1:S'), ('VSS', 'M1:B'), ('VSS', 'M2:S'),
                          ('Y:1', 'M1:D'), ('Y:1', 'M2:D')}, ties(dspf))
        self.assertEqual(['A'], list(dspf.nets['A'].pins))
        self.assertEqual({'M1:G', 'M2:G'}, {p.node for p in dspf.nets['A'].instance_pins})
        self.assertEqual({}, dspf.nets['A'].subnodes)
        self.assertEqual(['M2:B'], [p.node for p in dspf.nets['W'].instance_pins])
        self.assertEqual({}, dspf.nets['W'].pins)
        self.assertEqual(['Y:1', 'Y:2'], list(dspf.nets['Y'].subnodes))
        self.assertEqual([('A', 'M1:G', 10.0)],
                         [(r.node_a, r.node_b, r.value) for r in dspf.resistors if r.name == 'Rext_1'])
        self.assertEqual([('Y:1', 'Y:2', 20.0)],
                         [(r.node_a, r.node_b, r.value) for r in dspf.resistors if r.name == 'Rext_2'])
        self.assertEqual([['XM1', 'M1:D', 'M1:G', 'M1:S', 'M1:B', 'nmos', 'w=1e-06', 'l=1.3e-07'],
                          ['XM2', 'M2:D', 'M2:G', 'M2:S', 'M2:B', 'nmos', 'w=1e-06', 'l=1.3e-07']],
                         dspf.instances)

    def test_capacitors_are_written_once(self):
        # NOTE: a capacitor to the ground net is in the block of the other net,
        #       one between two nets in the block of the first, it counts in the totals of both
        dspf = self.inverter_pair().dspf(self.NET_BY_NODE)
        self.assertEqual(['Cext_1', 'Cext_2'], [c.name for c in dspf.nets['A'].capacitors])
        self.assertEqual(['Cext_3'], [c.name for c in dspf.nets['Y'].capacitors])
        self.assertEqual([], dspf.nets['VSS'].capacitors)
        self.assertAlmostEqual(3e-15, dspf.nets['A'].total_capacitance, delta=1e-27)
        self.assertAlmostEqual(5e-15, dspf.nets['Y'].total_capacitance, delta=1e-27)
        self.assertAlmostEqual(4e-15, dspf.nets['VSS'].total_capacitance, delta=1e-27)
        self.assertEqual(0.0, dspf.nets['W'].total_capacitance)

    def test_locations(self):
        locations = NodeLocations(by_node_name={'A': DSPFLocation(1.0, 2.0), 'Y.n3': DSPFLocation(-0.5, 3.25)},
                                  by_device_terminal={})
        dspf = self.inverter_pair().dspf(self.NET_BY_NODE, locations)
        self.assertEqual([1.0, 2.0], dspf.nets['A'].pins['A'])
        self.assertEqual({'Y:1': [], 'Y:2': [-0.5, 3.25]}, dspf.nets['Y'].subnodes)

    def test_names_of_nets_and_devices(self):
        # NOTE: the net A,B of two labels, as KLayout names it, and a device named by LVS ($1)
        rc = RCNetlist(port_names=['A,B', 'VSS'])
        rc.mos('$1', d='A,B', g='A,B.n1', s='VSS', b='VSS')
        rc.element('Rext_1', 'A,B', 'A,B.n1', 10.0)
        dspf = rc.dspf({'A,B': 'A,B', 'A,B.n1': 'A,B'})
        self.assertEqual(['A|B', 'VSS'], dspf.ports)
        self.assertEqual(['\\$1:G'], [p.node for p in dspf.nets['A|B'].instance_pins if p.pin == 'G'])
        self.assertEqual('X\\$1', dspf.instances[0][0])

    def test_nodes_of_the_same_name(self):
        # NOTE: SPICE would short nets whose names differ in case only, also after the comma became |
        #       (the | of a name is written as \x7c, so A|B is another name than A,B)
        for name, other in (('VDD', 'vdd'), ('A,B', 'a,b')):
            with self.subTest(other=other):
                rc = RCNetlist(port_names=[name, other])
                rc.element('Cext_1', name, other, 1e-15)
                with self.assertRaises(DSPFNetlistError) as context:
                    rc.dspf_netlist({})
                self.assertIn('would both be', str(context.exception))

    def test_device_without_model_mapping(self):
        rc = RCNetlist(port_names=['A'])
        res = kdb.DeviceClassResistor()
        res.name = 'rppd'
        rc.netlist.add(res)
        device = rc.circuit.create_device(res, 'R1')
        device.connect_terminal('A', rc.node('A'))
        device.connect_terminal('B', rc.node('B'))
        with self.assertRaises(DSPFNetlistError) as context:
            rc.dspf_netlist({})
        self.assertIn('No device model mapping for the LVS device class rppd of the device R1', str(context.exception))


if __name__ == '__main__':
    unittest.main()
