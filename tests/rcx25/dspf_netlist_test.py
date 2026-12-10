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
from kpex.netlist.rc_reduction import TIE_RESISTANCE, ReductionOptions
from kpex.rcx25.dspf_netlist import INSTANCE_PIN_TIE_RESISTANCE, DSPFNetlistError, NodeLocations, dspf_netlist
from kpex.rcx25.extraction_results import ExtractionSummary
from tests.common.device_model_mappings import NMOS, device_models
from tests.common.dspf import DSPFFile, assert_dspf_structure, read_dspf
from tests.common.numeric_assertions import approx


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
                     node_locations: Optional[NodeLocations] = None,
                     reduction_options: Optional[ReductionOptions] = None) -> DSPFNetlist:
        return dspf_netlist(rc_netlist=self.netlist,
                            top_cell_name='TOP',
                            summary=ExtractionSummary(capacitances={}, resistances={}, net_by_node=net_by_node),
                            node_locations=node_locations or NodeLocations(by_node_name={}, by_device_terminal={}),
                            device_models=device_models(NMOS),
                            ground_net_name='VSS',
                            program='KPEX',
                            program_version='1.2.3',
                            reduction_options=reduction_options)

    def dspf(self,
             net_by_node: Dict[str, str],
             node_locations: Optional[NodeLocations] = None,
             reduction_options: Optional[ReductionOptions] = None) -> DSPFFile:
        netlist = self.dspf_netlist(net_by_node, node_locations, reduction_options)
        dspf = read_dspf('\n'.join(dspf_lines(netlist)) + '\n')
        assert_dspf_structure(dspf)
        return dspf


def ties(dspf: DSPFFile) -> Set[Tuple[str, str]]:
    return {(r.node_a, r.node_b) for r in dspf.resistors if r.value == INSTANCE_PIN_TIE_RESISTANCE}


def resistances(dspf: DSPFFile) -> Dict[FrozenSet[str], float]:
    """The resistors but the ties of the instance pins, by their nodes"""
    return {frozenset((r.node_a, r.node_b)): r.value for r in dspf.resistors
            if r.value != INSTANCE_PIN_TIE_RESISTANCE}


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

    @staticmethod
    def reduction_circuit() -> RCNetlist:
        """
        Two NMOS whose drains are on the node Y.n3 of the net Y, M1's gate on the node A.n2 of the net A,
        M2's gate on the port A, their sources and the bulk of M1 on the port of the ground net VSS,
        M2's bulk on the net W, of no other node. A and Y each have a wire node (A.n1, Y.n1) between their port
        and the node of their device terminals, quick for TICER (τ = 15 fs and 50 fs), coupled to each other.
        The floating net F of two nodes connected by a resistor couples A to Y.
        """
        rc = RCNetlist(port_names=['A', 'Y', 'VSS'])
        rc.mos('M1', d='Y.n3', g='A.n2', s='VSS', b='VSS')
        rc.mos('M2', d='Y.n3', g='A', s='VSS', b='W')
        rc.element('Rext_1', 'A', 'A.n1', 10.0)
        rc.element('Rext_2', 'A.n1', 'A.n2', 10.0)
        rc.element('Rext_3', 'Y.n3', 'Y.n1', 20.0)
        rc.element('Rext_4', 'Y.n1', 'Y', 20.0)
        rc.element('Rext_5', 'F.n1', 'F.n2', 100.0)
        rc.element('Cext_1', 'A.n1', 'VSS', 1e-15)
        rc.element('Cext_2', 'A.n1', 'Y.n1', 2e-15)
        rc.element('Cext_3', 'Y.n1', 'VSS', 3e-15)
        rc.element('Cext_4', 'F.n1', 'A', 4e-15)
        rc.element('Cext_5', 'F.n2', 'Y.n3', 12e-15)
        return rc

    REDUCTION_NET_BY_NODE = {'A': 'A', 'A.n1': 'A', 'A.n2': 'A', 'Y': 'Y', 'Y.n1': 'Y', 'Y.n3': 'Y',
                             'F.n1': 'F', 'F.n2': 'F'}

    def test_reduction_keeps_the_nodes_of_the_ports_and_instance_pins(self):
        # NOTE: the nodes the SPICE netlist's reduction keeps, before the instance pins are tied to them:
        #         - the port and the node of a single instance pin of A, with the series resistance of the wire
        #         - the port and the node of several instance pins of Y (Y:1, tied), with the series resistance
        #         - the nets of external nodes only: VSS (a port, tied pins), W (one pin, no element)
        #       for --reduce ticer, while --reduce floating keeps the resistor networks
        unreduced = self.reduction_circuit().dspf(self.REDUCTION_NET_BY_NODE)
        for options, expected_resistances in (
                (ReductionOptions(), {frozenset(('A', 'M1:G')): 20.0, frozenset(('Y', 'Y:1')): 40.0}),
                (ReductionOptions(ticer=False), {frozenset(('A', 'A:1')): 10.0, frozenset(('A:1', 'M1:G')): 10.0,
                                                 frozenset(('Y', 'Y:1')): 20.0, frozenset(('Y:1', 'Y:2')): 20.0})):
            with self.subTest(options=options):
                dspf = self.reduction_circuit().dspf(self.REDUCTION_NET_BY_NODE, reduction_options=options)
                self.assertEqual(['A', 'VSS', 'W', 'Y'], list(dspf.nets))
                self.assertEqual(unreduced.ports, dspf.ports)
                self.assertEqual(unreduced.instances, dspf.instances)
                for net in dspf.nets.values():
                    self.assertEqual(unreduced.nets[net.name].pins, net.pins)
                    self.assertEqual(unreduced.nets[net.name].instance_pins, net.instance_pins)
                self.assertEqual([] if options.ticer else ['A:1'], list(dspf.nets['A'].subnodes))
                self.assertEqual(['Y:1'] if options.ticer else ['Y:1', 'Y:2'], list(dspf.nets['Y'].subnodes))
                tied_node = 'Y:1' if options.ticer else 'Y:2'
                self.assertEqual({('A', 'M2:G'), ('VSS', 'M1:S'), ('VSS', 'M1:B'), ('VSS', 'M2:S'),
                                  (tied_node, 'M1:D'), (tied_node, 'M2:D')}, ties(dspf))
                self.assertEqual(unreduced.nets['VSS'].resistors, dspf.nets['VSS'].resistors)
                self.assertEqual([], dspf.nets['W'].resistors + dspf.nets['W'].capacitors)
                self.assertEqual(expected_resistances.keys(), resistances(dspf).keys())
                for nodes, resistance in expected_resistances.items():
                    self.assertEqual(approx(resistance, rel=1e-12), resistances(dspf)[nodes], nodes)

    def test_reduction_keeps_the_capacitances_between_the_nets(self):
        # NOTE: TICER moves the capacitances of A.n1 and Y.n1, also the coupling between them,
        #       onto the nodes of their nets, which keeps the capacitance between each pair of nets,
        #       the capacitor-only pass replaces the floating net F by its series capacitance between A and Y
        #       (4 fF and 12 fF: 3 fF), which removes its block and changes the totals of A and Y,
        #       --reduce floating as well, without TICER
        unreduced = self.reduction_circuit().dspf(self.REDUCTION_NET_BY_NODE)
        self.assertEqual(['A', 'F', 'VSS', 'W', 'Y'], list(unreduced.nets))
        for options in (ReductionOptions(), ReductionOptions(ticer=False)):
            with self.subTest(options=options):
                dspf = self.reduction_circuit().dspf(self.REDUCTION_NET_BY_NODE, reduction_options=options)
                self.assertNotIn('F', dspf.nets)
                self.assertEqual({frozenset(('A', 'Y')): approx(2e-15 + 3e-15),
                                  frozenset(('A', 'VSS')): approx(1e-15),
                                  frozenset(('Y', 'VSS')): approx(3e-15)}, dspf.capacitance_by_nets())
                self.assertEqual(approx(6e-15), dspf.nets['A'].total_capacitance)
                self.assertEqual(approx(8e-15), dspf.nets['Y'].total_capacitance)
                self.assertEqual(approx(4e-15), dspf.nets['VSS'].total_capacitance)
                # NOTE: a capacitor to the ground net in the block of the other net, as without reduction
                self.assertEqual([], dspf.nets['VSS'].capacitors)

    def test_reduction_keeps_the_locations_of_the_nodes_it_keeps(self):
        # NOTE: Y.n1 is Y:1 without reduction, TICER eliminates it, so Y.n3 is Y:1 then, at its location
        locations = NodeLocations(by_node_name={'Y.n1': DSPFLocation(1.0, 1.5), 'Y.n3': DSPFLocation(3.0, 3.5)},
                                  by_device_terminal={})
        unreduced = self.reduction_circuit().dspf(self.REDUCTION_NET_BY_NODE, locations)
        self.assertEqual({'Y:1': [1.0, 1.5], 'Y:2': [3.0, 3.5]}, unreduced.nets['Y'].subnodes)
        dspf = self.reduction_circuit().dspf(self.REDUCTION_NET_BY_NODE, locations,
                                             reduction_options=ReductionOptions())
        self.assertEqual({'Y:1': [3.0, 3.5]}, dspf.nets['Y'].subnodes)
        self.assertEqual({'M1:D', 'M2:D'}, {pin for node, pin in ties(dspf) if node == 'Y:1'})

    def test_reduction_ties_the_capacitor_only_nodes_it_keeps_to_the_ground_net(self):
        # NOTE: the floating net F, merged into one node, has two capacitors, more than the limit of 1 here:
        #       the reduction keeps it, at the location of its node it is merged into, tied to the ground net
        #       in its block, as the SPICE netlist's reduction ties it to ground (0)
        locations = NodeLocations(by_node_name={'F.n1': DSPFLocation(5.0, 6.0), 'F.n2': DSPFLocation(7.0, 8.0)},
                                  by_device_terminal={})
        dspf = self.reduction_circuit().dspf(self.REDUCTION_NET_BY_NODE, locations,
                                             reduction_options=ReductionOptions(floating_max_degree=1))
        net = dspf.nets['F']
        self.assertEqual({'F:1': [5.0, 6.0]}, net.subnodes)
        self.assertEqual([('Rtie_7', 'F:1', 'VSS', TIE_RESISTANCE)],
                         [(r.name, r.node_a, r.node_b, r.value) for r in net.resistors])
        self.assertEqual(approx(16e-15), net.total_capacitance)
        self.assertEqual(approx(2e-15), dspf.capacitance_by_nets()[frozenset(('A', 'Y'))])

    def test_reduction_keeps_the_elements_it_does_not_reduce(self):
        # NOTE: the boundary of the resistances the SPICE netlist's reduction reduces (> 0): 0 Ω stays as it is,
        #       so do its nodes, which TICER would otherwise eliminate (A.n1), the resistor beside it is reduced
        rc = RCNetlist(port_names=['A', 'VSS'])
        rc.mos('M1', d='VSS', g='A.n2', s='VSS', b='VSS')
        rc.element('Rext_1', 'A', 'A.n1', 10.0)
        rc.element('Rext_2', 'A.n1', 'A.n2', 0.0)
        rc.element('Cext_1', 'A.n1', 'VSS', 1e-15)
        dspf = rc.dspf({'A': 'A', 'A.n1': 'A', 'A.n2': 'A'}, reduction_options=ReductionOptions())
        self.assertEqual(['A:1'], list(dspf.nets['A'].subnodes))
        self.assertEqual([('Rred_1', 'A', 'A:1', 10.0), ('Rext_2', 'A:1', 'M1:G', 0.0)],
                         [(r.name, r.node_a, r.node_b, r.value) for r in dspf.nets['A'].resistors])

    def test_reduction_of_nodes_of_the_same_name(self):
        # NOTE: the reduction, as SPICE, would short nodes whose names differ in case only,
        #       also nodes of no port, e.g. of a resistor network
        rc = RCNetlist(port_names=['A', 'VSS'])
        rc.element('Rext_1', 'A', 'n1', 10.0)
        rc.element('Rext_2', 'N1', 'VSS', 10.0)
        with self.assertRaises(DSPFNetlistError) as context:
            rc.dspf_netlist({}, reduction_options=ReductionOptions())
        self.assertEqual('The nodes N1 and n1 would be one node of the reduction, as SPICE ignores the case of names',
                         str(context.exception))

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
