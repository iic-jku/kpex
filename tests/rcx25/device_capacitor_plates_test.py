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

import allure
from typing import *
import unittest

import klayout.db as kdb

from kpex.klayout.connectivity_snapshot import export_connectivity_snapshot
from kpex.klayout.lvsdb_extractor import DEVICE_CAPACITOR_PLATE_PROPERTY
from kpex.rcx25.c.device_capacitor_plates import DeviceCapacitorPlates
from kpex.schematic_names import SchematicNames
from kpex_protobuf.kpex.connectivity.connectivity_snapshot_pb2 import ExtractionConnectivity


def snapshot_of_chip() -> ExtractionConnectivity:
    """
    A MOM cap between the nets A and B, a VPP cap between D and E, its bulk on the substrate (SUB),
    and an nmos between A and C
    """
    netlist = kdb.Netlist()
    circuit = kdb.Circuit()
    circuit.name = 'chip'
    netlist.add(circuit)
    nets = {name: circuit.create_net(name) for name in ('A', 'B', 'C', 'D', 'E', 'SUB')}
    for device_class, class_name, device_name, terminal_nets in (
            (kdb.DeviceClassCapacitor(), 'mom', 'C1', {'A': 'A', 'B': 'B'}),
            (kdb.DeviceClassCapacitorWithBulk(), 'vpp', 'C2', {'A': 'D', 'B': 'E', 'W': 'SUB'}),
            (kdb.DeviceClassMOS4Transistor(), 'nmos', 'M1', {'D': 'A', 'S': 'C'})):
        device_class.name = class_name
        netlist.add(device_class)
        device = circuit.create_device(device_class, device_name)
        for terminal, net_name in terminal_nets.items():
            device.connect_terminal(terminal, nets[net_name])
    return export_connectivity_snapshot(netlist=netlist, top_cell_name='chip', substrate_net_name='SUB',
                                        labels_by_net_name={}, port_labels_by_net_name={},
                                        schematic_names=SchematicNames(), kpex_version='0.0.0')


def plates_of(*device_class_names: str) -> DeviceCapacitorPlates:
    """
    The plates of the devices of these classes
    """
    return DeviceCapacitorPlates.from_snapshot(snapshot_of_chip(), device_class_names=set(device_class_names))


def properties(net: str, plate: bool) -> Dict[str, Any]:
    return {'net': net, DEVICE_CAPACITOR_PLATE_PROPERTY: True} if plate else {'net': net}


def shape(net: str, plate: bool) -> kdb.PolygonWithProperties:
    return kdb.PolygonWithProperties(kdb.Polygon(kdb.Box(0, 0, 100, 100)), properties(net, plate))


def edge(net: str, plate: bool) -> kdb.EdgeWithProperties:
    return kdb.EdgeWithProperties(kdb.Edge(0, 0, 100, 0), properties(net, plate))


@allure.parent_suite("Unit Tests")
@allure.tag("RCX25", "Capacitance", "Device Capacitor Plates")
class Test(unittest.TestCase):
    def test_terminal_nets_of_the_capacitor_devices(self):
        self.assertEqual({frozenset(('A', 'B'))}, plates_of('mom').terminal_net_pairs)

    def test_shared_and_unconnected_terminals_create_no_extra_pairs(self):
        snapshot = snapshot_of_chip()
        top = snapshot.circuits[0]
        device = next(d for d in top.devices if d.name == 'C2')
        device.terminal_net_ids[2] = device.terminal_net_ids[0]
        # Only the selected circuit counts. Its device and net IDs can occur in other circuits too.
        other = snapshot.circuits.add()
        other.CopyFrom(top)
        other.id, other.name = 2, 'sub'
        other.nets[0].name = 'other'
        snapshot.circuits.reverse()
        plates = DeviceCapacitorPlates.from_snapshot(snapshot, {'vpp', 'nmos'})
        self.assertEqual({frozenset(('D', 'E')), frozenset(('A', 'C'))}, plates.terminal_net_pairs)

    def test_substrate_terminal_pairs_the_nets_with_the_substrate(self):
        self.assertEqual({frozenset(('D', 'E')), frozenset(('D', 'SUB')), frozenset(('E', 'SUB'))},
                         plates_of('vpp').terminal_net_pairs)

    def test_plates_of_a_device(self):
        plates = plates_of('mom', 'vpp')
        self.assertTrue(plates.are_plates_of_a_device(shape('A', plate=True), 'A', shape('B', plate=True), 'B'))
        # e.g. a wire of the net B, outside of the device
        self.assertFalse(plates.are_plates_of_a_device(shape('A', plate=True), 'A', shape('B', plate=False), 'B'))
        # e.g. a wire of the net C across the device, on its plate layers too
        self.assertFalse(plates.are_plates_of_a_device(shape('A', plate=True), 'A', shape('C', plate=True), 'C'))
        # the substrate below a device with a terminal on it, e.g. a VPP cap, whose model has their capacitance
        self.assertTrue(plates.are_plates_of_a_device(shape('SUB', plate=True), 'SUB',
                                                      shape('D', plate=True), 'D'))
        # but not below a device without one, e.g. a MOM cap
        self.assertFalse(plates.are_plates_of_a_device(shape('SUB', plate=True), 'SUB',
                                                       shape('A', plate=True), 'A'))

    def test_plate_edge_of_a_device(self):
        plates = plates_of('mom')
        # e.g. the edge of the top plate of a MIM cap, to the bottom plate around it, which isn't a plate there
        self.assertTrue(plates.is_plate_edge_of_a_device(edge('A', plate=True), 'A', 'B'))
        # e.g. the edge of a wire of the net A, outside of the device
        self.assertFalse(plates.is_plate_edge_of_a_device(edge('A', plate=False), 'A', 'B'))
        # e.g. to a wire of the net C across the device
        self.assertFalse(plates.is_plate_edge_of_a_device(edge('A', plate=True), 'A', 'C'))
