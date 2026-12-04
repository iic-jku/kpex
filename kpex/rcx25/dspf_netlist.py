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

"""
The DSPF netlist (see dspf_writer.py) of the RC netlist of the 2.5D engine
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import *

import klayout.db as kdb

from .capacitance_distributor import NodeSite
from .extraction_results import DeviceTerminalKey, ExtractionResults, ExtractionSummary, NetworkNodeNames
from ..device_models import DeviceModels
from ..klayout.netlist_printer import mapped_device_line
from ..klayout import parasitic_device_classes
from ..netlist.dspf_writer import (
    DSPFElement,
    DSPFInstancePin,
    DSPFLocation,
    DSPFNet,
    DSPFNetlist,
    DSPFPin,
    DSPFSubnode,
    dspf_name,
    instance_pin_name,
    subnode_name,
)
from ..types import NetName

import kpex_protobuf.kpex.r.r_network_pb2 as r_network_pb2


# NOTE: ties the pin of a device instance to its node where the node can't be the pin's,
#       as it is a pin of the subcircuit, or other instance pins are on it too,
#       not 0 Ω, which a simulator can't solve for (as LABEL_TIE_RESISTANCE)
INSTANCE_PIN_TIE_RESISTANCE = 1e-3  # Ω


class DSPFNetlistError(Exception):
    pass


@dataclass
class NodeLocations:
    """
    The locations of the nodes of the resistor networks (in µm)
    """
    by_node_name: Dict[NetName, DSPFLocation]
    by_device_terminal: Dict[DeviceTerminalKey, DSPFLocation]

    @classmethod
    def from_extraction_results(cls, extraction_results: ExtractionResults, dbu: float) -> NodeLocations:
        """
        NOTE: a node of the netlist that is several nodes of the resistor network (e.g. the ports of a device terminal)
              is at its pin if it has one, otherwise at its first node by name
        """
        K = r_network_pb2.RNode.Kind

        def location(node: r_network_pb2.RNode) -> Optional[DSPFLocation]:
            site = NodeSite.from_node(node, node_name='')
            return None if site is None else DSPFLocation(site.x * dbu, site.y * dbu)

        by_node_name: Dict[NetName, DSPFLocation] = {}
        by_device_terminal: Dict[DeviceTerminalKey, DSPFLocation] = {}
        for results in extraction_results.cell_extraction_results.values():
            port_names_by_net = results.label_port_names()
            for network in results.r_extraction_result.networks:
                names = NetworkNodeNames.from_network(network, port_names_by_net.get(network.net_name, {}))
                nodes_by_id = {node.node_id: node for node in network.nodes}
                for node in sorted(network.nodes,
                                   key=lambda n: (n.node_kind not in (K.KIND_PIN, K.KIND_EXCLUSION_PORT),
                                                  n.node_name)):
                    node_location = location(node)
                    if node_location is not None:
                        by_node_name.setdefault(names.by_node_id[node.node_id], node_location)
                for key, node_ids in names.terminal_node_ids.items():
                    node_location = location(nodes_by_id[node_ids[0]])
                    if node_location is not None:
                        by_device_terminal[key] = node_location
        return cls(by_node_name=by_node_name, by_device_terminal=by_device_terminal)


def dspf_netlist(rc_netlist: kdb.Netlist,
                 top_cell_name: str,
                 summary: ExtractionSummary,
                 node_locations: NodeLocations,
                 device_models: DeviceModels,
                 ground_net_name: NetName,
                 program: str,
                 program_version: str) -> DSPFNetlist:
    """
    The RC netlist of the 2.5D engine with the nodes of each net in its block:
    the pins of the subcircuit, the pins of the device instances (<instance>:<terminal>)
    and the other nodes (<net>:<index>), with the resistors and capacitors of the RC netlist.

    A node that only one instance pin is on becomes that pin, other instance pins are tied to their node.
    A net without resistor network (e.g. of --mode C or CC) is a single node, the net of the expanded netlist.
    A capacitor between two nets is in the block of one of them, but the ground net, as written once.

    :param rc_netlist: as expanded (see RCX25NetlistExpander), with the device names as written (e.g. of the schematic)
    :param summary: of the extraction, with the net of each node of the resistor networks
    :param ground_net_name: the net the capacitances to the substrate are on
    """
    top_circuit: kdb.Circuit = rc_netlist.circuit_by_name(top_cell_name)

    def net_of_node(node_name: NetName) -> NetName:
        return summary.net_by_node.get(node_name, node_name)

    parasitic_devices: List[kdb.Device] = []
    instance_lines: List[str] = []
    instance_pins_by_node: Dict[NetName, List[DSPFInstancePin]] = defaultdict(list)
    for device in top_circuit.each_device():
        device_class: kdb.DeviceClass = device.device_class()
        if device_class.name in parasitic_device_classes.PARASITIC_DEVICE_CLASS_NAMES:
            parasitic_devices.append(device)
            continue
        mapping = device_models.mapping_by_lvs_device_class_name.get(device_class.name, None)
        if mapping is None:
            raise DSPFNetlistError(f"No device model mapping for the LVS device class {device_class.name} "
                                   f"of the device {device.expanded_name()}, whose pins DSPF names by its model")
        device_name = dspf_name(device.expanded_name())
        # NOTE: a subcircuit call X<name> is the instance <name>
        instance_name = device_name if mapping.spice_prefix.upper() == 'X' else f"{mapping.spice_prefix}{device_name}"
        pin_by_terminal: Dict[str, DSPFInstancePin] = {}
        for terminal_name in mapping.terminal_names:
            terminal_id = device_class.terminal_id(terminal_name)
            net = device.net_for_terminal(terminal_id)
            if net is None:
                raise DSPFNetlistError(f"The terminal {terminal_name} of the device {device.expanded_name()} "
                                       f"is on no net")
            pin_name = dspf_name(terminal_name)
            pin = DSPFInstancePin(node_name=instance_pin_name(instance_name, pin_name),
                                  instance_name=instance_name,
                                  pin_name=pin_name,
                                  location=node_locations.by_device_terminal.get(
                                      DeviceTerminalKey(device.id(), terminal_id), None))
            pin_by_terminal[terminal_name] = pin
            instance_pins_by_node[net.expanded_name()].append(pin)
        instance_lines.append(mapped_device_line(
            device_models=device_models,
            device_model_mapping=mapping,
            device=device,
            device_name=device_name,
            terminal_node=lambda t: pin_by_terminal[t].node_name,
            model_name=mapping.model_name or device_class.name
        ))

    nets_by_name: Dict[NetName, DSPFNet] = {}

    def dspf_net(net_name: NetName) -> DSPFNet:
        if net_name not in nets_by_name:
            nets_by_name[net_name] = DSPFNet(name=dspf_name(net_name), total_capacitance=0.0)
        return nets_by_name[net_name]

    # NOTE: without the nets that connect nothing, e.g. FC_GND
    nodes = sorted((net for net in top_circuit.each_net() if net.pin_count() > 0 or net.terminal_count() > 0),
                   key=lambda net: net.expanded_name())
    name_by_node: Dict[NetName, str] = {}
    tied_pins: List[Tuple[DSPFInstancePin, NetName]] = []
    subnode_names_by_net: Dict[NetName, List[NetName]] = defaultdict(list)
    for node in nodes:
        node_name = node.expanded_name()
        instance_pins = instance_pins_by_node.get(node_name, [])
        dspf_net(net_of_node(node_name)).instance_pins.extend(instance_pins)
        if node.pin_count() > 0:
            name_by_node[node_name] = dspf_name(node_name)
            dspf_net(net_of_node(node_name)).pins.append(
                DSPFPin(name=name_by_node[node_name], location=node_locations.by_node_name.get(node_name, None)))
            tied_pins.extend((pin, node_name) for pin in instance_pins)
        elif len(instance_pins) == 1:
            name_by_node[node_name] = instance_pins[0].node_name
        else:
            subnode_names_by_net[net_of_node(node_name)].append(node_name)
            tied_pins.extend((pin, node_name) for pin in instance_pins)
    for net_name, node_names in subnode_names_by_net.items():
        for index, node_name in enumerate(node_names, start=1):
            name_by_node[node_name] = subnode_name(dspf_net(net_name).name, index)
            dspf_net(net_name).subnodes.append(
                DSPFSubnode(name=name_by_node[node_name], location=node_locations.by_node_name.get(node_name, None)))

    # NOTE: two nodes of the same name would be shorted, also if their names differ in case only,
    #       as SPICE ignores it (e.g. the nets VDD and vdd)
    node_by_name: Dict[str, str] = {}
    for node, name in (*name_by_node.items(), *((f"{pin.node_name} (tied to {node_name})", pin.node_name)
                                                for pin, node_name in tied_pins)):
        other = node_by_name.setdefault(name.casefold(), node)
        if other != node:
            raise DSPFNetlistError(f"The nodes {other} and {node} would both be {name} in the DSPF netlist")

    net_order = {net_name: index
                 for index, net_name in enumerate(sorted(nets_by_name,
                                                         key=lambda n: (nets_by_name[n].name.casefold(),
                                                                        nets_by_name[n].name)))}

    def block_net(net_a: NetName, net_b: NetName) -> NetName:
        if net_a == net_b or net_b == ground_net_name:
            return net_a
        if net_a == ground_net_name:
            return net_b
        return min(net_a, net_b, key=lambda n: net_order[n])

    for device in parasitic_devices:
        node_a = device.net_for_terminal(0).expanded_name()
        node_b = device.net_for_terminal(1).expanded_name()
        net_a, net_b = net_of_node(node_a), net_of_node(node_b)
        block = dspf_net(block_net(net_a, net_b))
        element_name = dspf_name(device.expanded_name())
        match device.device_class().name:
            case parasitic_device_classes.PARASITIC_CAPACITOR_CLASS_NAME:
                capacitance = device.parameter('C')
                block.capacitors.append(DSPFElement(name=f"C{element_name}",
                                                    node_a=name_by_node[node_a], node_b=name_by_node[node_b],
                                                    value=capacitance))
                dspf_net(net_a).total_capacitance += capacitance
                if net_b != net_a:
                    dspf_net(net_b).total_capacitance += capacitance
            case parasitic_device_classes.PARASITIC_RESISTOR_CLASS_NAME:
                block.resistors.append(DSPFElement(name=f"R{element_name}",
                                                   node_a=name_by_node[node_a], node_b=name_by_node[node_b],
                                                   value=device.parameter('R')))
            case class_name:
                raise NotImplementedError(f"DSPF netlist: unsupported parasitic device class {class_name!r}")

    for index, (pin, node_name) in enumerate(tied_pins, start=1):
        dspf_net(net_of_node(node_name)).resistors.append(DSPFElement(
            name=f"Rtie_{index}", node_a=name_by_node[node_name], node_b=pin.node_name,
            value=INSTANCE_PIN_TIE_RESISTANCE))

    ports: List[str] = []
    for pin in top_circuit.each_pin():
        net = top_circuit.net_for_pin(pin.id())
        ports.append(name_by_node[net.expanded_name()] if net is not None else dspf_name(pin.name()))

    return DSPFNetlist(design=top_cell_name,
                       program=program,
                       program_version=program_version,
                       subcircuit_name=dspf_name(top_cell_name),
                       ports=ports,
                       ground_nets=[dspf_name(ground_net_name)],
                       nets=sorted(nets_by_name.values(), key=lambda net: (net.name.casefold(), net.name)),
                       instance_lines=instance_lines)
