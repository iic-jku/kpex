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
The DSPF netlist (see dspf_writer.py) of the RC netlist of the 2.5D engine, optionally reduced
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from enum import Enum
import math
from typing import *

import klayout.db as kdb

from .capacitance_distributor import NodeSite
from .extraction_results import (
    DeviceTerminalKey, ExtractionSummary, node_names_by_network, renumbered_device_terminals,
)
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
from ..netlist.rc_network import RCNetwork
from ..netlist.rc_reduction import GROUND_NODE_NAME, TIE_RESISTANCE, ReductionOptions, reduce_network
from ..netlist.spice_rc_netlist import REDUCED_CAPACITOR_PREFIX, REDUCED_RESISTOR_PREFIX, TIE_PREFIX, unused_names
from ..netlist.spice_syntax import GROUND_NODE_NAMES
from ..types import Label, NetName

import kpex_protobuf.kpex.r.r_network_pb2 as r_network_pb2


# NOTE: ties the pin of a device instance to its node where the node can't be the pin's,
#       as it is a pin of the subcircuit, or other instance pins are on it too,
#       not 0 Ω, which a simulator can't solve for (as LABEL_TIE_RESISTANCE)
INSTANCE_PIN_TIE_RESISTANCE = 1e-3  # Ω


class DSPFNetlistError(Exception):
    pass


def is_spice_ground(node_name: NetName) -> bool:
    """
    Whether SPICE reads the node as ground, also in a subcircuit (e.g. 0, gnd, see GROUND_NODE_NAMES)
    """
    return node_name.casefold() in GROUND_NODE_NAMES


class ParasiticKind(Enum):
    """
    The kind of a parasitic element, its value the prefix of its SPICE name
    """
    CAPACITOR = 'C'
    RESISTOR = 'R'


@dataclass(frozen=True)
class ParasiticElement:
    """
    A resistor or capacitor of the RC netlist, between two of its nodes
    """
    kind: ParasiticKind
    name: str  # NOTE: the SPICE name, with the prefix of its kind, as a DSPF identifier (see dspf_name)
    node_a: NetName
    node_b: NetName
    value: float  # Ω or F

    @classmethod
    def from_device(cls, device: kdb.Device) -> ParasiticElement:
        match device.device_class().name:
            case parasitic_device_classes.PARASITIC_CAPACITOR_CLASS_NAME:
                kind, value = ParasiticKind.CAPACITOR, device.parameter('C')
            case parasitic_device_classes.PARASITIC_RESISTOR_CLASS_NAME:
                kind, value = ParasiticKind.RESISTOR, device.parameter('R')
            case class_name:
                raise NotImplementedError(f"DSPF netlist: unsupported parasitic device class {class_name!r}")
        return cls(kind=kind,
                   name=f"{kind.value}{dspf_name(device.expanded_name())}",
                   node_a=device.net_for_terminal(0).expanded_name(),
                   node_b=device.net_for_terminal(1).expanded_name(),
                   value=value)

    @property
    def is_reducible(self) -> bool:
        """
        A resistance > 0 or a capacitance ≥ 0, as the plain R and C elements 'netlist reduce' reduces
        (see spice_rc_netlist.py)
        """
        if not math.isfinite(self.value):
            return False
        match self.kind:
            case ParasiticKind.RESISTOR:
                return self.value > 0.0
            case ParasiticKind.CAPACITOR:
                return self.value >= 0.0
            case _:
                raise NotImplementedError(f"DSPF netlist: unsupported parasitic kind {self.kind!r}")


@dataclass(frozen=True)
class ReducedParasitics:
    """
    The resistors and capacitors of a reduced network (see reduced_parasitics)
    """
    elements: List[ParasiticElement]
    tied_node_names: List[NetName]
    """the capacitor-only nodes the reduction kept, which it ties to ground (see TIE_RESISTANCE)"""


def reduced_parasitics(elements: Sequence[ParasiticElement],
                       external_node_names: Iterable[NetName],
                       reserved_names: Iterable[str],
                       options: ReductionOptions) -> ReducedParasitics:
    """
    The resistors and capacitors of a circuit, reduced as one network with the passes of 'netlist reduce',
    as the SPICE netlist's reduction does, which never eliminate the external nodes (see rc_reduction.py),
    nor the nodes SPICE reads as ground (see is_spice_ground).

    Each node left stays in its net: resistors connect nodes of one net only,
    and the passes add resistors only between nodes that were connected by resistors.
    TICER moves the capacitances of a node it eliminates, also those to other nets, onto the nodes of its net,
    in proportion to their conductances to it. That leaves the capacitance and conductance sums of the nodes
    of the other nets as they are, so each net is reduced as it would be on its own, with the other nets fixed.
    The capacitor-only pass replaces a floating node by the series capacitances between its neighbours,
    which may be of other nets, so it needs the nodes of all nets in one network.

    :param elements: other than the reducible ones (see ParasiticElement.is_reducible) stay as they are,
                     their nodes are kept, as 'netlist reduce' does
    :param external_node_names: the nodes to keep, e.g. the pins and the nodes of the device terminals
    :param reserved_names: of the other elements of the circuit (e.g. the device instances),
                           which the names of the reduced elements skip, as SPICE ignores their case
    :return: the elements of the reduced network, named after their kind (e.g. Cred_1, Rred_1),
             in the order of their nodes' names, followed by those that stay as they are
    :raises DSPFNetlistError: if two nodes have the same name but for case, which the reduction,
                              as SPICE, would short
    """
    external_names = list(external_node_names)
    node_name_by_key: Dict[str, NetName] = {}
    for name in sorted({*external_names, *(n for e in elements for n in (e.node_a, e.node_b))}):
        other = node_name_by_key.setdefault(RCNetwork.name_key(name), name)
        if other != name:
            raise DSPFNetlistError(f"The nodes {other} and {name} would be one node of the reduction, "
                                   f"as SPICE ignores the case of names")

    network = RCNetwork()
    kept_elements: List[ParasiticElement] = []
    protected_node_names: List[NetName] = [*external_names, *GROUND_NODE_NAMES]
    for element in elements:
        if not element.is_reducible:
            kept_elements.append(element)
            protected_node_names.extend((element.node_a, element.node_b))
            continue
        node_a, node_b = network.node(element.node_a), network.node(element.node_b)
        match element.kind:
            case ParasiticKind.CAPACITOR:
                network.add(node_a, node_b, capacitance=element.value)
            case ParasiticKind.RESISTOR:
                network.add(node_a, node_b, conductance=1.0 / element.value)
            case _:
                raise NotImplementedError(f"DSPF netlist: unsupported parasitic kind {element.kind!r}")
    for name in protected_node_names:
        node = network.find_node(name)
        if node is not None:
            network.protect(node)

    reduce_network(network, options)

    taken_names = [*reserved_names, *(element.name for element in kept_elements)]
    capacitor_names = unused_names(REDUCED_CAPACITOR_PREFIX, taken_names)
    resistor_names = unused_names(REDUCED_RESISTOR_PREFIX, taken_names)
    capacitors: List[ParasiticElement] = []
    resistors: List[ParasiticElement] = []
    for node1, node2, branch in network.edges_by_name():
        name1, name2 = network.name(node1), network.name(node2)
        if branch.capacitance != 0.0:
            capacitors.append(ParasiticElement(kind=ParasiticKind.CAPACITOR, name=next(capacitor_names),
                                               node_a=name1, node_b=name2, value=branch.capacitance))
        if branch.conductance != 0.0:
            resistors.append(ParasiticElement(kind=ParasiticKind.RESISTOR, name=next(resistor_names),
                                              node_a=name1, node_b=name2, value=1.0 / branch.conductance))
    tied_nodes = sorted(network.tied_nodes(), key=network.sort_key)
    return ReducedParasitics(elements=[*capacitors, *resistors, *kept_elements],
                             tied_node_names=[network.name(node) for node in tied_nodes])


@dataclass
class NodeLocations:
    """
    The locations of the nodes of the resistor networks (in µm)
    """
    by_node_name: Dict[NetName, DSPFLocation]
    by_device_terminal: Dict[DeviceTerminalKey, DSPFLocation]

    @classmethod
    def from_networks(cls, networks: Sequence[r_network_pb2.RNetwork], database_unit_um: float,
                      circuit_net_names: Collection[NetName],
                      port_labels_by_net: Mapping[NetName, Sequence[Label]]) -> NodeLocations:
        """
        :param database_unit_um: of the locations of the nodes (the DBU of the extraction)
        :param circuit_net_names: see node_names_by_network
        :param port_labels_by_net: see label_port_names

        NOTE: a node of the netlist that is several nodes of the resistor network (e.g. the ports of a device terminal)
              is at its pin if it has one, otherwise at its first node by name
        """
        K = r_network_pb2.RNode.Kind

        def location(node: r_network_pb2.RNode) -> Optional[DSPFLocation]:
            site = NodeSite.from_node(node, node_name='')
            return None if site is None else DSPFLocation(site.x * database_unit_um, site.y * database_unit_um)

        by_node_name: Dict[NetName, DSPFLocation] = {}
        by_device_terminal: Dict[DeviceTerminalKey, DSPFLocation] = {}
        names_by_net = node_names_by_network(networks, circuit_net_names, port_labels_by_net)
        for network in networks:
            names = names_by_net[network.net_name]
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

    def with_device_ids(self, device_ids: Mapping[int, int]) -> NodeLocations:
        """
        :param device_ids: see renumbered_device_terminals
        :return: the locations with the device terminals of the new IDs
        """
        return replace(self, by_device_terminal=renumbered_device_terminals(self.by_device_terminal, device_ids))


def dspf_netlist(rc_netlist: kdb.Netlist,
                 top_cell_name: str,
                 summary: ExtractionSummary,
                 node_locations: NodeLocations,
                 device_models: DeviceModels,
                 ground_net_name: NetName,
                 program: str,
                 program_version: str,
                 reduction_options: Optional[ReductionOptions] = None) -> DSPFNetlist:
    """
    The RC netlist of the 2.5D engine with the nodes of each net in its block:
    the pins of the subcircuit, the pins of the device instances (<instance>:<terminal>)
    and the other nodes (<net>:<index>), with the resistors and capacitors of the RC netlist.

    A node that only one instance pin is on becomes that pin, other instance pins are tied to their node.
    A node SPICE reads as ground (see is_spice_ground) keeps its name, as in the SPICE netlist, a ground net
    if it is no pin, its instance pins tied to it. A net without resistor network (e.g. of --mode C or CC)
    is a single node, the net of the expanded netlist, with the ports of its labels tied to it, if it has several
    (see summarize_networks). A capacitor between two nets is in the block of one of them,
    but a ground net, as written once. The tie resistors are named Rtie_<n>, skipping the names of the other
    elements, as SPICE ignores their case.

    With reduction options, the resistors and capacitors are reduced as those of the SPICE netlist are
    (see reduced_parasitics), keeping the nodes of the pins, of the device terminals, of the ground net
    and those SPICE reads as ground, before the instance pins are tied to them. The nodes left keep their nets
    and locations, a net all of whose nodes are eliminated (e.g. floating metal) has no block. The capacitor-only nodes
    the reduction keeps are tied to the ground net where the subcircuit connects it (a pin, or a node SPICE reads
    as ground), else to SPICE ground (0), as the SPICE netlist ties them, in the block of their net.

    :param rc_netlist: as expanded (see RCX25NetlistExpander), with the device names as written (e.g. of the schematic)
    :param summary: of the extraction, with the net of each node of the resistor networks
    :param ground_net_name: the net the capacitances to the substrate are on
    :param reduction_options: the passes of 'netlist reduce', None for no reduction
    """
    top_circuit: kdb.Circuit = rc_netlist.circuit_by_name(top_cell_name)

    def net_of_node(node_name: NetName) -> NetName:
        return summary.net_by_node.get(node_name, node_name)

    def is_parasitic(device: kdb.Device) -> bool:
        return device.device_class().name in parasitic_device_classes.PARASITIC_DEVICE_CLASS_NAMES

    parasitics: List[ParasiticElement] = []
    instance_lines: List[str] = []
    instance_element_names: List[str] = []
    instance_pins_by_node: Dict[NetName, List[DSPFInstancePin]] = defaultdict(list)
    for device in top_circuit.each_device():
        device_class: kdb.DeviceClass = device.device_class()
        if is_parasitic(device):
            parasitics.append(ParasiticElement.from_device(device))
            continue
        mapping = device_models.mapping_by_lvs_device_class_name.get(device_class.name, None)
        if mapping is None:
            raise DSPFNetlistError(f"No device model mapping for the LVS device class {device_class.name} "
                                   f"of the device {device.expanded_name()}, whose pins DSPF names by its model")
        device_name = dspf_name(device.expanded_name())
        # NOTE: a subcircuit call X<name> is the instance <name>
        instance_name = device_name if mapping.spice_prefix.upper() == 'X' else f"{mapping.spice_prefix}{device_name}"
        instance_element_names.append(f"{mapping.spice_prefix}{device_name}")  # NOTE: as mapped_device_line names it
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

    # NOTE: the nodes the elements of the netlist but the parasitics are on, which the reduction keeps
    external_node_names = {net.expanded_name() for net in top_circuit.each_net()
                           if net.pin_count() > 0
                           or any(not is_parasitic(terminal.device()) for terminal in net.each_terminal())}
    tied_node_names: List[NetName] = []
    if reduction_options is not None:
        reduced = reduced_parasitics(parasitics, external_node_names={*external_node_names, ground_net_name},
                                     reserved_names=instance_element_names, options=reduction_options)
        parasitics, tied_node_names = reduced.elements, reduced.tied_node_names

    # NOTE: without the nets that connect nothing, e.g. FC_GND
    element_node_names = {node for element in parasitics for node in (element.node_a, element.node_b)}
    nodes = sorted((net for net in top_circuit.each_net()
                    if net.expanded_name() in external_node_names or net.expanded_name() in element_node_names),
                   key=lambda net: net.expanded_name())
    name_by_node: Dict[NetName, str] = {}
    tied_pins: List[Tuple[DSPFInstancePin, NetName]] = []
    subnode_names_by_net: Dict[NetName, List[NetName]] = defaultdict(list)
    spice_ground_node_names: List[NetName] = []
    connected_node_names: Set[NetName] = set()  # NOTE: the pins and the nodes SPICE reads as ground
    for node in nodes:
        node_name = node.expanded_name()
        instance_pins = instance_pins_by_node.get(node_name, [])
        dspf_net(net_of_node(node_name)).instance_pins.extend(instance_pins)
        if node.pin_count() > 0:
            name_by_node[node_name] = dspf_name(node_name)
            dspf_net(net_of_node(node_name)).pins.append(
                DSPFPin(name=name_by_node[node_name], location=node_locations.by_node_name.get(node_name, None)))
            tied_pins.extend((pin, node_name) for pin in instance_pins)
            connected_node_names.add(node_name)
        elif is_spice_ground(node_name):
            name_by_node[node_name] = dspf_name(node_name)
            spice_ground_node_names.append(node_name)
            tied_pins.extend((pin, node_name) for pin in instance_pins)
            connected_node_names.add(node_name)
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

    ground_net_names = {ground_net_name, *(net_of_node(node_name) for node_name in spice_ground_node_names)}

    def block_net(net_a: NetName, net_b: NetName) -> NetName:
        if net_a == net_b or net_b in ground_net_names:
            return net_a
        if net_a in ground_net_names:
            return net_b
        return min(net_a, net_b, key=lambda n: net_order[n])

    for parasitic in parasitics:
        net_a, net_b = net_of_node(parasitic.node_a), net_of_node(parasitic.node_b)
        block = dspf_net(block_net(net_a, net_b))
        element = DSPFElement(name=parasitic.name,
                              node_a=name_by_node[parasitic.node_a], node_b=name_by_node[parasitic.node_b],
                              value=parasitic.value)
        match parasitic.kind:
            case ParasiticKind.CAPACITOR:
                block.capacitors.append(element)
                dspf_net(net_a).total_capacitance += parasitic.value
                if net_b != net_a:
                    dspf_net(net_b).total_capacitance += parasitic.value
            case ParasiticKind.RESISTOR:
                block.resistors.append(element)
            case _:
                raise NotImplementedError(f"DSPF netlist: unsupported parasitic kind {parasitic.kind!r}")

    tie_names = unused_names(TIE_PREFIX, [*instance_element_names, *(parasitic.name for parasitic in parasitics)])
    for pin, node_name in tied_pins:
        dspf_net(net_of_node(node_name)).resistors.append(DSPFElement(
            name=next(tie_names), node_a=name_by_node[node_name], node_b=pin.node_name,
            value=INSTANCE_PIN_TIE_RESISTANCE))
    # NOTE: not to a ground net the subcircuit doesn't connect, which would leave the tied node floating
    #       (e.g. a ground net of capacitors only, or of no node)
    tie_node = name_by_node[ground_net_name] if ground_net_name in connected_node_names else GROUND_NODE_NAME
    for node_name in tied_node_names:
        dspf_net(net_of_node(node_name)).resistors.append(DSPFElement(
            name=next(tie_names), node_a=name_by_node[node_name], node_b=tie_node, value=TIE_RESISTANCE))
    ground_nets = [dspf_name(ground_net_name), *(name_by_node[name] for name in spice_ground_node_names),
                   *([tie_node] if tied_node_names else [])]

    ports: List[str] = []
    for pin in top_circuit.each_pin():
        net = top_circuit.net_for_pin(pin.id())
        ports.append(name_by_node[net.expanded_name()] if net is not None else dspf_name(pin.name()))

    return DSPFNetlist(design=top_cell_name,
                       program=program,
                       program_version=program_version,
                       subcircuit_name=dspf_name(top_cell_name),
                       ports=ports,
                       ground_nets=list(dict.fromkeys(ground_nets)),
                       nets=sorted(nets_by_name.values(), key=lambda net: (net.name.casefold(), net.name)),
                       instance_lines=instance_lines)
