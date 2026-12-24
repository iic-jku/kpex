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

"""Electrical summaries of 2.5D resistor networks and node capacitances in fF.

Live extraction distributes capacitances using geometry. A saved result already
identifies their endpoints. Both use the same node names, ties and branch reductions.
"""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass, field, replace
from typing import (
    Collection, Dict, Final, Iterable, List, Mapping, NamedTuple, Optional, Sequence, Set, Tuple, TypeVar,
)

from ..log import debug
from ..netlist._names import unique_name
from ..types import Label, NetName
from ..util.disjoint_sets import DisjointSets

import kpex_protobuf.kpex.r.r_network_pb2 as r_network_pb2


class NetCoupleKey(NamedTuple):
    """
    A pair of nets or of nodes of the netlist, in the order of the names regardless of their case

    NOTE: a tuple, whose hash and equality need no Python code, as a large layout has millions of pairs in tables
    """
    net1: NetName
    net2: NetName

    def __repr__(self) -> str:
        return f"{self.net1}-{self.net2}"

    def name_order(self) -> Tuple[str, str]:
        """
        :return: what the order compares, for sorting many (see sorted_by_name)
        """
        return self.net1.casefold(), self.net2.casefold()

    # NOTE: all four, as the tuple has each of them, by the case of the names too
    def __lt__(self, other: NetCoupleKey) -> bool:
        return self.name_order() < other.name_order()

    def __le__(self, other: NetCoupleKey) -> bool:
        return self.name_order() <= other.name_order()

    def __gt__(self, other: NetCoupleKey) -> bool:
        return self.name_order() > other.name_order()

    def __ge__(self, other: NetCoupleKey) -> bool:
        return self.name_order() >= other.name_order()

    # NOTE: we norm net names alphabetically
    def normed(self) -> NetCoupleKey:
        if self.net1 < self.net2:
            return self
        else:
            return NetCoupleKey(self.net2, self.net1)


def sorted_by_name(table: Mapping[NetCoupleKey, float]) -> List[Tuple[NetCoupleKey, float]]:
    """
    :return: the items of the table in the order of their keys, which are folded once each, not per comparison
    """
    return sorted(table.items(), key=lambda item: item[0].name_order())


def parallel_resistance(r1: float, r2: float) -> float:
    if r1 == 0.0 or r2 == 0.0:
        return 0.0
    return r1 * r2 / (r1 + r2)


def add_resistance(resistance_table: Dict[NetCoupleKey, float],
                   key: NetCoupleKey,
                   resistance: float):
    # NOTE: resistances between the same pair of nodes are in parallel
    #       (unlike capacitances, they must not be summed up)
    if key in resistance_table:
        resistance_table[key] = parallel_resistance(resistance_table[key], resistance)
    else:
        resistance_table[key] = resistance


# NOTE: a capacitance between nodes of resistor networks below this goes to a larger one between the same parts
#       of the nets, to keep the netlist small (like the minimum of the fringe capacitances, but keeping the sum)
MIN_NODE_CAPACITANCE: Final[float] = 1e-3  # fF

# NOTE: capacitances nearer to each other than this are the same but for rounding, e.g. on symmetric nodes.
#       The areas of the distribution are differences of products of coordinates (see signed_area), whose rounding
#       is about 1e-8 of a small area far from the center of a large one
CAPACITANCE_ROUNDING: Final[float] = 1e-6  # relative


def lowest_up_to_rounding(capacitance: float) -> float:
    """
    :return: the lowest of the capacitances that are the same as this one but for rounding
    """
    return capacitance - CAPACITANCE_ROUNDING * abs(capacitance)


class _RisingCapacitances:
    """
    Of a sequence of capacitances, those larger than all before. The first one to reach a limit is always one of them
    """

    def __init__(self, capacitances: Iterable[float] = ()):
        self.indices: List[int] = []  # in the sequence
        self.values: List[float] = []
        for index, capacitance in enumerate(capacitances):
            self.add(index, capacitance)

    def add(self, index: int, capacitance: float):
        if not self.values or capacitance > self.values[-1]:
            self.indices.append(index)
            self.values.append(capacitance)

    @property
    def largest(self) -> float:
        return self.values[-1]

    def first_index_reaching(self, limit: float) -> Optional[int]:
        position = bisect_left(self.values, limit)
        return self.indices[position] if position < len(self.indices) else None


def first_index_of_largest(sequences: Sequence[_RisingCapacitances]) -> int:
    """
    :return: the index of the largest capacitance of all sequences, the first of those that are the same but for rounding
    """
    limit = lowest_up_to_rounding(max(sequence.largest for sequence in sequences))
    indices = [sequence.first_index_reaching(limit) for sequence in sequences]
    return min(index for index in indices if index is not None)


def merged_small_capacitances(capacitances: Dict[NetCoupleKey, float],
                              part_by_node: Dict[NetName, NetName],
                              min_capacitance: float) -> Dict[NetCoupleKey, float]:
    """
    Each capacitance below the minimum goes to a larger one between the same parts of the nets,
    preferably one on a node of it, so that the capacitance between each pair of parts stays the same,
    also on a part cut off from its net (see RNetwork).
    Rounding doesn't change where it goes: to the largest one on both of its nodes, and of those that are the same
    as this one but for rounding, to the first by name.

    :param part_by_node: a node that stands for the part of each node of the resistor networks,
                         which the other nets are a part of their own
    """
    items_by_nets: Dict[Tuple[NetName, NetName], List[Tuple[NetCoupleKey, float]]] = defaultdict(list)
    for item in sorted_by_name(capacitances):
        net1, net2 = item[0]
        part1, part2 = part_by_node.get(net1, net1), part_by_node.get(net2, net2)
        items_by_nets[(part1, part2) if part1 < part2 else (part2, part1)].append(item)

    limit = lowest_up_to_rounding(min_capacitance)
    merged: Dict[NetCoupleKey, float] = {}
    for items in items_by_nets.values():
        large = [item for item in items if item[1] >= limit]
        if not large:
            # NOTE: the largest one stays, if all are small
            large = [items[first_index_of_largest([_RisingCapacitances(value for _, value in items)])]]
        merged.update(large)
        if len(large) == len(items):
            continue
        # NOTE: by node, so that a small one finds the largest one on its nodes without comparing all large ones,
        #       which is quadratic in the size of the parts (e.g. the many nodes of a power net to the substrate)
        rising = _RisingCapacitances(value for _, value in large)
        rising_by_node: Dict[NetName, _RisingCapacitances] = defaultdict(_RisingCapacitances)
        for index, (key, value) in enumerate(large):
            for node in key:
                rising_by_node[node].add(index, value)
        for key, value in items:
            if key in merged:
                continue
            neighbors = [rising_by_node[node] for node in key if node in rising_by_node]
            merged[large[first_index_of_largest(neighbors or [rising])][0]] += value
    return merged


@dataclass(frozen=True, order=True)
class DeviceTerminalKey:
    device_id: int
    terminal_id: int


_Value = TypeVar('_Value')


def renumbered_device_terminals(values: Mapping[DeviceTerminalKey, _Value],
                                device_ids: Mapping[int, int]) -> Dict[DeviceTerminalKey, _Value]:
    """
    :param device_ids: the new ID of each device of the device terminals, e.g. in a netlist that numbers its devices
                       itself (see ConnectivityNetlist.device_ids)
    :return: the values by the device terminals of the new IDs
    """
    return {DeviceTerminalKey(device_ids[key.device_id], key.terminal_id): value for key, value in values.items()}


# NOTE: ties the port of a label to the node of another label it's on (#211 §11),
#       or a net of labels only to the node of its first label (see NetworkNodeNames.net_tie_node_id),
#       not 0 Ω, which a simulator can't solve for
LABEL_TIE_RESISTANCE: Final[float] = 1e-3  # Ω


@dataclass
class ExtractionSummary:
    capacitances: Dict[NetCoupleKey, float]
    resistances: Dict[NetCoupleKey, float]

    # node of the resistor network each device terminal connects to
    device_terminal_nodes: Dict[DeviceTerminalKey, NetName] = field(default_factory=dict)

    # the ports of each net of several labels, a node per label (#211 §11),
    # or with ports at exclusion markers, which are among them
    label_ports: Dict[NetName, List[NetName]] = field(default_factory=dict)

    # the ports of each net at exclusion markers, for a model that joins the pieces of the net
    exclusion_ports: Dict[NetName, List[NetName]] = field(default_factory=dict)

    # the net of each node of the resistor networks, which have the capacitances of their nets (#211 §8)
    net_by_node: Dict[NetName, NetName] = field(default_factory=dict)

    # the nodes that the model of an exclusion block joins, each list those of one model join (see RNetwork),
    # which the netlist has as separate nodes
    model_joins: List[List[NetName]] = field(default_factory=list)

    @classmethod
    def merged(cls, summaries: List[ExtractionSummary]) -> ExtractionSummary:
        merged_capacitances = defaultdict(float)
        merged_resistances: Dict[NetCoupleKey, float] = {}
        merged_device_terminal_nodes: Dict[DeviceTerminalKey, NetName] = {}
        merged_label_ports: Dict[NetName, List[NetName]] = {}
        merged_exclusion_ports: Dict[NetName, List[NetName]] = {}
        merged_net_by_node: Dict[NetName, NetName] = {}
        merged_model_joins: List[List[NetName]] = []
        for s in summaries:
            for couple_key, cap in s.capacitances.items():
                merged_capacitances[couple_key.normed()] += cap
            for couple_key, res in s.resistances.items():
                add_resistance(merged_resistances, couple_key.normed(), res)
            merged_device_terminal_nodes.update(s.device_terminal_nodes)
            merged_label_ports.update(s.label_ports)
            merged_exclusion_ports.update(s.exclusion_ports)
            merged_net_by_node.update(s.net_by_node)
            merged_model_joins.extend(s.model_joins)
        return ExtractionSummary(capacitances=merged_capacitances,
                                 resistances=merged_resistances,
                                 device_terminal_nodes=merged_device_terminal_nodes,
                                 label_ports=merged_label_ports,
                                 exclusion_ports=merged_exclusion_ports,
                                 net_by_node=merged_net_by_node,
                                 model_joins=merged_model_joins)

    def with_device_ids(self, device_ids: Mapping[int, int]) -> ExtractionSummary:
        """
        :param device_ids: see renumbered_device_terminals
        :return: the summary with the device terminals of the new IDs
        """
        return replace(self, device_terminal_nodes=renumbered_device_terminals(self.device_terminal_nodes, device_ids))


class ParasiticElements(NamedTuple):
    """
    The capacitances and the resistances of a summary in the order that every netlist has them in, that of their names
    """
    capacitances: List[Tuple[NetCoupleKey, float]]
    resistances: List[Tuple[NetCoupleKey, float]]

    @classmethod
    def of_summary(cls, summary: ExtractionSummary) -> ParasiticElements:
        return cls(sorted_by_name(summary.capacitances), sorted_by_name(summary.resistances))


@dataclass
class NetworkNodeNames:
    """
    The names of the netlist nodes of a resistor network
    """
    by_node_id: Dict[int, NetName]

    # the IDs of the nodes of each device terminal (its ports)
    terminal_node_ids: Dict[DeviceTerminalKey, List[int]]

    # the IDs of the nodes tied to the net, one per piece of the network if every node of the piece is a pin's,
    # so that none carries its name (e.g. a wire between the labels A and B of the net A,B)
    net_tie_node_ids: List[int] = field(default_factory=list)

    # whether only the substrate, a well or a tap joins pieces of the network to the net (see from_network)
    joined_by_substrate: bool = False

    @classmethod
    def from_network(cls,
                     network: r_network_pb2.RNetwork,
                     port_names: Dict[str, NetName],
                     taken_names: Set[NetName]) -> NetworkNodeNames:
        """
        Nodes that are one electrical node get one name: the ports of a device terminal,
        and nodes joined by an element without resistance (which a simulator can't solve for).

        :param port_names: the port name of each label, for a net of several labels
        :param taken_names: the names of the nets, the ports and the nodes of other networks, case-folded,
                            to which this adds the names of its nodes that are no ports (see node_names_by_network)
        """
        K = r_network_pb2.RNode.Kind

        pin_labels = {n.node_name for n in network.nodes if n.node_kind == K.KIND_PIN}

        def is_port(node: r_network_pb2.RNode) -> bool:
            return node.node_kind in (K.KIND_PIN, K.KIND_EXCLUSION_PORT)

        def default_name(node: r_network_pb2.RNode) -> NetName:
            if node.node_kind == K.KIND_EXCLUSION_PORT:
                return (port_names or {}).get(node.node_name, node.node_name)
            if node.node_kind == K.KIND_PIN:
                # NOTE: the pins of a net with one label are the node of the net,
                #       which is named after the label, unless other nets are too (e.g. vss$1, #211 §10),
                #       or it has ports at exclusion blocks as well, whose labels may be in its name
                if len(pin_labels) == 1 and node.node_name not in (port_names or {}):
                    return network.net_name
                # NOTE: if we have an electrical short between 2 pins A and B
                #       and a parasitic resistance between the two,
                #       KLayout will call the net of both pins "A,B"
                #       but we really want the pin as the node, a port of its own (#211 §11)
                return (port_names or {}).get(node.node_name, node.node_name)
            # NOTE: after its name, which only ports share within a network (see read_pex_result), so that no name
            #       joins parts of the network, with the network prefix, as the name is only unique per network
            #       (made unique among all, see node_names_by_network)
            return f"{network.net_name}.{node.node_name}"

        # NOTE: ordered by name, so that the names of the netlist nodes don't depend on the order of the nodes
        nodes = sorted(network.nodes, key=lambda n: n.node_name)

        terminal_node_ids: Dict[DeviceTerminalKey, List[int]] = defaultdict(list)
        for n in nodes:
            if n.node_kind == K.KIND_DEVICE_TERMINAL:
                key = DeviceTerminalKey(n.device_terminal.device_id, n.device_terminal.terminal_id)
                terminal_node_ids[key].append(n.node_id)

        # groups of nodes that are one electrical node (by node ID)
        electrical_nodes = DisjointSets(n.node_id for n in nodes)
        find = electrical_nodes.find

        for node_ids in terminal_node_ids.values():
            for node_id in node_ids[1:]:
                electrical_nodes.union(node_id, node_ids[0])
        for element in network.elements:
            if element.resistance == 0.0:
                electrical_nodes.union(element.node_a.node_id, element.node_b.node_id)

        groups: Dict[int, List[r_network_pb2.RNode]] = defaultdict(list)  # by root node ID
        for n in nodes:
            groups[find(n.node_id)].append(n)

        def has_pin(root: int) -> bool:
            return any(is_port(n) for n in groups[root])

        def group_name(root: int) -> NetName:
            pin_names = sorted({default_name(n) for n in groups[root] if is_port(n)})
            if network.net_name in pin_names:
                return network.net_name
            if pin_names:
                return pin_names[0]
            # NOTE: preferably the name of a device terminal's port
            ports = [n for n in groups[root] if n.node_kind == K.KIND_DEVICE_TERMINAL]
            return default_name((ports or groups[root])[0])

        name_by_root: Dict[int, NetName] = {root: group_name(root) for root in groups}

        # NOTE: a node that is no port can have the name of a net, a port or a node of another network
        #       (e.g. A.n3 of the pin A.n3 and the node n3 of the net A), which would join them,
        #       so it gets a number then, regardless of case, as SPICE reads names (see unique_name)
        for root in sorted((root for root in groups if not has_pin(root)), key=lambda r: (name_by_root[r], r)):
            name_by_root[root] = unique_name(name_by_root[root], taken_names)
            taken_names.add(name_by_root[root].casefold())

        # NOTE: one node carries the name of the net, so that what stays connected to the net
        #       (its capacitances, device terminals without a port, e.g. a MOS bulk) is on the resistor network:
        #       a pin of that name, otherwise the first device terminal, otherwise the first node (but a pin)
        #       or, if every node is a pin's, the first node is tied to the net (see summarize),
        #       rather than leaving the net off the resistor network
        net_tie_node_ids: List[int] = []

        def put_on_net(candidate_roots: List[int]):
            root = next((r for r in candidate_roots if not has_pin(r)), None)
            if root is not None:
                name_by_root[root] = network.net_name
            elif candidate_roots:
                # NOTE: a pin of the top cell rather than a port for a model, which a model may leave open
                net_tie_node_ids.append(next((root for root in candidate_roots
                                              if any(n.node_kind == K.KIND_PIN for n in groups[root])),
                                             candidate_roots[0]))

        candidate_roots = [find(terminal_node_ids[key][0]) for key in sorted(terminal_node_ids)] + \
                          [find(n.node_id) for n in nodes]

        # NOTE: the taps, the substrate and the wells joining pieces of the network are no conductors of it, they are
        #       ideal, like for the device terminals on them, so all that lands on them is one node, the net's.
        #       Each such piece gets one node on the net, by the rule above, among its nodes at the tap or on the well:
        #         - no resistor, as the resistance through the substrate is unknown, and any value would be made up
        #         - one node per piece, so no parallel path shunts the resistances within the piece
        #       The other pieces have no path to their net, which check_rc_netlist reports
        joined_by_substrate = False
        if network.substrate_joined_node_ids:
            pieces = DisjointSets(n.node_id for n in nodes)
            for element in network.elements:
                pieces.union(element.node_a.node_id, element.node_b.node_id)
            # NOTE: nodes of the same name are one node in the netlist, e.g. the pins of one label on 2 pieces
            first_node_id_by_name: Dict[NetName, int] = {}
            for n in nodes:
                name = name_by_root[find(n.node_id)]
                pieces.union(n.node_id, first_node_id_by_name.setdefault(name, n.node_id))
            # NOTE: so does the model of an exclusion block, which an ideal node of each side would bypass
            for join in network.model_joins:
                for node_id in join.node_ids[1:]:
                    pieces.union(join.node_ids[0], node_id)

            pieces_on_net = {pieces.find(n.node_id) for n in nodes if name_by_root[find(n.node_id)] == network.net_name}
            joined_pieces = {pieces.find(node_id) for node_id in network.substrate_joined_node_ids}
            joined_by_substrate = len(pieces_on_net | joined_pieces) > 1 and not joined_pieces <= pieces_on_net

            joined_roots = {find(node_id) for node_id in network.substrate_joined_node_ids}
            candidate_roots_by_piece: Dict[int, List[int]] = defaultdict(list)
            for root in candidate_roots:
                if root in joined_roots:
                    candidate_roots_by_piece[pieces.find(root)].append(root)
            for piece, piece_candidate_roots in candidate_roots_by_piece.items():
                if piece not in pieces_on_net:
                    put_on_net(piece_candidate_roots)

        if network.net_name not in name_by_root.values() and not net_tie_node_ids:
            put_on_net(candidate_roots)

        return cls(by_node_id={n.node_id: name_by_root[find(n.node_id)] for n in nodes},
                   terminal_node_ids=terminal_node_ids,
                   net_tie_node_ids=net_tie_node_ids,
                   joined_by_substrate=joined_by_substrate)


def label_port_names(networks: Iterable[r_network_pb2.RNetwork],
                     circuit_net_names: Collection[NetName],
                     port_labels_by_net: Mapping[NetName, Sequence[Label]]) -> Dict[NetName, Dict[str, NetName]]:
    """
    The port names of the nets of several labels, by label, of the nets with and without resistor network
    in the order of their names, before the names of any other node: so a port has the same name whichever nets
    have resistor networks (e.g. none in --mode C and CC, or not those left out with --exclude-net, #1063)

    NOTE: KLayout names a net of several labels after all of them (e.g. "A,B"),
          but each label is a port of its own (#211 §11), named after the label,
          unless a net or another port is, regardless of case (e.g. A$1, like KLayout's SPICE writer)

    :param circuit_net_names: see node_names_by_network
    :param port_labels_by_net: the labels of the ports of the nets of several, of the connectivity snapshot
                               (see snapshot_port_labels_by_net_name), of which a resistor network has its pins
    """
    K = r_network_pb2.RNode.Kind
    network_by_net = {network.net_name: network for network in networks}
    # NOTE: case-folded
    taken_names: Set[NetName] = {name.casefold() for name in (*circuit_net_names, *network_by_net,
                                                              *port_labels_by_net)}
    port_names_by_net: Dict[NetName, Dict[str, NetName]] = {}
    for net_name in sorted({*network_by_net, *port_labels_by_net}):
        network = network_by_net.get(net_name, None)
        if network is None:
            labels = set(port_labels_by_net[net_name])
            exclusion_ports: Set[str] = set()
        else:
            labels = {n.node_name for n in network.nodes if n.node_kind == K.KIND_PIN}
            exclusion_ports = {n.node_name for n in network.nodes if n.node_kind == K.KIND_EXCLUSION_PORT}
        if len(labels) < 2 and not exclusion_ports:
            continue
        port_names: Dict[str, NetName] = {}
        for label in sorted(labels | exclusion_ports):
            # NOTE: the one label of a net with ports at exclusion markers names the net too
            if label == net_name:
                port_names[label] = label
                continue
            port_names[label] = unique_name(label, taken_names)
            taken_names.add(port_names[label].casefold())
        port_names_by_net[net_name] = port_names
    return port_names_by_net


def node_names_by_network(networks: Sequence[r_network_pb2.RNetwork],
                          circuit_net_names: Collection[NetName],
                          port_labels_by_net: Mapping[NetName, Sequence[Label]]) -> Dict[NetName, NetworkNodeNames]:
    """
    The names of the netlist nodes of the resistor networks, which each netlist of them names its nodes with:
    unique among the networks, the nets of the circuit and the ports of labels, as the same name is one node
    of the netlist

    :param circuit_net_names: of all the nets of the circuit, also those without a resistor network,
                              which the netlist has (see snapshot_net_names)
    :param port_labels_by_net: see label_port_names
    """
    port_names_by_net = label_port_names(networks, circuit_net_names, port_labels_by_net)
    # NOTE: case-folded, like in label_port_names
    taken_names: Set[NetName] = {name.casefold() for name in (*circuit_net_names, *(n.net_name for n in networks))}
    taken_names.update(name.casefold() for port_names in port_names_by_net.values() for name in port_names.values())
    names_by_net = {network.net_name: NetworkNodeNames.from_network(network,
                                                                    port_names_by_net.get(network.net_name, {}),
                                                                    taken_names)
                    for network in sorted(networks, key=lambda n: n.net_name)}
    return {network.net_name: names_by_net[network.net_name] for network in networks}


def network_parts(net_by_node: Dict[NetName, NetName],
                  resistances: Dict[NetCoupleKey, float],
                  model_joins: List[List[NetName]]) -> Dict[NetName, NetName]:
    """
    :param net_by_node: the net of each node of the resistor networks
    :param resistances: between the nodes of the netlist, also those of the ties of ports
    :param model_joins: see ExtractionSummary.model_joins
    :return: a node that stands for the part of each node of the resistor networks (see RNetwork),
             which the resistances and the model joins join, as do the names (e.g. of the node on the net)
    """
    names = sorted({*net_by_node, *(name for key in resistances for name in (key.net1, key.net2))})
    index_by_name = {name: index for index, name in enumerate(names)}
    parts = DisjointSets(range(len(names)))
    for key in resistances:
        parts.union(index_by_name[key.net1], index_by_name[key.net2])
    for join in model_joins:
        for name in join[1:]:
            parts.union(index_by_name[join[0]], index_by_name[name])
    return {name: names[parts.find(index_by_name[name])] for name in names}


def summarize_networks(networks: Sequence[r_network_pb2.RNetwork],
                       capacitances: Dict[NetCoupleKey, float],
                       circuit_net_names: Collection[NetName],
                       port_labels_by_net: Mapping[NetName, Sequence[Label]],
                       node_names_by_net: Optional[Mapping[NetName, NetworkNodeNames]] = None) -> ExtractionSummary:
    """
    The netlist of the resistor networks and the capacitances on their nodes, which needs no geometry:
    the resistances between the nodes, the ties of the labels and the ports, and the small capacitances
    merged into larger ones (see merged_small_capacitances)

    A net without resistor network (e.g. of --mode C and CC, or left out with --exclude-net) is one node,
    the net, to which the port of each label of a net of several is tied (#1063), as a resistor network has them

    :param capacitances: on the nodes of the netlist (in fF), one per pair of nodes, by its normed key
                         (see distributed_capacitances)
    :param port_labels_by_net: the labels of the ports of the nets of several, of the connectivity snapshot
                               (see snapshot_port_labels_by_net_name), which the resistor networks have as pins too
    :param node_names_by_net: node_names_by_network of the same arguments if the caller has it,
                              as it takes seconds for a large layout
    """
    port_names_by_net = label_port_names(networks, circuit_net_names, port_labels_by_net)
    if node_names_by_net is None:
        node_names_by_net = node_names_by_network(networks, circuit_net_names, port_labels_by_net)

    normalized_resistance_table: Dict[NetCoupleKey, float] = {}
    device_terminal_nodes: Dict[DeviceTerminalKey, NetName] = {}
    exclusion_ports: Dict[NetName, List[NetName]] = {}
    model_joins: List[List[NetName]] = []

    for network in networks:
        port_names = port_names_by_net.get(network.net_name, {})
        node_names = node_names_by_net[network.net_name]
        for terminal_key, node_ids in node_names.terminal_node_ids.items():
            device_terminal_nodes[terminal_key] = node_names.by_node_id[node_ids[0]]

        K = r_network_pb2.RNode.Kind
        net_exclusion_ports = sorted({port_names[n.node_name] for n in network.nodes
                                      if n.node_kind == K.KIND_EXCLUSION_PORT})
        if net_exclusion_ports:
            exclusion_ports[network.net_name] = net_exclusion_ports
        model_joins.extend(sorted({node_names.by_node_id[node_id] for node_id in join.node_ids})
                           for join in network.model_joins)

        # NOTE: the port of a label on the node of another label (e.g. both on one via) is tied to it
        ties = {NetCoupleKey(port_names[n.node_name], node_names.by_node_id[n.node_id]).normed()
                for n in network.nodes
                if n.node_kind in (K.KIND_PIN, K.KIND_EXCLUSION_PORT)
                and n.node_name in port_names
                and port_names[n.node_name] != node_names.by_node_id[n.node_id]}
        ties.update(NetCoupleKey(network.net_name, node_names.by_node_id[node_id]).normed()
                    for node_id in node_names.net_tie_node_ids)
        for key in sorted(ties):
            add_resistance(normalized_resistance_table, key, LABEL_TIE_RESISTANCE)

        for element in network.elements:
            resistance = element.resistance
            normalized_key = NetCoupleKey(node_names.by_node_id[element.node_a.node_id],
                                          node_names.by_node_id[element.node_b.node_id]).normed()
            # NOTE: different nodes can have the same name, e.g. pins with the same label,
            #       which are one node in the netlist, so their elements are in parallel,
            #       and an element between two of them is shorted
            if normalized_key.net1 == normalized_key.net2:
                debug(f"Skipping resistor between nodes of the same name {normalized_key.net1} "
                      f"with value {'%.12g' % resistance}")
                continue
            add_resistance(normalized_resistance_table, normalized_key, resistance)

    tied_net_by_node: Dict[NetName, NetName] = {}
    for net_name in sorted(set(port_names_by_net) - set(node_names_by_net)):
        for port_name in (port_names_by_net[net_name][label] for label in sorted(port_names_by_net[net_name])):
            add_resistance(normalized_resistance_table, NetCoupleKey(port_name, net_name).normed(),
                           LABEL_TIE_RESISTANCE)
            tied_net_by_node[port_name] = net_name
        tied_net_by_node[net_name] = net_name

    summary = ExtractionSummary(capacitances=capacitances,
                                resistances=normalized_resistance_table,
                                device_terminal_nodes=device_terminal_nodes,
                                label_ports={net_name: [port_names[label] for label in sorted(port_names)]
                                             for net_name, port_names in port_names_by_net.items()},
                                exclusion_ports=exclusion_ports,
                                model_joins=model_joins)

    if node_names_by_net:
        net_by_node = {node_name: net_name
                       for net_name, node_names in node_names_by_net.items()
                       for node_name in node_names.by_node_id.values()}
        summary.capacitances = merged_small_capacitances(summary.capacitances,
                                                         network_parts(net_by_node, normalized_resistance_table,
                                                                       model_joins),
                                                         MIN_NODE_CAPACITANCE)
        summary.net_by_node = net_by_node
    summary.net_by_node.update(tied_net_by_node)

    return summary
