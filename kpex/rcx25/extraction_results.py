#
# --------------------------------------------------------------------------------
# SPDX-FileCopyrightText: 2024-2025 Martin Jan Köhler and Harald Pretl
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
from array import array
from collections import defaultdict
from dataclasses import dataclass, field, replace
from typing import *

from ._summary import (
    DeviceTerminalKey, ExtractionSummary, LABEL_TIE_RESISTANCE, MIN_NODE_CAPACITANCE, NetCoupleKey, NetworkNodeNames,
    add_resistance, merged_small_capacitances, node_names_by_network, parallel_resistance,
    renumbered_device_terminals, summarize_networks,
)
from .capacitance_distributor import CapacitanceDistributor, NodePair
from .c.capacitance_integrals import EdgeCapacitanceProfile, _clipped_overlap_capacitance
from ..common.planar_geometry import GridArea, GridSegment, Interval
from ..types import CellName, Label, LayerName, NetName

import kpex_protobuf.kpex.r.r_network_pb2 as r_network_pb2
import kpex_protobuf.kpex.result.pex_result_pb2 as pex_result_pb2
import kpex_protobuf.kpex.tech.process_parasitics_pb2 as process_parasitics_pb2

if TYPE_CHECKING:
    from .exclusion import Exclusions


@dataclass
class NodeRegion:
    layer_name: LayerName
    net_name: NetName
    cap_to_gnd: float
    perimeter: float
    area: float


@dataclass(frozen=True)
class SidewallKey:
    layer: LayerName
    net1: NetName
    net2: NetName


@dataclass
class SidewallCap:  # see Magic EdgeCap, extractInt.c L444
    key: SidewallKey
    cap_value: float   # femto farad
    distance: float    # distance in µm
    length: float      # length in µm
    tech_spec: process_parasitics_pb2.CapacitanceInfo.SidewallCapacitance

    # the edge of net1, and the one of net2 facing it (same direction), to distribute the capacitance
    inside_edge: Optional[GridSegment] = None
    outside_edge: Optional[GridSegment] = None
    profile: Optional[EdgeCapacitanceProfile] = None


@dataclass(frozen=True)
class OverlapKey:
    layer_top: LayerName
    net_top: NetName
    layer_bot: LayerName
    net_bot: NetName


@dataclass
class OverlapCap:
    key: OverlapKey
    cap_value: float  # femto farad
    shielded_area: float  # in µm^2
    unshielded_area: float  # in µm^2
    tech_spec: process_parasitics_pb2.CapacitanceInfo.OverlapCapacitance

    # the overlap of both nets, to distribute the capacitance
    area: Optional[GridArea] = None


@dataclass(frozen=True)
class SideOverlapKey:
    layer_inside: LayerName
    net_inside: NetName
    layer_outside: LayerName
    net_outside: NetName

    def __repr__(self) -> str:
        return f"{self.layer_inside}({self.net_inside})-"\
               f"{self.layer_outside}({self.net_outside})"

    def __post_init__(self):
        if self.layer_inside is None:
            raise ValueError("layer_inside cannot be None")
        if self.net_inside is None:
            raise ValueError("net_inside cannot be None")
        if self.layer_outside is None:
            raise ValueError("layer_outside cannot be None")
        if self.net_outside is None:
            raise ValueError("net_outside cannot be None")


@dataclass(frozen=True)
class FringeExclusionSpan:
    """Grid edges used for marker intersection and the fringe strip's fractional interval on them."""
    inside_edge: GridSegment
    facing_edge: GridSegment
    interval: Interval


@dataclass
class SideOverlapCap:
    key: SideOverlapKey
    cap_value: float  # femto farad

    # the edge of the inside net, and the middle of the polygon of the outside net along it (same direction),
    # to distribute the capacitance
    inside_edge: Optional[GridSegment] = None
    outside_edge: Optional[GridSegment] = None

    # the near side of that polygon along it, which tells the part of the outside net at exclusion blocks,
    # as the fringe mostly ends there, also of a polygon that goes on across a block (see kept_edge_caps)
    near_edge: Optional[GridSegment] = None
    profile: Optional[EdgeCapacitanceProfile] = None

    def __str__(self) -> str:
        return f"(Side Overlap): {self.key} = {round(self.cap_value, 6)}fF"


class CapacitanceContributions:
    """
    The contributions to the capacitance between two plates (see OverlapKey, SidewallKey and SideOverlapKey),
    in arrays rather than as an object each, as a large layout has millions of them:
    their values in fF, in the order they were added, and with a plate on nodes of a resistor network,
    the parts of each on the pairs of nodes nearest to it (see CapacitanceDistribution)
    """
    __slots__ = ('values', 'node_pair_indexes', 'node_pair_values')

    def __init__(self):
        self.values = array('d')
        self.node_pair_indexes: Optional[array] = None  # NOTE: into CapacitanceDistribution.node_pairs
        self.node_pair_values: Optional[array] = None  # NOTE: in fF

    def __repr__(self) -> str:
        return f"CapacitanceContributions({list(self.values)})"

    def total(self) -> float:
        """
        :return: the capacitance between the plates, in fF
        """
        return sum(self.values)

    def extend(self, others: CapacitanceContributions):
        """
        :param others: between the same plates, so also with parts on nodes if these have some
        """
        self.values.extend(others.values)
        if others.node_pair_indexes is not None:
            self.node_pair_indexes.extend(others.node_pair_indexes)
            self.node_pair_values.extend(others.node_pair_values)


class CapacitanceDistribution:
    """
    Where the capacitances go on the resistor networks, decided as each one is added, so that its geometry
    isn't kept: the nodes of the networks, by their names in the netlist, and the pairs of nodes the parts of
    the capacitances are on, each once
    """

    def __init__(self,
                 r_extraction_result: pex_result_pb2.RExtractionResult,
                 net_names: FrozenSet[NetName],
                 node_names_by_id: Dict[NetName, Dict[int, NetName]],
                 distributor: CapacitanceDistributor):
        """
        :param r_extraction_result: the resistor networks whose nodes the distributor has
        :param net_names: that the names of the nodes avoid (see CellExtractionResults.net_names)
        :param node_names_by_id: the names of the nodes of each network, by node ID (see node_names_by_network)
        """
        self.r_extraction_result = r_extraction_result
        self.net_names = net_names
        self.node_names_by_id = node_names_by_id
        self.distributor = distributor
        self.node_pairs: List[NodePair] = []
        self._index_by_node_pair: Dict[NodePair, int] = {}

    def node_pair_index(self, node_pair: NodePair) -> int:
        """
        :return: the index of the pair of nodes in node_pairs, which it joins the first time
        """
        index = self._index_by_node_pair.get(node_pair, None)
        if index is None:
            index = self._index_by_node_pair[node_pair] = len(self.node_pairs)
            self.node_pairs.append(node_pair)
        return index


class NamedNodes(NamedTuple):
    """
    The names of the nodes of the resistor networks, and what they depend on (see CellExtractionResults.node_names)
    """
    r_extraction_result: pex_result_pb2.RExtractionResult
    net_names: FrozenSet[NetName]
    names_by_net: Dict[NetName, NetworkNodeNames]


class PartCapacitances(NamedTuple):
    """
    The contributions of a part of the overlaps or of the edges, as another process has them
    (see CellExtractionResults.take_part_capacitances)
    """
    overlap_table: Dict[OverlapKey, CapacitanceContributions]
    sidewall_table: Dict[SidewallKey, CapacitanceContributions]
    sideoverlap_table: Dict[SideOverlapKey, CapacitanceContributions]
    node_pairs: List[NodePair]  # NOTE: that CapacitanceContributions.node_pair_indexes are of


@dataclass
class CellExtractionResults:
    cell_name: CellName

    # NOTE: whether the capacitances go onto the nodes of the resistor networks by their geometry (RC mode),
    #       which the extractors then hand over with each capacitance (OverlapCap.area, SidewallCap.inside_edge, ...),
    #       in the database units of the extraction, in the coordinates of the layout
    distribute_by_geometry: bool = False

    # NOTE: the substrate has no nodes of its own, so its side of a capacitance goes to the nodes of its wells
    #       (see CapacitanceDistributor.sites), the rest of it, on the substrate net, to the node of the net
    substrate_layer_name: Optional[LayerName] = None
    substrate_net_name: Optional[NetName] = None
    substrate_well_layer_names: Set[LayerName] = field(default_factory=set)

    # NOTE: the capacitances that a model of what they mark has are left out (see exclusion.py)
    exclusions: Optional[Exclusions] = None

    # NOTE: the names of the nets of the circuit, also of those without resistor networks or capacitances,
    #       which the netlist has too (see snapshot_net_names and net_names)
    circuit_net_names: FrozenSet[NetName] = frozenset()

    # NOTE: the labels of the ports of the nets of several, which a net without resistor network is tied to
    #       (see summarize_networks and snapshot_port_labels_by_net_name)
    circuit_port_labels: Mapping[NetName, Sequence[Label]] = field(default_factory=dict)

    overlap_table: Dict[OverlapKey, CapacitanceContributions] = field(default_factory=dict)
    sidewall_table: Dict[SidewallKey, CapacitanceContributions] = field(default_factory=dict)
    sideoverlap_table: Dict[SideOverlapKey, CapacitanceContributions] = field(default_factory=dict)

    # NOTE: set before the first capacitance, which goes onto the nodes of its networks as it's added
    r_extraction_result: pex_result_pb2.RExtractionResult = field(default_factory=lambda: pex_result_pb2.RExtractionResult())

    _distribution: Optional[CapacitanceDistribution] = field(default=None, init=False, repr=False, compare=False)
    _named_nodes: Optional[NamedNodes] = field(default=None, init=False, repr=False, compare=False)

    @property
    def needs_capacitance_geometry(self) -> bool:
        """
        :return: whether the capacitances need their geometry: to distribute them by it,
                 or to clip them at the exclusion markers
        """
        return self.distribute_by_geometry or self.exclusions is not None

    def net_of_capacitance(self, net_name: NetName) -> NetName:
        """
        :return: the net a capacitance of a plate of the net goes to (see Exclusions.net_of_capacitance)
        """
        if self.exclusions is None:
            return net_name
        return self.exclusions.net_of_capacitance(net_name, self.substrate_net_name)

    def goes_to_substrate(self, net_name: NetName, layer_name: LayerName) -> bool:
        """
        :param net_name: the net of a plate
        :param layer_name: the layer of the plate
        :return: whether the capacitances of the plate go to the substrate, which is ideal, on the node of the
                 substrate net, apart from the nodes of its resistor network: those of the rest of the substrate,
                 outside its wells, and those of a conductor within exclusion markers that nothing connects to
                 the netlist (see net_of_capacitance)
        """
        return (layer_name == self.substrate_layer_name and net_name == self.substrate_net_name) or \
            (self.exclusions is not None and net_name in self.exclusions.floating_net_names)

    def has_net_pieces(self, net_name: NetName) -> bool:
        """
        :return: whether the capacitances within the net count, as parts of it are apart in the netlist (see NetPiece)
        """
        return self.exclusions is not None and self.exclusions.has_pieces(net_name)

    def has_capacitances_within_net(self, net_name: NetName, other_layer_name: LayerName) -> bool:
        """
        :param other_layer_name: the layer of the other plate, of the same net
        :return: whether the capacitances between plates of the net count: between its parts that are apart
                 in the netlist (see has_net_pieces), and from the substrate net to the rest of the substrate,
                 which is ideal, on the node of the net, apart from the other nodes of its resistor network.
                 Those on a single node are left out (see summarize)
        """
        return self.has_net_pieces(net_name) or \
            (other_layer_name == self.substrate_layer_name and net_name == self.substrate_net_name)

    def are_apart(self,
                  net_a: NetName, part_a: NetName, layer_a: LayerName,
                  net_b: NetName, part_b: NetName, layer_b: LayerName) -> bool:
        """
        :param net_a: the net of a plate
        :param part_a: its part of the net, a piece or the net itself
        :param layer_a: its layer
        :param net_b: the net of the other plate
        :param part_b: its part of the net, a piece or the net itself
        :param layer_b: its layer
        :return: whether the netlist can have the plates apart: the substrate and a plate that doesn't go to it
                 (see goes_to_substrate), plates of different nets, or of different pieces of a net.
                 Those that end on a single node are left out (see summarize)
        """
        substrate_a, substrate_b = self.goes_to_substrate(net_a, layer_a), self.goes_to_substrate(net_b, layer_b)
        if substrate_a or substrate_b:
            return substrate_a != substrate_b
        return net_a != net_b or (part_a != net_a and part_b != net_b and part_a != part_b)

    def kept_overlap_caps(self, cap: OverlapCap) -> List[OverlapCap]:
        """
        :return: the parts of the overlap capacitance that the exclusion markers don't leave out,
                 by their parts of the nets (see Exclusions.area_parts)
        """
        exclusions = self.exclusions
        if exclusions is None:
            return [cap]

        key = cap.key
        if exclusions.leaves_out_capacitance_of_net(key.net_top, key.net_bot, key.layer_bot, self.substrate_net_name):
            cap.cap_value = 0.0
            return []

        original_area, kept_parts = exclusions.kept_overlap_parts(cap.area, key.net_top, key.layer_top,
                                                                  key.net_bot, key.layer_bot)
        parts: List[OverlapCap] = []
        for part in kept_parts:
            if self.are_apart(key.net_top, part.part_top, key.layer_top, key.net_bot, part.part_bot, key.layer_bot):
                value = _clipped_overlap_capacitance(cap.cap_value, original_area, part.area_dbu2)
                parts.append(replace(cap,
                                     key=replace(key, net_top=part.part_top, net_bot=part.part_bot),
                                     cap_value=value,
                                     area=part.area))
        cap.cap_value = sum(part.cap_value for part in parts)  # NOTE: also for the report, which has the capacitance
        return parts

    def _capacitance_distribution(self, net_a: NetName, net_b: NetName) -> CapacitanceDistribution:
        """
        :param net_a: of a plate of the capacitance about to be added, or its part (see NetPiece)
        :param net_b: of its other plate
        :return: where the capacitances go on the resistor networks, made of them for the first capacitance,
                 with the names of their nodes in the netlist, which avoid the names of the nets so far
                 and of all the pieces of nets (see net_names), as the netlist names them,
                 and named again for a capacitance on another net
        :raise RuntimeError: if the resistor networks were replaced after the first capacitance,
                             or a capacitance on another net renames nodes that capacitances went onto
        """
        distribution = self._distribution
        if distribution is not None:
            self._check_distribution(distribution)
            if net_a in distribution.net_names and net_b in distribution.net_names:
                return distribution
        net_names = frozenset({*self.circuit_net_names, *self._piece_names(), self.substrate_net_name,
                               net_a, net_b} - {None})
        if distribution is not None:
            net_names |= distribution.net_names
        node_names_by_id = {net_name: names.by_node_id for net_name, names in self.node_names(net_names).items()}
        if distribution is not None and node_names_by_id == distribution.node_names_by_id:
            distribution.net_names = net_names
            return distribution
        if distribution is not None and distribution.node_pairs:
            raise RuntimeError(f"Cell {self.cell_name}: a capacitance on net "
                               f"'{net_a if net_a not in distribution.net_names else net_b}' renames the nodes of "
                               f"the resistor networks that capacitances went onto: name the nets of the circuit "
                               f"before (see circuit_net_names)")
        distributor = CapacitanceDistributor.from_networks(
            ((network, node_names_by_id[network.net_name]) for network in self.r_extraction_result.networks),
            substrate_layer_name=self.substrate_layer_name,
            substrate_net_name=self.substrate_net_name,
            substrate_well_layer_names=self.substrate_well_layer_names
        )
        self._distribution = CapacitanceDistribution(self.r_extraction_result, net_names, node_names_by_id,
                                                     distributor)
        return self._distribution

    def _piece_names(self) -> FrozenSet[NetName]:
        """
        :return: the names of the pieces of nets (see NetPiece), which the capacitances name until they go to
                 the nodes of the pieces: all known with the resistor networks, so before the first capacitance
        """
        if self.exclusions is None:
            return frozenset()
        return frozenset(piece.name for pieces in self.exclusions.pieces_by_net.values() for piece in pieces)

    def _check_distribution(self, distribution: CapacitanceDistribution):
        """
        :raise RuntimeError: if the resistor networks were replaced after capacitances went onto their nodes
        """
        if distribution.r_extraction_result is not self.r_extraction_result:
            raise RuntimeError(f"Cell {self.cell_name}: the resistor networks were replaced after capacitances "
                               f"went onto their nodes")

    def _add_contribution(self,
                         table: Dict[Any, CapacitanceContributions],
                         key: OverlapKey | SidewallKey | SideOverlapKey,
                         cap_value: float,
                         net_a: NetName,
                         net_b: NetName,
                         fractions: Callable[[CapacitanceDistributor], Dict[NodePair, float]]):
        """
        :param table: of the kind of the capacitance
        :param cap_value: in fF
        :param net_a: the net of a plate, or its part (see NetPiece)
        :param net_b: the net of the other plate, or its part
        :param fractions: of the capacitance, by the pairs of nodes they go to (see CapacitanceDistributor),
                          only asked for if a plate has nodes
        """
        distribution = self._capacitance_distribution(net_a, net_b)
        contributions = table.get(key, None)
        if contributions is None:
            contributions = table[key] = CapacitanceContributions()
        contributions.values.append(cap_value)

        distributor = distribution.distributor
        if not (distributor.has_nodes(net_a) or distributor.has_nodes(net_b)):
            return
        if contributions.node_pair_indexes is None:
            contributions.node_pair_indexes, contributions.node_pair_values = array('I'), array('d')
        # NOTE: in the order they're summed up in (see distributed_capacitances),
        #       as the sum of floating-point numbers depends on it
        for node_pair, fraction in fractions(distributor).items():
            contributions.node_pair_indexes.append(distribution.node_pair_index(node_pair))
            contributions.node_pair_values.append(cap_value * fraction)

    def add_overlap_cap(self, cap: OverlapCap):
        for part in self.kept_overlap_caps(cap):
            self.add_overlap_part(part)

    def add_overlap_part(self, part: OverlapCap):
        """
        :param part: of an overlap capacitance that the exclusion markers don't leave out (see kept_overlap_caps)
        """
        key = part.key
        area = part.area if self.distribute_by_geometry else None
        self._add_contribution(self.overlap_table, key, part.cap_value, key.net_bot, key.net_top,
                               lambda distributor: distributor.area_fractions(key.net_bot, key.layer_bot,
                                                                              key.net_top, key.layer_top, area))

    def kept_edge_caps(self,
                       cap: SidewallCap | SideOverlapCap,
                       inside_net_name: NetName,
                       inside_layer_name: LayerName,
                       outside_net_name: NetName,
                       outside_layer_name: LayerName,
                       facing_edge: GridSegment,
                       fringe_span: Optional[FringeExclusionSpan] = None
                       ) -> List[Tuple[SidewallCap | SideOverlapCap, NetName, NetName]]:
        """
        :param facing_edge: of the outside net, facing the inside edge (same direction), which tells its part
        :return: the parts of the capacitance between two edges that the exclusion markers don't leave out,
                 with their parts of the nets at the inside edge and at the outside edge (see Exclusions.edge_parts)
        """
        exclusions = self.exclusions
        if exclusions is None:
            return [(cap, inside_net_name, outside_net_name)]

        if exclusions.leaves_out_capacitance_of_net(inside_net_name, outside_net_name, outside_layer_name,
                                                    self.substrate_net_name):
            cap.cap_value = 0.0
            return []

        inside_edge = cap.inside_edge
        start, stop = 0.0, 1.0
        if fringe_span is not None:
            inside_edge, facing_edge = fringe_span.inside_edge, fringe_span.facing_edge
            start, stop = fringe_span.interval
        inside_parts = exclusions.edge_parts(inside_edge, -1, inside_net_name, inside_layer_name)
        outside_parts = exclusions.edge_parts(facing_edge, 1, outside_net_name, outside_layer_name)

        parts: List[Tuple[SidewallCap | SideOverlapCap, NetName, NetName]] = []
        for kept in exclusions.kept_edge_parts(inside_edge, inside_layer_name, facing_edge, outside_layer_name):
            for inside, part_inside in inside_parts:
                for outside, part_outside in outside_parts:
                    left = max(start, kept[0], inside[0], outside[0])
                    right = min(stop, kept[1], inside[1], outside[1])
                    if left < right and \
                            self.are_apart(inside_net_name, part_inside, inside_layer_name,
                                           outside_net_name, part_outside, outside_layer_name):
                        # The capacitance profile uses the strip's own coordinates.
                        interval = (left - start) / (stop - start), (right - start) / (stop - start)
                        parts.append((replace(cap,
                                              cap_value=cap.profile.between(*interval) if cap.profile is not None else
                                              cap.cap_value * (interval[1] - interval[0]),
                                              profile=cap.profile.part(*interval) if cap.profile is not None else None,
                                              inside_edge=cap.inside_edge.part(interval),
                                              outside_edge=cap.outside_edge.part(interval)),
                                      part_inside, part_outside))
        cap.cap_value = sum(part[0].cap_value for part in parts)  # NOTE: also for the report, which has the capacitance
        return parts

    def add_sidewall_cap(self, cap: SidewallCap):
        for part, part1, part2 in self.kept_edge_caps(cap, cap.key.net1, cap.key.layer, cap.key.net2, cap.key.layer,
                                                      cap.outside_edge):
            if self.exclusions is not None:
                part.key = replace(part.key, net1=part1, net2=part2)
            self.add_sidewall_part(part)

    def add_sidewall_part(self, part: SidewallCap):
        """
        :param part: of a sidewall capacitance that the exclusion markers don't leave out, on its parts of the nets
                     (see kept_edge_caps)
        """
        key = part.key
        geometry = (part.inside_edge, part.outside_edge, part.profile) if self.distribute_by_geometry else \
            (None, None, None)
        self._add_contribution(self.sidewall_table, key, part.cap_value, key.net1, key.net2,
                               lambda distributor: distributor.edge_fractions(key.net1, key.layer, geometry[0],
                                                                              key.net2, key.layer, geometry[1],
                                                                              geometry[2]))

    def add_sideoverlap_cap(self, cap: SideOverlapCap, fringe_span: Optional[FringeExclusionSpan] = None):
        for part, part_inside, part_outside in self.kept_edge_caps(cap,
                                                                   cap.key.net_inside, cap.key.layer_inside,
                                                                   cap.key.net_outside, cap.key.layer_outside,
                                                                   cap.near_edge, fringe_span):
            if self.exclusions is not None:
                part.key = replace(part.key, net_inside=part_inside, net_outside=part_outside)
            self.add_sideoverlap_part(part)

    def add_sideoverlap_part(self, part: SideOverlapCap):
        """
        :param part: of a fringe capacitance that the exclusion markers don't leave out, on its parts of the nets
                     (see kept_edge_caps)
        """
        key = part.key
        geometry = (part.inside_edge, part.outside_edge, part.profile) if self.distribute_by_geometry else \
            (None, None, None)
        self._add_contribution(self.sideoverlap_table, key, part.cap_value, key.net_inside, key.net_outside,
                               lambda distributor: distributor.edge_fractions(key.net_inside, key.layer_inside,
                                                                              geometry[0],
                                                                              key.net_outside, key.layer_outside,
                                                                              geometry[1], geometry[2]))

    def for_another_process(self, net_names: Collection[Optional[NetName]]) -> CellExtractionResults:
        """
        :param net_names: of all shapes, as the nodes get their names here, once for all processes
        :return: results without capacitances, to which another process adds those of its parts, without exclusions
        """
        if self.exclusions is not None:
            raise ValueError(f"Cell {self.cell_name}: the exclusions are only in the process that prepared them")
        for net_name in (self.substrate_net_name, *sorted(set(net_names) - {None})):
            distribution = self._capacitance_distribution(net_name, net_name)
        networks = pex_result_pb2.RExtractionResult()  # NOTE: only the distributor needs their nodes
        results = replace(self, r_extraction_result=networks, overlap_table={}, sidewall_table={}, sideoverlap_table={})
        results._distribution = CapacitanceDistribution(networks, distribution.net_names, {}, distribution.distributor)
        return results

    def take_part_capacitances(self) -> PartCapacitances:
        """
        :return: the contributions since the last time, which these results then no longer have
        """
        distribution = self._distribution
        capacitances = PartCapacitances(self.overlap_table, self.sidewall_table, self.sideoverlap_table,
                                        distribution.node_pairs)
        self.overlap_table, self.sidewall_table, self.sideoverlap_table = {}, {}, {}
        self._distribution = CapacitanceDistribution(distribution.r_extraction_result, distribution.net_names,
                                                     distribution.node_names_by_id, distribution.distributor)
        return capacitances

    def add_part_capacitances(self, capacitances: PartCapacitances):
        """
        Adds the contributions from another process (see for_another_process) as if this one had found them
        """
        distribution = self._distribution
        indexes = [distribution.node_pair_index(node_pair) for node_pair in capacitances.node_pairs]
        for table, added_table in ((self.overlap_table, capacitances.overlap_table),
                                   (self.sidewall_table, capacitances.sidewall_table),
                                   (self.sideoverlap_table, capacitances.sideoverlap_table)):
            for key, added in added_table.items():
                contributions = table.setdefault(key, added)
                if added.node_pair_indexes is not None:
                    added.node_pair_indexes = array('I', [indexes[index] for index in added.node_pair_indexes])
                if contributions is not added:
                    contributions.extend(added)

    def net_names(self) -> FrozenSet[NetName]:
        """
        :return: the names of the nets of the circuit, which no other node of the netlist takes
                 (see node_names_by_network): those of circuit_net_names, of the nets that the
                 capacitances name, as they are nodes of the summary, and of all the pieces of nets,
                 also those without capacitances, as the capacitances went onto the nodes named
                 avoiding them (see _capacitance_distribution)
        """
        capacitance_nets = {net for keys in (((k.net_bot, k.net_top) for k in self.overlap_table),
                                             ((k.net1, k.net2) for k in self.sidewall_table),
                                             ((k.net_inside, k.net_outside) for k in self.sideoverlap_table))
                            for key in keys for net in key}
        return frozenset({*self.circuit_net_names, *capacitance_nets, *self._piece_names(),
                          self.substrate_net_name} - {None})

    def node_names(self, net_names: FrozenSet[NetName]) -> Dict[NetName, NetworkNodeNames]:
        """
        :param net_names: which no other node of the netlist takes, e.g. net_names of these results
        :return: node_names_by_network of the resistor networks, which are complete. As it takes seconds for
                 a large layout, the nodes are only named again for other net names or other networks
        """
        named = self._named_nodes
        if named is None or named.r_extraction_result is not self.r_extraction_result or named.net_names != net_names:
            names_by_net = node_names_by_network(self.r_extraction_result.networks, net_names, self.circuit_port_labels)
            named = self._named_nodes = NamedNodes(self.r_extraction_result, net_names, names_by_net)
        return named.names_by_net

    def nets_joined_by_substrate(self) -> List[NetName]:
        """
        :return: the nets with pieces of their resistor networks that only the substrate, a well or a tap joins
        """
        names_by_net = self.node_names(self.net_names())
        return sorted(network.net_name
                      for network in self.r_extraction_result.networks
                      if network.substrate_joined_node_ids and names_by_net[network.net_name].joined_by_substrate)

    def add_distributed_capacitance(self,
                                    capacitance_table: Dict[NetCoupleKey, float],
                                    cap_value: float,
                                    fractions: Dict[NodePair, float]):
        """
        :param fractions: of the capacitance, by the pair of nodes they go to (see CapacitanceDistributor)

        NOTE: a conductor that nothing connects to the netlist has no nodes, its side goes to the substrate,
              on the node of the substrate net (see net_of_capacitance), not on the nodes of its resistor network
        """
        for node_pair, fraction in fractions.items():
            key = self._capacitance_key(node_pair)
            if key is not None:
                capacitance_table[key] += cap_value * fraction

    def _capacitance_key(self, node_pair: NodePair) -> Optional[NetCoupleKey]:
        """
        :return: the key of the capacitances of the pair, those with the same key are in parallel,
                 None for those on a single node, which are shorted: e.g. between parts of a net with ports
                 at exclusion markers, at a cut, or from the substrate net to the substrate
                 (see has_capacitances_within_net)
        """
        node_a, node_b = node_pair
        if self.exclusions is not None:  # NOTE: once for the pair, of which a large layout has millions
            node_a, node_b = self.net_of_capacitance(node_a), self.net_of_capacitance(node_b)
        return None if node_a == node_b else NetCoupleKey(node_a, node_b).normed()

    def distributed_capacitances(self) -> Dict[NetCoupleKey, float]:
        """
        :return: the capacitances on the nodes of the netlist (in fF), one per pair of nodes, before small ones
                 are merged (see summarize_networks): of a net with a resistor network on its nodes nearest to them
                 (#211 §8), otherwise on the net
        :raise RuntimeError: if the resistor networks were replaced after capacitances went onto their nodes
        """
        # NOTE: the parts went onto the nodes by the names that the netlist gives them, as the distribution
        #       has the nets of all capacitances (see net_names and _capacitance_distribution)
        distribution = self._distribution
        keys: List[Optional[NetCoupleKey]] = []  # NOTE: of the pairs of nodes, each of which has many parts
        if distribution is not None:
            self._check_distribution(distribution)
            keys = [self._capacitance_key(node_pair) for node_pair in distribution.node_pairs]

        def distributed(table: Dict[Any, CapacitanceContributions],
                        plates: Callable[[Any], NodePair]) -> Dict[NetCoupleKey, float]:
            """
            :param plates: the nets of the plates of a key, or their parts
            """
            capacitances: Dict[NetCoupleKey, float] = defaultdict(float)
            for key, contributions in table.items():
                if contributions.node_pair_indexes is None:
                    self.add_distributed_capacitance(capacitances, contributions.total(), {plates(key): 1.0})
                    continue
                for index, value in zip(contributions.node_pair_indexes, contributions.node_pair_values):
                    node_key = keys[index]
                    if node_key is not None:
                        capacitances[node_key] += value
            return capacitances

        # NOTE: each kind summed up on its own first, as the sum of floating-point numbers depends on their order
        capacitances = distributed(self.overlap_table, lambda key: (key.net_bot, key.net_top))
        for table, plates in ((self.sidewall_table, lambda key: (key.net1, key.net2)),
                              (self.sideoverlap_table, lambda key: (key.net_inside, key.net_outside))):
            for node_key, value in distributed(table, plates).items():
                capacitances[node_key] += value
        return capacitances

    def summarize(self) -> ExtractionSummary:
        return summarize_networks(self.r_extraction_result.networks, self.distributed_capacitances(),
                                  self.net_names(), self.circuit_port_labels)


@dataclass
class ExtractionResults:
    cell_extraction_results: Dict[CellName, CellExtractionResults] = field(default_factory=dict)

    def summarize(self) -> ExtractionSummary:
        subsummaries = [s.summarize() for s in self.cell_extraction_results.values()]
        return ExtractionSummary.merged(subsummaries)
