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
from collections import defaultdict
from dataclasses import dataclass, field, replace
from typing import *

from ._summary import (
    DeviceTerminalKey, ExtractionSummary, LABEL_TIE_RESISTANCE, MIN_NODE_CAPACITANCE, NetCoupleKey, NetworkNodeNames,
    add_capacitance, add_resistance, label_port_names, merged_small_capacitances, node_names_by_network,
    parallel_resistance, renumbered_device_terminals, summarize_networks,
)
from .capacitance_distributor import CapacitanceDistributor, NodePair
from .c.capacitance_integrals import EdgeCapacitanceProfile, _clipped_overlap_capacitance
from ..common.planar_geometry import GridArea, GridSegment, Interval
from ..types import CellName, LayerName, NetName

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


@dataclass
class CellExtractionResults:
    cell_name: CellName

    # NOTE: the capacitances keep their geometry (OverlapCap.area, SidewallCap.inside_edge, ...) only if asked to,
    #       e.g. to place them on the resistor network (RC mode), as it takes memory on large layouts.
    #       The geometry is in the database units of the extraction, in the coordinates of the layout
    keep_capacitance_geometry: bool = False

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

    overlap_table: Dict[OverlapKey, List[OverlapCap]] = field(default_factory=lambda: defaultdict(list))
    sidewall_table: Dict[SidewallKey, List[SidewallCap]] = field(default_factory=lambda: defaultdict(list))
    sideoverlap_table: Dict[SideOverlapKey, List[SideOverlapCap]] = field(default_factory=lambda: defaultdict(list))

    r_extraction_result: pex_result_pb2.RExtractionResult = field(default_factory=lambda: pex_result_pb2.RExtractionResult())

    @property
    def needs_capacitance_geometry(self) -> bool:
        """
        :return: whether the capacitances need their geometry: to keep it, or to clip them at the exclusion markers
        """
        return self.keep_capacitance_geometry or self.exclusions is not None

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

    def add_overlap_cap(self, cap: OverlapCap):
        for part in self.kept_overlap_caps(cap):
            if not self.keep_capacitance_geometry:
                part.area = None
            self.overlap_table[part.key].append(part)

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
            if not self.keep_capacitance_geometry:
                part.inside_edge = part.outside_edge = None
                part.profile = None
            self.sidewall_table[part.key].append(part)

    def add_sideoverlap_cap(self, cap: SideOverlapCap, fringe_span: Optional[FringeExclusionSpan] = None):
        for part, part_inside, part_outside in self.kept_edge_caps(cap,
                                                                   cap.key.net_inside, cap.key.layer_inside,
                                                                   cap.key.net_outside, cap.key.layer_outside,
                                                                   cap.near_edge, fringe_span):
            if self.exclusions is not None:
                part.key = replace(part.key, net_inside=part_inside, net_outside=part_outside)
            part.near_edge = None
            if not self.keep_capacitance_geometry:
                part.inside_edge = part.outside_edge = None
                part.profile = None
            self.sideoverlap_table[part.key].append(part)

    def net_names(self) -> FrozenSet[NetName]:
        """
        :return: the names of the nets of the circuit, which no other node of the netlist takes
                 (see node_names_by_network): those of circuit_net_names, and of the nets that the
                 capacitances name, as they are nodes of the summary
        """
        capacitance_nets = {net for keys in (((k.net_bot, k.net_top) for k in self.overlap_table),
                                             ((k.net1, k.net2) for k in self.sidewall_table),
                                             ((k.net_inside, k.net_outside) for k in self.sideoverlap_table))
                            for key in keys for net in key}
        return frozenset({*self.circuit_net_names, *capacitance_nets, self.substrate_net_name} - {None})

    def label_port_names(self) -> Dict[NetName, Dict[str, NetName]]:
        """
        The port names of the nets of several labels, by label (see label_port_names)
        """
        return label_port_names(self.r_extraction_result.networks, self.net_names())

    def nets_joined_by_substrate(self) -> List[NetName]:
        """
        :return: the nets with pieces of their resistor networks that only the substrate, a well or a tap joins
        """
        networks = self.r_extraction_result.networks
        names_by_net = node_names_by_network(networks, self.net_names(), self.label_port_names())
        return sorted(network.net_name
                      for network in networks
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
        for (node_a, node_b), fraction in fractions.items():
            add_capacitance(capacitance_table, self.net_of_capacitance(node_a), self.net_of_capacitance(node_b),
                            cap_value * fraction)

    def distributed_capacitances(self) -> Dict[NetCoupleKey, float]:
        """
        :return: the capacitances on the nodes of the netlist (in fF), one per pair of nodes, before small ones
                 are merged (see summarize_networks): of a net with a resistor network on its nodes nearest to them
                 (#211 §8), otherwise on the net
        """
        networks = self.r_extraction_result.networks
        node_names_by_net = node_names_by_network(networks, self.net_names())

        distributor = CapacitanceDistributor.from_networks(
            ((network, node_names_by_net[network.net_name].by_node_id) for network in networks),
            substrate_layer_name=self.substrate_layer_name,
            substrate_net_name=self.substrate_net_name,
            substrate_well_layer_names=self.substrate_well_layer_names
        )

        normalized_overlap_table: Dict[NetCoupleKey, float] = defaultdict(float)
        for key, entries in self.overlap_table.items():
            if distributor.has_nodes(key.net_bot) or distributor.has_nodes(key.net_top):
                for e in entries:
                    self.add_distributed_capacitance(normalized_overlap_table, e.cap_value,
                                                     distributor.area_fractions(key.net_bot, key.layer_bot,
                                                                                key.net_top, key.layer_top,
                                                                                e.area))
                continue
            self.add_distributed_capacitance(normalized_overlap_table, sum((e.cap_value for e in entries)),
                                             {(key.net_bot, key.net_top): 1.0})

        normalized_sidewall_table: Dict[NetCoupleKey, float] = defaultdict(float)
        for key, entries in self.sidewall_table.items():
            if distributor.has_nodes(key.net1) or distributor.has_nodes(key.net2):
                for e in entries:
                    self.add_distributed_capacitance(normalized_sidewall_table, e.cap_value,
                                                     distributor.edge_fractions(key.net1, key.layer, e.inside_edge,
                                                                                key.net2, key.layer, e.outside_edge,
                                                                                e.profile))
                continue
            self.add_distributed_capacitance(normalized_sidewall_table, sum((e.cap_value for e in entries)),
                                             {(key.net1, key.net2): 1.0})

        normalized_sideoverlap_table: Dict[NetCoupleKey, float] = defaultdict(float)
        for key, entries in self.sideoverlap_table.items():
            if distributor.has_nodes(key.net_inside) or distributor.has_nodes(key.net_outside):
                for e in entries:
                    self.add_distributed_capacitance(normalized_sideoverlap_table, e.cap_value,
                                                     distributor.edge_fractions(key.net_inside, key.layer_inside,
                                                                                e.inside_edge,
                                                                                key.net_outside, key.layer_outside,
                                                                                e.outside_edge, e.profile))
                continue
            self.add_distributed_capacitance(normalized_sideoverlap_table, sum((e.cap_value for e in entries)),
                                             {(key.net_inside, key.net_outside): 1.0})

        # NOTE: each kind summed up on its own first, as the sum of floating-point numbers depends on their order
        return ExtractionSummary.merged([
            ExtractionSummary(capacitances=table, resistances={})
            for table in (normalized_overlap_table, normalized_sidewall_table, normalized_sideoverlap_table)
        ]).capacitances

    def summarize(self) -> ExtractionSummary:
        return summarize_networks(self.r_extraction_result.networks, self.distributed_capacitances(),
                                  self.net_names())


@dataclass
class ExtractionResults:
    cell_extraction_results: Dict[CellName, CellExtractionResults] = field(default_factory=dict)

    def summarize(self) -> ExtractionSummary:
        subsummaries = [s.summarize() for s in self.cell_extraction_results.values()]
        return ExtractionSummary.merged(subsummaries)
