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

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from fractions import Fraction
import itertools
import math
import re
from typing import *

from kpex.log import (
    info,
    subproc,
    warning,
)

from kpex.types import DeviceID, Label, LayerName, NetName, TerminalID

from kpex.klayout.shapes_pb2_converter import ShapesConverter
from kpex.klayout.lvsdb_extractor import PortLabelKey, label_names_net, pin_label_key
from kpex.klayout.planar_geometry import grid_area, grid_polygon
from kpex.rcx25.exclusion import (
    BlockKind,
    BlockLabel,
    Exclusions,
    NetPiece,
    RegionIndex,
    exclusion_via_cuts,
    listed_names,
    polygons_by_center_inside,
)
from kpex.rcx25.r._materials import LAYER_ID_LIMIT, RExtractionTechError
from kpex.rcx25.r.r_extraction_request import check_request
from kpex.rcx25.r.resistance_solver import (
    ResistanceNetwork, ResistanceNode, ResistanceNodeKind, ResistanceProblem, ResistanceSolver, TerminalContact,
    check_network,
)
from kpex.util.disjoint_sets import DisjointSets

import kpex_protobuf.kpex.layout.device_pb2 as device_pb2
import kpex_protobuf.kpex.layout.location_pb2 as location_pb2
import kpex_protobuf.kpex.r.r_network_pb2 as r_network_pb2
import kpex_protobuf.kpex.request.pex_request_pb2 as pex_request_pb2
from kpex_protobuf.kpex.request.pex_request_pb2 import RExtractionLayers
import kpex_protobuf.kpex.result.pex_result_pb2 as pex_result_pb2

import klayout.db as kdb


# NOTE: the layer of what is within an exclusion marker is the one of the request plus this (see ideal_layer_id),
#       only known to the resistance extraction, which identifies its layers by these IDs
IDEAL_LAYER_ID_OFFSET = LAYER_ID_LIMIT


def _sheets_at(index: RegionIndex, sheets: kdb.Region, box: kdb.Box) -> List[kdb.Polygon]:
    candidates = index.near(sheets, box)
    if box.is_point():
        # Polygon.touches can include a sloping edge less than one DBU away. Polygon.inside uses
        # integer crossings but can miss a vertex where both edges descend (#726). Each hull
        # and hole vertex occurs once as the start of an edge.
        point = box.p1
        return [sheet for sheet in candidates.each()
                if sheet.inside(point) or any(edge.p1 == point for edge in sheet.each_edge())]
    return [sheet for sheet in candidates.each() if sheet.touches(box)]


def ideal_layer_id(layer_id: int) -> int:
    return layer_id + IDEAL_LAYER_ID_OFFSET


# the widths of the polygon ports at a cut, in DBU
CUT_STRIP_WIDTH = 1
ANY_ANGLE_CUT_STRIP_WIDTH = 5
# the length of the polygon port at a cut along a conductor, in µm, see port_of_cut
PORT_LENGTH_ALONG_CONDUCTOR = 1.0


PolygonPortKey = Tuple[int, int]  # (layer ID, port index)

# what the polygon ports of each layer ID are of, None for the ones at a cut (see split_at_exclusions)
PolygonPortTerminals = Dict[int, List[Optional[device_pb2.Device.Terminal]]]


def channel_line(channel: kdb.Polygon, conductor: kdb.Region) -> Optional[TerminalContact]:
    """
    The line along which a MOSFET gate contacts its poly across one of its channels (see RExtractor.terminal_contacts)

    The gate poly continues beyond both ends of the channel width, to its contact and to its end cap or another gate,
    and beyond at most one of the source and drain edges, as over the drift region of an LDMOS.

    :param conductor: the gate poly of the net, at least the polygons that touch the channel
    :return: the line from the source edge to the drain edge of a rectangular channel, across its channel width,
             or None for a channel of another shape, or one whose ends of the channel width are ambiguous: where the
             poly continues beyond both sides of each pair of opposite sides, or of neither
    """
    if not channel.is_box():
        return None
    box = channel.bbox()

    def continues(outside: kdb.Box) -> bool:
        return not (conductor & kdb.Region(outside)).is_empty()

    width_along_x = all(continues(kdb.Box(x, box.bottom, x + 1, box.top)) for x in (box.left - 1, box.right))
    width_along_y = all(continues(kdb.Box(box.left, y, box.right, y + 1)) for y in (box.bottom - 1, box.top))
    if width_along_x and not width_along_y:
        return TerminalContact.LINE_ALONG_Y
    if width_along_y and not width_along_x:
        return TerminalContact.LINE_ALONG_X
    return None


@dataclass
class PinWithinMarker:
    position: kdb.Point
    layer_id: int
    label: Label
    net_name: NetName


@dataclass
class TerminalWithinMarker:
    terminal: device_pb2.Device.Terminal
    layer_id: int
    box: kdb.Box


@dataclass
class IdealPin:
    """
    A pin that is no terminal of the resistance problem, see take_ideal_pins
    """
    position: kdb.Point
    layer_name: LayerName
    label: Label
    net_name: NetName


class ConnectedShapesWithin:
    """
    Which shapes of a net within the blocks are joined there, by metal or vias, regardless of the rest of the net,
    so that a label on them can name the ports of a cut of only these shapes
    """
    def __init__(self,
                 regions_within: Mapping[int, Mapping[LayerName, kdb.Region]],
                 vias_within: Iterable[Tuple[LayerName, LayerName, kdb.Region]],
                 kept_for_vias: Mapping[LayerName, kdb.Region]):
        self.kept_for_vias = kept_for_vias
        self.shapes_by_layer: Dict[LayerName, kdb.Shapes] = defaultdict(kdb.Shapes)
        polygon_count = 0
        for region_by_layer in regions_within.values():
            for layer_name, region in region_by_layer.items():
                for polygon in region.merged().each():
                    self.shapes_by_layer[layer_name].insert(kdb.PolygonWithProperties(polygon.downcast(),
                                                                                      {'id': polygon_count}))
                    polygon_count += 1

        self.polygon_sets = DisjointSets(range(polygon_count))
        for bottom_layer_name, top_layer_name, vias in vias_within:
            for via in vias.each():
                box = via.bbox()
                bottom, top = self.polygon_at(bottom_layer_name, box), self.polygon_at(top_layer_name, box)
                if bottom is not None and top is not None:
                    self.polygon_sets.union(bottom, top)

    def polygon_at(self, layer_name: LayerName, box: kdb.Box) -> Optional[int]:
        """
        :return: the ID of the polygon on the layer with the largest overlap with the box
        """
        area_by_id: Dict[int, int] = {}
        box_region = kdb.Region(box)
        for shape in self.shapes_by_layer[layer_name].each_touching(kdb.Shapes.SRegions, box):
            area = (kdb.Region(shape.polygon) & box_region).area()
            if area > 0:
                area_by_id[shape.property('id')] = area
        return max(sorted(area_by_id), key=area_by_id.get, default=None)

    def set_at(self, layer_name: LayerName, box: kdb.Box) -> Optional[int]:
        """
        :return: the ID of what is joined to the shapes at the box on the layer, None if there are no shapes
        """
        polygon = self.polygon_at(layer_name, box)
        return None if polygon is None else self.polygon_sets.find(polygon)

    def set_at_position(self, layer_name: LayerName, position: kdb.Point) -> Optional[int]:
        """
        :return: the ID of what is joined to the shapes at the position (e.g. of a pin) on the layer,
                 None if there are no shapes
        """
        box = kdb.Box(position, position).enlarged(1, 1)
        # NOTE: where the metal stays for a via from above, what is around it has the position
        kept = self.kept_for_vias.get(layer_name, None)
        if kept is not None:
            for via in kept.interacting(kdb.Region(box)).each():
                box = via.bbox().enlarged(1, 1)
        return self.set_at(layer_name, box)

    def sets_interacting(self, layer_name: LayerName, region: kdb.Region) -> Set[int]:
        """
        :return: the IDs of what is joined to the shapes on the layer that interact with the region
        """
        return {self.polygon_sets.find(shape.property('id'))
                for shape in self.shapes_by_layer[layer_name].each()
                if not kdb.Region(shape.polygon).interacting(region).is_empty()}

    def sets_on_layers(self, layer_names: Collection[LayerName]) -> Set[int]:
        """
        :return: the IDs of what is joined to the shapes on the layers
        """
        return {self.polygon_sets.find(shape.property('id'))
                for layer_name in layer_names
                for shape in self.shapes_by_layer[layer_name].each()}


@dataclass
class NetSplit:
    """
    What split_at_exclusions tells about the network of a net
    """
    # the polygon ports to join without resistance, of the conductors on both sides of a cut
    polygon_port_ties: List[Tuple[PolygonPortKey, PolygonPortKey]] = field(default_factory=list)
    # with ports at the cuts: their polygon ports (by the box of the strip), and what is within the markers
    cut_port_boxes: Dict[PolygonPortKey, kdb.Box] = field(default_factory=dict)
    # the index of the block of each of them
    cut_port_blocks: Dict[PolygonPortKey, int] = field(default_factory=dict)
    # the terminal of a removed device that each of them stands for, if any,
    # and that a cut is on, which it is one node with then, unless a label names the cut
    cut_port_terminals: Dict[PolygonPortKey, device_pb2.Device.Terminal] = field(default_factory=dict)
    terminals_of_cuts: Dict[PolygonPortKey, device_pb2.Device.Terminal] = field(default_factory=dict)
    pins_within: List[PinWithinMarker] = field(default_factory=list)
    terminals_within: List[TerminalWithinMarker] = field(default_factory=list)
    # the shapes within each marker, by its index, by layer
    regions_within: Dict[int, Dict[LayerName, kdb.Region]] = field(default_factory=lambda: defaultdict(dict))
    # the vias between them: the layers below and above them, and the vias
    vias_within: List[Tuple[LayerName, LayerName, kdb.Region]] = field(default_factory=list)
    # the index of the block of each node of the network at a cut, by the ID of the node
    block_of_node_id: Dict[int, int] = field(default_factory=dict)
    # the blocks with ports that a conductor goes on from one to another, without a cut between them
    abutting_block_indexes: Set[int] = field(default_factory=set)
    # the vias across a cut by the layer of the conductor below or above them, whose metal stays outside the block
    kept_for_vias: Dict[LayerName, kdb.Region] = field(default_factory=dict)
    # whether a conductor goes on beside a block along a cut, see port_of_cut
    has_cut_along_conductor: bool = False


def keep_pins_of_top_circuit(net_name: NetName,
                             vertex_ports: Dict[int, List[kdb.Point]],
                             vertex_port_pins: Dict[int, List[Tuple[Label, NetName]]],
                             port_label_keys: Optional[Set[PortLabelKey]] = None):
    """
    Keeps the labels of the hierarchy that are pins of the top circuit, like the ports of its LVS netlist:
    a label in a subcell is none on a net that KLayout named after the labels of its own circuit (#403),
    and the first one of a net that no label names (e.g. with labels in subcells only) is the node of its port

    NOTE: after the split at the exclusions, as a label within a marker names the port of the model there,
          also in a subcell (e.g. of an inductor)
    """
    if port_label_keys is not None:
        for layer_id in list(vertex_port_pins):
            # NOTE: exclusion markers can move a pin to an ideal copy of its conductor layer
            original_layer_id = layer_id % IDEAL_LAYER_ID_OFFSET
            kept = [(point, pin) for point, pin in zip(vertex_ports[layer_id], vertex_port_pins[layer_id])
                    if (original_layer_id, point.x, point.y, pin[0]) in port_label_keys]
            vertex_ports[layer_id] = [point for point, _ in kept]
            vertex_port_pins[layer_id] = [pin for _, pin in kept]
    labels = {pin[0] for pins in vertex_port_pins.values() for pin in pins}
    if not labels:
        return
    pin_labels = {label for label in labels if label_names_net(label, net_name)} or {min(labels)}
    for layer_id in list(vertex_port_pins):
        kept = [(point, pin)
                for point, pin in zip(vertex_ports[layer_id], vertex_port_pins[layer_id])
                if pin[0] in pin_labels]
        if kept:
            vertex_ports[layer_id] = [point for point, _ in kept]
            vertex_port_pins[layer_id] = [pin for _, pin in kept]
        else:
            del vertex_ports[layer_id]
            del vertex_port_pins[layer_id]


def port_of_cut(strip: kdb.PolygonWithProperties,
                conductor_near: Callable[[kdb.Box], kdb.Region],
                strip_width: int,
                port_length: int) -> kdb.PolygonWithProperties:
    """
    A polygon port is one node. So it's the whole strip where a conductor enters a block, across the current,
    also of a wide wire. But where the conductor goes on beyond the ends of the strip, the strip is along the current,
    beside metal that it would short (a port can't stand for a model in parallel to that metal),
    so then it's a short piece in the middle of the longest edge of the strip

    :param strip: of a conductor along the cut
    :param conductor_near: the polygons of the conductor at a box
    :param strip_width: of the strip
    :param port_length: of the short piece, in DBU
    """
    box = strip.bbox()
    if box.width() >= box.height():
        ends = (kdb.Box(box.left - 1, box.bottom, box.left, box.top),
                kdb.Box(box.right, box.bottom, box.right + 1, box.top))
    else:
        ends = (kdb.Box(box.left, box.bottom - 1, box.right, box.bottom),
                kdb.Box(box.left, box.top, box.right, box.top + 1))
    if not strip.is_rectilinear() or all((conductor_near(end) & kdb.Region(end)).is_empty() for end in ends):
        return strip

    edge = max(strip.each_edge(), key=lambda e: e.length())
    if edge.length() <= port_length:
        return strip
    middle = kdb.Point((edge.x1 + edge.x2) // 2, (edge.y1 + edge.y2) // 2)
    half_length = port_length // 2
    window = kdb.Box(middle.x - half_length, middle.y - strip_width, middle.x + half_length, middle.y + strip_width) \
        if edge.dy() == 0 else \
        kdb.Box(middle.x - strip_width, middle.y - half_length, middle.x + strip_width, middle.y + half_length)
    return next((kdb.Region(strip.downcast()) & kdb.Region(window)).each())


class RExtractor:
    def __init__(self,
                 solver: ResistanceSolver,
                 exclusions: Optional[Exclusions] = None):
        """
        :param solver: computes the resistor network of each net (e.g. KLayoutResistanceSolver)
        :param exclusions: within these, the network has no resistances (see split_at_exclusions)
        """
        self.solver = solver
        self.exclusions = exclusions

    @staticmethod
    def add_ideal_layers(layers: RExtractionLayers):
        """
        Adds a copy without resistance of each conductor and via, for what is within an exclusion marker
        (see split_at_exclusions)
        """
        for conductor in list(layers.conductors):
            ideal = layers.conductors.add()
            ideal.CopyFrom(conductor)
            ideal.layer.id = ideal_layer_id(conductor.layer.id)
            ideal.sheet_resistance_ohm_per_square = 0
        for via in list(layers.vias):
            ideal = layers.vias.add()
            ideal.CopyFrom(via)
            ideal.layer.id = ideal_layer_id(via.layer.id)
            ideal.bottom_conductor.id = ideal_layer_id(via.bottom_conductor.id)
            ideal.top_conductor.id = ideal_layer_id(via.top_conductor.id)
            ideal.resistance_ohm_um2 = 0

    @staticmethod
    def node_name(node: ResistanceNode, layer_name: LayerName, index: int) -> str:
        """
        The name of a node of the resistor network, unique within the network (but pins),
        e.g. $1.li1 (internal node), P0.poly (polygon port), V0.met1 (vertex port)

        NOTE: KLayout names a node after its layer index (e.g. $1.17), but the layer indexes depend on
              the order KLayout creates the LVS layers in, which differs from run to run

        :param index: the port index of a port, the index of an internal node (see internal_node_indexes)
        """
        match node.kind:
            case ResistanceNodeKind.INTERNAL:
                prefix = '$'
            case ResistanceNodeKind.POINT_TERMINAL:
                prefix = 'V'
            case ResistanceNodeKind.POLYGON_TERMINAL:
                prefix = 'P'
            case _:
                raise NotImplementedError(f"Naming a resistance node of kind {node.kind!r}")
        return f"{prefix}{index}.{layer_name}"

    @staticmethod
    def terminal_contacts(polygon_ports: Dict[int, List[kdb.Polygon]],
                          polygon_port_device_terminals: PolygonPortTerminals,
                          regions: Dict[int, kdb.Region]) -> Dict[int, Dict[int, TerminalContact]]:
        """
        The polygon ports that contact their conductor elsewhere than at the center of their box: the channels of
        MOSFET gates along a line, and the plates of MIM capacitors across their area. The others, also a channel or a
        plate that is no rectangle, contact it at the center of their box.

        A MOSFET gate contacts its poly along the line from the source edge to the drain edge at half the channel width
        (see channel_line). Along the channel width, the gate poly carries the current that charges the gate. The
        resistance to the line is the far-end Elmore value of the poly over the channel, `R_sh·W/(2L)` for a gate
        contacted on one side and `R_sh·W/(4L)` on both. The device sees the mean potential of its gate, `R_sh·W/(3L)`
        and `R_sh·W/(12L)`, `R_sh·W/(6L)` below the line in either case (#1025). Unlike a point at the center of the
        channel, whose spreading resistance grows where the grid around it is refined (#1027), the line converges.

        The current of a MIM capacitor is distributed over its plates, where a point at their center would concentrate
        it. As one node with the vias and pins on it, a plate adds no resistance of its own, only that of its conductor
        around it. That is a lower bound of the resistance to the mean potential of the plate (#1025). A model of a
        black-boxed capacitor can have the part it lacks (e.g. as a resistor in series), which thus doesn't count twice.
        A white-boxed capacitor lacks it, and so does current that only passes under a plate.

        :param polygon_ports: by layer ID
        :param polygon_port_device_terminals: what the polygon ports are of, None for the ones at a cut
        :param regions: the shapes of the net, by layer ID
        :return: by layer ID and port index
        """
        contacts: Dict[int, Dict[int, TerminalContact]] = {}
        conductors_near = RegionIndex(merged=False)  # a net can have thousands of channels (#1077)
        for layer_id, ports in polygon_ports.items():
            for index, (port, terminal) in enumerate(zip(ports, polygon_port_device_terminals[layer_id])):
                if terminal is None:
                    continue
                match terminal.kind:
                    case device_pb2.Device.Terminal.KIND_UNSPECIFIED:
                        continue
                    case device_pb2.Device.Terminal.KIND_MOSFET_GATE:
                        line = channel_line(port, conductors_near.near(regions[layer_id],
                                                                       port.bbox().enlarged(1, 1)))
                        if line is not None:
                            contacts.setdefault(layer_id, {})[index] = line
                    case device_pb2.Device.Terminal.KIND_MIM_CAPACITOR_PLATE:
                        if port.is_box():
                            contacts.setdefault(layer_id, {})[index] = TerminalContact.AREA
                    case _:
                        raise NotImplementedError(f"Contacting device terminal {terminal.name} of device "
                                                  f"{terminal.device_id} of kind {terminal.kind}")
        return contacts

    def split_at_exclusions(self,
                            layers: RExtractionLayers,
                            regions: Dict[int, kdb.Region],
                            vertex_ports: Dict[int, List[kdb.Point]],
                            vertex_port_pins: Dict[int, List[Tuple[Label, NetName]]],
                            polygon_ports: Dict[int, List[kdb.Polygon]],
                            polygon_port_device_terminals: PolygonPortTerminals,
                            layer_names: Dict[int, LayerName],
                            dbu: float) -> NetSplit:
        """
        Takes the shapes of a net within the exclusion markers out of its network.
        A polygon port on the conductor beside each cut is its node, as a whole cut is one node, also of a wide wire.

        Either these become ports of the netlist, for the model of what the markers stand for,
        like the device terminals within the markers, which the model connects then.

        Or the shapes go to layers without resistance (ideal_layer_id), so that the extraction still tells what they
        connect, with their pins and device terminals, and a polygon port on them joins each cut to them.

        NOTE: classify each piece of a nonconvex via by the same contact used for its resistance nodes.
              A piece outside a block keeps its full resistance and landing metal, even if it crosses the block.
              Partition before classification so a marker in a ring's empty hole cannot remove the ring.

        :param layers: the conductors and vias, with their ideal copies
        :param regions: the shapes of the net by layer ID
        :param vertex_ports: the pins by layer ID
        :param vertex_port_pins: what the pins are of, by layer ID
        :param polygon_ports: the device terminals by layer ID
        :param polygon_port_device_terminals: what the polygon ports are of
        :param layer_names: the canonical names of the conductors and vias, by layer ID
        :param dbu: the size of the grid unit of the coordinates, in µm
        """
        split = NetSplit()
        exclusions = self.exclusions

        def is_ideal(layer_id: int) -> bool:
            return layer_id >= IDEAL_LAYER_ID_OFFSET

        # NOTE: the device terminals of the removed devices are no ports of devices anymore
        removed_terminals: List[Tuple[int, kdb.Polygon, device_pb2.Device.Terminal]] = []
        removed_terminal_shapes: Dict[int, kdb.Shapes] = defaultdict(kdb.Shapes)
        for layer_id in list(polygon_ports):
            ports_and_terminals = list(zip(polygon_ports.pop(layer_id), polygon_port_device_terminals.pop(layer_id)))
            for port, terminal in ports_and_terminals:
                if terminal.device_id in exclusions.removed_device_blocks:
                    removed_terminal_shapes[layer_id].insert(kdb.PolygonWithProperties(
                        port, {'terminal': len(removed_terminals)}))
                    removed_terminals.append((layer_id, port, terminal))
                else:
                    polygon_ports[layer_id].append(port)
                    polygon_port_device_terminals[layer_id].append(terminal)

        kept_for_vias: Dict[int, kdb.Region] = defaultdict(kdb.Region)
        for via in {v.layer.id: v for v in layers.vias if not is_ideal(v.layer.id)}.values():
            shapes = regions.get(via.layer.id, None)
            # NOTE: most nets are far from the blocks
            if shapes is None or not shapes.bbox().touches(exclusions.bbox):
                continue
            shapes = exclusion_via_cuts(shapes)
            bottom_layer_name = layer_names[via.bottom_conductor.id]
            top_layer_name = layer_names[via.top_conductor.id]
            # NOTE: within a block on both of its conductors
            box = shapes.bbox()
            within_tie = polygons_by_center_inside(shapes, exclusions.mask_near(box, bottom_layer_name, ports=False) &
                                                   exclusions.mask_near(box, top_layer_name, ports=False))
            within_ports = polygons_by_center_inside(shapes, exclusions.mask_near(box, bottom_layer_name, ports=True) &
                                                     exclusions.mask_near(box, top_layer_name, ports=True))
            if not within_tie.is_empty():
                regions[ideal_layer_id(via.layer.id)] = within_tie
            if not within_ports.is_empty():
                split.vias_within.append((bottom_layer_name, top_layer_name, within_ports))
            rest = shapes.not_in(within_tie)
            rest.merged_semantics = shapes.merged_semantics
            rest = rest.not_in(within_ports)
            rest.merged_semantics = shapes.merged_semantics
            regions[via.layer.id] = rest
            across = rest.interacting(exclusions.mask_near(box, bottom_layer_name) +
                                      exclusions.mask_near(box, top_layer_name))
            kept_for_vias[via.bottom_conductor.id] += across
            kept_for_vias[via.top_conductor.id] += across

        for layer_id in sorted({c.layer.id for c in layers.conductors if not is_ideal(c.layer.id)}):
            shapes = regions.get(layer_id, None)
            if shapes is None or not shapes.bbox().touches(exclusions.bbox):
                continue
            layer_name = layer_names[layer_id]
            box = shapes.bbox()
            mask_ports = exclusions.mask_near(box, layer_name, ports=True) - kept_for_vias[layer_id]
            mask_tie = exclusions.mask_near(box, layer_name, ports=False) - kept_for_vias[layer_id] - mask_ports
            within_ports = shapes & mask_ports
            within_tie = shapes & mask_tie
            if within_tie.is_empty() and within_ports.is_empty():
                continue
            # NOTE: without the masks rather than what is within them, as any-angle edges round differently,
            #       which leaves slivers along the cuts otherwise, that join what is on both sides of a block
            outside = shapes - mask_ports - mask_tie
            ideal_id = ideal_layer_id(layer_id)
            regions[layer_id] = outside
            split.kept_for_vias[layer_name] = kept_for_vias[layer_id]
            if not within_tie.is_empty():
                regions[ideal_id] = within_tie
            for polygon in within_ports.merged().each():
                block_indexes = exclusions.block_indexes_with_ports_within(kdb.Region(polygon.downcast()), layer_name)
                if len(block_indexes) > 1:
                    split.abutting_block_indexes.update(block_indexes)
                region_by_layer = split.regions_within[block_indexes[0]]
                region_by_layer.setdefault(layer_name, kdb.Region()).insert(polygon.downcast())

            # NOTE: the pins and device terminals go with the conductor they are on, those on both to both of them,
            #       which are one node, as the ports of a device terminal are
            for point, pin in zip(vertex_ports.pop(layer_id, []), vertex_port_pins.pop(layer_id, [])):
                label_box = kdb.Region(kdb.Box(point, point).enlarged(1, 1))
                # NOTE: a pin of a cut cell is none of the top cell, but it names the port of the model,
                #       also where its metal stays for a via from above, which can land on it
                if exclusions.is_only_label_of_cut_cell(pin[0], point) and \
                        not (label_box & exclusions.mask_near(label_box.bbox(), layer_name, ports=True)).is_empty():
                    continue
                if not (label_box & outside).is_empty():
                    vertex_ports[layer_id].append(point)
                    vertex_port_pins[layer_id].append(pin)
                elif not (label_box & within_ports).is_empty():
                    split.pins_within.append(PinWithinMarker(point, layer_id, *pin))
                else:
                    vertex_ports[ideal_id].append(point)
                    vertex_port_pins[ideal_id].append(pin)

            def add_port(port_layer_id: int,
                         polygon: kdb.Polygon,
                         device_terminal: Optional[device_pb2.Device.Terminal] = None) -> PolygonPortKey:
                polygon_ports[port_layer_id].append(polygon.downcast())
                polygon_port_device_terminals[port_layer_id].append(device_terminal)
                return port_layer_id, len(polygon_ports[port_layer_id]) - 1

            for port, terminal in zip(polygon_ports.pop(layer_id, []), polygon_port_device_terminals.pop(layer_id, [])):
                port_region = kdb.Region(port)
                part_tie = port_region & within_tie
                part_ports = port_region & within_ports
                for polygon in (port_region - part_tie - part_ports).each():
                    add_port(layer_id, polygon, terminal)
                for polygon in part_tie.each():
                    add_port(ideal_id, polygon, terminal)
                for polygon in part_ports.each():
                    split.terminals_within.append(TerminalWithinMarker(terminal, layer_id, polygon.bbox()))

            # NOTE: strips of 1 dbu, like the device terminals that abut a conductor
            #       (see KLayoutExtractionContext.terminal_region_on_net),
            #       wider at any angle, where the extractor can't split such a narrow polygon into triangles
            strip_width = CUT_STRIP_WIDTH if (outside + within_ports + within_tie).non_rectilinear().is_empty() \
                else ANY_ANGLE_CUT_STRIP_WIDTH
            around_ports = within_ports.sized(strip_width)

            # NOTE: also where what is within a marker without ports goes on into a block with ports
            conductors_near = RegionIndex()
            for strip_layer_id, conductor in ((layer_id, outside), (ideal_id, within_tie)):
                for strip in (conductor & around_ports).merged().each():
                    port = port_of_cut(strip, lambda box: conductors_near.near(conductor, box), strip_width,
                                       round(PORT_LENGTH_ALONG_CONDUCTOR / dbu))
                    split.has_cut_along_conductor |= port.bbox() != strip.bbox()
                    key = add_port(strip_layer_id, port)
                    split.cut_port_boxes[key] = port.bbox()
                    split.cut_port_blocks[key] = exclusions.block_index_with_ports_at(port.bbox(), layer_name)
                    for shape in removed_terminal_shapes[layer_id].each_touching(kdb.Shapes.SRegions, port.bbox()):
                        terminal = removed_terminals[shape.property('terminal')][2]
                        if exclusions.removed_device_blocks[terminal.device_id] == split.cut_port_blocks[key] and \
                                not (kdb.Region(shape.polygon) & kdb.Region(port.downcast())).is_empty():
                            split.terminals_of_cuts[key] = terminal
                            break
            for outside_strip in (outside & within_tie.sized(strip_width) - around_ports).merged().each():
                outside_key = add_port(layer_id, outside_strip)
                for within_strip in (within_tie & kdb.Region(outside_strip).sized(strip_width)).merged().each():
                    split.polygon_port_ties.append((outside_key, add_port(ideal_id, within_strip)))

        # NOTE: a removed device stands for what its model has, and where it meets the rest of its net is a port,
        #       e.g. the terminal of a coil on its lead outside its marker
        conductor_layer_ids = {c.layer.id for c in layers.conductors}
        for layer_id, port, terminal in removed_terminals:
            shapes = regions.get(layer_id, None)
            if layer_id not in conductor_layer_ids or shapes is None or shapes.is_empty():
                continue  # NOTE: e.g. the bulk of a transistor on the substrate
            for polygon in (kdb.Region(port) & shapes).merged().each():
                polygon_ports[layer_id].append(polygon.downcast())
                polygon_port_device_terminals[layer_id].append(None)
                key = (layer_id, len(polygon_ports[layer_id]) - 1)
                split.cut_port_boxes[key] = polygon.bbox()
                split.cut_port_blocks[key] = exclusions.removed_device_blocks[terminal.device_id]
                split.cut_port_terminals[key] = terminal
        return split

    @staticmethod
    def sets_of_cuts(split: NetSplit,
                     connected_shapes: ConnectedShapesWithin,
                     layer_names: Dict[int, LayerName]) -> Dict[PolygonPortKey, int]:
        """
        :return: what is joined to the shapes within the blocks at each cut, by its polygon port,
                 a cut without such shapes has none (e.g. of a terminal of a removed device, on a wire to its block)
        """
        sets_of_cuts: Dict[PolygonPortKey, int] = {}
        for key, cut_box in split.cut_port_boxes.items():
            cut_set = connected_shapes.set_at(layer_names[key[0]], cut_box.enlarged(1, 1))
            if cut_set is not None:
                sets_of_cuts[key] = cut_set
        return sets_of_cuts

    def exclusion_port_names(self,
                             net_name: NetName,
                             split: NetSplit,
                             connected_shapes: ConnectedShapesWithin,
                             sets_of_cuts: Mapping[PolygonPortKey, int],
                             layer_names: Dict[int, LayerName],
                             labels_outside: Collection[Label]) -> Tuple[Dict[PolygonPortKey, str], Dict[int, str]]:
        """
        The names of the ports of a net at the exclusion blocks: a cut has the name of the pin of the net
        within the block that is nearest to it (e.g. of a lead of a coil), otherwise <net>__<block>_<number>,
        like the device terminals within the markers.

        At a cut cell, it can also be a label of the cell on the net, <block>__<label>, also for several cuts,
        as these are one pin of its model, or the terminal of a device of it that the cut is on,
        <block>__<terminal>, numbered if devices have several such nodes, otherwise <block>__<net>_<number>

        A pin or a label only names a cut of the shapes it is joined to within the block, as a port is one node.
        So does a pin of a label the net also has outside the block only when that isn't the same name,
        which would be one node with that pin

        :param connected_shapes: of the shapes within the blocks
        :param sets_of_cuts: see sets_of_cuts
        :param labels_outside: the labels of the pins of the net outside the blocks
        :return: the names of the cuts by their polygon ports,
                 and the names of the device terminals within the markers by their indexes in split.terminals_within
        """
        blocks = self.exclusions.blocks
        safe_net_name = re.sub(r'[^A-Za-z0-9_]', '_', net_name)  # NOTE: e.g. A,B of several labels, $2 of none

        def block_index_of_pin(pin: PinWithinMarker) -> int:
            return self.exclusions.block_index_with_ports_at(kdb.Box(pin.position, pin.position),
                                                             layer_names[pin.layer_id])

        cut_keys = sorted(split.cut_port_boxes,
                          key=lambda key: (split.cut_port_blocks[key],
                                           split.cut_port_boxes[key].bottom, split.cut_port_boxes[key].left,
                                           layer_names[key[0]]))

        def distance(position: kdb.Point, box: kdb.Box) -> float:
            center = box.center()
            return math.hypot(position.x - center.x, position.y - center.y)

        # the candidates of the names of each cut: whether on another layer, the distance, the name
        candidates_by_cut: Dict[PolygonPortKey, List[Tuple[bool, float, str]]] = defaultdict(list)
        pin_sets = [connected_shapes.set_at_position(layer_names[pin.layer_id], pin.position)
                    for pin in split.pins_within]
        labels_with_sets = {block_index: [(label, connected_shapes.set_at_position(label.layer_name, label.position))
                                          for label in self.labels_at_shapes(block_index, split)]
                            for block_index in set(split.cut_port_blocks.values())}
        for key in cut_keys:
            # NOTE: a port at the terminal of a removed device is named after that terminal
            if key in split.cut_port_terminals:
                continue
            block_index = split.cut_port_blocks[key]
            cut_box = split.cut_port_boxes[key]
            cut_set = sets_of_cuts.get(key, None)
            if cut_set is None:
                continue
            for pin, pin_set in zip(split.pins_within, pin_sets):
                if pin_set == cut_set and pin.label not in labels_outside and block_index_of_pin(pin) == block_index:
                    candidates_by_cut[key].append((pin.layer_id != key[0],
                                                   distance(pin.position, cut_box),
                                                   pin.label))
            for label, label_set in labels_with_sets[block_index]:
                if label_set == cut_set:
                    candidates_by_cut[key].append((label.layer_name != layer_names[key[0]],
                                                   distance(label.position, cut_box),
                                                   f"{blocks[block_index].name}__{label.text}"))

        # NOTE: the nearest pairs first, on the layer of the pin before others, each pin names one cut
        names_by_cut: Dict[PolygonPortKey, str] = {}
        names_left = {candidate[2] for candidates in candidates_by_cut.values() for candidate in candidates}
        for _, _, name, _, key in sorted((*candidate, index, key)
                                         for index, key in enumerate(cut_keys)
                                         for candidate in candidates_by_cut[key]):
            if name in names_left and key not in names_by_cut:
                names_by_cut[key] = name
                names_left.discard(name)

        numbers: Counter[int] = Counter()
        taken_names: Set[str] = {candidate[2] for candidates in candidates_by_cut.values() for candidate in candidates}
        taken_names.update(labels_outside)
        taken_names.update(pin.label for pin in split.pins_within)

        def numbered_name(block_index: int) -> str:
            while True:
                number = numbers[block_index]
                numbers[block_index] += 1
                name = f"{blocks[block_index].name}__{safe_net_name}_{number}" \
                    if blocks[block_index].kind == BlockKind.CUT else \
                    f"{safe_net_name}__{blocks[block_index].name}_{number}"
                if name not in taken_names:
                    taken_names.add(name)
                    return name

        for key in cut_keys:
            if key in names_by_cut:
                continue
            block_index = split.cut_port_blocks[key]
            cut_candidates = [c for c in candidates_by_cut[key] if c[2].startswith(f"{blocks[block_index].name}__")]
            if blocks[block_index].kind == BlockKind.CUT and cut_candidates:
                names_by_cut[key] = min(cut_candidates)[2]
            elif key not in split.cut_port_terminals and key not in split.terminals_of_cuts:
                names_by_cut[key] = numbered_name(block_index)

        names_by_cut.update(self.terminal_port_names(split, [key for key in cut_keys if key not in names_by_cut],
                                                     taken_names))

        def name_at_terminal_of_removed_device(within: TerminalWithinMarker) -> Optional[str]:
            # NOTE: a diffusion on which a terminal of a removed device also is, which needs no second port
            for key, terminal_box in split.cut_port_boxes.items():
                if key in split.cut_port_terminals and key[0] == within.layer_id and terminal_box.touches(within.box):
                    return names_by_cut[key]
            return None

        # NOTE: the polygons of a device terminal are one port
        names_by_terminal: Dict[Tuple[int, int], str] = {}
        names_by_terminal_index: Dict[int, str] = {}
        for index, within in enumerate(split.terminals_within):
            key = (within.terminal.device_id, within.terminal.terminal_id)
            if key not in names_by_terminal:
                names_by_terminal[key] = name_at_terminal_of_removed_device(within) or \
                    numbered_name(self.exclusions.block_index_with_ports_at(within.box, layer_names[within.layer_id]))
            names_by_terminal_index[index] = names_by_terminal[key]
        return names_by_cut, names_by_terminal_index

    def labels_at_shapes(self, block_index: int, split: NetSplit) -> List[BlockLabel]:
        """
        :return: the labels of the block at the shapes of the net within it,
                 also at its metal kept for vias, which can be in a hole of them or beside them
        """
        labels: Dict[int, BlockLabel] = {}
        for layer_name, region in split.regions_within.get(block_index, {}).items():
            for shapes in (region, split.kept_for_vias.get(layer_name, None)):
                if shapes is not None:
                    for polygon in shapes.merged().each():
                        labels.update(self.exclusions.labels_at(block_index, layer_name, polygon.bbox()))
        return [labels[index] for index in sorted(labels)]

    def terminal_port_names(self,
                            split: NetSplit,
                            keys: Sequence[PolygonPortKey],
                            taken_names: Set[str]) -> Dict[PolygonPortKey, str]:
        """
        A port is one node: of a terminal of a device, also of several polygons,
        and of the terminals of that name of the other devices of the block on the same polygon

        :param keys: the polygon ports at the terminals of removed devices
        :param taken_names: the names of the other ports of the net, to which these go too
        :return: their names, <block>__<terminal>, numbered if the block has several such nodes on the net
        """
        blocks = self.exclusions.blocks
        terminals = {**split.terminals_of_cuts, **split.cut_port_terminals}
        ports = DisjointSets(keys)
        first_key_by_node: Dict[Hashable, PolygonPortKey] = {}
        for key in keys:
            terminal = terminals[key]
            for node in ((terminal.device_id, terminal.terminal_id),
                         (split.cut_port_blocks[key], terminal.name, key[0], split.cut_port_boxes[key])):
                ports.union(key, first_key_by_node.setdefault(node, key))

        roots_by_name: Dict[str, List[PolygonPortKey]] = defaultdict(list)
        for key in keys:
            name = f"{blocks[split.cut_port_blocks[key]].name}__{terminals[key].name}"
            root = ports.find(key)
            if root not in roots_by_name[name]:
                roots_by_name[name].append(root)

        name_by_root: Dict[PolygonPortKey, str] = {}
        for name, roots in roots_by_name.items():
            if len(roots) == 1 and name not in taken_names:
                name_by_root[roots[0]] = name
                taken_names.add(name)
                continue
            numbers = (f"{name}_{number}" for number in itertools.count())
            for root in roots:
                name_by_root[root] = next(number for number in numbers if number not in taken_names)
                taken_names.add(name_by_root[root])
        return {key: name_by_root[ports.find(key)] for key in keys}

    @staticmethod
    def shorted_nodes(resistor_network: ResistanceNetwork) -> DisjointSets:
        """
        :return: the IDs of the nodes, joined where the solver shorts them (by an element without resistance)

        NOTE: KLayout shorts the ports of a polygon at the same coordinate along its long axis (square counting),
              in an order that can differ from run to run, and attaches the resistors on either side to the first
              and the last of them, e.g. at the met1 contacts of HVT_C1 of cap_var_lvt_w1_l2_hvt_w2_l0p5 (#792)
        """
        shorted = DisjointSets(rn.node_id for rn in resistor_network.nodes)
        for el in resistor_network.elements:
            if el.resistance == 0.0:
                shorted.union(el.node_id_a, el.node_id_b)
        return shorted

    @staticmethod
    def parallel_resistance(resistances: Sequence[float]) -> float:
        """
        :param resistances: of resistors in parallel, finite and nonzero, of either sign (see ResistanceElement)
        :return: their resistance, infinite where their conductances cancel or it exceeds the largest float
        """
        if len(resistances) == 1:
            return resistances[0]
        if all(r > 0.0 for r in resistances) or all(r < 0.0 for r in resistances):
            # NOTE: the conductance of a tiny resistance overflows, e.g. of 1e-310 Ω. Relative to the conductance
            #       of a power of two at most the smallest resistance, none does, and their sum can't either.
            #       Scaling by a power of two is exact, so the result is the same as of the conductances themselves
            #       where those are normal floats. Conductances of one sign don't cancel, so the rounding of each
            #       stays within that of their sum
            scale = math.ldexp(1.0, math.frexp(min(abs(r) for r in resistances))[1] - 1)
            return scale / math.fsum(scale / r for r in resistances)
        # NOTE: conductances of either sign can cancel, which leaves only the rounding of each one, or loses a
        #       small one to it, so they add up exactly, and the resistance is rounded once
        conductance = sum(1 / Fraction(r) for r in resistances)
        if conductance == 0:
            return math.inf
        try:
            return float(1 / conductance)
        except OverflowError:
            return math.inf

    @classmethod
    def resistances_between_shorted_nodes(cls,
                                          net_name: NetName,
                                          resistor_network: ResistanceNetwork,
                                          shorted: DisjointSets) -> Dict[Tuple[int, int], float]:
        """
        The resistances between the sets of shorted nodes, whichever of their nodes the solver attaches a resistor
        to: the resistors between two sets in parallel as one

        :param shorted: the nodes that the solver shorts (see shorted_nodes)
        :return: the resistances, by the roots of the sets of the resistors, the lower first
        :raise RExtractionTechError: where resistors in parallel have no finite resistance
        """
        parallel: Dict[Tuple[int, int], List[float]] = defaultdict(list)
        for el in resistor_network.elements:
            root_a, root_b = sorted(shorted.find(node_id) for node_id in (el.node_id_a, el.node_id_b))
            if root_a != root_b:  # NOTE: else shorted, by this element or others
                parallel[(root_a, root_b)].append(el.resistance)
        resistances: Dict[Tuple[int, int], float] = {}
        for (root_a, root_b), rs in parallel.items():
            resistance = cls.parallel_resistance(rs)
            if not math.isfinite(resistance):
                raise RExtractionTechError(
                    f"The resistance network of net '{net_name}' has resistors of {', '.join(map(str, rs))} Ω "
                    f"in parallel between nodes {root_a} and {root_b}, whose conductances cancel: "
                    f"their resistance is {resistance} Ω")
            resistances[(root_a, root_b)] = resistance
        return resistances

    @staticmethod
    def resistances_between_nodes(shorted: DisjointSets,
                                  resistances: Dict[Tuple[int, int], float],
                                  node_ids: Dict[int, int]) -> Dict[Tuple[int, int], float]:
        """
        The resistors of the result: each at the lowest node ID of the shorted nodes at either end,
        and the shorts from the lowest node ID of the shorted nodes to each other one

        :param shorted: the nodes that the solver shorts (see shorted_nodes)
        :param resistances: between the sets of shorted nodes (see resistances_between_shorted_nodes)
        :param node_ids: the node IDs of the result, by the node IDs of the solver, of the nodes kept
        :return: the resistances, by the node IDs of the resistors, the lower first
        """
        node_ids_by_root: Dict[int, List[int]] = defaultdict(list)
        for solver_node_id, node_id in node_ids.items():
            node_ids_by_root[shorted.find(solver_node_id)].append(node_id)
        lowest_node_ids = {root: min(ids) for root, ids in node_ids_by_root.items()}

        resistances_by_node_ids: Dict[Tuple[int, int], float] = {}
        for (root_a, root_b), resistance in resistances.items():
            if root_a not in lowest_node_ids:
                continue  # NOTE: left out, and so is b, of the same piece
            node_id_a, node_id_b = sorted((lowest_node_ids[root_a], lowest_node_ids[root_b]))
            resistances_by_node_ids[(node_id_a, node_id_b)] = resistance
        for root, ids in node_ids_by_root.items():
            for node_id in ids:
                if node_id != lowest_node_ids[root]:
                    resistances_by_node_ids[(lowest_node_ids[root], node_id)] = 0.0
        return resistances_by_node_ids

    def ordered_nodes(self,
                      resistor_network: ResistanceNetwork,
                      layer_names: Dict[int, LayerName],
                      shorted: DisjointSets,
                      resistances: Dict[Tuple[int, int], float]) -> List[ResistanceNode]:
        """
        The nodes of a resistor network in the order of their layers, the ports by their indexes,
        the internal nodes by their locations, nodes of the same location by their sets of shorted nodes:
        by the locations of the set, then by the resistances to the other sets and their locations

        NOTE: KLayout creates the nodes and elements in an order that can differ from run to run (the internal nodes
              with KLayout 0.30.12, the elements with 0.30.14), and their object IDs are addresses.
              The internal nodes are named after their index in this order,
              and their names decide ties in the distribution of the capacitances (#286).
              The nodes and elements of the result are numbered in this order, so that identical extractions
              give the same IDs (#792)

        :param shorted: the nodes that the solver shorts, whose resistors can be at any of them (see shorted_nodes)
        :param resistances: between the sets of shorted nodes (see resistances_between_shorted_nodes)
        """
        def location(rn: ResistanceNode) -> Tuple[LayerName, int, int, int, int, int, int]:
            if rn.kind is not ResistanceNodeKind.INTERNAL:
                # NOTE: a terminal by its index, as KLayout's location of a vertex port can differ from run to run
                return layer_names[rn.layer_id], rn.kind.value, rn.terminal_index, 0, 0, 0, 0
            (x1, y1), (x2, y2) = rn.location
            return layer_names[rn.layer_id], rn.kind.value, -1, x1, y1, x2, y2

        nodes = list(resistor_network.nodes)
        roots = {rn.node_id: shorted.find(rn.node_id) for rn in nodes}
        locations = {rn.node_id: location(rn) for rn in nodes}
        locations_by_root: Dict[int, List[Tuple]] = defaultdict(list)
        for node_id, root in roots.items():
            locations_by_root[root].append(locations[node_id])
        shorted_locations = {root: tuple(sorted(set_locations)) for root, set_locations in locations_by_root.items()}

        # NOTE: the resistances at each set of shorted nodes, with the locations of the set at the other end
        connections: Dict[int, List[Tuple[float, Tuple]]] = defaultdict(list)
        for (root_a, root_b), resistance in resistances.items():
            connections[root_a].append((resistance, shorted_locations[root_b]))
            connections[root_b].append((resistance, shorted_locations[root_a]))

        # NOTE: one per set, shared by its nodes, as a set can have many (e.g. the vias on a plate)
        set_keys = {root: (set_locations, tuple(sorted(connections[root])))
                    for root, set_locations in shorted_locations.items()}
        return sorted(nodes, key=lambda rn: (locations[rn.node_id], set_keys[roots[rn.node_id]]))

    def extract(self, rex_request: pex_request_pb2.RExtractionRequest) -> pex_result_pb2.RExtractionResult:
        rex_result = pex_result_pb2.RExtractionResult()

        check_request(rex_request)
        dbu = rex_request.database_unit_um
        shapes_converter = ShapesConverter(dbu=dbu)
        circuit_net_names = set(rex_request.circuit_net_names)
        layers = RExtractionLayers()
        layers.CopyFrom(rex_request.layers)
        if self.exclusions is not None:
            self.add_ideal_layers(layers)

        # dicts keyed by id / klayout_index
        layer_names: Dict[int, LayerName] = {}

        wire_layer_ids: Set[int] = set()
        via_layer_ids: Set[int] = set()

        for c in layers.conductors:
            layer_names[c.layer.id] = c.layer.canonical_layer_name
            wire_layer_ids.add(c.layer.id)

        for v in layers.vias:
            layer_names[v.layer.id] = v.layer.canonical_layer_name
            via_layer_ids.add(v.layer.id)

        # NOTE: the nodes of a layer are named after it, and those of an ideal layer have to differ from them
        node_layer_names: Dict[int, str] = {layer_id: f"{name}.excluded" if layer_id >= IDEAL_LAYER_ID_OFFSET else name
                                            for layer_id, name in layer_names.items()}

        well_layer_ids = {c.layer.id for c in layers.conductors if c.kind == RExtractionLayers.Conductor.KIND_WELL}

        point_contact_layers_by_net: Dict[NetName, Set[LayerName]] = defaultdict(set)
        nets_with_isolated_wells: List[NetName] = []
        nets_with_cuts_along_conductors: List[NetName] = []

        for net_extraction_request in rex_request.net_extraction_requests:
            if self.exclusions is not None and net_extraction_request.net_name in self.exclusions.excluded_net_names:
                continue

            vertex_ports: Dict[int, List[kdb.Point]] = defaultdict(list)
            polygon_ports: Dict[int, List[kdb.Polygon]] = defaultdict(list)
            vertex_port_pins: Dict[int, List[Tuple[Label, NetName]]] = defaultdict(list)
            polygon_port_device_terminals: PolygonPortTerminals = defaultdict(list)
            regions: Dict[int, kdb.Region] = defaultdict(kdb.Region)

            for t in net_extraction_request.device_terminals:
                for l2r in t.region_by_layer:
                    for sh in l2r.region.shapes:
                        # NOTE: a polygon rather than a box, as the terminals of the solver are polygons
                        polygon_ports[l2r.layer.id].append(kdb.Polygon(shapes_converter.klayout_shape(sh)))
                        polygon_port_device_terminals[l2r.layer.id].append(t)

            pin_layer_names: Dict[int, LayerName] = {}
            for pin in itertools.chain(net_extraction_request.pins, net_extraction_request.subcell_pins):
                p = shapes_converter.klayout_point(pin.label_point)
                vertex_ports[pin.layer.id].append(p)
                vertex_port_pins[pin.layer.id].append((pin.label, pin.net_name))
                pin_layer_names[pin.layer.id] = pin.layer.canonical_layer_name

            for l2r in net_extraction_request.region_by_layer:
                regions[l2r.layer.id] = shapes_converter.klayout_region(l2r.region)

            split = NetSplit()
            if self.exclusions is not None:
                split = self.split_at_exclusions(layers, regions,
                                                 vertex_ports, vertex_port_pins,
                                                 polygon_ports, polygon_port_device_terminals,
                                                 layer_names, dbu)
                if split.has_cut_along_conductor:
                    nets_with_cuts_along_conductors.append(net_extraction_request.net_name)
                if split.abutting_block_indexes:
                    block_names = sorted(self.exclusions.blocks[index].name for index in split.abutting_block_indexes)
                    warning(f"The net {net_extraction_request.net_name} goes on from one to another of "
                            f"{listed_names(block_names)}, where they abut, so the netlist has no ports for their "
                            f"models there")

            # NOTE: by the name KLayout gave the net, rather than the one of its labels in subcells,
            #       so that a net that the top cell joins has one port, at its first label (#404)
            keep_pins_of_top_circuit(net_extraction_request.lvs_name or net_extraction_request.net_name,
                                     vertex_ports, vertex_port_pins,
                                     {pin_label_key(pin) for pin in net_extraction_request.pins})
            ideal_pins = self.take_ideal_pins(vertex_ports, vertex_port_pins, layer_names, well_layer_ids,
                                              pin_layer_names)

            problem = ResistanceProblem(
                net_name=net_extraction_request.net_name,
                database_unit_um=dbu,
                layers=layers,
                # NOTE: not those of other layers, e.g. the taps of substrate_joined_node_ids
                shapes={layer_id: grid_area(region) for layer_id, region in regions.items()
                        if layer_id in layer_names},
                point_terminals={layer_id: tuple((p.x, p.y) for p in points)
                                 for layer_id, points in vertex_ports.items()},
                polygon_terminals={layer_id: tuple(grid_polygon(polygon) for polygon in polygons)
                                   for layer_id, polygons in polygon_ports.items()},
                terminal_contacts=self.terminal_contacts(polygon_ports, polygon_port_device_terminals, regions),
            )
            resistor_network = self.solver.solve(problem)
            check_network(problem, resistor_network)

            result_network = rex_result.networks.add()
            result_network.net_name = net_extraction_request.net_name

            polygon_port_node_ids = {(rn.layer_id, rn.terminal_index): rn.node_id
                                     for rn in resistor_network.nodes
                                     if rn.kind is ResistanceNodeKind.POLYGON_TERMINAL}
            self._check_polygon_terminal_nodes(result_network.net_name, set(polygon_port_node_ids), regions,
                                               polygon_ports, polygon_port_device_terminals, node_layer_names)
            node_id_ties = [(polygon_port_node_ids[a], polygon_port_node_ids[b]) for a, b in split.polygon_port_ties]

            cut_port_names: Dict[PolygonPortKey, str] = {}
            terminal_port_names: Dict[int, str] = {}
            sets_of_cuts: Dict[PolygonPortKey, int] = {}
            connected_shapes: Optional[ConnectedShapesWithin] = None
            if split.cut_port_boxes or split.terminals_within or split.pins_within:
                connected_shapes = ConnectedShapesWithin(split.regions_within, split.vias_within, split.kept_for_vias)
                sets_of_cuts = self.sets_of_cuts(split, connected_shapes, layer_names)
                labels_outside = {pin[0] for pins in vertex_port_pins.values() for pin in pins}
                cut_port_names, terminal_port_names = self.exclusion_port_names(result_network.net_name, split,
                                                                                connected_shapes, sets_of_cuts,
                                                                                layer_names, labels_outside)

            shorted = self.shorted_nodes(resistor_network)
            resistances = self.resistances_between_shorted_nodes(result_network.net_name, resistor_network, shorted)
            ordered_nodes = self.ordered_nodes(resistor_network, node_layer_names, shorted, resistances)
            node_order = {rn.node_id: index for index, rn in enumerate(ordered_nodes)}

            # NOTE: in the order of their nodes, as they are named after their index (see find_net_pieces)
            pieces = sorted(self.network_pieces(resistor_network, node_id_ties),
                            key=lambda piece: min(node_order[rn.node_id] for rn in piece))
            self._check_pin_connections(result_network.net_name, pieces, regions, vertex_ports, vertex_port_pins,
                                        node_layer_names, wire_layer_ids)

            # NOTE: LVS may join a well to its net other than by the contacts over its taps,
            #       e.g. by a label of the net on the well, so it's a piece of the network that joins nothing else.
            #       It's left out, so that the device terminals on it stay on the node of their net, ideally
            isolated_well_node_ids = self.isolated_well_node_ids(pieces, well_layer_ids, split.cut_port_boxes)
            if isolated_well_node_ids:
                nets_with_isolated_wells.append(result_network.net_name)

            retained_nodes = [rn for rn in ordered_nodes if rn.node_id not in isolated_well_node_ids]
            internal_node_indexes = {rn.node_id: index for index, rn in
                                     enumerate(rn for rn in retained_nodes if rn.kind is ResistanceNodeKind.INTERNAL)}

            # the node IDs of the result, by the node IDs of the solver
            node_ids: Dict[int, int] = {}

            for rn in retained_nodes:
                node_by_node_id: Dict[int, r_network_pb2.RNode] = {}

                layer_id = rn.layer_id
                canonical_layer_name = layer_names[layer_id]

                r_node = self.add_node(result_network)
                node_ids[rn.node_id] = r_node.node_id
                r_node.node_name = self.node_name(rn, node_layer_names[layer_id],
                                                  internal_node_indexes.get(rn.node_id, rn.terminal_index))
                r_node.node_kind = r_network_pb2.RNode.Kind.KIND_UNSPECIFIED  # TODO!
                r_node.layer_name = canonical_layer_name

                match rn.kind:
                    case ResistanceNodeKind.POINT_TERMINAL:   # pins!
                        r_node.location.kind = location_pb2.Location.Kind.LOCATION_KIND_POINT
                        # NOTE: at its label, the point terminal, rather than where the solver locates the node,
                        #       which can differ from run to run (e.g. KLayout 0.30.12), and so would
                        #       the nodes the capacitances near it go to (#286)
                        p = vertex_ports[rn.layer_id][rn.terminal_index]
                        r_node.location.point.x = p.x
                        r_node.location.point.y = p.y
                    case ResistanceNodeKind.POLYGON_TERMINAL | ResistanceNodeKind.INTERNAL:
                        r_node.location.kind = location_pb2.Location.Kind.LOCATION_KIND_BOX
                        if rn.kind is ResistanceNodeKind.POLYGON_TERMINAL:
                            # NOTE: at its polygon, the polygon terminal, rather than where the solver locates
                            #       the node: KLayout extends the location of the first port of a short by the
                            #       internal nodes it joins to that port, and which port comes first can differ
                            #       from run to run (e.g. KLayout 0.30.14), and so would the nodes
                            #       the capacitances near it go to (#799)
                            box = polygon_ports[rn.layer_id][rn.terminal_index].bbox()
                            (x1, y1), (x2, y2) = (box.left, box.bottom), (box.right, box.top)
                        else:
                            (x1, y1), (x2, y2) = rn.location
                        r_node.location.box.lower_left.x = x1
                        r_node.location.box.lower_left.y = y1
                        r_node.location.box.upper_right.x = x2
                        r_node.location.box.upper_right.y = y2
                    case _:
                        raise NotImplementedError(f"Locating a resistance node of kind {rn.kind!r}")

                match rn.kind:
                    case ResistanceNodeKind.POINT_TERMINAL:
                        r_node.node_kind = r_network_pb2.RNode.Kind.KIND_PIN
                        port_idx = rn.terminal_index
                        r_node.node_name, r_node.net_name = vertex_port_pins[rn.layer_id][port_idx][0:2]
                        r_node.location.point.net = r_node.net_name

                    case ResistanceNodeKind.POLYGON_TERMINAL:
                        port_idx = rn.terminal_index
                        device_terminal = polygon_port_device_terminals[rn.layer_id][port_idx]
                        cut_port_name = cut_port_names.get((rn.layer_id, port_idx), None)
                        if cut_port_name is not None:
                            r_node.node_kind = r_network_pb2.RNode.Kind.KIND_EXCLUSION_PORT
                            r_node.node_name = cut_port_name
                            split.block_of_node_id[r_node.node_id] = split.cut_port_blocks[(rn.layer_id, port_idx)]
                        elif device_terminal is None:  # NOTE: at a cut, see split_at_exclusions
                            r_node.node_kind = r_network_pb2.RNode.Kind.KIND_WIRE_JUNCTION
                        else:
                            r_node.node_kind = r_network_pb2.RNode.Kind.KIND_DEVICE_TERMINAL
                            # NOTE: the device terminal behind the port, to connect the device to this node
                            r_node.device_terminal.CopyFrom(device_terminal)
                            r_node.device_terminal.ClearField('region_by_layer')
                        r_node.net_name = f"{result_network.net_name}.{r_node.node_name}"
                        r_node.location.box.net = r_node.net_name
                    case ResistanceNodeKind.INTERNAL:
                        if rn.layer_id in via_layer_ids:
                            r_node.node_kind = r_network_pb2.RNode.Kind.KIND_VIA_JUNCTION
                        elif rn.layer_id in wire_layer_ids:
                            r_node.node_kind = r_network_pb2.RNode.Kind.KIND_WIRE_JUNCTION
                        else:
                            raise NotImplementedError()

                        # NOTE: network prefix, as node name is only unique per network
                        r_node.net_name = f"{result_network.net_name}.{r_node.node_name}"
                        r_node.location.box.net = r_node.net_name
                    case _:
                        raise NotImplementedError()

                node_by_node_id[r_node.node_id] = r_node

            # NOTE: nodes of the same name are one node in the netlist, like the pins of the same label,
            #       so the names of the other nodes must be unique
            #       (the internal nodes are numbered per network, the ports per layer, so no 2 layers
            #        of the same name must have ports, e.g. a conductor split into several GDS pairs)
            # NOTE: and so are the ports of the cuts of one pin of a cut cell
            name_counts = Counter(n.node_name for n in result_network.nodes
                                  if n.node_kind not in (r_network_pb2.RNode.Kind.KIND_PIN,
                                                         r_network_pb2.RNode.Kind.KIND_EXCLUSION_PORT))
            duplicate_names = sorted(name for name, count in name_counts.items() if count > 1)
            if duplicate_names:
                raise RExtractionTechError(f"Nodes of net {result_network.net_name} have the same name, "
                                           f"as layers of the same name have ports: {', '.join(duplicate_names)}")

            # NOTE: by their nodes, rather than in the order KLayout creates them in (see ordered_nodes)
            elements = self.resistances_between_nodes(shorted, resistances, node_ids)
            for (node_id_a, node_id_b), resistance in sorted(elements.items()):
                self.add_element(result_network, node_id_a, node_id_b, resistance)

            for node_id_a, node_id_b in node_id_ties:
                if node_id_a in isolated_well_node_ids:
                    continue  # NOTE: and so is b, of the same piece
                self.add_tie(result_network, node_ids[node_id_a], node_ids[node_id_b])

            node_ids_by_set: Dict[int, List[int]] = defaultdict(list)
            for key, cut_set in sets_of_cuts.items():
                node_ids_by_set[cut_set].append(node_ids[polygon_port_node_ids[key]])

            nodes_within = self.add_nodes_within_markers(result_network, split, terminal_port_names, cut_port_names,
                                                         layer_names, vertex_port_pins, connected_shapes,
                                                         node_ids_by_set)
            if self.exclusions is not None:
                self.find_net_pieces(result_network, pieces, node_ids, nodes_within, split, regions, layer_names,
                                     wire_layer_ids, well_layer_ids, circuit_net_names)
            ideal_pin_node_ids = {self.add_pin_node(result_network, pin).node_id for pin in ideal_pins}

            retained = [piece for piece in pieces if piece[0].node_id not in isolated_well_node_ids]
            if len(retained) > 1:
                point_contact_layer_ids = self.point_contact_layer_ids(retained, regions, wire_layer_ids)
                if point_contact_layer_ids:
                    # NOTE: by name, as an ideal layer has the one of its conductor
                    point_contact_layers_by_net[result_network.net_name].update(
                        layer_names[layer_id] for layer_id in point_contact_layer_ids)
            # NOTE: a port of an exclusion block is a part of its own (see add_nodes_within_markers), which a tap or
            #       a well within the block joins to the net too, as the substrate under the block is the same
            joined_within = set() if connected_shapes is None else \
                self.substrate_joined_node_ids_within(connected_shapes, node_ids_by_set, regions, layer_names,
                                                      well_layer_ids, rex_request.tap_connections)
            # NOTE: and each ideal pin is a part of its own, which its well or the substrate joins to the net
            if len(retained) + len(ideal_pin_node_ids) > 1 or joined_within:
                node_ids = self.substrate_joined_node_ids(result_network, regions, layer_names, well_layer_ids,
                                                          rex_request.tap_connections)
                result_network.substrate_joined_node_ids.extend(sorted(node_ids | joined_within | ideal_pin_node_ids))

            for _, node_ids in sorted(node_ids_by_set.items()):
                if len(node_ids) > 1:
                    result_network.model_joins.add().node_ids.extend(sorted(node_ids))

        if nets_with_cuts_along_conductors:
            info("The metal of these nets goes on beside exclusion blocks, along their cuts, so it carries the current "
                 "alone, with a short port for each model, as a port can't connect a model in parallel to it: " +
                 listed_names(sorted(nets_with_cuts_along_conductors)))

        if point_contact_layers_by_net:
            # NOTE: separated by semicolons, as a net name can have commas, e.g. of several labels
            warning("LVS joins conductor shapes that touch only at a point: " +
                    '; '.join(f"'{net_name}' on {', '.join(sorted(layers))}"
                              for net_name, layers in sorted(point_contact_layers_by_net.items())) +
                    ". The extracted conductors provide no DC path between the pieces at those contacts. "
                    "Capacitances on a separate piece can be left floating.")

        if nets_with_isolated_wells:
            warning("The resistance network leaves out the wells of these nets, as no contact joins them "
                    "to the rest of their net (e.g. a label of the net on the well does), "
                    "so the device terminals on them (e.g. the PMOS bulks) are ideally on their nets: " +
                    ', '.join(sorted(nets_with_isolated_wells)))

        return rex_result

    @staticmethod
    def add_node(network: r_network_pb2.RNetwork) -> r_network_pb2.RNode:
        """
        Adds a node, whose ID is its position in the network, from 1 (see ordered_nodes)
        """
        node = network.nodes.add()
        node.node_id = len(network.nodes)
        return node

    @staticmethod
    def take_ideal_pins(vertex_ports: Dict[int, List[kdb.Point]],
                        vertex_port_pins: Dict[int, List[Tuple[Label, NetName]]],
                        layer_names: Dict[int, LayerName],
                        well_layer_ids: Set[int],
                        pin_layer_names: Dict[int, LayerName]) -> List[IdealPin]:
        """
        Takes the pins that are no terminals of the resistance problem off the ports: those on a well, as a pin
        is no contact, and those on what the network has no conductor of (e.g. the substrate, a tap).
        LVS joins them to their nets through the well or the substrate, which are ideal (see
        substrate_joined_node_ids), so a well keeps no resistance up to the pin, e.g. VPB of a standard cell (#1074)

        :param layer_names: the canonical names of the conductors and vias, by layer ID
        :param pin_layer_names: the canonical names of the layers of the pins, by layer ID
        :return: in the order of their layers and positions
        """
        ideal_pins: List[IdealPin] = []
        for layer_id in sorted(vertex_ports):
            if layer_id in well_layer_ids or layer_id not in layer_names:
                # NOTE: the layer of a pin within an exclusion marker is its ideal copy, which has no pin layer name
                layer_name = layer_names[layer_id] if layer_id in layer_names else pin_layer_names[layer_id]
                for point, (label, net_name) in zip(vertex_ports.pop(layer_id), vertex_port_pins.pop(layer_id)):
                    ideal_pins.append(IdealPin(point, layer_name, label, net_name))
        return ideal_pins

    @classmethod
    def add_pin_node(cls, network: r_network_pb2.RNetwork, pin: IdealPin) -> r_network_pb2.RNode:
        """
        Adds the node of a pin that is a part of the network on its own, which no element joins (see take_ideal_pins)
        """
        node = cls.add_node(network)
        node.node_kind = r_network_pb2.RNode.Kind.KIND_PIN
        node.node_name = pin.label
        node.net_name = pin.net_name
        node.layer_name = pin.layer_name
        node.location.kind = location_pb2.Location.Kind.LOCATION_KIND_POINT
        node.location.point.x = pin.position.x
        node.location.point.y = pin.position.y
        node.location.point.net = pin.net_name
        return node

    @staticmethod
    def add_element(network: r_network_pb2.RNetwork, node_id_a: int, node_id_b: int, resistance: float):
        """
        Adds an element, whose ID is its position in the network, from 1 (see ordered_nodes)
        """
        element = network.elements.add()
        element.element_id = len(network.elements)
        element.node_a.node_id = node_id_a
        element.node_b.node_id = node_id_b
        element.resistance = resistance

    @classmethod
    def add_tie(cls, network: r_network_pb2.RNetwork, node_id_a: int, node_id_b: int):
        """
        Adds an element without resistance, which makes the nodes one (see NetworkNodeNames.from_network)
        """
        cls.add_element(network, node_id_a, node_id_b, 0.0)

    @classmethod
    def add_nodes_within_markers(cls,
                                 network: r_network_pb2.RNetwork,
                                 split: NetSplit,
                                 terminal_port_names: Dict[int, str],
                                 cut_port_names: Dict[PolygonPortKey, str],
                                 layer_names: Dict[int, LayerName],
                                 vertex_port_pins: Mapping[int, List[Tuple[Label, NetName]]],
                                 connected_shapes: Optional[ConnectedShapesWithin],
                                 node_ids_by_set: Dict[int, List[int]]) -> List[r_network_pb2.RNode]:
        """
        Adds the nodes of what is within the exclusion markers, for ports at the cuts, as no conductors are there:
        the device terminals with their ports, and the pins that name no cut, which are ports for the model too,
        but those that are pins of the net outside the markers as well

        :param connected_shapes: of the shapes within the blocks, if there are such nodes
        :param node_ids_by_set: the ports by what is joined to them within the blocks (see ConnectedShapesWithin),
                                to which these go too
        :return: the nodes
        """
        K = r_network_pb2.RNode.Kind
        nodes: List[r_network_pb2.RNode] = []

        def add_node(kind: r_network_pb2.RNode.Kind, name: str, layer_id: int, box: kdb.Box) -> r_network_pb2.RNode:
            node = cls.add_node(network)
            nodes.append(node)
            node.node_name = name
            node.node_kind = kind
            node.layer_name = layer_names[layer_id]
            node.net_name = f"{network.net_name}.{name}"
            node.location.kind = location_pb2.Location.Kind.LOCATION_KIND_BOX
            node.location.box.lower_left.x, node.location.box.lower_left.y = box.left, box.bottom
            node.location.box.upper_right.x, node.location.box.upper_right.y = box.right, box.top
            node.location.box.net = node.net_name
            return node

        def add_to_set(node_set: Optional[int], node_id: int):
            if node_set is not None:
                node_ids_by_set[node_set].append(node_id)

        port_node_id_by_name: Dict[str, int] = {}
        for index, within in enumerate(split.terminals_within):
            port_name = terminal_port_names[index]
            if port_name not in port_node_id_by_name:
                port_node_id_by_name[port_name] = add_node(K.KIND_EXCLUSION_PORT, port_name,
                                                           within.layer_id, within.box).node_id
                add_to_set(connected_shapes.set_at(layer_names[within.layer_id], within.box),
                           port_node_id_by_name[port_name])
            terminal_node = add_node(K.KIND_DEVICE_TERMINAL, f"T{index}.{layer_names[within.layer_id]}.excluded",
                                     within.layer_id, within.box)
            terminal_node.device_terminal.CopyFrom(within.terminal)
            terminal_node.device_terminal.ClearField('region_by_layer')
            cls.add_tie(network, port_node_id_by_name[port_name], terminal_node.node_id)

        taken_names = set(cut_port_names.values()) | {pin[0] for pins in vertex_port_pins.values() for pin in pins}
        for within in split.pins_within:
            if within.label not in taken_names:
                add_to_set(connected_shapes.set_at_position(layer_names[within.layer_id], within.position),
                           add_node(K.KIND_EXCLUSION_PORT, within.label, within.layer_id,
                                    kdb.Box(within.position, within.position)).node_id)
        return nodes

    def find_net_pieces(self,
                        network: r_network_pb2.RNetwork,
                        pieces: List[List[ResistanceNode]],
                        node_ids: Dict[int, int],
                        nodes_within: List[r_network_pb2.RNode],
                        split: NetSplit,
                        regions: Dict[int, kdb.Region],
                        layer_names: Dict[int, LayerName],
                        wire_layer_ids: Set[int],
                        well_layer_ids: Set[int],
                        circuit_net_names: Set[NetName]):
        """
        Finds the pieces of a net with ports at exclusion markers (see NetPiece), by the nodes of its network:
        what resistors join outside the markers, and what is within each marker, with the ports at its cuts

        :param node_ids: the IDs of the network's nodes, by the node IDs of the solver,
                         but of those it leaves out
        :param circuit_net_names: the names of the nets of the circuit, which the names of the pieces avoid
        """
        if not split.regions_within:
            return

        K = r_network_pb2.RNode.Kind
        well_layer_names = {layer_names[layer_id] for layer_id in well_layer_ids}

        def with_substrate(region_by_layer: Dict[LayerName, kdb.Region]) -> Dict[LayerName, kdb.Region]:
            # NOTE: the capacitances to a well are on the layer of the substrate, which the wells are split from
            wells = [region for layer_name, region in region_by_layer.items() if layer_name in well_layer_names]
            if not wells:
                return region_by_layer
            substrate = kdb.Region()
            for region in wells:
                substrate += region
            return {**region_by_layer, self.exclusions.substrate_layer_name: substrate}

        node_by_id = {node.node_id: node for node in network.nodes}
        names_by_node_id: Dict[int, List[str]] = defaultdict(list)
        net_pieces: List[NetPiece] = []

        def piece_name(name: str) -> str:
            # NOTE: not the name of another net, as a label can have any text
            while name in circuit_net_names:
                name = f"{name}#"
            return name

        for index, piece in enumerate(pieces):
            piece_nodes = [node_by_id[node_ids[rn.node_id]] for rn in piece if rn.node_id in node_ids]
            name = piece_name(f"{network.net_name}#piece{index}")
            region_by_layer: Dict[LayerName, kdb.Region] = {}
            for layer_id in sorted(wire_layer_ids & set(regions)):
                nodes_on_layer = [node for node in piece_nodes if node.layer_name == layer_names[layer_id]]
                if nodes_on_layer:
                    # NOTE: with what is on the ideal copy of the layer, which has the same name
                    region = regions[layer_id].interacting(self.node_boxes(nodes_on_layer))
                    layer_name = layer_names[layer_id]
                    region_by_layer[layer_name] = region_by_layer[layer_name] + region \
                        if layer_name in region_by_layer else region
            if piece_nodes:
                net_pieces.append(NetPiece(name, with_substrate(region_by_layer)))
            for node in piece_nodes:
                names_by_node_id[node.node_id].append(name)

        def block_index_of(node: r_network_pb2.RNode) -> int:
            # NOTE: a port at a terminal of a removed device can be on a net taken out of the block
            block_index = split.block_of_node_id.get(node.node_id, None)
            if block_index is None:
                block_index = self.exclusions.block_index_with_ports_at(self.node_box(node), node.layer_name)
            return block_index

        nodes_of_blocks: Dict[int, List[r_network_pb2.RNode]] = defaultdict(list)
        for node in network.nodes:
            if node.node_kind == K.KIND_EXCLUSION_PORT:
                nodes_of_blocks[block_index_of(node)].append(node)
        for node in nodes_within:
            nodes_of_blocks[block_index_of(node)].append(node)
        for block_index, region_by_layer in split.regions_within.items():
            name = piece_name(f"{network.net_name}#marker{block_index}")
            nodes_of_block = nodes_of_blocks.get(block_index, [])
            if nodes_of_block:
                net_pieces.append(NetPiece(name, with_substrate(region_by_layer)))
            for node in nodes_of_block:
                names_by_node_id[node.node_id].append(name)

        if len(net_pieces) > 1:
            self.exclusions.pieces_by_net[network.net_name] = net_pieces
            for node in network.nodes:
                node.piece_names.extend(names_by_node_id.get(node.node_id, []))

    @staticmethod
    def network_pieces(resistor_network: ResistanceNetwork,
                       node_id_ties: Sequence[Tuple[int, int]] = ()) -> List[List[ResistanceNode]]:
        """
        :param node_id_ties: the nodes joined besides by the resistors
        :return: the nodes of each piece of the network, which no resistor joins to the others
        """
        nodes = resistor_network.nodes
        node_sets = DisjointSets(n.node_id for n in nodes)
        for el in resistor_network.elements:
            node_sets.union(el.node_id_a, el.node_id_b)
        for node_id_a, node_id_b in node_id_ties:
            node_sets.union(node_id_a, node_id_b)

        pieces: Dict[int, List[ResistanceNode]] = defaultdict(list)
        for n in nodes:
            pieces[node_sets.find(n.node_id)].append(n)
        return list(pieces.values())

    @staticmethod
    def _check_polygon_terminal_nodes(net_name: NetName,
                                      with_nodes: Set[PolygonPortKey],
                                      regions: Dict[int, kdb.Region],
                                      polygon_ports: Dict[int, List[kdb.Polygon]],
                                      polygon_port_device_terminals: PolygonPortTerminals,
                                      layer_names: Dict[int, LayerName]):
        """
        Check that the solver gave a node to each polygon terminal on the shapes of its layer: the device terminal
        of one without a node would stay on its net, without the resistance to it

        :param with_nodes: the layer ID and the index of each polygon terminal with a node
        """
        for layer_id, polygons in polygon_ports.items():
            shapes = regions.get(layer_id, None)
            if shapes is None or layer_id not in layer_names:
                continue  # NOTE: e.g. the bulk of a transistor on the substrate
            for index, polygon in enumerate(polygons):
                if (layer_id, index) in with_nodes or (shapes & kdb.Region(polygon)).is_empty():
                    continue
                terminal = polygon_port_device_terminals[layer_id][index]
                what = 'port' if terminal is None else f"terminal {terminal.name} of device {terminal.device_id}"
                box = polygon.bbox()
                raise RExtractionTechError(
                    f"The resistance network of net '{net_name}' on {layer_names[layer_id]} has no node for the {what} "
                    f"at ({box.left}, {box.bottom}; {box.right}, {box.top}) DBU, which overlaps the shapes of the net")

    @staticmethod
    def _check_pin_connections(net_name: NetName,
                               pieces: List[List[ResistanceNode]],
                               regions: Dict[int, kdb.Region],
                               vertex_ports: Dict[int, List[kdb.Point]],
                               vertex_port_pins: Dict[int, List[Tuple[Label, NetName]]],
                               layer_names: Dict[int, LayerName],
                               conductor_layers: Set[int]):
        """Check the pins left after exclusions and top-level label selection on each conducting sheet."""
        if not vertex_ports:
            return
        # KLayout can omit a vertex port at a tip or return only an open branch to it (#726).
        # The port index identifies the contact even when several pins have the same label.
        piece_by_port = {(node.layer_id, node.terminal_index): i
                         for i, piece in enumerate(pieces) for node in piece
                         if node.kind is ResistanceNodeKind.POINT_TERMINAL}
        for layer, points in vertex_ports.items():
            if layer not in conductor_layers or layer not in regions:
                continue
            pin_pieces = [piece_by_port.get((layer, i)) for i in range(len(points))]
            if None not in pin_pieces and len(set(pin_pieces)) <= 1:
                continue

            # A gap, a point contact or a cut can legitimately separate pins of one LVS net.
            sheets = regions[layer].merged(True, 0)
            index = RegionIndex()
            layer_name = layer_names[layer] or f"layer {layer}"
            source = f"The resistance network of net '{net_name}' on {layer_name}"
            first_pin: Dict[kdb.Polygon, Tuple[int, str]] = {}
            for point, (label, _), piece in zip(points, vertex_port_pins[layer], pin_pieces):
                candidates = _sheets_at(index, sheets, kdb.Box(point, point))
                if not candidates:
                    # A drawn layer can supply labels to several LVS layers. Only the metal at the label counts.
                    continue
                pin = f"pin '{label}' at ({point.x}, {point.y}) DBU"
                if piece is None:
                    raise RExtractionTechError(f"{source} has no node for {pin}")
                if len(candidates) == 1:  # a shared corner does not uniquely identify a sheet
                    other_piece, other_pin = first_pin.setdefault(candidates[0], (piece, pin))
                    if piece != other_piece:
                        raise RExtractionTechError(f"{source} has no DC path between {other_pin} and {pin} "
                                                   "on the same conductor")

    @staticmethod
    def point_contact_layer_ids(pieces: List[List[ResistanceNode]], regions: Dict[int, kdb.Region],
                                conductor_layers: Set[int]) -> Set[int]:
        """
        :return: the conductor layers on which sheets of different pieces of the network meet at a single point,
                 also through a chain of such contacts, of sheets without nodes in between
        """
        index = RegionIndex()
        layer_ids: Set[int] = set()
        for layer in conductor_layers.intersection(regions):
            metal = regions[layer]
            sheets = metal.merged(True, 0)
            # NOTE: of maximum coherence, so the sheets that touch at a point are one polygon,
            #       which LVS joins to one net
            joined_sheets = metal.merged(False, 0)
            if sheets.count() == joined_sheets.count():
                continue

            # Use nodes on the actual network: another layer can connect two
            # sheets that touch at a point on this one. A node on the shared
            # corner alone cannot identify which sheet it belongs to.
            owners: Dict[kdb.Polygon, Set[int]] = defaultdict(set)
            for component, piece in enumerate(pieces):
                for node in piece:
                    if node.layer_id == layer:
                        (x1, y1), (x2, y2) = node.location
                        candidates = _sheets_at(index, sheets, kdb.Box(x1, y1, x2, y2))
                        if len(candidates) == 1:
                            owners[candidates[0]].add(component)

            # NOTE: per joined sheet, as a sheet without nodes is of no piece, but LVS still joins
            #       the sheets it touches at a point, e.g. in the middle of a chain of them
            components_by_joined_sheet: Dict[kdb.Polygon, Set[int]] = defaultdict(set)
            for sheet, components in owners.items():
                if len(components) == 1:
                    for joined_sheet in index.near(joined_sheets, sheet.bbox()).each():
                        if joined_sheet.touches(sheet):
                            components_by_joined_sheet[joined_sheet].update(components)
            if any(len(components) > 1 for components in components_by_joined_sheet.values()):
                layer_ids.add(layer)
        return layer_ids

    @staticmethod
    def isolated_well_node_ids(pieces: List[List[ResistanceNode]],
                               well_layer_ids: Set[int],
                               cut_ports: Collection[PolygonPortKey] = ()) -> Set[int]:
        """
        :param cut_ports: the polygon ports at the cuts of exclusion blocks, where a model joins a piece to the rest
        :return: the nodes of the pieces of the network that are wells only, without a pin or a port at a cut,
                 i.e. the wells no contact joins to the rest of their net
                 (none if the network is one piece, e.g. a well with the bulks of transistors only)
        """
        if len(pieces) < 2:
            return set()

        def is_port(n: ResistanceNode) -> bool:
            return n.kind is ResistanceNodeKind.POINT_TERMINAL or \
                (n.kind is ResistanceNodeKind.POLYGON_TERMINAL and (n.layer_id, n.terminal_index) in cut_ports)

        return {n.node_id
                for piece in pieces
                if all(n.layer_id in well_layer_ids and not is_port(n) for n in piece)
                for n in piece}

    def substrate_joined_node_ids(self,
                                  network: r_network_pb2.RNetwork,
                                  regions: Dict[int, kdb.Region],
                                  layer_names: Dict[int, LayerName],
                                  well_layer_ids: Set[int],
                                  tap_connections: Iterable[pex_request_pb2.RExtractionRequest.TapConnection]) -> Set[int]:
        """
        :param regions: the shapes of the net, by layer ID
        :param layer_names: the canonical names of the conductors and vias, by layer ID
        :param tap_connections: of the request
        :return: the nodes that the substrate or a well joins to the net of the network, as LVS does:
                 the nodes on a well, and on the conductors joined to a tap layer
        """
        well_layer_names = {layer_names[layer_id] for layer_id in well_layer_ids}
        node_ids = {n.node_id for n in network.nodes if n.layer_name in well_layer_names}

        for connection in tap_connections:
            conductor_layer_id = connection.conductor.id
            tap_layer_id = connection.tap_layer.id
            if conductor_layer_id not in regions or tap_layer_id not in regions:
                continue
            conductor = regions[conductor_layer_id]
            if ideal_layer_id(conductor_layer_id) in regions:
                conductor = conductor + regions[ideal_layer_id(conductor_layer_id)]
            node_ids |= self.node_ids_at(nodes=[n for n in network.nodes if n.layer_name == layer_names[conductor_layer_id]],
                                         polygons=conductor.interacting(regions[tap_layer_id]))
        return node_ids

    @staticmethod
    def substrate_joined_node_ids_within(
            connected_shapes: ConnectedShapesWithin,
            node_ids_by_set: Mapping[int, List[int]],
            regions: Dict[int, kdb.Region],
            layer_names: Dict[int, LayerName],
            well_layer_ids: Set[int],
            tap_connections: Iterable[pex_request_pb2.RExtractionRequest.TapConnection]) -> Set[int]:
        """
        :param node_ids_by_set: the ports at the exclusion blocks, by what is joined to them within the blocks
                                (see add_nodes_within_markers)
        :param regions: the shapes of the net outside the blocks by layer ID, of its tap layers within them too
        :return: the ports that the substrate or a well joins to the net of the network within the blocks,
                 as LVS does (see substrate_joined_node_ids): the shapes joined to them are on a well,
                 or on a conductor joined to a tap layer
        """
        joined_sets = connected_shapes.sets_on_layers([layer_names[layer_id] for layer_id in well_layer_ids])
        for connection in tap_connections:
            taps = regions.get(connection.tap_layer.id, None)
            if taps is not None:
                joined_sets |= connected_shapes.sets_interacting(layer_names[connection.conductor.id], taps)
        return {node_id for joined_set in joined_sets for node_id in node_ids_by_set.get(joined_set, [])}

    @staticmethod
    def node_box(node: r_network_pb2.RNode) -> kdb.Box:
        """
        :return: the location of the node, enlarged, as a region drops a box without area
                 (the location of a pin, or a junction across a wire)
        """
        match node.location.kind:
            case location_pb2.Location.Kind.LOCATION_KIND_POINT:
                point = kdb.Point(node.location.point.x, node.location.point.y)
                box = kdb.Box(point, point)
            case _:
                box = kdb.Box(node.location.box.lower_left.x, node.location.box.lower_left.y,
                              node.location.box.upper_right.x, node.location.box.upper_right.y)
        return box.enlarged(1)

    @classmethod
    def node_boxes(cls, nodes: List[r_network_pb2.RNode]) -> kdb.Region:
        boxes = kdb.Region()
        boxes.merged_semantics = False  # NOTE: each box on its own, rather than the polygon of those overlapping
        for node in nodes:
            boxes.insert(cls.node_box(node))
        return boxes

    @classmethod
    def node_ids_at(cls, nodes: List[r_network_pb2.RNode], polygons: kdb.Region) -> Set[int]:
        """
        :return: the nodes at the polygons, by their location
        """
        node_ids_by_box: Dict[kdb.Box, List[int]] = defaultdict(list)
        for node in nodes:
            node_ids_by_box[cls.node_box(node)].append(node.node_id)

        boxes = kdb.Region()
        boxes.merged_semantics = False  # NOTE: each box on its own, rather than the polygon of those overlapping
        for box in node_ids_by_box:
            boxes.insert(box)
        return {node_id for polygon in boxes.interacting(polygons).each() for node_id in node_ids_by_box[polygon.bbox()]}
