#
# --------------------------------------------------------------------------------
# SPDX-FileCopyrightText: 2024 Martin Jan Köhler and Harald Pretl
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

from dataclasses import dataclass
import enum
from functools import partial
from math import gcd, inf
from typing import TYPE_CHECKING, Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Set, Tuple

import klayout.db as kdb
import klayout.pex as klp

from kpex.common.planar_geometry import GridBox
from kpex.klayout._resistance_tech import KLayoutResistanceOptions
from kpex.klayout._square_counting import extract_rectilinear_conductor
from kpex.klayout.planar_geometry import klayout_polygon, klayout_region
from kpex.klayout.via_geometry import (
    INTERIOR_CONTACT_SCALE, partition_via_cuts, via_contact, via_grid_scale, via_grid_transform,
)
from kpex.log import warning
from kpex.rcx25.r._materials import RExtractionTechError
from kpex.rcx25.r.resistance_solver import (
    ResistanceElement, ResistanceNetwork, ResistanceNode, ResistanceNodeKind, ResistanceProblem, TerminalContact,
)
from kpex.types import NetName

from kpex_protobuf.kpex.klayout.r_extractor_tech_pb2 import RExtractorTech as pb_RExtractorTech

if TYPE_CHECKING:
    from kpex.klayout._tessellation import FinerSheet


def klayout_r_extractor_tech(pb_tech: pb_RExtractorTech) -> klp.RExtractorTech:
    kly_tech = klp.RExtractorTech()
    kly_tech.skip_simplify = pb_tech.skip_simplify

    for pb_c in pb_tech.conductors:
        kly_c = klp.RExtractorTechConductor()
        kly_c.layer = pb_c.layer.id
        match pb_c.algorithm:
            case pb_RExtractorTech.Algorithm.ALGORITHM_SQUARE_COUNTING:
                kly_c.algorithm = klp.Algorithm.SquareCounting
            case pb_RExtractorTech.Algorithm.ALGORITHM_TESSELATION:
                kly_c.algorithm = klp.Algorithm.Tesselation
            case _:
                raise RExtractionTechError(f"Unresolved KLayout resistance algorithm {pb_c.algorithm} "
                                           f"on layer {pb_c.layer.id}, expected square counting or tessellation")
        kly_c.triangulation_min_b = pb_c.triangulation_min_b
        kly_c.triangulation_max_area = pb_c.triangulation_max_area
        kly_c.resistance = pb_c.resistance
        kly_tech.add_conductor(kly_c)

    for pb_v in pb_tech.vias:
        kly_v = klp.RExtractorTechVia()
        kly_v.cut_layer = pb_v.layer.id
        kly_v.bottom_conductor = pb_v.bottom_conductor.id
        kly_v.top_conductor = pb_v.top_conductor.id
        kly_v.resistance = pb_v.resistance
        kly_v.merge_distance = pb_v.merge_distance
        kly_tech.add_via(kly_v)

    return kly_tech


def _separate_conductor_point_contacts(metal: kdb.Region) -> kdb.Region:
    """A shared point has no conducting cross-section; a shared edge does."""
    if metal.is_box() or (metal.merged_semantics and metal.min_coherence):
        return metal
    if metal.merged_semantics:
        result = metal.dup()
        result.min_coherence = True
        return result

    # Raw regions retain each input shape separately. Split a pinched
    # outline within each shape without joining it to its neighbors.
    result = kdb.Region()
    result.merged_semantics = False
    for polygon in metal.each():
        result.insert(kdb.Region(polygon).merged(True, 0))
    return result


def prepare_via_regions(tech: pb_RExtractorTech,
                        regions: Dict[int, kdb.Region]) -> Tuple[pb_RExtractorTech, Dict[int, kdb.Region]]:
    """Keep via connection points on the cut geometry, including rings and bent cuts.

    KLayout's RNetExtractor places each via connection at its bounding-box centre.
    For a ring this lies in the hole, outside both conductors (#717). Partition
    merged cuts using the same partition as exclusion classification. Manhattan
    cuts keep their centres on the via and preserve total area and conductance.
    The extraction wrapper refines the grid for diagonal cuts.
    Disable aggregation on partitioned layers to retain these connection points;
    a large merge distance can bridge holes even in ordinary via arrays. Ordinary
    arrays retain their requested merge distance. Caller-owned inputs stay unchanged.
    """
    result_tech = pb_RExtractorTech()
    result_tech.CopyFrom(tech)
    result_regions = dict(regions)
    # Square counting also decomposes the metal itself (KLayout/klayout#2574).
    # Its contours must be simple regardless of the presence or shape of vias.
    for conductor in tech.conductors:
        layer = conductor.layer.id
        if layer in regions:
            result_regions[layer] = _separate_conductor_point_contacts(regions[layer])
    for via in result_tech.vias:
        region = regions.get(via.layer.id)
        if region is not None:
            pieces = partition_via_cuts(region)
            if not region.merged_semantics or pieces.count() != region.merged().count():
                # Re-merging the pieces would recreate the original ring.
                pieces.merged_semantics = False
                result_regions[via.layer.id] = pieces
                via.merge_distance = 0.0
    return result_tech, result_regions


def _via_ports(cuts: kdb.Region, scale: int) -> kdb.Region:
    """Encode the area and contact point consumed by RNetExtractor.create_via_ports.

    Without aggregation KLayout uses each polygon only for its area and box
    centre. Translate a private copy to encode an interior contact. Never use
    these copies for geometry operations, merging or exclusion footprints.
    """
    ports = kdb.Region()
    ports.merged_semantics = False
    for cut in cuts.each_merged():
        box = cut.bbox()
        offset = via_contact(cut, scale) - box.center()
        # At the negative grid limit even a one-step shift can underflow.
        if box.left + offset.x < kdb.Box.world().left or box.bottom + offset.y < kdb.Box.world().bottom:
            raise RuntimeError('Interior via contact exceeds KLayout coordinate limits')
        ports.insert(cut.moved(offset))
    return ports


def _rectangular_cuts(tech: pb_RExtractorTech, regions: Dict[int, kdb.Region],
                      layer: int) -> Set[Tuple[int, int, int, int]]:
    """The boxes of the cuts of the vias of a conductor that are rectangles, as (left, bottom, right, top)"""
    boxes = set()
    for via in tech.vias:
        cuts = regions.get(via.layer.id)
        if cuts is None or layer not in (via.bottom_conductor.id, via.top_conductor.id):
            continue
        for cut in cuts.each_merged() if cuts.merged_semantics else cuts.each():
            if cut.is_box():
                box = cut.bbox()
                boxes.add((box.left, box.bottom, box.right, box.top))
    return boxes


@dataclass(frozen=True)
class _LocatedNode:
    node: klp.RNode
    bounds: kdb.DBox

    def type(self) -> klp.RNodeType:
        return self.node.type()

    def object_id(self) -> int:
        return self.node.object_id()

    def layer(self) -> int:
        return self.node.layer()

    def port_index(self) -> int:
        return self.node.port_index()

    def location(self) -> kdb.DBox:
        # KLayout adds the locations of the nodes it joins into this one
        return self.node.location() + self.bounds


class _LocatedNetwork:
    """Add the locations of the nodes created through KLayout's API, which cannot set them"""

    def __init__(self, network: klp.RNetwork, locations: Dict[int, kdb.DBox]):
        self.network = network
        self.locations = locations

    def _node(self, node: klp.RNode) -> klp.RNode | _LocatedNode:
        bounds = self.locations.get(node.object_id())
        return node if bounds is None else _LocatedNode(node, bounds)

    def each_node(self) -> Iterator[klp.RNode | _LocatedNode]:
        for node in self.network.each_node():
            yield self._node(node)

    def each_element(self) -> Iterator['_NetworkElement']:
        for element in self.network.each_element():
            yield _NetworkElement(element, self._node(element.a()), self._node(element.b()))


@dataclass(frozen=True)
class _TerminalNode:
    node: klp.RNode
    index: int
    bounds: kdb.DBox

    def type(self) -> klp.RNodeType:
        return klp.RNodeType.PolygonPort

    def object_id(self) -> int:
        return self.node.object_id()

    def layer(self) -> int:
        return self.node.layer()

    def port_index(self) -> int:
        return self.index

    def location(self) -> kdb.DBox:
        return self.bounds


@dataclass(frozen=True)
class _NetworkElement:
    """An element between the nodes that a network wrapper substitutes"""
    element: 'klp.RElement | _NetworkElement'
    first: klp.RNode | _LocatedNode | _TerminalNode
    second: klp.RNode | _LocatedNode | _TerminalNode

    def a(self) -> klp.RNode | _LocatedNode | _TerminalNode:
        return self.first

    def b(self) -> klp.RNode | _LocatedNode | _TerminalNode:
        return self.second

    def resistance(self) -> float:
        return self.element.resistance()


class _TerminalNetwork:
    """Restore polygon identities and physical bounds on immutable KLayout point nodes."""

    def __init__(self, network: klp.RNetwork | _LocatedNetwork,
                 terminals: Dict[Tuple[int, int], Tuple[int, kdb.DBox]]):
        self.network = network
        self.contacts: Dict[int, _TerminalNode] = {}
        by_port: Dict[Tuple[int, int], _TerminalNode] = {}
        missing = set(terminals)
        for node in self.network.each_node():
            key = node.layer(), node.port_index()
            if node.type() == klp.RNodeType.VertexPort and key in terminals:
                # The same polygon can join separate islands. Keep a single node for it.
                index, bounds = terminals[key]
                missing.discard(key)
                self.contacts[node.object_id()] = by_port.setdefault(
                    (node.layer(), index), _TerminalNode(node, index, bounds))
        if missing:
            layer, pin = min(missing)
            index, _ = terminals[layer, pin]
            raise RuntimeError(f"Missing contact for terminal {index} on layer {layer} after wire tessellation")

    def each_node(self) -> Iterator[klp.RNode | _TerminalNode]:
        for node in self.network.each_node():
            contact = self.contacts.get(node.object_id(), node)
            if contact.object_id() == node.object_id():
                yield contact

    def each_element(self) -> Iterator[_NetworkElement]:
        for element in self.network.each_element():
            a, b = element.a(), element.b()
            first = self.contacts.get(a.object_id(), a)
            second = self.contacts.get(b.object_id(), b)
            if first.object_id() != second.object_id():
                yield _NetworkElement(element, first, second)


def _terminal_centers(port: kdb.Polygon, sheets: kdb.Shapes) -> Iterator[kdb.Point]:
    def unambiguous(point: kdb.Point) -> bool:
        # A point port at a corner shared by two islands would join them.
        box = kdb.Box(point, point)
        return sum(s.polygon.touches(box) for s in sheets.each_touching(box)) == 1

    def in_overlap(point: kdb.Point, sheet: kdb.Polygon, contact: kdb.Polygon) -> bool:
        # A rounded intersection on a sloping boundary can protrude past an input.
        return all(p.inside(point) for p in (port, sheet, contact)) and unambiguous(point)

    center = port.bbox().center()
    terminal = kdb.Region(port)
    for shape in sheets.each_touching(port.bbox()):
        metal = kdb.Region(shape.polygon)
        overlap = terminal & metal
        for contact in overlap.each():
            if in_overlap(center, shape.polygon, contact):
                yield center
                continue
            # A concave terminal can have its box center outside the conductor.
            # Retain a contact in the overlap, never in the neighboring metal.
            parts = kdb.Region(contact).decompose_convex_to_region()
            for piece in sorted(parts.each(), key=lambda p: -p.area2()):
                point = piece.bbox().center()
                if in_overlap(point, shape.polygon, contact):
                    yield point
                    break
            else:
                raise RuntimeError(f"No unambiguous contact on metal for terminal {port.bbox()}")
        # A common edge also conducts. Keep every separate section, including
        # on a sloping boundary where a rounded midpoint may miss the metal.
        shared = (terminal.edges() & metal.edges()) - overlap.edges()
        for edge in shared.each():
            steps = gcd(edge.dx(), edge.dy())
            if steps:
                direction = kdb.Vector(edge.dx() // steps, edge.dy() // steps)
                for step in (steps // 2, (steps + 1) // 2):
                    point = edge.p1 + direction * step
                    if unambiguous(point):
                        yield point
                        break
                else:
                    raise RuntimeError(f"No unambiguous contact for terminal {port.bbox()} on edge {edge}")


def _sheet_around(port: kdb.Polygon, sheets: kdb.Shapes) -> Optional[kdb.Polygon]:
    """
    :return: the sheet of metal that the whole polygon port lies on, or None if a part of the port is beside it
    """
    for shape in sheets.each_touching(port.bbox()):
        if (kdb.Region(port) - kdb.Region(shape.polygon)).is_empty():
            return shape.polygon
    return None


def _region_like(metal: kdb.Region, sheets: Iterable[kdb.Polygon]) -> kdb.Region:
    """The sheets of the metal, which keep apart where they do in it"""
    region = kdb.Region(list(sheets))
    region.merged_semantics = metal.merged_semantics
    region.min_coherence = metal.min_coherence
    return region


def _triangle_area_limit(metal: kdb.Region) -> float:
    """
    The maximum area of a triangle, in square database units, that resolves the current in the metal

    A long strip's width approaches twice the area divided by the perimeter. Resolve bends and the gaps between contacts
    on that scale, without forcing a fine mesh on large plates.
    """
    width = 2 * metal.area() / metal.perimeter()
    return max(width ** 2 / 10, metal.area() / 4096)


def _via_contacts(tech: pb_RExtractorTech, regions: Dict[int, kdb.Region], dbu: float) -> Dict[int, List[kdb.Point]]:
    """Where KLayout contacts the vias, which it can aggregate, on each conductor"""
    cuts = {via.layer.id: regions[via.layer.id] for via in tech.vias if via.layer.id in regions}
    contacts: Dict[int, List[kdb.Point]] = {}
    if not cuts:
        return contacts
    vias = pb_RExtractorTech(skip_simplify=True, vias=tech.vias)
    for node in klp.RNetExtractor(dbu).extract(klayout_r_extractor_tech(vias), cuts, {}, {}).each_node():
        contacts.setdefault(node.layer(), []).append(node.location().to_itype(dbu).center())
    return contacts


def _add_finer_sheets(network: klp.RNetwork, layer: int, sheet_resistance: float, sheets: Sequence['FinerSheet'],
                      vertex_ports: Sequence[kdb.Point], polygon_ports: Sequence[kdb.Polygon],
                      dbu: float) -> Dict[int, kdb.DBox]:
    """
    Add the resistances of the sheets to the network of the net, which has the vias on the layer

    :return: the locations, in µm, of the nodes it creates, by object ID, as KLayout's API cannot set them
    """
    locations: Dict[int, kdb.DBox] = {}
    vias: Dict[kdb.Point, List[klp.RNode]] = {}
    points: Dict[int, klp.RNode] = {}
    polygons: Dict[int, klp.RNode] = {}
    for node in network.each_node():
        if node.layer() != layer:
            continue
        match node.type():
            case klp.RNodeType.Internal:
                vias.setdefault(node.location().to_itype(dbu).center(), []).append(node)
            case klp.RNodeType.VertexPort:
                points[node.port_index()] = node
            case klp.RNodeType.PolygonPort:
                polygons[node.port_index()] = node
            case _:
                raise NotImplementedError(f"Adding metal to KLayout's resistance node of type {node.type()}")

    def port(nodes: Dict[int, klp.RNode], kind: klp.RNodeType, index: int, bounds: kdb.Box) -> klp.RNode:
        if index not in nodes:
            nodes[index] = network.create_node(kind, index, layer)
            locations[nodes[index].object_id()] = bounds.to_dtype(dbu)
        return nodes[index]

    ports_at: Dict[kdb.Point, List[int]] = {}
    for index, point in enumerate(vertex_ports):
        ports_at.setdefault(point, []).append(index)
    for sheet in sheets:
        contacts: List[klp.RNode] = []
        for point in sheet.points:
            first, *others = vias.get(point, []) + [
                port(points, klp.RNodeType.VertexPort, index, kdb.Box(point, point))
                for index in ports_at.get(point, [])]
            for other in others:
                network.create_element(0.0, first, other)
            contacts.append(first)
        contacts += [port(polygons, klp.RNodeType.PolygonPort, index, polygon_ports[index].bbox())
                     for index in sheet.plates]
        for a, b, squares in sheet.squares:
            network.create_element(squares * sheet_resistance if sheet_resistance >= 1e-10 else 0.0,
                                   contacts[a], contacts[b])
    return locations


def _keep_joined_locations(network: klp.RNetwork, locations: Dict[int, kdb.DBox]):
    """
    Before KLayout's simplification, which joins the internal nodes shorted to a node into it, give the
    locations of those nodes that KLayout doesn't know to each node of their cluster that can remain

    :param locations: in µm, by node object ID
    """
    nodes = {node.object_id(): node for node in network.each_node()}
    parent: Dict[int, int] = {}

    def root(node_id: int) -> int:
        while parent.setdefault(node_id, node_id) != node_id:
            node_id = parent[node_id]
        return node_id

    for element in network.each_element():
        a, b = element.a(), element.b()
        if element.resistance() == 0 and klp.RNodeType.Internal in (a.type(), b.type()):
            parent[root(b.object_id())] = root(a.object_id())
    clusters: Dict[int, List[int]] = {}
    for node_id in list(parent):
        clusters.setdefault(root(node_id), []).append(node_id)
    for members in clusters.values():
        internal = [i for i in members if nodes[i].type() == klp.RNodeType.Internal]
        joined = kdb.DBox()
        for node_id in internal:
            joined += locations.get(node_id, kdb.DBox())
        if joined.empty():
            continue
        # KLayout keeps one port of the cluster, if there is one, else one internal node
        for node_id in [i for i in members if i not in internal] or internal:
            locations[node_id] = locations.get(node_id, kdb.DBox()) + joined


class _TessellationFallback(enum.Enum):
    """What replaces KLayout's tessellation of a layer that KPEX chose to tessellate, where it fails (#1022)"""
    OPENING = 1  # tessellate the layer without its spikes narrower than 2 DBU
    SQUARE_COUNTING = 2
    COARSE_MESH = 3  # tessellate the layer with the area limit alone, instead of a finer mesh near its contacts (#1059)


def _warn_of_fallback(fallback: _TessellationFallback, layer_name: str, net_name: Optional[NetName],
                      failure: RuntimeError):
    match fallback:
        case _TessellationFallback.OPENING:
            instead = "tessellates it without its spikes narrower than 2 database units"
        case _TessellationFallback.SQUARE_COUNTING:
            instead = "counts its squares, which can halve the resistance of conductors near 45°"
        case _TessellationFallback.COARSE_MESH:
            instead = "uses a coarser mesh, on which contacts close to each other can have too little resistance"
        case _:
            raise NotImplementedError(f"Reporting the tessellation fallback {fallback!r}")
    net = f" of net {net_name}" if net_name else ""
    warning(f"KLayout's tessellation of {layer_name}{net} fails: {failure}. KPEX {instead}")


def _tessellation_fails(conductor: pb_RExtractorTech.Conductor, metal: kdb.Region, dbu: float) -> bool:
    """Whether KLayout fails to tessellate the conductor alone, without ports or vias"""
    tech = pb_RExtractorTech()
    tech.conductors.add().CopyFrom(conductor)
    try:
        klp.RNetExtractor(dbu).extract(klayout_r_extractor_tech(tech), {conductor.layer.id: metal}, {}, {})
    except RuntimeError:
        return True
    return False


def _opened_keeping_topology(metal: kdb.Region, distance: int, points: Sequence[kdb.Point],
                             cuts: Sequence[kdb.Region]) -> Optional[kdb.Region]:
    """
    The metal without its parts narrower than twice the distance, e.g. the spikes that clipping a sloping
    conductor can leave, on which KLayout's tessellation fails (#1022)

    :param points: the ports on the layer, including the contacts of the terminals on a layer of automatic
                   tessellation (see extract_resistor_network)
    :param cuts: of the vias on the layer
    :return: None if that changes the topology: if a sheet of metal falls apart, also into parts that touch only at a
             point, loses a hole or touches another, even at a point, if a port is no longer on the same sheet, or if
             the metal under a cut changes
    """
    sheets = list(metal.each_merged() if metal.merged_semantics else metal.each())
    # Parts that touch only at a point don't conduct into each other: sheets must neither touch each other, nor
    # consist of such parts, to be told apart after opening
    all_sheets = kdb.Region(sheets)
    if not all_sheets.merged(False, 0).count() == all_sheets.merged(True, 0).count() == len(sheets):
        return None
    opened_sheets: List[kdb.Polygon] = []
    changed = kdb.Region()
    for sheet in sheets:
        pieces = list(kdb.Region(sheet).sized(-distance).sized(distance).merged(True, 0).each())
        if len(pieces) != 1 or pieces[0].holes() != sheet.holes():
            return None
        opened_sheets.append(pieces[0])
        changed += kdb.Region(sheet) ^ kdb.Region(pieces[0])
    opened = kdb.Region(opened_sheets)
    # Sizing rounds sloping edges outwards, by up to 1 DBU, onto those of a separate sheet
    if opened.merged(False, 0).count() != len(sheets):
        return None
    for point in points:
        if [sheet.inside(point) for sheet in sheets] != [sheet.inside(point) for sheet in opened_sheets]:
            return None
    # KLayout contacts a via at the center of its cut, which need not be on the metal that still touches the cut
    if any(not (cut & changed).is_empty() for cut in cuts):
        return None
    opened.merged_semantics = metal.merged_semantics
    opened.min_coherence = metal.min_coherence
    return opened


def _extract_despite_failing_tessellation(net_tech: pb_RExtractorTech,
                                          skip_simplify: bool,
                                          regions: Dict[int, kdb.Region],
                                          vertex_ports: Dict[int, List[kdb.Point]],
                                          polygon_ports: Dict[int, List[kdb.Polygon]],
                                          dbu: float,
                                          distance: int,
                                          automatic: Dict[int, str],
                                          failure: RuntimeError,
                                          net_name: Optional[NetName]) -> klp.RNetwork:
    """
    Extract the net again, where KLayout fails to tessellate a layer that KPEX chose to tessellate: without its
    spikes narrower than 2 DBU where that keeps its topology, else by square counting, one layer after another

    :param skip_simplify: of KLayout's extraction
    :param regions: of the layers that KLayout extracts
    :param distance: half the width of the spikes to remove, of 1 DBU of the request
    :param automatic: the layers that KPEX chose to tessellate, and their names
    :param failure: of KLayout's extraction of the net
    :raise RuntimeError: if KLayout fails also after the fallbacks, or on a layer of explicit tessellation
    """
    def stopped() -> RuntimeError:
        # KLayout extracts all layers together. Report the choices without inferring the failing layer.
        return RuntimeError(f"{failure}. Layers selected for automatic tessellation: {', '.join(automatic.values())}")

    tessellated = [c for c in net_tech.conductors
                   if c.algorithm == pb_RExtractorTech.ALGORITHM_TESSELATION and c.layer.id in regions]
    failing = [c.layer.id for c in tessellated if _tessellation_fails(c, regions[c.layer.id], dbu)]
    if any(layer not in automatic for layer in failing):
        raise stopped() from failure
    # A failure only of layers together leaves each of KPEX's choices in doubt
    failing = failing or list(automatic)
    steps: Dict[int, _TessellationFallback] = {}
    retry_regions = dict(regions)
    for layer in failing:
        cuts = [regions[via.layer.id] for via in net_tech.vias
                if layer in (via.bottom_conductor.id, via.top_conductor.id) and via.layer.id in regions]
        opened = _opened_keeping_topology(regions[layer], distance, vertex_ports.get(layer, []), cuts)
        if opened is None:
            steps[layer] = _TessellationFallback.SQUARE_COUNTING
        else:
            steps[layer] = _TessellationFallback.OPENING
            retry_regions[layer] = opened
    while True:
        retry_tech = pb_RExtractorTech()
        retry_tech.CopyFrom(net_tech)
        for conductor in retry_tech.conductors:
            if steps.get(conductor.layer.id) is _TessellationFallback.SQUARE_COUNTING:
                conductor.algorithm = pb_RExtractorTech.ALGORITHM_SQUARE_COUNTING
        native_tech = klayout_r_extractor_tech(retry_tech)
        native_tech.skip_simplify = skip_simplify
        try:
            network = klp.RNetExtractor(dbu).extract(native_tech, retry_regions, vertex_ports, polygon_ports)
            break
        except RuntimeError:
            opened_layers = [layer for layer in failing if steps[layer] is _TessellationFallback.OPENING]
            if not opened_layers:
                raise stopped() from failure
            steps[opened_layers[0]] = _TessellationFallback.SQUARE_COUNTING
            retry_regions[opened_layers[0]] = regions[opened_layers[0]]
    for layer in failing:
        _warn_of_fallback(steps[layer], automatic[layer], net_name, failure)
    return network


def _finer_sheets(conductor: pb_RExtractorTech.Conductor, metal: kdb.Region, points: Sequence[kdb.Point],
                  plates: Mapping[int, kdb.Polygon], cuts: Sequence[kdb.Region], dbu: float, distance: int,
                  layer_name: str, net_name: Optional[NetName]) -> Dict[kdb.Polygon, 'FinerSheet']:
    """
    The sheets of a conductor that need a finer mesh than that of its area limit. Where KLayout fails to triangulate
    one also without its spikes (see _extract_despite_failing_tessellation), it is left to KLayout's extraction

    :param points: the ports and vias on the conductor
    :param plates: the ports across their area, by index
    :param cuts: of the vias on the conductor
    :param distance: half the width of the spikes to remove, of 1 DBU of the request
    """
    # Only here, as SciPy would add to the start of each command
    from kpex.klayout._tessellation import finer_sheet

    located = kdb.Shapes()
    for point in sorted(set(points)):
        located.insert(kdb.Box(point, point))
    finer: Dict[kdb.Polygon, 'FinerSheet'] = {}
    for sheet in metal.each_merged():
        contacts = [shape.box.p1 for shape in located.each_touching(sheet.bbox()) if sheet.inside(shape.box.p1)]
        # As in _sheet_around, a plate contacts the sheet that it lies on
        across = {index: plate for index, plate in plates.items()
                  if plate.bbox().inside(sheet.bbox()) and (kdb.Region(plate) - kdb.Region(sheet)).is_empty()}
        if len(contacts) + len(across) < 2:
            continue

        def refined(polygon: kdb.Polygon) -> Optional['FinerSheet']:
            return finer_sheet(polygon, contacts, across, conductor.triangulation_max_area,
                               conductor.triangulation_min_b, dbu)

        try:
            result = refined(sheet)
        except RuntimeError as failure:
            opened = _opened_keeping_topology(kdb.Region(sheet), distance, points, cuts)
            try:
                result = None if opened is None else refined(opened[0])
            except RuntimeError:
                result = None
            if result is not None:
                _warn_of_fallback(_TessellationFallback.OPENING, layer_name, net_name, failure)
            elif not _tessellation_fails(conductor, kdb.Region(sheet), dbu):
                _warn_of_fallback(_TessellationFallback.COARSE_MESH, layer_name, net_name, failure)
        if result is not None:
            finer[sheet] = result
    return finer


def extract_resistor_network(tech: pb_RExtractorTech,
                             regions: Dict[int, kdb.Region],
                             vertex_ports: Dict[int, List[kdb.Point]],
                             polygon_ports: Dict[int, List[kdb.Polygon]],
                             dbu: float,
                             terminal_contacts: Optional[Mapping[int, Mapping[int, TerminalContact]]] = None,
                             net_name: Optional[NetName] = None,
                             process_count: int = 1) -> klp.RNetwork | _LocatedNetwork | _TerminalNetwork:
    """
    Scale conductors, cuts and ports together while retaining physical units.

    :param terminal_contacts: of polygon ports, by layer and index: where each contacts its conductor instead of at the
                              center of its box (see ResistanceProblem). A tessellated conductor contacts a port with a
                              line of contact at the center of its box, which is the one of the line, too
    :param net_name: for warnings
    :param process_count: that can count the squares of rectilinear conductors at the same time, at most
    """
    terminal_contacts = terminal_contacts or {}
    net_tech, net_regions = prepare_via_regions(tech, regions)
    cut_layers = {via.layer.id for via in net_tech.vias}.intersection(net_regions)
    scales = {layer: via_grid_scale(net_regions[layer].each_merged()) for layer in cut_layers}
    scale = max(scales.values(), default=1)
    if scale > 1:
        bounds = kdb.Box()
        for region in net_regions.values():
            bounds += region.bbox()
        for points in vertex_ports.values():
            for point in points:
                bounds += point
        for polygons in polygon_ports.values():
            for polygon in polygons:
                bounds += polygon.bbox()
        transform = via_grid_transform(bounds, scale)
        net_regions = {layer: region.transformed(transform) for layer, region in net_regions.items()}
        vertex_ports = {layer: [transform * point for point in points] for layer, points in vertex_ports.items()}
        polygon_ports = {layer: [polygon.transformed(transform) for polygon in polygons]
                         for layer, polygons in polygon_ports.items()}
        for layer, layer_scale in scales.items():
            if layer_scale >= INTERIOR_CONTACT_SCALE:
                net_regions[layer] = _via_ports(net_regions[layer], scale)
                for via in net_tech.vias:
                    if via.layer.id == layer:
                        via.merge_distance = 0.0
        dbu /= scale
    vertex_ports, polygon_ports = dict(vertex_ports), dict(polygon_ports)
    terminals: Dict[Tuple[int, int], Tuple[int, kdb.DBox]] = {}
    automatic: Dict[int, str] = {}
    # What is counted on rectangles, by layer: its rectilinear conductors, and the rectilinear sheets of a tessellated
    # layer that a terminal contacts across its area, as KLayout's tessellation fails where a port covers its sheet
    counted: Dict[int, kdb.Region] = {}
    # The tessellated layers for which KPEX chose the area limit
    limited: Set[int] = set()
    for conductor in net_tech.conductors:
        if conductor.algorithm != pb_RExtractorTech.ALGORTTHM_UNSPECIFIED:
            continue
        conductor.algorithm = pb_RExtractorTech.ALGORITHM_SQUARE_COUNTING
        layer = conductor.layer.id
        metal = net_regions.get(layer)
        if metal is None or conductor.resistance == 0 or metal.non_rectilinear().is_empty():
            continue
        # Axial square counting halves the number of squares in a 45° strip.
        conductor.algorithm = pb_RExtractorTech.ALGORITHM_TESSELATION
        name = conductor.layer.canonical_layer_name
        automatic[layer] = f"{name} (ID {layer})" if name else f"ID {layer}"
        # Convex metal needs it, too: with few triangles between them, two pins on a straight wire at 45° have less
        # resistance than the wire between them
        limit_given = bool(conductor.triangulation_max_area)
        if not limit_given:
            conductor.triangulation_max_area = _triangle_area_limit(metal) * dbu ** 2
            limited.add(layer)
        if not polygon_ports.get(layer):
            continue
        # Square counting uses the center of the terminal box. Passing
        # the polygon to KLayout's tessellator would instead remove the
        # entire area, and can fail where rounded terminal edges cross.
        projected = list(vertex_ports.get(layer, []))
        sheets = kdb.Shapes()
        for sheet in metal.each_merged():
            sheets.insert(sheet)
        # A port across its area stays a polygon, at its index
        ports = polygon_ports.pop(layer)
        across: Dict[int, kdb.Polygon] = {}
        tessellated_across: List[kdb.Polygon] = []
        counted_sheets: Set[kdb.Polygon] = set()
        for index, port in enumerate(ports):
            if terminal_contacts.get(layer, {}).get(index) is TerminalContact.AREA:
                sheet = _sheet_around(port, sheets)
                if sheet is not None:
                    across[index] = port
                    if sheet.is_rectilinear():
                        counted_sheets.add(sheet)
                    else:
                        tessellated_across.append(port)
                    continue
            contacts = dict.fromkeys(_terminal_centers(port, sheets))
            if not contacts:
                raise RuntimeError(f"No metal contact for terminal {index} on layer {layer} at {port.bbox()}")
            for position in contacts:
                terminals[layer, len(projected)] = index, port.bbox().to_dtype(dbu)
                projected.append(position)
        vertex_ports[layer] = projected
        if counted_sheets:
            counted[layer] = _region_like(metal, counted_sheets)
            net_regions[layer] = _region_like(metal, (s for s in metal.each_merged() if s not in counted_sheets))
        if across:
            polygon_ports[layer] = [across.get(index, kdb.Polygon()) for index in range(len(ports))]
        if tessellated_across and not limit_given:
            # The current flows in the metal around these ports, which can be a narrow rim
            around = net_regions[layer] - kdb.Region(tessellated_across)
            conductor.triangulation_max_area = _triangle_area_limit(around) * dbu ** 2

    # A limit for the average width is too coarse for the narrow parts of a sheet (#1059)
    finer: Dict[int, List['FinerSheet']] = {}
    via_contacts = _via_contacts(net_tech, net_regions, dbu) if limited else {}
    for conductor in net_tech.conductors:
        layer = conductor.layer.id
        if layer not in limited:
            continue
        cuts = [net_regions[via.layer.id] for via in net_tech.vias
                if layer in (via.bottom_conductor.id, via.top_conductor.id) and via.layer.id in net_regions]
        plates = {index: port for index, port in enumerate(polygon_ports.get(layer, ())) if port.num_points()}
        finer_by_sheet = _finer_sheets(conductor, net_regions[layer],
                                       vertex_ports.get(layer, []) + via_contacts.get(layer, []), plates, cuts,
                                       dbu, scale, automatic[layer], net_name)
        if finer_by_sheet:
            finer[layer] = list(finer_by_sheet.values())
            net_regions[layer] = _region_like(net_regions[layer], (s for s in net_regions[layer].each_merged()
                                                                   if s not in finer_by_sheet))

    # KLayout's square counting cuts right-angle corners diagonally (#927). Count the
    # squares of rectilinear conductors on rectangles, leaving their vias to KLayout.
    rectilinear = [conductor.layer.id for conductor in net_tech.conductors
                   if conductor.algorithm == pb_RExtractorTech.ALGORITHM_SQUARE_COUNTING
                   and conductor.layer.id in net_regions
                   and net_regions[conductor.layer.id].non_rectilinear().is_empty()]
    counted.update((layer, net_regions[layer]) for layer in rectilinear)
    native_tech = klayout_r_extractor_tech(net_tech)
    native_tech.skip_simplify = net_tech.skip_simplify or bool(counted or finer)
    native_regions = {layer: region for layer, region in net_regions.items() if layer not in rectilinear}
    native_vertex_ports = {layer: points for layer, points in vertex_ports.items() if layer not in rectilinear}
    native_polygon_ports = {layer: polygons for layer, polygons in polygon_ports.items() if layer not in rectilinear}
    try:
        network = klp.RNetExtractor(dbu).extract(native_tech, native_regions, native_vertex_ports,
                                                 native_polygon_ports)
    except RuntimeError as exc:
        if not automatic:
            raise
        network = _extract_despite_failing_tessellation(net_tech, native_tech.skip_simplify, native_regions,
                                                        native_vertex_ports, native_polygon_ports, dbu, scale,
                                                        automatic, exc, net_name)
    result: klp.RNetwork | _LocatedNetwork | _TerminalNetwork = network
    if counted or finer:
        # Without a conductor, KLayout's network has only the via nodes on its layer. On a tessellated layer, the
        # others don't touch the counted sheets
        vias: Dict[int, List[klp.RNode]] = {layer: [] for layer in counted}
        for node in network.each_node():
            if node.type() == klp.RNodeType.Internal and node.layer() in vias:
                vias[node.layer()].append(node)
        locations: Dict[int, kdb.DBox] = {}
        resistances = {conductor.layer.id: conductor.resistance for conductor in net_tech.conductors}
        for layer, metal in counted.items():
            # Like KLayout, create the node of a port only once it touches the conductor
            points: List[Tuple[kdb.Point, Callable[[], klp.RNode]]] = [
                (point, partial(network.create_node, klp.RNodeType.VertexPort, index, layer))
                for index, point in enumerate(vertex_ports.get(layer, []))]
            # KLayout locates a via node by the box of its cut. A rectangular cut contacts the conductor across
            # its area (#922). KLayout's own square counting connects a via at the center of its box, as here
            # a cut of another shape, or several cuts that it aggregates.
            cuts = _rectangular_cuts(net_tech, net_regions, layer)
            areas: List[Tuple[kdb.Box, Callable[[], klp.RNode]]] = []
            for via in vias[layer]:
                cut = via.location().to_itype(dbu)
                if (cut.left, cut.bottom, cut.right, cut.top) in cuts:
                    areas.append((cut, lambda node=via: node))
                else:
                    points.append((cut.center(), lambda node=via: node))
            polygons: List[Tuple[kdb.Polygon, Callable[[], klp.RNode]]] = [
                (polygon, partial(network.create_node, klp.RNodeType.PolygonPort, index, layer))
                for index, polygon in enumerate(polygon_ports.get(layer, []))]
            locations.update(extract_rectilinear_conductor(network, layer, resistances[layer], metal,
                                                           points, polygons, areas, dbu,
                                                           terminal_contacts.get(layer, {}), process_count))
        for layer, finer_ones in finer.items():
            locations.update(_add_finer_sheets(network, layer, resistances[layer], finer_ones,
                                               vertex_ports.get(layer, []), polygon_ports.get(layer, []), dbu))
        if not net_tech.skip_simplify:
            _keep_joined_locations(network, locations)
            network.simplify()
        result = _LocatedNetwork(network, locations)
    return _TerminalNetwork(result, terminals) if terminals else result


def _node_kind(node: klp.RNode | _LocatedNode | _TerminalNode) -> ResistanceNodeKind:
    match node.type():
        case klp.RNodeType.Internal:
            return ResistanceNodeKind.INTERNAL
        case klp.RNodeType.VertexPort:
            return ResistanceNodeKind.POINT_TERMINAL
        case klp.RNodeType.PolygonPort:
            return ResistanceNodeKind.POLYGON_TERMINAL
        case _:
            raise NotImplementedError(f"Reading KLayout's resistance node of type {node.type()}")


def resistance_network(network: klp.RNetwork | _LocatedNetwork | _TerminalNetwork, dbu: float) -> ResistanceNetwork:
    """
    :param network: of extract_resistor_network
    :param dbu: of the problem, in µm
    :return: the network without its branches that carry no current, e.g. to a vertex port at a tip (#726),
             which KLayout keeps as an infinite resistance
    """
    nodes = []
    for node in network.each_node():
        kind = _node_kind(node)
        box = node.location().to_itype(dbu)
        nodes.append(ResistanceNode(node_id=node.object_id(), kind=kind, layer_id=node.layer(),
                                    terminal_index=None if kind is ResistanceNodeKind.INTERNAL else node.port_index(),
                                    location=GridBox((box.left, box.bottom), (box.right, box.top))))
    elements = tuple(ResistanceElement(element.a().object_id(), element.b().object_id(), resistance)
                     for element in network.each_element()
                     if (resistance := element.resistance()) != inf)
    return ResistanceNetwork(tuple(nodes), elements)


class KLayoutResistanceSolver:
    """KLayout's resistance extraction, with vertex ports for the point terminals, polygon ports for the others"""

    def __init__(self, options: KLayoutResistanceOptions = KLayoutResistanceOptions(), process_count: int = 1):
        """
        :param process_count: that can work on a large net at the same time, at most. Its network is the same for any
                              number
        """
        self.options = options
        self.process_count = process_count

    def solve(self, problem: ResistanceProblem) -> ResistanceNetwork:
        tech = pb_RExtractorTech()
        self.options.populate(tech, problem.layers)
        regions = {layer: klayout_region(area) for layer, area in problem.shapes.items()}
        vertex_ports = {layer: [kdb.Point(x, y) for x, y in points]
                        for layer, points in problem.point_terminals.items()}
        polygon_ports = {layer: [klayout_polygon(polygon) for polygon in polygons]
                         for layer, polygons in problem.polygon_terminals.items()}
        try:
            network = extract_resistor_network(tech, regions, vertex_ports, polygon_ports, problem.database_unit_um,
                                               problem.terminal_contacts, problem.net_name, self.process_count)
        except RuntimeError as exc:
            raise RExtractionTechError(f"KLayout's resistance extraction fails for net "
                                       f"{problem.net_name}: {exc}") from exc
        return resistance_network(network, problem.database_unit_um)
