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
from math import gcd, inf
from typing import Dict, Iterator, List, Tuple

import klayout.db as kdb
import klayout.pex as klp

from kpex.common.planar_geometry import GridBox
from kpex.klayout._resistance_tech import KLayoutResistanceOptions
from kpex.klayout.planar_geometry import klayout_polygon, klayout_region
from kpex.klayout.via_geometry import (
    INTERIOR_CONTACT_SCALE, partition_via_cuts, via_contact, via_grid_scale, via_grid_transform,
)
from kpex.rcx25.r._materials import RExtractionTechError
from kpex.rcx25.r.resistance_solver import (
    ResistanceElement, ResistanceNetwork, ResistanceNode, ResistanceNodeKind, ResistanceProblem,
)

from kpex_protobuf.kpex.klayout.r_extractor_tech_pb2 import RExtractorTech as pb_RExtractorTech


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
class _TerminalElement:
    element: klp.RElement
    first: klp.RNode | _TerminalNode
    second: klp.RNode | _TerminalNode

    def a(self) -> klp.RNode | _TerminalNode:
        return self.first

    def b(self) -> klp.RNode | _TerminalNode:
        return self.second

    def resistance(self) -> float:
        return self.element.resistance()


class _TerminalNetwork:
    """Restore polygon identities and physical bounds on immutable KLayout point nodes."""

    def __init__(self, network: klp.RNetwork, terminals: Dict[Tuple[int, int], Tuple[int, kdb.DBox]]):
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

    def each_element(self) -> Iterator[_TerminalElement]:
        for element in self.network.each_element():
            a, b = element.a(), element.b()
            first = self.contacts.get(a.object_id(), a)
            second = self.contacts.get(b.object_id(), b)
            if first.object_id() != second.object_id():
                yield _TerminalElement(element, first, second)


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


def extract_resistor_network(tech: pb_RExtractorTech,
                             regions: Dict[int, kdb.Region],
                             vertex_ports: Dict[int, List[kdb.Point]],
                             polygon_ports: Dict[int, List[kdb.Polygon]],
                             dbu: float) -> klp.RNetwork | _TerminalNetwork:
    """Scale conductors, cuts and ports together while retaining physical units."""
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
    automatic: List[str] = []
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
        automatic.append(f"{name} (ID {layer})" if name else f"ID {layer}")
        # A long strip's width approaches twice the area divided by the perimeter.
        # Resolve bends on that scale, without forcing a fine mesh on large plates.
        if not conductor.triangulation_max_area and any(not p.is_convex() for p in metal.each_merged()):
            width = 2 * metal.area() / metal.perimeter()
            conductor.triangulation_max_area = max(width ** 2 / 10, metal.area() / 4096) * dbu ** 2
        if not polygon_ports.get(layer):
            continue
        # Square counting uses the center of the terminal box. Passing
        # the polygon to KLayout's tessellator would instead remove the
        # entire area, and can fail where rounded terminal edges cross.
        projected = list(vertex_ports.get(layer, []))
        sheets = kdb.Shapes()
        for sheet in metal.each_merged():
            sheets.insert(sheet)
        for index, port in enumerate(polygon_ports.pop(layer)):
            contacts = dict.fromkeys(_terminal_centers(port, sheets))
            if not contacts:
                raise RuntimeError(f"No metal contact for terminal {index} on layer {layer} at {port.bbox()}")
            for position in contacts:
                terminals[layer, len(projected)] = index, port.bbox().to_dtype(dbu)
                projected.append(position)
        vertex_ports[layer] = projected

    native_tech = klayout_r_extractor_tech(net_tech)
    try:
        network = klp.RNetExtractor(dbu).extract(native_tech, net_regions, vertex_ports, polygon_ports)
    except RuntimeError as exc:
        if not automatic:
            raise
        # KLayout extracts all layers together. Report the choices without
        # attributing the failure to a particular layer or changing the model.
        raise RuntimeError(f"{exc}. Layers selected for automatic tessellation: {', '.join(automatic)}") from exc
    return _TerminalNetwork(network, terminals) if terminals else network


def _node_kind(node: klp.RNode | _TerminalNode) -> ResistanceNodeKind:
    match node.type():
        case klp.RNodeType.Internal:
            return ResistanceNodeKind.INTERNAL
        case klp.RNodeType.VertexPort:
            return ResistanceNodeKind.POINT_TERMINAL
        case klp.RNodeType.PolygonPort:
            return ResistanceNodeKind.POLYGON_TERMINAL
        case _:
            raise NotImplementedError(f"Reading KLayout's resistance node of type {node.type()}")


def resistance_network(network: klp.RNetwork | _TerminalNetwork, dbu: float) -> ResistanceNetwork:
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

    def __init__(self, options: KLayoutResistanceOptions = KLayoutResistanceOptions()):
        self.options = options

    def solve(self, problem: ResistanceProblem) -> ResistanceNetwork:
        tech = pb_RExtractorTech()
        self.options.populate(tech, problem.layers)
        regions = {layer: klayout_region(area) for layer, area in problem.shapes.items()}
        vertex_ports = {layer: [kdb.Point(x, y) for x, y in points]
                        for layer, points in problem.point_terminals.items()}
        polygon_ports = {layer: [klayout_polygon(polygon) for polygon in polygons]
                         for layer, polygons in problem.polygon_terminals.items()}
        try:
            network = extract_resistor_network(tech, regions, vertex_ports, polygon_ports, problem.database_unit_um)
        except RuntimeError as exc:
            raise RExtractionTechError(f"KLayout's resistance extraction fails for net "
                                       f"{problem.net_name}: {exc}") from exc
        return resistance_network(network, problem.database_unit_um)
