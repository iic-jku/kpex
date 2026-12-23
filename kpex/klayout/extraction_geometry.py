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

"""
The extraction geometry of an extraction context (see kpex.common.extraction_geometry),
and the layer regions that the capacitance extraction of the 2.5D engine takes from a geometry
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import cache, cached_property, cmp_to_key
import hashlib
from pathlib import Path
from typing import Any, Collection, Dict, Final, Iterable, Iterator, List, Optional, Sequence, Set, Tuple

import klayout.db as kdb

from ..common.artifacts import ArtifactError
from ..common.connectivity_snapshot import snapshot_top_circuit, validate_connectivity_snapshot
from ..common.extraction_geometry import (
    EXTRACTION_GEOMETRY_SCHEMA_VERSION, ExtractionGeometrySource, InMemoryExtractionGeometry,
    validate_extraction_geometry,
)
from ..common.indexed_extraction_geometry import LayerShapes, Terminal, write_indexed_extraction_geometry_layers
from ..common.planar_geometry import GridPoint, GridPolygon, polygons_overlap
from ..tech_info import TechInfo
from ..types import GDSPair, LVSLayerName, NetName
from ..util.disjoint_sets import DisjointSets
from ..version import __version__
from .connectivity_snapshot import export_connectivity_snapshot
from .lvsdb_extractor import (
    KLayoutExtractionContext, LVSDBError, extracted_lvs_layer_names, layer_region, net_polygons,
)
from .shapes_pb2_converter import add_hull_points
from kpex_protobuf.kpex.connectivity.connectivity_snapshot_pb2 import ExtractionConnectivity, DeviceClass
from kpex_protobuf.kpex.geometry.planar_shapes_pb2 import Point2D, Polygon2D
from kpex_protobuf.kpex.layout.device_layer_shapes_pb2 import DeviceLayerShapes
from kpex_protobuf.kpex.layout.extraction_geometry_pb2 import ExtractionGeometry
from kpex_protobuf.kpex.result.artifact_pb2 import ArtifactReference

# NOTE: the position of the gate among the terminals of a MOSFET, which its type fixes (see DeviceClass.Type)
MOSFET_GATE_TERMINAL_INDEX: Final[int] = 1

Edge = Tuple[GridPoint, GridPoint]
Rings = List[List[GridPoint]]

# NOTE: KLayout's integer coordinates are 32 bits
KLAYOUT_COORDINATE_MIN: Final[int] = -2 ** 31
KLAYOUT_COORDINATE_MAX: Final[int] = 2 ** 31 - 1


def export_extraction_geometry(pex_context: KLayoutExtractionContext,
                               snapshot: ExtractionConnectivity,
                               snapshot_sha256: str,
                               kpex_version: str) -> ExtractionGeometry:
    """
    :param pex_context: as prepared for the extraction (see KLayoutExtractionContext.prepare_extraction)
    :param snapshot: of its netlist (see export_connectivity_snapshot), whose IDs the geometry refers to
    :param snapshot_sha256: the digest of the bytes of the snapshot
    :return: the shapes of the nets on each LVS layer that has shapes, as the context has them,
             and of the device terminals that are connected
    :raise LVSDBError: for a layout without shapes, or an LVS database inconsistent with its netlist
    """
    return ExtractionGeometryExport(pex_context, snapshot, snapshot_sha256, kpex_version).message()


class ExtractionGeometryExport:
    """
    The shapes of an extraction geometry as KLayout polygons, by layer, which take much less memory than its messages,
    to make its message (see export_extraction_geometry) or to write it as an indexed file a layer at a time
    """

    def __init__(self,
                 pex_context: KLayoutExtractionContext,
                 snapshot: ExtractionConnectivity,
                 snapshot_sha256: str,
                 kpex_version: str):
        """
        Takes the shapes from the context

        :param pex_context: see export_extraction_geometry
        :param snapshot: see export_extraction_geometry
        :param snapshot_sha256: see export_extraction_geometry
        :raise LVSDBError: see export_extraction_geometry
        """
        lvsdb = pex_context.lvsdb
        bounds = pex_context.top_cell_bbox()
        if bounds.empty():
            raise LVSDBError(f"The layout of {pex_context.annotated_top_cell.name} has no shapes to extract")
        header = ExtractionGeometry(
            schema_version=EXTRACTION_GEOMETRY_SCHEMA_VERSION,
            kpex_version=kpex_version,
            connectivity_snapshot_sha256=snapshot_sha256,
            database_unit_um=pex_context.dbu,
            device_modeling=ExtractionGeometry.BLACK_BOX if pex_context.blackbox_devices
            else ExtractionGeometry.WHITE_BOX,
        )
        header.layout_bounds.lower_left.x, header.layout_bounds.lower_left.y = bounds.left, bounds.bottom
        header.layout_bounds.upper_right.x, header.layout_bounds.upper_right.y = bounds.right, bounds.top

        top_circuit = snapshot_top_circuit(snapshot)
        net_ids = {net.name: net.id for net in top_circuit.nets}

        lvs_layer_names = {index: lvsdb.layer_name(index) for index in lvsdb.layer_indexes()}
        if len(set(lvs_layer_names.values())) != len(lvs_layer_names):
            raise LVSDBError(f"The LVS database has layers of the same name: {sorted(lvs_layer_names.values())}")

        polygons_by_net_by_index: Dict[int, Dict[int, List[kdb.Polygon]]] = {}
        for index, lvs_layer_name in lvs_layer_names.items():
            annotated_index = pex_context.layer_index_map.get(index, None)
            if annotated_index is None:
                continue
            region = kdb.Region(pex_context.annotated_layout.top_cell().begin_shapes_rec(annotated_index))
            region.enable_properties()
            polygons_by_net: Dict[int, List[kdb.Polygon]] = {}
            for net_name, polygon in net_polygons(region):
                pieces = simple_polygons(polygon)
                if pieces:
                    net_id = net_ids.get(net_name)
                    if net_id is None:
                        raise LVSDBError(f"The shapes of net '{net_name}' on LVS layer '{lvs_layer_name}' "
                                         f"belong to no net of the connectivity snapshot")
                    polygons_by_net.setdefault(net_id, []).extend(pieces)
            if polygons_by_net:
                polygons_by_net_by_index[index] = polygons_by_net

        polygons_by_index_by_terminal: Dict[Terminal, Dict[int, List[kdb.Polygon]]] = {}
        for device in pex_context.top_circuit.each_device():
            if device.device_abstract is None:
                continue  # NOTE: created by the LVS script, not extracted, so without shapes (see devices_by_name)
            for terminal_index, terminal in enumerate(device.device_class().terminal_definitions()):
                polygons_by_index: Dict[int, List[kdb.Polygon]] = {}
                for reference in pex_context.terminal_refs[(device.id(), terminal.id())]:
                    for index, shapes in pex_context.shapes_of_terminal(device, reference).items():
                        pieces = [piece for polygon in shapes.each() for piece in simple_polygons(polygon)]
                        if pieces:
                            polygons_by_index.setdefault(index, []).extend(pieces)
                if polygons_by_index:
                    polygons_by_index_by_terminal[(device.id(), terminal_index)] = polygons_by_index

        terminal_indexes = {index for polygons_by_index in polygons_by_index_by_terminal.values()
                            for index in polygons_by_index}
        layer_ids: Dict[int, int] = {}
        for index, lvs_layer_name in lvs_layer_names.items():
            if index not in polygons_by_net_by_index and index not in terminal_indexes:
                continue
            layer = header.layers.add(id=len(layer_ids) + 1, lvs_layer_name=lvs_layer_name)
            layer_ids[index] = layer.id

        self.header = header
        self._polygons_by_net_by_layer: Dict[int, Dict[int, List[kdb.Polygon]]] = {
            layer_ids[index]: polygons_by_net for index, polygons_by_net in polygons_by_net_by_index.items()}
        # NOTE: the terminals in the order of the devices
        self._terminal_positions = {terminal: position
                                    for position, terminal in enumerate(polygons_by_index_by_terminal)}
        self._polygons_by_terminal_by_layer: Dict[int, Dict[Terminal, List[kdb.Polygon]]] = defaultdict(dict)
        for terminal, polygons_by_index in polygons_by_index_by_terminal.items():
            for index, polygons in polygons_by_index.items():
                self._polygons_by_terminal_by_layer[layer_ids[index]][terminal] = polygons
        self._released = False

    def message(self) -> ExtractionGeometry:
        """
        :return: see export_extraction_geometry
        """
        self._check_shapes()
        geometry = ExtractionGeometry()
        geometry.CopyFrom(self.header)
        for layer in geometry.layers:
            layer.net_shapes.extend(self._net_shapes(layer.id))
        geometry.terminal_regions.extend(self._terminal_regions())
        return geometry

    def write(self, path: Path, root: Path, snapshot: ExtractionConnectivity,
              snapshot_sha256: str) -> ArtifactReference:
        """
        Writes the geometry as an indexed file (see write_indexed_extraction_geometry_layers), a layer at a time,
        and releases the polygons of each layer once its messages are made: the messages are never in memory whole,
        and the polygons are gone at the end, which leaves the export used up

        :param path: of the file, below the directory root of the result that refers to it;
                     an earlier file there is replaced, once the whole geometry is written
        :param snapshot: see export_extraction_geometry
        :param snapshot_sha256: see export_extraction_geometry
        :return: the reference to the file, for its result, with the digest of the bytes written
        :raise ArtifactError: for a geometry that violates its contract, of which nothing is written,
                              or a file that cannot be written
        """
        self._check_shapes()
        self._released = True
        return write_indexed_extraction_geometry_layers(path, root, self.header, self._layers_releasing_polygons(),
                                                        snapshot, snapshot_sha256)

    def _check_shapes(self):
        if self._released:
            raise ValueError('the export has written and released its shapes')

    def _net_shapes(self, layer_id: int) -> List[ExtractionGeometry.NetShapes]:
        """
        :return: the shapes of the nets on the layer, in the order of the layout
        """
        net_shapes = []
        for net_id, polygons in self._polygons_by_net_by_layer.get(layer_id, {}).items():
            net_shapes.append(ExtractionGeometry.NetShapes(net_id=net_id))
            _add_polygon_messages(polygons, net_shapes[-1].polygons)
        return net_shapes

    def _terminal_regions(self, layer_id: Optional[int] = None) -> List[ExtractionGeometry.TerminalRegion]:
        """
        :param layer_id: of the layer whose regions to make, None for all
        :return: the terminal regions, those of a terminal together, the terminals in the order of the devices,
                 and each terminal's on its layers in their order
        """
        regions = [(self._terminal_positions[terminal], region_layer_id, terminal, polygons)
                   for region_layer_id, polygons_by_terminal in self._polygons_by_terminal_by_layer.items()
                   if layer_id is None or region_layer_id == layer_id
                   for terminal, polygons in polygons_by_terminal.items()]
        regions.sort(key=lambda region: region[:2])
        return [_terminal_region(terminal, region_layer_id, polygons)
                for _, region_layer_id, terminal, polygons in regions]

    def _layers_releasing_polygons(self) -> Iterator[LayerShapes]:
        """
        :return: the shapes of each layer of the header, as messages made as they are taken, after which the polygons
                 of the layer are gone
        """
        for layer in self.header.layers:
            shapes = LayerShapes(layer.id, self._net_shapes(layer.id), self._terminal_regions(layer.id))
            self._polygons_by_net_by_layer.pop(layer.id, None)
            self._polygons_by_terminal_by_layer.pop(layer.id, None)
            yield shapes
            # NOTE: released before the messages of the next layer are made, as the writer releases them too
            del shapes


def _terminal_region(terminal: Terminal, layer_id: int,
                     polygons: List[kdb.Polygon]) -> ExtractionGeometry.TerminalRegion:
    device_id, terminal_index = terminal
    region = ExtractionGeometry.TerminalRegion(device_id=device_id, terminal_index=terminal_index, layer_id=layer_id)
    _add_polygon_messages(polygons, region.polygons)
    return region


def export_device_layer_shapes(top_cell: kdb.Cell, dbu: float, gds_pairs: Iterable[GDSPair]) -> DeviceLayerShapes:
    """
    :param top_cell: of the source layout, the top cell of the extraction
    :param dbu: of the extraction geometry, in µm
    :param gds_pairs: of the device layers, of which those without shapes are left out
    :return: the shapes of the layout on the device layers, flat and merged, in grid units of dbu
    """
    layout = top_cell.layout()
    transform = kdb.ICplxTrans(layout.dbu / dbu)
    shapes = DeviceLayerShapes()
    for gds_pair in sorted(set(gds_pairs)):
        index = layout.find_layer(*gds_pair)
        if index is None:
            continue
        region = kdb.Region(top_cell.begin_shapes_rec(index)).transformed(transform).merged()
        polygons = [polygon_message(piece) for polygon in region.each() for piece in simple_polygons(polygon)]
        if polygons:
            layer = shapes.layers.add(polygons=polygons)
            layer.gds_pair.layer, layer.gds_pair.datatype = gds_pair
    return shapes


def extraction_geometry_regions(pex_context: KLayoutExtractionContext) -> ExtractionGeometryRegions:
    """
    Prepare the same validated inputs in memory for extractions that save no files, e.g. calibration patterns.
    """
    snapshot = export_connectivity_snapshot(netlist=pex_context.lvsdb.netlist(),
                                            top_cell_name=pex_context.annotated_top_cell.name,
                                            substrate_net_name=pex_context.substrate_net_name,
                                            labels_by_net_name=pex_context.labels_by_net_name,
                                            port_labels_by_net_name=pex_context.port_labels_by_net_name(),
                                            schematic_names=pex_context.schematic_names,
                                            kpex_version=__version__)
    validate_connectivity_snapshot(snapshot)
    # NOTE: of the bytes that a run would save in binary protobuf
    snapshot_sha256 = hashlib.sha256(snapshot.SerializeToString(deterministic=True)).hexdigest()
    geometry = export_extraction_geometry(pex_context, snapshot, snapshot_sha256, __version__)
    validate_extraction_geometry(geometry, snapshot, snapshot_sha256)
    return ExtractionGeometryRegions(InMemoryExtractionGeometry(geometry), snapshot, pex_context.tech)


def _polygon_rings(polygon: kdb.Polygon) -> Rings:
    return [[(point.x, point.y) for point in polygon.each_point_hull()],
            *([(point.x, point.y) for point in polygon.each_point_hole(hole)] for hole in range(polygon.holes()))]


def simple_polygons(polygon: kdb.Polygon) -> List[kdb.Polygon]:
    """
    :param polygon: as the layout has it, e.g. with its holes as cutlines of its outer ring, which retrace them
    :return: polygons that divide its area, of its points only, each with rings as Polygon2D requires them: simple,
             with holes strictly inside the outer ring, which touch no other ring (see planar_shapes.proto)
    """
    if polygon.is_box():
        return [polygon] if polygon.area() > 0 else []
    pieces = []
    # NOTE: with min_coherence, parts of the polygon that touch at a point become polygons of their own. A hole
    #       that touches the outer ring, or another hole, at a point becomes one ring with it, which passes the point
    #       twice. KLayout leaves out a point on the line through its neighbors, so that a ring passes such a point
    #       once, or a polygon has a point of another on an edge, where their merge can fill a gap narrower than a
    #       grid unit (see exact_polygon). With their edges divided at these points, such polygons are divided by
    #       their own points, without the operations of KLayout
    merged = list(kdb.Region(polygon).merged(True, 0).each())
    polygons = [_polygon_rings(part) for part in merged]
    for merged_polygon, original, rings in zip(merged, polygons, _split(polygons)):
        if sum(map(len, rings)) == sum(map(len, original)) and len(set().union(*rings)) == sum(map(len, rings)):
            pieces.append(merged_polygon)
            continue
        parts = _divided(rings)
        # NOTE: exact by construction, checked as polygons like these are rare: where the edges of the parts, less
        #       those between two of them, are those of the polygon, the parts cover it once, without gaps
        if _boundary(parts) != _boundary([rings]) or \
                any(len(set().union(*part)) < sum(map(len, part)) for part in parts):
            raise LVSDBError(f'Dividing the polygon in {merged_polygon.bbox()} where its rings touch would change '
                             f'its area')
        pieces.extend(exact_polygon([kdb.Point(*point) for point in part[0]],
                                    ([kdb.Point(*point) for point in hole] for hole in part[1:]))
                      for part in parts)
    return pieces


def _split(polygons: List[Rings]) -> List[Rings]:
    """
    :return: the rings of the polygons, with each edge divided at the points of the polygons that lie within it
    """
    by_x = sorted({point for rings in polygons for ring in rings for point in ring})
    by_y = sorted((y, x) for x, y in by_x)
    split = []
    for rings in polygons:
        split.append([])
        for ring in rings:
            points: List[GridPoint] = []
            for start, end in zip(ring, ring[1:] + ring[:1]):
                points.append(start)
                points.extend(_within(start, end, by_x, by_y))
            split[-1].append(points)
    return split


def _within(start: GridPoint, end: GridPoint, by_x: List[GridPoint], by_y: List[GridPoint]) -> List[GridPoint]:
    """
    :param by_x: points, sorted by x, then y
    :param by_y: the same points as (y, x), sorted
    :return: the points that lie within the edge from the start to the end, from the start
    """
    (left, right), (bottom, top) = sorted((start[0], end[0])), sorted((start[1], end[1]))
    # NOTE: those from the lower left to the upper right corner of the edge's bounds in one order, of which there
    #       are fewer: all on an edge along an axis, and among them those on an oblique edge
    x_range = bisect_left(by_x, (left, bottom)), bisect_right(by_x, (right, top))
    y_range = bisect_left(by_y, (bottom, left)), bisect_right(by_y, (top, right))
    if x_range[1] - x_range[0] <= y_range[1] - y_range[0]:
        candidates = by_x[x_range[0]:x_range[1]]
    else:
        candidates = [(x, y) for y, x in by_y[y_range[0]:y_range[1]]]
    direction = _offset(start, end)
    length = _dot(direction, direction)
    within = [point for point in candidates
              if _cross(direction, _offset(start, point)) == 0 and 0 < _dot(direction, _offset(start, point)) < length]
    return sorted(within, key=lambda point: _dot(direction, _offset(start, point)))


def _divided(rings: Rings) -> List[Rings]:
    """
    Divides a polygon whose rings touch. Where a ring passes a point twice, the polygon has an angle of less than
    a half turn at one of these passes: it cuts off the fan of the triangles of the point and the points that it
    sees within that angle. The rest can pass other points twice, or have a point on the line through its
    neighbors (see _fan_corner), where it is divided the same way. As each fan takes area, this ends.

    :param rings: of a merged polygon, as KLayout orients them: the polygon lies to the right of their edges, which
                  have no point of the rings within them
    :return: the rings of the parts of the polygon, the outer ring first, which pass each point once, and have no
             point on the line through its neighbors
    """
    pending, parts = _polygons(_edges(rings)), []
    while pending:
        current = pending.pop()
        corner = _fan_corner(current)
        if corner is None:
            parts.append(current)
            continue
        apex, chain = _fan(current, *corner)
        parts.extend([[apex, *chain[first:last + 1]]] for first, last in _fan_parts(apex, chain))
        edges = _edges(current)
        fan = {(apex, chain[0]), *zip(chain, chain[1:]), (chain[-1], apex)}
        pending.extend(_polygons((edges - fan) | {(end, start) for start, end in fan - edges}))
    return parts


def _fan_corner(rings: Rings) -> Optional[Tuple[int, int]]:
    """
    :return: the ring and position of a pass of a point that the rings pass twice, where the polygon has an angle of
             less than a half turn, else of a point on the line through its neighbors, else None. KLayout leaves such
             a point out of the polygons that it passes to complex_op, so that it lies on an edge of another part
             instead, and their merge there can fill a gap narrower than a grid unit (e.g. a part of an oblique hole)
    """
    passes = Counter(point for ring in rings for point in ring)
    straight = None
    for index, ring in enumerate(rings):
        for position, point in enumerate(ring):
            turn = _cross(_offset(point, ring[(position + 1) % len(ring)]), _offset(point, ring[position - 1]))
            if turn < 0 and passes[point] > 1:
                return index, position
            if turn == 0 and straight is None:
                straight = index, position
    return straight


def _fan(rings: Rings, index: int, position: int) -> Tuple[GridPoint, List[GridPoint]]:
    """
    :return: the point of the ring at the position, and the points that it sees within the polygon's angle there,
             of at most a half turn, in clockwise order, from its neighbor after it to that before it. The triangles
             of the point and each two of these that follow each other lie in the polygon, without other points
    """
    ring = rings[index]
    apex, after, before = ring[position], ring[(position + 1) % len(ring)], ring[position - 1]
    convex = _cross(_offset(apex, after), _offset(apex, before)) < 0
    edges = [(other[corner - 1], other[corner]) for other in rings for corner in range(len(other))]
    seen = [point for point in dict.fromkeys(point for other in rings for point in other)
            if _cross(_offset(apex, after), _offset(apex, point)) < 0
            and (not convex or _cross(_offset(apex, point), _offset(apex, before)) < 0)
            and _sees(apex, point, edges)]
    seen.sort(key=cmp_to_key(lambda first, second: _cross(_offset(apex, first), _offset(apex, second))))
    return apex, [after, *seen, before]


def _fan_parts(apex: GridPoint, chain: List[GridPoint]) -> List[Tuple[int, int]]:
    """
    :return: the first and last positions in the chain of a fan (see _fan) of its parts: it is divided at a point
             on the line through its neighbors, and where the angle at the apex would reach a half turn
    """
    parts, first = [], 0
    for middle in range(1, len(chain) - 1):
        if _cross(_offset(chain[middle - 1], chain[middle]), _offset(chain[middle], chain[middle + 1])) == 0 or \
                _cross(_offset(apex, chain[first]), _offset(apex, chain[middle + 1])) >= 0:
            parts.append((first, middle))
            first = middle
    parts.append((first, len(chain) - 1))
    return parts


def _edges(rings: Rings) -> Set[Edge]:
    return {(ring[corner - 1], ring[corner]) for ring in rings for corner in range(len(ring))}


def _polygons(edges: Set[Edge]) -> List[Rings]:
    """
    :param edges: of an area, which lies to their right, which meet at their points only
    :return: the rings of its polygons, the outer ring first, as KLayout merges them with min_coherence: where
             parts of the area touch at a point, each is a polygon of its own, and where a ring touches another ring
             of the same polygon, or itself, the two are one ring, which passes the point twice
    """
    targets: Dict[GridPoint, List[GridPoint]] = defaultdict(list)
    for start, end in edges:
        targets[start].append(end)
    rings, used = [], set()
    for first in sorted(edges):
        if first in used:
            continue
        ring, (start, end) = [], first
        while (start, end) not in used:
            used.add((start, end))
            ring.append(start)
            start, end = end, _bounding(start, end, targets[end])
        rings.append(ring)
    polygons = [[ring] for ring in rings if _area2(ring) < 0]
    for hole in (ring for ring in rings if _area2(ring) > 0):
        # NOTE: the middle of an edge (in half grid units), which lies on no other ring, unlike its points
        middle = (hole[-1][0] + hole[0][0], hole[-1][1] + hole[0][1])
        min((polygon for polygon in polygons if _encloses(polygon[0], middle)),
            key=lambda polygon: -_area2(polygon[0])).append(hole)
    return polygons


def _bounding(previous: GridPoint, point: GridPoint, ends: List[GridPoint]) -> GridPoint:
    """
    :return: of the edges from the point to the ends, the end of that which bounds the area to the right of the edge
             from the previous point there: the first counterclockwise from the direction back to it
    """
    back = _offset(point, previous)

    def half(end: GridPoint) -> int:
        direction = _offset(point, end)
        return 0 if _cross(back, direction) > 0 or (_cross(back, direction) == 0 and _dot(back, direction) > 0) else 1

    return min(ends, key=cmp_to_key(lambda first, second: half(first) - half(second) or
                                    -_cross(_offset(point, first), _offset(point, second))))


def _boundary(polygons: Iterable[Rings]) -> Dict[Edge, int]:
    """
    :return: the edges of the polygons, each undirected, by the number of times they have it in one direction less
             the other, so that the edges of two of them that abut cancel, leaving those of their union
    """
    counts: Dict[Edge, int] = defaultdict(int)
    for rings in polygons:
        for start, end in _edges(rings):
            counts[min(start, end), max(start, end)] += 1 if start < end else -1
    return {edge: count for edge, count in counts.items() if count}


def _encloses(ring: List[GridPoint], doubled: GridPoint) -> bool:
    """
    :param doubled: a point in half grid units, on no edge of the ring
    :return: whether the ring encloses the point
    """
    inside = False
    for (x1, y1), (x2, y2) in zip(ring, ring[1:] + ring[:1]):
        if (2 * y1 > doubled[1]) != (2 * y2 > doubled[1]):
            if (_cross((x2 - x1, y2 - y1), (doubled[0] - 2 * x1, doubled[1] - 2 * y1)) > 0) == (y2 > y1):
                inside = not inside
    return inside


def _area2(ring: List[GridPoint]) -> int:
    """
    :return: twice the area of the ring, negative if it runs clockwise
    """
    return sum(_cross(first, second) for first, second in zip(ring, ring[1:] + ring[:1]))


def _sees(start: GridPoint, end: GridPoint, edges: Sequence[Tuple[GridPoint, GridPoint]]) -> bool:
    """
    :return: whether no edge crosses the segment between the points, and no point of an edge lies between them
    """
    direction = _offset(start, end)
    for first, second in edges:
        for point in (first, second):
            offset = _offset(start, point)
            if _cross(direction, offset) == 0 and 0 < _dot(direction, offset) < _dot(direction, direction):
                return False
        edge = _offset(first, second)
        if _cross(direction, _offset(start, first)) * _cross(direction, _offset(start, second)) < 0 and \
                _cross(edge, _offset(first, start)) * _cross(edge, _offset(first, end)) < 0:
            return False
    return True


def _offset(start: GridPoint, end: GridPoint) -> GridPoint:
    return end[0] - start[0], end[1] - start[1]


def _cross(first: GridPoint, second: GridPoint) -> int:
    """
    :return: positive if the second vector turns counterclockwise from the first, negative if clockwise
    """
    return first[0] * second[1] - first[1] * second[0]


def _dot(first: GridPoint, second: GridPoint) -> int:
    return first[0] * second[0] + first[1] * second[1]


def polygon_message(polygon: kdb.Polygon) -> Polygon2D:
    message = Polygon2D()
    _set_polygon(message, polygon)
    return message


def _add_polygon_messages(polygons: Iterable[kdb.Polygon], messages: Any):
    """
    :param messages: the repeated field of Polygon2D to add the polygons to, in place, as making messages
                     that protobuf then copies takes much longer
    """
    for polygon in polygons:
        _set_polygon(messages.add(), polygon)


def _set_polygon(message: Polygon2D, polygon: kdb.Polygon):
    add_hull_points(polygon, message.outer.points)
    for hole in range(polygon.holes()):
        add_point = message.holes.add().points.add
        for point in polygon.each_point_hole(hole):
            add_point(x=point.x, y=point.y)


def klayout_point(point: Point2D, what: str) -> kdb.Point:
    """
    :param what: whose point it is, for the message of the error
    :raise ArtifactError: for a coordinate that KLayout can't represent
    """
    if not (KLAYOUT_COORDINATE_MIN <= point.x <= KLAYOUT_COORDINATE_MAX and
            KLAYOUT_COORDINATE_MIN <= point.y <= KLAYOUT_COORDINATE_MAX):
        raise ArtifactError(f"{what} has the point ({point.x}, {point.y}), outside the coordinates of KLayout, "
                            f"{KLAYOUT_COORDINATE_MIN} to {KLAYOUT_COORDINATE_MAX}")
    return kdb.Point(point.x, point.y)


def klayout_polygon(message: Polygon2D, what: str) -> kdb.Polygon:
    """
    :param what: whose polygon it is, for the message of the error
    :raise ArtifactError: for a coordinate that KLayout can't represent
    """
    def points(ring_points: Iterable[Point2D]) -> List[kdb.Point]:
        return [klayout_point(point, f"A polygon of {what}") for point in ring_points]

    return exact_polygon(points(message.outer.points), (points(hole.points) for hole in message.holes))


def exact_polygon(outer: List[kdb.Point], holes: Iterable[List[kdb.Point]]) -> kdb.Polygon:
    """
    :return: the polygon of the rings, with their points as they are. KLayout by default leaves out a point on the line
             through its neighbors, where the edge of an abutting polygon may end: its merge can then fill a gap
             narrower than a grid unit between them (e.g. a part of an oblique hole that a division left)
    """
    polygon = kdb.Polygon(outer, True)
    for hole in holes:
        polygon.insert_hole(hole, True)
    return polygon


@dataclass(frozen=True)
class _TerminalContact:
    """One connected footprint of a device terminal on one original LVS layer."""
    circuit_id: int
    net_id: int
    device_id: int
    terminal_index: int
    layer_id: int
    # Keep the original division into simple polygons, including coincident pieces.
    pieces: Tuple[kdb.Polygon, ...]


def _share_edge(first: GridPolygon, second: GridPolygon) -> bool:
    # Split at both polygons' vertices to match even a partial edge. A native edge
    # intersection can bridge a gap narrower than one grid unit on a diagonal.
    left, right = _split([list(first.rings()), list(second.rings())])
    boundary = _edges(left)
    return any((a, b) in boundary or (b, a) in boundary for a, b in _edges(right))


def _contact_components(pieces: Sequence[kdb.Polygon]) -> Iterator[List[int]]:
    """Partition a terminal's source polygons before rounding any intersections to the grid."""
    if len(pieces) == 1:
        yield [0]
        return

    @cache
    def outline(index: int) -> GridPolygon:
        outer, *holes = _polygon_rings(pieces[index])
        return GridPolygon(tuple(outer), tuple(tuple(hole) for hole in holes))

    # Restrict the search to touching bounds. Overlap or a common edge connects the pieces,
    # but a shared point alone has no width.
    shapes = kdb.Shapes()
    for index, piece in enumerate(pieces):
        shapes.insert(kdb.PolygonWithProperties(piece, {'index': index}))
    groups = DisjointSets(range(len(pieces)))
    for index, piece in enumerate(pieces):
        for candidate in shapes.each_touching(piece.bbox()):
            other = candidate.property('index')
            if other >= index or groups.find(index) == groups.find(other):
                continue
            # A grid-rounded intersection can miss positive area at an oblique tip.
            first, second = outline(index), outline(other)
            if _share_edge(first, second) or polygons_overlap(first, second):
                groups.union(index, other)

    members: Dict[int, List[int]] = defaultdict(list)
    for index in range(len(pieces)):
        members[groups.find(index)].append(index)
    yield from members.values()


class ExtractionGeometryRegions:
    """
    The shapes of an extraction geometry as KLayout regions, as the capacitance extraction of the 2.5D engine takes
    them, like those of KLayoutExtractionContext: with the property 'net', and by the GDS pairs of the tech info.
    It takes the shapes of a layer from its source when it converts them, so that a source that reads them as they
    are taken (an indexed file) holds only those of the converted layers in memory
    """

    def __init__(self,
                 geometry: ExtractionGeometrySource,
                 snapshot: ExtractionConnectivity,
                 tech: TechInfo):
        """
        :param geometry: valid, of the snapshot (see validate_extraction_geometry)
        """
        self.geometry = geometry
        self.snapshot = snapshot
        self.tech = tech
        self._regions: Dict[LVSLayerName, kdb.Region] = {}

    @property
    def dbu(self) -> float:
        return self.geometry.header.database_unit_um

    @property
    def blackbox_devices(self) -> bool:
        return self.geometry.header.device_modeling == ExtractionGeometry.BLACK_BOX

    @cached_property
    def layout_bounds(self) -> kdb.Box:
        bounds = self.geometry.header.layout_bounds
        return kdb.Box(klayout_point(bounds.lower_left, 'The layout bounds'),
                       klayout_point(bounds.upper_right, 'The layout bounds'))

    @cached_property
    def _layers(self) -> Dict[LVSLayerName, int]:
        """
        The IDs of the layers with net shapes by their names, in the order of the geometry, as the index of a source
        has them, without reading their shapes
        """
        layer_ids = self.geometry.layer_ids_with_net_shapes()
        return {layer.lvs_layer_name: layer.id for layer in self.geometry.header.layers if layer.id in layer_ids}

    @cached_property
    def _net_names(self) -> Dict[int, NetName]:
        return {net.id: net.name for net in snapshot_top_circuit(self.snapshot).nets}

    def _region(self, name: LVSLayerName) -> kdb.Region:
        if name not in self._regions:
            region = kdb.Region()
            region.enable_properties()
            for net_shapes in self.geometry.net_shapes(self._layers[name]):
                net_name = self._net_names[net_shapes.net_id]
                what = f"net '{net_name}' on LVS layer '{name}'"
                for polygon in net_shapes.polygons:
                    region.insert(kdb.PolygonWithProperties(klayout_polygon(polygon, what), {'net': net_name}))
            self._regions[name] = region
        return self._regions[name]

    @cached_property
    def lvs_layer_names_by_gds_pair(self) -> Dict[GDSPair, List[LVSLayerName]]:
        names_by_gds_pair, _ = extracted_lvs_layer_names(self._layers, self.tech, self.blackbox_devices)
        return names_by_gds_pair

    def shapes_of_layer(self,
                        gds_pair: GDSPair,
                        mark_device_capacitor_plates: bool = False,
                        lvs_layer_names: Optional[Sequence[LVSLayerName]] = None) -> Optional[kdb.Region]:
        """
        See KLayoutExtractionContext.shapes_of_layer. Only the selected source layers are converted
        to KLayout coordinates and regions. Each conversion is cached on this geometry.
        """
        names = [name for name in self.lvs_layer_names_by_gds_pair.get(gds_pair, [])
                 if lvs_layer_names is None or name in lvs_layer_names]
        if not names:
            return None
        return layer_region([(name, self._region(name)) for name in names], self.tech, mark_device_capacitor_plates)

    def shapes_by_net_name(self,
                           lvs_layer_name: LVSLayerName,
                           net_names: Optional[Collection[NetName]] = None) -> Dict[NetName, kdb.Region]:
        """
        :param net_names: only the shapes of these nets, default is all
        :return: the shapes of each net on an extracted LVS layer, none for a layer without net shapes,
                 converted on each call
        """
        layer_id = self._layers.get(lvs_layer_name, None)
        if layer_id is None:
            return {}
        net_ids = None if net_names is None else \
            {net_id for net_id, net_name in self._net_names.items() if net_name in net_names}
        shapes_by_net_name: Dict[NetName, kdb.Region] = {}
        for net_shapes in self.geometry.net_shapes(layer_id, net_ids):
            net_name = self._net_names[net_shapes.net_id]
            what = f"net '{net_name}' on LVS layer '{lvs_layer_name}'"
            polygons = [klayout_polygon(polygon, what) for polygon in net_shapes.polygons]
            if net_name in shapes_by_net_name:
                shapes_by_net_name[net_name].insert(polygons)
            else:
                shapes_by_net_name[net_name] = kdb.Region(polygons)
        return shapes_by_net_name

    @cached_property
    def _terminal_regions(self) -> Dict[Tuple[int, int], List[Tuple[LVSLayerName, ExtractionGeometry.TerminalRegion]]]:
        names = {layer.id: layer.lvs_layer_name for layer in self.geometry.header.layers}
        regions: Dict[Tuple[int, int], List[Tuple[LVSLayerName, ExtractionGeometry.TerminalRegion]]] = \
            defaultdict(list)
        for region in self.geometry.terminal_regions():
            regions[(region.device_id, region.terminal_index)].append((names[region.layer_id], region))
        return regions

    def terminal_shapes(self, device_id: int, terminal_index: int) -> List[Tuple[LVSLayerName, kdb.Region]]:
        """
        :param device_id: of a device of the top circuit of the snapshot
        :param terminal_index: in the terminal order of the device's class, from 0
        :return: the shapes by which the terminal connects to its net, on each LVS layer that has some,
                 in the order of the geometry, none for an unconnected terminal, converted on each call
        """
        shapes: List[Tuple[LVSLayerName, kdb.Region]] = []
        for lvs_layer_name, region in self._terminal_regions.get((device_id, terminal_index), ()):
            what = f"terminal {terminal_index} of device {device_id} on LVS layer '{lvs_layer_name}'"
            shapes.append((lvs_layer_name, kdb.Region([klayout_polygon(polygon, what)
                                                       for polygon in region.polygons])))
        return shapes

    def _terminal_contacts(self, device_class_ids: Set[int], terminal_index: int,
                           layer_ids: Set[int]) -> Iterator[_TerminalContact]:
        """Resolve selected contacts within the top circuit, before combining any layers or devices."""
        circuit = snapshot_top_circuit(self.snapshot)
        devices = {d.id: d for d in circuit.devices if d.device_class_id in device_class_ids}
        for region in self.geometry.terminal_regions(frozenset(layer_ids)):
            if region.terminal_index != terminal_index:
                continue
            device = devices.get(region.device_id)
            if device is None or not region.polygons:
                continue
            net_id = device.terminal_net_ids[terminal_index]
            what = f"terminal {terminal_index} of device {device.id} on layer {region.layer_id}"
            pieces = [klayout_polygon(p, what) for p in region.polygons]
            for component in _contact_components(pieces):
                yield _TerminalContact(circuit.id, net_id, device.id, terminal_index, region.layer_id,
                                       tuple(pieces[i] for i in component))

    @cached_property
    def mos_channels(self) -> kdb.Region:
        """
        See KLayoutExtractionContext.mos_channels: the regions of the gates of the MOSFETs on the gate poly
        """
        gate_poly_gds_pair = self.tech.gds_pair(self.tech.gate_poly_layer.name)
        gate_poly_layer_ids = {layer.id for layer in self.geometry.header.layers
                               if self.tech.gds_pair_for_computed_layer_name.get(layer.lvs_layer_name) ==
                               gate_poly_gds_pair}
        mosfet_classes = {c.id for c in self.snapshot.device_classes
                          if c.type in (DeviceClass.MOSFET_3, DeviceClass.MOSFET_4)}
        channels = kdb.Region()
        for contact in self._terminal_contacts(mosfet_classes, MOSFET_GATE_TERMINAL_INDEX, gate_poly_layer_ids):
            # Merge the original pieces only once. An intermediate union can round oblique edges.
            for piece in contact.pieces:
                channels.insert(piece)
        return channels.merged()
