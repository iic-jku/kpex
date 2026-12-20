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
Square counting of rectilinear conductors on rectangles cut across their wires

KLayout's square counting (``pexSquareCountingRExtractor.cc``) decomposes each polygon into convex
pieces through a triangulation. At a right-angle bend that cuts the corner square diagonally, and
its two halves count 2 ln 2 ≈ 1.39 squares (#927). Here, a rectilinear polygon is cut into
rectangles at its reflex vertices instead. Each rectangle then counts squares as KLayout does for
each of its convex pieces: the center of the box of each port, projected on the longer side, is
joined to the next one by the squares between them. A rectangle without contacts, joined to others
only on two opposite sides that face each other, projects on the axis between them instead.

A bend of equal widths thus counts half its corner square. In two-dimensional current flow, the
corner square of such a bend counts 1 − (2/π) ln 2 ≈ 0.559 squares (L. N. Trefethen, Analysis and
design of polygonal resistors by conformal mapping, ZAMP 35, 1984, Sec. 2(b)). Like any square
counting, the rectangles also ignore how current spreads at other junctions, for example 0.13
squares at a step from one to two widths, so no correction is applied to bends alone.
"""

from collections import defaultdict
from dataclasses import dataclass
from itertools import count
from typing import Callable, Dict, Iterable, Iterator, List, Sequence, Set, Tuple

import klayout.db as kdb
import klayout.pex as klp


@dataclass(frozen=True)
class _ReflexVertex:
    """A vertex with an interior angle of 270°, and the directions of its two edges away from it"""
    point: kdb.Point
    horizontal: int  # +1 if its horizontal edge continues to the right, -1 to the left
    vertical: int  # +1 if its vertical edge continues upwards, -1 downwards


def _contours(polygon: kdb.Polygon) -> Iterator[Tuple[List[kdb.Point], bool]]:
    """Each contour, and whether the polygon is on its left"""
    def doubled_area(points: List[kdb.Point]) -> int:
        return sum(p.x * q.y - q.x * p.y for p, q in zip(points, points[1:] + points[:1]))

    hull = list(polygon.each_point_hull())
    yield hull, doubled_area(hull) > 0
    for index in range(polygon.holes()):
        hole = list(polygon.each_point_hole(index))
        yield hole, doubled_area(hole) < 0


def _reflex_vertices(polygon: kdb.Polygon) -> List[_ReflexVertex]:
    vertices = []
    for points, interior_left in _contours(polygon):
        for index, point in enumerate(points):
            before, after = points[index - 1], points[(index + 1) % len(points)]
            incoming, outgoing = point - before, after - point
            turn = incoming.x * outgoing.y - incoming.y * outgoing.x
            # A turn away from the interior is reflex
            if (turn < 0) if interior_left else (turn > 0):
                horizontal = incoming if incoming.y == 0 else outgoing
                vertical = incoming if incoming.x == 0 else outgoing
                if horizontal.y or vertical.x:
                    raise ValueError(f"Polygon {polygon} is not rectilinear at {point}")
                # The edges away from the vertex: the outgoing one, and the incoming one reversed
                vertices.append(_ReflexVertex(
                    point,
                    horizontal=(1 if horizontal.x > 0 else -1) * (1 if horizontal is outgoing else -1),
                    vertical=(1 if vertical.y > 0 else -1) * (1 if vertical is outgoing else -1)))
    return vertices


def _horizontal_ends(polygon: kdb.Polygon, rays: Sequence[Tuple[kdb.Point, int]]) -> List[int]:
    """
    :param rays: by the reflex vertex they start from and their x direction, each into the interior
    :return: the x of the first point of the boundary on each ray
    """
    # Every piece of the horizontal decomposition reaches the boundary on its left and right.
    # A ray along a cut or edge at y ends where the piece below or above it ends first.
    tops: Dict[int, List[kdb.Box]] = defaultdict(list)
    bottoms: Dict[int, List[kdb.Box]] = defaultdict(list)
    for piece in polygon.decompose_trapezoids(kdb.Polygon.TD_simple):
        box = piece.bbox()
        tops[box.top].append(box)
        bottoms[box.bottom].append(box)
    ends = []
    for start, direction in rays:
        x = start.x
        if direction > 0:
            candidates = [box.right for box in tops[start.y] + bottoms[start.y] if box.left <= x < box.right]
        else:
            candidates = [box.left for box in tops[start.y] + bottoms[start.y] if box.left < x <= box.right]
        if not candidates:
            raise RuntimeError(f"No interior along y = {start.y} from {start} in direction {direction} "
                               f"of polygon {polygon}")
        ends.append(min(candidates) if direction > 0 else max(candidates))
    return ends


def _cuts(polygon: kdb.Polygon) -> Set[Tuple[Tuple[int, int], Tuple[int, int]]]:
    """
    One cut at each reflex vertex, which makes all pieces rectangles, by their end points

    A cut to another reflex vertex that caps a branch, i.e. where the edges of both vertices continue
    on the same side, separates the branch from the wire it joins. That keeps the junction square
    in the path along the wire, rather than shorting its two sides in the branch. Otherwise, the
    shorter cut crosses the wire rather than splitting it lengthwise. Equal cuts keep the
    horizontal one, which makes the result independent of the order of the vertices.
    """
    vertices = _reflex_vertices(polygon)
    by_point = {(v.point.x, v.point.y): v for v in vertices}
    horizontal_ends = _horizontal_ends(polygon, [(v.point, -v.horizontal) for v in vertices])
    # Rotating by 90° turns a vertical ray (x, y, dy) into the horizontal ray (-y, x, -dy)
    rotated = polygon.transformed(kdb.Trans.R90)
    vertical_ends = [-x for x in _horizontal_ends(rotated, [(kdb.Point(-v.point.y, v.point.x), v.vertical)
                                                            for v in vertices])]
    cuts = set()
    for vertex, x, y in zip(vertices, horizontal_ends, vertical_ends):
        start = (vertex.point.x, vertex.point.y)
        options = []
        for orientation, end in ((0, (x, vertex.point.y)), (1, (vertex.point.x, y))):
            other = by_point.get(end)
            caps_branch = other is not None and (other.vertical == vertex.vertical if orientation == 0
                                                 else other.horizontal == vertex.horizontal)
            length = abs(end[0] - start[0]) + abs(end[1] - start[1])
            options.append((not caps_branch, length, orientation, end))
        *_, end = min(options)
        cuts.add((min(start, end), max(start, end)))
    return cuts


def rectangles(polygon: kdb.Polygon) -> List[kdb.Box]:
    """
    :param polygon: rectilinear
    :return: the pieces of the polygon after one cut at each reflex vertex (see _cuts), in a fixed order
    """
    if polygon.is_box():
        return [polygon.bbox()]
    cuts = _cuts(polygon)
    horizontal_cuts: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    vertical_cuts: List[Tuple[int, int, int]] = []
    for (x1, y1), (x2, y2) in cuts:
        if y1 == y2:
            horizontal_cuts[y1].append((x1, x2))
        else:
            vertical_cuts.append((x1, y1, y2))
    # The horizontal decomposition has all horizontal cuts and more. Its pieces span the
    # height of every vertical cut they meet. Split them there, then join the pieces across
    # each of the other lines, which is possible where every reflex vertex has a cut.
    pieces = []
    for piece in polygon.decompose_trapezoids(kdb.Polygon.TD_simple):
        box = piece.bbox()
        splits = sorted({x for x, y1, y2 in vertical_cuts
                         if box.left < x < box.right and y1 <= box.bottom and box.top <= y2})
        for left, right in zip([box.left] + splits, splits + [box.right]):
            pieces.append(kdb.Box(left, box.bottom, right, box.top))

    parent = list(range(len(pieces)))

    def root(index: int) -> int:
        while parent[index] != index:
            index = parent[index]
        return index

    below: Dict[int, List[int]] = defaultdict(list)
    for index, box in enumerate(pieces):
        below[box.top].append(index)
    for j, box in enumerate(pieces):
        for i in below.get(box.bottom, ()):
            left, right = max(pieces[i].left, box.left), min(pieces[i].right, box.right)
            if left < right and not any(x1 <= left and right <= x2 for x1, x2 in horizontal_cuts.get(box.bottom, ())):
                if (pieces[i].left, pieces[i].right) != (box.left, box.right):
                    raise RuntimeError(f"Square counting cuts polygon {polygon} into a non-rectangular piece "
                                       f"at {pieces[i]} and {box}")
                parent[root(j)] = root(i)
    faces: Dict[int, kdb.Box] = {}
    for index, box in enumerate(pieces):
        key = root(index)
        faces[key] = faces[key] + box if key in faces else box
    return sorted(faces.values(), key=lambda b: (b.left, b.bottom, b.right, b.top))


def shared_edges(boxes: Sequence[kdb.Box]) -> List[Tuple[int, int, kdb.Box]]:
    """
    :return: each pair of boxes, by index, with a common edge of nonzero length, and that edge
    """
    shared = []
    right_sides: Dict[int, List[int]] = defaultdict(list)
    top_sides: Dict[int, List[int]] = defaultdict(list)
    for index, box in enumerate(boxes):
        right_sides[box.right].append(index)
        top_sides[box.top].append(index)
    for j, box in enumerate(boxes):
        for i in right_sides.get(box.left, ()):
            bottom, top = max(boxes[i].bottom, box.bottom), min(boxes[i].top, box.top)
            if bottom < top:
                shared.append((i, j, kdb.Box(box.left, bottom, box.left, top)))
        for i in top_sides.get(box.bottom, ()):
            left, right = max(boxes[i].left, box.left), min(boxes[i].right, box.right)
            if left < right:
                shared.append((i, j, kdb.Box(left, box.bottom, right, box.bottom)))
    return sorted(shared, key=lambda s: (s[0], s[1]))


def _indexed(boxes: Iterable[kdb.Box]) -> kdb.Shapes:
    """A box tree of the boxes, by their index"""
    tree = kdb.Shapes()
    for index, box in enumerate(boxes):
        tree.insert(box, index)
    return tree


def _touching(tree: kdb.Shapes, box: kdb.Box) -> List[int]:
    """:return: the indexes of the boxes of the tree that touch or overlap the box, in ascending order"""
    return sorted(shape.prop_id for shape in tree.each_touching(box))


# The keys of the ports of a polygon
_Port = Tuple[int, int]  # (kind, index)
_INTERNAL, _POINT, _POLYGON = 0, 1, 2


def _runs_along_y(box: kdb.Box, ports: Sequence[Tuple[_Port, kdb.Box]]) -> bool:
    """
    Whether the current in a rectangle runs along y

    KLayout takes the longer side of a convex piece. A rectangle without contacts that is joined to others
    only on two opposite sides, with joins that face each other, carries the current between those sides
    instead, also where it is wider than long: e.g. a piece of a wire between notches in either side, or a
    pad between two wires. Its longer side would put the joins on one cross-section. A rectangle with
    contacts keeps its longer side, where contacts on one cross-section stay shorted (#922).

    :param ports: with their locations
    """
    tall = box.width() < box.height()
    if any(port[0] != _INTERNAL for port, _ in ports):
        return tall
    # The extents of the joins along each side
    sides: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
    for _, edge in ports:
        if edge.width() == 0:
            sides['left' if edge.left == box.left else 'right'].append((edge.bottom, edge.top))
        else:
            sides['bottom' if edge.bottom == box.bottom else 'top'].append((edge.left, edge.right))

    def facing(side: str, opposite: str) -> bool:
        return set(sides) == {side, opposite} and any(max(low, other_low) < min(high, other_high)
                                                       for low, high in sides[side]
                                                       for other_low, other_high in sides[opposite])

    if facing('left', 'right'):
        return False
    return facing('bottom', 'top') or tall


def _chain(box: kdb.Box, along_y: bool,
           ports: Sequence[Tuple[_Port, kdb.Box]]) -> Iterator[Tuple[_Port, _Port, float]]:
    """
    The squares between the ports of a rectangle, as KLayout counts them for a convex piece
    (``SquareCountingRExtractor::do_extract``)

    Unlike KLayout, it takes the exact center of the box of each port. Rounded to the database unit, the
    center of e.g. a cut one unit wide at the end of a wire moves by half a unit, in a direction that
    depends on the orientation of the polygon.

    :param along_y: whether the current runs along y (see _runs_along_y)
    :param ports: in order, with their locations
    """
    # A piece along y is turned by 90° to lie flat
    if along_y:
        low, high, width = -box.top, -box.bottom, box.width()
        located = [(-(location.bottom + location.top) / 2, port) for port, location in ports]
    else:
        low, high, width = box.left, box.right, box.height()
        located = [((location.left + location.right) / 2, port) for port, location in ports]
    located.sort(key=lambda item: item[0])  # stable, like KLayout's multimap
    for (c, a), (cc, b) in zip(located, located[1:]):
        # KLayout integrates only from a port within the piece, up to its far end
        squares = (min(cc, high) - c) / width if low <= c < high else 0.0
        yield a, b, squares


@dataclass(frozen=True)
class _LocalNode:
    port: _Port
    location: kdb.Box  # in database units


def _polygon_network(polygon: kdb.Polygon,
                     points: Sequence[Tuple[int, kdb.Point]],
                     terminals: Sequence[Tuple[int, kdb.Polygon]]) -> Tuple[klp.RNetwork, Dict[int, _LocalNode]]:
    """
    :param points: point ports, by index, which can lie outside the polygon
    :param terminals: polygon ports, by index, which can lie outside the polygon
    :return: the simplified network of the polygon, in squares, with the ports and locations of its nodes
             by object ID (as KLayout's SquareCountingRExtractor::extract)
    """
    boxes = rectangles(polygon)
    edges = shared_edges(boxes)
    locations: Dict[_Port, kdb.Box] = {}
    ports_of_box: List[List[_Port]] = [[] for _ in boxes]
    for index, (i, j, edge) in enumerate(edges):
        port = (_INTERNAL, index)
        locations[port] = edge
        ports_of_box[i].append(port)
        ports_of_box[j].append(port)
    pieces = _indexed(boxes)
    for index, point in points:
        location = kdb.Box(point, point)
        # A port on the edge of two rectangles is a port of both
        for box_index in _touching(pieces, location):
            port = (_POINT, index)
            locations[port] = location
            ports_of_box[box_index].append(port)
    for index, terminal in terminals:
        for box_index in _touching(pieces, terminal.bbox()):
            if terminal.touches(boxes[box_index]):
                port = (_POLYGON, index)
                # KLayout locates a polygon port at the center of its whole box
                locations[port] = terminal.bbox()
                ports_of_box[box_index].append(port)

    links = []
    for box, ports in zip(boxes, ports_of_box):
        located = [(port, locations[port]) for port in ports]
        links.extend(_chain(box, _runs_along_y(box, located), located))

    # Join each internal node to the ports it shorts, like RNetwork::simplify, but keeping the locations
    parent: Dict[_Port, _Port] = {}

    def root(port: _Port) -> _Port:
        while parent.get(port, port) != port:
            port = parent[port]
        return port

    for a, b, squares in links:
        if squares == 0 and (a[0] == _INTERNAL or b[0] == _INTERNAL):
            ra, rb = root(a), root(b)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
    clusters: Dict[_Port, List[_Port]] = defaultdict(list)
    for port in locations:
        clusters[root(port)].append(port)
    alias: Dict[_Port, _Port] = {}
    for members in clusters.values():
        # A short cluster keeps one terminal port, or one internal node, and all other terminal ports
        survivor = min((p for p in members if p[0] != _INTERNAL), default=min(members))
        for port in members:
            alias[port] = survivor if port[0] == _INTERNAL else port
            if port[0] == _INTERNAL and port != survivor:
                locations[survivor] = locations[survivor] + locations[port]

    network = klp.RNetwork()
    nodes: Dict[_Port, klp.RNode] = {}
    node_types = {_INTERNAL: klp.RNodeType.Internal, _POINT: klp.RNodeType.VertexPort,
                  _POLYGON: klp.RNodeType.PolygonPort}
    for port in sorted(set(alias.values())):
        nodes[port] = network.create_node(node_types[port[0]], port[1])
    for a, b, squares in links:
        a, b = alias[a], alias[b]
        if a != b:
            network.create_element(squares, nodes[a], nodes[b])
    network.simplify()
    by_id = {node.object_id(): port for port, node in nodes.items()}
    return network, {node.object_id(): _LocalNode(by_id[node.object_id()], locations[by_id[node.object_id()]])
                     for node in network.each_node()}


def extract_rectilinear_conductor(network: klp.RNetwork,
                                  layer: int,
                                  sheet_resistance: float,
                                  region: kdb.Region,
                                  points: Sequence[Tuple[kdb.Point, Callable[[], klp.RNode]]],
                                  terminals: Sequence[Tuple[kdb.Polygon, Callable[[], klp.RNode]]],
                                  dbu: float) -> Dict[int, kdb.DBox]:
    """
    Add the square counting networks of the polygons of a rectilinear conductor to the network of its net,
    as KLayout's RNetExtractor::extract_conductor does for its own square counting

    :param points: the point ports of the layer and the via contacts, with the node of each in the network
                   of the net, which is created on demand
    :param terminals: the polygon ports, with their nodes
    :param dbu: in µm
    :return: the locations, in µm, of the nodes it creates, by object ID, as KLayout's API cannot set them
    """
    locations: Dict[int, kdb.DBox] = {}
    created: Dict[Tuple[int, int], klp.RNode] = {}
    internal_indexes = count(1)  # as KLayout numbers them

    def global_node(local: _LocalNode) -> klp.RNode:
        kind, index = local.port
        if kind == _INTERNAL:
            node = network.create_node(klp.RNodeType.Internal, next(internal_indexes), layer)
            locations[node.object_id()] = local.location.to_dtype(dbu)
            return node
        node = created.get(local.port)
        if node is None:
            node = points[index][1]() if kind == _POINT else terminals[index][1]()
            created[local.port] = node
            # The first polygon of a port gives its location, unless KLayout located it (a via)
            if node.location().empty():
                locations.setdefault(node.object_id(), local.location.to_dtype(dbu))
        return node

    polygons = list(region.each_merged())
    tree = _indexed(polygon.bbox() for polygon in polygons)
    points_of: List[List[Tuple[int, kdb.Point]]] = [[] for _ in polygons]
    terminals_of: List[List[Tuple[int, kdb.Polygon]]] = [[] for _ in polygons]
    for index, (point, _) in enumerate(points):
        for polygon_index in _touching(tree, kdb.Box(point, point)):
            points_of[polygon_index].append((index, point))
    for index, (terminal, _) in enumerate(terminals):
        for polygon_index in _touching(tree, terminal.bbox()):
            terminals_of[polygon_index].append((index, terminal))
    for polygon, local_points, local_terminals in zip(polygons, points_of, terminals_of):
        local, local_nodes = _polygon_network(polygon, local_points, local_terminals)
        mapped = {object_id: global_node(node) for object_id, node in local_nodes.items()}
        for element in local.each_element():
            resistance = element.resistance() * sheet_resistance if sheet_resistance >= 1e-10 else 0.0
            network.create_element(resistance, mapped[element.a().object_id()], mapped[element.b().object_id()])
    return locations
