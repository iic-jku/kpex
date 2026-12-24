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
rectangles across its wires at its reflex vertices instead (see _cuts). Each rectangle then counts
squares as KLayout does for each of its convex pieces: the center of the box of each port,
projected on one axis, is joined to the next one by the squares between them.

Between two joins, the current crosses each cross-section of the polygon that separates them, and it
flows at least as easily as through the strip that directly joins them. In a rectangle without
contacts, the axis keeps the squares between its joins within these bounds, rather than taking the
longer side as KLayout does. Joined on three or four sides, a rectangle often has no such axis, and
takes the one whose largest miss is smaller. A rectangle with contacts takes the other axis only
where the longer side misses these bounds, and the other axis misses fewer squares without shorting
contacts (see _runs_along_y). A rectangle without contacts that joins only one other carries no
current, so its join is left out.

Located at their centers, contacts closer to each other along the axis than across it share a
cross-section, which shorts them, and so can a contact and a join on a side of the rectangle (#922).
Each group of such contacts and joins therefore counts its squares on a finite-volume grid through
their coordinates, between the cross-sections of square counting, and each via contacts the rectangle
across its area, as a plate of a MIM capacitor does, and a given line of contact does along its length
(see _contact_network). The other nodes of the grids are then replaced by equivalent resistances between
the contacts and joins (see _without_grid_nodes), of which the negligible ones are left out (see
_without_negligible_resistors). A rectangle with one join, such as at the end of a wire, counts across it if its
contacts face the join.

A bend of equal widths thus counts half its corner square. In two-dimensional current flow, the
corner square of such a bend counts 1 − (2/π) ln 2 ≈ 0.559 squares (L. N. Trefethen, Analysis and
design of polygonal resistors by conformal mapping, ZAMP 35, 1984, Sec. 2(b)). Like any square
counting, the rectangles also ignore how current spreads at other junctions, for example 0.13
squares at a step from one to two widths, so no correction is applied to bends alone.
"""

import heapq
import math
from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from itertools import chain, count
from typing import (
    Callable, Dict, Final, Iterable, Iterator, List, Mapping, NamedTuple, Optional, Sequence, Set, Tuple
)

import klayout.db as kdb
import klayout.pex as klp

from kpex.common.processes import results_of_processes
from kpex.rcx25.r.resistance_solver import TerminalContact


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


@dataclass(frozen=True)
class _Bands:
    """The pieces of the horizontal decomposition of a polygon, by their bottom and their top"""
    bottoms: Dict[int, List[kdb.Box]]
    tops: Dict[int, List[kdb.Box]]

    @classmethod
    def of(cls, polygon: kdb.Polygon) -> '_Bands':
        bottoms: Dict[int, List[kdb.Box]] = defaultdict(list)
        tops: Dict[int, List[kdb.Box]] = defaultdict(list)
        for piece in polygon.decompose_trapezoids(kdb.Polygon.TD_simple):
            box = piece.bbox()
            bottoms[box.bottom].append(box)
            tops[box.top].append(box)
        return cls(bottoms, tops)


def _horizontal_ends(bands: _Bands, rays: Sequence[Tuple[kdb.Point, int]]) -> List[int]:
    """
    :param rays: by the reflex vertex they start from and their x direction, each into the interior
    :return: the x of the first point of the boundary on each ray
    """
    # Every piece of the horizontal decomposition reaches the boundary on its left and right.
    # A ray along a cut or edge at y ends where the piece below or above it ends first.
    ends = []
    for start, direction in rays:
        x = start.x
        along = bands.tops.get(start.y, []) + bands.bottoms.get(start.y, [])
        if direction > 0:
            candidates = [box.right for box in along if box.left <= x < box.right]
        else:
            candidates = [box.left for box in along if box.left < x <= box.right]
        if not candidates:
            raise RuntimeError(f"No interior along y = {start.y} from {start} in direction {direction}")
        ends.append(min(candidates) if direction > 0 else max(candidates))
    return ends


def _reach(bands: _Bands, doubled_x: int, y: int, direction: int) -> int:
    """
    How far the interior extends along a vertical line from a horizontal line of the decomposition

    :param doubled_x: twice the x of the line, which lies between its pieces
    :param direction: +1 upwards, -1 downwards
    """
    end = y
    while True:
        following = (bands.bottoms if direction > 0 else bands.tops).get(end, ())
        piece = next((box for box in following if 2 * box.left < doubled_x < 2 * box.right), None)
        if piece is None:
            return abs(end - y)
        end = piece.top if direction > 0 else piece.bottom


_Segment = Tuple[Tuple[int, int], Tuple[int, int]]


@dataclass
class _Ray:
    """A cut from a reflex vertex along one of its edges into the interior, up to where it ends"""
    vertex: int  # its index
    vertical: bool
    start: Tuple[int, int]
    end: Tuple[int, int]

    def length(self) -> int:
        return abs(self.end[0] - self.start[0]) + abs(self.end[1] - self.start[1])

    def segment(self) -> _Segment:
        return min(self.start, self.end), max(self.start, self.end)


def _cuts(polygon: kdb.Polygon) -> Set[_Segment]:
    """
    Cuts that make all pieces rectangles, at least one at each reflex vertex, by their end points

    A cut to another reflex vertex caps a branch where the edges of both vertices continue on the same
    side, and the branch reaches at least as far beyond it as the cut is long. It separates the branch
    from the wire it joins. That keeps the junction square in the path along the wire, rather than
    shorting its two sides in the branch. These cuts come first. Where a vertex caps two branches, it
    takes the shorter cut, or the one that is also the shorter one of the other vertex. Of two equal
    ones, at a crossing of wires of equal widths, it caps the wire that reaches less far on both sides
    of the crossing together, such as a stem with a stub opposite, or else on its shorter side. All
    corners of the crossing thus cap the same wire. Only where both wires reach equally far on either
    side, the horizontal cuts remain. A shallower branch, such as the side of a notch or a bump, is no
    branch: it widens the wire it joins.

    At every other vertex, the shorter cut crosses its wire rather than splitting it lengthwise. A cut
    ends at the boundary or at a cut made before it, and shorter cuts come first: e.g. a cut from a notch
    in the side of a bend ends at the cut across the corner, rather than splitting the other arm
    lengthwise, and one from a notch across a wire ends where a branch on its other side is capped.
    A cut across a wire and a shallower branch beyond it ranks by its length up to the branch. Equally
    short cuts come together, and a vertex with two equally short cuts gets both, such as the inner
    corner of a bend of equally wide wires, which cuts off its corner square. Apart from such crossings,
    the cuts thus depend on the shape only, not on its orientation or the order of its vertices.
    """
    vertices = _reflex_vertices(polygon)
    by_point = {(v.point.x, v.point.y): index for index, v in enumerate(vertices)}
    bands = _Bands.of(polygon)
    horizontal_ends = _horizontal_ends(bands, [(v.point, -v.horizontal) for v in vertices])
    # Rotating by 90° turns a vertical ray (x, y, dy) into the horizontal ray (-y, x, -dy)
    rotated = _Bands.of(polygon.transformed(kdb.Trans.R90))
    vertical_ends = [-x for x in _horizontal_ends(rotated, [(kdb.Point(-v.point.y, v.point.x), v.vertical)
                                                            for v in vertices])]
    # Both rays of each vertex, first the horizontal one, up to the boundary
    rays = []
    for index, (vertex, x, y) in enumerate(zip(vertices, horizontal_ends, vertical_ends)):
        start = (vertex.point.x, vertex.point.y)
        rays.append(_Ray(index, False, start, (x, vertex.point.y)))
        rays.append(_Ray(index, True, start, (vertex.point.x, y)))

    def depth(ray: _Ray) -> int:
        """How far the branch beyond a cut between two vertices reaches from its middle"""
        vertex = vertices[ray.vertex]
        if ray.vertical:
            # The branch lies on the side of the horizontal edges: up in the rotated polygon if to the right
            return _reach(rotated, -ray.start[1] - ray.end[1], ray.start[0], vertex.horizontal)
        return _reach(bands, ray.start[0] + ray.end[0], ray.start[1], vertex.vertical)

    capping: Dict[int, List[_Ray]] = defaultdict(list)
    branch: Dict[Tuple[int, bool], int] = {}  # the reach of the branch a ray caps, by its vertex and direction
    shallow: List[Tuple[_Segment, int]] = []
    for ray in rays:
        other = by_point.get(ray.end)
        if other is not None and (vertices[other].horizontal == vertices[ray.vertex].horizontal if ray.vertical
                                  else vertices[other].vertical == vertices[ray.vertex].vertical):
            reach = depth(ray)
            if reach >= ray.length():
                capping[ray.vertex].append(ray)
                branch[ray.vertex, ray.vertical] = reach
            else:
                shallow.append((ray.segment(), reach))
    shortest_cap = {index: min(ray.length() for ray in options) for index, options in capping.items()}
    cuts = set()
    resolved: Set[int] = set()

    def beyond(ray: _Ray, other: _Ray) -> int:
        """How far the shape reaches beyond a junction between two cuts of a vertex, opposite the branch of one"""
        vertex = vertices[ray.vertex]
        if ray.vertical:
            side = vertex.horizontal
            return _reach(rotated, -ray.start[1] - ray.end[1], ray.start[0] - side * other.length(), -side)
        side = vertex.vertical
        return _reach(bands, ray.start[0] + ray.end[0], ray.start[1] - side * other.length(), -side)

    for index, options in capping.items():
        options = [ray for ray in options if ray.length() == shortest_cap[index]]
        options = [ray for ray in options if shortest_cap[by_point[ray.end]] == ray.length()] or options
        if len(options) == 2:
            # A crossing of wires of equal widths: the longer one runs straight through, at each corner
            first, second = options

            def wire(ray: _Ray, other: _Ray) -> Tuple[int, int]:
                """How far the wire a cut caps reaches on both sides of the crossing, and on its shorter side"""
                near, far = branch[ray.vertex, ray.vertical], beyond(ray, other)
                return near + far, min(near, far)

            lengths = (wire(first, second), wire(second, first))
            if lengths[0] != lengths[1]:
                options = [first if lengths[0] < lengths[1] else second]
        ray = min(options, key=lambda option: option.vertical)
        cuts.add(ray.segment())
        resolved.update((index, by_point[ray.end]))

    # The rays of the other vertices, to end them at the cuts made before them. A ray only gets shorter, so
    # the extent it starts with finds those that a cut can meet.
    extents = kdb.Shapes()
    for number, ray in enumerate(rays):
        if ray.vertex not in resolved:
            extents.insert(kdb.Box(kdb.Point(*ray.start), kdb.Point(*ray.end)), number)
    queue: List[Tuple[int, int]] = []

    def meeting(segment: _Segment) -> List[int]:
        """The rays that a segment can meet, by number"""
        return [shape.prop_id for shape in extents.each_touching(kdb.Box(kdb.Point(*segment[0]),
                                                                          kdb.Point(*segment[1])))]

    def across(segment: _Segment) -> Iterator[Tuple[int, Tuple[int, int]]]:
        """The rays that cross the segment beyond their start, and where they cross it"""
        (x1, y1), (x2, y2) = segment
        vertical = x1 == x2
        at = x1 if vertical else y1
        for number in meeting(segment):
            ray = rays[number]
            if ray.vertical != vertical:
                line = ray.start[1] if vertical else ray.start[0]
                start, end = (ray.start[0], ray.end[0]) if vertical else (ray.start[1], ray.end[1])
                if min(start, end) < at < max(start, end):
                    yield number, (at, line) if vertical else (line, at)

    # A cut across a wire and a shallower branch that widens it, up to the branch
    soft: Dict[int, int] = {}
    for segment, reach in shallow:
        for number, point in across(segment):
            ray = rays[number]
            distance = abs(point[0] - ray.start[0]) + abs(point[1] - ray.start[1])
            if ray.length() - distance <= reach:
                soft[number] = min(soft.get(number, distance), distance)

    def length(number: int) -> int:
        return min(rays[number].length(), soft.get(number, rays[number].length()))

    for number, ray in enumerate(rays):
        if ray.vertex not in resolved:
            heapq.heappush(queue, (length(number), number))

    def pending(number: int) -> bool:
        return rays[number].vertex not in resolved

    def end_at(segment: _Segment):
        """End each ray where it first meets the segment of a cut"""
        (x1, y1), (x2, y2) = segment
        vertical = x1 == x2
        at, low, high = (x1, y1, y2) if vertical else (y1, x1, x2)
        for number, point in across(segment):
            if pending(number):
                rays[number].end = point
                heapq.heappush(queue, (length(number), number))
        # Along the cut, up to its nearer end
        for number in meeting(segment):
            ray = rays[number]
            if ray.vertical != vertical or (ray.start[0] if vertical else ray.start[1]) != at:
                continue
            start, end = (ray.start[1], ray.end[1]) if vertical else (ray.start[0], ray.end[0])
            near = low if start < low else high
            if pending(number) and min(start, end) < near < max(start, end):
                ray.end = (at, near) if vertical else (near, at)
                heapq.heappush(queue, (length(number), number))

    for segment in sorted(cuts):
        end_at(segment)
    while queue:
        # All shortest rays at once, as their order depends on the orientation
        shortest = queue[0][0]
        batch = []
        while queue and queue[0][0] == shortest:
            _, number = heapq.heappop(queue)
            if pending(number) and length(number) == shortest:
                batch.append(rays[number])
        segments = [ray.segment() for ray in batch]
        cuts.update(segments)
        # A cut that ends at a reflex vertex runs along one of its edges
        resolved.update(ray.vertex for ray in batch)
        resolved.update(by_point[point] for segment in segments for point in segment if point in by_point)
        for segment in segments:
            end_at(segment)
    return cuts


def _merged(intervals: Iterable[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """The union of closed intervals, as disjoint intervals"""
    merged: List[Tuple[int, int]] = []
    for low, high in sorted(intervals):
        if merged and low <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], high))
        else:
            merged.append((low, high))
    return merged


def rectangles(polygon: kdb.Polygon) -> List[kdb.Box]:
    """
    :param polygon: rectilinear
    :return: the pieces of the polygon between the cuts (see _cuts), in a fixed order
    """
    if polygon.is_box():
        return [polygon.bbox()]
    cuts = _cuts(polygon)
    horizontal: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    vertical: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    for (x1, y1), (x2, y2) in cuts:
        if y1 == y2:
            horizontal[y1].append((x1, x2))
        else:
            vertical[x1].append((y1, y2))
    # Cuts along one line can meet end to end
    horizontal_cuts = {y: _merged(spans) for y, spans in horizontal.items()}
    vertical_cuts = sorted((x, y1, y2) for x, spans in vertical.items() for y1, y2 in _merged(spans))
    vertical_xs = [x for x, _, _ in vertical_cuts]
    # The horizontal decomposition has all horizontal cuts and more. Its pieces span the
    # height of every vertical cut they meet. Split them there, then join the pieces across
    # each of the other lines, which is possible where every reflex vertex has a cut.
    pieces = []
    for piece in polygon.decompose_trapezoids(kdb.Polygon.TD_simple):
        box = piece.bbox()
        within = vertical_cuts[bisect_right(vertical_xs, box.left):bisect_left(vertical_xs, box.right)]
        splits = sorted({x for x, y1, y2 in within if y1 <= box.bottom and box.top <= y2})
        for left, right in zip([box.left] + splits, splits + [box.right]):
            pieces.append(kdb.Box(left, box.bottom, right, box.top))

    parent = list(range(len(pieces)))

    def root(index: int) -> int:
        while parent[index] != index:
            index = parent[index]
        return index

    cut_starts = {y: [x1 for x1, _ in spans] for y, spans in horizontal_cuts.items()}

    def cut(y: int, left: int, right: int) -> bool:
        """Whether a horizontal cut covers the part of a line between two ends"""
        if y not in cut_starts:
            return False
        index = bisect_right(cut_starts[y], left) - 1
        return index >= 0 and horizontal_cuts[y][index][1] >= right

    for i, j, y, left, right in _abutting(pieces, False):
        if not cut(y, left, right):
            if (pieces[i].left, pieces[i].right) != (pieces[j].left, pieces[j].right):
                raise RuntimeError(f"Square counting cuts polygon {polygon} into a non-rectangular piece "
                                   f"at {pieces[i]} and {pieces[j]}")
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
    shared = [(i, j, kdb.Box(x, bottom, x, top)) for i, j, x, bottom, top in _abutting(boxes, True)]
    shared.extend((i, j, kdb.Box(left, y, right, y)) for i, j, y, left, right in _abutting(boxes, False))
    return sorted(shared, key=lambda s: (s[0], s[1]))


def _abutting(boxes: Sequence[kdb.Box], vertical: bool) -> List[Tuple[int, int, int, int, int]]:
    """
    :param boxes: that do not overlap
    :param vertical: for vertical edges instead of horizontal ones
    :return: each pair of boxes, by index, with a common horizontal edge of nonzero length, the lower one first,
             the y of that edge and its ends; with vertical, those with a common vertical edge, the left one first
    """
    def extent(box: kdb.Box) -> Tuple[int, int]:
        return (box.bottom, box.top) if vertical else (box.left, box.right)

    # The boxes that end at a line lie side by side along it
    ending: Dict[int, List[int]] = defaultdict(list)
    for index, box in enumerate(boxes):
        ending[box.right if vertical else box.top].append(index)
    starts: Dict[int, List[int]] = {}
    ends: Dict[int, List[int]] = {}
    for line, indexes in ending.items():
        indexes.sort(key=lambda index: extent(boxes[index]))
        starts[line] = [extent(boxes[index])[0] for index in indexes]
        ends[line] = [extent(boxes[index])[1] for index in indexes]
    pairs = []
    for j, box in enumerate(boxes):
        line = box.left if vertical else box.bottom
        if line not in ending:
            continue
        low, high = extent(box)
        for position in range(bisect_right(ends[line], low), bisect_left(starts[line], high)):
            i = ending[line][position]
            pairs.append((i, j, line, max(starts[line][position], low), min(ends[line][position], high)))
    return pairs


def _indexed(boxes: Iterable[kdb.Box]) -> kdb.Shapes:
    """A box tree of the boxes, by their index"""
    tree = kdb.Shapes()
    for index, box in enumerate(boxes):
        tree.insert(box, index)
    return tree


def _touching(tree: kdb.Shapes, box: kdb.Box) -> List[int]:
    """:return: the indexes of the boxes of the tree that touch or overlap the box, in ascending order"""
    return sorted(shape.prop_id for shape in tree.each_touching(box))


# The keys of the ports of a polygon: joins between rectangles, point ports, polygon ports at their center, other
# polygon ports along a given line of contact along x or y or across their area, vias across their area, and the nodes
# of the grid of a rectangle with contacts that are none of these
_Port = Tuple[int, int]  # (kind, index)
_INTERNAL, _POINT, _POLYGON, _LINE_ALONG_X, _LINE_ALONG_Y, _TERMINAL_AREA, _VIA_AREA, _GRID = 0, 1, 2, 3, 4, 5, 6, 7
_TERMINAL_KINDS = {TerminalContact.LINE_ALONG_X: _LINE_ALONG_X, TerminalContact.LINE_ALONG_Y: _LINE_ALONG_Y,
                   TerminalContact.AREA: _TERMINAL_AREA}
# The kinds of ports located at a point: point ports, and polygon ports at the center of their box, as KLayout
# locates them
_AT_POINT = (_POINT, _POLYGON)
# The kinds of ports that contact a rectangle across the part of them within it: given lines of contact, and the areas
# of polygon ports and vias
_ACROSS_AREA = (_LINE_ALONG_X, _LINE_ALONG_Y, _TERMINAL_AREA, _VIA_AREA)
# A conductance is left out if that raises no resistance by more than this fraction of it, and all of those left out in
# a network by no more than the second (see _without_grid_nodes)
_NEGLIGIBLE_CHANGE = 1e-12
_NEGLIGIBLE_TOTAL_CHANGE = 1e-6
# The resistors left out of the network without grid nodes raise no resistance by more than about this fraction of it
# (see _without_negligible_resistors), far less than square counting itself is off
_NEGLIGIBLE_LOAD = 1e-3


def _gap(first: Tuple[int, int], second: Tuple[int, int]) -> int:
    """The distance between two extents, 0 if they overlap or touch"""
    return max(second[0] - first[1], first[0] - second[1], 0)


def _overlap(first: Tuple[int, int], second: Tuple[int, int]) -> int:
    """The length that two extents share"""
    return max(min(first[1], second[1]) - max(first[0], second[0]), 0)


class _CrossSections:
    """
    The cross-sections of a polygon along x and y, from its outer boundary to its outer boundary

    Each piece of the horizontal decomposition reaches the boundary on its left and right. That of the polygon
    with its holes filled reaches the outer boundary, and the pieces of the polygon within it make up the
    cross-section, without its holes. The vertical cross-sections come from the polygon rotated by 90°. Those
    of each direction are found when a rectangle first needs them.
    """

    def __init__(self, polygon: kdb.Polygon):
        self.polygon = polygon
        # By direction, vertical or not: of the filled polygon and of the polygon
        self.trees: Dict[bool, Tuple[kdb.Shapes, kdb.Shapes]] = {}

    def _trees(self, vertical: bool) -> Tuple[kdb.Shapes, kdb.Shapes]:
        if vertical not in self.trees:
            shape = self.polygon.transformed(kdb.Trans.R90) if vertical else self.polygon
            filled = kdb.Polygon(list(shape.each_point_hull()))
            self.trees[vertical] = tuple(
                _indexed(piece.bbox() for piece in part.decompose_trapezoids(kdb.Polygon.TD_simple))
                for part in (filled, shape))
        return self.trees[vertical]

    def profile(self, box: kdb.Box, vertical: bool) -> '_Profile':
        """
        The squares of the cross-sections through a rectangle, from its side up to each height across them

        :param vertical: whether the cross-sections run along y, at the x of the heights
        """
        # Rotating by 90° turns a vertical line at x, from bottom to top, into a horizontal one at y = x
        filled, tree = self._trees(vertical)
        start, end, low, high = ((-box.top, -box.bottom, box.left, box.right) if vertical
                                 else (box.left, box.right, box.bottom, box.top))
        lengths: List[Tuple[int, int, int]] = []
        for shape in filled.each_overlapping(kdb.Box(start, low, end, high)):
            section = shape.box
            bottom, top = max(section.bottom, low), min(section.top, high)
            pieces = [shape.box for shape in tree.each_overlapping(kdb.Box(section.left, bottom, section.right, top))]
            heights = sorted({bottom, top} | {y for piece in pieces for y in (piece.bottom, piece.top)
                                              if bottom < y < top})
            for lower, upper in zip(heights, heights[1:]):
                length = sum(piece.width() for piece in pieces if piece.bottom <= lower and piece.top >= upper)
                lengths.append((lower, upper, length))
        heights = [low]
        squares = [Fraction(0)]
        for lower, upper, length in sorted(lengths):
            heights.append(upper)
            squares.append(squares[-1] + Fraction(upper - lower, length))
        return _Profile(heights, squares)


@dataclass(frozen=True)
class _Profile:
    """The squares of the cross-sections through a rectangle up to each of a series of heights"""
    heights: List[int]
    squares: List[Fraction]

    def at(self, height: int) -> Fraction:
        """The squares up to a height, which grow at a constant rate between those of the series"""
        index = min(max(bisect_right(self.heights, height) - 1, 0), len(self.heights) - 2)
        lower, upper = self.heights[index], self.heights[index + 1]
        rate = (self.squares[index + 1] - self.squares[index]) / (upper - lower)
        return self.squares[index] + rate * (height - lower)


def _projection_error(along: Sequence[Tuple[int, int]], across: Sequence[Tuple[int, int]], along_size: int,
                      across_size: int, joins: int, separating: Callable[[int, int], Fraction],
                      limit: Optional[Fraction] = None) -> Fraction:
    """
    The most squares by which projecting the ports of a rectangle on one axis misses the bounds between a join
    and another port

    The projection counts the distance of their centers along the axis over the width across it. The current
    between two ports crosses each cross-section of the polygon along the axis between them, from outer
    boundary to outer boundary, which can continue through a join beyond the rectangle. So it counts at least
    the distance between the cross-sections over their length. And it counts at most the length over the width
    of the strip that directly joins the parts of them that face each other.

    :param along: the extents of the ports along the axis, the joins first
    :param across: their extents across it
    :param along_size: the extent of the rectangle along the axis
    :param across_size: the extent of the rectangle across the axis
    :param joins: how many of the ports are joins
    :param separating: the squares of the cross-sections along the axis between two heights across it
    :param limit: once the error exceeds it, the error found so far, which then exceeds it too
    """
    error = Fraction(0)
    for i in range(min(joins, len(along))):
        for j in range(i + 1, len(along)):
            if limit is not None and error > limit:
                return error
            doubled = abs(along[i][0] + along[i][1] - along[j][0] - along[j][1])  # twice the distance of the centers
            low, high = (across[i][1], across[j][0]) if across[i][1] <= across[j][0] else (across[j][1], across[i][0])
            # Within the rectangle, a cross-section is at least as long as the rectangle along the axis. Only
            # where that leaves room for more squares than the projection counts is the bound worth finding.
            if low < high and (high - low) * 2 * across_size > doubled * along_size:
                error = max(error, separating(low, high) - Fraction(doubled, 2 * across_size))
            for gap, overlap in ((_gap(along[i], along[j]), _overlap(across[i], across[j])),
                                 (_gap(across[i], across[j]), _overlap(along[i], along[j]))):
                if overlap and doubled * overlap > 2 * across_size * gap:
                    error = max(error, Fraction(doubled, 2 * across_size) - Fraction(gap, overlap))
    return error


def _separation(extents: Sequence[Tuple[int, int]]) -> int:
    """The largest distance between two of the extents"""
    return max(0, max(low for low, _ in extents) - min(high for _, high in extents))


def _spread(extents: Sequence[Tuple[int, int]]) -> int:
    """The largest distance between the centers of two of the extents, doubled"""
    centers = [low + high for low, high in extents]
    return max(centers) - min(centers)


def _runs_along_y(box: kdb.Box, ports: Sequence[Tuple[_Port, kdb.Box]], sections: _CrossSections) -> bool:
    """
    Whether the current in a rectangle runs along y

    KLayout takes the longer side of a convex piece, or x for a square. That can put joins on one cross-section
    that a strip of the rectangle separates, such as at the ends of a piece of a wire wider than long between
    notches in either side, or of a pad between two wires. A rectangle without contacts instead takes the axis
    that keeps the squares between any two of its joins within their bounds (see _projection_error), or
    misses them by fewer squares. Else, it takes the axis on which a strip separates two joins by more squares,
    then the longer side, and for a square the axis on which the centers of its joins lie farther apart.

    A rectangle with one join, at the end of a wire or a pad, takes the axis across the join if each of its contacts
    faces the join, no farther beyond its ends than from its side. The current then leaves the join across it, where
    the longer side, or x for a square, can put the join on the cross-section of a contact, as at the end of a wire
    beyond a notch or on a square pad at the end of a wire (#922). Else, as at the corner of a bend, the current
    turns from the join along the longer side.

    A rectangle with more joins and a contact keeps the longer side unless that misses the bounds between two of
    its joins, as at a pad that holds a contact beside a narrower wire. It then takes the other axis if that misses
    fewer squares between its joins, and between them and a point port. A polygon port, located at the center of its
    whole box, and a given line of contact have no bounds. Rectangles with a contact across an extent (see
    _ACROSS_AREA), or with contacts that this would short, count otherwise along the axis (see _contact_network).

    :param ports: with their locations
    :param sections: of the polygon
    """
    longer_y = box.width() < box.height()
    joins = [location for port, location in ports if port[0] == _INTERNAL]
    if len(joins) == 1 and len(ports) > 1:
        join, = joins
        join_along_x = join.width() > join.height()

        def turned(extents: _Extents) -> _Extents:
            """Along the join and across it"""
            return extents if join_along_x else extents[::-1]

        side, position = turned(_doubled_sides(join))
        if all(_gap(side, along) <= _gap(position, across)
               for along, across in (turned(_doubled_extents(port, location))
                                     for port, location in ports if port[0] != _INTERNAL)):
            return join_along_x
    if len(joins) < 2:
        return longer_y

    # The cross-sections along each axis, once per rectangle
    profiles: Dict[bool, _Profile] = {}

    def separating(vertical: bool) -> Callable[[int, int], Fraction]:
        def squares(low: int, high: int) -> Fraction:
            if vertical not in profiles:
                profiles[vertical] = sections.profile(box, vertical)
            return profiles[vertical].at(high) - profiles[vertical].at(low)
        return squares

    def error(located: Sequence[kdb.Box], along_y: bool, limit: Optional[Fraction] = None) -> Fraction:
        xs = [(location.left, location.right) for location in located]
        ys = [(location.bottom, location.top) for location in located]
        if along_y:
            return _projection_error(ys, xs, box.height(), box.width(), len(joins), separating(True), limit)
        return _projection_error(xs, ys, box.width(), box.height(), len(joins), separating(False), limit)

    if any(port[0] != _INTERNAL for port, _ in ports):
        located = joins + [location for port, location in ports if port[0] == _POINT]
        if error(joins, longer_y, Fraction(0)):
            turned = error(located, not longer_y)
            if turned < error(located, longer_y, turned):
                return not longer_y
        return longer_y
    error_x = error(joins, False)
    error_y = error(joins, True, error_x)
    if error_x != error_y:
        return error_y < error_x
    xs = [(location.left, location.right) for location in joins]
    ys = [(location.bottom, location.top) for location in joins]
    apart_x = _separation(xs) * box.width()
    apart_y = _separation(ys) * box.height()
    if apart_x != apart_y:
        return apart_y > apart_x
    if box.width() == box.height():
        return _spread(ys) > _spread(xs)
    return longer_y


def _chain(box: kdb.Box, along_y: bool,
           ports: Sequence[Tuple[_Port, kdb.Box]]) -> Iterator[Tuple[_Port, _Port, float]]:
    """
    The squares between the ports of a rectangle, as KLayout counts them for a convex piece
    (``SquareCountingRExtractor::do_extract``)

    Unlike KLayout, it takes the exact center of the box of each port. Rounded to the database unit, the
    center of e.g. a cut one unit wide at the end of a wire moves by half a unit, in a direction that
    depends on the orientation of the polygon.

    The center of a polygon port can lie beyond either end of the rectangle. KLayout counts the squares to
    a port beyond its far end up to that end, but none from a port before its near end, so mirroring the
    polygon changes them (#1044). Here, a port beyond either end joins at that end.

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
        yield a, b, (min(max(cc, low), high) - min(max(c, low), high)) / width


_Extents = Tuple[Tuple[int, int], Tuple[int, int]]  # along x and along y


def _doubled_sides(box: kdb.Box) -> _Extents:
    return (2 * box.left, 2 * box.right), (2 * box.bottom, 2 * box.top)


def _doubled_extents(port: _Port, location: kdb.Box) -> _Extents:
    """
    The doubled extents of a port along x and y: of a given line of contact, the center line of the box of its polygon
    port, which can lie between two database units, and of another port, its whole box
    """
    xs, ys = _doubled_sides(location)
    if port[0] == _LINE_ALONG_X:
        return xs, (location.bottom + location.top,) * 2
    if port[0] == _LINE_ALONG_Y:
        return (location.left + location.right,) * 2, ys
    return xs, ys


def _extents(box: kdb.Box, port: _Port, location: kdb.Box) -> _Extents:
    """
    The doubled extents of a port within a rectangle along x and y: of a contact across an extent (see _ACROSS_AREA),
    the part of it within the rectangle, of a join, its edge, and of another contact, the center of its box, as KLayout
    locates it
    """
    bounds = _doubled_sides(box)
    extents = _doubled_extents(port, location)
    if port[0] == _INTERNAL or port[0] in _ACROSS_AREA:
        return tuple((max(low, side_low), min(high, side_high))
                     for (low, high), (side_low, side_high) in zip(extents, bounds))
    return tuple((center, center) for center in (min(max((low + high) // 2, side_low), side_high)
                                                 for (low, high), (side_low, side_high) in zip(extents, bounds)))


def _contact_groups(ports: Sequence[Tuple[_Port, Tuple[int, int], Tuple[int, int]]],
                    across: int, square: bool) -> List[List[int]]:
    """
    The groups of contacts of a rectangle, and of joins on its sides, that square counting along its axis would
    short

    Square counting takes the current between two contacts, or a contact and a join on a side, which it locates
    at its center, as crossing the cross-sections between them. Closer along the axis than across it, the current
    between them runs mostly across it, down to a short on one cross-section (#922). Such ports belong to one
    group, and so do all contacts of a square, which has no axis of its own. Joins alone form no group.

    :param ports: the contacts and the joins on the sides, with their doubled extents along the axis and across it
    :param across: the doubled width of the rectangle across the axis
    :return: the indexes of the ports of each group of two or more
    """
    parent = list(range(len(ports)))

    def root(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    contacts = [index for index, (port, _, _) in enumerate(ports) if port[0] != _INTERNAL]
    if square:
        for index in contacts:
            parent[index] = contacts[0]
    # Ports farther apart along the axis than the width of the rectangle are never closer than across it
    order = sorted(range(len(ports)), key=lambda index: ports[index][1])
    for position, first in enumerate(order):
        port, along, between = ports[first]
        for second in order[position + 1:]:
            other, other_along, other_between = ports[second]
            if other_along[0] - along[1] > across:
                break
            if port[0] == other[0] == _INTERNAL or (square and port[0] != _INTERNAL and other[0] != _INTERNAL):
                continue
            if _gap(along, other_along) <= _gap(between, other_between):
                parent[root(second)] = root(first)
    groups: Dict[int, List[int]] = defaultdict(list)
    for index in range(len(ports)):
        groups[root(index)].append(index)
    return [members for members in groups.values() if len(members) > 1]


def _in_zone(port: _Port, along: Tuple[int, int], between: Tuple[int, int], zone: Tuple[int, int]) -> bool:
    """
    Whether a port of a rectangle belongs to a zone along its axis, as a contact that reaches it, a join across the
    axis within it, or a join along a side of the rectangle that overlaps it
    """
    low, high = zone
    if port[0] != _INTERNAL or between[0] != between[1]:
        return along[0] <= high and along[1] >= low
    return max(along[0], low) < min(along[1], high) or (along[0] <= low and high <= along[1])


def _lines_of_contact(items: Sequence[Tuple[_Port, Tuple[int, int], Tuple[int, int]]],
                      along_bounds: Tuple[int, int], across_bounds: Tuple[int, int]
                      ) -> Dict[_Port, List[Tuple[int, Tuple[int, int]]]]:
    """
    The lines along which the point and polygon ports of a rectangle contact it within a zone

    Square counting contacts a port along a line across the axis, along which the current leaves it. Such a line brings
    the port closer to the others: toward each one, it keeps the squares beside it and bridges those along it. The
    squares along the axis count over the width of the rectangle and those across it over its length, and between two
    points there are at least as many squares as the larger of the two:
    - A port whose line across the axis keeps at least as many squares toward each other port as it bridges takes that
      line from side to side. Else it takes the line along the axis from end to end if that keeps more than it
      bridges. A square has no axis of its own, so there both lines must keep more, unless all ports are points on one
      diagonal, which count the same squares along both sides
    - Else the current leaves the port both ways, and it takes both lines, each up to where it would bridge more
      squares toward another port, or toward the line of a port with one line, than it keeps
    - Between two ports with both lines, the lines of both would bridge twice as many squares as they keep. Only those
      that keep more than they bridge thus reach toward the other port, or each over half of the squares if both are
      equal
    - Both lines of a point port together would conduct twice as much toward others about as far along the axis as
      across it, such as the vias around a pin in the middle of a pad. Each one thus also ends at half of the larger
      number of squares. The lines of a polygon port do not, as its area reaches closer to the others than its center

    :param items: the ports of the rectangle, with their doubled extents along the axis and across it
    :return: the lines of each port, each with its direction, 0 along the axis or 1 across it, and its doubled extent
    """
    bounds = (along_bounds, across_bounds)
    length, width = sizes = [high - low for low, high in bounds]
    even_holds = length != width or (
        all(port[0] in _AT_POINT for port, _, _ in items) and
        all(_gap(along, other_along) == _gap(between, other_between)
            for _, along, between in items for _, other_along, other_between in items))
    lines: Dict[_Port, List[Tuple[int, Tuple[int, int]]]] = {}
    both: Dict[_Port, Tuple[Tuple[int, int], Tuple[int, int]]] = {}
    for port, along, between in items:
        if port[0] not in _AT_POINT:
            continue
        # The squares it keeps beyond those it bridges, by a line across the axis. A port it touches shares its node,
        # which no line brings closer
        kept = [_gap(along, other_along) * length - _gap(between, other_between) * width
                for other, other_along, other_between in items
                if other != port and (_gap(along, other_along), _gap(between, other_between)) != (0, 0)]
        if all(squares > 0 or (squares == 0 and even_holds) for squares in kept):
            lines[port] = [(1, across_bounds)]
        elif all(squares < 0 for squares in kept):
            lines[port] = [(0, along_bounds)]
        else:
            both[port] = (along, between)

    def line(port: _Port, direction: int) -> Tuple[int, Tuple[int, int]]:
        """One of both lines of a port, given the lines from side to side and from end to end"""
        extents = both[port]
        low, high = bounds[direction]
        for other, along, between in items:
            if other == port:
                continue
            for reached in [(along, between)] + [(extent, between) if other_direction == 0 else (along, extent)
                                                 for other_direction, extent in lines.get(other, [])]:
                squares = [_gap(*pair) * size for *pair, size in zip(extents, reached, sizes)]
                bridged, kept = squares[direction], squares[1 - direction]
                if other in both:
                    most = bridged if bridged < kept else kept // 2 if bridged == kept else 0
                elif port[0] == _POINT:
                    most = min(bridged, kept, max(bridged, kept) // 2)
                else:
                    most = min(bridged, kept)
                if bridged <= most:
                    continue
                reach = most // sizes[direction]
                if reached[direction][0] > extents[direction][1]:
                    high = min(high, extents[direction][1] + reach)
                else:
                    low = max(low, extents[direction][0] - reach)
        return direction, (low, high)

    return {**lines, **{port: [line(port, 0), line(port, 1)] for port in both}}


def _contact_network(box: kdb.Box, ports: Sequence[Tuple[_Port, kdb.Box]], along_y: bool, grid_indexes: Iterator[int]
                     ) -> Optional[Tuple[List[Tuple[_Port, _Port, float]], Dict[_Port, kdb.Box]]]:
    """
    The squares between the ports of a rectangle with contacts across an extent (see _ACROSS_AREA), such as vias, or
    with contacts that square counting would short

    Along the axis, the rectangle consists of cross-sections, as in square counting, and of zones around each group of
    contacts, and joins on the sides of the rectangle, that it would short (see _contact_groups). A cross-section
    through a point or polygon port, as KLayout locates it, through each edge of a via or a given line of contact along
    the axis, or through a join, is a node of its own. A zone is a finite-volume grid through the coordinates of its
    contacts and joins: through each point and polygon port, through the edges of each via and given line of contact
    within the rectangle, along each side that one only touches, and along each side that joins another rectangle. Each
    node stands for the part of the rectangle closer to it than to the neighboring lines, cross-sections and zones, and
    it is joined to its neighbors by the squares between them over the width of that part. A cross-section next to a
    zone thus joins each node of the zone's nearest line.

    Each node within a via or a given line of contact belongs to it, and each node within a join belongs to that join. A
    node where joins meet, such as at the inner corner of a bend, stands for each of them that has other nodes of its
    own: a link from it shares its conductance among them, and a link to a node of one of them joins the others to it. A
    join without a node of its own gets a line through its center, and if that node belongs to a contact too, the join
    joins that contact, e.g. under a via that covers it. A point or polygon port in a zone also takes the nodes of its
    lines of contact that no other port takes, so that it contacts the conductor across the current that leaves it, as
    square counting does, while it stays apart from other contacts (see _lines_of_contact). Distinct contacts thus
    never share a node, unless they touch.

    The area of a polygon port, as of a plate of a MIM capacitor, belongs to it as that of a via does. The vias and
    points on it touch it, so they all are one node.

    :param ports: with their locations, those of joins on the sides of the rectangle
    :param along_y: the axis of the rectangle
    :param grid_indexes: the indexes of the nodes that are none of the ports, unique in the polygon
    :return: the squares between the nodes, and the locations of the nodes that are none of the ports, or None
             without contacts across an extent and groups, where square counting is exact
    """
    along_axis, across_axis = (1, 0) if along_y else (0, 1)
    bounds = ((2 * box.left, 2 * box.right), (2 * box.bottom, 2 * box.top))
    along_bounds, across_bounds = bounds[along_axis], bounds[across_axis]
    width = across_bounds[1] - across_bounds[0]
    items = []
    for port, location in sorted(ports):
        extents = _extents(box, port, location)
        items.append((port, extents[along_axis], extents[across_axis]))
    # The contacts and the joins on the sides of the rectangle
    grouped = [item for item in items if item[0][0] != _INTERNAL or item[2][0] == item[2][1]]
    groups = _contact_groups(grouped, width, box.width() == box.height())
    if not groups and all(port[0] not in _ACROSS_AREA for port, _, _ in items):
        return None

    lines_of_contact = _lines_of_contact(items, along_bounds, across_bounds)

    # The zones along the axis, which take in the ports that reach them
    zones = [(min(grouped[index][1][0] for index in members), max(grouped[index][1][1] for index in members))
             for members in groups]
    changed = True
    while changed:
        changed = False
        zones.sort()
        merged: List[Tuple[int, int]] = []
        for low, high in zones:
            if merged and low <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], high))
            else:
                merged.append((low, high))
        zones = merged
        for port, along, between in items:
            for index, zone in enumerate(zones):
                if _in_zone(port, along, between, zone) and not zone[0] <= along[0] <= along[1] <= zone[1]:
                    zones[index] = (min(zone[0], along[0]), max(zone[1], along[1]))
                    changed = True
    members: List[List[Tuple[_Port, Tuple[int, int], Tuple[int, int]]]] = [[] for _ in zones]
    sections: Dict[float, List[_Port]] = defaultdict(list)
    covering: List[Tuple[_Port, Tuple[int, int]]] = []
    for port, along, between in items:
        zone_index = next((index for index, zone in enumerate(zones) if _in_zone(port, along, between, zone)), None)
        if zone_index is not None:
            members[zone_index].append((port, along, between))
        elif port[0] in _ACROSS_AREA:
            # A via or a given line of contact reaches across its extent along the axis
            sections[along[0]].append(port)
            sections[along[1]].append(port)
            covering.append((port, along))
        else:
            # As square counting locates a join on a side at its center
            sections[(along[0] + along[1]) // 2].append(port)

    # The cross-sections and zones in order along the axis, with a cross-section between two adjacent zones
    stations: List[Tuple[float, Optional[int]]] = [(position, None) for position in sections]
    stations.extend((zone[0], index) for index, zone in enumerate(zones))
    stations.sort(key=lambda station: (station[0], station[1] is not None))
    for (position, zone), (next_position, next_zone) in zip(list(stations), list(stations[1:])):
        if zone is not None and next_zone is not None:
            stations.append(((zones[zone][1] + next_position) / 2, None))
    stations.sort(key=lambda station: (station[0], station[1] is not None))

    links: List[Tuple[_Port, _Port, float]] = []
    locations: Dict[_Port, kdb.Box] = {}

    def located(along: float, across: float) -> kdb.Box:
        doubled = [0, 0]
        doubled[along_axis], doubled[across_axis] = round(along), round(across)
        x, y = doubled
        return kdb.Box(x // 2, y // 2, (x + 1) // 2, (y + 1) // 2)

    def grid_port(along: float, across: float) -> _Port:
        port = (_GRID, next(grid_indexes))
        locations[port] = located(along, across)
        return port

    def section_port(position: float) -> _Port:
        """The node of a cross-section, which belongs to a contact on it, or else to a join"""
        on = sections.get(position, [])
        on = sorted(set(on + [port for port, (low, high) in covering if low <= position <= high]))
        if not on:
            return grid_port(position, sum(across_bounds) / 2)
        owner = min(on, key=lambda port: (port[0] == _INTERNAL, port))
        links.extend((owner, port, 0.0) for port in on if port != owner)
        return owner

    # Each station as the nodes facing the previous and the next one, with the width each node stands for
    faces: List[Tuple[float, float, List[Tuple[_Port, float]], List[Tuple[_Port, float]]]] = []
    for position_index, (position, zone_index) in enumerate(stations):
        if zone_index is None:
            port = section_port(position)
            faces.append((position, position, [(port, width)], [(port, width)]))
            continue
        before = stations[position_index - 1][0] if position_index > 0 else None
        after = stations[position_index + 1][0] if position_index + 1 < len(stations) else None
        first, last, entry, exit_ = _zone_grid(members[zone_index], lines_of_contact, along_bounds, across_bounds,
                                               before, after, links, grid_port)
        faces.append((first, last, entry, exit_))
    for (_, last, _, exit_), (first, _, entry, _) in zip(faces, faces[1:]):
        length = first - last
        if len(exit_) == 1:
            port, _ = exit_[0]
            links.extend((port, other, length / band) for other, band in entry if other != port)
        else:
            (port, _), = entry
            links.extend((other, port, length / band) for other, band in exit_ if other != port)
    return links, locations


def _zone_grid(items: Sequence[Tuple[_Port, Tuple[int, int], Tuple[int, int]]],
               lines_of_contact: Dict[_Port, List[Tuple[int, Tuple[int, int]]]],
               along_bounds: Tuple[int, int], across_bounds: Tuple[int, int],
               before: Optional[float], after: Optional[float],
               links: List[Tuple[_Port, _Port, float]], grid_port: Callable[[float, float], _Port]
               ) -> Tuple[float, float, List[Tuple[_Port, float]], List[Tuple[_Port, float]]]:
    """
    The finite-volume grid of a zone of a rectangle (see _contact_network)

    :param items: the ports of the zone, with their doubled extents along the axis and across it
    :param lines_of_contact: of the point and polygon ports (see _lines_of_contact)
    :param before: the position of the cross-section before the zone, if any
    :param after: the position of the cross-section after the zone, if any
    :param links: to which the squares between the nodes of the zone are added
    :param grid_port: creates a node that is none of the ports, at doubled coordinates along and across the axis
    :return: the positions of the first and the last line across the axis, and their nodes with the widths
             they stand for
    """
    lines: Tuple[Set[int], Set[int]] = (set(), set())  # along the axis and across it
    joins = []
    contacts = []
    for port, along, between in items:
        extents = (along, between)
        if port[0] == _INTERNAL:
            # On a side, across the axis or along it
            side = 0 if along[0] == along[1] else 1
            lines[side].add(extents[side][0])
            joins.append((port, extents))
            continue
        for axis, bounds in ((0, along_bounds), (1, across_bounds)):
            # An edge of a via on a side adds no line, as the parts of the nodes next to the side reach it, unless the
            # via only touches the side from outside
            low, high = extents[axis]
            lines[axis].update(edge for edge in (low, high)
                               if port[0] not in _ACROSS_AREA or low == high or bounds[0] < edge < bounds[1])
        contacts.append((port, extents))
    # A line of contact that ends within the zone ends at a line of the grid
    spans = ((min(lines[0], default=0), max(lines[0], default=0)), across_bounds)
    for port, _ in contacts:
        for direction, extent in lines_of_contact.get(port, []):
            low, high = spans[direction]
            lines[direction].update(end for end in extent if low < end < high)
    for axis, bounds in ((0, along_bounds), (1, across_bounds)):
        if not lines[axis]:
            lines[axis].add(sum(bounds) // 2)

    def assign(positions: List[List[int]]) -> Tuple[Dict[Tuple[int, int], Optional[_Port]],
                                                     Dict[Tuple[int, int], List[_Port]], Set[Tuple[_Port, _Port]]]:
        """The port of each node, None where joins meet, the joins that meet there, and the contacts that share
        nodes"""
        owner: Dict[Tuple[int, int], Optional[_Port]] = {}
        meeting: Dict[Tuple[int, int], List[_Port]] = defaultdict(list)
        touching = set()
        for port, extents in joins + contacts:
            ranges = [range(bisect_left(values, low), bisect_right(values, high))
                      for values, (low, high) in zip(positions, extents)]
            for i in ranges[0]:
                for j in ranges[1]:
                    other = owner.get((i, j), port)
                    if port[0] == _INTERNAL:
                        if (i, j) in owner:
                            meeting[i, j].extend([other] if other is not None else [])
                            meeting[i, j].append(port)
                        owner[i, j] = None if (i, j) in owner else port
                    elif other is not None and other[0] != _INTERNAL and other != port:
                        touching.add((other, port))  # e.g. the abutting cuts of one via
                    else:
                        owner[i, j] = port
                        meeting.pop((i, j), None)
        return owner, meeting, touching

    centered: Set[_Port] = set()
    while True:
        positions = [sorted(lines[0]), sorted(lines[1])]
        owner, meeting, touching = assign(positions)
        own = set(owner.values())
        missing = [(join, extents) for join, extents in joins if join not in own and join not in centered]
        if not missing:
            break
        for join, extents in missing:
            centered.add(join)
            for axis in (0, 1):
                if extents[axis][0] < extents[axis][1]:
                    lines[axis].add(sum(extents[axis]) // 2)
    columns, rows = positions
    # A join whose nodes all belong to contacts lies where square counting locates it, not where joins meet
    for node, meeting_joins in list(meeting.items()):
        kept = sorted({join for join in meeting_joins if join in own})
        if len(kept) > 1:
            meeting[node] = kept
        else:
            del meeting[node]
            owner[node] = kept[0] if kept else None

    # A point or polygon port takes the nodes of its lines of contact up to the nearest other port, unless another one
    # takes them too
    claims: Dict[Tuple[int, int], Set[_Port]] = defaultdict(set)
    for port, ((along, _), (across, _)) in contacts:
        i, j = bisect_left(columns, along), bisect_left(rows, across)
        if owner.get((i, j)) != port:
            continue
        for direction, (low, high) in lines_of_contact.get(port, []):
            for step in (-1, 1):
                node = (i, j)
                while True:
                    node = (node[0] + step, node[1]) if direction == 0 else (node[0], node[1] + step)
                    if node in owner or not (0 <= node[0] < len(columns) and 0 <= node[1] < len(rows)) or \
                            not low <= positions[direction][node[direction]] <= high:
                        break
                    claims[node].add(port)
    for node, claimants in claims.items():
        if len(claimants) == 1:
            owner[node] = next(iter(claimants))

    grid: Dict[Tuple[int, int], _Port] = {}

    def node_port(i: int, j: int) -> _Port:
        port = owner.get((i, j))
        if port is None:
            port = grid.get((i, j))
            if port is None:
                port = grid[i, j] = grid_port(columns[i], rows[j])
        return port

    def node_ports(i: int, j: int) -> List[_Port]:
        """The ports a node stands for: each join that meets there, or its own port"""
        return sorted(set(meeting[i, j])) if (i, j) in meeting else [node_port(i, j)]

    def link(first: Tuple[int, int], second: Tuple[int, int], squares: float):
        """Between two nodes, the squares between each distinct pair of their ports, which share the conductance"""
        pairs = [(a, b) for a in node_ports(*first) for b in node_ports(*second) if a != b]
        links.extend((a, b, squares * len(pairs)) for a, b in pairs)

    def face(i: int) -> List[Tuple[_Port, float]]:
        """The ports of the nodes of a line across the axis, with the widths they stand for"""
        return [(port, width / len(ports)) for j, width in enumerate(row_widths)
                for ports in [node_ports(i, j)] for port in ports]

    def widths(values: List[int], low: float, high: float) -> List[float]:
        """The width of the part of the rectangle that each line stands for"""
        edges = [low] + [(a + b) / 2 for a, b in zip(values, values[1:])] + [high]
        return [upper - lower for lower, upper in zip(edges, edges[1:])]

    low = along_bounds[0] if before is None else (before + columns[0]) / 2
    high = along_bounds[1] if after is None else (columns[-1] + after) / 2
    column_widths = widths(columns, low, high)
    row_widths = widths(rows, *across_bounds)
    links.extend((a, b, 0.0) for a, b in sorted(touching))
    for join, (along, across) in joins:
        if join not in own:
            links.append((join, node_port(bisect_left(columns, sum(along) // 2), bisect_left(rows, sum(across) // 2)),
                          0.0))
    for j, width in enumerate(row_widths):
        for i in range(len(columns) - 1):
            link((i, j), (i + 1, j), (columns[i + 1] - columns[i]) / width)
    for i, width in enumerate(column_widths):
        for j in range(len(rows) - 1):
            link((i, j), (i, j + 1), (rows[j + 1] - rows[j]) / width)
    return columns[0], columns[-1], face(0), face(len(columns) - 1)


def _without_grid_nodes(elements: Sequence[Tuple[_Port, _Port, float]]) -> List[Tuple[_Port, _Port, float]]:
    """
    An equivalent network without the inner nodes of the grids

    The star-mesh transformation replaces a node by an element between each two of its neighbors, which leaves the
    resistances between all other nodes as they are. The node with the fewest neighbors goes first, as in the minimum
    degree ordering of sparse elimination, to keep the number of elements low.

    The contacts between two others screen them from each other, so that the conductance between the two falls off
    exponentially with their distance, and most become negligible. Without a conductance g between two nodes that have
    the resistance R between them, the network dissipates at least 1 − g·R of its power at any voltages, so no
    resistance rises by more than about g·R of it. R is at most the resistance along any path between the two. The only
    connection between two parts has g·R = 1, so it always stays. Without several conductances, no resistance rises by
    more than about the sum of their g·R. Once that reaches its limit, all further ones stay.

    :param elements: in squares, with more than zero squares at each grid node
    """
    result = [element for element in elements if element[0][0] != _GRID and element[1][0] != _GRID]
    if len(result) == len(elements):
        return result

    # As numbers, which are faster to look up. Those of the grid nodes are the last ones
    ports = sorted({port for a, b, _ in elements if a[0] == _GRID or b[0] == _GRID for port in (a, b)})
    numbers = {port: number for number, port in enumerate(ports)}
    first_grid_node = bisect_left(ports, (_GRID,))
    conductances: List[Dict[int, float]] = [{} for _ in ports]
    for a, b, squares in elements:
        if a[0] == _GRID or b[0] == _GRID:
            for port, other in ((numbers[a], numbers[b]), (numbers[b], numbers[a])):
                conductances[port][other] = conductances[port].get(other, 0.0) + 1.0 / squares

    # From one node of each connected part to all others, along the path with the lowest resistance. Two nodes have at
    # most the sum of theirs between them, which replacing nodes does not change
    distances = [math.inf] * len(ports)
    for start in range(len(ports)):
        paths = [(0.0, start)] if distances[start] == math.inf else []
        while paths:
            distance, node = heapq.heappop(paths)
            if distance < distances[node]:
                distances[node] = distance
                for other, conductance in conductances[node].items():
                    if distance + 1.0 / conductance < distances[other]:
                        heapq.heappush(paths, (distance + 1.0 / conductance, other))

    # NOTE: an entry whose number of neighbors has changed since is outdated, and a newer one follows it
    queue = [(len(conductances[node]), node) for node in range(first_grid_node, len(ports))]
    heapq.heapify(queue)
    eliminated = [False] * len(ports)
    total_change = 0.0
    while queue:
        degree, node = heapq.heappop(queue)
        if eliminated[node] or degree != len(conductances[node]):
            continue
        eliminated[node] = True
        total = sum(conductances[node].values())
        neighbors = []
        for port, conductance in conductances[node].items():
            del conductances[port][node]
            neighbors.append((port, conductance, conductances[port], distances[port]))
        conductances[node] = {}
        while neighbors:
            a, conductance_a, others_a, distance_a = neighbors.pop()
            share = conductance_a / total
            for b, conductance_b, others_b, distance_b in neighbors:
                conductance = share * conductance_b
                if b in others_a:
                    conductance += others_a[b]
                else:
                    change = conductance * (distance_a + distance_b)
                    if change < _NEGLIGIBLE_CHANGE and total_change + change <= _NEGLIGIBLE_TOTAL_CHANGE:
                        total_change += change
                        continue
                others_a[b] = others_b[a] = conductance
            if a >= first_grid_node:
                heapq.heappush(queue, (len(others_a), a))
    result.extend((ports[a], ports[b], 1.0 / conductance) for a, others in enumerate(conductances)
                  for b, conductance in others.items() if a < b)
    return result


def _without_negligible_resistors(elements: Sequence[Tuple[_Port, _Port, float]]) -> List[Tuple[_Port, _Port, float]]:
    """
    The network without the resistors that carry practically no current, as a path of others joins their nodes

    On wide metal, replacing the nodes of a grid also leaves resistors between contacts far apart, of up to 10¹⁴
    squares and more (#1170). _without_grid_nodes can't leave them out, as it only knows a part of each conductance
    until the last node is gone.

    At any voltages, a resistor with the conductance g takes at most g·R of the power that a path with the resistance R
    between its nodes takes (Cauchy-Schwarz inequality). So each resistor of the path is charged with this g·R. If
    none is charged with more than the load L in total, all resistors left out take at most L of the power of the
    network, and no resistance rises by more than L / (1 − L) of it.

    The paths follow a tree of the paths with the lowest resistance from one node of each connected part. A resistor
    of the tree is its own path, with g·R = 1, so the tree always stays, and with it each connection. As each resistor
    has a load of its own, what is left out along a rail doesn't depend on the length of the rail, unlike with one limit
    for the whole network.

    :param elements: in squares, zero between contacts that touch
    :return: those that stay, unchanged and in their order
    """
    conductances: Dict[Tuple[_Port, _Port], float] = defaultdict(float)
    for a, b, squares in elements:
        conductances[min(a, b), max(a, b)] += 1.0 / squares if squares else math.inf
    neighbors: Dict[_Port, List[Tuple[_Port, float]]] = defaultdict(list)
    for (a, b), conductance in conductances.items():
        neighbors[a].append((b, 1.0 / conductance))
        neighbors[b].append((a, 1.0 / conductance))

    # The tree, with its nodes numbered as it reaches them, so each one after its parent
    numbers: Dict[_Port, int] = {}
    parents: List[int] = []
    squares_to_parents: List[float] = []
    for start in sorted(neighbors):
        paths = [(0.0, start, -1, 0.0)]
        while paths:
            distance, port, parent, squares = heapq.heappop(paths)
            if port not in numbers:
                number = numbers[port] = len(numbers)
                parents.append(parent)
                squares_to_parents.append(squares)
                for other, squares in neighbors[port]:
                    if other not in numbers:
                        heapq.heappush(paths, (distance + squares, other, number, squares))

    candidates: List[Tuple[float, List[int], Tuple[_Port, _Port]]] = []
    for (a, b), conductance in conductances.items():
        node, other = numbers[a], numbers[b]
        load, path = 0.0, []  # NOTE: a path has the nodes whose resistor to their parent is on it
        while node != other and load <= _NEGLIGIBLE_LOAD:
            node, other = max(node, other), min(node, other)
            load += conductance * squares_to_parents[node]  # NOTE: not a number without squares, which ends the path
            path.append(node)
            node = parents[node]
        if load <= _NEGLIGIBLE_LOAD:
            candidates.append((load, path, (a, b)))

    # The least important ones first
    loads = [0.0] * len(numbers)
    left_out: Set[Tuple[_Port, _Port]] = set()
    for load, path, ports in sorted(candidates):
        if all(loads[node] + load <= _NEGLIGIBLE_LOAD for node in path):
            left_out.add(ports)
            for node in path:
                loads[node] += load
    return [element for element in elements if (min(element[:2]), max(element[:2])) not in left_out]


@dataclass(frozen=True)
class _LocalNode:
    port: _Port
    location: kdb.Box  # in database units


class _PolygonPorts(NamedTuple):
    """
    A polygon of a conductor, with the ports in its bounding box, which need not contact it
    """
    polygon: kdb.Polygon
    points: List[Tuple[int, kdb.Point]]  # point ports, by index
    terminals: List[Tuple[int, kdb.Polygon]]  # polygon ports at their center, by index
    # The other polygon ports, with their boxes, which contact the polygon where the center line of the box or its area
    # touches it
    contacts: List[Tuple[_Port, kdb.Box]]
    areas: List[Tuple[int, kdb.Box]]  # vias, by index, which contact the polygon where their boxes touch it

    def size(self) -> int:
        """
        :return: what the time for the network of the polygon grows with
        """
        return (self.polygon.num_points() + len(self.points) + len(self.terminals) + len(self.contacts)
                + len(self.areas))


class _PolygonNetwork(NamedTuple):
    """
    The simplified network of a polygon, in plain types, which another process can send
    """
    nodes: List[_LocalNode]
    elements: List[Tuple[int, int, float]]  # between the nodes, by their indexes, in squares


def _polygon_network(ports_of_polygon: _PolygonPorts) -> _PolygonNetwork:
    """
    :return: as KLayout's SquareCountingRExtractor::extract, with its nodes and elements in the order of KLayout's
             simplified network
    """
    polygon, points, terminals, contacts, areas = ports_of_polygon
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
    for port, location in contacts:
        extents = _doubled_extents(port, location)
        for box_index in _touching(pieces, location):
            if all(_gap(extent, side) == 0 for extent, side in zip(extents, _doubled_sides(boxes[box_index]))):
                locations[port] = location
                ports_of_box[box_index].append(port)
    for index, area in areas:
        for box_index in _touching(pieces, area):
            port = (_VIA_AREA, index)
            locations[port] = area
            ports_of_box[box_index].append(port)

    # A rectangle without contacts that joins only one other carries no current. Its join would only
    # turn the rectangle it joins, so it is left out, and so on along a branch without contacts.
    def dead_end(index: int) -> bool:
        return len(ports_of_box[index]) == 1 and ports_of_box[index][0][0] == _INTERNAL

    ends = [index for index in range(len(boxes)) if dead_end(index)]
    while ends:
        index = ends.pop()
        if dead_end(index):
            port = ports_of_box[index].pop()
            i, j, _ = edges[port[1]]
            other = j if i == index else i
            ports_of_box[other].remove(port)
            del locations[port]
            ends.append(other)

    sections = _CrossSections(polygon)
    links = []
    links_of_grids = []
    grid_indexes = count()
    for box, ports in zip(boxes, ports_of_box):
        located = [(port, locations[port]) for port in ports]
        along_y = _runs_along_y(box, located, sections)
        counted = _contact_network(box, located, along_y, grid_indexes)
        if counted is None:
            links.extend(_chain(box, along_y, located))
        else:
            links_of_grids.extend(counted[0])
            locations.update(counted[1])

    # Join each internal node to the ports it shorts, like RNetwork::simplify, but keeping the locations
    parent: Dict[_Port, _Port] = {}

    def root(port: _Port) -> _Port:
        while parent.get(port, port) != port:
            port = parent[port]
        return port

    for a, b, squares in chain(links, links_of_grids):
        if squares == 0 and (a[0] in (_INTERNAL, _GRID) or b[0] in (_INTERNAL, _GRID)):
            ra, rb = root(a), root(b)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
    clusters: Dict[_Port, List[_Port]] = defaultdict(list)
    for port in locations:
        clusters[root(port)].append(port)
    alias: Dict[_Port, _Port] = {}
    for members in clusters.values():
        # A short cluster keeps one terminal port, or one internal node, and all other terminal ports
        survivor = min((p for p in members if p[0] not in (_INTERNAL, _GRID)), default=min(members))
        for port in members:
            internal = port[0] in (_INTERNAL, _GRID)
            alias[port] = survivor if internal else port
            if internal and port != survivor:
                locations[survivor] = locations[survivor] + locations[port]

    elements, elements_of_grids = ([(alias[a], alias[b], squares) for a, b, squares in linked if alias[a] != alias[b]]
                                   for linked in (links, links_of_grids))
    elements.extend(_without_negligible_resistors(_without_grid_nodes(elements_of_grids)))
    # A contact has a node once it touches the polygon. A join whose nodes on a grid all belong to contacts has
    # none of its own.
    used = {port for port in alias.values() if port[0] not in (_INTERNAL, _GRID)}
    used.update(port for a, b, _ in elements for port in (a, b))
    network = klp.RNetwork()
    nodes: Dict[_Port, klp.RNode] = {}
    port_indexes = count()  # within the polygon, as kinds share the node types
    for port in sorted(used):
        if port[0] in (_INTERNAL, _GRID):
            nodes[port] = network.create_node(klp.RNodeType.Internal, port[1])
        else:
            port_type = (klp.RNodeType.PolygonPort if port[0] == _POLYGON or port[0] in _TERMINAL_KINDS.values()
                         else klp.RNodeType.VertexPort)
            nodes[port] = network.create_node(port_type, next(port_indexes))
    for a, b, squares in elements:
        network.create_element(squares, nodes[a], nodes[b])
    network.simplify()
    by_id = {node.object_id(): port for port, node in nodes.items()}
    kept = [node.object_id() for node in network.each_node()]
    index_by_id = {object_id: index for index, object_id in enumerate(kept)}
    return _PolygonNetwork([_LocalNode(by_id[object_id], locations[by_id[object_id]]) for object_id in kept],
                           [(index_by_id[element.a().object_id()], index_by_id[element.b().object_id()],
                             element.resistance()) for element in network.each_element()])


# NOTE: a point or port takes 44 µs on average for gcd of sky130A, so a full part 0.1 s, and a new process some 300 ms
#       to start
MAX_SIZE_OF_PART: Final[int] = 2048
MIN_SIZE_PER_PROCESS: Final[int] = 8192


def _parts(polygons: Iterable[_PolygonPorts]) -> Iterator[List[_PolygonPorts]]:
    """
    :return: the polygons in their order, each part with as many as it takes to have MAX_SIZE_OF_PART
    """
    part: List[_PolygonPorts] = []
    size = 0
    for polygon in polygons:
        part.append(polygon)
        size += polygon.size()
        if size >= MAX_SIZE_OF_PART:
            yield part
            part, size = [], 0
    if part:
        yield part


def _networks_of_parts() -> Callable[[List[_PolygonPorts]], List[_PolygonNetwork]]:
    """
    What each process calls (see results_of_processes)
    """
    return lambda part: list(map(_polygon_network, part))


def _polygon_networks(polygons: Sequence[_PolygonPorts], process_count: int) -> Iterator[_PolygonNetwork]:
    """
    :param process_count: at most, as few polygons take less time than to start a process
    :return: the networks in the order of the polygons, the same for any number of processes
    """
    process_count = min(process_count, sum(polygon.size() for polygon in polygons) // MIN_SIZE_PER_PROCESS)
    if process_count < 2:
        yield from map(_polygon_network, polygons)
        return
    for networks in results_of_processes(_networks_of_parts, (), _parts(polygons), process_count):
        yield from networks


def extract_rectilinear_conductor(network: klp.RNetwork,
                                  layer: int,
                                  sheet_resistance: float,
                                  region: kdb.Region,
                                  points: Sequence[Tuple[kdb.Point, Callable[[], klp.RNode]]],
                                  terminals: Sequence[Tuple[kdb.Polygon, Callable[[], klp.RNode]]],
                                  areas: Sequence[Tuple[kdb.Box, Callable[[], klp.RNode]]],
                                  dbu: float,
                                  contacts: Mapping[int, TerminalContact],
                                  process_count: int = 1) -> Dict[int, kdb.DBox]:
    """
    Add the square counting networks of the polygons of a rectilinear conductor to the network of its net,
    as KLayout's RNetExtractor::extract_conductor does for its own square counting

    :param points: the point ports of the layer and the via contacts at a point, with the node of each in the
                   network of the net, which is created on demand
    :param terminals: the polygon ports, with their nodes
    :param areas: the via contacts across their boxes, with their nodes
    :param dbu: in µm
    :param contacts: of polygon ports, by index: where each contacts the conductor instead of at the center of its box
                     (see ResistanceProblem.terminal_contacts)
    :param process_count: that can count the squares of its polygons at the same time, at most. The network is the same
                          for any number, down to the last bit
    :return: the locations, in µm, of the nodes it creates, by object ID, as KLayout's API cannot set them
    """
    locations: Dict[int, kdb.DBox] = {}
    created: Dict[Tuple[int, int], klp.RNode] = {}
    internal_indexes = count(1)  # as KLayout numbers them

    def global_node(local: _LocalNode) -> klp.RNode:
        kind, index = local.port
        if kind in (_INTERNAL, _GRID):
            node = network.create_node(klp.RNodeType.Internal, next(internal_indexes), layer)
            locations[node.object_id()] = local.location.to_dtype(dbu)
            return node
        node = created.get(local.port)
        if node is None:
            node = {_POINT: points, _POLYGON: terminals, _VIA_AREA: areas,
                    **dict.fromkeys(_TERMINAL_KINDS.values(), terminals)}[kind][index][1]()
            created[local.port] = node
            # The first polygon of a port gives its location, unless KLayout located it (a via)
            if node.location().empty():
                locations.setdefault(node.object_id(), local.location.to_dtype(dbu))
        return node

    polygons = [_PolygonPorts(polygon, [], [], [], []) for polygon in region.each_merged()]
    tree = _indexed(ports_of_polygon.polygon.bbox() for ports_of_polygon in polygons)
    for index, (point, _) in enumerate(points):
        for polygon_index in _touching(tree, kdb.Box(point, point)):
            polygons[polygon_index].points.append((index, point))
    for index, (terminal, _) in enumerate(terminals):
        contact = contacts.get(index)
        for polygon_index in _touching(tree, terminal.bbox()):
            if contact is None:
                polygons[polygon_index].terminals.append((index, terminal))
            else:
                polygons[polygon_index].contacts.append(((_TERMINAL_KINDS[contact], index), terminal.bbox()))
    for index, (area, _) in enumerate(areas):
        for polygon_index in _touching(tree, area):
            polygons[polygon_index].areas.append((index, area))
    for local_nodes, elements in _polygon_networks(polygons, process_count):
        nodes = [global_node(node) for node in local_nodes]
        for a, b, squares in elements:
            resistance = squares * sheet_resistance if sheet_resistance >= 1e-10 else 0.0
            network.create_element(resistance, nodes[a], nodes[b])
    return locations
