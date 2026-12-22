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
takes the one whose largest miss is smaller. Between a contact (a pin, via or polygon port) and a
join or another contact, only the cross-sections bound the squares, from the edges of the cut of a via
or of the box of a polygon port within the rectangle. A rectangle with contacts takes the other axis
only where the longer side misses the bounds between its joins and contacts, and the other axis misses
fewer squares without shorting contacts (see _runs_along_y). A rectangle without contacts that joins
only one other carries no current, so its join is left out.

A bend of equal widths thus counts half its corner square. In two-dimensional current flow, the
corner square of such a bend counts 1 − (2/π) ln 2 ≈ 0.559 squares (L. N. Trefethen, Analysis and
design of polygonal resistors by conformal mapping, ZAMP 35, 1984, Sec. 2(b)). Like any square
counting, the rectangles also ignore how current spreads at other junctions, for example 0.13
squares at a step from one to two widths, so no correction is applied to bends alone.
"""

import heapq
from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from itertools import count
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple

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


# The keys of the ports of a polygon
_Port = Tuple[int, int]  # (kind, index)
_INTERNAL, _POINT, _POLYGON = 0, 1, 2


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
    of the strip that directly joins the parts of them that face each other. That holds between joins only:
    from the center of a via, the projection counts half its cut more than such a strip, a pin has no
    extent, and a polygon port counts from the center of its whole box. So only the cross-sections bound
    the squares between a contact (a pin, via or polygon port) and a join or another contact, from the edges
    of the cut of a via or of the box of a polygon port within the rectangle.

    :param along: the extents of the ports along the axis, the joins first, then the centers of the contacts
    :param across: their extents across it, of the contact of a pin or via, or the box of a polygon port within
                   the rectangle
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
            if j >= joins:
                continue
            for gap, overlap in ((_gap(along[i], along[j]), _overlap(across[i], across[j])),
                                 (_gap(across[i], across[j]), _overlap(along[i], along[j]))):
                if overlap and doubled * overlap > 2 * across_size * gap:
                    error = max(error, Fraction(doubled, 2 * across_size) - Fraction(gap, overlap))
    return error


def _contact_projection_error(along: Sequence[Tuple[int, int]], across: Sequence[Tuple[int, int]], across_size: int,
                              separating: Callable[[int, int], Fraction]) -> Fraction:
    """
    The most squares by which projecting the contacts of a rectangle on one axis misses the bounds between two
    of them, those of the cross-sections between their contacts (see _projection_error)

    :param along: the extents of their centers along the axis
    :param across: the extents of their contacts across it
    :param across_size: the extent of the rectangle across the axis
    :param separating: the squares of the cross-sections along the axis between two heights across it
    """
    # In their order along the axis, two contacts j after i miss the larger of L(j) − H(i) − (P(j) − P(i)) and
    # L(i) − H(j) − (P(j) − P(i)), with L and H the squares of the cross-sections up to the low and the high
    # end of a contact, and P its projection. Only for contacts apart across the axis is either positive. So
    # one pass finds the largest miss, without pairing every contact of e.g. a rail with every other.
    error = Fraction(0)
    contacts = sorted((low + high, extent) for (low, high), extent in zip(along, across))
    if len(contacts) < 2:
        return error
    base = min(low for _, (low, _) in contacts)
    rising: Optional[Fraction] = None  # the largest P(i) − H(i) so far
    falling: Optional[Fraction] = None  # the largest P(i) + L(i) so far
    for doubled, (low, high) in contacts:
        projected = Fraction(doubled, 2 * across_size)
        lower, upper = separating(base, low), separating(base, high)
        if rising is not None and falling is not None:
            error = max(error, lower - projected + rising, falling - projected - upper)
            rising, falling = max(rising, projected - upper), max(falling, projected + lower)
        else:
            rising, falling = projected - upper, projected + lower
    return error


def _separation(extents: Sequence[Tuple[int, int]]) -> int:
    """The largest distance between two of the extents"""
    return max(0, max(low for low, _ in extents) - min(high for _, high in extents))


def _spread(extents: Sequence[Tuple[int, int]]) -> int:
    """The largest distance between the centers of two of the extents, doubled"""
    centers = [low + high for low, high in extents]
    return max(centers) - min(centers)


def _center(box: kdb.Box, location: kdb.Box, on_y: bool) -> int:
    """The doubled coordinate of the center of a location on an axis, within a rectangle"""
    low, high = (box.bottom, box.top) if on_y else (box.left, box.right)
    center = location.bottom + location.top if on_y else location.left + location.right
    return min(max(center, 2 * low), 2 * high)


def _center_box(box: kdb.Box, location: kdb.Box) -> kdb.Box:
    """A box at most one unit wide with the center of a location within a rectangle (see _center)"""
    x, y = _center(box, location, False), _center(box, location, True)
    return kdb.Box(x // 2, y // 2, x - x // 2, y - y // 2)


def _shorts(box: kdb.Box, contacts: Sequence[kdb.Box], along_y: bool) -> bool:
    """Whether running along an axis of a rectangle puts two contacts on one cross-section that the other keeps apart"""
    positions: Dict[int, Set[int]] = defaultdict(set)
    for location in contacts:
        positions[_center(box, location, along_y)].add(_center(box, location, not along_y))
    return any(len(across) > 1 for across in positions.values())


def _runs_along_y(box: kdb.Box, ports: Sequence[Tuple[_Port, kdb.Box]], sections: _CrossSections,
                  contacts: Dict[_Port, kdb.Box]) -> bool:
    """
    Whether the current in a rectangle runs along y

    KLayout takes the longer side of a convex piece, or x for a square. That can put joins on one cross-section
    that a strip of the rectangle separates, such as at the ends of a piece of a wire wider than long between
    notches in either side, or of a pad between two wires. A rectangle without contacts instead takes the axis
    that keeps the squares between any two of its joins within their bounds (see _projection_error), or
    misses them by fewer squares. Else, it takes the axis on which a strip separates two joins by more squares,
    then the longer side, and for a square the axis on which the centers of its joins lie farther apart.

    A rectangle with contacts keeps the longer side unless that misses the bounds between two of its joins
    and contacts, as at a pad that holds a contact beside a narrower wire, or at two contacts across the
    corner square of a bend whose arms carry no current. It then takes the other axis if that misses fewer
    squares between a join and another port, or as many there and fewer between two contacts, without
    putting two contacts on one cross-section. The current between a contact and every port beyond the
    rectangle crosses the squares to a join, but only that between two contacts the squares between them. So a
    pad keeps the squares between a contact and a narrower wire beside it, even with another contact above the
    first. Where the other axis misses more, contacts can stay on one cross-section, such as two contacts across
    a wire between two joins (#922). The contacts are pins, vias and polygon ports, such as device terminals.
    A gate terminal below two contacts beside one another thus keeps its squares to them along the gate poly.

    :param ports: with their locations
    :param sections: of the polygon
    :param contacts: of the point ports, which bound their squares: a pin's point, or the cut of a via
    """
    longer_y = box.width() < box.height()
    joins = [location for port, location in ports if port[0] == _INTERNAL]
    centers = [location for port, location in ports if port[0] != _INTERNAL]
    # The centers that the squares count from (see _chain), with the contacts that bound them
    centered = [(location, contacts[port] & box) for port, location in ports if port[0] == _POINT]
    centered.extend((_center_box(box, location), location & box) for port, location in ports if port[0] == _POLYGON)
    if len(joins) + len(centered) < 2:
        return longer_y

    # The cross-sections along each axis, once per rectangle
    profiles: Dict[bool, _Profile] = {}

    def separating(vertical: bool) -> Callable[[int, int], Fraction]:
        def squares(low: int, high: int) -> Fraction:
            if vertical not in profiles:
                profiles[vertical] = sections.profile(box, vertical)
            return profiles[vertical].at(high) - profiles[vertical].at(low)
        return squares

    def errors(along_y: bool, limit: Optional[Fraction] = None) -> Tuple[Fraction, Fraction]:
        # Between a join and another port, and between two contacts. The squares are counted from the center
        # of a contact, and its contact bounds them across the axis.
        centers_and_joins = joins + [center for center, _ in centered]
        contacts_and_joins = joins + [contact for _, contact in centered]
        if along_y:
            along = [(location.bottom, location.top) for location in centers_and_joins]
            across = [(location.left, location.right) for location in contacts_and_joins]
            along_size, across_size = box.height(), box.width()
        else:
            along = [(location.left, location.right) for location in centers_and_joins]
            across = [(location.bottom, location.top) for location in contacts_and_joins]
            along_size, across_size = box.width(), box.height()
        squares = separating(along_y)
        at_joins = _projection_error(along, across, along_size, across_size, len(joins), squares, limit)
        return at_joins, _contact_projection_error(along[len(joins):], across[len(joins):], across_size, squares)

    if centers:
        if _shorts(box, centers, not longer_y):
            return longer_y
        longer = errors(longer_y)
        return not longer_y if any(longer) and errors(not longer_y) < longer else longer_y
    error_x, _ = errors(False)
    error_y, _ = errors(True, error_x)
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


@dataclass(frozen=True)
class _LocalNode:
    port: _Port
    location: kdb.Box  # in database units


def _polygon_network(polygon: kdb.Polygon,
                     points: Sequence[Tuple[int, kdb.Box]],
                     terminals: Sequence[Tuple[int, kdb.Polygon]]) -> Tuple[klp.RNetwork, Dict[int, _LocalNode]]:
    """
    :param points: point ports, by index, which can lie outside the polygon, connected at the center of their
                   contact: a box without extent for a pin, the box of its cut for a via
    :param terminals: polygon ports, by index, which can lie outside the polygon
    :return: the simplified network of the polygon, in squares, with the ports and locations of its nodes
             by object ID (as KLayout's SquareCountingRExtractor::extract)
    """
    boxes = rectangles(polygon)
    edges = shared_edges(boxes)
    locations: Dict[_Port, kdb.Box] = {}
    contacts: Dict[_Port, kdb.Box] = {}
    ports_of_box: List[List[_Port]] = [[] for _ in boxes]
    for index, (i, j, edge) in enumerate(edges):
        port = (_INTERNAL, index)
        locations[port] = edge
        ports_of_box[i].append(port)
        ports_of_box[j].append(port)
    pieces = _indexed(boxes)
    for index, contact in points:
        # KLayout connects a via at the center of the box of its cut, rounded to the database unit
        location = kdb.Box(contact.center(), contact.center())
        # A port on the edge of two rectangles is a port of both
        for box_index in _touching(pieces, location):
            port = (_POINT, index)
            locations[port] = location
            contacts[port] = contact
            ports_of_box[box_index].append(port)
    for index, terminal in terminals:
        for box_index in _touching(pieces, terminal.bbox()):
            if terminal.touches(boxes[box_index]):
                port = (_POLYGON, index)
                # KLayout locates a polygon port at the center of its whole box
                locations[port] = terminal.bbox()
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
    for box, ports in zip(boxes, ports_of_box):
        located = [(port, locations[port]) for port in ports]
        links.extend(_chain(box, _runs_along_y(box, located, sections, contacts), located))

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
                                  points: Sequence[Tuple[kdb.Box, Callable[[], klp.RNode]]],
                                  terminals: Sequence[Tuple[kdb.Polygon, Callable[[], klp.RNode]]],
                                  dbu: float) -> Dict[int, kdb.DBox]:
    """
    Add the square counting networks of the polygons of a rectilinear conductor to the network of its net,
    as KLayout's RNetExtractor::extract_conductor does for its own square counting

    :param points: the point ports of the layer, as boxes without extent, and the via contacts, as the boxes
                   of their cuts, with the node of each in the network of the net, which is created on demand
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
    points_of: List[List[Tuple[int, kdb.Box]]] = [[] for _ in polygons]
    terminals_of: List[List[Tuple[int, kdb.Polygon]]] = [[] for _ in polygons]
    for index, (contact, _) in enumerate(points):
        for polygon_index in _touching(tree, kdb.Box(contact.center(), contact.center())):
            points_of[polygon_index].append((index, contact))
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
