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
Planar geometry in integer grid units, as values in memory, without KLayout

Its polygons are those of protos/kpex/geometry/planar_shapes.proto, without the cost of messages, e.g. for what
geometry operations hand to the models that use their results. What contains them declares the grid (e.g. the
database unit of an extraction) and the coordinate system.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property
from itertools import chain, groupby
from typing import Any, Iterable, Iterator, List, NamedTuple, Optional, Sequence, Set, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    from kpex_protobuf.kpex.geometry.planar_shapes_pb2 import Polygon2D, Ring as RingMessage

GridPoint = Tuple[int, int]
Ring = Tuple[GridPoint, ...]  # closed implicitly: the first point is not repeated at the end


def grid_ring(message: RingMessage) -> Ring:
    return tuple((point.x, point.y) for point in message.points)


# -----------------------------------------------------------------------------
# Integer geometry
#
# All of it is exact: coordinates are grid units, every predicate below is a
# comparison of integer cross and dot products, and the one place a midpoint is
# needed works in doubled coordinates rather than in floats. A conformance
# validator that answered "these two conductors overlap" from rounded
# arithmetic would be worse than none.
# -----------------------------------------------------------------------------

def cross3(o: Tuple[int, int], a: Tuple[int, int], b: Tuple[int, int]) -> int:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def dot3(o: Tuple[int, int], a: Tuple[int, int], b: Tuple[int, int]) -> int:
    return (a[0] - o[0]) * (b[0] - o[0]) + (a[1] - o[1]) * (b[1] - o[1])


def edges(ring: Ring) -> Iterator[Tuple[Tuple[int, int], Tuple[int, int]]]:
    for i in range(len(ring)):
        yield ring[i], ring[(i + 1) % len(ring)]


def on_segment(a1: Tuple[int, int], a2: Tuple[int, int],
               p: Tuple[int, int]) -> bool:
    """Whether ``p``, already known to be collinear with a1-a2, is on it."""
    return min(a1[0], a2[0]) <= p[0] <= max(a1[0], a2[0]) and \
        min(a1[1], a2[1]) <= p[1] <= max(a1[1], a2[1])


def segments_meet(a1: Tuple[int, int], a2: Tuple[int, int],
                  b1: Tuple[int, int], b2: Tuple[int, int]) -> bool:
    """Any common point at all, touching and collinear overlap included."""
    d1 = cross3(a1, a2, b1)
    d2 = cross3(a1, a2, b2)
    d3 = cross3(b1, b2, a1)
    d4 = cross3(b1, b2, a2)
    if d1 != 0 and d2 != 0 and d3 != 0 and d4 != 0:
        return (d1 > 0) != (d2 > 0) and (d3 > 0) != (d4 > 0)
    return (d1 == 0 and on_segment(a1, a2, b1)) or \
        (d2 == 0 and on_segment(a1, a2, b2)) or \
        (d3 == 0 and on_segment(b1, b2, a1)) or \
        (d4 == 0 and on_segment(b1, b2, a2))


@dataclass(frozen=True, slots=True)
class _Edge:
    left: Tuple[int, int]
    right: Tuple[int, int]
    ymin: int
    ymax: int
    ring: int
    index: int


def _ring_edges(ring: Ring, ring_index: int = 0) -> Iterator[_Edge]:
    for index, (p, q) in enumerate(edges(ring)):
        left, right = (p, q) if p[0] <= q[0] else (q, p)
        yield _Edge(left, right, min(p[1], q[1]), max(p[1], q[1]), ring_index, index)


def _candidate_edge_pairs(first: Iterable[_Edge], second: Optional[Iterable[_Edge]] = None
                          ) -> Iterator[Tuple[_Edge, _Edge]]:
    """Pairs with touching/overlapping closed XY bounds, within one set or across two."""
    groups = (first,) if second is None else (first, second)
    events = sorted(((edge.left[0], side, edge) for side, group in enumerate(groups) for edge in group),
                    key=lambda event: event[0])
    active: List[List[_Edge]] = [[], []]
    for start, side, edge in events:
        other = side if second is None else 1 - side
        active[other] = [e for e in active[other] if e.right[0] >= start]
        for neighbour in active[other]:
            if edge.ymin <= neighbour.ymax and neighbour.ymin <= edge.ymax:
                yield edge, neighbour
        active[side].append(edge)


def ring_is_simple(ring: Ring) -> bool:
    n = len(ring)
    for i, shared in enumerate(ring):
        # Consecutive edges may share their endpoint but may not fold back.
        before, after = ring[i - 1], ring[(i + 1) % n]
        if cross3(shared, before, after) == 0 and dot3(shared, before, after) > 0:
            return False
    for a, b in _candidate_edge_pairs(_ring_edges(ring)):
        if abs(a.index - b.index) not in (1, n - 1) and segments_meet(a.left, a.right, b.left, b.right):
            return False
    return True


def ring_is_collinear(ring: Ring) -> bool:
    origin = ring[0]
    direction = next((p for p in ring[1:] if p != origin), None)
    if direction is None:
        return True
    return all(cross3(origin, direction, p) == 0 for p in ring)


def point_in_ring(x: Any, y: Any, ring: Ring) -> int:
    """
    Where a point lies relative to a ring: 1 inside, 0 on it, -1 outside.

    The ring is integer; the point may be a Fraction, and every comparison
    below stays exact either way.
    """
    inside = False
    for (x1, y1), (x2, y2) in edges(ring):
        if (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1) == 0 and \
                min(x1, x2) <= x <= max(x1, x2) and \
                min(y1, y2) <= y <= max(y1, y2):
            return 0
        if (y1 > y) != (y2 > y):
            # Sign of (crossing_x - x), scaled by (y2 - y1).
            side = (x1 - x) * (y2 - y1) + (y - y1) * (x2 - x1)
            if (side > 0) == (y2 > y1):
                inside = not inside
    return 1 if inside else -1


@dataclass(frozen=True)
class GridPolygon:
    """
    One outer ring and its holes, like Polygon2D (see planar_shapes.proto). Nothing checks its rings on construction:
    the predicates below can, e.g. for what Polygon2D requires of them
    """

    outer: Ring
    holes: Tuple[Ring, ...] = ()

    @classmethod
    def of_message(cls, message: Polygon2D) -> GridPolygon:
        return cls(grid_ring(message.outer), tuple(grid_ring(hole) for hole in message.holes))

    def rings(self) -> Iterator[Ring]:
        yield self.outer
        yield from self.holes

    @cached_property
    def _sweep_edges(self) -> List[_Edge]:
        return sorted((edge for i, ring in enumerate(self.rings()) for edge in _ring_edges(ring, i)),
                      key=lambda e: e.left[0])


# NOTE: polygons that may touch but don't overlap, e.g. the parts of an overlap of two plates
GridArea = Tuple[GridPolygon, ...]

# NOTE: a part of a segment, by the parameter t ∈ [0, 1] of its points start + t·(end - start)
Interval = Tuple[float, float]


class GridSegment(NamedTuple):
    """
    A directed segment from (x1, y1) to (x2, y2), e.g. an edge of a polygon
    """
    x1: int
    y1: int
    x2: int
    y2: int

    def part(self, interval: Interval) -> GridSegment:
        """
        :return: the part of the segment, its end points rounded to the grid
        """
        dx, dy = self.x2 - self.x1, self.y2 - self.y1
        return GridSegment(round(self.x1 + interval[0] * dx), round(self.y1 + interval[0] * dy),
                           round(self.x1 + interval[1] * dx), round(self.y1 + interval[1] * dy))


class GridRectangle(NamedTuple):
    """
    An axis-parallel rectangle with an area, e.g. a part of a rectilinear polygon
    """
    left: int
    bottom: int
    right: int
    top: int

    def polygon(self) -> GridPolygon:
        left, bottom, right, top = self
        return GridPolygon(((left, bottom), (left, top), (right, top), (right, bottom)))


class GridBox(NamedTuple):
    """
    An axis-parallel box, its edges included: a point where both corners are the same
    """
    lower_left: GridPoint
    upper_right: GridPoint


def point_in_polygon(x: Any, y: Any, polygon: GridPolygon) -> int:
    where = point_in_ring(x, y, polygon.outer)
    if where <= 0:
        return where
    for hole in polygon.holes:
        in_hole = point_in_ring(x, y, hole)
        if in_hole == 0:
            return 0
        if in_hole > 0:
            return -1
    return 1


def _ring_boundaries_meet(first: Ring, second: Ring) -> bool:
    return any(segments_meet(a.left, a.right, b.left, b.right)
               for a, b in _candidate_edge_pairs(_ring_edges(first), _ring_edges(second)))


def ring_strictly_inside(inner: Ring, outer: Ring) -> bool:
    # Starting inside and never meeting the boundary puts the whole continuous
    # ring strictly inside. Testing vertices alone misses exits from concave hulls.
    return not inner or (point_in_ring(*inner[0], outer) == 1 and not _ring_boundaries_meet(inner, outer))


def rings_meet(first: Ring, second: Ring) -> bool:
    """Whether two rings touch, cross, or one contains the other."""
    if _ring_boundaries_meet(first, second):
        return True
    return point_in_ring(first[0][0], first[0][1], second) == 1 or \
        point_in_ring(second[0][0], second[0][1], first) == 1


def crossing_x(a1: Tuple[int, int], a2: Tuple[int, int],
               b1: Tuple[int, int], b2: Tuple[int, int]) -> Optional[Fraction]:
    """Where two segments meet in a single point, or ``None``."""
    denominator = (a2[0] - a1[0]) * (b2[1] - b1[1]) - \
                  (a2[1] - a1[1]) * (b2[0] - b1[0])
    if denominator == 0:
        return None  # parallel: collinear overlap ends at a vertex anyway
    t = Fraction((b1[0] - a1[0]) * (b2[1] - b1[1]) -
                 (b1[1] - a1[1]) * (b2[0] - b1[0]), denominator)
    u = Fraction((b1[0] - a1[0]) * (a2[1] - a1[1]) -
                 (b1[1] - a1[1]) * (a2[0] - a1[0]), denominator)
    if not (0 <= t <= 1 and 0 <= u <= 1):
        return None
    return a1[0] + t * (a2[0] - a1[0])


def _height(edge: _Edge, x: Fraction) -> Fraction:
    """Where an edge that is not vertical passes a column."""
    (x1, y1), (x2, y2) = edge.left, edge.right
    return y1 + (x - x1) * (y2 - y1) / (x2 - x1)


class _Span(NamedTuple):
    """
    Material of an open column between two edges, which bound it over the whole width of the column.
    """
    low: _Edge
    high: _Edge


def _interior_spans(active: List[_Edge], x: Fraction) -> Iterator[Tuple[Fraction, Fraction, _Span]]:
    """Material along a column that passes through no vertex: both ends at x, and the edges there."""
    inside: Set[int] = set()
    previous = None
    crossings = sorted(((_height(edge, x), edge) for edge in active), key=lambda hit: hit[0])
    for height, coincident in groupby(crossings, key=lambda hit: hit[0]):
        coinciding = [edge for _, edge in coincident]
        if inside == {0}:
            yield previous[0], height, _Span(previous[1], coinciding[0])
        # Ring zero is the hull. A hole subtracts material independently of
        # its winding; a tangency toggles the same ring twice.
        for edge in coinciding:
            if edge.ring in inside:
                inside.remove(edge.ring)
            else:
                inside.add(edge.ring)
        previous = height, coinciding[0]


def _interior_intervals(active: List[_Edge], x: Fraction) -> Iterator[Tuple[Fraction, Fraction]]:
    """Open material intervals along a column that passes through no vertex."""
    return ((low, high) for low, high, _ in _interior_spans(active, x))


def _intervals_overlap(first: Iterator[Tuple[Fraction, Fraction]],
                       second: Iterator[Tuple[Fraction, Fraction]]) -> bool:
    a, b = next(first, None), next(second, None)
    while a is not None and b is not None:
        if a[1] <= b[0]:
            a = next(first, None)
        elif b[1] <= a[0]:
            b = next(second, None)
        else:
            return True
    return False


def polygons_overlap(first: GridPolygon, second: GridPolygon) -> bool:
    """Whether two filled polygons share positive area, with exact grid arithmetic.

    Edge order stays fixed between successive vertex and crossing x coordinates.
    In each such open column the two polygons share area exactly when their open
    material intervals overlap. A shared edge or point alone has no area.
    """
    lo = max(min(x for x, _ in first.outer), min(x for x, _ in second.outer))
    hi = min(max(x for x, _ in first.outer), max(x for x, _ in second.outer))
    if lo >= hi:
        return False

    candidates = [[e for e in polygon._sweep_edges if e.left[0] <= hi and e.right[0] >= lo]
                  for polygon in (first, second)]
    cuts = {lo, hi}
    for side_edges in candidates:
        for edge in side_edges:
            cuts.update(x for x in (edge.left[0], edge.right[0]) if lo < x < hi)
    boundaries_meet = False
    for edge, neighbour in _candidate_edge_pairs(*candidates):
        if segments_meet(edge.left, edge.right, neighbour.left, neighbour.right):
            boundaries_meet = True
            cross = crossing_x(edge.left, edge.right, neighbour.left, neighbour.right)
            if cross is not None and lo < cross < hi:
                cuts.add(cross)
    if not boundaries_meet:
        # Simple polygons with disjoint boundaries can share area only by
        # containment. Check the hull against the other polygon's material,
        # including its holes (a common case for copper in a plane antipad).
        return (point_in_polygon(*first.outer[0], second) == 1
                or point_in_polygon(*second.outer[0], first) == 1)

    return any(_intervals_overlap(iter(a), iter(b)) for a, b in _column_intervals(candidates, cuts))


def polygons_meet(first: GridPolygon, second: GridPolygon) -> bool:
    """Whether two filled polygons share a point, touching included, with exact grid arithmetic."""
    if any(segments_meet(a.left, a.right, b.left, b.right)
           for a, b in _candidate_edge_pairs(first._sweep_edges, second._sweep_edges)):
        return True
    # With disjoint boundaries, each outer ring lies wholly inside, in a hole of, or outside the other
    return point_in_polygon(*first.outer[0], second) == 1 or point_in_polygon(*second.outer[0], first) == 1


def polygon_covered(polygon: GridPolygon, covers: Sequence[GridPolygon]) -> bool:
    """Whether the covers leave no positive area of the filled polygon, with exact grid arithmetic.

    The covers may overlap one another. Columns end at every vertex and at every
    crossing of two edges, covers' edges among themselves included, so that in each
    column a gap among the covers is open over its whole width or nowhere.
    """
    candidates, cuts = _sweep((polygon, *covers), *_x_range(polygon))
    for material, *covered in _column_intervals(candidates, cuts):
        if material and _intervals_uncovered(material, sorted(chain.from_iterable(covered))):
            return False
    return True


def polygon_enclosed(polygon: GridPolygon, covers: Sequence[GridPolygon]) -> bool:
    """
    Whether the filled polygon, its boundary included, lies in the interior of the covers' union, with exact grid
    arithmetic: it then shares no point with what the covers leave free

    The covers may overlap or abut one another: the interior of their union includes the edge between two of them, but
    not a point where only their corners meet
    """
    # NOTE: a point is in the interior if the covers fill the columns on both sides around it. This also holds at the
    #       ends of the polygon, so the columns start and end beyond them
    lo, hi = _x_range(polygon)
    candidates, cuts = _sweep((polygon, *covers), lo - 1, hi + 1)
    material_before: List[_Span] = []
    union_before: List[_Span] = []
    for left, right, (edges, *cover_edges) in _columns(candidates, cuts):
        middle = Fraction(left + right, 2)
        material = [span for *_, span in _interior_spans(edges, middle)]
        union = _merged_spans(sorted(chain.from_iterable(_interior_spans(e, middle) for e in cover_edges),
                                     key=lambda span: span[:2]))
        if not _spans_enclosed(material, union, middle):
            return False
        boundary = Fraction(left)
        if not all(_spans_enclosed(spans, enclosing, boundary)
                   for spans in (material_before, material) for enclosing in (union_before, union)):
            return False
        material_before, union_before = material, union
    return True


def _merged_spans(spans: Iterable[Tuple[Fraction, Fraction, _Span]]) -> List[_Span]:
    """The union of the spans of a column, sorted by lower end, where those that abut join."""
    merged: List[_Span] = []
    reach = None
    for low, high, span in spans:
        if reach is None or low > reach:
            merged.append(span)
            reach = high
        elif high > reach:
            merged[-1] = _Span(merged[-1].low, span.high)
            reach = high
    return merged


def _spans_enclosed(spans: List[_Span], enclosing: List[_Span], x: Fraction) -> bool:
    """Whether each span, its ends included, lies strictly inside of one of the enclosing ones at x."""
    outer = [(_height(span.low, x), _height(span.high, x)) for span in enclosing]
    return all(any(low < _height(span.low, x) and _height(span.high, x) < high for low, high in outer)
               for span in spans)


def difference_area(first: Sequence[GridPolygon], second: Sequence[GridPolygon], window: GridPolygon) -> Fraction:
    """
    :return: the area of the window that the union of only one of both groups covers, in grid units², with exact
             arithmetic. The polygons of a group may overlap one another
    """
    candidates, cuts = _sweep((window, *first, *second), *_x_range(window))
    area = Fraction(0)
    columns = sorted(cuts)
    for left, right, (inside, *covered) in zip(columns, columns[1:], _column_intervals(candidates, cuts)):
        a, b = (list(chain.from_iterable(group)) for group in (covered[:len(first)], covered[len(first):]))
        if a or b:
            # The boundaries are straight over the column, so its area is its width times its length at the middle
            area += (right - left) * (2 * _shared_length(a + b, inside)
                                      - _shared_length(a, inside) - _shared_length(b, inside))
    return area


def _shared_length(first: List[Tuple[Fraction, Fraction]], second: List[Tuple[Fraction, Fraction]]) -> Fraction:
    return _union_length(first) + _union_length(second) - _union_length(first + second)


def _union_length(intervals: List[Tuple[Fraction, Fraction]]) -> Fraction:
    length = Fraction(0)
    reach = None
    for low, high in sorted(intervals):
        if reach is None or low > reach:
            length += high - low
            reach = high
        elif high > reach:
            length += high - reach
            reach = high
    return length


def _x_range(polygon: GridPolygon) -> Tuple[int, int]:
    return min(x for x, _ in polygon.outer), max(x for x, _ in polygon.outer)


def _sweep(polygons: Sequence[GridPolygon], lo: int, hi: int) -> Tuple[List[List[_Edge]], Set[Any]]:
    """
    :return: the edges of each polygon that reach the range, and the x of the ends and crossings of all of them in it,
             between which the order of the edges doesn't change
    """
    candidates = [[e for e in p._sweep_edges if e.left[0] <= hi and e.right[0] >= lo] for p in polygons]
    cuts = {lo, hi}
    for side_edges in candidates:
        cuts.update(x for edge in side_edges for x in (edge.left[0], edge.right[0]) if lo < x < hi)
    for edge, neighbour in _candidate_edge_pairs(list(chain.from_iterable(candidates))):
        cross = crossing_x(edge.left, edge.right, neighbour.left, neighbour.right)
        if cross is not None and lo < cross < hi:
            cuts.add(cross)
    return candidates, cuts


def _columns(candidates: Sequence[List[_Edge]], cuts: Set[Any]) -> Iterator[Tuple[Any, Any, List[List[_Edge]]]]:
    """
    Per open column between consecutive cuts, both of them, and the edges of each
    polygon that pass it, the polygons given by their edges sorted by left end.
    """
    active: List[List[_Edge]] = [[] for _ in candidates]
    positions = [0] * len(candidates)
    columns = sorted(cuts)
    for left, right in zip(columns, columns[1:]):
        for side, side_edges in enumerate(candidates):
            while positions[side] < len(side_edges) and side_edges[positions[side]].left[0] <= left:
                active[side].append(side_edges[positions[side]])
                positions[side] += 1
            active[side] = [edge for edge in active[side] if edge.right[0] > left]
        yield left, right, active


def _column_intervals(candidates: Sequence[List[_Edge]], cuts: Set[Any]
                      ) -> Iterator[List[List[Tuple[Fraction, Fraction]]]]:
    """
    Per open column between consecutive cuts (see _columns), the open material
    intervals of each polygon along its middle.

    No edge may end or cross another inside a column: their order is then the same
    over its width, and an area that the polygons' boolean leaves there has a positive
    height at the middle.
    """
    for left, right, active in _columns(candidates, cuts):
        x = Fraction(left + right, 2)
        yield [list(_interior_intervals(side_edges, x)) for side_edges in active]


def _intervals_uncovered(material: List[Tuple[Fraction, Fraction]],
                         covers: List[Tuple[Fraction, Fraction]]) -> bool:
    """Whether the union of open covers, sorted by lower end, leaves a gap of positive length in the material."""
    for low, high in material:
        reach = low
        for cover_low, cover_high in covers:
            if reach >= high:
                break
            if cover_low > reach:
                return True
            reach = max(reach, cover_high)
        if reach < high:
            return True
    return False
