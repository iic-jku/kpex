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
What lies beside each edge of rectilinear shapes on a layer stack, in integer grid units, without KLayout

In the frame of an edge, it runs along positive X from 0 to its length, with its shape below and the distance from it
along Y. The neighborhood reaches as far as the edge is long, and up to a limit in Y. One sweep along the edge over
the rectangles near it, which a grid of cells finds, divides it into intervals with the same strips beside them.
"""

from __future__ import annotations

from bisect import insort
from collections import defaultdict
import math
from typing import Dict, Iterable, Iterator, List, NamedTuple, Sequence, Set, Tuple

from ...common.planar_geometry import GridPolygon, GridRectangle, GridSegment


class SweptShape(NamedTuple):
    layer_index: int  # from the bottom of the stack
    kind: int  # NOTE: strips of the same kind (e.g. on the same net) that touch are one
    edges: Sequence[GridSegment]  # to sweep along, with the shape on their right (see edges_of_polygon), maybe not all
    rectangles: Sequence[GridRectangle]  # that make up the shape, without overlapping: all near the edges to sweep


class Strip(NamedTuple):
    """
    A part of the neighborhood beside a whole interval of an edge
    """
    kind: int  # of its shape
    near: int
    far: int


class EdgeInterval(NamedTuple):
    start: int
    stop: int
    # by their layer, but the number of layers for the parts of the shape that the edge belongs to.
    # Each list is sorted, without two of a kind that touch, and not empty
    strips_by_child: Dict[int, List[Strip]]


class EdgeFrame:
    """
    The frame of an edge parallel to an axis, see above
    """
    __slots__ = ('x', 'y', 'length', 'along_x', 'along_y')

    def __init__(self, edge: GridSegment):
        dx, dy = edge.x2 - edge.x1, edge.y2 - edge.y1
        if (dx == 0) == (dy == 0):
            raise ValueError(f"The edge must be parallel to an axis: {edge}")
        self.x, self.y = edge.x1, edge.y1
        self.length = abs(dx + dy)
        self.along_x, self.along_y = (dx > 0) - (dx < 0), (dy > 0) - (dy < 0)

    def point(self, along: int, distance: int) -> Tuple[int, int]:
        """
        :return: the point of the layout
        """
        return self.x + along * self.along_x - distance * self.along_y, \
            self.y + along * self.along_y + distance * self.along_x

    def segment(self, start: int, stop: int, distance: int) -> GridSegment:
        """
        :return: the segment of the layout parallel to the edge
        """
        return GridSegment(*self.point(start, distance), *self.point(stop, distance))

    def rectangle(self, start: int, stop: int, near: int, far: int) -> GridRectangle:
        """
        :return: the rectangle of the layout
        """
        (x1, y1), (x2, y2) = self.point(start, near), self.point(stop, far)
        return GridRectangle(min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))


def edge_middle(edge: GridSegment) -> Tuple[int, int]:
    """
    :return: the middle of an edge parallel to an axis, or the grid point before it, to the left or below
    """
    return (edge.x1 + edge.x2) // 2, (edge.y1 + edge.y2) // 2


class RectangleIndex:
    """
    Finds rectangles by their place, on a grid of cells with about one rectangle each
    """

    def __init__(self, rectangles: Sequence[GridRectangle], smallest_cell: int = 1):
        self.rectangles = rectangles
        self.cell = max(1, smallest_cell)
        self._indexes_by_cell: Dict[Tuple[int, int], List[int]] = defaultdict(list)
        if not rectangles:
            return
        width = max(r.right for r in rectangles) - min(r.left for r in rectangles)
        height = max(r.top for r in rectangles) - min(r.bottom for r in rectangles)
        # NOTE: so that a rectangle across the whole layout covers no more cells than there are rectangles
        self.cell = max(self.cell, math.isqrt(width * height // len(rectangles)),
                        max(width, height) // len(rectangles))
        for index, rectangle in enumerate(rectangles):
            columns, rows = self._cell_ranges(*rectangle)
            for column in columns:
                for row in rows:
                    self._indexes_by_cell[column, row].append(index)

    def _cell_ranges(self, left: int, bottom: int, right: int, top: int) -> Tuple[range, range]:
        size = self.cell
        return range(left // size, right // size + 1), range(bottom // size, top // size + 1)

    def near(self, left: int, bottom: int, right: int, top: int) -> Set[int]:
        """
        :return: the indexes of all rectangles that meet the box, and of some others
        """
        indexes = self._indexes_by_cell
        columns, rows = self._cell_ranges(left, bottom, right, top)
        # NOTE: a box can have millions of cells, e.g. of a layout with few channels, and none of them occupied
        if len(columns) * len(rows) > len(indexes):
            return set().union(*[indexes[cell] for cell in indexes if cell[0] in columns and cell[1] in rows])
        return set().union(*[indexes[column, row] for column in columns for row in rows if (column, row) in indexes])

    def covers(self, x: int, y: int) -> bool:
        """
        :return: whether the point is in a rectangle or on its border
        """
        return any(r.left <= x <= r.right and r.bottom <= y <= r.top
                   for r in (self.rectangles[index] for index in self.near(x, y, x, y)))

    def touching(self, boxes: Iterable[GridRectangle]) -> List[int]:
        """
        :return: the indexes of the rectangles that meet or touch one of the boxes, in their order
        """
        indexes: Set[int] = set()
        for box in boxes:
            for index in self.near(*box) - indexes:
                r = self.rectangles[index]
                if r.left <= box.right and r.right >= box.left and r.bottom <= box.top and r.top >= box.bottom:
                    indexes.add(index)
        return sorted(indexes)


class EdgeSweep:
    def __init__(self, shapes: Sequence[SweptShape], layer_count: int, reach: int):
        """
        :param shapes: those of a kind don't overlap or touch each other on a layer
        :param reach: how far the neighborhood of an edge reaches
        """
        self.shapes = shapes
        self.layer_count = layer_count
        self.reach = reach
        rectangles: List[GridRectangle] = []
        self._shape_indexes: List[int] = []  # of the rectangles
        for shape_index, shape in enumerate(shapes):
            rectangles.extend(shape.rectangles)
            self._shape_indexes.extend([shape_index] * len(shape.rectangles))
        self._index = RectangleIndex(rectangles, smallest_cell=reach // 2)

    def intervals(self, shape_index: int, frame: EdgeFrame) -> Iterator[EdgeInterval]:
        """
        :return: the intervals of the edge with a strip beside them
        """
        # NOTE: the strips that start or stop at each border, by their child index
        starting: Dict[int, List[Tuple[int, Strip]]] = defaultdict(list)
        stopping: Dict[int, List[Tuple[int, Strip]]] = defaultdict(list)
        for start, stop, child_index, strip in self._strips(shape_index, frame):
            starting[start].append((child_index, strip))
            stopping[stop].append((child_index, strip))

        active_by_child: Dict[int, List[Strip]] = defaultdict(list)
        strips_by_child: Dict[int, List[Strip]] = {}
        interval_start = 0
        for x in sorted(starting.keys() | stopping.keys()):
            changed: Set[int] = set()
            for child_index, strip in stopping.get(x, ()):
                active_by_child[child_index].remove(strip)
                changed.add(child_index)
            for child_index, strip in starting.get(x, ()):
                insort(active_by_child[child_index], strip)
                changed.add(child_index)

            beyond = strips_by_child
            for child_index in changed:
                strips = _joined(active_by_child[child_index])
                if strips != strips_by_child.get(child_index, []):
                    if beyond is strips_by_child:
                        beyond = dict(strips_by_child)
                    if strips:
                        beyond[child_index] = strips
                    else:
                        del beyond[child_index]
            if beyond is not strips_by_child:
                if strips_by_child:
                    yield EdgeInterval(interval_start, x, strips_by_child)
                interval_start, strips_by_child = x, beyond

    def _strips(self, shape_index: int, frame: EdgeFrame) -> Iterator[Tuple[int, int, int, Strip]]:
        """
        :return: the rectangles in the neighborhood of the edge, cut at its limits: where each one starts and stops
                 along the edge, its child index and its strip
        """
        left, bottom, right, top = frame.rectangle(0, frame.length, 0, self.reach)
        x0, y0, along_x, along_y = frame.x, frame.y, frame.along_x, frame.along_y
        shapes, rectangles, shape_indexes = self.shapes, self._index.rectangles, self._shape_indexes
        for index in self._index.near(left, bottom, right, top):
            r_left, r_bottom, r_right, r_top = rectangles[index]
            if r_left >= right or r_right <= left or r_bottom >= top or r_top <= bottom:
                continue
            if r_left < left:
                r_left = left
            if r_right > right:
                r_right = right
            if r_bottom < bottom:
                r_bottom = bottom
            if r_top > top:
                r_top = top
            if along_x > 0:
                start, stop, near, far = r_left - x0, r_right - x0, r_bottom - y0, r_top - y0
            elif along_x < 0:
                start, stop, near, far = x0 - r_right, x0 - r_left, y0 - r_top, y0 - r_bottom
            elif along_y > 0:
                start, stop, near, far = r_bottom - y0, r_top - y0, x0 - r_right, x0 - r_left
            else:
                start, stop, near, far = y0 - r_top, y0 - r_bottom, r_left - x0, r_right - x0
            other_index = shape_indexes[index]
            layer_index, kind, _, _ = shapes[other_index]
            child_index = layer_index if other_index != shape_index else self.layer_count
            yield start, stop, child_index, Strip(kind, near, far)


def edges_of_polygon(polygon: GridPolygon) -> List[GridSegment]:
    """
    :param polygon: rectilinear, with the hull clockwise and the holes counterclockwise
    """
    return [GridSegment(x1, y1, x2, y2) for ring in polygon.rings()
            for (x1, y1), (x2, y2) in zip(ring, (*ring[1:], *ring[:1]))]


def _joined(strips: List[Strip]) -> List[Strip]:
    """
    :param strips: sorted
    :return: the strips, with those of a kind that overlap or touch as one
    """
    if len(strips) < 2:
        return list(strips)
    joined = strips[:1]
    for strip in strips[1:]:
        last = joined[-1]
        if strip.near > last.far or strip.kind != last.kind:
            joined.append(strip)
        elif strip.far > last.far:
            joined[-1] = Strip(last.kind, last.near, strip.far)
    return joined
