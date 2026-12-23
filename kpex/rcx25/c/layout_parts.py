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
Cuts the layout of the edge sweep (see edge_sweep) into parts for sweeps of their own, so that a process needs only the
shapes near the edges of its part, however large the layout is
"""

from __future__ import annotations

from array import array
from collections import defaultdict
from typing import Dict, Final, Iterator, List, NamedTuple, Sequence, Tuple

from ...common.planar_geometry import GridRectangle, GridSegment
from .edge_sweep import EdgeFrame, RectangleIndex, SweptShape

EdgeOfShape = Tuple[int, GridSegment]  # with the index of its shape

# NOTE: a longer edge gets the rectangles within its own reach, rather than within a box around all edges of the part
_LONGEST_EDGE_IN_REACHES: Final[int] = 4


class LayoutPart(NamedTuple):
    """
    Shapes with edges to extract, and those that these can reach: of a whole layout or of a part, in database units
    """
    shapes: Sequence[SweptShape]
    channels: Sequence[GridRectangle]  # of the transistors, whose gate edges have no fringe to the substrate there

    def edge_count(self) -> int:
        return sum(len(shape.edges) for shape in self.shapes)


def layout_parts(whole: LayoutPart, reach: int, max_edge_count: int) -> Iterator[LayoutPart]:
    """
    :param reach: how far the neighborhood of an edge reaches
    :param max_edge_count: of a part, at least 1
    :return: parts that have each edge once, with everything in its neighborhood, so its intervals are those of the
             whole layout. In the same order for the same layout, with the shapes and edges of each part in their order
    """
    if whole.edge_count() <= max_edge_count:
        yield whole
        return
    edges = [(shape_index, edge) for shape_index, shape in enumerate(whole.shapes) for edge in shape.edges]
    neighborhoods = _Neighborhoods(whole, reach)
    for edge_indexes in _halved_by_place([edge for _, edge in edges], max_edge_count):
        yield neighborhoods.part_with([edges[index] for index in edge_indexes])


def _halved_by_place(edges: Sequence[GridSegment], max_count: int) -> Iterator[List[int]]:
    """
    :return: the indexes of the edges, halved along the longer side of the area with their middles until a part has few
    """
    middles = (array('q', (edge.x1 + edge.x2 for edge in edges)), array('q', (edge.y1 + edge.y2 for edge in edges)))

    def extent(along: array, part: List[int]) -> int:
        coordinates = [along[index] for index in part]
        return max(coordinates) - min(coordinates)

    pending = [list(range(len(edges)))]
    while pending:
        part = pending.pop()
        if len(part) <= max_count:
            yield sorted(part)
            continue
        along = max(middles, key=lambda axis: extent(axis, part))
        part.sort(key=along.__getitem__)
        half = len(part) // 2
        pending += [part[half:], part[:half]]


class _Neighborhoods:
    """
    Finds what the edges of a part can reach
    """

    def __init__(self, whole: LayoutPart, reach: int):
        self.shapes = whole.shapes
        self.reach = reach
        self.rectangles = RectangleIndex([rectangle for shape in whole.shapes for rectangle in shape.rectangles],
                                         smallest_cell=reach // 2)
        self.shape_indexes = array('q', (shape_index for shape_index, shape in enumerate(whole.shapes)
                                         for _ in shape.rectangles))  # of the rectangles
        self.channels = RectangleIndex(whole.channels, smallest_cell=reach // 2)

    def part_with(self, edges: Sequence[EdgeOfShape]) -> LayoutPart:
        edges_by_shape: Dict[int, List[GridSegment]] = defaultdict(list)
        for shape_index, edge in edges:
            edges_by_shape[shape_index].append(edge)
        boxes = self._boxes([edge for _, edge in edges])

        rectangles_by_shape: Dict[int, List[GridRectangle]] = defaultdict(list)
        for index in self.rectangles.touching(boxes):
            rectangles_by_shape[self.shape_indexes[index]].append(self.rectangles.rectangles[index])
        # NOTE: in their order in the layout, for the same sums. Each shape with an edge has a rectangle that touches it
        shapes = [self.shapes[shape_index]._replace(edges=edges_by_shape.get(shape_index, ()), rectangles=rectangles)
                  for shape_index, rectangles in sorted(rectangles_by_shape.items())]
        return LayoutPart(shapes, [self.channels.rectangles[index] for index in self.channels.touching(boxes)])

    def _boxes(self, edges: Sequence[GridSegment]) -> List[GridRectangle]:
        """
        :return: boxes that have the neighborhoods of all edges in them
        """
        frames = [EdgeFrame(edge) for edge in edges]
        boxes: List[GridRectangle] = []
        short: List[GridRectangle] = []
        for frame in frames:
            is_long = frame.length > _LONGEST_EDGE_IN_REACHES * self.reach
            (boxes if is_long else short).append(frame.rectangle(0, frame.length, 0, self.reach))
        if short:
            boxes.append(GridRectangle(min(box.left for box in short), min(box.bottom for box in short),
                                       max(box.right for box in short), max(box.top for box in short)))
        return boxes
