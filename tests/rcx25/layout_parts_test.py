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
from __future__ import annotations

from collections import Counter
import pickle
import random
from typing import Dict, List, Sequence, Tuple

import allure
import pytest

from kpex.common.planar_geometry import GridRectangle, GridSegment
from kpex.rcx25.c.edge_sweep import (
    EdgeFrame, EdgeInterval, EdgeSweep, RectangleIndex, SweptShape, edge_middle, edges_of_polygon
)
from kpex.rcx25.c.layout_parts import LayoutPart, layout_parts

from tests.common.traced_memory import with_peak_memory

pytestmark = [allure.parent_suite('Unit Tests'), allure.tag('RCX25', 'Capacitance', 'Sidewall', 'Fringe')]

REACH = 10
LAYER_COUNT = 3

# of an edge: its intervals, each with whether a channel covers its middle
Neighborhood = List[Tuple[EdgeInterval, bool]]


def shape(layer_index: int, kind: int, *rectangles: GridRectangle, swept: bool = True) -> SweptShape:
    """
    :param rectangles: the shape has the edges of each, also where two touch, as if they were of several polygons
    :param swept: whether the edges are to extract
    """
    edges = [edge for rectangle in rectangles for edge in edges_of_polygon(rectangle.polygon())]
    return SweptShape(layer_index, kind, edges if swept else (), rectangles)


def square(left: int, bottom: int, size: int = 4) -> GridRectangle:
    return GridRectangle(left, bottom, left + size, bottom + size)


def neighborhoods(layout: LayoutPart) -> List[Tuple[int, int, GridSegment, Neighborhood]]:
    """
    :return: each edge with the layer and kind of its shape, and what the extraction finds beside it
    """
    sweep = EdgeSweep(layout.shapes, LAYER_COUNT, REACH)
    channels = RectangleIndex(layout.channels)
    result: List[Tuple[int, int, GridSegment, Neighborhood]] = []
    for shape_index, swept in enumerate(layout.shapes):
        for edge in swept.edges:
            frame = EdgeFrame(edge)
            result.append((swept.layer_index, swept.kind, edge, [
                (interval, channels.covers(*edge_middle(frame.segment(interval.start, interval.stop, 0))))
                for interval in sweep.intervals(shape_index, frame)]))
    return result


def assert_same_neighborhoods(layout: LayoutPart, parts: Sequence[LayoutPart]):
    """
    Each edge is in one part, and has everything beside it there that it has in the whole layout
    """
    found = [neighborhood for part in parts for neighborhood in neighborhoods(part)]
    assert sorted(found, key=repr) == sorted(neighborhoods(layout), key=repr)


def random_layout(seed: int) -> LayoutPart:
    """
    Small shapes among some that are larger than most parts, on an area several times as wide as the edges reach
    """
    rng = random.Random(seed)

    def rectangle(sizes: Sequence[Tuple[int, int]]) -> GridRectangle:
        left, bottom = rng.randrange(-60, 60), rng.randrange(-60, 60)
        width, height = rng.choice(sizes)
        return GridRectangle(left, bottom, left + width, bottom + height)

    # NOTE: each kind only once, as those of a kind must not overlap on a layer
    shapes = [shape(rng.randrange(LAYER_COUNT), kind, rectangle([(1, 1), (2, 5), (7, 7), (90, 2), (2, 90), (50, 50)]),
                    swept=rng.random() < 0.8)
              for kind in range(60)]
    return LayoutPart(shapes, [rectangle([(3, 3), (30, 1)]) for _ in range(10)])


# NOTE: with one edge per part, each neighborhood reaches across many parts, and all others are at its border.
#       With 40 of the some 200 edges, a part is about as wide as they reach
@pytest.mark.parametrize('max_edge_count', [1, 7, 40])
@pytest.mark.parametrize('seed', range(4))
def test_edges_have_the_neighborhood_of_the_whole_layout(seed: int, max_edge_count: int):
    layout = random_layout(seed)
    parts = list(layout_parts(layout, REACH, max_edge_count))
    assert len(parts) >= layout.edge_count() / max_edge_count > 1
    assert all(1 <= part.edge_count() <= max_edge_count for part in parts)
    assert_same_neighborhoods(layout, parts)


# NOTE: the frame of the right edge of the first square goes from x = 4 to 14. What only touches it has no strip there,
#       but a channel counts with its border
@pytest.mark.parametrize('left', [13, 14, 15])
def test_shapes_at_the_end_of_the_reach(left: int):
    layout = LayoutPart([shape(0, 0, square(0, 0)), shape(1, 1, square(left, 0), swept=False)], [square(4, 0)])
    parts = list(layout_parts(layout, REACH, 1))
    assert len(parts) == 4
    assert_same_neighborhoods(layout, parts)
    right, = [part for part in parts if part.shapes[0].edges == [GridSegment(4, 4, 4, 0)]]
    assert [swept.kind for swept in right.shapes] == ([0] if left == 15 else [0, 1])
    assert right.channels == layout.channels


# NOTE: the edges of the plate are far longer than they reach, so each is near other shapes than the box around
#       the short edges of its part. The plate itself is near all of these
def test_shape_larger_than_all_parts():
    plate = shape(1, 0, GridRectangle(0, 0, 1000, 1000))
    below = [shape(0, 1 + index, square(20 * column + 8, 20 * row + 8))
             for index, (column, row) in enumerate((column, row) for column in range(50) for row in range(50))]
    layout = LayoutPart([*below, plate], [])
    parts = list(layout_parts(layout, REACH, 100))
    assert_same_neighborhoods(layout, parts)
    assert all(any(swept.kind == 0 for swept in part.shapes) for part in parts)


@pytest.mark.parametrize('max_edge_count,expected', [
    (7, [4, 4]),
    (8, [8]),
    (9, [8]),
])
def test_only_too_many_edges_are_cut(max_edge_count: int, expected: List[int]):
    layout = LayoutPart([shape(0, 0, square(0, 0)), shape(0, 1, square(100, 0))], [])
    parts = list(layout_parts(layout, REACH, max_edge_count))
    assert [part.edge_count() for part in parts] == expected
    if len(expected) == 1:
        assert parts == [layout]  # NOTE: as it is, so that small designs keep the order of their edges
    else:
        assert [[swept.kind for swept in part.shapes] for part in parts] == [[0], [1]]


@pytest.mark.parametrize('shapes', [[], [shape(0, 0, square(0, 0), swept=False)]])
def test_layout_without_edges_to_extract_is_one_part(shapes: List[SweptShape]):
    layout = LayoutPart(shapes, [])
    assert list(layout_parts(layout, REACH, 1)) == [layout]


# NOTE: no line divides edges with the same middle
def test_edges_at_the_same_place_are_cut():
    layout = LayoutPart([shape(layer_index, 0, square(0, 0)) for layer_index in range(LAYER_COUNT)], [])
    parts = list(layout_parts(layout, REACH, 1))
    assert [part.edge_count() for part in parts] == [1] * 12
    assert_same_neighborhoods(layout, parts)


# NOTE: the sums of the capacitances depend on the order of their terms
def test_parts_keep_the_order_of_the_layout():
    layout = random_layout(0)
    parts = list(layout_parts(layout, REACH, 40))
    assert parts == list(layout_parts(layout, REACH, 40))
    order: Dict[Tuple[int, GridSegment], int] = {
        (swept.kind, edge): index for index, (swept, edge) in enumerate(
            (swept, edge) for swept in layout.shapes for edge in swept.edges)}
    for part in parts:
        indexes = [order[swept.kind, edge] for swept in part.shapes for edge in swept.edges]
        assert indexes == sorted(indexes)
        kinds = [swept.kind for swept in part.shapes]
        assert kinds == sorted(kinds)
        assert [channel for channel in layout.channels if channel in part.channels] == part.channels
    assert Counter(edge for part in parts for swept in part.shapes for edge in swept.edges) == \
        Counter(edge for swept in layout.shapes for edge in swept.edges)


# NOTE: 512 squares have the edges of a single part. The box around the edges of one of two parts has some 100,000 cells
#       of the size that the index takes for so few channels, a list of which takes some 9 MB
@pytest.mark.parametrize('channels', [[], [GridRectangle(100, 100, 300, 300)]])
@pytest.mark.parametrize('square_count,edge_counts', [(512, [2048]), (513, [1026, 1026])])
def test_parts_of_a_sparse_layout_take_little_memory(square_count: int, edge_counts: List[int],
                                                     channels: List[GridRectangle]):
    squares = [square(10_000 * (index % 23), 10_000 * (index // 23), 1000) for index in range(square_count)]
    layout = LayoutPart([shape(0, kind, rectangle) for kind, rectangle in enumerate(squares)], channels)
    parts, peak = with_peak_memory(lambda: list(layout_parts(layout, 1001, 2048)))
    assert peak < 2_000_000
    assert [part.edge_count() for part in parts] == edge_counts
    assert [channel for part in parts for channel in part.channels] == channels


# NOTE: what each process gets, which must not grow with the layout (#1106)
def test_parts_of_a_larger_layout_are_no_larger():
    def largest_part(row_count: int) -> int:
        squares = [square(10 * column, 10 * row) for row in range(row_count) for column in range(row_count)]
        layout = LayoutPart([shape(0, kind, rectangle) for kind, rectangle in enumerate(squares)], squares)
        return max(len(pickle.dumps(part)) for part in layout_parts(layout, REACH, 256))

    assert largest_part(64) < 1.2 * largest_part(32)
