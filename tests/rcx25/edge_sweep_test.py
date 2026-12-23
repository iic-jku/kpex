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
from collections import defaultdict
import random
import subprocess
import sys
from typing import Dict, List, Set, Tuple

import allure
import klayout.db as kdb
import pytest

from kpex.common.planar_geometry import GridRectangle, GridSegment
from kpex.klayout.planar_geometry import grid_polygon, grid_rectangles
from kpex.rcx25.c.edge_sweep import (
    EdgeFrame, EdgeInterval, EdgeSweep, RectangleIndex, Strip, SweptShape, edge_middle, edges_of_polygon
)

from tests.common.traced_memory import with_peak_memory

parent_suite = "Unit Tests"
tags = ("RCX25", "Capacitance", "Sidewall", "Fringe")

REACH = 10
LAYER_COUNT = 3
OWN = LAYER_COUNT  # the child index of the shape that the edge belongs to

Box = Tuple[int, int, int, int]


def shape(layer_index: int, kind: int, *boxes: Box) -> SweptShape:
    """
    :param boxes: that make up one polygon
    """
    polygon, = kdb.Region([kdb.Box(*box) for box in boxes]).merged().each()
    return SweptShape(layer_index, kind, edges_of_polygon(grid_polygon(polygon)), grid_rectangles(polygon))


def intervals(edge: GridSegment, *shapes: SweptShape) -> List[EdgeInterval]:
    """
    :param edge: of the first shape
    """
    assert edge in shapes[0].edges
    return list(EdgeSweep(shapes, LAYER_COUNT, REACH).intervals(0, EdgeFrame(edge)))


# ------------------------------------------------------------------------------------------ frame


# NOTE: the shape is on the right of its edges, so the frame's distance grows to the left of them
@allure.parent_suite(parent_suite)
@allure.tag(*tags)
@pytest.mark.parametrize('edge,point,segment,rectangle', [
    (GridSegment(-5, 7, 15, 7), (-2, 11), GridSegment(-2, 11, 0, 11), GridRectangle(-2, 11, 0, 16)),
    (GridSegment(15, 7, -5, 7), (12, 3), GridSegment(12, 3, 10, 3), GridRectangle(10, -2, 12, 3)),
    (GridSegment(7, -5, 7, 15), (3, -2), GridSegment(3, -2, 3, 0), GridRectangle(-2, -2, 3, 0)),
    (GridSegment(7, 15, 7, -5), (11, 12), GridSegment(11, 12, 11, 10), GridRectangle(11, 10, 16, 12)),
])
def test_frame_of_an_edge_in_each_direction(edge: GridSegment, point: Tuple[int, int], segment: GridSegment,
                                            rectangle: GridRectangle):
    frame = EdgeFrame(edge)
    assert frame.length == 20
    assert frame.segment(0, 20, 0) == edge
    assert frame.point(3, 4) == point
    assert frame.segment(3, 5, 4) == segment
    assert frame.rectangle(3, 5, 4, 9) == rectangle


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
@pytest.mark.parametrize('edge', [GridSegment(0, 0, 5, 5), GridSegment(3, 3, 3, 3)])
def test_edges_that_are_sloping_or_a_point_have_no_frame(edge: GridSegment):
    with pytest.raises(ValueError, match='parallel to an axis'):
        EdgeFrame(edge)


# NOTE: as the center of KLayout's boxes, also at negative coordinates and in both directions of the edge
@allure.parent_suite(parent_suite)
@allure.tag(*tags)
@pytest.mark.parametrize('start,stop', [(0, 10), (0, 11), (-11, 0), (-10, 1), (-4, -1), (3, 4)])
def test_middle_of_an_edge(start: int, stop: int):
    for x1, x2 in ((start, stop), (stop, start)):
        for edge in (GridSegment(x1, 7, x2, 7), GridSegment(7, x1, 7, x2)):
            center = kdb.Edge(*edge).bbox().center()
            assert edge_middle(edge) == (center.x, center.y)


# ------------------------------------------------------------------------------------------ index


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
@pytest.mark.parametrize('smallest_cell', [1, 7, 1000])
def test_index_finds_all_rectangles_at_a_box(smallest_cell: int):
    rng = random.Random(1)

    def random_box(size: int) -> GridRectangle:
        left, bottom = rng.randrange(-50, 50), rng.randrange(-50, 50)
        return GridRectangle(left, bottom, left + rng.randrange(1, size), bottom + rng.randrange(1, size))

    rectangles = [random_box(12) for _ in range(60)]
    rectangles += [GridRectangle(-60, -60, 70, -58), GridRectangle(-60, 0, -59, 70)]
    index = RectangleIndex(rectangles, smallest_cell)
    for _ in range(200):
        box = random_box(25)
        meeting = {i for i, r in enumerate(rectangles)
                   if r.left <= box.right and box.left <= r.right and r.bottom <= box.top and box.bottom <= r.top}
        assert meeting <= index.near(*box)
        x, y = rng.randrange(-70, 80), rng.randrange(-70, 80)
        assert index.covers(x, y) == any(r.left <= x <= r.right and r.bottom <= y <= r.top for r in rectangles)


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
def test_index_without_rectangles_finds_none():
    index = RectangleIndex([])
    assert index.near(0, 0, 10, 10) == set()
    assert not index.covers(0, 0)


# NOTE: a cell per DBU would take gigabytes for one long wire
@allure.parent_suite(parent_suite)
@allure.tag(*tags)
def test_index_has_few_cells_for_long_rectangles():
    rectangles = [GridRectangle(0, 0, 10 ** 7, 100), GridRectangle(0, 0, 100, 10 ** 7), GridRectangle(0, 0, 1, 1)]
    index = RectangleIndex(rectangles)
    assert 10 ** 7 // index.cell <= len(rectangles)
    assert index.near(9 * 10 ** 6, 50, 9 * 10 ** 6, 50) == {0}


# NOTE: a list of the 90,000 cells of the box takes some 7 MB
@allure.parent_suite(parent_suite)
@allure.tag(*tags)
@pytest.mark.parametrize('rectangles,expected', [
    ([], set()),
    ([GridRectangle(100, 100, 102, 102)], {0}),
    ([GridRectangle(100, 100, 102, 102), GridRectangle(2000, 0, 2001, 1)], {0}),
])
def test_index_with_few_rectangles_finds_those_at_a_large_box(rectangles: List[GridRectangle], expected: Set[int]):
    index = RectangleIndex(rectangles)
    box = GridRectangle(0, 0, 299 * index.cell, 299 * index.cell)
    near, peak = with_peak_memory(lambda: index.near(*box))
    assert near >= expected
    assert peak < 1_000_000
    assert index.touching([GridRectangle(0, 0, 1000, 1000)]) == sorted(expected)


# ------------------------------------------------------------------------------------------ intervals


TOP_EDGE = GridSegment(0, 0, 20, 0)
BELOW: Box = (0, -5, 20, 0)


# NOTE: with a reach of 10, the shape of the edge below it. The cases are where borders fall together
#       or miss each other by one unit
@allure.parent_suite(parent_suite)
@allure.tag(*tags)
@pytest.mark.parametrize('others,expected', [
    ([], []),
    # at the edge itself, within the reach, at its last unit, and at its limit, on the layer of the edge and others
    ([shape(1, 1, (0, 0, 20, 5))], [(0, 20, {1: [(1, 0, 5)]})]),
    ([shape(1, 1, (0, 4, 20, 50))], [(0, 20, {1: [(1, 4, 10)]})]),
    ([shape(0, 1, (0, 9, 20, 50))], [(0, 20, {0: [(1, 9, 10)]})]),
    ([shape(2, 1, (0, 10, 20, 50))], []),
    # beside the ends of the edge, touching them, and one unit further
    ([shape(1, 1, (20, 3, 30, 5)), shape(1, 1, (-10, 3, 0, 5))], []),
    ([shape(1, 1, (19, 3, 30, 5)), shape(1, 1, (-10, 3, 1, 5))],
     [(0, 1, {1: [(1, 3, 5)]}), (19, 20, {1: [(1, 3, 5)]})]),
    # below the edge, touching it, and across it
    ([shape(0, 1, (0, -5, 20, 0))], []),
    ([shape(0, 1, (-5, -10, 25, 3))], [(0, 20, {0: [(1, 0, 3)]})]),
    # one after the other along the edge: of a kind, of two kinds, and apart
    ([shape(0, 1, (0, 2, 10, 4)), shape(0, 2, (10, 2, 20, 4))],
     [(0, 10, {0: [(1, 2, 4)]}), (10, 20, {0: [(2, 2, 4)]})]),
    ([shape(0, 1, (0, 2, 9, 4)), shape(0, 1, (10, 2, 20, 4))],
     [(0, 9, {0: [(1, 2, 4)]}), (10, 20, {0: [(1, 2, 4)]})]),
    # a polygon of two rectangles that touch along the edge is one interval, also if they touch away from it
    ([shape(0, 1, (0, 2, 10, 4), (10, 2, 20, 4), (0, 4, 5, 20), (15, 12, 20, 13), (14, 4, 16, 13))],
     [(0, 5, {0: [(1, 2, 10)]}), (5, 14, {0: [(1, 2, 4)]}), (14, 16, {0: [(1, 2, 10)]}), (16, 20, {0: [(1, 2, 4)]})]),
    # two kinds on a layer that touch or overlap each other keep their strips
    ([shape(0, 1, (0, 2, 20, 4)), shape(0, 2, (0, 4, 20, 6)), shape(0, 3, (0, 3, 20, 5))],
     [(0, 20, {0: [(1, 2, 4), (2, 4, 6), (3, 3, 5)]})]),
    # one of a kind apart from the other
    ([shape(0, 1, (0, 2, 20, 4)), shape(0, 1, (0, 5, 20, 6))], [(0, 20, {0: [(1, 2, 4), (1, 5, 6)]})]),
])
def test_intervals_of_an_edge(others: List[SweptShape], expected: List[Tuple[int, int, Dict[int, List[Tuple]]]]):
    assert intervals(TOP_EDGE, shape(1, 0, BELOW), *others) == expected


# NOTE: the opposite side of a slot belongs to the shape itself, that of another shape of its kind doesn't
@allure.parent_suite(parent_suite)
@allure.tag(*tags)
def test_shape_of_the_edge_is_a_child_of_its_own():
    slotted = shape(1, 0, (0, -5, 20, 0), (-5, -5, 0, 8), (-5, 3, 20, 8))
    other = shape(1, 0, (0, 9, 20, 12))
    assert intervals(TOP_EDGE, slotted, other) == [(0, 20, {OWN: [(0, 3, 8)], 1: [(0, 9, 10)]})]


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
def test_edges_of_a_polygon_and_its_holes():
    frame = kdb.Polygon(kdb.Box(0, 0, 30, 30))
    frame.insert_hole(kdb.Box(10, 10, 20, 20))
    edges = [kdb.Edge(*edge) for edge in edges_of_polygon(grid_polygon(frame))]
    assert len(edges) == 8
    assert sorted(edges) == sorted(frame.each_edge())


def neighborhood_by_unit_squares(shapes: List[SweptShape], shape_index: int, frame: EdgeFrame) \
        -> List[Tuple[int, int, Dict[int, List[Strip]]]]:
    """
    An independent reference: the shapes at each unit square beside the edge, in runs along both directions
    """
    result: List[Tuple[int, int, Dict[int, List[Strip]]]] = []
    for start in range(frame.length):
        distances: Dict[Tuple[int, int], Set[int]] = defaultdict(set)
        for distance in range(REACH):
            square = frame.rectangle(start, start + 1, distance, distance + 1)
            for index, (layer_index, kind, _, rectangles) in enumerate(shapes):
                if any(r.left <= square.left < r.right and r.bottom <= square.bottom < r.top for r in rectangles):
                    distances[OWN if index == shape_index else layer_index, kind].add(distance)
        strips: Dict[int, List[Strip]] = defaultdict(list)
        for (child_index, kind), at in sorted(distances.items()):
            nears = sorted(d for d in at if d - 1 not in at)
            fars = sorted(d + 1 for d in at if d + 1 not in at)
            strips[child_index] += [Strip(kind, near, far) for near, far in zip(nears, fars)]
        if result and result[-1][1] == start and result[-1][2] == strips:
            result[-1] = (result[-1][0], start + 1, strips)
        elif strips:
            result.append((start, start + 1, strips))
    return result


# NOTE: small shapes close to each other, so that most borders fall together or miss each other by one unit
@allure.parent_suite(parent_suite)
@allure.tag(*tags)
@pytest.mark.parametrize('seed', range(6))
def test_random_edges_have_the_neighborhood_of_each_unit_square(seed: int):
    rng = random.Random(seed)
    regions: Dict[Tuple[int, int], kdb.Region] = defaultdict(kdb.Region)
    for _ in range(30):
        left, bottom = rng.randrange(-15, 15), rng.randrange(-15, 15)
        width, height = rng.choice([(1, 1), (2, 5), (20, 2), (2, 20), (7, 7)])
        regions[rng.randrange(LAYER_COUNT), rng.randrange(2)].insert(
            kdb.Box(left, bottom, left + width, bottom + height))
    shapes = [SweptShape(layer_index, kind, edges_of_polygon(grid_polygon(polygon)), grid_rectangles(polygon))
              for (layer_index, kind), region in sorted(regions.items()) for polygon in region.each_merged()]
    sweep = EdgeSweep(shapes, LAYER_COUNT, REACH)
    directions: Set[Tuple[int, int]] = set()
    for shape_index, swept in enumerate(shapes):
        for frame in map(EdgeFrame, swept.edges):
            directions.add((frame.along_x, frame.along_y))
            assert list(sweep.intervals(shape_index, frame)) == neighborhood_by_unit_squares(shapes, shape_index, frame)
    assert len(directions) == 4


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
def test_sweep_does_not_need_klayout():
    child = subprocess.run([sys.executable, '-c', "import sys; import kpex.rcx25.c.edge_sweep; "
                                                  "assert not [name for name in sys.modules if 'klayout' in name]"],
                           capture_output=True, text=True, encoding='utf-8')
    assert child.returncode == 0, child.stderr
