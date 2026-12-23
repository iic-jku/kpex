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
from typing import Dict, List, Sequence, Tuple

import allure
import klayout.db as kdb
import pytest

from kpex.common.planar_geometry import GridRectangle
from kpex.klayout.planar_geometry import grid_rectangles
from kpex.rcx25.c import overlap_sweep
from kpex.rcx25.c.overlap_sweep import ShapePair, StackedShape, overlap_areas, overlap_rectangles

parent_suite = "Unit Tests"
tags = ("RCX25", "Capacitance", "Overlap")


def shape(layer_index: int, *rectangles: Tuple[int, int, int, int]) -> StackedShape:
    return StackedShape(layer_index, [GridRectangle(*rectangle) for rectangle in rectangles])


# NOTE: the cases are where two borders fall together or miss each other by one unit, as there a sweep goes wrong first
@allure.parent_suite(parent_suite)
@allure.tag(*tags)
@pytest.mark.parametrize('shapes,expected', [
    ([], {}),
    ([shape(0, (0, 0, 10, 10))], {}),
    # a corner, a side, and one unit of each
    ([shape(0, (0, 0, 10, 10)), shape(1, (10, 10, 20, 20))], {}),
    ([shape(0, (0, 0, 10, 10)), shape(1, (10, 0, 20, 10))], {}),
    ([shape(0, (0, 0, 10, 10)), shape(1, (9, 9, 20, 20))], {(0, 1): 1}),
    # coordinates on both sides of zero
    ([shape(0, (-10, -10, 10, 10)), shape(1, (-5, -5, 5, 5))], {(0, 1): 100}),
    # the shape between shields completely, partly, or beside the overlap
    ([shape(0, (0, 0, 10, 10)), shape(1, (0, 0, 10, 10)), shape(2, (0, 0, 10, 10))], {(0, 1): 100, (1, 2): 100}),
    ([shape(0, (0, 0, 10, 10)), shape(1, (0, 0, 10, 4)), shape(2, (0, 0, 10, 10))],
     {(0, 1): 40, (1, 2): 40, (0, 2): 60}),
    ([shape(0, (0, 0, 10, 10)), shape(1, (10, 0, 20, 10)), shape(2, (0, 0, 10, 10))], {(0, 2): 100}),
    # a layer without shapes in between, and a shape of two rectangles that touch
    ([shape(0, (0, 0, 10, 10)), shape(5, (0, 0, 5, 10), (5, 0, 10, 5))], {(0, 1): 75}),
    # shapes that touch on a layer
    ([shape(0, (0, 0, 5, 10)), shape(0, (5, 0, 10, 10)), shape(1, (0, 0, 10, 5))], {(0, 2): 25, (1, 2): 25}),
    # shapes that overlap on a layer: each of the lower ones sees the first of the upper ones
    ([shape(0, (0, 0, 6, 10)), shape(0, (4, 0, 10, 10)), shape(1, (0, 0, 10, 10)), shape(1, (0, 0, 10, 10))],
     {(0, 2): 60, (1, 2): 60}),
])
def test_overlaps_of_shapes_that_see_each_other(shapes: List[StackedShape], expected: Dict[ShapePair, int]):
    assert overlap_areas(shapes) == expected


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
def test_shapes_out_of_the_order_of_their_layers_are_rejected():
    with pytest.raises(ValueError, match='order of their layers'):
        overlap_areas([shape(1, (0, 0, 10, 10)), shape(0, (0, 0, 10, 10))])


def areas_by_unit_squares(shapes: Sequence[StackedShape], size: int) -> Dict[ShapePair, int]:
    """
    An independent reference: the shapes that see each other in each unit square, looking up from each shape
    """
    areas: Dict[ShapePair, int] = defaultdict(int)
    for x in range(size):
        for y in range(size):
            here = [index for index, s in enumerate(shapes)
                    if any(r.left <= x < r.right and r.bottom <= y < r.top for r in s.rectangles)]
            for index in here:
                above = [other for other in here if shapes[other].layer_index > shapes[index].layer_index]
                if above:
                    areas[index, above[0]] += 1
    return areas


# NOTE: many small shapes, so that the layout is cut into parts, and long ones across many cuts
@allure.parent_suite(parent_suite)
@allure.tag(*tags)
@pytest.mark.parametrize('limit', [1, 4, 64])
@pytest.mark.parametrize('seed', range(3))
def test_random_shapes_overlap_as_in_each_unit_square(seed: int, limit: int, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(overlap_sweep, 'MAX_RECTANGLES_PER_SWEEP', limit)
    rng = random.Random(seed)
    size = 24

    def random_rectangle() -> Tuple[int, int, int, int]:
        left, bottom = rng.randrange(size - 1), rng.randrange(size - 1)
        width, height = rng.choice([(1, 1), (3, 2), (size, 1), (1, size), (6, 6)])
        return left, bottom, min(size, left + width), min(size, bottom + height)

    shapes = [shape(layer_index, random_rectangle()) for layer_index in range(4) for _ in range(25)]
    expected = areas_by_unit_squares(shapes, size)
    assert overlap_areas(shapes) == expected

    rectangles = overlap_rectangles(shapes)
    assert rectangles.keys() == expected.keys()
    for pair, parts in rectangles.items():
        region = kdb.Region([kdb.Box(*part) for part in parts])
        assert region.merged().area() == sum(box.area() for box in region.each()) == expected[pair]


# NOTE: a cut through all of them leaves as many on both sides, so only the sweep ends the division
@allure.parent_suite(parent_suite)
@allure.tag(*tags)
def test_more_layers_than_a_sweep_takes_rectangles():
    count = 3 * overlap_sweep.MAX_RECTANGLES_PER_SWEEP
    shapes = [shape(layer_index, (0, 0, 10, 10)) for layer_index in range(count)]
    assert overlap_areas(shapes) == {(index, index + 1): 100 for index in range(count - 1)}


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
def test_sweep_does_not_need_klayout():
    child = subprocess.run([sys.executable, '-c', "import sys; import kpex.rcx25.c.overlap_sweep; "
                                                  "assert not [name for name in sys.modules if 'klayout' in name]"],
                           capture_output=True, text=True, encoding='utf-8')
    assert child.returncode == 0, child.stderr


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
def test_rectangles_of_a_polygon_make_it_up_without_overlapping():
    polygon = kdb.Polygon(kdb.Box(0, 0, 100, 80))
    polygon.insert_hole(kdb.Box(20, 20, 50, 50))
    polygon.insert_hole(kdb.Box(50, 50, 60, 60))  # touches the other one at a corner
    boxes = kdb.Region([kdb.Box(*rectangle) for rectangle in grid_rectangles(polygon)])
    assert (boxes ^ kdb.Region(polygon)).is_empty()
    assert sum(box.area() for box in boxes.each()) == polygon.area()
    assert grid_rectangles(kdb.Polygon(kdb.Box(-5, 0, 5, 1))) == [GridRectangle(-5, 0, 5, 1)]


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
def test_rectangles_of_a_sloping_polygon_are_rejected():
    with pytest.raises(ValueError, match="isn't rectilinear"):
        grid_rectangles(kdb.Polygon([kdb.Point(0, 0), kdb.Point(0, 10), kdb.Point(10, 0)]))
