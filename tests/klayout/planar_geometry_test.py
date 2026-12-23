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
KLayout's geometry as planar grid values and back: the models of the capacitances hand their geometry to the
clipping at exclusion markers, which hands its parts back, so both need the same polygons, with their points
in the same order, and the edges in the same direction (see kpex.common.planar_geometry)
"""

from typing import Tuple

import allure
import klayout.db as kdb
import pytest

from kpex.klayout.extraction_geometry import KLAYOUT_COORDINATE_MAX, KLAYOUT_COORDINATE_MIN
from kpex.klayout.planar_geometry import (
    grid_area, grid_polygon, grid_segment, klayout_edge, klayout_polygon, klayout_region, region_difference_area,
    region_enclosed,
)

parent_suite = "Unit Tests"
tags = ("Geometry", "KLayout")


def polygon_with_holes(hull: kdb.Polygon, *holes: kdb.Polygon) -> kdb.Polygon:
    polygon = kdb.Polygon(hull)
    for hole in holes:
        polygon.insert_hole(list(hole.each_point_hull()))
    return polygon


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
@pytest.mark.parametrize('polygon', [
    kdb.Polygon(kdb.Box(0, 0, 100, 50)),
    # diagonal edges, and a point on the line through its neighbors, which a raw polygon keeps
    kdb.Polygon([kdb.Point(0, 0), kdb.Point(30, 40), kdb.Point(60, 80), kdb.Point(100, 0)], True),
    # holes, one of them with diagonal edges
    polygon_with_holes(kdb.Polygon(kdb.Box(-100, -100, 100, 100)),
                       kdb.Polygon(kdb.Box(-80, -80, -20, -20)),
                       kdb.Polygon([kdb.Point(20, 20), kdb.Point(80, 20), kdb.Point(20, 80)])),
    # at the limits of KLayout's coordinates
    kdb.Polygon(kdb.Box(KLAYOUT_COORDINATE_MIN, KLAYOUT_COORDINATE_MIN, KLAYOUT_COORDINATE_MAX, KLAYOUT_COORDINATE_MAX)),
], ids=['box', 'diagonal', 'holes', 'limits'])
def test_polygons_keep_their_points(polygon: kdb.Polygon):
    grid = grid_polygon(polygon)
    restored = klayout_polygon(grid)
    assert list(restored.each_point_hull()) == list(polygon.each_point_hull())
    assert [list(restored.each_point_hole(h)) for h in range(restored.holes())] == \
        [list(polygon.each_point_hole(h)) for h in range(polygon.holes())]
    assert grid_polygon(restored) == grid


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
def test_areas_keep_their_polygons_apart():
    # NOTE: abutting and overlapping polygons stay as they are, in their order: the area of a region merges
    #       them (raw polygons can come from a region not merged yet), but its parts keep their own
    region = kdb.Region()
    for box in (kdb.Box(0, 0, 100, 100), kdb.Box(100, 0, 200, 100), kdb.Box(50, 50, 150, 150)):
        region.insert(box)
    area = grid_area(region)
    assert len(area) == 3
    restored = klayout_region(area)
    assert [str(polygon) for polygon in restored.each()] == [str(polygon) for polygon in region.each()]
    assert restored.area() == region.area()
    assert grid_area(kdb.Region()) == ()


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
@pytest.mark.parametrize('edge', [
    kdb.Edge(0, 0, 100, 0),
    kdb.Edge(100, 0, 0, 0),
    kdb.Edge(-30, 40, 0, 0),
    kdb.Edge(5, 5, 5, 5),
    kdb.Edge(KLAYOUT_COORDINATE_MIN, KLAYOUT_COORDINATE_MAX, KLAYOUT_COORDINATE_MAX, KLAYOUT_COORDINATE_MIN),
], ids=['along x', 'against x', 'diagonal', 'point', 'limits'])
def test_edges_keep_their_direction(edge: kdb.Edge):
    segment = grid_segment(edge)
    assert tuple(segment) == (edge.x1, edge.y1, edge.x2, edge.y2)
    assert klayout_edge(segment) == edge


def boxes(*coordinates: Tuple[int, int, int, int]) -> kdb.Region:
    region = kdb.Region()
    for box in coordinates:
        region.insert(kdb.Box(*box))
    return region


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
def test_a_region_is_enclosed_if_each_polygon_is():
    # NOTE: the covers abut at x = 100, and each polygon only gets those whose bounding box touches its own. The one
    #       at x = 200 touches the covers' end
    covers = boxes((0, 0, 100, 100), (100, 0, 200, 100), (1000, 0, 1100, 100))
    assert region_enclosed(boxes((90, 10, 110, 20), (1010, 10, 1020, 20)), covers)
    assert not region_enclosed(boxes((90, 10, 110, 20), (190, 10, 200, 20)), covers)
    assert not region_enclosed(boxes((90, 10, 110, 20), (500, 10, 510, 20)), covers)
    assert not region_enclosed(boxes((90, 10, 110, 20)), kdb.Region())
    assert region_enclosed(kdb.Region(), covers)


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
def test_difference_of_regions_adds_up_their_separate_groups():
    # NOTE: of three groups, one is the same on both sides, one only on one, and in the third a polygon lies within
    #       another: it is part of the union either way
    window = grid_polygon(kdb.Polygon(kdb.Box(0, 0, 1000, 100)))
    first = boxes((0, 0, 10, 10), (200, 0, 220, 10), (400, 0, 450, 50), (410, 10, 420, 20))
    second = boxes((0, 0, 10, 10), (400, 0, 450, 40))
    assert region_difference_area(first, second, window) == 20 * 10 + 50 * 10
    assert region_difference_area(second, first, window) == 20 * 10 + 50 * 10
    assert region_difference_area(first, first, window) == 0
