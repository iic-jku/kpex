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
The exact integer geometry, e.g. of the ``--strict`` tier of the PEX25D validator.

Several cases here came out of a differential fuzz against shapely rather than
out of inspection; where that is so, the test says which shape defeated which
attempt. shapely is deliberately not a dependency — the point of the PEX25D package
is that it needs protobuf and nothing else — so the cases it found are frozen
here as fixed tests.
"""

from __future__ import annotations

from fractions import Fraction
import unittest

import allure
import pytest

from kpex.common.planar_geometry import (
    GridPolygon, GridSegment, difference_area, polygon_covered, polygon_enclosed, polygons_meet, polygons_overlap,
    ring_is_collinear, ring_is_simple, ring_strictly_inside, rings_meet,
)
from kpex_protobuf.kpex.geometry.planar_shapes_pb2 import Point2D, Polygon2D

UNIT = [(0, 0), (2, 0), (2, 2), (0, 2)]
L_SHAPE = [(0, 0), (4, 0), (4, 1), (1, 1), (1, 4), (0, 4)]


def square(x: int, y: int, size: int) -> list:
    return [(x, y), (x + size, y), (x + size, y + size), (x, y + size)]


@allure.parent_suite("Unit Tests")
@allure.tag("PEX25D", "Geometry")
class PlanarGeometryTest(unittest.TestCase):
    # ------------------------------------------------------------- one ring

    def test_ring_is_simple(self):
        assert ring_is_simple(UNIT)
        assert ring_is_simple(L_SHAPE)
        assert ring_is_simple([(0, 0), (4, 0), (2, 3)])

    def test_a_bowtie_is_not_simple(self):
        assert not ring_is_simple([(0, 0), (2, 2), (2, 0), (0, 2)])
        assert not ring_is_simple([(0, 0), (4, 4), (4, 0), (0, 3)])

    def test_a_fold_back_is_not_simple(self):
        # Consecutive edges may share their endpoint but not run along it.
        assert not ring_is_simple([(0, 0), (4, 0), (2, 0), (2, 3)])

    def test_ring_sweep_keeps_closed_endpoint_and_vertical_contacts(self):
        # The non-neighbouring corner at (0, 3) lies on the vertical closing
        # edge. Discarding edges when xmax == next xmin loses this self-touch.
        assert not ring_is_simple([(0, 0), (6, 0), (6, 6), (0, 3), (2, 6), (0, 6)])
        outer = square(0, 0, 12)
        touching = [(0, 6), (2, 4), (3, 6), (2, 8)]
        assert rings_meet(outer, touching)
        assert not ring_strictly_inside(touching, outer)
        assert ring_strictly_inside([(1, 6), (2, 4), (3, 6), (2, 8)], outer)

    def test_ring_is_collinear(self):
        assert ring_is_collinear([(0, 0), (1, 0), (3, 0), (2, 0)])
        assert ring_is_collinear([(0, 0), (1, 1), (2, 2)])
        assert not ring_is_collinear(UNIT)

    def test_winding_does_not_matter(self):
        assert ring_is_simple(UNIT[::-1])
        assert ring_strictly_inside(square(1, 1, 2), square(0, 0, 8)[::-1])

    # --------------------------------------------------------- ring against ring

    def test_ring_strictly_inside(self):
        outer = square(0, 0, 8)
        assert ring_strictly_inside(square(2, 2, 4), outer)
        assert not ring_strictly_inside(square(9, 9, 2), outer)      # outside
        assert not ring_strictly_inside(square(0, 1, 2), outer)      # touching
        assert not ring_strictly_inside(square(-1, -1, 10), outer)   # containing

    def test_a_hole_that_leaves_a_concave_outer_and_comes_back(self):
        # Every vertex inside is not enough: this one's vertices are all in the
        # L, but the edge between two of them crosses the notch.
        assert not ring_strictly_inside([(0, 0), (3, 0), (3, 3), (0, 3)], L_SHAPE)

    def test_rings_meet(self):
        assert rings_meet(square(0, 0, 4), square(2, 2, 4))     # crossing
        assert rings_meet(square(0, 0, 4), square(4, 0, 4))     # touching
        assert rings_meet(square(0, 0, 8), square(2, 2, 2))     # nested
        assert not rings_meet(square(0, 0, 4), square(5, 5, 2))

    # ------------------------------------------------------------- overlap

    def test_overlapping_and_disjoint_boxes(self):
        assert polygons_overlap(GridPolygon(square(0, 0, 4)), GridPolygon(square(2, 2, 4)))
        assert not polygons_overlap(GridPolygon(square(0, 0, 4)), GridPolygon(square(9, 9, 4)))

    def test_touching_is_not_overlapping(self):
        assert not polygons_overlap(GridPolygon(square(0, 0, 4)), GridPolygon(square(4, 0, 4)))
        assert not polygons_overlap(GridPolygon(square(0, 0, 4)), GridPolygon(square(4, 4, 4)))

    def test_containment_counts(self):
        assert polygons_overlap(GridPolygon(square(0, 0, 8)), GridPolygon(square(2, 2, 2)))

    def test_identical_polygons_overlap(self):
        # Every vertex and every edge midpoint of each lies exactly ON the
        # other, so no sampled point is ever strictly inside. This is what the
        # vertical decomposition is for.
        assert polygons_overlap(GridPolygon(square(0, 0, 4)), GridPolygon(square(0, 0, 4)))
        assert polygons_overlap(
            GridPolygon(square(0, 0, 8), [square(2, 2, 4)]),
            GridPolygon(square(0, 0, 8), [square(2, 2, 4)]))

    def test_a_hole_is_not_part_of_the_polygon(self):
        donut = GridPolygon(square(0, 0, 8), [square(2, 2, 4)])
        assert not polygons_overlap(donut, GridPolygon(square(3, 3, 2)))
        assert polygons_overlap(donut, GridPolygon(square(1, 3, 4)))

    def test_a_shape_filling_a_hole_exactly(self):
        donut = GridPolygon(square(0, 0, 8), [square(2, 2, 4)])
        assert not polygons_overlap(donut, GridPolygon(square(2, 2, 4)))

    def test_coincident_boundary_with_material_beyond_it(self):
        # From the shapely fuzz. The right-hand strip of the box is outside the
        # donut's hole and inside its material, but the two outlines share the
        # whole lower edge and both upper corners, so vertex-and-midpoint
        # sampling reported no overlap here.
        donut = GridPolygon([(2, 0), (10, 0), (10, 8), (2, 8)],
                            [[(6, 2), (9, 2), (9, 5), (6, 5)]])
        assert polygons_overlap(donut, GridPolygon([(7, 2), (10, 2), (10, 5), (7, 5)]))

    def test_an_l_shape_and_its_notch(self):
        assert not polygons_overlap(GridPolygon(L_SHAPE), GridPolygon(square(1, 1, 3)))
        assert polygons_overlap(GridPolygon(L_SHAPE),
                                GridPolygon([(0, 0), (3, 0), (3, 1), (0, 1)]))

    def test_a_sliver_of_shared_area(self):
        # One grid unit of overlap is an overlap.
        assert polygons_overlap(GridPolygon(square(0, 0, 4)),
                                GridPolygon([(3, 3), (9, 3), (9, 9), (3, 9)]))

    def test_dense_reference_pour_and_antipad_with_coincident_copper_edge(self):
        # A bounding-box overlap with a large pour is common on real boards.
        # The pad inside an antipad touches its upper edge without shorting;
        # moving it one DBU through the edge creates positive overlap.
        holes = [square(5 + x * 12, 5 + y * 12, 8) for x in range(12) for y in range(8)]
        plane = GridPolygon(square(0, 0, 160), holes)
        assert not polygons_overlap(plane, GridPolygon(square(67, 45, 4)))
        assert polygons_overlap(plane, GridPolygon(square(67, 46, 4)))

    def test_crossing_between_integer_columns_at_large_grid_offset(self):
        # Two thin strips cross far from the midpoint of their common X span.
        # Translating above binary64's integer precision must preserve the result.
        start = 2 ** 60
        diagonal = GridPolygon([(start, 0), (start + 100, 100), (start + 100, 101), (start, 1)])
        horizontal = GridPolygon([(start, 22), (start + 100, 22), (start + 100, 23), (start, 23)])
        assert polygons_overlap(diagonal, horizontal)

    def test_overlap_is_symmetric(self):
        pairs = (
            (GridPolygon(square(0, 0, 4)), GridPolygon(square(2, 2, 4))),
            (GridPolygon(square(0, 0, 4)), GridPolygon(square(4, 0, 4))),
            (GridPolygon(square(0, 0, 8), [square(2, 2, 4)]), GridPolygon(square(3, 3, 2))),
            (GridPolygon(L_SHAPE), GridPolygon(square(1, 1, 3))),
        )
        for first, second in pairs:
            with self.subTest(first=first.outer, second=second.outer):
                assert polygons_overlap(first, second) == polygons_overlap(second, first)

    # ------------------------------------------------------------- contact

    def test_polygons_meet_where_they_overlap_or_touch(self):
        box = GridPolygon(square(0, 0, 4))
        assert polygons_meet(box, GridPolygon(square(2, 2, 4)))
        assert polygons_meet(box, GridPolygon(square(4, 0, 4)))              # along an edge
        assert polygons_meet(box, GridPolygon(square(4, 4, 4)))              # at a corner
        assert polygons_meet(GridPolygon(square(0, 0, 8)), GridPolygon(square(2, 2, 2)))  # nested
        assert not polygons_meet(box, GridPolygon(square(5, 0, 4)))

    def test_a_corner_on_a_sloped_edge_meets_it_and_a_grid_unit_off_does_not(self):
        # The edge from (0, 7) to (2940, 0) passes (420, 6) and (421, 5.9976)
        trace = GridPolygon([(0, 0), (2940, 0), (0, 7)])
        assert polygons_meet(trace, GridPolygon([(420, 6), (620, 6), (620, 7), (420, 7)]))
        assert not polygons_meet(trace, GridPolygon([(421, 6), (620, 6), (620, 7), (421, 7)]))

    def test_holes_separate_unless_their_boundary_is_touched(self):
        donut = GridPolygon(square(0, 0, 8), [square(2, 2, 4)])
        assert not polygons_meet(donut, GridPolygon(square(3, 3, 2)))
        assert polygons_meet(donut, GridPolygon(square(2, 3, 2)))
        assert polygons_meet(GridPolygon(square(3, 3, 2)), GridPolygon(square(0, 0, 8)))

    # ------------------------------------------------------------- coverage

    def test_covers_that_overlap_or_abut_cover_without_a_gap(self):
        box = GridPolygon(square(0, 0, 8))
        assert polygon_covered(box, [box])
        assert polygon_covered(box, [GridPolygon([(0, 0), (5, 0), (5, 8), (0, 8)]),
                                     GridPolygon([(3, 0), (8, 0), (8, 8), (3, 8)])])
        # Abutting along a sloped edge leaves a gap of zero width
        assert polygon_covered(box, [GridPolygon([(0, 0), (8, 0), (0, 8)]),
                                     GridPolygon([(8, 0), (8, 8), (0, 8)])])

    def test_a_gap_or_mere_contact_leaves_area_uncovered(self):
        box = GridPolygon(square(0, 0, 8))
        assert not polygon_covered(box, [])
        assert not polygon_covered(box, [GridPolygon([(0, 0), (4, 0), (4, 8), (0, 8)]),
                                         GridPolygon([(5, 0), (8, 0), (8, 8), (5, 8)])])
        assert not polygon_covered(box, [GridPolygon(square(8, 0, 8)), GridPolygon(square(8, 8, 8))])

    def test_a_gap_that_closes_where_covers_cross_between_vertices(self):
        # The covers' edges cross at x = 2.5, with no vertex in between: a gap
        # left of it, an overlap right of it. The middle of x = 0…10 sees only the overlap.
        below = GridPolygon([(0, 0), (10, 0), (10, 6), (0, 4)])
        above = GridPolygon([(0, 5), (10, 3), (10, 10), (0, 10)])
        assert not polygon_covered(GridPolygon(square(0, 0, 10)), [below, above])
        assert polygon_covered(GridPolygon([(3, 0), (10, 0), (10, 10), (3, 10)]), [below, above])

    def test_a_sliver_narrower_than_a_grid_unit(self):
        # The cover's sloped edge passes the box's upper right corner (429, 6) at y = 5.999:
        # a positive area that no grid polygon can hold. At x = 428, it passes above.
        cover = GridPolygon([(0, 0), (3000, 0), (0, 7)])
        assert not polygon_covered(GridPolygon([(0, 0), (429, 0), (429, 6), (0, 6)]), [cover])
        assert polygon_covered(GridPolygon([(0, 0), (428, 0), (428, 6), (0, 6)]), [cover])

    def test_holes_are_neither_material_nor_cover(self):
        donut = GridPolygon(square(0, 0, 8), [square(2, 2, 4)])
        assert polygon_covered(donut, [donut])
        assert polygon_covered(donut, [GridPolygon(square(0, 0, 8))])
        assert not polygon_covered(GridPolygon(square(3, 3, 2)), [donut])
        assert not polygon_covered(GridPolygon(square(0, 0, 8)), [donut])

    # ----------------------------------------------------------- enclosure

    def test_enclosed_only_with_clearance_on_every_side(self):
        # Touching what the cover leaves free, along an edge or at a corner, is no enclosure
        cover = GridPolygon(square(0, 0, 8))
        assert polygon_enclosed(GridPolygon(square(1, 1, 6)), [cover])
        for x, y, size in ((0, 1, 6), (2, 1, 6), (1, 0, 6), (1, 2, 6), (0, 0, 2), (6, 6, 2), (0, 0, 8), (7, 7, 2)):
            with self.subTest(x=x, y=y, size=size):
                assert not polygon_enclosed(GridPolygon(square(x, y, size)), [cover])
        assert not polygon_enclosed(cover, [])

    def test_enclosed_by_covers_that_overlap_or_abut(self):
        # Neither cover holds the box alone. Their common edge belongs to the interior of the union, also a sloped one
        box = GridPolygon(square(3, 3, 2))
        assert polygon_enclosed(box, [GridPolygon([(0, 0), (4, 0), (4, 8), (0, 8)]),
                                      GridPolygon([(4, 0), (8, 0), (8, 8), (4, 8)])])
        assert polygon_enclosed(box, [GridPolygon([(0, 0), (8, 0), (0, 8)]), GridPolygon([(8, 0), (8, 8), (0, 8)])])
        assert not polygon_enclosed(box, [GridPolygon([(0, 0), (4, 0), (4, 8), (0, 8)]),
                                          GridPolygon([(5, 0), (8, 0), (8, 8), (5, 8)])])

    def test_a_corner_of_what_covers_leave_free_touches(self):
        # The covers leave free a square whose corner (4, 4) lies on the box's edge, or a grid unit off it.
        # The triangle covers only reach that point with their tips
        around = [GridPolygon([(0, 0), (8, 0), (8, 4), (0, 4)]), GridPolygon([(0, 4), (4, 4), (4, 8), (0, 8)])]
        assert not polygon_enclosed(GridPolygon([(1, 1), (7, 1), (4, 4)]), around)
        assert not polygon_enclosed(GridPolygon([(2, 2), (4, 2), (4, 6), (2, 6)]), around)
        assert polygon_enclosed(GridPolygon([(2, 2), (3, 2), (3, 6), (2, 6)]), around)

        # Free wedges left and right of (4, 4) close there: nothing of them lies inside a column through the point
        tips = [GridPolygon([(0, 0), (8, 0), (4, 4)]), GridPolygon([(0, 8), (4, 4), (8, 8)])]
        assert not polygon_enclosed(GridPolygon([(4, 1), (5, 2), (4, 4), (3, 2)]), tips)

    def test_a_hole_of_a_cover_is_free_unless_another_covers_it(self):
        donut = GridPolygon(square(0, 0, 9), [square(3, 3, 3)])
        assert not polygon_enclosed(GridPolygon(square(4, 4, 1)), [donut])
        assert not polygon_enclosed(GridPolygon(square(1, 1, 2)), [donut])
        assert polygon_enclosed(GridPolygon(square(4, 4, 1)), [donut, GridPolygon(square(3, 3, 3))])
        # A ring around the hole stays clear of it, unless its own hole is as small
        assert polygon_enclosed(GridPolygon(square(1, 1, 7), [square(2, 2, 5)]), [donut])
        assert not polygon_enclosed(GridPolygon(square(1, 1, 7), [square(3, 3, 3)]), [donut])

    def test_enclosed_below_a_slope_by_less_than_a_grid_unit(self):
        # The slope passes x = 420 at y = 6 and x = 419 at y = 6.0024
        cover = GridPolygon([(0, 0), (2940, 0), (0, 7)])
        assert polygon_enclosed(GridPolygon([(1, 1), (419, 1), (419, 6), (1, 6)]), [cover])
        assert not polygon_enclosed(GridPolygon([(1, 1), (420, 1), (420, 6), (1, 6)]), [cover])

    # ---------------------------------------------------------- difference

    def test_difference_area_counts_each_point_once(self):
        window = GridPolygon(square(0, 0, 10))
        a, b = GridPolygon(square(1, 1, 4)), GridPolygon(square(3, 1, 4))
        assert difference_area([a], [a], window) == 0
        assert difference_area([a], [], window) == difference_area([], [a], window) == 16
        assert difference_area([a], [b], window) == 16           # 2 × 4 on both sides
        assert difference_area([a, b], [a], window) == 8         # what the overlap of a group adds counts once
        assert difference_area([a, b], [GridPolygon([(1, 1), (7, 1), (7, 5), (1, 5)])], window) == 0

    def test_difference_area_ends_at_the_window(self):
        window = GridPolygon(square(0, 0, 10))
        assert difference_area([GridPolygon(square(8, 8, 4))], [], window) == 4
        assert difference_area([GridPolygon(square(20, 0, 4))], [], window) == 0
        # The slope from (0, 5) to (20, -5) leaves the window at x = 10: a triangle of 10 × 5 / 2
        assert difference_area([GridPolygon([(0, 0), (0, 5), (20, -5)])], [], window) == 25

    def test_difference_area_of_slopes_that_cross_between_grid_points(self):
        # Both triangles share the edge below, and their slopes cross at x = 20 / 7: each has a part of its own
        window = GridPolygon(square(0, 0, 10))
        steep, flat = GridPolygon([(0, 0), (4, 0), (0, 5)]), GridPolygon([(0, 0), (10, 0), (0, 2)])
        cross = Fraction(3) / (Fraction(5, 4) - Fraction(1, 5))
        above = 3 * cross / 2
        shared = Fraction(10) - above
        assert cross == Fraction(20, 7)
        assert difference_area([steep], [flat], window) == above + (10 - shared)


def polygon_message(outer, *holes) -> Polygon2D:
    message = Polygon2D()
    message.outer.points.extend(Point2D(x=x, y=y) for x, y in outer)
    for hole in holes:
        message.holes.add().points.extend(Point2D(x=x, y=y) for x, y in hole)
    return message


@allure.parent_suite("Unit Tests")
@allure.tag("Geometry")
class GridPolygonOfMessageTest(unittest.TestCase):
    def test_keeps_the_points_of_each_ring_in_order(self):
        # Neither winding nor the first point is normalized: a counterclockwise hull that starts at its upper right
        # corner, a clockwise hole and a hole with a slanted edge keep their points as the message has them
        outer = ((10, 10), (0, 10), (0, 0), (10, 0))
        holes = (((2, 2), (2, 4), (4, 4), (4, 2)), ((6, 6), (8, 6), (8, 7)))
        assert GridPolygon.of_message(polygon_message(outer, *holes)) == GridPolygon(outer, holes)

    def test_without_holes(self):
        assert GridPolygon.of_message(polygon_message(UNIT)) == GridPolygon(tuple(UNIT), ())

    def test_takes_the_whole_range_of_the_message_coordinates(self):
        # Point2D has 64 bits, beyond the 32 bits of KLayout's integer coordinates
        outer = ((-2 ** 63, -2 ** 63), (2 ** 63 - 1, -2 ** 63), (2 ** 63 - 1, 2 ** 63 - 1))
        assert GridPolygon.of_message(polygon_message(outer)).outer == outer

    def test_checks_nothing(self):
        # The validator reports broken rings itself, e.g. one of two points
        polygon = GridPolygon.of_message(polygon_message(((0, 0), (1, 1)), ()))
        assert polygon == GridPolygon(((0, 0), (1, 1)), ((),))


# NOTE: the capacitances clipped at exclusion markers keep these parts for their placement on the resistor networks.
#       Their end points round to the grid, half a grid step to the even grid point (Python's round), which another
#       implementation has to match to place the capacitances on the same nodes
@allure.parent_suite("Unit Tests")
@allure.tag("Geometry")
@pytest.mark.parametrize('segment, interval, part', [
    # the whole segment, and an empty part at either end
    (GridSegment(0, 0, 1000, 2000), (0.0, 1.0), GridSegment(0, 0, 1000, 2000)),
    (GridSegment(0, 0, 1000, 2000), (0.0, 0.0), GridSegment(0, 0, 0, 0)),
    (GridSegment(0, 0, 1000, 2000), (1.0, 1.0), GridSegment(1000, 2000, 1000, 2000)),
    # on the grid, along a diagonal, also against the axes: the parameter goes from the first point
    (GridSegment(0, 0, 1000, 2000), (0.25, 0.5), GridSegment(250, 500, 500, 1000)),
    (GridSegment(1000, 2000, 0, 0), (0.25, 0.5), GridSegment(750, 1500, 500, 1000)),
    # just below and just above half a grid step (1.4, 1.6)
    (GridSegment(0, 0, 1000, 0), (0.0014, 0.0016), GridSegment(1, 0, 2, 0)),
    # at half a grid step (0.5, 1.5, 2.5, 3.5), also below zero
    (GridSegment(0, 0, 4, 0), (0.125, 0.375), GridSegment(0, 0, 2, 0)),
    (GridSegment(0, 0, 4, 0), (0.625, 0.875), GridSegment(2, 0, 4, 0)),
    (GridSegment(0, 0, -4, 0), (0.375, 0.625), GridSegment(-2, 0, -2, 0)),
    # across the whole range of KLayout's coordinates, whose length is still exact in floating point
    (GridSegment(-2 ** 31, 0, 2 ** 31 - 1, 0), (0.5, 1.0), GridSegment(0, 0, 2 ** 31 - 1, 0)),
    # a point stays one
    (GridSegment(5, -5, 5, -5), (0.25, 0.75), GridSegment(5, -5, 5, -5)),
])
def test_part_of_segment(segment: GridSegment, interval, part: GridSegment):
    assert segment.part(interval) == part
