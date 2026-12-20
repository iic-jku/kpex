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
KLayout's integer geometry as planar grid values (see kpex.common.planar_geometry), and back

The points keep their order, so a round trip gives the same polygons, which the operations of KLayout
on them, and the floating-point calculations of the models, need to give the same results.
"""

from typing import List

import klayout.db as kdb

from ..common.planar_geometry import GridArea, GridPolygon, GridSegment, Ring, polygon_covered, polygons_overlap
from .extraction_geometry import exact_polygon


def grid_segment(edge: kdb.Edge) -> GridSegment:
    return GridSegment(edge.x1, edge.y1, edge.x2, edge.y2)


def klayout_edge(segment: GridSegment) -> kdb.Edge:
    return kdb.Edge(segment.x1, segment.y1, segment.x2, segment.y2)


def grid_polygon(polygon: kdb.Polygon) -> GridPolygon:
    return GridPolygon(tuple((point.x, point.y) for point in polygon.each_point_hull()),
                       tuple(tuple((point.x, point.y) for point in polygon.each_point_hole(hole))
                             for hole in range(polygon.holes())))


def grid_area(region: kdb.Region) -> GridArea:
    """
    :return: the polygons of the region as they are, without merging them
    """
    return tuple(grid_polygon(polygon) for polygon in region.each())


def klayout_polygon(polygon: GridPolygon) -> kdb.Polygon:
    def points(ring: Ring) -> List[kdb.Point]:
        return [kdb.Point(x, y) for x, y in ring]

    return exact_polygon(points(polygon.outer), (points(hole) for hole in polygon.holes))


def klayout_region(area: GridArea) -> kdb.Region:
    region = kdb.Region()
    for polygon in area:
        region.insert(klayout_polygon(polygon))
    return region


# NOTE: KLayout's booleans round where edges cross between grid points, so their result
#       can lose an overlap or a gap narrower than a grid unit, or leave one that is none.
#       These decide on the polygons as they are.

def regions_overlap(first: kdb.Region, second: kdb.Region) -> bool:
    """
    :return: whether a polygon of one region shares positive area with one of the other
    """
    others = [(polygon.bbox(), polygon) for polygon in second.each()]
    for polygon in first.each():
        box = polygon.bbox()
        nearby = [other for other_box, other in others if other_box.overlaps(box)]
        if nearby:
            exact = grid_polygon(polygon)
            if any(polygons_overlap(exact, grid_polygon(other)) for other in nearby):
                return True
    return False


def region_covered(region: kdb.Region, covers: kdb.Region) -> bool:
    """
    :return: whether the polygons of the covers, which may overlap one another, leave no positive area of the region
    """
    others = [(polygon.bbox(), polygon) for polygon in covers.each()]
    for polygon in region.each():
        box = polygon.bbox()
        nearby = [grid_polygon(other) for other_box, other in others if other_box.overlaps(box)]
        if not polygon_covered(grid_polygon(polygon), nearby):
            return False
    return True
