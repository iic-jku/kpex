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

from typing import Dict, Iterator, List, Tuple

import klayout.db as kdb

from ..common.planar_geometry import (
    GridArea, GridPolygon, GridRectangle, GridSegment, Ring, polygon_covered, polygons_meet, polygons_overlap,
)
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


def grid_rectangles(polygon: kdb.Polygon) -> List[GridRectangle]:
    """
    :param polygon: rectilinear
    :return: rectangles that make up the polygon without overlapping
    """
    if not polygon.is_rectilinear():
        raise ValueError(f"The polygon isn't rectilinear: {polygon}")
    boxes = [polygon.bbox()] if polygon.is_box() else [part.bbox() for part in polygon.decompose_trapezoids()]
    return [GridRectangle(box.left, box.bottom, box.right, box.top) for box in boxes]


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
    a, b = _Polygons(first), _Polygons(second)
    return any(polygons_overlap(a.grid(i), b.grid(j)) for i, j in _touching_pairs(a, b))


def regions_meet(first: kdb.Region, second: kdb.Region) -> bool:
    """
    :return: whether a polygon of one region shares a point with one of the other, touching included
    """
    a, b = _Polygons(first), _Polygons(second)
    return any(polygons_meet(a.grid(i), b.grid(j)) for i, j in _touching_pairs(a, b))


def region_covered(region: kdb.Region, covers: kdb.Region) -> bool:
    """
    :return: whether the polygons of the covers, which may overlap one another, leave no positive area of the region
    """
    a, b = _Polygons(region), _Polygons(covers)
    nearby: List[List[int]] = [[] for _ in a.boxes]
    for i, j in _touching_pairs(a, b):
        nearby[i].append(j)
    return all(polygon_covered(a.grid(i), [b.grid(j) for j in near]) for i, near in enumerate(nearby))


class _Polygons:
    """The polygons of a region as they are, and their grid values once needed."""

    def __init__(self, region: kdb.Region):
        self.polygons = list(region.each())
        self.boxes = [polygon.bbox() for polygon in self.polygons]
        self.grids: Dict[int, GridPolygon] = {}

    def grid(self, index: int) -> GridPolygon:
        if index not in self.grids:
            self.grids[index] = grid_polygon(self.polygons[index])
        return self.grids[index]


def _touching_pairs(first: _Polygons, second: _Polygons) -> Iterator[Tuple[int, int]]:
    """The indices of the polygons of both whose bounding boxes touch, swept along x."""
    events = sorted([(box.left, 0, i) for i, box in enumerate(first.boxes)]
                    + [(box.left, 1, j) for j, box in enumerate(second.boxes)])
    sides = (first.boxes, second.boxes)
    active: Tuple[List[int], List[int]] = ([], [])
    for left, side, index in events:
        other = 1 - side
        active[other][:] = [k for k in active[other] if sides[other][k].right >= left]
        box = sides[side][index]
        for k in active[other]:
            if box.touches(sides[other][k]):
                yield (index, k) if side == 0 else (k, index)
        active[side].append(index)
