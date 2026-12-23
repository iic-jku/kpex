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
"""Build explicit ground openings without changing vertical or net ownership."""
from __future__ import annotations
from typing import Any, Iterable
import klayout.db as kdb


from .native_coordinates import (
    NATIVE_COORDINATE_MIN,
    NATIVE_COORDINATE_MAX,
    is_supported_native_coordinate,
)
from .planar_geometry import region_enclosed
from ..plugin_api.v1.pex25d_scene_tools import GroundGeometryError


def ground_openings(ground: Any) -> kdb.Region:
    """The cutouts as drawn, which may overlap: merging them would round where their edges cross between grid points."""
    openings = kdb.Region()
    insert_polygons(openings, (cutout.polygon for cutout in ground.cutouts))
    return openings


def retained_ground_region(ground: Any, field: kdb.Region) -> kdb.Region:
    openings = ground_openings(ground)
    if field.is_empty():
        return field.dup()
    bounds = field.bbox()
    for coordinate in (bounds.left, bounds.bottom, bounds.right, bounds.top):
        check_native_ground_coordinate(coordinate)
    return field - openings.merged()


def region_of(conductor_region: Any) -> kdb.Region:
    """Build a region from one conductor's shapes on one layer, in grid units."""
    region = kdb.Region()
    for box in conductor_region.boxes:
        for point in (box.lower_left, box.upper_right):
            check_native_ground_coordinate(point.x)
            check_native_ground_coordinate(point.y)
        region.insert(kdb.Box(box.lower_left.x, box.lower_left.y,
                              box.upper_right.x, box.upper_right.y))
    insert_polygons(region, conductor_region.polygons)
    return region


def insert_polygons(region: kdb.Region, polygons: Iterable[Any]):
    """Insert grid polygons, preserving every hole and checking native coordinates."""
    for polygon in polygons:
        for ring in (polygon.outer, *polygon.holes):
            for point in ring.points:
                check_native_ground_coordinate(point.x)
                check_native_ground_coordinate(point.y)
        shape = kdb.Polygon([kdb.Point(p.x, p.y) for p in polygon.outer.points])
        for hole in polygon.holes:
            shape.insert_hole([kdb.Point(p.x, p.y) for p in hole.points])
        region.insert(shape)


def region_touches_ground(openings: kdb.Region, conductor_region: Any) -> bool:
    """
    :return: whether the conductor's shapes share a point with the ground plane that the openings (see ground_openings)
             leave, decided on both as drawn: the ground on the grid can miss a contact, or have one that is none
    """
    return not region_enclosed(region_of(conductor_region), openings)


def check_native_ground_coordinate(value: int):
    if not NATIVE_COORDINATE_MIN <= value <= NATIVE_COORDINATE_MAX:
        raise GroundGeometryError("Ground geometry exceeds the native signed 32-bit grid")
    # Both endpoints fail native interaction, and MAX can hang subtraction:
    # https://github.com/KLayout/klayout/issues/2552
    if not is_supported_native_coordinate(value):
        raise GroundGeometryError(
            f"Ground geometry reaches unsupported native coordinate endpoint {value}")
