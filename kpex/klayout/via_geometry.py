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

from typing import Final, Iterable, Optional

import klayout.db as kdb


# A quarter DBU places a boundary contact inside the cut while the native
# node's bounding box still rounds back to the original integer coordinates.
INTERIOR_CONTACT_SCALE: Final[int] = 4


def _has_oblique_edge(polygon: kdb.Polygon) -> bool:
    """An edge other than horizontal, vertical or 45 degrees."""
    return not polygon.is_rectilinear() and any(
        edge.dx() and edge.dy() and abs(edge.dx()) != abs(edge.dy()) for edge in polygon.each_edge())


def _diagonal_partition(polygon: kdb.Polygon) -> kdb.Region:
    """Cut along diagonals between vertices without rounding intersections on sloping edges."""
    pieces = kdb.Region()
    pieces.merged_semantics = False
    # The triangulator may insert collinear vertices on an edge. Compress in
    # floating point first, as rounding them to the DBU grid bends that edge.
    # Use local coordinates so that collinearity is independent of layout translation.
    origin = polygon.bbox().center() - kdb.Point()
    local = polygon.to_dtype(1.0).moved(-origin.to_dtype(1.0))
    for piece in local.hm_decomposition(with_segments=False):
        piece.compress(True)
        pieces.insert(piece.to_itype(1.0).moved(origin))
    if (sum(piece.area2() for piece in pieces.each()) != polygon.area2()
            or not (pieces ^ kdb.Region(polygon.downcast())).is_empty()):
        raise RuntimeError(f'Cannot preserve via footprint at {polygon.bbox()} during convex decomposition')
    return pieces


def partition_via_cuts(shapes: kdb.Region) -> kdb.Region:
    """Disjoint convex cuts shared by exclusion ownership and resistance extraction."""
    source = shapes.merged() if shapes.merged_semantics else shapes
    # The ordinary horizontal/vertical decomposition has exact intersections
    # on the integer grid for Manhattan and 45-degree edges only.
    if not any(_has_oblique_edge(p) and not p.is_convex() for p in source.non_rectilinear().each()):
        pieces = source.decompose_convex_to_region()
    else:
        pieces = kdb.Region()
        for polygon in source.each():
            if polygon.is_convex():
                pieces.insert(polygon)
            elif _has_oblique_edge(polygon):
                pieces.insert(_diagonal_partition(polygon))
            else:
                pieces.insert(kdb.Region(polygon.downcast()).decompose_convex_to_region())
    # Never re-merge a partition after classifying a block.
    pieces.merged_semantics = source.merged_semantics and pieces.count() == source.count()
    return pieces


def _edge_through_center(polygon: kdb.Polygon) -> Optional[kdb.Edge]:
    # A supporting line through the box centre of a convex cut must join
    # opposite box corners. Compare boxes to avoid rounding a half-DBU centre.
    if polygon.is_rectilinear():
        return None
    box = polygon.bbox()
    return next((edge for edge in polygon.each_edge() if edge.bbox() == box), None)


def via_grid_scale(polygons: Iterable[kdb.Polygon]) -> int:
    """Grid needed for exact areas, bounding-box centres and interior via ports."""
    scale = 1
    for polygon in polygons:
        if _edge_through_center(polygon) is not None:
            return INTERIOR_CONTACT_SCALE
        box = polygon.bbox()
        if (box.left + box.right) % 2 or (box.bottom + box.top) % 2 or polygon.area2() % 2:
            scale = 2
    return scale


def via_grid_transform(bounds: kdb.Box, scale: int) -> kdb.ICplxTrans:
    """Check all coordinates before transforming geometry or ports."""
    world = kdb.Box.world()
    if not bounds.empty() and (scale * bounds.left < world.left or scale * bounds.bottom < world.bottom
                               or scale * bounds.right > world.right or scale * bounds.top > world.top):
        raise RuntimeError('Via extraction exceeds KLayout coordinate limits on the refined grid. '
                           'Translate the layout closer to the origin')
    return kdb.ICplxTrans(scale, 0, False, 0, 0)


def via_contact(polygon: kdb.Polygon) -> kdb.Point:
    """Contact on a convex cut, in extraction grid units.

    Square counting rounds its own conductor decomposition. A port exactly
    on a sloping boundary can then miss the conductor. Move the contact a
    quarter DBU inside, keeping its location on the original DBU grid when
    rounded back. Both exclusion ownership and extraction use this point.
    """
    center = polygon.bbox().center()
    edge = _edge_through_center(polygon)
    if edge is None:
        return center
    # The hull runs clockwise. Try the dominant inward normal component first.
    x = kdb.Vector(1 if edge.dy() > 0 else -1, 0)
    y = kdb.Vector(0, -1 if edge.dx() > 0 else 1)
    for step in ((x, y, x + y) if abs(edge.dy()) >= abs(edge.dx()) else (y, x, x + y)):
        point = center + step
        if all(e.side_of(point) < 0 for e in polygon.each_edge()):
            return point
    raise RuntimeError(f'Cannot place an interior via contact at {polygon.bbox()}')
