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

import klayout.db as kdb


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


def via_needs_half_grid(polygon: kdb.Polygon) -> bool:
    """Whether integer coordinates/areas would round this cut's centre or area."""
    box = polygon.bbox()
    return bool((box.left + box.right) % 2 or (box.bottom + box.top) % 2 or polygon.area2() % 2)


def half_grid_transform(bounds: kdb.Box) -> kdb.ICplxTrans:
    """Double integer coordinates without overflowing KLayout's coordinate range.

    Callers halve the physical DBU, or apply the same transform to a query mask.
    Geometry, holes and gaps are unchanged; no enlargement or snapping is used.
    """
    world = kdb.Box.world()
    if not bounds.empty() and (2 * bounds.left < world.left or 2 * bounds.bottom < world.bottom
                               or 2 * bounds.right > world.right or 2 * bounds.top > world.top):
        raise RuntimeError('Half-DBU via extraction exceeds KLayout coordinate limits; '
                           'translate the layout closer to the origin')
    return kdb.ICplxTrans(2, 0, False, 0, 0)
