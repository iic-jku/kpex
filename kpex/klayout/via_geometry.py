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


# Start with a quarter DBU so the native node box rounds back to its
# original coordinates. Thin ears can require a smaller inward step.
INTERIOR_CONTACT_SCALE: Final[int] = 4


def _has_oblique_edge(polygon: kdb.Polygon) -> bool:
    """An edge other than horizontal, vertical or 45 degrees."""
    return not polygon.is_rectilinear() and any(
        edge.dx() and edge.dy() and abs(edge.dx()) != abs(edge.dy()) for edge in polygon.each_edge())


def _simple_via_pieces(polygon: kdb.Polygon) -> Iterable[kdb.Polygon]:
    """Clip ears between existing vertices until the remaining hull is convex."""
    while not polygon.is_convex():
        points = list(polygon.each_point_hull())
        for i, tip in enumerate(points):
            before, after = points[i - 1], points[(i + 1) % len(points)]
            # KLayout hulls run clockwise. An ear turns right and contains
            # no other vertex, even on the proposed diagonal.
            if kdb.Edge(before, tip).side_of(after) >= 0:
                continue
            ear = kdb.Polygon([before, tip, after])
            if any(ear.inside(p) for p in points if p not in (before, tip, after)):
                continue
            yield ear
            del points[i]
            polygon = kdb.Polygon(points)
            break
        else:
            raise RuntimeError(f'Cannot find an interior diagonal for via at {polygon.bbox()}')
    yield polygon


def _via_pieces_with_holes(polygon: kdb.Polygon) -> Iterable[kdb.Polygon]:
    """Keep hole boundaries intact without inserting cut lines on the layout grid."""
    # The triangulator may insert collinear vertices on an edge. Compress in
    # floating point first, as rounding them to the DBU grid bends that edge.
    # Use local coordinates so that collinearity is independent of layout translation.
    origin = polygon.bbox().center() - kdb.Point()
    local = polygon.to_dtype(1.0).moved(-origin.to_dtype(1.0))
    for piece in local.hm_decomposition(with_segments=False):
        piece.compress(True)
        yield piece.to_itype(1.0).moved(origin)


def _diagonal_partition(polygon: kdb.Polygon) -> kdb.Region:
    """Cut along diagonals between vertices without rounding intersections on sloping edges."""
    pieces = kdb.Region()
    pieces.merged_semantics = False
    # Minimum coherence separates point contacts even where a straight
    # edge hides one visit to the shared vertex. Native decomposition can
    # otherwise fail or exhaust memory on that non-simple contour.
    outline = kdb.Region(polygon.downcast())
    for part in outline.merged(True, 0).each():
        cuts = _via_pieces_with_holes(part) if part.holes() else _simple_via_pieces(part)
        for cut in cuts:
            pieces.insert(cut)
    if (sum(piece.area2() for piece in pieces.each()) != polygon.area2()
            or not (pieces ^ outline).is_empty()):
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
        box = polygon.bbox()
        if _edge_through_center(polygon) is not None:
            scale = max(scale, INTERIOR_CONTACT_SCALE)
            # Clipping an ear can leave a triangle narrower than a quarter
            # DBU. Only refine while a single grid step would cross it.
            while _contact_on_grid(polygon.transformed(via_grid_transform(box, scale)), 1) is None:
                scale *= 2
        elif scale == 1 and ((box.left + box.right) % 2 or (box.bottom + box.top) % 2 or polygon.area2() % 2):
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


def _contact_on_grid(polygon: kdb.Polygon, step_size: int) -> Optional[kdb.Point]:
    """Try a strictly interior step from a boundary centre on the refined grid."""
    center = polygon.bbox().center()
    edge = _edge_through_center(polygon)
    if edge is None:
        return center
    # The hull runs clockwise. Try the dominant inward normal component first.
    x = kdb.Vector(1 if edge.dy() > 0 else -1, 0)
    y = kdb.Vector(0, -1 if edge.dx() > 0 else 1)
    for step in ((x, y, x + y) if abs(edge.dy()) >= abs(edge.dx()) else (y, x, x + y)):
        point = center + step * step_size
        if all(e.side_of(point) < 0 for e in polygon.each_edge()):
            return point
    return None


def via_contact(polygon: kdb.Polygon, scale: int) -> kdb.Point:
    """Place a contact on a convex cut in refined grid units.

    Square counting can miss a conductor on a sloping boundary. Try the
    same physical steps for each cut, even when another via on the net
    requires a finer grid than the one used for exclusion classification.
    """
    step_size = max(1, scale // INTERIOR_CONTACT_SCALE)
    while step_size:
        point = _contact_on_grid(polygon, step_size)
        if point is not None:
            return point
        step_size //= 2
    raise RuntimeError(f'Cannot place an interior via contact at {polygon.bbox()}')
