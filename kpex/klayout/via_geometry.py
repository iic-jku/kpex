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


def partition_via_cuts(shapes: kdb.Region) -> kdb.Region:
    """Disjoint convex cuts shared by exclusion ownership and resistance extraction.

    Keep an existing partition: merging it after classifying a block can move its
    connection points. The resistance adapter and exclusion classification use
    a half-DBU grid when centres or areas cannot be represented on this grid.
    """
    source = shapes.merged() if shapes.merged_semantics else shapes
    pieces = source.decompose_convex_to_region()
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
