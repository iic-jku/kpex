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
Which shapes of a layer stack see each other from layer to layer, in integer grid units, without KLayout

At each point, a shape sees only the next shape above it, whatever its net, as that one shields the shapes further
above. So one sweep over the rectangles of all layers finds every pair of shapes that see each other. The layout is
halved until few rectangles are left in a part, as the time of a sweep grows faster than their number.
"""

from __future__ import annotations

from bisect import insort
from collections import defaultdict
from typing import Dict, Iterable, Iterator, List, NamedTuple, Optional, Sequence, Tuple

from ...common.planar_geometry import GridRectangle

# NOTE: with half or twice as many, the sweeps of large layouts take about as long
MAX_RECTANGLES_PER_SWEEP = 64

ShapePair = Tuple[int, int]  # the indexes of a shape and of the one above it


class StackedShape(NamedTuple):
    layer_index: int  # from the bottom of the stack
    rectangles: Sequence[GridRectangle]  # that make up the shape, without overlapping


class _Rectangle(NamedTuple):
    left: int
    bottom: int
    right: int
    top: int
    shape_index: int


def visible_overlaps(shapes: Sequence[StackedShape]) -> Iterator[Tuple[ShapePair, GridRectangle]]:
    """
    :param shapes: in the order of their layers. Of shapes that overlap on a layer, the first one is seen from below
    :return: the overlaps of two shapes with none between them, in rectangles that don't overlap for a pair,
             in the same order for the same shapes
    """
    layer_indexes = [shape.layer_index for shape in shapes]
    if layer_indexes != sorted(layer_indexes):
        raise ValueError("The shapes must be in the order of their layers")
    rectangles = [_Rectangle(*rectangle, shape_index)
                  for shape_index, shape in enumerate(shapes) for rectangle in shape.rectangles]
    for part in _parts(rectangles):
        yield from _sweep(part, layer_indexes)


def overlap_areas(shapes: Sequence[StackedShape]) -> Dict[ShapePair, int]:
    """
    :return: the area of each pair of shapes that see each other (see visible_overlaps), by their indexes
    """
    areas: Dict[ShapePair, int] = defaultdict(int)
    for pair, (left, bottom, right, top) in visible_overlaps(shapes):
        areas[pair] += (right - left) * (top - bottom)
    return areas


def overlap_rectangles(shapes: Sequence[StackedShape]) -> Dict[ShapePair, List[GridRectangle]]:
    """
    :return: the rectangles of each pair of shapes that see each other (see visible_overlaps), by their indexes
    """
    rectangles: Dict[ShapePair, List[GridRectangle]] = defaultdict(list)
    for pair, rectangle in visible_overlaps(shapes):
        rectangles[pair].append(rectangle)
    return rectangles


def _parts(rectangles: List[_Rectangle]) -> Iterator[List[_Rectangle]]:
    """
    The rectangles in parts of the layout, cut at their borders
    """
    pending = [rectangles]
    while pending:
        part = pending.pop()
        halves = _halves(part) if len(part) > MAX_RECTANGLES_PER_SWEEP else None
        if halves is None:
            yield part
        else:
            pending += reversed(halves)


def _halves(rectangles: List[_Rectangle]) -> Optional[Tuple[List[_Rectangle], List[_Rectangle]]]:
    """
    The rectangles on both sides of the vertical or the horizontal line that cuts fewer of them, None if each line
    cuts too many. In a layout with few layers that takes few rectangles: of those that both lines cut, only one
    per layer is where the lines cross
    """
    x = _median(coordinate for r in rectangles for coordinate in (r.left, r.right))
    y = _median(coordinate for r in rectangles for coordinate in (r.bottom, r.top))
    cut_by_x = sum(r.left < x < r.right for r in rectangles)
    cut_by_y = sum(r.bottom < y < r.top for r in rectangles)
    if cut_by_x <= cut_by_y:
        halves = ([r if r.right <= x else r._replace(right=x) for r in rectangles if r.left < x],
                  [r if r.left >= x else r._replace(left=x) for r in rectangles if r.right > x])
    else:
        halves = ([r if r.top <= y else r._replace(top=y) for r in rectangles if r.bottom < y],
                  [r if r.bottom >= y else r._replace(bottom=y) for r in rectangles if r.top > y])
    return halves if 5 * max(map(len, halves)) <= 4 * len(rectangles) else None


def _median(coordinates: Iterable[int]) -> int:
    ordered = sorted(coordinates)
    return ordered[len(ordered) // 2]


def _sweep(rectangles: List[_Rectangle], layer_indexes: Sequence[int]) -> Iterator[Tuple[ShapePair, GridRectangle]]:
    """
    One sweep along x, and within each strip between two borders one along y
    """
    ordered = sorted(rectangles)
    borders = sorted({x for r in ordered for x in (r.left, r.right)})
    active: List[_Rectangle] = []
    count = 0
    for left, right in zip(borders, borders[1:]):
        active = [r for r in active if r.right > left]
        while count < len(ordered) and ordered[count].left == left:
            active.append(ordered[count])
            count += 1
        # NOTE: at the same y, the ends of rectangles come before the beginnings
        events = [(r.bottom, 1, r.shape_index) for r in active]
        events += [(r.top, 0, r.shape_index) for r in active]
        events.sort()
        stack: List[int] = []  # the shapes at y from the bottom, by their index
        bottom = 0
        for y, begins, shape_index in events:
            if y > bottom and len(stack) > 1:
                rectangle = GridRectangle(left, bottom, right, y)
                for pair in _neighbors(stack, layer_indexes):
                    yield pair, rectangle
            bottom = y
            if begins:
                insort(stack, shape_index)
            else:
                stack.remove(shape_index)


def _neighbors(stack: Sequence[int], layer_indexes: Sequence[int]) -> Iterator[ShapePair]:
    """
    Each shape of the stack with the first one on the next layer that has any
    """
    above = None
    first = stack[-1]
    for shape_index in reversed(stack):
        if layer_indexes[shape_index] != layer_indexes[first]:
            above = first
        first = shape_index
        if above is not None:
            yield shape_index, above
