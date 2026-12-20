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
import sys
from types import FrameType
from typing import Callable, Dict, List, Tuple

import allure
import klayout.db as kdb
import pytest

from kpex.klayout._square_counting import rectangles, shared_edges


pytestmark = allure.parent_suite("KLayout resistance extraction adapter")

Boxes = List[Tuple[int, int, int, int]]


def polygon_of(boxes: Boxes) -> kdb.Polygon:
    polygon, = kdb.Region([kdb.Box(*box) for box in boxes]).merged().each()
    return polygon


# Each shape is 150 nm wide wires, by the boxes it is made of, and the rectangles expected
SHAPES = {
    # A bend: the cuts across either arm are equally short, and both cut off the corner square
    'bend': ([(0, 0, 2000, 150), (1850, 0, 2000, 2000)],
             [(0, 0, 1850, 150), (1850, 0, 2000, 150), (1850, 150, 2000, 2000)]),
    # The cut between the two corners of the stem closes it off and keeps the bar straight,
    # even where the stem is wider than the bar, so that the cut along the bar would be shorter
    'tee': ([(0, 0, 4000, 150), (1925, 0, 2075, 2000)],
            [(0, 0, 4000, 150), (1925, 150, 2075, 2000)]),
    'wide stem': ([(0, 0, 4000, 150), (1850, 0, 2150, 2000)],
                  [(0, 0, 4000, 150), (1850, 150, 2150, 2000)]),
    'cross': ([(0, 0, 4000, 150), (1925, -1850, 2075, 2000)],
              [(0, 0, 4000, 150), (1925, -1850, 2075, 0), (1925, 150, 2075, 2000)]),
    'comb': ([(0, 0, 4000, 150), (0, 0, 150, 1000), (1000, 0, 1150, 1000), (3850, 0, 4000, 1000)],
             [(0, 0, 150, 150), (0, 150, 150, 1000), (150, 0, 3850, 150), (1000, 150, 1150, 1000),
              (3850, 0, 4000, 150), (3850, 150, 4000, 1000)]),
    'H': ([(0, 0, 150, 2000), (1850, 0, 2000, 2000), (0, 925, 2000, 1075)],
          [(0, 0, 150, 2000), (150, 925, 1850, 1075), (1850, 0, 2000, 2000)]),
    # A wider part of a wire: the cuts run across the wire, not along it to the other corner
    'pad': ([(0, 0, 2000, 150), (900, -75, 1200, 225)],
            [(0, 0, 900, 150), (900, -75, 1200, 225), (1200, 0, 2000, 150)]),
    'step': ([(0, 0, 2000, 150), (2000, 0, 4000, 300)],
             [(0, 0, 2000, 150), (2000, 0, 4000, 300)]),
    # The corners of overlapping wires do not close off a branch: each is cut across its wire
    'overlap': ([(0, 0, 2000, 150), (1000, 150, 3000, 300)],
                [(0, 0, 1000, 150), (1000, 0, 2000, 300), (2000, 150, 3000, 300)]),
    # A one-unit bump of a via enclosure
    'bump': ([(0, 0, 2000, 300), (1000, 300, 1200, 301)],
             [(0, 0, 2000, 300), (1000, 300, 1200, 301)]),
    'stairs': ([(0, 0, 1000, 150), (850, 0, 1000, 1000), (850, 850, 2000, 1000), (1850, 850, 2000, 2000)],
               [(0, 0, 850, 150), (850, 0, 1000, 150), (850, 150, 1000, 850), (850, 850, 1000, 1000),
                (1000, 850, 1850, 1000), (1850, 850, 2000, 1000), (1850, 1000, 2000, 2000)]),
    'spiral': ([(0, 0, 3000, 150), (2850, 0, 3000, 3000), (0, 2850, 3000, 3000), (0, 500, 150, 3000),
                (0, 500, 2400, 650), (2250, 500, 2400, 2400), (600, 2250, 2400, 2400)],
               [(0, 0, 2850, 150), (0, 500, 150, 650), (0, 650, 150, 2850), (0, 2850, 150, 3000),
                (150, 500, 2250, 650), (150, 2850, 2850, 3000), (600, 2250, 2250, 2400), (2250, 500, 2400, 650),
                (2250, 650, 2400, 2250), (2250, 2250, 2400, 2400), (2850, 0, 3000, 150), (2850, 150, 3000, 2850),
                (2850, 2850, 3000, 3000)]),
}


@pytest.mark.parametrize('shape', SHAPES)
def test_rectangles_cut_across_wires(shape: str):
    boxes, expected = SHAPES[shape]
    assert [(b.left, b.bottom, b.right, b.top) for b in rectangles(polygon_of(boxes))] == expected


def test_rectangles_of_a_ring_end_at_its_hole():
    ring, = (kdb.Region(kdb.Box(0, 0, 1000, 1000)) - kdb.Region(kdb.Box(150, 150, 850, 850))).each()
    assert [(b.left, b.bottom, b.right, b.top) for b in rectangles(ring)] == [
        (0, 0, 150, 150), (0, 150, 150, 850), (0, 850, 150, 1000), (150, 0, 850, 150), (150, 850, 850, 1000),
        (850, 0, 1000, 150), (850, 150, 1000, 850), (850, 850, 1000, 1000)]


@pytest.mark.parametrize('shape', SHAPES)
@pytest.mark.parametrize('rotation', range(4))
@pytest.mark.parametrize('mirror', [False, True])
def test_rectangles_partition_the_polygon(shape: str, rotation: int, mirror: bool):
    # Turning the shape turns the cuts. Only a crossing of wires of equal widths whose sides are equally
    # long, unlike the one here, would keep the horizontal cuts in every orientation.
    trans = kdb.Trans(rotation, mirror, 0, 0)
    polygon = polygon_of(SHAPES[shape][0]).transformed(trans)
    pieces = rectangles(polygon)
    assert sum(piece.area() for piece in pieces) == polygon.area()
    assert (kdb.Region(pieces) ^ kdb.Region(polygon)).is_empty()
    assert sorted((b.left, b.bottom, b.right, b.top) for b in (piece.transformed(trans.inverted())
                                                               for piece in pieces)) == SHAPES[shape][1]


def test_shared_edges_join_rectangles_along_their_cut():
    pieces = rectangles(polygon_of(SHAPES['comb'][0]))
    # Rectangles that only meet at a corner share no edge
    assert [(i, j, (e.left, e.bottom, e.right, e.top)) for i, j, e in shared_edges(pieces)] == [
        (0, 1, (0, 150, 150, 150)), (0, 2, (150, 0, 150, 150)), (2, 3, (1000, 150, 1150, 150)),
        (2, 4, (3850, 0, 3850, 150)), (4, 5, (3850, 150, 4000, 150))]
    corner = [kdb.Box(0, 0, 100, 100), kdb.Box(100, 100, 200, 200)]
    assert shared_edges(corner) == []


def calls(function: Callable[[], object]) -> int:
    """The calls of Python and builtin functions made while calling a function"""
    counted = [0]

    def profile(frame: FrameType, event: str, arg: object):
        if event in ('call', 'c_call'):
            counted[0] += 1

    previous = sys.getprofile()
    sys.setprofile(profile)
    try:
        function()
    finally:
        sys.setprofile(previous)
    return counted[0]


def test_rectangles_and_their_edges_take_work_in_proportion_to_the_bumps_of_a_wire():
    # A wire with a shallow bump above every 500 nm, cut off along its base, and a wider one below, whose
    # sides cut across the wire. Each cut and rectangle only meets its neighbors, so the work grows in
    # proportion to the bumps. Checking every ray, cut or rectangle along a line for each of them grows
    # with the square of the bumps, which made the rails of a routed design take several times longer.
    work: Dict[int, Tuple[int, int]] = {}
    for bumps in (32, 64):
        wire = kdb.Region(kdb.Box(0, 0, 500 * (bumps + 1), 150))
        wire += kdb.Region([kdb.Box(500 * bump - 50, 150, 500 * bump + 50, 200) for bump in range(1, bumps + 1)])
        wire += kdb.Region([kdb.Box(500 * bump + 100, -50, 500 * bump + 400, 0) for bump in range(1, bumps + 1)])
        polygon, = wire.merged().each()
        pieces = rectangles(polygon)
        # The wire between the bumps below, the wire widened by each of them, and the bumps above
        assert len(pieces) == 3 * bumps + 1
        assert (kdb.Region(pieces) ^ kdb.Region(polygon)).is_empty()
        work[bumps] = (calls(lambda: rectangles(polygon)), calls(lambda: shared_edges(pieces)))
    assert all(more <= 2.5 * fewer for fewer, more in zip(work[32], work[64])), work
