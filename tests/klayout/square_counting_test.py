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
from collections import defaultdict
from itertools import combinations, count
import random
from types import FrameType
from typing import Callable, Dict, FrozenSet, List, Sequence, Tuple

import allure
import klayout.db as kdb
import pytest

from kpex.klayout import _square_counting
from kpex.klayout._square_counting import (
    _GRID, _POINT, _VIA_AREA, _PolygonPorts, _contact_network, _polygon_network, _without_grid_nodes,
    _without_negligible_resistors, rectangles, shared_edges
)
from tests.rcx25.rcx25_test_helpers import effective_resistance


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


Elements = List[Tuple[Tuple[int, int], Tuple[int, int], float]]


def resistances_between(elements: Elements, ports: Sequence[Tuple[int, int]]) -> List[float]:
    """The resistance between each two of the ports, infinite where nothing joins them"""
    conductances: Dict[FrozenSet[str], float] = defaultdict(float)
    for a, b, resistance in elements:
        conductances[frozenset((str(a), str(b)))] += 1.0 / resistance
    resistances = {nodes: 1.0 / conductance for nodes, conductance in conductances.items()}
    return [effective_resistance(resistances, str(a), str(b)) for a, b in combinations(ports, 2)]


@pytest.mark.parametrize('seed', range(5))
def test_networks_without_grid_nodes_have_the_same_resistances(seed: int):
    # A mesh of 9 × 8 nodes, every sixth of them a contact, with squares over six decades, as between lines of the grid
    # 1 nm and 1 µm apart. Two elements between the same nodes, contacts joined directly, a contact that a grid node
    # joins to nothing else and a second mesh without a connection to the first keep their resistances too.
    rng = random.Random(seed)

    def mesh(offset: int) -> Elements:
        ports = {(i, j): (_VIA_AREA if rng.randrange(6) == 0 else _GRID, offset + 8 * i + j)
                 for i in range(9) for j in range(8)}
        ports[0, 0], ports[8, 7] = (_POINT, offset), (_POINT, offset + 1)
        return [(port, ports[neighbor], 10 ** rng.uniform(-3, 3)) for (i, j), port in ports.items()
                for neighbor in ((i + 1, j), (i, j + 1)) if neighbor in ports]

    elements = mesh(0) + mesh(100)
    elements.append((elements[0][1], elements[0][0], 0.5))
    elements.append(((_POINT, 0), (_POINT, 1), 7.0))
    elements.append(((_POINT, 200), (_GRID, 200), 1.0))
    contacts = sorted({port for element in elements for port in element[:2] if port[0] != _GRID})
    reduced = _without_grid_nodes(elements)
    assert {port[0] for element in reduced for port in element[:2]} <= {_POINT, _VIA_AREA}
    assert resistances_between(reduced, contacts) == pytest.approx(resistances_between(elements, contacts),
                                                                   rel=1e-9, abs=0)


def test_a_conductance_much_lower_than_the_others_of_its_nodes_is_kept():
    # Low conductances join a, b and c, and high ones tie a to p and b to q. The one between a and b has less than 1e-12
    # of the conductance at both, but carries two thirds of the current between them: 2e6 squares, and 6e6 without it
    a, b, c, p, q = ((_POINT, index) for index in range(5))
    low, high = 1e6, 1e-6
    elements = [((_GRID, 0), a, high), ((_GRID, 0), p, high), ((_GRID, 1), b, high), ((_GRID, 1), q, high),
                ((_GRID, 2), c, low), ((_GRID, 2), a, low), ((_GRID, 2), b, low)]
    reduced = {frozenset(ports): resistance for *ports, resistance in _without_grid_nodes(elements)}
    assert reduced == pytest.approx({frozenset((a, p)): 2 * high, frozenset((b, q)): 2 * high,
                                     **{frozenset(pair): 3 * low for pair in ((a, b), (b, c), (a, c))}},
                                    rel=1e-12, abs=0)


def test_vias_of_one_nm_on_a_plate_of_some_mm_keep_their_resistances():
    # Lines of the grid from 1 nm to 2 mm apart give conductances over twelve decades. The lowest ones add up here:
    # left out where they had less than 1e-12 of the conductance at their nodes, they changed a resistance by 1.3e-6
    corners = [(3999990, 40), (2000002, 100), (2000005, 3999996), (2, 3999930), (2000000, 4), (1000000, 3999990)]
    vias = [((_VIA_AREA, index), kdb.Box(x, y, x + 1, y + 1)) for index, (x, y) in enumerate(corners)]
    elements, _ = _contact_network(kdb.Box(0, 0, 4000000, 4000000), vias, False, count())
    ports = [port for port, _ in vias]
    # The solution of the original network rounds to about 1e-8
    assert resistances_between(_without_grid_nodes(elements), ports) == \
        pytest.approx(resistances_between(elements, ports), rel=1e-7, abs=0)


@pytest.mark.parametrize('total_change', [0.0, 1e-3, 1e-2])
def test_all_conductances_left_out_change_resistances_within_the_limit(total_change: float,
                                                                       monkeypatch: pytest.MonkeyPatch):
    # Limits far above those in use, so that the change shows. In a long strip with a contact at every fourth node of
    # its lower side, each conductance left out changes the resistances by less than 1e-2, but all of them by more
    monkeypatch.setattr(_square_counting, '_NEGLIGIBLE_CHANGE', 1e-2)
    monkeypatch.setattr(_square_counting, '_NEGLIGIBLE_TOTAL_CHANGE', total_change)
    ports = {(i, j): (_VIA_AREA if j == 0 and i % 4 == 0 else _GRID, 4 * i + j) for i in range(41) for j in range(4)}
    elements = [(port, ports[neighbor], 1.0) for (i, j), port in ports.items()
                for neighbor in ((i + 1, j), (i, j + 1)) if neighbor in ports]
    contacts = sorted(port for port in ports.values() if port[0] != _GRID)
    rises = [reduced / original - 1.0 for reduced, original in
             zip(resistances_between(_without_grid_nodes(elements), contacts), resistances_between(elements, contacts))]
    assert min(rises) >= -1e-12
    assert max(rises) <= total_change / (1.0 - total_change) + 1e-12


@pytest.mark.parametrize('squares', [1e9, 1e12, 1e15])
def test_a_tiny_conductance_that_alone_joins_contacts_is_kept(squares: float):
    # Without the one in the middle, much lower than the others from 1e12 squares, the network would be open there
    a, b, c, d = ((_POINT, index) for index in range(4))
    elements = [(a, (_GRID, 0), 0.5), ((_GRID, 0), b, 0.5), (b, (_GRID, 1), squares / 2),
                ((_GRID, 1), c, squares / 2), (c, (_GRID, 2), 0.5), ((_GRID, 2), d, 0.5)]
    reduced = {frozenset(ports): resistance for *ports, resistance in _without_grid_nodes(elements)}
    assert reduced == pytest.approx({frozenset((a, b)): 1.0, frozenset((b, c)): squares, frozenset((c, d)): 1.0},
                                    rel=1e-12, abs=0)


def test_a_grid_without_contacts_leaves_no_nodes():
    contacts = ((_VIA_AREA, 0), (_VIA_AREA, 1), 1.0)
    assert _without_grid_nodes([((_GRID, 0), (_GRID, 1), 1.0), contacts, ((_GRID, 1), (_GRID, 2), 2.0)]) == [contacts]


def test_networks_without_a_grid_stay_as_they_are():
    # Contacts that touch, with zero squares between them, included
    elements = [((_POINT, 0), (_VIA_AREA, 0), 2.0), ((_VIA_AREA, 0), (_VIA_AREA, 1), 0.0)]
    assert _without_grid_nodes(elements) == elements
    assert _without_grid_nodes([]) == []


def network_of_rail(groups: int) -> Elements:
    """
    The network of a 3.8 µm wide supply rail with groups of 6 × 4 contacts along one side and of 6 × 4 vias along the
    other, whose pitches differ, so that their rows and columns are offset from each other
    """
    step = 3740
    cuts = [kdb.Box(x + pitch * i, y + pitch * j, x + pitch * i + cut, y + pitch * j + cut)
            for x in range(100, 100 + step * groups, step)
            for y, cut, pitch in ((70, 160, 340), (2290, 190, 410)) for i in range(6) for j in range(4)]
    rail = kdb.Polygon(kdb.Box(0, 0, max(cut.right for cut in cuts) + 100, max(cut.top for cut in cuts) + 100))
    network = _polygon_network(_PolygonPorts(rail, [], [], [], list(enumerate(cuts))))
    return [(network.nodes[a].port, network.nodes[b].port, squares) for a, b, squares in network.elements]


def test_a_rail_with_offset_groups_of_contacts_keeps_no_negligible_resistors(monkeypatch: pytest.MonkeyPatch):
    # Contacts also had resistors to far ones, of up to 1.5 · 10¹² squares here, and 10¹⁴ with larger groups (#1170)
    networks = {groups: network_of_rail(groups) for groups in (2, 4, 8)}
    largest = {groups: max(squares for *_, squares in network) for groups, network in networks.items()}
    assert max(largest.values()) < 1e5, largest
    # Each further group adds as many resistors, however long the rail is
    counts = {groups: len(network) for groups, network in networks.items()}
    assert counts[8] - counts[4] == pytest.approx(2 * (counts[4] - counts[2]), rel=0.01), counts

    with monkeypatch.context() as patch:
        patch.setattr(_square_counting, '_NEGLIGIBLE_LOAD', 0.0)
        whole = network_of_rail(2)
    assert max(squares for *_, squares in whole) > 1e12 and counts[2] < 0.8 * len(whole)
    # Contacts and vias beside each other, across the rail and at both ends of it
    ports = [(_VIA_AREA, index) for index in (0, 1, 23, 24, 47, 48, 71, 95)]
    rises = [left / of_all - 1.0 for left, of_all in
             zip(resistances_between(networks[2], ports), resistances_between(whole, ports))]
    assert -1e-9 <= min(rises) and max(rises) <= 1e-3 / (1.0 - 1e-3)


@pytest.mark.parametrize('load', [1e-4, 1e-3, 1e-2, 1e-1])
@pytest.mark.parametrize('seed', range(3))
def test_all_resistors_left_out_change_resistances_within_the_limit(seed: int, load: float,
                                                                    monkeypatch: pytest.MonkeyPatch):
    # Resistors over eight decades between all 25 contacts, so that far more are negligible alone than together
    monkeypatch.setattr(_square_counting, '_NEGLIGIBLE_LOAD', load)
    rng = random.Random(seed)
    ports = [(_VIA_AREA, index) for index in range(25)]
    elements = [(a, b, 10 ** rng.uniform(0, 8)) for a, b in combinations(ports, 2)]
    left = _without_negligible_resistors(elements)
    assert len(left) < len(elements)
    assert left == [element for element in elements if element in left]  # as they were, in their order
    rises = [after / before - 1.0 for after, before in
             zip(resistances_between(left, ports), resistances_between(elements, ports))]
    assert min(rises) >= -1e-9 and max(rises) <= load / (1.0 - load) + 1e-9


@pytest.mark.parametrize('share, count_left_out', [(0.9e-3, 1), (1.1e-3, 0), (0.45e-3, 2), (0.09e-3, 11)])
def test_resistors_share_the_limit_of_a_path(share: float, count_left_out: int):
    # Each of the 20 weak resistors joins contact a with another contact beside b, so that the resistor of one square
    # between a and b takes over from all of them. A second such place, joined to the first, has a limit of its own.
    def place(offset: int) -> Elements:
        a, b, *others = ((_VIA_AREA, offset + index) for index in range(22))
        return [(a, b, 1.0)] + [(b, other, 1e-9) for other in others] + [(a, other, 1.0 / share) for other in others]

    elements = place(0) + [((_VIA_AREA, 1), (_VIA_AREA, 100), 1.0)] + place(100)
    left = _without_negligible_resistors(elements)
    assert len(elements) - len(left) == 2 * count_left_out
    assert {squares for *_, squares in set(elements) - set(left)} <= {1.0 / share}


@pytest.mark.parametrize('squares', [1e3, 1e9, 1e15])
def test_a_resistor_that_alone_joins_two_parts_is_never_negligible(squares: float):
    a, b, c, d, e, f = ((_VIA_AREA, index) for index in range(6))
    elements = [(a, b, 1e-3), (b, c, 1e-3), (a, c, 1e-3), (c, d, squares), (d, e, 1e-3), (e, f, 1e-3), (d, f, 1e-3)]
    assert _without_negligible_resistors(elements) == elements


def test_contacts_that_touch_stay_joined():
    # Zero squares between a and b take over from the resistor from a to c, but none can take over from them
    a, b, c = ((_VIA_AREA, index) for index in range(3))
    elements = [(a, b, 0.0), (b, c, 1.0), (c, a, 1e4), (a, b, 1e-3)]
    assert _without_negligible_resistors(elements) == [(a, b, 0.0), (b, c, 1.0), (a, b, 1e-3)]
    assert _without_negligible_resistors([]) == []
