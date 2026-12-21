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
Invariants of the analytical capacitance model under changes that keep the physical problem

Only coordinate differences enter the overlap areas, the edge distances and the trapezoids of the
fringe, so moving, quarter-turning, renaming or redrawing the conductors keeps every contribution.
"""

from dataclasses import replace
from typing import Dict, List, Sequence, Tuple

import allure
import klayout.db as kdb
import pytest

from kpex.rcx25.extraction_results import NetCoupleKey
import kpex_protobuf.kpex.result.pex_result_pb2 as pex_result_pb2
from tests.common.analytical_capacitance import (
    CapacitanceKey, Conductor, analytical_technology, box, by_kind, capacitances,
    extract_analytical, renamed,
)
from tests.common.numeric_assertions import approx
from tests.common.resistor_networks import add_wire_network

parent_suite = 'Unit Tests'
tags = ('RCX25', 'Capacitance', 'Invariants')

def ring(outer: kdb.Box, hole: kdb.Box) -> kdb.Polygon:
    polygon = kdb.Polygon(outer)
    polygon.insert_hole(hole)
    return polygon


RECTILINEAR = (
    box('m1', 'A', 0, 0, 4000, 1000),
    box('m1', 'B', 0, 1500, 4000, 2500),         # sidewall to A
    box('m2', 'C', 1000, -500, 3000, 3000),      # crosses A and B
    box('m3', 'D', 500, 500, 3500, 2000),        # partly shielded from A and B by C
    # a ring with a hole, around a plate below it
    Conductor('m2', 'R', ring(kdb.Box(5000, 0, 9000, 4000), kdb.Box(6000, 1000, 8000, 3000))),
    box('m1', 'F', 6500, 1500, 7500, 2500),
)
SLANTED = (  # beyond the halo of the ring
    Conductor('m1', 'E', kdb.Polygon([kdb.Point(12000, 0), kdb.Point(12600, 2400),
                                      kdb.Point(14000, 2400), kdb.Point(14000, 0)])),
    Conductor('m3', 'G', kdb.Polygon([kdb.Point(12200, -500), kdb.Point(14500, -500), kdb.Point(14500, 3000)])),
)
SCENE = RECTILINEAR + SLANTED


@pytest.fixture(scope='module')
def technology():
    return analytical_technology(side_halo_um=2.0)


@pytest.fixture(scope='module')
def scene_capacitances(technology) -> Dict[CapacitanceKey, float]:
    values = capacitances(extract_analytical(SCENE, technology))
    # Every kind of contribution between the metal layers, so that each invariant covers all of them
    kinds = by_kind(values)
    assert {('overlap', 'm2', 'm1'), ('overlap', 'm3', 'm1'), ('overlap', 'm3', 'm2'), ('sidewall', 'm1'),
            ('fringe', 'm1', 'm2'), ('fringe', 'm2', 'm1'), ('fringe', 'm3', 'm1')} <= kinds.keys()
    return values


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
@pytest.mark.parametrize('dx, dy', [(1, 1), (-12345, 6789), (10_000_000, -10_000_000)])
def test_translation_keeps_every_contribution(technology, scene_capacitances, dx: int, dy: int):
    # An odd offset changes the rounding parity of midpoints, a large one the magnitude of the
    # coordinates (10 mm), which must not reach the distances in µm.
    moved = capacitances(extract_analytical([c.moved(dx, dy) for c in SCENE], technology))
    assert moved == approx(scene_capacitances)


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
@pytest.mark.parametrize('rotation', [kdb.Trans.R90, kdb.Trans.R180, kdb.Trans.R270])
def test_quarter_turns_keep_every_contribution(technology, scene_capacitances, rotation: int):
    # Also the slanted edges: their local frames turn with them, so their neighbors round alike.
    turned = capacitances(extract_analytical([c.transformed(kdb.Trans(rotation)) for c in SCENE], technology))
    assert turned == approx(scene_capacitances)


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
@pytest.mark.parametrize('mirror', [kdb.Trans.M0, kdb.Trans.M45, kdb.Trans.M90, kdb.Trans.M135])
def test_reflections_keep_every_rectilinear_contribution(technology, mirror: int):
    # Only rectilinear geometry: a reflection reverses the direction of a slanted edge, whose
    # neighbors are rounded to the grid in its local frame from the other end point.
    expected = capacitances(extract_analytical(RECTILINEAR, technology))
    mirrored = capacitances(extract_analytical([c.transformed(kdb.Trans(mirror)) for c in RECTILINEAR], technology))
    assert mirrored == approx(expected)


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
def test_renaming_nets_renames_their_contributions(technology, scene_capacitances):
    # A and B swap names, so a contribution looked up by an order of the names, rather than by
    # its net, goes to the other net. The names sort differently from the original ones.
    net_names = {'A': 'B', 'B': 'A', 'C': 'net$7', 'D': '0', 'E': 'zz', 'F': 'F', 'G': 'a', 'R': 'R_ring'}
    renamed_scene = [replace(c, net=net_names[c.net]) for c in SCENE]
    values = capacitances(extract_analytical(renamed_scene, technology))
    assert values == approx({renamed(key, net_names): value for key, value in scene_capacitances.items()})


# No slanted edge may see a redrawn conductor: its local frame rounds the vertices of each neighbor
# polygon to the grid, so a cut through a neighbor can move the neighbor's boundary there by half a DBU
# (1.4e-4 of the fringe of E to the ring as four boxes, 1 µm apart). G sees the redrawn plate E.
UNROUNDED_NEIGHBORS = RECTILINEAR + SLANTED[:1]


def redrawn(conductor_name: str, pieces: Sequence[Conductor]) -> List[Conductor]:
    return [c for c in UNROUNDED_NEIGHBORS if c.net != conductor_name] + list(pieces)


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
@pytest.mark.parametrize('pieces', [
    # abutting along a cut, overlapping each other
    redrawn('A', [box('m1', 'A', 0, 0, 2000, 1000), box('m1', 'A', 2000, 0, 4000, 1000)]),
    redrawn('A', [box('m1', 'A', 0, 0, 2500, 1000), box('m1', 'A', 1500, 0, 4000, 1000)]),
    # the ring as four boxes around its hole
    redrawn('R', [box('m2', 'R', 5000, 0, 9000, 1000), box('m2', 'R', 5000, 3000, 9000, 4000),
                  box('m2', 'R', 5000, 1000, 6000, 3000), box('m2', 'R', 8000, 1000, 9000, 3000)]),
    # the slanted plate as a triangle beside a box
    redrawn('E', [Conductor('m1', 'E', kdb.Polygon([kdb.Point(12000, 0), kdb.Point(12600, 2400),
                                                    kdb.Point(12600, 0)])),
                  box('m1', 'E', 12600, 0, 14000, 2400)]),
], ids=['abutting', 'overlapping', 'ring', 'slanted'])
def test_drawing_a_conductor_in_pieces_keeps_every_contribution(technology, pieces: List[Conductor]):
    # The polygons of a net on a layer are one conductor: the edges between pieces are no edges of it.
    expected = capacitances(extract_analytical(UNROUNDED_NEIGHBORS, technology))
    assert capacitances(extract_analytical(pieces, technology)) == approx(expected)


def placed_capacitances(conductors: Sequence[Conductor], technology,
                        dx: int, dy: int) -> Dict[NetCoupleKey, float]:
    """
    The capacitances of the conductors on the nodes of resistor networks at both ends of A, B, C and D
    """
    ends: Dict[str, Tuple[str, Tuple[int, int], Tuple[int, int]]] = {
        'A': ('m1', (0, 500), (4000, 500)), 'B': ('m1', (0, 2000), (4000, 2000)),
        'C': ('m2', (2000, -500), (2000, 3000)), 'D': ('m3', (500, 1250), (3500, 1250))}
    r_result = pex_result_pb2.RExtractionResult()
    for net, (layer, (x1, y1), (x2, y2)) in ends.items():
        add_wire_network(r_result, net, layer, [(x1 + dx, y1 + dy, net), (x2 + dx, y2 + dy, '1')])
    results = extract_analytical([c.moved(dx, dy) for c in conductors], technology,
                                 distribute_by_geometry=True, r_result=r_result)
    return results.distributed_capacitances()


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
def test_translation_keeps_the_placement_on_resistor_network_nodes(technology):
    # The areas and edges go to the nearest nodes by their distances, which a move keeps.
    expected = placed_capacitances(RECTILINEAR, technology, 0, 0)
    # Each of the four nets has two nodes, so the capacitances are split rather than on the nets.
    assert {NetCoupleKey('A', 'D'), NetCoupleKey('A.1', 'D.1')} <= expected.keys()
    assert placed_capacitances(RECTILINEAR, technology, -12345, 6789) == approx(expected)


# A over the substrate, and C over A and B, drawn as overlapping pieces. Of the area they share, the first
# piece in a neighborhood takes the overlap with the plate below, so in the order of the shapes, the parts
# would depend on it, and by their rounding the sums (#1023): those of A, cut at 2.501 µm, as round cuts round alike
IN_OVERLAPPING_PIECES = [c for c in UNROUNDED_NEIGHBORS if c.net not in ('A', 'C')] + [
    box('m1', 'A', 0, 0, 2501, 1000), box('m1', 'A', 1500, 0, 4000, 1000),
    box('m2', 'C', 1000, -500, 3000, 2000), box('m2', 'C', 1000, 1000, 3000, 3000),
]


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
@pytest.mark.parametrize('reorder', [
    lambda conductors: conductors[::-1],
    # the pieces of each net in their order, the nets in another one
    lambda conductors: conductors[1::2] + conductors[::2],
], ids=['reversed', 'nets_interleaved'])
def test_order_of_the_shapes_keeps_every_capacitance(technology, reorder):
    # Binary and JSON runs read the shapes in different orders, and their saved results are the same:
    # the same contributions in the same order give the same sums, rather than sums equal up to rounding,
    # and the capacitances in the same order. Both on the nets and on the nodes of resistor networks,
    # which the parts of the overlaps go to by their geometry.
    for distributed in (lambda conductors: extract_analytical(conductors, technology).distributed_capacitances(),
                        lambda conductors: placed_capacitances(conductors, technology, 0, 0)):
        expected = distributed(IN_OVERLAPPING_PIECES)
        assert list(distributed(reorder(IN_OVERLAPPING_PIECES)).items()) == list(expected.items())
