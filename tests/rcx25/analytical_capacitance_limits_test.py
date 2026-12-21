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
Geometric limits and shielding of the analytical capacitance model, at the boundaries
where a contribution starts or stops: zero-area intersections, one-DBU gaps and overlaps,
the shortest edges and the halo. The expected values come from the coefficients of
tests.common.analytical_capacitance, not from the production integrals.
"""

import math
from typing import Dict, Sequence

import allure
import klayout.db as kdb
import pytest

from kpex.rcx25.exclusion import Exclusions
from kpex.rcx25.extraction_results import NetCoupleKey, OverlapKey, SideOverlapKey, SidewallKey
from tests.common.analytical_capacitance import (
    DBU, SUBSTRATE_LAYER, SUBSTRATE_NET, CapacitanceKey, Conductor, analytical_technology, box, capacitances,
    extract_analytical,
)
from tests.common.numeric_assertions import approx

parent_suite = 'Unit Tests'
tags = ('RCX25', 'Capacitance', 'Limits')

HALO_UM = 2.0
HALO = round(HALO_UM / DBU)  # DBU
LENGTH = 4000  # DBU, of the edges facing each other
CUTOFF = 0.0001  # fF, of the fringe of a receiving polygon


@pytest.fixture(scope='module')
def technology():
    return analytical_technology(side_halo_um=HALO_UM)


def between(values: Dict[CapacitanceKey, float], kind: type, net_a: str, net_b: str) -> Dict[CapacitanceKey, float]:
    """
    The contributions of the kind between the two nets, in both directions
    """
    return {key: value for key, value in values.items()
            if isinstance(key, kind) and {getattr(key, f.name) for f in key.__dataclass_fields__.values()
                                          if f.name.startswith('net')} == {net_a, net_b}}


# ------------------------------------------------------------------------------------------ overlap

@allure.parent_suite(parent_suite)
@allure.tag(*tags)
@pytest.mark.parametrize('left, bottom, expected_area_dbu2', [
    (1001, 0, 0),          # one DBU apart
    (1000, 0, 0),          # sharing an edge
    (1000, 1000, 0),       # sharing a corner
    (999, 0, 1 * 1000),    # one DBU wide
    (999, 999, 1 * 1),     # one DBU square
])
def test_overlap_needs_a_positive_area(technology, left: int, bottom: int, expected_area_dbu2: int):
    values = capacitances(extract_analytical([box('m1', 'A', 0, 0, 1000, 1000),
                                              box('m2', 'C', left, bottom, left + 1000, bottom + 1000)],
                                             technology))
    overlap = between(values, OverlapKey, 'A', 'C')
    if expected_area_dbu2 == 0:
        assert overlap == {}
    else:
        # 40 aF/µm² of m2 over m1
        assert overlap == {OverlapKey('m2', 'C', 'm1', 'A'): approx(expected_area_dbu2 * DBU ** 2 * 40.0 / 1000.0)}


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
@pytest.mark.parametrize('shield_left, unshielded_dbu', [
    (1000, 1000),  # touching the overlap at its boundary only
    (999, 999),    # covering one DBU of it
    (0, 0),        # covering it
])
@pytest.mark.parametrize('shield_net', ['A', 'D', 'S'])
def test_a_conductor_between_plates_shields_whatever_its_net(technology, shield_left: int, unshielded_dbu: int,
                                                              shield_net: str):
    # A conductor shields at any potential, also on one of the nets of the plates (#299).
    values = capacitances(extract_analytical([box('m1', 'A', 0, 0, 1000, 1000),
                                              box('m3', 'D', 0, 0, 1000, 1000),
                                              box('m2', shield_net, shield_left, 0, shield_left + 2000, 1000)],
                                             technology))
    expected = {} if unshielded_dbu == 0 else \
        {OverlapKey('m3', 'D', 'm1', 'A'): approx(unshielded_dbu * 1000 * DBU ** 2 * 15.0 / 1000.0)}
    assert {key: value for key, value in values.items()
            if isinstance(key, OverlapKey) and (key.layer_top, key.layer_bot) == ('m3', 'm1')} == expected


# ------------------------------------------------------------------------------------------ sidewall

def sidewall_reference(gap_dbu: int, length_dbu: int = LENGTH) -> float:
    """
    One direction of the m1 sidewall pair fit (50 aF, offset 0.05 µm), in fF
    """
    distance = gap_dbu * DBU
    return length_dbu * DBU * 50.0 / max(distance + 0.05, distance / 2.0) / 2.0 / 1000.0


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
@pytest.mark.parametrize('gap', [1, 2, HALO - 1, HALO, HALO + 1])
def test_sidewall_spacing_up_to_the_halo(technology, gap: int):
    # One and two DBU apart, the fit stays finite. A neighbor at the halo still couples,
    # one DBU beyond no longer, like the fringe (#929).
    values = capacitances(extract_analytical([box('m1', 'A', 0, 0, LENGTH, 1000),
                                              box('m1', 'B', 0, 1000 + gap, LENGTH, 2000 + gap)], technology))
    expected = {} if gap > HALO else {SidewallKey('m1', 'A', 'B'): approx(sidewall_reference(gap)),
                                      SidewallKey('m1', 'B', 'A'): approx(sidewall_reference(gap))}
    assert between(values, SidewallKey, 'A', 'B') == expected


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
@pytest.mark.parametrize('halo_um, gap, couples', [
    (2.0005, 2000, True),   # the halo ends between two grid points, the last one within it
    (2.0005, 2001, False),  # and the first one beyond it
    (0.7, 700, True),       # 0.7 / 0.001 is 699.99… in binary floating point, the halo itself 700 DBU
    (0.7, 701, False),
    (1.1, 1100, True),      # 1.1 / 0.001 is 1100.00…02
    (1.1, 1101, False),
])
def test_sidewall_spacing_up_to_a_halo_off_the_grid_or_inexact_in_binary(halo_um: float, gap: int,
                                                                          couples: bool):
    # The halo is the decimal as written: a search distance from its binary quotient would find
    # the neighbor one DBU beyond 1.1 µm, or miss the one at 0.7 µm (#929).
    values = capacitances(extract_analytical([box('m1', 'A', 0, 0, LENGTH, 1000),
                                              box('m1', 'B', 0, 1000 + gap, LENGTH, 2000 + gap)],
                                             analytical_technology(side_halo_um=halo_um)))
    expected = {} if not couples else {SidewallKey('m1', 'A', 'B'): approx(sidewall_reference(gap)),
                                       SidewallKey('m1', 'B', 'A'): approx(sidewall_reference(gap))}
    assert between(values, SidewallKey, 'A', 'B') == expected


def slanted_sidewall_reference(near_dbu: int, far_dbu: int, length_dbu: int) -> float:
    """
    One direction of the m1 sidewall pair fit (50 aF, offset 0.05 µm) to a neighbor whose distance grows
    linearly along the edge from near to far, up to the halo, in fF
    """
    near, far, length = near_dbu * DBU, far_dbu * DBU, length_dbu * DBU
    end = min(far, HALO_UM)
    if near >= end:
        return 0.0
    slope = (far - near) / length
    # ∫ dx / (near + slope·x + offset) from x = 0 to where the distance reaches the end
    return 50.0 * math.log1p((end - near) / (near + 0.05)) / slope / 2.0 / 1000.0


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
@pytest.mark.parametrize('near', [1500, HALO - 1, HALO, HALO + 1])
def test_slanted_sidewall_couples_up_to_the_halo(technology, near: int):
    # B faces A with an edge from the near distance to 1000 DBU farther. The search reports it
    # up to one DBU beyond the halo, where its part beyond the halo doesn't couple (#929).
    # Touching the halo only at its nearest point, it doesn't couple either.
    far = near + 1000
    slanted = Conductor('m1', 'B', kdb.Polygon([kdb.Point(0, 1000 + near), kdb.Point(LENGTH, 1000 + far),
                                                 kdb.Point(LENGTH, 6000 + far), kdb.Point(0, 6000 + far)]))
    results = extract_analytical([box('m1', 'A', 0, 0, LENGTH, 1000), slanted], technology,
                                 distribute_by_geometry=True, recording=True)
    expected = slanted_sidewall_reference(near, far, LENGTH)
    key = SidewallKey('m1', 'A', 'B')
    # One DBU below the halo, the difference of the distances keeps only about 13 of 16 digits
    assert {k: v for k, v in capacitances(results).items() if k == key} == \
           ({key: approx(expected, rel=1e-12)} if expected > 0.0 else {})
    if expected > 0.0:
        # The facing edges end where B reaches the halo
        [cap] = [part for part in results.sidewall_parts if part.key == key]
        end = (HALO - near) * LENGTH // (far - near)
        assert (cap.inside_edge, cap.outside_edge) == ((0, 1000, end, 1000), (0, 1000 + near, end, 1000 + HALO))


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
@pytest.mark.parametrize('width', [1, 2, 3, 1000])
def test_short_edges_couple_in_proportion_to_their_length(technology, width: int):
    # The edge search shortens each edge by one DBU at both ends to drop the corners of its neighbors,
    # and drops what is left of an edge of one DBU: the end of a wire one DBU wide.
    values = capacitances(extract_analytical([box('m1', 'A', 0, 0, width, 1000),
                                              box('m1', 'B', -LENGTH, 1100, LENGTH, 2000)], technology))
    expected = {} if width == 1 else {SidewallKey('m1', 'A', 'B'): approx(sidewall_reference(100, width))}
    assert {key: value for key, value in between(values, SidewallKey, 'A', 'B').items()
            if key.net1 == 'A'} == expected


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
def test_polygons_of_a_net_one_dbu_apart_do_not_couple(technology):
    values = capacitances(extract_analytical([box('m1', 'A', 0, 0, LENGTH, 1000),
                                              box('m1', 'A', 0, 1001, LENGTH, 2000)], technology))
    assert [key for key in values if isinstance(key, SidewallKey)] == []


# ------------------------------------------------------------------------------------------ fringe

FRINGE_A_TO_C = SideOverlapKey('m1', 'A', 'm2', 'C')


def fringe_to_receiver(technology, gap: int, *conductors: Conductor) -> Dict[CapacitanceKey, float]:
    """
    The contributions of A on m1 and C on m2, beyond the top edge of A by the gap and up to the halo,
    with the other conductors
    """
    return capacitances(extract_analytical([box('m1', 'A', 0, 0, LENGTH, 1000),
                                            box('m2', 'C', 0, 1000 + gap, LENGTH, 1000 + gap + 2 * HALO),
                                            *conductors], technology))


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
@pytest.mark.parametrize('halo_um', [HALO_UM, 2.0005])
def test_fringe_across_the_whole_halo_is_the_side_overlap_capacitance(halo_um: float):
    # Scaled to the halo, the fringe from the edge to the halo is the coefficient, 30 aF/µm of m1 to m2,
    # also up to a halo between two grid points, beyond the last grid point the edge search looks for (#929).
    fringe = fringe_to_receiver(analytical_technology(side_halo_um=halo_um), 0)[FRINGE_A_TO_C]
    assert fringe == approx(LENGTH * DBU * 30.0 / 1000.0)


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
@pytest.mark.parametrize('gap', [1, HALO - 1, HALO, HALO + 1])
def test_fringe_of_a_receiver_up_to_the_halo(technology, gap: int):
    full = LENGTH * DBU * 30.0 / 1000.0
    fringe = fringe_to_receiver(technology, gap).get(FRINGE_A_TO_C, 0.0)
    if gap == 1:
        assert 0.99 * full < fringe < full
    else:
        # Within the last DBU of the halo it is below the cutoff of a receiving polygon, beyond nothing.
        assert fringe == 0.0


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
def test_a_neighbor_on_the_same_layer_ends_the_fringe_whatever_its_net(technology):
    # The nearest neighbor beside the edge shields the fringe beyond it, also of the edge's own net.
    # Of its own net, the neighbor's fringe to C has the key of A's.
    neighbor = (0, 1500, LENGTH, 1600)
    unshielded = fringe_to_receiver(technology, 0)[FRINGE_A_TO_C]
    other_net = fringe_to_receiver(technology, 0, box('m1', 'N', *neighbor))
    own_net = fringe_to_receiver(technology, 0, box('m1', 'A', *neighbor))
    assert 0.0 < other_net[FRINGE_A_TO_C] < unshielded
    assert own_net[FRINGE_A_TO_C] == approx(other_net[FRINGE_A_TO_C] + other_net[SideOverlapKey('m1', 'N', 'm2', 'C')])


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
@pytest.mark.parametrize('shield_net', ['A', 'D', 'S'])
def test_a_conductor_between_the_layers_shields_the_fringe_whatever_its_net(technology, shield_net: str):
    # The fringe of A on m1 to D on m3 passes m2, where the shield covers the part from 500 to 1500 DBU.
    def fringe_to_m3(*conductors: Conductor) -> float:
        values = capacitances(extract_analytical([box('m1', 'A', 0, 0, LENGTH, 1000),
                                                  box('m3', 'D', 0, 1000, LENGTH, 1000 + 2 * HALO),
                                                  *conductors], technology))
        return values.get(SideOverlapKey('m1', 'A', 'm3', 'D'), 0.0)

    unshielded = fringe_to_m3()
    shielded = fringe_to_m3(box('m2', shield_net, 0, 1500, LENGTH, 2500))
    assert 0.0 < shielded < unshielded
    assert shielded == fringe_to_m3(box('m2', 'other', 0, 1500, LENGTH, 2500))


# ------------------------------------------------------------------------------------------ exclusions

def excluded(*boxes: kdb.Box, floating_net_names: Sequence[str] = ()) -> Exclusions:
    region = kdb.Region()
    for b in boxes:
        region.insert(b)
    exclusions = Exclusions.from_region(region, substrate_layer_name=SUBSTRATE_LAYER)
    exclusions.floating_net_names = set(floating_net_names)
    return exclusions


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
def test_excluded_conductor_still_shields_the_plates_outside_its_block(technology):
    # The model of the block has the capacitances within it, but its conductors still shield:
    # A and D overlap outside the block only where S does not cover them.
    conductors = [box('m1', 'A', 0, 0, 3000, 1000), box('m3', 'D', 0, 0, 3000, 1000),
                  box('m2', 'S', 0, 0, 1000, 1000)]
    block = kdb.Box(-500, -500, 1000, 1500)
    values = capacitances(extract_analytical(conductors, technology, exclusions=excluded(block)))
    assert between(values, OverlapKey, 'A', 'D') == {OverlapKey('m3', 'D', 'm1', 'A'): approx(2 * 15.0 / 1000.0)}
    assert between(values, OverlapKey, 'A', 'S') == {}
    assert between(values, OverlapKey, 'S', 'D') == {}


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
def test_floating_conductor_couples_to_the_substrate_net(technology):
    # A conductor within a block that nothing connects to the netlist has no node: what couples to it
    # from outside the block goes to the substrate net, while it still shields.
    conductors = [box('m3', 'D', 0, 0, LENGTH, 1000), box('m2', 'F', 0, 1100, LENGTH, 2000)]
    block = kdb.Box(-500, 1050, LENGTH + 500, 2500)
    connected = extract_analytical(conductors, technology, exclusions=excluded(block)).distributed_capacitances()
    floating = extract_analytical(conductors, technology,
                                  exclusions=excluded(block, floating_net_names=['F'])).distributed_capacitances()
    coupling = connected[NetCoupleKey('D', 'F')]
    assert coupling > CUTOFF
    assert not any('F' in (key.net1, key.net2) for key in floating)
    assert floating[NetCoupleKey('D', SUBSTRATE_NET)] == \
        approx(connected[NetCoupleKey('D', SUBSTRATE_NET)] + coupling)
