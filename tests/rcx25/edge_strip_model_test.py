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
import math
from typing import Dict, List, Optional, Set, Tuple

import allure
import pytest

from kpex.rcx25.c.edge_couplings import FringeCoupling, SidewallCoupling
from kpex.rcx25.c.edge_strip_model import FRINGE_CUTOFF, EdgeStripModel
from kpex.rcx25.c.edge_sweep import EdgeInterval, Strip
from kpex.rcx25.extraction_results import SideOverlapKey, SidewallKey
import kpex_protobuf.kpex.tech.process_parasitics_pb2 as process_parasitics_pb2

parent_suite = "Unit Tests"
tags = ("RCX25", "Capacitance", "Sidewall", "Fringe")

DBU = 0.001
HALO = 1000.0
LAYER_COUNT = 5
LAYER = 2  # of the edge
OWN = LAYER_COUNT  # the child index of the shape that the edge belongs to
KIND = 0  # of that shape

SIDEWALL = process_parasitics_pb2.CapacitanceInfo.SidewallCapacitance(layer_name='2', capacitance=100.0, offset=0.1)


def strip_model(halo_dbu: float = HALO, uncoupled_kinds: Set[int] = frozenset(),
                coefficient: float = 50.0) -> EdgeStripModel:
    def sidewall_coupling(layer_index: int, kind: int, outside_kind: int) -> Optional[SidewallCoupling]:
        return None if outside_kind in uncoupled_kinds else \
            SidewallCoupling(SidewallKey(str(layer_index), str(kind), str(outside_kind)), SIDEWALL, False)

    def fringe_coupling(layer_index: int, kind: int,
                        outside_layer_index: int, outside_kind: int) -> Optional[FringeCoupling]:
        return None if outside_kind in uncoupled_kinds else \
            FringeCoupling(SideOverlapKey(str(layer_index), str(kind), str(outside_layer_index), str(outside_kind)),
                           alpha=0.6, coefficient=coefficient, normalization=1.0, is_within_device=False)

    return EdgeStripModel(dbu=DBU, halo_dbu=halo_dbu, layer_count=LAYER_COUNT,
                          sidewall_coupling=sidewall_coupling, fringe_coupling=fringe_coupling)


def interval(strips_by_child: Dict[int, List[Tuple[int, int, int]]], length: int = 4000) -> EdgeInterval:
    return EdgeInterval(100, 100 + length, {child_index: [Strip(*strip) for strip in strips]
                                            for child_index, strips in strips_by_child.items()})


# NOTE: strips of (kind, near, far) by layer, and the visible parts by (layer, kind, near, far).
#       The edge is on layer 2, of the shape of kind 0
@allure.parent_suite(parent_suite)
@allure.tag(*tags)
@pytest.mark.parametrize('strips_by_child,expected', [
    ({}, []),
    # below and above the edge don't shield each other, but each layer does those further from the edge
    ({1: [(1, 0, 1001)], 3: [(2, 0, 1001)]}, [(1, 1, 0, 1000), (3, 2, 0, 1000)]),
    ({0: [(1, 0, 1001)], 1: [(2, 200, 500)]}, [(1, 2, 200, 500), (0, 1, 0, 200), (0, 1, 500, 1000)]),
    ({3: [(2, 200, 500)], 4: [(1, 0, 1001)]}, [(3, 2, 200, 500), (4, 1, 0, 200), (4, 1, 500, 1000)]),
    # shields of two layers add up, also those that touch or overlap each other
    ({0: [(1, 0, 1001)], 1: [(2, 0, 300), (3, 300, 600), (4, 500, 700)]},
     [(1, 2, 0, 300), (1, 3, 300, 600), (1, 4, 500, 700), (0, 1, 700, 1000)]),
    # nothing is visible beyond a layer that covers all, not even on the layer after the next one
    ({3: [(1, 0, 1001)], 4: [(2, 0, 1001)]}, [(3, 1, 0, 1000)]),
    # a receiver in the shadow of a shield, up to its borders
    ({3: [(1, 200, 500)], 4: [(2, 200, 500), (3, 100, 600)]},
     [(3, 1, 200, 500), (4, 3, 100, 200), (4, 3, 500, 600)]),
    # the nearest shape on the layer of the edge ends the fringe, whether it is the shape itself or another one
    ({1: [(1, 0, 1001)], LAYER: [(2, 400, 500), (3, 300, 350)]}, [(1, 1, 0, 300)]),
    ({1: [(1, 0, 1001)], OWN: [(KIND, 250, 500)], LAYER: [(2, 300, 1001)]}, [(1, 1, 0, 250)]),
    ({1: [(1, 0, 1001)], LAYER: [(2, 0, 100)]}, []),
    # beyond the halo, where the sweep still finds shapes
    ({1: [(1, 1000, 1001)]}, []),
])
def test_visible_parts_of_the_strips(strips_by_child: Dict[int, List[Tuple[int, int, int]]],
                                     expected: List[Tuple[int, int, float, float]]):
    parts = strip_model().fringe_parts(LAYER, KIND, interval(strips_by_child))
    assert [(part.layer_index, part.strip.kind, part.near, part.far) for part in parts] == expected
    for part in parts:
        assert part.coupling.key == SideOverlapKey('2', '0', str(part.layer_index), str(part.strip.kind))
        assert part.cap_value == pytest.approx(
            4.0 * 50.0 / 1000 * (2 / math.pi) * (math.atan(0.6 * part.far / 1000) - math.atan(0.6 * part.near / 1000)),
            rel=1e-12, abs=0.0)


# NOTE: 0.7 µm on a grid of 1.5 nm, for example. The strip reaches the next grid point
@allure.parent_suite(parent_suite)
@allure.tag(*tags)
def test_fringe_ends_at_a_halo_between_grid_points():
    part, = strip_model(halo_dbu=466.5).fringe_parts(LAYER, KIND, interval({1: [(1, 0, 467)]}))
    assert (part.near, part.far) == (0, 466.5)


# NOTE: shapes without a capacitance to the edge, e.g. on its net, still shield those beyond them
@allure.parent_suite(parent_suite)
@allure.tag(*tags)
def test_uncoupled_shapes_shield():
    model = strip_model(uncoupled_kinds={7})
    parts = model.fringe_parts(LAYER, KIND, interval({0: [(1, 0, 1001)], 1: [(7, 100, 1001)]}))
    assert [(part.layer_index, part.near, part.far) for part in parts] == [(0, 0, 100)]
    assert model.sidewall_parts(LAYER, KIND, interval({LAYER: [(7, 100, 200), (1, 300, 400)]})) == []


# NOTE: the cutoff is of each visible part, not of the strip, and leaves out a capacitance equal to it
@allure.parent_suite(parent_suite)
@allure.tag(*tags)
def test_fringe_cutoff():
    beside = interval({1: [(1, 0, 1001)]})
    unit = strip_model(coefficient=1.0).fringe_parts(LAYER, KIND, beside)[0].cap_value
    assert strip_model(coefficient=FRINGE_CUTOFF / unit * (1 - 1e-9)).fringe_parts(LAYER, KIND, beside) == []
    assert len(strip_model(coefficient=FRINGE_CUTOFF / unit * (1 + 1e-9)).fringe_parts(LAYER, KIND, beside)) == 1

    in_two_parts = interval({0: [(1, 0, 1001)], 1: [(7, 400, 401)]})
    model = strip_model(coefficient=FRINGE_CUTOFF / unit * 1.5, uncoupled_kinds={7})
    assert model.fringe_parts(LAYER, KIND, in_two_parts) == []


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
@pytest.mark.parametrize('strips_by_child,expected', [
    ({}, []),
    ({1: [(1, 0, 100)], 3: [(1, 0, 100)]}, []),
    # the nearest one of the other shapes, whatever its kind
    ({LAYER: [(1, 300, 400), (2, 200, 300)]}, [(2, 200)]),
    # up to the halo
    ({LAYER: [(1, 1000, 1001)]}, [(1, 1000)]),
    # the shape itself only if it is nearer
    ({OWN: [(KIND, 300, 400), (KIND, 600, 700)]}, [(KIND, 300)]),
    ({OWN: [(KIND, 300, 400)], LAYER: [(1, 500, 600)]}, [(1, 500), (KIND, 300)]),
    ({OWN: [(KIND, 300, 400)], LAYER: [(1, 300, 600)]}, [(1, 300)]),
    ({OWN: [(KIND, 700, 800)], LAYER: [(1, 300, 600)]}, [(1, 300)]),
])
def test_sidewalls_to_the_nearest_shapes(strips_by_child: Dict[int, List[Tuple[int, int, int]]],
                                         expected: List[Tuple[int, int]]):
    parts = strip_model().sidewall_parts(LAYER, KIND, interval(strips_by_child))
    assert [(part.strip.kind, part.strip.near) for part in parts] == expected
    for part in parts:
        assert part.coupling.key == SidewallKey('2', '0', str(part.strip.kind))
        # NOTE: half of the pair, as the facing edge has the other half
        assert part.cap_value == pytest.approx(4.0 * 100.0 / (part.strip.near / 1000 + 0.1) / 2 / 1000,
                                               rel=1e-12, abs=0.0)


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
def test_no_sidewall_beyond_a_halo_between_grid_points():
    model = strip_model(halo_dbu=466.5)
    assert len(model.sidewall_parts(LAYER, KIND, interval({LAYER: [(1, 466, 467)]}))) == 1
    assert model.sidewall_parts(LAYER, KIND, interval({LAYER: [(1, 467, 468)]})) == []
