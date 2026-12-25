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
Reference cases of the resistance extraction: shapes whose resistances between terminals follow from the sheet
and via resistances alone, extracted without an LVS database through the KLayout solver.

Full-width terminals are equipotential, so between them the current in a uniform strip is uniform too.
Square counting replaces each terminal and each cut by the center of its bounding box instead
(see KLayout's pexSquareCountingRExtractor.h), and counts the squares between the centers.
"""

import itertools
import json
import logging
import math
from pathlib import Path
import sys
from typing import Collection, Dict, Optional, Sequence, Tuple

import allure
import klayout.db as kdb
import klayout.pex as klp
import pytest

from kpex.klayout._resistance_tech import KLayoutResistanceOptions
from kpex.klayout.rex_core import KLayoutResistanceSolver
from kpex.klayout.via_geometry import via_grid_scale
from kpex.rcx25.r.r_extractor import RExtractor
from kpex_protobuf.kpex.klayout.r_extractor_tech_pb2 import RExtractorTech
from kpex_protobuf.kpex.r.r_network_pb2 import RNetwork
from kpex_protobuf.kpex.request.pex_request_pb2 import RExtractionLayers, RExtractionRequest
from tests.common.guarded_command import run_guarded, supported_platform
from tests.common.resistance_requests import (
    PinSpecification, TerminalSpecification, add_net, klayout_solver, resistance_layers,
)
from tests.rcx25.rcx25_test_helpers import network_resistance, node_label


pytestmark = [allure.parent_suite("Unit Tests"), allure.tag("R", "RExtractor")]

SQUARE_COUNTING = RExtractorTech.ALGORITHM_SQUARE_COUNTING
TESSELATION = RExtractorTech.ALGORITHM_TESSELATION
ALGORITHMS = [pytest.param(SQUARE_COUNTING, id='square_counting'), pytest.param(TESSELATION, id='tessellation')]

UM = 1000  # DBU


def request_of(regions: Dict[int, kdb.Region],
               pins: Sequence[PinSpecification] = (),
               terminals: Sequence[TerminalSpecification] = (),
               layers: Optional[RExtractionLayers] = None,
               mosfet_gates: Collection[str] = (),
               mim_capacitor_plates: Collection[str] = ()) -> RExtractionRequest:
    """One net, on wires of 1 Ω per square unless layers are given, in a database unit of 1 nm"""
    request = RExtractionRequest(database_unit_um=0.001, layers=layers or resistance_layers([1.0]))
    add_net(request, regions, pins, terminals, net_name=None if pins else 'N', mosfet_gates=mosfet_gates,
            mim_capacitor_plates=mim_capacitor_plates)
    return request


def network_of(request: RExtractionRequest, algorithm: RExtractorTech.Algorithm, skip_simplify: bool = True) -> RNetwork:
    network, = RExtractor(klayout_solver(algorithm, skip_simplify)).extract(request).networks
    return network


def resistance(request: RExtractionRequest, label_a: str, label_b: str, algorithm: RExtractorTech.Algorithm,
               skip_simplify: bool = True) -> float:
    return network_resistance(network_of(request, algorithm, skip_simplify), label_a, label_b)


def strip(length: int, width: int = UM) -> kdb.Region:
    return kdb.Region(kdb.Box(0, 0, length, width))


@pytest.mark.parametrize('width_um, sheet_resistance', [(1, 1.0), (2, 1.0), (1, 0.125)])
def test_uniform_strip_between_terminals(width_um: int, sheet_resistance: float):
    # NOTE: the resistance scales with the sheet resistance and the inverse of the width
    width = width_um * UM
    request = request_of({0: strip(12 * UM, width)},
                         terminals=[(0, kdb.Box(0, 0, UM, width), 'A'), (0, kdb.Box(11 * UM, 0, 12 * UM, width), 'B')],
                         layers=resistance_layers([sheet_resistance]))
    assert resistance(request, 'A', 'B', TESSELATION) == pytest.approx(sheet_resistance * 10 / width_um, rel=1e-9)
    assert resistance(request, 'A', 'B', SQUARE_COUNTING) == pytest.approx(sheet_resistance * 11 / width_um, rel=1e-9)


@pytest.mark.parametrize('skip_simplify', [True, False])
@pytest.mark.parametrize('algorithm, expected', [
    pytest.param(TESSELATION, {'AB': 4.0, 'BC': 5.0, 'AC': 9.0}, id='tessellation'),
    pytest.param(SQUARE_COUNTING, {'AB': 5.0, 'BC': 6.0, 'AC': 11.0}, id='square_counting'),
])
def test_terminals_along_a_strip(algorithm: RExtractorTech.Algorithm, expected: Dict[str, float],
                                 skip_simplify: bool):
    # NOTE: the terminal in the middle is an equipotential region that the outer ones share, so its resistances add
    #       up to theirs. Simplifying the network must not change the resistances between terminals
    request = request_of({0: strip(12 * UM)}, terminals=[(0, kdb.Box(0, 0, UM, UM), 'A'),
                                                         (0, kdb.Box(5 * UM, 0, 6 * UM, UM), 'B'),
                                                         (0, kdb.Box(11 * UM, 0, 12 * UM, UM), 'C')])
    network = network_of(request, algorithm, skip_simplify)
    assert {pair: network_resistance(network, *pair) for pair in expected} == pytest.approx(expected, rel=1e-9)


def test_parallel_strips_between_terminal_bars():
    # NOTE: the bars are terminals, so each strip carries a uniform current: 10 squares of 1 µm in parallel
    #       to 5 squares of 2 µm. Not with square counting, which joins the strips at the centers of the bars
    bars = [kdb.Box(0, 0, UM, 5 * UM), kdb.Box(11 * UM, 0, 12 * UM, 5 * UM)]
    shapes = kdb.Region(bars[0]) + kdb.Region(bars[1])
    shapes.insert(kdb.Box(UM, 0, 11 * UM, UM))
    shapes.insert(kdb.Box(UM, 3 * UM, 11 * UM, 5 * UM))
    request = request_of({0: shapes}, terminals=[(0, bars[0], 'A'), (0, bars[1], 'B')])
    assert resistance(request, 'A', 'B', TESSELATION) == pytest.approx(10 * 5 / (10 + 5), rel=1e-9)


@pytest.mark.parametrize('algorithm', ALGORITHMS)
def test_parallel_cuts_between_ideal_sheets(algorithm: RExtractorTech.Algorithm):
    # NOTE: ideal sheets leave the cuts alone, each with its area resistance over its area, wherever it is:
    #       2 Ω·µm² over 1 µm² in parallel to 2 Ω·µm² over 3 µm²
    plate = kdb.Region(kdb.Box(0, 0, 10 * UM, 10 * UM))
    cuts = kdb.Region(kdb.Box(UM, UM, 2 * UM, 2 * UM))
    cuts.insert(kdb.Box(5 * UM, 5 * UM, 8 * UM, 6 * UM))
    request = request_of({0: plate, 1: plate.dup(), 2: cuts},
                         pins=[(0, UM // 2, UM // 2, 'A'), (1, 9 * UM + UM // 2, 9 * UM + UM // 2, 'B')],
                         layers=resistance_layers([0.0, 0.0], [(0, 1, 2.0)]))
    assert resistance(request, 'A', 'B', algorithm) == pytest.approx(1 / (1 / 2.0 + 3 / 2.0), rel=1e-9)


@pytest.mark.parametrize('algorithm', ALGORITHMS)
def test_cuts_in_series_between_ideal_sheets(algorithm: RExtractorTech.Algorithm):
    # NOTE: 1 Ω·µm² over 2 µm², then 3 Ω·µm² over 4 µm²
    plate = kdb.Region(kdb.Box(0, 0, 10 * UM, 10 * UM))
    request = request_of({0: plate, 1: plate.dup(), 2: plate.dup(),
                          3: kdb.Region(kdb.Box(0, 0, 2 * UM, UM)), 4: kdb.Region(kdb.Box(5 * UM, 5 * UM, 6 * UM, 9 * UM))},
                         pins=[(0, UM // 2, UM // 2, 'A'), (2, 9 * UM + UM // 2, 9 * UM + UM // 2, 'B')],
                         layers=resistance_layers([0.0, 0.0, 0.0], [(0, 1, 1.0), (1, 2, 3.0)]))
    assert resistance(request, 'A', 'B', algorithm) == pytest.approx(1.0 / 2 + 3.0 / 4, rel=1e-9)


def test_wide_rail_between_offset_contact_and_via_arrays():
    # Two ideal sheets feed a 1 Ω/square rail through 10 × 4 cuts of 0.1 Ω on either side of a 1 µm gap.
    # The rows facing each other are offset by 50 nm along the rail (#1170).
    rail = strip(4 * UM, 4100)

    def array(x: int, y: int) -> kdb.Region:
        return kdb.Region([kdb.Box(x + i, y + j, x + i + 300, y + j + 300)
                           for i in range(0, 4000, 400) for j in range(0, 1600, 400)])

    request = request_of({0: rail.dup(), 1: rail, 2: rail.dup(), 3: array(25, 50), 4: array(75, 2550)},
                         pins=[(0, 2 * UM, 2 * UM, 'A'), (2, 2 * UM, 2 * UM, 'B')],
                         layers=resistance_layers([0.0, 1.0, 0.0], [(0, 1, 0.009), (1, 2, 0.009)]))
    # Shorting the metal outside the gap leaves 40 cuts in parallel at each end and the full 4 µm width.
    # Keeping only ten straight paths through the 250 nm overlap of facing cuts gives the upper bound.
    lower = 2 * 0.1 / 40 + 1 / 4
    upper = (2 * 0.1 + 1 / 0.25) / 10
    assert lower < resistance(request, 'A', 'B', SQUARE_COUNTING) < upper


def test_strips_and_cut_in_series():
    # NOTE: 8 squares to the cut of 1 Ω·µm² over 1 µm², and 8 squares from it, between the edges of the terminals and
    #       the cut. Tessellation contacts a cut at a point, the center of its box. A smaller contact can only increase
    #       the resistance, which the triangles of the tessellation keep finite. Square counting counts from the
    #       centers of the terminals, half a square within them, to the edges of the cut, which contacts both strips
    #       across its area (#922)
    request = request_of({0: kdb.Region(kdb.Box(0, 0, 10 * UM, UM)), 1: kdb.Region(kdb.Box(9 * UM, 0, 19 * UM, UM)),
                          2: kdb.Region(kdb.Box(9 * UM, 0, 10 * UM, UM))},
                         terminals=[(0, kdb.Box(0, 0, UM, UM), 'A'), (1, kdb.Box(18 * UM, 0, 19 * UM, UM), 'B')],
                         layers=resistance_layers([1.0, 1.0], [(0, 1, 1.0)]))
    assert 8 + 1 + 8 < resistance(request, 'A', 'B', TESSELATION) < math.inf
    assert resistance(request, 'A', 'B', SQUARE_COUNTING) == pytest.approx(8.5 + 1 + 8.5, rel=1e-9)


@pytest.mark.parametrize('kind', [RExtractionLayers.Conductor.KIND_WIRE, RExtractionLayers.Conductor.KIND_WELL,
                                  RExtractionLayers.Conductor.KIND_SUBSTRATE], ids=['wire', 'well', 'substrate'])
def test_strip_at_45_degrees_with_the_default_options(kind: int):
    # NOTE: a strip 150 nm wide and 10 µm long, along x and at 45°, between pins 9.85 µm apart along it. Square
    #       counting along x halves the strip at 45°, as its length in x shrinks and its width grows by √2. By
    #       default, each net and layer of a wire, a well or the substrate takes tessellation for sloping edges
    #       (#889, #992), and square counting otherwise, which counts the squares between the pins along x exactly.
    #       The default mesh gives 0.44 % more at 45°, as the current spreads around the point pins. Implants have no
    #       sheet resistance. A label on a well is no contact (#1074), so the well has device terminals instead, bars
    #       across it 10 nm long around the points of the pins, from whose edges tessellation counts, 0.1 % less
    layers = resistance_layers([1.0])
    layers.conductors[0].kind = kind
    resistances = []
    for angle, (dx, dy) in ((0, (10 * UM, 0)), (45, (7071, 7071))):
        region = kdb.Region(kdb.Path([kdb.Point(0, 0), kdb.Point(dx, dy)], 150).polygon())
        if kind == RExtractionLayers.Conductor.KIND_WELL:
            rotate = kdb.ICplxTrans(1, angle, False, 0, 0)
            bars = [(0, next((region & kdb.Region(rotate * kdb.Polygon(kdb.Box(x - 5, -UM, x + 5, UM)))).each()), label)
                    for x, label in ((75, 'A'), (9925, 'B'))]
            request = request_of({0: region}, terminals=bars, layers=layers)
        else:
            pins = [(0, round(dx * t), round(dy * t), label) for t, label in ((0.0075, 'A'), (0.9925, 'B'))]
            request = request_of({0: region}, pins=pins, layers=layers)
        network, = RExtractor(KLayoutResistanceSolver()).extract(request).networks
        resistances.append(network_resistance(network, 'A', 'B'))
    along_x, sloping = resistances
    assert along_x == pytest.approx(9850 / 150, rel=1e-9)
    assert sloping == pytest.approx(along_x, rel=0.005)


def test_pins_at_the_ends_of_a_strip():
    # NOTE: square counting takes the current parallel to the strip, from point to point. A point contact can only
    #       increase the resistance over a contact across the whole end
    request = request_of({0: strip(12 * UM)}, pins=[(0, 0, UM // 2, 'A'), (0, 12 * UM, UM // 2, 'B')])
    assert resistance(request, 'A', 'B', SQUARE_COUNTING) == pytest.approx(12.0, rel=1e-9)
    assert 12.0 < resistance(request, 'A', 'B', TESSELATION) < math.inf


@pytest.mark.parametrize('gap', [1, UM])
def test_gap_between_terminals(gap: int):
    # NOTE: down to the smallest gap on the grid, 1 DBU: 1 mΩ at 1 Ω per square over 1 µm
    request = request_of({0: strip(2 * UM + gap)},
                         terminals=[(0, kdb.Box(0, 0, UM, UM), 'A'), (0, kdb.Box(UM + gap, 0, 2 * UM + gap, UM), 'B')])
    assert resistance(request, 'A', 'B', TESSELATION) == pytest.approx(gap / UM, rel=1e-9)
    assert resistance(request, 'A', 'B', SQUARE_COUNTING) == pytest.approx((gap + UM) / UM, rel=1e-9)


@pytest.mark.parametrize('width', [1, 2])
def test_strip_of_extreme_aspect_ratio(width: int):
    # NOTE: the narrowest strips on the grid, with terminals of one square, 10⁴ DBU apart. KLayout's triangulation
    #       fails with an internal error on 1 and 2 DBU wide strips 10⁶ DBU long (KLayout 0.30.14)
    length = 10 * UM
    request = request_of({0: strip(length, width)},
                         terminals=[(0, kdb.Box(0, 0, width, width), 'A'),
                                    (0, kdb.Box(length - width, 0, length, width), 'B')])
    assert resistance(request, 'A', 'B', TESSELATION) == pytest.approx((length - 2 * width) / width, rel=1e-9)
    assert resistance(request, 'A', 'B', SQUARE_COUNTING) == pytest.approx((length - width) / width, rel=1e-9)


@pytest.mark.parametrize('algorithm', ALGORITHMS)
def test_net_of_fewer_than_two_terminals(algorithm: RExtractorTech.Algorithm):
    # NOTE: no resistor without two terminals, and no node without one
    one = network_of(request_of({0: strip(12 * UM)}, terminals=[(0, kdb.Box(0, 0, UM, UM), 'A')]), algorithm)
    assert ([node_label(node) for node in one.nodes], list(one.elements)) == (['A'], [])
    none = network_of(request_of({0: strip(12 * UM)}), algorithm)
    assert (list(none.nodes), list(none.elements)) == ([], [])


@pytest.mark.parametrize('algorithm', ALGORITHMS)
def test_empty_region_changes_nothing(algorithm: RExtractorTech.Algorithm):
    terminals = [(0, kdb.Box(0, 0, UM, UM), 'A'), (0, kdb.Box(11 * UM, 0, 12 * UM, UM), 'B')]
    layers = resistance_layers([1.0, 1.0], [(0, 1, 1.0)])
    alone = request_of({0: strip(12 * UM)}, terminals=terminals, layers=layers)
    with_empty = request_of({0: strip(12 * UM), 1: kdb.Region(), 2: kdb.Region()}, terminals=terminals, layers=layers)
    assert network_of(with_empty, algorithm) == network_of(alone, algorithm)


@pytest.mark.parametrize('algorithm, within', [
    pytest.param(TESSELATION, 2.0, id='tessellation'),
    pytest.param(SQUARE_COUNTING, 3.0, id='square_counting'),
])
def test_disconnected_pieces(algorithm: RExtractorTech.Algorithm, within: float):
    pieces = strip(4 * UM) + strip(4 * UM).moved(6 * UM, 0)
    request = request_of({0: pieces}, terminals=[(0, kdb.Box(0, 0, UM, UM), 'A'), (0, kdb.Box(3 * UM, 0, 4 * UM, UM), 'B'),
                                                 (0, kdb.Box(6 * UM, 0, 7 * UM, UM), 'C'),
                                                 (0, kdb.Box(9 * UM, 0, 10 * UM, UM), 'D')])
    network = network_of(request, algorithm)
    assert network_resistance(network, 'A', 'B') == pytest.approx(within, rel=1e-9)
    assert network_resistance(network, 'C', 'D') == pytest.approx(within, rel=1e-9)
    assert network_resistance(network, 'B', 'C') == math.inf


# NOTE: ideal contacts across the wire at both pins have the squares between them, and can only lower the resistance, so
#       these are a lower bound of it. Tessellation of convex metal had no limit of the triangle size, and two pins
#       1 square apart had 0.823 (45°) and 0.709 squares. At a small part of the width, at about one width, and where
#       the current is uniform on most of the way
@pytest.mark.parametrize('squares', [0.05, 0.5, 1.0, 2.0, 10.0])
@pytest.mark.parametrize('metal, start, square', [
    pytest.param(kdb.Region(kdb.Polygon([kdb.Point(0, 0), kdb.Point(-700, 700), kdb.Point(27300, 28700),
                                         kdb.Point(28000, 28000)])), kdb.Point(9650, 10350), kdb.Vector(700, 700),
                 id='straight wire at 45°'),
    pytest.param(kdb.Region(kdb.Polygon([kdb.Point(0, 0), kdb.Point(0, UM), kdb.Point(40 * UM, UM),
                                         kdb.Point(41 * UM, 0)])), kdb.Point(20 * UM, UM // 2), kdb.Vector(UM, 0),
                 id='sloping end'),
])
def test_pins_close_to_each_other_on_convex_metal(metal: kdb.Region, start: kdb.Point, square: kdb.Vector,
                                                  squares: float):
    end = start + square * squares
    request = request_of({0: metal}, pins=[(0, start.x, start.y, 'A'), (0, end.x, end.y, 'B')])
    network, = RExtractor(KLayoutResistanceSolver()).extract(request).networks
    assert network_resistance(network, 'A', 'B') >= squares


def with_pad(size: int) -> kdb.Region:
    """A wire of 1 µm x 40 µm along the x-axis that ends in a pad of the size, with a sloping edge at its far end"""
    pad = kdb.Polygon([kdb.Point(40 * UM, -size // 2), kdb.Point(40 * UM, UM + size // 2),
                       kdb.Point(40 * UM + size, UM + size // 2), kdb.Point(41 * UM + size, -size // 2)])
    return (strip(40 * UM) + kdb.Region(pad)).merged()


# NOTE: as in test_pins_close_to_each_other_on_convex_metal, with a pad on the same sheet of metal. The mesh gets coarser
#       with the area of the pad, so two pins had up to 0.86 squares less than the wire between them (#1059). The pads range
#       from hardly wider than the wire, where its average width is still a good measure, to 500 times its width. The
#       angles include those of edges off the grid, whose points the mesh has to share, and pins at an edge of the wire
@pytest.mark.parametrize('across', [0.5, 0.1], ids=['in the middle', 'near an edge'])
@pytest.mark.parametrize('angle', [0, 26.565, 45, 90, 137.3, 270])
@pytest.mark.parametrize('pad', [2 * UM, 20 * UM, 500 * UM])
def test_pins_on_a_wire_with_a_pad(pad: int, angle: float, across: float):
    placed = kdb.ICplxTrans(1, angle, False, 0, 0)
    metal = with_pad(pad).transformed(placed)
    positions = [20.0, 20.05, 20.5, 21.5, 23.5, 33.5]
    pins = [placed * kdb.Point(round(x * UM), round(across * UM)) for x in positions]
    request = request_of({0: metal}, pins=[(0, pin.x, pin.y, str(x)) for pin, x in zip(pins, positions)])
    network, = RExtractor(KLayoutResistanceSolver()).extract(request).networks
    for a, b in itertools.combinations(positions, 2):
        # The pins are on the grid, up to 1 DBU closer to each other along the wire
        assert network_resistance(network, str(a), str(b)) >= b - a - 0.002, (a, b)


# NOTE: pins exactly on the edges of a 0.2 µm wire, at its corners and 1 DBU beside them. The mesh has points on an
#       edge at multiples of a quarter of the width from the foot of a pin. KLayout fails to triangulate the wire if one of
#       them meets another pin on the edge up to rounding
@pytest.mark.parametrize('angle', [0, 45, 90, 120.6, 153.6])
def test_pins_on_the_edges_of_a_wire_with_a_pad(angle: float, caplog: pytest.LogCaptureFixture):
    placed, width = kdb.ICplxTrans(1, angle, False, 0, 0), 200
    sheet = placed * kdb.Polygon([
        kdb.Point(0, 0), kdb.Point(0, width), kdb.Point(8000, width), kdb.Point(8000, 20000), kdb.Point(28000, 20000),
        kdb.Point(28200, 0)])
    positions = [(0, 0), (0, width), (1, width), (1000, width // 2), (1050, 0), (1050, width), (1300, 1), (1900, 0)]
    # At an angle, the ends of the wire and the pins round to the grid, some to beside the metal
    pins = [(placed * kdb.Point(x, y), x) for x, y in positions if sheet.inside(placed * kdb.Point(x, y))]
    request = request_of({0: kdb.Region(sheet)}, pins=[(0, pin.x, pin.y, f'P{i}') for i, (pin, _) in enumerate(pins)])
    with caplog.at_level(logging.WARNING):
        network, = RExtractor(KLayoutResistanceSolver()).extract(request).networks
    assert "KLayout's tessellation" not in caplog.text
    for (i, (_, x)), (j, (_, other)) in itertools.combinations(enumerate(pins), 2):
        squares = (abs(x - other) - (2 if angle % 90 else 0)) / width
        assert network_resistance(network, f'P{i}', f'P{j}') >= squares, (i, j)


# NOTE: KLayout fails to triangulate a wire with a pin up to 0.07 DBU beside a sloping edge, but not with one on the
#       edge or further away (#1071). KPEX counted squares instead, which gave down to 2.3 for 5 squares at 44°. The wire is
#       0.2 µm wide, with the second pin on its center line. With a pad, it needs the finer mesh, too
@pytest.mark.parametrize('pad', [False, True])
@pytest.mark.parametrize('end, pin, other, distance', [
    ((5726, 5587), (1483, 1447), (4511, 4541), 0.0001),
    ((3001, 2000), (1505, 1003), (2345, 1683), 0.0008),
    ((5726, 5587), (1483, 1448), (4511, 4541), 0.7),
    ((4000, 3000), (1000, 750), (3140, 2480), 0),
])
def test_pin_beside_a_sloping_edge(end: Tuple[int, int], pin: Tuple[int, int], other: Tuple[int, int],
                                   distance: float, pad: bool, caplog: pytest.LogCaptureFixture):
    along = kdb.DVector(*end) / math.hypot(*end)
    across = kdb.DVector(-along.y, along.x)
    from_start, to_other = kdb.DVector(*pin), kdb.DVector(other[0] - pin[0], other[1] - pin[1])
    assert across.sprod(from_start) == pytest.approx(distance, abs=0.05 if distance > 0.1 else 5e-5)
    origin, far = kdb.DPoint(0, 0), kdb.DPoint(*end)
    outline = [origin, origin + across * 200, far + across * 200]
    if pad:
        outline += [far + across * 20000, far + across * 20000 + along * 20000, far + along * 20000]
    outline.append(far)
    metal = kdb.Region(kdb.DPolygon(outline).to_itype(1))
    with caplog.at_level(logging.WARNING):
        network, = RExtractor(KLayoutResistanceSolver()).extract(
            request_of({0: metal}, pins=[(0, *pin, 'A'), (0, *other, 'B')])).networks
    assert "KLayout's tessellation" not in caplog.text
    assert network_resistance(network, 'A', 'B') >= along.sprod(to_other) / 200


def write_resistances(outline: Sequence[Tuple[int, int]], pins: Sequence[Tuple[int, int]], path: str):
    """Extracts one conductor, and writes the resistance between each two of its pins as JSON"""
    metal = kdb.Region(kdb.Polygon([kdb.Point(x, y) for x, y in outline]))
    request = request_of({0: metal}, pins=[(0, x, y, f'P{i}') for i, (x, y) in enumerate(pins)])
    network, = RExtractor(KLayoutResistanceSolver()).extract(request).networks
    Path(path).write_text(json.dumps([[i, j, network_resistance(network, f'P{i}', f'P{j}')]
                                      for i, j in itertools.combinations(range(len(pins)), 2)]), encoding='utf-8')


# NOTE: with pins 1 DBU from an edge or from each other, KLayout's tessellation refined the mesh without end, at about
#       1 GB per second (#1075). Without the guard, a regression would use up the memory of the computer. These
#       extractions take about 160 MB
@supported_platform
@pytest.mark.parametrize('width, along, outline, pins', [
    pytest.param(100, (0.5 ** 0.5, 0.5 ** 0.5), [(0, 0), (-71, 71), (2051, 2192), (2192, 2192)],
                 [(70, 71), (353, 354), (354, 354), (1325, 1327)], id='wire at 45°'),
    pytest.param(200, (1, 0), [(0, 0), (0, 200), (6000, 200), (6000, 6200), (12000, 6200), (12200, 0)],
                 [(850, 199), (1200, 200), (2000, 0), (2216, 1)], id='wire with a pad'),
])
def test_pins_close_to_edges_and_each_other_need_little_memory(
        tmp_path: Path, width: int, along: Tuple[float, float], outline: Sequence[Tuple[int, int]],
        pins: Sequence[Tuple[int, int]]):
    code = ('from tests.rcx25.resistance_reference_test import write_resistances\n'
            f'write_resistances({outline!r}, {pins!r}, {str(tmp_path / "resistances.json")!r})')
    result = run_guarded(tmp_path / 'run', sys.executable, '-c', code, memory='1G')
    log = tmp_path / 'run/worker.log'
    assert result.returncode == 0, result.stderr + (log.read_text(encoding='utf-8') if log.exists() else '')
    for i, j, resistance in json.loads((tmp_path / 'resistances.json').read_text(encoding='utf-8')):
        distance = abs(sum((b - a) * d for a, b, d in zip(pins[i], pins[j], along)))
        # The grid moves the pins and edges by up to 1 DBU
        assert resistance >= (distance - 1) / width, (pins[i], pins[j])


# NOTE: the cross-sections at the pins and the squares of the arms between them and the corner of the bend are a lower
#       bound, too, and the corner itself has 0.559 squares (see BEND_SQUARES in tests/klayout/rex_core_test.py). A
#       coarse mesh far from the pins lets the current cut the corner, and there were 14.7 squares
def test_bend_between_pins_on_a_wire_with_a_pad():
    corner = kdb.Region(kdb.Polygon([kdb.Point(0, 0), kdb.Point(0, 20 * UM), kdb.Point(UM, 20 * UM), kdb.Point(UM, 0)]))
    request = request_of({0: (with_pad(20 * UM) + corner).merged()},
                         pins=[(0, UM // 2, 9 * UM, 'A'), (0, 9 * UM, UM // 2, 'B')])
    network, = RExtractor(KLayoutResistanceSolver()).extract(request).networks
    assert network_resistance(network, 'A', 'B') >= 8 + 0.559 + 8


# NOTE: vias contact the metal at their centers, as pins do. KLayout can aggregate those within a merge distance, here a
#       pair of them 0.4 µm apart, to one at their common center. A cut with diagonal edges refines the grid of all shapes
@pytest.mark.parametrize('merge_distance, octagonal', [(0.0, False), (0.0, True), (0.5, False)])
def test_vias_on_a_wire_with_a_pad(merge_distance: float, octagonal: bool):
    def cut(x: float) -> kdb.Polygon:
        box = kdb.Polygon(kdb.Box(-50, -50, 50, 50).moved(round(x * UM), UM // 2))
        return box.sized(15, 15, 0) if octagonal else box

    cuts = kdb.Region([cut(x) for x in ((20, 21, 21.4) if merge_distance else (20, 21.2))])
    islands = kdb.Region([kdb.Box(19800, 0, 20200, UM), kdb.Box(20800, 0, 21600, UM)])
    request = request_of({0: with_pad(20 * UM), 1: islands, 2: cuts},
                         pins=[(1, 20 * UM, UM // 2, 'A'), (1, 21200, UM // 2, 'B')],
                         layers=resistance_layers([1.0, 0.0], [(0, 1, 0.0)]))
    options = KLayoutResistanceOptions(via_merge_distance=merge_distance)
    network, = RExtractor(KLayoutResistanceSolver(options)).extract(request).networks
    assert 1.2 <= network_resistance(network, 'A', 'B') < 2


def test_pin_on_a_via_of_a_wire_with_a_pad():
    # NOTE: the two contacts at one point are one node, which stays connected to the other pin
    center = kdb.Point(20 * UM, UM // 2)
    request = request_of({0: with_pad(20 * UM), 1: kdb.Region(kdb.Box(19 * UM, 0, 21 * UM, UM)),
                          2: kdb.Region(kdb.Box(center - kdb.Vector(50, 50), center + kdb.Vector(50, 50)))},
                         pins=[(0, center.x, center.y, 'A'), (1, center.x, center.y, 'B'), (0, 25 * UM, UM // 2, 'C')],
                         layers=resistance_layers([1.0, 1.0], [(0, 1, 0.01)]))
    network, = RExtractor(KLayoutResistanceSolver()).extract(request).networks
    assert network_resistance(network, 'A', 'B') == pytest.approx(1.0, rel=1e-9)  # of the via of 0.01 µm²
    assert network_resistance(network, 'A', 'C') >= 5
    assert network_resistance(network, 'B', 'C') == pytest.approx(1 + network_resistance(network, 'A', 'C'), rel=1e-9)


# NOTE: KLayout takes a sheet resistance below 1e-10 Ω as ideal
@pytest.mark.parametrize('sheet_resistance, scale', [(1e-11, 0.0), (1e-3, 1e-3), (1e3, 1e3)])
def test_sheet_resistance_of_a_wire_with_a_pad(sheet_resistance: float, scale: float):
    def between_pins(value: float) -> float:
        request = request_of({0: with_pad(20 * UM)}, pins=[(0, 20 * UM, UM // 2, 'A'), (0, 21 * UM, UM // 2, 'B')],
                             layers=resistance_layers([value]))
        network, = RExtractor(KLayoutResistanceSolver()).extract(request).networks
        return network_resistance(network, 'A', 'B')

    assert between_pins(sheet_resistance) == pytest.approx(scale * between_pins(1.0), rel=1e-9)


# NOTE: the caller's mesh stays as it is, with a given area limit as well as with an explicit algorithm
@pytest.mark.parametrize('options', [
    KLayoutResistanceOptions(delaunay_amax=5.0),
    KLayoutResistanceOptions(wire_algorithm=TESSELATION, delaunay_amax=5.0),
], ids=['given limit', 'explicit algorithm'])
def test_given_mesh_of_a_wire_with_a_pad(options: KLayoutResistanceOptions):
    metal, pins = with_pad(20 * UM), [kdb.Point(20 * UM, UM // 2), kdb.Point(21 * UM, UM // 2)]
    request = request_of({0: metal}, pins=[(0, pin.x, pin.y, label) for pin, label in zip(pins, 'AB')])
    network, = RExtractor(KLayoutResistanceSolver(options)).extract(request).networks
    conductor = klp.RExtractorTechConductor()
    conductor.layer, conductor.resistance = 0, 1.0
    conductor.algorithm = klp.Algorithm.Tesselation
    conductor.triangulation_min_b, conductor.triangulation_max_area = options.delaunay_b, options.delaunay_amax
    tech = klp.RExtractorTech()
    tech.add_conductor(conductor)
    native = klp.RNetExtractor(0.001).extract(tech, {0: metal}, {0: pins}, {})
    element, = native.each_element()
    assert network_resistance(network, 'A', 'B') == pytest.approx(element.resistance(), rel=1e-12)


# A MOSFET gate contacts its gate poly along the line from the source edge to the drain edge at half the channel
# width, as the far end of a gate with a uniform current along its width does (see RExtractor.terminal_contacts).
# Here on 1 µm long channels across the 1 µm wide poly, whose width is along the strip.

def test_gate_fed_through_another_gate():
    # NOTE: the poly of the gate G1 carries the current from the pin A to the gate G2 beyond it, as on a poly line
    #       through a row of transistors. Its line across the strip passes the current on: 14 squares to the line of
    #       G1, 29 to that of G2, and 15 between them
    gates = [(0, kdb.Box(10 * UM, 0, 20 * UM, UM), 'G1'), (0, kdb.Box(25 * UM, 0, 35 * UM, UM), 'G2')]
    request = request_of({0: strip(40 * UM)}, pins=[(0, UM, UM // 2, 'A')], terminals=gates,
                         mosfet_gates=['G1', 'G2'])
    network = network_of(request, SQUARE_COUNTING)
    expected = {('A', 'G1'): 14.0, ('A', 'G2'): 29.0, ('G1', 'G2'): 15.0}
    assert {pair: network_resistance(network, *pair) for pair in expected} == pytest.approx(expected, rel=1e-9)


# NOTE: the line of a gate of odd width lies between two database units. Rounded to either one, the resistance would
#       depend on the orientation (#1049), which also reverses the feed. A cut with diagonal edges, here beyond the gate
#       and without current, refines the grid of all shapes. The width of 1 DBU is the smallest
@pytest.mark.parametrize('with_diagonal_cut', [False, True], ids=['database grid', 'refined grid'])
@pytest.mark.parametrize('width', [1, 999, 1000, 1001])
def test_line_of_a_gate_of_odd_width(width: int, with_diagonal_cut: bool):
    cut = kdb.Region(kdb.Polygon([kdb.Point(1405, 40), kdb.Point(1435, 75), kdb.Point(1405, 110), kdb.Point(1370, 75)]))
    assert via_grid_scale(cut.each()) > 1
    for trans in (kdb.Trans.R0, kdb.Trans.R90, kdb.Trans.R180, kdb.Trans.R270):
        poly = kdb.Region(kdb.Box(0, 0, 1500, 150)).transformed(trans)
        regions = {0: poly, 1: poly, 2: cut.transformed(trans)} if with_diagonal_cut else {0: poly}
        pin = trans * kdb.Point(100, 75)
        request = request_of(regions, pins=[(0, pin.x, pin.y, 'A')],
                             terminals=[(0, kdb.Box(200, 0, 200 + width, 150).transformed(trans), 'G')],
                             layers=resistance_layers([1.0, 1.0], [(0, 1, 1.0)] if with_diagonal_cut else ()),
                             mosfet_gates=['G'])
        assert resistance(request, 'A', 'G', SQUARE_COUNTING) == pytest.approx((100 + width / 2) / 150, rel=1e-9)


def test_line_of_a_gate_of_odd_width_beside_a_step_of_the_poly():
    # NOTE: the poly widens from 150 to 300 nm at half the channel width, rounded down, as over a drift region beyond the
    #       drain edge. The line half a database unit further lies only in the wide part. The current runs 602 nm along the
    #       narrow part, and half a nanometer on over a width between that of the channel and that of the poly
    readings = []
    for trans in (kdb.Trans.R0, kdb.Trans.R90, kdb.Trans.R180, kdb.Trans.R270):
        poly = kdb.Region([kdb.Box(0, 0, 1500, 150), kdb.Box(702, 0, 1500, 300)]).merged().transformed(trans)
        pin = trans * kdb.Point(100, 75)
        request = request_of({0: poly}, pins=[(0, pin.x, pin.y, 'A')],
                             terminals=[(0, kdb.Box(200, 0, 1205, 150).transformed(trans), 'G')], mosfet_gates=['G'])
        readings.append(resistance(request, 'A', 'G', SQUARE_COUNTING))
    assert 602 / 150 + 0.5 / 300 <= min(readings)
    assert max(readings) <= 602.5 / 150 * (1 + 1e-9)
    assert readings == pytest.approx([readings[0]] * 4, rel=1e-9)


@pytest.mark.parametrize('offset', [None, 1, 10, 100])
def test_gate_in_a_zone_grid(offset: Optional[int]):
    # NOTE: two pins beside the line of the gate, closer to each other along the strip than across it, put the gate in
    #       the zone grid around them, whose lines through the pins change with their offset from the line of the gate.
    #       Without current, they leave the current from the pin A to the line across the strip uniform, and the
    #       resistance of 14 squares that it has without them (None). Up to 13 DBU, a line across the strip through a
    #       contact at the center of the channel would bridge more squares toward the pins than it keeps, so it would
    #       end before them (see _lines_of_contact in _square_counting), and the resistance would depend on the offset
    pins = [(0, UM, UM // 2, 'A')]
    if offset is not None:
        pins += [(0, 15 * UM - offset, UM // 10, 'C'), (0, 15 * UM + offset, 9 * UM // 10, 'D')]
    request = request_of({0: strip(30 * UM)}, pins=pins, terminals=[(0, kdb.Box(10 * UM, 0, 20 * UM, UM), 'G')],
                         mosfet_gates=['G'])
    assert resistance(request, 'A', 'G', SQUARE_COUNTING) == pytest.approx(14.0, rel=1e-9)


@pytest.mark.parametrize('overlap', [-1, 0, 1], ids=['gap', 'touch', 'overlap'])
def test_side_join_extends_and_merges_two_contact_zones(overlap: int):
    # Each pin A and B forms a zone with the branch above it. L and R keep those branches in the network.
    # The lower branch reaches into both zones only when its projection overlaps theirs by at least one DBU.
    width = 4000 + 2 * overlap
    metal = kdb.Region([kdb.Box(0, 0, 10000, 1000), kdb.Box(1000, 1000, 3000, 5000),
                        kdb.Box(7000, 1000, 9000, 5000), kdb.Box(3000 - overlap, -9000, 7000 + overlap, 0)]).merged()
    request = request_of({0: metal}, pins=[(0, 1000, 500, 'A'), (0, 9000, 500, 'B'), (0, 2000, 4000, 'L'),
                                           (0, 8000, 4000, 'R'), (0, 5000, -width, 'C')])
    network = network_of(request, SQUARE_COUNTING)
    # Subtract the one square from C up to the join, regardless of the branch width.
    left = network_resistance(network, 'A', 'C') - 1
    right = network_resistance(network, 'B', 'C') - 1
    across = network_resistance(network, 'A', 'B')
    assert 0 < left < across < math.inf
    assert left == pytest.approx(right, rel=1e-9)
    if overlap > 0:
        # A single grid offers a path between the pins that bypasses the lower join.
        assert left + right > across * (1 + 1e-9)
    else:
        # Between separate zones the join represents an entire cross-section in series.
        assert left + right == pytest.approx(across, rel=1e-9)


# A plate of a MIM capacitor contacts its conductor across its area, as one node with the pins and vias on it (see
# RExtractor.terminal_contacts). Here mostly on 1 µm wide strips, across their whole width

SLOPING_END = kdb.Region(kdb.Polygon([kdb.Point(40 * UM, 0), kdb.Point(41 * UM, UM), kdb.Point(40 * UM, UM)]))


# NOTE: a sloping edge anywhere on the conductor tessellates it, while the current between the plates stays uniform
@pytest.mark.parametrize('metal', [
    pytest.param(strip(40 * UM), id='rectilinear'),
    pytest.param((strip(40 * UM) + SLOPING_END).merged(), id='with a sloping end'),
    pytest.param(with_pad(20 * UM), id='with a pad'),
])
def test_plates_along_a_strip(metal: kdb.Region):
    # NOTE: 6 and 10 squares between the edges of the plates. The 10 squares of the middle one, which the current from P
    #       to R would take otherwise, are one node. Between their centers, there were 12, 17.5 and 29.5 squares
    plates = [(0, kdb.Box(2 * UM, 0, 4 * UM, UM), 'P'), (0, kdb.Box(10 * UM, 0, 20 * UM, UM), 'Q'),
              (0, kdb.Box(30 * UM, 0, 35 * UM, UM), 'R')]
    request = request_of({0: metal}, terminals=plates, mim_capacitor_plates=['P', 'Q', 'R'])
    network, = RExtractor(KLayoutResistanceSolver()).extract(request).networks
    expected = {('P', 'Q'): 6.0, ('Q', 'R'): 10.0, ('P', 'R'): 16.0}
    assert {pair: network_resistance(network, *pair) for pair in expected} == pytest.approx(expected, rel=1e-6)


def test_pin_inside_a_plate_on_tessellated_metal_with_a_slot():
    metal = with_pad(20 * UM) - kdb.Region(kdb.Box(12 * UM, UM // 4, 18 * UM, 3 * UM // 4))
    plates = [(0, kdb.Box(9 * UM, 0, 10 * UM, UM), 'P'), (0, kdb.Box(20 * UM, 0, 21 * UM, UM), 'Q')]
    request = request_of({0: metal}, pins=[(0, 9500, 500, 'A')], terminals=plates, mim_capacitor_plates=['P', 'Q'])
    network, = RExtractor(KLayoutResistanceSolver()).extract(request).networks
    assert network_resistance(network, 'A', 'P') == 0
    # Equipotential cross-sections at both ends of the slot would give 4 full-width and 6 half-width µm.
    # Extending the slot all the way between the plates would leave half the width for all 10 µm.
    between = network_resistance(network, 'P', 'Q')
    assert 4 + 6 / 0.5 < between < 10 / 0.5
    assert network_resistance(network, 'A', 'Q') == pytest.approx(between, rel=1e-9)


# NOTE: as between two pins (see test_pins_close_to_each_other_on_convex_metal), the squares of the gap are a lower
#       bound. The plate leaves two convex pieces of the strip. With few triangles between them, the pin 1 µm from the
#       plate had 0.558 squares to it, and 0.571 with a pad at the end of the strip (#1059)
@pytest.mark.parametrize('metal', [
    pytest.param((strip(40 * UM) + SLOPING_END).merged(), id='with a sloping end'),
    pytest.param(with_pad(20 * UM), id='with a pad'),
])
@pytest.mark.parametrize('from_edge', [UM // 2, UM // 10], ids=['in the middle', 'near an edge'])
@pytest.mark.parametrize('gap', [UM // 20, UM // 4, UM // 2, UM, 2 * UM, 5 * UM])
def test_pin_beside_a_plate_on_tessellated_metal(metal: kdb.Region, gap: int, from_edge: int):
    for x in (10 * UM - gap, 20 * UM + gap):
        request = request_of({0: metal}, pins=[(0, x, from_edge, 'A')],
                             terminals=[(0, kdb.Box(10 * UM, 0, 20 * UM, UM), 'P')], mim_capacitor_plates=['P'])
        network, = RExtractor(KLayoutResistanceSolver()).extract(request).networks
        assert network_resistance(network, 'A', 'P') >= gap / UM


# NOTE: plates that touch each other are one node, with the resistances of a single plate across both. KLayout's
#       tessellation keeps only the node of one of them, which left the others open (#1070). On the sheet with a pad,
#       they kept the mesh of the whole sheet too coarse, also where they lie behind another plate
@pytest.mark.parametrize('metal', [
    pytest.param(strip(40 * UM), id='rectilinear'),
    pytest.param((strip(40 * UM) + SLOPING_END).merged(), id='with a sloping end'),
    pytest.param(with_pad(20 * UM), id='with a pad'),
])
@pytest.mark.parametrize('first, second', [
    pytest.param(kdb.Box(10 * UM, 0, 15 * UM, UM), kdb.Box(15 * UM, 0, 20 * UM, UM), id='abutting'),
    pytest.param(kdb.Box(10 * UM, 0, 16 * UM, UM), kdb.Box(14 * UM, 0, 20 * UM, UM), id='overlapping'),
    pytest.param(kdb.Box(12 * UM, 200, 14 * UM, 800), kdb.Box(10 * UM, 0, 20 * UM, UM), id='nested'),
])
def test_plates_that_touch_each_other(metal: kdb.Region, first: kdb.Box, second: kdb.Box):
    pins = [(0, 21 * UM, UM // 2, 'A'), (0, 22 * UM, UM // 2, 'B'), (0, 5 * UM, UM // 2, 'C')]
    behind = (0, kdb.Box(2 * UM, 0, 4 * UM, UM), 'S')

    def resistances(*plates: TerminalSpecification) -> Dict[Tuple[str, str], float]:
        names = [name for _, _, name in (behind, *plates)]
        request = request_of({0: metal}, pins=pins, terminals=[behind, *plates], mim_capacitor_plates=names)
        network, = RExtractor(KLayoutResistanceSolver()).extract(request).networks
        return {pair: network_resistance(network, *pair)
                for pair in itertools.combinations([pin[-1] for pin in pins] + names, 2)}

    single = resistances((0, first + second, 'P'))
    assert single['A', 'B'] >= 1 and single['A', 'P'] >= 1
    both = resistances((0, first, 'P'), (0, second, 'Q'))
    assert both.pop(('P', 'Q')) == 0
    expected = {pair: single[tuple('P' if name == 'Q' else name for name in pair)] for pair in both}
    assert both == pytest.approx(expected, rel=1e-9)


# NOTE: also at a corner only, where the metal beside the plates is one piece. The squares of the wire stay a lower bound
#       of the resistance to a pin and between pins
def test_plates_that_touch_at_a_corner():
    plates = [(0, kdb.Box(18 * UM, 0, 19 * UM, UM // 2), 'P'), (0, kdb.Box(19 * UM, UM // 2, 20 * UM, UM), 'Q')]
    request = request_of({0: with_pad(20 * UM)}, pins=[(0, 21 * UM, UM // 2, 'A'), (0, 22 * UM, UM // 2, 'B')],
                         terminals=plates, mim_capacitor_plates=['P', 'Q'])
    network, = RExtractor(KLayoutResistanceSolver()).extract(request).networks
    assert network_resistance(network, 'P', 'Q') == 0
    assert network_resistance(network, 'A', 'B') >= 1
    assert network_resistance(network, 'A', 'P') >= 1


def test_given_mesh_limit_beside_a_plate():
    # NOTE: the automatic limit, about 0.1 µm² here, must not replace a given one. The resistance of a pin grows where a
    #       finer mesh resolves how the current spreads around it
    request = request_of({0: (strip(40 * UM) + SLOPING_END).merged()}, pins=[(0, 21 * UM, UM // 2, 'A')],
                         terminals=[(0, kdb.Box(10 * UM, 0, 20 * UM, UM), 'P')], mim_capacitor_plates=['P'])
    automatic, fine, finer = (
        network_resistance(network, 'A', 'P') for limit in (0.0, 0.01, 0.001)
        for network in RExtractor(KLayoutResistanceSolver(KLayoutResistanceOptions(delaunay_amax=limit))
                                  ).extract(request).networks)
    assert 1.0 <= automatic < fine < finer


# NOTE: current that only passes under a plate sees no resistance of the metal there, as the plate is one node: 2 of the
#       4 squares between the ends of the strip are below it
def test_current_that_passes_under_a_plate():
    metal = kdb.Region(kdb.Box(0, 0, 40 * UM, 10 * UM))
    for plates, squares in ([], 4.0), ([(0, kdb.Box(10 * UM, 0, 30 * UM, 10 * UM), 'P')], 2.0):
        request = request_of({0: metal}, pins=[(0, 0, 5 * UM, 'A'), (0, 40 * UM, 5 * UM, 'B')], terminals=plates,
                             mim_capacitor_plates=['P'])
        assert resistance(request, 'A', 'B', SQUARE_COUNTING) == pytest.approx(squares, rel=1e-9)


# NOTE: the boundary of the plate: a pin on it or at its edge has no resistance to it, and one beyond has the squares up
#       to the edge, from one database unit
@pytest.mark.parametrize('distance', [-5 * UM, -1, 0, 1, 2 * UM])
def test_pin_at_the_edge_of_a_plate(distance: int):
    for trans in (kdb.Trans.R0, kdb.Trans.R90, kdb.Trans.R180, kdb.Trans.R270):
        pin = trans * kdb.Point(20 * UM + distance, UM // 2)
        request = request_of({0: strip(40 * UM).transformed(trans)}, pins=[(0, pin.x, pin.y, 'A')],
                             terminals=[(0, kdb.Box(10 * UM, 0, 20 * UM, UM).transformed(trans), 'P')],
                             mim_capacitor_plates=['P'])
        assert resistance(request, 'A', 'P', SQUARE_COUNTING) == pytest.approx(max(distance, 0) / UM, rel=1e-9)


# NOTE: the top plate covers its conductor, whose vias all join the ideal metal above. The plate adds nothing to the
#       vias in parallel, whatever its sheet resistance and wherever they are. A net can have a further plate of another
#       shape (here with a sloping edge), which tessellates the layer. KLayout fails to tessellate a sheet that a port
#       covers, so the rectangular plate is counted as before
@pytest.mark.parametrize('sheet_resistance', [1e-3, 13.36])
@pytest.mark.parametrize('sloping_plate', [False, True])
@pytest.mark.parametrize('centers', [[(5, 5)], [(1, 1)], [(1, 1), (9, 1), (2, 7)],
                                     [(x, y) for x in range(1, 10, 2) for y in range(1, 10, 2)]],
                         ids=['at the center', 'in a corner', 'three', '5 x 5'])
def test_top_plate_adds_nothing_to_its_vias(centers: Sequence[Tuple[int, int]], sloping_plate: bool,
                                            sheet_resistance: float):
    cut_resistance = 2.2
    plate = kdb.Box(0, 0, 10 * UM, 10 * UM)
    plates = kdb.Region(plate)
    if sloping_plate:
        plates += kdb.Region(kdb.Polygon([kdb.Point(20 * UM, 0), kdb.Point(20 * UM, 10 * UM), kdb.Point(25 * UM, 0)]))
    cuts = kdb.Region([kdb.Box(x * UM - 100, y * UM - 100, x * UM + 100, y * UM + 100) for x, y in centers])
    area_um2 = 0.2 * 0.2
    request = request_of({0: plates, 1: kdb.Region(plate), 2: cuts}, pins=[(1, 5 * UM, 5 * UM, 'A')],
                         terminals=[(0, plate, 'P')], mim_capacitor_plates=['P'],
                         layers=resistance_layers([sheet_resistance, 0.0], [(0, 1, cut_resistance * area_um2)]))
    network, = RExtractor(KLayoutResistanceSolver()).extract(request).networks
    assert network_resistance(network, 'A', 'P') == pytest.approx(cut_resistance / len(centers), rel=1e-6)


def test_plate_across_rectangles_of_its_conductor():
    # NOTE: square counting splits the conductor where the strip widens to a pad from 10 µm on. The plate covers the
    #       last 2 µm of the strip and a part of the pad, and is one node on both, so the pin A is 7 squares from the
    #       plate and from the pin B, on the part of the plate over the pad
    metal = (strip(15 * UM) + kdb.Region(kdb.Box(10 * UM, 0, 15 * UM, 5 * UM))).merged()
    request = request_of({0: metal}, pins=[(0, UM, UM // 2, 'A'), (0, 14 * UM, UM // 2, 'B')],
                         terminals=[(0, kdb.Box(8 * UM, 0, 15 * UM, UM), 'P')], mim_capacitor_plates=['P'])
    network = network_of(request, SQUARE_COUNTING)
    expected = {('A', 'P'): 7.0, ('A', 'B'): 7.0, ('B', 'P'): 0.0}
    assert {pair: network_resistance(network, *pair) for pair in expected} == pytest.approx(expected, rel=1e-9)
