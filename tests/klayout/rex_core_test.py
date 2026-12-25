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
from collections import defaultdict
import dataclasses
import itertools
import logging
import math
from pathlib import Path
from typing import Callable, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple, Union
from unittest import mock

import allure
import klayout.db as kdb
import klayout.pex as klp
import numpy as np
import pytest

from kpex.klayout import _tessellation
from kpex.klayout._resistance_tech import KLayoutResistanceOptions
from kpex.common.planar_geometry import GridBox
from kpex.klayout.rex_core import (
    KLayoutResistanceSolver, extract_resistor_network, prepare_via_regions, resistance_network,
)
from kpex.klayout.via_geometry import via_contact, via_grid_scale, via_grid_transform
from kpex.util.disjoint_sets import DisjointSets
from kpex.rcx25.r.r_extractor import RExtractionTechError, RExtractor
from kpex.rcx25.r.resistance_solver import ResistanceNode, ResistanceNodeKind
from kpex.rcx25.exclusion import ExclusionError, Exclusions, polygons_by_center_inside
from kpex_protobuf.kpex.klayout.r_extractor_tech_pb2 import RExtractorTech
from kpex_protobuf.kpex.r.r_network_pb2 import RNetwork, RNode
from kpex_protobuf.kpex.request.pex_request_pb2 import RExtractionLayers, RExtractionRequest
from tests.common.ngspice import ngspice_port_admittance, requires_ngspice
from tests.common.numeric_assertions import approx
from tests.common.resistance_requests import PinSpecification, add_net, klayout_solver, resistance_layers
from tests.common.vacask import vacask_port_admittance, requires_vacask
from tests.common.xyce import xyce_port_admittance, requires_xyce


pytestmark = allure.parent_suite("KLayout resistance extraction adapter")


def via_stack_layers(sheet_resistance: float = 1.0) -> RExtractionLayers:
    """Wires on the layers 0 to 2, joined by the vias on the layers 3 and 4, of 1 Ω·µm²"""
    return resistance_layers([sheet_resistance] * 3, [(0, 1, 1.0), (1, 2, 1.0)])


def square_counting_options(merge_distance: float = 0.0) -> KLayoutResistanceOptions:
    return KLayoutResistanceOptions(RExtractorTech.ALGORITHM_SQUARE_COUNTING, RExtractorTech.ALGORITHM_SQUARE_COUNTING,
                                    delaunay_b=0.0, delaunay_amax=0.0, via_merge_distance=merge_distance,
                                    skip_simplify=True)


def pieces_of(network: klp.RNetwork, ties: Sequence[Tuple[int, int]] = ()) -> List[List[ResistanceNode]]:
    """The pieces of a network of extract_resistor_network with a database unit of 1 nm"""
    return RExtractor.network_pieces(resistance_network(network, 0.001), ties)


def via_stack(shape: str, merge_distance: float = 0.0,
              sheet_resistance: float = 1.0) -> Tuple[RExtractorTech, Dict[int, kdb.Region]]:
    tech = RExtractorTech()
    square_counting_options(merge_distance).populate(tech, via_stack_layers(sheet_resistance))
    metal = kdb.Region(kdb.Box(0, 0, 10000, 10000))
    if shape != 'box':
        metal -= kdb.Region(kdb.Box(1000, 1000, 9000, 9000))
    if shape == 'u':
        metal -= kdb.Region(kdb.Box(1000, 9000, 9000, 10000))
    via = metal.dup()
    if shape == 'narrow_ring':
        via = kdb.Region(kdb.Box(200, 200, 9800, 9800)) - kdb.Region(kdb.Box(800, 800, 9200, 9200))
    regions = {layer: metal.dup() for layer in range(3)}
    for index in range(2):
        regions[index + 3] = via.dup()
    return tech, regions


def extract_stack(tech: RExtractorTech, regions: Dict[int, kdb.Region]) -> klp.RNetwork:
    return extract_resistor_network(tech, regions,
                                    {0: [kdb.Point(500, 500)], 2: [kdb.Point(9500, 500)]}, {}, 0.001)


def assert_stack_conductance(network: klp.RNetwork, area: float):
    """Both via layers in via_stack have unit area resistivity and a 1 nm DBU."""
    for layers in ({0, 1}, {1, 2}):
        conductance = sum(1 / element.resistance() for element in network.each_element()
                          if {element.a().layer(), element.b().layer()} == layers)
        assert conductance == pytest.approx(area * 0.001 ** 2, rel=1e-14, abs=0)


@pytest.mark.parametrize('shape', ['box', 'ring', 'narrow_ring', 'u'])
@pytest.mark.parametrize('simplify', [False, True])
@pytest.mark.parametrize('merge_distance', [0.0, 0.1, 10.0])
def test_via_stack_remains_connected(shape: str, simplify: bool, merge_distance: float):
    # With one port simplification can discard the disconnected upper stack;
    # use ports on both ends so that apparent success cannot hide the loss.
    tech, regions = via_stack(shape, merge_distance)
    tech.skip_simplify = not simplify
    network = extract_stack(tech, regions)
    assert len(pieces_of(network)) == 1
    assert {node.layer() for node in network.each_node() if node.type() == klp.RNodeType.VertexPort} == {0, 2}


@pytest.mark.parametrize('shape', ['box', 'ring', 'narrow_ring', 'u'])
@pytest.mark.parametrize('merge_distance', [0.0, 0.1, 10.0])
def test_via_partition_preserves_area_conductance_and_inputs(shape: str, merge_distance: float):
    tech, regions = via_stack(shape, merge_distance)
    original = {layer: region.dup() for layer, region in regions.items()}
    original_tech = tech.SerializeToString()
    prepared_tech, partitioned = prepare_via_regions(tech, regions)
    assert tech.SerializeToString() == original_tech
    assert {via.merge_distance for via in prepared_tech.vias} == ({merge_distance} if shape == 'box' else {0.0})
    for layer, region in regions.items():
        assert (region ^ original[layer]).is_empty()
        assert region.merged_semantics
        assert (partitioned[layer] ^ region).is_empty()
        assert partitioned[layer].area() == region.area()
    network = extract_stack(tech, regions)
    for via in tech.vias:
        layers = {via.bottom_conductor.id, via.top_conductor.id}
        conductance = sum(1 / element.resistance() for element in network.each_element()
                          if {element.a().layer(), element.b().layer()} == layers)
        # Independent area/resistivity relation, not the partition's piece count.
        expected = original[via.layer.id].area() * 0.001 ** 2 / via.resistance
        assert conductance == pytest.approx(expected, rel=1e-14)


def test_missing_and_empty_via_layers_are_left_empty():
    tech, _ = via_stack('ring')
    regions = {0: kdb.Region(kdb.Box(0, 0, 10, 10)), 3: kdb.Region()}
    _, result = prepare_via_regions(tech, regions)
    assert result.keys() == regions.keys()
    assert result[0] is regions[0]
    assert result[3].is_empty()


@pytest.mark.parametrize('raw', [False, True])
def test_preparation_separates_oblique_metal_at_a_vertex_on_an_edge(raw: bool):
    # After merging, a straight edge hides the second visit to the contact.
    # Check the geometry handed to square counting before any native extraction.
    metal = kdb.Region()
    for triangle in ([(200, 0), (200, 300), (800, 0)], [(200, 300), (200, 500), (600, 200)]):
        metal.insert(kdb.Polygon([kdb.Point(x, y) for x, y in triangle]))
    metal = metal.merged()
    metal.merged_semantics = not raw
    tech, _ = via_stack('box')
    _, regions = prepare_via_regions(tech, {0: metal})
    assert len(list(regions[0].each_merged())) == 2
    assert (regions[0] ^ metal).is_empty()
    assert regions[0].merged_semantics == metal.merged_semantics
    assert len(list(metal.each())) == 1
    assert not metal.min_coherence


@pytest.mark.parametrize('with_via', [False, True])
@pytest.mark.parametrize('shared_edge', [False, True])
def test_metal_connects_across_edges_and_separates_at_points(with_via: bool, shared_edge: bool):
    tech, _ = via_stack('box')
    metal = kdb.Region(kdb.Box(0, 0, 100, 100))
    y = 0 if shared_edge else 100
    metal.insert(kdb.Box(100, y, 200, y + 100))
    regions = {0: metal}
    if with_via:
        regions[3] = kdb.Region(kdb.Box(40, 40, 60, 60))
        regions[1] = kdb.Region(kdb.Box(0, 0, 100, 100))
    else:
        tech.ClearField('vias')
    ports = [kdb.Point(25, 50), kdb.Point(75, 50), kdb.Point(125, y + 50), kdb.Point(175, y + 50)]
    network = extract_resistor_network(tech, regions, {0: ports}, {}, 0.001)
    port_sets = [{node.terminal_index for node in part if node.kind is ResistanceNodeKind.POINT_TERMINAL}
                 for part in pieces_of(network)]
    expected = [{0, 1, 2, 3}] if shared_edge else [{0, 1}, {2, 3}]
    assert sorted(filter(None, port_sets), key=min) == expected


def test_partition_does_not_close_a_one_dbu_gap_or_fill_a_hole():
    tech, regions = via_stack('ring')
    cut = kdb.Region(kdb.Box(-1, -1, 10001, 10001)) - kdb.Region(kdb.Box(1, 1, 9999, 9999))
    # Odd coordinates, minimum-width bands, and a one-DBU gap to a separate cut.
    cut.insert(kdb.Box(10002, -1, 10004, 10001))
    regions[3] = cut
    _, result = prepare_via_regions(tech, regions)
    partitioned = result[3]
    assert (partitioned ^ cut).is_empty()
    assert partitioned.area() == cut.area()
    assert (partitioned & kdb.Region(kdb.Box(1, 1, 9999, 9999))).is_empty()
    assert len(list(partitioned.merged().each())) == 2


@pytest.mark.slow
@pytest.mark.parametrize('simulate', [
    pytest.param(ngspice_port_admittance, marks=requires_ngspice, id='ngspice'),
    pytest.param(xyce_port_admittance, marks=requires_xyce, id='Xyce'),
    pytest.param(vacask_port_admittance, marks=requires_vacask, id='VACASK'),
])
@pytest.mark.parametrize('shape', ['ring', 'diagonal', 'diamond', 'oblique', 'pentagonal_ring'])
def test_ring_vias_simulate_to_area_resistance(tmp_path: Path, simulate: Callable, shape: str):
    # Ideal sheets isolate the vertical via contribution: two identical via
    # rings in series, each R = rho/A. This detects duplicate conductance as
    # well as missing connections, independently of the sheet approximation.
    tech, regions = via_stack('ring', sheet_resistance=0.0)
    tech.skip_simplify = False
    if shape == 'ring':
        network = extract_stack(tech, regions)
    else:
        if shape == 'diagonal':
            cut = octagonal_ring()
            left, right = kdb.Point(-4907, 7), kdb.Point(4933, 7)
        elif shape == 'diamond':
            cut = diamond_ring()
            left, right = kdb.Point(-3, 0), kdb.Point(3, 0)
        elif shape == 'pentagonal_ring':
            cut = oblique_ring(5)
            left, right = kdb.Point(-710, 0), kdb.Point(800, 0)
        elif shape == 'oblique':
            cut = diamond_ring(9, 14, 3)
            left, right = kdb.Point(-8, 0), kdb.Point(8, 0)
        else:
            raise NotImplementedError(f'No via geometry for {shape}')
        regions = {layer: cut.dup() for layer in range(5)}
        network = extract_resistor_network(tech, regions, {0: [left], 2: [right]}, {}, 0.001)
    assert len(pieces_of(network)) == 1
    nodes = list(network.each_node())
    assert len(nodes) == 2
    names = {node.object_id(): ('A' if node.layer() == 0 else 'B') for node in nodes}
    path = tmp_path / 'ring.spice'
    lines = ['.subckt ring A B']
    for index, element in enumerate(network.each_element()):
        lines.append(f'R{index} {names[element.a().object_id()]} {names[element.b().object_id()]} '
                     f'{element.resistance():.17g}')
    path.write_text('\n'.join([*lines, '.ends', '']), encoding='utf-8')
    _, actual = simulate(str(path), 'ring', ['A', 'B'], (0, 3), str(tmp_path))
    resistance = sum(via.resistance / (sum(p.area2() for p in regions[via.layer.id].each()) / 2 * 0.001 ** 2)
                     for via in tech.vias)
    expected = np.array([[1.0, -1.0], [-1.0, 1.0]]) / resistance
    # Simulators write nine significant digits in the shared AC test helpers.
    for result in actual:
        np.testing.assert_allclose(result, expected, rtol=1e-8, atol=0)


@pytest.mark.parametrize('merge_distance, expected_vias', [(0.0, 4), (0.1, 2)])
def test_ordinary_via_arrays_keep_requested_aggregation(merge_distance: float, expected_vias: int):
    tech, regions = via_stack('box', merge_distance)
    cuts = kdb.Region(kdb.Box(1000, 1000, 1200, 1200))
    cuts.insert(kdb.Box(1250, 1000, 1450, 1200))
    regions[3] = cuts
    regions[4] = cuts.dup()
    prepared_tech, prepared_regions = prepare_via_regions(tech, regions)
    assert prepared_tech == tech
    assert prepared_regions[3] is cuts
    # Classifying rectangular cuts must not turn them into a protected partition
    # and silently disable the caller's requested aggregation.
    classified = polygons_by_center_inside(cuts, kdb.Region(kdb.Box(0, 0, 10000, 10000)))
    classified_tech, _ = prepare_via_regions(tech, {**regions, 3: classified, 4: classified.dup()})
    assert classified_tech == tech
    network = extract_stack(tech, regions)
    vias = [element for element in network.each_element() if element.a().layer() != element.b().layer()]
    assert len(vias) == expected_vias
    assert sum(1 / element.resistance() for element in vias) == pytest.approx(0.16, rel=1e-14)


def octagonal_ring(offset: kdb.Vector = kdb.Vector(0, 0)) -> kdb.Region:
    def octagon(radius: int, chamfer: int) -> kdb.Polygon:
        return kdb.Polygon([kdb.Point(13 + x, 7 + y) + offset for x, y in (
            (-radius + chamfer, -radius), (radius - chamfer, -radius),
            (radius, -radius + chamfer), (radius, radius - chamfer),
            (radius - chamfer, radius), (-radius + chamfer, radius),
            (-radius, radius - chamfer), (-radius, -radius + chamfer))])
    return kdb.Region(octagon(5001, 997)) - kdb.Region(octagon(4841, 917))


def diamond(x: int, y: int) -> kdb.Region:
    return kdb.Region(kdb.Polygon([kdb.Point(0, -y), kdb.Point(-x, 0), kdb.Point(0, y), kdb.Point(x, 0)]))


def diamond_ring(width: int = 3, height: int = 3, inset: int = 1) -> kdb.Region:
    return diamond(width, height) - diamond(width - inset, height - inset)


@pytest.mark.parametrize('metal,pins,missing', [
    pytest.param(diamond(3, 3), [(0, 0, -3, 'A'), (0, 0, 3, 'B')], "pin 'B' at (0, 3)", id='diamond'),
    # Reverse the order and repeat the label. Finding A elsewhere cannot account for this contact.
    pytest.param(diamond_ring(300, 300, 100).moved(11, -401), [(0, 11, -101, 'A'), (0, 11, -701, 'A')],
                 "pin 'A' at (11, -101)", id='translated_ring'),
])
def test_square_counting_reports_missing_tip_pin(metal: kdb.Region, pins: List[Tuple[int, int, int, str]],
                                                missing: str):
    extractor, request = request_for_regions(RExtractorTech.ALGORITHM_SQUARE_COUNTING, {0: metal}, pins)
    request.layers.ClearField('vias')
    del request.layers.conductors[1:]
    with pytest.raises(RExtractionTechError) as error:
        extractor.extract(request)
    message = str(error.value)
    assert request.net_extraction_requests[0].net_name in message
    assert 'metal0' in message and missing in message and 'DBU' in message


def test_square_counting_reports_open_path_between_tip_pins():
    # Across the other diagonal both nodes survive, but the only resistor is infinite (#726).
    pins = [(0, -3, 0, 'A'), (0, 3, 0, 'B')]
    extractor, request = request_for_regions(RExtractorTech.ALGORITHM_SQUARE_COUNTING, {0: diamond(3, 3)}, pins)
    with pytest.raises(RExtractionTechError) as error:
        extractor.extract(request)
    message = str(error.value)
    assert 'A,B' in message and 'metal0' in message and 'no DC path' in message
    assert "pin 'A' at (-3, 0)" in message and "pin 'B' at (3, 0)" in message


@pytest.mark.parametrize('shift', [0, 1])
def test_nearby_sloping_edge_does_not_hide_open_tip_connection(shift: int):
    # At B the other sheet ends 0.5 or 1.5 DBU below the pin. Neither makes B a shared corner.
    neighbor = kdb.Polygon([kdb.Point(299, -402), kdb.Point(299, -2 - shift),
                            kdb.Point(499, 298 - shift), kdb.Point(499, -402)])
    metal = diamond(300, 300) + kdb.Region(neighbor)
    pins = [(0, -300, 0, 'A'), (0, 300, 0, 'B')]
    extractor, request = request_for_regions(RExtractorTech.ALGORITHM_SQUARE_COUNTING, {0: metal}, pins)
    with pytest.raises(RExtractionTechError, match='no DC path'):
        extractor.extract(request)


@pytest.mark.parametrize('x,y,layers', [
    (-1, 298, ['metal0']), (-1, 299, ['metal1']), (-2, 297, ['metal0', 'metal1']),
])
def test_split_layer_label_on_either_side_of_hole_boundary(x: int, y: int, layers: List[str]):
    # The same drawn label is supplied to both LVS layers. At x=-1 the boundary is at y=298.5.
    # Only the label exactly on the edge at x=-2 belongs to both the diamond and the surrounding metal.
    inner = diamond(200, 300)
    outer = kdb.Region(kdb.Box(-400, -400, 400, 400)) - inner
    pins = [(layer, x, y, 'B') for layer in (0, 1)]
    extractor, request = request_for_regions(RExtractorTech.ALGORITHM_SQUARE_COUNTING, {0: inner, 1: outer}, pins)
    network, = extractor.extract(request).networks
    assert sorted(n.layer_name for n in network.nodes if n.node_kind == RNode.KIND_PIN) == layers


def test_pin_at_shared_corner_does_not_require_a_path_across_the_corner():
    metal = diamond(300, 300) + kdb.Region(kdb.Box(300, 0, 500, 200))
    pins = [(0, -300, 0, 'A'), (0, 300, 0, 'B'), (0, 450, 50, 'C')]
    extractor, request = request_for_regions(RExtractorTech.ALGORITHM_SQUARE_COUNTING, {0: metal}, pins)
    network, = extractor.extract(request).networks
    names = {node.node_id: node.node_name for node in network.nodes if node.node_kind == RNode.KIND_PIN}
    assert sorted(names.values()) == ['A', 'B', 'C']
    wire, = network.elements
    assert {names[wire.node_a.node_id], names[wire.node_b.node_id]} == {'B', 'C'}


@pytest.mark.parametrize('metal,algorithm,upper,resistance', [
    # One DBU below the tip both ports lie on the same square-counting cross-section.
    (diamond(3, 3), RExtractorTech.ALGORITHM_SQUARE_COUNTING, 2, 0.0),
    # One square between the middles of opposite edges, which KLayout's square counting shorts (#922)
    (kdb.Region(kdb.Box(-3, -3, 3, 3)), RExtractorTech.ALGORITHM_SQUARE_COUNTING, 3, 1.0),
    (diamond(3, 3), RExtractorTech.ALGORITHM_TESSELATION, 3, 2.0),
])
def test_connected_pin_locations_and_resistance(metal: kdb.Region, algorithm: RExtractorTech.Algorithm,
                                                upper: int, resistance: float):
    pins = [(0, 0, -3, 'A'), (0, 0, upper, 'B')]
    extractor, request = request_for_regions(algorithm, {0: metal}, pins)
    network, = extractor.extract(request).networks
    saved = RNetwork.FromString(network.SerializeToString())
    a, b = sorted((n for n in saved.nodes if n.node_kind == RNode.KIND_PIN), key=lambda n: n.node_name)
    assert [(n.node_name, n.location.point.x, n.location.point.y) for n in (a, b)] == [('A', 0, -3), ('B', 0, upper)]
    element, = saved.elements
    assert {element.node_a.node_id, element.node_b.node_id} == {a.node_id, b.node_id}
    assert element.resistance == pytest.approx(resistance)


def test_automatic_wire_algorithm_is_local_to_each_net_and_layer():
    tech, _ = via_stack('box')
    tech.ClearField('vias')
    for conductor in tech.conductors:
        conductor.ClearField('algorithm')
        conductor.triangulation_min_b = 0.5
    before = tech.SerializeToString()
    # Swap the layers between nets to expose a stale choice. Pins at different
    # heights on separate strips still count exactly ten squares.
    straight = kdb.Region(kdb.Box(0, -50, 1000, 50))
    straight.insert(kdb.Box(0, 150, 1000, 250))
    diagonal = kdb.Region(kdb.Path([kdb.Point(0, 0), kdb.Point(10100, 10100)], 141))
    for i, j in ((0, 1), (1, 0)):
        ports = {i: [kdb.Point(50, 50), kdb.Point(10050, 10050)],
                 j: [kdb.Point(x, y) for y in (0, 200) for x in (0, 1000)]}
        network = extract_resistor_network(tech, {i: diagonal, j: straight}, ports, {}, 0.001)
        # At 45° the snapped width is 100√2 DBU and the pin separation 10000√2 DBU.
        assert [e.resistance() for e in network.each_element() if e.a().layer() == i] == pytest.approx([100], rel=0.01)
        assert [e.resistance() for e in network.each_element() if e.a().layer() == j] == pytest.approx([10, 10])
        assert tech.SerializeToString() == before


# Beside squares of metal, the vias of wire_squares, of 2.8e-7 Ω each, leave about nine significant digits of the
# squares, which vary with the order of the nodes in the solved network. One DBU along a conductor at most 2 µm wide
# counts at least 5e-4 squares.
VIA_PRECISION = 1e-8


def wire_network(metal: kdb.Region, pins: Sequence[kdb.Point] = (),
                 terminals: Sequence[kdb.Polygon] = (), algorithm: Optional[RExtractorTech.Algorithm] = None,
                 via_ends: Union[bool, Sequence[bool]] = False) -> Tuple[Dict[FrozenSet[str], float], List[str]]:
    """
    The network at one Ω per square. Keep the port kinds and indexes observable after reduction.

    :param via_ends: whether the pins, or each of them, connect to the metal through a via
    :return: the resistances by the nodes they are between, and the nodes of the ports, the pins first, then the
             terminals
    """
    tech, _ = via_stack('box')
    tech.skip_simplify = False
    if algorithm is None:
        tech.conductors[0].ClearField('algorithm')
    else:
        tech.conductors[0].algorithm = algorithm
    tech.conductors[0].triangulation_min_b = 0.5
    regions = {0: metal, 1: kdb.Region(), 3: kdb.Region()}
    # Disconnected pads centered on the cuts. Their only path is through
    # the metal and the 60 × 60 nm vias, each below one microohm.
    tech.vias[0].resistance = 1e-9
    vias = [via_ends] * len(pins) if isinstance(via_ends, bool) else list(via_ends)
    points: Dict[int, List[kdb.Point]] = {0: [], 1: []}
    ports = []
    for pin, via in zip(pins, vias):
        layer = 1 if via else 0
        if via:
            regions[1].insert(kdb.Box(pin, pin).enlarged(60, 60))
            regions[3].insert(kdb.Box(pin, pin).enlarged(30, 30))
        ports.append((str(klp.RNodeType.VertexPort), layer, len(points[layer])))
        points[layer].append(pin)
    network = extract_resistor_network(tech, regions, points, {0: list(terminals)}, 0.001)
    ports.extend((str(klp.RNodeType.PolygonPort), 0, i) for i in range(len(terminals)))
    nodes = {(str(n.type()), n.layer(), n.port_index()): str(n.object_id())
             for n in network.each_node() if n.type() != klp.RNodeType.Internal}
    assert set(nodes) == set(ports)
    resistances = {}
    for element in network.each_element():
        for node in (element.a(), element.b()):
            if node.type() != klp.RNodeType.Internal:
                assert nodes[str(node.type()), node.layer(), node.port_index()] == str(node.object_id())
        resistances[frozenset((str(element.a().object_id()), str(element.b().object_id())))] = element.resistance()
    return resistances, [nodes[port] for port in ports]


def wire_squares(metal: kdb.Region, pins: Sequence[kdb.Point] = (),
                 terminals: Sequence[kdb.Polygon] = (), algorithm: Optional[RExtractorTech.Algorithm] = None,
                 via_ends: Union[bool, Sequence[bool]] = False, between: Tuple[int, int] = (0, 1)) -> float:
    """
    One Ω per square (see wire_network)

    :param via_ends: whether the pins, or each of them, connect to the metal through a via
    :param between: the indexes of the two ports to measure, the pins first, then the terminals
    """
    from tests.rcx25.rcx25_test_helpers import effective_resistance

    resistances, ports = wire_network(metal, pins, terminals, algorithm, via_ends)
    return effective_resistance(resistances, ports[between[0]], ports[between[1]])


@pytest.mark.parametrize('simplify', [False, True])
@pytest.mark.parametrize('inset', [0, 100])
def test_oblique_terminal_preserves_contacts_on_both_islands(simplify: bool, inset: int):
    # A single terminal bridges two islands. Its center lies in the gap.
    # Both islands must connect even when they only share edges with the terminal.
    tech, _ = via_stack('box')
    tech.skip_simplify = not simplify
    tech.conductors[0].ClearField('algorithm')
    tech.conductors[0].triangulation_min_b = 0.5
    metal = kdb.Region(kdb.Polygon([kdb.Point(0, 0), kdb.Point(0, 100), kdb.Point(900, 110), kdb.Point(900, 0)]))
    metal.insert(kdb.Box(1100, 0, 2000, 100))
    terminal = kdb.Polygon(kdb.Box(900 - inset, 0, 1100 + inset, 100))
    network = extract_resistor_network(tech, {0: metal}, {0: [kdb.Point(0, 50), kdb.Point(2000, 50)]},
                                        {0: [terminal]}, 0.001)
    piece, = pieces_of(network)
    port, = [node for node in piece if node.kind is ResistanceNodeKind.POLYGON_TERMINAL]
    box = terminal.bbox()
    assert port.location == GridBox((box.left, box.bottom), (box.right, box.top))
    assert {node.terminal_index for node in piece if node.kind is ResistanceNodeKind.POINT_TERMINAL} == {0, 1}
    contacts = [edge for edge in network.each_element()
                if port.node_id in (edge.a().object_id(), edge.b().object_id())]
    assert len(contacts) >= 2
    if simplify:
        assert len(contacts) == 2
        assert all(edge.resistance() > 0 for edge in contacts)


@pytest.mark.parametrize('x,y', [(800, 5), (800, 110), (801, 5)])
def test_oblique_terminal_needs_metal_contact(x: int, y: int):
    # A shared edge carries current, one corner or a one-DBU gap does not.
    metal = kdb.Region(kdb.Polygon([kdb.Point(0, 0), kdb.Point(0, 100), kdb.Point(800, 110), kdb.Point(800, 0)]))
    port = kdb.Polygon(kdb.Box(x, y, x + 50, y + 90))
    pin = kdb.Point(0, 50)
    if (x, y) == (800, 5):
        assert wire_squares(metal, [pin], [port]) == pytest.approx(wire_squares(metal, [pin, kdb.Point(800, 50)]))
    else:
        with pytest.raises(RuntimeError, match='terminal 0 on layer 0'):
            wire_squares(metal, [pin], [port])


def test_one_dbu_contact_cannot_join_a_neighbor_at_a_corner():
    # Each grid point on this one-step interface also touches another metal island.
    # A vertex there would turn a point-only touch into an electrical connection.
    metal = kdb.Region(kdb.Polygon([kdb.Point(0, 0), kdb.Point(0, 100), kdb.Point(800, 110), kdb.Point(800, 0)]))
    for y, dy in ((50, -20), (51, 20)):
        metal.insert(kdb.Polygon([kdb.Point(800, y), kdb.Point(840, y + dy), kdb.Point(840, y + 2 * dy)]))
    port = kdb.Polygon(kdb.Box(800, 50, 850, 51))
    with pytest.raises(RuntimeError, match='unambiguous contact'):
        wire_squares(metal, [kdb.Point(0, 50)], [port])


@pytest.mark.parametrize('angle', [0, 0.05, 1, 5, 15, 30, 45])
@pytest.mark.parametrize('clip', [False, True])
def test_oblique_terminal_centers(angle: float, clip: bool):
    # Neither a slight rotation nor clipping a terminal at a sloping boundary should
    # change its contact model, lose a device node or make the native mesh fail.
    rotate = kdb.ICplxTrans(1.0, angle, False, 0, 0)
    metal = kdb.Region(rotate * kdb.Polygon(kdb.Box(0, -75, 10000, 75)))
    caps = [rotate * kdb.Polygon(kdb.Box(x, -75, x + 75, 75)) for x in (0, 9925)]
    if clip:
        caps = [next((metal & kdb.Region(p.bbox().enlarged(1, 1))).each()) for p in caps]
    actual = wire_squares(metal, terminals=caps)
    centers = [p.bbox().center() for p in caps]
    assert actual == pytest.approx(wire_squares(metal, pins=centers))
    assert actual == pytest.approx(centers[0].distance(centers[1]) / 150, rel=0.01)


# The corner square of a right-angle bend between strips of equal width, in two-dimensional current
# flow (L. N. Trefethen, Analysis and design of polygonal resistors by conformal mapping, ZAMP 35,
# 1984, Sec. 2(b))
BEND_SQUARES = 1 - 2 * math.log(2) / math.pi


@pytest.mark.parametrize('angle,extra,scale,delta', [
    (0, '', 1, 0), (30, '', 1, 0), (45, '', 1, 0), (0, 'tap', 1, 0), (0, 'another-island', 1, 0),
    (90, 'mirror', 2, 0), (0, 'mirror', 1, -1), (0, 'mirror', 1, 1),
    (45, 'mirror', 2, 0), (0, 'sliver', 1, 0), (45, 'sliver', 1, 0), (0, 'vias', 1, 0), (45, 'vias', 1, 0),
    (0, 'two-bends', 1, 0), (30, 'two-bends', 1, 0), (45, 'two-bends', 1, 0),
])
def test_right_angle_wire_resistance(angle: int, extra: str, scale: int, delta: int):
    # Neither a mirror reflection nor a one-DBU difference in arm widths
    # changes the current path. The reflected arms have unequal lengths.
    length = 2000 if extra != 'mirror' else 1700
    width = 150 + delta
    bend = kdb.Region(kdb.Box(0, 0, length, 150)) + kdb.Region(kdb.Box(length - width, 0, length, 2000))
    rotate = kdb.ICplxTrans(scale, angle, extra == 'mirror', 0, 0)
    pins = [rotate * kdb.Point(75, 75), rotate * kdb.Point(length - 75, 1925)]
    # An unloaded tap or a pin on a disconnected island must not hide a bend.
    if extra == 'tap':
        pins.append(kdb.Point(1925, 75))
    if extra == 'another-island':
        bend.insert(kdb.Box(500, 500, 650, 650))
        pins.append(kdb.Point(575, 575))
    if extra == 'sliver':
        bend.insert(kdb.Box(0, 150, 300, 151))
    if extra == 'two-bends':
        bend.insert(kdb.Box(1850, 1850, 4000, 2000))
        pins[1] = rotate * kdb.Point(3925, 1925)
    metal = bend.transformed(rotate)
    measured = wire_squares(metal, pins, via_ends=extra == 'vias')
    if extra == 'vias' and angle % 90 == 0:
        # Square counting counts from the edges of the 60 nm cuts, which contact the wire across their area
        measured += 2 * 30 / 150
    # Each straight section ends at the corner square
    expected = (length - width - 75) / 150 + 1775 / width + BEND_SQUARES
    corners = 1
    if extra == 'two-bends':
        expected = (1775 + 1700 + 1925) / 150 + 2 * BEND_SQUARES
        corners = 2
    if angle % 90 == 0 and extra == 'tap':
        # The tap lies at the center of the corner square, across from both joins, which square counting would
        # short to it (#922). The grid of the corner square resolves how the current turns around its inner corner:
        # 4/7 squares, a hundredth of a square from two-dimensional current flow, where square counting counts 1/2.
        assert measured == pytest.approx(expected, abs=0.02)
    elif angle % 90 == 0:
        # Square counting counts half of each corner square, rather than the two triangles
        # of 2 ln 2 squares that gave 25.053 squares for one bend in KLayout 0.30.14 (#927).
        # Allow 0.01 squares for the sliver, which widens 300 nm of the wire by 1 nm, and
        # 0.0033 squares for the center of an edge of odd length, which is rounded to the grid.
        assert measured == pytest.approx(expected - corners * (BEND_SQUARES - 0.5), abs=0.02)
    else:
        # Allow half a square for the point contacts at the ends of the arms.
        assert measured == pytest.approx(expected, abs=0.5)


@pytest.mark.parametrize('segments,relative', [(50, 0.01), pytest.param(500, 0.05, marks=pytest.mark.slow)])
def test_oblique_meander_resistance(segments: int, relative: float):
    points = [kdb.Point(i * 2000, (i % 2) * 2000) for i in range(segments + 1)]
    metal = kdb.Region(kdb.Path(points, 150).polygon())
    # Each right-angle turn replaces one centerline square by the corner square of a
    # bend. The default mesh coarsens on long nets. DEVELOPMENT.md reports errors
    # of 0.7% and 4% for the two lengths, respectively.
    expected = segments * 2000 * 2 ** 0.5 / 150 - (segments - 1) * (1 - BEND_SQUARES)
    assert wire_squares(metal, [points[0], points[-1]]) == pytest.approx(expected, rel=relative)


@pytest.mark.parametrize('wire_algorithm,well_layers,automatic', [
    (RExtractorTech.ALGORITHM_TESSELATION, (), ()),
    (None, (1,), (0,)),  # a well has the explicit substrate algorithm
    (None, (), (0, 1)),  # the box chooses square counting
])
def test_wire_tessellation_failure_names_net_and_automatic_layers(wire_algorithm: Optional[RExtractorTech.Algorithm],
                                                                   well_layers: Tuple[int, ...],
                                                                   automatic: Tuple[int, ...],
                                                                   caplog: pytest.LogCaptureFixture):
    # KLayout extracts the net in one call. It may not identify the failing layer, so report all automatic mesh
    # choices, never an inferred culprit. Where every fallback fails too, the extraction stops as before.
    regions = {0: diamond(100, 100), 1: diamond(200, 200), 2: kdb.Region(kdb.Box(-50, -50, 50, 50))}
    extractor, request = request_for_regions(RExtractorTech.ALGORITHM_TESSELATION, regions,
                                             [(0, -50, 0, 'A'), (0, 50, 0, 'B')])
    extractor.solver = KLayoutResistanceSolver(dataclasses.replace(extractor.solver.options,
                                                                    wire_algorithm=wire_algorithm))
    for conductor in request.layers.conductors:
        if conductor.layer.id in well_layers:
            conductor.kind = RExtractionLayers.Conductor.KIND_WELL
    failure = RuntimeError('triangle is not orientable')
    with mock.patch.object(klp, 'RNetExtractor') as native:
        native.return_value.extract.side_effect = failure
        with pytest.raises(RExtractionTechError) as caught, caplog.at_level(logging.WARNING):
            extractor.extract(request)
    # Without a layer of automatic tessellation, nothing is retried
    if not automatic:
        native.return_value.extract.assert_called_once()
    assert fallback_warnings(caplog) == []
    message = str(caught.value)
    assert 'net A,B' in message and str(failure) in message
    assert ('automatic tessellation' in message) == bool(automatic)
    for layer in range(3):
        assert (f'metal{layer} (ID {layer})' in message) == (layer in automatic)
    cause = caught.value.__cause__
    assert cause is failure or cause.__cause__ is failure


def clipped_strip(angle: float) -> Tuple[kdb.Region, List[kdb.Point]]:
    """
    A strip 150 DBU wide and 10000 DBU long at the angle, clipped at its start, and two pins 9800 DBU apart.
    The rotated strip and cut round to different grid points, which leaves a spike narrower than 1 DBU along the
    edge at the clipped end at most angles. KLayout 0.30.14 fails to tessellate it (#1022).
    """
    rotate = kdb.ICplxTrans(1, angle, False, 0, 0)
    metal = kdb.Region(rotate * kdb.Polygon(kdb.Box(0, -75, 10000, 75)))
    metal -= kdb.Region(rotate * kdb.Polygon(kdb.Box(0, -75, 75, 75)))
    return metal, [rotate * kdb.Point(100, 0), rotate * kdb.Point(9900, 0)]


def pin_resistance(regions: Dict[int, kdb.Region], pins: Sequence[kdb.Point],
                   wire_algorithm: Optional[RExtractorTech.Algorithm] = None) -> float:
    """The resistance between the pins A and B on layer 0, of 1 Ω per square"""
    from tests.rcx25.rcx25_test_helpers import effective_resistance

    extractor = RExtractor(KLayoutResistanceSolver(KLayoutResistanceOptions(wire_algorithm=wire_algorithm)))
    request = RExtractionRequest(database_unit_um=0.001, layers=via_stack_layers())
    add_net(request, regions, [(0, pin.x, pin.y, label) for pin, label in zip(pins, 'AB')])
    network, = extractor.extract(request).networks
    pin_nodes = {node.node_name: node.node_id for node in network.nodes if node.node_kind == RNode.KIND_PIN}
    a, b = pin_nodes['A'], pin_nodes['B']
    resistances = {frozenset((str(e.node_a.node_id), str(e.node_b.node_id))): e.resistance for e in network.elements}
    return effective_resistance(resistances, str(a), str(b))


def dc_components(network: RNetwork) -> DisjointSets:
    """The nodes of the network, by ID, in sets of those with a DC path between them"""
    components = DisjointSets(node.node_id for node in network.nodes)
    for element in network.elements:
        components.union(element.node_a.node_id, element.node_b.node_id)
    return components


def pins_conduct(regions: Dict[int, kdb.Region], pins: Sequence[PinSpecification]) -> bool:
    """Whether the pins A and B of the net have a DC path between them, of the default extraction"""
    request = RExtractionRequest(database_unit_um=0.001, layers=via_stack_layers())
    add_net(request, regions, pins)
    network, = RExtractor(KLayoutResistanceSolver(KLayoutResistanceOptions())).extract(request).networks
    pin_nodes = {node.node_name: node.node_id for node in network.nodes if node.node_kind == RNode.KIND_PIN}
    components = dc_components(network)
    return components.find(pin_nodes['A']) == components.find(pin_nodes['B'])


def fallback_warnings(caplog: pytest.LogCaptureFixture) -> List[str]:
    return [record.getMessage() for record in caplog.records
            if record.levelno == logging.WARNING and "KLayout's tessellation" in record.getMessage()]


# Square counting along an axis is exact near 0° and 90° and counts half the squares of a strip at 45° (#992),
# so 30°, 44° and 60° tell the retry without the spike from square counting, 1° and 89° only by its warning.
# 45° is just above 44°: there the cut leaves no spike, and KLayout tessellates the strip as before.
@pytest.mark.parametrize('angle, spike', [(1, True), (30, True), (44, True), (45, False), (60, True), (89, True)])
def test_tessellation_retries_net_without_spike_at_clipped_end(angle: float, spike: bool,
                                                               caplog: pytest.LogCaptureFixture):
    metal, pins = clipped_strip(angle)
    with caplog.at_level(logging.WARNING):
        clipped = pin_resistance({0: metal}, pins)
    unclipped_metal = kdb.Region(kdb.ICplxTrans(1, angle, False, 0, 0) * kdb.Polygon(kdb.Box(0, -75, 10000, 75)))
    # The end beyond the pin carries no current, so the strip without the cut has the same resistance,
    # within the error of the mesh, 1.4% at most in a sweep of angles
    assert clipped == pytest.approx(pin_resistance({0: unclipped_metal}, pins), rel=0.02)
    messages = fallback_warnings(caplog)
    if spike:
        message, = messages
        assert 'metal0 (ID 0) of net A,B fails' in message and 'dbPLC.cc' in message
        assert 'without its spikes narrower than 2 database units' in message
    else:
        assert messages == []


@pytest.mark.parametrize('obstacle', ['pin on the spike', 'neck'])
def test_tessellation_falls_back_to_square_counting_where_removing_spikes_changes_topology(
        obstacle: str, caplog: pytest.LogCaptureFixture):
    # Removing the parts narrower than 2 DBU would lose a pin on the spike, or split the conductor at a neck of
    # 1 DBU. Both keep the spike and change to square counting, which is exact for a strip near 0°. Terminals on the
    # layer take part as pins at their contacts.
    metal, pins = clipped_strip(1)
    if obstacle == 'pin on the spike':
        tip = min((p for p in next(metal.each()).each_point_hull()), key=lambda p: p.x)
        pins = [tip, pins[1]]
    else:
        metal.insert(kdb.Box(5000, -2000, 5001, 20))  # the strip's lower edge is at y = 12 there
        metal.insert(kdb.Box(4500, -3000, 5500, -2000))
        metal.merge()
        assert metal.count() == 1
    with caplog.at_level(logging.WARNING):
        actual = pin_resistance({0: metal}, pins)
    message, = fallback_warnings(caplog)
    assert 'metal0 (ID 0) of net A,B fails' in message and 'dbPLC.cc' in message
    assert 'counts its squares' in message
    assert actual == pytest.approx(pin_resistance({0: metal}, pins, RExtractorTech.ALGORITHM_SQUARE_COUNTING))


# KLayout contacts a via at the center of its cut. Removing a tab narrower than 2 DBU under a cut would leave the cut
# touching the strip, but its contact off the metal and no DC path through the via. A tab of 3 DBU keeps its metal.
@pytest.mark.parametrize('width, opened', [(1, False), (2, False), (3, True)])
def test_tessellation_retry_keeps_metal_under_cuts(width: int, opened: bool, caplog: pytest.LogCaptureFixture):
    metal, pins = clipped_strip(1)
    metal.insert(kdb.Box(4999, -20, 4999 + width, 40))  # the strip's lower edge is at y = 12 there
    metal.merge()
    regions = {0: metal, 1: kdb.Region(kdb.Box(4900, -100, 5100, 100)),
               3: kdb.Region(kdb.Box(4999, -16, 4999 + width, 16))}
    with caplog.at_level(logging.WARNING):
        assert pins_conduct(regions, [(0, pins[1].x, pins[1].y, 'A'), (1, 5050, 0, 'B')])
    message, = fallback_warnings(caplog)
    assert ('without its spikes' in message) == opened and ('counts its squares' in message) == (not opened)


# Sizing rounds sloping edges outwards by up to 1 DBU: two sheets whose sloping edges run 1 DBU apart would touch
# without the spikes of the layer, here of a strip elsewhere on it. 2 DBU apart, they stay apart.
@pytest.mark.parametrize('gap, opened', [(1, False), (2, True)])
def test_tessellation_retry_keeps_polygons_apart(gap: int, opened: bool, caplog: pytest.LogCaptureFixture):
    lower = kdb.Polygon([kdb.Point(0, -50), kdb.Point(0, 0), kdb.Point(50, 20), kdb.Point(50, -50)])
    upper = kdb.Polygon([kdb.Point(0, gap), kdb.Point(0, 90), kdb.Point(50, 90), kdb.Point(50, 20 + gap)])
    strip, _ = clipped_strip(1)
    metal = kdb.Region([lower, upper]) + strip.moved(0, 1000)
    with caplog.at_level(logging.WARNING):
        assert not pins_conduct({0: metal}, [(0, 25, -25, 'A'), (0, 25, 55, 'B')])
    message, = fallback_warnings(caplog)
    assert ('without its spikes' in message) == opened and ('counts its squares' in message) == (not opened)


# Parts of a sheet that touch only at a point don't conduct into each other. Removing a bridge narrower than 2 DBU
# between two pads would leave only their shared corner, between pins on them or on vias to them. A bridge of 3 DBU
# stays. The first pad lies on the end of the strip, as each sheet is replaced on its own where it needs a finer mesh.
@pytest.mark.parametrize('vias', [False, True], ids=['pins on pads', 'vias to pads'])
@pytest.mark.parametrize('width, opened', [(1, False), (2, False), (3, True)])
def test_tessellation_retry_keeps_sheets_whole(width: int, opened: bool, vias: bool, caplog: pytest.LogCaptureFixture):
    pads = kdb.Region([kdb.Box(-100, -100, 0, 0), kdb.Box(0, 0, 100, 100), kdb.Box(-width, 0, 0, width)])
    strip, _ = clipped_strip(1)
    regions = {0: (pads + strip.moved(-10050, -225)).merged()}
    if vias:
        regions[1] = kdb.Region([kdb.Box(-90, -90, -10, -10), kdb.Box(10, 10, 90, 90)])
        regions[3] = kdb.Region([kdb.Box(-60, -60, -40, -40), kdb.Box(40, 40, 60, 60)])
    layer = 1 if vias else 0
    with caplog.at_level(logging.WARNING):
        assert pins_conduct(regions, [(layer, -70, -70, 'A'), (layer, 70, 70, 'B')])
    message, = fallback_warnings(caplog)
    assert ('without its spikes' in message) == opened and ('counts its squares' in message) == (not opened)


def test_tessellation_falls_back_to_square_counting_where_removing_spikes_does_not_help(
        caplog: pytest.LogCaptureFixture):
    # No geometry is known on which KLayout's tessellation still fails without the spikes. Let it fail on any
    # tessellation, as on a defect that removing them does not avoid.
    native = klp.RNetExtractor

    class FailingTessellation:
        def __init__(self, dbu: float):
            self.extractor = native(dbu)

        def extract(self, tech: klp.RExtractorTech, *args):
            if any(c.algorithm == klp.Algorithm.Tesselation for c in tech.each_conductor()):
                raise RuntimeError('Internal error: src/db/db/dbPLC.cc:543 false was not true')
            return self.extractor.extract(tech, *args)

    metal, pins = clipped_strip(1)
    expected = pin_resistance({0: metal}, pins, RExtractorTech.ALGORITHM_SQUARE_COUNTING)
    with mock.patch.object(klp, 'RNetExtractor', FailingTessellation), \
            mock.patch.object(_tessellation, 'finer_sheet', side_effect=RuntimeError('false was not true')), \
            caplog.at_level(logging.WARNING):
        actual = pin_resistance({0: metal}, pins)
    message, = fallback_warnings(caplog)
    assert 'counts its squares' in message
    assert actual == pytest.approx(expected)


def test_failure_of_the_finer_mesh_alone_keeps_the_coarse_one(caplog: pytest.LogCaptureFixture):
    # No geometry is known on which only the finer mesh fails. On the coarse one, the two pins 1 square apart have less
    # resistance than the wire between them (#1059), so KPEX has to tell.
    metal = kdb.Region(kdb.Polygon([kdb.Point(0, 0), kdb.Point(0, 1000), kdb.Point(40000, 1000),
                                    kdb.Point(41000, 0)])) + kdb.Region(kdb.Box(-20000, -10000, 0, 10000))
    pins = [kdb.Point(20000, 500), kdb.Point(21000, 500)]
    fine = pin_resistance({0: metal}, pins)
    assert fallback_warnings(caplog) == []
    # A triangulation that omits the pins must never silently connect them to the nearest vertices.
    missing_pins = np.array([[0., 0.], [1., 0.], [0., 1.]]), np.array([[0, 1, 2]])
    with mock.patch.object(_tessellation, '_triangulated', return_value=missing_pins), \
            caplog.at_level(logging.WARNING):
        coarse = pin_resistance({0: metal}, pins)
    message, = fallback_warnings(caplog)
    assert 'No vertex at a contact' in message
    assert 'uses a coarser mesh' in message
    assert 0 < coarse < 1 <= fine


def test_explicit_tessellation_of_clipped_end_still_fails(caplog: pytest.LogCaptureFixture):
    # An explicit choice of the algorithm stays the user's: KPEX reports the failure rather than change it
    metal, pins = clipped_strip(1)
    with pytest.raises(RExtractionTechError, match=r'net A,B.*dbPLC\.cc'), caplog.at_level(logging.WARNING):
        pin_resistance({0: metal}, pins, RExtractorTech.ALGORITHM_TESSELATION)
    assert fallback_warnings(caplog) == []


def test_right_angle_wire_respects_explicit_tessellation():
    # An explicit tessellation retains the caller's mesh settings, even at a bend.
    bend = kdb.Region(kdb.Path([kdb.Point(0, 0), kdb.Point(800, 0), kdb.Point(800, 1200)], 100))
    pins = [kdb.Point(50, 0), kdb.Point(800, 1150)]
    tech = klp.RExtractorTech()
    conductor = klp.RExtractorTechConductor()
    conductor.algorithm = klp.Algorithm.Tesselation
    conductor.layer = 0
    conductor.resistance = 1.0
    conductor.triangulation_min_b = 0.5
    tech.add_conductor(conductor)
    graph = klp.RNetExtractor(0.001).extract(tech, {0: bend}, {0: pins}, {})
    branch, = graph.each_element()
    assert wire_squares(bend, pins, algorithm=RExtractorTech.ALGORITHM_TESSELATION) == \
           pytest.approx(branch.resistance())


def test_right_angle_wire_with_explicit_square_counting():
    # Explicit square counting, as wells have by default, also counts half of the corner square (#927):
    # 19 squares along the centerline less half a square, where KLayout's square counting gives 19.386
    bend = kdb.Region(kdb.Path([kdb.Point(0, 0), kdb.Point(800, 0), kdb.Point(800, 1200)], 100))
    pins = [kdb.Point(50, 0), kdb.Point(800, 1150)]
    assert wire_squares(bend, pins, algorithm=RExtractorTech.ALGORITHM_SQUARE_COUNTING) == \
           pytest.approx(18.5, rel=1e-12)


TEE = [(0, 0, 4000, 150), (1925, 150, 2075, 2000)]
H = [(0, 0, 150, 2000), (1850, 0, 2000, 2000), (150, 925, 1850, 1075)]
COMB = [(0, 0, 4000, 150), (0, 150, 150, 1000), (1000, 150, 1150, 1000), (3850, 150, 4000, 1000)]
COIL = [(0, 0, 3000, 150), (2850, 0, 3000, 3000), (0, 2850, 3000, 3000), (0, 500, 150, 3000),
        (0, 500, 2400, 650), (2250, 500, 2400, 2400), (600, 2250, 2400, 2400)]
JOG = [(0, 0, 1000, 150), (0, 150, 150, 1000), (850, -850, 1000, 0)]


@pytest.mark.parametrize('boxes,pins,centerline,turns', [
    (TEE, [(75, 75), (3925, 75)], 3850, 0),
    (TEE, [(75, 75), (2000, 1925)], 3775, 1),
    (H, [(75, 75), (75, 1925)], 1850, 0),
    (H, [(75, 75), (1925, 75)], 3700, 2),
    (COMB, [(75, 925), (3925, 925)], 5550, 2),
    (COIL, [(75, 75), (675, 2325)], 3 * 2850 + 2350 + 2250 + 1750 + 1650, 6),
    (JOG, [(75, 925), (925, -775)], 3 * 850, 2),
], ids=['tee-through', 'tee-turn', 'H-post', 'H-across', 'comb', 'coil', 'jog'])
def test_square_counting_runs_straight_through_junctions(boxes: List[Tuple[int, int, int, int]],
                                                         pins: List[Tuple[int, int]], centerline: int, turns: int):
    # The squares along the centerline of a 150 nm wide wire. A wire runs straight through a junction,
    # and a turn counts half of the junction square, as a bend does. A cut along the wire through
    # the junction would instead short the two sides of the branch, where its rectangle ends.
    # The turns of the coil pass close to each other without touching. The bar of the jog joins the wires on
    # opposite sides, but at opposite ends, so the current runs along it.
    metal = kdb.Region([kdb.Box(*box) for box in boxes])
    measured = wire_squares(metal, [kdb.Point(*pin) for pin in pins])
    assert measured == pytest.approx(centerline / 150 - turns / 2, rel=1e-12)


# In units of the width of the wire, 150 nm. Each arm reaches 4 widths beyond the junction. Square
# counting takes a pin at the middle of its end for a contact across it.
STRAIGHT = [(0, 0, 9, 1)]
BEND = [(-4, 0, 1, 1), (0, 0, 1, 5)]
U_BEND = [(0, 0, 3, 1), (0, 1, 1, 5), (2, 1, 3, 5)]
T_JUNCTION = [(-4.5, 0, 4.5, 1), (-0.5, 1, 0.5, 5)]
CROSSING = [(-4.5, -0.5, 4.5, 0.5), (-0.5, -4.5, 0.5, 4.5)]
SPREAD = pytest.mark.xfail(strict=True, raises=AssertionError,
                           reason='square counting spreads the current across a bar over its whole length')


@pytest.mark.parametrize('boxes,pins,straight,reference,deviation', [
    (STRAIGHT, [(0, 0.5), (9, 0.5)], 9, 0, 0),
    (BEND, [(-4, 0.5), (0.5, 5)], 8, BEND_SQUARES, 0.5 - BEND_SQUARES),
    (U_BEND, [(0.5, 5), (2.5, 5)], 9, 1.1127, -0.1127),
    (T_JUNCTION, [(0, 5), (4.5, 0.5)], 8, 0.5335, -0.0335),
    (T_JUNCTION, [(-4.5, 0.5), (4.5, 0.5)], 8, 0.8469, 0.1531),
    (CROSSING, [(0, 4.5), (4.5, 0)], 8, 0.5000, 0),
    (CROSSING, [(-4.5, 0), (4.5, 0)], 8, 0.7206, 0.2794),
    pytest.param(CROSSING, [(0, -4.5), (0, 4.5)], 8, 0.7206, 0.2794, marks=SPREAD),
], ids=['straight', 'bend', 'U-bend', 'T-turn', 'T-through', 'crossing-turn', 'crossing-through',
        'crossing-through-across'])
def test_square_counting_against_two_dimensional_current_flow(boxes: List[Tuple[float, float, float, float]],
                                                              pins: List[Tuple[float, float]], straight: int,
                                                              reference: float, deviation: float):
    # The squares at a junction beyond its straight arms, between contacts across the ends of the arms.
    # Two-dimensional current flow gives BEND_SQUARES at the bend. The other references come from
    # finite-volume solutions on cells of 1/16, 1/32 and 1/64 width, extrapolated to zero size, which
    # give BEND_SQUARES within 2e-5. The corners of the U-bend, one width apart, interact slightly.
    # Square counting counts half of the junction square at a turn and all of it straight through,
    # while the current crowds into the inner corner of a bend and spreads into the branches of a
    # junction. Of the two bars of a crossing, the decomposition runs one straight through. Without contacts
    # of its own, it carries the current of the other one across its whole length, 1/9 square.
    metal = kdb.Region([kdb.Box(*(round(150 * c) for c in box)) for box in boxes])
    measured = wire_squares(metal, [kdb.Point(round(150 * x), round(150 * y)) for x, y in pins]) - straight
    assert measured - reference == pytest.approx(deviation, abs=0.001)


@pytest.mark.parametrize('offset', [-1, 0, 1], ids=['below', 'at', 'above'])
def test_square_counting_separates_contacts_across_a_wire_at_a_cut(offset: int):
    # Two pins 70 nm apart across the vertical arm of a bend, just below, at and just above the
    # boundary at y = 150 nm between the corner square and the arm. Distinct contacts always have
    # a resistance between them, in either orientation. Square counting along the arm put them on
    # one cross-section (#922).
    metal = kdb.Region([kdb.Box(0, 0, 2000, 150), kdb.Box(1850, 0, 2000, 2000)])
    pins = [kdb.Point(1890, 150 + offset), kdb.Point(1960, 150 + offset)]
    squares = wire_squares(metal, pins)
    assert squares > 0
    assert wire_squares(metal.transformed(kdb.Trans.M45), [kdb.Trans.M45 * pin for pin in pins]) == \
        approx(squares, rel=1e-12)


@pytest.mark.parametrize('trans', [kdb.Trans.R0, kdb.Trans.R90], ids=['bottom to top', 'right to left'])
def test_square_counting_separates_contacts_on_opposite_edges_of_a_square(trans: kdb.Trans):
    # Contacts at the middles of opposite edges of a square have one square between them. Square counting along
    # the edges put them on one cross-section and shorted them (#922, #889).
    square = kdb.Region(kdb.Box(-3, -3, 3, 3)).transformed(trans)
    assert wire_squares(square, [trans * kdb.Point(0, -3), trans * kdb.Point(0, 3)]) == approx(1.0, rel=1e-12)
    # KLayout locates the terminals, 1 nm high, at their centers, half a nanometer within the sheet
    sheet = kdb.Region(kdb.Box(-300, -300, 300, 300)).transformed(trans)
    bottom, top = (kdb.Polygon(kdb.Box(-20, y, 20, y + 1)).transformed(trans) for y in (-300, 299))
    assert wire_squares(sheet, [trans * kdb.Point(0, -300)], [top]) == approx(599.5 / 600, rel=1e-12)
    assert wire_squares(sheet, [], [bottom, top]) == approx(599 / 600, rel=1e-12)
    # A via at the middle of the top edge, whose 60 nm cut contacts the sheet across its area. Taking the via for a
    # conductor across the whole sheet can only lower the resistance, to the 540 nm between the pin and the cut.
    via = [trans * kdb.Point(0, -300), trans * kdb.Point(0, 270)]
    assert wire_squares(sheet, via, via_ends=[False, True]) >= 540 / 600


@pytest.mark.parametrize('shift', [-1, 0, 1])
@pytest.mark.parametrize('trans', [kdb.Trans.R0, kdb.Trans.R90], ids=['bottom to top', 'right to left'])
def test_square_counting_separates_contacts_on_opposite_edges_of_a_tabbed_sheet(trans: kdb.Trans, shift: int):
    # A 600 nm square sheet with a tab at the top of its right edge, between pins at the middles of its bottom and
    # top edges, one shifted by a nanometer or not. The tab carries no current, so there is one square between the
    # pins. Square counting along the edges put them on one cross-section, or 1/600 square apart (#922). Each pin
    # contacts the sheet along its edge, as square counting contacts a pin across a wire.
    sheet = kdb.Region([kdb.Box(0, 0, 600, 600), kdb.Box(600, 500, 700, 600)]).transformed(trans)
    pins = [trans * kdb.Point(300, 0), trans * kdb.Point(300 + shift, 600)]
    assert wire_squares(sheet, pins) == approx(1.0, rel=1e-12)


@pytest.mark.parametrize('trans', [kdb.Trans.R0, kdb.Trans.R90], ids=['R0', 'R90'])
@pytest.mark.parametrize('shape', ['end beyond a notch', 'square pad'])
def test_square_counting_separates_a_contact_from_the_join_of_an_end_piece(shape: str, trans: kdb.Trans):
    # A piece at the end of a wire, joined to it on one side, with a pin that faces the join. The current leaves the
    # join across it. Square counting along the longer side of the piece, or x for a square, put the join and the
    # pin on one cross-section and shorted them (#922).
    if shape == 'end beyond a notch':
        # A notch 60 nm deep in the bottom of a 300 nm wide wire leaves an end piece 250 nm long, joined along the
        # top 240 nm of its side, with the pin 125 nm from the side
        metal = kdb.Region(kdb.Box(0, 0, 4000, 300)) - kdb.Region(kdb.Box(3500, 0, 3750, 60))
        pins = [kdb.Point(75, 150), kdb.Point(3875, 180)]
        expected = (3500 - 75) / 300 + 250 / 240 + 125 / 300
    else:
        # A 150 nm wide wire ends at the middle of the bottom of a square pad of 300 nm, with the pin 150 nm above
        metal = kdb.Region([kdb.Box(0, -2000, 150, 0), kdb.Box(-75, 0, 225, 300)])
        pins = [kdb.Point(75, -1925), kdb.Point(75, 150)]
        expected = 1925 / 150 + 150 / 300
    assert wire_squares(metal.transformed(trans), [trans * pin for pin in pins]) == approx(expected, rel=1e-12)


@pytest.mark.parametrize('trans', [kdb.Trans.R0, kdb.Trans.R90], ids=['R0', 'R90'])
@pytest.mark.parametrize('far', [(299, 300), (300, 300), (301, 300), (300, 299), (300, 298), (249, 299)],
                         ids=lambda far: f'far pin at {far[0]},{far[1]}')
@pytest.mark.parametrize('unloaded', [None, (50, 100), (100, 100), (101, 100), (150, 99), (248, 1), (352, 1)],
                         ids=lambda pin: f'unloaded pin at {pin[0]},{pin[1]}' if pin else 'two pins')
@pytest.mark.parametrize('terminals', [False, True], ids=['pins', 'terminals'])
def test_square_counting_separates_a_contact_from_a_join_on_a_side(terminals: bool,
                                                                    unloaded: Optional[Tuple[int, int]],
                                                                    far: Tuple[int, int], trans: kdb.Trans):
    # A 100 nm wide wire ends at the middle of the bottom of a 600 × 300 nm pad, between a pin just below the join
    # and one at or near the middle of the top of the pad. Taking the join and the line through the far pin across
    # the pad for perfect conductors can only lower the resistance, to the squares of the wire and of the pad between
    # them. Square counting across the join gives these squares where the far pin faces it.
    # - A pin elsewhere in the pad carries no current, but the pad then counts along its longer side, where the join
    #   on its bottom side and the far pin shared a cross-section, or lay 1/300 square apart (#922)
    # - Within the pad, the far pin took its cross-section down to the grid line next to the join, which an unloaded
    #   pin at y = 1 placed a nanometer above it, on either side of the far pin
    # - The far pin 1 nm beside the end of the join took its cross-section down to beside the join
    # - The unloaded pin at (100, 100) lies just outside the group of the far pin at (300, 299), and at (101, 100) just
    #   within it. Those at (150, 99) and (248, 1) lie just farther from the join along the axis than across it
    # Device terminals 2 nm wide in place of the far and the unloaded pin, which square counting locates at the centers
    # of their boxes, at these pins, take their lines of contact in the same way
    metal = kdb.Region([kdb.Box(250, -1000, 350, 0), kdb.Box(0, 0, 600, 300)])
    others = [kdb.Point(*far)] + ([kdb.Point(*unloaded)] if unloaded else [])
    if terminals:
        boxes = [kdb.Box(point, point).enlarged(1, 1) for point in others]
        squares = wire_squares(metal.transformed(trans), [trans * kdb.Point(300, -1)],
                               [kdb.Polygon(box).transformed(trans) for box in boxes])
    else:
        squares = wire_squares(metal.transformed(trans), [trans * pin for pin in [kdb.Point(300, -1), *others]])
    strips = 1 / 100 + far[1] / 600
    if unloaded is None and 250 <= far[0] <= 350:
        assert squares == approx(strips, rel=1e-12)
    else:
        assert squares >= strips * (1 - 1e-12)


def test_square_counting_keeps_the_joins_beside_a_via_apart():
    # A wire crosses a pad 150 nm wide beside a notch, and a floating via in the middle of the pad covers the
    # cross-sections of both joins of the wire to the pad, which run along the pad. Tied to the via, they shorted
    # the 45 nm of the pad on either side of its 60 nm cut. The current crosses, in series, the wire up to the
    # notch, the 90 nm beside it, the pad on either side of the via and the wire beyond the pad. Taking these
    # strips for resistors between perfect conductors can only lower the resistance, to their squares.
    metal = kdb.Region([kdb.Box(0, 0, 4000, 150), kdb.Box(2463, -400, 2613, 430)]) - \
        kdb.Region(kdb.Box(2363, 0, 2463, 60))
    pins = [kdb.Point(75, 75), kdb.Point(3925, 75), kdb.Point(2538, 75)]
    strips = (2363 - 75) / 150 + 100 / 90 + 2 * 45 / 830 + (3925 - 2613) / 150
    for trans in (kdb.Trans.R0, kdb.Trans.R90):
        assert wire_squares(metal.transformed(trans), [trans * pin for pin in pins],
                            via_ends=[False, False, True]) >= strips


def test_square_counting_separates_vias_of_an_array_on_a_plate():
    # A 3 × 3 array of 60 nm vias at a pitch of 300 nm on a 1200 nm square plate. Square counting along a column
    # put its vias on one cross-section and shorted them (#922). Taking the vias for perfect conductors across the
    # whole plate can only lower the resistance between two vias of a column, to the 480 nm between their rows over
    # the 1200 nm width, as adding conductance can (Rayleigh's monotonicity law). A fine tessellation gives
    # 1.07 squares, where the grid through the edges of the vias, too coarse to resolve the spreading of the
    # current around them, gives 0.69 squares.
    plate = kdb.Region(kdb.Box(0, 0, 1200, 1200))
    ends = [kdb.Point(300, 300), kdb.Point(300, 900)]
    vias = ends + [kdb.Point(x, y) for y in (300, 600, 900) for x in (300, 600, 900) if kdb.Point(x, y) not in ends]
    readings = [wire_squares(plate.transformed(trans), [trans * via for via in vias], via_ends=True)
                for trans in (kdb.Trans.R0, kdb.Trans.R90, kdb.Trans.M45)]
    assert readings == pytest.approx([readings[0]] * 3, rel=VIA_PRECISION, abs=0)
    assert readings[0] > 480 / 1200


@pytest.mark.parametrize('via_ends', [False, True], ids=['pins', 'vias'])
@pytest.mark.parametrize('loads', [(), ((100, 200), (1800, 1900))], ids=['unloaded arms', 'loaded arms'])
@pytest.mark.parametrize('upper', [(1799, 360), (1800, 360), (1801, 360), (1800, 399), (1800, 400), (1800, 401)],
                         ids=['1 nm left', 'above', '1 nm right', 'inside', 'on the boundary', 'in the arm'])
def test_square_counting_keeps_contacts_in_the_corner_square_of_a_bend_apart(
        upper: Tuple[int, int], loads: Tuple[Tuple[int, int], ...], via_ends: bool):
    # A contact in the corner square of a bend 400 nm wide, and another one above it, 1 nm to either side, just
    # inside the corner square, on its boundary with the arm, and 1 nm into the arm. Arms without contacts carry
    # no current and are left out, so the corner square had at most the arm above it as join, and as a square
    # counted along x: it shorted contacts above one another, and counted 1/400 squares between them 1 nm apart.
    # Loaded, the arms join the corner square on two sides. Unlike the squares, the bounds do not depend on the
    # orientation: the current between the contacts crosses each cross-section of the bend between them, 2000 nm
    # long up to y = 400 nm and 400 nm in the arm. Between 60 nm vias, these start at the edges of their cuts.
    metal = kdb.Region([kdb.Box(0, 0, 2000, 400), kdb.Box(1600, 0, 2000, 2000)])
    pins = [kdb.Point(1800, 40), kdb.Point(*upper)] + [kdb.Point(*load) for load in loads]
    low, high = (40 + 30, upper[1] - 30) if via_ends else (40, upper[1])
    bound = (min(high, 400) - low) / 2000 + max(high - 400, 0) / 400
    readings = [wire_squares(metal.transformed(trans), [trans * pin for pin in pins], via_ends=via_ends)
                for trans in (kdb.Trans(rotation, mirror, 0, 0) for mirror in (False, True) for rotation in range(4))]
    assert min(readings) >= bound
    assert readings == pytest.approx([readings[0]] * 8, rel=VIA_PRECISION if via_ends else 1e-12)


def every_orientation() -> List[kdb.Trans]:
    """The four rotations of a layout and of its mirror image"""
    return [kdb.Trans(rotation, mirror, 0, 0) for mirror in (False, True) for rotation in range(4)]


def squares_in_every_orientation(metal: kdb.Region, pins: Sequence[kdb.Point],
                                 via_ends: Union[bool, Sequence[bool]],
                                 terminals: Sequence[kdb.Polygon] = (),
                                 between: Tuple[int, int] = (0, 1)) -> List[float]:
    """
    The squares between two ports, in the four rotations of the layout and of its mirror image

    :param between: the indexes of the two ports, the pins first, then the terminals (see wire_squares)
    """
    return [wire_squares(metal.transformed(trans), [trans * pin for pin in pins],
                         [terminal.transformed(trans) for terminal in terminals], via_ends=via_ends, between=between)
            for trans in every_orientation()]


def network_in_every_orientation(metal: kdb.Region, pins: Sequence[kdb.Point], via_ends: bool,
                                 terminals: Sequence[kdb.Polygon] = ()) \
        -> List[List[Tuple[Tuple[Tuple[int, ...], ...], float]]]:
    """
    The elements of the network in the four rotations of the layout and of its mirror image (see wire_network),
    each with the indexes of the ports at its ends, the pins first, then the terminals. As in effective_resistance,
    a resistance of zero joins its ends, which then hold the ports of both. An internal node holds none.
    """
    networks = []
    for trans in every_orientation():
        resistances, ports = wire_network(metal.transformed(trans), [trans * pin for pin in pins],
                                          [terminal.transformed(trans) for terminal in terminals], via_ends=via_ends)
        joined = DisjointSets(sorted({node for nodes in resistances for node in nodes} | set(ports)))
        for nodes, resistance in resistances.items():
            if resistance == 0.0:
                joined.union(*nodes)
        held: Dict[str, List[int]] = defaultdict(list)
        for index, node in enumerate(ports):
            held[joined.find(node)].append(index)
        networks.append(sorted((tuple(sorted(tuple(held[joined.find(node)]) for node in nodes)), resistance)
                               for nodes, resistance in resistances.items() if resistance != 0.0))
    return networks


@pytest.mark.parametrize('width', [2400, 3600], ids=['square', 'oblong'])
def test_square_counting_counts_fewer_squares_between_a_terminal_and_more_vias(width: int):
    # A small device terminal in the middle of a plate, among vias on all sides that are tied together, as by the metal
    # above them. Four vias near the corners, then 4 × 4 and 6 × 6, each with those before.
    # - Tying more points of the plate to the vias can only lower the resistance (Rayleigh's monotonicity law).
    #   Among 4 × 4 vias, no line through the terminal, across the plate or along it, keeps its distance from all of
    #   them from side to side. It then contacted the plate at a single node, whose spreading resistance grows as
    #   the vias refine the grid: 0.34 rather than at most 0.28 squares with four vias
    # - Among the denser arrays, there are at least the squares on either side of the terminal up to the edges of the
    #   60 nm cuts next to it, in parallel. Lines that did not end before the vias would count fewer
    # - The vias that 6 × 6 add to 4 × 4 lie behind the four around the terminal, so they hardly matter. On the
    #   oblong plate, a line of the terminal ends between the lines of the grid through the vias. Taken only up to
    #   the last of them, 4 × 4 vias counted 0.149 and 6 × 6 vias 0.114 squares, rather than 0.111 and 0.108
    from tests.rcx25.rcx25_test_helpers import effective_resistance

    plate = kdb.Region(kdb.Box(-width // 2, -1200, width // 2, 1200))
    terminal = kdb.Polygon(kdb.Box(-100, -100, 100, 100))
    readings = []
    for ys in ((900,), (300, 900), (300, 600, 900)):
        xs = [y * width // 2400 for y in ys]
        vias = [kdb.Point(side * x, end * y) for x in xs for y in ys for side in (-1, 1) for end in (-1, 1)]
        squares = []
        for trans in every_orientation():
            resistances, ports = wire_network(plate.transformed(trans), [trans * via for via in vias],
                                              [terminal.transformed(trans)], via_ends=True)
            squares.append(effective_resistance(resistances, ports[0], ports[-1], joined=ports[:-1]))
        # Up to 36 vias round more than the few that VIA_PRECISION is for. One DBU counts at least 2e-4 squares
        assert squares == pytest.approx([squares[0]] * 8, rel=1e-7, abs=0)
        readings.append(squares[0])
    corners, inner, all_vias = readings
    assert (300 * width / 2400 - 30) / 2400 / 2 <= min(inner, all_vias)
    assert max(inner, all_vias) < corners
    assert all_vias == pytest.approx(inner, rel=0.15)


@pytest.mark.parametrize('overlapping, inward, other', [
    ((250, 629), (0, -1), (250, 150)), ((1029, 629), (-1, -1), (850, 150)), ((1029, 150), (-1, 0), (1029, 450)),
    ((500, 629), (0, -1), (500, -29)),
], ids=['side', 'corner', 'end', 'opposite sides'])
def test_square_counting_connects_a_via_that_only_touches_a_side(overlapping: Tuple[int, int],
                                                                 inward: Tuple[int, int], other: Tuple[int, int]):
    # LVS connects a 60 nm cut that touches the metal from outside, at a side or a corner. Beside another contact, no
    # line of the grid ran along that side, so the cut took no node and was open (#1090). It connects like one that
    # overlaps the metal by 1 nm, which changes the squares by less than twice as much as another nm does
    plate = kdb.Region(kdb.Box(0, 0, 1000, 600))
    touching, by_1, by_2 = (squares_in_every_orientation(
        plate, [kdb.Point(overlapping[0] + nm * inward[0], overlapping[1] + nm * inward[1]), kdb.Point(*other)],
        via_ends=True) for nm in (-1, 0, 1))
    assert touching == pytest.approx([touching[0]] * 8, rel=VIA_PRECISION, abs=0)
    assert abs(touching[0] - by_1[0]) <= 2 * abs(by_1[0] - by_2[0]) + VIA_PRECISION


def test_square_counting_places_the_grid_of_vias_at_the_end_they_touch():
    # Two vias touch the end of a wire from outside, 100 nm beyond a pin across the wire. Without a line at the end,
    # their grid went through the middle of the wire, and the squares from the pin to it were negative: −2 of them
    metal = kdb.Region(kdb.Box(0, 0, 1000, 200))
    pins = [kdb.Point(900, 100), kdb.Point(1030, 40), kdb.Point(1030, 160)]
    for trans in every_orientation():
        resistances, ports = wire_network(metal.transformed(trans), [trans * pin for pin in pins],
                                          via_ends=[False, True, True])
        assert min(resistances.values()) > 0
        assert {node for nodes in resistances for node in nodes} >= set(ports)
        assert wire_squares(metal.transformed(trans), [trans * pin for pin in pins],
                            via_ends=[False, True, True]) >= 100 / 200


@pytest.mark.parametrize('contacts', [
    [(0, 0), (1200, 1200)], [(300, 900), (900, 300)], [(100, 200), (500, 600), (900, 1000)],
], ids=['in opposite corners', 'within', 'three'])
def test_square_counting_counts_between_pins_on_a_diagonal_of_a_square(contacts: List[Tuple[int, int]]):
    # Pins as far apart along x as along y, on a pad without an axis of its own. The current leaves them along either
    # side, as the pins contact the pad across the other one, so the squares between them are those of one side.
    # Contacts along lines both ways, each over half of these squares, conducted along both sides at once: 0.67 rather
    # than 1 square between opposite corners.
    from tests.rcx25.rcx25_test_helpers import effective_resistance

    pad = kdb.Region(kdb.Box(0, 0, 1200, 1200))
    for trans in every_orientation():
        resistances, ports = wire_network(pad.transformed(trans), [trans * kdb.Point(*pin) for pin in contacts])
        assert [effective_resistance(resistances, *between) for between in itertools.combinations(ports, 2)] == \
            pytest.approx([abs(first[0] - second[0]) / 1200
                           for first, second in itertools.combinations(contacts, 2)], rel=1e-9)


def test_square_counting_counts_a_pin_and_a_via_on_a_diagonal_alike_in_every_orientation():
    # As far apart along x as along y, on a square pad but beside its own diagonals. A line of the pin along x leaves
    # other metal around the 60 nm cut than one along y: 0.28 or 0.18 squares, depending on the orientation. There are
    # at least the squares of the 170 nm up to the edge of the cut.
    pad = kdb.Region(kdb.Box(0, 0, 1200, 1200))
    readings = squares_in_every_orientation(pad, [kdb.Point(300, 300), kdb.Point(500, 100)], [False, True])
    assert min(readings) >= 170 / 1200
    assert readings == pytest.approx([readings[0]] * 8, rel=VIA_PRECISION, abs=0)


@pytest.mark.parametrize('pin', [(0, 0), (5, 5), (5, -10), (50, 50)], ids=lambda pin: f'pin at {pin[0]},{pin[1]}')
@pytest.mark.parametrize('via', [(340, 340), (310, 320), (200, 480)], ids=lambda via: f'vias at {via[0]},{via[1]}')
def test_square_counting_keeps_a_pin_apart_from_four_vias_around_it(via: Tuple[int, int], pin: Tuple[int, int]):
    # A pin in or near the middle of a square pad among 2 × 2 vias tied together, about as far from them along the pad
    # as across it, or not. Taking the pin and the two vias on either side for perfect conductors across the pad can
    # only lower the resistance, to the squares between the pin and the edges of the 60 nm cuts, in parallel, and the
    # same along the pad. Both lines of the pin, each up to the vias, conducted twice: 0.62 of these squares at the
    # middle, and 0.74 of them 5 nm beside it.
    from tests.rcx25.rcx25_test_helpers import effective_resistance

    pad = kdb.Region(kdb.Box(-600, -600, 600, 600))
    vias = [kdb.Point(side * via[0], end * via[1]) for side in (-1, 1) for end in (-1, 1)]
    readings = []
    for trans in every_orientation():
        resistances, ports = wire_network(pad.transformed(trans), [trans * point for point in [kdb.Point(*pin), *vias]],
                                          via_ends=[False] + [True] * 4)
        readings.append(effective_resistance(resistances, ports[0], ports[1], joined=ports[1:]))
    strips = max(1 / (1200 / (at - 30 - off) + 1200 / (at - 30 + off)) for at, off in zip(via, pin))
    assert min(readings) >= strips * (1 - VIA_PRECISION)
    assert readings == pytest.approx([readings[0]] * 8, rel=VIA_PRECISION, abs=0)


@pytest.mark.parametrize('width, contacts', [
    (1200, [(500, 400), (800, 1100), (1100, 800)]),
    (2400, [(700, 1100), (900, 200), (500, 800)]),
    (1200, [(500, 200), (900, 600), (400, 400), (1000, 1000), (1100, 900)]),
    (1200, [(100, 1100), (0, 1200), (1200, 0), (100, 100)]),
], ids=['on a square', 'on an oblong plate', 'diagonal to each other', 'in the corners of a square'])
def test_square_counting_keeps_contacts_apart_that_others_surround(width: int, contacts: List[Tuple[int, int]]):
    # Pins of which the current leaves at least two both ways, along the plate and across it, so that each of them
    # contacts it along two lines. The strip of the plate between two pins, taking both ends for perfect conductors,
    # can only lower the resistance, to its squares, either way. Each line keeps them alone, but the lines of two
    # such pins toward each other left 0.85 of the strip, or half of it where they crossed. The first two pins of
    # the third case are as far apart along the plate as across it, where neither line keeps more than the other.
    # A square has no axis of its own. In the last case, such pins took one line in some orientations only, and the
    # resistance between two of them changed by a factor of 18 with the orientation.
    from tests.rcx25.rcx25_test_helpers import effective_resistance

    plate = kdb.Region(kdb.Box(0, 0, width, 1200))
    readings = []
    for trans in every_orientation():
        resistances, ports = wire_network(plate.transformed(trans), [trans * kdb.Point(*pin) for pin in contacts])
        readings.append([effective_resistance(resistances, *between) for between in itertools.combinations(ports, 2)])
    strips = [max(abs(first[0] - second[0]) / 1200, abs(first[1] - second[1]) / width)
              for first, second in itertools.combinations(contacts, 2)]
    for squares in readings:
        assert all(counted >= strip * (1 - 1e-12) for counted, strip in zip(squares, strips)), (squares, strips)
        assert squares == pytest.approx(readings[0], rel=1e-9)


@pytest.mark.parametrize('via_ends', [False, True], ids=['pins', 'vias'])
@pytest.mark.parametrize('row', [0, 1], ids=['edge', 'first row'])
def test_square_counting_keeps_a_pad_contact_apart_from_a_narrower_wire_beside_it(row: int, via_ends: bool):
    # A pad 600 × 400 nm on a wire 100 nm wide, with contacts in the wire, 1 nm below the pad, and in the pad,
    # 175 nm beside the wire, at the bottom edge of the pad and in the row above it. A third contact without
    # current lies 1 nm beside that, 390 nm higher. Along x, the projection shorted these two, and along y the
    # first one to the wire, as both lie on one cross-section. The current between the measured contacts
    # crosses each vertical cross-section of the pad between them, and each horizontal one of the wire.
    # Between 60 nm vias, the bounds start at the edges of their cuts, 30 nm farther in.
    metal = kdb.Region([kdb.Box(250, -1000, 350, 0), kdb.Box(0, 0, 600, 400)])
    cut = 30 if via_ends else 0
    pins = [kdb.Point(300, -1 - cut), kdb.Point(75, row + cut), kdb.Point(76, 390 - cut)]
    bound = (250 - 75 - cut) / 400 + 1 / 100
    readings = squares_in_every_orientation(metal, pins, via_ends)
    assert min(readings) >= bound
    assert readings == pytest.approx([readings[0]] * 8, rel=VIA_PRECISION if via_ends else 1e-12)


@pytest.mark.parametrize('via_ends', [False, True], ids=['pins', 'vias'])
@pytest.mark.parametrize('offset', [-1, 0, 1], ids=['below the tie', 'at the tie', 'above the tie'])
def test_square_counting_keeps_a_contact_apart_from_the_join_of_the_corner_square_of_a_bend(offset: int,
                                                                                            via_ends: bool):
    # The bend 400 nm wide, with contacts 1 nm before its corner square and 100 nm into it, 200 nm high, and
    # a third contact without current 1 nm beside the second one, 105 nm higher. The upper arm carries no
    # current and is left out. Along x, the projection counts 1/400 squares between the contacts in the
    # corner square, which misses their bound by 0.05 squares, as much as along y, where the second contact
    # lies on one cross-section with the join of the corner square. Below the tie, the corner square counted
    # along x, above it, along y, and at it, either, depending on the orientation. Between 60 nm vias, the
    # bounds start at the edges of their cuts: the first contact lies 40 nm before the corner square, and the
    # tie 30 nm higher.
    metal = kdb.Region([kdb.Box(0, 0, 2000, 400), kdb.Box(1600, 0, 2000, 2000)])
    cut = 30 if via_ends else 0
    first = 1560 if via_ends else 1599
    pins = [kdb.Point(first, 200), kdb.Point(1700, 200), kdb.Point(1701, 305 + cut + offset)]
    bound = (1600 - first - cut) / 400 + (1700 - cut - 1600) / 2000
    readings = squares_in_every_orientation(metal, pins, via_ends)
    assert min(readings) >= bound
    assert readings == pytest.approx([readings[0]] * 8, rel=VIA_PRECISION if via_ends else 1e-12)


@pytest.mark.parametrize('via_ends', [False, True], ids=['pins', 'vias'])
@pytest.mark.parametrize('gap', [980, 1], ids=['980 nm below', '1 nm below'])
@pytest.mark.parametrize('xs', [(180,), (180, 1020)], ids=['one contact', 'two contacts'])
def test_square_counting_keeps_a_terminal_apart_from_contacts_beside_one_another(xs: Tuple[int, ...], gap: int,
                                                                                via_ends: bool):
    # The gate poly of a 10 V LDMOS of gf180mcuD, 1200 nm wide, with its contacts beside one another near its
    # top, and the gate terminal over the channel, 600 nm of the width, 980 nm below them. Along y, two
    # contacts lie on one cross-section. Along x, they lie apart, but the choice of the axis left out the
    # terminal, whose center then lay 120 and 720 nm from them over the 5940 nm length of the strip. The
    # current between a contact and the terminal crosses each horizontal cross-section between them, from
    # the top of the terminal to the contact, or to the lower edge of the cut of a 60 nm via. One contact
    # alone keeps the longer side. With the terminal 1 nm below the contacts, x misses fewer squares.
    # The orientations give the same network. Its solution, though, depends on the order of the nodes by about
    # 1e-9 with vias of 2.8e-7 Ω beside squares of 1 Ω, so the orientations compare the elements of the network.
    metal = kdb.Region(kdb.Box(0, -660, 1200, 5280))
    cut = 30 if via_ends else 0
    pins = [kdb.Point(x, 5090) for x in xs]
    terminal = kdb.Polygon(kdb.Box(0, 0, 600, 5090 - cut - gap))
    networks = network_in_every_orientation(metal, pins, via_ends, [terminal])
    assert [[ends for ends, _ in network] for network in networks] == [[ends for ends, _ in networks[0]]] * 8
    assert [[resistance for _, resistance in network] for network in networks] == \
           [pytest.approx([resistance for _, resistance in networks[0]], rel=1e-12)] * 8
    for contact in range(len(pins)):
        readings = squares_in_every_orientation(metal, pins, via_ends, [terminal], between=(contact, len(pins)))
        assert min(readings) >= gap / 1200


@pytest.mark.parametrize('trans', [kdb.Trans(rotation, mirror, 0, 0)
                                   for mirror in (False, True) for rotation in range(4)],
                         ids=lambda trans: str(trans).split()[0])
def test_square_counting_locates_a_terminal_at_its_center_in_every_orientation(trans: kdb.Trans):
    # A cut of a wire, e.g. at an exclusion marker or a cut cell, is a terminal one database unit wide
    # at its end. Its center lies half a unit within the wire: off the grid, where rounding moved it by
    # half a unit either way, depending on whether the wire runs along x or y and in which direction.
    metal = kdb.Region(kdb.Box(0, 0, 1000, 150)).transformed(trans)
    cut = kdb.Polygon(kdb.Box(999, 0, 1000, 150)).transformed(trans)
    assert wire_squares(metal, [trans * kdb.Point(100, 75)], [cut]) == pytest.approx(899.5 / 150, rel=1e-12)


@pytest.mark.parametrize('via_ends', [False, True], ids=['pins', 'vias'])
@pytest.mark.parametrize('contacts', [[(690, 500), (2070, 500)], [(690, 260), (690, 740), (2070, 260), (2070, 740)]],
                         ids=['one per pad', 'two per pad'])
def test_square_counting_joins_a_terminal_at_the_end_of_a_rectangle_in_either_direction(
        contacts: List[Tuple[int, int]], via_ends: bool):
    # A U symmetric about x = 1380 nm, with contacts in the pads at its ends and a terminal of the whole U, as at
    # the substrate contacts of a MOS capacitor. A pad counts along x, and the center of the box of the terminal
    # lies beyond its inner end: KLayout counts the squares up to the end of the left pad, but none in the right
    # one, which shorted the terminal to its contacts (#1044). Each pair of ports has the same resistance as its
    # mirror image. One contact per pad keeps the pads along x. Two above one another, as in the MOS capacitor,
    # also compare the pairs of contacts.
    u = kdb.Polygon([kdb.Point(*point) for point in [
        (50, -980), (50, 870), (820, 870), (820, 130), (310, 130), (310, -720), (2450, -720), (2450, 130),
        (1940, 130), (1940, 870), (2710, 870), (2710, -980)]])
    pins = [kdb.Point(*contact) for contact in contacts]
    mirrored = [pins.index(kdb.Point(2760 - pin.x, pin.y)) for pin in pins] + [len(pins)]
    pairs = [(i, j) for i in range(len(pins) + 1) for j in range(i + 1, len(pins) + 1)]
    readings = [[wire_squares(kdb.Region(u).transformed(trans), [trans * pin for pin in pins], [u.transformed(trans)],
                              via_ends=via_ends, between=pair) for pair in pairs]
                for trans in (kdb.Trans(rotation, mirror, 0, 0) for mirror in (False, True) for rotation in range(4))]
    mirror_images = [pairs.index(tuple(sorted((mirrored[i], mirrored[j])))) for i, j in pairs]
    precision = VIA_PRECISION if via_ends else 1e-12
    assert [readings[0][image] for image in mirror_images] == pytest.approx(readings[0], rel=precision)
    assert readings == [pytest.approx(readings[0], rel=precision)] * 8


@pytest.mark.parametrize('via_ends', [False, True], ids=['pins', 'vias'])
@pytest.mark.parametrize('notch, flip', [((0, 1), kdb.Trans.R0), ((149, 150), kdb.Trans.M45)],
                         ids=['outer side along x', 'inner side along y'])
@pytest.mark.parametrize('length', [148, 149, 150])
def test_square_counting_counts_a_notch_shorter_than_the_wire_is_wide(length: int, notch: Tuple[int, int],
                                                                      flip: kdb.Trans, via_ends: bool):
    # A notch 1 nm deep in an arm of the 150 nm wide bend leaves a piece of the arm 149 nm wide between
    # the boundaries across it at the ends of the notch. Shorter than that (148), the piece is wider than
    # long, so its longer side runs across the arm, where both boundaries lie at the same coordinate.
    # The notch adds its length at the narrower width, from either side of the arm, along x or y.
    bend = kdb.Region([kdb.Box(0, 0, 2000, 150), kdb.Box(1850, 0, 2000, 2000)])
    notched = bend - kdb.Region(kdb.Box(800, notch[0], 800 + length, notch[1]))
    pins = [kdb.Point(75, 75), kdb.Point(1925, 1925)]
    expected = wire_squares(bend, pins, via_ends=via_ends) + length * (1 / 149 - 1 / 150)
    assert wire_squares(notched.transformed(flip), [flip * pin for pin in pins], via_ends=via_ends) == \
           pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize('via_ends', [False, True], ids=['pins', 'vias'])
@pytest.mark.parametrize('trans', [kdb.Trans.R0, kdb.Trans.R90], ids=['along x', 'along y'])
@pytest.mark.parametrize('gap', [149, 150, 151])
def test_square_counting_counts_a_wire_between_notches_on_either_side(gap: int, trans: kdb.Trans, via_ends: bool):
    # Two notches 100 nm long and 1 nm deep, on either side of the 150 nm wide arm of the bend, leave the full
    # width between them, joined to the narrower pieces along 149 nm on opposite sides. Shorter than 150 nm, or
    # as long along y, the longer side of that piece runs across the arm, where its joins lie 1 nm apart.
    # Each notch adds its length at the narrower width: removing copper never lowers the resistance.
    bend = kdb.Region([kdb.Box(0, 0, 2000, 150), kdb.Box(1850, 0, 2000, 2000)])
    one = bend - kdb.Region(kdb.Box(700, 0, 800, 1))
    both = one - kdb.Region(kdb.Box(800 + gap, 149, 900 + gap, 150))
    pins = [trans * kdb.Point(75, 75), trans * kdb.Point(1925, 1925)]
    squares = [wire_squares(metal.transformed(trans), pins, via_ends=via_ends) for metal in (bend, one, both)]
    assert squares == sorted(squares)
    notch = 100 * (1 / 149 - 1 / 150)
    assert squares == pytest.approx([squares[0], squares[0] + notch, squares[0] + 2 * notch], rel=1e-12)


@pytest.mark.parametrize('trans', [kdb.Trans.R0, kdb.Trans.R90], ids=['along x', 'along y'])
@pytest.mark.parametrize('height', [299, 300, 301])
def test_square_counting_counts_a_pad_between_wires(height: int, trans: kdb.Trans):
    # A pad 300 nm long between two 150 nm wide wires, which join it in the middle of opposite sides. Taller
    # than long (301), or as tall along y, its longer side runs across the wires, where both joins lie at the
    # same coordinate. The current spreads over the height of the pad: 300 / height squares.
    bottom = -(height - 150) // 2
    metal = kdb.Region([kdb.Box(0, 0, 1000, 150), kdb.Box(1000, bottom, 1300, bottom + height),
                        kdb.Box(1300, 0, 2300, 150)])
    pins = [trans * kdb.Point(75, 75), trans * kdb.Point(2225, 75)]
    assert wire_squares(metal.transformed(trans), pins) == pytest.approx(2 * 925 / 150 + 300 / height, rel=1e-12)


@pytest.mark.parametrize('trans', [kdb.Trans.R0, kdb.Trans.R90], ids=['along x', 'along y'])
@pytest.mark.parametrize('depth', [1, 10, 60, 100])
def test_square_counting_counts_a_wire_between_notches_on_one_side(depth: int, trans: kdb.Trans):
    # Two notches 100 nm long and 900 nm apart in the same side of a 150 nm wide wire. Between them, the wire
    # is no branch to cut off lengthwise: it is shallower than long. Each notch adds its length at the
    # narrower width.
    wire = kdb.Region(kdb.Box(0, 0, 4000, 150))
    notched = wire - kdb.Region(kdb.Box(1000, 0, 1100, depth)) - kdb.Region(kdb.Box(2000, 0, 2100, depth))
    pins = [trans * kdb.Point(75, 75), trans * kdb.Point(3925, 75)]
    expected = 3850 / 150 + 2 * 100 * (1 / (150 - depth) - 1 / 150)
    assert wire_squares(notched.transformed(trans), pins) == pytest.approx(expected, rel=1e-12)


# A pad 330 nm long and 280 nm deep beside a 150 nm wide wire, and a jog through a 330 nm square pad
# between wires 130 nm wide, 125 nm apart. Pins at the ends of the wires, and a contact that carries
# no current in or beside the pad, or none, which must not change the resistance. Along its longer
# side, as in KLayout, the rectangle of the pad with the contact puts the joins on either side of the
# pad on one cross-section, or 125 nm apart along the jog's pad, whose strip between them they cross.
# They count its length over its width instead.
PAD = ([(0, 0, 4000, 150), (1835, -280, 2165, 0)], [(75, 75), (3925, 75)], (3850 - 330) / 150 + 330 / 430)
JOG = ([(125, 0, 255, 1000), (0, 1000, 330, 1330), (0, 1330, 130, 2330)], [(190, 65), (65, 2265)],
       2 * 935 / 130 + 1)


@pytest.mark.parametrize('trans', [kdb.Trans.R0, kdb.Trans.R90], ids=['R0', 'R90'])
@pytest.mark.parametrize('shape, contact', [
    (PAD, None), (PAD, (2000, -140)), (PAD, (2000, -20)), (PAD, (2000, 75)),
    (JOG, None), (JOG, (165, 1165)), (JOG, (300, 1165)), (JOG, (190, 1001)),
], ids=['pad', 'pad, in it', 'pad, near the wire', 'pad, in the wire',
        'jog', 'jog, in the pad', 'jog, beyond the wire', 'jog, at the wire'])
def test_square_counting_counts_a_pad_with_a_contact_between_its_joins(
        shape: Tuple[List[Tuple[int, int, int, int]], List[Tuple[int, int]], float],
        contact: Optional[Tuple[int, int]], trans: kdb.Trans):
    boxes, ends, expected = shape
    metal = kdb.Region([kdb.Box(*box) for box in boxes])
    pins = [kdb.Point(*point) for point in ends + ([contact] if contact else [])]
    assert wire_squares(metal.transformed(trans), [trans * pin for pin in pins]) == \
        pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize('via_ends', [False, True], ids=['pins', 'vias'])
@pytest.mark.parametrize('trans', [kdb.Trans.R0, kdb.Trans.R90], ids=['along x', 'along y'])
@pytest.mark.parametrize('notch, crossing, contact', [
    ((967, 1067), (1067, 1068), (1067, 30)), ((909, 1009), (908, 909), (908, 1)),
], ids=['before the notch', 'after the notch'])
def test_square_counting_counts_a_narrow_wire_crossing_beside_a_notch(
        notch: Tuple[int, int], crossing: Tuple[int, int], contact: Tuple[int, int], trans: kdb.Trans,
        via_ends: bool):
    # A wire 1 nm wide crosses a 150 nm wide one at the end of a notch 60 nm deep. Where they cross, a rectangle
    # 1 nm wide joins the wide wire on either side, 30 nm apart along the narrow wire, and holds a contact on its
    # edge, which carries no current. Between the contact and a join, the narrow strip seems to need 30 squares,
    # but the current can flow around it through the wide wire. Along the narrow wire, the rectangle counts these
    # 30 squares between its joins. The crossing adds copper, which can only lower the resistance, and at most
    # as much as the cross-sections it widens. Vias at the ends of the wide wire count from the edges of their
    # 60 nm cuts. The contact on the edge stays a pin, as a via there would cover the crossing.
    notched = kdb.Region(kdb.Box(0, 0, 4000, 150)) - kdb.Region(kdb.Box(notch[0], 0, notch[1], 60))
    crossed = notched + kdb.Region([kdb.Box(crossing[0], -280, crossing[1], 0),
                                    kdb.Box(crossing[0], 150, crossing[1], 290)])
    pins = [trans * kdb.Point(*point) for point in ((75, 75), (3925, 75), contact)]
    vias = [via_ends, via_ends, False]
    ends = 2 * 30 if via_ends else 0
    squares = wire_squares(notched.transformed(trans), pins, via_ends=vias)
    assert squares == pytest.approx((3850 - ends - 100) / 150 + 100 / 90, rel=1e-12, abs=2e-6)
    bound = (3850 - ends - 100 - 1) / 150 + 100 / 90 + 1 / 570
    assert bound <= wire_squares(crossed.transformed(trans), pins, via_ends=vias) <= squares


BUS = [(0, 0, 5000, 150), (500, 150, 650, 1150), (4500, 150, 4650, 1150)]


@pytest.mark.parametrize('via_ends', [False, True], ids=['pins', 'vias'])
@pytest.mark.parametrize('trans', [kdb.Trans.R0, kdb.Trans.R90], ids=['along x', 'along y'])
@pytest.mark.parametrize('position', [500, 649, 650, 651])
def test_square_counting_leaves_out_a_spur_without_contacts(position: int, trans: kdb.Trans, via_ends: bool):
    # A bus between two branches with contacts, and a spur on its other side: below the first branch (500),
    # overlapping it by 1 nm (649), meeting it at a corner (650) and 1 nm beyond (651). Without contacts, the
    # spur carries no current. It must not turn the bus across, which puts both branches on one cross-section.
    metal = kdb.Region([kdb.Box(*box) for box in BUS] + [kdb.Box(position, -1000, position + 150, 0)])
    pins = [trans * kdb.Point(575, 1075), trans * kdb.Point(4575, 1075)]
    centerline, turns = 1000 + 4000 + 1000, 2
    # The vias, if any, add less than a microohm each, at 1 Ω per square. The wire counts from the edges of
    # their 60 nm cuts.
    ends = 2 * 30 if via_ends else 0
    assert wire_squares(metal.transformed(trans), pins, via_ends=via_ends) == \
           pytest.approx((centerline - ends) / 150 - turns / 2, rel=1e-12, abs=2e-6)


@pytest.mark.parametrize('boxes,removed,pins', [
    ([(0, 0, 2000, 150), (1850, 0, 2000, 2000)], [(1940, 44, 2000, 143)], [(75, 75), (1925, 1925)]),
    (TEE + [(1925, -150, 2075, 0)], [], [(75, 75), (3925, 75)]),
    ([(0, 0, 4000, 150), (974, -150, 1124, 300)], [], [(75, 75), (3925, 75)]),
], ids=['notch in the outer corner of a bend', 'stub opposite a stem', 'pad as long as the wire is wide'])
def test_square_counting_does_not_depend_on_the_orientation(boxes: List[Tuple[int, int, int, int]],
                                                           removed: List[Tuple[int, int, int, int]],
                                                           pins: List[Tuple[int, int]]):
    # Rectangles cut across wires, where the cuts at a vertex are equally short, or where a cut to another
    # vertex caps a branch, as at a crossing of wires of equal widths but unequal lengths: the cuts must
    # follow the shape, not the order of the vertices or a preferred direction.
    metal = kdb.Region([kdb.Box(*box) for box in boxes]) - kdb.Region([kdb.Box(*box) for box in removed])
    readings = []
    for trans in (kdb.Trans(rotation, mirror, 0, 0) for mirror in (False, True) for rotation in range(4)):
        readings.append(wire_squares(metal.transformed(trans), [trans * kdb.Point(*pin) for pin in pins]))
    assert readings == pytest.approx([readings[0]] * 8, rel=1e-12)


@pytest.mark.parametrize('via_ends', [False, True], ids=['pins', 'vias'])
@pytest.mark.parametrize('up', [299, 300, 301])
@pytest.mark.parametrize('route, expected', [
    ('along the bar', 1850 / 150), ('across the bar', 350 / 150 + 150 / 2000), ('around the corner', 2 + 125 / 150),
], ids=['along the bar', 'across the bar', 'around the corner'])
def test_square_counting_runs_the_longer_wire_through_a_crossing(route: str, expected: float, up: int,
                                                                 via_ends: bool):
    # A 2000 nm bar crosses a wire of equal width that reaches 200 nm down and 299, 300 or 301 nm up, while
    # the bar reaches 300 nm left and 1550 nm right. At 300 nm, the arms up and left are equally long, and
    # a corner between them must not decide the crossing alone: the bar is the longer wire at every corner,
    # so it runs through in any orientation. Across it, the crossing counts its width over the bar's length.
    # Vias count from the edges of their 60 nm cuts.
    metal = kdb.Region([kdb.Box(0, 0, 2000, 150), kdb.Box(300, -200, 450, 150 + up)])
    left, right, top, bottom = (kdb.Point(75, 75), kdb.Point(1925, 75), kdb.Point(375, 375), kdb.Point(375, -125))
    pins = {'along the bar': [left, right], 'across the bar': [top, bottom], 'around the corner': [left, bottom]}[route]
    ends = 2 * 30 / 150 if via_ends else 0
    for trans in (kdb.Trans.R0, kdb.Trans.R90):
        assert wire_squares(metal.transformed(trans), [trans * pin for pin in pins], via_ends=via_ends) == \
            pytest.approx(expected - ends, rel=1e-12, abs=2e-6)


def test_square_counting_finds_cross_sections_once_per_rectangle():
    # A rail with a contacted finger every 500 nm stays one rectangle, with a join to each finger. Its
    # cross-sections bound the squares between every pair of joins, so finding them for each pair again
    # grows with the cube of the fingers. Found once per rectangle and axis, the boxes the queries visit
    # grow in proportion to the fingers, while the outer fingers stay apart by their squares and the rail's.
    from kpex.klayout import _square_counting
    indexed = _square_counting._indexed
    visited: List[kdb.Shape] = []

    class CountingTree:
        """A box tree that records the boxes its queries return"""

        def __init__(self, boxes: Sequence[kdb.Box]):
            self.tree = indexed(boxes)

        def each_overlapping(self, box: kdb.Box) -> List[kdb.Shape]:
            shapes = list(self.tree.each_overlapping(box))
            visited.extend(shapes)
            return shapes

        def each_touching(self, box: kdb.Box) -> List[kdb.Shape]:
            shapes = list(self.tree.each_touching(box))
            visited.extend(shapes)
            return shapes

    counts = {}
    with mock.patch.object(_square_counting, '_indexed', CountingTree):
        for fingers in (8, 16, 32):
            xs = [500 * finger for finger in range(1, fingers + 1)]
            metal = kdb.Region([kdb.Box(0, 0, xs[-1] + 500, 150)] + [kdb.Box(x - 75, 150, x + 75, 1150) for x in xs])
            pins = [kdb.Point(xs[0], 1075), kdb.Point(xs[-1], 1075)] + [kdb.Point(x, 1075) for x in xs[1:-1]]
            visited.clear()
            assert wire_squares(metal, pins) == pytest.approx(2 * 925 / 150 + (xs[-1] - xs[0]) / 150, rel=1e-12)
            counts[fingers] = len(visited)
    assert counts[16] <= 2 * counts[8] and counts[32] <= 2 * counts[16], counts


def test_square_counting_leaves_no_nodes_of_its_grids():
    # Vias in two staggered rows along a plate, closer to each other along it than across it, form one zone. With the
    # first and the last via beside the other edge, lines of the grid run past all others. The time of an RC extraction
    # grows with the nodes, as each receives its part of the capacitances: the nodes of the grids, about ten per via
    # here, took `ota_top` from 3 to 443 s (#1084).
    # - Each via has a node on the plate and one on the pad above it, and there are no others
    # - Replacing the nodes joins each via to the others that no contacts screen from it. Conductances to vias far away
    #   are negligible, so twice as many vias have about twice as many resistors, not four times
    resistors = {}
    for vias in (128, 256):
        plate = kdb.Region(kdb.Box(0, 0, 200 * vias + 200, 1000))
        pins = [kdb.Point(200 * i + 200, 900 if i in (0, vias - 1) else 100 + 300 * (i % 2)) for i in range(vias)]
        resistances, _ = wire_network(plate, pins, via_ends=True)
        assert len({node for nodes in resistances for node in nodes}) == 2 * vias
        resistors[vias] = len(resistances)
    assert resistors[256] <= 2.5 * resistors[128], resistors


@pytest.mark.parametrize('width', [149, 150, 151])
def test_square_counting_divides_a_bend_at_a_tap(width: int):
    # A tap at the center of the corner square, whether the narrower vertical arm (149), the horizontal one (151)
    # or neither (150) owns the corner. Square counting put the tap on the cross-section of the join of the other
    # arm, which shorted them and split the bend into parts that added up to the whole (#922). A point between
    # the arms separates neither from the other, so the parts add up to more, as effective resistance satisfies
    # the triangle inequality. Unloaded, the tap brings in the grid of the corner, which counts the corner square
    # at no less than the half square of square counting, and at most a hundredth of a square above two-dimensional
    # current flow: 4/7 squares where the arms are equally wide (see test_right_angle_wire_resistance).
    metal = kdb.Region([kdb.Box(0, 0, 2000, 150), kdb.Box(2000 - width, 0, 2000, 2000)])
    a, tap, b = kdb.Point(75, 75), kdb.Point(1925, 75), kdb.Point(1925, 1925)
    whole = wire_squares(metal, [a, b, tap])
    assert wire_squares(metal, [a, tap, b]) + wire_squares(metal, [tap, b, a]) > whole
    # Allow for the center of the corner on the grid, as in test_right_angle_wire_resistance
    arms = (2000 - width - 75) / 150 + 1775 / width
    assert arms + 0.5 - 0.01 < whole < arms + BEND_SQUARES + 0.02


@pytest.mark.parametrize('trans', [kdb.Trans.R0, kdb.Trans.R90], ids=['R0', 'R90'])
def test_square_counting_keeps_a_join_under_a_via_off_the_corners(trans: kdb.Trans):
    # A sliver 150 nm long and 1 nm high on the side of a 150 nm wire, with a floating 60 nm via at its middle,
    # which covers the sliver and the bottom of the wire. The sliver counts across its join to the wire, as the
    # via faces it, so the join stands for the via along the whole sliver. In the wire, the via takes the nodes of
    # the join, but for the corners where it meets the joins to the rest of the wire. Standing for the join there,
    # the corners would extend the via to them and lower the resistance below the strips that the via does not
    # reach, from the edges of the vias at the ends to the floating via.
    metal = kdb.Region([kdb.Box(0, 0, 4000, 150), kdb.Box(2308, -1, 2458, 0)])
    pins = [kdb.Point(75, 75), kdb.Point(3925, 75), kdb.Point(2383, -1)]
    strips = (2353 - 105) / 150 + (3895 - 2413) / 150
    assert wire_squares(metal.transformed(trans), [trans * pin for pin in pins], via_ends=True) >= strips * (1 - 1e-9)


def test_square_counting_locates_a_junction_at_its_cut():
    # KLayout's API cannot set the locations of the nodes it does not create
    tech, _ = via_stack('box')
    tech.ClearField('vias')
    pins = [kdb.Point(75, 75), kdb.Point(3925, 75), kdb.Point(2000, 1925)]
    metal = kdb.Region([kdb.Box(*box) for box in TEE])
    piece, = pieces_of(extract_resistor_network(tech, {0: metal}, {0: pins}, {}, 0.001))
    junction, = [node for node in piece if node.kind is ResistanceNodeKind.INTERNAL]
    assert junction.location == GridBox((1925, 150), (2075, 150))
    terminals = sorted((node.terminal_index, node.location) for node in piece if node is not junction)
    assert terminals == [(i, GridBox((p.x, p.y), (p.x, p.y))) for i, p in enumerate(pins)]


def test_simplification_keeps_the_location_of_a_joined_junction():
    # Without resistance, the simplification joins the junction of the T into one of the pins that it
    # shorts. As KLayout keeps any of them, each takes over the location of the junction.
    tech, _ = via_stack('box', sheet_resistance=0.0)
    tech.ClearField('vias')
    tech.skip_simplify = False
    pins = [kdb.Point(75, 75), kdb.Point(3925, 75), kdb.Point(2000, 1925)]
    metal = kdb.Region([kdb.Box(*box) for box in TEE])
    piece, = pieces_of(extract_resistor_network(tech, {0: metal}, {0: pins}, {}, 0.001))
    cut = kdb.Box(1925, 150, 2075, 150)
    expected = [(i, cut + kdb.Box(p, p)) for i, p in enumerate(pins)]
    assert sorted((node.kind, node.terminal_index, node.location) for node in piece) == [
        (ResistanceNodeKind.POINT_TERMINAL, i, GridBox((b.left, b.bottom), (b.right, b.top))) for i, b in expected]


def test_square_counting_does_not_depend_on_memory_addresses():
    # KLayout orders the parts of a polygon by their addresses, which changes the last bit of the
    # resistance of this U in about 2% of its extractions in KLayout 0.30.14 (#951)
    u = kdb.Polygon.from_s('(643,0;643,3486;0,3486;0,4606;875,4606;875,7306;1485,7306;1485,4606;2360,4606;'
                           '2360,3486;1643,3486;1643,1000;10813,1000;10813,3486;10000,3486;10000,4606;10875,4606;'
                           '10875,7306;11485,7306;11485,4606;12360,4606;12360,3486;11813,3486;11813,0)')
    tech, _ = via_stack('box')
    tech.ClearField('vias')

    def extraction() -> List[Tuple]:
        network = resistance_network(extract_resistor_network(
            tech, {0: kdb.Region(u)}, {0: [kdb.Point(1385, 5826), kdb.Point(10975, 6251)]}, {}, 0.001), 0.001)
        nodes = {node.node_id: (node.kind.name, node.terminal_index, str(node.location)) for node in network.nodes}
        return [(nodes[e.node_id_a], nodes[e.node_id_b], e.resistance.hex()) for e in network.elements]

    first = extraction()
    assert all(extraction() == first for _ in range(300))


def test_unknown_wire_algorithm_is_not_a_default():
    tech, regions = via_stack('box')
    tech.conductors[0].algorithm = 79
    with pytest.raises(RExtractionTechError, match='algorithm 79'):
        extract_stack(tech, regions)


def test_coincident_pins_keep_their_short_and_sheet_resistance():
    # The two labels on the left are one electrical node, one square from B.
    pins = [(0, -3, 0, 'A'), (0, -3, 0, 'C'), (0, 3, 0, 'B')]
    metal = kdb.Region(kdb.Box(-3, -3, 3, 3))
    extractor, request = request_for_regions(RExtractorTech.ALGORITHM_SQUARE_COUNTING, {0: metal}, pins)
    network, = extractor.extract(request).networks
    names = {node.node_id: node.node_name for node in network.nodes if node.node_kind == RNode.KIND_PIN}
    short, wire = sorted(network.elements, key=lambda e: e.resistance)
    assert {names[short.node_a.node_id], names[short.node_b.node_id]} == {'A', 'C'}
    assert short.resistance == 0.0
    assert 'B' in (names[wire.node_a.node_id], names[wire.node_b.node_id])
    assert wire.resistance == pytest.approx(1.0)


def test_upper_tip_label_outside_top_circuit_is_not_required():
    pins = [(0, 0, -3, 'A'), (0, 0, 3, 'B')]
    extractor, request = request_for_regions(RExtractorTech.ALGORITHM_SQUARE_COUNTING, {0: diamond(3, 3)}, pins)
    net = request.net_extraction_requests[0]
    net.subcell_pins.add().CopyFrom(net.pins[1])
    del net.pins[1]
    network, = extractor.extract(request).networks
    assert [n.node_name for n in network.nodes if n.node_kind == RNode.KIND_PIN] == ['A']


def test_tip_pin_inside_excluded_block_names_its_cut():
    pins = [(0, 0, -3, 'A'), (0, 0, 3, 'B')]
    exclusions = Exclusions.from_region(kdb.Region(kdb.Box(-4, 1, 4, 4)), ports=True)
    extractor, request = request_for_regions(RExtractorTech.ALGORITHM_SQUARE_COUNTING,
                                             {0: diamond(3, 3)}, pins, exclusions)
    network, = extractor.extract(request).networks
    assert {n.node_name: n.node_kind for n in network.nodes} == {'A': RNode.KIND_PIN, 'B': RNode.KIND_EXCLUSION_PORT}


def test_subcell_pin_names_only_a_port_within_an_exclusion_marker():
    # B is a label in a subcell: no port of the net, but the name of the port of the model within the marker
    pins = [(0, 0, -3, 'A'), (0, 0, 3, 'B')]
    exclusions = Exclusions.from_region(kdb.Region(kdb.Box(-4, 1, 4, 4)), ports=True)
    extractor, request = request_for_regions(RExtractorTech.ALGORITHM_SQUARE_COUNTING,
                                             {0: diamond(3, 3)}, pins, exclusions)
    net = request.net_extraction_requests[0]
    net.subcell_pins.add().CopyFrom(net.pins[1])
    del net.pins[1]
    network, = extractor.extract(request).networks
    assert {n.node_name: n.node_kind for n in network.nodes} == {'A': RNode.KIND_PIN, 'B': RNode.KIND_EXCLUSION_PORT}


def test_lvs_name_decides_which_labels_name_the_net():
    # KPEX names the net VDD after a label in a subcell, the LVS netlist $1: no label names it there,
    # so its port is at its first label rather than at VDD (#404)
    pins = [(0, -3, 0, 'A'), (0, 3, 0, 'VDD')]
    extractor, request = request_for_regions(RExtractorTech.ALGORITHM_SQUARE_COUNTING,
                                             {0: kdb.Region(kdb.Box(-3, -1, 3, 1))}, pins)
    net = request.net_extraction_requests[0]
    net.net_name = 'VDD'
    for pin in net.pins:
        pin.net_name = net.net_name

    def pin_names() -> List[str]:
        network, = extractor.extract(request).networks
        return [n.node_name for n in network.nodes if n.node_kind == RNode.KIND_PIN]

    assert pin_names() == ['VDD']
    net.lvs_name = '$1'
    assert pin_names() == ['A']


def piece_names(extractor: RExtractor, request: RExtractionRequest) -> Set[str]:
    network, = extractor.extract(request).networks
    return {name for node in network.nodes for name in node.piece_names}


def test_piece_names_avoid_the_net_names_of_the_circuit():
    # A label can have any text, also the one of a piece of another net
    exclusions = Exclusions.from_region(kdb.Region(kdb.Box(-4, 1, 4, 4)), ports=True)
    extractor, request = request_for_regions(RExtractorTech.ALGORITHM_SQUARE_COUNTING,
                                             {0: diamond(3, 3)}, [(0, 0, -3, 'A'), (0, 0, 3, 'B')], exclusions)
    names = piece_names(extractor, request)
    assert names
    request.circuit_net_names.extend(sorted(names))
    assert piece_names(extractor, request) == {f"{name}#" for name in names}
    request.circuit_net_names.extend(sorted(f"{name}#" for name in names))
    assert piece_names(extractor, request) == {f"{name}##" for name in names}


@pytest.mark.parametrize('second', [
    pytest.param(kdb.Box(0, 0, 1000, 1000), id='coincident'),
    pytest.param(kdb.Box(200, 200, 800, 800), id='nested'),
    pytest.param(kdb.Box(500, 0, 1500, 1000), id='overlapping'),
    pytest.param(kdb.Box(1000, 0, 2000, 1000), id='abutting'),
    pytest.param(kdb.Box(1001, 0, 2001, 1000), id='one_dbu_apart'),
])
@pytest.mark.parametrize('algorithm', [
    pytest.param(RExtractorTech.ALGORITHM_SQUARE_COUNTING, id='square_counting'),
    pytest.param(RExtractorTech.ALGORITHM_TESSELATION, id='tessellation'),
])
def test_terminals_on_one_another(second: kdb.Box, algorithm: RExtractorTech.Algorithm):
    # NOTE: e.g. the terminals of two devices on shared metal. KLayout's tessellation gives a node to only one of
    #       terminals that overlap or abut, so the device of the other would stay on its net, without the
    #       resistance to it. Square counting places each terminal at its center
    request = RExtractionRequest(database_unit_um=0.001, layers=resistance_layers([1.0]))
    add_net(request, {0: kdb.Region(kdb.Box(0, 0, 12000, 1000))},
            terminals=[(0, kdb.Box(0, 0, 1000, 1000), 'A'), (0, second, 'B'), (0, kdb.Box(11000, 0, 12000, 1000), 'C')],
            net_name='N')
    extractor = RExtractor(klayout_solver(algorithm))
    separate = second.left > 1000
    if algorithm == RExtractorTech.ALGORITHM_TESSELATION and not separate:
        with pytest.raises(RExtractionTechError, match="net 'N' on metal0 has no node for the terminal [AB] of device 1"):
            extractor.extract(request)
        return
    from tests.rcx25.rcx25_test_helpers import network_resistance
    network, = extractor.extract(request).networks
    center_distance = (second.center().x - 500) / 1000
    expected = 0.001 if algorithm == RExtractorTech.ALGORITHM_TESSELATION else center_distance
    assert network_resistance(network, 'A', 'B') == pytest.approx(expected, rel=1e-9)


def two_islands_with_tap(tap_layer_ids: Sequence[Optional[int]]) -> Tuple[RExtractor, RExtractionRequest]:
    """
    Two pieces of one net, joined by LVS through the substrate where the conductor 0 touches the tap layer 9,
    as read from a saved request

    :param tap_layer_ids: of the tap connections to conductor 0, None for one without tap layer.
                          The shape on the tap layer 9 is only there if one of them is 9, as the request has
                          no shapes on other layers than its conductors, vias and tap layers
    """
    regions = {0: kdb.Region(kdb.Box(-10, 0, -6, 2)) + kdb.Region(kdb.Box(6, 0, 10, 2))}
    if 9 in tap_layer_ids:
        regions[9] = kdb.Region(kdb.Box(8, 0, 9, 2))
    extractor, request = request_for_regions(RExtractorTech.ALGORITHM_SQUARE_COUNTING, regions,
                                             [(0, -8, 1, 'A'), (0, 8, 1, 'B')])
    for tap_layer_id in tap_layer_ids:
        connection = request.tap_connections.add()
        connection.conductor.id = 0
        if tap_layer_id is not None:
            connection.tap_layer.id = tap_layer_id
    return extractor, RExtractionRequest.FromString(request.SerializeToString())


@pytest.mark.parametrize('tap_layer_ids, joined', [([], []), ([9], ['B'])], ids=['without', 'with'])
def test_tap_connection_joins_conductor_to_substrate(tap_layer_ids: List[int], joined: List[str]):
    extractor, request = two_islands_with_tap(tap_layer_ids)
    network, = extractor.extract(request).networks
    names = {node.node_id: node.node_name for node in network.nodes}
    assert sorted(names[node_id] for node_id in network.substrate_joined_node_ids) == joined


@pytest.mark.parametrize('tap_layer_id', [None, 0, 3], ids=['absent', 'conductor', 'via'])
def test_tap_connection_of_conductor_or_via_is_rejected(tap_layer_id: Optional[int]):
    # NOTE: the conductor as tap layer, explicitly or as an absent one reads, would join both islands
    extractor, request = two_islands_with_tap([tap_layer_id])
    with pytest.raises(RExtractionTechError, match=r'^tap connection'):
        extractor.extract(request)


@pytest.mark.parametrize('algorithm', [RExtractorTech.ALGORITHM_SQUARE_COUNTING,
                                       RExtractorTech.ALGORITHM_TESSELATION])
@pytest.mark.parametrize('width, height, inset, enclosure, offset', [
    (11, 22, 4, 0, 0),  # Correct total area can hide disconnected via nodes on a sloping boundary.
    (9, 14, 3, 1, 0),   # Enclosure isolates the area error from the missing connections.
    (9, 14, 3, 0, 0),
    (5, 15, 1, 0, 0),   # One DBU between the tips leaves little room for an interior contact.
    (3, 3, 1, 0, 1001),  # At 45 degrees a translation alone can lose a half-square-DBU piece.
])
def test_sloping_via_preserves_footprint_and_terminal_resistance(
        width: int, height: int, inset: int, enclosure: int, offset: int, algorithm: RExtractorTech.Algorithm):
    cut = diamond_ring(width, height, inset).moved(offset, -offset)
    area = 2 * (width * height - (width - inset) * (height - inset))
    tech, _ = via_stack('box', sheet_resistance=0.0)
    for conductor in tech.conductors:
        conductor.algorithm = algorithm
        conductor.triangulation_min_b = 0.5
    metal = cut.sized(enclosure)
    regions = {layer: metal.dup() if layer < 3 else cut.dup() for layer in range(5)}
    _, prepared = prepare_via_regions(tech, regions)
    assert sum(p.area2() for p in prepared[3].each()) == 2 * area
    assert (prepared[3] ^ cut).is_empty()

    x = width - inset // 2
    ports = {0: [kdb.Point(offset - x, -offset)], 2: [kdb.Point(offset + x, -offset)]}
    network = extract_resistor_network(tech, regions, ports, {}, 0.001)
    assert len(pieces_of(network)) == 1
    # Simplification discards floating cuts. Only the two-terminal value detects
    # their missing conductance after the ideal sheets have been collapsed.
    network.simplify()
    assert network.num_nodes() == 2
    element, = network.each_element()
    assert element.resistance() == pytest.approx(2 / (area * 0.001 ** 2), rel=1e-14)
    assert (regions[3] ^ cut).is_empty()


def test_sloping_via_exclusion_uses_interior_contact_and_keeps_original_footprint():
    # The upper-right contact is just inside the edge at x=5, so a marker
    # starting at x=4 cannot contain the full one-DBU neighbourhood.
    cut = diamond_ring(10, 15, 3)
    assert polygons_by_center_inside(cut, kdb.Region(kdb.Box(4, 0, 12, 16))).is_empty()
    selected = polygons_by_center_inside(cut, kdb.Region(kdb.Box(3, 0, 12, 16)))
    assert (selected ^ (cut & kdb.Region(kdb.Box(0, 0, 10, 15)))).is_empty()


def oblique_ring(sides: int) -> kdb.Region:
    if sides == 5:
        hull = [(1000, 0), (309, 951), (-809, 588), (-809, -588), (309, -951)]
        hole = [(600, 0), (185, 571), (-485, 353), (-485, -353), (185, -571)]
    elif sides == 6:
        hull = [(985, 174), (342, 940), (-643, 766), (-985, -174), (-342, -940), (643, -766)]
        hole = [(689, 122), (239, 658), (-450, 536), (-689, -122), (-239, -658), (450, -536)]
    else:
        raise ValueError(f'Expected 5 or 6 sides, got {sides}')
    polygon = kdb.Polygon([kdb.Point(x, y) for x, y in hull])
    polygon.insert_hole([kdb.Point(x, y) for x, y in hole])
    return kdb.Region(polygon)


@pytest.mark.parametrize('sides', [5, 6])
def test_oblique_ring_keeps_exact_footprint_and_terminal_resistance(sides: int):
    # Rounding an extra boundary vertex changes the area of each of these rings.
    cut = oblique_ring(sides)
    tech, _ = via_stack('box', sheet_resistance=0)
    regions = {layer: cut.dup() for layer in range(5)}
    _, prepared = prepare_via_regions(tech, regions)
    assert (prepared[3] ^ cut).is_empty()
    area2 = next(cut.each()).area2()
    assert sum(piece.area2() for piece in prepared[3].each()) == area2
    network = extract_resistor_network(tech, regions, {0: [kdb.Point(-710, 0)], 2: [kdb.Point(800, 0)]},
                                       {}, 0.001)
    network.simplify()
    assert network.num_nodes() == 2
    resistance, = network.each_element()
    assert resistance.resistance() == pytest.approx(2 / (area2 / 2 * 0.001 ** 2), rel=1e-14)


def test_oblique_cut_keeps_multiple_holes_and_uses_only_input_vertices():
    polygon = kdb.Polygon([kdb.Point(x, y) for x, y in
                           [(0, 0), (140, 11), (152, 100), (90, 90), (68, 109), (0, 98)]])
    for hole in ([(10, 30), (26, 22), (52, 33), (28, 54)], [(78, 40), (99, 34), (121, 57), (92, 65)]):
        polygon.insert_hole([kdb.Point(x, y) for x, y in hole])
    cut = kdb.Region(polygon)
    selected = polygons_by_center_inside(cut, kdb.Region(cut.bbox().enlarged(2)))
    assert (selected ^ cut).is_empty()
    vertices = {edge.p1 for edge in polygon.each_edge()}
    pieces = list(selected.each())
    assert all(piece.is_convex() and set(piece.each_point_hull()) <= vertices for piece in pieces)
    assert sum(piece.area2() for piece in pieces) == polygon.area2()


@pytest.mark.parametrize('points, area2, components', [
    # No quarter-DBU step from the centre lands inside this half-square-DBU triangle.
    ([(21, -2), (14, 1), (19, -1)], 1, 1),
    # The native partition places a fractional vertex on the pentagon's long left edge.
    ([(-33, -36), (-27, 48), (2, 43), (-18, 37), (-22, 22)], 1029, 1),
    # These two cuts visit their shared corner twice in the merged contour.
    ([(-26, -47), (5, 15), (-15, 37), (-34, 45), (13, 31), (5, 15), (49, -35), (5, -39)], 4656, 2),
    # A straight edge hides the second visit to (2, 3) after merging.
    ([(2, 0), (2, 5), (6, 2), (2, 3), (8, 0)], 26, 2),
])
def test_oblique_via_preserves_footprint_and_conductance(
        points: List[Tuple[int, int]], area2: int, components: int, capfd: pytest.CaptureFixture[str]):
    cut = kdb.Region(kdb.Polygon([kdb.Point(x, y) for x, y in points]))
    tech, _ = via_stack('box', sheet_resistance=0.0)
    regions = {layer: cut.dup() for layer in range(5)}
    _, prepared = prepare_via_regions(tech, regions)
    assert sum(piece.area2() for piece in prepared[3].each()) == area2
    assert (prepared[3] ^ cut).is_empty()
    mask = kdb.Region(kdb.Box(-60, -60, 60, 60))
    assert (polygons_by_center_inside(cut, mask) ^ cut).is_empty()

    # With no enclosure the metal repeats the via contour. A shared point
    # has no conducting cross-section and must not short the two stacks.
    assert len(list(prepared[0].each_merged())) == components
    assert not regions[0].min_coherence
    network = extract_resistor_network(tech, regions, {}, {}, 0.001)
    assert len(pieces_of(network)) == components
    assert_stack_conductance(network, area2 / 2)
    assert 'ERROR:' not in capfd.readouterr().err


def test_another_cut_requiring_finer_grid_does_not_move_existing_contact():
    # An exclusion mask sees one layer, while extraction scales the entire net.
    # The contact on the first layer must stay in the same physical position.
    triangle = kdb.Polygon([kdb.Point(0, 0), kdb.Point(0, 4), kdb.Point(4, 0)])
    thin = kdb.Polygon([kdb.Point(21, -2), kdb.Point(14, 1), kdb.Point(19, -1)])
    for cuts in ([triangle], [thin, triangle], [triangle, thin]):
        scale = via_grid_scale(cuts)
        transform = via_grid_transform(triangle.bbox() + thin.bbox(), scale)
        contact = via_contact(triangle.transformed(transform), scale)
        assert contact.to_dtype(1 / scale) == kdb.DPoint(1.75, 2)


def test_mixed_via_cuts_preserve_gaps_and_area_far_from_origin():
    # A distant translation must not bend an edge when removing collinear
    # vertices. Keep a one-DBU gap next to an ordinary rectangular via.
    cut = diamond_ring(9, 14, 3)
    cut.insert(kdb.Box(10, -1, 13, 2))
    cut.move(200_000_000, -200_000_000)
    tech, _ = via_stack('box', sheet_resistance=0)
    regions = {layer: cut.dup() for layer in range(5)}
    network = extract_resistor_network(tech, regions, {}, {}, 0.001)
    assert len(pieces_of(network)) == 2
    conductance = sum(1 / element.resistance() for element in network.each_element()
                      if {element.a().layer(), element.b().layer()} == {0, 1})
    assert conductance == pytest.approx((120 + 9) * 0.001 ** 2, rel=1e-14, abs=0)


@pytest.mark.parametrize('enclosure', [0, 1, 50])
@pytest.mark.parametrize('offset', [kdb.Vector(0, 0), kdb.Vector(-27, -15), kdb.Vector(28, 16)])
def test_diagonal_ring_via_connects_without_enclosure(enclosure: int, offset: kdb.Vector):
    # #720: one rounded centre falls off a diagonal. Translation and zero/one-DBU
    # enclosure distinguish an exact connection from accidental landing metal.
    cut = octagonal_ring(offset)
    metal = cut.sized(enclosure)
    tech, _ = via_stack('ring')
    regions = {layer: metal.dup() for layer in range(3)}
    regions.update({3: cut, 4: cut.dup()})
    prepared_tech, prepared_regions = prepare_via_regions(tech, regions)
    assert (prepared_regions[3] ^ cut).is_empty()
    assert prepared_regions[3].area() == cut.area()
    vertices = {0: [kdb.Point(-4907, 7) + offset], 2: [kdb.Point(4933, 7) + offset]}
    network = extract_resistor_network(tech, regions, vertices, {}, 0.001)
    assert len(pieces_of(network)) == 1
    assert_stack_conductance(network, cut.area())
    for node in network.each_node():
        if node.type() == klp.RNodeType.VertexPort:
            assert node.location().center() == vertices[node.layer()][node.port_index()].to_dtype(0.001)


@pytest.mark.parametrize('shape, area', [('diamond', 10.0), ('triangle', 0.5), ('odd_box', 3.0)])
def test_fractional_centres_and_areas_preserve_via_conductance(shape: str, area: float):
    # A radius-3 diamond minus radius-2 has area 2*(9-4)=10 DBU².
    # Integer areas of its convex pieces add to 8, not 10 (#720).
    if shape == 'diamond':
        cut = diamond_ring()
    elif shape == 'triangle':
        cut = kdb.Region(kdb.Polygon([kdb.Point(0, 0), kdb.Point(1, 0), kdb.Point(0, 1)]))
    else:
        cut = kdb.Region(kdb.Box(0, 0, 1, 3))
    tech, _ = via_stack('box', sheet_resistance=0)
    regions = {layer: cut.dup() for layer in range(5)}
    network = extract_resistor_network(tech, regions, {}, {}, 0.001)
    assert len(pieces_of(network)) == 1
    assert_stack_conductance(network, area)


def test_half_grid_preserves_input_geometry_ports_and_physical_locations():
    cut = octagonal_ring()
    tech, _ = via_stack('ring')
    regions = {layer: cut.dup() for layer in range(5)}
    vertices = {0: [kdb.Point(-4907, 7), kdb.Point(4933, 7)]}
    polygons = {2: [kdb.Polygon(kdb.Box(-4950, -10, -4860, 20)),
                    kdb.Polygon(kdb.Box(4890, -10, 4980, 20))]}
    before = (tech.SerializeToString(), {layer: str(region) for layer, region in regions.items()},
              str(vertices), str(polygons))
    network = extract_resistor_network(tech, regions, vertices, polygons, 0.001)
    assert len(pieces_of(network)) == 1
    for node in network.each_node():
        if node.type() == klp.RNodeType.VertexPort:
            assert node.location().center() == vertices[0][node.port_index()].to_dtype(0.001)
        elif node.type() == klp.RNodeType.PolygonPort:
            assert node.location() == polygons[2][node.port_index()].bbox().to_dtype(0.001)
    assert before == (tech.SerializeToString(), {layer: str(region) for layer, region in regions.items()},
                       str(vertices), str(polygons))
    assert all(region.merged_semantics for region in regions.values())


def test_half_grid_does_not_bridge_one_dbu_gap():
    tech, _ = via_stack('box', sheet_resistance=0)
    cut = kdb.Region(kdb.Box(0, 0, 1, 3)) + kdb.Region(kdb.Box(2, 0, 3, 3))
    network = extract_resistor_network(tech, {layer: cut.dup() for layer in range(5)}, {}, {}, 0.001)
    assert len(pieces_of(network)) == 2


@pytest.mark.parametrize('scale', [2, 4, 8])
@pytest.mark.parametrize('negative', [True, False])
@pytest.mark.parametrize('delta', [-1, 0, 1])
def test_via_grid_coordinate_bounds(scale: int, negative: bool, delta: int):
    # Both refined grids must fit KLayout's signed 32-bit integer geometry.
    limit = 2 ** 31 // scale
    edge = -limit if negative else limit - 1
    coordinate = edge + delta
    box = kdb.Box(coordinate, coordinate, coordinate, coordinate)
    if -limit <= coordinate < limit:
        assert via_grid_transform(box, scale) * kdb.Point(coordinate, coordinate) == \
            kdb.Point(scale * coordinate, scale * coordinate)
    else:
        with pytest.raises(RuntimeError, match='coordinate limits'):
            via_grid_transform(box, scale)


@pytest.mark.parametrize('port_type', ['vertex', 'polygon'])
def test_half_grid_checks_port_bounds_too(port_type: str):
    tech, _ = via_stack('box')
    cut = kdb.Region(kdb.Box(0, 0, 1, 3))
    point = kdb.Point(2**30, 0)
    vertices = {0: [point]} if port_type == 'vertex' else {}
    polygons = {0: [kdb.Polygon(kdb.Box(point, point + kdb.Vector(1, 1)))]} if port_type == 'polygon' else {}
    with pytest.raises(RuntimeError, match='coordinate limits'):
        extract_resistor_network(tech, {layer: cut.dup() for layer in range(5)}, vertices, polygons, 0.001)


@pytest.mark.parametrize('contact, expected_components, expected_layers', [
    ('point', 2, ['metal0']), ('edge', 1, []), ('gap', 2, []), ('routed', 2, []),
])
def test_warning_names_nets_split_at_point_contacts(
        contact: str, expected_components: int, expected_layers: List[str], monkeypatch: pytest.MonkeyPatch):
    y = {'point': 100, 'edge': 0, 'gap': 101, 'routed': 100}[contact]
    metal, pins = squares_side_by_side(0, y, 'ABCD')
    regions = {0: metal}
    if contact == 'routed':
        # A third, unrelated island still makes this a disconnected net and must not trigger the warning.
        bypass_corner(regions)
        metal.insert(kdb.Box(300, 10, 400, 90))
        pins.extend([(0, 325, 50, 'E'), (0, 375, 50, 'F')])
    assert_point_contact_warning(regions, pins, expected_components, expected_layers, monkeypatch)


@pytest.mark.parametrize('bypassed, expected_components, expected_layers', [
    (False, 4, ['metal0', 'metal2']), (True, 3, ['metal2']),
], ids=['split', 'bypassed'])
def test_warning_names_each_layer_with_point_contacts(
        bypassed: bool, expected_components: int, expected_layers: List[str], monkeypatch: pytest.MonkeyPatch):
    # The layers are checked one after the other: the point contact on a later layer is named too,
    # and one that the vias bypass is left out beside one that splits the net
    regions: Dict[int, kdb.Region] = {}
    pins: List[Tuple[int, int, int, str]] = []
    for layer, labels in ((0, 'ABCD'), (2, 'EFGH')):
        regions[layer], layer_pins = squares_side_by_side(layer, 100, labels)
        pins.extend(layer_pins)
    if bypassed:
        bypass_corner(regions)
    assert_point_contact_warning(regions, pins, expected_components, expected_layers, monkeypatch)


@pytest.mark.parametrize('lower_gap, upper_gap, middle_pin, bridged, expected_components, expected_layers', [
    (0, 0, False, False, 2, ['metal0', 'metal1']),
    (0, 0, True, False, 3, ['metal0', 'metal1']),
    (1, 0, False, False, 2, ['metal1']),
    (0, 1, False, False, 2, ['metal0']),
    (0, 0, False, True, 2, []),
], ids=['chain', 'middle_pin', 'chain_only', 'chain_apart', 'bridged'])
def test_warning_names_layers_of_point_contact_chains(
        lower_gap: int, upper_gap: int, middle_pin: bool, bridged: bool,
        expected_components: int, expected_layers: List[str], monkeypatch: pytest.MonkeyPatch):
    # Along a diagonal, two squares on metal0 touch at a corner, three on metal1 at two corners,
    # and vias join the end squares of both layers. The middle square on metal1 has no node,
    # unless it has a pin, so it joins the ends through its corners only, which a contact
    # apart by 1 DBU breaks. A bridge over the corner on metal0 joins the ends instead,
    # and an island keeps the net in several pieces, so that the corners are checked
    lower = [kdb.Box(0, 0, 300, 300), kdb.Box(300 + lower_gap, 300 + lower_gap, 600, 600)]
    upper = [kdb.Box(0, 0, 200, 200), kdb.Box(200, 200, 400, 400),
             kdb.Box(400 + upper_gap, 400 + upper_gap, 600, 600)]
    regions = {0: kdb.Region(), 1: kdb.Region(), 3: kdb.Region()}
    for layer, boxes in ((0, lower), (1, upper), (3, [kdb.Box(60, 60, 80, 80), kdb.Box(520, 520, 540, 540)])):
        for box in boxes:
            regions[layer].insert(box)
    pins = [(0, 100, 100, 'A'), (0, 500, 500, 'B')]
    if middle_pin:
        pins.append((1, 300, 300, 'C'))
    if bridged:
        regions[0].insert(kdb.Box(250, 250, 350, 350))
        regions[0].insert(kdb.Box(800, 0, 900, 100))
        pins.extend([(0, 825, 50, 'E'), (0, 875, 50, 'F')])
    assert_point_contact_warning(regions, pins, expected_components, expected_layers, monkeypatch)


def squares_side_by_side(layer: int, y: int, labels: str) -> Tuple[kdb.Region, List[Tuple[int, int, int, str]]]:
    """
    Two squares of 100 nm, with two pins each, the right one raised by y:
    by 100 they touch at a corner, by 0 they share an edge, by 101 they are apart
    """
    region = kdb.Region()
    pins: List[Tuple[int, int, int, str]] = []
    for index, (x, bottom) in enumerate(((0, 0), (100, y))):
        region.insert(kdb.Box(x, bottom, x + 100, bottom + 100))
        pins.extend((layer, x + dx, bottom + 50, label)
                    for dx, label in zip((25, 75), labels[2 * index:2 * index + 2]))
    return region, pins


def bypass_corner(regions: Dict[int, kdb.Region]):
    """Vias to metal1 provide a DC path around the corner of squares_side_by_side on metal0"""
    regions[1] = kdb.Region(kdb.Box(40, 40, 160, 160))
    cuts = kdb.Region(kdb.Box(45, 45, 55, 55))
    cuts.insert(kdb.Box(145, 145, 155, 155))
    regions[3] = cuts


def assert_point_contact_warning(regions: Dict[int, kdb.Region], pins: List[Tuple[int, int, int, str]],
                                 expected_components: int, expected_layers: List[str],
                                 monkeypatch: pytest.MonkeyPatch):
    extractor, request = request_for_regions(RExtractorTech.ALGORITHM_SQUARE_COUNTING, regions, pins)
    messages = []
    monkeypatch.setattr('kpex.rcx25.r.r_extractor.warning', messages.append)
    network, = extractor.extract(request).networks
    components = dc_components(network)
    assert len({components.find(node.node_id) for node in network.nodes}) == expected_components
    if expected_layers:
        message, = messages
        # NOTE: up to the period, so that no other layer is named
        assert f"'{network.net_name}' on {', '.join(expected_layers)}." in message
        assert 'touch only at a point' in message and 'no DC path' in message
    else:
        assert messages == []


@pytest.mark.parametrize('ports', [False, True], ids=['tie', 'ports'])
def test_diagonal_via_retained_across_exclusion_keeps_connection(ports: bool):
    # Remove surrounding landing metal, while the piece's centre stays outside
    # the marker. Only the exact via footprint remains to carry its connection.
    cut = octagonal_ring()
    layers = via_stack_layers()
    RExtractor.add_ideal_layers(layers)
    tech = RExtractorTech()
    square_counting_options().populate(tech, layers)
    regions = {layer: cut.sized(50) for layer in range(3)}
    regions.update({3: cut.dup(), 4: cut.dup()})
    mask = kdb.Region(kdb.Box(4394, 4380, 4396, 4400))
    exclusions = Exclusions.from_region(mask, ports=ports)
    extractor = RExtractor(klayout_solver(RExtractorTech.ALGORITHM_SQUARE_COUNTING), exclusions)
    vertices = defaultdict(list, {0: [kdb.Point(-4907, 7)], 2: [kdb.Point(4933, 7)]})
    pins = defaultdict(list, {0: [('A', 'N')], 2: [('B', 'N')]})
    polygon_ports = defaultdict(list)
    split = extractor.split_at_exclusions(layers, regions, vertices, pins, polygon_ports,
                                          defaultdict(list), {i: f'metal{i}' for i in range(3)}, 0.001)
    # The diagonal piece is retained; no via area may become an ideal short.
    for layer in (3, 4):
        assert (regions[layer] ^ cut).is_empty()
    assert not split.vias_within
    network = extract_resistor_network(tech, regions, vertices, polygon_ports, 0.001)
    port_nodes = {(node.layer(), node.port_index()): node.object_id()
                  for node in network.each_node() if node.type() == klp.RNodeType.PolygonPort}
    ties = [(port_nodes[a], port_nodes[b]) for a, b in split.polygon_port_ties]
    assert len(pieces_of(network, ties)) == 1
    assert_stack_conductance(network, cut.area())


@pytest.mark.parametrize('algorithm', [RExtractorTech.ALGORITHM_SQUARE_COUNTING,
                                       RExtractorTech.ALGORITHM_TESSELATION])
def test_diagonal_via_request_produces_connected_serialized_network(algorithm: RExtractorTech.Algorithm):
    extractor, request = diagonal_request(algorithm, octagonal_ring())
    result = extractor.extract(request)
    assert len(result.networks) == 1
    network = result.networks[0]
    connected = dc_components(network)
    assert len({connected.find(node.node_id) for node in network.nodes}) == 1
    assert {node.node_name for node in network.nodes if node.node_name in ('A', 'B')} == {'A', 'B'}


@pytest.mark.parametrize('ports', [False, True], ids=['tie', 'ports'])
def test_exclusion_coordinate_overflow_reports_domain_error(ports: bool):
    x = 2 ** 30
    cut = kdb.Region(kdb.Box(x, 0, x + 3, 3))
    mask = kdb.Region(kdb.Box(x - 1, -1, x + 4, 4))
    exclusions = Exclusions.from_region(mask, ports=ports)
    extractor, request = diagonal_request(RExtractorTech.ALGORITHM_SQUARE_COUNTING, cut, exclusions)
    with pytest.raises(ExclusionError, match='coordinate limits'):
        extractor.extract(request)


def diagonal_request(algorithm: RExtractorTech.Algorithm, cut: kdb.Region,
                     exclusions: Exclusions | None = None) -> Tuple[RExtractor, RExtractionRequest]:
    return request_for_regions(algorithm, {layer: cut for layer in range(5)},
                               [(0, -4907, 7, 'A'), (2, 4933, 7, 'B')], exclusions)


def request_for_regions(algorithm: RExtractorTech.Algorithm, regions: Dict[int, kdb.Region],
                        pins: List[Tuple[int, int, int, str]],
                        exclusions: Exclusions | None = None) -> Tuple[RExtractor, RExtractionRequest]:
    extractor = RExtractor(klayout_solver(algorithm), exclusions)
    request = RExtractionRequest(database_unit_um=0.001, layers=via_stack_layers())
    add_net(request, regions, pins)
    return extractor, request
