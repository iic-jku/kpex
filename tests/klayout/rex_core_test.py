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
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Dict, List, Tuple

import allure
import klayout.db as kdb
import klayout.pex as klp
import numpy as np
import pytest

from kpex.klayout.rex_core import extract_resistor_network, prepare_via_regions
from kpex.klayout.via_geometry import via_contact, via_grid_scale, via_grid_transform
from kpex.util.disjoint_sets import DisjointSets
from kpex.rcx25.r.r_extractor import RExtractor
from kpex.rcx25.exclusion import ExclusionError, Exclusions, polygons_by_center_inside
from kpex_protobuf.kpex.klayout.r_extractor_tech_pb2 import RExtractorTech
from kpex_protobuf.kpex.request.pex_request_pb2 import RExtractionRequest
from tests.common.ngspice import ngspice_port_admittance, requires_ngspice
from tests.common.vacask import vacask_port_admittance, requires_vacask
from tests.common.xyce import xyce_port_admittance, requires_xyce


pytestmark = allure.parent_suite("KLayout resistance extraction adapter")


def via_stack(shape: str, merge_distance: float = 0.0,
              sheet_resistance: float = 1.0) -> Tuple[RExtractorTech, Dict[int, kdb.Region]]:
    tech = RExtractorTech(skip_simplify=True)
    for layer in range(3):
        conductor = tech.conductors.add(resistance=sheet_resistance,
                                        algorithm=RExtractorTech.ALGORITHM_SQUARE_COUNTING)
        conductor.layer.id = layer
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
        entry = tech.vias.add(resistance=1.0, merge_distance=merge_distance)
        entry.layer.id = index + 3
        entry.bottom_conductor.id = index
        entry.top_conductor.id = index + 1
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
    assert len(RExtractor.network_pieces(network)) == 1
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
    port_sets = [{node.port_index() for node in part if node.type() == klp.RNodeType.VertexPort}
                 for part in RExtractor.network_pieces(network)]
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
    assert len(RExtractor.network_pieces(network)) == 1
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


def diamond_ring(width: int = 3, height: int = 3, inset: int = 1) -> kdb.Region:
    def diamond(x: int, y: int) -> kdb.Polygon:
        return kdb.Polygon([kdb.Point(0, -y), kdb.Point(-x, 0), kdb.Point(0, y), kdb.Point(x, 0)])
    return kdb.Region(diamond(width, height)) - kdb.Region(diamond(width - inset, height - inset))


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
    assert len(RExtractor.network_pieces(network)) == 1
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
    assert len(RExtractor.network_pieces(network)) == components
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
    assert len(RExtractor.network_pieces(network)) == 2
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
    assert len(RExtractor.network_pieces(network)) == 1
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
    assert len(RExtractor.network_pieces(network)) == 1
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
    assert len(RExtractor.network_pieces(network)) == 1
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
    assert len(RExtractor.network_pieces(network)) == 2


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


@pytest.mark.parametrize('contact, expected_components, should_warn', [
    ('point', 2, True), ('edge', 1, False), ('gap', 2, False), ('routed', 2, False),
])
def test_warning_names_nets_split_at_point_contacts(
        contact: str, expected_components: int, should_warn: bool, monkeypatch: pytest.MonkeyPatch):
    y = {'point': 100, 'edge': 0, 'gap': 101, 'routed': 100}[contact]
    metal = kdb.Region(kdb.Box(0, 0, 100, 100))
    metal.insert(kdb.Box(100, y, 200, y + 100))
    pins = [(0, 25, 50, 'A'), (0, 75, 50, 'B'), (0, 125, y + 50, 'C'), (0, 175, y + 50, 'D')]
    regions = {0: metal}
    if contact == 'routed':
        # The vias provide a DC path around the corner. A third, unrelated
        # island still makes this a disconnected net and must not trigger the warning.
        regions[1] = kdb.Region(kdb.Box(40, 40, 160, 160))
        cuts = kdb.Region(kdb.Box(45, 45, 55, 55))
        cuts.insert(kdb.Box(145, 145, 155, 155))
        regions[3] = cuts
        metal.insert(kdb.Box(300, 10, 400, 90))
        pins.extend([(0, 325, 50, 'E'), (0, 375, 50, 'F')])
    extractor, request = request_for_regions(RExtractorTech.ALGORITHM_SQUARE_COUNTING, regions, pins)
    messages = []
    monkeypatch.setattr('kpex.rcx25.r.r_extractor.warning', messages.append)
    network, = extractor.extract(request).networks
    components = DisjointSets(node.node_id for node in network.nodes)
    for resistor in network.elements:
        components.union(resistor.node_a.node_id, resistor.node_b.node_id)
    assert len({components.find(node.node_id) for node in network.nodes}) == expected_components
    if should_warn:
        message, = messages
        assert network.net_name in message and 'touch only at a point' in message and 'no DC path' in message
    else:
        assert messages == []


@pytest.mark.parametrize('ports', [False, True], ids=['tie', 'ports'])
def test_diagonal_via_retained_across_exclusion_keeps_connection(ports: bool):
    # Remove surrounding landing metal, while the piece's centre stays outside
    # the marker. Only the exact via footprint remains to carry its connection.
    cut = octagonal_ring()
    tech, _ = via_stack('ring')
    RExtractor.add_ideal_layers(tech)
    regions = {layer: cut.sized(50) for layer in range(3)}
    regions.update({3: cut.dup(), 4: cut.dup()})
    mask = kdb.Region(kdb.Box(4394, 4380, 4396, 4400))
    exclusions = Exclusions.from_region(mask, ports=ports)
    extractor = RExtractor(SimpleNamespace(dbu=0.001), RExtractorTech.ALGORITHM_SQUARE_COUNTING,
                           RExtractorTech.ALGORITHM_SQUARE_COUNTING, 0.5, 0.0, 0.0, True, exclusions)
    vertices = defaultdict(list, {0: [kdb.Point(-4907, 7)], 2: [kdb.Point(4933, 7)]})
    pins = defaultdict(list, {0: [('A', 'N')], 2: [('B', 'N')]})
    polygon_ports = defaultdict(list)
    split = extractor.split_at_exclusions(tech, regions, vertices, pins, polygon_ports,
                                          defaultdict(list), {i: f'metal{i}' for i in range(3)})
    # The diagonal piece is retained; no via area may become an ideal short.
    for layer in (3, 4):
        assert (regions[layer] ^ cut).is_empty()
    assert not split.vias_within
    network = extract_resistor_network(tech, regions, vertices, polygon_ports, 0.001)
    port_nodes = {(node.layer(), node.port_index()): node.object_id()
                  for node in network.each_node() if node.type() == klp.RNodeType.PolygonPort}
    ties = [(port_nodes[a], port_nodes[b]) for a, b in split.polygon_port_ties]
    assert len(RExtractor.network_pieces(network, ties)) == 1
    assert_stack_conductance(network, cut.area())


@pytest.mark.parametrize('algorithm', [RExtractorTech.ALGORITHM_SQUARE_COUNTING,
                                       RExtractorTech.ALGORITHM_TESSELATION])
def test_diagonal_via_request_produces_connected_serialized_network(algorithm: RExtractorTech.Algorithm):
    extractor, request = diagonal_request(algorithm, octagonal_ring())
    result = extractor.extract(request)
    assert len(result.networks) == 1
    network = result.networks[0]
    connected = DisjointSets(node.node_id for node in network.nodes)
    for element in network.elements:
        connected.union(element.node_a.node_id, element.node_b.node_id)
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
    from kpex_protobuf.kpex.tech.tech_pb2 import Technology
    context = SimpleNamespace(dbu=0.001, tech=SimpleNamespace(computed_layer_info_by_name={}, tech=Technology()),
                              annotated_layout=None, klayout_net_names={}, port_label_keys=set(pins))
    extractor = RExtractor(context, algorithm, algorithm, 0.5, 0.0, 0.0, True, exclusions)
    tech, _ = via_stack('ring')
    for conductor in tech.conductors:
        conductor.algorithm = algorithm
        conductor.triangulation_min_b = 0.5
        conductor.layer.canonical_layer_name = f'metal{conductor.layer.id}'
    for via in tech.vias:
        via.layer.canonical_layer_name = f'via{via.layer.id}'
    if exclusions is not None:
        RExtractor.add_ideal_layers(tech)
    request = RExtractionRequest(tech=tech)
    net = request.net_extraction_requests.add(net_name=','.join(pin[3] for pin in pins))
    for layer, region in regions.items():
        entry = net.region_by_layer.add()
        entry.layer.id = layer
        extractor.shapes_converter.klayout_region_to_pb(region, entry.region)
    for layer, x, y, label in pins:
        pin = net.pins.add(label=label, net_name=net.net_name)
        pin.layer.id = layer
        pin.label_point.x = x
        pin.label_point.y = y
    return extractor, request
