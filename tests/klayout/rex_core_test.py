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
from pathlib import Path
from typing import Callable, Dict, Tuple

import allure
import klayout.db as kdb
import klayout.pex as klp
import numpy as np
import pytest

from kpex.klayout.rex_core import klayout_r_extractor_tech, prepare_via_regions
from kpex.rcx25.r.r_extractor import RExtractor
from kpex.rcx25.exclusion import polygons_by_center_inside
from kpex_protobuf.kpex.klayout.r_extractor_tech_pb2 import RExtractorTech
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
    prepared_tech, prepared_regions = prepare_via_regions(tech, regions)
    return klp.RNetExtractor(0.001).extract(
        klayout_r_extractor_tech(prepared_tech), prepared_regions,
        {0: [kdb.Point(500, 500)], 2: [kdb.Point(9500, 500)]}, {})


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
def test_ring_vias_simulate_to_area_resistance(tmp_path: Path, simulate: Callable):
    # Ideal sheets isolate the vertical via contribution: two identical via
    # rings in series, each R = rho/A. This detects duplicate conductance as
    # well as missing connections, independently of the sheet approximation.
    tech, regions = via_stack('ring', sheet_resistance=0.0)
    tech.skip_simplify = False
    network = extract_stack(tech, regions)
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
    resistance = sum(via.resistance / (regions[via.layer.id].area() * 0.001 ** 2) for via in tech.vias)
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


@pytest.mark.parametrize('enclosure', [1, 50])
def test_diagonal_ring_via_connects_with_minimum_integer_enclosure(enclosure: int):
    # The odd-coordinate chamfer puts one convex cut's rounded bbox centre off
    # its edge. Cover the one-DBU boundary and a normal enclosure; zero enclosure
    # remains the separate limitation in #720, not a guarantee of this partition.
    def octagon(radius: int, chamfer: int) -> kdb.Polygon:
        return kdb.Polygon([kdb.Point(13 + x, 7 + y) for x, y in (
            (-radius + chamfer, -radius), (radius - chamfer, -radius),
            (radius, -radius + chamfer), (radius, radius - chamfer),
            (radius - chamfer, radius), (-radius + chamfer, radius),
            (-radius, radius - chamfer), (-radius, -radius + chamfer))])

    cut = kdb.Region(octagon(5001, 997)) - kdb.Region(octagon(4841, 917))
    metal = cut.sized(enclosure)
    tech, _ = via_stack('ring')
    regions = {layer: metal.dup() for layer in range(3)}
    regions.update({3: cut, 4: cut.dup()})
    prepared_tech, prepared_regions = prepare_via_regions(tech, regions)
    assert (prepared_regions[3] ^ cut).is_empty()
    assert prepared_regions[3].area() == cut.area()
    network = klp.RNetExtractor(0.001).extract(klayout_r_extractor_tech(prepared_tech), prepared_regions,
                                               {0: [kdb.Point(-4907, 7)], 2: [kdb.Point(4933, 7)]}, {})
    assert len(RExtractor.network_pieces(network)) == 1
    for layers in ({0, 1}, {1, 2}):
        conductance = sum(1 / element.resistance() for element in network.each_element()
                          if {element.a().layer(), element.b().layer()} == layers)
        assert conductance == pytest.approx(cut.area() * 0.001 ** 2, rel=1e-14)
