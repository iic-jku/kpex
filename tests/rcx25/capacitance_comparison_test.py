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
The capacitances of the 2.5D engine must not depend on the form in which its inputs come: the order of the shapes,
their division into polygons, the place and the orientation of the layout. Its sweeps must agree with KLayout's
neighborhood visitors, which it uses on layers with sloping shapes (see tests.common.capacitance_comparison)
"""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
import math
from pathlib import Path
import re
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Tuple
from unittest import mock

import allure
import klayout.db as kdb
import pytest

from kpex.klayout.planar_geometry import grid_area, grid_segment, klayout_edge, klayout_region
from kpex.pdk_config import PDK
from kpex.rcx25.c._diagnostics import (
    EDGE_NEIGHBORHOOD_CATEGORY_NAME, FRINGE_CATEGORY_NAME, OVERLAP_CATEGORY_NAME, SIDEWALL_CATEGORY_NAME,
    CapacitanceDiagnostics,
)
from kpex.rcx25.c.overlap_extractor import OverlapExtractor
from kpex.rcx25.c.sidewall_and_fringe_extractor import SidewallAndFringeExtractor
from kpex.rcx25.extraction_results import (
    CellExtractionResults, OverlapCap, OverlapKey, SideOverlapKey, SidewallKey,
)
from kpex.tech_info import TechInfo
from kpex_protobuf.kpex.result.diagnostic_markers_pb2 import DiagnosticCategory
import kpex_protobuf.kpex.tech.tech_pb2 as tech_pb2

from tests.common.analytical_capacitance import (
    METAL_LAYERS, SUBSTRATE_LAYER, CapacitanceKey, Conductor, analytical_technology, box,
)
from tests.common.capacitance_comparison import (
    CapacitanceInputs, ExtractedCapacitances, assert_same_capacitances, capacitance_differences,
    capacitance_inputs_of_kpex, extract_as_kpex, extract_with_visitors, extracted_capacitances,
    visitors_on_all_layers, with_reversed_shapes,
)
from tests.common.lvsdb_fixtures import LVSDBFixture, committed_fixtures
from tests.common.pdk_test_config import PDKName, PDKTestConfig
from tests.common.random_layouts import RandomLayout

parent_suite = "kpex/2.5D comparison of capacitances"
tags = ("PEX", "2.5D", "Capacitance")

# as in CC and in RC mode, without and with exclusions, and with the plates of devices
CC: Dict[str, Any] = dict()
RC: Dict[str, Any] = dict(distribute_by_geometry=True)
EXCLUSIONS: Dict[str, Any] = dict(with_exclusions=True)
DEVICES: Dict[str, Any] = dict(device_net_pairs=(('A', 'B'), ('A', 'VSUBS')))
UNSCALED: Dict[str, Any] = dict(scale_ratio_to_fit_halo=False)

# NOTE: a halo between two grid points, one narrower than most spaces, and one wider than most of them.
#       Even seeds have channels of transistors, odd ones have edges one database unit beside each other
RANDOM_CASES = [
    (0, 2.0005, CC), (1, 2.0005, CC),
    (2, 1.0, RC), (3, 1.0, RC),
    (4, 0.3, RC | EXCLUSIONS), (5, 2.0005, RC | EXCLUSIONS),
    (6, 1.0, RC | DEVICES), (7, 1.0, CC | EXCLUSIONS | DEVICES),
    (8, 0.3, CC | UNSCALED), (9, 2.0005, RC | EXCLUSIONS | DEVICES | UNSCALED),
]


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
@pytest.mark.parametrize('seed,side_halo_um,options', RANDOM_CASES)
def test_random_layouts_have_the_capacitances_of_the_visitors_in_any_form(seed: int, side_halo_um: float,
                                                                options: Dict[str, Any]):
    technology = analytical_technology(side_halo_um)
    layout = RandomLayout.of_seed(seed)
    inputs = layout.inputs(technology, **options)
    expected = extracted_capacitances(inputs, extract_with_visitors)
    assert {type(key) for _, key, *_ in expected.values} == {OverlapKey, SidewallKey, SideOverlapKey}
    assert bool(expected.node_values) == options.get('distribute_by_geometry', False)

    assert_same_capacitances(expected, extracted_capacitances(inputs, extract_as_kpex))
    assert_same_capacitances(expected, extracted_capacitances(with_reversed_shapes(inputs), extract_as_kpex))
    assert_same_capacitances(expected, extracted_capacitances(layout.in_pieces().inputs(technology, **options),
                                                              extract_as_kpex))
    for trans in (kdb.Trans(-12345, 6789), kdb.Trans(kdb.Trans.R90), kdb.Trans(kdb.Trans.M45)):
        moved = extracted_capacitances(layout.transformed(trans).inputs(technology, **options), extract_as_kpex)
        assert_same_capacitances(expected.without_geometry(), moved.without_geometry())


OPPOSITE_LAYERS = dict(zip(METAL_LAYERS, reversed(METAL_LAYERS)))


def upside_down_technology(technology: TechInfo) -> TechInfo:
    tech = tech_pb2.Technology()
    tech.CopyFrom(technology.tech)
    capacitance = tech.process_parasitics.capacitance
    for overlap in capacitance.overlaps:
        overlap.top_layer_name, overlap.bottom_layer_name = \
            OPPOSITE_LAYERS[overlap.bottom_layer_name], OPPOSITE_LAYERS[overlap.top_layer_name]
    for sidewall in capacitance.sidewalls:
        sidewall.layer_name = OPPOSITE_LAYERS[sidewall.layer_name]
    for side_overlap in capacitance.sideoverlaps:
        side_overlap.in_layer_name = OPPOSITE_LAYERS[side_overlap.in_layer_name]
        side_overlap.out_layer_name = OPPOSITE_LAYERS[side_overlap.out_layer_name]
    return TechInfo(tech, None)


def upside_down_key(key: CapacitanceKey) -> CapacitanceKey:
    if isinstance(key, OverlapKey):
        return OverlapKey(layer_top=OPPOSITE_LAYERS[key.layer_bot], net_top=key.net_bot,
                          layer_bot=OPPOSITE_LAYERS[key.layer_top], net_bot=key.net_top)
    if isinstance(key, SidewallKey):
        return replace(key, layer=OPPOSITE_LAYERS[key.layer])
    return replace(key, layer_inside=OPPOSITE_LAYERS[key.layer_inside],
                   layer_outside=OPPOSITE_LAYERS[key.layer_outside])


# NOTE: the shapes shield each other from above as from below. Without the substrate, which has no counterpart on top
@allure.parent_suite(parent_suite)
@allure.tag(*tags)
@pytest.mark.parametrize('seed,options', [(10, RC), (11, RC | DEVICES)])
def test_random_layouts_keep_their_capacitances_upside_down(seed: int, options: Dict[str, Any]):
    technology = analytical_technology(1.0)
    layout = RandomLayout.of_seed(seed)
    metal = replace(layout, conductors=tuple(c for c in layout.conductors if c.layer in OPPOSITE_LAYERS))
    upside_down = replace(metal, conductors=tuple(replace(c, layer=OPPOSITE_LAYERS[c.layer])
                                                  for c in metal.conductors))

    def extracted(turned: RandomLayout, turned_technology: TechInfo) -> ExtractedCapacitances:
        inputs = turned.inputs(turned_technology, **options).without_networks(distribute_by_geometry=True)
        regions = {**inputs.layer_regions_by_name, SUBSTRATE_LAYER: kdb.Region()}
        return extracted_capacitances(replace(inputs, layer_regions_by_name=regions), extract_as_kpex)

    expected = extracted(metal, technology)
    assert_same_capacitances(
        replace(expected, values={(kind, upside_down_key(key), *where): value
                                  for (kind, key, *where), value in expected.values.items()}),
        extracted(upside_down, upside_down_technology(technology)))


# NOTE: only the visitor gives the points where the edges of a sloping shape cross others, on its own layer and on
#       those that it covers. The sweep still takes the others: those above it, and those with their shapes elsewhere
@allure.parent_suite(parent_suite)
@allure.tag(*tags)
@pytest.mark.parametrize('sloping_layer,covered_layer,visited_layers', [
    (None, None, []),
    ('VSUBS', None, ['VSUBS']),
    ('m1', None, ['VSUBS', 'm1']),
    ('m3', None, ['VSUBS', 'm3']),
    ('m3', 'm2', ['VSUBS', 'm2', 'm3']),
    ('m2', 'm3', ['VSUBS', 'm2']),
])
def test_visitors_find_the_overlaps_of_sloping_shapes(sloping_layer: Optional[str], covered_layer: Optional[str],
                                                      visited_layers: List[str]):
    layout = RandomLayout.of_seed(1)
    conductors = list(layout.conductors)
    if sloping_layer is not None:
        slope = kdb.Polygon([kdb.Point(-3000, -3000), kdb.Point(-3000, 9001), kdb.Point(-1000, 9001)])
        conductors.append(Conductor(sloping_layer, 'A', slope))
    if covered_layer is not None:
        conductors.append(box(covered_layer, 'B', -2800, 0, -1500, 4000))
    layout = replace(layout, conductors=tuple(conductors))
    inputs = layout.inputs(analytical_technology()).without_networks(distribute_by_geometry=True)
    visited = []
    extract_with_visitor = OverlapExtractor.extract_with_visitor

    def observed(extractor: OverlapExtractor, layer_index: int):
        visited.append(extractor.all_layer_names[layer_index])
        extract_with_visitor(extractor, layer_index)

    with mock.patch.object(OverlapExtractor, 'extract_with_visitor', observed):
        obtained = extracted_capacitances(inputs, extract_as_kpex)
    assert visited == visited_layers
    assert_same_capacitances(extracted_capacitances(inputs, extract_with_visitors), obtained)


# NOTE: only the visitor has the rounding of sloping neighbors in the frame of an edge. So it takes the layers with
#       sloping shapes, and those with sloping shapes of other layers within the halo of 2 µm. The slope is 3 µm away
#       from the other shapes, except from the one near it. A sloping well makes the substrate around it one, too
@allure.parent_suite(parent_suite)
@allure.tag(*tags)
@pytest.mark.parametrize('sloping_layer,near_layer,visited_layers', [
    (None, None, []),
    ('m2', None, ['m2']),
    ('m2', 'm1', ['m1', 'm2']),
    ('m2', 'm3', ['m2', 'm3']),
    ('VSUBS', None, ['m1', 'm2', 'm3']),
])
def test_visitors_find_the_neighbors_of_edges_near_sloping_shapes(
        sloping_layer: Optional[str], near_layer: Optional[str], visited_layers: List[str]):
    layout = RandomLayout.of_seed(1)
    left = min(conductor.polygon.bbox().left for conductor in layout.conductors)
    conductors = list(layout.conductors)
    if sloping_layer is not None:
        slope = kdb.Polygon([kdb.Point(left - 5000, 0), kdb.Point(left - 5000, 9001), kdb.Point(left - 3000, 9001)])
        conductors.append(Conductor(sloping_layer, 'A', slope))
    if near_layer is not None:
        conductors.append(box(near_layer, 'B', left - 2700, 8000, left - 2500, 9000))
    inputs = replace(layout, conductors=tuple(conductors)).inputs(analytical_technology(side_halo_um=2.0)) \
        .without_networks(distribute_by_geometry=True)
    visited = []
    extract_with_visitor = SidewallAndFringeExtractor.extract_with_visitor

    def observed(extractor: SidewallAndFringeExtractor, layer_index: int, *args: Any):
        visited.append(extractor.all_layer_names[layer_index])
        extract_with_visitor(extractor, layer_index, *args)

    with mock.patch.object(SidewallAndFringeExtractor, 'extract_with_visitor', observed):
        obtained = extracted_capacitances(inputs, extract_as_kpex)
    assert visited == visited_layers
    assert_same_capacitances(extracted_capacitances(inputs, extract_with_visitors), obtained)


def edge_markers(inputs: CapacitanceInputs) -> Counter[Tuple[Any, ...]]:
    """
    :return: the markers of the sidewalls, fringes and edge neighborhoods in the report, without their numbers
    """
    diagnostics = CapacitanceDiagnostics(contributions=True, edge_neighborhoods=True)
    extract_as_kpex(inputs, inputs.without_networks(distribute_by_geometry=False).results, diagnostics)

    def without_number(name: str) -> str:
        return re.sub(r'^#\d+', '#', name)

    def markers(categories: Iterable[DiagnosticCategory], path: Tuple[str, ...] = ()) -> Iterator[Tuple[Any, ...]]:
        for category in categories:
            here = (*path, without_number(category.name))
            yield from markers(category.categories, here)
            yield from ((*here, without_number(marker.title), *sorted(str(shape) for shape in marker.shapes))
                        for marker in category.markers)

    return Counter(markers(category for category in diagnostics.categories()
                           if category.name != OVERLAP_CATEGORY_NAME))


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
@pytest.mark.parametrize('seed', [0, 1])
def test_report_has_the_same_edges_from_sweep_and_visitors(seed: int):
    inputs = RandomLayout.of_seed(seed).inputs(analytical_technology())
    with visitors_on_all_layers():
        expected = edge_markers(inputs)
    assert {path[0] for path in expected} == {SIDEWALL_CATEGORY_NAME, FRINGE_CATEGORY_NAME,
                                              EDGE_NEIGHBORHOOD_CATEGORY_NAME}
    assert edge_markers(inputs) == expected


# ------------------------------------------------------------------------------------------ the comparison itself


def add_nothing(add: Callable, cap: Any, *args: Any):
    pass


def add_twice(add: Callable, cap: Any, *args: Any):
    add(cap, *args)
    add(cap, *args)


def add_with_another_value(add: Callable, cap: Any, *args: Any):
    add(replace(cap, cap_value=cap.cap_value * (1 + 1e-10)), *args)


def add_to_another_net(add: Callable, cap: Any, *args: Any):
    net_fields = {OverlapKey: 'net_bot', SidewallKey: 'net2', SideOverlapKey: 'net_outside'}
    add(replace(cap, key=replace(cap.key, **{net_fields[type(cap.key)]: 'D'})), *args)


def add_on_another_edge(add: Callable, cap: Any, *args: Any):
    add(replace(cap, inside_edge=grid_segment(klayout_edge(cap.inside_edge).moved(1, 0))), *args)


def add_on_another_area(add: Callable, cap: OverlapCap):
    add(replace(cap, area=grid_area(klayout_region(cap.area).moved(1, 0))))


def with_first_cap_changed(method: str, change: Callable):
    """
    The extraction of kpex, which adds its first capacitance of a kind in another way
    """
    def extract(inputs: CapacitanceInputs, results: CellExtractionResults):
        add = getattr(results, method)
        pending = [change]

        def changed_add(cap: Any, *args: Any):
            if pending:
                pending.pop()(add, cap, *args)
            else:
                add(cap, *args)

        with mock.patch.object(results, method, changed_add):
            extract_as_kpex(inputs, results)

    return extract


# NOTE: a comparison that misses one of these would accept a wrong implementation
@allure.parent_suite(parent_suite)
@allure.tag(*tags)
@pytest.mark.parametrize('method,change', [
    *((method, change) for method in ('add_overlap_cap', 'add_sidewall_cap', 'add_sideoverlap_cap')
      for change in (add_nothing, add_twice, add_with_another_value, add_to_another_net)),
    ('add_overlap_cap', add_on_another_area),
    ('add_sidewall_cap', add_on_another_edge),
    ('add_sideoverlap_cap', add_on_another_edge),
])
def test_comparison_reports_one_wrong_contribution(method: str, change: Callable):
    inputs = RandomLayout.of_seed(1).inputs(analytical_technology()).without_networks(distribute_by_geometry=True)
    expected = extracted_capacitances(inputs, extract_as_kpex)
    wrong = extracted_capacitances(inputs, with_first_cap_changed(method, change))
    differences = capacitance_differences(expected, wrong)
    # at most the sum and the old and new geometry of a contribution, for both nets of one that moves to another net
    assert 0 < len(differences) <= 6, differences
    with pytest.raises(AssertionError, match='differences'):
        assert_same_capacitances(expected, wrong)


# NOTE: NaN compares as false, and infinity makes a relative tolerance infinite
@allure.parent_suite(parent_suite)
@allure.tag(*tags)
@pytest.mark.parametrize('table', ['values', 'node_values'])
@pytest.mark.parametrize('expected,obtained', [
    pair for value in (math.nan, math.inf, -math.inf) for pair in ((0.03, value), (value, 0.03), (value, value))
])
def test_comparison_reports_values_that_are_not_finite(table: str, expected: float, obtained: float):
    def capacitances(value: float) -> ExtractedCapacitances:
        return replace(ExtractedCapacitances(values={('sum', 'A'): 1.0}, node_values={('nodes', 'A'): 1.0}),
                       **{table: {('first',): value, ('second',): 1.0}})

    differences = capacitance_differences(capacitances(expected), capacitances(obtained))
    assert differences == [f"first: expected {expected}, got {obtained}"]


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
def test_comparison_accepts_another_division_of_an_overlap_area():
    def add_halves(add: Callable, cap: OverlapCap):
        region = klayout_region(cap.area)
        box = region.bbox()
        left = kdb.Region(kdb.Box(box.left, box.bottom, box.center().x, box.top))
        for half in (region & left, region - left):
            share = half.area() / region.area()
            add(replace(cap, area=grid_area(half), cap_value=cap.cap_value * share))

    inputs = RandomLayout.of_seed(1).inputs(analytical_technology()).without_networks(distribute_by_geometry=True)
    assert_same_capacitances(extracted_capacitances(inputs, extract_as_kpex),
                             extracted_capacitances(inputs, with_first_cap_changed('add_overlap_cap', add_halves)))


# ------------------------------------------------------------------------------------------ inputs of kpex


def inputs_of_design(fixture: LVSDBFixture, out_dir: Path, *options: str) -> CapacitanceInputs:
    return capacitance_inputs_of_kpex([
        '--pdk', str(fixture.pdk), '--cell', fixture.cell_name, '--lvsdb', fixture.up_to_date_lvsdb_path(),
        '--layout', fixture.gds_path, '--out-dir', str(out_dir), *options])


# NOTE: each option that changes the inputs or the rules of the capacitance extraction:
#       - markers with floating ends and with ports, cut cells with their devices, and excluded nets,
#         on rectilinear layouts and across sloping edges
#       - the plates of devices, with the capacitances within them, which the checks add up
#       - halos beyond all shapes and narrower than most spaces, and the fringe without the correction for them
@allure.parent_suite(parent_suite)
@allure.tag(*tags)
@pytest.mark.parametrize('pdk_name,design,options', [
    (PDKName.IHP_SG13G2, 'test_patterns/exclusion_wire_end', ('--mode', 'RC', '--exclusion-markers', 'tie')),
    (PDKName.IHP_SG13G2, 'test_patterns/exclusion_wire_through', ('--mode', 'RC', '--exclusion-markers', 'ports')),
    (PDKName.IHP_SG13G2, 'test_patterns/exclusion_slanted_wire', ('--mode', 'CC', '--exclusion-markers', 'tie')),
    (PDKName.IHP_SG13G2, 'test_patterns/cut_coil', ('--mode', 'CC', '--cut', 'coil=xind', '--cut-keep-net', 'VDD')),
    (PDKName.IHP_SG13G2, 'test_patterns/cut_block_with_mos', ('--mode', 'RC', '--cut', 'block=X',
                                                             '--exclude-net', 'A')),
    (PDKName.IHP_SG13G2, 'test_patterns/cap_cmomf_w5u_l5u_m2_m4_plus_from_m1', ('--mode', 'CC', '--blackbox', 'y',
                                                                               '--check-device-caps')),
    (PDKName.SKY130A, 'nmos_diode2/nmos_diode2', ('--mode', 'RC', '--halo', '10000')),
    (PDKName.SKY130A, 'nmos_diode2/nmos_diode2', ('--mode', 'CC', '--halo', '0.5', '--scale', 'n')),
])
def test_designs_have_the_capacitances_of_the_visitors(pdk_name: PDKName, design: str,
                                                         options: Tuple[str, ...], tmp_path: Path):
    gds_path = PDKTestConfig(pdk_name).gds_path(*f"{design}.gds.gz".split('/'))
    inputs = inputs_of_design(LVSDBFixture(PDK.from_string(pdk_name), gds_path), tmp_path, *options)
    has_exclusions = bool({'--exclusion-markers', '--cut', '--exclude-net'} & set(options))
    assert (inputs.results.exclusions is not None) == has_exclusions
    expected = extracted_capacitances(inputs, extract_with_visitors)
    assert any(kind == 'sum' for kind, *_ in expected.values)
    assert any(kind == 'within a device' and value > 0.0 for (kind, *_), value in expected.values.items()) == \
        ('--check-device-caps' in options)
    assert_same_capacitances(expected, extracted_capacitances(with_reversed_shapes(inputs), extract_as_kpex))


# NOTE: kpex prepares the same capacitance inputs in CC and in RC mode, so one run of it is enough. The networks take
#       most of the time in RC mode, and split up only what the comparison sees with its geometry
@pytest.mark.slow
@allure.parent_suite(parent_suite)
@allure.tag(*tags)
@pytest.mark.parametrize('fixture', [
    pytest.param(fixture, id=f'{fixture.pdk}-{Path(fixture.path_stem).name}') for fixture in committed_fixtures()])
def test_all_designs_have_the_capacitances_of_the_visitors(fixture: LVSDBFixture, tmp_path: Path):
    inputs = inputs_of_design(fixture, tmp_path, '--mode', 'CC')
    expected = extracted_capacitances(inputs.without_networks(distribute_by_geometry=True), extract_with_visitors)
    reversed_inputs = with_reversed_shapes(inputs)
    assert_same_capacitances(expected, extracted_capacitances(
        reversed_inputs.without_networks(distribute_by_geometry=True), extract_as_kpex))
    assert_same_capacitances(expected.without_geometry(), extracted_capacitances(
        reversed_inputs.without_networks(distribute_by_geometry=False), extract_as_kpex))
