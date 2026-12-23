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
"""
The extraction geometry of KLayout extraction contexts: saved and read, the regions that the capacitance extraction
takes from it are those of the context
"""

from collections import Counter, defaultdict
import hashlib
import math
from pathlib import Path
import random
import tracemalloc
from typing import Dict, Iterator, List, Optional, Sequence, Set, Tuple
from unittest import mock

import allure
import klayout.db as kdb
import pytest

from kpex.common.artifacts import ArtifactError, ProtobufEncoding
from kpex.common.connectivity_snapshot import (
    snapshot_substrate_net_name, snapshot_top_circuit, validate_connectivity_snapshot,
)
from kpex.common.extraction_geometry import (
    InMemoryExtractionGeometry, read_extraction_geometry, validate_device_layer_shapes, validate_extraction_geometry,
    write_extraction_geometry,
)
from kpex.common.pex_input import connectivity_sha256, pex_input_technology, prepare_pex_input, read_pex_input
from kpex.common.pex_result import read_pex_result
from kpex.klayout.connectivity_snapshot import export_connectivity_snapshot
from kpex.klayout.extraction_geometry import (
    KLAYOUT_COORDINATE_MAX, KLAYOUT_COORDINATE_MIN, ExtractionGeometryRegions, export_device_layer_shapes,
    export_extraction_geometry, _contact_components, klayout_polygon, polygon_message, simple_polygons,
)
from kpex.klayout.lvsdb_extractor import KLayoutExtractionContext, LVSDBError
from kpex.common.planar_geometry import GridPolygon, Ring, ring_is_simple, ring_strictly_inside, rings_meet
from kpex.pdk_config import PDK
from kpex.rcx25._capacitance_inputs import prepare_extraction
from kpex.rcx25.coupling import CouplingPolicy, apply_coupling_policy
from kpex.rcx25.extraction_reporter import ReportRequest
from kpex.rcx25.extractor import RCX25Extractor
from kpex.rcx25.pex_mode import PEXMode
from kpex.tech_info import TechInfo
from kpex_protobuf.kpex.connectivity.connectivity_snapshot_pb2 import ExtractionConnectivity
from kpex_protobuf.kpex.geometry.planar_shapes_pb2 import Polygon2D
from kpex_protobuf.kpex.layout.extraction_geometry_pb2 import ExtractionGeometry
from kpex_protobuf.kpex.result.pex_result_pb2 import RCX25ExtractionSettings as Settings
from tests.common.connectivity_snapshot_test import snapshot as mosfet_snapshot
from tests.common.extraction_geometry_test import polygon, ring, set_bounds
from tests.common.extraction_geometry_test import geometry as mosfet_geometry
from tests.common.lvsdb_fixtures import lvsdb_fixture_path
from tests.common.numeric_assertions import approx
from tests.common.pdk_test_config import PDKName, PDKTestConfig
from tests.common.plate_displacement import two_plates_extraction
from tests.rcx25.rcx25_test_helpers import RCX25Extraction

pytestmark = [allure.parent_suite('Unit Tests'), allure.tag('2.5D', 'Extraction geometry')]


def tech_info(pdk: PDKName) -> TechInfo:
    return TechInfo.from_json(PDK.from_string(str(pdk)).config.tech_pb_json_path, dielectric_filter=None)


def prepared(pdk: PDKName, design: Tuple[str, ...], blackbox: bool,
             lvsdb: Optional[kdb.LayoutVsSchematic] = None) -> KLayoutExtractionContext:
    if lvsdb is None:
        lvsdb = kdb.LayoutVsSchematic()
        lvsdb.read(lvsdb_fixture_path(str(pdk), PDKTestConfig(pdk).gds_path(*design)))
    return KLayoutExtractionContext.prepare_extraction(lvsdb=lvsdb, top_cell=lvsdb.internal_top_cell().name,
                                                       tech=tech_info(pdk), blackbox_devices=blackbox)


def exported(context: KLayoutExtractionContext) -> Tuple[ExtractionConnectivity, str, ExtractionGeometry]:
    """
    :return: the snapshot of the context, the digest of its bytes, and the geometry of the context
    """
    snapshot = export_connectivity_snapshot(netlist=context.lvsdb.netlist(),
                                            top_cell_name=context.annotated_top_cell.name,
                                            substrate_net_name=context.substrate_net_name,
                                            labels_by_net_name=context.labels_by_net_name,
                                            port_labels_by_net_name=context.port_labels_by_net_name(),
                                            schematic_names=context.schematic_names, kpex_version='0.0.0')
    validate_connectivity_snapshot(snapshot)
    snapshot_sha256 = hashlib.sha256(snapshot.SerializeToString(deterministic=True)).hexdigest()
    return snapshot, snapshot_sha256, export_extraction_geometry(context, snapshot, snapshot_sha256, '0.0.0')


def ring_problems(outer: Ring, holes: Sequence[Ring]) -> List[str]:
    """
    :return: how the rings of a polygon fail what Polygon2D requires of them (see planar_shapes.proto), if they do
    """
    problems = [] if ring_is_simple(outer) else ['the outer ring is not simple']
    problems += [f'hole {index} is not simple' for index, hole in enumerate(holes) if not ring_is_simple(hole)]
    problems += [f'hole {index} is not strictly inside the outer ring'
                 for index, hole in enumerate(holes) if not ring_strictly_inside(hole, outer)]
    problems += [f'holes {first} and {second} meet' for first in range(len(holes))
                 for second in range(first + 1, len(holes)) if rings_meet(holes[first], holes[second])]
    return problems


def assert_rings_are_simple(geometry: ExtractionGeometry):
    """
    Checks the saved polygons themselves, as merging them, as the comparison of the shapes does, would hide rings
    that are not simple
    """
    shapes = [(f'net {net_shapes.net_id} on {layer.lvs_layer_name}', net_shapes.polygons)
              for layer in geometry.layers for net_shapes in layer.net_shapes]
    shapes += [(f'terminal {region.terminal_index} of device {region.device_id} on layer {region.layer_id}',
                region.polygons) for region in geometry.terminal_regions]
    for what, polygons in shapes:
        for polygon in polygons:
            grid = GridPolygon.of_message(polygon)
            problems = ring_problems(grid.outer, grid.holes)
            assert not problems, f'{what}: {problems}: {polygon}'


def merged_by_properties(region: Optional[kdb.Region]) -> Dict[Tuple, kdb.Region]:
    """
    :return: the merged shapes of the region by their properties (e.g. their net), which the extraction goes by
    """
    shapes: Dict[Tuple, kdb.Region] = defaultdict(kdb.Region)
    for shape in region.each() if region is not None else []:
        shapes[tuple(sorted(shape.properties().items()))].insert(shape.downcast())
    return {properties: region.merged() for properties, region in shapes.items()}


def assert_same_shapes(expected: Optional[kdb.Region], actual: Optional[kdb.Region], what: str):
    expected_shapes, actual_shapes = merged_by_properties(expected), merged_by_properties(actual)
    assert expected_shapes.keys() == actual_shapes.keys(), what
    for properties, shapes in expected_shapes.items():
        assert (shapes ^ actual_shapes[properties]).is_empty(), f'{what}: {properties}'


# NOTE: one design of each PDK, and those of the features that the layer regions depend on. Each in both device
#       modelings, as black boxes leave the device layers out of the regions and mark capacitor plates
@pytest.mark.parametrize('blackbox', [False, True], ids=['white-box', 'black-box'])
@pytest.mark.parametrize('pdk,design', [
    # MOSFETs, whose gates are cut out of the substrate, also rotated and mirrored, whose gate shapes are moved
    # from those of their device abstract
    (PDKName.IHP_SG13G2, ('sg13g2_a21o_1', 'sg13g2_a21o_1.gds.gz')),
    (PDKName.SKY130A, ('inv', 'inv.gds.gz')),
    (PDKName.SKY130A, ('test_patterns', 'nfet_li1_redux_orientations.gds.gz')),
    (PDKName.GF180MCUD, ('test_patterns', 'nfet_10v0_asym_pair_m1.gds.gz')),
    # a MOSFET whose diffusion is not a rectangle
    (PDKName.SKY130A, ('test_patterns', 'sonosfet_star_w0p45_l0p22.gds.gz')),
    # capacitor devices: on an LVS layer that shares a GDS pair with others (sky130A met3_cap and met3_ncap),
    # and with plates of several layers
    (PDKName.IHP_SG13G2, ('sg13g2_pr__cmim', 'cmim.gds.gz')),
    (PDKName.SKY130A, ('cap_mim_m3_w18p9_l5p1', 'cap_mim_m3_w18p9_l5p1.gds.gz')),
    (PDKName.SKY130A, ('cap_vpp_04p4x04p6_l1m1m2_noshield', 'cap_vpp_04p4x04p6_l1m1m2_noshield.gds.gz')),
    # wells, isolated by a deep n-well
    (PDKName.IHP_SG13G2, ('test_patterns', 'single_plate_6um_x_8um_m1_over_isolated_pwell.gds.gz')),
    (PDKName.GF180MCUD, ('test_patterns', 'plates_m1_over_isolated_pwell_and_dnwell.gds.gz')),
    # polygons with holes (ring vias, #717), and diagonal edges
    (PDKName.IHP_SG13G2, ('test_patterns', 'r_ptap_ring_via_stack.gds.gz')),
    (PDKName.IHP_SG13G2, ('test_patterns', 'exclusion_wire_through_octagon.gds.gz')),
    (PDKName.IHP_SG13CMOS5L, ('inductor3_w2u_d25u85_2_turns', 'inductor3_w2u_d25u85_2_turns.gds.gz')),
    # a rotated cell
    (PDKName.IHP_SG13G2, ('test_patterns', 'cut_rotated_cell.gds.gz')),
    # guard rings, whose polygons have their holes as cutlines (nbulay_drw, ntap1_tie, ntap1_well)
    (PDKName.IHP_SG13G2, ('test_patterns', 'cap_svaricap_nwell_guard_ring.gds.gz')),
], ids=lambda value: value[-1] if isinstance(value, tuple) else None)
def test_layer_regions_of_the_saved_geometry_are_those_of_the_context(tmp_path: Path, pdk: PDKName,
                                                                      design: Tuple[str, ...], blackbox: bool):
    context = prepared(pdk, design, blackbox)
    snapshot, snapshot_sha256, geometry = exported(context)
    assert_rings_are_simple(geometry)
    for encoding in ProtobufEncoding:
        reference = write_extraction_geometry(tmp_path / f'geometry{encoding.suffix}', tmp_path, geometry, snapshot,
                                              snapshot_sha256)
        assert read_extraction_geometry(tmp_path / reference.path, sha256=reference.sha256, snapshot=snapshot,
                                        snapshot_sha256=snapshot_sha256) == geometry, encoding
    regions = ExtractionGeometryRegions(InMemoryExtractionGeometry(geometry), snapshot, tech_info(pdk))

    assert regions.dbu == context.dbu
    assert regions.blackbox_devices == blackbox
    assert regions.layout_bounds == context.top_cell_bbox()
    assert (regions.mos_channels ^ context.mos_channels).is_empty()
    assert regions.lvs_layer_names_by_gds_pair.keys() <= context.extracted_layers.keys()
    for gds_pair, layer_info in context.extracted_layers.items():
        for mark_device_capacitor_plates in (False, True):
            assert_same_shapes(context.shapes_of_layer(gds_pair, mark_device_capacitor_plates),
                               regions.shapes_of_layer(gds_pair, mark_device_capacitor_plates),
                               f'{gds_pair}, plates marked: {mark_device_capacitor_plates}')
        for source_layer in layer_info.source_layers:
            names = [source_layer.lvs_layer_name]
            assert_same_shapes(context.shapes_of_layer(gds_pair, lvs_layer_names=names),
                               regions.shapes_of_layer(gds_pair, lvs_layer_names=names), f'{gds_pair}, {names}')

    # NOTE: by net and by device terminal, as the exclusions take them
    for lvs_layer_name, expected_by_net in context.shapes_by_net_name_by_lvs_layer.items():
        actual_by_net = regions.shapes_by_net_name(lvs_layer_name)
        assert actual_by_net.keys() == expected_by_net.keys(), lvs_layer_name
        for net_name, shapes in expected_by_net.items():
            assert (shapes ^ actual_by_net[net_name]).is_empty(), (lvs_layer_name, net_name)
            assert regions.shapes_by_net_name(lvs_layer_name, [net_name]).keys() == {net_name}
    for device in context.top_circuit.each_device():
        for index, terminal in enumerate(device.device_class().terminal_definitions()):
            # Query the LVS database directly, independently of the abstract placement cache.
            expected: Dict[str, kdb.Region] = defaultdict(kdb.Region)
            for reference in context.terminal_refs[(device.id(), terminal.id())]:
                for layer, shapes in context.lvsdb.shapes_of_terminal(reference).items():
                    if not shapes.is_empty():
                        expected[context.lvsdb.layer_name(layer)] += shapes
            actual = regions.terminal_shapes(device.id(), index)
            assert len(actual) == len(dict(actual)), (device.expanded_name(), terminal.name)
            assert dict(actual).keys() == expected.keys(), (device.expanded_name(), terminal.name)
            for lvs_layer_name, shapes in actual:
                assert (shapes ^ expected[lvs_layer_name]).is_empty(), (device.expanded_name(), terminal.name)


@pytest.mark.parametrize('mode,design,blackbox,existing_substrate,pairs,encoding', [
    # A new substrate net under two plates, and an existing substrate terminal of a retained device.
    (PEXMode.C, 'overlap_plates_100um_x_100um_li1_m1.gds.gz', False, False, 3, ProtobufEncoding.BINARY),
    (PEXMode.CC, 'cap_vpp_04p4x04p6_l1m1m2_noshield_m2_wire.gds.gz', True, True, 6, ProtobufEncoding.JSON),
])
def test_extract_capacitances_from_saved_inputs(tmp_path: Path, mode: PEXMode, design: str, blackbox: bool,
                                               existing_substrate: bool, pairs: int, encoding: ProtobufEncoding):
    pdk = PDKName.SKY130A
    corner = 'capiche-low-c' if mode == PEXMode.C else 'nominal'
    original = tmp_path / 'original' / ('prepared' + encoding.suffix)
    run = RCX25Extraction(PDKTestConfig(pdk), mode, blackbox)
    with mock.patch.object(RCX25Extractor, '__init__', side_effect=AssertionError('extracts')), \
            mock.patch('kpex.kpex_cli.connectivity_netlist', side_effect=AssertionError('assembles netlist')):
        run.run_kpex('test_patterns', design, extra_args=[
            '--out-dir', str(tmp_path / 'prepare'), '--prepare-only', '--corner', corner,
            '--out-pex-input', str(original)])
    moved = original.rename(tmp_path / ('moved' + encoding.suffix))
    report = tmp_path / 'saved.rdb'
    with mock.patch.object(kdb, 'LayoutVsSchematic', side_effect=AssertionError('opens an LVS database')), \
            mock.patch.object(kdb, 'Layout', side_effect=AssertionError('opens a layout')), \
            mock.patch.object(kdb, 'Netlist', side_effect=AssertionError('rebuilds the circuit')), \
            mock.patch.object(TechInfo, 'from_catalog', side_effect=AssertionError('loads a catalog')):
        inputs = read_pex_input(moved)
        settings = inputs.settings
        assert inputs.technology.process_parasitics.side_halo != settings.side_halo_um
        extractor = prepare_extraction(
            inputs.connectivity, InMemoryExtractionGeometry(inputs.extraction_geometry), pex_input_technology(inputs),
            inputs.technology_selection, settings, snapshot_sha256=connectivity_sha256(inputs.connectivity),
            report=ReportRequest(path=str(report), resistances=False, capacitances=True))
        assert extractor.geometry.snapshot.HasField('substrate_net_id') == existing_substrate
        assert extractor.tech_info.tech.process_parasitics.side_halo == settings.side_halo_um
        assert extractor.tech_info.selection.to_proto() == inputs.technology_selection
        actual = extractor.extract()
    assert report.is_file()

    # Run the live extraction only afterwards. Even C keeps every pair until netlist assembly.
    live = run.run_kpex(
        'test_patterns', design, extra_args=['--out-dir', str(tmp_path / 'live'), '--corner', corner])
    expected = live.rcx25_extraction_results.summarize()
    assert len(expected.capacitances) == pairs
    assert actual.summarize().capacitances == approx(expected.capacitances)
    result = read_pex_result(Path(live.rcx25_result_path))
    assert inputs.technology_selection == result.inputs.technology
    cell = result.top_cell_extraction_result
    assert settings == cell.rcx25_extraction.settings
    assert list(actual.cell_extraction_results) == [cell.cell_name]
    assert extractor.geometry.dbu == cell.rcx25_extraction.database_unit_um
    reference = snapshot_substrate_net_name(extractor.geometry.snapshot)
    assert reference == cell.c_result.analytical_result.substrate_net_name
    assert apply_coupling_policy(actual.summarize(), CouplingPolicy.GROUNDED, reference).capacitances == approx(
        apply_coupling_policy(expected, CouplingPolicy.GROUNDED, reference).capacitances)


@pytest.mark.parametrize('layer_name', [None, 'via2_ind', 'auxiliary'])
def test_matching_technology_can_have_no_extracted_layers(layer_name: Optional[str]):
    # A model owns via2_ind. An auxiliary LVS layer need not have an entry in the technology at all.
    snapshot = mosfet_snapshot()
    geometry = mosfet_geometry()
    geometry.ClearField('terminal_regions')
    if layer_name is None:
        geometry.ClearField('layers')
    else:
        del geometry.layers[1:]
        geometry.layers[0].lvs_layer_name = layer_name
    tech = TechInfo.from_catalog(PDK.SKY130A.config.tech_catalog_path, None)
    settings = Settings(mode=Settings.MODE_C, side_halo_um=8.0, dielectric_filter='all',
                        port_label_policy=Settings.PORT_LABEL_POLICY_AUTO,
                        exclusion_marker_mode=Settings.EXCLUSION_MARKER_MODE_IGNORE)
    saved = prepare_pex_input(connectivity=snapshot, extraction_geometry=geometry, technology=tech.tech,
                              technology_selection=tech.selection.to_proto(), settings=settings)
    extractor = prepare_extraction(
        saved.connectivity, InMemoryExtractionGeometry(saved.extraction_geometry), pex_input_technology(saved),
        saved.technology_selection, saved.settings, snapshot_sha256=connectivity_sha256(saved.connectivity))
    assert not extractor.geometry.lvs_layer_names_by_gds_pair
    assert not extractor.extract().summarize().capacitances


@pytest.mark.parametrize('corner', [None, 'capiche-low-c'])
def test_recorded_technology_needs_the_same_resolved_selection(tmp_path: Path, corner: Optional[str]):
    # The other corner maps the same metal. A raw technology file has no evidence of a catalog selection.
    catalog = PDK.SKY130A.config.tech_catalog_path
    recorded = TechInfo.from_catalog(catalog, None).selection.to_proto()
    tech = TechInfo.from_catalog(catalog, None, scenario_id=corner) if corner else tech_info(PDKName.SKY130A)
    geometry = with_shapes(polygon(0, 0, 10, 0, 10, 10))
    regions = ExtractionGeometryRegions(InMemoryExtractionGeometry(geometry), mosfet_snapshot(), tech)
    report = tmp_path / 'invalid.rdb'
    with pytest.raises(ArtifactError, match=recorded.resolved_technology_sha256):
        RCX25Extractor(geometry=regions, recorded_technology=recorded, pex_mode=PEXMode.C,
                       scale_ratio_to_fit_halo=False,
                       report=ReportRequest(path=str(report), resistances=False, capacitances=True)).extract()
    assert not report.exists()


@pytest.mark.parametrize('mode,has_backend,has_request', [
    (PEXMode.C, True, False), (PEXMode.CC, True, False), (PEXMode.CC, False, True),
    (PEXMode.R, False, False), (PEXMode.RC, False, False),
    (PEXMode.RC, True, False), (PEXMode.RC, False, True),
])
def test_resistance_extractor_must_match_mode(mode: PEXMode, has_backend: bool, has_request: bool):
    # A missing backend or request in RC mode must not silently produce a network of lumped capacitances.
    regions = ExtractionGeometryRegions(InMemoryExtractionGeometry(mosfet_geometry()), mosfet_snapshot(),
                                        tech_info(PDKName.SKY130A))
    with pytest.raises(ValueError, match='resistance extractor'):
        RCX25Extractor(geometry=regions, recorded_technology=None, pex_mode=mode, scale_ratio_to_fit_halo=False,
                       r_extractor=mock.Mock() if has_backend else None,
                       r_request=mock.Mock() if has_request else None)


@pytest.mark.parametrize('mode,resistances,capacitances', [
    (PEXMode.CC, True, False), (PEXMode.CC, True, True), (PEXMode.R, False, True), (PEXMode.R, True, True),
])
def test_report_cannot_have_what_the_mode_does_not_extract(mode: PEXMode, resistances: bool, capacitances: bool):
    regions = ExtractionGeometryRegions(InMemoryExtractionGeometry(mosfet_geometry()), mosfet_snapshot(),
                                        tech_info(PDKName.SKY130A))
    with pytest.raises(ValueError, match=f'Mode {mode} does not extract all that the report has'):
        RCX25Extractor(geometry=regions, recorded_technology=None, pex_mode=mode, scale_ratio_to_fit_halo=False,
                       r_extractor=mock.Mock() if mode.need_resistance() else None,
                       r_request=mock.Mock() if mode.need_resistance() else None,
                       report=ReportRequest('report.rdb', resistances=resistances, capacitances=capacitances))


@pytest.mark.parametrize('pdk,design,model,terminal,placements,fingers', [
    (PDKName.SKY130A, 'nfet_li1_redux_orientations', None, 'G', 8, 1),
    (PDKName.IHP_SG13G2, 'bjt_npn13g2_nx4_npn13g2l_npn13g2v_pnpmpa', 'npn13G2', 'E', 1, 4),
])
def test_saved_contacts_follow_device_placements_and_fingers(
        tmp_path: Path, pdk: PDKName, design: str, model: Optional[str], terminal: str,
        placements: int, fingers: int):
    context = prepared(pdk, ('test_patterns', design + '.gds.gz'), False)
    snapshot, digest, geometry = exported(context)
    reference = write_extraction_geometry(tmp_path / 'geometry.pb', tmp_path, geometry, snapshot, digest)
    saved = read_extraction_geometry(tmp_path / reference.path, sha256=reference.sha256, snapshot=snapshot,
                                     snapshot_sha256=digest)
    regions = ExtractionGeometryRegions(InMemoryExtractionGeometry(saved), snapshot, context.tech)
    circuit = snapshot_top_circuit(snapshot)
    net_ids = {net.name: net.id for net in circuit.nets}
    layer_ids = {layer.lvs_layer_name: layer.id for layer in saved.layers}
    devices = [d for d in context.top_circuit.each_device() if model is None or d.device_class().name == model]
    assert len(devices) == placements
    assert len({d.trans.rot() for d in devices}) == placements
    device_class, = [c for c in snapshot.device_classes if c.name == devices[0].device_class().name]
    index = list(device_class.terminal_names).index(terminal)
    contacts = list(regions._terminal_contacts({device_class.id}, index, set(layer_ids.values())))
    assert len(contacts) == placements * fingers

    # Query the original LVS database directly, independently of the abstract placement cache.
    for device in devices:
        terminal_id = device.device_class().terminal_id(terminal)
        net = device.net_for_terminal(terminal_id)
        ref, = [t for t in net.each_terminal() if t.device().id() == device.id() and t.terminal_id() == terminal_id]
        expected = [(layer_ids[context.lvsdb.layer_name(layer)], polygon)
                    for layer, shapes in context.lvsdb.shapes_of_terminal(ref).items()
                    for polygon in shapes.each()]
        actual = [(c.layer_id, polygon) for c in contacts
                  if (c.circuit_id, c.device_id, c.terminal_index, c.net_id) ==
                  (circuit.id, device.id(), index, net_ids[net.expanded_name()]) for polygon in c.pieces]
        assert len(expected) == fingers
        assert sorted(actual) == sorted(expected)


def test_device_without_layout_geometry_has_no_terminal_regions():
    # NOTE: as the LVS script can create devices, rather than extract them, e.g. to map models
    lvsdb = kdb.LayoutVsSchematic()
    lvsdb.read(lvsdb_fixture_path('sky130A', PDKTestConfig(PDKName.SKY130A).gds_path('inv', 'inv.gds.gz')))
    top = lvsdb.netlist().circuit_by_name(lvsdb.internal_top_cell().name)
    extracted = next(top.each_device())
    created = top.create_device(extracted.device_class(), 'CREATED')
    for terminal in extracted.device_class().terminal_definitions():
        created.connect_terminal(terminal.id(), extracted.net_for_terminal(terminal.id()))
    context = prepared(PDKName.SKY130A, (), False, lvsdb)

    snapshot, _, geometry = exported(context)

    assert created.device_abstract is None
    terminal_devices = {region.device_id for region in geometry.terminal_regions}
    assert extracted.id() in terminal_devices and created.id() not in terminal_devices


def klayout_polygon_of(*points: int) -> kdb.Polygon:
    """
    :return: the polygon of the points as given, also if its ring is not simple
    """
    return kdb.Polygon([kdb.Point(x, y) for x, y in zip(points[::2], points[1::2])], True)


def with_holes(x0: int, y0: int, x1: int, y1: int, *holes: Tuple[int, ...], cutlines: bool = True) -> kdb.Polygon:
    """
    :return: the box with the holes, as the layout can have it: with cutlines of its outer ring to them, or as rings
    """
    result = kdb.Polygon(kdb.Box(x0, y0, x1, y1))
    for hole in holes:
        result.insert_hole([kdb.Point(x, y) for x, y in zip(hole[::2], hole[1::2])])
    return kdb.Polygon(result.to_simple_polygon()) if cutlines else result


def division_problems(source: kdb.Polygon, result: List[kdb.Polygon]) -> List[str]:
    """
    :return: how the polygons that simple_polygons gives for the source fail to have exactly its area, as polygons
             that Polygon2D has a form for, if they do
    """
    def edges(polygons: kdb.Region, min_coherence: bool) -> Dict[Tuple[int, int, int, int], int]:
        return Counter((edge.p1.x, edge.p1.y, edge.p2.x, edge.p2.y)
                       for edge in polygons.merged(min_coherence, 0).edges())

    problems = []
    # NOTE: the sum of their exact areas, as the union of overlapping polygons can be that of the source, and the
    #       edges of their union as KLayout merges them, with and without min_coherence: also where the area is the
    #       same, as the merge can fill a gap narrower than a grid unit where a polygon has a corner on an edge of
    #       another, and leave a gap elsewhere (KLayout's XOR can miss both)
    area2 = sum(polygon.area2() for polygon in kdb.Region(source).merged().each())
    if sum(polygon.area2() for polygon in result) != area2:
        problems.append('the sum of their areas is not that of the source')
    for min_coherence in (False, True):
        if edges(kdb.Region(result), min_coherence) != edges(kdb.Region(source), min_coherence):
            problems.append(f'their union has other edges than the source (min_coherence {min_coherence})')
    for polygon in result:
        hull = [(point.x, point.y) for point in polygon.each_point_hull()]
        holes = [[(point.x, point.y) for point in polygon.each_point_hole(hole)] for hole in range(polygon.holes())]
        problems += [f'{polygon}: {problem}' for problem in ring_problems(hull, holes)]
        # NOTE: no point on the line through its neighbors, which KLayout would leave out
        problems += [f'{polygon}: a point on a line' for ring in (hull, *holes)
                     if kdb.Polygon([kdb.Point(*point) for point in ring]).num_points_hull() != len(ring)]
    return problems


def generated_polygons(cell: int, count: int) -> Iterator[kdb.Polygon]:
    """
    :return: boxes of 2 to 4 times 2 to 4 square cells of the size, with a hole in most cells, of 3 or 4 random
             points of the grid in the cell, also on its edges: such holes touch each other and the outer ring, at
             points and along edges, and can't overlap. Each with its holes as rings, and as cutlines
    """
    generator = random.Random(cell)
    for _ in range(count):
        columns, rows = generator.randrange(2, 5), generator.randrange(2, 5)
        result = kdb.Polygon(kdb.Box(0, 0, columns * cell, rows * cell))
        for column in range(columns):
            for row in range(rows):
                if generator.random() < 0.3:
                    continue
                while True:
                    points = [(column * cell + generator.randrange(cell + 1),
                               row * cell + generator.randrange(cell + 1)) for _ in range(generator.choice((3, 4)))]
                    if len(set(points)) == len(points) and ring_is_simple(points) and \
                            kdb.Polygon([kdb.Point(*point) for point in points], True).area2() != 0:
                        break
                result.insert_hole([kdb.Point(*point) for point in points], True)
        yield result
        try:
            yield kdb.Polygon(result.to_simple_polygon())
        except RuntimeError:
            pass  # NOTE: KLayout has no cutlines for holes that divide a polygon into parts


# NOTE: the rings that Polygon2D has no form for: those that retrace a cutline, or touch or cross themselves, and the
#       holes that touch the outer ring or each other, at a point or along an edge, each first with a corner and
#       then with an edge of the other ring (in the middle of an edge, which merging splits, but no ring shares);
#       also an area of none. Where a hole touches another ring at a point, the polygon is divided by its own points:
#       with oblique edges, at acute angles, and where a part next to the point has corners of another hole, or three
#       holes meet, which any division by other points (e.g. a triangulation that adds points to edges, whose
#       coordinates are rounded to the grid) would change the area of. Also where an edge of the division continues
#       an edge of a hole in a line, through a point, to the corner of another hole or of the outer ring: a part with
#       that point, which KLayout leaves out of the polygons of its operations (e.g. complex_op), lets a gap between
#       the parts narrower than a grid unit fill. And where other holes lie across each edge between the points of
#       two touching holes. Also where a hole touches another, in one ring, at a point where the ring continues an
#       edge in a line on the other side, which KLayout's merge leaves out, and where the merge gives parts, one with
#       a corner on an edge of the other, which it then merges with the gap between them, narrower than a grid unit
@pytest.mark.parametrize('source,pieces,added', [
    (kdb.Polygon(kdb.Box(0, 0, 10, 20)), 1, set()),
    (kdb.Polygon(kdb.Box(0, 0, 0, 20)), 0, set()),
    (klayout_polygon_of(0, 0, 10, 0, 20, 0), 0, set()),
    (with_holes(0, 0, 100, 100, (10, 10, 90, 10, 90, 90, 10, 90)), 1, set()),
    (klayout_polygon_of(0, 0, 0, 10, 10, 10, 10, 20, 20, 20, 20, 10, 10, 10, 10, 0), 2, set()),
    (klayout_polygon_of(0, 0, 10, 10, 10, 0, 0, 10), 2, {(5, 5)}),
    (with_holes(0, 0, 100, 100, (0, 0, 50, 0, 50, 50, 0, 50)), 1, set()),
    (with_holes(0, 0, 100, 100, (10, 0, 50, 10, 10, 50)), None, set()),
    (with_holes(0, 0, 100, 100, (50, 0, 60, 50, 40, 50)), None, set()),
    (with_holes(0, 0, 101, 97, (33, 0, 71, 45, 12, 61)), None, set()),
    (with_holes(0, 0, 100, 100, (10, 10, 50, 10, 50, 50, 10, 50), (50, 50, 90, 50, 90, 90, 50, 90)), None, set()),
    (with_holes(0, 0, 100, 100, (10, 10, 50, 10, 50, 50, 10, 50), (30, 50, 70, 90, 20, 90)), None, set()),
    (with_holes(0, 0, 100, 100, (10, 10, 50, 10, 50, 50, 10, 50), (50, 10, 90, 10, 90, 50, 50, 50)), 1, set()),
    (with_holes(0, 0, 1000, 1001, (422, 0, 564, 177, 952, 836)), None, set()),
    (with_holes(0, 0, 11, 1001, (1, 0, 3, 132, 6, 751)), None, set()),
    (with_holes(0, 0, 1000, 1001, (100, 100, 377, 103, 301, 409), (377, 103, 801, 512, 555, 700)), None, set()),
    (with_holes(0, 0, 100, 100, (50, 0, 60, 30, 40, 30), (70, 5, 80, 5, 75, 10)), None, set()),
    (with_holes(0, 0, 100, 100, (50, 50, 90, 50, 70, 70), (50, 50, 30, 70, 10, 50), (50, 50, 40, 10, 60, 10)), None,
     set()),
    (with_holes(-7, -7, 7, 7, (0, -7, 4, -1, 3, -2), (6, 1, 5, 6, 0, 7)), None, set()),
    (with_holes(-16, -16, 16, 16, (0, -16, 10, -1, 9, -2), (12, 1, 6, 10, 0, 16)), None, set()),
    (with_holes(-20, -20, 20, 20, (0, -20, 19, -19, 18, -18), (13, 7, 0, 20, 5, 13)), None, set()),
    (with_holes(-7, -7, 7, 7, (0, 7, -4, 1, -3, 2), (-6, -1, -5, -6, 0, -7)), None, set()),
    (with_holes(-100, -100, 100, 100, (0, 0, -50, -10, -50, 10), (0, 0, 50, 10, 50, -10), (-2, 8, 2, 8, 2, 12, -2, 12),
                (-2, -12, 2, -12, 2, -8, -2, -8)), None, set()),
    (with_holes(-10, -10, 80, 80, (40, 30, 50, 30, 40, 40), (30, 40, 40, 40, 30, 50), cutlines=False), None, set()),
    (with_holes(-10, -10, 80, 80, (40, 30, 50, 30, 40, 40), (30, 40, 40, 40, 30, 50), (40, 50, 50, 60, 40, 60),
                (50, 60, 60, 60, 60, 70), cutlines=False), None, set()),
    (with_holes(0, 0, 4, 4, (0, 1, 2, 2, 1, 2), (2, 2, 4, 3, 2, 3), cutlines=False), None, set()),
], ids=['box', 'box without area', 'polygon without area', 'cutline to a hole', 'parts touching at a corner',
        'crossing edges', 'hole along the outer ring', 'hole touching the outer ring at a corner',
        'hole touching an edge of the outer ring', 'diagonal hole touching an edge of the outer ring',
        'holes touching at a corner', 'hole touching an edge of another', 'holes along each other',
        'oblique hole touching an edge of the outer ring', 'acute hole touching an edge of the outer ring',
        'oblique holes touching at a corner', 'touching hole next to another', 'three holes meeting at a point',
        'division along an edge of a hole', 'division along an edge of a hole to another',
        'division along an edge of a hole to a corner of the outer ring', 'division along an edge of a hole, turned',
        'touching holes between two others', 'hole touching another where it continues an edge in a line',
        'holes touching others where they continue an edge in a line', 'parts with a corner on an edge of another'])
def test_simple_polygons_have_the_area_and_points_of_their_polygon(source: kdb.Polygon, pieces: Optional[int],
                                                                   added: Set[Tuple[int, int]]):
    """
    :param pieces: the number of polygons, or None for several, which no single polygon could be
    :param added: the points of the polygons that the source has not, where its edges cross
    """
    def points(polygon: kdb.Polygon) -> Set[Tuple[int, int]]:
        return {(point.x, point.y) for point in polygon.each_point_hull()} | \
            {(point.x, point.y) for hole in range(polygon.holes()) for point in polygon.each_point_hole(hole)}

    result = simple_polygons(source)

    assert division_problems(source, result) == []
    if pieces is not None:
        assert len(result) == pieces
    else:
        assert len(result) > 1
    assert set().union(*map(points, result)) - points(source) == added


# NOTE: in cells of 2 and 3 grid units, most points of a hole touch another hole or the outer ring, at points and
#       within edges, where KLayout leaves out the point of a ring that continues an edge in a line. In larger cells,
#       oblique holes have acute angles, and leave gaps narrower than a grid unit between each other
@pytest.mark.parametrize('cell,count', [(2, 200), (3, 200), (6, 100), (13, 50)])
def test_simple_polygons_have_the_area_of_generated_polygons(cell: int, count: int):
    failures = []
    for source in generated_polygons(cell, count):
        try:
            problems = division_problems(source, simple_polygons(source))
        except LVSDBError as error:
            problems = [str(error)]
        if problems:
            failures.append(f'{source}: {problems}')
    assert failures == [], f'{len(failures)} failures, e.g.\n' + '\n'.join(failures[:5])


# NOTE: oblique holes that touch the outer ring, one narrower than a grid unit, which a division can fill, holes
#       that touch each other between two others, which lie across each edge between their points, and holes that
#       touch others where they continue an edge in a line
@pytest.mark.parametrize('a', [
    with_holes(-7, -7, 7, 7, (0, -7, 4, -1, 3, -2), (6, 1, 5, 6, 0, 7)),
    with_holes(-7, -7, 7, 7, (0, 7, -4, 1, -3, 2), (-6, -1, -5, -6, 0, -7)),
    with_holes(-100, -100, 100, 100, (0, 0, -50, -10, -50, 10), (0, 0, 50, 10, 50, -10), (-2, 8, 2, 8, 2, 12, -2, 12),
               (-2, -12, 2, -12, 2, -8, -2, -8)),
    with_holes(-10, -10, 80, 80, (40, 30, 50, 30, 40, 40), (30, 40, 40, 40, 30, 50), (40, 50, 50, 60, 40, 60),
               (50, 60, 60, 60, 60, 70), cutlines=False),
], ids=['oblique holes touching the outer ring', 'oblique holes touching the outer ring, turned',
        'touching holes between two others', 'holes touching others where they continue an edge in a line'])
def test_polygon_divided_where_its_holes_touch_keeps_its_overlap_capacitances(a: kdb.Polygon):
    # NOTE: the overlap capacitances, of the area of A to B and of the area of B beyond A to the substrate (where A is
    #       a shield), against those of the areas. Those of A to the substrate are of its parts, by area in whole
    #       square grid units each
    tech = tech_info(PDKName.SKY130A)
    b = kdb.Polygon(a.bbox())
    results, substrate = two_plates_extraction(tech, (a, b), (kdb.Point(-5, 5), kdb.Point(0, 0)),
                                               scale_ratio_to_fit_halo=False)

    cell_results, = results.cell_extraction_results.values()
    overlap_ff = defaultdict(float)
    for key, caps in cell_results.overlap_table.items():
        overlap_ff[key.net_top, key.net_bot] += caps.total()
    ff = 0.001 ** 2 / 2 / 1000  # NOTE: of twice the area in square grid units, with capacitances per µm² in aF
    below_met2 = tech.overlap_cap_by_layer_names['met2']
    assert overlap_ff['B', 'A'] == approx(a.area2() * ff * below_met2['met1'].capacitance)
    assert overlap_ff['B', substrate] == approx((b.area2() - a.area2()) * ff *
                                                below_met2[tech.internal_substrate_layer_name].capacitance)


def test_division_takes_memory_linear_in_the_points_of_the_polygon():
    # NOTE: two round holes that touch at a point, with twice the points: a division that looks at each pair of points
    #       of the two holes takes four times the memory
    def peak(points: int) -> int:
        radius = 1000000
        holes = [sum(((center + round(radius * math.cos(2 * math.pi * index / points)),
                       round(radius * math.sin(2 * math.pi * index / points))) for index in range(points)), ())
                 for center in (-radius, radius)]
        source = with_holes(-3 * radius, -2 * radius, 3 * radius, 2 * radius, *holes)
        tracemalloc.start()
        try:
            assert len(simple_polygons(source)) > 1
            return tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()

    assert peak(512) < 3 * peak(256)


def with_shapes(*polygons) -> ExtractionGeometry:
    """
    :return: the geometry of the MOSFET snapshot, whose net S has the polygons on the layer met1_con of sky130A
    """
    geometry = mosfet_geometry()
    geometry.layers[0].lvs_layer_name = 'met1_con'
    geometry.layers[0].ClearField('net_shapes')
    geometry.layers[0].net_shapes.add(net_id=1).polygons.extend(polygons)
    return geometry


def test_terminal_contact_identity_is_local_to_circuit_device_terminal_net_and_layer():
    snapshot = mosfet_snapshot()
    top = snapshot_top_circuit(snapshot)
    top.id = snapshot.top_circuit_id = 17
    # Repeated labels and even coincident shapes must not alias two different terminals.
    top.ports[2].name = top.ports[1].name
    other = top.devices.add()
    other.CopyFrom(top.devices[0])
    other.id = 99
    other.terminal_net_ids[1] = 3
    top.devices[0].terminal_net_ids[2] = 2
    validate_connectivity_snapshot(snapshot)
    geometry = mosfet_geometry()
    geometry.connectivity_snapshot_sha256 = hashlib.sha256(snapshot.SerializeToString()).hexdigest()
    geometry.ClearField('terminal_regions')
    geometry.layers[0].lvs_layer_name = 'poly_con'
    geometry.layers.add(id=2 ** 64 - 1, lvs_layer_name='another')
    shape = polygon(0, 0, 10, 0, 10, 10, 0, 10)
    for device, index, layer in [(1, 1, 1), (99, 1, 1), (1, 2, 1), (1, 1, 2 ** 64 - 1)]:
        geometry.terminal_regions.add(device_id=device, terminal_index=index, layer_id=layer, polygons=[shape])
    # A missing footprint and an empty region both produce no contacts.
    geometry.terminal_regions.add(device_id=99, terminal_index=1, layer_id=2)
    validate_extraction_geometry(geometry, snapshot, geometry.connectivity_snapshot_sha256)
    regions = ExtractionGeometryRegions(InMemoryExtractionGeometry(geometry), snapshot, tech_info(PDKName.SKY130A))
    contacts = [c for index in (1, 2) for c in regions._terminal_contacts({1}, index, {1, 2, 2 ** 64 - 1})]
    assert sorted((c.circuit_id, c.device_id, c.terminal_index, c.net_id, c.layer_id) for c in contacts) == [
        (17, 1, 1, 2, 1), (17, 1, 1, 2, 2 ** 64 - 1), (17, 1, 2, 2, 1), (17, 99, 1, 3, 1)]
    assert regions.mos_channels.area() == 100


def test_gate_contacts_rejoin_fragments_but_separate_point_neighbors_and_hole_islands():
    geometry = mosfet_geometry()
    geometry.layers[0].lvs_layer_name = 'poly_con'
    set_bounds(geometry, 0, 0, 125, 110)
    gate = geometry.terminal_regions[0]
    # A hole at an outside corner needs several simple polygons in the saved representation.
    source = with_holes(0, 0, 100, 100, (0, 0, 60, 10, 10, 60))
    pieces = simple_polygons(source)
    assert len(pieces) > 1
    island = kdb.Polygon(kdb.Box(20, 20, 30, 30))
    # Two pieces overlap and one abuts them. Only a single point touches the first contact.
    neighbors = [kdb.Polygon(kdb.Box(x, 100, x + 10, 110)) for x in (100, 110, 115)]
    tech = tech_info(PDKName.SKY130A)
    rectangle = kdb.Polygon(kdb.Box(100, 100, 125, 110))
    expected = sorted([kdb.Region(source).merged()[0], island, rectangle])
    for end in (neighbors, [rectangle]):
        footprints = [*pieces, island, *end]
        for order in (footprints, reversed(footprints)):
            gate.ClearField('polygons')
            gate.polygons.extend(polygon_message(p) for p in order)
            regions = ExtractionGeometryRegions(InMemoryExtractionGeometry(geometry), mosfet_snapshot(), tech)
            contacts = list(regions._terminal_contacts({1}, 1, {1}))
            assert sorted(sorted(c.pieces) for c in contacts) == sorted([sorted(pieces), [island], sorted(end)])
            assert sorted(kdb.Region(list(c.pieces)).merged()[0] for c in contacts) == expected
            assert (regions.mos_channels ^ kdb.Region(footprints).merged()).is_empty()


@pytest.mark.parametrize('tip', [9, 10, 11], ids=['thin-overlap', 'point-only', 'gap'])
def test_terminal_contact_components_partition_coincident_and_angled_fragments(tip: int):
    # At (9, 9) the wedge intersects the square in much less than one square DBU.
    # Moving its tip by one DBU leaves only a shared vertex. Keep both copies of the square.
    square = kdb.Polygon(kdb.Box(0, 0, 10, 10))
    wedge = klayout_polygon_of(tip, tip, tip + 3, tip + 11, tip + 2, tip + 10)
    pieces = [square, wedge, square.dup(), kdb.Polygon(kdb.Box(10, 1, 15, 3))]
    groups = list(_contact_components(pieces))
    assert sorted(i for group in groups for i in group) == list(range(len(pieces)))
    assert sorted(groups) == ([[0, 1, 2, 3]] if tip == 9 else [[0, 2, 3], [1]])


@pytest.mark.parametrize('x', [31, 32, 33], ids=['vertex', 'segment', 'overlap'])
def test_terminal_contact_components_distinguish_nearly_parallel_edges(x: int):
    # Both edges start at the origin. A one-unit change at the far end takes the
    # slope 1/x through 1/32, leaving only the vertex in common when x is 31.
    lower = klayout_polygon_of(0, 0, 32, 1, 32, -10)
    upper = klayout_polygon_of(0, 0, x, 1, 32, 11)
    assert sorted(_contact_components([lower, upper])) == ([[0], [1]] if x == 31 else [[0, 1]])


def test_terminal_contact_components_keep_oblique_edges_across_a_narrow_gap_apart():
    # 20y - 9x is at least 362 on the upper triangle and at most 361 on the lower.
    # A grid-rounded edge intersection incorrectly reports a common segment.
    upper = klayout_polygon_of(2, 19, 31, 39, 22, 28)
    lower = klayout_polygon_of(8, 3, 5, 20, 31, 32)
    assert sorted(_contact_components([upper, lower])) == [[0], [1]]


@pytest.mark.parametrize('count', [2, 3], ids=['thin-tip', 'bridge'])
def test_gate_contacts_count_an_oblique_bridge_only_once(count: int):
    # At x=19 the second triangle spans 7 + 105/23 to 7 + 155/23, strictly containing
    # the first tip (19, 13). A rounded intersection can lose this overlap. With the third
    # triangle a rounded union can split it and assign its polygon to both components.
    pieces = [klayout_polygon_of(19, 13, 38, 39, 36, 32),
              klayout_polygon_of(24, 7, 1, 28, 1, 38),
              klayout_polygon_of(38, 30, 1, 34, 9, 37)][:count]
    geometry = mosfet_geometry()
    geometry.layers[0].lvs_layer_name = 'poly_con'
    gate = geometry.terminal_regions[0]
    gate.ClearField('polygons')
    gate.polygons.extend(polygon_message(p) for p in pieces)
    regions = ExtractionGeometryRegions(InMemoryExtractionGeometry(geometry), mosfet_snapshot(),
                                        tech_info(PDKName.SKY130A))
    contacts = list(regions._terminal_contacts({1}, 1, {1}))
    assert sorted(p for c in contacts for p in c.pieces) == sorted(pieces)
    assert len(contacts) == 1


def test_gate_contacts_keep_original_fragments_until_final_channel_union():
    # Merging the first two triangles before the third rounds the intersection at (24, 12)
    # to (23, 12) on KLayout 0.30.14. Grouping by terminal must not move this edge.
    snapshot = mosfet_snapshot()
    top = snapshot_top_circuit(snapshot)
    other = top.devices.add()
    other.CopyFrom(top.devices[0])
    other.id = 2
    first = klayout_polygon_of(9, 5, 26, 12, 24, 9)
    second = klayout_polygon_of(30, 3, 9, 34, 33, 10)
    third = klayout_polygon_of(15, 5, 19, 12, 33, 13)
    geometry = mosfet_geometry()
    geometry.layers[0].lvs_layer_name = 'poly_con'
    geometry.ClearField('terminal_regions')
    geometry.terminal_regions.add(device_id=1, terminal_index=1, layer_id=1,
                                  polygons=[polygon_message(first), polygon_message(second)])
    geometry.terminal_regions.add(device_id=2, terminal_index=1, layer_id=1, polygons=[polygon_message(third)])
    regions = ExtractionGeometryRegions(InMemoryExtractionGeometry(geometry), snapshot, tech_info(PDKName.SKY130A))
    expected = kdb.Region([first, second, third]).merged()
    assert list(regions.mos_channels.each()) == list(expected.each())


def test_only_selected_gate_contacts_need_klayout_coordinates():
    geometry = mosfet_geometry()
    geometry.layers[0].lvs_layer_name = 'poly_con'
    # Wide coordinates are legal on the wire. Neither a different terminal on gate poly
    # nor a gate marker on another layer participates in the channel mask.
    outside = polygon(0, 0, KLAYOUT_COORDINATE_MAX + 1, 0, 0, 1)
    geometry.terminal_regions.add(device_id=1, terminal_index=0, layer_id=1, polygons=[outside])
    geometry.terminal_regions.add(device_id=1, terminal_index=1, layer_id=2, polygons=[outside])
    snapshot = mosfet_snapshot()
    validate_extraction_geometry(geometry, snapshot, geometry.connectivity_snapshot_sha256)
    regions = ExtractionGeometryRegions(InMemoryExtractionGeometry(geometry), snapshot, tech_info(PDKName.SKY130A))
    assert regions.mos_channels.area() == 400
    with pytest.raises(ArtifactError, match='outside the coordinates of KLayout'):
        list(regions._terminal_contacts({1}, 1, {2}))


def test_only_selected_lvs_layers_are_converted(monkeypatch: pytest.MonkeyPatch):
    from kpex.klayout import extraction_geometry

    tech = tech_info(PDKName.SKY130A)
    geometry = mosfet_geometry()
    # Plate and routing share a GDS pair. Looking up one must not build the other or an unrelated layer.
    geometry.layers[0].lvs_layer_name = 'met3_ncap'
    geometry.layers[1].lvs_layer_name = 'met3_cap'
    geometry.layers.add(id=3, lvs_layer_name='met1_con').net_shapes.add(net_id=1).polygons.append(
        polygon(0, 0, 10, 0, 10, 10))
    pair = tech.gds_pair_for_computed_layer_name['met3_cap']
    regions = ExtractionGeometryRegions(InMemoryExtractionGeometry(geometry), mosfet_snapshot(), tech)
    converted = []
    convert = extraction_geometry.klayout_polygon

    def observe(message: Polygon2D, what: str) -> kdb.Polygon:
        converted.append(message)
        return convert(message, what)

    monkeypatch.setattr(extraction_geometry, 'klayout_polygon', observe)
    assert regions.shapes_of_layer(pair, lvs_layer_names=['met1_con']) is None
    assert not converted
    routing = regions.shapes_of_layer(pair, lvs_layer_names=['met3_ncap'])
    assert [shape.property('net') for shape in routing.each()] == ['G']
    assert len(converted) == 1
    # Reuse the routing region when a second caller requests both layers.
    assert regions.shapes_of_layer(pair).size() == 4
    assert regions.shapes_of_layer(pair, lvs_layer_names=['met3_cap']).size() == 3
    assert len(converted) == 4
    assert regions.shapes_of_layer(tech.gds_pair_for_computed_layer_name['met1_con']).size() == 1
    assert len(converted) == 5


def test_coordinate_error_is_local_to_selected_layer_and_never_caches_a_partial_region():
    tech = tech_info(PDKName.SKY130A)
    geometry = with_shapes(polygon(0, 0, 10, 0, 10, 10))
    other = geometry.layers[1]
    other.lvs_layer_name = 'met2_con'
    # One polygon is already in the region when the next one exceeds KLayout's coordinate range.
    outside = KLAYOUT_COORDINATE_MAX + 1
    other.net_shapes[0].polygons.append(polygon(0, 0, outside, 0, 0, 1))
    regions = ExtractionGeometryRegions(InMemoryExtractionGeometry(geometry), mosfet_snapshot(), tech)
    good = tech.gds_pair_for_computed_layer_name['met1_con']
    bad = tech.gds_pair_for_computed_layer_name['met2_con']

    before = regions.shapes_of_layer(good).dup()
    assert before.area() == 50
    for _ in range(2):
        with pytest.raises(ArtifactError, match=rf"'met2_con'.*\({outside}, 0\), outside the coordinates"):
            regions.shapes_of_layer(bad)
    assert_same_shapes(before, regions.shapes_of_layer(good), 'met1_con after failed met2_con conversion')


def test_island_in_a_hole_stays_apart_from_its_polygon():
    # NOTE: a polygon with a hole, whose hole has another polygon of the same net in it, which doesn't touch it:
    #       unless the hole stays a hole, the two merge into one polygon without a hole
    with_hole = polygon(0, 0, 100, 0, 100, 100, 0, 100)
    with_hole.holes.append(ring(20, 20, 20, 80, 80, 80, 80, 20))
    island = polygon(40, 40, 60, 40, 60, 60, 40, 60)
    tech = tech_info(PDKName.SKY130A)
    regions = ExtractionGeometryRegions(InMemoryExtractionGeometry(with_shapes(with_hole, island)), mosfet_snapshot(),
                                        tech)

    shapes = regions.shapes_of_layer(tech.gds_pair_for_computed_layer_name['met1_con'])

    merged = shapes.merged()
    assert merged.count() == 2
    assert sorted(polygon.holes() for polygon in merged.each()) == [0, 1]
    assert merged.area() == 100 * 100 - 60 * 60 + 20 * 20
    assert {shape.property('net') for shape in shapes.each()} == {'S'}


def test_polygons_keep_their_points_on_a_line():
    # NOTE: parts of a polygon with an oblique hole, narrower than a grid unit, which touches its outer ring: a point
    #       of the hole is on the line through its neighbors in one part, and a corner of the other. Without it, it is
    #       on an edge of the one, and the merge fills the hole
    parts = [polygon(-7, -7, -7, 7, 0, 7, 6, 1, 4, -1, 3, -2, 0, -7), polygon(0, -7, 4, -1, 6, 1, 5, 6, 7, 7, 7, -7),
             polygon(5, 6, 0, 7, 7, 7)]
    tech = tech_info(PDKName.SKY130A)
    regions = ExtractionGeometryRegions(InMemoryExtractionGeometry(with_shapes(*parts)), mosfet_snapshot(), tech)

    shapes = regions.shapes_of_layer(tech.gds_pair_for_computed_layer_name['met1_con'])

    assert sorted(polygon.num_points_hull() for polygon in shapes.each()) == [3, 6, 7]
    assert sum(polygon.area2() for polygon in shapes.merged().each()) == 14 * 14 * 2 - 2 - 24


# NOTE: KLayout's coordinates are 32-bit integers, those of the geometry 64-bit: a point beyond would wrap around
@pytest.mark.parametrize('coordinate,valid', [
    (KLAYOUT_COORDINATE_MAX, True),
    (KLAYOUT_COORDINATE_MAX + 1, False),
    (KLAYOUT_COORDINATE_MIN, True),
    (KLAYOUT_COORDINATE_MIN - 1, False),
])
def test_coordinates_beyond_those_of_klayout_are_rejected(coordinate: int, valid: bool):
    tech = tech_info(PDKName.SKY130A)
    gds_pair = tech.gds_pair_for_computed_layer_name['met1_con']
    shapes = ExtractionGeometryRegions(InMemoryExtractionGeometry(with_shapes(polygon(0, 0, coordinate, 0, 0, 1))),
                                       mosfet_snapshot(), tech)
    bounds = with_shapes()
    set_bounds(bounds, min(coordinate, 0), 0, max(coordinate, 0), 0)
    bounded = ExtractionGeometryRegions(InMemoryExtractionGeometry(bounds), mosfet_snapshot(), tech)
    if valid:
        assert shapes.shapes_of_layer(gds_pair).bbox().width() == abs(coordinate)
        assert bounded.layout_bounds.width() == abs(coordinate)
    else:
        with pytest.raises(ArtifactError, match=f"A polygon of net 'S' on LVS layer 'met1_con' has the point "
                                                f"\\({coordinate}, 0\\), outside the coordinates of KLayout"):
            shapes.shapes_of_layer(gds_pair)
        with pytest.raises(ArtifactError, match=f'The layout bounds has the point'):
            _ = bounded.layout_bounds


def test_device_layer_shapes_are_flat_merged_and_in_the_database_unit_of_the_geometry():
    # NOTE: a marker of overlapping boxes in an instance, and one with a hole, as in a layout of a finer database unit
    #       than that of the geometry: the checks find a marker only if it is one polygon, at the coordinates of the
    #       terminals. A selected layer without shapes, or which the layout lacks, has no shapes to record
    layout = kdb.Layout()
    layout.dbu = 0.001
    top, child = layout.create_cell('TOP'), layout.create_cell('CHILD')
    marker = layout.layer(99, 40)
    layout.layer(99, 39)
    child.shapes(marker).insert(kdb.Box(0, 0, 2000, 1000))
    child.shapes(marker).insert(kdb.Box(1000, 0, 4000, 1000))
    top.insert(kdb.CellInstArray(child.cell_index(), kdb.Trans(10000, 0)))
    with_hole = kdb.Polygon(kdb.Box(0, 2000, 4000, 6000))
    with_hole.insert_hole(kdb.Box(1000, 3000, 3000, 5000))
    top.shapes(marker).insert(with_hole)

    shapes = export_device_layer_shapes(top, 0.002, [(99, 39), (99, 40), (1, 0)])

    validate_device_layer_shapes(shapes)
    assert [(layer.gds_pair.layer, layer.gds_pair.datatype) for layer in shapes.layers] == [(99, 40)]
    exported = kdb.Region([klayout_polygon(message, 'marker') for message in shapes.layers[0].polygons])
    expected_hole = kdb.Polygon(kdb.Box(0, 1000, 2000, 3000))
    expected_hole.insert_hole(kdb.Box(500, 1500, 1500, 2500))
    assert len(shapes.layers[0].polygons) == 2
    assert (exported ^ kdb.Region([kdb.Polygon(kdb.Box(5000, 0, 7000, 500)), expected_hole])).is_empty()
