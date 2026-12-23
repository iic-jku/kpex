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
from __future__ import annotations

import dataclasses
import math
import os
from pathlib import Path
import sys
from typing import *
import unittest
from unittest import mock

import allure
import klayout.db as kdb
import klayout.pex as klp
import pytest

from kpex.common.artifacts import ProtobufEncoding, read_message, write_message
from kpex.common.planar_geometry import GridBox, GridPolygon
from kpex.klayout._resistance_tech import KLayoutResistanceOptions
from kpex.klayout.lvsdb_extractor import KLayoutExtractionContext
from kpex.klayout.r_extraction_request import prepare_layers, prepare_r_extraction_request
from kpex.klayout.rex_core import KLayoutResistanceSolver, resistance_network
from kpex.klayout.shapes_pb2_converter import ShapesConverter
from kpex.rcx25.r._materials import LAYER_ID_LIMIT, check_layers, resistance_materials
from kpex.rcx25.r.r_extraction_request import check_request
from kpex.rcx25.r.r_extractor import (
    RExtractionTechError,
    RExtractor,
    channel_line,
    ideal_layer_id,
    keep_pins_of_top_circuit,
    label_names_net
)
from kpex.rcx25.r.resistance_solver import (
    ResistanceElement, ResistanceNetwork, ResistanceNode, ResistanceNodeKind, ResistanceProblem, TerminalContact,
)
from kpex.tech_info import TechInfo
from kpex.util.number_range import DELAUNAY_B_MAX
from kpex_protobuf.kpex.klayout.r_extractor_tech_pb2 import RExtractorTech
from kpex_protobuf.kpex.layout.device_pb2 import Device
import kpex_protobuf.kpex.layout.location_pb2 as location_pb2
import kpex_protobuf.kpex.r.r_network_pb2 as r_network_pb2
from kpex_protobuf.kpex.request.pex_request_pb2 import RExtractionLayers, RExtractionRequest
import kpex_protobuf.kpex.result.pex_result_pb2 as pex_result_pb2
import kpex_protobuf.kpex.tech.tech_pb2 as tech_pb2
from tests.common.cli_runner import run_python_script
from tests.common.lvsdb_fixtures import lvsdb_fixture_path
from tests.common.pdk_test_config import PDKName, PDKTestConfig
from tests.common.resistance_requests import add_net, resistance_layers
from tests.klayout.rex_core_test import request_for_regions


REPO_DIR = os.path.realpath(os.path.join(__file__, '..', '..', '..'))
LVS_DIR = os.path.join(REPO_DIR, 'testdata', 'klayout', 'lvs')


def ihp_sg13g2_tech() -> tech_pb2.Technology:
    return TechInfo.parse_tech_def(jsonpb_path=os.path.join(REPO_DIR, 'kpex_protobuf', 'ihp-sg13g2_tech.pb.json'))


def sky130a_tech() -> tech_pb2.Technology:
    return TechInfo.parse_tech_def(jsonpb_path=os.path.join(REPO_DIR, 'kpex_protobuf', 'sky130A_tech.pb.json'))


def extraction_context(tech: tech_pb2.Technology,
                       top_cell: str = 'rfnmos_w1u_l0u72',
                       lvsdb_path: str = os.path.join(LVS_DIR, 'rfnmos_w1u_l0u72.lvsdb.gz')) \
        -> KLayoutExtractionContext:
    lvsdb = kdb.LayoutVsSchematic()
    lvsdb.read(lvsdb_path)
    return KLayoutExtractionContext.prepare_extraction(top_cell=top_cell,
                                                       lvsdb=lvsdb,
                                                       tech=TechInfo(tech=tech, dielectric_filter=None),
                                                       blackbox_devices=False)


def request_layers_of(tech: tech_pb2.Technology, **context_args) -> RExtractionLayers:
    return prepare_layers(extraction_context(tech, **context_args), RExtractionLayers())


def klayout_options(skip_simplify: bool = False) -> KLayoutResistanceOptions:
    return KLayoutResistanceOptions(substrate_algorithm=RExtractorTech.Algorithm.ALGORITHM_TESSELATION,
                                    wire_algorithm=RExtractorTech.Algorithm.ALGORITHM_SQUARE_COUNTING,
                                    delaunay_b=0.5,
                                    delaunay_amax=0.0,
                                    via_merge_distance=0.0,
                                    skip_simplify=skip_simplify)


def r_extractor(skip_simplify: bool = False) -> RExtractor:
    return RExtractor(KLayoutResistanceSolver(klayout_options(skip_simplify)))


@allure.parent_suite("Unit Tests")
@allure.tag("R", "RExtractor")
class RExtractorPinsOfTopCircuitTest(unittest.TestCase):
    def test_top_labels_are_identified_by_layer_and_position_after_exclusions(self):
        layer = ideal_layer_id(2)
        vertex_ports = {layer: [kdb.Point(10, 20), kdb.Point(30, 40)], 3: [kdb.Point(10, 20)]}
        vertex_pins = {layer: [('A', 'A'), ('A', 'A')], 3: [('A', 'A')]}
        keep_pins_of_top_circuit('A', vertex_ports, vertex_pins, {(2, 10, 20, 'A')})
        self.assertEqual({layer: [kdb.Point(10, 20)]}, vertex_ports)
        self.assertEqual({layer: [('A', 'A')]}, vertex_pins)

    def test_label_names_net(self):
        for label, net_name, expected in (
                ('A', 'A', True),
                ('a', 'A', True),
                ('B', 'A,B', True),
                ('vss', 'vss$1', True),
                ('B', 'A,B$1', True),
                ('VDD', '$1.VDD', True),
                ('X', '$1.VDD,X', True),
                ('x$1', 'x$1', True),
                ('a.b', 'a.b', True),
                ('inner', 'outer', False),
                ('a', '$2', False),
                ('DD', 'VDD', False),
        ):
            with self.subTest(label=label, net_name=net_name):
                self.assertEqual(expected, label_names_net(label, net_name))

    def pins_kept(self, net_name: str, labels_by_layer: Dict[int, List[str]]) -> Dict[int, List[str]]:
        vertex_ports = {layer_id: [kdb.Point(index, layer_id) for index in range(len(labels))]
                        for layer_id, labels in labels_by_layer.items()}
        vertex_port_pins = {layer_id: [(label, net_name) for label in labels]
                            for layer_id, labels in labels_by_layer.items()}
        labels_at_points = {(layer_id, point.x): label
                            for layer_id, labels in labels_by_layer.items()
                            for label, point in zip(labels, vertex_ports[layer_id])}
        keep_pins_of_top_circuit(net_name, vertex_ports, vertex_port_pins)
        self.assertEqual(vertex_ports.keys(), vertex_port_pins.keys())
        for layer_id, pins in vertex_port_pins.items():
            self.assertEqual([labels_at_points[(layer_id, point.x)] for point in vertex_ports[layer_id]],
                             [pin[0] for pin in pins])
        return {layer_id: [pin[0] for pin in pins] for layer_id, pins in vertex_port_pins.items()}

    def test_label_in_subcell_is_no_pin_of_a_net_named_otherwise(self):
        self.assertEqual({2: ['outer']}, self.pins_kept('outer', {1: ['inner'], 2: ['inner', 'outer']}))

    def test_labels_of_a_net_of_several_labels_stay_pins(self):
        self.assertEqual({1: ['A', 'B'], 2: ['A']}, self.pins_kept('A,B', {1: ['A', 'B', 'inner'], 2: ['A']}))

    def test_first_label_of_a_net_that_no_label_names_is_its_pin(self):
        self.assertEqual({1: ['a', 'a']}, self.pins_kept('$2', {1: ['b', 'a', 'a'], 2: ['c']}))

    def test_net_without_labels_has_no_pins(self):
        self.assertEqual({}, self.pins_kept('$2', {}))



@allure.parent_suite("Unit Tests")
@allure.tag("R", "Tech")
def test_resistance_materials_and_request_without_klayout():
    check = run_python_script("""
import sys
sys.modules['klayout'] = None
from kpex.pdk_config import PDK
from kpex.rcx25.r._materials import Conductor, Via, check_layers, resistance_materials
from kpex.tech_info import TechInfo
from kpex_protobuf.kpex.request.pex_request_pb2 import RExtractionLayers
K = RExtractionLayers.Conductor

tech = TechInfo.from_json(PDK.IHP_SG13G2.config.tech_pb_json_path, None)
# A cut can be the first reference to both conductors. Keep that order for layer ID assignment.
materials = resistance_materials(tech, [
    ((6, 4401), 'cont_nsd_con'), ((7, 0), 'nsd_fet'), ((8, 0), 'metal1_n_mom'),
    ((19, 0), 'via1_drw'), ((10, 0), 'metal2_n_mom'),
])
assert not materials.unmodeled_layers and not materials.wells_without_resistance
assert materials.layers == [
    Via((6, 4401), 'Cont', 'cont_nsd_con', (7, 0), (8, 0), 17.0 * 0.16 ** 2),
    Conductor((7, 0), 'nSD', 'nsd_fet', 0.0, K.KIND_IMPLANT),
    Conductor((8, 0), 'Metal1', 'metal1_n_mom', 0.11, K.KIND_WIRE),
    Via((19, 0), 'Via1', 'via1_drw', (8, 0), (10, 0), 9.0 * 0.19 ** 2),
    Conductor((10, 0), 'Metal2', 'metal2_n_mom', 0.088, K.KIND_WIRE),
]

ids = {}
layers = RExtractionLayers()
materials.populate(layers, lambda layer, datatype: ids.setdefault((layer, datatype), len(ids)))
assert [(c.layer.id, c.kind, c.sheet_resistance_ohm_per_square) for c in layers.conductors] == [
    (1, K.KIND_IMPLANT, 0.0), (2, K.KIND_WIRE, 0.11), (4, K.KIND_WIRE, 0.088)]
assert [(v.layer.id, v.bottom_conductor.id, v.top_conductor.id, v.resistance_ohm_um2) for v in layers.vias] == [
    (0, 1, 2, 17.0 * 0.16 ** 2), (3, 2, 4, 9.0 * 0.19 ** 2)]
check_layers(layers)

from kpex.klayout._resistance_tech import KLayoutResistanceOptions
from kpex_protobuf.kpex.klayout.r_extractor_tech_pb2 import RExtractorTech

request = RExtractorTech()
options = KLayoutResistanceOptions(RExtractorTech.ALGORITHM_TESSELATION, RExtractorTech.ALGORITHM_SQUARE_COUNTING,
                                   0.5, 0.0, 0.0, True)
options.populate(request, layers)
assert [(c.layer.id, c.resistance, c.algorithm) for c in request.conductors] == [
    (1, 0.0, RExtractorTech.ALGORITHM_TESSELATION), (2, 0.11, RExtractorTech.ALGORITHM_SQUARE_COUNTING),
    (4, 0.088, RExtractorTech.ALGORITHM_SQUARE_COUNTING)]
assert [(v.layer.id, v.bottom_conductor.id, v.top_conductor.id, v.resistance) for v in request.vias] == [
    (0, 1, 2, 17.0 * 0.16 ** 2), (3, 2, 4, 9.0 * 0.19 ** 2)]
""")
    assert check.returncode == 0, check.stderr


@allure.parent_suite("Unit Tests")
@allure.tag("R", "Tech")
def test_numerical_options_leave_materials_and_connections_unchanged():
    original = klayout_options()
    layers = request_layers_of(ihp_sg13g2_tech())
    # Reverse the two algorithms and change every other solver option for the same request layers.
    square = RExtractorTech.ALGORITHM_SQUARE_COUNTING
    tessellation = RExtractorTech.ALGORITHM_TESSELATION
    changed = KLayoutResistanceOptions(substrate_algorithm=square, wire_algorithm=tessellation,
                                       delaunay_b=0.3125, delaunay_amax=0.25, via_merge_distance=0.1,
                                       skip_simplify=True)
    before, after = RExtractorTech(), RExtractorTech()
    original.populate(before, layers)
    changed.populate(after, layers)

    assert not before.skip_simplify and after.skip_simplify
    assert {v.merge_distance for v in before.vias} == {0.0}
    assert {v.merge_distance for v in after.vias} == {0.1}
    assert {(c.triangulation_min_b, c.triangulation_max_area) for c in after.conductors} == {(0.3125, 0.25)}
    for request, implant, metal in [(before, tessellation, square), (after, square, tessellation)]:
        algorithms = {c.layer.lvs_layer_name: c.algorithm for c in request.conductors}
        assert algorithms['nsd_fet'] == implant
        assert algorithms['metal1_n_mom'] == metal
    assert [(c.layer, c.resistance) for c in before.conductors] == [(c.layer, c.resistance) for c in after.conductors]
    assert [(v.layer, v.bottom_conductor, v.top_conductor, v.resistance) for v in before.vias] == [
        (v.layer, v.bottom_conductor, v.top_conductor, v.resistance) for v in after.vias]


@pytest.mark.parametrize('name', ['cont_nsd_con', 'via1_drw'])
@pytest.mark.parametrize('field,side', [('layer_below', 'below'), ('metal_above', 'above')])
def test_cut_requires_resolved_conductors(name: str, field: str, side: str):
    info = TechInfo(ihp_sg13g2_tech(), None)
    setattr(info.contact_by_contact_lvs_layer_name[name], field, 'MissingEndpoint')
    layers = RExtractionLayers()
    with pytest.raises(RExtractionTechError, match=rf'{name}.*{side}.*MissingEndpoint'):
        prepare_layers(extraction_context(info.tech), layers)
    assert not layers.vias and not layers.conductors


@pytest.mark.parametrize('name', ['cont_nsd_con', 'via1_drw'])
@pytest.mark.parametrize('width', [0.0, -0.16, math.nan, math.inf, 1e-200, 1e154, 1e155])
def test_cut_requires_positive_width_and_representable_resistance(name: str, width: float):
    # For 1e-200 the square vanishes. At 1e154 the product overflows, at 1e155 the square does.
    info = TechInfo(ihp_sg13g2_tech(), None)
    info.contact_by_contact_lvs_layer_name[name].width = width
    with pytest.raises(RExtractionTechError, match=rf'{name}.*(width|resistance)'):
        resistance_materials(info, [(info.gds_pair(name), name)])


@pytest.mark.parametrize('name', ['metal1_n_mom', 'cont_nsd_con', 'via1_drw'])
@pytest.mark.parametrize('milliohms', [-1.0, math.nan, math.inf, math.ulp(0.0)])
def test_resistance_conversion_cannot_create_an_ideal_connection(name: str, milliohms: float):
    # A positive subnormal in mΩ can round to zero even before scaling by cut area.
    info = TechInfo(ihp_sg13g2_tech(), None)
    row = {'metal1_n_mom': info.layer_resistance_by_layer_name['Metal1'],
           'cont_nsd_con': info.contact_resistance_by_device_layer_name['nsd_fet'],
           'via1_drw': info.via_resistance_by_layer_name['Via1']}[name]
    row.resistance = milliohms
    with pytest.raises(RExtractionTechError, match=rf'{name}.*resistance'):
        resistance_materials(info, [(info.gds_pair(name), name)])


def test_explicit_ideal_and_small_positive_materials_remain_distinct():
    info = TechInfo(ihp_sg13g2_tech(), None)
    info.layer_resistance_by_layer_name['Metal1'].resistance = 0.0
    info.contact_resistance_by_device_layer_name['nsd_fet'].resistance = 0.0
    info.via_resistance_by_layer_name['Via1'].resistance = 0.0
    layers = request_layers_of(info.tech)
    assert {c.layer.lvs_layer_name: c.sheet_resistance_ohm_per_square
            for c in layers.conductors}['metal1_n_mom'] == 0.0
    cuts = {v.layer.lvs_layer_name: v.resistance_ohm_um2 for v in layers.vias}
    assert cuts['cont_nsd_con'] == cuts['via1_drw'] == 0.0

    info.layer_resistance_by_layer_name['Metal1'].resistance = 1000 * math.ulp(0.0)
    info.contact_resistance_by_device_layer_name['nsd_fet'].resistance = 1000.0
    info.contact_by_contact_lvs_layer_name['cont_nsd_con'].width = 1e-160
    layers = request_layers_of(info.tech)
    assert {c.layer.lvs_layer_name: c.sheet_resistance_ohm_per_square
            for c in layers.conductors}['metal1_n_mom'] == math.ulp(0.0)
    assert {v.layer.lvs_layer_name: v.resistance_ohm_um2 for v in layers.vias}['cont_nsd_con'] == 1e-160 ** 2 > 0


@pytest.mark.parametrize('name,value', [
    ('wire_algorithm', 0),
    ('wire_algorithm', 79), ('substrate_algorithm', 0), ('wire_algorithm', True), ('substrate_algorithm', 1.0),
    ('delaunay_b', math.nan), ('delaunay_b', -math.ulp(0.0)), ('delaunay_b', math.nextafter(DELAUNAY_B_MAX, math.inf)),
    ('delaunay_amax', -1.0), ('delaunay_amax', math.inf), ('delaunay_amax', False),
    ('via_merge_distance', math.inf), ('via_merge_distance', -math.ulp(0.0)), ('via_merge_distance', '0'),
    ('skip_simplify', 1), ('skip_simplify', 'false'),
])
def test_invalid_resistance_options_are_rejected_before_extraction(name: str, value: object):
    with pytest.raises(RExtractionTechError, match=name):
        KLayoutResistanceOptions(**{name: value})


def request_layers(sheet_resistance: float = 1.0, kind: int = RExtractionLayers.Conductor.KIND_WIRE,
                   via_resistance: float = 1.0, conductor_ids: Tuple[int, int] = (0, 1), via_layer_id: int = 2,
                   bottom_layer_id: int = 0, top_layer_id: int = 1, absent: str = '') -> RExtractionLayers:
    """
    Two conductors, the first of the kind and sheet resistance, and a via, as read from a saved request

    :param absent: the layer reference to leave out: of the first 'conductor', of the 'via',
                   or its 'bottom_conductor' or 'top_conductor'
    """
    layers = RExtractionLayers()
    for index, (layer_id, resistance) in enumerate(zip(conductor_ids, (sheet_resistance, 1.0))):
        conductor = layers.conductors.add(kind=kind if index == 0 else RExtractionLayers.Conductor.KIND_WIRE,
                                          sheet_resistance_ohm_per_square=resistance)
        conductor.layer.id = layer_id
        conductor.layer.canonical_layer_name = f'metal{layer_id}'
    via = layers.vias.add(resistance_ohm_um2=via_resistance)
    via.layer.id = via_layer_id
    via.layer.canonical_layer_name = 'via'
    via.bottom_conductor.id = bottom_layer_id
    via.top_conductor.id = top_layer_id
    match absent:
        case '':
            pass
        case 'conductor':
            layers.conductors[0].ClearField('layer')
        case 'via':
            via.ClearField('layer')
        case 'bottom_conductor' | 'top_conductor':
            via.ClearField(absent)
        case _:
            raise NotImplementedError(f"Leaving out the layer reference {absent!r}")
    return RExtractionLayers.FromString(layers.SerializeToString())


@pytest.mark.parametrize('changes', [
    # An ideal conductor or cut has a resistance of zero, the smallest positive and the largest values stay finite
    dict(sheet_resistance=0.0), dict(sheet_resistance=-0.0), dict(sheet_resistance=math.ulp(0.0)),
    dict(sheet_resistance=sys.float_info.max), dict(via_resistance=0.0), dict(via_resistance=math.ulp(0.0)),
    dict(kind=RExtractionLayers.Conductor.KIND_SUBSTRATE),  # the last kind
    dict(kind=RExtractionLayers.Conductor.KIND_IMPLANT, sheet_resistance=0.0),
    dict(kind=RExtractionLayers.Conductor.KIND_IMPLANT, sheet_resistance=-0.0),
    dict(via_layer_id=(1 << 24) - 1),  # the extraction adds its own layers from 2^24 on
    # An absent layer reference reads as layer 0, which an explicit one can still be: of a conductor,
    # and of the conductor below it (the defaults), of the conductor above a via, and of a via
    dict(), dict(bottom_layer_id=1, top_layer_id=0), dict(conductor_ids=(5, 1), bottom_layer_id=5, via_layer_id=0),
], ids=str)
def test_valid_request_layers(changes: Dict[str, Any]):
    check_layers(request_layers(**changes))


@pytest.mark.parametrize('changes,message', [
    (dict(sheet_resistance=-math.ulp(0.0)), r'metal0.*sheet resistance.*>= 0'),
    (dict(sheet_resistance=math.inf), r'metal0.*sheet resistance'),
    (dict(sheet_resistance=math.nan), r'metal0.*sheet resistance'),
    (dict(via_resistance=-math.ulp(0.0)), r'via.*resistance times cut area'),
    (dict(via_resistance=-math.inf), r'via.*resistance times cut area'),
    (dict(kind=RExtractionLayers.Conductor.KIND_UNSPECIFIED), r'metal0.*kind 0.*KIND_WIRE, KIND_WELL'),
    (dict(kind=max(RExtractionLayers.Conductor.Kind.values()) + 1), r'metal0.*unsupported kind'),
    (dict(via_layer_id=1), r'via layer 1.*repeats'),
    (dict(via_layer_id=1 << 24), r'via layer 16777216.*below 16777216'),
    (dict(top_layer_id=2), r'via.*above it, 2, is no conductor'),
    (dict(top_layer_id=3), r'via.*above it, 3, is no conductor'),
    (dict(top_layer_id=0), r'via layer 2 \(via\): the layers below and above it are the same, 0'),
    (dict(kind=RExtractionLayers.Conductor.KIND_IMPLANT, sheet_resistance=math.ulp(0.0)),
     r'metal0.*an implant has no sheet resistance, got 5e-324 Ω per square'),
    (dict(kind=RExtractionLayers.Conductor.KIND_IMPLANT, sheet_resistance=1.0), r'metal0.*implant.*got 1.0 Ω'),
    # NOTE: each absent reference would read as layer 0, which is free or a conductor here
    (dict(absent='conductor'), r'^conductor 0: no layer$'),
    (dict(conductor_ids=(5, 1), bottom_layer_id=5, absent='via'), r'^via 0: no layer$'),
    (dict(absent='bottom_conductor'), r'^via layer 2 \(via\): no layer below it$'),
    (dict(bottom_layer_id=1, absent='top_conductor'), r'^via layer 2 \(via\): no layer above it$'),
], ids=lambda value: value if isinstance(value, str) else str(value))
def test_invalid_request_layers_are_rejected_before_extraction(changes: Dict[str, Any], message: str):
    with pytest.raises(RExtractionTechError, match=message):
        check_layers(request_layers(**changes))
    _, request = request_for_regions(RExtractorTech.ALGORITHM_SQUARE_COUNTING,
                                     {0: kdb.Region(kdb.Box(0, 0, 1000, 100))}, [(0, 50, 50, 'A')])
    request.layers.CopyFrom(request_layers(**changes))
    solver = mock.Mock()
    with pytest.raises(RExtractionTechError, match=message):
        RExtractor(solver).extract(request)
    solver.solve.assert_not_called()


@pytest.mark.parametrize('kind, sheet_resistance, resistance', [
    (RExtractionLayers.Conductor.KIND_WIRE, 1.0, 9.0),
    (RExtractionLayers.Conductor.KIND_IMPLANT, 0.0, 0.0),
], ids=['resistive_wire', 'ideal_implant'])
def test_strip_resistance_follows_its_conductor(kind: int, sheet_resistance: float, resistance: float):
    # NOTE: the valid neighbors of a resistive implant, which the request check rejects
    extractor, request = request_for_regions(RExtractorTech.ALGORITHM_SQUARE_COUNTING,
                                             {0: kdb.Region(kdb.Box(0, 0, 1000, 100))},
                                             [(0, 50, 50, 'A'), (0, 950, 50, 'B')])
    request.layers.CopyFrom(request_layers(sheet_resistance=sheet_resistance, kind=kind))
    network, = extractor.extract(request).networks
    assert [element.resistance for element in network.elements] == [pytest.approx(resistance, rel=1e-12, abs=0)]


def test_klayout_algorithms_follow_the_conductor_kinds():
    kinds = [kind for kind in RExtractionLayers.Conductor.Kind.values() if kind]
    layers = RExtractionLayers()
    for kind in kinds:
        layers.conductors.add(kind=kind).layer.id = kind
    tech = RExtractorTech()
    klayout_options().populate(tech, layers)
    wire = RExtractionLayers.Conductor.KIND_WIRE
    assert {c.layer.id: c.algorithm for c in tech.conductors} == {
        kind: RExtractorTech.ALGORITHM_SQUARE_COUNTING if kind == wire else RExtractorTech.ALGORITHM_TESSELATION
        for kind in kinds}


def test_request_schema_is_independent_of_klayout_settings():
    check = run_python_script("""
import sys
import kpex_protobuf.kpex.request.pex_request_pb2
assert 'kpex_protobuf.kpex.klayout.r_extractor_tech_pb2' not in sys.modules
""")
    assert check.returncode == 0, check.stderr


@pytest.mark.parametrize('minimum_b', [0, DELAUNAY_B_MAX])
def test_resistance_triangulation_bounds_and_disabled_limits(minimum_b: float):
    options = KLayoutResistanceOptions(delaunay_b=minimum_b, delaunay_amax=0, via_merge_distance=0)
    request = RExtractorTech()
    options.populate(request, request_layers_of(ihp_sg13g2_tech()))
    assert {(c.triangulation_min_b, c.triangulation_max_area) for c in request.conductors} == {(minimum_b, 0.0)}
    assert {via.merge_distance for via in request.vias} == {0.0}


def test_lvs_layers_of_one_gds_pair_need_the_same_resistance_model():
    # KLayout joins each cut once per via of its layer, in parallel, so the cuts of mcon_con and mcon_vpp
    # (within MOM caps) had half their resistance (#930). It takes the first conductor of a layer and ignores
    # later ones. All bundled PDKs agree on each GDS pair, an implant on the GDS pair of a metal does not.
    info = TechInfo(sky130a_tech(), None)
    sources = [((67, 44), 'mcon_con'), ((67, 44), 'mcon_vpp'), ((67, 20), 'li_con'), ((67, 20), 'li_vpp')]
    def layer_id(layer: int, datatype: int) -> int:
        return 1000 * layer + datatype

    layers = RExtractionLayers()
    resistance_materials(info, sources).populate(layers, layer_id)
    assert [(c.layer.id, c.layer.lvs_layer_name) for c in layers.conductors] == [(67020, 'li_con')]
    assert [(v.layer.id, v.layer.lvs_layer_name) for v in layers.vias] == [(67044, 'mcon_con')]

    info.computed_layer_info_by_name['li_vpp'].layer_info.purpose = tech_pb2.LayerInfo.PURPOSE_N_IMPLANT
    with pytest.raises(RExtractionTechError, match=r'li_vpp.*LVS layer li_con.*\(67, 20\)'):
        resistance_materials(info, sources).populate(RExtractionLayers(), layer_id)


def test_request_check_needs_no_klayout():
    # NOTE: a saved PEX input is read, and its resistance extraction request checked, without KLayout
    check = run_python_script("""
import sys
sys.modules['klayout'] = None
from kpex.rcx25.r.r_extraction_request import RExtractionTechError, check_request
from kpex_protobuf.kpex.request.pex_request_pb2 import RExtractionLayers, RExtractionRequest

def rejection(request: RExtractionRequest) -> str:
    try:
        check_request(request)
    except RExtractionTechError as error:
        return str(error)
    raise AssertionError(f'the request passed: {request}')

assert 'database unit' in rejection(RExtractionRequest())
request = RExtractionRequest(database_unit_um=0.001)
request.layers.conductors.add(kind=RExtractionLayers.Conductor.KIND_WIRE).layer.id = 0
request.tap_connections.add().conductor.id = 0
assert rejection(RExtractionRequest.FromString(request.SerializeToString())) == 'tap connection 0: no tap layer'
""")
    assert check.returncode == 0, check.stderr


def tap_connection_request(tap_layer_id: int = 9, tap_conductor_id: int = 1, absent: str = '',
                           database_unit_um: float = 0.001,
                           region_layer_id: Optional[int] = None, region_of_strip: bool = False,
                           regions_reversed: bool = False) -> Tuple[RExtractor, RExtractionRequest]:
    """
    The request of a strip on conductor 0, of the layers of request_layers, and the tap connection of the layers,
    as read from a saved request. The net has shapes on the other conductor, the via and the tap layer too

    :param absent: the layer reference to leave out: of the tap connection ('tap_layer' or 'conductor'),
                   or of the shapes of the strip ('layer')
    :param region_layer_id: of further shapes of the net, without polygons
    :param region_of_strip: give those further shapes the polygon of the strip
    :param regions_reversed: the shapes of the net in reverse order, those further shapes first
    """
    extractor, request = request_for_regions(RExtractorTech.ALGORITHM_SQUARE_COUNTING,
                                             {0: kdb.Region(kdb.Box(0, 0, 1000, 100))}, [(0, 50, 50, 'A')])
    request.database_unit_um = database_unit_um
    request.layers.CopyFrom(request_layers())
    connection = request.tap_connections.add()
    connection.tap_layer.id = tap_layer_id
    connection.tap_layer.lvs_layer_name = 'tap'
    connection.conductor.id = tap_conductor_id
    regions = request.net_extraction_requests[0].region_by_layer
    strip = regions[0]
    if absent == 'layer':
        strip.ClearField('layer')
    elif absent:
        connection.ClearField(absent)
    for layer_id in (1, 2, tap_layer_id, *([] if region_layer_id is None else [region_layer_id])):
        regions.add().layer.id = layer_id
    if region_of_strip:
        regions[-1].region.CopyFrom(strip.region)
    if regions_reversed:
        regions.reverse()
    return extractor, RExtractionRequest.FromString(request.SerializeToString())


@pytest.mark.parametrize('changes', [
    dict(database_unit_um=math.ulp(0.0)), dict(), dict(database_unit_um=sys.float_info.max),
    # NOTE: an explicit reference to conductor 0, and the largest ID of a tap layer, which no layer lists
    dict(tap_conductor_id=0), dict(tap_layer_id=(1 << 24) - 1),
], ids=str)
def test_valid_requests(changes: Dict[str, Any]):
    _, request = tap_connection_request(**changes)
    check_request(request)


@pytest.mark.parametrize('changes,message', [
    # NOTE: an unset database unit is zero
    (dict(database_unit_um=0.0), r'database unit must be a finite number > 0, got 0.0 µm'),
    (dict(database_unit_um=-0.0), r'database unit.*> 0'),
    (dict(database_unit_um=-math.ulp(0.0)), r'database unit.*> 0'),
    (dict(database_unit_um=math.inf), r'database unit.*> 0'),
    (dict(database_unit_um=math.nan), r'database unit.*> 0'),
    (dict(tap_conductor_id=2), r'tap connection of layer 9 \(tap\): its layer 2 is no conductor'),
    (dict(tap_conductor_id=7), r'tap connection of layer 9 \(tap\): its layer 7 is no conductor'),
    # NOTE: each absent reference would read as layer 0, the conductor of the strip
    (dict(absent='tap_layer'), r'^tap connection 0: no tap layer$'),
    (dict(absent='conductor'), r'^tap connection of layer 9 \(tap\): no conductor$'),
    (dict(tap_layer_id=0), r'^tap connection of layer 0 \(tap\): the tap layer is a conductor or via of the request$'),
    (dict(tap_layer_id=2), r'^tap connection of layer 2 \(tap\): the tap layer is a conductor or via'),
    (dict(tap_layer_id=1 << 24), r'^tap connection of layer 16777216 \(tap\): the layer ID must be below 16777216$'),
    # NOTE: the request has shapes on a conductor, a via and a tap layer, but none on a layer that is none of them,
    #       e.g. a well without resistance, nor on an ideal copy, which the extraction makes of a conductor itself
    (dict(region_layer_id=3), r"net 'A': shapes on layer 3 \(\?\), which is no conductor, via or tap layer"),
    (dict(region_layer_id=LAYER_ID_LIMIT), rf"net 'A': shapes on layer {LAYER_ID_LIMIT} \(\?\), which is no"),
    # NOTE: an absent layer reference reads as layer 0, that of the strip, which the extraction would accept
    (dict(absent='layer'), r"^net 'A': shapes without a layer$"),
    # NOTE: the extraction takes one region per layer, so of two the last one: without polygons after the strip,
    #       it lost the strip. Before it, or with the same polygon, it gave the strip, but the request is ambiguous
    (dict(region_layer_id=0), r"^net 'A': shapes on layer 0 \(\?\), in a second region of the layer$"),
    (dict(region_layer_id=0, regions_reversed=True), r"^net 'A': shapes on layer 0 \(\?\), in a second region"),
    (dict(region_layer_id=0, region_of_strip=True), r"^net 'A': shapes on layer 0 \(\?\), in a second region"),
], ids=str)
def test_invalid_requests_are_rejected_before_extraction(changes: Dict[str, Any], message: str):
    _, request = tap_connection_request(**changes)
    with pytest.raises(RExtractionTechError, match=message):
        check_request(request)
    solver = mock.Mock()
    with pytest.raises(RExtractionTechError, match=message):
        RExtractor(solver).extract(request)
    solver.solve.assert_not_called()


# A device terminal of net A, in each copy: of the net, which the extraction takes, and of the request
TERMINALS: Dict[str, Callable[[RExtractionRequest], Device.Terminal]] = {
    'terminal': lambda request: request.net_extraction_requests[0].device_terminals.add(
        device_id=1, name='S', net_name='A'),
    'terminal of the request': lambda request: request.devices.add(id=1).terminals.add(
        device_id=1, name='S', net_name='A'),
}

# The layer reference of a pin or device terminal of net A, in each copy
PIN_AND_TERMINAL_LAYERS: Dict[str, Callable[[RExtractionRequest], Any]] = {
    'pin': lambda request: request.net_extraction_requests[0].pins[0].layer,
    'subcell pin': lambda request: request.net_extraction_requests[0].subcell_pins.add(label='B', net_name='A').layer,
    'pin of the request': lambda request: request.pins.add(label='A', net_name='A').layer,
    **{name: (lambda request, terminal=terminal: terminal(request).region_by_layer.add().layer)
       for name, terminal in TERMINALS.items()},
}


# NOTE: the ideal copies of the layers begin at 2^24 (see RExtractor.add_ideal_layers), so a pin or device terminal
#       just below is on a layer of its own, but one at the limit would be on the ideal copy of a conductor
@pytest.mark.parametrize('reference', PIN_AND_TERMINAL_LAYERS)
@pytest.mark.parametrize('layer_id,message', [
    ((1 << 24) - 1, None),
    (1 << 24, r': the layer ID must be below 16777216$'),
])
def test_pins_and_terminals_are_below_the_ideal_layers(reference: str, layer_id: int, message: Optional[str]):
    _, request = tap_connection_request()
    PIN_AND_TERMINAL_LAYERS[reference](request).id = layer_id
    if message is None:
        check_request(request)
    else:
        with pytest.raises(RExtractionTechError, match=message):
            check_request(request)


# NOTE: the kinds are an open enum, so a request of a newer schema can have a terminal of a kind that the extraction
#       doesn't know, which it must not take as one of no particular kind: just above the last kind it knows
@pytest.mark.parametrize('reference', TERMINALS)
@pytest.mark.parametrize('kind,message', [
    (Device.Terminal.KIND_UNSPECIFIED, None),
    (Device.Terminal.KIND_MOSFET_GATE, None),
    (Device.Terminal.KIND_MIM_CAPACITOR_PLATE, None),
    (Device.Terminal.KIND_MIM_CAPACITOR_PLATE + 1,
     r"^terminal 'S' of device 1: unsupported kind 3, supported: KIND_UNSPECIFIED, KIND_MOSFET_GATE, "
     r"KIND_MIM_CAPACITOR_PLATE$"),
])
def test_terminal_kinds(reference: str, kind: int, message: Optional[str]):
    _, request = tap_connection_request()
    TERMINALS[reference](request).kind = kind
    request = RExtractionRequest.FromString(request.SerializeToString())
    if message is None:
        check_request(request)
        return
    with pytest.raises(RExtractionTechError, match=message):
        check_request(request)
    solver = mock.Mock()
    with pytest.raises(RExtractionTechError, match=message):
        RExtractor(solver).extract(request)
    solver.solve.assert_not_called()


# NOTE: the gate poly continues beyond both ends of the channel width, along which the gate current flows, and beyond
#       at most one of the source and drain edges, over the drift region of an LDMOS: the line runs between these
#       edges. Where the poly continues beyond both sides of each pair, or of neither, the ends of the channel width
#       are ambiguous. Poly that touches the channel only at a corner continues beyond no side
@pytest.mark.parametrize('sides, line', [
    pytest.param(('left', 'right'), TerminalContact.LINE_ALONG_Y, id='width along x'),
    pytest.param(('bottom', 'top'), TerminalContact.LINE_ALONG_X, id='width along y'),
    pytest.param(('left', 'right', 'top'), TerminalContact.LINE_ALONG_Y, id='drift region above'),
    pytest.param(('left', 'right', 'bottom'), TerminalContact.LINE_ALONG_Y, id='drift region below'),
    pytest.param(('bottom', 'top', 'left'), TerminalContact.LINE_ALONG_X, id='drift region left'),
    pytest.param(('left', 'right', 'corner'), TerminalContact.LINE_ALONG_Y, id='poly at a corner'),
    pytest.param(('left', 'right', 'bottom', 'top'), None, id='poly beyond all sides'),
    pytest.param(('left', 'corner'), None, id='poly beyond one side'),
    pytest.param((), None, id='poly beyond no side'),
])
def test_channel_line(sides: Tuple[str, ...], line: Optional[TerminalContact]):
    channel = kdb.Box(1000, 0, 1101, 500)
    poly = {'left': kdb.Box(0, 0, 1000, 500), 'right': kdb.Box(1101, 0, 2000, 500),
            'bottom': kdb.Box(1000, -300, 1101, 0), 'top': kdb.Box(1000, 500, 1101, 800),
            'corner': kdb.Box(1101, 500, 1200, 600)}
    conductor = kdb.Region([channel, *(poly[side] for side in sides)])
    assert channel_line(kdb.Polygon(channel), conductor) == line


def test_channel_line_of_a_channel_of_another_shape():
    # NOTE: e.g. the star-shaped gate of the sky130A sonosfet_star, whose source and drain edges are not two opposite
    #       sides of a rectangle, so that it contacts the poly at the center of its box, as other terminals do
    channel = next(kdb.Region([kdb.Box(1000, 0, 1100, 500), kdb.Box(1000, 0, 1300, 100)]).each_merged())
    conductor = kdb.Region(channel.bbox().enlarged(500, 0)) - kdb.Region(kdb.Box(1100, 100, 1300, 500))
    assert channel_line(channel, conductor) is None


# NOTE: looking for the poly beside each channel in the whole poly of the net took a time that grew with the square of
#       the number of channels (#1077)
def test_line_of_each_channel_depends_only_on_poly_near_it():
    poly = kdb.Region()
    channels = []
    for i in range(100):
        # every second gate lies across, so that a line at the index of another channel is wrong
        gate = kdb.Box(0, 0, 150, 2000) if i % 2 else kdb.Box(0, 0, 2000, 150)
        channel = kdb.Box(0, 700, 150, 1300) if i % 2 else kdb.Box(700, 0, 1300, 150)
        offset = kdb.Vector(i % 10 * 3000, i // 10 * 3000)
        poly.insert(gate.moved(offset))
        channels.append(kdb.Polygon(channel.moved(offset)))
    gate_terminal = Device.Terminal(kind=Device.Terminal.KIND_MOSFET_GATE)
    with mock.patch('kpex.rcx25.r.r_extractor.channel_line', side_effect=channel_line) as line:
        contacts = RExtractor.terminal_contacts({1: channels}, {1: [gate_terminal] * len(channels)}, {1: poly})
    assert contacts == {1: {i: TerminalContact.LINE_ALONG_X if i % 2 else TerminalContact.LINE_ALONG_Y
                            for i in range(100)}}
    assert max(call.args[1].count() for call in line.call_args_list) == 1


def test_contacts_of_terminals():
    # NOTE: a rectangular plate contacts its conductor across its area. One of another shape, e.g. cut by an exclusion,
    #       contacts it at the center of its box, as the ports of other terminals and those at a cut of a net (None)
    box = kdb.Polygon(kdb.Box(0, 0, 1000, 500))
    corner = next((kdb.Region(kdb.Box(0, 0, 1000, 500)) - kdb.Region(kdb.Box(500, 250, 1000, 500))).each())
    plate = Device.Terminal(kind=Device.Terminal.KIND_MIM_CAPACITOR_PLATE)
    other = Device.Terminal()
    contacts = RExtractor.terminal_contacts({1: [box, box, corner, box], 2: [box]},
                                            {1: [None, other, plate, plate], 2: [other]}, regions={})
    assert contacts == {1: {3: TerminalContact.AREA}}


@allure.parent_suite("Unit Tests")
@allure.tag("R", "Tech")
class RExtractionLayersTest(unittest.TestCase):
    def assert_unmodeled_layers_error(self, tech: tech_pb2.Technology, *layers: str):
        with self.assertRaises(RExtractionTechError) as cm:
            request_layers_of(tech)
        self.assertEqual("The tech info can't model these layers of the layout for the resistance extraction, "
                         "so their connections would be missing from the resistance network:\n" +
                         '\n'.join(f"  - {layer}" for layer in layers),
                         str(cm.exception))

    def test_lvs_layer_without_layer_in_the_tech_info_is_an_error(self):
        # NOTE: like gf180mcuD, whose tech info named the contacts differently than its LVS deck
        tech = ihp_sg13g2_tech()
        for layer in tech.lvs_computed_layers:
            if layer.original_layer_name == 'Cont':
                layer.layer_info.name += '_renamed'
                # NOTE: the contacts of the stack are on the GDS pairs of the LVS layers named like them,
                #       so with these, they are gone
                layer.process_layer_name = ''
        self.assert_unmodeled_layers_error(tech, "cont_drw (Cont): the tech info has no layer derived from it")

    def test_layer_without_model_is_an_error(self):
        tech = ihp_sg13g2_tech()
        del tech.process_parasitics.resistance.contacts[:]
        self.assert_unmodeled_layers_error(tech,
                                           "Cont (LVS cont_poly_con): no contact resistance for poly_con",
                                           "Cont (LVS cont_nsd_con): no contact resistance for nsd_fet")

    def test_metal_without_sheet_resistance_is_an_error(self):
        # NOTE: it crashed with an AttributeError on the missing resistance
        tech = ihp_sg13g2_tech()
        layers = tech.process_parasitics.resistance.layers
        layers.remove(next(r for r in layers if r.layer_name == 'Metal1'))
        self.assert_unmodeled_layers_error(tech, "Metal1 (LVS metal1_n_mom): no sheet resistance")

    def test_mim_cap_top_plate_is_a_conductor(self):
        # NOTE: the white-box extraction keeps the top plates of the MIM caps (e.g. sky130A capm, IHP cmim_top),
        #       which stopped it with "unhandled layer purpose PURPOSE_MIM_CAP", here Metal1 stands in for one
        tech = ihp_sg13g2_tech()
        for layer in tech.lvs_computed_layers:
            if layer.layer_info.name == 'metal1_n_mom':
                layer.layer_info.purpose = tech_pb2.LayerInfo.PURPOSE_MIM_CAP

        layers = request_layers_of(tech)

        self.assertEqual([(RExtractionLayers.Conductor.KIND_WIRE, 0.11)],
                         [(c.kind, c.sheet_resistance_ohm_per_square) for c in layers.conductors
                          if c.layer.lvs_layer_name == 'metal1_n_mom'])

    def test_layer_modeled_by_another_layer_of_its_gds_pair_is_no_error(self):
        # e.g. sky130A mcon_vpp (the vias within MOM caps), on the GDS pair of mcon_con:
        # the resistance extraction models the layer of the GDS pair, with the shapes of both
        tech = ihp_sg13g2_tech()
        layers = {layer.layer_info.name: layer for layer in tech.lvs_computed_layers}
        layers['cont_poly_con'].layer_info.drw_gds_pair.CopyFrom(layers['cont_nsd_con'].layer_info.drw_gds_pair)
        layers['cont_poly_con'].process_layer_name = 'cont_nsd_con'
        for layer in tech.process_stack.layers:
            if layer.metal_layer.contact_above.name == 'cont_poly_con':
                layer.metal_layer.contact_above.name = 'renamed'

        layers = request_layers_of(tech)

        self.assertIn('cont_nsd_con', [via.layer.lvs_layer_name for via in layers.vias])
        self.assertNotIn('cont_poly_con', [via.layer.lvs_layer_name for via in layers.vias])

    def test_inductor_pins_are_known(self):
        # IND.pin marks the ports of the inductors and joins them to their leads, a pin layer like Metal1.pin,
        # rather than an LVS layer the tech info doesn't know (#350)
        cell_name = 'inductor2_w2u_d15u48_1_turn'
        request_layers_of(ihp_sg13g2_tech(), top_cell=cell_name,
                          lvsdb_path=os.path.join(LVS_DIR, f"{cell_name}.lvsdb.gz"))


@allure.parent_suite("Unit Tests")
@allure.tag("R", "Tech")
class RExtractorWellTest(unittest.TestCase):
    # NOTE: the IHP pwell stands in for a well, unless the tech info names the substrate (pwell_sub, on its GDS pair)
    @staticmethod
    def pwell_conductors(resistance: Optional[float], substrate: bool) -> List[Tuple[str, float]]:
        tech = ihp_sg13g2_tech()
        if not substrate:
            del tech.substrate.lvs_layer_names[:]
        if resistance is not None:
            tech.process_parasitics.resistance.layers.add(layer_name='PWell', resistance=resistance)
        layers = request_layers_of(tech)
        return sorted((c.layer.lvs_layer_name, c.sheet_resistance_ohm_per_square) for c in layers.conductors
                      if c.layer.canonical_layer_name == 'PWell' and c.kind == RExtractionLayers.Conductor.KIND_WELL)

    def test_well_is_a_conductor(self):
        # NOTE: it was left out without a word, so the device terminals on it were ideally on their nets.
        #       pwell_sub is on its GDS pair, which has one conductor
        self.assertEqual([('pwell', 3000.0)], self.pwell_conductors(resistance=3000000, substrate=False))

    def test_substrate_is_no_conductor(self):
        # NOTE: the substrate is ideal, as it is 3D bulk rather than a sheet
        with mock.patch('kpex.klayout.r_extraction_request.warning') as warning_mock:
            self.assertEqual([], self.pwell_conductors(resistance=3000000, substrate=True))
        warning_mock.assert_not_called()

    def test_well_without_sheet_resistance_is_no_conductor(self):
        with mock.patch('kpex.klayout.r_extraction_request.warning') as warning_mock:
            self.assertEqual([], self.pwell_conductors(resistance=None, substrate=False))
        self.assertEqual([
            "The resistance network leaves out these wells, as the tech info has no sheet resistance for them, "
            "so the device terminals on them (e.g. the PMOS bulks) are ideally on their nets:\n"
            "  - PWell (LVS pwell)\n"
            "  - PWell (LVS pwell_sub)"
        ], [c.args[0] for c in warning_mock.call_args_list])


@allure.parent_suite("Unit Tests")
def test_open_resistor_keeps_its_nodes_in_separate_network_pieces():
    network = klp.RNetwork()
    pin = network.create_node(klp.RNodeType.VertexPort, 0)
    junction = network.create_node(klp.RNodeType.Internal, 0)
    floating = network.create_node(klp.RNodeType.Internal, 1)
    network.create_element(0.0, pin, junction)
    network.create_element(math.inf, junction, floating)

    # The short still joins its endpoints, and the isolated node can carry capacitance.
    pieces = {frozenset(n.node_id for n in piece)
              for piece in RExtractor.network_pieces(resistance_network(network, 0.001))}
    assert pieces == {frozenset((pin.object_id(), junction.object_id())), frozenset((floating.object_id(),))}


class FixedSolver:
    """Another solver than KLayout's: the same network for every net"""

    def __init__(self, network: ResistanceNetwork):
        self.network = network
        self.problems: List[ResistanceProblem] = []

    def solve(self, problem: ResistanceProblem) -> ResistanceNetwork:
        self.problems.append(problem)
        return self.network


def internal_node(node_id: int, x1: int, y1: int, x2: int, y2: int) -> ResistanceNode:
    return ResistanceNode(node_id, ResistanceNodeKind.INTERNAL, 0, None, GridBox((x1, y1), (x2, y2)))


def resistor(a: ResistanceNode, b: ResistanceNode, resistance: float) -> ResistanceElement:
    return ResistanceElement(a.node_id, b.node_id, resistance)


# NOTE: X and Y are at the same location, C lies between A and B in the order of the locations
A = internal_node(1, 0, 0, 1000, 1000)
B = internal_node(2, 4000, 0, 5000, 1000)
C = internal_node(3, 2000, 4000, 3000, 5000)
X = internal_node(4, 2000, 0, 3000, 1000)
Y = dataclasses.replace(X, node_id=5)


def saved_network(nodes: List[ResistanceNode], resistors: List[ResistanceElement]) -> r_network_pb2.RNetwork:
    """
    The resistor network that the R extractor saves of a solver's, given by its nodes and resistors
    in the order the solver returns them in
    """
    _, request = request_for_regions(RExtractorTech.Algorithm.ALGORITHM_SQUARE_COUNTING, {}, [])
    request.net_extraction_requests[0].net_name = 'N'
    return RExtractor(FixedSolver(ResistanceNetwork(tuple(nodes), tuple(resistors)))).extract(request).networks[0]


def strip_request() -> RExtractionRequest:
    # NOTE: and a shape of a layer that is neither a conductor nor a via, e.g. a tap (see substrate_joined_node_ids)
    _, request = request_for_regions(RExtractorTech.Algorithm.ALGORITHM_SQUARE_COUNTING,
                                     {0: kdb.Region(kdb.Box(0, 0, 1000, 100)), 9: kdb.Region(kdb.Box(0, 0, 100, 100))},
                                     [(0, 0, 50, 'A'), (0, 1000, 50, 'B')])
    connection = request.tap_connections.add()
    connection.tap_layer.id = 9
    connection.conductor.id = 0
    return request


@allure.parent_suite("Unit Tests")
@allure.tag("R", "Solver")
def test_another_solver_gives_the_network_of_the_pins():
    # NOTE: no KLayout solver: the extraction hands over the conductor shapes and pins of the net in database units,
    #       and names the solver's nodes after the pins
    pins = (ResistanceNode(7, ResistanceNodeKind.POINT_TERMINAL, 0, 1, GridBox((1000, 50), (1000, 50))),
            ResistanceNode(3, ResistanceNodeKind.POINT_TERMINAL, 0, 0, GridBox((0, 50), (0, 50))))
    solver = FixedSolver(ResistanceNetwork(pins, (ResistanceElement(7, 3, 10.0),)))
    network, = RExtractor(solver).extract(strip_request()).networks

    problem, = solver.problems
    assert (problem.net_name, problem.database_unit_um) == ('A,B', 0.001)
    assert {layer: area for layer, area in problem.shapes.items() if area} == {
        0: (GridPolygon(((0, 0), (0, 100), (1000, 100), (1000, 0))),)}
    assert problem.point_terminals == {0: ((0, 50), (1000, 50))}
    assert not any(problem.polygon_terminals.values())
    assert [(n.node_name, n.node_kind, n.location.point.x) for n in network.nodes] == [
        ('A', r_network_pb2.RNode.KIND_PIN, 0), ('B', r_network_pb2.RNode.KIND_PIN, 1000)]
    names = {node.node_id: node.node_name for node in network.nodes}
    element, = network.elements
    assert (names[element.node_a.node_id], names[element.node_b.node_id], element.resistance) == ('A', 'B', 10.0)


@allure.parent_suite("Unit Tests")
@allure.tag("R", "Solver")
def test_network_of_unknown_nodes_is_rejected():
    solver = FixedSolver(ResistanceNetwork((), (ResistanceElement(1, 2, 1.0),)))
    with pytest.raises(RExtractionTechError, match='network of net A,B has an element at unknown node 1'):
        RExtractor(solver).extract(strip_request())


# NOTE: the pins A and B of strip_request, and the device terminal of strip_with_device_terminal
PIN_A = ResistanceNode(3, ResistanceNodeKind.POINT_TERMINAL, 0, 0, GridBox((0, 50), (0, 50)))
PIN_B = ResistanceNode(7, ResistanceNodeKind.POINT_TERMINAL, 0, 1, GridBox((1000, 50), (1000, 50)))
GATE = ResistanceNode(9, ResistanceNodeKind.POLYGON_TERMINAL, 0, 0, GridBox((400, 10), (600, 90)))


def strip_with_device_terminal() -> RExtractionRequest:
    """strip_request, with a device terminal on the strip, between the pins"""
    request = strip_request()
    net = request.net_extraction_requests[0]
    terminal = net.device_terminals.add(device_id=5, terminal_id=1, name='G', net_name=net.net_name)
    region = terminal.region_by_layer.add()
    region.layer.id = 0
    ShapesConverter(dbu=request.database_unit_um).klayout_region_to_pb(kdb.Region(kdb.Box(400, 10, 600, 90)),
                                                                       region.region)
    return request


@allure.parent_suite("Unit Tests")
@allure.tag("R", "Solver")
@pytest.mark.parametrize('duplicate, message', [
    pytest.param(dataclasses.replace(PIN_A, node_id=8), 'has nodes 3 and 8 of point terminal 0 on layer 0', id='pin'),
    pytest.param(dataclasses.replace(GATE, node_id=8), 'has nodes 9 and 8 of polygon terminal 0 on layer 0',
                 id='device_terminal'),
])
def test_network_with_two_nodes_of_a_terminal_is_rejected(duplicate: ResistanceNode, message: str):
    # NOTE: the result would have a resistor to each, and two nodes of the same name in a netlist
    solver = FixedSolver(ResistanceNetwork((PIN_A, PIN_B, GATE, duplicate),
                                           (resistor(PIN_A, GATE, 5.0), resistor(GATE, PIN_B, 5.0),
                                            resistor(duplicate, PIN_B, 10.0))))
    with pytest.raises(RExtractionTechError, match=f"network of net A,B {message}, but needs one"):
        RExtractor(solver).extract(strip_with_device_terminal())


@allure.parent_suite("Unit Tests")
@allure.tag("R", "Solver")
@pytest.mark.parametrize('encoding', list(ProtobufEncoding))
@pytest.mark.parametrize('device_id', [2 ** 32 - 1, 2 ** 32, 2 ** 64 - 1])
def test_node_of_a_device_terminal_keeps_its_device_id(tmp_path: Path, device_id: int, encoding: ProtobufEncoding):
    # NOTE: requests and results refer to devices by the IDs of the connectivity snapshot, any positive 64-bit ID:
    #       the largest of 32 bits, the next one, and the largest of 64 bits, in the device of a saved request
    #       and its terminal, as well as in the copy of the terminal of its net
    request = strip_with_device_terminal()
    terminal = request.net_extraction_requests[0].device_terminals[0]
    terminal.device_id = device_id
    request.devices.add(id=device_id, terminals=[terminal])
    path = write_message(tmp_path / f'request{encoding.suffix}', request, encoding=encoding)
    request = read_message(path, RExtractionRequest(), encoding=encoding)
    assert [(device.id, [t.device_id for t in device.terminals]) for device in request.devices] == \
        [(device_id, [device_id])]
    solver = FixedSolver(ResistanceNetwork((PIN_A, PIN_B, GATE),
                                           (resistor(PIN_A, GATE, 5.0), resistor(GATE, PIN_B, 5.0))))
    network, = RExtractor(solver).extract(request).networks
    assert [node.device_terminal.device_id for node in network.nodes
            if node.node_kind == r_network_pb2.RNode.KIND_DEVICE_TERMINAL] == [device_id]


@allure.parent_suite("Unit Tests")
@allure.tag("R", "Solver")
def test_terminals_of_the_same_index_or_label_have_nodes_of_their_own():
    # NOTE: the pin A and the device terminal are terminals 0 of layer 0, of either kind.
    #       Pins of the same label at different points are separate point terminals
    solver = FixedSolver(ResistanceNetwork((PIN_A, PIN_B, GATE),
                                           (resistor(PIN_A, GATE, 5.0), resistor(GATE, PIN_B, 5.0))))
    network, = RExtractor(solver).extract(strip_with_device_terminal()).networks
    assert sorted(node.node_kind for node in network.nodes) == sorted(
        [r_network_pb2.RNode.KIND_PIN, r_network_pb2.RNode.KIND_PIN, r_network_pb2.RNode.KIND_DEVICE_TERMINAL])

    _, request = request_for_regions(RExtractorTech.Algorithm.ALGORITHM_SQUARE_COUNTING,
                                     {0: kdb.Region(kdb.Box(0, 0, 1000, 100))}, [(0, 0, 50, 'A'), (0, 1000, 50, 'A')])
    second_a = dataclasses.replace(PIN_B, node_id=8)
    solver = FixedSolver(ResistanceNetwork((PIN_A, second_a), (resistor(PIN_A, second_a, 10.0),)))
    network, = RExtractor(solver).extract(request).networks
    assert [(node.node_name, node.location.point.x) for node in network.nodes] == [('A', 0), ('A', 1000)]
    assert [element.resistance for element in network.elements] == [10.0]


@allure.parent_suite("Unit Tests")
@allure.tag("R", "Solver")
@pytest.mark.parametrize('resistances, expected', [
    pytest.param((1.0, 1.0), 0.5, id='equal'),
    pytest.param((2.0, 3.0), 1.2, id='unequal'),
    pytest.param((0.0, 10.0), 0.0, id='shorted'),
    # NOTE: just short of cancelling conductances, the resistance is large, but finite (exactly 2^52 + 1 Ω)
    pytest.param((1.0, -math.nextafter(1.0, 2.0)), 2.0 ** 52 + 1, id='nearly_cancelling'),
    # NOTE: of conductances that cancel, the rounding of each one is lost, or would be all that remains
    pytest.param((3.0, -4.0, -12.0, 10.0), 10.0, id='cancelling_beside_another'),
    pytest.param((1e-300, -1e-300, 1e100), 1e100, id='cancelling_beside_a_small_one'),
    # NOTE: the conductance of a resistance below 1 / max overflows, the sum of two below 2 / max
    pytest.param((2.0 ** -1023,) * 2, 2.0 ** -1024, id='conductances_add_up_beyond_largest'),
    pytest.param((2.0 ** -1030,) * 2, 2.0 ** -1031, id='subnormal'),
    pytest.param((2 * math.ulp(0.0),) * 2, math.ulp(0.0), id='smallest'),
    pytest.param((sys.float_info.max,) * 2, sys.float_info.max / 2, id='largest'),
])
def test_resistors_in_parallel_join_as_one(resistances: Tuple[float, ...], expected: float):
    # NOTE: within two units in the last place, of the rounding of the conductances and their sum
    solver = FixedSolver(ResistanceNetwork((PIN_A, PIN_B), tuple(resistor(PIN_A, PIN_B, r) for r in resistances)))
    network, = RExtractor(solver).extract(strip_request()).networks
    assert [element.resistance for element in network.elements] == [
        pytest.approx(expected, rel=2 * sys.float_info.epsilon, abs=0)]


@allure.parent_suite("Unit Tests")
@allure.tag("R", "Solver")
@pytest.mark.parametrize('resistances', [
    pytest.param((10.0, -10.0), id='cancelling'),
    # NOTE: conductances that cancel exactly, but not once rounded, to a large resistance of either sign
    pytest.param((3.0, -4.0, -12.0), id='cancelling_after_rounding_to_negative'),
    pytest.param((10.0, -15.0, -30.0), id='cancelling_after_rounding_to_positive'),
    pytest.param((1e300, -math.nextafter(1e300, math.inf)), id='beyond_largest'),
])
def test_resistors_in_parallel_without_finite_resistance_are_rejected(resistances: Tuple[float, ...]):
    solver = FixedSolver(ResistanceNetwork((PIN_A, PIN_B), tuple(resistor(PIN_A, PIN_B, r) for r in resistances)))
    with pytest.raises(RExtractionTechError, match=r"network of net 'A,B' has resistors of .* Ω in parallel "
                                                   r"between nodes 3 and 7, whose conductances cancel"):
        RExtractor(solver).extract(strip_request())


@allure.parent_suite("Unit Tests")
@allure.tag("R", "Solver")
@pytest.mark.parametrize('terminal_box, error', [
    pytest.param(kdb.Box(900, 0, 1000, 100), "on metal0 has no node for the terminal B of device 1 at "
                                             "\\(900, 0; 1000, 100\\) DBU", id='on_the_strip'),
    pytest.param(kdb.Box(999, 0, 1100, 100), "no node for the terminal B", id='overlapping_the_end'),
    # NOTE: no node for a terminal that misses the shapes of its layer, as before: its device stays on its net
    pytest.param(kdb.Box(1000, 0, 1100, 100), None, id='abutting_the_end'),
])
def test_solver_without_node_for_a_terminal_on_the_shapes_is_rejected(terminal_box: kdb.Box, error: Optional[str]):
    # NOTE: a solver that leaves out a terminal, as KLayout's tessellation does one of two that overlap
    request = RExtractionRequest(database_unit_um=0.001, layers=resistance_layers([1.0]))
    add_net(request, {0: kdb.Region(kdb.Box(0, 0, 1000, 100))},
            terminals=[(0, kdb.Box(0, 0, 100, 100), 'A'), (0, terminal_box, 'B')], net_name='N')
    a = ResistanceNode(1, ResistanceNodeKind.POLYGON_TERMINAL, 0, 0, GridBox((0, 0), (100, 100)))
    solver = FixedSolver(ResistanceNetwork((a,), ()))
    if error is None:
        network, = RExtractor(solver).extract(request).networks
        assert [node.device_terminal.name for node in network.nodes] == ['A']
    else:
        with pytest.raises(RExtractionTechError, match=f"The resistance network of net 'N' .*{error}"):
            RExtractor(solver).extract(request)


@allure.parent_suite("Unit Tests")
@allure.tag("R", "Node Names")
@pytest.mark.parametrize('resistors_of_x', [
    pytest.param([resistor(X, B, 1.0)], id='at_the_other_shorted_node'),
    pytest.param([resistor(X, A, 2.0), resistor(X, B, 2.0)], id='in_parallel_at_both'),
])
def test_nodes_at_the_same_location_are_saved_alike_whichever_shorted_nodes_their_resistors_are_at(
        resistors_of_x: List[ResistanceElement]):
    # NOTE: KLayout attaches a resistor at nodes that it shorts to any of them, which can differ from run to run
    #       (#792), and the nodes at the same location are in the order of what they connect to (#286).
    #       X's resistance is Y's, so X and Y swapped places when in the order of the node at X's resistor
    #       (C lies between A and B), or of the resistors in parallel rather than their equivalent
    shorted = [resistor(A, B, 0.0), resistor(Y, C, 1.0)]
    expected = saved_network([A, B, C, X, Y], [*shorted, resistor(X, A, 1.0)])
    assert saved_network([A, B, C, X, Y], [*shorted, *resistors_of_x]) == expected


@allure.parent_suite("Unit Tests")
@allure.tag("R", "Node Names")
def test_nodes_at_the_same_location_shorted_to_different_nodes_are_saved_alike_in_either_creation_order():
    # NOTE: X and Y have equal resistors to the same node, so only the nodes they are shorted to tell them apart
    nodes = [A, B, C, X, Y]
    resistors = [resistor(A, X, 0.0), resistor(B, Y, 0.0), resistor(X, C, 1.0), resistor(Y, C, 1.0)]
    assert saved_network(nodes[::-1], resistors[::-1]) == saved_network(nodes, resistors)


def network_of_metal_and_well(joined_by_via: bool, with_metal: bool = True) -> klp.RNetwork:
    """
    A wire (layer 0) with a pin, and a well (layer 1) with a device terminal (e.g. a PMOS bulk),
    joined by a contact (layer 2), or not
    """
    tech = klp.RExtractorTech()
    tech.skip_simplify = True
    for layer in (0, 1):
        conductor = klp.RExtractorTechConductor()
        conductor.layer = layer
        conductor.algorithm = klp.Algorithm.SquareCounting
        conductor.resistance = 1.0
        tech.add_conductor(conductor)
    regions = {1: kdb.Region(kdb.Box(0, 0, 10000, 1000))}
    vertex_ports = {}
    if with_metal:
        regions[0] = kdb.Region(kdb.Box(9000, 0, 20000, 1000))
        vertex_ports[0] = [kdb.Point(19500, 500)]
    if joined_by_via:
        via = klp.RExtractorTechVia()
        via.cut_layer = 2
        via.bottom_conductor = 1
        via.top_conductor = 0
        via.resistance = 1.0
        tech.add_via(via)
        regions[2] = kdb.Region(kdb.Box(9400, 400, 9600, 600))
    polygon_ports = {1: [kdb.Polygon(kdb.Box(1000, 0, 1200, 1000))]}
    return klp.RNetExtractor(0.001).extract(tech, regions, vertex_ports, polygon_ports)


@allure.parent_suite("Unit Tests")
@allure.tag("R", "Wells")
class RExtractorIsolatedWellTest(unittest.TestCase):
    @staticmethod
    def isolated_well_node_ids(network: klp.RNetwork) -> Set[int]:
        return RExtractor.isolated_well_node_ids(RExtractor.network_pieces(resistance_network(network, 0.001)),
                                                 well_layer_ids={1})

    def test_well_joined_by_no_contact_is_isolated(self):
        # NOTE: e.g. a well joined to its net by a label, its piece of the network would join nothing
        network = network_of_metal_and_well(joined_by_via=False)
        self.assertEqual({n.object_id() for n in network.each_node() if n.layer() == 1},
                         self.isolated_well_node_ids(network))

    def test_well_joined_by_contact_is_not_isolated(self):
        network = network_of_metal_and_well(joined_by_via=True)
        self.assertEqual(set(), self.isolated_well_node_ids(network))

    def test_network_of_a_well_only_is_not_isolated(self):
        # NOTE: e.g. the well of a standard cell, without taps (sky130_fd_sc_hd__inv_1, VPB)
        network = network_of_metal_and_well(joined_by_via=False, with_metal=False)
        self.assertEqual(set(), self.isolated_well_node_ids(network))


@allure.parent_suite("Unit Tests")
@allure.tag("R", "Wells")
class RExtractorNodesAtPolygonsTest(unittest.TestCase):
    @staticmethod
    def network() -> r_network_pb2.RNetwork:
        network = r_network_pb2.RNetwork()
        K = location_pb2.Location.Kind

        def add_box_node(node_id: int, x1: int, y1: int, x2: int, y2: int):
            location = network.nodes.add(node_id=node_id).location
            location.kind = K.LOCATION_KIND_BOX
            location.box.lower_left.x, location.box.lower_left.y = x1, y1
            location.box.upper_right.x, location.box.upper_right.y = x2, y2

        add_box_node(1, 100, 100, 200, 200)    # within the polygon
        add_box_node(2, 100, 100, 200, 200)    # at the same location
        add_box_node(3, 300, 100, 300, 200)    # a junction across the wire, without area
        add_box_node(4, 5000, 100, 5100, 200)  # on another polygon
        location = network.nodes.add(node_id=5).location  # a pin, at its label
        location.kind = K.LOCATION_KIND_POINT
        location.point.x, location.point.y = 400, 150
        return network

    def test_nodes_at_a_polygon(self):
        self.assertEqual({1, 2, 3, 5},
                         RExtractor.node_ids_at(list(self.network().nodes), kdb.Region(kdb.Box(0, 0, 1000, 300))))

    def test_nodes_at_no_polygon(self):
        self.assertEqual(set(), RExtractor.node_ids_at(list(self.network().nodes), kdb.Region()))


def nfet_li1_redux_networks() -> Dict[str, r_network_pb2.RNetwork]:
    context = extraction_context(sky130a_tech(),
                                 top_cell='nfet_li1_redux',
                                 lvsdb_path=os.path.join(LVS_DIR, 'nfet_li1_redux_reordered_lvs_layers.lvsdb.gz'))
    result = r_extractor(skip_simplify=True).extract(prepare_r_extraction_request(context))  # like kpex
    return {network.net_name: network for network in result.networks}


@allure.parent_suite("Unit Tests")
@allure.tag("R", "Device Terminals")
class RExtractorDeviceTerminalTest(unittest.TestCase):
    @staticmethod
    def ports_by_net() -> Dict[str, List[r_network_pb2.RNode]]:
        return {net_name: [n for n in network.nodes
                           if n.node_kind == r_network_pb2.RNode.Kind.KIND_DEVICE_TERMINAL]
                for net_name, network in nfet_li1_redux_networks().items()}

    def test_device_terminal_is_a_port_of_its_wire(self):
        # NOTE: the annotated layout has a layer for each LVS layer, e.g. poly_con and poly_vpp for poly,
        #       and KLayout doesn't create the LVS layers in the same order from run to run:
        #       in this LVS database, the gate terminal's layer (poly_con) comes after the other one
        self.assertEqual({'G': 1, '$2': 1, '$3': 1, 'sky130_gnd': 0},
                         {net_name: len(ports) for net_name, ports in self.ports_by_net().items()})

    def test_port_has_its_device_terminal(self):
        # NOTE: to connect the device to the node of its port (#211 §6)
        self.assertEqual({'G': [(1, 1, 'G')], '$2': [(1, 0, 'S')], '$3': [(1, 2, 'D')], 'sky130_gnd': []},
                         {net_name: [(p.device_terminal.device_id, p.device_terminal.terminal_id, p.device_terminal.name)
                                     for p in ports]
                          for net_name, ports in self.ports_by_net().items()})


@allure.parent_suite("Unit Tests")
@allure.tag("R", "Node Kinds")
class RExtractorNodeKindTest(unittest.TestCase):
    def test_internal_nodes_of_the_conductors_are_wire_junctions(self):
        # NOTE: the internal nodes of the last conductor (li1) were via junctions
        K = r_network_pb2.RNode.Kind
        self.assertEqual({'G': {'$0.li1': K.KIND_WIRE_JUNCTION, '$1.poly': K.KIND_WIRE_JUNCTION},
                          '$2': {'$0.li1': K.KIND_WIRE_JUNCTION, '$1.nsdm': K.KIND_WIRE_JUNCTION},
                          '$3': {'$0.li1': K.KIND_WIRE_JUNCTION, '$1.nsdm': K.KIND_WIRE_JUNCTION},
                          'sky130_gnd': {}},
                         {net_name: {n.node_name: n.node_kind for n in network.nodes
                                     if n.node_kind not in (K.KIND_PIN, K.KIND_DEVICE_TERMINAL)}
                          for net_name, network in nfet_li1_redux_networks().items()})


@allure.parent_suite("Unit Tests")
@allure.tag("R", "Node Names")
class RExtractorNodeNameTest(unittest.TestCase):
    def test_node_names_have_the_layer_name(self):
        # NOTE: KLayout names a node after its layer index (e.g. $1.17),
        #       which depends on the order of the LVS layers (see RExtractorDeviceTerminalTest),
        #       and numbers the internal nodes in the order it creates them, which can differ from run to run,
        #       so they are numbered by layer and location (#286)
        self.assertEqual({'G': ['$0.li1', '$1.poly', 'G', 'P0.poly'],
                          '$2': ['$0.li1', '$1.nsdm', 'P0.nsdm'],
                          '$3': ['$0.li1', '$1.nsdm', 'P0.nsdm'],
                          'sky130_gnd': []},
                         {net_name: sorted(n.node_name for n in network.nodes)
                          for net_name, network in nfet_li1_redux_networks().items()})


@allure.parent_suite("Unit Tests")
@allure.tag("R", "Node Locations")
def test_polygon_port_is_at_its_polygon_wherever_klayout_locates_its_node():
    # KLayout joins the internal nodes of a short to the first of its ports, extending that port's location by theirs,
    # and which port comes first can differ from run to run (KLayout 0.30.14). So the device terminal $11.P0.Metal4
    # of this layout, the box (48665,-840;48770,-640), shorted to the via on it, came back at that box or at
    # (48665,-840;48770,-630), and the capacitances near the port went to other nodes (#799).
    # With the locations of the ports extended like that, the extraction saves the same locations
    cell_name = 'cap_cmomi_w3u_l2u_m4_m5_orientations'
    gds_path = PDKTestConfig(PDKName.IHP_SG13G2).gds_path('test_patterns', f"{cell_name}.gds.gz")
    rex = r_extractor(skip_simplify=True)  # like kpex
    request = prepare_r_extraction_request(
        extraction_context(ihp_sg13g2_tech(), top_cell=cell_name,
                           lvsdb_path=lvsdb_fixture_path(PDKName.IHP_SG13G2, gds_path)))

    klayout_location = klp.RNode.location
    joined_location_height = 10 * request.database_unit_um  # the 10 DBU between the port and its short's internal nodes

    def location_extended_by_joined_nodes(node: klp.RNode) -> kdb.DBox:
        box = klayout_location(node)
        if node.type() != klp.RNodeType.PolygonPort:
            return box
        return box + kdb.DBox(box.left, box.top, box.right, box.top + joined_location_height)

    def node_locations(result: pex_result_pb2.RExtractionResult) -> Dict[Tuple[str, str], location_pb2.Location]:
        return {(network.net_name, node.node_name): node.location
                for network in result.networks for node in network.nodes}

    locations = node_locations(rex.extract(request))
    with mock.patch.object(klp.RNode, 'location', location_extended_by_joined_nodes):
        locations_extended_by_klayout = node_locations(rex.extract(request))

    assert locations_extended_by_klayout == locations
    box = locations[('$11', 'P0.Metal4')].box
    assert (box.lower_left.x, box.lower_left.y, box.upper_right.x, box.upper_right.y) == (48665, -840, 48770, -640)
