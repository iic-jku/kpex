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

from typing import Dict, List, Tuple

import allure
import klayout.db as kdb
import pytest

from kpex.common.extraction_geometry import InMemoryExtractionGeometry
from kpex.common.pex_input import _saved_r_extraction_request
from kpex.klayout.extraction_geometry import ExtractionGeometryRegions
from kpex.klayout.r_extraction_request import prepare_r_extraction_request, restored_r_extraction_request
from kpex.klayout.shapes_pb2_converter import ShapesConverter
from kpex.rcx25.r.r_extraction_request import check_request
from kpex_protobuf.kpex.request.pex_request_pb2 import RExtractionRequest
from tests.common.pdk_test_config import PDKName
from tests.klayout.extraction_geometry_test import exported, prepared
from tests.klayout.lvsdb_extractor_test import pattern_context


@allure.parent_suite("Unit Tests")
@allure.tag("R", "LVSDB")
@pytest.mark.parametrize('pdk_name,cell_name,tap_connections', [
    (PDKName.SKY130A, 'nfet_li1_redux_orientations', [('licon_ptap_con', 'li_con')]),
    (PDKName.IHP_SG13G2, 'cut_abutting_std_cells', [('cont_ptap_con', 'metal1_n_mom'), ('cont_ntap_con', 'metal1_n_mom'),
                                                    ('ptap', 'nsd_fet'), ('ntap', 'psd_fet')]),
    # NOTE: without Metal1 and the implants, the tap connections of the tech info join no conductor
    (PDKName.IHP_SG13G2, 'labels_in_child_cells', []),
])
def test_request_has_the_tap_connections_of_its_conductors(pdk_name: PDKName, cell_name: str,
                                                           tap_connections: List[Tuple[str, str]]):
    context, _ = pattern_context(pdk_name, cell_name)
    request = prepare_r_extraction_request(context)
    check_request(request)
    assert request.database_unit_um == context.dbu
    conductors = {c.layer.id: c.layer for c in request.layers.conductors}
    assert [(c.tap_layer.lvs_layer_name, conductors[c.conductor.id].lvs_layer_name)
            for c in request.tap_connections] == tap_connections
    assert all(c.conductor == conductors[c.conductor.id] for c in request.tap_connections)


@allure.parent_suite("Unit Tests")
@allure.tag("R", "LVSDB")
@pytest.mark.parametrize('pdk_name,cell_name,net_names,region_layers', [
    # NOTE: taps in the substrate, in a well and in a well within a deep well, as the PDKs describe them differently.
    #       The extraction doesn't model the diffusion of a tap or the wells around it, so the request has none
    #       of their shapes (e.g. ptap_conn, ptap, pwell, pwell_sub, dnwell, lvpwell_dw_con), nor the net of the
    #       deep well ($2 in gf180mcuD), which has no other shapes
    (PDKName.SKY130A, 'r_ptap_pair_li1_m1', ['$1', '$2'],
     [('li_con', 'conductor'), ('licon_ptap_con', 'tap'), ('mcon_con', 'via'), ('met1_con', 'conductor')]),
    (PDKName.IHP_SG13G2, 'r_ptap_pair_m1_m2', ['sub!'],
     [('cont_ptap_con', 'tap'), ('metal1_n_mom', 'conductor'), ('metal2_n_mom', 'conductor'), ('via1_drw', 'via')]),
    (PDKName.GF180MCUD, 'r_ptap_pair_isolated_pwell_m1_m2', ['$1'],
     [('contact_ptap_dw_con', 'tap'), ('metal1_con', 'conductor'), ('metal2_con', 'conductor'), ('via1', 'via')]),
])
def test_request_has_shapes_on_its_layers_only(pdk_name: PDKName, cell_name: str, net_names: List[str],
                                               region_layers: List[Tuple[str, str]]):
    context, _ = pattern_context(pdk_name, cell_name)
    request = prepare_r_extraction_request(context)
    check_request(request)
    assert sorted(net.net_name for net in request.net_extraction_requests) == net_names
    kinds = {**{c.layer.id: 'conductor' for c in request.layers.conductors},
             **{v.layer.id: 'via' for v in request.layers.vias},
             **{c.tap_layer.id: 'tap' for c in request.tap_connections}}
    assert sorted({(l2r.layer.lvs_layer_name, kinds.get(l2r.layer.id, 'undeclared'))
                   for net in request.net_extraction_requests for l2r in net.region_by_layer}) == region_layers


@allure.parent_suite("Unit Tests")
@allure.tag("R", "LVSDB")
@pytest.mark.parametrize('pdk_name,cell_name,lvs_layer_names', [
    # NOTE: LVS layers on one GDS pair, each of which has all its shapes, e.g. of an LDMOS and other transistors,
    #       or of the plates of a MIM or MOM cap and of the wires
    (PDKName.GF180MCUD, 'nfet_10v0_asym_pair_m1', ['nd_ldmos', 'nsd']),
    (PDKName.IHP_SG13G2, 'res_lvsres_metal5_x3_mim_rfcmim',
     ['metal5_rfcap_feed', 'metal5_rfcap', 'metal5_cap', 'metal5_n_cap']),
    (PDKName.SKY130A, 'cap_vpp_04p4x04p6_l1m1m2_noshield_m2_wire', ['met2_con', 'met2_vpp']),
])
def test_request_has_one_region_per_layer_of_a_net(pdk_name: PDKName, cell_name: str, lvs_layer_names: List[str]):
    # NOTE: the extraction takes one region per layer of a net, and the request had one per LVS layer
    context, _ = pattern_context(pdk_name, cell_name)
    request = prepare_r_extraction_request(context)
    check_request(request)
    gds_pair = context.tech.gds_pair(lvs_layer_names[0])
    layer_id = context.annotated_layout.find_layer(*gds_pair)
    expected = []
    for net in context.top_circuit.each_net():
        shapes = kdb.Region()
        for lvs_layer_name in lvs_layer_names:
            shapes += context.shapes_of_net(gds_pair, net, [lvs_layer_name]) or kdb.Region()
        if not shapes.is_empty():
            expected.append(shapes.area())
    converter = ShapesConverter(dbu=request.database_unit_um)
    assert len(expected) > 0
    assert sorted(converter.klayout_region(l2r.region).area()
                  for net in request.net_extraction_requests for l2r in net.region_by_layer
                  if l2r.layer.id == layer_id) == sorted(expected)


@allure.parent_suite("Unit Tests")
@allure.tag("R", "LVSDB", "Pins")
@pytest.mark.parametrize('pdk_name,cell_name,pins', [
    # NOTE: with top labels, the labels in subcells name only the ports of the models within exclusion markers
    (PDKName.IHP_SG13G2, 'internal_child_labels',
     {'outer': ('', ['outer'], []), '$1.inner': ('', [], ['inner']), '$2.inner': ('', [], ['inner'])}),
    # NOTE: without top labels, all labels can be ports. KPEX names the nets after the labels in subcells,
    #       whose names in the LVS netlist decide the ports (#404)
    (PDKName.IHP_SG13G2, 'labels_in_child_cells', {'a,b': ('$2', ['a', 'b'], [])}),
])
def test_request_has_the_port_labels_and_lvs_names(pdk_name: PDKName, cell_name: str,
                                                          pins: Dict[str, Tuple[str, List[str], List[str]]]):
    context, _ = pattern_context(pdk_name, cell_name, port_labels='auto')
    request = prepare_r_extraction_request(context)
    assert {net.net_name: (net.lvs_name, sorted(p.label for p in net.pins), [p.label for p in net.subcell_pins])
            for net in request.net_extraction_requests if net.pins or net.subcell_pins} == pins
    assert list(request.circuit_net_names) == sorted(net.name for net in context.top_circuit.each_net())


# NOTE: a PEX input has neither the shapes nor the device terminals of the nets a second time (#1080), so its extraction
#       has to get the very request of the layout, in the same order, as the order of shapes and terminals is that of
#       the nodes and thus of the rounding. Covered are nets with shapes only, terminals only (a bulk on the substrate)
#       or pins only, an unconnected terminal, a tap layer, which is no conductor, layers the request lacks (wells),
#       LVS layers that share a GDS pair, and rings, whose holes the geometry keeps but the request cuts open, also
#       where LVS has cut them open at another corner (the ESD diode)
@pytest.mark.parametrize('blackbox', [False, True], ids=['whitebox', 'blackbox'])
@pytest.mark.parametrize('pdk_name,design', [
    (PDKName.SKY130A, ('test_patterns', 'nfet_li1_redux.gds.gz')),
    (PDKName.SKY130A, ('test_patterns', 'cap_var_lvt_without_ptap_ring.gds.gz')),
    (PDKName.SKY130A, ('test_patterns', 'r_ptap_li1_m1_two_wires.gds.gz')),
    (PDKName.SKY130A, ('test_patterns', 'r_wire_and_floating_branch_li1.gds.gz')),
    (PDKName.GF180MCUD, ('test_patterns', 'r_ptap_pair_isolated_pwell_m1_m2.gds.gz')),
    (PDKName.GF180MCUD, ('test_patterns', 'cap_mim_m4m5.gds.gz')),
    (PDKName.IHP_SG13G2, ('test_patterns', 'internal_child_labels.gds.gz')),
    (PDKName.IHP_SG13G2, ('test_patterns', 'esd_diodevdd_2kv.gds.gz')),
])
def test_saved_request_is_restored(pdk_name: PDKName, design: Tuple[str, ...], blackbox: bool):
    context = prepared(pdk_name, design, blackbox)
    expected = prepare_r_extraction_request(context)
    assert any(net.region_by_layer for net in expected.net_extraction_requests)
    saved = prepare_r_extraction_request(context, for_pex_input=True)
    assert not any(net.region_by_layer or net.device_terminals for net in saved.net_extraction_requests)
    # NOTE: an extraction that saves its input, too, has prepared the whole request
    assert _saved_r_extraction_request(expected) == saved
    snapshot, _, geometry = exported(context)
    before = saved.SerializeToString(deterministic=True)
    restored = restored_r_extraction_request(
        saved, ExtractionGeometryRegions(InMemoryExtractionGeometry(geometry), snapshot, context.tech))
    assert saved.SerializeToString(deterministic=True) == before
    check_request(restored)
    assert restored == expected
