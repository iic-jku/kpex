#
# --------------------------------------------------------------------------------
# SPDX-FileCopyrightText: 2024-2025 Martin Jan Köhler and Harald Pretl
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

from collections import defaultdict
import os
from pathlib import Path
import tempfile
from typing import *
import unittest
from unittest import mock

import allure
import klayout.db as kdb
import pytest

from kpex.klayout.lvsdb_extractor import (
    KLayoutExtractedLayerInfo,
    KLayoutExtractionContext,
    KLayoutMergedExtractedLayerInfo,
    LVSDBError,
    check_labels_are_utf8,
    device_terminal_regions,
    is_mim_capacitor_plate,
    labels_of_texts,
    net_polygons,
    subcell_label_name
)
from kpex.netlist.spice_reader import SpiceReader
from kpex.pdk_config import PDK
from kpex.types import LVSLayerName, NetName
from kpex.tech_info import TechInfo
import kpex_protobuf.kpex.layout.device_pb2 as device_pb2
import kpex_protobuf.kpex.tech.tech_pb2 as tech_pb2
from tests.common.lvsdb_fixtures import lvsdb_fixture_path
from tests.common.names_not_utf8 import write_gds_with_names
from tests.common.pdk_test_config import PDKName, PDKTestConfig
from tests.klayout.extraction_geometry_test import prepared


@allure.parent_suite("Unit Tests")
@allure.tag("LVS", "LVSDB")
class Test(unittest.TestCase):
    # NOTE: the IHP LVS script replaced the extracted rfnmos by a newly created
    #       sg13_lv_nmos (RF MOS model mapping), which has no device abstract,
    #       and left the abstract of the extracted one as a second top cell
    cell_name = 'rfnmos_w1u_l0u72'

    @property
    def lvsdb_path(self) -> str:
        return os.path.realpath(os.path.join(__file__, '..', '..', '..',
                                             'testdata', 'klayout', 'lvs',
                                             f"{self.cell_name}_broken_rfmos_model_mapping.lvsdb.gz"))

    @property
    def tech_info_json_path(self) -> str:
        return os.path.realpath(os.path.join(__file__, '..', '..', '..',
                                             'kpex_protobuf', 'ihp-sg13g2_tech.pb.json'))

    def tech_info(self,
                  renamed_layers_derived_from: Optional[str] = None,
                  device_internal_layers: Collection[LVSLayerName] = ()) -> TechInfo:
        tech = TechInfo.parse_tech_def(jsonpb_path=self.tech_info_json_path)
        for layer in tech.lvs_computed_layers:
            # NOTE: e.g. like gf180mcuD, whose tech info names the contacts differently than its LVS deck
            if layer.original_layer_name == renamed_layers_derived_from:
                layer.layer_info.name += '_renamed'
            if layer.layer_info.name in device_internal_layers:
                layer.kind = tech_pb2.ComputedLayerInfo.Kind.KIND_DEVICE_INTERNAL
        return TechInfo(tech=tech, dielectric_filter=None)

    def prepare_extraction(self, tech: Optional[TechInfo] = None) -> KLayoutExtractionContext:
        lvsdb = kdb.LayoutVsSchematic()
        lvsdb.read(self.lvsdb_path)
        return KLayoutExtractionContext.prepare_extraction(top_cell=self.cell_name,
                                                           lvsdb=lvsdb,
                                                           tech=tech or self.tech_info(),
                                                           blackbox_devices=False)

    def test_unnamed_layer_partly_covered_by_derived_layers_is_a_warning(self):
        # the contacts to the taps (e.g. the guard ring) have no layer in the tech info
        with mock.patch('kpex.klayout.lvsdb_extractor.warning') as warning:
            pex_context = self.prepare_extraction()
        self.assertIn("The extraction leaves out these LVS layers, as the tech info doesn't know them:\n"
                      "  - cont_drw (Cont): 36 of 46 shapes are not within cont_nsd_con, cont_psd_con, cont_poly_con, "
                      "schottcky_p, schottcky_n_con, diodevdd_4kv_te, diodevss_4kv_te",
                      [call.args[0] for call in warning.call_args_list])
        self.assertEqual([], pex_context.unmodeled_layers)

    def test_unnamed_layer_without_derived_layers_is_unmodeled(self):
        pex_context = self.prepare_extraction(tech=self.tech_info(renamed_layers_derived_from='Cont'))
        self.assertEqual(['cont_drw (Cont): the tech info has no layer derived from it'],
                         pex_context.unmodeled_layers)

    def test_layers_within_devices_are_known_but_not_extracted(self):
        # e.g. the contacts and the emitter windows of bipolar transistors, whose models have their resistances
        with mock.patch('kpex.klayout.lvsdb_extractor.warning') as warning:
            pex_context = self.prepare_extraction(tech=self.tech_info(device_internal_layers=['cont_nsd_con']))
        lvs_layer_names = {sl.lvs_layer_name for layer in pex_context.extracted_layers.values()
                           for sl in layer.source_layers}
        self.assertNotIn('cont_nsd_con', lvs_layer_names)
        self.assertIn('cont_poly_con', lvs_layer_names)
        self.assertEqual([], pex_context.unmodeled_layers)
        # NOTE: they still cover the shapes of the layer they are derived from
        self.assertIn("The extraction leaves out these LVS layers, as the tech info doesn't know them:\n"
                      "  - cont_drw (Cont): 36 of 46 shapes are not within cont_nsd_con, cont_psd_con, cont_poly_con, "
                      "schottcky_p, schottcky_n_con, diodevdd_4kv_te, diodevss_4kv_te",
                      [call.args[0] for call in warning.call_args_list])

    def test_leftover_top_cells_are_ignored_with_a_warning(self):
        with mock.patch('kpex.klayout.lvsdb_extractor.warning') as warning:
            pex_context = self.prepare_extraction()
        messages = [call.args[0] for call in warning.call_args_list]
        self.assertTrue(any('D$rfnmos' in m for m in messages), messages)
        self.assertFalse(pex_context.top_cell_bbox().empty())

    def test_a_device_without_layout_geometry_is_an_error(self):
        pex_context = self.prepare_extraction()
        with self.assertRaises(LVSDBError) as cm:
            pex_context.devices_by_name
        self.assertIn('$1 (sg13_lv_nmos)', str(cm.exception))


@allure.parent_suite("Unit Tests")
@allure.tag("LVS", "LVSDB", "Net Names")
class NetNameTest(unittest.TestCase):
    def test_nets_get_the_unique_names_of_the_spice_writer(self):
        # NOTE: nets can share a name, e.g. the metal islands of a supply, joined only in the parent (#211 §10)
        netlist = kdb.Netlist()
        circuit = kdb.Circuit()
        circuit.name = 'TOP'
        netlist.add(circuit)
        for name in ('D', 'S', 'D', 'D$1', 'D', ''):
            circuit.connect_pin(circuit.create_pin(''), circuit.create_net(name))

        with tempfile.TemporaryDirectory() as tmp_dir:
            spice_path = os.path.join(tmp_dir, 'netlist.cir')
            writer = kdb.NetlistSpiceWriter()
            writer.use_net_names = True
            netlist.write(spice_path, writer)
            with open(spice_path, encoding='utf-8') as f:
                subckt_line = next(line for line in f if line.startswith('.SUBCKT'))
        spice_names = [name.replace('\\', '') for name in subckt_line.split()[2:]]

        KLayoutExtractionContext.make_net_names_unique(netlist)

        self.assertEqual(['D', 'S', 'D$1', 'D$1$1', 'D$2', '$0'], [n.expanded_name() for n in circuit.each_net()])
        self.assertEqual(spice_names, [n.expanded_name() for n in circuit.each_net()])

    def test_net_names_are_unique_regardless_of_case(self):
        # NOTE: SPICE reads names case-insensitively, ngspice joins the nets a and A
        netlist = kdb.Netlist()
        circuit = kdb.Circuit()
        circuit.name = 'TOP'
        netlist.add(circuit)
        for name in ('A', 'a', 'B', 'b$1', 'B'):
            circuit.create_net(name)

        KLayoutExtractionContext.make_net_names_unique(netlist)

        self.assertEqual(['A', 'a$1', 'B', 'b$1', 'B$2'], [n.expanded_name() for n in circuit.each_net()])

    def test_nets_without_label_keep_their_shapes(self):
        # NOTE: KLayout 0.30.4 (CI) reads the nets without a label from the LVSDB without a name
        #       (newer versions with the expanded one, e.g. $2), but the extraction finds the shapes of a net
        #       by the name on them, so the nets $2 and $3 of the nfet had no shapes and no resistor network
        testdata_dir = os.path.realpath(os.path.join(__file__, '..', '..', '..', 'testdata', 'klayout', 'lvs'))
        lvsdb = kdb.LayoutVsSchematic()
        lvsdb.read(os.path.join(testdata_dir, 'nfet_li1_redux_reordered_lvs_layers.lvsdb.gz'))
        for net in lvsdb.netlist().circuit_by_name('nfet_li1_redux').each_net():
            if net.name.startswith('$'):
                net.name = ''
        tech = TechInfo(tech=TechInfo.parse_tech_def(jsonpb_path=os.path.realpath(os.path.join(
                            __file__, '..', '..', '..', 'kpex_protobuf', 'sky130A_tech.pb.json'))),
                        dielectric_filter=None)

        with mock.patch('kpex.klayout.lvsdb_extractor.warning'):
            pex_context = KLayoutExtractionContext.prepare_extraction(top_cell='nfet_li1_redux',
                                                                      lvsdb=lvsdb,
                                                                      tech=tech,
                                                                      blackbox_devices=False)

        circuit = pex_context.lvsdb.netlist().circuit_by_name('nfet_li1_redux')
        self.assertEqual(['G', '$2', '$3', 'sky130_gnd'], [n.name for n in circuit.each_net()])
        for net in circuit.each_net():
            if net.name in ('$2', '$3'):
                shape_count = sum(pex_context.shapes_of_net(gds_pair, net).count()
                                  for gds_pair in pex_context.extracted_layers)
                self.assertGreater(shape_count, 0, net.name)

    def test_shapes_of_net_are_a_copy(self):
        # NOTE: the shapes of all nets are taken in one pass over each layer, and kept,
        #       so a caller changing the shapes of a net must not change them for the next one
        testdata_dir = os.path.realpath(os.path.join(__file__, '..', '..', '..', 'testdata', 'klayout', 'lvs'))
        lvsdb = kdb.LayoutVsSchematic()
        lvsdb.read(os.path.join(testdata_dir, 'nfet_li1_redux_reordered_lvs_layers.lvsdb.gz'))
        tech = TechInfo(tech=TechInfo.parse_tech_def(jsonpb_path=os.path.realpath(os.path.join(
                            __file__, '..', '..', '..', 'kpex_protobuf', 'sky130A_tech.pb.json'))),
                        dielectric_filter=None)
        with mock.patch('kpex.klayout.lvsdb_extractor.warning'):
            pex_context = KLayoutExtractionContext.prepare_extraction(top_cell='nfet_li1_redux',
                                                                      lvsdb=lvsdb,
                                                                      tech=tech,
                                                                      blackbox_devices=False)

        gds_pair, net_name = next((gds_pair, shape.property('net'))
                                  for gds_pair, lyr in pex_context.extracted_layers.items()
                                  for sl in lyr.source_layers
                                  for shape in sl.region.each())
        shapes = pex_context.shapes_of_net(gds_pair, net_name)
        count = shapes.count()
        self.assertGreater(count, 0)
        shapes.clear()
        self.assertEqual(count, pex_context.shapes_of_net(gds_pair, net_name).count())
        self.assertTrue(pex_context.shapes_of_net(gds_pair, 'no such net').is_empty())


def pattern_lvsdb(pdk_name: PDKName, cell_name: str) -> kdb.LayoutVsSchematic:
    """
    :return: the committed LVS database of the test pattern
    """
    lvsdb = kdb.LayoutVsSchematic()
    lvsdb.read(lvsdb_fixture_path(str(pdk_name), PDKTestConfig(pdk_name).gds_path('test_patterns',
                                                                                  f"{cell_name}.gds.gz")))
    return lvsdb


def pdk_tech_info(pdk_name: PDKName) -> TechInfo:
    return TechInfo.from_json(PDK.from_string(str(pdk_name)).config.tech_pb_json_path, dielectric_filter=None)


def pattern_context(pdk_name: PDKName,
                    cell_name: str,
                    net_names: Mapping[NetName, NetName] = {},
                    port_labels: Optional[str] = None,
                    source_dbu: Optional[float] = None,
                    tech: Optional[TechInfo] = None) -> Tuple[KLayoutExtractionContext, List[str]]:
    """
    :param net_names: new names of nets of the LVS netlist, given before the extraction
    :param tech: the tech info, by default the one of the PDK
    :return: the extraction context of the test pattern, from its committed LVS database, and the warnings
    """
    lvsdb = pattern_lvsdb(pdk_name, cell_name)
    for old_name, new_name in net_names.items():
        lvsdb.netlist().circuit_by_name(cell_name).net_by_name(old_name).name = new_name
    if tech is None:
        tech = pdk_tech_info(pdk_name)
    source_top_cell = None
    if port_labels is not None:
        layout = kdb.Layout()
        if source_dbu is None:
            layout.read(PDKTestConfig(pdk_name).gds_path('test_patterns', f"{cell_name}.gds.gz"))
        else:
            options = kdb.LoadLayoutOptions()
            options.dbu = source_dbu
            layout.read(PDKTestConfig(pdk_name).gds_path('test_patterns', f"{cell_name}.gds.gz"), options)
        source_top_cell = layout.cell(cell_name)
    with mock.patch('kpex.klayout.lvsdb_extractor.warning') as warning:
        pex_context = KLayoutExtractionContext.prepare_extraction(top_cell=cell_name, lvsdb=lvsdb, tech=tech,
                                                                  blackbox_devices=False,
                                                                  source_top_cell=source_top_cell,
                                                                  port_labels=port_labels or 'auto')
    return pex_context, [call.args[0] for call in warning.call_args_list]


@allure.parent_suite("Unit Tests")
@allure.tag("LVS", "LVSDB", "Net Names", "Substrate")
class SubstrateNetNameTest(unittest.TestCase):
    # NOTE: the capacitances to the substrate are on this net, so a layout label must not join another net to it
    #       or move them apart from it (#707). sky130A names the substrate net sky130_gnd, its substrate layers
    #       are the bulk terminals of the transistors (sub) and the substrate under the VPP caps (vpp_sub)

    def test_net_of_the_name_of_the_tech_info(self):
        pex_context, _ = pattern_context(PDKName.SKY130A, 'nfet_li1_in_subcell')
        self.assertEqual('sky130_gnd', pex_context.substrate_net_name)

    def test_net_on_a_substrate_layer_named_otherwise(self):
        # NOTE: e.g. by a label on a tap, also one named like the substrate layer of the extraction (VSUBS)
        for name in ('VNB', 'VSUBS'):
            with self.subTest(name=name):
                pex_context, _ = pattern_context(PDKName.SKY130A, 'nfet_li1_in_subcell', net_names={'sky130_gnd': name})
                self.assertEqual(name, pex_context.substrate_net_name)

    def test_layout_without_substrate_net_has_the_first_name_of_the_tech_info(self):
        # NOTE: e.g. a metal test pattern, without taps or transistors, whose substrate becomes a port of its own
        pex_context, _ = pattern_context(PDKName.SKY130A, 'overlap_plates_100um_x_100um_li1_m1')
        self.assertEqual(['LOWER', 'UPPER'], sorted(net.name for net in pex_context.top_circuit.each_net()))
        self.assertEqual('sky130_gnd', pex_context.substrate_net_name)

    def test_layout_without_substrate_net_needs_a_name_of_the_tech_info(self):
        tech = pdk_tech_info(PDKName.SKY130A)
        del tech.tech.substrate.net_names[:]
        with self.assertRaisesRegex(LVSDBError, r'substrate\.net_names'):
            pex_context, _ = pattern_context(PDKName.SKY130A, 'overlap_plates_100um_x_100um_li1_m1', tech=tech)
            _ = pex_context.substrate_net_name


@allure.parent_suite("Unit Tests")
@allure.tag("LVS", "LVSDB", "Net Names", "Pins")
class SubcellLabelNameTest(unittest.TestCase):
    def test_subcell_label_name(self):
        for net_name, labels, expected in (
                ('$1.D', {'D'}, 'D'),
                ('$1.$2.D', {'D'}, 'D'),
                ('$1.d', {'D'}, 'd'),
                ('$1.D$1', {'D'}, 'D'),
                ('$1.A,B', {'A', 'B'}, 'A,B'),
                ('$1.A,$2.B', {'A', 'B'}, 'A,B'),
                ('$1.VDD,X', {'VDD', 'X'}, 'VDD,X'),
                ('$1.a.b', {'a.b', 'b'}, 'a.b'),
                ('bus.0', {'bus.0'}, None),
                ('a.b', {'a.b', 'b'}, None),
                ('$1.D', set(), None),
                ('$1.D', {'G'}, None),
                ('$1.A,B', {'A'}, None),
                # NOTE: the names KLayout gives nets without a name
                ('$I1', ['VDD', 'VDD', 'VDD'], 'VDD'),
                ('$2', ['b', 'a'], 'a,b'),
                ('$2', set(), None),
                ('$1', {'$1'}, None),
        ):
            with self.subTest(net_name=net_name, labels=labels):
                self.assertEqual(expected, subcell_label_name(net_name, labels))

    def test_ports_of_labels_only_in_a_subcell_are_named_after_them(self):
        # NOTE: the PEX-LVS flattens the subcell SUBNFET, whose labels KLayout names the nets after
        #       with the path of the subcircuit, $1.D, $1.G and $1.S (#330), unlike the pins of a schematic (#417)
        pex_context, warnings = pattern_context(PDKName.SKY130A, 'nfet_li1_in_subcell')
        circuit = pex_context.top_circuit
        self.assertEqual(['sky130_gnd', 'S', 'G', 'D'], [net.name for net in circuit.each_net()])
        self.assertEqual(['D', 'G', 'S', 'sky130_gnd'], sorted(pin.name() for pin in circuit.each_pin()))
        self.assertIn("Ports named after labels in subcells: D, G, S "
                      "(label them in the top cell to name ports explicitly)", warnings)
        # NOTE: also on the shapes of the annotated layout, which the extraction finds the shapes of a net by
        self.assertTrue(any(not pex_context.shapes_of_net(gds_pair, 'D').is_empty()
                            for gds_pair in pex_context.extracted_layers))
        self.assertEqual({'D', 'G', 'S'}, {pin.net_name for pins in pex_context.pins_pb2_by_layer.values()
                                           for pin in pins})

    def test_pin_label_only_in_a_subcell_names_the_port_of_a_wire(self):
        # NOTE: a wire without devices, whose port the pin label makes later (see make_pins_of_pin_labels)
        pex_context, warnings = pattern_context(PDKName.IHP_SG13G2, 'label_only_in_child_cell')
        self.assertEqual(['inner'], [pin.name() for pin in pex_context.top_circuit.each_pin()])
        self.assertIn("Ports named after labels in subcells: inner "
                      "(label them in the top cell to name ports explicitly)", warnings)

    def test_net_of_labels_in_subcells_that_the_top_cell_joins_is_a_port_of_their_name(self):
        # NOTE: the VDD rails of 3 abutting standard cells, which KLayout leaves unnamed ($I1), as the top cell
        #       joins them, and without a pin, which its make_top_level_pins makes of named nets only
        lvsdb = pattern_lvsdb(PDKName.IHP_SG13G2, 'cut_abutting_std_cells')
        KLayoutExtractionContext.make_net_names_unique(lvsdb.netlist())
        klayout_net_names = KLayoutExtractionContext.name_nets_after_subcell_labels(
            lvsdb, labels_of_texts(KLayoutExtractionContext.label_texts_of_nets(lvsdb)))
        self.assertEqual({'VDD': '$I1'}, klayout_net_names)
        circuit = lvsdb.netlist().top_circuit()
        self.assertEqual(['VDD'], [circuit.pin_by_id(ref.pin_id()).name()
                                   for ref in circuit.net_by_name('VDD').each_pin()])

        _, warnings = pattern_context(PDKName.IHP_SG13G2, 'cut_abutting_std_cells')
        self.assertIn("Ports named after labels in subcells: VDD "
                      "(label them in the top cell to name ports explicitly)", warnings)

    def test_net_of_several_labels_in_subcells_is_named_after_all_of_them(self):
        # NOTE: the wire of the top cell between the pins a and b of the child cells, like KLayout names the net
        #       of several labels
        pex_context, warnings = pattern_context(PDKName.IHP_SG13G2, 'labels_in_child_cells')
        self.assertEqual(['a,b'], [pin.name() for pin in pex_context.top_circuit.each_pin()])
        self.assertEqual({'a,b': '$2'}, pex_context.klayout_net_names)
        self.assertIn("Ports named after labels in subcells: a,b "
                      "(label them in the top cell to name ports explicitly)", warnings)

    def test_labels_of_instances_of_a_cell_keep_their_paths(self):
        # NOTE: the cell of the nfet in 8 orientations, each with the label G
        pex_context, warnings = pattern_context(PDKName.SKY130A, 'nfet_li1_redux_orientations')
        self.assertEqual([f"${index}.G" for index in range(1, 9)],
                         sorted(pin.name() for pin in pex_context.top_circuit.each_pin() if '.' in pin.name()))
        self.assertFalse([w for w in warnings if 'labels in subcells' in w], warnings)

    def test_labels_of_subcells_name_the_ports_where_unique(self):
        # NOTE: the label MET4 is in one of the cells of the PDK only, the labels C0 and C1 in each of the 4 VPP caps
        pex_context, warnings = pattern_context(PDKName.SKY130A, 'cap_vpp_routing_across')
        pin_names = [pin.name() for pin in pex_context.top_circuit.each_pin()]
        self.assertIn('MET4', pin_names)
        self.assertEqual([f"${index}.{label}" for index in range(1, 5) for label in ('C0', 'C1')],
                         sorted(name for name in pin_names if '.' in name))
        self.assertIn("Ports named after labels in subcells: MET4 "
                      "(label them in the top cell to name ports explicitly)", warnings)

    def test_label_of_a_subcell_beside_a_net_of_its_name_keeps_its_path(self):
        # NOTE: regardless of case, as SPICE reads names
        pex_context, warnings = pattern_context(PDKName.SKY130A, 'nfet_li1_in_subcell', net_names={'sky130_gnd': 'd'})
        self.assertEqual(['$1.D', 'G', 'S', 'd'], sorted(net.name for net in pex_context.top_circuit.each_net()))
        self.assertIn("Ports named after labels in subcells: G, S "
                      "(label them in the top cell to name ports explicitly)", warnings)


@allure.parent_suite("Unit Tests")
@allure.tag("LVS", "LVSDB", "Net Names", "Schematic")
class SchematicNetNamesTest(unittest.TestCase):
    @staticmethod
    def netlist(net_names: Sequence[str], pin_net_names: Collection[str] = ()) -> kdb.Netlist:
        """
        :return: a netlist of a circuit TOP of the nets, of cluster IDs 1, 2, ..., with pins of those of pin_net_names
        """
        netlist = kdb.Netlist()
        circuit = kdb.Circuit()
        circuit.name = 'TOP'
        netlist.add(circuit)
        for cluster_id, name in enumerate(net_names, start=1):
            net = circuit.create_net(name)
            net.cluster_id = cluster_id
            if name in pin_net_names:
                circuit.connect_pin(circuit.create_pin(name), net)
        return netlist

    def test_only_nets_named_by_klayout_and_the_substrate_without_label_get_schematic_names(self):
        # NOTE: a decision table of what names a net: a label (also a text that is no pin), a pin,
        #       the LVS script (e.g. a global net), or nothing, so that KLayout names it. The substrate net is named
        #       by a label that KLayout named it after, else by the schematic, else by the LVS script
        #       (sub!, also of a label sub!), with or without its pin (e.g. of the bulks only). A label in a subcell
        #       (e.g. VNB of a standard cell) names it neither, nor collides with the schematic's name, also its own
        for nets, pin_net_names, labels_by_net_name, schematic_names, new_names, pin_names in (
                (['$4', '$5', '$6', 'sub!', 'A,B', 'vdd!'], {'$5', 'sub!', 'A,B', 'vdd!'},
                 {'$6': {'note'}, 'A,B': {'A', 'B'}}, ['net1', 'net2', 'net3', 'sub', 'x', 'vdd'],
                 ['net1', '$5', '$6', 'sub', 'A,B', 'vdd!'], ['$5', 'sub', 'A,B', 'vdd!']),
                (['$4', 'sub!'], set(), {}, ['net1', 'net2'], ['net1', 'net2'], []),
                (['$4', 'sub!'], {'sub!'}, {'sub!': {'sub!'}}, ['net1', 'net2'], ['net1', 'sub!'], ['sub!']),
                (['$4', 'VSS'], {'VSS'}, {'VSS': {'VSS'}}, ['net1', 'net2'], ['net1', 'VSS'], ['VSS']),
                (['$4', 'sub!'], {'sub!'}, {'sub!': {'VNB'}}, ['net1', 'vsub'], ['net1', 'vsub'], ['vsub']),
                (['$4', 'sub!'], {'sub!'}, {'sub!': {'VNB'}}, ['net1', 'VNB'], ['net1', 'VNB'], ['VNB'])):
            with self.subTest(nets=nets, labels_by_net_name=labels_by_net_name, schematic_names=schematic_names):
                netlist = self.netlist(nets, pin_net_names)
                circuit = netlist.circuit_by_name('TOP')
                schematic_net_names = dict(enumerate(schematic_names, start=1))
                warnings = KLayoutExtractionContext.name_nets_after_schematic(
                    circuit, schematic_net_names, labels_by_net_name, substrate_net_names=['sub!'])
                self.assertEqual([], warnings)
                self.assertEqual(new_names, [net.name for net in circuit.each_net()])
                self.assertEqual(pin_names, [pin.name() for pin in circuit.each_pin()])

    def test_only_label_of_name_of_lvs_script_in_top_cell_keeps_substrate_from_schematic_name(self):
        # NOTE: the substrate has the name of the LVS script (sub!) also with a label sub! in a subcell, which only
        #       the labels of the top cell of the original layout tell apart from one in the top cell. Without that
        #       layout (None), the LVS database has flattened the labels, so any label sub! names the substrate
        for top_cell_labels_by_net_name, new_name in (({}, 'vsub'), ({'sub!': {'sub!'}}, 'sub!'), (None, 'sub!')):
            with self.subTest(top_cell_labels_by_net_name=top_cell_labels_by_net_name):
                netlist = self.netlist(['$4', 'sub!'], {'sub!'})
                circuit = netlist.circuit_by_name('TOP')
                warnings = KLayoutExtractionContext.name_nets_after_schematic(
                    circuit, {1: 'net1', 2: 'vsub'}, {'sub!': {'sub!'}}, substrate_net_names=['sub!'],
                    top_cell_labels_by_net_name=top_cell_labels_by_net_name)
                self.assertEqual([], warnings)
                self.assertEqual(['net1', new_name], [net.name for net in circuit.each_net()])
                self.assertEqual([new_name], [pin.name() for pin in circuit.each_pin()])

    def test_a_collision_regardless_of_case_keeps_all_layout_names(self):
        # NOTE: with another net, with a label of another net, which is a port of its own (e.g. A of A,B),
        #       or with another renamed net, as SPICE reads names regardless of case
        for new_names, collision in ((['NET', 'Vdd'], 'vdd'),
                                     (['net', 'b'], 'b'),
                                     (['q', 'Q'], 'q')):
            with self.subTest(new_names=new_names):
                netlist = self.netlist(['$1', '$2', 'VDD', 'A,B'], pin_net_names={'VDD', 'A,B'})
                circuit = netlist.circuit_by_name('TOP')
                warnings = KLayoutExtractionContext.name_nets_after_schematic(
                    circuit, dict(enumerate(new_names, start=1)), {'VDD': {'VDD'}, 'A,B': {'A', 'B'}},
                    substrate_net_names=['sub!'])
                self.assertEqual([f"Schematic net names retained from layout: names would collide: {collision}"],
                                 warnings)
                self.assertEqual(['$1', '$2', 'VDD', 'A,B'], [net.name for net in circuit.each_net()])

    def test_a_collision_with_the_substrate_keeps_all_layout_names(self):
        # NOTE: the name of the substrate net and its port collide as the others, e.g. with the label X of an output,
        #       which the schematic names out, and calls its substrate x. The name the LVS script gives the substrate
        #       (sub!), by which substrate_net_name finds it, is no other net's, also when the schematic renames the
        #       substrate, or a label names it (VSS), as the capacitances to the substrate went to that net otherwise
        for nets, pin_net_names, labels_by_net_name, schematic_net_names, collision in (
                (['$1', 'sub!', 'X'], {'sub!', 'X'}, {'X': {'X'}}, ['net1', 'x', 'out'], 'x'),
                (['$1', 'sub!'], {'sub!'}, {}, ['sub!', 'substrate'], 'sub!'),
                (['$1', 'sub!'], {'sub!'}, {}, ['SUB!', 'substrate'], 'sub!'),
                (['$1', 'VSS'], {'VSS'}, {'VSS': {'VSS'}}, ['sub!', 'VSS'], 'sub!')):
            with self.subTest(nets=nets, schematic_net_names=schematic_net_names):
                netlist = self.netlist(nets, pin_net_names)
                circuit = netlist.circuit_by_name('TOP')
                warnings = KLayoutExtractionContext.name_nets_after_schematic(
                    circuit, dict(enumerate(schematic_net_names, start=1)), labels_by_net_name,
                    substrate_net_names=['sub!'])
                self.assertEqual([f"Schematic net names retained from layout: names would collide: {collision}"],
                                 warnings)
                self.assertEqual(nets, [net.name for net in circuit.each_net()])
                self.assertEqual([name for name in nets if name in pin_net_names],
                                 [pin.name() for pin in circuit.each_pin()])

    def test_the_extraction_has_the_schematic_names_of_unlabeled_nets(self):
        # NOTE: the annotated layout has the names, which the engines identify the nets by (#211 §10)
        gds_path = PDKTestConfig(PDKName.IHP_SG13G2).gds_path('sg13g2_a21o_1', 'sg13g2_a21o_1.gds.gz')
        lvsdb = kdb.LayoutVsSchematic()
        lvsdb.read(lvsdb_fixture_path(str(PDKName.IHP_SG13G2), gds_path))
        tech = TechInfo.from_json(PDK.IHP_SG13G2.config.tech_pb_json_path, dielectric_filter=None)
        schematic = SpiceReader().read(gds_path.replace('.gds.gz', '.spice'))
        with mock.patch('kpex.klayout.lvsdb_extractor.warning') as warning:
            context = KLayoutExtractionContext.prepare_extraction(top_cell='sg13g2_a21o_1', lvsdb=lvsdb, tech=tech,
                                                                  blackbox_devices=True, schematic=schematic)
        self.assertEqual([], warning.call_args_list)
        self.assertEqual(8, len(context.schematic_names.device_names))
        self.assertEqual(['X', 'A1', 'A2', 'B1', 'VDD', 'VSS'], context.schematic_names.port_names)
        expected = {'A1', 'A2', 'B1', 'VDD', 'VSS', 'X', 'net1', 'net2', 'net3'}
        self.assertEqual(expected, {net.name for net in context.top_circuit.each_net()})
        self.assertEqual({'A1', 'A2', 'B1', 'VDD', 'VSS', 'X'}, {pin.name() for pin in context.top_circuit.each_pin()})
        shape_net_names: Set[str] = set()
        for layer_index in context.annotated_layout.layer_indexes():
            shapes = context.annotated_top_cell.begin_shapes_rec(layer_index)
            while not shapes.at_end():
                shape_net_names.add(shapes.shape().property('net'))
                shapes.next()
        self.assertEqual(expected, shape_net_names - {None})

    def test_a_schematic_without_unambiguous_top_circuit_gives_no_port_order(self):
        # NOTE: neither circuit is named after the top cell, and neither instantiates the other
        gds_path = PDKTestConfig(PDKName.IHP_SG13G2).gds_path('sg13g2_a21o_1', 'sg13g2_a21o_1.gds.gz')
        lvsdb = kdb.LayoutVsSchematic()
        lvsdb.read(lvsdb_fixture_path(str(PDKName.IHP_SG13G2), gds_path))
        tech = TechInfo.from_json(PDK.IHP_SG13G2.config.tech_pb_json_path, dielectric_filter=None)
        schematic = SpiceReader().parse('.subckt left X A1\n.ends\n.subckt right A1 X\n.ends\n')
        with mock.patch('kpex.klayout.lvsdb_extractor.warning') as warning:
            context = KLayoutExtractionContext.prepare_extraction(top_cell='sg13g2_a21o_1', lvsdb=lvsdb, tech=tech,
                                                                  blackbox_devices=True, schematic=schematic)
        self.assertEqual([], context.schematic_names.port_names)
        self.assertIn('No unambiguous schematic circuit for sg13g2_a21o_1. Sorting extracted ports by name',
                      [call.args[0] for call in warning.call_args_list])


@allure.parent_suite("Unit Tests")
@allure.tag("LVS", "LVSDB", "Pins")
class PinsTest(unittest.TestCase):
    def test_top_labels_keep_internal_net_names_without_ports(self):
        context, warnings = pattern_context(PDKName.SKY130A, 'cap_vpp_routing_across', port_labels='auto')
        pins = {pin.name() for pin in context.top_circuit.each_pin()}
        self.assertEqual({f"X{index}" for index in range(1, 12)} | {'sky130_gnd'}, pins)
        self.assertIsNotNone(context.top_circuit.net_by_name('MET4'))
        self.assertFalse([message for message in warnings if 'Ports named after labels in subcells' in message])

    def test_original_layout_dbu_can_differ_from_lvs_database(self):
        context, _ = pattern_context(PDKName.IHP_SG13G2, 'internal_child_labels',
                                     port_labels='auto', source_dbu=0.0005)
        self.assertEqual(['outer'], [pin.name() for pin in context.top_circuit.each_pin()])

    def test_top_policy_requires_original_layout(self):
        with self.assertRaisesRegex(LVSDBError, 'needs the original layout'):
            KLayoutExtractionContext.prepare_extraction(pattern_lvsdb(PDKName.IHP_SG13G2, 'internal_child_label'),
                                                          'internal_child_label', None, False, port_labels='top')

    def test_the_pins_of_a_pin_layer_with_several_lvs_layers(self):
        # NOTE: e.g. gf180mcuD, which has no pin layers (the pins are labels on the drawn layers),
        #       and splits Metal4 into the bottom plates of the MIM caps and the rest
        tech = tech_pb2.Technology(name='test')
        tech.layers.add(name='Metal4',
                        drw_gds_pair=tech_pb2.GDSPair(layer=46, datatype=0),
                        pin_gds_pair=tech_pb2.GDSPair(layer=46, datatype=0))

        def extracted_layer(lvs_layer_name: str, box: kdb.Box, net_name: str) -> KLayoutExtractedLayerInfo:
            region = kdb.Region()
            region.insert(kdb.PolygonWithProperties(kdb.Polygon(box), {'net': net_name}))
            return KLayoutExtractedLayerInfo(index=0, lvs_layer_name=lvs_layer_name, gds_pair=(46, 0), region=region)

        source_layers = [extracted_layer('metal4_n_cap', kdb.Box(0, 0, 100, 100), 'BOT'),
                         extracted_layer('metal4_cap', kdb.Box(100, 0, 300, 100), 'BOT'),
                         extracted_layer('metal4_n_cap', kdb.Box(400, 0, 500, 100), 'OTHER')]
        pex_context = KLayoutExtractionContext(
            lvsdb=None, tech=TechInfo(tech=tech, dielectric_filter=None), dbu=0.001,
            layer_index_map={}, lvsdb_regions={}, cell_mapping=None,
            annotated_top_cell=None, annotated_layout=None,
            extracted_layers={(46, 0): KLayoutMergedExtractedLayerInfo(source_layers=source_layers, gds_pair=(46, 0))},
            unnamed_layers=[], unmodeled_layers=[], blackbox_devices=False
        )

        pins = pex_context.pins_of_layer((46, 0))

        self.assertEqual([('BOT', kdb.Box(0, 0, 100, 100)), ('BOT', kdb.Box(100, 0, 300, 100)),
                          ('OTHER', kdb.Box(400, 0, 500, 100))],
                         sorted((p.property('net'), p.bbox()) for p in pins.each()))


def lvsdb_context(cell_name: str, tech_name: str) -> KLayoutExtractionContext:
    """
    The extraction context of the LVS database of the cell in testdata/klayout/lvs, with the tech info of the PDK
    """
    repo_dir = os.path.realpath(os.path.join(__file__, '..', '..', '..'))
    lvsdb = kdb.LayoutVsSchematic()
    lvsdb.read(os.path.join(repo_dir, 'testdata', 'klayout', 'lvs', f"{cell_name}.lvsdb.gz"))
    tech = TechInfo(tech=TechInfo.parse_tech_def(jsonpb_path=os.path.join(
                        repo_dir, 'kpex_protobuf', f"{tech_name}_tech.pb.json")),
                    dielectric_filter=None)

    with mock.patch('kpex.klayout.lvsdb_extractor.warning'):
        return KLayoutExtractionContext.prepare_extraction(top_cell=cell_name,
                                                           lvsdb=lvsdb,
                                                           tech=tech,
                                                           blackbox_devices=False)


def nfet_li1_redux_orientations_context() -> KLayoutExtractionContext:
    """
    The nfet of nfet_li1_redux in the 8 orientations (r0 to m135), whose devices share one abstract
    """
    return lvsdb_context('nfet_li1_redux_orientations', 'sky130A')


@allure.parent_suite("Unit Tests")
@allure.tag("LVS", "LVSDB", "Devices")
class TerminalShapesTest(unittest.TestCase):
    def test_terminal_shapes_of_a_device_abstract_in_each_orientation(self):
        # NOTE: the devices share one abstract, so the shapes of its terminals are taken once and moved to each
        pex_context = nfet_li1_redux_orientations_context()

        devices = list(pex_context.top_circuit.each_device())
        self.assertEqual(set(range(8)), {d.trans.rot() for d in devices})
        for d in devices:
            terminals_with_shapes = set()
            for td in d.device_class().terminal_definitions():
                for nt in d.net_for_terminal(td.id()).each_terminal():
                    if nt.device().id() != d.id() or nt.terminal_id() != td.id():
                        continue
                    expected = pex_context.lvsdb.shapes_of_terminal(nt)
                    shapes = pex_context.shapes_of_terminal(d, nt)
                    self.assertEqual(sorted(expected.keys()), sorted(shapes.keys()))
                    for idx, region in expected.items():
                        self.assertTrue((region ^ shapes[idx]).is_empty(),
                                        f"device {d.expanded_name()} ({d.trans}), terminal {td.name}")
                        if not region.is_empty():
                            terminals_with_shapes.add(td.name)
            self.assertEqual({'S', 'G', 'D'}, terminals_with_shapes)  # NOTE: the bulk B has no shapes of its own
        self.assertEqual(4, len(pex_context.terminal_shapes_by_abstract))  # S, G, D, B of the one abstract


@allure.parent_suite("Unit Tests")
@allure.tag("LVS", "LVSDB", "Devices")
class TerminalOnNetTest(unittest.TestCase):
    def test_terminal_uses_one_conductor_of_its_net(self):
        # The layout has a much larger plate of another net under every candidate.
        context, _ = pattern_context(PDKName.SKY130A, 'overlap_plates_100um_x_100um_li1_m1')
        for name, box in [('li_con', kdb.Box(0, 0, 10, 8)), ('met1_con', kdb.Box(20, 0, 30, 16))]:
            index = context.layer_index_map[context.lvsdb.layer_index(name)]
            context.annotated_top_cell.shapes(index).insert(box).set_property('net', 'A')

        # Equal overlaps choose the lower layer. One extra column changes the winner.
        # A single square of overlap beats even a longer abutting edge on the other layer.
        # Without overlap, compare only strips one grid unit wide, in the same layer order.
        for terminal, layer, contact in [
            (kdb.Box(6, 1, 24, 7), 'li_con', kdb.Box(6, 1, 10, 7)),
            (kdb.Box(7, 1, 24, 7), 'met1_con', kdb.Box(20, 1, 24, 7)),
            (kdb.Box(9, 7, 20, 16), 'li_con', kdb.Box(9, 7, 10, 8)),
            (kdb.Box(10, 1, 20, 7), 'li_con', kdb.Box(9, 0, 10, 8)),
            (kdb.Box(10, 1, 20, 8), 'met1_con', kdb.Box(20, 0, 21, 9)),
        ]:
            with self.subTest(terminal=terminal):
                pair, region = context.terminal_region_on_net(kdb.Region(terminal), 'A')
                self.assertEqual(context.tech.gds_pair_for_computed_layer_name[layer], pair)
                self.assertTrue((region ^ kdb.Region(contact)).is_empty(), str(region))

        # A one-unit gap gives no area. A pin without metal cannot carry a terminal either.
        self.assertIsNone(context.terminal_region_on_net(kdb.Region(kdb.Box(11, 1, 19, 7)), 'A'))
        context.tech.computed_layer_info_by_name['li_con'].kind = tech_pb2.ComputedLayerInfo.Kind.KIND_PIN
        self.assertIsNone(context.terminal_region_on_net(kdb.Region(kdb.Box(2, 2, 8, 6)), 'A'))

    def test_terminal_abutting_a_conductor_of_its_net_is_on_it(self):
        # The ports of an IHP inductor are within its marker (IND), where the LVS deck leaves out the TopMetal2
        # of the winding, and abut their TopMetal2 leads outside it, which LVS joins to them by IND.pin over both,
        # so they are on the ends of the leads, rather than without a node in the resistance network (#351)
        pex_context = lvsdb_context('inductor2_w2u_d15u48_1_turn', 'ihp-sg13g2')
        inductor, = pex_context.devices_by_name.values()
        self.assertEqual({'inductor_1': ['TopMetal2'], 'inductor_2': ['TopMetal2'], 'inductor_sub': ['PWell']},
                         {t.name: [r.layer.canonical_layer_name for r in t.region_by_layer]
                          for t in inductor.terminals})


@allure.parent_suite("Unit Tests")
@allure.tag("LVS", "LVSDB", "Devices")
class DeviceTerminalRegionsTest(unittest.TestCase):
    def test_terminal_is_on_its_layer_unless_the_tech_info_or_blackbox_leaves_that_out(self):
        # NOTE: a decision table of what decides where a terminal is, the kind of its LVS layer in the tech info, if
        #       it names the layer, and --blackbox: it leaves out the layers of device resistors and capacitors only,
        #       so a terminal there is on a conductor of its net, as on a layer that the tech info doesn't name, and
        #       on its own layer otherwise, also on one within a device model or a capacitor plate. No PDK has
        #       layers of device resistors or capacitors, so their kinds are given to li_con for the test
        Kind = tech_pb2.ComputedLayerInfo.Kind
        shapes = kdb.Region(kdb.Box(0, 0, 10, 10))
        contact = ((1, 2), kdb.Region(kdb.Box(0, 0, 1, 10)))
        for name, kind, blackbox, on_net in [
            ('li_con', Kind.KIND_REGULAR, True, False),
            ('li_con', Kind.KIND_DEVICE_INTERNAL, True, False),
            ('li_con', Kind.KIND_DEVICE_CAPACITOR_PLATE, True, False),
            ('li_con', Kind.KIND_DEVICE_RESISTOR, False, False),
            ('li_con', Kind.KIND_DEVICE_RESISTOR, True, True),
            ('li_con', Kind.KIND_DEVICE_CAPACITOR, False, False),
            ('li_con', Kind.KIND_DEVICE_CAPACITOR, True, True),
            ('unnamed', None, False, True),
            ('unnamed', None, True, True),
        ]:
            with self.subTest(name=name, kind=kind, blackbox=blackbox):
                tech = pdk_tech_info(PDKName.SKY130A)
                if kind is not None:
                    tech.computed_layer_info_by_name[name].kind = kind
                regions, unconnected = device_terminal_regions([(name, shapes)], lambda _: contact, tech, blackbox)
                self.assertEqual([], unconnected)
                (gds_pair, region), = regions
                self.assertEqual(contact[0] if on_net else tech.gds_pair_for_computed_layer_name[name], gds_pair)
                self.assertTrue((region ^ (contact[1] if on_net else shapes)).is_empty(), str(region))

    def test_terminal_off_its_net_is_on_no_layer(self):
        # NOTE: the shapes of a terminal on a layer that the tech info doesn't name which neither overlap nor abut a
        #       conductor of its net give no region, rather than one on their own layer, in the order of the layers
        tech = pdk_tech_info(PDKName.SKY130A)
        shapes = kdb.Region(kdb.Box(0, 0, 10, 10))
        regions, unconnected = device_terminal_regions(
            [('unnamed_1', shapes), ('poly_con', shapes), ('unnamed_2', shapes)], lambda _: None, tech, False)
        self.assertEqual(['unnamed_1', 'unnamed_2'], unconnected)
        self.assertEqual([tech.gds_pair_for_computed_layer_name['poly_con']], [gds_pair for gds_pair, _ in regions])

    def test_terminal_on_unnamed_layer_ignores_the_gds_pair_of_the_lvs_database(self):
        # NOTE: the ports of the IHP inductor are on an LVS layer that the tech info doesn't name, so they are on the
        #       TopMetal2 of their leads (see test_terminal_abutting_a_conductor_of_its_net_is_on_it), also where the
        #       LVS database has a GDS pair for that layer, which the extraction geometry doesn't record, so that a
        #       replay of a saved input puts them there too (#975): that of TopMetal1, which their net lacks there,
        #       and one that the tech info lacks, whose canonical layer name a preparation failed to find (KeyError)
        repo_dir = os.path.realpath(os.path.join(__file__, '..', '..', '..'))
        tech = TechInfo(tech=TechInfo.parse_tech_def(jsonpb_path=os.path.join(
                            repo_dir, 'kpex_protobuf', 'ihp-sg13g2_tech.pb.json')),
                        dielectric_filter=None)
        self.assertNotIn('ind2_ports', tech.computed_layer_info_by_name)
        unknown = (max(layer for layer, _ in tech.canonical_layer_name_by_gds_pair) + 1, 0)
        for gds_pair in (tech.gds_pair_for_computed_layer_name['topmetal1_con'], unknown):
            with self.subTest(gds_pair=gds_pair):
                lvsdb = kdb.LayoutVsSchematic()
                lvsdb.read(os.path.join(repo_dir, 'testdata', 'klayout', 'lvs',
                                        'inductor2_w2u_d15u48_1_turn.lvsdb.gz'))
                ports, = [index for index in lvsdb.layer_indexes() if lvsdb.layer_name(index) == 'ind2_ports']
                lvsdb.internal_layout().set_info(ports, kdb.LayerInfo(*gds_pair))
                with mock.patch('kpex.klayout.lvsdb_extractor.warning'):
                    pex_context = KLayoutExtractionContext.prepare_extraction(
                        top_cell='inductor2_w2u_d15u48_1_turn', lvsdb=lvsdb, tech=tech, blackbox_devices=False)
                inductor, = pex_context.devices_by_name.values()
                self.assertEqual({'inductor_1': ['TopMetal2'], 'inductor_2': ['TopMetal2'], 'inductor_sub': ['PWell']},
                                 {t.name: [r.layer.canonical_layer_name for r in t.region_by_layer]
                                  for t in inductor.terminals})


@allure.parent_suite("Unit Tests")
@allure.tag("LVS", "LVSDB")
class ShapesOfLVSLayersTest(unittest.TestCase):
    def test_shapes_of_some_of_the_lvs_layers_of_a_gds_pair(self):
        # NOTE: e.g. sky130A met3, split into the bottom plates of the MIM caps (met3_cap) and the rest (met3_ncap),
        #       which are layers of the process stack of their own
        def extracted_layer(lvs_layer_name: LVSLayerName,
                            boxes_by_net: Dict[NetName, List[kdb.Box]]) -> KLayoutExtractedLayerInfo:
            region = kdb.Region()
            for net_name, boxes in boxes_by_net.items():
                for box in boxes:
                    region.insert(kdb.PolygonWithProperties(kdb.Polygon(box), {'net': net_name}))
            return KLayoutExtractedLayerInfo(index=0, lvs_layer_name=lvs_layer_name, gds_pair=(70, 20), region=region)

        source_layers = [extracted_layer('met3_ncap', {'A': [kdb.Box(0, 0, 100, 100)], 'B': [kdb.Box(200, 0, 300, 100)]}),
                         extracted_layer('met3_cap', {'A': [kdb.Box(400, 0, 500, 100)]})]
        pex_context = KLayoutExtractionContext(
            lvsdb=None, tech=TechInfo(tech=tech_pb2.Technology(name='test'), dielectric_filter=None), dbu=0.001,
            layer_index_map={}, lvsdb_regions={}, cell_mapping=None,
            annotated_top_cell=None, annotated_layout=None,
            extracted_layers={(70, 20): KLayoutMergedExtractedLayerInfo(source_layers=source_layers, gds_pair=(70, 20))},
            unnamed_layers=[], unmodeled_layers=[], blackbox_devices=False
        )

        def boxes(region: kdb.Region) -> List[kdb.Box]:
            return [p.bbox() for p in region.each()]

        self.assertEqual([kdb.Box(0, 0, 100, 100), kdb.Box(400, 0, 500, 100)],
                         boxes(pex_context.shapes_of_net((70, 20), 'A')))
        self.assertEqual([kdb.Box(400, 0, 500, 100)],
                         boxes(pex_context.shapes_of_net((70, 20), 'A', lvs_layer_names=['met3_cap'])))
        self.assertEqual([], boxes(pex_context.shapes_of_net((70, 20), 'B', lvs_layer_names=['met3_cap'])))
        self.assertIsNone(pex_context.shapes_of_net((70, 20), 'A', lvs_layer_names=['met4_cap']))
        self.assertEqual([('A', kdb.Box(0, 0, 100, 100)), ('B', kdb.Box(200, 0, 300, 100))],
                         [(p.property('net'), p.bbox())
                          for p in pex_context.shapes_of_layer((70, 20), lvs_layer_names=['met3_ncap']).each()])
        self.assertEqual(3, pex_context.shapes_of_layer((70, 20)).count())


def terminal_kinds(pdk: PDKName, design: Tuple[str, str], blackbox: bool = False) -> Dict[Tuple[str, str], Set[int]]:
    """
    :return: the kinds of the terminals of the devices, by device class and terminal name
    """
    with mock.patch('kpex.klayout.lvsdb_extractor.warning'):
        context = prepared(pdk, design, blackbox=blackbox)
    kinds: Dict[Tuple[str, str], Set[int]] = defaultdict(set)
    for device in context.devices_by_name.values():
        for terminal in device.terminals:
            kinds[(device.device_class_name, terminal.name)].add(terminal.kind)
    return kinds


@allure.parent_suite("Unit Tests")
@allure.tag("LVS", "LVSDB", "Devices")
class MOSFETGateTest(unittest.TestCase):
    def test_gates_of_mosfets_alone_are_mosfet_gates(self):
        # NOTE: the device class doesn't tell a MOSFET gate (see is_mosfet_gate): the sky130A LVS deck extracts some VPP
        #       capacitors and the RF inductors as MOS4, whose terminals G are on metal, and varactors as capacitors,
        #       whose terminals A are on the poly. Only the gates of MOSFETs are on the gate poly, of each PDK
        gate = device_pb2.Device.Terminal.KIND_MOSFET_GATE
        for pdk, design, gates, others in [
            (PDKName.SKY130A, ('inv', 'inv.gds.gz'),
             {('sky130_fd_pr__nfet_01v8_lvt', 'G'), ('sky130_fd_pr__pfet_01v8_lvt', 'G')},
             {('sky130_fd_pr__nfet_01v8_lvt', 'S'), ('sky130_fd_pr__pfet_01v8_lvt', 'B')}),
            (PDKName.SKY130A, ('cap_vpp_11p5x11p7_l1m1m2m3m4_shieldm5', 'cap_vpp_11p5x11p7_l1m1m2m3m4_shieldm5.gds.gz'),
             set(), {('sky130_fd_pr__cap_vpp_11p5x11p7_l1m1m2m3m4_shieldm5', 'G')}),
            (PDKName.SKY130A, ('test_patterns', 'rf_inductors_03_90_05_125_05_220.gds.gz'),
             set(), {('sky130_fd_pr__rf_ind_03_90', 'G'), ('sky130_fd_pr__rf_ind_05_220', 'G')}),
            (PDKName.SKY130A, ('varactor_hierarchy', 'sky130_cap_var_lvt.gds.gz'),
             set(), {('sky130_fd_pr__cap_var_lvt', 'A')}),
            (PDKName.IHP_SG13G2, ('sg13g2_a21o_1', 'sg13g2_a21o_1.gds.gz'),
             {('sg13_lv_nmos', 'G'), ('sg13_lv_pmos', 'G')}, {('sg13_lv_nmos', 'D')}),
            (PDKName.GF180MCUD, ('test_patterns', 'nfet_10v0_asym_pair_m1.gds.gz'),
             {('nfet_10v0_asym', 'G')}, {('nfet_10v0_asym', 'S')}),
        ]:
            with self.subTest(design=design[-1]):
                kinds = terminal_kinds(pdk, design)
                self.assertLessEqual(gates | others, kinds.keys())
                self.assertEqual(gates, {key for key, values in kinds.items() if gate in values})
                self.assertTrue(all(values == {gate} for key, values in kinds.items() if key in gates))


# NOTE: the device classes of the MIM capacitors, with their plates, and those of capacitors that are none
@allure.parent_suite("Unit Tests")
@allure.tag("LVS", "LVSDB", "Devices")
@pytest.mark.parametrize('blackbox', [False, True])
@pytest.mark.parametrize('pdk, design, plates, others', [
    pytest.param(PDKName.SKY130A, ('cap_mim_m3_w18p9_l5p1', 'cap_mim_m3_w18p9_l5p1.gds.gz'),
                 {('sky130_fd_pr__model__cap_mim', 'A'), ('sky130_fd_pr__model__cap_mim', 'B')}, set(), id='sky130A'),
    # NOTE: the fingers of this MOM capacitor are on layers of capacitor plates, too, but none on one of a MIM plate
    pytest.param(PDKName.SKY130A, ('test_patterns', 'cap_vpp_04p4x04p6_l1m1m2_noshield_m2_wire.gds.gz'), set(),
                 {('sky130_fd_pr__cap_vpp_04p4x04p6_l1m1m2_noshield', 'A'),
                  ('sky130_fd_pr__cap_vpp_04p4x04p6_l1m1m2_noshield', 'B')}, id='sky130A VPP'),
    pytest.param(PDKName.SKY130A, ('varactor_hierarchy', 'sky130_cap_var_lvt.gds.gz'), set(),
                 {('sky130_fd_pr__cap_var_lvt', 'A'), ('sky130_fd_pr__cap_var_lvt', 'B')}, id='sky130A varactor'),
    pytest.param(PDKName.IHP_SG13G2, ('test_patterns', 'cap_cmim_20um_x_20um_over_m4_wire.gds.gz'),
                 {('cap_cmim', 'mim_top'), ('cap_cmim', 'mim_btm')}, set(), id='sg13g2 cmim'),
    # NOTE: its third terminal is the substrate
    pytest.param(PDKName.IHP_SG13G2, ('test_patterns', 'cap_rfcmim_w7u_l7u_over_m4_wire.gds.gz'),
                 {('rfcmim', 'mim_top'), ('rfcmim', 'mim_btm')}, {('rfcmim', 'mim_sub')}, id='sg13g2 rfcmim'),
    pytest.param(PDKName.IHP_SG13G2, ('test_patterns', 'cap_cmomi_w5u_l5u_m4_m5_none.gds.gz'), set(),
                 {('cap_cmomi', 'mim_top'), ('cap_cmomi', 'mim_btm')}, id='sg13g2 MOM'),
    pytest.param(PDKName.GF180MCUD, ('test_patterns', 'cap_mim_m4m5.gds.gz'),
                 {('cap_mim_2f0fF', 'A'), ('cap_mim_2f0fF', 'B')}, set(), id='gf180mcuD'),
])
def test_plates_of_mim_capacitors(pdk: PDKName, design: Tuple[str, str], plates: Set[Tuple[str, str]],
                                  others: Set[Tuple[str, str]], blackbox: bool):
    plate = device_pb2.Device.Terminal.KIND_MIM_CAPACITOR_PLATE
    kinds = terminal_kinds(pdk, design, blackbox)
    assert plates | others <= kinds.keys()
    assert {key: values for key, values in kinds.items() if plate in values} == {key: {plate} for key in plates}


# NOTE: by the layers of both plates, those of the MIM capacitors and of the fingers of a VPP capacitor. A plate whose
#       opposite is unconnected, one with a shape on a layer of another kind, and an unknown layer are none
@allure.parent_suite("Unit Tests")
@allure.tag("LVS", "Devices", "Tech")
@pytest.mark.parametrize('layers, opposite_layers, expected', [
    (['capm'], ['met3_cap'], True),
    (['met3_cap'], ['capm'], True),
    (['capm2'], ['met4_cap'], True),
    (['met2_vpp'], ['met2_vpp'], False),
    (['met3_cap'], ['met4_cap'], False),
    (['capm'], [], False),
    ([], ['capm'], False),
    (['met3_cap', 'met3_con'], ['capm'], False),
    (['met3_cap'], ['capm', 'met4_cap'], False),
    (['capm'], ['no such layer'], False),
])
def test_layers_of_a_mim_capacitor_plate(layers: List[str], opposite_layers: List[str], expected: bool):
    tech = TechInfo.from_json(PDK.SKY130A.config.tech_pb_json_path, dielectric_filter=None)
    assert is_mim_capacitor_plate(layers, opposite_layers, tech) is expected


@allure.parent_suite("Unit Tests")
@allure.tag("LVS", "LVSDB")
class MOSChannelsTest(unittest.TestCase):
    def test_channels_are_the_gates_of_the_transistors(self):
        # NOTE: the capacitances of the channels are the transistor models' (#290)
        pex_context = nfet_li1_redux_orientations_context()
        channels = pex_context.mos_channels
        self.assertEqual(8, channels.count())
        self.assertAlmostEqual(sum(d.parameter('W') * d.parameter('L') for d in pex_context.top_circuit.each_device()),
                               channels.area() * pex_context.dbu ** 2, places=6)


@allure.parent_suite("Unit Tests")
@allure.tag("LVS", "LVSDB")
def test_net_polygons_are_those_of_the_layout_in_its_order():
    # NOTE: shapes of each type, of the cell itself and of a rotated instance, and a text, which has no polygon.
    #       Overlapping shapes of a net stay apart, and the property of the net goes beside the polygon, not on it
    layout = kdb.Layout()
    layer = layout.layer(1, 0)
    top, cell = layout.create_cell('top'), layout.create_cell('cell')
    top.shapes(layer).insert(kdb.BoxWithProperties(kdb.Box(0, 0, 10, 20), {'net': 'A'}))
    top.shapes(layer).insert(kdb.BoxWithProperties(kdb.Box(5, 0, 15, 20), {'net': 'A'}))
    top.shapes(layer).insert(kdb.TextWithProperties(kdb.Text('A', 5, 5), {'net': 'A'}))
    top.shapes(layer).insert(kdb.PathWithProperties(kdb.Path([kdb.Point(100, 0), kdb.Point(100, 50)], 10),
                                                    {'net': 'B'}))
    triangle = kdb.Polygon([kdb.Point(0, 0), kdb.Point(0, 30), kdb.Point(30, 0)])
    cell.shapes(layer).insert(kdb.PolygonWithProperties(triangle, {'net': 'C'}))
    placement = kdb.Trans(kdb.Trans.R90, 200, 0)
    top.insert(kdb.CellInstArray(cell.cell_index(), placement))
    region = kdb.Region(top.begin_shapes_rec(layer))
    region.enable_properties()
    found = list(net_polygons(region))
    assert sorted((net_name, str(polygon)) for net_name, polygon in found) == sorted([
        ('A', str(kdb.Polygon(kdb.Box(0, 0, 10, 20)))), ('A', str(kdb.Polygon(kdb.Box(5, 0, 15, 20)))),
        ('B', str(kdb.Polygon(kdb.Box(95, 0, 105, 50)))), ('C', str(triangle.transformed(placement)))])
    assert not any(isinstance(polygon, kdb.PolygonWithProperties) for _, polygon in found)
    iterator, order = top.begin_shapes_rec(layer), []
    while not iterator.at_end():
        if not iterator.shape().is_text():
            order.append(str(iterator.trans() * iterator.shape().polygon))
        iterator.next()
    assert [str(polygon) for _, polygon in found] == order


def labeled_wires(path: Path, dbu: float, labels_in_top_cell: Sequence[Tuple[float, float]] = ()) -> kdb.Layout:
    """
    :param labels_in_top_cell: the positions of further ones in µm
    :return: a cell with a labeled wire, three times in the top cell, which joins them,
             with labels beside the wires and on another layer
    """
    layout = kdb.Layout()
    layout.dbu = dbu
    top, wire = layout.create_cell('TOP'), layout.create_cell('WIRE')
    top.insert(kdb.DCellInstArray(wire, kdb.DTrans(1.0, 2.0), kdb.DVector(5, 0), kdb.DVector(), 3, 1))
    top.shapes(layout.layer(1, 0)).insert(kdb.DBox(1, 1.5, 14, 2))
    wire.shapes(layout.layer(1, 0)).insert(kdb.DBox(0, 0, 3, 1))
    for layer, x in (((1, 1), 0.5), ((1, 1), 4.0), ((2, 1), 0.5)):
        wire.shapes(layout.layer(*layer)).insert(kdb.DText('LABEL', kdb.DTrans(x, 0.5)))
    for x, y in labels_in_top_cell:
        top.shapes(layout.layer(1, 1)).insert(kdb.DText('LABEL', kdb.DTrans(x, y)))
    write_gds_with_names(layout, path, {'LABEL': b'\xb5'})
    read = kdb.Layout()
    read.read(str(path))
    return read


def lvsdb_of_wires(layout: kdb.Layout, path: Path) -> kdb.LayoutToNetlist:
    """
    :return: the nets of the metal and its labels, as read from the file, which has only the labels on nets
    """
    extraction = kdb.LayoutToNetlist(kdb.RecursiveShapeIterator(layout, layout.top_cell(), []))
    metal = extraction.make_layer(layout.layer(1, 0), 'metal')
    extraction.connect(metal)
    extraction.connect(metal, extraction.make_text_layer(layout.layer(1, 1), 'metal_label'))
    extraction.extract_netlist()
    extraction.write(str(path))
    lvsdb = kdb.LayoutToNetlist()
    lvsdb.read(str(path))
    return lvsdb


@allure.parent_suite("Unit Tests")
@allure.tag("LVS", "LVSDB", "Encoding")
@pytest.mark.parametrize('source_dbu, place', [
    (None, '1.5,2.5 µm and 2 more positions in the cell TOP or one below it'),
    (0.001, '0.5,0.5 µm in the cell WIRE'),
    # NOTE: as an LVS script can have a database unit of its own
    (0.005, '0.5,0.5 µm in the cell WIRE'),
])
def test_label_that_is_not_utf8_is_named_once_for_all_instances(tmp_path: Path, source_dbu: Optional[float],
                                                                place: str):
    lvsdb = lvsdb_of_wires(labeled_wires(tmp_path / 'lvs.gds', dbu=0.001), tmp_path / 'wires.l2n')
    source = labeled_wires(tmp_path / 'source.gds', source_dbu) if source_dbu is not None else None
    with pytest.raises(LVSDBError) as exc_info:
        check_labels_are_utf8(lvsdb, source.top_cell() if source is not None else None)
    assert str(exc_info.value) == rf"""Labels on nets have to be UTF-8, but these aren't:
  - '\xb5' on layer 1/1 at {place}"""


@allure.parent_suite("Unit Tests")
@allure.tag("LVS", "LVSDB", "Encoding")
def test_same_labels_that_are_not_utf8_at_the_same_position_are_named_with_each_cell(tmp_path: Path):
    # NOTE: the top cell repeats the label of the second instance, and has another one on the wire that joins them
    layout = labeled_wires(tmp_path / 'chip.gds', dbu=0.001, labels_in_top_cell=[(6.5, 2.5), (10, 1.75)])
    with pytest.raises(LVSDBError) as exc_info:
        check_labels_are_utf8(lvsdb_of_wires(layout, tmp_path / 'wires.l2n'), layout.top_cell())
    assert str(exc_info.value) == r"""Labels on nets have to be UTF-8, but these aren't:
  - '\xb5' on layer 1/1 at 6.5,2.5 µm and 1 more position in the cell TOP
  - '\xb5' on layer 1/1 at 0.5,0.5 µm in the cell WIRE"""
