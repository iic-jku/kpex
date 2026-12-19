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

import math
from pathlib import Path
import tempfile
from typing import *
import unittest

import allure
import klayout.db as kdb
import klayout.rdb as rdb

from kpex.rcx25.extraction_reporter import ExtractionReporter
from kpex_protobuf.kpex.geometry.shapes_pb2 import Box, Point
from kpex_protobuf.kpex.layout.location_pb2 import Location
from kpex_protobuf.kpex.r.r_network_pb2 import RNode
from kpex_protobuf.kpex.request.pex_request_pb2 import RExtractionLayers, RNetExtractionRequest
from kpex_protobuf.kpex.result.pex_result_pb2 import RExtractionResult
from tests.common.cli_runner import run_python_script


def resistance_result() -> RExtractionResult:
    # IDs repeat across networks. Node names also repeat within each one,
    # and the element points from the second node to the first.
    result = RExtractionResult()
    for name, x in (('A', 30), ('B', 60)):
        network = result.networks.add(net_name=name)
        pin = network.nodes.add(node_id=7, node_name='p', node_kind=RNode.KIND_PIN,
                                net_name='pin', layer_name='m1')
        pin.location.kind = Location.LOCATION_KIND_POINT
        pin.location.point.CopyFrom(Point(x=x, y=-8, net='pin'))
        wire = network.nodes.add(node_id=3, node_name='p', node_kind=RNode.KIND_WIRE_JUNCTION,
                                 net_name='wire', layer_name='m2')
        wire.location.kind = Location.LOCATION_KIND_BOX
        wire.location.box.CopyFrom(Box(lower_left=Point(x=-21, y=-10), upper_right=Point(x=-6, y=-6), net='wire'))
        element = network.elements.add(element_id=1, resistance=0.001)
        element.node_a.node_id, element.node_b.node_id = 3, 7
    return result


def category_names(categories: Iterable[rdb.RdbCategory]) -> List[str]:
    """
    :return: the names of the categories and of their subcategories, at all depths
    """
    return [name for c in categories for name in [c.name(), *category_names(c.each_sub_category())]]


@allure.parent_suite("Unit Tests")
@allure.tag("PEX", "2.5D", "Report")
class Test(unittest.TestCase):
    def test_r_extraction_layers_name_the_units_of_their_resistances(self):
        # NOTE: the sheet resistance of a conductor, the area resistance of a via (resistance of a cut times its area)
        layers = RExtractionLayers()
        conductor = layers.conductors.add(kind=RExtractionLayers.Conductor.KIND_WIRE,
                                          sheet_resistance_ohm_per_square=0.125)
        conductor.layer.id = 1
        conductor.layer.canonical_layer_name = 'met1'
        conductor.layer.lvs_layer_name = 'met1_con'
        via = layers.vias.add(resistance_ohm_um2=0.18)
        via.layer.id = 2
        via.layer.canonical_layer_name = 'via'
        via.layer.lvs_layer_name = 'via_con'
        via.bottom_conductor.id = 1
        via.top_conductor.id = 1
        reporter = ExtractionReporter(cell_name='test', dbu=0.001, report_caps=False)
        reporter.output_rex_layers(layers)
        names = category_names(reporter.report.each_category())
        self.assertIn('1: met1 (LVS met1_con), 0.125 Ω/□', names)
        self.assertIn('2: via (LVS via_con, met1↔︎met1), 0.18 Ω·µm²', names)

    def test_net_request_reports_its_labels_in_subcells_apart(self):
        # NOTE: they only name the ports of the models within exclusion markers, so they are no pins of the net
        request = RNetExtractionRequest(net_name='N')
        request.pins.add(label='A', net_name='N').layer.canonical_layer_name = 'met1'
        request.subcell_pins.add(label='B', net_name='N').layer.canonical_layer_name = 'met1'
        reporter = ExtractionReporter(cell_name='test', dbu=0.001, report_caps=False)
        reporter.output_net_extraction_request(request)
        names = category_names(reporter.report.each_category())
        self.assertLess(names.index('Pins'), names.index('A (net N on layer met1)'), names)
        self.assertLess(names.index('A (net N on layer met1)'), names.index('Subcell Pins'), names)
        self.assertLess(names.index('Subcell Pins'), names.index('B (net N on layer met1)'), names)

        reporter = ExtractionReporter(cell_name='test', dbu=0.001, report_caps=False)
        del request.subcell_pins[:]
        reporter.output_net_extraction_request(request)
        self.assertNotIn('Subcell Pins', category_names(reporter.report.each_category()))

    def test_resistance_markers_without_klayout(self):
        # Parse a real protobuf in a fresh process, with both geometry and reporting blocked.
        network = resistance_result().networks[0]
        check = run_python_script(f"""
import sys
sys.modules['klayout'] = None
from kpex.rcx25.r._diagnostics import element_marker, node_marker
from kpex_protobuf.kpex.geometry.shapes_pb2 import Box, Point
from kpex_protobuf.kpex.r.r_network_pb2 import RNetwork
network = RNetwork.FromString({network.SerializeToString()!r})
pin, wire = network.nodes
title, box = node_marker(pin)
assert title == '[Pin] p, port net pin, layer m1'
assert box == Box(lower_left=Point(x=25, y=-13), upper_right=Point(x=35, y=-3), net='pin')
title, first, last = element_marker(network.elements[0], {{node.node_id: node for node in network.nodes}})
assert title == 'p (m2) ↔︎ p (m1): 0.001 Ω'
assert first == wire.location.box and last == box
""")
        self.assertEqual(check.returncode, 0, check.stderr)

    def test_marker_kinds_and_resistance_units(self):
        from kpex.rcx25.r._diagnostics import element_marker, node_marker

        network = resistance_result().networks[0]
        node = network.nodes[1]
        for kind, label in ((RNode.KIND_UNSPECIFIED, '???'), (RNode.KIND_PIN, 'Pin'),
                            (RNode.KIND_DEVICE_TERMINAL, 'Device Terminal'), (RNode.KIND_WIRE_JUNCTION, 'Wire Junction'),
                            (RNode.KIND_VIA_JUNCTION, 'Via Junction'), (RNode.KIND_EXCLUSION_PORT, 'Exclusion Port')):
            node.node_kind = kind
            self.assertEqual(node_marker(node), (f'[{label}] p, port net wire, layer m2', node.location.box))

        # Display in milliohms strictly below 1 mΩ even if rounding hides the difference.
        nodes = {node.node_id: node for node in network.nodes}
        element = network.elements[0]
        for value, label in ((0.0, '0.0 mΩ'), (math.nextafter(0.001, 0.0), '1.0 mΩ'),
                             (0.001, '0.001 Ω'), (math.nextafter(0.001, math.inf), '0.001 Ω')):
            element.resistance = value
            title, _, _ = element_marker(element, nodes)
            self.assertEqual(title, f'p (m2) ↔︎ p (m1): {label}')
            self.assertEqual(element.resistance, value)

    def test_missing_or_unhandled_marker_kind(self):
        from kpex.rcx25.r._diagnostics import node_marker

        node = RNode(node_kind=99)
        with self.assertRaisesRegex(NotImplementedError, 'node kind 99'):
            node_marker(node)
        node.node_kind = RNode.KIND_PIN
        with self.assertRaisesRegex(NotImplementedError, 'location kind 0'):
            node_marker(node)

    def test_resistance_report_round_trip(self):
        # Exercise the actual output adapter with repeated IDs and names. The
        # wire's negative half-grid center must follow KLayout's integer rule.
        result = resistance_result()
        original = result.SerializeToString()
        reporter = ExtractionReporter(cell_name='test', dbu=0.002, report_caps=False)
        reporter.output_rex_result(result)
        self.assertEqual(result.SerializeToString(), original)
        report = rdb.ReportDatabase('')
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / 'markers.rdb.gz')
            reporter.save(path)
            report.load(path)

        markers = {}
        for item in report.each_item():
            category = report.category_by_id(item.category_id())
            group = category.parent()
            network = group.parent()
            self.assertEqual(network.parent().name(), 'Networks')
            self.assertEqual(network.parent().parent().name(), '[R] Extraction Result')
            key = network.name(), group.name(), category.name()
            self.assertNotIn(key, markers)
            polygon, *properties = item.each_value()
            self.assertTrue(polygon.is_polygon())
            markers[key] = polygon.polygon().to_itype(0.002), [prop.to_s() for prop in properties]

        self.assertEqual(len(markers), 6)
        for network, x in (('Net A', 30), ('Net B', 60)):
            self.assertEqual(markers[network, 'Nodes', '[Pin] p, port net pin, layer m1'],
                             (kdb.Polygon(kdb.Box(x - 5, -13, x + 5, -3)), ['text: pin']))
            self.assertEqual(markers[network, 'Nodes', '[Wire Junction] p, port net wire, layer m2'],
                             (kdb.Polygon(kdb.Box(-21, -10, -6, -6)), ['text: wire']))
            # The center at -13.5 becomes -14. The 5 DBU path extends three
            # integer steps either side of the horizontal center line.
            self.assertEqual(markers[network, 'Elements', 'p (m2) ↔︎ p (m1): 0.001 Ω'],
                             (kdb.Polygon(kdb.Box(-14, -11, x, -5)), []))
