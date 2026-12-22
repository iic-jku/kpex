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

from kpex.klayout.diagnostic_markers import add_diagnostic_categories, klayout_shape
from kpex.rcx25.extraction_reporter import ExtractionReporter
from kpex_protobuf.kpex.geometry.planar_shapes_pb2 import Point2D, Polygon2D, Ring
from kpex_protobuf.kpex.geometry.shapes_pb2 import Box, Edge, Path as PathShape, Point
from kpex_protobuf.kpex.layout.location_pb2 import Location
from kpex_protobuf.kpex.r.r_network_pb2 import RNode
from kpex_protobuf.kpex.request.pex_request_pb2 import RExtractionLayers, RNetExtractionRequest
from kpex_protobuf.kpex.result.diagnostic_markers_pb2 import DiagnosticCategory, DiagnosticPolygon, DiagnosticShape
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
        reporter = ExtractionReporter(cell_name='test', dbu=0.001)
        reporter.output_rex_layers(layers)
        names = category_names(reporter.report.each_category())
        self.assertIn('1: met1 (LVS met1_con), 0.125 Ω/□', names)
        self.assertIn('2: via (LVS via_con, met1↔︎met1), 0.18 Ω·µm²', names)

    def test_net_request_reports_its_labels_in_subcells_apart(self):
        # NOTE: they only name the ports of the models within exclusion markers, so they are no pins of the net
        request = RNetExtractionRequest(net_name='N')
        request.pins.add(label='A', net_name='N').layer.canonical_layer_name = 'met1'
        request.subcell_pins.add(label='B', net_name='N').layer.canonical_layer_name = 'met1'
        reporter = ExtractionReporter(cell_name='test', dbu=0.001)
        reporter.output_net_extraction_request(request)
        names = category_names(reporter.report.each_category())
        self.assertLess(names.index('Pins'), names.index('A (net N on layer met1)'), names)
        self.assertLess(names.index('A (net N on layer met1)'), names.index('Subcell Pins'), names)
        self.assertLess(names.index('Subcell Pins'), names.index('B (net N on layer met1)'), names)

        reporter = ExtractionReporter(cell_name='test', dbu=0.001)
        del request.subcell_pins[:]
        reporter.output_net_extraction_request(request)
        self.assertNotIn('Subcell Pins', category_names(reporter.report.each_category()))

    def test_resistance_markers_without_klayout(self):
        # Parse a real protobuf in a fresh process, with both geometry and reporting blocked.
        # The wire's center at -13.5 rounds down to -14, as KLayout's Box.center does
        result = resistance_result()
        check = run_python_script(f"""
import sys
sys.modules['klayout'] = None
from kpex.rcx25.r._diagnostics import resistance_diagnostics
from kpex_protobuf.kpex.geometry.shapes_pb2 import Box, Path, Point
from kpex_protobuf.kpex.result.pex_result_pb2 import RExtractionResult
from kpex_protobuf.kpex.result.diagnostic_markers_pb2 import DiagnosticShape
result = RExtractionResult.FromString({result.SerializeToString()!r})
net_a, net_b = resistance_diagnostics(result)
assert (net_a.name, net_b.name) == ('Net A', 'Net B')
nodes, elements = net_a.categories
pin, wire = nodes.markers
assert (nodes.name, pin.title) == ('Nodes', '[Pin] p, port net pin, layer m1')
assert list(pin.shapes) == [DiagnosticShape(kind=DiagnosticShape.BOX, box=Box(
    lower_left=Point(x=25, y=-13), upper_right=Point(x=35, y=-3), net='pin'))]
assert list(wire.shapes) == [DiagnosticShape(kind=DiagnosticShape.BOX, box=result.networks[0].nodes[1].location.box)]
element, = elements.markers
assert (elements.name, element.title) == ('Elements', 'p (m2) ↔︎ p (m1): 0.001 Ω')
assert list(element.shapes) == [DiagnosticShape(kind=DiagnosticShape.PATH, path=Path(
    points=[Point(x=-14, y=-8), Point(x=30, y=-8)], width=5))]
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
            marker = node_marker(node)
            self.assertEqual(marker.title, f'[{label}] p, port net wire, layer m2')
            self.assertEqual(list(marker.shapes), [DiagnosticShape(kind=DiagnosticShape.BOX, box=node.location.box)])

        # Display in milliohms strictly below 1 mΩ even if rounding hides the difference.
        nodes = {node.node_id: node for node in network.nodes}
        element = network.elements[0]
        for value, label in ((0.0, '0.0 mΩ'), (math.nextafter(0.001, 0.0), '1.0 mΩ'),
                             (0.001, '0.001 Ω'), (math.nextafter(0.001, math.inf), '0.001 Ω')):
            element.resistance = value
            self.assertEqual(element_marker(element, nodes).title, f'p (m2) ↔︎ p (m1): {label}')
            self.assertEqual(element.resistance, value)

    def test_point_markers_within_the_native_coordinates(self):
        # NOTE: the side halo lets a label point at the layout bounds come up to three grid units near the ends of the
        #       native coordinates (#1010). The marker of a point five grid units within them fits, of one four within
        #       them, it is cut at their end, on either side, as is the marker of a point at their end
        from kpex.klayout.native_coordinates import NATIVE_COORDINATE_MAX, NATIVE_COORDINATE_MIN
        from kpex.rcx25.r._diagnostics import point_marker_box

        for x, left, right in ((NATIVE_COORDINATE_MAX - 5, NATIVE_COORDINATE_MAX - 10, NATIVE_COORDINATE_MAX),
                               (NATIVE_COORDINATE_MAX - 4, NATIVE_COORDINATE_MAX - 9, NATIVE_COORDINATE_MAX),
                               (NATIVE_COORDINATE_MIN + 5, NATIVE_COORDINATE_MIN, NATIVE_COORDINATE_MIN + 10),
                               (NATIVE_COORDINATE_MIN + 4, NATIVE_COORDINATE_MIN, NATIVE_COORDINATE_MIN + 9)):
            box = point_marker_box(Point(x=x, y=NATIVE_COORDINATE_MAX, net='n'))
            self.assertEqual(box, Box(lower_left=Point(x=left, y=NATIVE_COORDINATE_MAX - 5),
                                      upper_right=Point(x=right, y=NATIVE_COORDINATE_MAX), net='n'))

    def test_missing_or_unhandled_marker_kind(self):
        from kpex.rcx25.r._diagnostics import node_marker

        node = RNode(node_kind=99)
        with self.assertRaisesRegex(NotImplementedError, 'node kind 99'):
            node_marker(node)
        node.node_kind = RNode.KIND_PIN
        with self.assertRaisesRegex(NotImplementedError, 'location kind 0'):
            node_marker(node)

    def test_result_without_networks_adds_no_categories(self):
        # As the report did before the markers: no empty categories of the resistor networks
        reporter = ExtractionReporter(cell_name='test', dbu=0.001)
        reporter.output_rex_result(RExtractionResult())
        self.assertEqual(category_names(reporter.report.each_category()), [])

    def test_resistance_report_round_trip(self):
        # Exercise the actual output adapter with repeated IDs and names. The
        # wire's negative half-grid center must follow KLayout's integer rule.
        result = resistance_result()
        original = result.SerializeToString()
        reporter = ExtractionReporter(cell_name='test', dbu=0.002)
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

    def test_diagnostic_path_and_box_keep_their_nets(self):
        # A diagonal path: KLayout rounds its outline, which only the adapter computes. The report has
        # the outlines of both as polygons, with the net as a text value
        markers = DiagnosticCategory(name='Diagnostics', markers=[{'title': 'diagonal', 'shapes': [
            DiagnosticShape(kind=DiagnosticShape.PATH, path=PathShape(points=[Point(x=0, y=0), Point(x=7, y=3)],
                                                                      width=4, net='n1')),
            DiagnosticShape(kind=DiagnosticShape.BOX, box=Box(lower_left=Point(x=-1, y=-1),
                                                              upper_right=Point(x=1, y=1), net='n2'))]}])
        report = rdb.ReportDatabase('')
        cell = report.create_cell('test')
        parent = report.create_category('Parent')
        add_diagnostic_categories(report, cell, parent, [markers], dbu=0.001)
        category = report.category_by_path('Parent.Diagnostics.diagonal')
        values = [[value.to_s() for value in item.each_value()] for item in report.each_item_per_category(
            category.rdb_id())]
        path = kdb.Path([kdb.Point(0, 0), kdb.Point(7, 3)], 4).polygon().to_dtype(0.001)
        box = kdb.Polygon(kdb.Box(-1, -1, 1, 1)).to_dtype(0.001)
        self.assertEqual(sorted(values), sorted([[f'polygon: {path}', 'text: n1'], [f'polygon: {box}', 'text: n2']]))

    def test_diagnostic_polygon_and_edge_keep_holes_directions_and_nets(self):
        # NOTE: the polygon has a point on the line through its neighbors, which KLayout leaves out by default,
        #       and a hole. Edges and polygons, with and without a net, alternate in one marker, whose items keep
        #       their order. A marker without shapes has a category without items. Without a parent, the categories
        #       are top-level ones
        ring = Polygon2D(outer=Ring(points=[Point2D(x=x, y=y) for x, y in ((0, 0), (0, 20), (10, 20), (20, 20),
                                                                          (20, 0))]),
                         holes=[Ring(points=[Point2D(x=x, y=y) for x, y in ((5, 5), (15, 5), (15, 15), (5, 15))])])
        shapes = [
            DiagnosticShape(kind=DiagnosticShape.POLYGON, polygon=DiagnosticPolygon(polygon=ring, net='n1')),
            DiagnosticShape(kind=DiagnosticShape.EDGE, edge=Edge(p1=Point(x=3, y=4), p2=Point(x=0, y=0), net='n2')),
            DiagnosticShape(kind=DiagnosticShape.EDGE, edge=Edge(p1=Point(x=0, y=0), p2=Point(x=3, y=4))),
            DiagnosticShape(kind=DiagnosticShape.POLYGON, polygon=DiagnosticPolygon(polygon=ring)),
        ]
        markers = DiagnosticCategory(name='Diagnostics', markers=[{'title': 'mixed', 'shapes': shapes},
                                                                  {'title': 'none', 'shapes': []}])
        report = rdb.ReportDatabase('')
        cell = report.create_cell('test')
        add_diagnostic_categories(report, cell, None, [markers], dbu=0.001)
        self.assertEqual([category.name() for category in report.each_category()], ['Diagnostics'])

        def values(path: str) -> List[List[str]]:
            return [[value.to_s() for value in item.each_value()]
                    for item in report.each_item_per_category(report.category_by_path(path).rdb_id())]

        polygon = kdb.Polygon([kdb.Point(0, 0), kdb.Point(0, 20), kdb.Point(10, 20), kdb.Point(20, 20),
                               kdb.Point(20, 0)], True)
        polygon.insert_hole([kdb.Point(5, 5), kdb.Point(15, 5), kdb.Point(15, 15), kdb.Point(5, 15)], True)
        polygon = polygon.to_dtype(0.001)
        self.assertIn('0.01,0.02', str(polygon))
        self.assertEqual(values('Diagnostics.mixed'), [
            [f'polygon: {polygon}', 'text: n1'],
            ['edge: (0.003,0.004;0,0)', 'text: n2'],
            ['edge: (0,0;0.003,0.004)'],
            [f'polygon: {polygon}'],
        ])
        self.assertEqual(values('Diagnostics.none'), [])

    def test_diagnostic_shape_of_unknown_kind(self):
        # A kind of a later schema is not drawn somewhere else: it needs an adapter that knows it
        report = rdb.ReportDatabase('')
        markers = DiagnosticCategory(name='Diagnostics',
                                     markers=[{'title': 'new', 'shapes': [DiagnosticShape(kind=99)]}])
        with self.assertRaisesRegex(NotImplementedError, 'diagnostic shape kind 99'):
            add_diagnostic_categories(report, report.create_cell('test'), report.create_category('Parent'),
                                      [markers], dbu=0.001)

    def test_diagnostic_shape_without_the_shape_of_its_kind_is_rejected(self):
        # Unset, a box reads as the box at the origin, and a box of another shape's coordinates would show
        # a marker where nothing is: both are invalid, while the box itself is drawn
        path = PathShape(points=[Point(x=5, y=6), Point(x=7, y=10)], width=5)
        for shape, message in [
            (DiagnosticShape(), 'diagnostic shape without kind'),
            (DiagnosticShape(kind=DiagnosticShape.BOX), 'diagnostic shape of kind BOX with no shape instead of box'),
            (DiagnosticShape(kind=DiagnosticShape.BOX, path=path),
             'diagnostic shape of kind BOX with path instead of box'),
            (DiagnosticShape(kind=DiagnosticShape.EDGE, box=Box(lower_left=Point(x=0, y=0),
                                                                upper_right=Point(x=3, y=4))),
             'diagnostic shape of kind EDGE with box instead of edge'),
        ]:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, f'^{message}$'):
                klayout_shape(shape)
        box = DiagnosticShape(kind=DiagnosticShape.BOX,
                              box=Box(lower_left=Point(x=0, y=0), upper_right=Point(x=3, y=4)))
        self.assertEqual(klayout_shape(box), kdb.Polygon(kdb.Box(0, 0, 3, 4)))
