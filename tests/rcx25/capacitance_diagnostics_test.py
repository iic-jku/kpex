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

from typing import Dict, List

import allure

from kpex.common.planar_geometry import GridPolygon, GridSegment
from kpex.rcx25.c._diagnostics import CapacitanceDiagnostics
from kpex.rcx25.extraction_results import (
    OverlapCap, OverlapKey, SideOverlapCap, SideOverlapKey, SidewallCap, SidewallKey
)
from kpex_protobuf.kpex.result.diagnostic_markers_pb2 import DiagnosticCategory, DiagnosticShape
import kpex_protobuf.kpex.tech.process_parasitics_pb2 as process_parasitics_pb2
from tests.common.cli_runner import run_python_script

CapacitanceInfo = process_parasitics_pb2.CapacitanceInfo

SQUARE = GridPolygon(((0, 0), (0, 10), (10, 10), (10, 0)))
# NOTE: counterclockwise, with a point on the line through its neighbors, and a hole: kept as they are
RING = GridPolygon(((0, 0), (20, 0), (20, 10), (20, 20), (0, 20)), (((5, 5), (5, 15), (15, 15), (15, 5)),))


def overlap(top: str, bottom: str, value: float = 0.25, layer_top: str = 'm2') -> OverlapCap:
    return OverlapCap(key=OverlapKey(layer_top=layer_top, net_top=top, layer_bot='m1', net_bot=bottom),
                      cap_value=value, shielded_area=0.0, unshielded_area=0.0,
                      tech_spec=CapacitanceInfo.OverlapCapacitance())


def sidewall(outside: str, value: float = 0.5) -> SidewallCap:
    return SidewallCap(key=SidewallKey(layer='m1', net1='A', net2=outside), cap_value=value, distance=0.14,
                       length=1.5, tech_spec=CapacitanceInfo.SidewallCapacitance())


def side_overlap(outside: str, value: float = 0.125) -> SideOverlapCap:
    return SideOverlapCap(key=SideOverlapKey(layer_inside='m1', net_inside='A', layer_outside='m2',
                                             net_outside=outside), cap_value=value)


def tree(categories: List[DiagnosticCategory]) -> Dict[str, List[str]]:
    """
    :return: the names of the subcategories and titles of the markers of each category, by its path
    """
    names: Dict[str, List[str]] = {}

    def walk(category: DiagnosticCategory, path: str):
        names[path] = [c.name for c in category.categories] + [m.title for m in category.markers]
        for sub in category.categories:
            walk(sub, f"{path}/{sub.name}")

    names[''] = [c.name for c in categories]
    for category in categories:
        walk(category, category.name)
    return names


def polygon_rings(shape: DiagnosticShape) -> List[List[tuple]]:
    polygon = shape.polygon.polygon
    return [[(p.x, p.y) for p in ring.points] for ring in (polygon.outer, *polygon.holes)]


@allure.parent_suite('Unit Tests')
@allure.tag('RCX25', 'Capacitance', 'Report')
def test_capacitance_markers_without_klayout():
    # A fresh process, with KLayout blocked: the extractors' contributions become markers without it
    check = run_python_script("""
import sys
sys.modules['klayout'] = None
from kpex.common.planar_geometry import GridPolygon, GridSegment
from kpex.rcx25.c._diagnostics import CapacitanceDiagnostics
from kpex.rcx25.extraction_results import SidewallCap, SidewallKey
import kpex_protobuf.kpex.tech.process_parasitics_pb2 as process_parasitics_pb2
diagnostics = CapacitanceDiagnostics(contributions=True, edge_neighborhoods=False)
cap = SidewallCap(key=SidewallKey(layer='m1', net1='A', net2='B'), cap_value=0.5, distance=0.14, length=1.5,
                  tech_spec=process_parasitics_pb2.CapacitanceInfo.SidewallCapacitance())
diagnostics.add_sidewall(cap, GridSegment(0, 0, 0, 10), GridSegment(5, 0, 5, 10))
category, = diagnostics.categories()
assert category.name == '[C] Sidewall', category
""")
    assert check.returncode == 0, check.stderr


@allure.parent_suite('Unit Tests')
@allure.tag('RCX25', 'Capacitance', 'Report')
def test_contributions_are_numbered_by_layers_and_nets():
    # NOTE: the numbers restart for each pair of nets and layers, and a category stays where it first appeared,
    #       also when a later contribution of the same nets follows those of other nets
    diagnostics = CapacitanceDiagnostics(contributions=True, edge_neighborhoods=False)
    for cap in (overlap('A', 'B', 0.1), overlap('A', 'C', 0.2), overlap('A', 'B', 0.3),
                overlap('A', 'B', 0.4, layer_top='m3')):
        diagnostics.add_overlap(cap, SQUARE, SQUARE, (SQUARE,))
    for cap in (sidewall('B', 0.5), sidewall('C', 0.6), sidewall('B', 0.7)):
        diagnostics.add_sidewall(cap, GridSegment(0, 0, 0, 10), GridSegment(5, 10, 5, 0))
    for cap in (side_overlap('B', 0.8), side_overlap('B', 0.9)):
        diagnostics.add_side_overlap(cap, GridSegment(0, 0, 0, 10), SQUARE, None)

    names = tree(diagnostics.categories())
    assert names[''] == ['[C] Overlap', '[C] Sidewall', '[C] Fringe / Side Overlap']
    assert names['[C] Overlap'] == ['top_layer=m2', 'top_layer=m3']
    assert names['[C] Overlap/top_layer=m2/bot_layer=m1'] == ['A – B', 'A – C']
    assert names['[C] Overlap/top_layer=m2/bot_layer=m1/A – B'] == ['#1 0.1 fF', '#2 0.3 fF']
    assert names['[C] Overlap/top_layer=m2/bot_layer=m1/A – C'] == ['#1 0.2 fF']
    assert names['[C] Overlap/top_layer=m3/bot_layer=m1/A – B'] == ['#1 0.4 fF']
    assert names['[C] Overlap/top_layer=m2/bot_layer=m1/A – B/#1 0.1 fF'] == [
        'Top Polygon', 'Bottom Polygon', 'Overlap Area']
    assert names['[C] Sidewall/layer=m1/inside=A/outside=B'] == [
        '#1: len 1.5 µm, distance 0.14 µm, 0.5 fF', '#2: len 1.5 µm, distance 0.14 µm, 0.7 fF']
    assert names['[C] Sidewall/layer=m1/inside=A/outside=C'] == ['#1: len 1.5 µm, distance 0.14 µm, 0.6 fF']
    assert names['[C] Fringe / Side Overlap/inside_layer=m1/inside_net=A/outside_layer=m2/outside_net=B'] == [
        '#1: 0.8 fF', '#2: 0.9 fF']


@allure.parent_suite('Unit Tests')
@allure.tag('RCX25', 'Capacitance', 'Report')
def test_shapes_keep_their_points_holes_directions_and_nets():
    # NOTE: the polygons of the nets have their nets, their overlap area has none. A polygon keeps its points in
    #       their order, its collinear point and its hole, and an edge its direction. An area of no polygons (just
    #       below one) gives a marker without shapes
    diagnostics = CapacitanceDiagnostics(contributions=True, edge_neighborhoods=False)
    diagnostics.add_overlap(overlap('TOP', 'BOT'), bottom_polygon=SQUARE, top_polygon=RING,
                            overlap_area=(RING, SQUARE))
    diagnostics.add_overlap(overlap('TOP', 'BOT'), bottom_polygon=SQUARE, top_polygon=SQUARE, overlap_area=())
    diagnostics.add_sidewall(sidewall('B'), GridSegment(0, 0, 0, 10), GridSegment(5, 10, 5, 0))

    overlaps, sidewalls = diagnostics.categories()
    first, second = overlaps.categories[0].categories[0].categories[0].categories
    top, bottom, area = first.markers
    assert [shape.kind for shape in (*top.shapes, *bottom.shapes, *area.shapes)] == [DiagnosticShape.POLYGON] * 4
    assert [(polygon_rings(shape), shape.polygon.net) for shape in top.shapes] == [
        ([list(RING.outer), list(RING.holes[0])], 'TOP')]
    assert [(polygon_rings(shape), shape.polygon.net) for shape in bottom.shapes] == [([list(SQUARE.outer)], 'BOT')]
    assert [(polygon_rings(shape), shape.polygon.net) for shape in area.shapes] == [
        ([list(RING.outer), list(RING.holes[0])], ''), ([list(SQUARE.outer)], '')]
    assert [len(marker.shapes) for marker in second.markers] == [1, 1, 0]

    marker, = sidewalls.categories[0].categories[0].categories[0].markers
    assert [(shape.kind, shape.edge.p1.x, shape.edge.p1.y, shape.edge.p2.x, shape.edge.p2.y, shape.edge.net)
            for shape in marker.shapes] == [(DiagnosticShape.EDGE, 0, 0, 0, 10, ''),
                                            (DiagnosticShape.EDGE, 5, 10, 5, 0, '')]


@allure.parent_suite('Unit Tests')
@allure.tag('RCX25', 'Capacitance', 'Report')
def test_side_overlap_has_a_lateral_shield_only_if_there_is_one():
    diagnostics = CapacitanceDiagnostics(contributions=True, edge_neighborhoods=False)
    diagnostics.add_side_overlap(side_overlap('B'), GridSegment(0, 0, 0, 10), SQUARE, None)
    diagnostics.add_side_overlap(side_overlap('B'), GridSegment(0, 0, 0, 10), SQUARE, RING)
    fringe, = diagnostics.categories()
    without, with_shield = fringe.categories[0].categories[0].categories[0].categories[0].categories
    assert [marker.title for marker in without.markers] == ['Inside Edge', 'Outside Polygon']
    assert [marker.title for marker in with_shield.markers] == ['Inside Edge', 'Outside Polygon', 'Lateral Shield']
    assert polygon_rings(with_shield.markers[2].shapes[0]) == [list(RING.outer), list(RING.holes[0])]


@allure.parent_suite('Unit Tests')
@allure.tag('RCX25', 'Capacitance', 'Report')
def test_edge_neighborhood_names_the_layers_of_its_children():
    # NOTE: an interval without polygons still shows its edge. The children are the layers by their index,
    #       the last one included, and one past them is none (the visitor's own child)
    diagnostics = CapacitanceDiagnostics(contributions=False, edge_neighborhoods=True)
    layer_names = ['m1', 'm2']
    diagnostics.add_edge_neighborhood(inside_layer='m1', layer_names=layer_names, edge=GridSegment(0, 0, 10, 0),
                                      net='A', neighborhood=[((0.0, 4.0), {}),
                                                             ((4.0, 10.0), {1: [SQUARE], 2: [SQUARE, RING]}),
                                                             ((0.0, 4.0), {0: []})])
    names = tree(diagnostics.categories())
    prefix = '[C] Edge Neighborhood Visitor/inside_layer=m1/inside_net=A'
    assert names[prefix] == ['Edge Interval: (0.0, 4.0)', 'Edge Interval: (4.0, 10.0)']
    assert names[f"{prefix}/Edge Interval: (0.0, 4.0)"] == ['#1', '#2']
    assert names[f"{prefix}/Edge Interval: (0.0, 4.0)/#1"] == ['Edge']
    assert names[f"{prefix}/Edge Interval: (0.0, 4.0)/#2"] == ['Edge', 'Child 0: m1']
    assert names[f"{prefix}/Edge Interval: (4.0, 10.0)/#1"] == ['Edge', 'Child 1: m2', 'Child 2: None']
    edge = diagnostics.categories()[0].categories[0].categories[0].categories[0].categories[0].markers[0].shapes[0]
    assert (edge.kind, edge.edge.net) == (DiagnosticShape.EDGE, 'A')
