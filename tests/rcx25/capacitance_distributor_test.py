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

import allure
import math
import pickle
import random
from typing import *
import unittest
from unittest import mock

from kpex.common.planar_geometry import GridPolygon, GridSegment
from kpex.rcx25.c.capacitance_integrals import EdgeCapacitanceProfile

from kpex.rcx25.capacitance_distributor import (
    CapacitanceDistributor,
    Area,
    NodeSite,
    NodeSites,
    edge_parts,
    clip,
    others_nearest_first,
)
import kpex_protobuf.kpex.layout.location_pb2 as location_pb2
import kpex_protobuf.kpex.r.r_network_pb2 as r_network_pb2
from tests.common.grid_geometry import box_area
from tests.common.traced_memory import with_peak_memory


def distributor(sites: Dict[Tuple[str, str], List[Tuple[float, float, str]]],
                substrate_layer_name: Optional[str] = None) -> CapacitanceDistributor:
    """
    :param sites: (x, y, node name) by (net, layer)
    """
    sites_by_net: Dict[str, List[NodeSite]] = {}
    for (net, layer), net_sites in sites.items():
        sites_by_net.setdefault(net, []).extend(NodeSite(*s) for s in net_sites)
    return CapacitanceDistributor(
        sites_by_net_and_layer={key: NodeSites(NodeSite(*s) for s in net_sites) for key, net_sites in sites.items()},
        sites_by_net={net: NodeSites(net_sites) for net, net_sites in sites_by_net.items()},
        substrate_layer_name=substrate_layer_name
    )


def network(net_name: str, nodes: List[Tuple[str, str, int, int]],
            are_pins: bool = False) -> Tuple[r_network_pb2.RNetwork, Dict[int, str]]:
    """
    :param nodes: (node name, layer, x, y) of each node, at a 1 µm box (DBU 1 nm)
    :param are_pins: at a point each instead
    :return: the resistor network, with the node names by node ID
    """
    result = r_network_pb2.RNetwork(net_name=net_name)
    for node_id, (node_name, layer_name, x, y) in enumerate(nodes):
        node = result.nodes.add(node_id=node_id, node_name=node_name, layer_name=layer_name)
        if are_pins:
            node.location.kind = location_pb2.Location.Kind.LOCATION_KIND_POINT
            node.location.point.x, node.location.point.y = x, y
            continue
        node.location.kind = location_pb2.Location.Kind.LOCATION_KIND_BOX
        node.location.box.lower_left.x, node.location.box.lower_left.y = x - 500, y - 500
        node.location.box.upper_right.x, node.location.box.upper_right.y = x + 500, y + 500
    return result, {node_id: node_name for node_id, (node_name, _, _, _) in enumerate(nodes)}


@allure.parent_suite("Unit Tests")
@allure.tag("RCX25", "Capacitance Distribution")
class Test(unittest.TestCase):
    def test_voronoi_cell_skips_cuts_beyond_its_shrinking_bounds(self):
        # The second site bisects the square at x=5; every later bisector is beyond the remaining half.
        area = Area([([(0, 0), (0, 10), (10, 10), (10, 0)], -1.0)])
        sites = [NodeSite(0, 5, 'A'), NodeSite(10, 5, 'B')]
        sites.extend(NodeSite(x, 5, str(x)) for x in range(11, 101))
        with mock.patch('kpex.rcx25.capacitance_distributor.clip', wraps=clip) as clipping:
            cell = area.clipped_to_cell(sites, [s.x for s in sites], 0, (0, 0))
        self.assertEqual([([(5.0, 0.0), (0, 0), (0, 10), (5.0, 10.0)], -1.0)], cell.contours)
        self.assertEqual(50, cell.area())
        self.assertEqual(1, clipping.call_count)

    def test_voronoi_cells_along_a_wire_look_at_few_sites_each(self):
        # NOTE: in the order of x, nearly every site on one side of a cell cuts it, the farthest first:
        #       about n²/2 cuts, which took minutes for the power nets of a large layout (#1032)
        n = 200
        along, across = [10 * i + 5 for i in range(n)], [20 + i % 2 for i in range(n)]
        horizontal, vertical = box_area(0, 0, 10 * n, 10), box_area(0, 0, 10, 10 * n)
        for case, area, points in (('horizontal', horizontal, [(p, 5) for p in along]),
                                   ('horizontal, sites beside it', horizontal, list(zip(along, across))),
                                   ('vertical', vertical, [(5, p) for p in along]),
                                   ('vertical, sites beside it', vertical, list(zip(across, along)))):
            looked_at: List[NodeSite] = []

            def others(*args) -> Iterator[Tuple[float, NodeSite]]:
                for distance_squared, site in others_nearest_first(*args):
                    looked_at.append(site)
                    yield distance_squared, site

            with self.subTest(case), \
                    mock.patch('kpex.rcx25.capacitance_distributor.clip', wraps=clip) as clipping, \
                    mock.patch('kpex.rcx25.capacitance_distributor.others_nearest_first', others):
                sites = NodeSites(NodeSite(x, y, f"N{i}") for i, (x, y) in enumerate(points))
                cells = list(Area.from_grid_area(area, (0, 0)).parts(sites, 'N', (0, 0)))
                self.assertEqual(n, len(cells))
                self.assertAlmostEqual(10 * 10 * n, sum(cell.area() for _, cell in cells), places=6)
                self.assertLessEqual(clipping.call_count, 4 * n)
                self.assertLessEqual(len(looked_at), 10 * n)

    def test_other_sites_come_nearest_first(self):
        # NOTE: on a coarse grid, so that many are equally distant, or at the same x or y, which their order decides
        rng = random.Random(1032)
        for case in range(20):
            points = sorted({(rng.randrange(8), rng.randrange(8)) for _ in range(25)})
            by_x = [NodeSite(x, y, f"{x},{y}") for x, y in points]
            for axis, sites in (('x', by_x), ('y', sorted(by_x, key=lambda s: (s.y, s.x)))):
                positions = [getattr(site, axis) for site in sites]
                for index, site in enumerate(sites):
                    expected = sorted(((other.x - site.x) ** 2 + (other.y - site.y) ** 2, i)
                                      for i, other in enumerate(sites) if i != index)
                    with self.subTest(case=case, axis=axis, index=index):
                        self.assertEqual([(distance_squared, sites[i]) for distance_squared, i in expected],
                                         list(others_nearest_first(sites, positions, index)))

    def test_voronoi_cell_is_cut_by_sites_within_twice_its_reach(self):
        # NOTE: the farthest point of the square from the site at its corner (0, 0) is (10, 10). The bisector with
        #       a site on its diagonal passes through it for (20, 20), and cuts off a triangle before
        area = Area([([(0, 0), (0, 10), (10, 10), (10, 0)], -1.0)])
        for position, expected in ((19, 99.5), (20, 100.0), (21, 100.0)):
            with self.subTest(position):
                sites = [NodeSite(0, 0, 'A'), NodeSite(position, position, 'B')]
                cell = area.clipped_to_cell(sites, [0, position], 0, (0, 0))
                self.assertAlmostEqual(expected, cell.area(), places=9)

    def test_voronoi_cells_are_the_ones_of_all_cuts(self):
        # NOTE: random sites on a coarse grid, so that many are equally distant, inside and outside of a concave area
        #       with a hole, against the cuts with every other site
        area = Area([([(0, 0), (0, 40), (100, 40), (100, 30), (20, 30), (20, 10), (100, 10), (100, 0)], -1.0),
                     ([(2, 2), (18, 2), (18, 8), (2, 8)], -1.0)])
        rng = random.Random(1032)
        for case in range(50):
            points = sorted({(10 * rng.randrange(-2, 13), 10 * rng.randrange(-2, 7)) for _ in range(30)})
            sites = [NodeSite(x, y, str(i)) for i, (x, y) in enumerate(points)]
            for index, site in enumerate(sites):
                contours = area.contours
                for other in sites:
                    if other is not site:
                        middle_x, middle_y = (site.x + other.x) / 2, (site.y + other.y) / 2
                        nx, ny = other.x - site.x, other.y - site.y
                        contours = [(clip(contour, nx, ny, nx * middle_x + ny * middle_y), sign)
                                    for contour, sign in contours]
                with self.subTest(case=case, index=index):
                    cell = area.clipped_to_cell(sites, [s.x for s in sites], index, (0, 0))
                    self.assertAlmostEqual(Area(contours).area(), cell.area(), places=9)

    # a wire of 100 µm x 1 µm (DBU 1 nm) on met1, with a node at each end
    WIRE = box_area(0, 0, 100000, 1000)
    WIRE_SITES = {('W', 'met1'): [(0, 500, 'W'), (100000, 500, 'W.$1.met1')]}

    def assertFractions(self, expected: Dict[Tuple[str, str], float], obtained: Dict[Tuple[str, str], float]):
        self.assertEqual(set(expected), set(obtained))
        for pair, fraction in expected.items():
            self.assertAlmostEqual(fraction, obtained[pair], places=9, msg=f"fraction of {pair}")
        self.assertAlmostEqual(1.0, sum(obtained.values()), places=12)

    def test_edge_parts_are_split_halfway_between_the_nodes(self):
        sites = [NodeSite(0, 0, 'A'), NodeSite(25, 0, 'B'), NodeSite(100, 0, 'C')]
        parts = edge_parts((0, 0), (100, 0), sites)
        self.assertEqual(['A', 'B', 'C'], [p[2] for p in parts])
        self.assertEqual(0.0, parts[0][0])
        self.assertAlmostEqual(0.125, parts[0][1])
        self.assertAlmostEqual(0.625, parts[1][1])
        self.assertEqual(1.0, parts[2][1])

    def test_edge_parts_of_a_node_beside_the_edge(self):
        # NOTE: B is 30 off the edge, so the parts meet where both are equally far: x² = (x - 40)² + 30²
        sites = [NodeSite(0, 0, 'A'), NodeSite(40, 30, 'B')]
        parts = edge_parts((0, 0), (100, 0), sites)
        self.assertEqual(['A', 'B'], [p[2] for p in parts])
        self.assertAlmostEqual(31.25 / 100, parts[0][1])

    def test_edge_parts_of_nodes_with_the_same_name_are_one(self):
        sites = [NodeSite(0, 0, 'A'), NodeSite(50, 0, 'A'), NodeSite(100, 0, 'B')]
        self.assertEqual([(0.0, 0.75, 'A'), (0.75, 1.0, 'B')], edge_parts((0, 0), (100, 0), sites))

    def test_candidates_are_the_sites_that_can_be_nearest(self):
        sites = NodeSites(NodeSite(x, 0, f"N{x}") for x in range(0, 100001, 10000))
        candidates = sites.candidates((42000, -500, 48000, 500), (45000, 0))
        self.assertEqual(['N40000', 'N50000'], [s.node_name for s in candidates])

    def test_candidates_are_the_ones_of_all_sites(self):
        # NOTE: many sites at the same x or y, and equally near ones, as on a coarse grid, a long wire along x or y,
        #       clusters far from each other, and coordinates between the grid points (see NodeSite.from_node)
        rng = random.Random(1112)
        for case, width, height, count in (('coarse grid', 12, 12, 100), ('grid', 300, 300, 300),
                                           ('along x', 5000, 2, 300), ('along y', 2, 5000, 300),
                                           ('on a line along x', 5000, 1, 300), ('on a line along y', 1, 5000, 300),
                                           ('sparse', 10 ** 9, 10 ** 9, 40), ('few', 100, 100, 3)):
            points = [(rng.randrange(width) + rng.choice((0, 0.5)), rng.randrange(height)) for _ in range(count)]
            clusters = [(x % 20 + 10 ** 6 * (i % 3), y % 20 + 10 ** 6 * (i % 2)) for i, (x, y) in enumerate(points)]
            for spread, locations in (('evenly', points), ('in clusters', clusters)):
                sites = NodeSites(NodeSite(x, y, f"N{i}") for i, (x, y) in enumerate(locations))
                self.assertEqual(sorted(set(locations)), [(site.x, site.y) for site in sites])
                for _ in range(100):
                    x, y = rng.choice(locations)
                    x, y = int(x) + rng.randrange(-15, 16), y + rng.randrange(-15, 16)
                    right, top = x + rng.choice((0, 1, 30)), y + rng.choice((0, 1, 30))
                    center = (x + right) // 2, (y + top) // 2
                    nearest = min(sites, key=lambda s: math.hypot(s.x - center[0], s.y - center[1]))
                    radius = math.hypot(max(abs(nearest.x - x), abs(nearest.x - right)),
                                        max(abs(nearest.y - y), abs(nearest.y - top)))
                    with self.subTest(case=case, spread=spread, box=(x, y, right, top)):
                        self.assertEqual(nearest, sites.nearest(*center))
                        self.assertEqual([s for s in sites if len(sites) == 1 or math.hypot(
                                              max(x - s.x, 0, s.x - right), max(y - s.y, 0, s.y - top)) <= radius],
                                         sites.candidates((x, y, right, top), center))

    def test_candidates_of_a_power_net_come_from_the_sites_near_the_box(self):
        # NOTE: in a list by x alone, each lookup went through all sites above and below, of which a power net
        #       has hundreds (#1112)
        n = 100
        grid = [(i, j) for i in range(n) for j in range(n)]
        for case, points in (('grid', [(100 * i, 100 * j) for i, j in grid]),
                             ('staggered grid', [(100 * i + j % 7, 100 * j + i % 7) for i, j in grid]),
                             ('along x', [(100 * i, j) for i in range(n * n // 3) for j in range(3)]),
                             ('along y', [(i, 100 * j) for i in range(3) for j in range(n * n // 3)])):
            sites = NodeSites(NodeSite(x, y, f"N{i}") for i, (x, y) in enumerate(points))
            x, y = points[len(points) // 2 + 7]
            with self.subTest(case), \
                    mock.patch('kpex.rcx25.capacitance_distributor.math.hypot', wraps=math.hypot) as distances:
                self.assertIn((x, y), [(s.x, s.y) for s in sites.candidates((x, y, x + 20, y + 20), (x + 10, y + 10))])
                self.assertLessEqual(distances.call_count, 100)

    def test_sites_take_little_memory_in_another_process(self):
        # NOTE: each process of --jobs reads the nodes of all nets, 1.9 million sites for a large layout. With an
        #       object for each, these here took 470 bytes per site (#1112)
        count = 20_000
        message = pickle.dumps(NodeSites(NodeSite(i % 200, i // 200, f"net.${i}.li1") for i in range(count)))
        sites, peak = with_peak_memory(lambda: pickle.loads(message))
        self.assertEqual(count, len(sites))
        self.assertEqual(NodeSite(7, 3, 'net.$607.li1'), sites.nearest(7.2, 2.9))
        self.assertLess(peak, 200 * count)

    def test_sites_come_in_their_order(self):
        # NOTE: of nodes at the same location the first name counts. The bands of y don't change the order
        rng = random.Random(1112)
        for case, locations in (('few', [(3, 1), (0, 5), (0, 2)]), ('many', [(i % 9, i // 9) for i in range(300)])):
            sites = [NodeSite(x, y, f"N{i:03}{twin}") for i, (x, y) in enumerate(locations) for twin in 'ab']
            rng.shuffle(sites)
            with self.subTest(case):
                obtained = NodeSites(sites)
                expected = sorted(site for site in sites if site.node_name.endswith('a'))
                self.assertEqual(expected, list(obtained))
                self.assertEqual(expected[0], obtained.first())

    def test_split_is_exact_however_far_the_nodes_are(self):
        # NOTE: from the second height on, the squared distances need more than the 53 bits of a double. As integers,
        #       their difference stays exact, and so the split halfway between the nodes
        halves = {('L', 'V'): 0.5, ('R', 'V'): 0.5}
        for are_pins in (True, False):
            nodes = network('W', [('L', 'M1', 0, 0), ('R', 'M1', 1, 0)], are_pins=are_pins)
            distributor_ = CapacitanceDistributor.from_networks([nodes])
            for height in (94_906_265, 94_906_266):
                for x1, x2 in ((0, 1), (1, 0)):
                    edge, other_edge = GridSegment(x1, height, x2, height), GridSegment(x1, height + 1, x2, height + 1)
                    with self.subTest(are_pins=are_pins, height=height, x1=x1):
                        self.assertEqual(halves, distributor_.edge_fractions('W', 'M1', edge, 'V', 'M1', other_edge))
                with self.subTest(are_pins=are_pins, height=height):
                    area = box_area(0, height, 1, height + 1)
                    self.assertEqual(halves, distributor_.area_fractions('W', 'M1', 'V', 'M2', area))

    def test_centers_of_boxes_are_half_a_unit_off_the_grid(self):
        expected = [NodeSite(-1.5, 2, 'A'), NodeSite(3, 1.5, 'B')]
        self.assertEqual(expected, list(NodeSites(expected)))
        # NOTE: halfway between 0.5 and 4.5, not between the nearest grid points
        self.assertFractions({('A', 'V'): 0.25, ('B', 'V'): 0.75},
                             distributor({('W', 'M1'): [(0.5, 0, 'A'), (4.5, 0, 'B')]}).edge_fractions(
                                 'W', 'M1', GridSegment(0, 0, 10, 0), 'V', 'M1', GridSegment(0, 9, 10, 9)))

    def test_wire_area_is_split_between_its_end_nodes(self):
        # NOTE: the capacitance of a wire between 2 nodes is half on each (π model)
        fractions = distributor(self.WIRE_SITES).area_fractions('W', 'met1', 'VSUBS', 'VSUBS',
                                                                self.WIRE)
        self.assertFractions({('W', 'VSUBS'): 0.5, ('W.$1.met1', 'VSUBS'): 0.5}, fractions)

    def test_wire_area_is_split_in_proportion_to_the_geometry(self):
        sites = {('W', 'met1'): [(0, 500, 'W'), (25000, 500, 'W.$1.met1'), (100000, 500, 'W.$2.met1')]}
        fractions = distributor(sites).area_fractions('W', 'met1', 'VSUBS', 'VSUBS', self.WIRE)
        self.assertFractions({('W', 'VSUBS'): 0.125,
                              ('W.$1.met1', 'VSUBS'): 0.5,
                              ('W.$2.met1', 'VSUBS'): 0.375}, fractions)

    def test_area_of_a_polygon_with_a_hole(self):
        # a 100 x 100 frame (with a hole of 50 x 50 in its middle), with a node at its left and right side
        frame = GridPolygon(((0, 0), (0, 100), (100, 100), (100, 0)),
                            (((25, 25), (75, 25), (75, 75), (25, 75)),))
        sites = {('F', 'met1'): [(0, 50, 'L'), (100, 50, 'R')]}
        fractions = distributor(sites).area_fractions('F', 'met1', 'VSUBS', 'VSUBS', (frame,))
        self.assertFractions({('L', 'VSUBS'): 0.5, ('R', 'VSUBS'): 0.5}, fractions)

    def test_area_of_a_concave_polygon(self):
        # an L of a 100 x 10 bar (along x) and a 10 x 90 bar (along y, at x = 0..10),
        # with a node at the end of each bar and one at the corner
        polygon = GridPolygon(((0, 0), (0, 100), (10, 100), (10, 10), (100, 10), (100, 0)))
        sites = {('L', 'met1'): [(5, 5, 'C'), (100, 5, 'X'), (5, 100, 'Y')]}
        fractions = distributor(sites).area_fractions('L', 'met1', 'VSUBS', 'VSUBS', (polygon,))
        # NOTE: the bisectors are x = 52.5 and y = 52.5, so the corner node has both bars up to them
        self.assertFractions({('C', 'VSUBS'): (52.5 * 10 + 42.5 * 10) / 1900,
                              ('X', 'VSUBS'): 47.5 * 10 / 1900,
                              ('Y', 'VSUBS'): 47.5 * 10 / 1900}, fractions)

    def test_polygons_of_an_area_are_split_between_the_nodes_near_them_only(self):
        # NOTE: a power grid has thousands of polygons and of nodes, too many to cut each one at the cell of each
        #       node. Here a grid of separate pads, each with a node at its left and right side
        pads = [(x, y) for x in range(0, 100000, 10000) for y in range(0, 100000, 10000)]
        sites = {('G', 'met1'): [(x + dx, y + 500, f"G.${x}_{y}_{dx}") for x, y in pads for dx in (0, 1000)]}
        area = tuple(polygon for x, y in pads for polygon in box_area(x, y, x + 1000, y + 1000))
        with mock.patch.object(Area, 'clipped_to_cell', autospec=True, side_effect=Area.clipped_to_cell) as clipped:
            fractions = distributor(sites).area_fractions('G', 'met1', 'VSUBS', 'VSUBS', area)
        self.assertFractions({(node_name, 'VSUBS'): 1 / 200 for _, _, node_name in sites[('G', 'met1')]}, fractions)
        # NOTE: the contours to cut, not only the calls: cutting the whole area once at each node has as many calls,
        #       but 100 times the contours
        self.assertEqual(200, sum(len(call.args[0].contours) for call in clipped.call_args_list))

    def test_overlap_of_two_wires_goes_to_the_node_pairs_on_top_of_each_other(self):
        # met2 wire V on top of met1 wire W, with nodes at the same ends
        sites = dict(self.WIRE_SITES)
        sites[('V', 'met2')] = [(0, 500, 'V'), (100000, 500, 'V.$1.met2')]
        fractions = distributor(sites).area_fractions('W', 'met1', 'V', 'met2', self.WIRE)
        self.assertFractions({('W', 'V'): 0.5, ('W.$1.met1', 'V.$1.met2'): 0.5}, fractions)

    def test_sidewall_goes_to_the_node_pairs_facing_each_other(self):
        # wire V beside wire W (2 µm apart), V has its nodes at x = 0 and x = 50 µm
        sites = dict(self.WIRE_SITES)
        sites[('V', 'met1')] = [(0, 3500, 'V'), (50000, 3500, 'V.$1.met1')]
        fractions = distributor(sites).edge_fractions('W', 'met1', GridSegment(0, 1000, 100000, 1000),
                                                      'V', 'met1', GridSegment(0, 3000, 100000, 3000))
        self.assertFractions({('W', 'V'): 0.25,
                              ('W', 'V.$1.met1'): 0.25,
                              ('W.$1.met1', 'V.$1.met1'): 0.5}, fractions)

    def test_net_without_resistor_network_keeps_its_capacitance(self):
        fractions = distributor({}).edge_fractions('W', 'met1', GridSegment(0, 1000, 100000, 1000),
                                                   'V', 'met1', GridSegment(0, 3000, 100000, 3000))
        self.assertEqual({('W', 'V'): 1.0}, fractions)

    def test_edge_distribution_integrates_nonuniform_capacitance(self):
        # A linearly increasing density puts one quarter of the capacitance in
        # the first half, even though the two node intervals have equal length.
        sites = {('A', 'metal'): [(0, 0, 'A0'), (100, 0, 'A1')]}
        profile = EdgeCapacitanceProfile(lambda start, stop: stop ** 2 - start ** 2)
        fractions = distributor(sites).edge_fractions(
            'A', 'metal', GridSegment(0, 0, 100, 0), 'B', 'metal', GridSegment(0, 10, 100, 10), profile)
        self.assertFractions({('A0', 'B'): 0.25, ('A1', 'B'): 0.75}, fractions)

    def test_distribution_after_clipping_uses_original_profile_coordinates(self):
        # Clipping to the middle half then distributing its halves must measure
        # [0.25,0.5] and [0.5,0.75] of the original, not restart the density at zero.
        sites = {('A', 'metal'): [(25, 0, 'A0'), (75, 0, 'A1')]}
        profile = EdgeCapacitanceProfile(lambda start, stop: stop ** 2 - start ** 2).part(0.25, 0.75)
        fractions = distributor(sites).edge_fractions(
            'A', 'metal', GridSegment(25, 0, 75, 0), 'B', 'metal', GridSegment(25, 10, 75, 10), profile)
        self.assertFractions({('A0', 'B'): 0.375, ('A1', 'B'): 0.625}, fractions)

    def test_capacitance_without_geometry_stays_on_the_nets(self):
        self.assertEqual({('W', 'VSUBS'): 1.0},
                         distributor(self.WIRE_SITES).area_fractions('W', 'met1', 'VSUBS', 'VSUBS', None))

    def test_nodes_on_other_layers_if_none_on_the_layer_of_the_capacitance(self):
        fractions = distributor(self.WIRE_SITES).area_fractions('W', 'poly', 'VSUBS', 'VSUBS',
                                                                box_area(0, 0, 10000, 1000))
        self.assertFractions({('W', 'VSUBS'): 1.0}, fractions)

    def test_substrate_under_a_well_goes_to_the_nodes_of_the_well(self):
        # NOTE: rather than to a node of its net on the metal above, which is nearer (#288)
        vdd = network('VDD', [('VDD', 'met4', 0, 500), ('VDD.$0.nwell', 'nwell', 100000, 500)])
        fractions = CapacitanceDistributor.from_networks(
            [vdd], substrate_layer_name='VSUBS', substrate_well_layer_names={'nwell'}
        ).area_fractions('VDD', 'VSUBS', 'X', 'met1', box_area(0, 0, 10000, 1000))
        self.assertFractions({('VDD.$0.nwell', 'X'): 1.0}, fractions)

    def test_substrate_without_nodes_of_a_well_stays_on_its_net(self):
        # NOTE: the substrate is ideal, as the R extraction has it, rather than going to the metal above (#288)
        fractions = distributor(self.WIRE_SITES, substrate_layer_name='VSUBS').area_fractions(
            'W', 'VSUBS', 'X', 'met2', box_area(90000, 0, 100000, 1000))
        self.assertFractions({('W', 'X'): 1.0}, fractions)
