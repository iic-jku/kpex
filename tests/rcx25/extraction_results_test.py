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
import allure
import gc
import itertools
import math
import pytest
import random
import time
from typing import Dict, FrozenSet, List
import unittest
import weakref

from kpex.common.planar_geometry import GridSegment
from kpex.rcx25._summary import CAPACITANCE_ROUNDING, MIN_NODE_CAPACITANCE, sorted_by_name
from kpex.rcx25.extraction_results import *
from tests.common.cli_runner import run_python_script
from tests.common.grid_geometry import box_area, box_polygon
from tests.common.resistor_networks import add_wire_network


@allure.parent_suite("Unit Tests")
class NetCoupleKeyTest(unittest.TestCase):
    def test_normed_ascending(self):
        k = NetCoupleKey('net_bottom', 'net_top')
        obtained_k = k.normed()
        expected_k = NetCoupleKey('net_bottom', 'net_top')
        self.assertEqual(expected_k, obtained_k)

    def test_normed_descending(self):
        k = NetCoupleKey('net_top', 'net_bottom')
        obtained_k = k.normed()
        expected_k = NetCoupleKey('net_bottom', 'net_top')
        self.assertEqual(expected_k, obtained_k)

    def test_order_disregards_the_case_of_the_names(self):
        # NOTE: 'B' < 'a' as strings, and the elements of the netlists are numbered in this order.
        #       The names of the last two differ in their case only: neither is first, so they keep their order
        keys = [NetCoupleKey('a', 'VSS'), NetCoupleKey('A.$1', 'b'), NetCoupleKey('a.$1', 'C'),
                NetCoupleKey('B', 'vss'), NetCoupleKey('b', 'VSS')]
        for first, second in itertools.combinations(keys[:4], 2):
            self.assertTrue(first < second and first <= second and second > first and second >= first, (first, second))
            self.assertFalse(second < first or second <= first or first > second or first >= second, (first, second))
        for first, second in itertools.permutations(keys[3:]):
            self.assertTrue(first <= second and first >= second)
            self.assertFalse(first < second or first > second)

        for order in itertools.permutations(keys):
            expected = [*keys[:3], *(key for key in order if key in keys[3:])]
            self.assertEqual(expected, sorted(order))
            # NOTE: the values descend, to notice an order by them
            table = {key: float(-index) for index, key in enumerate(order)}
            self.assertEqual([(key, table[key]) for key in expected], sorted_by_name(table))


@allure.parent_suite("Unit Tests")
class CellExtractionResultsTest(unittest.TestCase):
    def test_capacitances_are_kept_as_their_values_alone(self):
        # NOTE: a large layout has millions of capacitances, whose objects and geometry took most of the memory of
        #       an extraction (#995). Onto a resistor network (RC mode) or not, and also on a net without one (B),
        #       the results keep only their values, and those of their parts on the nodes
        for distribute_by_geometry in (False, True):
            with self.subTest(distribute_by_geometry=distribute_by_geometry):
                results = CellExtractionResults(cell_name='Cell', distribute_by_geometry=distribute_by_geometry)
                add_wire_network(results.r_extraction_result, 'A', 'li1', [(0, 0, 'A'), (100, 0, '$1.li1')])
                profile = EdgeCapacitanceProfile(lambda start, stop: 2.0 * (stop - start))
                caps = [OverlapCap(key=OverlapKey('met1', 'A', 'li1', 'B'), cap_value=1.0,
                                   shielded_area=0.0, unshielded_area=0.0, tech_spec=None,
                                   area=box_area(0, 0, 100, 100)),
                        SidewallCap(key=SidewallKey('li1', 'A', 'B'), cap_value=2.0,
                                    distance=0.2, length=0.1, tech_spec=None,
                                    inside_edge=GridSegment(0, 0, 100, 0),
                                    outside_edge=GridSegment(0, 200, 100, 200), profile=profile),
                        SideOverlapCap(key=SideOverlapKey('li1', 'B', 'met1', 'B2'), cap_value=4.0,
                                       inside_edge=GridSegment(0, 0, 100, 0),
                                       outside_edge=GridSegment(0, 300, 100, 300))]
                references = [weakref.ref(o) for o in (*caps, profile)]
                results.add_overlap_cap(caps[0])
                results.add_sidewall_cap(caps[1])
                results.add_sideoverlap_cap(caps[2])
                del caps, profile
                gc.collect()

                self.assertEqual([None] * 4, [reference() for reference in references])
                self.assertEqual([1.0, 2.0, 4.0], [table[key].total() for table, key in (
                    (results.overlap_table, OverlapKey('met1', 'A', 'li1', 'B')),
                    (results.sidewall_table, SidewallKey('li1', 'A', 'B')),
                    (results.sideoverlap_table, SideOverlapKey('li1', 'B', 'met1', 'B2')))])
                self.assertAlmostEqual(7.0, sum(results.summarize().capacitances.values()), places=12)

    def test_resistor_networks_replaced_after_the_first_capacitance_are_refused(self):
        # NOTE: the capacitances go onto the nodes of the networks as they're added, without their geometry,
        #       so the results can't put them onto other networks afterwards
        results = CellExtractionResults(cell_name='Cell', distribute_by_geometry=True)
        add_wire_network(results.r_extraction_result, 'W', 'met1', [(0, 500, 'W'), (100000, 500, '$1.met1')])
        results.add_sidewall_cap(SidewallCap(key=SidewallKey(layer='met1', net1='W', net2='V'),
                                             cap_value=2.0, distance=2.0, length=100.0, tech_spec=None,
                                             inside_edge=GridSegment(0, 1000, 100000, 1000),
                                             outside_edge=GridSegment(0, 3000, 100000, 3000)))
        results.r_extraction_result = pex_result_pb2.RExtractionResult()
        with self.assertRaisesRegex(RuntimeError, 'resistor networks were replaced after capacitances'):
            results.summarize()

    def test_a_later_net_renames_the_nodes_only_before_capacitances_go_onto_them(self):
        # NOTE: a capacitance on the net W.$1.met1 renames the wire junction $1.met1 of W W.$1.met1$1
        #       (see test_summarize_a_node_takes_no_name_of_a_net_without_resistor_network). The capacitances
        #       go onto the nodes by their names as they're added: a later one on that net may rename the nodes
        #       after capacitances between nets without nodes, not after one on the nodes
        def sidewall(net1: str, net2: str) -> SidewallCap:
            return SidewallCap(key=SidewallKey('met1', net1, net2), cap_value=2.0, distance=2.0, length=100.0,
                               tech_spec=None,
                               inside_edge=GridSegment(0, 1000, 100000, 1000),
                               outside_edge=GridSegment(0, 3000, 100000, 3000))

        for first, renamed in ((sidewall('U', 'V'), True), (sidewall('W', 'V'), False)):
            with self.subTest(first=first.key):
                results = CellExtractionResults(cell_name='Cell', distribute_by_geometry=True)
                add_wire_network(results.r_extraction_result, 'W', 'met1', [(0, 500, 'W'), (100000, 500, '$1.met1')])
                results.add_sidewall_cap(first)
                later = sidewall('W', 'W.$1.met1')
                if not renamed:
                    with self.assertRaisesRegex(RuntimeError, "net 'W.\\$1.met1' renames the nodes"):
                        results.add_sidewall_cap(later)
                    self.assertEqual([first.key], list(results.sidewall_table))
                    continue
                results.add_sidewall_cap(later)

                summary = results.summarize()

                self.assertEqual({NetCoupleKey('W', 'W.$1.met1$1'): 10.0}, summary.resistances)
                self.assertEqual({NetCoupleKey('U', 'V'): 2.0,
                                  NetCoupleKey('W.$1.met1', 'W').normed(): 1.0,
                                  NetCoupleKey('W.$1.met1', 'W.$1.met1$1').normed(): 1.0}, summary.capacitances)

    def test_summarize_distributes_the_capacitances_onto_the_nodes_of_the_resistor_network(self):
        # a wire W of 100 µm x 1 µm (DBU 1 nm) with its pin at the left end and a junction at the right end,
        # 2 µm beside it a wire V without resistor network (#211 §8)
        results = CellExtractionResults(cell_name='Cell', distribute_by_geometry=True)
        add_wire_network(results.r_extraction_result, 'W', 'met1', [(0, 500, 'W'), (100000, 500, '$1.met1')])
        results.add_overlap_cap(OverlapCap(key=OverlapKey(layer_top='met1', net_top='W',
                                                          layer_bot='VSUBS', net_bot='VSUBS'),
                                           cap_value=4.0, shielded_area=0.0, unshielded_area=0.0, tech_spec=None,
                                           area=box_area(0, 0, 100000, 1000)))
        results.add_sidewall_cap(SidewallCap(key=SidewallKey(layer='met1', net1='W', net2='V'),
                                             cap_value=2.0, distance=2.0, length=100.0, tech_spec=None,
                                             inside_edge=GridSegment(0, 1000, 100000, 1000),
                                             outside_edge=GridSegment(0, 3000, 100000, 3000)))
        results.add_sideoverlap_cap(SideOverlapCap(key=SideOverlapKey(layer_inside='met1', net_inside='W',
                                                                      layer_outside='VSUBS', net_outside='VSUBS'),
                                                   cap_value=1.0,
                                                   inside_edge=GridSegment(100000, 0, 0, 0),
                                                   outside_edge=GridSegment(100000, -500, 0, -500)))

        summary = results.summarize()

        # NOTE: half of the wire is nearer to each of its nodes (π model)
        expected = {NetCoupleKey('VSUBS', 'W'): 2.5,
                    NetCoupleKey('VSUBS', 'W.$1.met1'): 2.5,
                    NetCoupleKey('V', 'W'): 1.0,
                    NetCoupleKey('V', 'W.$1.met1'): 1.0}
        self.assertEqual(set(expected), set(summary.capacitances))
        for key, capacitance in expected.items():
            self.assertAlmostEqual(capacitance, summary.capacitances[key], places=12)
        self.assertEqual({'W': 'W', 'W.$1.met1': 'W'}, summary.net_by_node)


    def test_summarize_uses_nonuniform_edge_profiles(self):
        # Equal lengths need not carry equal capacitance beside a slanted edge.
        # Both sidewall and fringe contributions must use their integrated share.
        results = CellExtractionResults(cell_name='Cell', distribute_by_geometry=True)
        add_wire_network(results.r_extraction_result, 'W', 'met1', [(0, 500, 'W'), (100000, 500, '$1.met1')])
        results.add_sidewall_cap(SidewallCap(
            key=SidewallKey('met1', 'W', 'V'), cap_value=4.0,
            distance=2.0, length=100.0, tech_spec=None,
            inside_edge=GridSegment(0, 1000, 100000, 1000),
            outside_edge=GridSegment(0, 3000, 100000, 3000),
            profile=EdgeCapacitanceProfile(lambda start, stop: 4.0 * (stop ** 2 - start ** 2))))
        results.add_sideoverlap_cap(SideOverlapCap(
            key=SideOverlapKey('met1', 'W', 'met2', 'V'), cap_value=8.0,
            inside_edge=GridSegment(0, 0, 100000, 0), outside_edge=GridSegment(0, -500, 100000, -500),
            profile=EdgeCapacitanceProfile(lambda start, stop: 8.0 * (stop ** 2 - start ** 2))))

        summary = results.summarize()

        self.assertEqual({NetCoupleKey('V', 'W'): 3.0,
                          NetCoupleKey('V', 'W.$1.met1'): 9.0}, summary.capacitances)

    def test_distribution_needs_no_klayout(self):
        # NOTE: the models of the capacitances hand over their geometry as grid values, so the distribution
        #       onto the resistor networks runs without KLayout, in a fresh process (the tests have loaded it)
        names = ['test_summarize_distributes_the_capacitances_onto_the_nodes_of_the_resistor_network',
                 'test_summarize_uses_nonuniform_edge_profiles',
                 'test_summarize_keeps_the_capacitance_between_each_pair_of_nets']
        result = run_python_script(f"""
import sys
sys.modules['klayout'] = None
import unittest
from tests.rcx25.extraction_results_test import CellExtractionResultsTest
suite = unittest.TestSuite(CellExtractionResultsTest(name) for name in {names!r})
assert unittest.TextTestRunner().run(suite).wasSuccessful()
""")
        self.assertEqual(0, result.returncode, result.stderr)

    def test_summarize_keeps_the_capacitance_between_each_pair_of_nets(self):
        # NOTE: the capacitances are distributed onto the nodes, but their sum per pair of nets is the same
        rng = random.Random(211)

        def box() -> Tuple[int, int, int, int]:
            x, y = rng.randrange(0, 50000), rng.randrange(0, 50000)
            return x, y, x + rng.randrange(100, 20000), y + rng.randrange(100, 20000)

        def edges() -> Tuple[GridSegment, GridSegment]:
            left, bottom, right, top = box()
            return GridSegment(left, bottom, right, bottom), GridSegment(left, top, right, top)

        layer_by_net = {'A': 'met1', 'B': 'met1', 'C': 'met2', 'D': 'met2'}
        results = CellExtractionResults(cell_name='Cell', distribute_by_geometry=True)
        lumped_results = CellExtractionResults(cell_name='Cell', distribute_by_geometry=True)
        for net_name in ('A', 'B', 'C'):  # NOTE: D has no resistor network
            add_wire_network(results.r_extraction_result, net_name, layer_by_net[net_name],
                             [(rng.randrange(0, 70000), rng.randrange(0, 70000), f"$n{i}")
                              for i in range(rng.randrange(1, 8))])
        for _ in range(100):
            net1, net2 = rng.sample(sorted(layer_by_net), 2)
            layer1, layer2 = layer_by_net[net1], layer_by_net[net2]
            area = box_polygon(*box()), box_polygon(*box())
            overlap = OverlapCap(key=OverlapKey(layer_top=layer2, net_top=net2, layer_bot=layer1, net_bot=net1),
                                 cap_value=rng.uniform(0.001, 10.0),
                                 shielded_area=0.0, unshielded_area=0.0, tech_spec=None,
                                 area=area)
            edge1, edge2 = edges()
            sidewall = SidewallCap(key=SidewallKey(layer=layer1, net1=net1, net2=net2),
                                   cap_value=rng.uniform(0.001, 10.0), distance=1.0, length=1.0,
                                   tech_spec=None, inside_edge=edge1, outside_edge=edge2)
            edge1, edge2 = edges()
            fringe = SideOverlapCap(key=SideOverlapKey(layer_inside=layer1, net_inside=net1,
                                                       layer_outside=layer2, net_outside=net2),
                                    cap_value=rng.uniform(0.001, 10.0),
                                    inside_edge=edge1, outside_edge=edge2)
            for r in (results, lumped_results):
                r.add_overlap_cap(overlap)
                r.add_sidewall_cap(sidewall)
                r.add_sideoverlap_cap(fringe)

        distributed = results.summarize()
        lumped = lumped_results.summarize()

        def net_of(node_name: str) -> str:
            return node_name.split('.')[0]

        distributed_by_nets: Dict[NetCoupleKey, float] = defaultdict(float)
        for key, capacitance in distributed.capacitances.items():
            distributed_by_nets[NetCoupleKey(net_of(key.net1), net_of(key.net2)).normed()] += capacitance

        self.assertGreater(len(distributed.capacitances), len(lumped.capacitances))
        self.assertEqual(set(lumped.capacitances), set(distributed_by_nets))
        for key, capacitance in lumped.capacitances.items():
            self.assertAlmostEqual(capacitance, distributed_by_nets[key], delta=1e-12 * capacitance)



    def test_small_capacitances_are_merged_into_larger_ones_between_the_same_nets(self):
        # the nodes A, A.$1 of net A, and B, B.$1 of net B, net C has no resistor network
        net_by_node = {'A': 'A', 'A.$1': 'A', 'B': 'B', 'B.$1': 'B'}
        capacitances = {NetCoupleKey('A', 'B'): 1.0,
                        NetCoupleKey('A.$1', 'B'): 0.5,
                        NetCoupleKey('A.$1', 'B.$1'): 0.00001,  # NOTE: goes to the one on its node A.$1
                        NetCoupleKey('A', 'C'): 0.00002,  # NOTE: goes to the largest, as all are small
                        NetCoupleKey('A.$1', 'C'): 0.00003,
                        NetCoupleKey('B', 'C'): 0.00004}  # NOTE: stays, as the only one between B and C

        merged = merged_small_capacitances(capacitances, net_by_node, min_capacitance=1e-4)

        self.assertEqual({NetCoupleKey('A', 'B'), NetCoupleKey('A.$1', 'B'),
                          NetCoupleKey('A.$1', 'C'), NetCoupleKey('B', 'C')}, set(merged))
        self.assertEqual(1.0, merged[NetCoupleKey('A', 'B')])
        self.assertAlmostEqual(0.50001, merged[NetCoupleKey('A.$1', 'B')], places=15)
        self.assertAlmostEqual(0.00005, merged[NetCoupleKey('A.$1', 'C')], places=15)
        self.assertEqual(0.00004, merged[NetCoupleKey('B', 'C')])

    def test_rounding_does_not_change_where_small_capacitances_go(self):
        # NOTE: the capacitances on symmetric nodes are the same but for rounding, which depends on the order
        #       of the cuts, and moved the small one from one node to the other (#1032)
        net_by_node = {'A.$1': 'A', 'A.$2': 'A', 'B.$1': 'B', 'B.$2': 'B'}
        first, second = NetCoupleKey('A.$1', 'B.$1'), NetCoupleKey('A.$2', 'B.$2')
        between = NetCoupleKey('A.$1', 'B.$2')  # NOTE: on a node of both
        apart = NetCoupleKey('A.$3', 'B.$3')  # NOTE: on a node of neither

        # NOTE: up to the rounding, the first by name, beyond it the larger one
        for case, value, goes_to in (('smaller by the last bit', math.nextafter(1.0, 0.0), first),
                                     ('equal', 1.0, first),
                                     ('larger by the last bit', math.nextafter(1.0, 2.0), first),
                                     ('larger within the rounding', 1.0 + 0.99 * CAPACITANCE_ROUNDING, first),
                                     ('larger beyond the rounding', 1.0 + 1.01 * CAPACITANCE_ROUNDING, second)):
            for small in (between, apart):
                with self.subTest(case, small=small):
                    merged = merged_small_capacitances({first: 1.0, second: value, small: 1e-5},
                                                       {**net_by_node, 'A.$3': 'A', 'B.$3': 'B'}, min_capacitance=1e-4)
                    expected = {first: 1.0, second: value}
                    expected[goes_to] += 1e-5
                    self.assertEqual(expected, merged)
            with self.subTest(case, small='both'):
                merged = merged_small_capacitances({first: 1.0, second: value}, net_by_node, min_capacitance=2.0)
                self.assertEqual({goes_to: 1.0 + value}, merged)

    def test_one_limit_decides_which_capacitances_on_both_nodes_are_the_same(self):
        # NOTE: the small one shares A.$3 with two, and B.$1 with two others. The largest of all is on A.$3. On B.$1,
        #       the first by name is the same as the other there but for rounding, but not as the largest
        net_by_node = {f'{net}.${i}': net for net in ('A', 'B') for i in (1, 2, 3)}
        small = NetCoupleKey('A.$3', 'B.$1')
        goes_to = NetCoupleKey('A.$2', 'B.$1')
        capacitances = {NetCoupleKey('A.$1', 'B.$1'): 1.0 - 1.5 * CAPACITANCE_ROUNDING,
                        goes_to: 1.0 - 0.8 * CAPACITANCE_ROUNDING,
                        NetCoupleKey('A.$3', 'B.$2'): 1.0 - 0.75 * CAPACITANCE_ROUNDING,
                        NetCoupleKey('A.$3', 'B.$3'): 1.0}
        expected = {**capacitances, goes_to: capacitances[goes_to] + 0.0008}
        for order in itertools.permutations([*capacitances.items(), (small, 0.0008)]):
            self.assertEqual(expected, merged_small_capacitances(dict(order), net_by_node, MIN_NODE_CAPACITANCE))

    def test_rounding_does_not_change_which_capacitances_are_small(self):
        net_by_node = {'A.$1': 'A', 'A.$2': 'A'}
        large, limit = NetCoupleKey('A.$1', 'B'), NetCoupleKey('A.$2', 'B')
        for case, value, stays in (('larger by the last bit', math.nextafter(1e-3, 1.0), True),
                                   ('equal', 1e-3, True),
                                   ('smaller by the last bit', math.nextafter(1e-3, 0.0), True),
                                   ('smaller within the rounding', 1e-3 * (1.0 - 0.99 * CAPACITANCE_ROUNDING), True),
                                   ('smaller beyond the rounding', 1e-3 * (1.0 - 1.01 * CAPACITANCE_ROUNDING), False)):
            with self.subTest(case):
                merged = merged_small_capacitances({large: 1.0, limit: value}, net_by_node, min_capacitance=1e-3)
                self.assertEqual({large: 1.0, limit: value} if stays else {large: 1.0 + value}, merged)

    def test_small_capacitances_go_to_kept_ones_around_the_minimum(self):
        # NOTE: both are the same but for rounding, but only the second is large enough to stay. They share no node
        net_by_node = {'A.$1': 'A', 'A.$2': 'A', 'B.$1': 'B', 'B.$2': 'B'}
        small, large = NetCoupleKey('A.$1', 'B.$1'), NetCoupleKey('A.$2', 'B.$2')
        below = MIN_NODE_CAPACITANCE * (1.0 - 1.25 * CAPACITANCE_ROUNDING)
        above = MIN_NODE_CAPACITANCE * (1.0 - 0.5 * CAPACITANCE_ROUNDING)
        for order in itertools.permutations([(small, below), (large, above)]):
            self.assertEqual({large: above + below},
                             merged_small_capacitances(dict(order), net_by_node, MIN_NODE_CAPACITANCE))

    def test_small_capacitances_go_to_the_ones_of_the_rule_around_both_limits(self):
        # NOTE: against the rule as DEVELOPMENT.md has it, comparing each with all others, on few nodes, so that they
        #       share one, both or none. All lie up to two roundings below the minimum, or below a small and a large
        #       value: many are then just small or just stay, and many of the same nets are the same but for rounding,
        #       or only through a third one between them
        rng = random.Random(1032)
        nodes = {f'{net}.${i}': net for net in ('A', 'B') for i in range(1, 5)}
        part_by_node = {**nodes, 'B.$4': 'B.$4'}  # NOTE: a node cut off from its net
        pairs = [NetCoupleKey(a, b).normed() for a, b in itertools.combinations([*nodes, 'C'], 2)]
        for _ in range(500):
            values = rng.choice(((1.0,), (0.3, 5.0)))
            capacitances = {pair: (rng.choice(values) * MIN_NODE_CAPACITANCE
                                   * (1.0 - rng.uniform(0.0, 2.0) * CAPACITANCE_ROUNDING))
                            for pair in rng.sample(pairs, rng.randint(2, len(pairs)))}
            merged = merged_small_capacitances(capacitances, part_by_node, MIN_NODE_CAPACITANCE)
            self.assertEqual(self.merged_by_comparing_all(capacitances, part_by_node), merged, capacitances)
            self.assertAlmostEqual(math.fsum(capacitances.values()), math.fsum(merged.values()), delta=1e-15)

    @staticmethod
    def merged_by_comparing_all(capacitances: Dict[NetCoupleKey, float],
                                part_by_node: Dict[str, str]) -> Dict[NetCoupleKey, float]:
        def first_of_largest(keys: List[NetCoupleKey]) -> NetCoupleKey:
            limit = max(capacitances[key] for key in keys) * (1.0 - CAPACITANCE_ROUNDING)
            return min(key for key in keys if capacitances[key] >= limit)

        keys_by_parts: Dict[FrozenSet[str], List[NetCoupleKey]] = {}
        for key in sorted(capacitances):
            parts = frozenset(part_by_node.get(node, node) for node in (key.net1, key.net2))
            keys_by_parts.setdefault(parts, []).append(key)
        merged: Dict[NetCoupleKey, float] = {}
        for keys in keys_by_parts.values():
            large = [key for key in keys if capacitances[key] >= MIN_NODE_CAPACITANCE * (1.0 - CAPACITANCE_ROUNDING)]
            kept = large or [first_of_largest(keys)]
            merged.update({key: capacitances[key] for key in kept})
            for key in keys:
                if key not in kept:
                    on_its_nodes = [other for other in kept if {other.net1, other.net2} & {key.net1, key.net2}]
                    merged[first_of_largest(on_its_nodes or kept)] += capacitances[key]
        return merged

    def test_small_capacitances_between_many_nodes_go_to_the_largest_one_on_their_nodes_quickly(self):
        # NOTE: comparing each small one with every large one between the same nets is quadratic,
        #       and the netlists of a large design would take minutes (#1020)
        n = 10000
        net_by_node = {**{f'A.${i}': 'A' for i in range(n)}, **{f'B.${i}': 'B' for i in range(n)}}
        # the large one of each pair of nodes A.$i, B.$i, larger with i, and a small one between A.$i and B.$i+1,
        # which goes to the larger of its two neighbors: the one on B.$i+1, but the one on A.$i for the last
        large = {NetCoupleKey(f'A.${i}', f'B.${i}'): 1.0 + i / n for i in range(n)}
        small = {NetCoupleKey(f'A.${i}', f'B.${(i + 1) % n}'): 0.00001 for i in range(n)}

        start = time.perf_counter()
        merged = merged_small_capacitances({**large, **small}, net_by_node, min_capacitance=1e-4)
        self.assertLess(time.perf_counter() - start, 1.0)

        expected = {key: capacitance + 0.00001 for key, capacitance in large.items()}
        expected[NetCoupleKey('A.$0', 'B.$0')] = 1.0
        expected[NetCoupleKey(f'A.${n - 1}', f'B.${n - 1}')] += 0.00001
        self.assertEqual(expected, merged)

    def test_small_capacitances_to_one_node_find_the_first_of_many_equal_ones_quickly(self):
        # NOTE: like the nodes of a power net to the substrate, whose capacitances here only differ by rounding,
        #       and rise with the name, so that each is the largest up to it
        n = 10000
        nodes = [f'A.${i:05}' for i in range(2 * n)]
        large = {NetCoupleKey(node, 'S'): 1.0 + 0.5 * CAPACITANCE_ROUNDING * i / n for i, node in enumerate(nodes[:n])}
        small = {NetCoupleKey(node, 'S'): 0.00001 for node in nodes[n:]}

        start = time.perf_counter()
        merged = merged_small_capacitances({**large, **small}, {node: 'A' for node in nodes}, min_capacitance=1e-4)
        self.assertLess(time.perf_counter() - start, 1.0)

        first = NetCoupleKey(nodes[0], 'S')
        self.assertAlmostEqual(1.0 + n * 0.00001, merged.pop(first), places=9)
        self.assertEqual({key: value for key, value in large.items() if key != first}, merged)

    def test_small_capacitances_are_merged_within_the_parts_of_the_networks(self):
        # the node n3 of the net A on a part of its own, which a resistor or a model join can join to the net
        # (see RNetwork): a capacitance stays on a part that nothing joins, so that the checks find the part
        K = r_network_pb2.RNode.Kind
        cut_off = {NetCoupleKey('A', 'B'): 1.0, NetCoupleKey('A.n3', 'B'): 0.0005}
        joined = {NetCoupleKey('A', 'B'): 1.0005}
        for case, elements, model_joins, expected in (('cut off', [(1, 2)], [], cut_off),
                                                      ('joined by a resistor', [(1, 2), (2, 3)], [], joined),
                                                      ('joined by a model', [(1, 2)], [[2, 3]], joined)):
            with self.subTest(case):
                network = r_network_pb2.RNetwork(net_name='A')
                for node_id in (1, 2, 3):
                    network.nodes.add(node_id=node_id, node_kind=K.KIND_WIRE_JUNCTION, node_name=f'n{node_id}')
                for node_a, node_b in elements:
                    network.elements.add(node_a=r_network_pb2.RNodeRef(node_id=node_a),
                                         node_b=r_network_pb2.RNodeRef(node_id=node_b), resistance=1.0)
                for node_ids in model_joins:
                    network.model_joins.add(node_ids=node_ids)

                summary = summarize_networks([network], {NetCoupleKey('A', 'B'): 1.0,
                                                         NetCoupleKey('A.n3', 'B'): 0.0005}, {'A', 'B'}, {})

                self.assertEqual(set(expected), set(summary.capacitances))
                for key, capacitance in expected.items():
                    self.assertAlmostEqual(capacitance, summary.capacitances[key], delta=1e-15 * capacitance)

    def test_summarize_overlap(self):
        results = CellExtractionResults(cell_name='Cell')

        ovk1a = OverlapKey(layer_top='m2',
                           net_top='net_top',
                           layer_bot='m1',
                           net_bot='net_bot')

        ovk1b = OverlapKey(layer_top='m2',
                           net_top='net_top',
                           layer_bot='m1',
                           net_bot='net_bot')

        ovk2 = OverlapKey(layer_top='m3',
                           net_top='net_top',
                           layer_bot='m1',
                           net_bot='net_bot')

        ovc1a = OverlapCap(key=ovk1a,
                           cap_value=10.0,
                           shielded_area=20.0,
                           unshielded_area=30.0,
                           tech_spec=None)

        ovc1b = OverlapCap(key=ovk1b,
                           cap_value=11.0,
                           shielded_area=21.0,
                           unshielded_area=31.0,
                           tech_spec=None)

        ovc2 = OverlapCap(key=ovk2,
                          cap_value=12.0,
                          shielded_area=22.0,
                          unshielded_area=32.0,
                          tech_spec=None)

        results.add_overlap_cap(ovc1a)
        results.add_overlap_cap(ovc2)
        results.add_overlap_cap(ovc1b)

        summary = results.summarize()
        obtained_cap_value = summary.capacitances[NetCoupleKey('net_top', 'net_bot').normed()]
        expected_cap_value = ovc1a.cap_value + ovc1b.cap_value + ovc2.cap_value
        self.assertEqual(expected_cap_value, obtained_cap_value)

    def test_summarize_sidewall(self):
        results = CellExtractionResults(cell_name='Cell')

        k1a = SidewallKey(layer='m2',
                          net1='net1',
                          net2='net2')

        k1b = SidewallKey(layer='m2',
                          net1='net2',
                          net2='net1')

        k2 = SidewallKey(layer='m3',
                         net1='net1',
                         net2='net3')

        c1a = SidewallCap(key=k1a,
                          cap_value=10.0,
                          distance=20.0,
                          length=30.0,
                          tech_spec=None)

        c1b = SidewallCap(key=k1b,
                          cap_value=11.0,
                          distance=21.0,
                          length=31.0,
                          tech_spec=None)

        c2 = SidewallCap(key=k2,
                         cap_value=12.0,
                         distance=22.0,
                         length=32.0,
                         tech_spec=None)

        results.add_sidewall_cap(c1a)
        results.add_sidewall_cap(c1b)
        results.add_sidewall_cap(c2)

        summary = results.summarize()

        obtained_cap_value = summary.capacitances[NetCoupleKey('net1', 'net2').normed()]
        expected_cap_value = c1a.cap_value + c1b.cap_value
        self.assertEqual(expected_cap_value, obtained_cap_value)

        obtained_cap_value = summary.capacitances[NetCoupleKey('net1', 'net3').normed()]
        expected_cap_value = c2.cap_value
        self.assertEqual(expected_cap_value, obtained_cap_value)

    def test_summarize_sideoverlap(self):
        results = CellExtractionResults(cell_name='Cell')

        k1a = SideOverlapKey(layer_inside='m2',
                             net_inside='net2',
                             layer_outside='m1',
                             net_outside='net1')

        k1b = SideOverlapKey(layer_inside='m1',
                             net_inside='net1',
                             layer_outside='m2',
                             net_outside='net2')

        k2 = SideOverlapKey(layer_inside='m3',
                            net_inside='net3',
                            layer_outside='m1',
                            net_outside='net1')

        c1a = SideOverlapCap(key=k1a,
                             cap_value=10.0)

        c1b = SideOverlapCap(key=k1b,
                             cap_value=10.0)

        c2 = SideOverlapCap(key=k2,
                            cap_value=10.0)

        results.add_sideoverlap_cap(c1a)
        results.add_sideoverlap_cap(c1b)
        results.add_sideoverlap_cap(c2)

        summary = results.summarize()

        obtained_cap_value = summary.capacitances[NetCoupleKey('net1', 'net2').normed()]
        expected_cap_value = c1a.cap_value + c1b.cap_value
        self.assertEqual(expected_cap_value, obtained_cap_value)

        obtained_cap_value = summary.capacitances[NetCoupleKey('net1', 'net3').normed()]
        expected_cap_value = c2.cap_value
        self.assertEqual(expected_cap_value, obtained_cap_value)

    def test_summarize_resistances_between_the_same_nodes_are_in_parallel(self):
        # a wire with pin A at both ends, and pin B at a stub in the middle:
        # both pins A are one node in the netlist, so each half of the wire is in parallel to the other
        results = CellExtractionResults(cell_name='Cell')
        network = results.r_extraction_result.networks.add()
        network.net_name = 'A,B'
        for node_id, kind, node_name in ((1, r_network_pb2.RNode.Kind.KIND_PIN, 'A'),
                                         (2, r_network_pb2.RNode.Kind.KIND_PIN, 'A'),
                                         (3, r_network_pb2.RNode.Kind.KIND_WIRE_JUNCTION, '$1.16'),
                                         (4, r_network_pb2.RNode.Kind.KIND_PIN, 'B')):
            node = network.nodes.add(node_id=node_id, node_kind=kind, node_name=node_name)
            if kind == r_network_pb2.RNode.Kind.KIND_WIRE_JUNCTION:
                node.net_name = f"{network.net_name}.{node_name}"
        for node_a, node_b, resistance in ((1, 3, 426.667), (2, 3, 413.867), (3, 4, 72.533)):
            element = network.elements.add(resistance=resistance)
            element.node_a.node_id = node_a
            element.node_b.node_id = node_b

        summary = results.summarize()

        # NOTE: no pin carries the net's name A,B, so the wire junction does
        self.assertEqual({NetCoupleKey('A', 'A,B'), NetCoupleKey('A,B', 'B')},
                         set(summary.resistances.keys()))
        self.assertAlmostEqual(426.667 * 413.867 / (426.667 + 413.867),
                               summary.resistances[NetCoupleKey('A', 'A,B')])
        self.assertAlmostEqual(72.533, summary.resistances[NetCoupleKey('A,B', 'B')])

    def test_summarize_skips_resistances_between_pins_with_the_same_label(self):
        # e.g. output Y of sky130_fd_sc_hd__inv_1, which has two labels:
        # both pins Y are one node in the netlist, so the element between them is shorted
        results = CellExtractionResults(cell_name='Cell')
        network = results.r_extraction_result.networks.add()
        network.net_name = 'Y'
        for node_id, kind, node_name in ((1, r_network_pb2.RNode.Kind.KIND_PIN, 'Y'),
                                         (2, r_network_pb2.RNode.Kind.KIND_PIN, 'Y'),
                                         (3, r_network_pb2.RNode.Kind.KIND_DEVICE_TERMINAL, '$0.3')):
            node = network.nodes.add(node_id=node_id, node_kind=kind, node_name=node_name)
            if kind == r_network_pb2.RNode.Kind.KIND_DEVICE_TERMINAL:
                node.net_name = f"{network.net_name}.{node_name}"
        for node_a, node_b, resistance in ((1, 2, 18.981), (2, 3, 5.0)):
            element = network.elements.add(resistance=resistance)
            element.node_a.node_id = node_a
            element.node_b.node_id = node_b

        summary = results.summarize()

        self.assertEqual({NetCoupleKey('Y', 'Y.$0.3'): 5.0}, summary.resistances)

    @staticmethod
    def add_network(results: CellExtractionResults,
                    net_name: str,
                    nodes: List[Tuple],
                    elements: List[Tuple[int, int, float]],
                    substrate_joined_node_ids: Sequence[int] = ()):
        """
        :param nodes: (node ID, kind, node name[, (device ID, terminal ID)])
        """
        network = results.r_extraction_result.networks.add(net_name=net_name,
                                                           substrate_joined_node_ids=substrate_joined_node_ids)
        for node_id, kind, node_name, *terminal in nodes:
            node = network.nodes.add(node_id=node_id, node_kind=kind, node_name=node_name)
            if kind != r_network_pb2.RNode.Kind.KIND_PIN:
                node.net_name = f"{net_name}.{node_name}"
            if terminal:
                node.device_terminal.device_id, node.device_terminal.terminal_id = terminal[0]
        for node_a, node_b, resistance in elements:
            element = network.elements.add(resistance=resistance)
            element.node_a.node_id = node_a
            element.node_b.node_id = node_b

    def test_summarize_device_terminals_and_the_node_carrying_the_net_name(self):
        # a net without a pin: device 3 and device 5 (with 2 ports for one terminal) on a wire
        K = r_network_pb2.RNode.Kind
        results = CellExtractionResults(cell_name='Cell')
        self.add_network(results, '$2',
                         nodes=[(1, K.KIND_DEVICE_TERMINAL, 'P0.12', (5, 2)),
                                (2, K.KIND_WIRE_JUNCTION, '$0.12'),
                                (3, K.KIND_DEVICE_TERMINAL, 'P0.13', (3, 0)),
                                (4, K.KIND_DEVICE_TERMINAL, 'P1.12', (5, 2))],
                         elements=[(1, 2, 10.0), (2, 3, 20.0), (4, 2, 30.0)])

        summary = results.summarize()

        # NOTE: the first device terminal carries the net's name,
        #       and the ports of one terminal are one node (so their elements are in parallel)
        self.assertEqual({DeviceTerminalKey(3, 0): '$2',
                          DeviceTerminalKey(5, 2): '$2.P0.12'}, summary.device_terminal_nodes)
        self.assertEqual({NetCoupleKey('$2', '$2.$0.12'): 20.0,
                          NetCoupleKey('$2.$0.12', '$2.P0.12'): 7.5}, summary.resistances)

    def test_summarize_a_pin_carries_the_net_name(self):
        K = r_network_pb2.RNode.Kind
        results = CellExtractionResults(cell_name='Cell')
        self.add_network(results, 'G',
                         nodes=[(1, K.KIND_PIN, 'G'),
                                (2, K.KIND_DEVICE_TERMINAL, 'P0.16', (1, 1))],
                         elements=[(1, 2, 100.0)])

        summary = results.summarize()

        self.assertEqual({DeviceTerminalKey(1, 1): 'G.P0.16'}, summary.device_terminal_nodes)
        self.assertEqual({NetCoupleKey('G', 'G.P0.16'): 100.0}, summary.resistances)

    def test_summarize_the_pins_of_a_net_of_one_label_are_its_node(self):
        # NOTE: another net has the label D too, so this one is called D$1 (#211 §10)
        K = r_network_pb2.RNode.Kind
        results = CellExtractionResults(cell_name='Cell')
        self.add_network(results, 'D$1',
                         nodes=[(1, K.KIND_PIN, 'D'),
                                (2, K.KIND_WIRE_JUNCTION, '$1.Metal1'),
                                (3, K.KIND_DEVICE_TERMINAL, 'P0.nSD', (1, 2))],
                         elements=[(1, 2, 0.488), (2, 3, 17.0)])

        summary = results.summarize()

        self.assertEqual({DeviceTerminalKey(1, 2): 'D$1.P0.nSD'}, summary.device_terminal_nodes)
        self.assertEqual({NetCoupleKey('D$1', 'D$1.$1.Metal1'): 0.488,
                          NetCoupleKey('D$1.$1.Metal1', 'D$1.P0.nSD'): 17.0}, summary.resistances)

    def test_summarize_a_net_of_several_labels_has_a_port_per_label(self):
        # a drain wire with the labels D and X at its ends (#211 §11)
        K = r_network_pb2.RNode.Kind
        results = CellExtractionResults(cell_name='Cell')
        self.add_network(results, 'D,X',
                         nodes=[(1, K.KIND_PIN, 'D'),
                                (2, K.KIND_WIRE_JUNCTION, '$1.Metal1'),
                                (3, K.KIND_PIN, 'X'),
                                (4, K.KIND_DEVICE_TERMINAL, 'P0.nSD', (1, 2))],
                         elements=[(1, 2, 0.488), (2, 3, 0.089), (2, 4, 17.0)])

        summary = results.summarize()

        self.assertEqual({'D,X': ['D', 'X']}, summary.label_ports)
        # NOTE: no pin carries the net's name, so the device terminal does
        self.assertEqual({DeviceTerminalKey(1, 2): 'D,X'}, summary.device_terminal_nodes)
        self.assertEqual({NetCoupleKey('D', 'D,X.$1.Metal1'): 0.488,
                          NetCoupleKey('D,X.$1.Metal1', 'X'): 0.089,
                          NetCoupleKey('D,X', 'D,X.$1.Metal1'): 17.0}, summary.resistances)

    def test_summarize_the_port_of_a_label_has_a_unique_name(self):
        # the label D is the name of another net too
        K = r_network_pb2.RNode.Kind
        results = CellExtractionResults(cell_name='Cell')
        self.add_network(results, 'D',
                         nodes=[(1, K.KIND_PIN, 'D'),
                                (2, K.KIND_WIRE_JUNCTION, '$1.Metal1')],
                         elements=[(1, 2, 0.5)])
        self.add_network(results, 'D,X',
                         nodes=[(1, K.KIND_PIN, 'D'),
                                (2, K.KIND_PIN, 'X')],
                         elements=[(1, 2, 0.6)])

        summary = results.summarize()

        self.assertEqual({'D,X': ['D$1', 'X']}, summary.label_ports)
        self.assertEqual({NetCoupleKey('D', 'D.$1.Metal1'): 0.5,
                          NetCoupleKey('D$1', 'X'): 0.6,
                          NetCoupleKey('D$1', 'D,X'): LABEL_TIE_RESISTANCE}, summary.resistances)

    def test_summarize_a_node_that_is_no_port_has_a_name_of_no_other_node(self):
        # the names of the wire junctions n3, b.c and n5 of the net A are those of the pin A.n3 of A,
        # of the wire junction c of the net A.b and, but for the case, of the net a.n5, which the netlist would join
        K = r_network_pb2.RNode.Kind
        results = CellExtractionResults(cell_name='Cell')
        self.add_network(results, 'A',
                         nodes=[(1, K.KIND_PIN, 'A'),
                                (2, K.KIND_PIN, 'A.n3'),
                                (3, K.KIND_WIRE_JUNCTION, 'n3'),
                                (4, K.KIND_WIRE_JUNCTION, 'b.c'),
                                (5, K.KIND_WIRE_JUNCTION, 'n5')],
                         elements=[(1, 2, 1.0), (1, 3, 2.0), (1, 4, 3.0), (1, 5, 4.0)])
        self.add_network(results, 'A.b',
                         nodes=[(1, K.KIND_PIN, 'A.b'),
                                (2, K.KIND_WIRE_JUNCTION, 'c')],
                         elements=[(1, 2, 5.0)])
        self.add_network(results, 'a.n5',
                         nodes=[(1, K.KIND_PIN, 'a.n5'),
                                (2, K.KIND_WIRE_JUNCTION, 'x')],
                         elements=[(1, 2, 6.0)])

        summary = results.summarize()

        # NOTE: numbered like the ports (see unique_name), the networks in the order of their names
        self.assertEqual({NetCoupleKey('A', 'A.n3'): 1.0,
                          NetCoupleKey('A', 'A.n3$1'): 2.0,
                          NetCoupleKey('A', 'A.b.c'): 3.0,
                          NetCoupleKey('A', 'A.n5$1'): 4.0,
                          NetCoupleKey('A.b', 'A.b.c$1'): 5.0,
                          NetCoupleKey('a.n5', 'a.n5.x'): 6.0}, summary.resistances)

    def test_summarize_a_node_takes_no_name_of_a_net_without_resistor_network(self):
        # the wire junction $1.met1 of W would be W.$1.met1, the name of a net without resistor network, also but
        # for the case: of a net beside W, whose half of the sidewall capacitance the summary would drop as one of
        # a node to itself, and of a net of the circuit alone, which the netlist would join to W
        for net_name, of_capacitance in [('W.$1.met1', True), ('w.$1.MET1', True),
                                         ('W.$1.met1', False), ('w.$1.MET1', False)]:
            with self.subTest(net_name=net_name, of_capacitance=of_capacitance):
                # NOTE: the nets that the capacitances name are nets of the circuit, which it needn't name
                other = net_name if of_capacitance else 'V'
                results = CellExtractionResults(cell_name='Cell', distribute_by_geometry=True,
                                                circuit_net_names=frozenset() if of_capacitance
                                                else frozenset({'W', 'V', net_name}))
                add_wire_network(results.r_extraction_result, 'W', 'met1', [(0, 500, 'W'), (100000, 500, '$1.met1')])
                results.add_sidewall_cap(SidewallCap(key=SidewallKey('met1', 'W', other),
                                                     cap_value=2.0, distance=2.0, length=100.0, tech_spec=None,
                                                     inside_edge=GridSegment(0, 1000, 100000, 1000),
                                                     outside_edge=GridSegment(0, 3000, 100000, 3000)))

                summary = results.summarize()

                self.assertEqual({NetCoupleKey('W', 'W.$1.met1$1'): 10.0}, summary.resistances)
                self.assertEqual({NetCoupleKey(other, 'W').normed(): 1.0,
                                  NetCoupleKey(other, 'W.$1.met1$1').normed(): 1.0}, summary.capacitances)

    def test_summarize_names_the_ports_of_labels_alike_whichever_nets_have_resistor_networks(self):
        # the nets A,B and A,C have the label A, whose port is A of the net first by name, A$1 of the other:
        # also with one of the networks left out (e.g. with --exclude-net) or both (--mode C and CC), where the port
        # A of the other net would drive the net of A$1 in a positional call (#1063)
        K = r_network_pb2.RNode.Kind
        port_labels = {'A,B': ['A', 'B'], 'A,C': ['A', 'C']}
        resistance_by_net = {'A,B': 1.0, 'A,C': 2.0}
        # NOTE: the resistances of each net, with its network between its two pins, the first tied to the net,
        #       and without, of the ties of its ports to the net
        with_network = {'A,B': {NetCoupleKey('A', 'B'): 1.0, NetCoupleKey('A', 'A,B'): LABEL_TIE_RESISTANCE},
                        'A,C': {NetCoupleKey('A$1', 'C'): 2.0, NetCoupleKey('A$1', 'A,C'): LABEL_TIE_RESISTANCE}}
        without_network = {'A,B': {NetCoupleKey('A', 'A,B'): LABEL_TIE_RESISTANCE,
                                   NetCoupleKey('A,B', 'B'): LABEL_TIE_RESISTANCE},
                           'A,C': {NetCoupleKey('A$1', 'A,C'): LABEL_TIE_RESISTANCE,
                                   NetCoupleKey('A,C', 'C'): LABEL_TIE_RESISTANCE}}
        for networks in [('A,B', 'A,C'), ('A,C',), ('A,B',), ()]:
            with self.subTest(networks=networks):
                results = CellExtractionResults(cell_name='Cell', circuit_net_names=frozenset(port_labels),
                                                circuit_port_labels=port_labels)
                for net_name in networks:
                    first, second = port_labels[net_name]
                    self.add_network(results, net_name,
                                     nodes=[(1, K.KIND_PIN, first), (2, K.KIND_PIN, second)],
                                     elements=[(1, 2, resistance_by_net[net_name])])

                summary = results.summarize()

                self.assertEqual({'A,B': ['A', 'B'], 'A,C': ['A$1', 'C']}, summary.label_ports)
                expected: Dict[NetCoupleKey, float] = {}
                for net_name in port_labels:
                    expected.update((with_network if net_name in networks else without_network)[net_name])
                self.assertEqual(expected, summary.resistances)

    def test_summarize_a_node_takes_no_name_of_a_port_of_a_net_without_resistor_network(self):
        # the wire junction n3 of W would be W.n3, the name of the port of the label W.n3 of the net W.n3,X:
        # the port keeps its name whether its net has a resistor network or not, and the junction its own,
        # in the capacitances on it, their references in the saved result and the locations of DSPF netlists (#1063)
        # NOTE: imported here, as the distribution runs without KLayout (see test_distribution_needs_no_klayout)
        from kpex.rcx25.dspf_netlist import NodeLocations
        from kpex.rcx25.extraction_result import rcx25_pex_result, rcx25_result_summary
        from kpex_protobuf.kpex.result.pex_result_pb2 import ExtractionInputProvenance, RCX25ExtractionSettings

        K = r_network_pb2.RNode.Kind
        port_labels = {'W.n3,X': ['W.n3', 'X']}
        for with_network in (True, False):
            with self.subTest(with_network=with_network):
                results = CellExtractionResults(cell_name='Cell', distribute_by_geometry=True,
                                                circuit_net_names=frozenset({'V', 'W', 'W.n3,X'}),
                                                circuit_port_labels=port_labels)
                add_wire_network(results.r_extraction_result, 'W', 'met1', [(0, 500, 'W'), (100000, 500, 'n3')])
                if with_network:
                    self.add_network(results, 'W.n3,X', nodes=[(1, K.KIND_PIN, 'W.n3'), (2, K.KIND_PIN, 'X')],
                                     elements=[(1, 2, 3.0)])
                results.add_sidewall_cap(SidewallCap(key=SidewallKey('met1', 'W', 'V'),
                                                     cap_value=2.0, distance=2.0, length=100.0, tech_spec=None,
                                                     inside_edge=GridSegment(0, 1000, 100000, 1000),
                                                     outside_edge=GridSegment(0, 3000, 100000, 3000)))

                summary = results.summarize()

                self.assertEqual({'W.n3,X': ['W.n3', 'X']}, summary.label_ports)
                ties = {NetCoupleKey('W.n3', 'W.n3,X'): LABEL_TIE_RESISTANCE}
                ties.update({NetCoupleKey('W.n3', 'X'): 3.0} if with_network
                            else {NetCoupleKey('W.n3,X', 'X'): LABEL_TIE_RESISTANCE})
                self.assertEqual({NetCoupleKey('W', 'W.n3$1'): 10.0, **ties}, summary.resistances)
                self.assertEqual({NetCoupleKey('V', 'W'): 1.0, NetCoupleKey('V', 'W.n3$1'): 1.0}, summary.capacitances)

                result = rcx25_pex_result(cell_name='Cell', r_result=results.r_extraction_result,
                                          capacitances=results.distributed_capacitances(),
                                          node_names_by_net=results.node_names(results.net_names()),
                                          substrate_net_name=None, settings=RCX25ExtractionSettings(),
                                          exclusions=None, white_boxed_device_ids=[], database_unit_um=0.001,
                                          inputs=ExtractionInputProvenance())
                replayed = rcx25_result_summary(result, results.net_names(), port_labels)
                self.assertEqual(summary.resistances, replayed.resistances)
                self.assertEqual(set(summary.capacitances), set(replayed.capacitances))
                locations = NodeLocations.from_networks(result.top_cell_extraction_result.r_result.networks, 0.001,
                                                        results.node_names(results.net_names()))
                self.assertEqual({'W', 'W.n3$1'}, set(locations.by_node_name))

    def test_nodes_are_named_again_only_for_other_net_names_or_networks(self):
        K = r_network_pb2.RNode.Kind
        nodes = [(1, K.KIND_PIN, 'W'), (2, K.KIND_WIRE_JUNCTION, 'n3')]
        results = CellExtractionResults(cell_name='Cell', circuit_net_names=frozenset({'V', 'W'}))
        self.add_network(results, 'W', nodes=nodes, elements=[(1, 2, 3.0)])

        names = results.node_names(results.net_names())
        self.assertEqual({1: 'W', 2: 'W.n3'}, names['W'].by_node_id)
        self.assertIs(names, results.node_names(frozenset({'W', 'V'})))

        # NOTE: a net of the name of the node, so that the node gets another one
        avoiding = results.node_names(results.net_names() | {'W.n3'})
        self.assertEqual({1: 'W', 2: 'W.n3$1'}, avoiding['W'].by_node_id)
        self.assertEqual({1: 'W', 2: 'W.n3'}, results.node_names(results.net_names())['W'].by_node_id)

        results.r_extraction_result = pex_result_pb2.RExtractionResult()
        self.add_network(results, 'V', nodes=[(1, K.KIND_PIN, 'V')], elements=[])
        self.assertEqual(['V'], list(results.node_names(results.net_names())))

    def test_summarize_the_port_of_a_label_is_unique_regardless_of_case(self):
        # the label D is the name of the net d too, for SPICE, which reads names case-insensitively
        K = r_network_pb2.RNode.Kind
        results = CellExtractionResults(cell_name='Cell')
        self.add_network(results, 'd',
                         nodes=[(1, K.KIND_PIN, 'd'),
                                (2, K.KIND_WIRE_JUNCTION, '$1.Metal1')],
                         elements=[(1, 2, 0.5)])
        self.add_network(results, 'D,X',
                         nodes=[(1, K.KIND_PIN, 'D'),
                                (2, K.KIND_PIN, 'X')],
                         elements=[(1, 2, 0.6)])

        summary = results.summarize()

        self.assertEqual({'D,X': ['D$1', 'X']}, summary.label_ports)

    def test_summarize_a_net_of_labels_only_is_tied_to_its_first_label(self):
        # a wire between the labels A and B: no node carries the net's name A,B,
        # so the node of A is tied to it, rather than leaving the net (e.g. its capacitances) off the network
        K = r_network_pb2.RNode.Kind
        results = CellExtractionResults(cell_name='Cell')
        self.add_network(results, 'A,B',
                         nodes=[(1, K.KIND_PIN, 'A'),
                                (2, K.KIND_PIN, 'B')],
                         elements=[(1, 2, 3.823)])

        summary = results.summarize()

        self.assertEqual({'A,B': ['A', 'B']}, summary.label_ports)
        self.assertEqual({NetCoupleKey('A', 'B'): 3.823,
                          NetCoupleKey('A', 'A,B'): LABEL_TIE_RESISTANCE}, summary.resistances)

    def test_summarize_labels_on_one_node_are_tied(self):
        # NOTE: each label is a port, so the port of X is tied to the node of D (#211 §11)
        K = r_network_pb2.RNode.Kind
        results = CellExtractionResults(cell_name='Cell')
        self.add_network(results, 'D,X',
                         nodes=[(1, K.KIND_PIN, 'D'),
                                (2, K.KIND_PIN, 'X'),
                                (3, K.KIND_WIRE_JUNCTION, '$1.Metal1')],
                         elements=[(1, 2, 0.0), (2, 3, 0.488)])

        summary = results.summarize()

        self.assertEqual({'D,X': ['D', 'X']}, summary.label_ports)
        self.assertEqual({NetCoupleKey('D', 'D,X'): 0.488,
                          NetCoupleKey('D', 'X'): LABEL_TIE_RESISTANCE}, summary.resistances)

    def test_summarize_nodes_joined_without_resistance_are_one_node(self):
        # NOTE: a simulator can't solve for a resistor of 0 Ω, so no such resistor must be written
        K = r_network_pb2.RNode.Kind
        results = CellExtractionResults(cell_name='Cell')
        self.add_network(results, '$2',
                         nodes=[(1, K.KIND_DEVICE_TERMINAL, 'P0.12', (1, 2)),
                                (2, K.KIND_WIRE_JUNCTION, '$0.12'),
                                (3, K.KIND_WIRE_JUNCTION, '$1.17'),
                                (4, K.KIND_DEVICE_TERMINAL, 'P1.12', (2, 0)),
                                (5, K.KIND_WIRE_JUNCTION, '$2.12')],
                         elements=[(1, 2, 0.0), (2, 3, 209.667), (3, 5, 100.0), (5, 4, 0.0)])
        self.add_network(results, 'VGND',
                         nodes=[(1, K.KIND_PIN, 'VGND'),
                                (2, K.KIND_WIRE_JUNCTION, '$5.26'),
                                (3, K.KIND_WIRE_JUNCTION, '$4.18')],
                         elements=[(1, 2, 0.0), (2, 3, 9.3)])

        summary = results.summarize()

        # NOTE: a group of nodes is named after its pin, otherwise its device terminal's port,
        #       but the first device terminal carries the net's name
        self.assertEqual({DeviceTerminalKey(1, 2): '$2',
                          DeviceTerminalKey(2, 0): '$2.P1.12'}, summary.device_terminal_nodes)
        self.assertEqual({NetCoupleKey('$2', '$2.$1.17'): 209.667,
                          NetCoupleKey('$2.$1.17', '$2.P1.12'): 100.0,
                          NetCoupleKey('VGND', 'VGND.$4.18'): 9.3}, summary.resistances)

    def test_summarize_each_piece_joined_by_the_substrate_is_on_the_net(self):
        # 2 Metal1 rings on taps, with a device terminal each, and no metal between them
        K = r_network_pb2.RNode.Kind
        results = CellExtractionResults(cell_name='Cell')
        self.add_network(results, 'sub!',
                         nodes=[(1, K.KIND_DEVICE_TERMINAL, 'P0.Metal1', (1, 2)),
                                (2, K.KIND_WIRE_JUNCTION, '$0.Metal1'),
                                (3, K.KIND_DEVICE_TERMINAL, 'P1.Metal1', (2, 2)),
                                (4, K.KIND_WIRE_JUNCTION, '$1.Metal1')],
                         elements=[(1, 2, 10.0), (3, 4, 20.0)],
                         substrate_joined_node_ids=[1, 2, 3, 4])

        summary = results.summarize()

        # NOTE: no resistor between them, the resistors within each stay
        self.assertEqual({DeviceTerminalKey(1, 2): 'sub!',
                          DeviceTerminalKey(2, 2): 'sub!'}, summary.device_terminal_nodes)
        self.assertEqual({NetCoupleKey('sub!', 'sub!.$0.Metal1'): 10.0,
                          NetCoupleKey('sub!', 'sub!.$1.Metal1'): 20.0}, summary.resistances)
        self.assertEqual(['sub!'], results.nets_joined_by_substrate())

    def test_summarize_a_piece_is_on_the_net_at_its_node_on_the_tap(self):
        # NOTE: the first device terminal of the piece is on the Metal2, the contacts over the tap under the Metal1,
        #       so the resistance between them stays
        K = r_network_pb2.RNode.Kind
        results = CellExtractionResults(cell_name='Cell')
        self.add_network(results, 'sub!',
                         nodes=[(1, K.KIND_DEVICE_TERMINAL, 'P0.Metal2', (1, 2)),
                                (2, K.KIND_WIRE_JUNCTION, '$0.Metal1'),
                                (3, K.KIND_WIRE_JUNCTION, '$1.Metal1'),
                                (4, K.KIND_WIRE_JUNCTION, '$2.Metal1')],
                         elements=[(1, 2, 9.0), (3, 4, 20.0)],
                         substrate_joined_node_ids=[2, 3, 4])

        summary = results.summarize()

        self.assertEqual({DeviceTerminalKey(1, 2): 'sub!.P0.Metal2'}, summary.device_terminal_nodes)
        self.assertEqual({NetCoupleKey('sub!', 'sub!.P0.Metal2'): 9.0,
                          NetCoupleKey('sub!', 'sub!.$2.Metal1'): 20.0}, summary.resistances)

    def test_summarize_a_piece_the_substrate_does_not_join_has_no_path_to_the_net(self):
        # NOTE: the piece that is first by its node names stays off the net, for check_rc_netlist to report it,
        #       rather than carrying its name, which would report the piece on the taps instead
        K = r_network_pb2.RNode.Kind
        results = CellExtractionResults(cell_name='Cell')
        self.add_network(results, 'sub!',
                         nodes=[(1, K.KIND_WIRE_JUNCTION, '$0.Metal1'),
                                (2, K.KIND_WIRE_JUNCTION, '$1.Metal1'),
                                (3, K.KIND_WIRE_JUNCTION, '$2.Metal1'),
                                (4, K.KIND_WIRE_JUNCTION, '$3.Metal1')],
                         elements=[(1, 2, 10.0), (3, 4, 20.0)],
                         substrate_joined_node_ids=[3, 4])

        summary = results.summarize()

        self.assertEqual({NetCoupleKey('sub!.$0.Metal1', 'sub!.$1.Metal1'): 10.0,
                          NetCoupleKey('sub!', 'sub!.$3.Metal1'): 20.0}, summary.resistances)
        self.assertEqual([], results.nets_joined_by_substrate())

    def test_summarize_a_piece_with_the_pin_of_the_net_keeps_it_as_its_only_node_on_the_net(self):
        # NOTE: a second node of that name would short the resistance between them
        K = r_network_pb2.RNode.Kind
        results = CellExtractionResults(cell_name='Cell')
        self.add_network(results, 'VSS',
                         nodes=[(1, K.KIND_PIN, 'VSS'),
                                (2, K.KIND_WIRE_JUNCTION, '$0.Metal1'),
                                (3, K.KIND_WIRE_JUNCTION, '$1.Metal1'),
                                (4, K.KIND_WIRE_JUNCTION, '$2.Metal1')],
                         elements=[(1, 2, 10.0), (3, 4, 20.0)],
                         substrate_joined_node_ids=[2, 3, 4])

        summary = results.summarize()

        self.assertEqual({NetCoupleKey('VSS', 'VSS.$0.Metal1'): 10.0,
                          NetCoupleKey('VSS', 'VSS.$2.Metal1'): 20.0}, summary.resistances)
        self.assertEqual(['VSS'], results.nets_joined_by_substrate())

    def test_summarize_pieces_with_pins_of_one_label_are_joined_by_their_name(self):
        # NOTE: nothing is left to the substrate, e.g. the rails of a block of standard cells, joined by their labels
        K = r_network_pb2.RNode.Kind
        results = CellExtractionResults(cell_name='Cell')
        self.add_network(results, 'VSS',
                         nodes=[(1, K.KIND_PIN, 'VSS'),
                                (2, K.KIND_WIRE_JUNCTION, '$0.Metal1'),
                                (3, K.KIND_PIN, 'VSS'),
                                (4, K.KIND_WIRE_JUNCTION, '$1.Metal1')],
                         elements=[(1, 2, 10.0), (3, 4, 20.0)],
                         substrate_joined_node_ids=[2, 4])

        summary = results.summarize()

        self.assertEqual({NetCoupleKey('VSS', 'VSS.$0.Metal1'): 10.0,
                          NetCoupleKey('VSS', 'VSS.$1.Metal1'): 20.0}, summary.resistances)
        self.assertEqual([], results.nets_joined_by_substrate())

    def test_summarize_pieces_of_different_labels_joined_by_the_substrate_are_on_the_net(self):
        K = r_network_pb2.RNode.Kind
        results = CellExtractionResults(cell_name='Cell')
        self.add_network(results, 'A,B',
                         nodes=[(1, K.KIND_PIN, 'A'),
                                (2, K.KIND_WIRE_JUNCTION, '$0.Metal1'),
                                (3, K.KIND_PIN, 'B'),
                                (4, K.KIND_WIRE_JUNCTION, '$1.Metal1')],
                         elements=[(1, 2, 10.0), (3, 4, 20.0)],
                         substrate_joined_node_ids=[2, 4])

        summary = results.summarize()

        self.assertEqual({'A,B': ['A', 'B']}, summary.label_ports)
        self.assertEqual({NetCoupleKey('A', 'A,B'): 10.0,
                          NetCoupleKey('A,B', 'B'): 20.0}, summary.resistances)

    def test_summarize_pins_alone_on_their_pieces_are_tied_to_the_net(self):
        # NOTE: Metal1 with a label only, on a tap: the pin B was left floating, without a resistor to report
        K = r_network_pb2.RNode.Kind
        results = CellExtractionResults(cell_name='Cell')
        self.add_network(results, 'A,B',
                         nodes=[(1, K.KIND_PIN, 'A'),
                                (2, K.KIND_PIN, 'B')],
                         elements=[],
                         substrate_joined_node_ids=[1, 2])

        summary = results.summarize()

        self.assertEqual({NetCoupleKey('A', 'A,B'): LABEL_TIE_RESISTANCE,
                          NetCoupleKey('A,B', 'B'): LABEL_TIE_RESISTANCE}, summary.resistances)
        self.assertEqual(['A,B'], results.nets_joined_by_substrate())


@allure.parent_suite("Unit Tests")
class ExtractionSummaryTest(unittest.TestCase):
    def test_parallel_resistance(self):
        self.assertAlmostEqual(50.0, parallel_resistance(100.0, 100.0))
        self.assertAlmostEqual(75.0, parallel_resistance(100.0, 300.0))
        self.assertEqual(0.0, parallel_resistance(0.0, 100.0))
        self.assertEqual(0.0, parallel_resistance(100.0, 0.0))

    def test_merged_resistances_between_the_same_nodes_are_in_parallel(self):
        summary = ExtractionSummary.merged([
            ExtractionSummary(capacitances={NetCoupleKey('A', 'B'): 1.0},
                              resistances={NetCoupleKey('A', 'B'): 100.0}),
            ExtractionSummary(capacitances={NetCoupleKey('B', 'A'): 2.0},
                              resistances={NetCoupleKey('B', 'A'): 300.0,
                                           NetCoupleKey('B', 'C'): 10.0}),
        ])
        self.assertEqual({NetCoupleKey('A', 'B'): 3.0}, dict(summary.capacitances))
        self.assertEqual({NetCoupleKey('A', 'B'): 75.0,
                          NetCoupleKey('B', 'C'): 10.0}, summary.resistances)

    def test_merged_nets_of_the_nodes(self):
        summary = ExtractionSummary.merged([
            ExtractionSummary(capacitances={}, resistances={}, net_by_node={'A': 'A', 'A.$1.met1': 'A'}),
            ExtractionSummary(capacitances={}, resistances={}, net_by_node={'B.$1.met1': 'B'}),
        ])
        self.assertEqual({'A': 'A', 'A.$1.met1': 'A', 'B.$1.met1': 'B'}, summary.net_by_node)
