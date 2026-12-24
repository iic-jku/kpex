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
The parts of the resistor networks of a saved result of the 2.5D engine (#974): which joins put them on the node
of their net in the netlist that --from-result writes, and which parts the checks of that netlist report
"""

from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import allure
import pytest

from kpex.common.connectivity_snapshot import read_connectivity_snapshot
from kpex.common.pex_result import read_pex_result
from kpex.klayout.connectivity_snapshot import connectivity_netlist
from kpex.rcx25.dspf_netlist import NodeLocations
from kpex.rcx25.extraction_result import FEMTOFARADS_PER_FARAD, rcx25_result_summary
from kpex.rcx25.extraction_results import MIN_NODE_CAPACITANCE, NetCoupleKey, node_names_by_network
from kpex.rcx25.netlist_checks import check_rc_netlist
from kpex.rcx25.netlist_expander import RCX25NetlistExpander
from kpex_protobuf.kpex.layout.location_pb2 import Location
from kpex_protobuf.kpex.r.r_network_pb2 import RNode, RNodeRef
from kpex_protobuf.kpex.result.pex_result_pb2 import NodeReference, PEXResult, RCX25ExtractionSettings as Settings
from tests.common.numeric_assertions import approx
from tests.common.saved_pex_result import rewrite_result
from tests.common.saved_rcx25_result import SavedRCX25Result, save_rcx25_result
from tests.rcx25.rcx25_saved_result_test import capacitances, network

pytestmark = allure.parent_suite('Unit Tests')


W, P, X = RNode.KIND_WIRE_JUNCTION, RNode.KIND_PIN, RNode.KIND_EXCLUSION_PORT


def _network_of_a(nodes: Sequence[Tuple[int, RNode.Kind, str]],
                  resistors: Sequence[Tuple[int, int]],
                  capacitance_node_ids: Tuple[Optional[int], Optional[int]],
                  substrate_joined_node_ids: Sequence[int] = (),
                  model_joins: Sequence[Sequence[int]] = (),
                  net_names: Optional[Dict[int, str]] = None) -> Callable[[PEXResult], None]:
    """
    :param nodes: (node ID, kind, name)
    :param resistors: of 1 Ω, between the nodes of these IDs
    :param capacitance_node_ids: of the nodes of A that the capacitances to B and to the substrate are on,
                                 the lowest of their netlist nodes, None for the net alone
    :param net_names: of the nodes, by ID, else that of the network and the node name, as the R extractor names them
    :return: a change of the network of A to this one
    """
    def change(result: PEXResult):
        network_a = network(result, 'A')
        network_a.Clear()
        network_a.net_name = 'A'
        for node_id, kind, name in nodes:
            network_a.nodes.add(node_id=node_id, node_kind=kind, node_name=name,
                                net_name=(net_names or {}).get(node_id, f'A.{name}'))
        for element_id, (node_a, node_b) in enumerate(resistors, start=1):
            network_a.elements.add(element_id=element_id, node_a=RNodeRef(node_id=node_a),
                                   node_b=RNodeRef(node_id=node_b), resistance=1.0)
        network_a.substrate_joined_node_ids.extend(substrate_joined_node_ids)
        for node_ids in model_joins:
            network_a.model_joins.add(node_ids=node_ids)
        for capacitance, node_id in zip(capacitances(result), capacitance_node_ids):
            capacitance.node_a.CopyFrom(NodeReference(net_name='A') if node_id is None
                                        else NodeReference(net_name='A', node_id=node_id))
    return change


def _netlist_problems(saved: SavedRCX25Result) -> List[str]:
    """
    :return: the problems that the checks find in the RC netlist of a saved result, which --from-result writes
    """
    result = read_pex_result(saved.path)
    connectivity = connectivity_netlist(read_connectivity_snapshot(saved.connectivity_snapshot))
    summary = rcx25_result_summary(result, connectivity.net_names, connectivity.port_labels_by_net_name)
    rc_netlist = RCX25NetlistExpander.expand(extracted_netlist=connectivity.netlist,
                                             top_cell_name=connectivity.top_cell_name,
                                             summary=summary,
                                             substrate_net_name=connectivity.substrate_net_name)
    return check_rc_netlist(lvs_netlist=connectivity.netlist, rc_netlist=rc_netlist,
                            top_cell_name=connectivity.top_cell_name, summary=summary)


# NOTE: the parts of a network (#974), which no resistance value joins, and which the checks report if no pin,
#       label, substrate join or model join puts them on the node of their net, with what floats on them.
#       The nodes of one device terminal are one netlist node too, see extraction_results_test
@pytest.mark.parametrize('change,problems', [
    pytest.param(_network_of_a([], [], (None, None)), [], id='no nodes'),
    pytest.param(lambda result: None, [], id='one part'),
    pytest.param(_network_of_a([(1, W, 'n1')], [], (1, 1)), [], id='one part of one node'),
    pytest.param(_network_of_a([(1, W, 'n1'), (2, W, 'n2'), (3, W, 'n3'), (4, W, 'n4')], [(1, 2), (3, 4)], (1, 3)),
                 ['resistors of the nodes A.n3, A.n4 touch no net'], id='cut-off part'),
    pytest.param(_network_of_a([(1, W, 'n1'), (2, W, 'n2'), (3, W, 'n3')], [(1, 2)], (1, 3)),
                 ['the node A.n3 touches no net'], id='cut-off part of one node'),
    # The pins of one label are one node, those of another are another port, which is no path to the net
    pytest.param(_network_of_a([(1, P, 'A'), (2, W, 'n2'), (3, P, 'A'), (4, W, 'n4')], [(1, 2), (3, 4)], (1, 4)),
                 [], id='parts joined by pins of one label'),
    pytest.param(_network_of_a([(1, P, 'X'), (2, W, 'n2'), (3, P, 'Y'), (4, W, 'n4')], [(1, 2), (3, 4)], (2, 4)),
                 ['resistors of the nodes A.n4, Y touch no net'], id='parts with pins of two labels'),
    pytest.param(_network_of_a([(1, W, 'n1'), (2, W, 'n2'), (3, W, 'n3'), (4, W, 'n4')], [(1, 2), (3, 4)], (1, 4),
                               substrate_joined_node_ids=[2, 3]),
                 [], id='parts joined by the substrate'),
    # Only a model join joins parts at the ports of exclusion blocks, at nodes of any kind, also only to each other
    pytest.param(_network_of_a([(1, W, 'n1'), (2, X, 'E1'), (3, X, 'E2'), (4, W, 'n4')], [(1, 2), (3, 4)], (1, 4),
                               model_joins=[[2, 3]]),
                 [], id='parts joined by a model'),
    pytest.param(_network_of_a([(1, W, 'n1'), (2, X, 'E1'), (3, X, 'E2'), (4, W, 'n4')], [(1, 2), (3, 4)], (1, 4)),
                 ['resistors of the nodes A.n4, E2 touch no net'], id='parts with exclusion ports that no model joins'),
    pytest.param(_network_of_a([(1, W, 'n1'), (2, W, 'n2'), (3, W, 'n3'), (4, W, 'n4')], [(1, 2), (3, 4)], (1, 4),
                               model_joins=[[2, 3]]),
                 [], id='parts joined by a model at wire junctions'),
    pytest.param(_network_of_a([(1, W, 'n1'), (2, W, 'n2'), (3, X, 'E1'), (4, W, 'n4'), (5, X, 'E2'), (6, W, 'n6')],
                               [(1, 2), (3, 4), (5, 6)], (1, 4), model_joins=[[3, 5]]),
                 ['resistors of the nodes A.n4, A.n6, E1 and 1 more touch no net'],
                 id='parts joined by a model only to each other'),
    # The name of a node that is no port, not its net name, which a producer could give to two nodes
    pytest.param(_network_of_a([(1, W, 'n1'), (2, W, 'n2'), (3, W, 'n3'), (4, W, 'n4')], [(1, 2), (3, 4)], (1, 4),
                               net_names={3: 'A.n2'}),
                 ['resistors of the nodes A.n3, A.n4 touch no net'], id='part of a net name of another part'),
    # A node that is no port, of the name of a port of another part, which the netlist would join
    pytest.param(_network_of_a([(1, P, 'A'), (2, P, 'A.n3'), (3, W, 'n3'), (4, W, 'n4')], [(1, 2), (3, 4)], (1, 4)),
                 ['resistors of the nodes A.n3$1, A.n4 touch no net'], id='part of the name of a port of another part'),
])
def test_netlist_checks_report_the_parts_of_a_network_cut_off_from_its_net(tmp_path: Path,
                                                                           change: Callable[[PEXResult], None],
                                                                           problems: List[str]):
    saved = save_rcx25_result(tmp_path / 'run')
    rewrite_result(saved.path, change)
    assert _netlist_problems(saved) == problems


# NOTE: nodes with neither resistor nor capacitance, which the netlist lacks: in R mode, without capacitances,
#       and in RC mode, with capacitances on other nodes. A model join puts such a node on its part,
#       or joins it to another one only
@pytest.mark.parametrize('mode', [Settings.MODE_R, Settings.MODE_RC], ids=['R', 'RC'])
@pytest.mark.parametrize('nodes,model_joins,problems', [
    pytest.param([(1, W, 'n1'), (2, W, 'n2'), (3, W, 'n3')], [], ['the node A.n3 touches no net'], id='alone'),
    pytest.param([(1, W, 'n1'), (2, W, 'n2'), (3, W, 'n3')], [[2, 3]], [], id='joined by a model to its part'),
    pytest.param([(1, W, 'n1'), (2, W, 'n2'), (3, W, 'n3'), (4, W, 'n4')], [[3, 4]],
                 ['the nodes A.n3, A.n4 touch no net'], id='joined by a model to another such node'),
])
def test_netlist_checks_report_the_parts_of_nodes_that_the_netlist_lacks(tmp_path: Path, mode: Settings.Mode,
                                                                         nodes: List[Tuple[int, RNode.Kind, str]],
                                                                         model_joins: List[List[int]],
                                                                         problems: List[str]):
    saved = save_rcx25_result(tmp_path / 'run', mode=mode)
    rewrite_result(saved.path, _network_of_a(nodes, [(1, 2)], (1, 2), model_joins=model_joins))
    assert _netlist_problems(saved) == problems


# NOTE: a small capacitance goes to a larger one between the same parts only (see merged_small_capacitances):
#       on a part cut off from its net, it stays, rather than going to the net, which would hide the part,
#       on a node that a model joins to its part, it goes, which leaves the node out of the netlist:
#       just below the minimum, which merges it, at it and just above
@pytest.mark.parametrize('capacitance', [MIN_NODE_CAPACITANCE * (1 - 1e-3),
                                         MIN_NODE_CAPACITANCE,
                                         MIN_NODE_CAPACITANCE * (1 + 1e-3)], ids=['below', 'at', 'above'])
@pytest.mark.parametrize('joined', [False, True], ids=['cut off', 'joined by a model'])
def test_small_capacitance_goes_within_the_part_of_its_node(tmp_path: Path, capacitance: float, joined: bool):
    def change(result: PEXResult):
        _network_of_a([(1, W, 'n1'), (2, W, 'n2'), (3, W, 'n3')], [(1, 2)], (1, 3),
                      model_joins=[[2, 3]] if joined else [])(result)
        to_b = capacitances(result)[1]
        to_b.node_b.CopyFrom(NodeReference(net_name='B', node_id=5))
        to_b.capacitance = capacitance / FEMTOFARADS_PER_FARAD

    saved = save_rcx25_result(tmp_path / 'run')
    rewrite_result(saved.path, change)
    summary = rcx25_result_summary(read_pex_result(saved.path), saved.net_names(), saved.port_labels_by_net_name())
    if joined and capacitance < MIN_NODE_CAPACITANCE:
        expected = {NetCoupleKey('A', 'B'): approx(1.0 + capacitance)}
    else:
        expected = {NetCoupleKey('A', 'B'): approx(1.0), NetCoupleKey('A.n3', 'B'): approx(capacitance)}
    assert summary.capacitances == {**expected, NetCoupleKey('B.n6', 'VSUBS'): 0.0}
    assert _netlist_problems(saved) == ([] if joined else ['the node A.n3 touches no net'])


# NOTE: a net of the circuit without resistor network, here of no shapes and with a port, of the name that the node
#       n2 of A would take, also but for the case, which SPICE reads as the same: the netlists number the node,
#       the summary as the locations of the DSPF netlist, rather than join the net to A
@pytest.mark.parametrize('mode', [Settings.MODE_R, Settings.MODE_RC], ids=['R', 'RC'])
@pytest.mark.parametrize('net_name', ['A.n2', 'a.N2'])
def test_node_takes_no_name_of_a_net_without_resistor_network(tmp_path: Path, mode: Settings.Mode, net_name: str):
    def located(result: PEXResult):
        for node in network(result, 'A').nodes:
            node.location.kind = Location.LOCATION_KIND_POINT
            node.location.point.x = 100 * node.node_id

    saved = save_rcx25_result(tmp_path / 'run', mode=mode, other_net_names=[net_name])
    rewrite_result(saved.path, located)
    result = read_pex_result(saved.path)
    summary = rcx25_result_summary(result, saved.net_names(), saved.port_labels_by_net_name())
    assert summary.resistances == {NetCoupleKey('A', 'A.n2$1'): 1.5, NetCoupleKey('B', 'B.n6'): 1.5}
    networks = result.top_cell_extraction_result.r_result.networks
    locations = NodeLocations.from_networks(networks,
                                            result.top_cell_extraction_result.rcx25_extraction.database_unit_um,
                                            node_names_by_network(networks, saved.net_names(),
                                                                  saved.port_labels_by_net_name()))
    assert set(locations.by_node_name) == {'A', 'A.n2$1'}
    assert _netlist_problems(saved) == []
