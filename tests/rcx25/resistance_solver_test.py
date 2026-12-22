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

import dataclasses
import math
import sys
from typing import Callable

import allure
import pytest

from kpex.common.planar_geometry import GridBox, GridPolygon
from kpex.rcx25.r._materials import RExtractionTechError
from kpex.rcx25.r.resistance_solver import (
    ResistanceElement, ResistanceNetwork, ResistanceNode, ResistanceNodeKind, ResistanceProblem, check_network,
)
from kpex_protobuf.kpex.request.pex_request_pb2 import RExtractionLayers
from tests.common.cli_runner import run_python_script

K = ResistanceNodeKind
BOX = GridBox((0, 0), (10, 10))


def problem() -> ResistanceProblem:
    """Two point terminals on conductor 0, one polygon terminal on conductor 1, joined by via 2"""
    layers = RExtractionLayers()
    for layer_id in (0, 1):
        layers.conductors.add(kind=RExtractionLayers.Conductor.KIND_WIRE,
                              sheet_resistance_ohm_per_square=1.0).layer.id = layer_id
    via = layers.vias.add(resistance_ohm_um2=1.0)
    via.layer.id, via.bottom_conductor.id, via.top_conductor.id = 2, 0, 1
    square = GridPolygon(((0, 0), (0, 10), (10, 10), (10, 0)))
    return ResistanceProblem(net_name='N', database_unit_um=0.001, layers=layers,
                             shapes={0: (square,), 1: (square,), 2: (square,)},
                             point_terminals={0: ((0, 5), (10, 5))}, polygon_terminals={1: (square,)},
                             terminal_contacts={})


def network() -> ResistanceNetwork:
    # NOTE: the last point terminal of layer 0, the only polygon terminal of layer 1, and resistances
    #       at either end of the finite numbers and next to zero, as KLayout's tessellation gives negative ones
    return ResistanceNetwork(
        nodes=(ResistanceNode(10, K.INTERNAL, 0, None, BOX),
               ResistanceNode(11, K.POINT_TERMINAL, 0, 1, BOX),
               ResistanceNode(12, K.POLYGON_TERMINAL, 1, 0, BOX),
               ResistanceNode(13, K.INTERNAL, 2, None, BOX)),
        elements=(ResistanceElement(10, 11, 0.0),
                  ResistanceElement(11, 13, -0.0),
                  ResistanceElement(13, 12, sys.float_info.max),
                  ResistanceElement(12, 10, -sys.float_info.max),
                  ResistanceElement(10, 13, math.ulp(0.0)),
                  ResistanceElement(11, 12, -math.ulp(0.0))))


def with_node(index: int, **changes) -> Callable[[ResistanceNetwork], ResistanceNetwork]:
    def change(net: ResistanceNetwork) -> ResistanceNetwork:
        nodes = list(net.nodes)
        nodes[index] = dataclasses.replace(nodes[index], **changes)
        return dataclasses.replace(net, nodes=tuple(nodes))
    return change


def with_element(**changes) -> Callable[[ResistanceNetwork], ResistanceNetwork]:
    def change(net: ResistanceNetwork) -> ResistanceNetwork:
        return dataclasses.replace(net, elements=(*net.elements[1:], dataclasses.replace(net.elements[0], **changes)))
    return change


@allure.parent_suite("Unit Tests")
@allure.tag("R", "Solver")
def test_valid_networks_pass():
    check_network(problem(), network())
    # NOTE: a net without shapes on the layers of its terminals has neither nodes nor resistances
    check_network(problem(), ResistanceNetwork((), ()))


@allure.parent_suite("Unit Tests")
@allure.tag("R", "Solver")
@pytest.mark.parametrize('change,message', [
    (with_node(1, node_id=10), 'more than one node 10'),
    (with_node(0, layer_id=3), 'node 10 on unknown layer 3'),
    (with_node(0, terminal_index=0), 'internal node 10 of terminal 0'),
    # NOTE: just below and just above the indexes of the two point terminals, and none
    (with_node(1, terminal_index=-1), 'node 11 of terminal -1, but layer 0 has 2 point terminals'),
    (with_node(1, terminal_index=2), 'node 11 of terminal 2, but layer 0 has 2 point terminals'),
    (with_node(1, terminal_index=None), 'node 11 of terminal None'),
    # NOTE: a polygon terminal on a layer with point terminals only
    (with_node(2, layer_id=0), 'node 12 of terminal 0, but layer 0 has 0 polygon terminals'),
    (with_element(node_id_b=14), 'element at unknown node 14'),
    (with_element(resistance=math.inf), 'resistance of inf Ω between nodes 10 and 11, but needs a finite one'),
    (with_element(resistance=-math.inf), 'resistance of -inf Ω'),
    (with_element(resistance=math.nan), 'resistance of nan Ω'),
], ids=lambda value: value if isinstance(value, str) else None)
def test_invalid_networks_are_rejected(change: Callable[[ResistanceNetwork], ResistanceNetwork], message: str):
    with pytest.raises(RExtractionTechError, match=f'The resistance network of net N has .*{message}'):
        check_network(problem(), change(network()))


@allure.parent_suite("Unit Tests")
@allure.tag("R", "Solver")
def test_solver_contract_loads_no_klayout():
    # NOTE: and the extraction, which still uses KLayout's geometry, loads klayout.pex only with the KLayout solver
    check = run_python_script("""
import sys
import kpex.rcx25.r.resistance_solver
loaded = sorted(module for module in sys.modules if module.split('.')[0] == 'klayout')
assert not loaded, loaded
import kpex.rcx25.r.r_extractor
assert 'klayout.pex' not in sys.modules
import kpex.klayout.rex_core
assert 'klayout.pex' in sys.modules
""")
    assert check.returncode == 0, check.stderr
