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

from collections import Counter
from contextlib import ExitStack
from dataclasses import replace
import subprocess
import sys
from typing import Any, Callable, List, Optional
from unittest import mock

import allure
import klayout.db as kdb
import pytest

from kpex.klayout import _square_counting
from kpex.klayout.planar_geometry import grid_polygon
from kpex.klayout.rex_core import KLayoutResistanceSolver
from kpex.rcx25.r._materials import RExtractionTechError
from kpex.rcx25.r.resistance_solver import (
    ResistanceNetwork, ResistanceNodeKind, ResistanceProblem, TerminalContact
)

from tests.common.resistance_requests import resistance_layers

pytestmark = [allure.parent_suite('KLayout resistance extraction adapter'), allure.tag('Processes')]

METAL0, METAL1, VIA = 0, 1, 2
ROW_COUNT = 6
PITCH = 5000


def rows() -> kdb.Region:
    """
    :return: a ring, a bend and a plate in each row, which don't touch each other
    """
    region = kdb.Region()
    for y in range(0, ROW_COUNT * PITCH, PITCH):
        region += kdb.Region(kdb.Box(0, y, 3000, y + 3000)) - kdb.Region(kdb.Box(700, y + 500, 2500, y + 2400))
        region += kdb.Region([kdb.Box(4000, y, 8000, y + 400), kdb.Box(7700, y, 8000, y + 3000)]).merged()
        region.insert(kdb.Box(9000, y, 12000, y + 1700))
    return region


def problem_of_rows() -> ResistanceProblem:
    """
    :return: the rows on a metal below a comb of another one, with all kinds of ports
    """
    comb = kdb.Region([kdb.Box(0, -1000, 12000, -500)] + [kdb.Box(x, -1000, x + 500, ROW_COUNT * PITCH)
                                                         for x in (0, 7600, 9100, 10900)]).merged()
    vias = kdb.Region([kdb.Box(x, y + dy, x + 200, y + dy + 200) for y in range(0, ROW_COUNT * PITCH, PITCH)
                       for x, dy in ((150, 100), (150, 2600), (7750, 1500), (9200, 200), (9200, 1100), (11000, 700))])
    terminals: List[kdb.Box] = []
    contacts = {}
    for y in range(0, ROW_COUNT * PITCH, PITCH):
        # NOTE: at its center, on the bend and the plate, whose networks so share its node
        terminals.append(kdb.Box(7900, y + 1000, 9300, y + 1300))
        terminals.append(kdb.Box(1000, y + 1000, 1500, y + 1500))  # in the hole of the ring, so on no metal
        for contact, box in ((TerminalContact.LINE_ALONG_X, kdb.Box(4500, y, 5500, y + 100)),
                             (TerminalContact.LINE_ALONG_Y, kdb.Box(9800, y + 100, 9900, y + 900)),
                             (TerminalContact.AREA, kdb.Box(10200, y + 500, 10700, y + 1300))):
            contacts[len(terminals)] = contact
            terminals.append(box)
    return ResistanceProblem(
        net_name='VPWR', database_unit_um=0.001, layers=resistance_layers([0.1, 0.05], [(METAL0, METAL1, 4.0)]),
        shapes={layer: [grid_polygon(polygon) for polygon in region.each()]
                for layer, region in ((METAL0, rows()), (METAL1, comb), (VIA, vias))},
        point_terminals={METAL0: [(4100, y + 200) for y in range(0, ROW_COUNT * PITCH, PITCH)], METAL1: [(6000, -750)]},
        polygon_terminals={METAL0: [grid_polygon(kdb.Polygon(box)) for box in terminals]},
        terminal_contacts={METAL0: contacts})


def with_numbered_nodes(network: ResistanceNetwork) -> ResistanceNetwork:
    """
    :return: the network with the indexes of its nodes as their IDs, which are of KLayout and differ from run to run
    """
    index_by_id = {node.node_id: index for index, node in enumerate(network.nodes)}
    return ResistanceNetwork(
        nodes=tuple(replace(node, node_id=index_by_id[node.node_id]) for node in network.nodes),
        elements=tuple(replace(element, node_id_a=index_by_id[element.node_id_a],
                               node_id_b=index_by_id[element.node_id_b]) for element in network.elements))


def size_per_process(least: int) -> Any:
    return mock.patch.object(_square_counting, 'MIN_SIZE_PER_PROCESS', least)


def spied_processes() -> Any:
    return mock.patch.object(_square_counting, 'results_of_processes', wraps=_square_counting.results_of_processes)


def no_processes() -> Any:
    return mock.patch.object(_square_counting, 'results_of_processes', side_effect=AssertionError('starts some'))


# NOTE: with a polygon and with several ones per part, so that each process gets several parts, in turns
@pytest.mark.parametrize('size_of_part', [1, 40])
def test_resistances_have_the_same_bits_for_any_number_of_processes(size_of_part: int):
    problem = problem_of_rows()
    with no_processes():
        alone = with_numbered_nodes(KLayoutResistanceSolver().solve(problem))
    # NOTE: all ports on metal have a node, those across two polygons only one
    assert Counter(node.kind for node in alone.nodes if node.layer_id == METAL0 and node.terminal_index is not None) \
        == {ResistanceNodeKind.POINT_TERMINAL: ROW_COUNT, ResistanceNodeKind.POLYGON_TERMINAL: 4 * ROW_COUNT}
    for process_count in (2, 3):
        with size_per_process(1), spied_processes() as split, \
             mock.patch.object(_square_counting, 'MAX_SIZE_OF_PART', size_of_part):
            shared = with_numbered_nodes(KLayoutResistanceSolver(process_count=process_count).solve(problem))
        assert [call.args[-1] for call in split.call_args_list] == [process_count, process_count]  # for each metal
        assert shared == alone


# NOTE: sizes of 9 at the limit and just below it, a polygon larger than a part, and a last part that is not full
@pytest.mark.parametrize('size_of_part,expected', [
    (4, [[5], [4], [20], [4], [4], [4]]),
    (9, [[5, 4], [20], [4, 4, 4]]),
    (10, [[5, 4, 20], [4, 4, 4]]),
    (13, [[5, 4, 20], [4, 4, 4]]),
])
def test_parts_have_polygons_until_they_are_full(size_of_part: int, expected: List[List[int]]):
    square = kdb.Polygon(kdb.Box(0, 0, 100, 100))
    polygons = [_square_counting._PolygonPorts(square, [(index, kdb.Point()) for index in range(size - 4)], [], [], [])
                for part in expected for size in part]
    with mock.patch.object(_square_counting, 'MAX_SIZE_OF_PART', size_of_part):
        parts = list(_square_counting._parts(iter(polygons)))
    assert [[polygon.size() for polygon in part] for part in parts] == expected


@pytest.mark.parametrize('least_share,process_count,expected', [
    (1, 8, None),  # NOTE: all there is, so not enough for two
    (2, 8, 2),
    (3, 8, 3),
    (3, 2, 2),
    (3, 1, None),
])
def test_number_of_processes_follows_the_points_and_ports(least_share: int, process_count: int,
                                                          expected: Optional[int]):
    # NOTE: with a port of each kind
    polygons = [_square_counting._PolygonPorts(polygon, [(0, kdb.Point())], [(0, polygon)],
                                               [((_square_counting._TERMINAL_AREA, 1), polygon.bbox())],
                                               [(0, polygon.bbox())]) for polygon in rows().each()]
    size = ROW_COUNT * ((8 + 4) + (6 + 4) + (4 + 4))
    with size_per_process(size // least_share), \
         mock.patch.object(_square_counting, 'results_of_processes', return_value=iter(())) as split:
        list(_square_counting._polygon_networks(polygons, process_count))
    assert (split.call_args.args[-1] if split.called else None) == expected


FIRST_FAILING = kdb.Box(9000, 2 * PITCH, 12000, 2 * PITCH + 1700)  # the plate of the third row


def failing_network(ports_of_polygon: _square_counting._PolygonPorts) -> _square_counting._PolygonNetwork:
    """
    In place of the network of a polygon: fails for a plate and for the polygons after it, which end farther up
    """
    polygon = ports_of_polygon.polygon
    if polygon.bbox().top >= FIRST_FAILING.top:
        raise RuntimeError(f"Square counting fails for polygon {polygon}")
    return _square_counting._PolygonNetwork([], [])


def failing_networks_of_parts() -> Callable[[List[Any]], List[Any]]:
    return lambda part: list(map(failing_network, part))


@pytest.mark.parametrize('process_count', [1, 2])
def test_error_names_the_net_and_the_polygon(process_count: int):
    # NOTE: a process imports the module anew, so without what is patched here, but gets the function it calls
    with ExitStack() as patches:
        patches.enter_context(size_per_process(1))
        patches.enter_context(mock.patch.object(_square_counting, 'MAX_SIZE_OF_PART', 1))
        patches.enter_context(mock.patch.object(_square_counting, '_polygon_network', failing_network))
        patches.enter_context(mock.patch.object(_square_counting, '_networks_of_parts', failing_networks_of_parts))
        split = patches.enter_context(spied_processes())
        with pytest.raises(RExtractionTechError) as raised:
            KLayoutResistanceSolver(process_count=process_count).solve(problem_of_rows())
    assert split.called == (process_count > 1)
    assert str(raised.value) == ("KLayout's resistance extraction fails for net VPWR: "
                                 f"Square counting fails for polygon {kdb.PolygonWithProperties(FIRST_FAILING, {})}")


def test_processes_do_not_import_the_cli():
    # NOTE: which takes most of the time to start
    code = 'import sys, kpex.__main__, kpex.klayout._square_counting; print("kpex.kpex_cli" in sys.modules)'
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, encoding='utf-8',
                            errors='replace')
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == 'False'
