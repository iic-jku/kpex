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
The overlap capacitances on the nodes of the resistor networks, by several processes
"""

from __future__ import annotations

from array import array
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, List, Optional, Tuple
from unittest import mock

import allure
import pytest

from kpex.common.planar_geometry import GridRectangle
from kpex.rcx25.c import overlap_distribution, overlap_extractor
from kpex.rcx25.c._diagnostics import CapacitanceDiagnostics
from kpex.rcx25.c.overlap_distribution import RectangularOverlap, add_overlaps_in_processes
from kpex.rcx25.c.overlap_extractor import OverlapExtractor
from kpex.rcx25.c.overlap_sweep import overlap_rectangles
from kpex.rcx25.extraction_results import CellExtractionResults, OverlapCap, OverlapKey

from tests.common.capacitance_comparison import (
    CapacitanceInputs, contributions, extract_as_kpex, fixture_of_design, inputs_of_design, without_report
)
from tests.common.pdk_test_config import PDKName
from tests.rcx25.rcx25_from_result_test import NFET, extract

pytestmark = [allure.parent_suite('kpex/2.5D distribution of overlaps'),
              allure.tag('PEX', '2.5D', 'Capacitance', 'Processes')]


def extracted(inputs: CapacitanceInputs, process_count: int,
              diagnostics: Optional[CapacitanceDiagnostics] = None) -> CellExtractionResults:
    results = inputs.results_without_capacitances(CellExtractionResults)
    OverlapExtractor(all_layer_names=list(inputs.layer_regions_by_name),
                     layer_regions_by_name=inputs.layer_regions_by_name, dbu=inputs.dbu, tech_info=inputs.tech_info,
                     device_capacitor_plates=inputs.device_capacitor_plates, results=results,
                     diagnostics=diagnostics or without_report(), process_count=process_count).extract()
    return results


def rectangles_per_process(least: int) -> Any:
    return mock.patch.object(overlap_extractor, 'MIN_RECTANGLES_PER_PROCESS', least)


def spied_processes() -> Any:
    return mock.patch.object(overlap_distribution, 'results_of_processes',
                             wraps=overlap_distribution.results_of_processes)


def no_processes() -> Any:
    return mock.patch.object(overlap_distribution, 'results_of_processes', side_effect=AssertionError('starts some'))


@pytest.fixture
def capacitor(tmp_path: Path) -> CapacitanceInputs:
    # NOTE: its overlaps are cut at many nodes, some into dozens of parts
    return inputs_of_design(fixture_of_design(PDKName.IHP_SG13G2,
                                              'test_patterns/cap_cmomi_w5u_l5u_m3_m5_same_m1_m2_wire'), tmp_path,
                            '--mode', 'RC')


# NOTE: with one and with a few overlaps per part, so that each process gets several, in turns
@pytest.mark.parametrize('rectangles_per_part', [1, 20])
def test_capacitances_have_the_same_bits_for_any_number_of_processes(rectangles_per_part: int,
                                                                     capacitor: CapacitanceInputs):
    with no_processes():
        alone = extracted(capacitor, process_count=1)
    expected = contributions(alone)
    overlaps, _, _, node_pairs = expected
    assert len(overlaps) > 3 and len(node_pairs) > 3 * len(overlaps)
    for process_count in (2, 3):
        with rectangles_per_process(1), spied_processes() as split, \
             mock.patch.object(overlap_distribution, 'MAX_RECTANGLES_PER_PART', rectangles_per_part):
            shared = extracted(capacitor, process_count)
        assert split.call_args.kwargs['process_count'] == process_count
        assert contributions(shared) == expected
        assert shared.distributed_capacitances() == alone.distributed_capacitances()


def test_edges_after_shared_overlaps_add_to_the_same_nodes(capacitor: CapacitanceInputs):
    # NOTE: the overlaps come first, so the processes of the edges must not start again with their pairs of nodes
    alone, shared = (capacitor.results_without_capacitances(CellExtractionResults) for _ in range(2))
    extract_as_kpex(capacitor, alone, process_count=1)
    with rectangles_per_process(1), spied_processes() as split, \
         mock.patch('kpex.rcx25.c.swept_edges.MIN_EDGES_PER_PROCESS', 1):
        extract_as_kpex(capacitor, shared, process_count=2)
    assert split.call_count == 1
    assert all(contributions(alone)) and contributions(shared) == contributions(alone)


# NOTE: many rectangles without a capacitance, as those of a power grid, whose layers overlap on the same net
@pytest.mark.parametrize('without_capacitance', [
    mock.patch.object(OverlapExtractor, 'can_couple', return_value=False),
    mock.patch.object(overlap_extractor, '_overlap_capacitance', return_value=0.0),
], ids=['same net', 'zero coefficient'])
def test_overlaps_without_capacitance_start_no_processes(without_capacitance: Any, capacitor: CapacitanceInputs):
    with without_capacitance, rectangles_per_process(1), no_processes(), \
         mock.patch.object(CellExtractionResults, 'for_another_process', side_effect=AssertionError('copies networks')):
        results = extracted(capacitor, process_count=8)
    assert not results.overlap_table


def test_number_of_processes_follows_the_rectangles(capacitor: CapacitanceInputs):
    with mock.patch.object(overlap_extractor, 'overlap_rectangles') as sweep:
        sweep.return_value = {}
        extracted(capacitor, process_count=1)
    count = sum(map(len, overlap_rectangles(*sweep.call_args.args).values()))

    def used_process_count(least: int, process_count: int) -> Optional[int]:
        with rectangles_per_process(least), \
             mock.patch.object(overlap_distribution, 'results_of_processes', return_value=[]) as split:
            extracted(capacitor, process_count)
        return split.call_args.kwargs['process_count'] if split.called else None

    assert used_process_count(least=count // 2 + 1, process_count=8) is None  # not enough for two
    assert used_process_count(least=count // 2, process_count=8) == 2
    assert used_process_count(least=count // 3, process_count=8) == 3
    assert used_process_count(least=1, process_count=8) == 8
    assert used_process_count(least=1, process_count=1) is None


@pytest.mark.parametrize('design,options,reported', [
    ('test_patterns/exclusion_wire_through', ('--mode', 'RC', '--exclusion-markers', 'ports'), False),
    ('test_patterns/cap_cmomf_w5u_l5u_m2_m4_plus_from_m1', ('--mode', 'RC', '--blackbox', 'y',
                                                            '--check-device-caps'), False),
    ('test_patterns/exclusion_wire_through', ('--mode', 'RC'), True),
    ('test_patterns/exclusion_wire_through', ('--mode', 'CC'), False),  # without nodes to distribute to
])
def test_exclusions_checks_reports_and_areas_stay_in_one_process(design: str, options: Tuple[str, ...],
                                                                 reported: bool, tmp_path: Path):
    inputs = inputs_of_design(fixture_of_design(PDKName.IHP_SG13G2, design), tmp_path, *options)
    diagnostics = CapacitanceDiagnostics(contributions=reported, edge_neighborhoods=False)
    with rectangles_per_process(1), no_processes():
        results = extracted(inputs, process_count=8, diagnostics=diagnostics)
    assert results.overlap_table
    assert bool(diagnostics.categories()) == reported


# NOTE: a pair of large nets can have more rectangles than a part takes, and its capacitance can't be divided, as the
#       rounding of its parts depends on the whole area
@pytest.mark.parametrize('rectangle_counts,expected', [
    ([1], [[1]]),
    ([3, 1, 1], [[3, 1], [1]]),  # the limit is reached
    ([3, 2, 1], [[3, 2], [1]]),  # and exceeded
    ([9, 1, 4], [[9], [1, 4]]),
])
def test_parts_end_with_the_overlap_that_reaches_the_limit(rectangle_counts: List[int], expected: List[List[int]]):
    cap = OverlapCap(OverlapKey('TOP', 'A', 'BOT', 'B'), 1.0, 0.0, 0.0, tech_spec=None)
    overlaps = [RectangularOverlap.with_rectangles(cap, [GridRectangle(0, 0, 1, 1)] * count)
                for count in rectangle_counts]
    results = mock.Mock()
    with mock.patch.object(overlap_distribution, 'MAX_RECTANGLES_PER_PART', 4), \
         mock.patch.object(overlap_distribution, 'results_of_processes', return_value=[]) as split:
        add_overlaps_in_processes(results, overlaps, net_names=[], process_count=2)
        parts = list(split.call_args.kwargs['tasks'])
    assert [[overlap.rectangle_count for overlap in part] for part in parts] == expected


def test_area_is_the_same_in_another_process():
    # NOTE: negative coordinates, and beyond 32 bits
    rectangles = [GridRectangle(-5, -7, -1, 2), GridRectangle(0, 0, 1, 1), GridRectangle(-2 ** 40, 3, 2 ** 40, 4)]
    cap = OverlapCap(OverlapKey('TOP', 'A', 'BOT', 'B'), 1.5, 0.0, 0.0, tech_spec=None)
    overlap = RectangularOverlap.with_rectangles(cap, rectangles)
    assert isinstance(overlap.corners, array)
    assert overlap.cap_with_area() == replace(cap, area=tuple(rectangle.polygon() for rectangle in rectangles))
    assert cap.area is None


def test_netlists_are_the_same_for_any_number_of_jobs(tmp_path: Path):
    def netlist(jobs: int, spy: Callable[[], Any]) -> str:
        with rectangles_per_process(1), spy() as split:
            run = extract(tmp_path / str(jobs), NFET, '--mode', 'RC', '--jobs', str(jobs))
        assert run.code == 0, run.output
        assert split.call_count == (jobs > 1)
        path, = (tmp_path / str(jobs)).rglob('*_k25d_pex_netlist.csv')
        return path.read_text(encoding='utf-8')

    assert netlist(2, spied_processes) == netlist(1, no_processes)
