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

from dataclasses import replace
from fractions import Fraction
import math
from pathlib import Path
import subprocess
import sys
from typing import Any, List, Optional, Tuple
from unittest import mock

import allure
import pytest

from kpex.common.processes import ProcessError
from kpex.pdk_config import PDK
from kpex.pex25d.diagnostics import ExitCode
from kpex.rcx25.c import swept_edges
from kpex.rcx25.c._diagnostics import CapacitanceDiagnostics
from kpex.rcx25.c.sidewall_and_fringe_extractor import SidewallAndFringeExtractor
from kpex.rcx25.c.swept_edges import EDGES_PER_BLOCK, SweptEdgeExtractor
from kpex.rcx25.extraction_results import CellExtractionResults

from tests.common.capacitance_comparison import CapacitanceInputs, capacitance_inputs_of_kpex, extract_as_kpex
from tests.common.lvsdb_fixtures import LVSDBFixture
from tests.common.pdk_test_config import PDKName, PDKTestConfig
from tests.rcx25.rcx25_from_result_test import NFET, extract

pytestmark = [allure.parent_suite('kpex/2.5D swept edges'), allure.tag('PEX', '2.5D', 'Capacitance', 'Processes')]


def extracted(inputs: CapacitanceInputs, process_count: int,
              diagnostics: CapacitanceDiagnostics) -> CellExtractionResults:
    results = inputs.results_without_capacitances(CellExtractionResults)
    SidewallAndFringeExtractor(all_layer_names=list(inputs.layer_regions_by_name),
                               layer_regions_by_name=inputs.layer_regions_by_name, dbu=inputs.dbu,
                               scale_ratio_to_fit_halo=inputs.scale_ratio_to_fit_halo, tech_info=inputs.tech_info,
                               device_capacitor_plates=inputs.device_capacitor_plates,
                               mos_channels=inputs.mos_channels, results=results, diagnostics=diagnostics,
                               process_count=process_count).extract()
    return results


def extracted_with_overlaps(inputs: CapacitanceInputs, process_count: int) -> CellExtractionResults:
    results = inputs.results_without_capacitances(CellExtractionResults)
    extract_as_kpex(inputs, results, process_count=process_count)
    return results


def without_report() -> CapacitanceDiagnostics:
    return CapacitanceDiagnostics(contributions=False, edge_neighborhoods=False)


def contributions(results: CellExtractionResults) -> Tuple[List[Any], ...]:
    """
    :return: everything that the netlists derive from, in its order, which the sums depend on, too
    """
    return *([(key, contributions.values, contributions.node_pair_indexes, contributions.node_pair_values)
              for key, contributions in table.items()]
             for table in (results.sidewall_table, results.sideoverlap_table)), results._distribution.node_pairs


def inputs_of_design(pdk_name: PDKName, design: str, out_dir: Path, *options: str) -> CapacitanceInputs:
    fixture = LVSDBFixture(PDK.from_string(pdk_name), PDKTestConfig(pdk_name).gds_path(*f"{design}.gds.gz".split('/')))
    return capacitance_inputs_of_kpex([
        '--pdk', str(fixture.pdk), '--cell', fixture.cell_name, '--lvsdb', fixture.up_to_date_lvsdb_path(),
        '--layout', fixture.gds_path, '--out-dir', str(out_dir), *options])


# NOTE: with several blocks of edges, and without and with resistor networks, whose nodes the processes find
@pytest.mark.parametrize('pdk_name,design,mode', [
    (PDKName.IHP_SG13G2, 'test_patterns/cap_cmomi_w5u_l5u_m3_m5_same_m1_m2_wire', 'CC'),
    (PDKName.SKY130A, 'test_patterns/fixed_width_poly_resistors', 'RC'),
])
def test_capacitances_have_the_same_bits_for_any_number_of_processes(pdk_name: PDKName, design: str, mode: str,
                                                                     tmp_path: Path):
    inputs = inputs_of_design(pdk_name, design, tmp_path, '--mode', mode)
    alone = extracted(inputs, process_count=1, diagnostics=without_report())
    expected = contributions(alone)
    assert any(expected[:2]) and bool(expected[2]) == (mode == 'RC')
    for process_count in (2, 3):
        with mock.patch.object(swept_edges, 'MIN_EDGES_PER_PROCESS', 1), \
             mock.patch.object(swept_edges, 'results_of_processes', wraps=swept_edges.results_of_processes) as split:
            shared = extracted(inputs, process_count, without_report())
        assert split.call_args.kwargs['process_count'] == process_count
        assert split.call_args.kwargs['task_count'] >= process_count  # so that each can have a block
        assert contributions(shared) == expected
        assert shared.distributed_capacitances() == alone.distributed_capacitances()


def test_blocks_after_the_overlaps_add_to_the_same_nodes(tmp_path: Path):
    # NOTE: the overlaps come before the edges, so the indexes of their pairs of nodes come first
    inputs = inputs_of_design(PDKName.SKY130A, 'test_patterns/fixed_width_poly_resistors', tmp_path, '--mode', 'RC')
    results = []
    for process_count in (1, 2):
        with mock.patch.object(swept_edges, 'MIN_EDGES_PER_PROCESS', 1):
            results.append(extracted_with_overlaps(inputs, process_count))
    alone, shared = results
    assert len(alone.overlap_table) > 0
    assert contributions(shared) == contributions(alone)
    assert shared.distributed_capacitances() == alone.distributed_capacitances()


@pytest.mark.parametrize('edge_count,process_count,expected', [
    (4095, 8, None),  # not enough for two processes
    (4096, 8, 2),
    (4096, 1, None),
    (6143, 8, 2),
    (6144, 8, 3),
    (100_000, 8, 8),
])
def test_number_of_processes_follows_the_edges(edge_count: int, process_count: int, expected: Optional[int],
                                               tmp_path: Path):
    couplings = mock.Mock(can_leave_process=True)
    layout = mock.Mock(properties_by_kind=[], halo_grid=Fraction(8000))
    extractor = SweptEdgeExtractor(layout, couplings)
    extractor.sweep = mock.Mock(edges=lambda layer_indexes: [None] * edge_count)
    with mock.patch.object(swept_edges, 'replace'), \
         mock.patch.object(swept_edges, 'results_of_processes', return_value=[]) as split, \
         mock.patch.object(extractor, 'extract_edges') as extract_edges:
        extractor.extract({0}, process_count)
    if expected is None:
        assert split.call_count == 0 and extract_edges.call_count == 1
    else:
        assert split.call_args.kwargs == {'process_count': expected,
                                          'task_count': math.ceil(edge_count / EDGES_PER_BLOCK)}
        assert extract_edges.call_count == 0


@pytest.mark.parametrize('design,options,reported', [
    ('test_patterns/exclusion_wire_through', ('--mode', 'CC', '--exclusion-markers', 'ports'), False),
    ('test_patterns/cap_cmomf_w5u_l5u_m2_m4_plus_from_m1', ('--mode', 'CC', '--blackbox', 'y',
                                                            '--check-device-caps'), False),
    ('test_patterns/exclusion_wire_through', ('--mode', 'CC'), True),
])
def test_exclusions_checks_and_reports_stay_in_one_process(design: str, options: Tuple[str, ...], reported: bool,
                                                           tmp_path: Path):
    inputs = inputs_of_design(PDKName.IHP_SG13G2, design, tmp_path, *options)
    if reported:
        inputs = replace(inputs, results=replace(inputs.results, exclusions=None))
    diagnostics = CapacitanceDiagnostics(contributions=reported, edge_neighborhoods=False)
    with mock.patch.object(swept_edges, 'MIN_EDGES_PER_PROCESS', 1), \
         mock.patch.object(swept_edges, 'results_of_processes', side_effect=AssertionError('starts processes')):
        results = extracted(inputs, process_count=8, diagnostics=diagnostics)
    assert results.sideoverlap_table
    assert bool(diagnostics.categories()) == reported


def test_results_with_exclusions_do_not_leave_their_process(tmp_path: Path):
    inputs = inputs_of_design(PDKName.IHP_SG13G2, 'test_patterns/exclusion_wire_through', tmp_path,
                              '--mode', 'CC', '--exclusion-markers', 'ports')
    with pytest.raises(ValueError, match='exclusions'):
        inputs.results.for_edges_in_another_process(['A'])


def test_processes_import_neither_klayout_nor_the_cli():
    # NOTE: which take most of the memory and of the time to start
    code = ('import sys, kpex.__main__, kpex.rcx25.c.swept_edges, kpex.rcx25.c.device_capacitor_plates, '
            'kpex.tech_info; print([name for name in ("klayout.db", "kpex.kpex_cli") if name in sys.modules])')
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, encoding='utf-8',
                            errors='replace')
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == '[]'


@pytest.mark.parametrize('arguments,core_count,expected', [
    ((), 3, 3),
    ((), 64, 8),  # by default at most
    (('--jobs', '12'), 3, 12),
])
def test_jobs_are_the_processes_of_the_extraction(arguments: Tuple[str, ...], core_count: int, expected: int,
                                                  tmp_path: Path):
    with mock.patch('kpex.kpex_cli.usable_core_count', return_value=core_count), \
         mock.patch('kpex.kpex_cli.prepare_extraction', side_effect=ProcessError('stopped here')) as prepare:
        run = extract(tmp_path, NFET, '--mode', 'CC', *arguments)
    assert run.code == ExitCode.DIAGNOSTIC_ERRORS and 'stopped here' in run.output, run.output
    assert prepare.call_args.kwargs['process_count'] == expected


@pytest.mark.parametrize('jobs', ['0', '-1', '1.5', 'x', ''])
def test_jobs_must_be_a_positive_integer(jobs: str, tmp_path: Path):
    run = extract(tmp_path, NFET, f"--jobs={jobs}")
    assert run.code == ExitCode.USAGE, run.output
    assert f"argument --jobs: must be a whole number > 0, got '{jobs}'" in ' '.join(run.output.split())
