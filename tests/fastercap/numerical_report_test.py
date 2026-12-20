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

"""External report boundaries: precision, provenance, failures and unsupported physics."""

import copy
import io
import json
import math
from pathlib import Path
from typing import Any, Dict
from unittest import mock

import allure
import pytest

from kpex.common.capacitance_matrix import CapacitanceMatrix
from kpex.fastercap.fastercap_error import FasterCapError, FasterCapExecutionError
from kpex.fastercap.fastercap_runner import run_fastercap
from kpex.fastercap.numerical_report import read_numerical_report
from kpex.fastercap.pex25d_exporter import FasterCapSceneExporter
from tests.common.numeric_assertions import approx
from tests.common.saved_fastercap_result import (
    CONSOLE_FASTERCAP_VERSION, FASTERCAP_VERSION, conductor_accounting, fastercap_console, fastercap_layout_result,
    fastercap_report, fastercap_selection, net_conductors, run_fastercap_layout, small_deck_export,
)

pytestmark = allure.parent_suite('Unit Tests')


@pytest.fixture
def report_data() -> Dict[str, Any]:
    from tests.common.fastercap_report import numerical_report
    # Asymmetry and signed zero are evidence, not values for collection to repair.
    return numerical_report(['g1_A', 'g2_B'],
                            [[math.nextafter(1e-9, math.inf), -1.2345678901234567e-10],
                             [-1.25e-10, -0.0]])


def read_data(tmp_path: Path, data: Dict[str, Any]) -> CapacitanceMatrix:
    path = tmp_path / 'report.json'
    path.write_text(json.dumps(data), encoding='utf-8')
    return read_numerical_report(path, expected_input='geometry.lst', expected_version='6.3.0')


def test_report_retains_full_precision_signs_and_native_order(tmp_path: Path, report_data: Dict[str, Any]):
    matrix = read_data(tmp_path, report_data)
    assert matrix.conductor_names == ['g1_A', 'g2_B']
    assert matrix.rows == [[value / 1e6 for value in row]
                           for row in report_data['iterations'][0]['matrix']['real']]
    assert matrix.rows[0][1] != matrix.rows[1][0]
    assert math.copysign(1.0, matrix.rows[1][1]) == -1.0


@pytest.mark.parametrize('field,value', [
    ('schema_version', 2), ('schema_version', True), ('schema_version', 1.0),
    ('last_completed_iteration', None), ('last_completed_iteration', True),
    ('last_completed_iteration', -1), ('last_completed_iteration', 1),
    ('input_file', 'another.lst'), ('iterations', []), ('iterations', None),
    ('build', {'version': 'FasterCap version 6.2.1'}),
    ('status', {'exit_code': 75, 'name': 'FC_CANNOT_CONVERGE'}),
    ('status', {'exit_code': False, 'name': 'FC_NORMAL_END'}),
    ('status', {'exit_code': 0, 'name': 'FC_FILE_ERROR'}),
])
def test_report_rejects_incompatible_identity_and_completion(
        tmp_path: Path, report_data: Dict[str, Any], field: str, value: Any):
    report_data[field] = value
    with pytest.raises(FasterCapError):
        read_data(tmp_path, report_data)


@pytest.mark.parametrize('field,value', [
    ('units', 'F/m'), ('units', None), ('reference_column', 2),
    ('row_conductors', []), ('row_conductors', ['g1_A', 'g1_A']),
    ('row_conductors', ['g1_A', '']), ('column_conductors', ['g2_B', 'g1_A']),
    ('real', [[1.0]]), ('real', [[1.0, 2.0]]),
    ('real', [[1.0, 2.0], [3.0, True]]), ('real', [[1.0, 2.0], [3.0, None]]),
    ('real', [[1.0, 2.0], [3.0, '4']]), ('real', [[1.0, 2.0], [3.0, math.nan]]),
    ('real', [[1.0, 2.0], [3.0, math.inf]]),
    ('real', [[1.0, 2.0], [3.0, math.nextafter(0.0, 1.0)]]),
    ('imaginary', [[0.0, 0.0], [0.0, math.nextafter(0.0, 1.0)]]),
    ('imaginary', [[0.0, 0.0], [0.0, None]]),
])
def test_report_rejects_invalid_matrix_and_unsupported_complex_or_2d_values(
        tmp_path: Path, report_data: Dict[str, Any], field: str, value: Any):
    # Even the smallest nonzero imaginary part is unsupported, not rounded away.
    report_data['iterations'][0]['matrix'][field] = value
    with pytest.raises(FasterCapError):
        read_data(tmp_path, report_data)


@pytest.mark.parametrize('field,value', [
    ('iteration', 1), ('iteration', True), ('finite', False), ('finite', 1),
    ('solve_status', {'exit_code': 75, 'name': 'FC_CANNOT_CONVERGE'}),
])
def test_report_checks_final_linear_solve_independently_of_process_status(
        tmp_path: Path, report_data: Dict[str, Any], field: str, value: Any):
    report_data['iterations'][0][field] = value
    with pytest.raises(FasterCapError):
        read_data(tmp_path, report_data)


def test_report_uses_last_completed_iteration(tmp_path: Path, report_data: Dict[str, Any]):
    last = copy.deepcopy(report_data['iterations'][0])
    last['iteration'] = 1
    last['matrix']['real'][0][0] = 2e-9
    report_data['iterations'].append(last)
    report_data['last_completed_iteration'] = 1
    assert read_data(tmp_path, report_data).rows[0][0] == 2e-9 / 1e6


@pytest.mark.parametrize('text', ['{', '[]', 'null', '{"schema_version":1,"schema_version":1}',
                                '{"schema_version":NaN}'])
def test_report_rejects_truncated_or_ambiguous_json(tmp_path: Path, text: str):
    path = tmp_path / 'report.json'
    path.write_text(text, encoding='utf-8')
    with pytest.raises(FasterCapError):
        read_numerical_report(path)


def test_missing_report_never_falls_back_to_console(tmp_path: Path):
    with pytest.raises(FasterCapError, match='Could not read'):
        read_numerical_report(tmp_path / 'missing.json')


@pytest.mark.parametrize('exit_code', [0, 75])
def test_runner_returns_created_report_even_when_solver_fails(tmp_path: Path, exit_code: int):
    report = tmp_path / 'report with spaces.json'
    process = mock.Mock(returncode=exit_code, stdout=io.StringIO('solver output'))
    def launch(arguments: Any, **kwargs: Any) -> Any:
        assert f'--report={report}' in arguments
        assert arguments[-1] == 'geometry.lst'
        report.write_text('{"incomplete":', encoding='utf-8')
        return process
    with mock.patch('kpex.common.solver_runner.subprocess.Popen', side_effect=launch):
        arguments = dict(exe_path='FasterCap', lst_file_path='geometry.lst',
                         log_path=str(tmp_path / 'solver.log'), tolerance=0.05, d_coeff=0.5,
                         ooc_condition=None, auto_preconditioner=False, galerkin_scheme=False,
                         jacobi_preconditioner=False, report_path=str(report))
        if exit_code == 0:
            result = run_fastercap(**arguments)
        else:
            with pytest.raises(FasterCapExecutionError) as failure:
                run_fastercap(**arguments)
            result = failure.value.result
    assert result.report_path == str(report)
    assert report.read_text(encoding='utf-8') == '{"incomplete":'


@pytest.mark.parametrize('invalid', ['existing', 'same-as-log', 'empty', 'quoted'])
def test_runner_rejects_unsafe_report_path_before_starting_or_truncating_log(tmp_path: Path, invalid: str):
    report = tmp_path / 'report.json'
    log = tmp_path / 'solver.log'
    value = str(report)
    if invalid == 'existing':
        report.write_text('keep report', encoding='utf-8')
    elif invalid == 'same-as-log':
        value = str(log)
    elif invalid == 'empty':
        value = ''
    elif invalid == 'quoted':
        value = str(tmp_path / 'a"b.json')
    with mock.patch('kpex.common.solver_runner.subprocess.Popen') as launch:
        with pytest.raises(FasterCapError):
            run_fastercap('FasterCap', 'geometry.lst', str(log), 0.05, 0.5, None,
                          False, False, False, report_path=value)
        launch.assert_not_called()
    assert not log.exists()
    if invalid == 'existing':
        assert report.read_text(encoding='utf-8') == 'keep report'


@pytest.mark.parametrize('version', [CONSOLE_FASTERCAP_VERSION, '6.3.0', FASTERCAP_VERSION])
def test_extraction_selects_report_by_version(tmp_path: Path, report_data: Dict[str, Any], version: str):
    # FasterCap writes numerical reports since 6.3.0. The console has other values than the report,
    # so falling back to it would be observable.
    reports_supported = version != CONSOLE_FASTERCAP_VERSION
    report_data['build']['version'] = f'FasterCap version {version}'
    console = 'Capacitance matrix is:\nDimension 2 x 2\ng1_A 9e-9 -2e-9\ng2_B -3e-9 8e-9\n'
    accounting = conductor_accounting(net_conductors(['A', 'B']))
    with small_deck_export(['A', 'B']):
        run = run_fastercap_layout(tmp_path, mock.Mock(), accounting, console,
                                   report_data if reports_supported else None,
                                   selection=fastercap_selection(version))
    assert any(argument.startswith('--report=') for argument in run.launch.call_args.args[0]) == reports_supported
    result = fastercap_layout_result(run, tmp_path, accounting)
    matrix = result.top_cell_extraction_result.c_result.field_solver_result.native_matrix
    assert list(matrix.conductor_ids) == ['A', 'B']
    expected = report_data['iterations'][0]['matrix']['real'] if reports_supported else [[9e-9, -2e-9], [-3e-9, 8e-9]]
    assert [list(row.values) for row in matrix.rows] == [[value / 1e6 for value in row] for row in expected]


@pytest.mark.parametrize('version', [CONSOLE_FASTERCAP_VERSION, FASTERCAP_VERSION])
@pytest.mark.parametrize('complete,reversed_order', [(True, False), (True, True), (False, False)])
def test_extraction_collects_exactly_the_conductors_of_its_deck(
        tmp_path: Path, version: str, complete: bool, reversed_order: bool):
    # The deck has no conductor of the scene's buried part, so the matrix needs none, from the console
    # or from the report. A matrix without one of the deck's conductors would leave it without
    # capacitance in the netlist: it must fail before any result.
    # A matrix in another order than the deck's keeps its order, which the saved conductor map follows.
    # The case and the saved result declare the buried part without surface.
    from kpex.common.field_solver import FieldSolverError
    from kpex.pex25d.accounting import SceneCapacitanceMap
    from tests.pex25d.pex25d_fixtures import buried_accounting_part_scene
    scene = buried_accounting_part_scene()
    accounting = SceneCapacitanceMap(scene)
    deck = FasterCapSceneExporter().export_deck(scene, output_dir_path=str(tmp_path / 'deck'))
    assert len(deck.conductor_ids) == 3, deck.conductor_ids
    solved = deck.conductor_ids if complete else deck.conductor_ids[:-1]
    if reversed_order:
        solved = list(reversed(solved))
    labels = [f'g{deck.conductor_ids.index(name) + 1}_{name}' for name in solved]
    rows = [[3e-9 if i == j else -1e-9 for j in range(len(labels))] for i in range(len(labels))]
    report = fastercap_report(labels, rows, version)

    run = run_fastercap_layout(tmp_path / 'extraction', scene, accounting, fastercap_console(labels, rows),
                               report if version == FASTERCAP_VERSION else None,
                               selection=fastercap_selection(version))
    assert list(run.case.conductor_ids) == deck.conductor_ids
    buried = sorted(set(accounting.parts) - set(deck.conductor_ids))
    assert list(run.case.conductor_ids_without_surface) == buried == ['A#x0']
    if not complete:
        with pytest.raises(FieldSolverError,
                           match=f"lacks conductors of the solver input: \\['{deck.conductor_ids[-1]}'\\]"):
            fastercap_layout_result(run, tmp_path / 'extraction', accounting, scene)
        return
    # The saved result says which part of which net each axis of the matrix is, without the scene
    from kpex_protobuf.kpex.result.solver_conductor_pb2 import ElectricalBody
    field = fastercap_layout_result(run, tmp_path / 'extraction', accounting, scene) \
        .top_cell_extraction_result.c_result.field_solver_result
    assert list(field.native_matrix.conductor_ids) == solved
    assert [c.conductor_id for c in field.conductors] == solved
    assert list(field.conductor_ids_without_surface) == buried
    assert {c.conductor_id: (c.body.kind, c.body.name, list(c.accounting_regions), c.layer, c.ground_plane)
            for c in field.conductors} == {
        'A': (ElectricalBody.NET, 'A', [], '', False),
        'A#x1': (ElectricalBody.NET, 'A', ['exterior'], '', False),
        'REF#substrate': (ElectricalBody.NET, 'REF', [], '', True),
    }
    # The netlist matrix joins the parts of A at its potential, without exclusions to leave out:
    # C_AA = 3 + 3 - 1 - 1, C_A,REF = -1 - 1 and C_REF,REF = 3 (fF), in the order of the native matrix
    netlist = field.netlist_matrix
    record = netlist.transformations[1].aggregation
    nets = {'A': 'A', 'A#x1': 'A', 'REF#substrate': 'REF'}
    assert list(record.group_ids) == [nets[conductor_id] for conductor_id in field.native_matrix.conductor_ids]
    assert not record.omitted_reference_conductor_ids and not record.omitted_couplings
    names = list(netlist.matrix.conductor_ids)
    assert names == list(dict.fromkeys(record.group_ids))
    expected = {('A', 'A'): 4e-15, ('A', 'REF'): -2e-15, ('REF', 'A'): -2e-15, ('REF', 'REF'): 3e-15}
    assert [list(row.values) for row in netlist.matrix.rows] == [
        approx([expected[(row_name, column_name)] for column_name in names]) for row_name in names]


@pytest.mark.parametrize('failed_exit', [False, True])
def test_extraction_keeps_failure_report_without_result(tmp_path: Path, failed_exit: bool):
    # The truncated report of a failed or incomplete solve is the evidence of the failure
    from kpex.common.field_solver import FieldSolverError
    from kpex_protobuf.kpex.result.solver_execution_pb2 import SolverExecution

    accounting = conductor_accounting(net_conductors(['A']))
    with small_deck_export(['A']):
        run = run_fastercap_layout(tmp_path, mock.Mock(), accounting, fastercap_console(['g1_A'], [[1e-9]]),
                                   '{"schema_version":1,', returncode=75 if failed_exit else 0)
    assert run.checkpoint.execution.status == (SolverExecution.FAILED if failed_exit else SolverExecution.SUCCEEDED)
    assert [output.artifact.path for output in run.checkpoint.outputs] == ['cases/layout/numerical-report.json']
    assert run.report.read_text(encoding='utf-8') == '{"schema_version":1,'
    with pytest.raises(FieldSolverError):
        fastercap_layout_result(run, tmp_path, accounting)


@pytest.mark.parametrize('input_path', ['plain.lst', 'directory with spaces/geometry.lst', 'tab\tname.lst'])
def test_input_argument_survives_fastercap_tokenizer(tmp_path: Path, input_path: str):
    process = mock.Mock(returncode=0, stdout=io.StringIO(''))
    with mock.patch('kpex.common.solver_runner.subprocess.Popen', return_value=process) as launch:
        result = run_fastercap('FasterCap', input_path, str(tmp_path / 'solver.log'),
                               0.05, 0.5, 0, True, False, False)
    argument = result.arguments[-1]
    assert argument == (f'"{input_path}"' if any(c.isspace() for c in input_path) else input_path)
    assert tuple(launch.call_args.args[0]) == result.arguments
    assert not launch.call_args.kwargs.get('shell', False)


def test_literal_quote_in_input_is_rejected_before_creating_log(tmp_path: Path):
    with mock.patch('kpex.common.solver_runner.subprocess.Popen') as launch:
        with pytest.raises(FasterCapError, match='double quotes'):
            run_fastercap('FasterCap', 'a"b.lst', str(tmp_path / 'solver.log'),
                          0.05, 0.5, 0, True, False, False)
    launch.assert_not_called()
    assert not (tmp_path / 'solver.log').exists()
