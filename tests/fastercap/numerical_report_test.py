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
from argparse import Namespace
import io
import json
import math
from pathlib import Path
from typing import Any, Dict, Optional
from unittest import mock

import allure
import pytest

from kpex.common.capacitance_matrix import CapacitanceMatrix
from kpex.fastercap.fastercap_error import FasterCapError, FasterCapExecutionError
from kpex.fastercap.fastercap_runner import run_fastercap
from kpex.fastercap.numerical_report import read_numerical_report
from tests.common.numeric_assertions import approx
from tests.common.saved_fastercap_result import (
    CELL_NAME, FasterCapDeckFiles, fastercap_console, fastercap_extraction_args, fastercap_process,
    net_scene_accounting, write_fastercap_deck,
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


@pytest.fixture
def extraction_args(tmp_path: Path) -> Namespace:
    return fastercap_extraction_args(tmp_path)


@pytest.fixture
def deck_files(tmp_path: Path) -> FasterCapDeckFiles:
    return write_fastercap_deck(tmp_path / 'deck')


@pytest.mark.parametrize('version', [None, '6.2.1', '6.3.0', '6.4.0'])
def test_extraction_selects_report_by_version_and_replaces_previous_output(
        tmp_path: Path, report_data: Dict[str, Any], extraction_args: Namespace, deck_files: FasterCapDeckFiles,
        version: Optional[str]):
    from packaging.version import Version
    from kpex.kpex_cli import KpexCLI
    from kpex.tool_version_constraints import Tool
    raw = tmp_path / f'{CELL_NAME}_FasterCap_Result_Matrix_Raw.csv'
    report = tmp_path / f'{CELL_NAME}_FasterCap_Report.json'
    report.write_text('stale report', encoding='utf-8')
    deck = deck_files.deck(['A', 'B'])
    report_data['input_file'] = deck.list_file
    reports_supported = version in ('6.3.0', '6.4.0')
    if reports_supported:
        report_data['build']['version'] = f'FasterCap version {version}'

    console = 'Capacitance matrix is:\nDimension 2 x 2\ng1_A 9e-9 -2e-9\ng2_B -3e-9 8e-9\n'
    report_text = json.dumps(report_data) if reports_supported else None

    class MatrixObserved(Exception):
        pass

    def observe(matrix: Any) -> CapacitanceMatrix:
        rows = [list(row.values) for row in matrix.rows]
        if reports_supported:
            assert rows == [[value / 1e6 for value in row]
                            for row in report_data['iterations'][0]['matrix']['real']]
        else:
            assert rows[0] == [9e-9 / 1e6, -2e-9 / 1e6]
        assert list(matrix.conductor_ids) == ['A', 'B']
        assert raw.is_file()
        raise MatrixObserved  # Stop at the existing netlist-processing boundary.

    cli = KpexCLI()
    cli.run_result = mock.Mock()
    with mock.patch.object(Tool, 'detect_version', return_value=Version(version) if version else None), \
         fastercap_process(console, report_text) as launch, \
         mock.patch('kpex.common.capacitance_matrix.symmetrized_capacitance_matrix', observe), \
         mock.patch.dict('os.environ', {}):
        for _ in range(2):
            with pytest.raises(MatrixObserved):
                cli.run_fastercap_extraction(extraction_args, mock.Mock(), deck, str(deck_files.scene),
                                             None, net_scene_accounting())
            assert (f'--report={report}' in launch.call_args.args[0]) == reports_supported


@pytest.mark.parametrize('version', ['6.2.1', '6.3.0'])
@pytest.mark.parametrize('complete,reversed_order', [(True, False), (True, True), (False, False)])
def test_extraction_collects_exactly_the_conductors_of_its_deck(
        tmp_path: Path, extraction_args: Namespace, version: str, complete: bool, reversed_order: bool):
    # The deck has no conductor of the scene's buried part, so the matrix needs none, from the console
    # or from the report. A matrix without one of the deck's conductors would leave it without
    # capacitance in the netlist: it must fail before writing any result.
    # A matrix in another order than the deck's keeps its order, which the saved conductor map follows.
    from packaging.version import Version
    from kpex import pex25d
    from kpex.kpex_cli import KpexCLI
    from kpex.pex25d.accounting import SceneCapacitanceMap
    from kpex.tool_version_constraints import Tool
    from kpex.fastercap.pex25d_exporter import FasterCapSceneExporter
    from tests.common.fastercap_report import numerical_report
    from tests.pex25d.pex25d_fixtures import buried_accounting_part_scene
    scene = buried_accounting_part_scene()
    deck = FasterCapSceneExporter().export_deck(scene, output_dir_path=str(tmp_path / 'deck'))
    scene_path = tmp_path / 'deck' / 'scene.pex25d.scene.pb'
    pex25d.write(scene, str(scene_path))
    assert len(deck.conductor_ids) == 3, deck.conductor_ids
    solved = deck.conductor_ids if complete else deck.conductor_ids[:-1]
    if reversed_order:
        solved = list(reversed(solved))
    labels = [f'g{deck.conductor_ids.index(name) + 1}_{name}' for name in solved]
    rows = [[3e-9 if i == j else -1e-9 for j in range(len(labels))] for i in range(len(labels))]

    report = json.dumps(numerical_report(labels, rows, deck.list_file)) if version == '6.3.0' else None

    class MatrixObserved(Exception):
        pass

    def observe(matrix: Any) -> CapacitanceMatrix:
        assert list(matrix.conductor_ids) == solved
        raise MatrixObserved  # Stop at the existing netlist-processing boundary.

    cli = KpexCLI()
    cli.run_result = mock.Mock()
    with mock.patch.object(Tool, 'detect_version', return_value=Version(version)), \
         fastercap_process(fastercap_console(labels, rows), report), \
         mock.patch('kpex.common.capacitance_matrix.symmetrized_capacitance_matrix', observe), \
         mock.patch.dict('os.environ', {}):
        expected = (MatrixObserved, None) if complete else \
            (FasterCapError, f"lacks conductors of the solver input: \\['{deck.conductor_ids[-1]}'\\]")
        with pytest.raises(expected[0], match=expected[1]):
            cli.run_fastercap_extraction(extraction_args, mock.Mock(), deck, str(scene_path), None,
                                         SceneCapacitanceMap(scene))
    assert (tmp_path / f'{CELL_NAME}_FasterCap_Result_Matrix_Raw.csv').exists() == complete
    if complete:
        # The saved result says which part of which net each axis of the matrix is, without the scene
        from kpex.common.pex_result import read_pex_result
        from kpex_protobuf.kpex.result.solver_conductor_pb2 import ElectricalBody
        result = read_pex_result(tmp_path / f'{CELL_NAME}_FasterCap_Result.pb')
        field = result.top_cell_extraction_result.c_result.field_solver_result
        assert list(field.native_matrix.conductor_ids) == solved
        assert [c.conductor_id for c in field.conductors] == solved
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
def test_extraction_keeps_failure_report_without_writing_matrix(
        tmp_path: Path, extraction_args: Namespace, deck_files: FasterCapDeckFiles, failed_exit: bool):
    from packaging.version import Version
    from kpex.kpex_cli import KpexCLI
    from kpex.tool_version_constraints import Tool

    deck = deck_files.deck(['A'])

    console = fastercap_console(['g1_A'], [[1e-9]])

    cli = KpexCLI()
    cli.run_result = mock.Mock()
    with mock.patch.object(Tool, 'detect_version', return_value=Version('6.3.0')), \
         fastercap_process(console, '{"schema_version":1,', returncode=75 if failed_exit else 0), \
         mock.patch.dict('os.environ', {}):
        with pytest.raises(FasterCapError):
            cli.run_fastercap_extraction(extraction_args, mock.Mock(), deck, str(deck_files.scene),
                                         None, net_scene_accounting())
    report = tmp_path / f'{CELL_NAME}_FasterCap_Report.json'
    assert report.is_file()
    assert any(call.args[1] == str(report) for call in cli.run_result.add_file.call_args_list)
    assert not (tmp_path / f'{CELL_NAME}_FasterCap_Result_Matrix_Raw.csv').exists()
    assert not list(tmp_path.glob(f'{CELL_NAME}_FasterCap_Result.pb*'))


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
