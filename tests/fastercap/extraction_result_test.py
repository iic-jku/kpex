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

"""The saved result of FasterCap extraction: what the writer records, and what extraction saves and lists."""

import io
import json
import logging
import os
from pathlib import Path
import sys
from typing import Any, List, TYPE_CHECKING
from unittest import mock

import allure
import pytest

from kpex.common.artifacts import ArtifactError, ProtobufEncoding, read_message, sha256_file
from kpex.common.pex_result import read_pex_result
from kpex.fastercap.fastercap_error import FasterCapError, FasterCapExecutionError
from kpex.fastercap.extraction_result import fastercap_solver_identity
from kpex.fastercap.pex25d_exporter import FasterCapDeck
from kpex_protobuf.kpex.result.capacitance_matrix_pb2 import CapacitanceDerivation as Derivation
from kpex_protobuf.kpex.result.pex_result_pb2 import PEXResult
from kpex_protobuf.kpex.result.solver_execution_pb2 import SolverArtifactRole, SolverExecution
from tests.common.numeric_assertions import approx
from tests.common.saved_fastercap_result import (
    CELL_NAME, FASTERCAP_VERSION, fastercap_console, fastercap_extraction_args, fastercap_extraction_inputs,
    fastercap_process, net_aggregation, net_conductors, net_scene_accounting, save_fastercap_result,
    transient_solver_read, write_fastercap_deck, write_fastercap_outputs,
)

if TYPE_CHECKING:
    from kpex.fastercap.extraction_result import _PreparedLayout

pytestmark = allure.parent_suite('Unit Tests')

ROWS = [[3.0e-9, -1.2345678901234567e-9], [-1.25e-9, 2.5e-9]]


def test_writer_records_native_matrix_and_relative_provenance(tmp_path: Path):
    from kpex.version import __version__
    saved = save_fastercap_result(tmp_path / 'run', ROWS)
    result = read_message(saved.path, PEXResult(), encoding=saved.encoding)
    assert (result.schema_version, result.kpex_version) == (1, __version__)
    assert result.top_cell_extraction_result.cell_name == CELL_NAME
    capacitance = result.top_cell_extraction_result.c_result.field_solver_result
    root = saved.path.parent
    assert capacitance.scene.path == 'FasterCap_Input_Files/FasterCap_Input.pex25d.scene.pb'
    assert [item.path for item in capacitance.inputs] == [path.relative_to(root).as_posix() for path in saved.inputs]
    assert [item.sha256 for item in capacitance.inputs] == [sha256_file(path) for path in saved.inputs]
    assert capacitance.log.path == saved.log.name
    output, = capacitance.outputs
    assert (output.artifact.path, output.role) == (saved.report.name, SolverArtifactRole.NUMERICAL_REPORT)
    assert list(capacitance.source_artifacts) == [capacitance.log, output.artifact]
    assert capacitance.derivation == Derivation.SURFACE_CHARGE
    execution = capacitance.execution
    assert execution.status == SolverExecution.SUCCEEDED and execution.return_code == 0
    assert list(execution.arguments) == ['FasterCap', f'--report={saved.report}', str(saved.inputs[0])]
    assert dict(execution.controlled_environment) == {'OMP_NUM_THREADS': '1'}
    executable = Path(sys.executable).resolve()
    assert (capacitance.solver.name, capacitance.solver.version) == ('fastercap', FASTERCAP_VERSION)
    assert capacitance.solver.executable_path == str(executable)
    assert capacitance.solver.executable_sha256 == sha256_file(executable)
    assert list(capacitance.native_matrix.native_labels) == ['g1_A', 'g2_B']


def _prepare(root: Path, deck: FasterCapDeck, scene: Path, executable: str, log: Path) -> '_PreparedLayout':
    from kpex.fastercap.extraction_result import _prepare_layout
    return _prepare_layout(root=root, cell_name=CELL_NAME, deck=deck, scene_path=str(scene),
                           conductors=net_conductors(deck.conductor_ids),
                           extraction_inputs=fastercap_extraction_inputs(root), executable=executable,
                           log_path=str(log), report_path=str(root / 'report.json'),
                           num_threads=1, tolerance=0.05, d_coeff=0.5, ooc_condition=0,
                           auto_preconditioner=True, galerkin_scheme=False, jacobi_preconditioner=False)


def test_file_outside_the_result_directory_is_rejected(tmp_path: Path):
    # A path that the result cannot reference relatively would not survive moving the directory.
    from kpex.tool_version_constraints import Tool

    root = tmp_path / 'run'
    files = write_fastercap_deck(root / 'deck')
    log = tmp_path / 'other' / 'solver.log'
    with mock.patch.object(Tool, 'detect_version', return_value=None), pytest.raises(ArtifactError, match='is not below'):
        _prepare(root, files.deck(['A']), files.scene, sys.executable, log)
    assert not log.exists()


@pytest.mark.parametrize('case', ['console', 'report', 'missing-log', 'missing-report', 'wrong-input', 'wrong-version',
                                  'stale-before-launch'])
def test_collect_layout_without_executable(tmp_path: Path, case: str):
    from packaging.version import Version
    from kpex.tool_version_constraints import Tool
    from tests.common.fastercap_report import numerical_report

    files = write_fastercap_deck(tmp_path / 'deck with spaces')
    deck = files.deck(['A'])
    program = tmp_path / 'solver.exe'
    program.write_bytes(b'fixture')
    program.chmod(0o755)
    log, report = tmp_path / 'output.log', tmp_path / 'report.json'
    version = None if case == 'console' else Version(FASTERCAP_VERSION)
    with mock.patch.object(Tool, 'detect_version', return_value=version), \
         mock.patch('subprocess.Popen', side_effect=AssertionError('unexpected launch')):
        prepared = _prepare(tmp_path, deck, files.scene, str(program), log)
        if case == 'stale-before-launch':
            report.write_bytes(b'unowned')
            with pytest.raises(FasterCapError, match='already exists'):
                prepared.launch()
            assert report.read_bytes() == b'unowned' and not log.exists()
            return

    # The caller can reuse its mutable deck description. A fresh report has
    # a different value from the console, so falling back would be observable.
    data = numerical_report(['g1_A'], [[7e-9]], 'other.lst' if case == 'wrong-input' else deck.list_file)
    if case == 'wrong-version':
        data['build']['version'] = 'FasterCap version 6.4.0'
    deck.paths.clear()
    deck.conductor_ids.clear()
    with fastercap_process(fastercap_console(['g1_A'], [[2e-9]]), json.dumps(data) if version else None) as start:
        completed = prepared.launch()
    start.assert_called_once()
    program.unlink()
    if case == 'missing-log':
        log.unlink()
    elif case == 'missing-report':
        report.unlink()

    with mock.patch.object(Tool, 'detect_version', side_effect=AssertionError('unexpected probe')), \
         mock.patch('subprocess.Popen', side_effect=AssertionError('unexpected launch')):
        if case in ('missing-log', 'missing-report'):
            with pytest.raises(ArtifactError, match=log.name if case == 'missing-log' else report.name):
                completed.collect(net_aggregation)
        elif case in ('wrong-input', 'wrong-version'):
            with pytest.raises(FasterCapError, match='different solver input|build version differs'):
                completed.collect(net_aggregation)
        else:
            result = completed.collect(net_aggregation)
            assert result == completed.collect(net_aggregation)
            field = result.top_cell_extraction_result.c_result.field_solver_result
            assert list(field.native_matrix.conductor_ids) == ['A']
            assert field.native_matrix.rows[0].values[0] == approx(7e-15 if version else 2e-15)
            assert [item.path for item in field.source_artifacts] == ([log.name, report.name] if version else [log.name])


@pytest.mark.parametrize('system', ['Windows', 'Linux'])
def test_layout_recollection_uses_original_path_rules(tmp_path: Path, system: str):
    from pathlib import PurePosixPath, PureWindowsPath
    from kpex.fastercap.extraction_result import _collect_layout_matrix

    saved = save_fastercap_result(tmp_path / 'moved', ROWS)
    field = read_pex_result(saved.path).top_cell_extraction_result.c_result.field_solver_result
    # The source directories do not exist on this machine. A backslash is
    # part of a POSIX directory name but separates components on Windows.
    original = PureWindowsPath(r'C:\runs\first run') if system == 'Windows' else PurePosixPath(r'/runs\first run')
    primary = str(original / field.inputs[0].path)
    output = field.outputs[0].artifact
    field.solver.operating_system = system
    field.execution.arguments[-2:] = [f'--report={original / output.path}', f'"{primary}"']
    write_fastercap_outputs(saved.log, saved.report, primary, field.native_matrix.native_labels, ROWS)
    output.sha256 = field.source_artifacts[1].sha256 = sha256_file(saved.report)
    assert _collect_layout_matrix(saved.path.parent, field, saved.conductor_ids) == field.native_matrix


@pytest.mark.parametrize('with_report', [True, False])
def test_layout_recollection_rejects_ambiguous_saved_input(tmp_path: Path, with_report: bool):
    from kpex.fastercap.extraction_result import _collect_layout_matrix

    saved = save_fastercap_result(tmp_path / 'moved', ROWS, with_report=with_report)
    field = read_pex_result(saved.path).top_cell_extraction_result.c_result.field_solver_result
    # Once moved, there is no way to tell where alias/.. actually led.
    primary = str(saved.path.parent / 'alias' / '..' / field.inputs[0].path)
    field.execution.arguments[-1] = primary
    if with_report:
        write_fastercap_outputs(saved.log, saved.report, primary, field.native_matrix.native_labels, ROWS)
        field.outputs[0].artifact.sha256 = field.source_artifacts[1].sha256 = sha256_file(saved.report)
    with pytest.raises(FasterCapError, match='input'):
        _collect_layout_matrix(saved.path.parent, field, saved.conductor_ids)


@pytest.mark.skipif(os.name != 'posix', reason='POSIX symlink followed by parent traversal')
@pytest.mark.parametrize('item', ['list', 'panel', 'scene'])
def test_layout_rejects_ambiguous_input_before_launch(tmp_path: Path, item: str):
    from kpex.common import solver_runner

    # Both decks exist. The filesystem steps back from the target of alias
    # while abspath would silently select a stale file under the result root.
    target = tmp_path / 'other' / 'nested'
    target.mkdir(parents=True)
    (tmp_path / 'alias').symlink_to(target, target_is_directory=True)
    files = write_fastercap_deck(target.parent / 'deck')
    stale = write_fastercap_deck(tmp_path / 'deck')
    index = {'list': 0, 'panel': 1, 'scene': 2}[item]
    selected = [*files.inputs, files.scene]
    other = [*stale.inputs, stale.scene][index]
    other.write_bytes(b'stale')
    selected[index] = tmp_path / 'alias' / '..' / 'deck' / other.name
    assert not selected[index].samefile(other) and sha256_file(selected[index]) != sha256_file(other)
    deck = FasterCapDeck(paths=[str(path) for path in selected[:2]], conductor_ids=['A'])
    with mock.patch.object(solver_runner, 'run_solver', wraps=solver_runner.run_solver) as launched:
        with pytest.raises(ArtifactError, match='input'):
            _extract(tmp_path, deck, selected[2], FASTERCAP_VERSION, ['g1_A'], [[3e-9]])
        assert launched.call_count == 0
    assert not (tmp_path / f'{CELL_NAME}_FasterCap_Result.pb').exists()


def test_layout_parent_input_identifies_the_same_deck(tmp_path: Path):
    from packaging.version import Version
    from kpex.tool_version_constraints import Tool
    from tests.common.fastercap_report import numerical_report

    work = tmp_path / 'work'
    work.mkdir()
    files = write_fastercap_deck(work / '..' / 'deck')
    with mock.patch.object(Tool, 'detect_version', return_value=Version(FASTERCAP_VERSION)):
        prepared = _prepare(tmp_path, files.deck(['A']), files.scene, sys.executable, tmp_path / 'output.log')
    primary = prepared.arguments[-1].strip('"')
    assert Path(primary).samefile(files.inputs[0])
    data = numerical_report(['g1_A'], [[3e-9]], primary)
    with fastercap_process('', json.dumps(data)):
        result = prepared.launch().collect(net_aggregation)
    field = result.top_cell_extraction_result.c_result.field_solver_result
    assert field.inputs[0].sha256 == sha256_file(files.inputs[0])


@pytest.mark.parametrize('inside', [True, False])
def test_layout_collection_with_relative_quoted_input(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, inside: bool):
    from packaging.version import Version
    from kpex.common.pex_result import write_pex_result
    from kpex.fastercap.extraction_result import _collect_layout_matrix
    from kpex.tool_version_constraints import Tool
    from tests.common.fastercap_report import numerical_report

    # From inside the run only the tail is known. From above it the
    # original run name is also part of the quoted input, even after moving.
    root = tmp_path / 'first run'
    files = write_fastercap_deck(root / 'nested' / 'with spaces')
    cwd = root / 'nested' if inside else tmp_path
    monkeypatch.chdir(cwd)
    paths = [str(path.relative_to(cwd)) for path in files.inputs]
    deck = FasterCapDeck(paths=paths, conductor_ids=['A'])
    with mock.patch.object(Tool, 'detect_version', return_value=Version(FASTERCAP_VERSION)):
        prepared = _prepare(root, deck, files.scene, sys.executable, root / 'output.log')
    assert prepared.arguments[-1] == f'"{deck.list_file}"'
    data = numerical_report(['g1_A'], [[7e-9]], deck.list_file)
    with fastercap_process('', json.dumps(data)):
        completed = prepared.launch()
    monkeypatch.chdir(tmp_path)
    path = root / 'result.pb'
    write_pex_result(path, completed.collect(net_aggregation))
    moved = root.rename(tmp_path / 'moved')
    field = read_pex_result(moved / path.name).top_cell_extraction_result.c_result.field_solver_result
    assert _collect_layout_matrix(moved, field, ['A']).rows[0].values[0] == approx(7e-15)
    if not inside:
        field.execution.arguments[-2] = '--report=' + str(tmp_path / 'second run' / 'report.json')
        with pytest.raises(FasterCapError, match='report'):
            _collect_layout_matrix(moved, field, ['A'])


@pytest.mark.parametrize('change', ['solver', 'panel', 'scene', 'report'])
def test_layout_evidence_is_detached_from_returned_messages(tmp_path: Path, change: str):
    from packaging.version import Version
    from kpex.tool_version_constraints import Tool
    from tests.common.fastercap_report import numerical_report

    files = write_fastercap_deck(tmp_path / 'deck')
    deck = files.deck(['A'])
    with mock.patch.object(Tool, 'detect_version', return_value=Version(FASTERCAP_VERSION)):
        prepared = _prepare(tmp_path, deck, files.scene, sys.executable, tmp_path / 'output.log')
    data = numerical_report(['g1_A'], [[7e-9]], deck.list_file)
    with fastercap_process('', json.dumps(data)):
        completed = prepared.launch()
    # Frozen records alone do not freeze the protobuf messages an observer receives.
    if change == 'solver':
        prepared.inputs.solver.executable_sha256 = '0' * 64
        result = completed.collect(net_aggregation).top_cell_extraction_result.c_result.field_solver_result
        assert result.solver.executable_sha256 == sha256_file(Path(sys.executable))
        return
    if change == 'panel':
        source = prepared.inputs.artifacts[1]
    elif change == 'scene':
        source = prepared.scene
    else:
        source = completed.report
    path = tmp_path / source.path
    path.write_bytes(path.read_bytes() + b' ')
    source.sha256 = sha256_file(path)
    with pytest.raises(ArtifactError, match='SHA256 mismatch'):
        completed.collect(net_aggregation)


def test_undetected_version_is_recorded_as_unknown():
    _, solver = fastercap_solver_identity(sys.executable, None)
    assert solver.version == ''


def test_missing_executable_is_reported(tmp_path: Path):
    with pytest.raises(FasterCapError, match='was not found'):
        fastercap_solver_identity(str(tmp_path / 'absent'), None)


# 'lvsdb': the LVS database given with --lvsdb changes while the solver runs, as a concurrent LVS run
# would rewrite it: the result would record the fingerprint of another database than the deck's.
# 'lvs-deck': the LVS deck of a layout run changes while the solver runs: the result would record
# a deck that did not write its LVS database
@pytest.mark.parametrize('change', ['none', 'before', 'path', 'panel-before', 'panel', 'executable', 'scene', 'launch',
                                    'lvsdb', 'lvs-deck'])
def test_layout_binds_solver_and_deck_at_launch(tmp_path: Path, change: str):
    from packaging.version import Version
    from kpex.kpex_cli import KpexCLI
    from kpex.tool_version_constraints import Tool

    files = write_fastercap_deck(tmp_path / 'deck with spaces')
    deck = files.deck(['A'])
    program = tmp_path / 'solver.exe'
    program.write_bytes(b'original')
    program.chmod(0o755)
    digest = sha256_file(program)
    lvs_script = tmp_path / 'lvs deck' / 'sky130A.lvs'
    args = fastercap_extraction_args(tmp_path, lvs_script=lvs_script if change == 'lvs-deck' else None)
    args.fastercap_exe_path = program.name
    cli = KpexCLI()
    cli.run_result = mock.Mock()
    path = tmp_path / f'{CELL_NAME}_FasterCap_Result.pb'
    path.write_bytes(b'stale result')
    log = tmp_path / f'{CELL_NAME}_FasterCap_Output.txt'
    log.write_text('old log', encoding='utf-8')

    def detect(executable: str) -> Version:
        # The report decision must describe the same program as the launch.
        if change == 'before':
            program.write_bytes(b'replacement')
        if change == 'panel-before':
            files.inputs[1].write_bytes(b'replacement')
        if change == 'path':
            # Even an identical binary at a different location is a different command target.
            other = tmp_path / 'other'
            other.mkdir()
            replacement = other / program.name
            replacement.write_bytes(program.read_bytes())
            replacement.chmod(0o755)
            os.environ['PATH'] = str(other) + os.pathsep + os.environ['PATH']
        return Version('6.2.1')

    def launch(arguments: List[str], **kwargs: Any) -> Any:
        if change == 'launch':
            raise OSError('cannot start fixture')
        if change == 'scene':
            files.scene.write_bytes(b'replacement')
        if change == 'panel':
            files.inputs[1].write_bytes(b'replacement')
        if change == 'executable':
            program.write_bytes(b'replacement')
        if change == 'lvsdb':
            Path(args.lvsdb_path).write_bytes(b'another LVS database')
        if change == 'lvs-deck':
            lvs_script.write_text('# another LVS deck\n', encoding='utf-8')
        return mock.Mock(returncode=0, stdout=io.StringIO(
            'Capacitance matrix is:\nDimension 1 x 1\ng1_A 2e-9\n'))

    with mock.patch.dict(os.environ, {'PATH': str(tmp_path) + os.pathsep + os.environ['PATH']}), \
         mock.patch.object(Tool, 'detect_version', side_effect=detect), \
         mock.patch('kpex.common.solver_runner.subprocess.Popen', side_effect=launch) as start, \
         mock.patch('kpex.common.capacitance_matrix.symmetrized_capacitance_matrix', side_effect=MatrixObserved):
        expected = {'none': MatrixObserved, 'scene': ArtifactError, 'lvsdb': ArtifactError,
                    'lvs-deck': ArtifactError}.get(change, FasterCapExecutionError)
        with pytest.raises(expected) as caught:
            cli.run_fastercap_extraction(args, mock.Mock(), deck, str(files.scene), None, net_scene_accounting())

    before_launch = change in ('before', 'path', 'panel-before')
    assert start.call_count == (0 if before_launch else 1)
    if before_launch:
        assert log.read_text(encoding='utf-8') == 'old log'
    if change != 'none':
        assert not path.exists()
        if change == 'scene':
            assert files.scene.name in str(caught.value)
        elif change == 'lvsdb':
            assert str(caught.value) == f"Extraction input '{args.lvsdb_path}' changed during the run (SHA256 mismatch)"
        elif change == 'lvs-deck':
            assert str(caught.value) == f"The LVS deck of '{lvs_script}' changed during the run"
        else:
            assert caught.value.result.returncode == (None if before_launch or change == 'launch' else 0)
        if change in ('panel', 'executable', 'scene', 'lvsdb', 'lvs-deck'):
            assert 'g1_A' in log.read_text(encoding='utf-8')
        return
    assert 'old log' not in log.read_text(encoding='utf-8')
    assert start.call_args.kwargs['executable'] == str(program.resolve())
    saved = read_pex_result(path).top_cell_extraction_result.c_result.field_solver_result
    assert (saved.solver.executable_path, saved.solver.executable_sha256) == (str(program.resolve()), digest)
    assert list(saved.execution.arguments) == start.call_args.args[0] == [
        program.name, '-b', '-i', '-v', '-a0.05', '-d0.5', '-f0', '-ap', f'"{deck.list_file}"']
    assert [item.sha256 for item in saved.inputs] == [sha256_file(item) for item in files.inputs]
    # What the deck derives from, as validation fingerprinted it before reading
    assert read_pex_result(path).inputs == args.extraction_inputs


@pytest.mark.parametrize('outcome', ['success', 'launch-error', 'nonzero', 'parent-changed'])
def test_layout_owns_child_environment(tmp_path: Path, outcome: str):
    from kpex.kpex_cli import KpexCLI
    from kpex.tool_version_constraints import Tool

    files = write_fastercap_deck(tmp_path / 'deck')
    args = fastercap_extraction_args(tmp_path)
    args.num_threads = 3
    cli = KpexCLI()
    cli.run_result = mock.Mock()

    def launch(arguments: List[str], **kwargs: Any) -> Any:
        if outcome == 'launch-error':
            raise OSError('cannot start fixture')
        if outcome == 'parent-changed':
            # A concurrent change must neither be undone nor attributed to this run.
            os.environ['OMP_NUM_THREADS'] = '7'
        return mock.Mock(returncode=75 if outcome == 'nonzero' else 0,
                         stdout=io.StringIO(fastercap_console(['g1_A'], [[2e-9]])))

    with mock.patch.dict(os.environ, {'OMP_NUM_THREADS': '9', 'OTHER_SETTING': 'keep'}), \
         mock.patch.object(Tool, 'detect_version', return_value=None), \
         mock.patch('kpex.common.solver_runner.subprocess.Popen', side_effect=launch) as start, \
         mock.patch('kpex.common.capacitance_matrix.symmetrized_capacitance_matrix', side_effect=MatrixObserved):
        failure = outcome in ('launch-error', 'nonzero')
        with pytest.raises(FasterCapExecutionError if failure else MatrixObserved) as caught:
            cli.run_fastercap_extraction(args, mock.Mock(), files.deck(['A']), str(files.scene),
                                         None, net_scene_accounting())
        assert os.environ['OMP_NUM_THREADS'] == ('7' if outcome == 'parent-changed' else '9')
    path = tmp_path / f'{CELL_NAME}_FasterCap_Result.pb'
    if failure:
        assert caught.value.result.returncode == (75 if outcome == 'nonzero' else None)
        assert not path.exists()
    else:
        saved = read_pex_result(path).top_cell_extraction_result.c_result.field_solver_result
        assert dict(saved.execution.controlled_environment) == {'OMP_NUM_THREADS': '3'}
    child = start.call_args.kwargs['env']
    assert child['OMP_NUM_THREADS'] == '3' and child['OTHER_SETTING'] == 'keep'


@pytest.mark.parametrize('change', ['log', 'log-copy', 'report', 'late-report', 'panel'])
def test_layout_collects_only_completed_run(tmp_path: Path, change: str):
    from packaging.version import Version
    from kpex.kpex_cli import KpexCLI
    from kpex.tool_version_constraints import Tool
    from tests.common.fastercap_report import numerical_report

    files = write_fastercap_deck(tmp_path / 'deck')
    deck = files.deck(['A'])
    log = tmp_path / f'{CELL_NAME}_FasterCap_Output.txt'
    report = tmp_path / f'{CELL_NAME}_FasterCap_Report.json'
    version = Version(FASTERCAP_VERSION) if change in ('report', 'late-report') else None
    cli = KpexCLI()
    cli.run_result = mock.Mock()

    def write_report(value: float):
        data = numerical_report(['g1_A'], [[value]], input_file=deck.list_file)
        report.write_text(json.dumps(data), encoding='utf-8')

    def launch(arguments: List[str], **kwargs: Any) -> Any:
        if change == 'report':
            write_report(2e-9)
        return mock.Mock(returncode=0, stdout=io.StringIO(fastercap_console(['g1_A'], [[2e-9]])))

    def replace_before_collection(kind: Any, path: str, **kwargs: Any):
        # The CLI lists the log after the process returns. Even valid replacements
        # with matching input, version and conductor labels are not its outputs.
        if path != str(log):
            return
        if change == 'log':
            write_fastercap_outputs(log, None, deck.list_file, ['g1_A'], [[7e-9]])
        elif change == 'log-copy':
            copy = tmp_path / 'copy'
            copy.write_bytes(log.read_bytes())
            copy.replace(log)
        elif change == 'panel':
            files.inputs[1].write_bytes(b'another deck')
        else:
            write_report(7e-9)

    cli.run_result.add_file.side_effect = replace_before_collection
    with mock.patch.dict(os.environ, {}), mock.patch.object(Tool, 'detect_version', return_value=version), \
         mock.patch('kpex.common.solver_runner.subprocess.Popen', side_effect=launch) as start, \
         mock.patch('kpex.common.capacitance_matrix.symmetrized_capacitance_matrix', side_effect=MatrixObserved), \
         pytest.raises((ArtifactError, FasterCapError)) as caught:
        cli.run_fastercap_extraction(fastercap_extraction_args(tmp_path), mock.Mock(), deck, str(files.scene),
                                     None, net_scene_accounting())
    assert start.call_count == 1
    expected = files.inputs[1] if change == 'panel' else report if version else log
    assert expected.name in str(caught.value)
    assert not list(tmp_path.glob(f'{CELL_NAME}_FasterCap_Result.pb*'))
    assert not (tmp_path / f'{CELL_NAME}_FasterCap_Result_Matrix_Raw.csv').exists()


@pytest.mark.parametrize('state', ['replaced', 'late'])
def test_layout_report_is_bound_before_success_notification(tmp_path: Path, state: str):
    from packaging.version import Version
    from kpex import log
    from kpex.kpex_cli import KpexCLI
    from kpex.tool_version_constraints import Tool
    from tests.common.fastercap_report import numerical_report

    files = write_fastercap_deck(tmp_path / 'deck')
    deck = files.deck(['A'])
    report = tmp_path / f'{CELL_NAME}_FasterCap_Report.json'
    original = json.dumps(numerical_report(['g1_A'], [[2e-9]], deck.list_file)) if state == 'replaced' else None
    other = json.dumps(numerical_report(['g1_A'], [[7e-9]], deck.list_file))

    class ReplaceOnSuccess(logging.Handler):
        def emit(self, record: logging.LogRecord):
            if record.getMessage().startswith('FasterCap succeeded after'):
                assert (report.read_text(encoding='utf-8') if report.exists() else None) == original
                report.write_text(other, encoding='utf-8')

    cli = KpexCLI()
    handler = ReplaceOnSuccess()
    level = log.get_log_level()
    log.set_log_level(log.LogLevel.INFO)
    log.register_additional_handler(handler)
    try:
        with mock.patch.object(Tool, 'detect_version', return_value=Version(FASTERCAP_VERSION)), \
                fastercap_process(fastercap_console(['g1_A'], [[2e-9]]), original, missing_report=state == 'late'), \
                mock.patch('kpex.common.capacitance_matrix.symmetrized_capacitance_matrix', side_effect=MatrixObserved), \
                pytest.raises((ArtifactError, FasterCapError), match=report.name):
            cli.run_fastercap_extraction(fastercap_extraction_args(tmp_path), mock.Mock(), deck, str(files.scene),
                                         None, net_scene_accounting())
    finally:
        log.deregister_additional_handler(handler)
        log.set_log_level(level)
    assert report.read_text(encoding='utf-8') == other
    assert not list(tmp_path.glob(f'{CELL_NAME}_FasterCap_Result.pb*'))
    assert not (tmp_path / f'{CELL_NAME}_FasterCap_Result_Matrix_Raw.csv').exists()


@pytest.mark.parametrize('source', ['console', 'report'])
def test_layout_verifies_bytes_used_to_parse_matrix(tmp_path: Path, source: str):
    from packaging.version import Version
    from kpex.tool_version_constraints import Tool
    from tests.common.fastercap_report import numerical_report

    files = write_fastercap_deck(tmp_path / 'deck')
    deck = files.deck(['A'])
    log = tmp_path / 'output.log'
    version = Version(FASTERCAP_VERSION) if source == 'report' else None
    with mock.patch.object(Tool, 'detect_version', return_value=version):
        prepared = _prepare(tmp_path, deck, files.scene, sys.executable, log)
    data = json.dumps(numerical_report(['g1_A'], [[2e-9]], deck.list_file)) if version else None
    with fastercap_process(fastercap_console(['g1_A'], [[2e-9]]), data):
        completed = prepared.launch()
    path = tmp_path / 'report.json' if version else log
    original = path.read_bytes()
    changed = original.replace(b'2e-09', b'7e-09')
    assert changed != original

    # Only the full read for parsing sees a different, valid matrix. The
    # streaming hashes before and after the read see the original file.
    with transient_solver_read(path, original, changed) as reads, \
            pytest.raises(ArtifactError, match='SHA256 mismatch'):
        completed.collect(net_aggregation)
    assert reads and path.read_bytes() == original
    native = completed.collect(net_aggregation).top_cell_extraction_result.c_result.field_solver_result.native_matrix
    assert native.rows[0].values[0] == approx(2e-15)


class MatrixObserved(Exception):
    """Stops extraction at the existing netlist-processing boundary"""


@pytest.mark.skipif(os.name != 'posix', reason='POSIX script dispatch by invocation name')
@pytest.mark.parametrize('lookup', ['explicit', 'PATH'])
def test_layout_probes_and_runs_same_wrapper_alias(tmp_path: Path, lookup: str):
    from kpex.kpex_cli import KpexCLI

    files = write_fastercap_deck(tmp_path / 'deck')
    program = tmp_path / 'dispatch'
    alias = tmp_path / 'FasterCap'
    # The kernel supplies the script path as $0. Preserving argv alone can select
    # a different program at launch even when both names have identical bytes.
    program.write_text(
        '#!/bin/sh\n'
        'case "$0" in\n'
        '  */FasterCap) version=6.2.1; value=2e-9 ;;\n'
        '  *) version=6.4.0; value=4e-9 ;;\n'
        'esac\n'
        'echo "FasterCap $version"\n'
        'if [ "$1" != "--version" ]; then\n'
        '  echo "Capacitance matrix is:"\n'
        '  echo "Dimension 1 x 1"\n'
        '  echo "g1_A $value"\n'
        'fi\n', encoding='utf-8')
    program.chmod(0o755)
    alias.symlink_to(program)
    args = fastercap_extraction_args(tmp_path)
    args.fastercap_exe_path = alias.name if lookup == 'PATH' else str(alias)
    cli = KpexCLI()
    cli.run_result = mock.Mock()
    with mock.patch.dict(os.environ, {'PATH': str(tmp_path) + os.pathsep + os.environ['PATH']}), \
         mock.patch('kpex.common.capacitance_matrix.symmetrized_capacitance_matrix', side_effect=MatrixObserved), \
         pytest.raises(MatrixObserved):
        cli.run_fastercap_extraction(args, mock.Mock(), files.deck(['A']), str(files.scene),
                                     None, net_scene_accounting())

    result = read_pex_result(tmp_path / f'{CELL_NAME}_FasterCap_Result.pb')
    field = result.top_cell_extraction_result.c_result.field_solver_result
    assert field.execution.arguments[0] == args.fastercap_exe_path
    assert field.solver.executable_path == str(program.resolve())
    assert field.solver.executable_sha256 == sha256_file(program)
    assert field.solver.version == '6.2.1'
    assert field.native_matrix.rows[0].values[0] == approx(2e-15)


@pytest.mark.parametrize('link', ['hardlink', 'symlink', 'same-name'])
def test_layout_log_link_cannot_truncate_panel(tmp_path: Path, link: str):
    from kpex.kpex_cli import KpexCLI
    from kpex.tool_version_constraints import Tool

    files = write_fastercap_deck(tmp_path / 'deck')
    panel = files.inputs[1]
    original = panel.read_bytes()
    log = tmp_path / f'{CELL_NAME}_FasterCap_Output.txt'
    if link == 'same-name':
        # A deck can already use the requested log name as a panel file.
        panel.rename(log)
        panel = files.inputs[1] = log
        files.inputs[0].write_text(f'C {panel} 1.0 0 0 0\n', encoding='utf-8')
    elif link == 'hardlink':
        log.hardlink_to(panel)
    else:
        try:
            log.symlink_to(panel)
        except OSError as exc:
            pytest.skip(f'Cannot create a symlink: {exc}')

    def launch(*args: Any, **kwargs: Any):
        assert panel.read_bytes() == original
        raise AssertionError('solver launched on linked log')

    cli = KpexCLI()
    cli.run_result = mock.Mock()
    with mock.patch.dict(os.environ, {}), mock.patch.object(Tool, 'detect_version', return_value=None), \
         mock.patch('subprocess.Popen', side_effect=launch) as start, \
         pytest.raises(FasterCapExecutionError) as caught:
        cli.run_fastercap_extraction(fastercap_extraction_args(tmp_path), mock.Mock(), files.deck(['A']),
                                     str(files.scene), None, net_scene_accounting())
    start.assert_not_called()
    assert caught.value.result.returncode is None
    assert panel.read_bytes() == original
    assert log.samefile(panel)


@pytest.mark.skipif(os.name != 'posix', reason='POSIX executable script')
def test_layout_log_cannot_truncate_solver_itself(tmp_path: Path):
    from kpex.kpex_cli import KpexCLI

    files = write_fastercap_deck(tmp_path / 'deck')
    # The configured executable can itself have the generated log name.
    program = tmp_path / f'{CELL_NAME}_FasterCap_Output.txt'
    original = b'#!/bin/sh\necho FasterCap 6.2.1\n'
    program.write_bytes(original)
    program.chmod(0o755)
    args = fastercap_extraction_args(tmp_path)
    args.fastercap_exe_path = str(program)
    cli = KpexCLI()
    cli.run_result = mock.Mock()
    with mock.patch.dict(os.environ, {}), pytest.raises(FasterCapExecutionError) as caught:
        cli.run_fastercap_extraction(args, mock.Mock(), files.deck(['A']), str(files.scene),
                                     None, net_scene_accounting())
    assert program.read_bytes() == original
    assert caught.value.result.returncode is None


@pytest.mark.skipif(os.name != 'posix', reason='POSIX executable script')
@pytest.mark.parametrize('owner', ['solver', 'invocation', 'target', 'intermediate', 'list', 'panel', 'scene'])
def test_layout_report_does_not_remove_solver_or_inputs(tmp_path: Path, owner: str):
    from kpex.kpex_cli import KpexCLI

    files = write_fastercap_deck(tmp_path / 'deck')
    report = tmp_path / f'{CELL_NAME}_FasterCap_Report.json'
    program = report if owner in ('solver', 'target') else tmp_path / 'program'
    program.write_bytes(b'#!/bin/sh\necho FasterCap 6.3.0\n')
    program.chmod(0o755)
    scene = files.scene
    invocation = program
    # The invoked name and the resolved program can be different entries.
    if owner in ('invocation', 'target'):
        invocation = report if owner == 'invocation' else tmp_path / 'alias'
        invocation.symlink_to(program)
    elif owner == 'intermediate':
        invocation = tmp_path / 'alias'
        invocation.symlink_to(report.name)
        report.symlink_to(program.name)
    elif owner == 'scene':
        scene = scene.rename(report)
    elif owner in ('list', 'panel'):
        index = 0 if owner == 'list' else 1
        files.inputs[index] = files.inputs[index].rename(report)
    original = report.read_bytes()
    args = fastercap_extraction_args(tmp_path)
    args.fastercap_exe_path = str(invocation)
    cli = KpexCLI()
    cli.run_result = mock.Mock()
    with mock.patch.dict(os.environ, {}), pytest.raises((ArtifactError, FasterCapError)):
        cli.run_fastercap_extraction(args, mock.Mock(), files.deck(['A']), str(scene), None, net_scene_accounting())
    assert report.is_file() and report.read_bytes() == original
    assert report.is_symlink() == (owner in ('invocation', 'intermediate'))
    assert invocation.resolve(strict=True) == program
    assert not (tmp_path / f'{CELL_NAME}_FasterCap_Output.txt').exists()


@pytest.mark.skipif(os.name != 'posix', reason='POSIX symlink')
def test_layout_rerun_unlinks_stale_report_symlink_only(tmp_path: Path):
    from packaging.version import Version
    from kpex.tool_version_constraints import Tool
    from tests.common.fastercap_report import numerical_report

    files = write_fastercap_deck(tmp_path / 'deck')
    deck = files.deck(['A'])
    stale = tmp_path / 'stale'
    stale.write_bytes(b'keep')
    report = tmp_path / 'report.json'
    report.symlink_to(stale)
    with mock.patch.object(Tool, 'detect_version', return_value=Version(FASTERCAP_VERSION)):
        prepared = _prepare(tmp_path, deck, files.scene, sys.executable, tmp_path / 'output.log')
    data = numerical_report(['g1_A'], [[7e-9]], deck.list_file)
    with fastercap_process('', json.dumps(data)):
        prepared.launch().collect(net_aggregation)
    assert stale.read_bytes() == b'keep'
    assert report.is_file() and not report.is_symlink()


def _extract(output: Path, deck: FasterCapDeck, scene: Path, version: str, labels: List[str],
             rows: List[List[float]], *, fail: bool = False,
             encoding: ProtobufEncoding = ProtobufEncoding.BINARY) -> mock.Mock:
    from packaging.version import Version
    from kpex.kpex_cli import KpexCLI
    from kpex.tool_version_constraints import Tool

    from tests.common.fastercap_report import numerical_report

    report = json.dumps(numerical_report(labels, rows, deck.list_file)) if version == FASTERCAP_VERSION else None

    def observe(matrix: Any):
        raise MatrixObserved

    cli = KpexCLI()
    cli.run_result = mock.Mock()
    with mock.patch.object(Tool, 'detect_version', return_value=Version(version)), \
         fastercap_process(fastercap_console(labels, rows), report, returncode=75 if fail else 0), \
         mock.patch('kpex.common.capacitance_matrix.symmetrized_capacitance_matrix', observe), \
         mock.patch.dict('os.environ', {}):
        with pytest.raises(FasterCapExecutionError if fail else MatrixObserved):
            cli.run_fastercap_extraction(fastercap_extraction_args(output, encoding), mock.Mock(), deck, str(scene),
                                         None, net_scene_accounting())
    return cli.run_result


@pytest.mark.parametrize('version,encoding', [('6.2.1', ProtobufEncoding.BINARY),
                                              ('6.3.0', ProtobufEncoding.BINARY),
                                              ('6.3.0', ProtobufEncoding.JSON)])
def test_extraction_saves_and_lists_result_of_its_deck(tmp_path: Path, version: str, encoding: ProtobufEncoding):
    # The deck has no conductor of the scene's buried part: the saved result must read back
    # with exactly the conductors of the deck, before the netlist derives from the matrix
    from kpex import pex25d
    from kpex.extraction_engine import ExtractionEngine
    from kpex.fastercap.pex25d_exporter import FasterCapSceneExporter
    from kpex.run_result import FileKind
    from tests.pex25d.pex25d_fixtures import buried_accounting_part_scene
    scene = buried_accounting_part_scene()
    deck = FasterCapSceneExporter().export_deck(scene, output_dir_path=str(tmp_path / 'deck'))
    scene_path = tmp_path / 'deck' / 'scene.pex25d.scene.pb'
    pex25d.write(scene, str(scene_path))
    labels = [f'g{index + 1}_{name}' for index, name in enumerate(deck.conductor_ids)]
    rows = [[3e-9 if i == j else -1e-9 - 1e-12 * i for j in range(len(labels))] for i in range(len(labels))]

    run_result = _extract(tmp_path, deck, scene_path, version, labels, rows, encoding=encoding)

    path = tmp_path / f'{CELL_NAME}_FasterCap_Result{encoding.suffix}'
    assert mock.call(FileKind.PEX_RESULT, str(path), engine=ExtractionEngine.FASTERCAP) \
        in run_result.add_file.call_args_list
    capacitance = read_pex_result(path, conductor_ids=deck.conductor_ids) \
        .top_cell_extraction_result.c_result.field_solver_result
    assert [list(row.values) for row in capacitance.native_matrix.rows] == [[v / 1e6 for v in row] for row in rows]
    assert capacitance.scene.path == 'deck/scene.pex25d.scene.pb'
    assert [item.path for item in capacitance.inputs] == \
        [Path(path).relative_to(tmp_path).as_posix() for path in deck.paths]
    assert capacitance.inputs[0].path.endswith('.lst')
    reports = [f'{CELL_NAME}_FasterCap_Report.json'] if version == '6.3.0' else []
    assert [item.path for item in capacitance.source_artifacts] == [f'{CELL_NAME}_FasterCap_Output.txt', *reports]
    assert capacitance.solver.version == version

    # Move only the referenced artifacts and result. The original deck paths
    # no longer exist, and the fresh process has no geometry or launch state.
    import subprocess
    moved = tmp_path / 'relocated'
    moved.mkdir()
    for artifact in [capacitance.scene, *capacitance.inputs, *capacitance.source_artifacts]:
        destination = moved / artifact.path
        destination.parent.mkdir(exist_ok=True, parents=True)
        (tmp_path / artifact.path).rename(destination)
    saved = path.rename(moved / path.name)
    code = """
import sys
from pathlib import Path
from unittest import mock

sys.modules['klayout'] = None
sys.modules['klayout.db'] = None
from kpex.common.pex_result import read_pex_result
from kpex.fastercap.extraction_result import _collect_layout_matrix

path = Path(sys.argv[1])
conductors = sys.argv[2:]
with mock.patch('subprocess.Popen', side_effect=AssertionError('unexpected launch')), \\
     mock.patch('shutil.which', side_effect=AssertionError('unexpected lookup')):
    result = read_pex_result(path, conductor_ids=conductors)
    field = result.top_cell_extraction_result.c_result.field_solver_result
    collected = _collect_layout_matrix(path.parent, field, conductors)
    assert collected == field.native_matrix
"""
    completed = subprocess.run([sys.executable, '-c', code, str(saved), *reversed(deck.conductor_ids)],
                               capture_output=True, text=True, encoding='utf-8')
    assert completed.returncode == 0, completed.stderr


@pytest.mark.parametrize('change', ['solver', 'failed', 'missing-input', 'command', 'version', 'role', 'sources',
                                    'mapping', 'label', 'value', 'sign', 'log', 'report', 'panel', 'scene'])
def test_layout_recollection_rejects_inconsistent_evidence(tmp_path: Path, change: str):
    from kpex.fastercap.extraction_result import _collect_layout_matrix

    saved = save_fastercap_result(tmp_path / 'run', [[3e-9, -0.0], [-1.25e-9, 2.5e-9]])
    field = read_pex_result(saved.path).top_cell_extraction_result.c_result.field_solver_result
    conductors = saved.conductor_ids
    assert _collect_layout_matrix(saved.path.parent, field, conductors) == field.native_matrix
    paths = {'scene': saved.scene, 'panel': saved.inputs[1], 'report': saved.report, 'log': saved.log}
    if change in paths:
        paths[change].write_bytes(b'stale')
    elif change == 'solver':
        field.solver.name = 'other'
    elif change == 'failed':
        field.execution.status = SolverExecution.FAILED
    elif change == 'missing-input':
        field.ClearField('inputs')
    elif change == 'command':
        field.execution.arguments[-1] = 'other.lst'
    elif change == 'version':
        field.solver.version = '6.2.1'
    elif change == 'role':
        field.outputs[0].role = SolverArtifactRole.MESH
    elif change == 'sources':
        del field.source_artifacts[-1]
    elif change == 'mapping':
        conductors = ['A', 'C']
    elif change == 'label':
        field.native_matrix.native_labels[0] = 'g9_A'
    elif change == 'value':
        field.native_matrix.rows[0].values[0] *= 2
    else:
        # Double equality alone cannot distinguish the two zero signs.
        field.native_matrix.rows[0].values[1] = 0.0
    with pytest.raises(ArtifactError if change in paths else FasterCapError):
        _collect_layout_matrix(saved.path.parent, field, conductors)


@pytest.mark.parametrize('earlier,rerun', [(ProtobufEncoding.BINARY, ProtobufEncoding.BINARY),
                                           (ProtobufEncoding.JSON, ProtobufEncoding.BINARY),
                                           (ProtobufEncoding.BINARY, ProtobufEncoding.JSON)])
@pytest.mark.parametrize('fail', [False, True])
def test_rerun_leaves_no_result_of_the_earlier_run(tmp_path: Path, earlier: ProtobufEncoding,
                                                   rerun: ProtobufEncoding, fail: bool):
    # A result that outlived a rerun would describe outputs that the rerun replaced,
    # also if it was saved in the other encoding
    files = write_fastercap_deck(tmp_path / 'deck')
    deck = files.deck(['A', 'B'])
    _extract(tmp_path, deck, files.scene, '6.3.0', ['g1_A', 'g2_B'], ROWS, encoding=earlier)
    assert (tmp_path / f'{CELL_NAME}_FasterCap_Result{earlier.suffix}').is_file()
    _extract(tmp_path, deck, files.scene, '6.3.0', ['g1_A', 'g2_B'], ROWS, fail=fail, encoding=rerun)
    expected = [] if fail else [f'{CELL_NAME}_FasterCap_Result{rerun.suffix}']
    assert sorted(path.name for path in tmp_path.glob(f'{CELL_NAME}_FasterCap_Result.pb*')) == expected
