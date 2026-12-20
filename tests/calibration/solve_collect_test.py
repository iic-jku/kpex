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

"""Run lifecycle, reproducible evidence and schema boundaries."""

from dataclasses import replace
import errno
import json
import math
from pathlib import Path
import sys
from unittest import mock

import allure
import pytest
from tests.common.calibration_solver import install_calibration_solver
from typing import Any, Callable, Dict, List
from kpex.tech_info import TechInfo

from kpex.fastercap.field_solver_backend import statistics_message
from kpex.common.artifacts import ArtifactError, read_message, write_message, sha256_file
from kpex.common.field_solver import FieldSolverError
from kpex.calibration.patterns import read_patterns
from kpex.calibration.prepare import prepare_calibration
from kpex.calibration.prepared_input import read_preparation, validated_scenes
from kpex.calibration.solve import solve_calibration
from kpex.fastercap.calibration_execution import (FasterCapSolveOptions, MAX_MESH_MIN_ANGLE_DEG,
                                           options_message, validate_options_message)
from kpex.calibration.collect import collect_calibration
from kpex.calibration.validation import CalibrationError
from kpex.fastercap.fastercap_runner import FasterCapRunResult
from kpex_protobuf.kpex.calibration.solving_pb2 import CalibrationCollection
from kpex_protobuf.kpex.fastercap.calibration_pb2 import CalibrationControls
from kpex_protobuf.kpex.result.solver_run_pb2 import SolverRunCaseResult, SolverRunOptions
from tests.common.numeric_assertions import approx
from tests.common.saved_fastercap_result import fastercap_identity

pytestmark = allure.parent_suite('Unit Tests')


@pytest.fixture
def preparation(tmp_path: Path, pattern_data: Dict[str, Any], tech_info: TechInfo) -> Path:
    return _prepare_patterns(tmp_path, pattern_data, tech_info)


def _prepare_patterns(tmp_path: Path, pattern_data: Dict[str, Any], tech_info: TechInfo) -> Path:
    source = tmp_path / 'patterns.json'
    source.write_text(json.dumps(pattern_data), encoding='utf-8')
    return prepare_calibration(tech_info, read_patterns(source), tmp_path / 'patterns').manifest_path


@pytest.fixture
def fake_solver(monkeypatch: pytest.MonkeyPatch) -> Callable:
    identity = fastercap_identity('6.2.1')
    monkeypatch.setattr('kpex.fastercap.calibration_execution.solver_identity', lambda _: identity)

    def run(exe: str, deck: str, log: str, *args: Any, **kwargs: Any) -> FasterCapRunResult:
        # Native order differs deliberately: projection must follow identities,
        # not assume the ground is always the first or last row.
        Path(log).write_text('Capacitance matrix is:\nDimension 3 x 3\n'
                             'g1_B 5e-9 -2e-9 -1e-9\n'
                             'g2_substrate -2e-9 6e-9 -3e-9\n'
                             'g3_A -1e-9 -3e-9 7e-9\n'
                             'Solve statistics:\nNumber of panels after refinement: 123\n', encoding='utf-8')
        return FasterCapRunResult((str(exe), deck), 0, 0.1)
    install_calibration_solver(monkeypatch, run)
    return run


def test_preparation_is_validated_against_geometry(preparation: Path):
    prepared = read_preparation(preparation)
    assert len(validated_scenes(prepared)) == 2


@pytest.mark.parametrize('hardlinks', [True, False])
def test_solve_and_offline_recollection(preparation: Path, fake_solver: Callable, tmp_path: Path,
                                       monkeypatch: pytest.MonkeyPatch, hardlinks: bool):
    if not hardlinks:
        monkeypatch.setattr('kpex.common.artifacts.os.link',
                            mock.Mock(side_effect=OSError(errno.ENOTSUP, 'hard links not supported')))
    result = solve_calibration(preparation, tmp_path / 'runs')
    assert result.successful_cases == 2
    assert set(result.written_paths) == {p for p in (tmp_path / 'runs').rglob('*') if p.is_file()}
    collection = read_message(result.collection_path, CalibrationCollection())
    assert collection.execution_complete
    assert list(collection.cases[0].evaluations[0].measured_matrix.conductor_ids) == ['A', 'B']
    assert list(collection.cases[0].evaluations[0].measured_matrix.rows[0].values) == approx([7e-15, -1e-15], rel=1e-6)
    assert statistics_message(collection.cases[0].solver_statistics).refined_panels == 123
    with mock.patch('subprocess.Popen', side_effect=AssertionError('collection must never execute')):
        again = collect_calibration(result.manifest_path, tmp_path / 'again')
    assert read_message(again.manifest_path, CalibrationCollection()) == collection


@pytest.mark.parametrize('changes', [dict(jobs=0), dict(jobs=33), dict(threads_per_job=0), dict(threads_per_job=257),
                                    dict(solver_timeout_seconds=0), dict(solver_timeout_seconds=float('nan')),
                                    dict(automatic_tolerance=0), dict(mesh_refinement=1),
                                    dict(automatic_tolerance=0.1, mesh_refinement=1, gmres_tolerance=1e-7),
                                    # -f takes a ratio from 0, which keeps the panel interactions in memory
                                    dict(out_of_core_memory_ratio=-1e-300), dict(out_of_core_memory_ratio=math.inf),
                                    dict(out_of_core_memory_ratio=math.nan),
                                    # Enumerators only: an unknown value or a bool would render an arbitrary
                                    # command, and a float equal to an enumerator cannot be serialized
                                    dict(preconditioner=2), dict(preconditioner=-1), dict(preconditioner=True),
                                    dict(preconditioner=0.0), dict(preconditioner=1.0),
                                    dict(discretization_scheme=2), dict(discretization_scheme=False),
                                    dict(discretization_scheme=0.0), dict(discretization_scheme=1.0),
                                    dict(geometry_check=1), dict(geometry_check='false')])
def test_options_fail_before_solver(changes: Dict[str, Any]):
    with pytest.raises(FieldSolverError):
        FasterCapSolveOptions(**changes)


@pytest.mark.parametrize('changes', [dict(jobs=1), dict(jobs=32), dict(threads_per_job=1), dict(threads_per_job=256),
                                    dict(mesh_refinement=0.1, gmres_tolerance=1e-7),
                                    dict(out_of_core_memory_ratio=0), dict(out_of_core_memory_ratio=1e-300),
                                    dict(preconditioner=CalibrationControls.AUTOMATIC),
                                    dict(preconditioner=CalibrationControls.JACOBI),
                                    dict(discretization_scheme=CalibrationControls.COLLOCATION),
                                    dict(discretization_scheme=CalibrationControls.GALERKIN),
                                    dict(geometry_check=True)])
def test_option_boundaries(changes: Dict[str, Any]):
    options_message(FasterCapSolveOptions(**changes))


# The FasterCap options of the controls, as a run renders them for its command: those of a message without
# them, e.g. of a calibration preparation, stay those that calibration has always run with. An integral
# out-of-core ratio renders as an integer, as such runs recorded it
@pytest.mark.parametrize('controls, expected', [
    ({}, ['-f0', '-ap']),
    ({'out_of_core_memory_ratio': 2.0}, ['-f2', '-ap']),
    ({'out_of_core_memory_ratio': 0.25}, ['-f0.25', '-ap']),
    ({'preconditioner': CalibrationControls.JACOBI}, ['-f0']),
    ({'discretization_scheme': CalibrationControls.GALERKIN}, ['-f0', '-ap', '-g']),
])
def test_controls_render_the_options_of_the_command(controls: Dict[str, Any], expected: List[str]):
    from kpex.fastercap.calibration_execution import _calibration_command, validate_options_message
    message = SolverRunOptions(jobs=1, threads_per_job=1, solver_timeout_seconds=1)
    message.solver_controls.Pack(CalibrationControls(automatic_tolerance=0.05, interaction_ratio=0.5, **controls))
    command = _calibration_command(fastercap_identity(), 'geometry.lst', None, validate_options_message(message))
    assert list(command[1:]) == ['-b', '-i', '-v', '-a0.05', '-d0.5', *expected, 'geometry.lst']


def test_changed_input_rejected_before_launch(preparation: Path, fake_solver: Callable, tmp_path: Path):
    (preparation.parent / 'technology.pb.json').write_text('{}', encoding='utf-8')
    with pytest.raises(ArtifactError, match='changed'):
        solve_calibration(preparation, tmp_path / 'runs')
    assert not (tmp_path / 'runs').exists()


def test_unknown_schema_field_rejected(preparation: Path, tmp_path: Path):
    value = json.loads(preparation.read_text(encoding='utf-8'))
    value['invented'] = 42
    preparation.write_text(json.dumps(value), encoding='utf-8')
    with pytest.raises(ArtifactError, match='invented'):
        read_preparation(preparation)


@pytest.mark.parametrize('status', ['exit', 'timeout', 'malformed'])
def test_failed_solves_preserve_evidence(preparation: Path, fake_solver: Callable, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: str):
    from kpex.fastercap.fastercap_error import FasterCapExecutionError, FasterCapTimeoutError
    def fail(exe: str, deck: str, log: str, *args: Any, **kwargs: Any):
        result = fake_solver(exe, deck, log, *args, **kwargs)
        if status == 'malformed':
            with Path(log).open('a', encoding='utf-8') as stream:
                stream.write('Capacitance matrix is:\nDimension 3 x 3\ntruncated\n')
            return result
        error = FasterCapTimeoutError if status == 'timeout' else FasterCapExecutionError
        raise error('deliberate failure', result=FasterCapRunResult(result.arguments, 75, 0.1))
    install_calibration_solver(monkeypatch, fail)
    result = solve_calibration(preparation, tmp_path / 'runs')
    assert result.successful_cases == 0 and result.failed_cases == 2
    collection = read_message(result.collection_path, CalibrationCollection())
    expected = SolverRunCaseResult.INVALID_RESULT if status == 'malformed' else SolverRunCaseResult.EXECUTION_FAILED
    assert all(case.status == expected and not case.evaluations for case in collection.cases)
    assert (tmp_path / 'runs/cases/plates/solver.log').read_text(encoding='utf-8')


def test_cancelled_batch_is_collectable(preparation: Path, fake_solver: Callable, tmp_path: Path):
    import threading
    cancelled = threading.Event()
    cancelled.set()
    with pytest.raises(CalibrationError, match='interrupted'):
        solve_calibration(preparation, tmp_path / 'runs', cancel_event=cancelled)
    assert not (tmp_path / 'runs/completed.pb.json').exists()
    result = collect_calibration(tmp_path / 'runs/manifest.json', tmp_path / 'collected')
    collection = read_message(result.manifest_path, CalibrationCollection())
    assert not collection.execution_complete
    assert all(case.status == SolverRunCaseResult.EXECUTION_FAILED for case in collection.cases)


def test_crash_checkpoint_remains_incomplete(preparation: Path, fake_solver: Callable, tmp_path: Path):
    from kpex_protobuf.kpex.result.solver_run_pb2 import SolverRunCheckpoint
    from kpex_protobuf.kpex.result.solver_execution_pb2 import SolverExecution
    result = solve_calibration(preparation, tmp_path / 'runs')
    (tmp_path / 'runs/completed.pb.json').unlink()
    path = tmp_path / 'runs/cases/plates/checkpoint.pb.json'
    checkpoint = read_message(path, SolverRunCheckpoint())
    checkpoint.execution.status = SolverExecution.RUNNING
    checkpoint.ClearField('log')
    write_message(path, checkpoint, replace=True)
    (tmp_path / 'runs/cases/wires/checkpoint.pb.json').unlink()
    result = collect_calibration(result.manifest_path, tmp_path / 'collected')
    collection = read_message(result.manifest_path, CalibrationCollection())
    assert not collection.execution_complete
    assert [case.status for case in collection.cases] == [SolverRunCaseResult.INCOMPLETE] * 2
    assert (tmp_path / 'collected/runs/cases/plates/solver.log').is_file()


def test_changed_completed_log_is_rejected(preparation: Path, fake_solver: Callable, tmp_path: Path):
    result = solve_calibration(preparation, tmp_path / 'runs')
    (tmp_path / 'runs/cases/plates/solver.log').write_text('different result', encoding='utf-8')
    with pytest.raises(ArtifactError, match='changed'):
        collect_calibration(result.manifest_path, tmp_path / 'collected')
    assert not (tmp_path / 'collected').exists()


@pytest.mark.parametrize('name', ['../outside', '/absolute', 'a/../b', 'a\\b', 'C:drive', './a', 'a//b'])
def test_artifact_paths_cannot_escape(tmp_path: Path, name: str):
    from kpex.common.artifacts import artifact_path
    with pytest.raises(ArtifactError, match='Invalid'):
        artifact_path(tmp_path, name, required=False)


def test_existing_output_is_untouched(preparation: Path, tmp_path: Path):
    output = tmp_path / 'existing'
    output.mkdir()
    sentinel = output / 'notes.txt'
    sentinel.write_text('keep', encoding='utf-8')
    with mock.patch('kpex.fastercap.calibration_execution.solver_identity') as detect:
        with pytest.raises(ArtifactError, match='already exists'):
            solve_calibration(preparation, output)
    detect.assert_not_called()
    assert sentinel.read_text(encoding='utf-8') == 'keep'


def test_saved_collection_does_not_import_klayout(preparation: Path, fake_solver: Callable, tmp_path: Path):
    import subprocess
    result = solve_calibration(preparation, tmp_path / 'runs')
    code = """
import sys
from pathlib import Path
sys.modules['klayout'] = None
sys.modules['klayout.db'] = None
from kpex.calibration.collect import collect_calibration
collect_calibration(Path(sys.argv[1]), Path(sys.argv[2]))
"""
    completed = subprocess.run([sys.executable, '-c', code, str(result.manifest_path), str(tmp_path / 'offline')],
                               capture_output=True, text=True, encoding='utf-8')
    assert completed.returncode == 0, completed.stderr


def test_cli_commands_and_validation_before_loading(tmp_path: Path):
    from tests.common.cli_runner import run_cli
    from kpex.kpex_cli import KpexCLI
    code, output = run_cli(KpexCLI().main, ['kpex', 'calibrate', '--help'])
    commands = ('prepare,solve,collect,qualify,fit-length,fit-overlap,fit-substrate,'
                'fit-sidewall,fit-fringe,export-candidate,makefile')
    assert code == 0 and f'{{{commands}}}' in output, output
    for command, manifest_type in [('solve', 'CalibrationManifest'), ('collect', 'CalibrationRunManifest')]:
        code, output = run_cli(KpexCLI().main, ['kpex', 'calibrate', command, '--help'])
        assert code == 0 and '--manifest FILE' in output and manifest_type in output, output
    code, output = run_cli(KpexCLI().main, ['kpex', 'calibrate', 'solve', '--manifest', 'missing.json',
                                          '--jobs', '0', '--out-dir', str(tmp_path / 'out')])
    assert code == 2 and 'jobs must be an integer' in output, output
    # A new run waits for its solver on this platform, at most as long as it can, unlike a recorded run
    import threading
    controls = tmp_path / 'controls.json'
    controls.write_text('{"automaticTolerance": 0.2, "interactionRatio": 0.5, "meshMinAngleDeg": 30}',
                        encoding='utf-8')
    for backend in ([], ['--solver', 'fastercap', '--solver-options', str(controls)]):
        code, output = run_cli(KpexCLI().main, ['kpex', 'calibrate', 'solve', '--manifest', 'missing.json', *backend,
                                              '--solver-timeout-seconds', repr(threading.TIMEOUT_MAX * 2),
                                              '--out-dir', str(tmp_path / 'out')])
        assert code == 2 and 'solver_timeout_seconds must be at most' in output, output


def test_cli_solve_and_collect(preparation: Path, fake_solver: Callable, tmp_path: Path):
    from tests.common.cli_runner import run_cli
    from kpex.kpex_cli import KpexCLI
    for args in [['solve', '--manifest', str(preparation), '--out-dir', str(tmp_path / 'runs')],
                 ['collect', '--manifest', str(tmp_path / 'runs/manifest.json'), '--out-dir', str(tmp_path / 'copy')]]:
        code, output = run_cli(KpexCLI().main, ['kpex', 'calibrate', *args])
        assert code == 0, output
        assert 'Numerical qualification and coefficient fitting have not run' in output


@pytest.mark.parametrize('mutation', ['enum', 'unknown', 'version', 'case', 'log', 'report', 'duplicate'])
def test_invalid_saved_contracts_fail_before_output(preparation: Path, fake_solver: Callable, tmp_path: Path, mutation: str):
    from kpex_protobuf.kpex.calibration.solving_pb2 import CalibrationRunManifest
    from kpex_protobuf.kpex.result.solver_run_pb2 import SolverRunCheckpoint
    result = solve_calibration(preparation, tmp_path / 'runs')
    (tmp_path / 'runs/completed.pb.json').unlink()
    path = tmp_path / 'runs/cases/plates/checkpoint.pb.json'
    if mutation == 'unknown':
        data = json.loads(path.read_text(encoding='utf-8'))
        data['unchecked'] = True
        path.write_text(json.dumps(data), encoding='utf-8')
    elif mutation == 'duplicate':
        manifest = read_message(result.manifest_path, CalibrationRunManifest())
        manifest.cases[1].CopyFrom(manifest.cases[0])
        write_message(result.manifest_path, manifest, replace=True)
    else:
        checkpoint = read_message(path, SolverRunCheckpoint())
        if mutation == 'enum':
            checkpoint.execution.status = 999
        elif mutation == 'version':
            checkpoint.schema_version = 99
        elif mutation == 'case':
            checkpoint.case_id = 'other'
        elif mutation == 'log':
            checkpoint.log.path = '../outside.log'
        elif mutation == 'report':
            checkpoint.outputs.add(role=10).artifact.path = '../outside.json'
        write_message(path, checkpoint, replace=True)
    with pytest.raises(ArtifactError if mutation == 'unknown' else CalibrationError):
        collect_calibration(result.manifest_path, tmp_path / 'collected')
    assert not (tmp_path / 'collected').exists()


def test_solver_identity_is_checked_before_output(preparation: Path, tmp_path: Path):
    from kpex.tool_version_constraints import Tool
    with pytest.raises(CalibrationError, match='was not found'):
        solve_calibration(preparation, tmp_path / 'runs', executable='nonexistent-calibration-solver')
    with mock.patch.object(Tool, 'detect_version', return_value=None):
        with pytest.raises(CalibrationError, match='requires FasterCap'):
            solve_calibration(preparation, tmp_path / 'runs', executable=sys.executable)
    assert not (tmp_path / 'runs').exists()


def test_parallel_results_keep_specification_order_and_thread_limits(preparation: Path, fake_solver: Callable, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import os
    import threading
    lock = threading.Lock()
    both_started = threading.Barrier(2, timeout=30)
    wires_finished = threading.Event()
    completed = []
    active = 0
    maximum = 0
    original = dict(os.environ)
    def run(exe: str, deck: str, log: str, *args: Any, **kwargs: Any) -> FasterCapRunResult:
        nonlocal active, maximum
        case_id = 'plates' if 'plates' in deck else 'wires'
        with lock:
            active += 1
            maximum = max(maximum, active)
        try:
            assert kwargs['env']['OMP_NUM_THREADS'] == '2'
            # Synchronize overlap and reverse completion instead of assuming how
            # quickly a loaded CI runner schedules the second worker. Timeouts
            # bound failures if execution accidentally becomes serial.
            both_started.wait()
            if case_id == 'plates':
                assert wires_finished.wait(timeout=30), 'The wires solver did not finish'
            result = fake_solver(exe, deck, log, *args, **kwargs)
            with lock:
                completed.append(case_id)
            return result
        finally:
            with lock:
                active -= 1
            if case_id == 'wires':
                wires_finished.set()
    install_calibration_solver(monkeypatch, run)
    result = solve_calibration(preparation, tmp_path / 'runs', options=FasterCapSolveOptions(jobs=2, threads_per_job=2))
    assert result.successful_cases == 2 and result.failed_cases == 0
    assert maximum == 2
    assert completed == ['wires', 'plates']
    assert dict(os.environ) == original
    collection = read_message(result.collection_path, CalibrationCollection())
    assert [case.case_id for case in collection.cases] == ['plates', 'wires']


@pytest.mark.parametrize('reference,valid', [
    ('substrate', True), ('A return', False), ('substrate return', False), ('substrate\treturn', False),
])
def test_calibration_reference_must_be_one_native_token(tmp_path: Path, tech_info: TechInfo,
                                                         pattern_data: Dict[str, Any], fake_solver: Callable,
                                                         reference: str, valid: bool):
    from kpex.common import solver_runner
    from kpex_protobuf.kpex.calibration.solving_pb2 import CalibrationRunManifest

    # PEX25D preserves quoted names. In an unquoted FasterCap N record the
    # first token can even collide with a signal, as in "A return".
    tech_info.process_substrate_layer.name = reference
    pattern_data['patterns'] = pattern_data['patterns'][:1]
    manifest = _prepare_patterns(tmp_path, pattern_data, tech_info)
    measurement = read_preparation(manifest).manifest.cases[0].measurement
    assert measurement.reference.profile == reference
    root = tmp_path / 'runs'
    with mock.patch.object(solver_runner, 'run_solver', wraps=solver_runner.run_solver) as launched:
        run = solve_calibration(manifest, root)
    case, = read_message(run.manifest_path, CalibrationRunManifest()).cases
    if valid:
        assert launched.call_count == 1
        assert run.successful_cases == 1
        return
    assert launched.call_count == 0
    assert not case.inputs and not (root / 'cases' / case.case_id / 'inputs').exists()
    record, = read_message(run.collection_path, CalibrationCollection()).cases
    assert record.status == SolverRunCaseResult.EXECUTION_FAILED and not record.evaluations
    assert 'whitespace' in record.execution.diagnostic and repr(reference) in record.execution.diagnostic


@pytest.mark.parametrize('fault', ['missing-reference', 'missing-signal', 'renamed', 'duplicate'])
def test_inconsistent_calibration_deck_never_launches(preparation: Path, fake_solver: Callable, tmp_path: Path,
                                                      fault: str):
    from kpex.common import solver_runner
    from kpex.fastercap import pex25d_exporter
    from kpex_protobuf.kpex.calibration.solving_pb2 import CalibrationRunManifest
    from kpex_protobuf.kpex.result.solver_run_pb2 import SolverRunCheckpoint
    from kpex_protobuf.kpex.result.solver_execution_pb2 import SolverExecution

    damaged, control = read_preparation(preparation).manifest.cases
    measurement = damaged.measurement
    target = measurement.reference.profile if fault == 'missing-reference' else measurement.conductor_order[0]
    build = pex25d_exporter.build_fastercap_model
    exports = []

    def export_model(*args: Any, **kwargs: Any) -> Any:
        generator = build(*args, **kwargs)
        if not exports:
            # Drop actual panels before the list file and its axis list are
            # generated. A repeated ID can arise only in the returned list.
            if fault == 'duplicate':
                names = generator.conductor_names()
                generator.conductor_names = mock.Mock(return_value=[*names, target])
            elif fault == 'renamed':
                generator.cond_data = {
                    replace(key, net_name='unexpected') if key.net_name == target else key: panels
                    for key, panels in generator.cond_data.items()
                }
            else:
                generator.cond_data = {key: panels for key, panels in generator.cond_data.items()
                                       if key.net_name != target}
        exports.append(generator.conductor_names())
        return generator

    root = tmp_path / 'runs'
    with mock.patch.object(pex25d_exporter, 'build_fastercap_model', export_model), \
         mock.patch.object(solver_runner, 'run_solver', wraps=solver_runner.run_solver) as launched:
        run = solve_calibration(preparation, root)
    assert exports[0].count(target) == (2 if fault == 'duplicate' else 0)
    assert [Path(call.args[1]).parent.name for call in launched.call_args_list] == [control.id]
    first = read_message(run.manifest_path, CalibrationRunManifest()).cases[0]
    checkpoint = read_message(root / first.checkpoint_path, SolverRunCheckpoint())
    assert checkpoint.execution.status == SolverExecution.FAILED
    assert target in checkpoint.execution.diagnostic and 'conductor' in checkpoint.execution.diagnostic
    assert not checkpoint.execution.arguments and not checkpoint.HasField('log')
    assert not (root / first.log_path).exists()
    # The rejected deck stays as evidence of what the backend prepared.
    assert first.inputs and all((root / item.path).is_file() for item in first.inputs)
    failed, collected = read_message(run.collection_path, CalibrationCollection()).cases
    assert failed.status == SolverRunCaseResult.EXECUTION_FAILED and not failed.evaluations
    assert collected.status == SolverRunCaseResult.COLLECTED


def test_export_order_does_not_define_primary_input(preparation: Path, fake_solver: Callable, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from kpex.fastercap.pex25d_exporter import FasterCapSceneExporter
    export = FasterCapSceneExporter.export_deck
    def reordered(self: Any, *args: Any, **kwargs: Any) -> Any:
        deck = export(self, *args, **kwargs)
        return replace(deck, paths=deck.paths[::-1], conductor_ids=deck.conductor_ids[::-1])
    monkeypatch.setattr(FasterCapSceneExporter, 'export_deck', reordered)
    result = solve_calibration(preparation, tmp_path / 'runs')
    assert result.successful_cases == 2


def test_unchanged_metadata_cannot_hide_changed_geometry(preparation: Path, tmp_path: Path):
    from kpex_protobuf.kpex.calibration.preparation_pb2 import CalibrationManifest
    from kpex_protobuf.kpex.pex25d.pex25d_scene_pb2 import PEX25DScene
    manifest = read_message(preparation, CalibrationManifest())
    scene_path = preparation.parent / manifest.cases[0].scene
    scene = PEX25DScene.FromString(scene_path.read_bytes())
    scene.background.permittivity = 9
    scene_path.write_bytes(scene.SerializeToString())
    next(item for item in manifest.artifacts if item.path == scene_path.name).sha256 = sha256_file(scene_path)
    write_message(preparation, manifest, replace=True)
    with pytest.raises(CalibrationError, match='geometry differs'):
        validated_scenes(read_preparation(preparation))


def test_public_klayout_context_imports_are_preserved():
    import kpex.klayout as bindings
    from kpex.klayout.lvsdb_extractor import KLayoutExtractionContext, KLayoutExtractedLayerInfo
    assert bindings.KLayoutExtractionContext is KLayoutExtractionContext
    assert bindings.KLayoutExtractedLayerInfo is KLayoutExtractedLayerInfo


def test_stale_catalog_selection_is_rejected(preparation: Path):
    from kpex_protobuf.kpex.calibration.preparation_pb2 import CalibrationManifest
    manifest = read_message(preparation, CalibrationManifest())
    manifest.technology.selection.technology_id = 'another_technology'
    write_message(preparation, manifest, replace=True)
    with pytest.raises(CalibrationError, match='catalog selection'):
        read_preparation(preparation)


@pytest.mark.parametrize('field', ['automatic_tolerance', 'gmres_tolerance'])
@pytest.mark.parametrize('value', [-1.0, 0.0, 1.0, math.nextafter(1.0, math.inf),
                                   math.nan, math.inf, -math.inf])
def test_relative_tolerances_reject_invalid_bounds(field: str, value: float):
    # A fraction of one or larger was accepted by KPEX but rejected by FasterCap.
    # Check both numerical modes, including the representable value above one.
    values = {field: value}
    if field == 'gmres_tolerance':
        values['mesh_refinement'] = 0.05
    with pytest.raises(FieldSolverError, match=field):
        FasterCapSolveOptions(**values)


@pytest.mark.parametrize('field', ['automatic_tolerance', 'gmres_tolerance'])
@pytest.mark.parametrize('value', [sys.float_info.min, 0.05, math.nextafter(1.0, 0.0)])
def test_relative_tolerances_accept_valid_bounds(field: str, value: float):
    values = {field: value}
    if field == 'gmres_tolerance':
        values['mesh_refinement'] = 0.05
    options = FasterCapSolveOptions(**values)
    assert validate_options_message(options_message(options)) == options


@pytest.mark.parametrize('angle', [0.0, 30.0, MAX_MESH_MIN_ANGLE_DEG])
def test_mesh_angle_keeps_existing_exporter_bounds(
        angle: float, preparation: Path, fake_solver: Callable, tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch):
    from kpex.fastercap.pex25d_exporter import FasterCapSceneExporter
    from kpex.util.number_range import DELAUNAY_B_MAX
    export = FasterCapSceneExporter.export_deck
    observed = []
    def record(self: Any, *args: Any, **kwargs: Any) -> Any:
        observed.append(kwargs['options']['delaunay_b'])
        return export(self, *args, **kwargs)
    monkeypatch.setattr(FasterCapSceneExporter, 'export_deck', record)
    result = solve_calibration(preparation, tmp_path / 'runs',
                               options=FasterCapSolveOptions(mesh_min_angle_deg=angle))
    assert result.successful_cases == 2
    expected = {0.0: 0.0, 30.0: 1.0, MAX_MESH_MIN_ANGLE_DEG: DELAUNAY_B_MAX}[angle]
    assert observed == pytest.approx([expected, expected])
    assert all(0 <= value <= DELAUNAY_B_MAX for value in observed)


@pytest.mark.parametrize('angle', [math.nextafter(0.0, -math.inf),
                                   math.nextafter(MAX_MESH_MIN_ANGLE_DEG, math.inf), math.nan, math.inf])
def test_mesh_angle_rejects_values_outside_mesher_limit(angle: float):
    with pytest.raises(FieldSolverError, match='mesh_min_angle_deg'):
        FasterCapSolveOptions(mesh_min_angle_deg=angle)


@pytest.mark.parametrize('arguments', [
    ['--jobs', '0'], ['--threads-per-job', '0'], ['--solver-timeout-seconds', '0'],
    ['--fastercap-auto-tolerance', '1'],
    ['--fastercap-mesh-refinement', '0.05', '--fastercap-gmres-tolerance', '1'],
    ['--fastercap-interaction-ratio', 'nan'], ['--mesh-max-area-um2', '-1'],
    ['--mesh-min-angle-deg', '34'], ['--solver', 'unavailable'],
    ['--fastercap-mesh-refinement', '0.05'], ['--fastercap-gmres-tolerance', '1e-7'],
    ['--fastercap-auto-tolerance', '0.05', '--fastercap-mesh-refinement', '0.05',
     '--fastercap-gmres-tolerance', '1e-7'],
])
def test_cli_invalid_controls_fail_before_reading_manifest(arguments: List[str], tmp_path: Path):
    from tests.common.cli_runner import run_cli
    from kpex.kpex_cli import KpexCLI
    with mock.patch('kpex.calibration.solve.read_preparation',
                    side_effect=AssertionError('validate controls before loading the manifest')):
        code, output = run_cli(KpexCLI().main, ['kpex', 'calibrate', 'solve', '--manifest', 'missing.json',
                                              '--out-dir', str(tmp_path / 'out'), *arguments])
    assert code == 2, output
    assert not (tmp_path / 'out').exists()


@pytest.mark.parametrize('option', ['--prepared', '--runs', '--threads', '--timeout-seconds',
                                    '--fastercap-tolerance', '--fastercap-d-coeff',
                                    '--delaunay-amax-um2', '--delaunay-b', '--mesh-min-angle'])
def test_cli_rejects_removed_names_and_partial_options(option: str, tmp_path: Path):
    from tests.common.cli_runner import run_cli
    from kpex.kpex_cli import KpexCLI
    code, output = run_cli(KpexCLI().main, ['kpex', 'calibrate', 'solve', '--manifest', 'missing.json',
                                          '--out-dir', str(tmp_path / 'out'), option, '1'])
    assert code == 2 and 'unrecognized arguments' in output, output


@pytest.mark.parametrize('controls,automatic', [([], 0.05),
    (['--fastercap-auto-tolerance', '0.1'], 0.1),
    (['--fastercap-mesh-refinement', '0.05', '--fastercap-gmres-tolerance', '1e-7'], None)])
def test_cli_records_explicit_controls_and_refinement_mode(
        controls: List[str], automatic: Any, preparation: Path, fake_solver: Callable, tmp_path: Path):
    from tests.common.cli_runner import run_cli
    from kpex.kpex_cli import KpexCLI
    from kpex_protobuf.kpex.calibration.solving_pb2 import CalibrationRunManifest
    run_dir = tmp_path / 'CLI run with spaces'
    code, output = run_cli(KpexCLI().main, ['kpex', 'calibrate', 'solve', '--manifest', str(preparation),
        '--solver', 'fastercap', '--fastercap-exe', sys.executable, '--out-dir', str(run_dir),
        '--jobs', '2', '--threads-per-job', '3', '--solver-timeout-seconds', '20',
        '--fastercap-interaction-ratio', '0.4', '--mesh-max-area-um2', '2',
        '--mesh-min-angle-deg', '25', *controls])
    assert code == 0, output
    assert f'Run manifest: {run_dir / "manifest.json"}' in output
    manifest = read_message(run_dir / 'manifest.json', CalibrationRunManifest())
    options = validate_options_message(manifest.options)
    assert options == FasterCapSolveOptions(jobs=2, threads_per_job=3, solver_timeout_seconds=20,
        interaction_ratio=0.4, mesh_max_area_um2=2, mesh_min_angle_deg=25,
        automatic_tolerance=automatic, mesh_refinement=0.05 if automatic is None else None,
        gmres_tolerance=1e-7 if automatic is None else None)


@pytest.fixture(params=['6.3.0', '6.4.0'])
def report_version(request: pytest.FixtureRequest) -> str:
    return request.param


@pytest.fixture
def report_solver(fake_solver: Callable, monkeypatch: pytest.MonkeyPatch, report_version: str) -> Callable:
    from tests.common.fastercap_report import numerical_report
    from kpex.fastercap.calibration_execution import solver_identity
    identity = solver_identity('unused')
    identity.version = report_version

    def run(exe: str, deck: str, log: str, *args: Any, **kwargs: Any) -> FasterCapRunResult:
        result = fake_solver(exe, deck, log, *args, **kwargs)
        # Report values differ below the console's precision and are deliberately
        # asymmetric. Replacing them with rounded or averaged values loses evidence.
        data = numerical_report(['g1_B', 'g2_substrate', 'g3_A'],
                                [[5.000000000123456e-9, -2e-9, -1.000000000123456e-9],
                                 [-2e-9, 6e-9, -3e-9], [-1.01e-9, -3e-9, 7.000000000123456e-9]], deck)
        data['build']['version'] = f'FasterCap version {report_version}'
        Path(kwargs['report_path']).write_text(json.dumps(data), encoding='utf-8')
        return result
    install_calibration_solver(monkeypatch, run)
    return run


@pytest.mark.parametrize('report_version', ['6.4.0'])
@pytest.mark.parametrize('destination', [
    'runs', '../runs',
    pytest.param('alias/../runs', marks=pytest.mark.skipif(sys.platform == 'win32', reason='POSIX symlink')),
])
def test_solve_binds_input_and_report_to_output_directory(
        preparation: Path, report_solver: Callable, report_version: str,
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, destination: str):
    from kpex.kpex_cli import KpexCLI
    from kpex_protobuf.kpex.calibration.solving_pb2 import CalibrationRunManifest
    from kpex_protobuf.kpex.result.solver_run_pb2 import SolverRunCheckpoint
    from tests.common.cli_runner import run_cli

    work = tmp_path / 'work'
    work.mkdir()
    monkeypatch.chdir(work)
    if destination.startswith('alias'):
        # Stepping back from the target lands in a different directory
        # than cancelling the last two components of the argument.
        target = tmp_path / 'actual' / 'nested'
        target.mkdir(parents=True)
        (work / 'alias').symlink_to(target, target_is_directory=True)
    root = Path(destination).resolve()
    code, output = run_cli(KpexCLI().main, ['kpex', 'calibrate', 'solve', '--manifest', str(preparation),
                                           '--out-dir', destination])
    assert code == 0 and '2 collected' in output, output
    manifest = read_message(root / 'manifest.json', CalibrationRunManifest())
    for case in manifest.cases:
        checkpoint = read_message(root / case.checkpoint_path, SolverRunCheckpoint())
        report, primary = checkpoint.execution.arguments[-2:]
        assert Path(primary.strip('"')).samefile(root / case.primary_input_path)
        assert '..' not in Path(primary.strip('"')).parts
        assert Path(report.removeprefix('--report=')).samefile(root / case.outputs[0].path)
    moved = root.rename(tmp_path / 'moved')
    again = collect_calibration(moved / 'manifest.json', tmp_path / 'again')
    assert again.successful_cases == 2


@pytest.mark.parametrize('report_version', ['6.4.0'])
def test_recollect_moved_run_with_parent_in_original_input(
        preparation: Path, report_solver: Callable, report_version: str, tmp_path: Path):
    from kpex_protobuf.kpex.calibration.solving_pb2 import CalibrationRunManifest
    from kpex_protobuf.kpex.result.solver_run_pb2 import SolverRunCheckpoint

    # Earlier launches kept .. in the input and emitted an absolute,
    # normalized report. Both the checkpoint and the report name that input.
    root = tmp_path / 'runs'
    result = solve_calibration(preparation, root)
    case = read_message(result.manifest_path, CalibrationRunManifest()).cases[0]
    (root / 'completed.pb.json').unlink()
    path = root / case.checkpoint_path
    checkpoint = read_message(path, SolverRunCheckpoint())
    work = tmp_path / 'work'
    work.mkdir()
    original = work / '..' / root.name / case.primary_input_path
    assert original.samefile(root / case.primary_input_path)
    checkpoint.execution.arguments[-1] = f'"{original}"' if ' ' in str(original) else str(original)
    report = root / case.outputs[0].path
    data = json.loads(report.read_text(encoding='utf-8'))
    data['input_file'] = str(original)
    report.write_text(json.dumps(data), encoding='utf-8')
    checkpoint.outputs[0].artifact.sha256 = sha256_file(report)
    write_message(path, checkpoint, replace=True)
    moved = root.rename(tmp_path / 'moved')
    work.rmdir()
    again = collect_calibration(moved / 'manifest.json', tmp_path / 'again')
    assert again.successful_cases == 2


@pytest.mark.parametrize('report_version', ['6.4.0'])
@pytest.mark.parametrize('ratio', [10**16 - 2, 10**16, 10**16 + 2, 1e16])
def test_collect_exact_integer_control(preparation: Path, report_solver: Callable, report_version: str,
                                       tmp_path: Path, ratio: float):
    from kpex_protobuf.kpex.calibration.solving_pb2 import CalibrationRunManifest

    # These are adjacent representable values across the switch to
    # exponential notation in the manifest's recovered double.
    result = solve_calibration(preparation, tmp_path / 'runs', options=FasterCapSolveOptions(interaction_ratio=ratio))
    manifest = read_message(result.manifest_path, CalibrationRunManifest())
    assert validate_options_message(manifest.options).interaction_ratio == ratio
    assert result.successful_cases == 2


@pytest.mark.parametrize('report_version', ['6.4.0'])
def test_reject_unequal_integer_controls_that_round_to_saved_value(
        preparation: Path, report_solver: Callable, report_version: str, tmp_path: Path):
    from kpex_protobuf.kpex.calibration.solving_pb2 import CalibrationRunManifest
    from kpex_protobuf.kpex.result.solver_run_pb2 import SolverRunCheckpoint

    root = tmp_path / 'runs'
    result = solve_calibration(preparation, root, options=FasterCapSolveOptions(interaction_ratio=1e16))
    assert result.successful_cases == 2
    (root / 'completed.pb.json').unlink()
    manifest = read_message(result.manifest_path, CalibrationRunManifest())
    for case, unequal in zip(manifest.cases, (10**16 - 1, 10**16 + 1), strict=True):
        assert unequal != 1e16 and float(unequal) == 1e16
        path = root / case.checkpoint_path
        checkpoint = read_message(path, SolverRunCheckpoint())
        args = checkpoint.execution.arguments
        args[list(args).index('-d1e+16')] = f'-d{unequal}'
        write_message(path, checkpoint, replace=True)
    again = collect_calibration(result.manifest_path, tmp_path / 'again')
    for record in read_message(again.manifest_path, CalibrationCollection()).cases:
        assert record.status == SolverRunCaseResult.INVALID_RESULT and not record.evaluations
        assert 'command' in ' '.join(record.diagnostics).lower()


def test_numerical_report_precision_artifacts_and_relocated_offline_collection(
        preparation: Path, report_solver: Callable, report_version: str, tmp_path: Path):
    import shutil
    from kpex_protobuf.kpex.calibration.solving_pb2 import CalibrationRunManifest
    from kpex_protobuf.kpex.result.capacitance_matrix_pb2 import MaxwellCapacitanceMatrix as Matrix
    result = solve_calibration(preparation, tmp_path / 'runs')
    assert result.successful_cases == 2
    assert set(result.written_paths) == {p for p in (tmp_path / 'runs').rglob('*') if p.is_file()}
    data = read_message(result.collection_path, CalibrationCollection())
    case = data.cases[0]
    # Raising the minimum for new solves must not relabel or reject saved runs
    # from the earlier report-capable solver during offline collection.
    assert read_message(result.manifest_path, CalibrationRunManifest()).solver.version == report_version
    assert case.evaluations[0].measured_matrix.index_convention == Matrix.EXCITATION_ROWS
    assert case.evaluations[0].native_matrix.index_convention == Matrix.EXCITATION_ROWS
    assert list(case.evaluations[0].measured_matrix.rows[0].values) == [7.000000000123456e-9 / 1e6, -1.01e-9 / 1e6]
    assert case.evaluations[0].measured_matrix.rows[1].values[0] == -1.000000000123456e-9 / 1e6
    # Report and console counts have different link conventions. Keep each source intact.
    assert statistics_message(case.solver_statistics).refined_panels == 123
    raw = tmp_path / 'runs/cases/plates/numerical-report.json'
    assert (tmp_path / 'runs/collection/runs/cases/plates/numerical-report.json').read_bytes() == raw.read_bytes()
    shutil.move(tmp_path / 'runs', tmp_path / 'relocated')
    with mock.patch('subprocess.Popen', side_effect=AssertionError('collection must never execute')), \
            mock.patch('kpex.fastercap.calibration_execution.solver_identity',
                       side_effect=AssertionError('collection must not require an installed solver')):
        again = collect_calibration(tmp_path / 'relocated/manifest.json', tmp_path / 'again')
    assert read_message(again.manifest_path, CalibrationCollection()) == data


@pytest.mark.parametrize('failure', ['missing', 'truncated', 'status', 'identity', 'exit', 'timeout'])
def test_report_failure_never_uses_successful_console_matrix(
        preparation: Path, report_solver: Callable, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str):
    from kpex.fastercap.fastercap_error import FasterCapExecutionError, FasterCapTimeoutError
    def run(exe: str, deck: str, log: str, *args: Any, **kwargs: Any) -> FasterCapRunResult:
        result = report_solver(exe, deck, log, *args, **kwargs)
        report = Path(kwargs['report_path'])
        if failure == 'missing':
            report.unlink()
        elif failure in ('truncated', 'timeout'):
            report.write_text('{"schema_version":1,', encoding='utf-8')
        else:
            data = json.loads(report.read_text(encoding='utf-8'))
            if failure == 'identity':
                data['input_file'] = 'another.lst'
            else:
                data['status'] = {'exit_code': 75, 'name': 'FC_CANNOT_CONVERGE'}
            report.write_text(json.dumps(data), encoding='utf-8')
        if failure in ('exit', 'timeout'):
            error = FasterCapTimeoutError if failure == 'timeout' else FasterCapExecutionError
            raise error('solver failed', result=FasterCapRunResult(result.arguments, 75, 0.1))
        return result
    install_calibration_solver(monkeypatch, run)
    result = solve_calibration(preparation, tmp_path / 'runs')
    assert result.successful_cases == 0 and result.failed_cases == 2
    data = read_message(result.collection_path, CalibrationCollection())
    expected = (SolverRunCaseResult.EXECUTION_FAILED if failure in ('exit', 'timeout')
                else SolverRunCaseResult.INVALID_RESULT)
    assert all(case.status == expected and not case.evaluations for case in data.cases)
    if failure != 'missing':
        assert (tmp_path / 'runs/collection/runs/cases/plates/numerical-report.json').read_bytes() == (
            tmp_path / 'runs/cases/plates/numerical-report.json').read_bytes()


@pytest.mark.parametrize('report_version', ['6.4.0'])
@pytest.mark.parametrize('change', ['executable', 'tolerance', 'mesh', 'automatic', 'interaction', 'truncated'])
def test_offline_collection_checks_solver_controls(preparation: Path, report_solver: Callable,
                                                   report_version: str, tmp_path: Path, change: str):
    from kpex_protobuf.kpex.calibration.solving_pb2 import CalibrationRunManifest
    from kpex_protobuf.kpex.result.solver_run_pb2 import SolverRunCheckpoint

    # An interrupted run has no completion hash. Only the altered case must
    # lose its evaluation, even when both cases have parseable numerical reports.
    root = tmp_path / 'saved run'
    options = (FasterCapSolveOptions() if change == 'automatic' else
               FasterCapSolveOptions(mesh_refinement=0.1, gmres_tolerance=1e-7, interaction_ratio=1))
    result = solve_calibration(preparation, root, options=options)
    assert result.successful_cases == 2
    (root / 'completed.pb.json').unlink()
    case = read_message(result.manifest_path, CalibrationRunManifest()).cases[0]
    path = root / case.checkpoint_path
    checkpoint = read_message(path, SolverRunCheckpoint())
    arguments = checkpoint.execution.arguments
    if change == 'executable':
        arguments[0] = str(tmp_path / 'other')
    elif change == 'truncated':
        arguments[:-2] = ['-b']
    else:
        prefix = {'tolerance': '-t', 'mesh': '-m', 'automatic': '-a', 'interaction': '-d'}[change]
        index, = [i for i, arg in enumerate(arguments) if arg.startswith(prefix) and arg != '-ap']
        arguments[index] = prefix + '0.2'
    write_message(path, checkpoint, replace=True)
    again = collect_calibration(result.manifest_path, tmp_path / 'again')
    first, second = read_message(again.manifest_path, CalibrationCollection()).cases
    assert second.status == SolverRunCaseResult.COLLECTED
    assert first.status == SolverRunCaseResult.INVALID_RESULT and not first.evaluations
    assert 'command' in ' '.join(first.diagnostics).lower()


@pytest.mark.parametrize('report_version', ['6.4.0'])
@pytest.mark.parametrize('change', [
    'undeclared', 'wrong-report', 'other-root', 'wrong-role', 'missing-command', 'slash',
    pytest.param('backslash', marks=pytest.mark.skipif(sys.platform == 'win32', reason='POSIX filename')),
    pytest.param('relative', marks=pytest.mark.skipif(sys.platform == 'win32', reason='POSIX filename')),
    pytest.param('dotdot', marks=pytest.mark.skipif(sys.platform == 'win32', reason='POSIX symlink')),
])
def test_offline_collection_requires_requested_report(preparation: Path, report_solver: Callable,
                                                      report_version: str, tmp_path: Path, change: str):
    from kpex_protobuf.kpex.calibration.solving_pb2 import CalibrationRunManifest
    from kpex_protobuf.kpex.result.solver_run_pb2 import SolverRunCheckpoint
    from kpex_protobuf.kpex.result.solver_execution_pb2 import SolverArtifactRole

    # Interrupted runs are collectable without a batch completion digest. The first
    # checkpoint still identifies a report-capable run with a rounded console matrix.
    root = tmp_path / 'runs' / 'first'
    root.parent.mkdir()
    result = solve_calibration(preparation, root)
    (root / 'completed.pb.json').unlink()
    manifest = read_message(result.manifest_path, CalibrationRunManifest())
    case = manifest.cases[0]
    path = root / case.checkpoint_path
    checkpoint = read_message(path, SolverRunCheckpoint())
    arguments = checkpoint.execution.arguments
    assert arguments[-2].startswith('--report=')
    if change == 'undeclared':
        case.ClearField('outputs')
        checkpoint.ClearField('outputs')
    elif change == 'wrong-role':
        case.outputs[0].role = checkpoint.outputs[0].role = SolverArtifactRole.MESH
    elif change == 'wrong-report':
        arguments[-2] = '--report=' + str(root / manifest.cases[1].outputs[0].path)
    elif change == 'other-root':
        arguments[-2] = '--report=' + str(tmp_path / 'other' / case.outputs[0].path)
    elif change == 'backslash':
        # A POSIX component can contain a literal backslash.
        other = tmp_path / r'runs\first' / case.outputs[0].path
        other.parent.mkdir(parents=True)
        other.write_bytes(b'other run')
        arguments[-2] = f'--report={other}'
    elif change == 'relative':
        arguments[-2] = arguments[-2].replace('/', '\\')
    elif change == 'dotdot':
        # Lexically cancelling alias/.. would hide the different directory.
        other = tmp_path / 'elsewhere' / case.outputs[0].path
        other.parent.mkdir(parents=True)
        other.write_bytes(b'other run')
        (root / 'alias').symlink_to(tmp_path / 'elsewhere' / 'cases', target_is_directory=True)
        changed = root / 'alias/..' / case.outputs[0].path
        assert changed.samefile(other)
        arguments[-2] = f'--report={changed}'
    elif change == 'slash':
        arguments[-2] += '/'
    else:
        del arguments[-2]
    write_message(result.manifest_path, manifest, replace=True)
    write_message(path, checkpoint, replace=True)
    again = collect_calibration(result.manifest_path, tmp_path / 'again')
    first, second = read_message(again.manifest_path, CalibrationCollection()).cases
    assert first.status == SolverRunCaseResult.INVALID_RESULT and not first.evaluations
    assert 'report' in ' '.join(first.diagnostics).lower()
    assert second.status == SolverRunCaseResult.COLLECTED
    assert second.evaluations[0].measured_matrix.rows[0].values[0] == 7.000000000123456e-9 / 1e6


@pytest.mark.parametrize('report_version', ['6.4.0'])
def test_collection_checks_statistics_against_captured_log(preparation: Path, report_solver: Callable,
                                                          report_version: str, tmp_path: Path):
    from tests.common.saved_fastercap_result import transient_solver_read

    result = solve_calibration(preparation, tmp_path / 'runs')
    output = tmp_path / 'again'
    relative = 'cases/plates/solver.log'
    original = (result.manifest_path.parent / relative).read_bytes()
    changed = original.replace(b'refinement: 123', b'refinement: 987')
    assert original != changed
    path = output / 'runs' / relative
    with transient_solver_read(path, original, changed) as reads:
        again = collect_calibration(result.manifest_path, output)
    assert reads and path.read_bytes() == original
    first, second = read_message(again.manifest_path, CalibrationCollection()).cases
    assert first.status == SolverRunCaseResult.INVALID_RESULT and not first.evaluations
    assert not first.HasField('solver_statistics') and 'SHA256' in ' '.join(first.diagnostics)
    assert second.status == SolverRunCaseResult.COLLECTED
    assert statistics_message(second.solver_statistics).refined_panels == 123


@pytest.mark.parametrize('report_version', ['6.4.0'])
def test_qualification_checks_actual_report_bytes(preparation: Path, report_solver: Callable,
                                                 report_version: str, tmp_path: Path):
    from kpex.calibration.qualification_evidence import read_collection, read_measurement
    from tests.common.saved_fastercap_result import transient_solver_read

    result = solve_calibration(preparation, tmp_path / 'runs')
    # A changed result can agree with a temporary report, but not with the
    # report identified by the checkpoint and collection.
    path = result.collection_path
    collection = read_message(path, CalibrationCollection())
    case = collection.cases[0]
    evaluation = case.evaluations[0]
    evaluation.native_matrix.rows[0].values[0] = 9e-9 / 1e6
    evaluation.measured_matrix.rows[1].values[1] = 9e-9 / 1e6
    write_message(path, collection, replace=True)
    run = read_collection(path, sha256_file(path))
    report = path.parent / 'runs' / run.manifest.cases[0].outputs[0].path
    original = report.read_bytes()
    changed = original.replace(b'5.000000000123456e-09', b'9e-09')
    assert original != changed
    with transient_solver_read(report, original, changed) as reads, \
            pytest.raises((ArtifactError, CalibrationError), match='SHA256 mismatch'):
        read_measurement(run, case.case_id)
    assert reads and report.read_bytes() == original


def test_changed_numerical_report_is_rejected(preparation: Path, report_solver: Callable, tmp_path: Path):
    result = solve_calibration(preparation, tmp_path / 'runs')
    (tmp_path / 'runs/cases/plates/numerical-report.json').write_text('{}', encoding='utf-8')
    with pytest.raises(ArtifactError, match='changed'):
        collect_calibration(result.manifest_path, tmp_path / 'collected')
    assert not (tmp_path / 'collected').exists()


@pytest.mark.parametrize('version,accepted', [
    ('6.2.1', False), ('6.3.0', False), ('6.3.99', False), ('6.4.0.dev1', False), ('6.4.0rc1', False),
    ('6.4.0', True), ('6.4.1', True),
])
def test_calibration_requires_corrected_solver(version: str, accepted: bool, monkeypatch: pytest.MonkeyPatch):
    from kpex.fastercap.calibration_execution import solver_identity
    from kpex.tool_version_constraints import Tool
    monkeypatch.setattr(Tool, 'detect_version', lambda *_: Tool.FASTERCAP.parse_version(f'FasterCap version {version}'))
    if accepted:
        assert solver_identity(sys.executable).version == version
    else:
        with pytest.raises(FieldSolverError, match='6.4.0'):
            solver_identity(sys.executable)
