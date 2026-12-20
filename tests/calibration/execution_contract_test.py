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

"""A second, synthetic backend exercises core execution without FasterCap files."""

import os
from pathlib import Path
import shutil
import sys
import threading
from typing import Any, Dict, List, Sequence, Tuple
from unittest import mock

from google.protobuf.empty_pb2 import Empty
import pytest

from kpex.common.artifacts import ArtifactError, artifact_path, artifact_reference, read_message, write_message, sha256_file
from kpex.common.field_solver import FieldSolverError, SolveOptions
from kpex.calibration.patterns import read_patterns
from kpex.calibration.prepare import prepare_calibration
from kpex.calibration.solve import CalibrationSolveResult, solve_calibration
from kpex.calibration.collect import collect_calibration
from kpex.common.field_solver_run import (
    collect_run_case, execute_run_case, prepare_run_case, validate_output_specifications, verify_checkpoint_outputs,
)
from kpex.calibration.validation import CalibrationError
from kpex.tech_info import TechInfo
from kpex_protobuf.kpex.calibration.solving_pb2 import CalibrationRunManifest, CalibrationCollection
from kpex_protobuf.kpex.result.solver_run_pb2 import (
    SolverRunCase, SolverRunCheckpoint, SolverRunOptions, SolverRunCaseResult,
)
from kpex_protobuf.kpex.result.capacitance_matrix_pb2 import CapacitanceEvaluation, CapacitanceDerivation as Derivation
from kpex_protobuf.kpex.result.solver_execution_pb2 import SolverIdentity, SolverExecution, SolverArtifactRole as Role
from tests.common.capacitance_evaluation import evaluation


class EvidenceBackend:
    def __init__(self, mode: str):
        self.mode = mode

    def default_executable(self) -> str:
        return sys.executable

    def default_options(self) -> SolveOptions:
        return SolveOptions()

    def options_message(self, options: SolveOptions) -> SolverRunOptions:
        message = SolverRunOptions(jobs=options.jobs, threads_per_job=options.threads_per_job,
                                          solver_timeout_seconds=options.solver_timeout_seconds)
        message.solver_controls.Pack(Empty())
        return message

    def solver_identity(self, executable: str) -> SolverIdentity:
        path = Path(sys.executable).resolve()
        return SolverIdentity(name='contract-fixture', version='1', executable_path=str(path),
                              executable_sha256=sha256_file(path), operating_system='test', architecture='test')

    def options_from_message(self, options: SolverRunOptions) -> SolveOptions:
        assert options.solver_controls.Is(Empty.DESCRIPTOR)
        return SolveOptions(jobs=options.jobs, threads_per_job=options.threads_per_job,
                            solver_timeout_seconds=options.solver_timeout_seconds)

    def prepare_case(self, scene: Any, directory: Path, options: SolveOptions,
                     solver: SolverIdentity, case: SolverRunCase) -> Tuple[List[Path], Path]:
        directory.mkdir()
        inputs = []
        for name, method in [('charge', Derivation.SURFACE_CHARGE), ('energy', Derivation.FIELD_ENERGY)]:
            path = directory / (name + '.pb')
            path.write_bytes(evaluation(method).SerializeToString())
            inputs.append(path)
            case.outputs.add(path=f'cases/{case.case_id}/results/{name}.pb', role=Role.NUMERICAL_REPORT, required=True)
        case.outputs.add(path=f'cases/{case.case_id}/optional.msh', role=Role.MESH, required=False)
        conductors = list(evaluation(Derivation.SURFACE_CHARGE).native_matrix.conductor_ids)
        if self.mode == 'no-conductors':
            conductors = []
        elif self.mode == 'repeated-conductor':
            conductors.append(conductors[0])
        elif self.mode == 'unnamed-conductor':
            conductors.append('')
        elif self.mode == 'without-reference':
            conductors.remove('substrate')
        elif self.mode == 'repeated-without-surface':
            case.conductor_ids_without_surface.extend(['buried', 'buried'])
        elif self.mode == 'unnamed-without-surface':
            case.conductor_ids_without_surface.append('')
        elif self.mode == 'prepared-without-surface':
            case.conductor_ids_without_surface.append(conductors[0])
        case.conductor_ids.extend(conductors)
        program = directory / 'produce.py'
        header = Path(__file__).read_text(encoding='utf-8').split('"""')[0]
        code = ("from pathlib import Path\nimport shutil\n"
                "out = Path('../results')\nout.mkdir()\n"
                "shutil.copyfile('charge.pb', out / 'charge.pb')\n"
                "print('saved charge evidence', flush=True)\n")
        if self.mode == 'during':
            code += "Path('charge.pb').write_bytes(b'changed')\n"
        elif self.mode == 'replace-log':
            code += ("log = Path('../solver.log')\nlog.unlink()\n"
                     "log.write_bytes(b'unrelated bytes')\n")
        elif self.mode == 'rewrite-log':
            # Leave foreign bytes beyond stdout regardless of the order of the writes.
            code += "Path('../solver.log').write_bytes(b'unrelated bytes' * 8)\n"
        elif self.mode == 'timeout':
            code += 'import time\ntime.sleep(30)\n'
        if self.mode == 'fail':
            code += 'raise SystemExit(7)\n'
        elif self.mode != 'missing':
            code += "shutil.copyfile('energy.pb', out / 'energy.pb')\n"
        program.write_text(header + code, encoding='utf-8')
        inputs.append(program)
        return inputs, program

    def execution_arguments(self, case: SolverRunCase, solver: SolverIdentity, root: Path,
                            options: SolveOptions) -> Tuple[str, ...]:
        # A backend may refresh both a prepared file and its in-memory reference.
        # Neither can change the evidence already written to the run manifest.
        if self.mode in ('before', 'refresh-input'):
            path = root / case.inputs[0].path
            path.write_bytes(b'changed')
            if self.mode == 'refresh-input':
                case.inputs[0].CopyFrom(artifact_reference(path, root))
        elif self.mode == 'refresh-solver':
            path = root / 'wrapper'
            path.write_text('#!/bin/sh\necho replacement\n', encoding='utf-8')
            solver.executable_sha256 = sha256_file(path)
        elif self.mode == 'hardlink':
            (root / case.log_path).hardlink_to(root / case.inputs[0].path)
        elif self.mode == 'symlink':
            try:
                (root / case.log_path).symlink_to(root / case.inputs[0].path)
            except OSError as exc:
                pytest.skip(f'Cannot create a symlink: {exc}')
        elif self.mode == 'stale-log':
            (root / case.log_path).write_bytes(b'old log')
            raise CalibrationError('Cannot construct command')
        return solver.executable_path, str(root / case.primary_input_path)

    def collect_result(self, case: SolverRunCase, checkpoint: SolverRunCheckpoint, root: Path,
                       solver: SolverIdentity, options: SolveOptions, conductor_ids: Sequence[str],
                       record: SolverRunCaseResult):
        if self.mode == 'unreadable':
            artifact_path(root, f'cases/{case.case_id}/results/absent.pb')
        for item in checkpoint.outputs:
            if item.role == Role.NUMERICAL_REPORT:
                value = CapacitanceEvaluation.FromString((root / item.artifact.path).read_bytes())
                # The host derives the measured matrix from the native one
                value.ClearField('measured_matrix')
                value.source_artifacts.append(item.artifact)
                record.evaluations.append(value)
        record.primary_derivation = Derivation.FIELD_ENERGY
        record.status = SolverRunCaseResult.COLLECTED


@pytest.mark.parametrize('mode', ['stale', 'before', 'refresh-input', 'refresh-solver', 'during'])
def test_invalidated_case_keeps_only_actual_execution_evidence(tmp_path: Path, mode: str):
    backend = EvidenceBackend(mode)
    solver = backend.solver_identity(sys.executable)
    options = backend.default_options()
    if mode == 'refresh-solver':
        wrapper = tmp_path / 'wrapper'
        wrapper.write_text('#!/bin/sh\necho original\n', encoding='utf-8')
        wrapper.chmod(0o755)
        solver.executable_path = str(wrapper.resolve())
        solver.executable_sha256 = sha256_file(wrapper)
    recorded = SolverIdentity()
    recorded.CopyFrom(solver)
    case = SolverRunCase(case_id='test', log_path='cases/test/solver.log',
                         checkpoint_path='cases/test/checkpoint.pb.json')
    directory = tmp_path / 'cases/test'
    directory.mkdir(parents=True)
    inputs, primary = backend.prepare_case(None, directory / 'inputs', options, solver, case)
    case.inputs.extend(artifact_reference(path, tmp_path) for path in inputs)
    case.primary_input_path = primary.relative_to(tmp_path).as_posix()
    if mode == 'stale':
        inputs[0].write_bytes(b'changed')
    with mock.patch.object(backend, 'execution_arguments', wraps=backend.execution_arguments) as command:
        returned = execute_run_case(case, solver, tmp_path, options, backend, threading.Event())
    assert command.call_count == (0 if mode == 'stale' else 1)

    checkpoint = read_message(tmp_path / case.checkpoint_path, SolverRunCheckpoint())
    assert checkpoint == returned
    assert checkpoint.execution.status == SolverExecution.FAILED
    subject = 'executable' if mode == 'refresh-solver' else 'charge.pb'
    assert subject in checkpoint.execution.diagnostic and 'changed' in checkpoint.execution.diagnostic
    assert solver == recorded
    expected = [] if mode == 'stale' else [solver.executable_path, str(primary)]
    assert list(checkpoint.execution.arguments) == expected
    if mode != 'during':
        assert not checkpoint.execution.HasField('return_code')
        assert not (tmp_path / case.log_path).exists()
        assert not checkpoint.outputs
    else:
        assert checkpoint.execution.HasField('return_code') and checkpoint.execution.return_code == 0
        assert checkpoint.log == artifact_reference(tmp_path / case.log_path, tmp_path)
        assert len(checkpoint.outputs) == 2


@pytest.fixture
def evidence_run(tmp_path: Path, pattern_data: Dict[str, Any], tech_info: TechInfo,
                 monkeypatch: pytest.MonkeyPatch, mode: str) -> CalibrationSolveResult:
    import json
    source = tmp_path / 'patterns.pb.json'
    pattern_data['patterns'] = pattern_data['patterns'][:1]
    source.write_text(json.dumps(pattern_data), encoding='utf-8')
    prepared = prepare_calibration(tech_info, read_patterns(source), tmp_path / 'prepared')
    backend = EvidenceBackend(mode)
    monkeypatch.setattr('kpex.calibration.solve.calibration_backend', lambda name: backend)
    monkeypatch.setattr('kpex.calibration.collect.calibration_backend', lambda name: backend)
    if mode == 'launch-error':
        monkeypatch.setattr('subprocess.Popen', mock.Mock(side_effect=OSError('fixture launch failure')))
    options = SolveOptions(solver_timeout_seconds=1) if mode == 'timeout' else None
    return solve_calibration(prepared.manifest_path, tmp_path / 'run with spaces',
                             solver_name='contract-fixture', options=options)


@pytest.mark.parametrize('mode', [
    'hardlink', 'symlink', 'stale-log', 'launch-error', 'fail', 'timeout', 'rewrite-log',
    pytest.param('replace-log', marks=pytest.mark.skipif(os.name != 'posix', reason='unlink open log')),
])
def test_checkpoint_and_collection_only_include_captured_log(evidence_run: CalibrationSolveResult, mode: str):
    root = evidence_run.manifest_path.parent
    case, = read_message(evidence_run.manifest_path, CalibrationRunManifest()).cases
    checkpoint = read_message(root / case.checkpoint_path, SolverRunCheckpoint())
    collection = read_message(evidence_run.collection_path, CalibrationCollection())
    log = root / case.log_path
    copied = evidence_run.collection_path.parent / 'runs' / case.log_path
    # A rejected log and a failed launch can both lack an exit code. Only
    # the latter opened the log, which is genuine evidence even when empty.
    captured = mode in ('launch-error', 'fail', 'timeout')
    expected = SolverExecution.TIMED_OUT if mode == 'timeout' else SolverExecution.FAILED
    assert checkpoint.execution.status == expected, checkpoint
    assert checkpoint.execution.HasField('return_code') == (mode in ('fail', 'timeout', 'replace-log', 'rewrite-log'))
    assert collection.cases[0].status == SolverRunCaseResult.EXECUTION_FAILED
    assert checkpoint.HasField('log') == captured
    assert (log in evidence_run.written_paths) == captured
    assert (copied in evidence_run.written_paths) == captured
    assert copied.exists() == captured
    assert (f'runs/{case.log_path}' in [item.path for item in collection.artifacts]) == captured
    if captured:
        assert checkpoint.log == artifact_reference(log, root)
        assert copied.read_bytes() == log.read_bytes()
        assert log.read_text(encoding='utf-8').splitlines() == (
            [] if mode == 'launch-error' else ['saved charge evidence'])
    elif mode in ('symlink', 'hardlink'):
        assert log.samefile(root / case.inputs[0].path)
        assert sha256_file(root / case.inputs[0].path) == case.inputs[0].sha256
    elif mode == 'stale-log':
        assert log.read_bytes() == b'old log'
    else:
        assert checkpoint.execution.return_code == 0
        assert log.read_bytes().endswith(b'unrelated bytes')


@pytest.mark.parametrize('mode', ['success', 'missing', 'fail', 'unreadable'])
def test_shared_execution_collects_multiple_declared_outputs_without_tool_file_assumptions(
        tmp_path: Path, evidence_run: CalibrationSolveResult, mode: str):
    output = evidence_run
    collection = read_message(output.collection_path, CalibrationCollection())
    case, = collection.cases
    assert case.status == {'success': SolverRunCaseResult.COLLECTED,
                           'missing': SolverRunCaseResult.INVALID_RESULT,
                           'fail': SolverRunCaseResult.EXECUTION_FAILED,
                           'unreadable': SolverRunCaseResult.INVALID_RESULT}[mode]
    checkpoint = read_message(tmp_path / 'run with spaces/cases/plates/checkpoint.pb.json', SolverRunCheckpoint())
    assert len(checkpoint.outputs) == (2 if mode in ('success', 'unreadable') else 1)
    assert checkpoint.execution.return_code == (7 if mode == 'fail' else 0)
    assert checkpoint.execution.controlled_environment['OMP_NUM_THREADS'] == '1'
    if mode == 'success':
        assert [item.derivation for item in case.evaluations] == [Derivation.SURFACE_CHARGE, Derivation.FIELD_ENERGY]
        assert case.primary_derivation == Derivation.FIELD_ENERGY
    elif mode == 'unreadable':
        # The backend's own artifact message, as for a CalibrationError, not an unexpected failure
        assert list(case.diagnostics) == ["Artifact 'cases/plates/results/absent.pb' is missing or is not a regular file"]
    else:
        assert (tmp_path / 'run with spaces/collection/runs/cases/plates/results/charge.pb').is_file()
    shutil.move(tmp_path / 'run with spaces', tmp_path / 'relocated')
    with mock.patch('subprocess.Popen', side_effect=AssertionError('collection must never execute')):
        again = collect_calibration(tmp_path / 'relocated/manifest.json', tmp_path / 'collected')
    assert read_message(again.manifest_path, CalibrationCollection()) == collection


# A backend that prepared other conductors cannot produce the matrix that collection
# expects. Recording them lets the host reject such a case before the solver runs.
# A conductor declared without surface has no axis of the matrix, so it cannot also be prepared.
@pytest.mark.parametrize('mode,message', [('no-conductors', 'has no prepared conductors'),
                                          ('repeated-conductor', r"repeats prepared conductors: \['A'\]"),
                                          ('unnamed-conductor', 'has an unnamed prepared conductor'),
                                          ('repeated-without-surface',
                                           r"repeats conductors without surface: \['buried'\]"),
                                          ('unnamed-without-surface', 'has an unnamed conductor without surface'),
                                          ('prepared-without-surface',
                                           r"prepared conductors without surface: \['A'\]")])
def test_preparation_records_distinct_named_conductors(tmp_path: Path, mode: str, message: str):
    backend = EvidenceBackend(mode)
    case = SolverRunCase(case_id='test', log_path='cases/test/solver.log',
                         checkpoint_path='cases/test/checkpoint.pb.json')
    (tmp_path / 'cases/test').mkdir(parents=True)
    with pytest.raises(FieldSolverError, match=message):
        prepare_run_case(backend, None, tmp_path, case, backend.default_options(),
                         backend.solver_identity(sys.executable))
    # The written inputs stay accounted for, even if the preparation is rejected
    assert [item.path for item in case.inputs] == [
        'cases/test/inputs/charge.pb', 'cases/test/inputs/energy.pb', 'cases/test/inputs/produce.py']


@pytest.mark.parametrize('mode', ['without-reference'])
def test_calibration_rejects_other_prepared_conductors_before_solving(evidence_run: CalibrationSolveResult):
    root = evidence_run.manifest_path.parent
    case, = read_message(evidence_run.manifest_path, CalibrationRunManifest()).cases
    checkpoint = read_message(root / case.checkpoint_path, SolverRunCheckpoint())
    assert checkpoint.execution.status == SolverExecution.FAILED
    assert ("Prepared conductors differ from the measured signals and reference: missing ['substrate'], "
            "unexpected []") in checkpoint.execution.diagnostic
    assert not checkpoint.execution.arguments and not (root / case.log_path).exists()
    assert (evidence_run.successful_cases, evidence_run.failed_cases) == (0, 1)


@pytest.mark.parametrize('mode', ['success'])
@pytest.mark.parametrize('conductors', [['A', 'B'], ['A', 'B', 'substrate', 'C']])
def test_collection_requires_native_matrices_of_exactly_the_case_conductors(
        evidence_run: CalibrationSolveResult, conductors: List[str]):
    # The backend collects all its conductors, a missing or an additional one is a contract violation.
    root = evidence_run.manifest_path.parent
    manifest = read_message(evidence_run.manifest_path, CalibrationRunManifest())
    case, = manifest.cases
    checkpoint = read_message(root / case.checkpoint_path, SolverRunCheckpoint())
    backend = EvidenceBackend('success')
    record = SolverRunCaseResult(case_id=case.case_id)
    with pytest.raises(FieldSolverError, match="Case 'plates': the native matrix does not have exactly"):
        collect_run_case(backend, case, checkpoint, root, manifest.solver, backend.default_options(),
                         conductors, record)


@pytest.mark.parametrize('path', ['../outside', '/absolute', 'cases/other/report',
                                  'cases/a/inputs/source', 'cases/a/INPUTS/source',
                                  'cases/a/solver.log', 'cases/a/checkpoint.pb.json'])
def test_output_declaration_cannot_overwrite_input_or_another_case(path: str):
    case = SolverRunCase(case_id='a', log_path='cases/a/solver.log', checkpoint_path='cases/a/checkpoint.pb.json')
    case.outputs.add(path=path, role=Role.NUMERICAL_REPORT, required=True)
    with pytest.raises(FieldSolverError):
        validate_output_specifications(case)


@pytest.mark.parametrize('kind', ['duplicate', 'case-collision', 'unknown-role', 'changed-role', 'changed-bytes'])
def test_output_declarations_and_checkpoint_hashes_are_verified(tmp_path: Path, kind: str):
    case = SolverRunCase(case_id='a', log_path='cases/a/solver.log', checkpoint_path='cases/a/checkpoint.pb.json')
    case.outputs.add(path='cases/a/report.pb', role=Role.NUMERICAL_REPORT, required=True)
    path = tmp_path / 'cases/a/report.pb'
    path.parent.mkdir(parents=True)
    path.write_bytes(b'original')
    checkpoint = SolverRunCheckpoint(case_id='a')
    checkpoint.outputs.add(artifact=artifact_reference(path, tmp_path), role=Role.NUMERICAL_REPORT)
    if kind == 'duplicate':
        checkpoint.outputs.add().CopyFrom(checkpoint.outputs[0])
    elif kind == 'case-collision':
        case.outputs.add(path='cases/a/REPORT.pb', role=Role.NUMERICAL_REPORT)
    elif kind == 'unknown-role':
        case.outputs[0].role = 999
    elif kind == 'changed-role':
        checkpoint.outputs[0].role = Role.MESH
    elif kind == 'changed-bytes':
        path.write_bytes(b'changed')
    with pytest.raises(ArtifactError if kind == 'changed-bytes' else FieldSolverError):
        verify_checkpoint_outputs(case, checkpoint, tmp_path)
