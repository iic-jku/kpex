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

from pathlib import Path
import shutil
import sys
from typing import Any, Dict, List, Tuple
from unittest import mock

from google.protobuf.empty_pb2 import Empty
import pytest

from kpex.common.artifacts import ArtifactError, artifact_path, artifact_reference, read_message, write_message, sha256_file
from kpex.calibration.execution_options import SolveOptions
from kpex.calibration.patterns import read_patterns
from kpex.calibration.prepare import prepare_calibration
from kpex.calibration.solve import solve_calibration
from kpex.calibration.collect import collect_calibration
from kpex.calibration.run_artifacts import validate_output_specifications, verify_checkpoint_outputs
from kpex.calibration.validation import CalibrationError
from kpex.tech_info import TechInfo
from kpex_protobuf.kpex.calibration.solving_pb2 import (
    CalibrationRunCase, CalibrationRunCheckpoint, CalibrationRunManifest, CalibrationSolveOptions,
    CalibrationCollection, CalibrationCaseResult,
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

    def options_message(self, options: SolveOptions) -> CalibrationSolveOptions:
        message = CalibrationSolveOptions(jobs=options.jobs, threads_per_job=options.threads_per_job,
                                          solver_timeout_seconds=options.solver_timeout_seconds)
        message.solver_controls.Pack(Empty())
        return message

    def solver_identity(self, executable: str) -> SolverIdentity:
        path = Path(sys.executable).resolve()
        return SolverIdentity(name='contract-fixture', version='1', executable_path=str(path),
                              executable_sha256=sha256_file(path), operating_system='test', architecture='test')

    def validate_run(self, manifest: CalibrationRunManifest, *, qualification: bool):
        assert manifest.options.solver_controls.Is(Empty.DESCRIPTOR)

    def prepare_case(self, scene: Any, directory: Path, options: SolveOptions,
                     solver: SolverIdentity, case: CalibrationRunCase) -> Tuple[List[Path], Path]:
        directory.mkdir()
        inputs = []
        for name, method in [('charge', Derivation.SURFACE_CHARGE), ('energy', Derivation.FIELD_ENERGY)]:
            path = directory / (name + '.pb')
            path.write_bytes(evaluation(method).SerializeToString())
            inputs.append(path)
            case.outputs.add(path=f'cases/{case.case_id}/results/{name}.pb', role=Role.NUMERICAL_REPORT, required=True)
        case.outputs.add(path=f'cases/{case.case_id}/optional.msh', role=Role.MESH, required=False)
        program = directory / 'produce.py'
        header = Path(__file__).read_text(encoding='utf-8').split('"""')[0]
        code = ("from pathlib import Path\nimport shutil\n"
                "out = Path('../results')\nout.mkdir()\n"
                "shutil.copyfile('charge.pb', out / 'charge.pb')\n"
                "print('saved charge evidence', flush=True)\n")
        if self.mode == 'fail':
            code += 'raise SystemExit(7)\n'
        elif self.mode != 'missing':
            code += "shutil.copyfile('energy.pb', out / 'energy.pb')\n"
        program.write_text(header + code, encoding='utf-8')
        inputs.append(program)
        return inputs, program

    def execution_arguments(self, case: CalibrationRunCase, solver: SolverIdentity, root: Path,
                            options: SolveOptions) -> Tuple[str, ...]:
        return solver.executable_path, str(root / case.primary_input_path)

    def collect_result(self, case: CalibrationRunCase, checkpoint: CalibrationRunCheckpoint,
                       pattern: Any, root: Path, version: str, record: CalibrationCaseResult):
        if self.mode == 'unreadable':
            artifact_path(root, f'cases/{case.case_id}/results/absent.pb')
        for item in checkpoint.outputs:
            if item.role == Role.NUMERICAL_REPORT:
                value = CapacitanceEvaluation.FromString((root / item.artifact.path).read_bytes())
                value.source_artifacts.append(item.artifact)
                record.evaluations.append(value)
        record.primary_derivation = Derivation.FIELD_ENERGY
        record.status = CalibrationCaseResult.COLLECTED


@pytest.mark.parametrize('mode', ['success', 'missing', 'fail', 'unreadable'])
def test_shared_execution_collects_multiple_declared_outputs_without_tool_file_assumptions(
        tmp_path: Path, pattern_data: Dict[str, Any], tech_info: TechInfo, monkeypatch: pytest.MonkeyPatch, mode: str):
    import json
    source = tmp_path / 'patterns.pb.json'
    pattern_data['patterns'] = pattern_data['patterns'][:1]
    source.write_text(json.dumps(pattern_data), encoding='utf-8')
    prepared = prepare_calibration(tech_info, read_patterns(source), tmp_path / 'prepared')
    backend = EvidenceBackend(mode)
    monkeypatch.setattr('kpex.calibration.solve.calibration_backend', lambda name: backend)
    monkeypatch.setattr('kpex.calibration.collect.calibration_backend', lambda name: backend)
    output = solve_calibration(prepared.manifest_path, tmp_path / 'run with spaces', solver_name='contract-fixture')
    collection = read_message(output.collection_path, CalibrationCollection())
    case, = collection.cases
    assert case.status == {'success': CalibrationCaseResult.COLLECTED,
                           'missing': CalibrationCaseResult.INVALID_RESULT,
                           'fail': CalibrationCaseResult.EXECUTION_FAILED,
                           'unreadable': CalibrationCaseResult.INVALID_RESULT}[mode]
    checkpoint = read_message(tmp_path / 'run with spaces/cases/plates/checkpoint.pb.json', CalibrationRunCheckpoint())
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


@pytest.mark.parametrize('path', ['../outside', '/absolute', 'cases/other/report',
                                  'cases/a/inputs/source', 'cases/a/INPUTS/source',
                                  'cases/a/solver.log', 'cases/a/checkpoint.pb.json'])
def test_output_declaration_cannot_overwrite_input_or_another_case(path: str):
    case = CalibrationRunCase(case_id='a', log_path='cases/a/solver.log', checkpoint_path='cases/a/checkpoint.pb.json')
    case.outputs.add(path=path, role=Role.NUMERICAL_REPORT, required=True)
    with pytest.raises(CalibrationError):
        validate_output_specifications(case)


@pytest.mark.parametrize('kind', ['duplicate', 'case-collision', 'unknown-role', 'changed-role', 'changed-bytes'])
def test_output_declarations_and_checkpoint_hashes_are_verified(tmp_path: Path, kind: str):
    case = CalibrationRunCase(case_id='a', log_path='cases/a/solver.log', checkpoint_path='cases/a/checkpoint.pb.json')
    case.outputs.add(path='cases/a/report.pb', role=Role.NUMERICAL_REPORT, required=True)
    path = tmp_path / 'cases/a/report.pb'
    path.parent.mkdir(parents=True)
    path.write_bytes(b'original')
    checkpoint = CalibrationRunCheckpoint(case_id='a')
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
    with pytest.raises(ArtifactError if kind == 'changed-bytes' else CalibrationError):
        verify_checkpoint_outputs(case, checkpoint, tmp_path)
