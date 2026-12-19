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

"""Declared output ownership, exact-byte checkpoints and collection of calibration runs."""

from pathlib import Path
from typing import List, Optional, TYPE_CHECKING

from ..common.artifacts import artifact_path, artifact_reference, verify_artifacts
from .validation import CalibrationError
from kpex_protobuf.kpex.calibration.preparation_pb2 import CalibrationCase
from kpex_protobuf.kpex.result.solver_execution_pb2 import SolverOutputSpecification, SolverArtifactRole as Role
from kpex_protobuf.kpex.result.solver_run_pb2 import SolverRunCase, SolverRunCheckpoint, SolverRunCaseResult

if TYPE_CHECKING:
    from kpex_protobuf.kpex.result.solver_execution_pb2 import SolverIdentity
    from ..common.field_solver import SolveOptions
    from ..plugin_api.v1.field_solver import FieldSolverBackend


def validate_output_specifications(case: SolverRunCase):
    paths = {case.log_path.casefold(), case.checkpoint_path.casefold(),
             *(item.path.casefold() for item in case.inputs)}
    for output in case.outputs:
        path = Path(output.path)
        if (output.role not in (Role.NUMERICAL_REPORT, Role.EXCITATION, Role.MESH, Role.RESOLVED_CONFIGURATION)
                or path.is_absolute() or '..' in path.parts or '\\' in output.path
                or not output.path.startswith(f'cases/{case.case_id}/')
                or output.path.casefold().startswith(f'cases/{case.case_id}/inputs/'.casefold())
                or output.path != path.as_posix() or output.path.casefold() in paths):
            raise CalibrationError('Solver output paths and roles must be explicit, unique and owned by their case')
        paths.add(output.path.casefold())


def output_for_role(case: SolverRunCase, role: int) -> Optional[SolverOutputSpecification]:
    outputs = [output for output in case.outputs if output.role == role]
    if len(outputs) > 1:
        raise CalibrationError(f'{Role.Name(role)} needs exactly one output artifact')
    return outputs[0] if outputs else None


def verify_checkpoint_outputs(case: SolverRunCase, checkpoint: SolverRunCheckpoint,
                              root: Path) -> List[str]:
    validate_output_specifications(case)
    declared = {item.path: item for item in case.outputs}
    seen = set()
    for output in checkpoint.outputs:
        item = declared.get(output.artifact.path)
        if item is None or item.role != output.role or output.artifact.path in seen:
            raise CalibrationError('Checkpoint output does not match the declared path and role')
        seen.add(output.artifact.path)
        verify_artifacts(root, [output.artifact])
    return [item.path for item in case.outputs if item.required and item.path not in seen]


def capture_outputs(case: SolverRunCase, checkpoint: SolverRunCheckpoint, root: Path):
    validate_output_specifications(case)
    for output in case.outputs:
        path = artifact_path(root, output.path, required=False)
        if path.is_file():
            checkpoint.outputs.add(artifact=artifact_reference(path, root), role=output.role)


def validate_evaluation_sources(record: SolverRunCaseResult, checkpoint: SolverRunCheckpoint,
                                pattern: CalibrationCase):
    """Every evaluation is derived from declared bytes of its own execution."""
    from ..common.capacitance_evaluation import select_evaluation
    try:
        select_evaluation(record.evaluations, record.primary_derivation)
    except ValueError as exc:
        raise CalibrationError(str(exc)) from exc
    available = {item.path: item.sha256 for item in
                 [checkpoint.log, *(output.artifact for output in checkpoint.outputs)]}
    for evaluation in record.evaluations:
        measured = evaluation.measured_matrix
        if (list(measured.conductor_ids) != list(pattern.measurement.conductor_order)
                or list(measured.grounded_conductor_ids) != [pattern.measurement.reference.profile]):
            raise CalibrationError('Evaluation conductors differ from the prepared measurement')
        paths = [item.path for item in evaluation.source_artifacts]
        if not paths or len(paths) != len(set(paths)):
            raise CalibrationError('Evaluation sources must be nonempty and unique')
        for item in evaluation.source_artifacts:
            if not item.sha256 or available.get(item.path) != item.sha256:
                raise CalibrationError('Evaluation source is absent from its execution checkpoint')


def collect_case(backend: 'FieldSolverBackend', case: SolverRunCase, checkpoint: SolverRunCheckpoint, root: Path,
                 solver: 'SolverIdentity', options: 'SolveOptions', pattern: CalibrationCase,
                 record: SolverRunCaseResult):
    """Collect the native evaluations of one successful case and select its measured conductors.

    The backend collects all conductors of the case, the measured signals and the
    reference. The measured matrix holds the reference at zero volts.
    """
    from ..common.capacitance_evaluation import grounded_principal_submatrix, validate_native_evaluation
    signals = list(pattern.measurement.conductor_order)
    reference = pattern.measurement.reference.profile
    backend.collect_result(case, checkpoint, root, solver, options, [*signals, reference], record)
    if record.status != SolverRunCaseResult.COLLECTED:
        return
    try:
        for evaluation in record.evaluations:
            validate_native_evaluation(evaluation)
            evaluation.measured_matrix.CopyFrom(
                grounded_principal_submatrix(evaluation.native_matrix, signals, [reference]))
    except ValueError as exc:
        raise CalibrationError(f"Case '{case.case_id}': {exc}") from exc
    validate_evaluation_sources(record, checkpoint, pattern)
