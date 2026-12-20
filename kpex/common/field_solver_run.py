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

"""One case of a field-solver run: preparation, bounded execution and collection.

Calibration campaigns and layout extraction run their cases through these steps.
The caller owns the run directory and decides which conductors of the native
matrix it keeps. Each case writes below cases/<case_id>/ of the run directory.
"""

from copy import deepcopy
import os
from pathlib import Path
import threading
from typing import List, Optional, Sequence, TYPE_CHECKING

from .artifacts import ArtifactError, artifact_path, artifact_reference, verify_artifacts, write_message
from .field_solver import FieldSolverError, SolveOptions, THREAD_ENVIRONMENT_KEYS
from kpex_protobuf.kpex.result.solver_execution_pb2 import (
    SolverArtifactRole as Role, SolverExecution, SolverIdentity, SolverOutputSpecification,
)
from kpex_protobuf.kpex.result.solver_run_pb2 import SolverRunCase, SolverRunCaseResult, SolverRunCheckpoint

if TYPE_CHECKING:
    from google.protobuf.message import Message
    from kpex_protobuf.kpex.pex25d.pex25d_scene_pb2 import PEX25DScene
    from ..plugin_api.v1.field_solver import FieldSolverBackend


def solve_options(backend: 'FieldSolverBackend', path: Optional[Path], *, jobs: int, threads_per_job: int,
                  solver_timeout_seconds: float) -> SolveOptions:
    """The scheduling controls of a new run with the backend's default numerical controls, or those of path.

    :param path: a complete control message of the backend, as protobuf JSON
    :raise FieldSolverError: for invalid controls, or a timeout longer than this platform can wait for
    :raise ArtifactError: for an unreadable control message
    """
    controls = read_solver_controls(backend, path) if path is not None else None
    return scheduled_solve_options(backend, controls, jobs=jobs, threads_per_job=threads_per_job,
                                   solver_timeout_seconds=solver_timeout_seconds)


def read_solver_controls(backend: 'FieldSolverBackend', path: Path) -> 'Message':
    """
    :return: the complete control message of the backend that path has, as protobuf JSON
    :raise ArtifactError: for an unreadable control message
    """
    from google.protobuf.descriptor_pool import Default
    from google.protobuf.message_factory import GetMessageClass
    from .artifacts import read_message

    type_name = backend.options_message(backend.default_options()).solver_controls.TypeName()
    controls = GetMessageClass(Default().FindMessageTypeByName(type_name))()
    # The file describes a complete control message. Do not merge
    # defaults: that can combine mutually exclusive solver modes.
    read_message(path, controls)
    return controls


def scheduled_solve_options(backend: 'FieldSolverBackend', controls: Optional['Message'], *, jobs: int,
                            threads_per_job: int, solver_timeout_seconds: float) -> SolveOptions:
    """The scheduling controls with the numerical controls of a complete control message, or the backend's defaults.

    :raise FieldSolverError: for invalid controls, also those of another backend
    """
    saved = backend.options_message(backend.default_options())
    saved.jobs, saved.threads_per_job = jobs, threads_per_job
    saved.solver_timeout_seconds = solver_timeout_seconds
    if controls is not None:
        saved.solver_controls.Pack(controls)
    options = backend.options_from_message(saved)
    options.check_local_wait()
    return options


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
            raise FieldSolverError('Solver output paths and roles must be explicit, unique and owned by their case')
        paths.add(output.path.casefold())


def output_for_role(case: SolverRunCase, role: int) -> Optional[SolverOutputSpecification]:
    outputs = [output for output in case.outputs if output.role == role]
    if len(outputs) > 1:
        raise FieldSolverError(f'{Role.Name(role)} needs exactly one output artifact')
    return outputs[0] if outputs else None


def verify_checkpoint_outputs(case: SolverRunCase, checkpoint: SolverRunCheckpoint,
                              root: Path) -> List[str]:
    """Verify the recorded outputs against the declared ones; return the paths of missing required outputs."""
    validate_output_specifications(case)
    declared = {item.path: item for item in case.outputs}
    seen = set()
    for output in checkpoint.outputs:
        item = declared.get(output.artifact.path)
        if item is None or item.role != output.role or output.artifact.path in seen:
            raise FieldSolverError('Checkpoint output does not match the declared path and role')
        seen.add(output.artifact.path)
        verify_artifacts(root, [output.artifact])
    return [item.path for item in case.outputs if item.required and item.path not in seen]


def capture_outputs(case: SolverRunCase, checkpoint: SolverRunCheckpoint, root: Path):
    validate_output_specifications(case)
    for output in case.outputs:
        path = artifact_path(root, output.path, required=False)
        if path.is_file():
            checkpoint.outputs.add(artifact=artifact_reference(path, root), role=output.role)


def validate_conductor_ids(case: SolverRunCase):
    names = list(case.conductor_ids)
    if not names:
        raise FieldSolverError(f"Case '{case.case_id}' has no prepared conductors")
    if '' in names:
        raise FieldSolverError(f"Case '{case.case_id}' has an unnamed prepared conductor")
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise FieldSolverError(f"Case '{case.case_id}' repeats prepared conductors: {repeated}")
    without_surface = list(case.conductor_ids_without_surface)
    if '' in without_surface:
        raise FieldSolverError(f"Case '{case.case_id}' has an unnamed conductor without surface")
    repeated = sorted({name for name in without_surface if without_surface.count(name) > 1})
    if repeated:
        raise FieldSolverError(f"Case '{case.case_id}' repeats conductors without surface: {repeated}")
    both = sorted(set(names) & set(without_surface))
    if both:
        raise FieldSolverError(f"Case '{case.case_id}' prepared conductors without surface: {both}")


def prepare_run_case(backend: 'FieldSolverBackend', scene: 'PEX25DScene', root: Path, case: SolverRunCase,
                     options: SolveOptions, solver: SolverIdentity):
    """Write the solver input of a case below root/cases/<case_id>/inputs and record it in case.

    case has its identity, checkpoint and log paths. The written inputs are in
    case.inputs before any check of the backend's preparation can fail.
    """
    inputs, primary = backend.prepare_case(scene, root / 'cases' / case.case_id / 'inputs', options, solver, case)
    case.inputs.extend(artifact_reference(path, root) for path in inputs)
    if primary not in inputs:
        raise FieldSolverError('Primary input is not among the declared inputs')
    case.primary_input_path = primary.relative_to(root).as_posix()
    validate_output_specifications(case)
    validate_conductor_ids(case)


def execute_run_case(case: SolverRunCase, solver: SolverIdentity, root: Path, options: SolveOptions,
                     backend: 'FieldSolverBackend', cancelled: threading.Event) -> SolverRunCheckpoint:
    """Run a prepared case, writing its checkpoint before, during and after the process.

    Failures, timeouts and cancellation are recorded in the returned checkpoint, not raised.
    """
    from .solver_runner import SolverInputs, SolverExecutionError, SolverTimeoutError, SolverCancelledError

    checkpoint = SolverRunCheckpoint(schema_version=1, case_id=case.case_id)
    checkpoint.execution.status = SolverExecution.RUNNING
    path = root / case.checkpoint_path
    env = os.environ.copy()
    env.update({key: str(options.threads_per_job) for key in THREAD_ENVIRONMENT_KEYS})
    checkpoint.execution.controlled_environment.update({key: env[key] for key in THREAD_ENVIRONMENT_KEYS})
    if cancelled.is_set():
        checkpoint.execution.status = SolverExecution.CANCELLED
        write_message(path, checkpoint, replace=True)
        return checkpoint
    write_message(path, checkpoint, replace=True)
    result = None
    log = root / case.log_path
    try:
        # A backend can read the prepared inputs when constructing its command.
        inputs = SolverInputs(root, solver, case.inputs)
        inputs.verify(solver.executable_path)
        primary = artifact_path(root, case.primary_input_path)
        # Command construction must not be able to revise the saved verification baseline.
        arguments = backend.execution_arguments(deepcopy(case), deepcopy(solver), root, options)
        if not arguments or arguments[0] != solver.executable_path:
            raise FieldSolverError('Solver command does not use the verified executable')
        checkpoint.execution.arguments.extend(arguments)
        write_message(path, checkpoint, replace=True)
        result = inputs.run(arguments, str(log), name=solver.name,
                            timeout_seconds=options.solver_timeout_seconds, cwd=str(primary.parent),
                            env=env, cancel_event=cancelled)
        checkpoint.execution.status = SolverExecution.SUCCEEDED
    except Exception as exc:
        if isinstance(exc, SolverExecutionError):
            result = exc.result
        checkpoint.execution.status = (SolverExecution.TIMED_OUT if isinstance(exc, SolverTimeoutError)
                                       else SolverExecution.CANCELLED if isinstance(exc, SolverCancelledError)
                                       else SolverExecution.FAILED)
        checkpoint.execution.diagnostic = f"{solver.name} case '{case.case_id}': {exc}"
    if result is not None:
        checkpoint.execution.arguments[:] = result.arguments
        if result.returncode is not None:
            checkpoint.execution.return_code = result.returncode
        checkpoint.execution.duration_seconds = result.duration_seconds
        if result.log is not None:
            try:
                checkpoint.log.CopyFrom(result.log.reference(log, root))
            except (ArtifactError, OSError) as exc:
                if checkpoint.execution.status == SolverExecution.SUCCEEDED:
                    checkpoint.execution.status = SolverExecution.FAILED
                checkpoint.execution.diagnostic += f" Cannot preserve solver log: {exc}"
    try:
        capture_outputs(case, checkpoint, root)
    except (FieldSolverError, ArtifactError, OSError) as exc:
        checkpoint.execution.status = SolverExecution.FAILED
        checkpoint.execution.diagnostic += f' Cannot preserve declared solver outputs: {exc}'
    write_message(path, checkpoint, replace=True)
    return checkpoint


def collect_run_case(backend: 'FieldSolverBackend', case: SolverRunCase, checkpoint: SolverRunCheckpoint,
                     root: Path, solver: SolverIdentity, options: SolveOptions, conductor_ids: Sequence[str],
                     record: SolverRunCaseResult):
    """Collect the native evaluations of one successful execution into record.

    Without a required output, the result is invalid, before the backend reads anything.

    :param conductor_ids: all conductors of the case, which each native matrix must have, exactly
    :raise FieldSolverError: if the recorded outputs are not the declared ones,
                             or the backend collects anything but native matrices of these conductors
    """
    from .capacitance_evaluation import validate_native_evaluation

    missing = verify_checkpoint_outputs(case, checkpoint, root)
    if missing:
        record.status = SolverRunCaseResult.INVALID_RESULT
        record.diagnostics.append('Required solver outputs missing: ' + ', '.join(missing))
        return
    backend.collect_result(case, checkpoint, root, solver, options, conductor_ids, record)
    if record.status != SolverRunCaseResult.COLLECTED:
        return
    for evaluation in record.evaluations:
        try:
            validate_native_evaluation(evaluation)
        except ValueError as exc:
            raise FieldSolverError(f"Case '{case.case_id}': {exc}") from exc
        if sorted(evaluation.native_matrix.conductor_ids) != sorted(conductor_ids):
            raise FieldSolverError(f"Case '{case.case_id}': the native matrix does not have exactly "
                                   f"the conductors of the case")
