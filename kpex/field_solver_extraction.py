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

"""Layout extraction with an installed field-solver backend.

KPEX runs one case on the physical scene of the layout: the backend prepares the solver
input in a run directory of its own, KPEX runs the solver, and the backend collects the
native matrix of all conductors. The saved result is a field-solver capacitance result,
like that of FasterCap, with the matrix of the backend's primary derivation, what its
conductors are, and the matrix of the nets of the netlist transformed from it.
"""

from __future__ import annotations

from pathlib import Path
import shutil
import stat
import threading
from typing import Callable, Collection, Final, NamedTuple, Optional, TYPE_CHECKING

from .common.field_solver import FieldSolverError, MAX_THREADS_PER_JOB, SolveOptions

if TYPE_CHECKING:
    from kpex_protobuf.kpex.pex25d.pex25d_scene_pb2 import PEX25DScene
    from kpex_protobuf.kpex.result.pex_result_pb2 import ExtractionInputProvenance, PEXResult
    from kpex_protobuf.kpex.result.solver_execution_pb2 import SolverIdentity
    from kpex_protobuf.kpex.result.solver_run_pb2 import SolverRunCase, SolverRunCheckpoint
    from .pex25d.accounting import SceneCapacitanceMap
    from .plugin_api.v1.field_solver import FieldSolverBackend


LAYOUT_CASE_ID: Final[str] = 'layout'


class FieldSolverSelection(NamedTuple):
    backend: FieldSolverBackend
    options: SolveOptions
    solver: SolverIdentity


def select_field_solver(selector: str, executable: Optional[str], options_path: Optional[Path],
                        num_threads: int) -> FieldSolverSelection:
    """Load the backend, read its controls and identify its executable, without running it.

    :param executable: the backend's default if None
    :param options_path: a complete control message of the backend (protobuf JSON), or None for its defaults
    :param num_threads: requested per solver process, of which a backend takes at most MAX_THREADS_PER_JOB
    :raise FieldSolverError: for an unknown backend, invalid controls or a missing executable
    :raise ArtifactError: for an unreadable control message
    """
    from .common.field_solver_run import solve_options
    from .plugin.field_solver_registry import FieldSolverRegistry

    backend = FieldSolverRegistry().load(selector)
    # Layout extraction runs one case and leaves its duration to the user, as FasterCap does.
    options = solve_options(backend, options_path, jobs=1,
                            threads_per_job=max(1, min(num_threads, MAX_THREADS_PER_JOB)),
                            solver_timeout_seconds=threading.TIMEOUT_MAX)
    solver = backend.solver_identity(executable or backend.default_executable())
    return FieldSolverSelection(backend, options, solver)


def remove_field_solver_run(root: Path):
    """Remove the run directory of an earlier extraction. Never follow a link to another directory.

    :raise FieldSolverError: if root is something else than a directory
    """
    try:
        entry = root.lstat()
    except FileNotFoundError:
        return
    if not stat.S_ISDIR(entry.st_mode):
        raise FieldSolverError(f'Cannot replace field-solver run directory {root}, it is not a directory')
    shutil.rmtree(root)


def prepare_layout_case(selection: FieldSolverSelection, scene: PEX25DScene, root: Path,
                        scene_conductor_ids: Collection[str]) -> SolverRunCase:
    """Write the solver input of the scene below root.

    :param scene_conductor_ids: those that the netlist maps to nets, which the case's must be, exactly
    :raise FieldSolverError: if the backend cannot prepare the scene, or names other conductors
    """
    from kpex_protobuf.kpex.result.solver_run_pb2 import SolverRunCase
    from .common.field_solver_run import prepare_run_case

    case = SolverRunCase(case_id=LAYOUT_CASE_ID, log_path=f'cases/{LAYOUT_CASE_ID}/solver.log',
                         checkpoint_path=f'cases/{LAYOUT_CASE_ID}/checkpoint.pb.json')
    (root / 'cases' / LAYOUT_CASE_ID).mkdir(parents=True)
    prepare_run_case(selection.backend, scene, root, case, selection.options, selection.solver)
    prepared, expected = set(case.conductor_ids), set(scene_conductor_ids)
    unknown = sorted(prepared - expected)
    if unknown:
        raise FieldSolverError(f"{selection.solver.name} prepared conductors that are not in the scene: {unknown}")
    # The netlist would lose the capacitances of an omitted conductor, e.g. those of the substrate
    missing = sorted(expected - prepared)
    if missing:
        raise FieldSolverError(f"{selection.solver.name} did not prepare the conductors of the scene {missing}")
    return case


def layout_extraction_result(selection: FieldSolverSelection, case: SolverRunCase, checkpoint: SolverRunCheckpoint,
                             root: Path, cell_name: str, result_directory: Path, scene_path: Path,
                             scene_accounting: SceneCapacitanceMap,
                             net_name: Optional[Callable[[str], str]],
                             extraction_inputs: ExtractionInputProvenance) -> PEXResult:
    """Collect the native matrix of an executed case into a saved result.

    :param root: of the case, below result_directory
    :param result_directory: that the paths of the result's artifacts are relative to
    :param scene_path: of the physical scene that the case was prepared from, below result_directory
    :param scene_accounting: of that scene, which defines the conductors and their nets
    :param net_name: of the net of the netlist of a body, if not its name
    :param extraction_inputs: the layout, LVS database and technology that the scene derives from
    :raise FieldSolverError: if the execution failed, or its result cannot be collected,
                             or is not one that read_pex_result accepts
    """
    from kpex_protobuf.kpex.result.artifact_pb2 import ArtifactReference
    from kpex_protobuf.kpex.result.pex_result_pb2 import PEXResult
    from kpex_protobuf.kpex.result.solver_execution_pb2 import SolverExecution
    from kpex_protobuf.kpex.result.solver_run_pb2 import SolverRunCaseResult
    from .common.artifacts import ArtifactError, artifact_reference
    from .common.capacitance_transformation import netlist_matrix
    from .common.field_solver_run import collect_run_case
    from .common.pex_result import PEX_RESULT_SCHEMA_VERSION, validate_pex_result
    from .version import __version__

    solver = selection.solver
    if checkpoint.execution.status != SolverExecution.SUCCEEDED:
        raise FieldSolverError(checkpoint.execution.diagnostic
                               or f'{solver.name} ended {SolverExecution.Status.Name(checkpoint.execution.status)}')
    record = SolverRunCaseResult(case_id=case.case_id)
    collect_run_case(selection.backend, case, checkpoint, root, solver, selection.options,
                     list(case.conductor_ids), record)
    if record.status != SolverRunCaseResult.COLLECTED:
        status = SolverRunCaseResult.CollectionStatus.Name(record.status)
        raise FieldSolverError(f"Cannot collect the result of {solver.name} ({status}): "
                               f"{'; '.join(record.diagnostics) or 'no diagnostics'}")
    evaluations = [item for item in record.evaluations if item.derivation == record.primary_derivation]
    if len(evaluations) != 1:
        raise FieldSolverError(f'{solver.name} collected no single native matrix of its primary derivation')
    evaluation, = evaluations
    prefix = root.relative_to(result_directory).as_posix()

    def relocated(reference: ArtifactReference) -> ArtifactReference:
        moved = ArtifactReference()
        moved.CopyFrom(reference)
        moved.path = f'{prefix}/{reference.path}'
        return moved

    result = PEXResult(schema_version=PEX_RESULT_SCHEMA_VERSION, kpex_version=__version__)
    result.top_cell_extraction_result.cell_name = cell_name
    result.inputs.CopyFrom(extraction_inputs)
    capacitance = result.top_cell_extraction_result.c_result.field_solver_result
    capacitance.solver.CopyFrom(solver)
    capacitance.options.CopyFrom(selection.backend.options_message(selection.options))
    capacitance.execution.CopyFrom(checkpoint.execution)
    capacitance.scene.CopyFrom(artifact_reference(scene_path, result_directory))
    # The primary input first, the others in the order the backend wrote them
    inputs = sorted(case.inputs, key=lambda item: item.path != case.primary_input_path)
    capacitance.inputs.extend(relocated(item) for item in inputs)
    capacitance.log.CopyFrom(relocated(checkpoint.log))
    for output in checkpoint.outputs:
        capacitance.outputs.add(artifact=relocated(output.artifact), role=output.role)
    capacitance.derivation = evaluation.derivation
    native = capacitance.native_matrix
    native.CopyFrom(evaluation.native_matrix)
    capacitance.source_artifacts.extend(relocated(item) for item in evaluation.source_artifacts)
    try:
        capacitance.conductors.extend(scene_accounting.solver_conductors(native.conductor_ids))
        capacitance.netlist_matrix.CopyFrom(
            netlist_matrix(native, scene_accounting.netlist_aggregation(native.conductor_ids, net_name)))
    except ValueError as exc:
        raise FieldSolverError(f'Cannot map the native matrix of {solver.name} to the nets: {exc}') from exc
    # The checks of a reader, before the result or its netlists are published: a backend's collection
    # must not publish a result without its evidence, or one that the evidence no longer matches
    try:
        validate_pex_result(result, result_directory, conductor_ids=scene_accounting.parts)
    except ArtifactError as exc:
        raise FieldSolverError(f'{solver.name} collected an invalid result: {exc}') from exc
    return result
