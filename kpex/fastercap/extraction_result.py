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

"""The saved result of a FasterCap extraction: its native matrix and the exact bytes it derives from."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import stat
from typing import Callable, Collection, Mapping, Optional, Sequence, Tuple, TYPE_CHECKING

from .fastercap_error import FasterCapError
from .result_collection import CAPACITANCE_DERIVATION, _FasterCapSources
from ..common.artifacts import ArtifactError, artifact_path, artifact_reference, sha256_file, verify_artifacts
from ..common.pex_result import PEX_RESULT_SCHEMA_VERSION
from ..common.solver_identity import host_solver_identity
from ..plugin.field_solver_registry import FASTERCAP_BACKEND_NAME
from ..version import __version__

if TYPE_CHECKING:
    from packaging.version import Version
    from ..common.solver_runner import SolverInputs, SolverRunResult
    from kpex_protobuf.kpex.result.artifact_pb2 import ArtifactReference
    from kpex_protobuf.kpex.result.capacitance_matrix_pb2 import CapacitanceTransformation, MaxwellCapacitanceMatrix
    from kpex_protobuf.kpex.result.pex_result_pb2 import (
        ExtractionInputProvenance, FieldSolverCapacitanceResult, PEXResult,
    )
    from kpex_protobuf.kpex.result.solver_conductor_pb2 import SolverConductor
    from kpex_protobuf.kpex.result.solver_execution_pb2 import SolverIdentity
    from .pex25d_exporter import FasterCapDeck


def fastercap_solver_identity(executable: str, version: Optional[Version]) -> Tuple[str, SolverIdentity]:
    """Keep the invocation path for wrapper dispatch and the resolved target for byte verification."""
    selected = shutil.which(executable)
    if selected is None:
        raise FasterCapError(f"FasterCap executable '{executable}' was not found or is not executable")
    path = Path(selected).resolve()
    identity = host_solver_identity(FASTERCAP_BACKEND_NAME, str(version) if version is not None else '',
                                    path, sha256_file(path))
    return selected, identity


@dataclass(frozen=True)
class _PreparedLayout:
    # Protobufs are mutable even on a frozen dataclass. Keep the small evidence
    # records as immutable bytes and give each operation its own messages.
    cell_name: str
    root: Path
    invocation: str
    _solver: bytes
    _scene: bytes
    _deck: Tuple[bytes, ...]
    _extraction_inputs: bytes
    conductor_ids: Tuple[str, ...]
    _conductors: Tuple[bytes, ...]  # in the order of conductor_ids
    arguments: Tuple[str, ...]
    num_threads: int
    cwd: Path
    log: Path
    report: Optional[Path]

    @property
    def scene(self) -> ArtifactReference:
        from kpex_protobuf.kpex.result.artifact_pb2 import ArtifactReference
        return ArtifactReference.FromString(self._scene)

    @property
    def conductors(self) -> Tuple[SolverConductor, ...]:
        from kpex_protobuf.kpex.result.solver_conductor_pb2 import SolverConductor
        return tuple(SolverConductor.FromString(item) for item in self._conductors)

    @property
    def extraction_inputs(self) -> ExtractionInputProvenance:
        from kpex_protobuf.kpex.result.pex_result_pb2 import ExtractionInputProvenance
        return ExtractionInputProvenance.FromString(self._extraction_inputs)

    @property
    def inputs(self) -> SolverInputs:
        from kpex_protobuf.kpex.result.artifact_pb2 import ArtifactReference
        from kpex_protobuf.kpex.result.solver_execution_pb2 import SolverIdentity
        from ..common.solver_runner import SolverInputs
        return SolverInputs(self.root, SolverIdentity.FromString(self._solver),
                            tuple(ArtifactReference.FromString(item) for item in self._deck), self.invocation)

    def launch(self) -> _CompletedLayout:
        from .fastercap_runner import _run_fastercap_command

        verify_artifacts(self.root, [self.scene])
        if self.report is not None and os.path.lexists(self.report):
            raise FasterCapError(f"Numerical report already exists: {self.report}")
        with _run_fastercap_command(
                self.arguments, str(self.log), report_path=str(self.report) if self.report is not None else None,
                inputs=self.inputs, env={**os.environ, **self.controlled_environment}, cwd=str(self.cwd)) as run:
            report = None
            if self.report is not None:
                path = artifact_path(self.root, self.report.relative_to(self.root).as_posix(), required=False)
                if path.is_file():
                    report = artifact_reference(path, self.root).SerializeToString(deterministic=True)
            return _CompletedLayout(self, run, report)

    @property
    def controlled_environment(self) -> Mapping[str, str]:
        return {'OMP_NUM_THREADS': str(self.num_threads)}


def _invocation_uses_link(invocation: Path, entry: os.stat_result) -> bool:
    """Follow the selected executable one link at a time, including directory aliases."""
    if not stat.S_ISLNK(entry.st_mode):
        return False
    # Check that the full path still resolves after the version probe before tracing its links.
    invocation.stat()
    pending = list(reversed(invocation.absolute().parts))
    current = Path()
    while pending:
        current /= pending.pop()
        component = current.lstat()
        if stat.S_ISLNK(component.st_mode):
            if os.path.samestat(entry, component):
                return True
            pending.extend(reversed(current.readlink().parts))
            current = current.parent
    return False


def _layout_input(path: str, root: Path) -> ArtifactReference:
    source = Path(path)
    absolute = Path(os.path.abspath(path))
    if '..' in source.parts:
        # abspath cancels alias/.. lexically. Even hard-linked lists can
        # refer to different panels by names relative to their directories.
        try:
            if not source.parent.samefile(absolute.parent):
                raise ArtifactError(f"Ambiguous FasterCap input path '{source}'")
        except OSError as exc:
            raise ArtifactError(f"Cannot verify FasterCap input path '{source}': {exc}") from exc
    return artifact_reference(absolute, root)


def _prepare_layout(*, root: Path, cell_name: str, deck: FasterCapDeck, scene_path: str,
                    conductors: Sequence[SolverConductor], extraction_inputs: ExtractionInputProvenance,
                    executable: str, log_path: str, report_path: Optional[str], num_threads: int,
                    tolerance: float, d_coeff: float, ooc_condition: Optional[int], auto_preconditioner: bool,
                    galerkin_scheme: bool, jacobi_preconditioner: bool) -> _PreparedLayout:
    """
    Bind the exported deck, its conductor order and what the conductors are before probing the solver.

    :param conductors: what the conductors of the deck are, in any order,
                       as the scene at scene_path defines them
    :param extraction_inputs: the layout, LVS database and technology that the deck derives from
    """
    from ..tool_version_constraints import Tool
    from .fastercap_runner import _supports_numerical_report, fastercap_arguments

    root = Path(os.path.abspath(root))
    cwd = Path.cwd()
    log = Path(os.path.abspath(log_path))
    if not log.is_relative_to(root):
        raise ArtifactError(f"Artifact '{log}' is not below '{root}'")
    scene = _layout_input(scene_path, root)
    list_file, conductor_ids = deck.list_file, tuple(deck.conductor_ids)
    conductors = _in_order(conductors, conductor_ids)
    deck_files = tuple(_layout_input(path, root) for path in deck.paths)
    if '..' in Path(list_file).parts:
        # Invoke the verified name, independent of any traversed links.
        list_file = str(root / deck_files[0].path)
    invocation, solver = fastercap_solver_identity(executable, None)
    version = Tool.FASTERCAP.detect_version(executable)
    if version is not None:
        solver.version = str(version)
    report = None
    if _supports_numerical_report(version):
        if report_path is None:
            raise FasterCapError('Missing path for the requested numerical report')
        report = Path(os.path.abspath(report_path))
        if not report.is_relative_to(root) or report == log:
            raise FasterCapError(f"Invalid numerical report path '{report}'")
        # Replace an earlier report, never the executable, its invocation alias or an input.
        # Compare directory entries, so a stale symlink is unlinked without following it.
        if os.path.lexists(report):
            entry = report.lstat()
            protected = [Path(invocation), Path(solver.executable_path), root / scene.path,
                         *(root / item.path for item in deck_files)]
            if (any(os.path.samestat(entry, path.lstat()) for path in protected)
                    or _invocation_uses_link(Path(invocation), entry)):
                raise FasterCapError(f"Numerical report would replace a solver input or executable: {report}")
            report.unlink()
    arguments = fastercap_arguments(
        executable, list_file, log_path, tolerance, d_coeff, ooc_condition, auto_preconditioner,
        galerkin_scheme, jacobi_preconditioner, report_path=str(report) if report is not None else None)
    return _PreparedLayout(
        cell_name=cell_name, root=root, invocation=invocation, _solver=solver.SerializeToString(deterministic=True),
        _scene=scene.SerializeToString(deterministic=True),
        _deck=tuple(item.SerializeToString(deterministic=True) for item in deck_files),
        _extraction_inputs=extraction_inputs.SerializeToString(deterministic=True),
        conductor_ids=conductor_ids,
        _conductors=tuple(conductor.SerializeToString(deterministic=True) for conductor in conductors),
        arguments=tuple(arguments), num_threads=num_threads, cwd=cwd, log=log, report=report)


@dataclass(frozen=True)
class _CompletedLayout:
    """The launch owns its preparation and evidence. Collection never needs the executable."""

    prepared: _PreparedLayout
    run: SolverRunResult
    _report: Optional[bytes]

    @property
    def report(self) -> Optional[ArtifactReference]:
        from kpex_protobuf.kpex.result.artifact_pb2 import ArtifactReference
        return ArtifactReference.FromString(self._report) if self._report is not None else None

    def collect(self, netlist_aggregation: Callable[[Sequence[str]], CapacitanceTransformation]) -> PEXResult:
        """
        :param netlist_aggregation: of the conductors of the deck, in the order of the native matrix,
                                    into the nets of the netlist
        """
        from ..common.capacitance_transformation import netlist_matrix
        case = self.prepared
        inputs, output = case.inputs, self.report
        root = case.root
        if self.run.returncode != 0 or self.run.arguments != case.arguments:
            raise FasterCapError('Expected a successful execution of the prepared FasterCap command')
        if self.run.log is None:
            raise FasterCapError(f"No captured solver log for '{case.log}'")
        if case.report is not None and output is None:
            raise FasterCapError(f"Missing requested numerical report '{case.report}'")
        if output is not None and root / output.path != case.report:
            raise FasterCapError('Numerical report does not match the prepared FasterCap output')
        try:
            log = self.run.log.reference(case.log, root)
        except OSError as exc:
            raise ArtifactError(f"Cannot verify captured solver log '{case.log}': {exc}") from exc
        result = _layout_evidence(
            cell_name=case.cell_name, scene=case.scene, inputs=inputs, sources=_FasterCapSources(log, output),
            run=self.run, controlled_environment=case.controlled_environment)
        result.inputs.CopyFrom(case.extraction_inputs)
        field = result.top_cell_extraction_result.c_result.field_solver_result
        native = field.native_matrix
        native.CopyFrom(_collect_layout_matrix(root, field, case.conductor_ids))
        field.conductors.extend(_in_order(case.conductors, native.conductor_ids))
        field.netlist_matrix.CopyFrom(netlist_matrix(native, netlist_aggregation(native.conductor_ids)))
        return result


def fastercap_extraction_result(*,
                                cell_name: str,
                                scene: ArtifactReference,
                                inputs: SolverInputs,
                                sources: _FasterCapSources,
                                run: SolverRunResult,
                                controlled_environment: Mapping[str, str],
                                native_matrix: MaxwellCapacitanceMatrix,
                                conductors: Sequence[SolverConductor],
                                netlist_aggregation: CapacitanceTransformation,
                                extraction_inputs: ExtractionInputProvenance) -> PEXResult:
    """
    :param scene: the physical scene that the solver input was exported from
    :param inputs: the files of the solver input, the primary input first
    :param sources: the verified console log and, when requested, numerical report
    :param run: of a successful run
    :param native_matrix: as collected from the report, or else the log
    :param conductors: what the conductors of the matrix are, in any order
    :param netlist_aggregation: of the conductors of the matrix, in its order, into the nets of the netlist
    :param extraction_inputs: the layout, LVS database and technology that the solver input derives from
    """
    from ..common.capacitance_transformation import netlist_matrix
    verify_artifacts(inputs.root, [scene, *inputs.artifacts])
    result = _layout_evidence(cell_name=cell_name, scene=scene, inputs=inputs, sources=sources,
                              run=run, controlled_environment=controlled_environment)
    result.inputs.CopyFrom(extraction_inputs)
    field = result.top_cell_extraction_result.c_result.field_solver_result
    field.native_matrix.CopyFrom(native_matrix)
    field.conductors.extend(_in_order(conductors, native_matrix.conductor_ids))
    field.netlist_matrix.CopyFrom(netlist_matrix(native_matrix, netlist_aggregation))
    return result


def _in_order(conductors: Sequence[SolverConductor], conductor_ids: Sequence[str]) -> Tuple[SolverConductor, ...]:
    """
    :return: the conductors, one for each of conductor_ids, in their order
    """
    by_id = {conductor.conductor_id: conductor for conductor in conductors}
    if len(by_id) != len(conductors) or by_id.keys() != set(conductor_ids):
        mapped = sorted(conductor.conductor_id for conductor in conductors)
        raise FasterCapError(f'The conductor map has the conductors {mapped}, '
                             f'the FasterCap input {sorted(conductor_ids)}')
    return tuple(by_id[conductor_id] for conductor_id in conductor_ids)


def _layout_evidence(*, cell_name: str, scene: ArtifactReference, inputs: SolverInputs, sources: _FasterCapSources,
                     run: SolverRunResult, controlled_environment: Mapping[str, str]) -> PEXResult:
    from kpex_protobuf.kpex.result.pex_result_pb2 import PEXResult
    from kpex_protobuf.kpex.result.solver_execution_pb2 import SolverArtifactRole, SolverExecution

    result = PEXResult(schema_version=PEX_RESULT_SCHEMA_VERSION, kpex_version=__version__)
    result.top_cell_extraction_result.cell_name = cell_name
    capacitance = result.top_cell_extraction_result.c_result.field_solver_result
    capacitance.solver.CopyFrom(inputs.solver)
    execution = capacitance.execution
    execution.status = SolverExecution.SUCCEEDED
    execution.arguments.extend(run.arguments)
    if run.returncode is not None:
        execution.return_code = run.returncode
    execution.duration_seconds = run.duration_seconds
    execution.controlled_environment.update(controlled_environment)
    capacitance.scene.CopyFrom(scene)
    capacitance.inputs.extend(inputs.artifacts)
    capacitance.log.CopyFrom(sources.log)
    capacitance.source_artifacts.extend(sources.artifacts)
    if sources.report is not None:
        capacitance.outputs.add(artifact=sources.report, role=SolverArtifactRole.NUMERICAL_REPORT)
    capacitance.derivation = CAPACITANCE_DERIVATION
    return result


def _collect_layout_matrix(root: Path, field: FieldSolverCapacitanceResult,
                           conductor_ids: Collection[str]) -> MaxwellCapacitanceMatrix:
    """Collect live or relocated FasterCap evidence with independent conductor IDs from the deck."""
    from kpex_protobuf.kpex.result.solver_execution_pb2 import SolverArtifactRole

    if field.solver.name != FASTERCAP_BACKEND_NAME or field.derivation != CAPACITANCE_DERIVATION:
        raise FasterCapError('Expected a FasterCap surface-charge result')
    if not field.inputs or not field.HasField('scene'):
        raise FasterCapError('Missing FasterCap input or physical scene')
    if len(field.outputs) > 1 or any(output.role != SolverArtifactRole.NUMERICAL_REPORT for output in field.outputs):
        raise FasterCapError('Expected at most one FasterCap numerical report')
    sources = _FasterCapSources(field.log, field.outputs[0].artifact if field.outputs else None)
    if tuple(field.source_artifacts) != sources.artifacts:
        raise FasterCapError('The native matrix sources differ from the recorded FasterCap outputs')
    native = sources.collect(root, field.execution, field.solver, field.inputs[0].path, conductor_ids)
    verify_artifacts(root, [field.scene, *field.inputs])
    if field.HasField('native_matrix') and field.native_matrix.SerializeToString() != native.SerializeToString():
        raise FasterCapError('Saved native matrix differs from the FasterCap output')
    return native
