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

"""Bounded execution with durable checkpoints and protobuf provenance."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
import threading
from typing import List, Optional, Tuple

from ..common.artifacts import (artifact_path, artifact_reference as reference, copy_artifact,
                                read_message, validate_output_directory, write_message)
from .validation import CalibrationError
from ..common.field_solver import SolveOptions
from ..common.field_solver_run import execute_run_case, prepare_run_case
from .backend import calibration_backend
from ..plugin.field_solver_registry import FASTERCAP_BACKEND_NAME
from .prepared_input import PreparedInput, read_preparation, validated_scenes
from ..version import __version__
from kpex_protobuf.kpex.calibration.solving_pb2 import CalibrationRunManifest, CalibrationRunCompletion
from kpex_protobuf.kpex.result.solver_run_pb2 import SolverRunCheckpoint
from kpex_protobuf.kpex.result.solver_execution_pb2 import SolverExecution


@dataclass(frozen=True)
class CalibrationSolveResult:
    manifest_path: Path
    collection_path: Path
    written_paths: Tuple[Path, ...]
    successful_cases: int
    failed_cases: int


def snapshot_preparation(prepared: PreparedInput, target: Path) -> List[Path]:
    paths = []
    for item in prepared.manifest.artifacts:
        paths.append(copy_artifact(artifact_path(prepared.path.parent, item.path), target / item.path, item.sha256))
    paths.append(copy_artifact(prepared.path, target / 'manifest.json', prepared.sha256))
    return paths

def solve_calibration(prepared_path: Path, output_dir: Path, *, executable: Optional[str] = None,
                      options: Optional[SolveOptions] = None, solver_name: str = FASTERCAP_BACKEND_NAME,
                      cancel_event: Optional[threading.Event] = None) -> CalibrationSolveResult:
    """Run and collect raw results. Existing outputs are never reused or overwritten."""
    from .collect import collect_calibration

    backend = calibration_backend(solver_name)
    options = backend.default_options() if options is None else options
    if not isinstance(options, SolveOptions):
        raise CalibrationError('options must be SolveOptions')
    executable = backend.default_executable() if executable is None else executable
    if not isinstance(executable, str) or not executable.strip():
        raise CalibrationError('executable must be a nonempty solver program name or path')
    saved_options = backend.options_message(options)
    validate_output_directory(output_dir)
    prepared = read_preparation(prepared_path)
    scenes = validated_scenes(prepared)
    solver = backend.solver_identity(executable)
    output = output_dir.absolute()
    cancelled = threading.Event() if cancel_event is None else cancel_event
    try:
        output.mkdir()
        written = snapshot_preparation(prepared, output / 'preparation')
        manifest = CalibrationRunManifest(schema_version=1, kpex_version=__version__, solver=solver,
                                          options=saved_options,
                                          preparation=reference(output / 'preparation/manifest.json', output))
        jobs = []
        for record, scene in zip(prepared.manifest.cases, scenes):
            (output / 'cases' / record.id).mkdir(parents=True)
            case = manifest.cases.add(case_id=record.id,
                                      checkpoint_path=f'cases/{record.id}/checkpoint.pb.json',
                                      log_path=f'cases/{record.id}/solver.log')
            checkpoint = SolverRunCheckpoint(schema_version=1, case_id=record.id)
            checkpoint.execution.status = SolverExecution.NOT_STARTED
            try:
                prepare_run_case(backend, scene, output, case, options, solver)
                measured = {*record.measurement.conductor_order, record.measurement.reference.profile}
                prepared = set(case.conductor_ids)
                if prepared != measured:
                    raise CalibrationError(f'Prepared conductors differ from the measured signals and reference: '
                                           f'missing {sorted(measured - prepared)}, '
                                           f'unexpected {sorted(prepared - measured)}')
                jobs.append(case)
            except Exception as exc:
                checkpoint.execution.status = SolverExecution.FAILED
                checkpoint.execution.diagnostic = f"Export of case '{record.id}' failed: {exc}"
            written.extend(output / item.path for item in case.inputs)
            written.append(write_message(output / case.checkpoint_path, checkpoint))
        manifest_path = write_message(output / 'manifest.json', manifest)
        written.append(manifest_path)
        pool = ThreadPoolExecutor(max_workers=options.jobs)
        interrupted = False
        try:
            futures = [pool.submit(execute_run_case, case, solver, output, options, backend, cancelled)
                       for case in jobs]
            for future in as_completed(futures):
                future.result()
        except KeyboardInterrupt:
            interrupted = True
            cancelled.set()
        finally:
            # Let queued jobs write CANCELLED checkpoints and reap all running children.
            pool.shutdown(wait=True)
        if interrupted or cancelled.is_set():
            raise CalibrationError(f'Calibration interrupted; saved runs can be collected from {manifest_path}')
        completion = CalibrationRunCompletion(schema_version=1, manifest=reference(manifest_path, output))
        completion.checkpoints.extend(reference(output / case.checkpoint_path, output) for case in manifest.cases)
        written.append(write_message(output / 'completed.pb.json', completion))
        for case in manifest.cases:
            checkpoint = read_message(output / case.checkpoint_path, SolverRunCheckpoint())
            if checkpoint.HasField('log'):
                written.append(output / checkpoint.log.path)
            written.extend(output / item.artifact.path for item in checkpoint.outputs)
        collected = collect_calibration(manifest_path, output / 'collection')
        written.extend(collected.written_paths)
        return CalibrationSolveResult(manifest_path, collected.manifest_path, tuple(written),
                                      collected.successful_cases, collected.failed_cases)
    except CalibrationError:
        raise
    except OSError as exc:
        raise CalibrationError(f"Cannot write calibration solve '{output}'; evidence was retained: {exc}") from exc
