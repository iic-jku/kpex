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

"""Execute one workflow operation under the batch supervisor."""

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from typing import Dict, List, Tuple

from ..common.artifacts import (ArtifactError, artifact_path, is_sha256_digest, read_message, serialize_message,
                                sha256_file, write_message)
from ..common.memory_limits import ResourceLimitError, check_memory_limit
from .backend import calibration_backend
from .batch import BatchOperation, task_name, task_run
from .make_workflow import bind_inputs
from .makefile import fit_command, fit_coordinates, validate_workflow
from .patterns import validate_patterns
from .qualification import _validated_study
from .qualification_evidence import read_collection
from .validation import CalibrationError
from ..pdk_config import PDK
from ..pex25d.diagnostics import ExitCode
from ..tech_info import TechInfo
from kpex_protobuf.kpex.calibration.patterns_pb2 import PatternSetSpecification
from kpex_protobuf.kpex.calibration.qualification_pb2 import CalibrationQualificationStudy, CalibrationRefinementAxis
from kpex_protobuf.kpex.calibration.workflow_pb2 import CalibrationWorkflowRun, CalibrationWorkflowSpecification
from kpex_protobuf.kpex.result.solver_run_pb2 import SolverRunCaseResult


@dataclass(frozen=True)
class Task:
    name: str
    case_id: str
    run: CalibrationWorkflowRun

    @property
    def collection(self) -> str:
        return f'completed/{self.name}/collection/collection.pb.json'

    def patterns(self, workflow: CalibrationWorkflowSpecification) -> PatternSetSpecification:
        selection = PatternSetSpecification()
        selection.CopyFrom(workflow.patterns)
        selection.domain_margin_um = self.run.domain_margin_um
        pattern = next(item for item in workflow.patterns.patterns if item.id == self.case_id)
        del selection.patterns[:]
        selection.patterns.append(pattern)
        for bindings, identifiers in ((selection.targets, pattern.target_ids),
                                      (selection.fixed_inputs, pattern.fixed_input_ids)):
            for index in reversed(range(len(bindings))):
                if bindings[index].id not in identifiers:
                    del bindings[index]
        return selection


def plan(workflow: CalibrationWorkflowSpecification) -> Tuple[CalibrationQualificationStudy, Dict[str, Task]]:
    """Split named runs into independent collections while retaining the original refinement order."""
    validate_workflow(workflow)
    study = CalibrationQualificationStudy(schema_version=1, tolerance=workflow.tolerance, cases=workflow.cases)
    tasks = {}
    for case_number, case in enumerate(study.cases, 1):
        ids = {}
        for run_number, run in enumerate(workflow.runs, 1):
            name = task_name(case_number, run_number)
            task = Task(name, case.case_id, run)
            tasks[name] = task
            ids[run.id] = name
            study.collections.add(id=name).collection.path = task.collection
        case.reference_collection_id = ids[case.reference_collection_id]
        for refinement in case.refinements:
            refinement.collection_ids[:] = [ids[name] for name in refinement.collection_ids]
    _validated_study(study)
    return study, tasks


def _schedule(study: CalibrationQualificationStudy) -> List[str]:
    # The reference may be declared first. Start each geometry with its
    # coarsest mesh and share the reference across all refinement series.
    order = []
    for case in study.cases:
        series = sorted(case.refinements, key=lambda refinement: refinement.axis not in (
            CalibrationRefinementAxis.INITIAL_MESH_MAX_AREA, CalibrationRefinementAxis.INITIAL_MESH_SIZE))
        order.extend(name for item in series for name in item.collection_ids)
    return list(dict.fromkeys([*order, *(item.id for item in study.collections)]))


def _verify(evidence: Path, study: CalibrationQualificationStudy, tasks: Dict[str, Task],
            workflow: CalibrationWorkflowSpecification) -> List[str]:
    pending = []
    for item in study.collections:
        task = tasks[item.id]
        directory = evidence / 'completed' / item.id
        if not directory.exists() and not directory.is_symlink():
            pending.append(item.id)
            continue
        path = artifact_path(evidence, task.collection)
        digest = sha256_file(path)
        stamp = artifact_path(evidence, f'completed/{item.id}/success.sha256')
        if stamp.read_text(encoding='ascii') != f'{digest}  {task.collection}\n':
            raise CalibrationError(f'Saved collection changed for {item.id}')
        run = read_collection(path, digest)
        # Two domain margins can have identical solver controls. Bind the
        # exact pattern source as well, including roles and fixed inputs.
        expected = hashlib.sha256(serialize_message(task.patterns(workflow))).hexdigest()
        if (run.preparation.source_specification_sha256 != expected
                or not run.collection.execution_complete or len(run.collection.cases) != 1
                or run.collection.cases[0].case_id != task.case_id
                or run.collection.cases[0].status != SolverRunCaseResult.COLLECTED
                or run.manifest.options != task.run.options):
            raise CalibrationError(f'Unexpected execution for {item.id}')
        item.collection.sha256 = digest
    return pending


def _solve(workflow: CalibrationWorkflowSpecification, task: Task, attempt: Path):
    from .prepare import prepare_calibration
    from .solve import solve_calibration
    patterns = task.patterns(workflow)
    spec = validate_patterns(patterns, serialize_message(patterns))
    pdk = PDK.from_string(workflow.pdk)
    tech = TechInfo.from_catalog(pdk.config.tech_catalog_path, dielectric_filter=None,
                                 scenario_id='nominal', expected_technology=str(pdk))
    prepared = prepare_calibration(tech, spec, attempt / 'prepared')
    backend = calibration_backend(workflow.solver)
    options = backend.options_from_message(task.run.options)
    result = solve_calibration(prepared.manifest_path, attempt / 'run', solver_name=workflow.solver, options=options)
    if result.failed_cases or result.successful_cases != 1:
        raise CalibrationError(f'Failed to collect {task.case_id} at {task.run.id}')
    # A collection includes its preparation, native files and checkpoints.
    # Discard only the redundant working copies of this successful solve.
    result.collection_path.parent.rename(attempt / 'collection')
    digest = sha256_file(attempt / 'collection' / 'collection.pb.json')
    (attempt / 'success.sha256').write_text(f'{digest}  {task.collection}\n', encoding='ascii')
    shutil.rmtree(attempt / 'prepared')
    shutil.rmtree(attempt / 'run')


def _analyze(workflow: CalibrationWorkflowSpecification, study: CalibrationQualificationStudy, evidence: Path,
             attempt: Path) -> int:
    path = write_message(evidence / 'study.pb.json', study, replace=True)
    qualify = attempt / 'qualification'
    common = [sys.executable, '-m', 'kpex', 'calibrate']
    for command in (['qualify', '--study', path, '--out-dir', qualify],
                    [fit_command(workflow.fit), '--study', path, '--qualification', qualify / 'qualification.pb.json',
                     '--residual-budget-f', str(workflow.fit.residual_budget_f), *fit_coordinates(workflow.fit),
                     '--out-dir', attempt / 'fit']):
        result = subprocess.run([*common, *command])
        if result.returncode:
            if result.returncode == ExitCode.DIAGNOSTIC_ERRORS:
                print(f'{command[0]} reported diagnostics. Review the report before using the results.')
            return result.returncode
    return 0


def execute(source: Path, evidence: Path, image: str, attempt: Path, operation: BatchOperation, name: str) -> int:
    if not image.startswith('sha256:') or not is_sha256_digest(image[7:]):
        raise CalibrationError('Expected immutable Docker image ID')
    workflow = read_message(source, CalibrationWorkflowSpecification())
    study, tasks = plan(workflow)
    if operation == BatchOperation.SOLVE:
        task_run(workflow, name)
    elif name:
        raise CalibrationError('Only solve accepts a task')
    check_memory_limit(maximum_bytes=workflow.memory_limit_bytes, monitor_swap=True)
    settings = [image, platform.machine(), platform.release()]
    bind_inputs(evidence, [source], settings)
    snapshot = evidence / 'inputs' / '0' / source.name
    if read_message(snapshot, CalibrationWorkflowSpecification()) != workflow:
        raise CalibrationError('Saved workflow differs from the requested workflow')
    if operation == BatchOperation.SOLVE:
        _solve(workflow, tasks[name], attempt)
        return 0
    pending = _verify(evidence, study, tasks, workflow)
    if operation == BatchOperation.PREFLIGHT:
        backend = calibration_backend(workflow.solver)
        identity = backend.solver_identity(backend.default_executable())
        print(f'{image} {platform.machine()} {platform.release()}')
        print(f'{identity.name} {identity.version} {identity.executable_sha256}')
        print(f'{len(tasks) - len(pending)}/{len(tasks)} completed')
        (evidence / 'completed').mkdir(exist_ok=True)
        remaining = set(pending)
        for task in _schedule(study):
            if task in remaining:
                print(f'Pending {task} {tasks[task].case_id} {tasks[task].run.id}')
        return 0
    if operation == BatchOperation.ANALYZE:
        if pending:
            raise CalibrationError(f'{len(pending)} tasks still pending')
        return _analyze(workflow, study, evidence, attempt)
    raise NotImplementedError(operation)


if __name__ == '__main__':
    if os.getppid() != 1 or len(sys.argv) != 7:
        sys.exit('Run this worker through the batch supervisor')
    try:
        operation = BatchOperation(sys.argv[5])
    except ValueError:
        sys.exit(f'Unknown operation {sys.argv[5]!r}, expected one of {", ".join(BatchOperation)}')
    try:
        sys.exit(execute(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]), operation, sys.argv[6]))
    except (OSError, CalibrationError, ArtifactError, ResourceLimitError) as exc:
        sys.exit(str(exc))
