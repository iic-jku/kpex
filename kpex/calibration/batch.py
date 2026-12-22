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

"""Supervise one isolated calibration batch operation in a private Docker container."""

import argparse
from enum import StrEnum
from pathlib import Path
import re
import sys
from typing import Final
from uuid import uuid4

from ..common.artifacts import ArtifactError, read_message
from .batch_guard import run_guarded
from ..common.field_solver import FieldSolverError, SolveOptions
from ..common.memory_limits import DEFAULT_MEMORY_LIMIT_BYTES
from .validation import CalibrationError, validate_identifier
from kpex_protobuf.kpex.calibration.workflow_pb2 import CalibrationWorkflowRun, CalibrationWorkflowSpecification

_NON_SOLVE_TIMEOUT_SECONDS: Final[int] = 1200
_PREPARATION_AND_COLLECTION_SECONDS: Final[int] = 300


class BatchOperation(StrEnum):
    PREFLIGHT = 'preflight'
    SOLVE = 'solve'
    ANALYZE = 'analyze'


def task_name(case_number: int, run_number: int) -> str:
    return f'c{case_number:04d}-r{run_number:02d}'


def task_run(workflow: CalibrationWorkflowSpecification, name: str) -> CalibrationWorkflowRun:
    # Resolve the same one-based indices as plan() without loading the
    # mesher, solver backend or numerical libraries into the supervisor.
    cases, runs = len(workflow.cases), len(workflow.runs)
    if not cases or not runs:
        raise CalibrationError('Cannot select a task without workflow cases and runs')
    match = re.fullmatch(r'c([0-9]{4})-r([0-9]{2})', name)
    if match:
        case, run = map(int, match.groups())
        if 1 <= case <= cases and 1 <= run <= runs:
            return workflow.runs[run - 1]
    raise CalibrationError(f'Unknown task {name!r}, valid tasks range from {task_name(1, 1)} '
                           f'to {task_name(cases, runs)}')


def dispatch(workflow: Path, output: Path, image: str, operation: BatchOperation, task: str) -> int:
    if operation == BatchOperation.SOLVE:
        validate_identifier(task, 'Task')
        run = task_run(read_message(workflow, CalibrationWorkflowSpecification()), task)
        options = SolveOptions(solver_timeout_seconds=run.options.solver_timeout_seconds)
        options.check_local_wait()
        timeout = options.solver_timeout_seconds + _PREPARATION_AND_COLLECTION_SECONDS
    elif operation in (BatchOperation.PREFLIGHT, BatchOperation.ANALYZE):
        if task:
            raise CalibrationError('Only solve accepts a task')
        timeout = _NON_SOLVE_TIMEOUT_SECONDS
    else:
        raise NotImplementedError(f'Batch dispatch for {operation!r}')
    name = task or operation
    attempt = output / 'attempts' / f'{name}-{uuid4().hex}'
    completed = output / 'evidence' / 'completed' / task
    if task and completed.exists():
        raise CalibrationError(f'{task} already completed, rerun preflight')
    command = [sys.executable, '-m', 'kpex.calibration.batch_workflow', str(workflow),
               str(output / 'evidence'), image, str(attempt), operation, task]
    status = run_guarded(command, attempt, maximum_bytes=DEFAULT_MEMORY_LIMIT_BYTES, timeout_seconds=timeout)
    if status:
        print(f'{name} stopped, see {attempt}', file=sys.stderr)
        for path in (attempt / 'resources.txt', attempt / 'worker.log'):
            if path.exists():
                with path.open('rb') as stream:
                    stream.seek(max(0, path.stat().st_size - 2048))
                    print(stream.read().decode('utf-8', errors='replace'), file=sys.stderr)
    elif operation == BatchOperation.SOLVE:
        # The guard's final sample and exit status are part of success. Keep
        # interrupted attempts separate even if a collection already exists.
        attempt.rename(completed)
    else:
        print((attempt / 'worker.log').read_text(encoding='utf-8', errors='replace'), end='')
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('workflow', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('image')
    parser.add_argument('operation', type=BatchOperation, choices=list(BatchOperation))
    parser.add_argument('task', nargs='?', default='')
    args = parser.parse_args()
    try:
        sys.exit(dispatch(**vars(args)))
    except (OSError, CalibrationError, FieldSolverError, ArtifactError) as exc:
        parser.exit(2, f'{exc}\n')


if __name__ == '__main__':
    main()
