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

from pathlib import Path
import shutil
from typing import Mapping, Optional, Sequence, TYPE_CHECKING

from .fastercap_error import FasterCapError
from .result_collection import CAPACITANCE_DERIVATION
from ..common.artifacts import artifact_reference, sha256_file
from ..common.pex_result import PEX_RESULT_SCHEMA_VERSION
from ..common.solver_identity import host_solver_identity
from ..plugin.calibration_registry import FASTERCAP_BACKEND_NAME
from ..version import __version__

if TYPE_CHECKING:
    from packaging.version import Version
    from kpex_protobuf.kpex.result.capacitance_matrix_pb2 import MaxwellCapacitanceMatrix
    from kpex_protobuf.kpex.result.pex_result_pb2 import PEXResult
    from kpex_protobuf.kpex.result.solver_execution_pb2 import SolverIdentity
    from .fastercap_runner import FasterCapRunResult


def fastercap_solver_identity(executable: str, version: Optional[Version]) -> SolverIdentity:
    """
    The FasterCap that ran, hashed after its run

    :param executable: as it was run
    :param version: as detected before the run; None, if it couldn't be, is recorded as ''
    """
    resolved = shutil.which(executable)
    if resolved is None:
        raise FasterCapError(f"FasterCap executable '{executable}' was not found or is not executable")
    path = Path(resolved).resolve()
    return host_solver_identity(FASTERCAP_BACKEND_NAME, str(version) if version is not None else '',
                                path, sha256_file(path))


def fastercap_extraction_result(*,
                                cell_name: str,
                                root: Path,
                                scene: Path,
                                inputs: Sequence[Path],
                                log: Path,
                                report: Optional[Path],
                                run: FasterCapRunResult,
                                solver: SolverIdentity,
                                controlled_environment: Mapping[str, str],
                                native_matrix: MaxwellCapacitanceMatrix) -> PEXResult:
    """
    :param root: the directory of the saved result, which all files must be below
    :param scene: the physical scene that the solver input was exported from
    :param inputs: the files of the solver input, the primary input first
    :param report: the numerical report, None for a run with a log only
    :param run: of a successful run
    :param native_matrix: as collected from the report, or else the log
    """
    from kpex_protobuf.kpex.result.pex_result_pb2 import PEXResult
    from kpex_protobuf.kpex.result.solver_execution_pb2 import SolverArtifactRole, SolverExecution

    result = PEXResult(schema_version=PEX_RESULT_SCHEMA_VERSION, kpex_version=__version__)
    result.top_cell_extraction_result.cell_name = cell_name
    capacitance = result.top_cell_extraction_result.c_result.field_solver_result
    capacitance.solver.CopyFrom(solver)
    execution = capacitance.execution
    execution.status = SolverExecution.SUCCEEDED
    execution.arguments.extend(run.arguments)
    if run.returncode is not None:
        execution.return_code = run.returncode
    execution.duration_seconds = run.duration_seconds
    execution.controlled_environment.update(controlled_environment)
    capacitance.scene.CopyFrom(artifact_reference(scene, root))
    capacitance.inputs.extend(artifact_reference(path, root) for path in inputs)
    capacitance.log.CopyFrom(artifact_reference(log, root))
    capacitance.source_artifacts.append(capacitance.log)
    if report is not None:
        output = capacitance.outputs.add(artifact=artifact_reference(report, root),
                                         role=SolverArtifactRole.NUMERICAL_REPORT)
        capacitance.source_artifacts.append(output.artifact)
    capacitance.derivation = CAPACITANCE_DERIVATION
    capacitance.native_matrix.CopyFrom(native_matrix)
    return result
