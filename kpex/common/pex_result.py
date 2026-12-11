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

"""
Read a saved extraction result and check it against its contract and the exact bytes
it derives from, without KLayout or a solver. Values are never repaired.
"""

from __future__ import annotations

from pathlib import Path
from typing import Collection, Final, Optional, TYPE_CHECKING

from .artifacts import ArtifactError, ProtobufEncoding, read_message, verify_artifacts

if TYPE_CHECKING:
    from kpex_protobuf.kpex.result.pex_result_pb2 import FieldSolverCapacitanceResult, PEXResult

PEX_RESULT_SCHEMA_VERSION: Final[int] = 1

# The JSON of a matrix of 1,400 conductors has 60 to 75 MiB, so this is enough for about 2,500
MAX_PEX_RESULT_JSON_BYTES: Final[int] = 256 * 1024 * 1024
# The largest message that protobuf serializes
MAX_PEX_RESULT_BINARY_BYTES: Final[int] = 2 ** 31 - 1


def pex_result_max_bytes(encoding: ProtobufEncoding) -> int:
    match encoding:
        case ProtobufEncoding.JSON:
            return MAX_PEX_RESULT_JSON_BYTES
        case ProtobufEncoding.BINARY:
            return MAX_PEX_RESULT_BINARY_BYTES
        case _:
            raise NotImplementedError(f"Size limit of extraction results in protobuf encoding {encoding!r}")


def read_pex_result(path: Path, *, conductor_ids: Optional[Collection[str]] = None) -> PEXResult:
    """
    :param path: of the result, whose suffix names its encoding;
                 the paths of its artifacts are relative to its directory
    :param conductor_ids: those of the solver input that the matrix must have, exactly, if known
    :raise ArtifactError: for a result that is unreadable or violates its contract,
                          or an artifact that is unsafe, missing or changed
    """
    from kpex_protobuf.kpex.result.pex_result_pb2 import PEXResult
    encoding = ProtobufEncoding.of_path(path)
    result = read_message(path, PEXResult(), max_bytes=pex_result_max_bytes(encoding), encoding=encoding)
    try:
        capacitance = _validated_field_solver_result(result, conductor_ids)
    except ValueError as exc:
        raise ArtifactError(f"Invalid extraction result '{path}': {exc}") from exc
    try:
        verify_artifacts(path.parent, [capacitance.scene, *capacitance.inputs, capacitance.log,
                                       *(output.artifact for output in capacitance.outputs)])
    except ArtifactError as exc:
        raise ArtifactError(f"Invalid extraction result '{path}': {exc}") from exc
    return result


def _validated_field_solver_result(result: PEXResult,
                                   conductor_ids: Optional[Collection[str]]) -> FieldSolverCapacitanceResult:
    from .capacitance_evaluation import SUPPORTED_CAPACITANCE_DERIVATIONS, charge_rows, validate_matrix_metadata
    from kpex_protobuf.kpex.result.capacitance_matrix_pb2 import CapacitanceDerivation, MaxwellCapacitanceMatrix
    from kpex_protobuf.kpex.result.solver_execution_pb2 import SolverArtifactRole, SolverExecution

    if result.schema_version != PEX_RESULT_SCHEMA_VERSION:
        raise ValueError(f'unsupported schema version {result.schema_version}, '
                         f'supported: {PEX_RESULT_SCHEMA_VERSION}')
    c_result = result.top_cell_extraction_result.c_result
    if not c_result.cell_name:
        raise ValueError('the cell name is empty')
    if not c_result.HasField('field_solver_result'):
        raise ValueError('it has no field-solver capacitance result')
    capacitance = c_result.field_solver_result
    if not capacitance.solver.name:
        raise ValueError('the solver has no name')
    execution = capacitance.execution
    if (execution.status != SolverExecution.SUCCEEDED
            or not execution.HasField('return_code') or execution.return_code != 0):
        raise ValueError('the solver run did not succeed with return code 0')
    if capacitance.derivation not in SUPPORTED_CAPACITANCE_DERIVATIONS:
        raise ValueError(f'unsupported capacitance derivation {capacitance.derivation}, supported: '
                         f'{", ".join(sorted(CapacitanceDerivation.Name(value) for value in SUPPORTED_CAPACITANCE_DERIVATIONS))}')

    matrix = capacitance.native_matrix
    validate_matrix_metadata(matrix)
    if matrix.conductor_selection != MaxwellCapacitanceMatrix.ALL_CONDUCTORS:
        raise ValueError('the native matrix must have all conductors of the solver input')
    charge_rows(matrix)
    if len(matrix.native_labels) != len(matrix.conductor_ids):
        raise ValueError('the native matrix needs one native label per conductor')
    if conductor_ids is not None:
        expected, actual = set(conductor_ids), set(matrix.conductor_ids)
        missing, unexpected = sorted(expected - actual), sorted(actual - expected)
        if missing or unexpected:
            raise ValueError(f'the conductors of the native matrix differ from those of the solver input: '
                             f'missing {missing}, unexpected {unexpected}')

    if not capacitance.HasField('scene'):
        raise ValueError('the physical scene is missing')
    if not capacitance.inputs:
        raise ValueError('the solver input is missing')
    if not capacitance.HasField('log'):
        raise ValueError('the solver log is missing')
    for output in capacitance.outputs:
        if (output.role == SolverArtifactRole.ARTIFACT_ROLE_UNSPECIFIED
                or output.role not in SolverArtifactRole.values()):
            raise ValueError(f"the solver output '{output.artifact.path}' has no defined role")
    sources = [capacitance.log, *(output.artifact for output in capacitance.outputs)]
    if not capacitance.source_artifacts:
        raise ValueError('the sources of the native matrix are missing')
    for source in capacitance.source_artifacts:
        if source not in sources:
            raise ValueError(f"the source '{source.path}' of the native matrix is neither the log nor an output")
    if len({source.path for source in capacitance.source_artifacts}) != len(capacitance.source_artifacts):
        raise ValueError('the sources of the native matrix repeat an artifact')
    return capacitance
