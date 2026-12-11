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

import math
from pathlib import Path
from typing import Collection, Dict, Final, Iterable, List, Optional, Set, TYPE_CHECKING

from .artifacts import ArtifactError, ProtobufEncoding, is_sha256_digest, read_message, verify_artifacts, write_message

if TYPE_CHECKING:
    from kpex_protobuf.kpex.r.r_network_pb2 import RNetwork
    from kpex_protobuf.kpex.result.artifact_pb2 import ArtifactReference
    from kpex_protobuf.kpex.result.pex_result_pb2 import (
        AnalyticalCapacitanceResult, FieldSolverCapacitanceResult, PEXResult,
    )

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


def remove_pex_result(stem: str):
    """
    Removes the result of an earlier run in either encoding, so that a failed rerun leaves none.
    Like os.unlink, it never follows a symlink.

    :param stem: the path of the result without the suffix of its encoding
    """
    for encoding in ProtobufEncoding:
        Path(stem + encoding.suffix).unlink(missing_ok=True)


def write_pex_result(path: Path, result: PEXResult) -> Path:
    """
    :param path: of the result, whose suffix names its encoding; an earlier result there is replaced
    :raise ArtifactError: for a result larger than read_pex_result accepts in that encoding, which is not written
    """
    encoding = ProtobufEncoding.of_path(path)
    return write_message(path, result, replace=True, encoding=encoding, max_bytes=pex_result_max_bytes(encoding))


def read_pex_result(path: Path, *, conductor_ids: Optional[Collection[str]] = None) -> PEXResult:
    """
    :param path: of the result, whose suffix names its encoding;
                 the paths of its artifacts are relative to its directory
    :param conductor_ids: those of the solver input that the matrix must have, exactly, if known
                          (of a field-solver result)
    :raise ArtifactError: for a result that is unreadable or violates its contract,
                          or an artifact that is unsafe, missing or changed
    """
    from kpex_protobuf.kpex.result.pex_result_pb2 import PEXResult
    encoding = ProtobufEncoding.of_path(path)
    result = read_message(path, PEXResult(), max_bytes=pex_result_max_bytes(encoding), encoding=encoding)
    try:
        artifacts = _validated_artifacts(result, conductor_ids)
    except ValueError as exc:
        raise ArtifactError(f"Invalid extraction result '{path}': {exc}") from exc
    try:
        verify_artifacts(path.parent, artifacts)
    except ArtifactError as exc:
        raise ArtifactError(f"Invalid extraction result '{path}': {exc}") from exc
    return result


def _validated_artifacts(result: PEXResult, conductor_ids: Optional[Collection[str]]) -> List[ArtifactReference]:
    """
    :return: those that the result derives from, to verify
    """
    if result.schema_version != PEX_RESULT_SCHEMA_VERSION:
        raise ValueError(f'unsupported schema version {result.schema_version}, '
                         f'supported: {PEX_RESULT_SCHEMA_VERSION}')
    cell = result.top_cell_extraction_result
    if not cell.cell_name:
        raise ValueError('the cell name is empty')
    if cell.HasField('rcx25_extraction'):
        if conductor_ids is not None:
            raise ValueError('it is a result of the 2.5D engine, without conductors of a solver input')
        return _validated_rcx25_artifacts(result)
    if not cell.c_result.HasField('field_solver_result'):
        raise ValueError('it has neither a field-solver capacitance result nor a 2.5D extraction')
    capacitance = _validated_field_solver_result(result, conductor_ids)
    return [capacitance.scene, *capacitance.inputs, capacitance.log,
            *(output.artifact for output in capacitance.outputs)]


def _validated_field_solver_result(result: PEXResult,
                                   conductor_ids: Optional[Collection[str]]) -> FieldSolverCapacitanceResult:
    from .capacitance_evaluation import SUPPORTED_CAPACITANCE_DERIVATIONS, charge_rows, validate_matrix_metadata
    from kpex_protobuf.kpex.result.capacitance_matrix_pb2 import CapacitanceDerivation, MaxwellCapacitanceMatrix
    from kpex_protobuf.kpex.result.solver_execution_pb2 import SolverArtifactRole, SolverExecution

    capacitance = result.top_cell_extraction_result.c_result.field_solver_result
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


def _validated_rcx25_artifacts(result: PEXResult) -> List[ArtifactReference]:
    from kpex_protobuf.kpex.result.pex_result_pb2 import RCX25ExtractionSettings as Settings

    cell = result.top_cell_extraction_result
    extraction = cell.rcx25_extraction
    settings = extraction.settings
    for name, value, enum in (('mode', settings.mode, Settings.Mode),
                              ('port-label policy', settings.port_label_policy, Settings.PortLabelPolicy),
                              ('exclusion marker mode', settings.exclusion_marker_mode, Settings.ExclusionMarkerMode)):
        if value == 0 or value not in enum.values():
            raise ValueError(f'unsupported {name} {value}, supported: '
                             f'{", ".join(key for key, number in enum.items() if number != 0)}')
    if not (math.isfinite(settings.side_halo_um) and settings.side_halo_um > 0):
        raise ValueError(f'the side halo must be finite and > 0 µm, not {settings.side_halo_um}')
    if not (math.isfinite(extraction.database_unit_um) and extraction.database_unit_um > 0):
        raise ValueError(f'the database unit must be finite and > 0 µm, not {extraction.database_unit_um}')

    mode = Settings.Mode.Name(settings.mode)
    node_ids_by_net = _validated_networks(cell.r_result.networks)
    if node_ids_by_net and settings.mode not in (Settings.MODE_RC, Settings.MODE_R):
        raise ValueError(f'a result of mode {mode} has no resistor networks')
    if cell.c_result.HasField('field_solver_result'):
        raise ValueError('a result of the 2.5D engine has no field-solver capacitance result')
    if settings.mode == Settings.MODE_R:
        if cell.c_result.HasField('analytical_result'):
            raise ValueError(f'a result of mode {mode} has no capacitances')
    elif not cell.c_result.HasField('analytical_result'):
        raise ValueError(f'a result of mode {mode} needs its capacitances')
    else:
        _validate_analytical_capacitances(cell.c_result.analytical_result, node_ids_by_net)
    return _validated_input_artifacts(result)


def _validated_networks(networks: Iterable[RNetwork]) -> Dict[str, Set[int]]:
    """
    :return: the node IDs of the resistor network of each net
    """
    from kpex_protobuf.kpex.r.r_network_pb2 import RNode
    parameter_by_kind = {
        RNode.KIND_PIN: 'pin', RNode.KIND_DEVICE_TERMINAL: 'device_terminal',
        RNode.KIND_WIRE_JUNCTION: 'wire_junction', RNode.KIND_VIA_JUNCTION: 'via',
        RNode.KIND_EXCLUSION_PORT: None,
    }
    node_ids_by_net: Dict[str, Set[int]] = {}
    for network in networks:
        net_name = network.net_name
        if not net_name:
            raise ValueError('a resistor network has no net name')
        if net_name in node_ids_by_net:
            raise ValueError(f"the net '{net_name}' has more than one resistor network")
        node_ids: Set[int] = set()
        for node in network.nodes:
            if node.node_id in node_ids:
                raise ValueError(f"the resistor network of '{net_name}' has the node ID {node.node_id} twice")
            kind = node.node_kind
            if kind not in parameter_by_kind:
                raise ValueError(f"node {node.node_id} of '{net_name}' has unsupported node kind {kind}")
            if kind == RNode.KIND_DEVICE_TERMINAL and not node.HasField('device_terminal'):
                raise ValueError(f"node {node.node_id} of '{net_name}' has a missing device terminal")
            parameter = parameter_by_kind[kind]
            if node.HasField('parameters') and (parameter is None or not node.HasField(parameter)):
                raise ValueError(f"node {node.node_id} of '{net_name}' has inconsistent node parameters "
                                 f"for {RNode.Kind.Name(kind)}")
            node_ids.add(node.node_id)
        for element in network.elements:
            for reference in (element.node_a, element.node_b):
                if reference.node_id not in node_ids:
                    raise ValueError(f"a resistor of the network of '{net_name}' is on the node "
                                     f"{reference.node_id}, which the network lacks")
            if not (math.isfinite(element.resistance) and element.resistance >= 0.0):
                raise ValueError(f"a resistor of the network of '{net_name}' has {element.resistance} Ω, "
                                 f"not a finite value ≥ 0")
        joined_node_ids = [*network.substrate_joined_node_ids,
                           *(node_id for join in network.model_joins for node_id in join.node_ids)]
        for node_id in joined_node_ids:
            if node_id not in node_ids:
                raise ValueError(f"the resistor network of '{net_name}' joins the node {node_id}, which it lacks")
        node_ids_by_net[net_name] = node_ids
    return node_ids_by_net


def _validate_analytical_capacitances(capacitances: AnalyticalCapacitanceResult,
                                      node_ids_by_net: Dict[str, Set[int]]):
    if not capacitances.substrate_net_name:
        raise ValueError('the net of the capacitances to the substrate is missing')
    pairs = set()
    for capacitance in capacitances.capacitances:
        ends = []
        for reference in (capacitance.node_a, capacitance.node_b):
            if not reference.net_name:
                raise ValueError('a capacitance is on a node without net name')
            node_id = reference.node_id if reference.HasField('node_id') else None
            if node_id is not None and node_id not in node_ids_by_net.get(reference.net_name, ()):
                raise ValueError(f"a capacitance is on the node {node_id} of the resistor network of "
                                 f"'{reference.net_name}', which the network lacks")
            ends.append((reference.net_name, node_id))
        if ends[0] == ends[1]:
            raise ValueError(f"a capacitance is between the node {ends[0]} and itself")
        pair = frozenset(ends)
        if pair in pairs:
            raise ValueError(f"the capacitance between the nodes {ends[0]} and {ends[1]} repeats")
        pairs.add(pair)
        if not (math.isfinite(capacitance.capacitance) and capacitance.capacitance >= 0.0):
            raise ValueError(f"the capacitance between the nodes {ends[0]} and {ends[1]} is "
                             f"{capacitance.capacitance} F, not a finite value ≥ 0")


def _validated_input_artifacts(result: PEXResult) -> List[ArtifactReference]:
    """
    :return: the artifacts among the inputs: the LVS database, if the extraction run wrote it
    """
    if not result.HasField('inputs'):
        raise ValueError('the inputs it derives from are missing')
    inputs = result.inputs
    if not is_sha256_digest(inputs.technology.resolved_technology_sha256):
        raise ValueError('the technology needs the SHA256 digest of its resolved data')
    fingerprints = [(name, getattr(inputs, field)) for name, field in (('layout', 'layout'),
                                                                      ('schematic', 'schematic'))
                    if inputs.HasField(field)]
    artifacts = []
    if inputs.HasField('lvs_database_artifact'):
        artifacts.append(inputs.lvs_database_artifact)
    elif inputs.HasField('lvs_database_input'):
        fingerprints.append(('LVS database', inputs.lvs_database_input))
    else:
        raise ValueError('the LVS database it derives from is missing')
    for name, fingerprint in fingerprints:
        if not is_sha256_digest(fingerprint.sha256):
            raise ValueError(f'the {name} needs a lowercase SHA256 digest')
    return artifacts
