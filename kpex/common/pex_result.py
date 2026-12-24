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

from collections import Counter
import math
from pathlib import Path
from typing import Collection, Dict, Final, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple, TYPE_CHECKING

from .artifacts import ArtifactError, ProtobufEncoding, is_sha256_digest, read_message, verify_artifacts, write_message

if TYPE_CHECKING:
    from kpex_protobuf.kpex.connectivity.connectivity_snapshot_pb2 import ExtractionConnectivity
    from kpex_protobuf.kpex.r.r_network_pb2 import RNetwork
    from kpex_protobuf.kpex.result.artifact_pb2 import ArtifactReference
    from kpex_protobuf.kpex.result.pex_result_pb2 import (
        AnalyticalCapacitanceResult, ExtractionInputProvenance, FieldSolverCapacitanceResult, PEXResult,
        RCX25Extraction, RCX25ExtractionSettings,
    )
    from kpex_protobuf.kpex.result.solver_conductor_pb2 import SolverConductor
    from kpex_protobuf.kpex.tech.tech_selection_pb2 import TechnologySelectionRecord
    from ..device_models import DeviceModels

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


def extraction_input_provenance(*,
                                technology: TechnologySelectionRecord,
                                lvs_database_path: Optional[str] = None,
                                layout_path: Optional[str] = None,
                                schematic_path: Optional[str] = None) -> ExtractionInputProvenance:
    """
    The inputs of an extraction that saves a result, of the 2.5D engine or a field solver.
    Fingerprint the supplied inputs before they are read. When LVS runs, the caller adds
    the generated database to these inputs after LVS finishes and before reading it.
    """
    from ..klayout.lvs_cache import file_fingerprint
    from kpex_protobuf.kpex.result.pex_result_pb2 import ExtractionInputProvenance

    inputs = ExtractionInputProvenance(technology=technology)
    if lvs_database_path is not None:
        inputs.lvs_database_input.CopyFrom(file_fingerprint(lvs_database_path))
    if layout_path is not None:
        inputs.layout.CopyFrom(file_fingerprint(layout_path))
    if schematic_path is not None:
        inputs.schematic.CopyFrom(file_fingerprint(schematic_path))
    return inputs


def remove_pex_result(stem: str):
    """
    Removes the result of an earlier run, or an artifact of it, in either encoding, so that a failed rerun
    leaves none.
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
        validate_pex_result(result, path.parent, conductor_ids=conductor_ids)
    except ArtifactError as exc:
        raise ArtifactError(f"Invalid extraction result '{path}': {exc}") from exc
    return result


def validate_pex_result(result: PEXResult, directory: Path, *, conductor_ids: Optional[Collection[str]] = None):
    """
    Check a result as read_pex_result does, e.g. before publishing it.

    :param directory: that the paths of its artifacts are relative to
    :param conductor_ids: those of the solver input that the matrix must have, exactly, if known
                          (of a field-solver result)
    :raise ArtifactError: for a result that violates its contract, or an artifact that is unsafe, missing or changed
    """
    try:
        _validate_result(result, conductor_ids)
    except ValueError as exc:
        raise ArtifactError(str(exc)) from exc
    verify_artifacts(directory, result_artifacts(result))


def result_artifacts(result: PEXResult) -> List[ArtifactReference]:
    """
    :param result: as read_pex_result read it, whose values aren't validated again, which takes long for a large one
    :return: every artifact that the result derives from, relative to its directory
    :raise ArtifactError: for invalid inputs of the result
    """
    try:
        artifacts = input_artifacts(result)
    except ValueError as exc:
        raise ArtifactError(str(exc)) from exc
    cell = result.top_cell_extraction_result
    if cell.HasField('rcx25_extraction'):
        return artifacts
    capacitance = cell.c_result.field_solver_result
    return [*artifacts, capacitance.scene, *capacitance.inputs, capacitance.log,
            *(output.artifact for output in capacitance.outputs)]


def _validate_result(result: PEXResult, conductor_ids: Optional[Collection[str]]):
    """
    :raise ValueError: for a result that violates its contract, but for its inputs (see input_artifacts)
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
        _validate_rcx25_result(result)
        return
    if result.inputs.HasField('pex_input'):
        raise ValueError('a PEX input requires a 2.5D extraction')
    if not cell.c_result.HasField('field_solver_result'):
        raise ValueError('it has neither a field-solver capacitance result nor a 2.5D extraction')
    _validate_field_solver_result(result, conductor_ids)


def _validate_field_solver_result(result: PEXResult, conductor_ids: Optional[Collection[str]]):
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
    _validate_solver_conductors(capacitance.conductors, matrix.conductor_ids)
    without_surface = list(capacitance.conductor_ids_without_surface)
    if '' in without_surface or len(set(without_surface)) != len(without_surface):
        raise ValueError('a conductor without surface has an empty or repeated name')
    both = sorted(set(without_surface) & set(matrix.conductor_ids))
    if both:
        raise ValueError(f'the conductors without surface {both} are conductors of the native matrix')
    if not capacitance.HasField('netlist_matrix'):
        raise ValueError('the netlist matrix is missing')
    _validate_netlist_matrix(capacitance)


def _validate_solver_conductors(conductors: Sequence[SolverConductor], conductor_ids: Sequence[str]):
    """
    :param conductors: what the conductors of the matrix are
    :param conductor_ids: those of the matrix, in its order
    """
    from kpex_protobuf.kpex.result.solver_conductor_pb2 import ElectricalBody

    if [conductor.conductor_id for conductor in conductors] != list(conductor_ids):
        raise ValueError('the conductor map needs the conductors of the native matrix, in its order')
    # A part is unique, else two axes of the matrix would be one conductor of the scene
    parts: Dict[Tuple[int, str, FrozenSet[str], str, bool], str] = {}
    ground_planes = []
    supported = ', '.join(name for name, number in ElectricalBody.Kind.items() if number != 0)
    for conductor in conductors:
        conductor_id, body = conductor.conductor_id, conductor.body
        if body.kind == ElectricalBody.KIND_UNSPECIFIED or body.kind not in ElectricalBody.Kind.values():
            raise ValueError(f"the conductor '{conductor_id}' has unsupported body kind {body.kind}, "
                             f"supported: {supported}")
        kind = ElectricalBody.Kind.Name(body.kind)
        if not body.name:
            raise ValueError(f"the {kind} of the conductor '{conductor_id}' has no name")
        regions = frozenset(conductor.accounting_regions)
        if '' in regions or len(regions) != len(conductor.accounting_regions):
            raise ValueError(f"the conductor '{conductor_id}' has an empty or repeated accounting region")
        if conductor.layer and not regions:
            raise ValueError(f"the conductor '{conductor_id}' has a layer, but no accounting region")
        if conductor.ground_plane:
            if body.kind != ElectricalBody.NET:
                raise ValueError(f"the ground plane '{conductor_id}' is a {kind}, not a part of a net")
            if regions:
                raise ValueError(f"the ground plane '{conductor_id}' is in accounting regions")
            ground_planes.append(conductor_id)
        part = (body.kind, body.name, regions, conductor.layer, conductor.ground_plane)
        if part in parts:
            raise ValueError(f"the conductors '{parts[part]}' and '{conductor_id}' are the same part "
                             f"of the {kind} '{body.name}'")
        parts[part] = conductor_id
    if len(ground_planes) > 1:
        raise ValueError(f"the conductors {ground_planes} are all the ground plane")


def _validate_netlist_matrix(capacitance: FieldSolverCapacitanceResult):
    """
    The netlist matrix is the symmetrization of the native matrix, aggregated into the nets of the netlist,
    exactly, and the parts of a body are at one potential, in one net.
    """
    from .capacitance_transformation import validate_transformed_capacitance_matrix
    from kpex_protobuf.kpex.result.capacitance_matrix_pb2 import CapacitanceTransformation as Transformation
    from kpex_protobuf.kpex.result.solver_conductor_pb2 import ElectricalBody

    netlist = capacitance.netlist_matrix
    kinds = [transformation.kind for transformation in netlist.transformations]
    expected = [Transformation.SYMMETRIZATION, Transformation.AGGREGATION]
    if kinds != expected:
        names = [Transformation.Kind.Name(kind) if kind in Transformation.Kind.values() else str(kind)
                 for kind in kinds]
        raise ValueError(f'the netlist matrix needs the transformations '
                         f'{[Transformation.Kind.Name(kind) for kind in expected]}, not {names}')
    try:
        validate_transformed_capacitance_matrix(capacitance.native_matrix, netlist)
    except ValueError as exc:
        raise ValueError(f'invalid netlist matrix: {exc}') from exc
    # NOTE: the aggregation has a group per conductor of the native matrix, as does the conductor map
    nets: Dict[Tuple[int, str], str] = {}
    for conductor, net in zip(capacitance.conductors, netlist.transformations[1].aggregation.group_ids):
        body = conductor.body
        first = nets.setdefault((body.kind, body.name), net)
        if net != first:
            raise ValueError(f"the netlist matrix puts parts of the {ElectricalBody.Kind.Name(body.kind)} "
                             f"'{body.name}' into the nets '{first}' and '{net}'")


def validate_rcx25_setting_choices(settings: RCX25ExtractionSettings):
    """
    :param settings: of a result, or of a PEX input
    :raise ValueError: for a mode, port-label policy or exclusion marker mode that is unset or unknown
    """
    from kpex_protobuf.kpex.result.pex_result_pb2 import RCX25ExtractionSettings as Settings

    for name, value, enum in (('mode', settings.mode, Settings.Mode),
                              ('port-label policy', settings.port_label_policy, Settings.PortLabelPolicy),
                              ('exclusion marker mode', settings.exclusion_marker_mode, Settings.ExclusionMarkerMode)):
        if value == 0 or value not in enum.values():
            raise ValueError(f'unsupported {name} {value}, supported: '
                             f'{", ".join(key for key, number in enum.items() if number != 0)}')


def _validate_rcx25_result(result: PEXResult):
    from kpex_protobuf.kpex.result.pex_result_pb2 import RCX25ExtractionSettings as Settings

    cell = result.top_cell_extraction_result
    extraction = cell.rcx25_extraction
    settings = extraction.settings
    validate_rcx25_setting_choices(settings)
    if not (math.isfinite(settings.side_halo_um) and settings.side_halo_um > 0):
        raise ValueError(f'the side halo must be finite and > 0 µm, not {settings.side_halo_um}')
    if not (math.isfinite(extraction.database_unit_um) and extraction.database_unit_um > 0):
        raise ValueError(f'the database unit must be finite and > 0 µm, not {extraction.database_unit_um}')
    _validate_white_boxed_devices(extraction)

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


def _validate_white_boxed_devices(extraction: RCX25Extraction):
    white_boxed = extraction.white_boxed_device_ids
    if white_boxed and extraction.settings.blackbox_devices:
        raise ValueError('a result of black-box mode (--blackbox y) has no white-boxed devices')
    if len(set(white_boxed)) != len(white_boxed):
        raise ValueError('the white-boxed devices repeat a device')
    removed = sorted(set(white_boxed) & set(extraction.exclusion_outcome.removed_device_ids))
    if removed:
        raise ValueError(f'the exclusions removed the white-boxed devices {removed}')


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
    port_kinds = (RNode.KIND_PIN, RNode.KIND_EXCLUSION_PORT)
    node_ids_by_net: Dict[str, Set[int]] = {}
    for network in networks:
        net_name = network.net_name
        if not net_name:
            raise ValueError('a resistor network has no net name')
        if net_name in node_ids_by_net:
            raise ValueError(f"the net '{net_name}' has more than one resistor network")
        node_ids: Set[int] = set()
        # NOTE: the netlists join the nodes of one name, which only ports may share,
        #       so that no name joins parts of the network (see RNetwork)
        node_id_by_name: Dict[str, int] = {}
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
            if kind not in port_kinds:
                first_node_id = node_id_by_name.setdefault(node.node_name, node.node_id)
                if first_node_id != node.node_id:
                    raise ValueError(f"the nodes {first_node_id} and {node.node_id} of the resistor network of "
                                     f"'{net_name}' are no ports, but have the same name '{node.node_name}'")
            node_ids.add(node.node_id)
        for element in network.elements:
            for reference in (element.node_a, element.node_b):
                if reference.node_id not in node_ids:
                    raise ValueError(f"a resistor of the network of '{net_name}' is on the node "
                                     f"{reference.node_id}, which the network lacks")
            if not (math.isfinite(element.resistance) and element.resistance >= 0.0):
                raise ValueError(f"a resistor of the network of '{net_name}' has {element.resistance} Ω, "
                                 f"not a finite value ≥ 0")
        model_joined_node_ids = [node_id for join in network.model_joins for node_id in join.node_ids]
        for node_id in (*network.substrate_joined_node_ids, *model_joined_node_ids):
            if node_id not in node_ids:
                raise ValueError(f"the resistor network of '{net_name}' joins the node {node_id}, which it lacks")
        if any(len(join.node_ids) < 2 for join in network.model_joins):
            raise ValueError(f"a model join of the resistor network of '{net_name}' has fewer than 2 nodes")
        # NOTE: a repeated node is a malformed join, and one in two model joins would make them one join
        for description, joined_node_ids in (('substrate joins', network.substrate_joined_node_ids),
                                             ('model joins', model_joined_node_ids)):
            repeated = sorted(node_id for node_id, count in Counter(joined_node_ids).items() if count > 1)
            if repeated:
                raise ValueError(f"the {description} of the resistor network of '{net_name}' have the node "
                                 f"{repeated[0]} twice")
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


def stale_result_problems(result: PEXResult,
                          snapshot: ExtractionConnectivity,
                          device_models: DeviceModels) -> List[str]:
    """Compare a validated 2.5D result with its validated connectivity snapshot before netlist assembly.

    Net and device IDs are local to each circuit. Only the top circuit can satisfy a result reference.

    :param device_models: of the technology, which tell the devices that white-box mode removes
    """
    cell = result.top_cell_extraction_result
    top = next(circuit for circuit in snapshot.circuits if circuit.id == snapshot.top_circuit_id)
    devices = {device.id: device for device in top.devices}
    classes = {device_class.id: device_class for device_class in snapshot.device_classes}
    net_ids: Dict[str, int] = {}
    substrate_net_name = snapshot.new_substrate_net_name
    for net in top.nets:
        net_ids[net.name] = net.id
        if net.id == snapshot.substrate_net_id:
            substrate_net_name = net.name

    problems: List[str] = []
    if cell.cell_name != top.name:
        problems.append(f"the result is of the cell {cell.cell_name}, "
                        f"the connectivity snapshot of the cell {top.name}")
    capacitances = cell.c_result.analytical_result
    if cell.c_result.HasField('analytical_result') and capacitances.substrate_net_name != substrate_net_name:
        problems.append(f"the substrate net is {substrate_net_name}, "
                        f"the result has its capacitances to {capacitances.substrate_net_name}")
    for network in cell.r_result.networks:
        net_id = net_ids.get(network.net_name)
        if net_id is None:
            problems.append(f"the connectivity snapshot has no net {network.net_name} of a resistor network")
            continue
        for node in network.nodes:
            if not node.HasField('device_terminal'):
                continue
            terminal = node.device_terminal
            device = devices.get(terminal.device_id)
            # Terminal positions start at zero. A zero net ID means unconnected.
            if (device is None or terminal.terminal_id >= len(device.terminal_net_ids)
                    or device.terminal_net_ids[terminal.terminal_id] != net_id):
                problems.append(f"the device {terminal.device_id} of the connectivity snapshot has no terminal "
                                f"{terminal.name} on the net {network.net_name}")
                continue
            # Terminals on the same logical net can attach to different resistance nodes.
            expected = classes[device.device_class_id].terminal_names[terminal.terminal_id]
            if terminal.name != expected:
                problems.append(f"on device {terminal.device_id} of the connectivity snapshot, "
                                f"terminal {terminal.terminal_id} is {expected}, the result names it {terminal.name}")
    for capacitance in capacitances.capacitances:
        for reference in (capacitance.node_a, capacitance.node_b):
            if reference.net_name not in net_ids and reference.net_name != capacitances.substrate_net_name:
                problems.append(f"the connectivity snapshot has no net {reference.net_name} of a capacitance")
    outcome = cell.rcx25_extraction.exclusion_outcome
    for device_id in outcome.removed_device_ids:
        if device_id not in devices:
            problems.append(f"the connectivity snapshot has no device {device_id} that the exclusions removed")
    # NOTE: the netlists leave out the white-boxed devices: a missing metal capacitor would count twice,
    #       as model and as capacitances of its plates, and another device would lose its model
    white_boxed = set(cell.rcx25_extraction.white_boxed_device_ids)
    metal_capacitor_class_ids = {device_class.id for device_class in snapshot.device_classes
                                 if device_class.name in device_models.metal_capacitor_class_names}
    for device_id in sorted(white_boxed):
        device = devices.get(device_id)
        if device is None:
            problems.append(f"the connectivity snapshot has no device {device_id} that white-box mode removed")
        elif device.device_class_id not in metal_capacitor_class_ids:
            problems.append(f"white-box mode removed the device {device.name or device_id} of the class "
                            f"{classes[device.device_class_id].name}, which is no metal capacitor")
    if not cell.rcx25_extraction.settings.blackbox_devices:
        removed = set(outcome.removed_device_ids)
        for device in top.devices:
            if (device.device_class_id in metal_capacitor_class_ids
                    and device.id not in white_boxed and device.id not in removed):
                problems.append(f"white-box mode did not remove the metal capacitor {device.name or device.id} "
                                f"of the class {classes[device.device_class_id].name}")
    for names, source in ((outcome.floating_net_names, "a floating net"),
                          (outcome.nets_only_named_by_cut_cells, "a net named only by cut cells")):
        for name in names:
            if name not in net_ids:
                problems.append(f"the connectivity snapshot has no net {name} listed as {source} in the exclusions")
    return list(dict.fromkeys(problems))


def removed_device_problems(removed_device_ids: Sequence[int], cut_device_ids: Collection[int]) -> List[str]:
    """Compare the devices that a 2.5D result removes with those of the cut cells of its inputs.

    The netlists leave out the devices that a result removes: they would lack a device that no cut cell has,
    and have a device of a cut cell besides the model of the cell.

    :param removed_device_ids: of the exclusion outcome of the result
    :param cut_device_ids: of the top circuit of its connectivity snapshot, those of its cut cells
    :return: a problem each for the devices that the result removes more than once, those that no cut cell has,
             and those of the cut cells that it keeps
    """
    def devices(device_ids: Iterable[int]) -> str:
        listed = sorted(device_ids)
        return f"device{'s' if len(listed) > 1 else ''} {', '.join(str(device_id) for device_id in listed)}"

    problems: List[str] = []
    repeated = [device_id for device_id, count in Counter(removed_device_ids).items() if count > 1]
    if repeated:
        problems.append(f"the result removes the {devices(repeated)} more than once")
    unexpected = set(removed_device_ids).difference(cut_device_ids)
    if unexpected:
        problems.append(f"the result removes the {devices(unexpected)}, which no cut cell has")
    missing = set(cut_device_ids).difference(removed_device_ids)
    if missing:
        problems.append(f"the result keeps the {devices(missing)} of the cut cells")
    return problems


def input_artifacts(result: PEXResult) -> List[ArtifactReference]:
    """
    :param result: of the 2.5D engine or a field solver
    :return: the artifacts among its inputs: of a result of the 2.5D engine, the connectivity snapshot and
             the extraction geometry, if the result refers to it; and the LVS database, if the extraction run wrote it
    :raise ValueError: for invalid inputs
    """
    if not result.HasField('inputs'):
        raise ValueError('the inputs it derives from are missing')
    inputs = result.inputs
    if not is_sha256_digest(inputs.technology.resolved_technology_sha256):
        raise ValueError('the technology needs the SHA256 digest of its resolved data')
    if not result.top_cell_extraction_result.HasField('rcx25_extraction'):
        # NOTE: a field-solver result refers to the nets by name, and its scene has the geometry
        if any(inputs.HasField(field) for field in ('pex_input', 'connectivity_snapshot', 'extraction_geometry')):
            raise ValueError('a field-solver result derives from no PEX input, connectivity snapshot '
                             'or extraction geometry')
        return _source_artifacts(inputs)
    if inputs.HasField('pex_input'):
        if any(inputs.HasField(field) for field in ('layout', 'schematic', 'lvs_database_input',
                                                     'lvs_database_artifact', 'lvs_inputs', 'connectivity_snapshot',
                                                     'extraction_geometry')):
            raise ValueError('a PEX input cannot be combined with layout, schematic, LVS or separate artifacts')
        if not inputs.pex_input.path.strip() or not is_sha256_digest(inputs.pex_input.sha256):
            raise ValueError('the PEX input needs a file name and a lowercase SHA256 digest')
        # A fingerprint names no companion. Only the caller supplies the input file to verify.
        return []
    if not inputs.HasField('connectivity_snapshot'):
        raise ValueError('the connectivity snapshot it refers to is missing')
    artifacts = [inputs.connectivity_snapshot]
    if inputs.HasField('extraction_geometry'):
        artifacts.append(inputs.extraction_geometry)
    return artifacts + _source_artifacts(inputs)


def _source_artifacts(inputs: ExtractionInputProvenance) -> List[ArtifactReference]:
    """
    :param inputs: of an extraction from a layout or an LVS database
    :return: the LVS database, if the extraction run wrote it
    """
    fingerprints = [(name, getattr(inputs, field)) for name, field in (('layout', 'layout'),
                                                                      ('schematic', 'schematic'))
                    if inputs.HasField(field)]
    if inputs.HasField('lvs_database_artifact'):
        artifacts = [inputs.lvs_database_artifact]
    elif inputs.HasField('lvs_database_input'):
        artifacts = []
        fingerprints.append(('LVS database', inputs.lvs_database_input))
    else:
        raise ValueError('the LVS database it derives from is missing')
    for name, fingerprint in fingerprints:
        if not is_sha256_digest(fingerprint.sha256):
            raise ValueError(f'the {name} needs a lowercase SHA256 digest')
    if inputs.HasField('lvs_inputs'):
        from ..klayout.lvs_cache import validate_lvs_input_fingerprint
        if not inputs.HasField('lvs_database_artifact') or not inputs.HasField('layout'):
            raise ValueError('the LVS inputs need the LVS database that their run wrote and its layout')
        validate_lvs_input_fingerprint(inputs.lvs_inputs, inputs.layout)
    return artifacts
