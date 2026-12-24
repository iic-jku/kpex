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

"""
Write and read the connectivity snapshot of an extraction (see protos/kpex/connectivity/connectivity_snapshot.proto),
checked against its contract without KLayout. Values are never repaired.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Collection, Dict, Final, FrozenSet, List, Optional, Set, TYPE_CHECKING

from .artifacts import ArtifactError, ProtobufEncoding, read_message, write_message_artifact
from .pex_result import pex_result_max_bytes
from ..types import Label, NetName

if TYPE_CHECKING:
    from kpex_protobuf.kpex.connectivity.connectivity_snapshot_pb2 import (
        Circuit, ExtractionConnectivity, DeviceClass,
    )
    from kpex_protobuf.kpex.result.artifact_pb2 import ArtifactReference

# NOTE: 2 added the schematic port order, without which the netlists of a snapshot of 1 would have the layout's,
#       3 the port labels of the nets, without which the netlists of --mode C and CC of a snapshot of 2 would have
#       one port for a net of several pin labels, and the schematic nets of the nets, without which a port named
#       otherwise than its schematic port would follow the others (#1157)
CONNECTIVITY_SNAPSHOT_SCHEMA_VERSION: Final[int] = 3


def snapshot_top_circuit(snapshot: ExtractionConnectivity) -> Circuit:
    """The circuit whose shapes are extracted, in a validated snapshot."""
    return next(circuit for circuit in snapshot.circuits if circuit.id == snapshot.top_circuit_id)


def snapshot_device_name(device: Circuit.Device) -> str:
    """The name of a device, or else one of its ID, as KLayout's Device.expanded_name gives it, e.g. $3."""
    return _name_or_id(device.name, device.id)


def snapshot_subcircuit_instance_name(instance: Circuit.SubcircuitInstance) -> str:
    """The name of a subcircuit instance, or else one of its ID, as KLayout's SubCircuit.expanded_name gives it."""
    return _name_or_id(instance.name, instance.id)


def _name_or_id(name: str, object_id: int) -> str:
    return name or f"${object_id}"


def snapshot_device_parameter(device_class: DeviceClass, device: Circuit.Device, name: str) -> float:
    """
    :param device_class: of the device
    :param name: of a parameter definition of the class, case-sensitive, as by KLayout's Device.parameter
    :return: the value of the parameter of the device
    :raise ValueError: for a parameter the class doesn't define, naming those it does
    """
    for definition, value in zip(device_class.parameter_definitions, device.parameter_values):
        if definition.name == name:
            return value
    raise ValueError(f"device class '{device_class.name}' has no parameter '{name}', valid parameters: "
                     + ', '.join(definition.name for definition in device_class.parameter_definitions))


def snapshot_substrate_net_name(snapshot: ExtractionConnectivity) -> str:
    """The existing substrate net, or the one the netlist creates for substrate capacitances."""
    if snapshot.HasField('substrate_net_id'):
        return next(net.name for net in snapshot_top_circuit(snapshot).nets if net.id == snapshot.substrate_net_id)
    return snapshot.new_substrate_net_name


def snapshot_net_names(snapshot: ExtractionConnectivity) -> FrozenSet[NetName]:
    """
    The names of the nets of the top circuit, in a validated snapshot, and of the substrate net, which the netlists
    create if the circuit lacks it: no other node of the netlists may take them (see node_names_by_network)
    """
    return frozenset({*(net.name for net in snapshot_top_circuit(snapshot).nets),
                      snapshot_substrate_net_name(snapshot)} - {''})


def snapshot_labels_by_net_name(snapshot: ExtractionConnectivity) -> Dict[NetName, Set[Label]]:
    """The labels of the nets of the top circuit that have any, by net name, in a validated snapshot."""
    return {net.name: set(net.labels) for net in snapshot_top_circuit(snapshot).nets if net.labels}


def snapshot_port_labels_by_net_name(snapshot: ExtractionConnectivity) -> Dict[NetName, List[Label]]:
    """
    The labels of the ports of the nets of the top circuit of several, by net name, in a validated snapshot
    (see Circuit.Net.port_labels)
    """
    return {net.name: list(net.port_labels) for net in snapshot_top_circuit(snapshot).nets if net.port_labels}


def fixed_terminal_count(device_type: DeviceClass.Type) -> int:
    """
    :return: the number of leading terminals whose meaning the type of a device class fixes,
             which has these at least
    """
    from kpex_protobuf.kpex.connectivity.connectivity_snapshot_pb2 import DeviceClass
    match device_type:
        case DeviceClass.GENERIC:
            return 0
        case (DeviceClass.DIODE | DeviceClass.RESISTOR | DeviceClass.CAPACITOR | DeviceClass.INDUCTOR):
            return 2
        case (DeviceClass.MOSFET_3 | DeviceClass.BJT_3 |
              DeviceClass.RESISTOR_WITH_BULK | DeviceClass.CAPACITOR_WITH_BULK):
            return 3
        case DeviceClass.MOSFET_4 | DeviceClass.BJT_4:
            return 4
        case _:
            raise NotImplementedError(f"Terminal count of device class type {device_type!r}")


def write_connectivity_snapshot(path: Path, root: Path, snapshot: ExtractionConnectivity) -> ArtifactReference:
    """
    :param path: of the snapshot, below the directory root of the result that refers to it,
                 whose suffix names its encoding; an earlier snapshot there is replaced
    :return: the reference to the snapshot, for its result, with the digest of the bytes written
    :raise ArtifactError: for a snapshot that read_connectivity_snapshot rejects, which is not written
    """
    try:
        validate_connectivity_snapshot(snapshot)
    except ValueError as exc:
        raise ArtifactError(f"Invalid connectivity snapshot for '{path}': {exc}") from exc
    encoding = ProtobufEncoding.of_path(path)
    return write_message_artifact(path, root, snapshot, replace=True, encoding=encoding,
                                  max_bytes=pex_result_max_bytes(encoding))


def read_connectivity_snapshot(path: Path, *, sha256: Optional[str] = None) -> ExtractionConnectivity:
    """
    :param path: of the snapshot, whose suffix names its encoding
    :param sha256: the digest that its result records, which the bytes read must have
    :raise ArtifactError: for a snapshot that is unreadable, differs from its digest or violates its contract
    """
    from kpex_protobuf.kpex.connectivity.connectivity_snapshot_pb2 import ExtractionConnectivity
    encoding = ProtobufEncoding.of_path(path)
    snapshot = read_message(path, ExtractionConnectivity(), max_bytes=pex_result_max_bytes(encoding), encoding=encoding,
                            sha256=sha256)
    try:
        validate_connectivity_snapshot(snapshot)
    except ValueError as exc:
        raise ArtifactError(f"Invalid connectivity snapshot '{path}': {exc}") from exc
    return snapshot


def validate_connectivity_snapshot(snapshot: ExtractionConnectivity):
    """
    :raise ValueError: naming the first violation of the contract
    """
    if snapshot.schema_version != CONNECTIVITY_SNAPSHOT_SCHEMA_VERSION:
        earlier = 0 < snapshot.schema_version < CONNECTIVITY_SNAPSHOT_SCHEMA_VERSION
        raise ValueError(f'unsupported schema version {snapshot.schema_version}, '
                         f'supported: {CONNECTIVITY_SNAPSHOT_SCHEMA_VERSION}'
                         f"{', regenerate it from the original inputs' if earlier else ''}")
    classes = _validated_device_classes(snapshot.device_classes)
    circuits: Dict[int, Circuit] = {}
    circuit_names: Set[str] = set()
    for circuit in snapshot.circuits:
        _check_id(circuit.id, 'a circuit', circuits)
        if not circuit.name:
            raise ValueError(f'circuit {circuit.id} has no name')
        if circuit.name in circuit_names:
            raise ValueError(f"the circuit name '{circuit.name}' is not unique")
        circuits[circuit.id] = circuit
        circuit_names.add(circuit.name)
    net_names_by_circuit = {circuit.id: _validated_circuit(circuit, classes, circuits)
                            for circuit in snapshot.circuits}
    _check_acyclic(circuits)

    if snapshot.top_circuit_id not in circuits:
        raise ValueError(f'the top circuit {snapshot.top_circuit_id} is not a circuit of the snapshot')
    for circuit in snapshot.circuits:
        if circuit.id != snapshot.top_circuit_id:
            for net in circuit.nets:
                if net.labels or net.port_labels:
                    raise ValueError(f"net {net.id} of circuit '{circuit.name}' has labels, "
                                     f"which only nets of the top circuit have")
                if net.schematic_name:
                    raise ValueError(f"net {net.id} of circuit '{circuit.name}' has a schematic name, "
                                     f"which only nets of the top circuit have")
    top_net_names = net_names_by_circuit[snapshot.top_circuit_id]
    if snapshot.HasField('substrate_net_id'):
        if snapshot.substrate_net_id not in top_net_names:
            raise ValueError(f'the substrate net {snapshot.substrate_net_id} is not a net of the top circuit')
    elif snapshot.HasField('new_substrate_net_name'):
        name = snapshot.new_substrate_net_name
        if not name:
            raise ValueError('the new substrate net has no name')
        if name.casefold() in {net_name.casefold() for net_name in top_net_names.values()}:
            raise ValueError(f"the new substrate net '{name}' is a net of the top circuit, "
                             f"refer to it by substrate_net_id")
    else:
        raise ValueError('the substrate net is missing')
    folded_port_names: Set[str] = set()
    for name in snapshot.schematic_port_names:
        if not name:
            raise ValueError('a port of the schematic has no name')
        if name.casefold() in folded_port_names:
            raise ValueError(f"the schematic port name '{name}' is not unique regardless of case")
        folded_port_names.add(name.casefold())


def _check_id(object_id: int, what: str, present: Collection[int]):
    if object_id == 0:
        raise ValueError(f'{what} has ID 0, IDs are positive')
    if object_id in present:
        raise ValueError(f'{what} has the ID {object_id} of another')


def _validated_device_classes(device_classes: List[DeviceClass]) -> Dict[int, DeviceClass]:
    from kpex_protobuf.kpex.connectivity.connectivity_snapshot_pb2 import DeviceClass
    classes: Dict[int, DeviceClass] = {}
    class_names: Set[str] = set()
    for device_class in device_classes:
        _check_id(device_class.id, 'a device class', classes)
        if not device_class.name:
            raise ValueError(f'device class {device_class.id} has no name')
        if device_class.name in class_names:
            raise ValueError(f"the device class name '{device_class.name}' is not unique")
        if device_class.type == DeviceClass.TYPE_UNSPECIFIED or device_class.type not in DeviceClass.Type.values():
            raise ValueError(f"device class '{device_class.name}' has unsupported type {device_class.type}, "
                             f"supported: {', '.join(name for name, number in DeviceClass.Type.items() if number)}")
        terminal_count = fixed_terminal_count(device_class.type)
        if len(device_class.terminal_names) < terminal_count:
            raise ValueError(f"device class '{device_class.name}' of type {DeviceClass.Type.Name(device_class.type)} "
                             f"has {len(device_class.terminal_names)} terminals, not at least {terminal_count}")
        for kind, names in (('terminal', device_class.terminal_names),
                            ('parameter', [definition.name for definition in device_class.parameter_definitions])):
            if not all(names):
                raise ValueError(f"device class '{device_class.name}' has a {kind} without name")
            if len(set(names)) != len(names):
                raise ValueError(f"device class '{device_class.name}' has {kind} names that are not unique")
        for definition in device_class.parameter_definitions:
            for field, value in (('default value', definition.default_value),
                                 ('SI scaling', definition.si_scaling),
                                 ('geometry scaling exponent', definition.geo_scaling_exponent)):
                if not math.isfinite(value):
                    raise ValueError(f"the {field} of parameter '{definition.name}' "
                                     f"of device class '{device_class.name}' is not finite: {value}")
        classes[device_class.id] = device_class
        class_names.add(device_class.name)
    return classes


def _validated_circuit(circuit: Circuit,
                       classes: Dict[int, DeviceClass],
                       circuits: Dict[int, Circuit]) -> Dict[int, str]:
    """
    :return: the net names by net ID
    """
    where = f"circuit '{circuit.name}'"
    net_names: Dict[int, str] = {}
    folded_names: Set[str] = set()
    folded_schematic_names: Set[str] = set()
    for net in circuit.nets:
        _check_id(net.id, f'a net of {where}', net_names)
        if not net.name:
            raise ValueError(f'net {net.id} of {where} has no name')
        if net.name.casefold() in folded_names:
            raise ValueError(f"the net name '{net.name}' of {where} is not unique regardless of case")
        if list(net.labels) != sorted(set(net.labels)):
            raise ValueError(f"the labels of net {net.id} of {where} are not each once in code point order")
        if list(net.port_labels) != sorted(set(net.port_labels)):
            raise ValueError(f"the port labels of net {net.id} of {where} are not each once in code point order")
        if len(net.port_labels) == 1:
            raise ValueError(f"net {net.id} of {where} has one port label, which only a net of several has")
        missing = sorted(set(net.port_labels) - set(net.labels))
        if missing:
            raise ValueError(f"the port labels {', '.join(missing)} of net {net.id} of {where} "
                             f"are no labels of the net")
        if net.schematic_name:
            if net.schematic_name.casefold() in folded_schematic_names:
                raise ValueError(f"the schematic name '{net.schematic_name}' of net {net.id} of {where} "
                                 f"is not unique regardless of case")
            folded_schematic_names.add(net.schematic_name.casefold())
        net_names[net.id] = net.name
        folded_names.add(net.name.casefold())

    def check_net(net_id: int, what: str):
        if net_id != 0 and net_id not in net_names:
            raise ValueError(f'{what} of {where} refers to net {net_id}, which the circuit lacks')

    port_ids: Set[int] = set()
    for port in circuit.ports:
        _check_id(port.id, f'a port of {where}', port_ids)
        port_ids.add(port.id)
        check_net(port.net_id, f"port '{port.name}'")

    device_ids: Set[int] = set()
    for device in circuit.devices:
        what = f'device {device.id}'
        _check_id(device.id, f'a device of {where}', device_ids)
        device_ids.add(device.id)
        device_class = classes.get(device.device_class_id)
        if device_class is None:
            raise ValueError(f'{what} of {where} refers to device class {device.device_class_id}, '
                             f'which the snapshot lacks')
        if len(device.terminal_net_ids) != len(device_class.terminal_names):
            raise ValueError(f"{what} of {where} has {len(device.terminal_net_ids)} terminal nets, "
                             f"its class '{device_class.name}' has {len(device_class.terminal_names)} terminals")
        for net_id in device.terminal_net_ids:
            check_net(net_id, what)
        if len(device.parameter_values) != len(device_class.parameter_definitions):
            raise ValueError(f"{what} of {where} has {len(device.parameter_values)} parameter values, "
                             f"its class '{device_class.name}' defines "
                             f"{len(device_class.parameter_definitions)} parameters")
        for definition, value in zip(device_class.parameter_definitions, device.parameter_values):
            if not math.isfinite(value):
                raise ValueError(f"{what} of {where} has a parameter {definition.name} that is not finite: {value}")

    instance_ids: Set[int] = set()
    for instance in circuit.subcircuit_instances:
        what = f'subcircuit instance {instance.id}'
        _check_id(instance.id, f'a subcircuit instance of {where}', instance_ids)
        instance_ids.add(instance.id)
        subcircuit = circuits.get(instance.circuit_id)
        if subcircuit is None:
            raise ValueError(f'{what} of {where} refers to circuit {instance.circuit_id}, which the snapshot lacks')
        if len(instance.port_net_ids) != len(subcircuit.ports):
            raise ValueError(f"{what} of {where} has {len(instance.port_net_ids)} port nets, "
                             f"its circuit '{subcircuit.name}' has {len(subcircuit.ports)} ports")
        for net_id in instance.port_net_ids:
            check_net(net_id, what)
    return net_names


def _check_acyclic(circuits: Dict[int, Circuit]):
    """
    :raise ValueError: for a circuit that instantiates itself, also through others
    """
    done: Set[int] = set()
    for root in circuits:
        if root in done:
            continue
        # NOTE: iterative depth-first search, as hierarchies can be deeper than Python's recursion limit
        path: List[int] = [root]
        on_path: Set[int] = {root}
        pending: List[List[int]] = [[instance.circuit_id for instance in circuits[root].subcircuit_instances]]
        while pending:
            if not pending[-1]:
                pending.pop()
                done.add(path[-1])
                on_path.discard(path.pop())
                continue
            child = pending[-1].pop()
            if child in on_path:
                raise ValueError(f"circuit '{circuits[child].name}' instantiates itself")
            if child in done:
                continue
            path.append(child)
            on_path.add(child)
            pending.append([instance.circuit_id for instance in circuits[child].subcircuit_instances])
