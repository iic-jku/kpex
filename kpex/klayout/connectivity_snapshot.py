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
The connectivity snapshot of a KLayout netlist (see kpex.common.connectivity_snapshot),
and the KLayout netlist of a snapshot, for the netlist writers and checks that work on KLayout netlists
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Collection, Dict, Final, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Set, Type

import klayout.db as kdb

from ..common.artifacts import ArtifactError
from ..common.connectivity_snapshot import (
    CONNECTIVITY_SNAPSHOT_SCHEMA_VERSION, snapshot_device_name, snapshot_subcircuit_instance_name,
    snapshot_net_names, snapshot_port_labels_by_net_name, snapshot_substrate_net_name, snapshot_top_circuit,
)
from ..schematic_names import SchematicNames
from ..types import Label, NetName
from kpex_protobuf.kpex.connectivity.connectivity_snapshot_pb2 import ExtractionConnectivity, DeviceClass

# NOTE: by the exact class, as a subclass may compare or combine devices otherwise
DEVICE_CLASS_TYPE_BY_KLAYOUT_CLASS: Final[Mapping[Type[kdb.DeviceClass], DeviceClass.Type]] = MappingProxyType({
    kdb.DeviceClass: DeviceClass.GENERIC,
    kdb.DeviceClassMOS3Transistor: DeviceClass.MOSFET_3,
    kdb.DeviceClassMOS4Transistor: DeviceClass.MOSFET_4,
    kdb.DeviceClassBJT3Transistor: DeviceClass.BJT_3,
    kdb.DeviceClassBJT4Transistor: DeviceClass.BJT_4,
    kdb.DeviceClassDiode: DeviceClass.DIODE,
    kdb.DeviceClassResistor: DeviceClass.RESISTOR,
    kdb.DeviceClassResistorWithBulk: DeviceClass.RESISTOR_WITH_BULK,
    kdb.DeviceClassCapacitor: DeviceClass.CAPACITOR,
    kdb.DeviceClassCapacitorWithBulk: DeviceClass.CAPACITOR_WITH_BULK,
    kdb.DeviceClassInductor: DeviceClass.INDUCTOR,
})


@dataclass
class ConnectivityNetlist:
    """
    The netlist of a connectivity snapshot, as KLayout objects, with the names of its devices and subcircuit
    instances, and its net IDs as cluster IDs. KLayout numbers the devices of each circuit itself:
    the netlist and the checks on it refer to devices by KLayout's IDs, extraction results by the snapshot's
    """
    netlist: kdb.Netlist
    top_cell_name: str
    substrate_net_name: NetName
    # the schematic names of the nets of the top circuit, by their IDs, which are their cluster IDs, also of those
    # that keep another name (e.g. of a label), of its devices, by KLayout's IDs, and the schematic's port order
    schematic_names: SchematicNames
    # the KLayout IDs of the devices of the top circuit, by their IDs in the snapshot
    device_ids: Mapping[int, int]
    # the names of the nets of the top circuit and of the substrate net (see snapshot_net_names)
    net_names: FrozenSet[NetName]
    # the labels of the ports of the nets of the top circuit of several (see snapshot_port_labels_by_net_name)
    port_labels_by_net_name: Mapping[NetName, Sequence[Label]]

    @property
    def top_circuit(self) -> kdb.Circuit:
        return self.netlist.circuit_by_name(self.top_cell_name)

    def netlist_device_ids(self, device_ids: Iterable[int]) -> Set[int]:
        """
        :param device_ids: of devices of the top circuit of the snapshot, e.g. those an extraction result refers to
        :return: their KLayout IDs
        :raise ArtifactError: for IDs that the top circuit of the snapshot lacks
        """
        device_ids = set(device_ids)
        unknown = sorted(device_ids - self.device_ids.keys())
        if unknown:
            raise ArtifactError(f"The top circuit {self.top_cell_name} of the connectivity snapshot "
                                f"has no devices {unknown}")
        return {self.device_ids[device_id] for device_id in device_ids}

    def snapshot_device_ids(self, device_ids: Iterable[int]) -> List[int]:
        """
        :param device_ids: KLayout IDs of devices of the top circuit
        :return: their IDs in the snapshot, in ascending order
        """
        snapshot_ids = {klayout_id: snapshot_id for snapshot_id, klayout_id in self.device_ids.items()}
        return sorted(snapshot_ids[device_id] for device_id in device_ids)


def export_connectivity_snapshot(netlist: kdb.Netlist,
                                 top_cell_name: str,
                                 substrate_net_name: NetName,
                                 labels_by_net_name: Mapping[NetName, Collection[Label]],
                                 port_labels_by_net_name: Mapping[NetName, Sequence[Label]],
                                 schematic_names: SchematicNames,
                                 kpex_version: str) -> ExtractionConnectivity:
    """
    :param netlist: as prepared for the extraction (see KLayoutExtractionContext.prepare_extraction),
                    whose nets have unique names
    :param substrate_net_name: see KLayoutExtractionContext.substrate_net_name
    :param labels_by_net_name: of the nets of the top circuit (see KLayoutExtractionContext.labels_by_net_name)
    :param port_labels_by_net_name: of the nets of the top circuit of several ports
                                    (see KLayoutExtractionContext.port_labels_by_net_name)
    :param schematic_names: of the nets of the top circuit, by cluster ID, of its devices, by device ID,
                            and the schematic's port order
    :return: of the circuits, with the IDs of their devices and subcircuit instances,
             to which extraction results refer
    """
    snapshot = ExtractionConnectivity(schema_version=CONNECTIVITY_SNAPSHOT_SCHEMA_VERSION, kpex_version=kpex_version,
                                      schematic_port_names=schematic_names.port_names)
    class_ids: Dict[str, int] = {}
    for device_class in netlist.each_device_class():
        device_type = DEVICE_CLASS_TYPE_BY_KLAYOUT_CLASS.get(type(device_class))
        if device_type is None:
            raise NotImplementedError(f"Connectivity snapshot of device class {device_class.name} "
                                      f"of KLayout class {type(device_class).__name__}")
        message = snapshot.device_classes.add(id=len(class_ids) + 1, name=device_class.name, type=device_type,
                                              description=device_class.description,
                                              terminal_names=[t.name for t in device_class.terminal_definitions()])
        for definition in device_class.parameter_definitions():
            message.parameter_definitions.add(name=definition.name, description=definition.description,
                                              default_value=definition.default_value,
                                              is_primary=definition.is_primary,
                                              si_scaling=definition.si_scaling,
                                              geo_scaling_exponent=definition.geo_scaling_exponent)
        class_ids[device_class.name] = message.id

    circuits = list(netlist.each_circuit())
    circuit_ids = {circuit.name: index + 1 for index, circuit in enumerate(circuits)}
    if top_cell_name not in circuit_ids:
        raise ValueError(f"The netlist has no circuit of the top cell {top_cell_name}")
    snapshot.top_circuit_id = circuit_ids[top_cell_name]
    for circuit in circuits:
        message = snapshot.circuits.add(id=circuit_ids[circuit.name], name=circuit.name)
        is_top = circuit.name == top_cell_name
        net_ids: Dict[str, int] = {}
        for net in circuit.each_net():
            labels = sorted(set(labels_by_net_name.get(net.expanded_name(), ()))) if is_top else []
            port_labels = sorted(set(port_labels_by_net_name.get(net.expanded_name(), ()))) if is_top else []
            schematic_name = schematic_names.net_names.get(net.cluster_id, '') if is_top else ''
            message.nets.add(id=len(net_ids) + 1, name=net.expanded_name(), labels=labels, port_labels=port_labels,
                             schematic_name=schematic_name)
            net_ids[net.expanded_name()] = len(net_ids) + 1

        def net_id(net: Optional[kdb.Net]) -> int:
            return 0 if net is None else net_ids[net.expanded_name()]

        for index, pin in enumerate(circuit.each_pin()):
            message.ports.add(id=index + 1, name=pin.name(), net_id=net_id(circuit.net_for_pin(pin.id())))
        for device in circuit.each_device():
            device_class = device.device_class()
            message.devices.add(
                id=device.id(), name=device.name, device_class_id=class_ids[device_class.name],
                terminal_net_ids=[net_id(device.net_for_terminal(t.id())) for t in device_class.terminal_definitions()],
                parameter_values=[device.parameter(p.id()) for p in device_class.parameter_definitions()],
                schematic_name=schematic_names.device_names.get(device.id(), '') if is_top else '')
        for subcircuit in circuit.each_subcircuit():
            reference = subcircuit.circuit_ref()
            message.subcircuit_instances.add(
                id=subcircuit.id(), name=subcircuit.name, circuit_id=circuit_ids[reference.name],
                port_net_ids=[net_id(subcircuit.net_for_pin(pin.id())) for pin in reference.each_pin()])
        if is_top:
            substrate_net = circuit.net_by_name(substrate_net_name)
            if substrate_net is None:
                snapshot.new_substrate_net_name = substrate_net_name
            else:
                snapshot.substrate_net_id = net_id(substrate_net)
    return snapshot


def connectivity_netlist(snapshot: ExtractionConnectivity) -> ConnectivityNetlist:
    """
    :param snapshot: valid (see validate_connectivity_snapshot), with IDs in any order
    """
    netlist = kdb.Netlist()
    klayout_class_by_type = {device_type: klayout_class
                             for klayout_class, device_type in DEVICE_CLASS_TYPE_BY_KLAYOUT_CLASS.items()}
    device_classes: Dict[int, kdb.DeviceClass] = {}
    for message in snapshot.device_classes:
        device_class = klayout_class_by_type[message.type]()
        device_class.name = message.name
        device_class.description = message.description
        # NOTE: LVS rule decks rename the terminals of KLayout's device classes, which keep their meaning
        #       by their position (e.g. a BJT3 with the terminals S, I and Bn),
        #       and replace their parameters (e.g. w, l and m of resistors)
        device_class.clear_terminals()
        for name in message.terminal_names:
            device_class.add_terminal(kdb.DeviceTerminalDefinition(name))
        device_class.clear_parameters()
        for definition in message.parameter_definitions:
            device_class.add_parameter(kdb.DeviceParameterDefinition(
                definition.name, definition.description, definition.default_value, definition.is_primary,
                definition.si_scaling, definition.geo_scaling_exponent))
        netlist.add(device_class)
        device_classes[message.id] = device_class

    circuits: Dict[int, kdb.Circuit] = {}
    for message in snapshot.circuits:
        circuit = kdb.Circuit()
        circuit.name = message.name
        netlist.add(circuit)
        circuits[message.id] = circuit
    nets_by_circuit: Dict[int, Dict[int, kdb.Net]] = {}
    pins_by_circuit: Dict[int, List[kdb.Pin]] = {}
    for message in snapshot.circuits:
        circuit = circuits[message.id]
        nets: Dict[int, kdb.Net] = {}
        for net in message.nets:
            klayout_net = circuit.create_net(net.name)
            # NOTE: which identifies it also in copies of the netlist, as the netlist checks find nets
            klayout_net.cluster_id = net.id
            nets[net.id] = klayout_net
        pins: List[kdb.Pin] = []
        for port in message.ports:
            pin = circuit.create_pin(port.name)
            if port.net_id:
                circuit.connect_pin(pin, nets[port.net_id])
            pins.append(pin)
        nets_by_circuit[message.id] = nets
        pins_by_circuit[message.id] = pins

    # NOTE: KLayout numbers the devices and subcircuit instances of each circuit itself, so they are named as the
    #       snapshot names them, also without name, and created in the order of their IDs, whatever the order
    #       of the snapshot, so that the netlists of a snapshot have the same devices in the same order
    top = snapshot_top_circuit(snapshot)
    device_ids: Dict[int, int] = {}
    for message in snapshot.circuits:
        circuit = circuits[message.id]
        nets = nets_by_circuit[message.id]
        for device in sorted(message.devices, key=lambda d: d.id):
            klayout_device = circuit.create_device(device_classes[device.device_class_id], snapshot_device_name(device))
            if message.id == top.id:
                device_ids[device.id] = klayout_device.id()
            for terminal_id, net_id in enumerate(device.terminal_net_ids):
                if net_id:
                    klayout_device.connect_terminal(terminal_id, nets[net_id])
            for parameter_id, value in enumerate(device.parameter_values):
                klayout_device.set_parameter(parameter_id, value)
        for instance in sorted(message.subcircuit_instances, key=lambda s: s.id):
            subcircuit = circuit.create_subcircuit(circuits[instance.circuit_id],
                                                   snapshot_subcircuit_instance_name(instance))
            for pin, net_id in zip(pins_by_circuit[instance.circuit_id], instance.port_net_ids):
                if net_id:
                    subcircuit.connect_pin(pin, nets[net_id])

    schematic_names = SchematicNames(net_names={net.id: net.schematic_name for net in top.nets if net.schematic_name},
                                     device_names={device_ids[device.id]: device.schematic_name
                                                   for device in top.devices if device.schematic_name},
                                     port_names=list(snapshot.schematic_port_names))
    return ConnectivityNetlist(netlist=netlist, top_cell_name=top.name,
                               substrate_net_name=snapshot_substrate_net_name(snapshot),
                               schematic_names=schematic_names, device_ids=MappingProxyType(device_ids),
                               net_names=snapshot_net_names(snapshot),
                               port_labels_by_net_name=MappingProxyType(snapshot_port_labels_by_net_name(snapshot)))
