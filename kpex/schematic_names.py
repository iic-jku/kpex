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

"""Schematic names of the nets and devices whose correspondence is unambiguous (#243, #704).

Comparison uses temporary circuits of the flat LVS circuit, before the extraction takes its net names.
Nets without a label take the names of their schematic nets in the output of every engine using the LVS
database. The 2.5D netlist takes the device names: IDs, terminals, parameters and the port order stay intact.
Its ports take the places of the schematic ports that correspond to their nets, whatever their names (#1157).
Parallel MOS fingers are compared by their total width, then named in device-ID
order. That order is repeatable for an LVS database, not a cross-version identity.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import math
from typing import Dict, List, Mapping, Optional, Sequence, Set, Tuple

import klayout.db as kdb

from .device_models import DeviceModels
from .device_totals import DEVICE_TOTAL_TOLERANCE
from .klayout.parasitic_device_classes import PARASITIC_CAPACITOR_CLASS_NAME, PARASITIC_RESISTOR_CLASS_NAME
from .netlist.spice_hierarchy import SpiceEvaluationError, SpiceHierarchy
from .netlist.spice_netlist import SpiceNetlist
from .schematic_devices import schematic_devices
from .util.stdio import is_utf8, printable


_COUNT = '__kpex_naming_count'

_DEVICE_NAMES_RETAINED = 'Schematic device names retained from layout'


class SchematicNameError(Exception):
    """A failure or an ambiguity of the comparison, so that all nets and devices keep their layout names."""


class SchematicEncodingError(Exception):
    """Names of the schematic that aren't UTF-8, which no net, device or port can have."""


@dataclass
class SchematicNames:
    """
    The schematic names of the nets and devices of the LVS circuit that correspond unambiguously,
    and the order of the ports of the schematic
    """

    # by the cluster ID of the LVS net, e.g. {3: 'net1'}, also of the nets that keep their names (e.g. of labels)
    net_names: Dict[int, str] = field(default_factory=dict)

    # by the LVS device ID, without SPICE designator, e.g. {1: 'N0'} for XN0
    device_names: Dict[int, str] = field(default_factory=dict)

    # of the schematic's circuit of the top cell, in order, which the ports of the netlists follow
    # (see schematic_port_names)
    port_names: List[str] = field(default_factory=list)


def schematic_port_names(schematic: SpiceNetlist, top_cell_name: str) -> Optional[List[str]]:
    """
    :return: the ports of the schematic's circuit of the top cell (see SpiceHierarchy.top_subcircuit), in order,
             of names that are equal regardless of case, as SPICE reads them, the first;
             None if no circuit of the schematic is unambiguously that of the top cell
    """
    top = SpiceHierarchy(schematic).top_subcircuit(top_cell_name)
    if top is None:
        return None
    names: Dict[str, str] = {}
    for name in top.ports:
        names.setdefault(name.casefold(), name)
    return list(names.values())


def schematic_port_places(ports: Sequence[Tuple[str, int]],
                          schematic_port_names: Sequence[str],
                          schematic_net_names: Mapping[int, str]) -> List[Optional[int]]:
    """
    The place of each port among the ports of the schematic, as an instance of the netlist connects them by position
    (#1157): that of the schematic port that corresponds to its net (see SchematicNames.net_names), whatever the port
    is named. A port of a net without such schematic net takes the place of the schematic port of its name, regardless
    of case, unless that schematic port corresponds to another net. So do the ports of a net of several (e.g. A and B
    of the net A,B), as their net corresponds to one schematic net only.

    :param ports: the name of each port, with the names of the labels of a port of several separated by commas
                  (e.g. A,B), the first of them that is a schematic port counting, and the cluster ID of the net of
                  the LVS circuit it is a port of, 0 for none (e.g. a port of an exclusion marker)
    :param schematic_port_names: unique regardless of case (see SchematicNames.port_names)
    :param schematic_net_names: by cluster ID (see SchematicNames.net_names), unique regardless of case
    :return: the index of the place of each port in schematic_port_names, None for a port without place
    """
    places = {name.casefold(): index for index, name in enumerate(schematic_port_names)}
    net_ids_by_place = {places[name.casefold()]: net_id for net_id, name in schematic_net_names.items()
                        if name.casefold() in places}
    port_counts = Counter(net_id for _, net_id in ports if net_id)
    result: List[Optional[int]] = []
    for name, net_id in ports:
        if net_id and net_id in schematic_net_names and port_counts[net_id] == 1:
            result.append(places.get(schematic_net_names[net_id].casefold()))
            continue
        own = [places[alias.casefold()] for alias in (name, *name.split(',')) if alias.casefold() in places]
        free = [place for place in own if net_ids_by_place.get(place, net_id) == net_id]
        result.append(min(free) if free else None)
    return result


def schematic_port_order_warning(ports: Sequence[Tuple[str, Optional[int]]],
                                 schematic_port_names: Sequence[str]) -> Optional[str]:
    """
    Why an instance that connects the netlist by position, as one of the schematic, would connect other nets
    to its ports than to those of the schematic (#1157): a schematic port that no port takes the place of shifts
    the ports after it. Ports without place after those of the schematic shift none (e.g. a substrate port that
    the schematic leaves global), nor does a missing last schematic port.

    :param ports: the name and the place of each port (see schematic_port_places), in the order of the netlist
    :param schematic_port_names: see SchematicNames.port_names
    :return: the warning, None if every port up to the last of the schematic is in the place of its schematic port
    """
    first = next((position for position, (_, place) in enumerate(ports[:len(schematic_port_names)])
                  if place != position), None)
    if first is None:
        return None
    message = f"The port order differs from the schematic from its pin {schematic_port_names[first]} on"
    taken = {place for _, place in ports}
    without_port = [name for place, name in enumerate(schematic_port_names) if place not in taken]
    if without_port:
        message += f", as these schematic pins have no port, so that the ports after them shift: " \
                   f"{', '.join(without_port)}"
    without_place = [name for name, place in ports if place is None]
    if without_place:
        message += f". LVS matched these ports to no schematic pin, so they follow the others: " \
                   f"{', '.join(without_place)}"
    return message


def check_schematic_names_are_utf8(schematic: SpiceNetlist, top_cell_name: str):
    """
    Checks the names that ports, nets and devices can get of the schematic (see schematic_port_names and
    match_schematic_names), so not those of circuits that the top cell doesn't call, nor the comments

    :raises SchematicEncodingError: with each name that isn't UTF-8, as neither KLayout's Python strings nor
                                    protobuf messages take it
    """
    hierarchy = SpiceHierarchy(schematic)
    top = hierarchy.top_subcircuit(top_cell_name)
    if top is None:
        return
    kinds: Dict[str, str] = {name: 'port' for name in top.ports}
    if hierarchy.subcircuit(top_cell_name) is not None:
        try:
            for device in hierarchy.flat_elements(top, parameter_names=lambda _: (), resolve_nodes=True):
                for name, kind in (*((node, 'net') for node in device.element.nodes), (device.path, 'device')):
                    kinds.setdefault(name, kind)
        except SpiceEvaluationError:
            pass  # NOTE: match_schematic_names tells why nets and devices keep their layout names
    names = [f"  - {kind} '{printable(name)}'" for name, kind in kinds.items() if not is_utf8(name)]
    if names:
        raise SchematicEncodingError(f"Names in the schematic have to be UTF-8, but these of the subcircuit "
                                     f"{printable(top.name)} aren't:\n" + '\n'.join(names))


@dataclass
class _Group:
    class_name: str
    nodes: Dict[str, str]
    parameters: Dict[str, float]
    ids: List[int] = field(default_factory=list)
    names: List[str] = field(default_factory=list)


def _swappable_terminals(device_class: kdb.DeviceClass) -> Optional[Tuple[str, str]]:
    # Only native, documented symmetries are used. Unknown custom terminal
    # permutations stay strict in the temporary comparison circuits.
    pairs = ((kdb.DeviceClassMOS3Transistor, ('D', 'S')),
             (kdb.DeviceClassResistor, ('A', 'B')),
             (kdb.DeviceClassCapacitor, ('A', 'B')),
             (kdb.DeviceClassInductor, ('A', 'B')))
    if not device_class.strict:
        for native_class, terminals in pairs:
            if isinstance(device_class, native_class):
                return terminals
    return None


def _canonical_nodes(device_class: kdb.DeviceClass, nodes: Dict[str, str]) -> Dict[str, str]:
    terminals = _swappable_terminals(device_class)
    if terminals is not None and all(name in nodes for name in terminals):
        nodes = dict(nodes)
        nodes[terminals[0]], nodes[terminals[1]] = sorted(nodes[name] for name in terminals)
    return nodes


def _groups(devices: List[_Group], classes: Mapping[str, kdb.DeviceClass]) -> List[_Group]:
    grouped: Dict[Tuple, _Group] = {}
    for device in devices:
        mos = isinstance(classes[device.class_name], kdb.DeviceClassMOS3Transistor)
        parameters = tuple(sorted((name, value) for name, value in device.parameters.items()
                                  if not (mos and name == 'W')))
        key = device.class_name, tuple(sorted(device.nodes.items())), parameters
        group = grouped.get(key)
        if group is None:
            grouped[key] = device
        else:
            group.ids += device.ids
            group.names += device.names
            if mos:
                group.parameters['W'] += device.parameters['W']
                if not math.isfinite(group.parameters['W']):
                    raise SchematicNameError('the combined width of parallel MOS devices is not finite')
    return list(grouped.values())


def _proxy(groups: List[_Group], classes: Mapping[str, kdb.DeviceClass],
           parameter_names: Mapping[str, List[str]]) -> Tuple[kdb.Netlist, kdb.Circuit, Dict[str, kdb.Net]]:
    netlist = kdb.Netlist()
    circuit = kdb.Circuit()
    circuit.name = 'TOP'
    netlist.add(circuit)
    nodes: Dict[str, kdb.Net] = {}
    for class_name in sorted({group.class_name for group in groups}):
        device_class = classes[class_name].dup()
        device_class.strict = _swappable_terminals(device_class) is None
        device_class.equal_parameters = None
        compared = parameter_names.get(class_name, [])
        for parameter in device_class.parameter_definitions():
            device_class.enable_parameter(parameter.id(), parameter.name in compared)
        tolerance = None
        for name in compared:
            item = kdb.EqualDeviceParameters(device_class.parameter_id(name), 0.0, DEVICE_TOTAL_TOLERANCE)
            tolerance = item if tolerance is None else tolerance + item
        device_class.equal_parameters = tolerance
        if not isinstance(device_class, kdb.DeviceClassMOS3Transistor):
            if device_class.has_parameter(_COUNT):
                raise SchematicNameError(f'the device class {class_name} already uses the comparison parameter {_COUNT}')
            device_class.add_parameter(kdb.DeviceParameterDefinition(_COUNT))
        netlist.add(device_class)
    for index, group in enumerate(groups):
        device_class = netlist.device_class_by_name(group.class_name)
        device = circuit.create_device(device_class, str(index))
        for name, value in group.parameters.items():
            device.set_parameter(name, value)
        if not isinstance(device_class, kdb.DeviceClassMOS3Transistor):
            device.set_parameter(_COUNT, len(group.ids) or len(group.names))
        for terminal, name in group.nodes.items():
            if name not in nodes:
                nodes[name] = circuit.create_net(name)
            device.connect_terminal(terminal, nodes[name])
    return netlist, circuit, nodes


class _Matches(kdb.GenericNetlistCompareLogger):
    def __init__(self):
        super().__init__()
        self.pairs: List[Tuple[int, int]] = []
        self.nodes: Dict[str, str] = {}
        self.ambiguous = False

    def match_nets(self, left: kdb.Net, right: kdb.Net):
        self.nodes[left.name] = right.name

    def match_devices(self, left: kdb.Device, right: kdb.Device):
        self.pairs.append((int(left.name), int(right.name)))

    def match_ambiguous_nets(self, left: kdb.Net, right: kdb.Net, message: str):
        self.ambiguous = True


def _indistinguishable_devices(left_groups: List[_Group], right_groups: List[_Group], matches: _Matches,
                               classes: Mapping[str, kdb.DeviceClass],
                               parameter_names: Mapping[str, List[str]]) -> Set[int]:
    # The comparer reports ambiguous nets, but can arbitrarily pair parallel
    # devices whose parameters are equal within tolerance. Check those alternatives
    # with its own parameter rules, after anchoring the already matched nets.
    candidates: Dict[Tuple, List[_Group]] = defaultdict(list)
    for group in right_groups:
        candidates[group.class_name, tuple(sorted(group.nodes.items()))].append(group)
    ambiguous: Set[int] = set()
    for index, group in enumerate(left_groups):
        mapped_nodes = _canonical_nodes(classes[group.class_name],
                                        {terminal: matches.nodes[name] for terminal, name in group.nodes.items()})
        alternatives = candidates[group.class_name, tuple(sorted(mapped_nodes.items()))]
        if len(alternatives) < 2:
            continue
        left, _, left_nodes = _proxy([group], classes, parameter_names)
        matched = 0
        for alternative in alternatives:
            right, _, right_nodes = _proxy([alternative], classes, parameter_names)
            comparer = kdb.NetlistComparer()
            comparer.dont_consider_net_names = True
            for name, net in left_nodes.items():
                comparer.same_nets(net, right_nodes[matches.nodes[name]])
            if comparer.compare(left, right):
                matched += 1
                if matched > 1:
                    ambiguous.add(index)
                    break
    return ambiguous


def _matched_names(lvs_netlist: kdb.Netlist, schematic: SpiceNetlist,
                   device_models: DeviceModels, top_cell_name: str) -> Tuple[SchematicNames, List[str]]:
    hierarchy = SpiceHierarchy(schematic)
    top = hierarchy.subcircuit(top_cell_name)
    if top is None:
        raise SchematicNameError(f'the schematic has no subcircuit {top_cell_name}')
    circuit = lvs_netlist.circuit_by_name(top_cell_name)
    if circuit is None:
        raise SchematicNameError(f'the LVS netlist has no circuit {top_cell_name}')
    if any(circuit.each_subcircuit()):
        raise SchematicNameError('the LVS circuit is not flat')
    nets = list(circuit.each_net())
    if any(net.cluster_id == 0 for net in nets) or len({net.cluster_id for net in nets}) != len(nets):
        raise SchematicNameError('the LVS nets have no unique cluster IDs')
    reference = schematic_devices(schematic, device_models, top_cell_name, resolve_nodes=True)
    if reference.device_names_by_unknown_model:
        raise SchematicNameError('the schematic has models without a device mapping: ' +
                          ', '.join(sorted(reference.device_names_by_unknown_model)))
    if reference.device_names_without_model:
        raise SchematicNameError('the schematic has devices without a model mapping: ' +
                          ', '.join(reference.device_names_without_model))
    classes = {device_class.name: device_class for device_class in lvs_netlist.each_device_class()}
    parameter_names: Dict[str, List[str]] = {}
    reference_devices: List[_Group] = []
    # NOTE: the comparison uses case-folded nodes, the SPICE reader gives each node one spelling
    node_spellings: Dict[str, str] = {}
    for class_name, devices in reference.devices_by_class_name.items():
        if class_name not in classes:
            raise SchematicNameError(f'the LVS netlist has no device class {class_name}')
        device_class = classes[class_name]
        mapping = device_models.mapping_by_lvs_device_class_name[class_name]
        multiplier = device_models.multiplier_lvs_parameter_name(mapping)
        mos = isinstance(device_class, kdb.DeviceClassMOS3Transistor)
        for device in devices:
            if len(device.nodes) != len(mapping.terminal_names):
                raise SchematicNameError(f'{device.name} has {len(device.nodes)} terminals, expected {len(mapping.terminal_names)}')
            if not math.isfinite(device.m) or device.m <= 0:
                raise SchematicNameError(f'{device.name} has a non-positive or non-finite multiplier')
            if multiplier:
                device.lvs_parameters.setdefault(multiplier, device.m)
            if mos:
                if not {'W', 'L'} <= device.lvs_parameters.keys():
                    raise SchematicNameError(f'{device.name} needs width and length for finger matching')
                if device.lvs_parameters['W'] <= 0 or device.lvs_parameters['L'] <= 0:
                    raise SchematicNameError(f'{device.name} has non-positive MOS geometry')
                device.lvs_parameters['W'] *= device.lvs_parameters.get(multiplier, device.m)
                if multiplier:
                    device.lvs_parameters[multiplier] = 1.0
            elif device.m != 1.0 and not multiplier:
                raise SchematicNameError(f'{device.name} has a multiplier without an LVS parameter mapping')
        common = set.intersection(*(set(device.lvs_parameters) for device in devices))
        parameter_names[class_name] = sorted(common)
        for device in devices:
            values = {name: device.lvs_parameters[name] for name in common}
            if not all(math.isfinite(value) for value in values.values()):
                raise SchematicNameError(f'{device.name} has non-finite geometry')
            for name in device.nodes:
                node_spellings.setdefault(name.casefold(), name)
            nodes = dict(zip(mapping.terminal_names, (name.casefold() for name in device.nodes)))
            reference_devices.append(_Group(class_name, _canonical_nodes(device_class, nodes), values,
                                            names=[device.name]))
    layout_devices: List[_Group] = []
    for device in circuit.each_device():
        device_class = device.device_class()
        class_name = device_class.name
        mapping = device_models.mapping_by_lvs_device_class_name.get(class_name)
        if mapping is None:
            raise SchematicNameError(f'the device class {class_name} has no model mapping')
        nodes: Dict[str, str] = {}
        for terminal in mapping.terminal_names:
            net = device.net_for_terminal(terminal)
            if net is None:
                raise SchematicNameError(f'{device.expanded_name()} has an unconnected terminal {terminal}')
            nodes[terminal] = str(net.cluster_id)
        values = {name: device.parameter(name) for name in parameter_names.get(class_name, [])}
        if isinstance(device_class, kdb.DeviceClassMOS3Transistor):
            if not {'W', 'L'} <= values.keys():
                raise SchematicNameError(f'the schematic has no geometry for {class_name}')
            multiplier = device_models.multiplier_lvs_parameter_name(mapping)
            if multiplier:
                values['W'] *= values[multiplier]
                values[multiplier] = 1.0
        if not all(math.isfinite(value) for value in values.values()):
            raise SchematicNameError(f'{device.expanded_name()} has non-finite geometry')
        layout_devices.append(_Group(class_name, _canonical_nodes(device_class, nodes), values, ids=[device.id()]))
    left_groups = _groups(layout_devices, classes)
    right_groups = _groups(reference_devices, classes)
    left, _, left_nodes = _proxy(left_groups, classes, parameter_names)
    right, _, right_nodes = _proxy(right_groups, classes, parameter_names)
    matches = _Matches()
    comparer = kdb.NetlistComparer(matches)
    comparer.dont_consider_net_names = True
    # Pin names anchor the correspondence, but never reorder the exported pins.
    pins: Dict[str, List[str]] = {}
    for pin in circuit.each_pin():
        net = circuit.net_for_pin(pin.id())
        if net is not None:
            # NOTE: KLayout names a net of several labels, and its pin, after all of them (e.g. "A,B"),
            #       each of which is a port of its own (#211 §11)
            for name in {pin.name(), *pin.name().split(',')}:
                pins.setdefault(name.casefold(), []).append(str(net.cluster_id))
    for port in top.ports:
        key = port.casefold()
        if key not in pins:
            continue  # e.g. a substrate terminal without a named layout pin
        if len(set(pins[key])) != 1:
            raise SchematicNameError(f'the schematic port {port} has no unique layout pin')
        if key in right_nodes and pins[key][0] in left_nodes:
            comparer.same_nets(left_nodes[pins[key][0]], right_nodes[key])
    if not comparer.compare(left, right):
        raise SchematicNameError('topology or known device parameters do not match')
    if matches.ambiguous:
        raise SchematicNameError('the circuit has ambiguous net correspondence')
    ambiguous_devices = _indistinguishable_devices(left_groups, right_groups, matches, classes, parameter_names)
    names = SchematicNames()
    warnings: List[str] = []
    # NOTE: ground and global nodes name no net, as they would connect it outside the extracted circuit
    names.net_names = {int(left_name): node_spellings[right_name] for left_name, right_name in matches.nodes.items()
                       if not hierarchy.is_global_node(right_name)}
    for left_index, right_index in matches.pairs:
        layout_group, reference_group = left_groups[left_index], right_groups[right_index]
        if len(reference_group.names) != 1 or left_index in ambiguous_devices:
            warnings.append(f'{_DEVICE_NAMES_RETAINED}: indistinguishable parallel schematic instances: ' +
                            ', '.join(reference_group.names))
            continue
        stem = reference_group.names[0][1:]
        if not stem:
            warnings.append(f'{_DEVICE_NAMES_RETAINED}: the schematic instance has no name after its SPICE designator')
            continue
        ids = sorted(layout_group.ids)
        names.device_names.update({device_id: stem if len(ids) == 1 else f'{stem}_{index}'
                                   for index, device_id in enumerate(ids)})
    return names, warnings


def match_schematic_names(lvs_netlist: kdb.Netlist, schematic: SpiceNetlist, device_models: DeviceModels,
                          top_cell_name: str) -> Tuple[SchematicNames, List[str]]:
    """
    The schematic names of the nets and devices of the flat LVS circuit that correspond unambiguously

    :return: the names, and the warnings why matched devices keep their layout names, to report with
             the comparison, as the connectivity snapshot keeps only the names
    :raises SchematicNameError: if the circuits can't be compared, don't match or are ambiguous,
                                so that all nets and devices keep their layout names
    """
    try:
        return _matched_names(lvs_netlist, schematic, device_models, top_cell_name)
    except SpiceEvaluationError as exc:
        raise SchematicNameError(f'the schematic can\'t be evaluated: {exc}') from exc
    except RuntimeError as exc:
        raise SchematicNameError(f'KLayout could not compare the circuits: {exc}') from exc


def use_schematic_device_names(lvs_netlist: kdb.Netlist, rc_netlist: kdb.Netlist,
                               names: SchematicNames, device_models: DeviceModels,
                               top_cell_name: str) -> List[str]:
    """Rename uniquely matched exported devices, or return why they all keep their layout names.

    The model mapping still supplies the required SPICE designator, including for native
    devices represented by model wrappers. Name collisions reject the whole assignment.
    """
    if not names.device_names:
        return []
    devices = list(rc_netlist.circuit_by_name(top_cell_name).each_device())
    original_classes = {device.id(): device.device_class().name
                        for device in lvs_netlist.circuit_by_name(top_cell_name).each_device()}
    # Removed white-box devices may leave IDs subsequently reused by parasitics.
    device_names = {device.id(): names.device_names[device.id()] for device in devices
                    if device.id() in names.device_names
                    and device.device_class().name == original_classes[device.id()]}
    output_names: List[str] = []
    for device in devices:
        class_name = device.device_class().name
        prefix = {PARASITIC_CAPACITOR_CLASS_NAME: 'C', PARASITIC_RESISTOR_CLASS_NAME: 'R'}.get(class_name)
        if prefix is None:
            prefix = device_models.mapping_by_lvs_device_class_name[class_name].spice_prefix
        output_names.append((prefix + device_names.get(device.id(), device.expanded_name())).casefold())
    duplicates = [name for name, count in Counter(output_names).items() if count > 1]
    if duplicates:
        return [f'{_DEVICE_NAMES_RETAINED}: output names would collide: ' + ', '.join(sorted(duplicates))]
    for device in devices:
        if device.id() in device_names:
            device.name = device_names[device.id()]
    return []
