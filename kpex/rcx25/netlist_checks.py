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
Consistency checks of the RC netlist against the LVS netlist it's made of (#215),
of the LVS netlist (#345) and the ports of the RC netlist (#406) against the schematic,
and the nets that nothing drives (#407)

NOTE: the defects of #211 gave RC netlists that simulate to plausible, but wrong numbers,
      so these checks compare the RC netlist with the LVS netlist by identity
      (the devices by ID, the nets by cluster ID), not by the names of the nodes
"""

from __future__ import annotations

from array import array
from collections import Counter, defaultdict
from contextlib import contextmanager
import math
from typing import *

import klayout.db as kdb

from ..device_models import DeviceModels
from ..device_totals import DEVICE_TOTAL_TOLERANCE, DeviceTotalParameters
from ..log import info, warning
from ..netlist.spice_hierarchy import SpiceHierarchy
from ..netlist.spice_netlist import SpiceElement, SpiceNetlist, SpiceSubcircuit
from ..schematic_devices import SchematicDevices
from .exclusion import listed_names
from .extraction_results import ExtractionSummary
from ..types import NetName
from ..util.disjoint_sets import DisjointSets
from ..util.stdio import printable
from ..klayout.parasitic_device_classes import (
    PARASITIC_CAPACITOR_CLASS_NAME,
    PARASITIC_RESISTOR_CLASS_NAME,
)


NET_ID_PROPERTY = 'kpex_check_net_id'


class RCNetlistCheckError(Exception):
    """
    The RC netlist is inconsistent with the LVS netlist (see check_rc_netlist)
    """
    pass

# NOTE: relative, the capacitances of the summary and the netlist differ by rounding only
CAPACITANCE_TOLERANCE = 1e-9

# NOTE: the device classes of KLayout with a bulk terminal, by its ID: the bulk of a MOS4, the substrate of a BJT4,
#       the well of a resistor or capacitor with bulk
BULK_TERMINAL_IDS: Tuple[Tuple[Type[kdb.DeviceClass], int], ...] = (
    (kdb.DeviceClassMOS4Transistor, kdb.DeviceClassMOS4Transistor.TERMINAL_B),
    (kdb.DeviceClassBJT4Transistor, kdb.DeviceClassBJT4Transistor.TERMINAL_S),
    (kdb.DeviceClassResistorWithBulk, kdb.DeviceClassResistorWithBulk.TERMINAL_W),
    (kdb.DeviceClassCapacitorWithBulk, kdb.DeviceClassCapacitorWithBulk.TERMINAL_W),
)

# NOTE: the warning of more nets that nothing drives sums up the others (e.g. fill), see undriven_nets_warning
UNDRIVEN_NETS_LISTED = 20


def first_names(names: List[str]) -> str:
    """
    :return: the first three names, printable, e.g. 'a, b, c and 2 more'
    """
    return f"{printable(', '.join(names[:3]))}{'' if len(names) <= 3 else f' and {len(names) - 3} more'}"


@contextmanager
def _numbered_nets(circuit: kdb.Circuit) -> Iterator[List[kdb.Net]]:
    """
    The nets of the circuit, which have their index as a property until the end, as KLayout's net objects are no
    Python identities. Not on a copy of the netlist, which takes 6 GB for a large one (#1112)
    """
    nets = list(circuit.each_net())
    earlier_values = {net_id: value for net_id, net in enumerate(nets)
                      if (value := net.property(NET_ID_PROPERTY)) is not None}
    try:
        for net_id, net in enumerate(nets):
            net.set_property(NET_ID_PROPERTY, net_id)
        yield nets
    finally:
        for net_id, net in enumerate(nets):
            net.set_property(NET_ID_PROPERTY, earlier_values.get(net_id, None))  # NOTE: None removes it


def check_rc_netlist(lvs_netlist: kdb.Netlist,
                     rc_netlist: kdb.Netlist,
                     top_cell_name: str,
                     summary: ExtractionSummary,
                     removed_device_ids: Collection[int] = (),
                     white_boxed_device_ids: Collection[int] = ()) -> List[str]:
    """
    :param removed_device_ids: the devices the RC netlist leaves out, as a model has them (of cut cells)
    :param white_boxed_device_ids: the devices the RC netlist leaves out, as the capacitances have them from their
                                   plates (see RCX25NetlistExpander.white_boxed_device_ids)
    :return: the problems of the RC netlist, e.g. a device terminal that is not on
             the resistor network of its net, so that the resistances don't reach it
    """
    lvs_circuit: kdb.Circuit = lvs_netlist.circuit_by_name(top_cell_name)
    rc_circuit: kdb.Circuit = rc_netlist.circuit_by_name(top_cell_name)
    with _numbered_nets(rc_circuit) as nets:
        return _rc_netlist_problems(lvs_circuit, rc_circuit, nets, summary, removed_device_ids, white_boxed_device_ids)


def _rc_netlist_problems(lvs_circuit: kdb.Circuit,
                         rc_circuit: kdb.Circuit,
                         nets: List[kdb.Net],
                         summary: ExtractionSummary,
                         removed_device_ids: Collection[int],
                         white_boxed_device_ids: Collection[int]) -> List[str]:
    """
    :param nets: of the RC netlist, numbered (see _numbered_nets)
    """
    # NOTE: the nets of an extracted netlist have unique cluster IDs, which the RC netlist keeps
    cluster_ids = [net.cluster_id for net in lvs_circuit.each_net()]
    if 0 in cluster_ids or len(set(cluster_ids)) != len(cluster_ids):
        return ["the nets of the LVS netlist have no unique cluster IDs, to find them in the RC netlist"]

    def id_of(net: kdb.Net) -> int:
        return net.property(NET_ID_PROPERTY)

    net_names = [net.expanded_name() for net in nets]
    problems: List[str] = []

    # NOTE: a node of a resistor network with neither resistor, capacitance nor device terminal, which the netlist
    #       lacks, is a piece of its own, after the nets
    lacking_names = sorted(name for name, net_name in summary.net_by_node.items()
                           if name != net_name and rc_circuit.net_by_name(name) is None)
    lacking_ids = {name: len(nets) + index for index, name in enumerate(lacking_names)}

    # the pieces of the netlist, DC-connected by the parasitic resistors, by net ID
    pieces = DisjointSets(range(len(nets) + len(lacking_names)))
    piece_of = pieces.find

    # NOTE: all devices of the netlist in one pass, as a large one has millions of parasitic ones, which can have the ID
    #       of a removed one (e.g. whiteboxed). The others have their ID of the LVS netlist
    devices: Dict[int, kdb.Device] = {}
    has_resistor: Set[int] = set()
    # NOTE: the capacitors in arrays, until the resistors tell the LVS nets of their nodes
    capacitor_net_ids_a, capacitor_net_ids_b, capacitor_values = array('Q'), array('Q'), array('d')
    for device in rc_circuit.each_device():
        class_name = device.device_class().name
        if class_name == PARASITIC_CAPACITOR_CLASS_NAME:
            capacitor_net_ids_a.append(id_of(device.net_for_terminal(kdb.DeviceClassCapacitor.TERMINAL_A)))
            capacitor_net_ids_b.append(id_of(device.net_for_terminal(kdb.DeviceClassCapacitor.TERMINAL_B)))
            capacitor_values.append(device.parameter(kdb.DeviceClassCapacitor.PARAM_C))
        elif class_name == PARASITIC_RESISTOR_CLASS_NAME:
            net_ids = (id_of(device.net_for_terminal(kdb.DeviceClassResistor.TERMINAL_A)),
                       id_of(device.net_for_terminal(kdb.DeviceClassResistor.TERMINAL_B)))
            has_resistor.update(net_ids)
            pieces.union(*net_ids)
        else:
            devices[device.id()] = device

    # NOTE: the model of an exclusion block joins the pieces of a net at the nodes of a model join, and only there:
    #       a port at an exclusion block that no model join has is no path to its net
    def piece_id(name: NetName) -> Optional[int]:
        # NOTE: None for the node of a net that the netlist lacks, which is reported below
        net = rc_circuit.net_by_name(name)
        return lacking_ids.get(name) if net is None else id_of(net)

    for join in summary.model_joins:
        join_ids = [net_id for net_id in map(piece_id, join) if net_id is not None]
        for net_id in join_ids[1:]:
            pieces.union(join_ids[0], net_id)

    # NOTE: each LVS net keeps its net in the RC netlist, which its resistor network hangs off
    lvs_net_by_piece: Dict[int, NetName] = {}
    for lvs_net in lvs_circuit.each_net():
        rc_net = rc_circuit.net_by_cluster_id(lvs_net.cluster_id)
        if rc_net is None:
            problems.append(f"net {lvs_net.expanded_name()} is missing")
            continue
        piece = piece_of(id_of(rc_net))
        other = lvs_net_by_piece.setdefault(piece, lvs_net.expanded_name())
        if other != lvs_net.expanded_name():
            problems.append(f"resistors join the nets {other} and {lvs_net.expanded_name()}")

    # NOTE: by net ID. A net of no LVS net has its own name, e.g. the substrate of the capacitances
    lvs_net_names = [lvs_net_by_piece.get(piece_of(net_id), net_name) for net_id, net_name in enumerate(net_names)]

    def lvs_net_name(rc_net: kdb.Net) -> NetName:
        return lvs_net_names[id_of(rc_net)]

    # NOTE: a part of a resistor network that nothing joins to the node of its net is cut off from it,
    #       of several nodes or of one, whose capacitances float, with no resistor to tell it
    network_node_ids = {net_id for net_id, net_name in enumerate(net_names) if net_name in summary.net_by_node}
    floating_pieces = {piece_of(net_id) for net_id in has_resistor | network_node_ids | {*lacking_ids.values()}} \
        - set(lvs_net_by_piece)
    names_by_floating_piece: Dict[int, List[NetName]] = defaultdict(list)
    for name, net_id in [*((net_name, net_id) for net_id, net_name in enumerate(net_names)), *lacking_ids.items()]:
        if piece_of(net_id) in floating_pieces:
            names_by_floating_piece[piece_of(net_id)].append(name)
    resistive_pieces = {piece_of(net_id) for net_id in has_resistor}
    for piece, names in sorted(names_by_floating_piece.items(), key=lambda item: sorted(item[1])):
        names = sorted(names)
        if len(names) == 1:
            problems.append(f"the node {names[0]} touches no net")
        elif piece in resistive_pieces:
            problems.append(f"resistors of the nodes {first_names(names)} touch no net")
        else:
            # NOTE: nodes that only a model joins
            problems.append(f"the nodes {first_names(names)} touch no net")

    # the RC netlist has the devices of the LVS netlist, but the whiteboxed ones,
    # whose capacitances are extracted from their plates and fingers instead, so they'd count twice
    device_counts: Counter[str] = Counter()
    missing_devices: Dict[str, List[str]] = defaultdict(list)
    kept_whiteboxed_devices: Dict[str, List[str]] = defaultdict(list)
    for lvs_device in lvs_circuit.each_device():
        if lvs_device.id() in removed_device_ids:
            continue
        class_name = lvs_device.device_class().name
        device_counts[class_name] += 1
        device = devices.get(lvs_device.id(), None)
        in_rc_netlist = device is not None and device.device_class().name == class_name
        if lvs_device.id() not in white_boxed_device_ids:
            if not in_rc_netlist:
                missing_devices[class_name].append(lvs_device.expanded_name())
        elif in_rc_netlist:
            kept_whiteboxed_devices[class_name].append(lvs_device.expanded_name())
    for class_name, names in sorted(missing_devices.items()):
        problems.append(f"the RC netlist lacks {len(names)} of the {device_counts[class_name]} devices "
                        f"of class {class_name}: {first_names(names)}")
    for class_name, names in sorted(kept_whiteboxed_devices.items()):
        problems.append(f"the RC netlist keeps {len(names)} of the {device_counts[class_name]} whiteboxed devices "
                        f"of class {class_name}, which counts their capacitances twice: {first_names(names)}")

    # every device terminal is on the resistor network of its net
    for device_id, device in devices.items():
        lvs_device = lvs_circuit.device_by_id(device_id)
        if lvs_device is None:
            problems.append(f"device {device.expanded_name()} is not in the LVS netlist")
            continue
        for terminal in device.device_class().terminal_definitions():
            lvs_net = lvs_device.net_for_terminal(terminal.id())
            rc_net = device.net_for_terminal(terminal.id())
            if lvs_net is None:
                continue
            if rc_net is None or lvs_net_name(rc_net) != lvs_net.expanded_name():
                problems.append(f"terminal {terminal.name} of device {device.expanded_name()} "
                                f"is not on the resistor network of its net {lvs_net.expanded_name()}")

    # every device terminal with a port is on the node of its port (#211 §6)
    for key, node_name in sorted(summary.device_terminal_nodes.items()):
        device = devices.get(key.device_id, None)
        if device is None:  # NOTE: e.g. removed, as whiteboxed
            continue
        rc_net = device.net_for_terminal(key.terminal_id)
        if rc_net is None or rc_net.expanded_name() != node_name:
            terminal_name = device.device_class().terminal_definitions()[key.terminal_id].name
            problems.append(f"terminal {terminal_name} of device {device.expanded_name()} "
                            f"is not on the node {node_name} of its port")

    # every port touches something, and every net with a pin in the LVS netlist keeps a port
    # NOTE: but a port at an exclusion marker of a part of a net that ends there (in R mode, which has no capacitances),
    #       as the marker cuts metal, so it isn't a label off the metal, and the port is the same in each mode
    exclusion_port_names = {port_name for port_names in summary.exclusion_ports.values() for port_name in port_names}
    ported_lvs_nets: Set[NetName] = set()
    for pin in rc_circuit.each_pin():
        rc_net = rc_circuit.net_for_pin(pin.id())
        if (rc_net is None or rc_net.terminal_count() == 0) and pin.name() not in exclusion_port_names:
            # NOTE: but for a net that touches nothing in the LVS netlist either (e.g. a wire of one pin, R mode),
            #       which goes for the terminals of removed devices too (e.g. only the coil of a cut cell on sub!)
            lvs_net = lvs_circuit.net_by_name(lvs_net_name(rc_net)) if rc_net is not None else None
            if lvs_net is None or lvs_net.subcircuit_pin_count() > 0 \
               or any(terminal.device().id() not in removed_device_ids for terminal in lvs_net.each_terminal()):
                problems.append(f"port {pin.name()} touches nothing")
        if rc_net is not None:
            ported_lvs_nets.add(lvs_net_name(rc_net))
    for pin in lvs_circuit.each_pin():
        lvs_net = lvs_circuit.net_for_pin(pin.id())
        if lvs_net is not None and lvs_net.expanded_name() not in ported_lvs_nets:
            problems.append(f"net {lvs_net.expanded_name()} has no port")

    # the capacitances between each pair of nets are the ones of the summary
    # NOTE: the summary names the nodes, which must be unique for that,
    #       also regardless of case, as SPICE reads names (ngspice joins the nets d and D)
    names_by_key: Dict[str, List[NetName]] = defaultdict(list)
    for net_name in net_names:
        names_by_key[net_name.casefold()].append(net_name)
    duplicate_names = sorted(name for names in names_by_key.values() if len(names) > 1 for name in set(names))
    if duplicate_names:
        problems.append(f"nets have the same name: {', '.join(duplicate_names)}")
    lvs_net_name_by_name = dict(zip(net_names, lvs_net_names))

    def net_pair(net_a: NetName, net_b: NetName) -> Tuple[NetName, NetName]:
        return (net_a, net_b) if net_a <= net_b else (net_b, net_a)

    netlist_capacitances: Dict[Tuple[NetName, NetName], float] = defaultdict(float)
    for net_id_a, net_id_b, value in zip(capacitor_net_ids_a, capacitor_net_ids_b, capacitor_values):
        netlist_capacitances[net_pair(lvs_net_names[net_id_a], lvs_net_names[net_id_b])] += value * 1e15  # fF

    summary_capacitances: Dict[Tuple[NetName, NetName], float] = defaultdict(float)
    for key, capacitance in summary.capacitances.items():
        net1, net2 = lvs_net_name_by_name.get(key.net1), lvs_net_name_by_name.get(key.net2)
        if net1 is None or net2 is None:
            problems.append(f"the capacitance between {key.net1} and {key.net2} has no nodes")
            continue
        summary_capacitances[net_pair(net1, net2)] += capacitance

    for pair in sorted(set(netlist_capacitances) | set(summary_capacitances)):
        expected, obtained = summary_capacitances.get(pair, 0.0), netlist_capacitances.get(pair, 0.0)
        if abs(obtained - expected) > CAPACITANCE_TOLERANCE * max(abs(expected), abs(obtained)):
            problems.append(f"the capacitance between {pair[0]} and {pair[1]} is {'%.12g' % obtained} fF, "
                            f"but {'%.12g' % expected} fF in the summary")

    return problems


def undriven_nets(lvs_netlist: kdb.Netlist,
                  top_cell_name: str,
                  summary: ExtractionSummary,
                  network_net_names: Collection[NetName] = (),
                  substrate_net_name: Optional[str] = None,
                  removed_device_ids: Collection[int] = (),
                  floating_net_names: Collection[NetName] = ()) -> Dict[NetName, float]:
    """
    The nets that nothing drives, as they have no device terminal and no port (#407), e.g. a rail under a wrong
    net name, which LVS passes, or fill: in the netlist, they have capacitors only, in --mode R resistors, if any

    :param network_net_names: the nets of the resistor networks, which have conductors, also those without nodes
    :param substrate_net_name: the net of the capacitances to the substrate (see RCX25NetlistExpander)
    :param removed_device_ids: the devices the netlist leaves out, as a model has them (of cut cells)
    :param floating_net_names: the nets within exclusion markers that nothing connects to,
                               whose capacitances go to the substrate (see prepare_exclusions)
    :return: the total capacitance (fF) of each, of those with capacitances or a resistor network, but the substrate
    """
    # NOTE: the capacitances of a net with a resistor network are on its nodes, but those between them
    capacitance_by_net: Dict[NetName, float] = defaultdict(float)
    for key, capacitance in summary.capacitances.items():
        net1, net2 = (summary.net_by_node.get(node, node) for node in (key.net1, key.net2))
        if net1 != net2:
            capacitance_by_net[net1] += capacitance
            capacitance_by_net[net2] += capacitance

    nets: Dict[NetName, float] = {}
    for net in lvs_netlist.circuit_by_name(top_cell_name).each_net():
        name = net.expanded_name()
        if name not in capacitance_by_net and name not in network_net_names:
            continue  # NOTE: e.g. on LVS layers without parasitics, of which the netlist has nothing
        if name == substrate_net_name or name in floating_net_names or name in summary.exclusion_ports \
                or net.pin_count() + net.subcircuit_pin_count() > 0 \
                or any(terminal.device().id() not in removed_device_ids for terminal in net.each_terminal()):
            continue
        nets[name] = capacitance_by_net.get(name, 0.0)
    return nets


def undriven_nets_warning(capacitance_by_net: Mapping[NetName, float], has_capacitances: bool) -> str:
    """
    :param capacitance_by_net: see undriven_nets
    :param has_capacitances: whether the netlist has capacitances, not in --mode R
    :return: the warning, which names the nets of the largest capacitance first, and the named ones before the
             unnamed ones (e.g. $12, of fill), of many only the first ones (UNDRIVEN_NETS_LISTED)
    """
    names = sorted(capacitance_by_net,
                   key=lambda name: (-round(capacitance_by_net[name], 3), name.startswith('$'), name.casefold()))
    reason = "Nothing drives these nets, as they have no device terminal and no port " \
             "(e.g. a rail under a wrong net name, or fill)"
    if not has_capacitances:
        return f"{reason}: {listed_names(names, UNDRIVEN_NETS_LISTED)}"
    listed = [f"{name} ({capacitance_by_net[name]:.3f} fF)" for name in names[:UNDRIVEN_NETS_LISTED]]
    rest = names[UNDRIVEN_NETS_LISTED:]
    if rest:
        listed.append(f"and {len(rest)} more ({sum(capacitance_by_net[name] for name in rest):.3f} fF)")
    return f"{reason}, so simulators stop on them: {', '.join(listed)}"


def check_schematic_device_classes(lvs_netlist: kdb.Netlist,
                                   schematic: SchematicDevices) -> List[str]:
    """
    :return: the problems: the device classes of the schematic that no device of the LVS netlist has,
             e.g. of a device the PEX-LVS doesn't recognize, which the extraction then misses
    """
    lvs_class_names = {device.device_class().name
                       for circuit in lvs_netlist.each_circuit() for device in circuit.each_device()}
    if lvs_class_names and not schematic.device_names_by_class_name:
        models = sorted(schematic.device_names_by_unknown_model)
        return [f"kpex reads no devices from the schematic, e.g. of models without device model mapping"
                f"{f' ({first_names(models)})' if models else ''}, so no device classes are compared"]
    return [f"the schematic has devices of class {class_name} ({first_names(device_names)}), the LVS netlist none"
            for class_name, device_names in sorted(schematic.device_names_by_class_name.items())
            if class_name not in lvs_class_names]


def bulk_terminal_name(device_class: kdb.DeviceClass) -> Optional[str]:
    """
    :return: the name of the bulk terminal of the device class (see BULK_TERMINAL_IDS),
             None if it has none, or terminals of its own (e.g. G1, W, G2, SUB of a varactor)
    """
    for kind, terminal_id in BULK_TERMINAL_IDS:
        if isinstance(device_class, kind):
            name = kind().terminal_definitions()[terminal_id].name
            terminals = device_class.terminal_definitions()
            return name if terminal_id < len(terminals) and terminals[terminal_id].name == name else None
    return None


def bulk_only_pins(hierarchy: SpiceHierarchy,
                   top: SpiceSubcircuit,
                   device_models: DeviceModels,
                   lvs_netlist: kdb.Netlist) -> Set[str]:
    """
    :param device_models: which tell the LVS device classes of the devices of the schematic, and their terminals
    :param lvs_netlist: which has the device classes, of which bulk_terminal_name tells the bulk terminal
    :return: the pins of the top circuit whose nets reach only bulk terminals of devices, also in the subcircuits
             it calls, e.g. VNB of a cell, which the layout may have on the substrate, without a port
    """
    def terminals(subcircuit: SpiceSubcircuit,
                  node: str,
                  calls: Tuple[str, ...]) -> Iterator[Tuple[SpiceElement, int]]:
        """
        :return: the elements on the node, with the index of their node, of a call those of its subcircuit

        NOTE: the nodes compare exactly, as the reader writes each node of a subcircuit as it is first written
              there, regardless of case (see SpiceElement), and the port of a call is of the subcircuit it calls
        """
        for element in subcircuit.elements:
            for index, element_node in enumerate(element.nodes):
                if element_node != node:
                    continue
                called = hierarchy.subcircuit(element.model) if element.kind == 'X' and element.model else None
                if called is not None and called.name.casefold() not in calls and index < len(called.ports):
                    yield from terminals(called, called.ports[index], calls + (called.name.casefold(),))
                else:
                    yield element, index

    def bulk_terminal_of_class(class_name: str) -> Optional[str]:
        device_class = lvs_netlist.device_class_by_name(class_name)
        return bulk_terminal_name(device_class) if device_class is not None else None

    def is_bulk(element: SpiceElement, index: int) -> bool:
        # NOTE: in each mapping of its model, e.g. of sg13_lv_nmos and of rfnmos, which have the same terminals
        mappings = device_models.mappings_of_model(element)
        bulk_names = [bulk_terminal_of_class(mapping.lvs_device_class_name) for mapping in mappings]
        return bool(mappings) and all(index < len(mapping.terminal_names) and mapping.terminal_names[index] == bulk_name
                                      for mapping, bulk_name in zip(mappings, bulk_names))

    pins: Set[str] = set()
    for pin in top.ports:
        # NOTE: up to the first terminal that is no bulk (e.g. of a supply, which reaches the whole design),
        #       and a pin that reaches nothing is compared
        reached = terminals(top, pin, (top.name.casefold(),))
        first = next(reached, None)
        if first is not None and is_bulk(*first) and all(is_bulk(element, index) for element, index in reached):
            pins.add(pin)
    return pins


def check_schematic_pins(schematic: SpiceNetlist,
                         top_cell_name: str,
                         port_names: Sequence[str],
                         device_models: DeviceModels,
                         lvs_netlist: kdb.Netlist,
                         left_out_names: Collection[str] = ()) -> List[str]:
    """
    Compares the ports of the netlist with the pins of the top circuit of the schematic (#406):
    its subcircuit of the cell, else its only one that no element calls, regardless of case, as SPICE reads names,
    but the pins that reach only bulk terminals (see bulk_only_pins), unless a port has their name

    :param port_names: of the netlist, where a port of a net of several labels (e.g. A,B in --mode CC)
                       is a port of each, as in --mode R and RC
    :param device_models: see bulk_only_pins
    :param lvs_netlist: see bulk_only_pins
    :param left_out_names: compared neither as pins nor as ports, e.g. the substrate, which a schematic may leave
                           global, and the ports for the models of what exclusion markers and cut cells leave out
    :return: the problems: the pins without port, and the ports without pin
    """
    hierarchy = SpiceHierarchy(schematic)
    top = hierarchy.top_subcircuit(top_cell_name)
    if top is None:
        names = [subcircuit.name for subcircuit in hierarchy.uncalled_subcircuits()]
        return [f"the schematic has no subcircuit {top_cell_name}, and {len(names)} that no element calls"
                f"{f' ({first_names(names)})' if names else ''}, so no pins are compared"]

    left_out = {name.casefold() for name in left_out_names}
    ports = [name for port_name in port_names for name in port_name.split(',') if name.casefold() not in left_out]
    port_keys = {name.casefold() for name in ports}
    bulk_only = bulk_only_pins(hierarchy, top, device_models, lvs_netlist)
    pins = [name for name in top.ports
            if name.casefold() not in left_out and (name not in bulk_only or name.casefold() in port_keys)]
    pin_keys = {name.casefold() for name in pins}
    problems: List[str] = []
    pins_without_port = [name for name in pins if name.casefold() not in port_keys]
    if pins_without_port:
        problems.append(f"the schematic has pins without port in the netlist: {first_names(pins_without_port)}")
    ports_without_pin = [name for name in ports if name.casefold() not in pin_keys]
    if ports_without_pin:
        problems.append(f"the netlist has ports without pin in the schematic: {first_names(ports_without_pin)}")
    return problems


class _DeviceTotals:
    """
    The totals of the devices of a class, and the devices without value for a quantity
    """

    def __init__(self):
        self.sums: Dict[str, float] = defaultdict(float)
        self.devices_without_value: Dict[str, List[str]] = defaultdict(list)

    def add(self, device_name: str, quantities: Dict[str, Optional[float]], count: int = 1):
        for name, value in quantities.items():
            if value is None:
                self.devices_without_value[name].append(device_name)
            else:
                self.sums[name] += value * count


def _circuit_counts(netlist: kdb.Netlist) -> Dict[str, int]:
    """
    :return: how often each circuit is in the top circuits, by name
    """
    counts: Dict[str, int] = {}

    def count(circuit: kdb.Circuit) -> int:
        if circuit.name not in counts:
            references = list(circuit.each_ref())
            counts[circuit.name] = sum(count(r.circuit()) for r in references) if references else 1
        return counts[circuit.name]

    for c in netlist.each_circuit():
        count(c)
    return counts


def check_schematic_device_totals(lvs_netlist: kdb.Netlist,
                                  schematic: SchematicDevices,
                                  device_models: DeviceModels) -> List[str]:
    """
    Compares the totals of the device classes of both (see device_totals), e.g. Σ W·L of a MOS,
    but those that a device has no value for, which it warns about,
    and logs the classes without totals, whose presence check_schematic_device_classes compares only

    :return: the problems: the totals that differ, e.g. of a device the PEX-LVS doesn't recognize
             in a class it recognizes otherwise
    """
    circuit_counts = _circuit_counts(lvs_netlist)
    parameters_by_class_name: Dict[str, DeviceTotalParameters] = {}
    lvs_totals_by_class_name: Dict[str, _DeviceTotals] = defaultdict(_DeviceTotals)
    for circuit in lvs_netlist.each_circuit():
        for device in circuit.each_device():
            device_class = device.device_class()
            mapping = device_models.mapping_by_lvs_device_class_name.get(device_class.name)
            if mapping is None or device_class.name not in schematic.devices_by_class_name:
                continue
            parameters = parameters_by_class_name.setdefault(device_class.name,
                                                             DeviceTotalParameters.of(device_class, mapping))
            values = {pd.name: device.parameter(pd.name) for pd in device_class.parameter_definitions()}
            lvs_totals_by_class_name[device_class.name].add(device.expanded_name(), parameters.quantities(values),
                                                            count=circuit_counts[circuit.name])

    problems: List[str] = []
    uncompared: List[str] = []
    for class_name, lvs_totals in sorted(lvs_totals_by_class_name.items()):
        parameters = parameters_by_class_name[class_name]
        totals = _DeviceTotals()
        for device in schematic.devices_by_class_name[class_name]:
            totals.add(device.name, parameters.quantities(device.lvs_parameters, device.m))
        for quantity in parameters.quantity_names:
            without_value = totals.devices_without_value[quantity] + lvs_totals.devices_without_value[quantity]
            if without_value:
                uncompared.append(f"Σ {quantity} of class {class_name}: no value of {first_names(without_value)}")
            elif not math.isclose(totals.sums[quantity], lvs_totals.sums[quantity], rel_tol=DEVICE_TOTAL_TOLERANCE):
                problems.append(f"the schematic has Σ {quantity} = {'%.9g' % totals.sums[quantity]} "
                                f"of class {class_name}, the LVS netlist {'%.9g' % lvs_totals.sums[quantity]}")
    if uncompared:
        warning("The device class check leaves out these totals, as devices have no value for them "
                "(e.g. of the schematic, which leaves a parameter to the model's default):\n" +
                '\n'.join(f"  - {u}" for u in uncompared))
    presence_only = sorted(c for c, p in parameters_by_class_name.items() if not p.quantity_names)
    if presence_only:
        info(f"The device class check compares only the presence of these classes, "
             f"as their device model mappings give no totals: {', '.join(presence_only)}")
    return problems
