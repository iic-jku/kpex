#
# --------------------------------------------------------------------------------
# SPDX-FileCopyrightText: 2024-2025 Martin Jan Köhler and Harald Pretl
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
from __future__ import annotations

import re
from types import MappingProxyType
from typing import *

import klayout.db as kdb

from ..log import (
    info,
    warning,
)
from ._summary import ParasiticElements
from .extraction_results import ExtractionSummary
from ..types import NetName
from ..device_models import DeviceModels
from ..klayout.netlist_expander import remove_devices
from ..klayout.parasitic_device_classes import PARASITIC_CAPACITOR_CLASS_NAME, PARASITIC_RESISTOR_CLASS_NAME
from ..schematic_names import schematic_port_order_warning, schematic_port_places


class RCX25NetlistExpander:
    @staticmethod
    def is_whiteboxed(device_class_name: str, device_models: DeviceModels) -> bool:
        """
        :param device_class_name: an LVS device class
        :return: whether white-box mode (--blackbox n) removes the devices of the class,
                 as their capacitances are extracted from their plates and fingers (e.g. MIM and MOM caps)

        NOTE: the kind of their device model tells, not the LVS device class:
              e.g. sky130A reads VPP caps with 4 terminals as MOS4,
              while the MOS capacitors and varactors are capacitor classes,
              whose capacitance (of the gate oxide) the extraction doesn't have
        """
        return device_class_name in device_models.metal_capacitor_class_names

    @staticmethod
    def white_boxed_device_ids(circuit: kdb.Circuit,
                               device_models: DeviceModels,
                               blackbox_devices: bool,
                               removed_device_ids: Collection[int]) -> List[int]:
        """
        :param removed_device_ids: of the devices that the netlists leave out (of cut cells)
        :return: of the other devices of the circuit, those that white-box mode removes (see is_whiteboxed),
                 none without it, in ascending order
        """
        if blackbox_devices:
            return []
        return sorted(device.id() for device in circuit.each_device()
                      if device.id() not in removed_device_ids
                      and RCX25NetlistExpander.is_whiteboxed(device.device_class().name, device_models))

    @staticmethod
    def expand(extracted_netlist: kdb.Netlist,
               top_cell_name: str,
               summary: ExtractionSummary,
               substrate_net_name: Optional[str] = None,
               removed_device_ids: Collection[int] = (),
               white_boxed_device_ids: Collection[int] = (),
               nets_only_named_by_cut_cells: Collection[NetName] = (),
               schematic_port_names: Sequence[str] = (),
               schematic_net_names: Mapping[int, str] = MappingProxyType({}),
               elements: Optional[ParasiticElements] = None) -> kdb.Netlist:
        """
        :param substrate_net_name: the net the capacitances to the substrate are on
                                   (see KLayoutExtractionContext.substrate_net_name),
                                   created if the netlist has none, and a port if it has no pin
        :param removed_device_ids: the devices to leave out, as a model has them (of cut cells)
        :param white_boxed_device_ids: the devices to leave out, as the capacitances have them from their plates
                                       (see white_boxed_device_ids)
        :param nets_only_named_by_cut_cells: the nets whose labels are all labels of the cut cells
                                             (see Exclusions.is_only_named_by_cut_cells)
        :param schematic_port_names: the top-level port order (see SchematicNames.port_names): each port takes
                                     the place of its schematic port (see schematic_port_places), the others
                                     follow, sorted by name, with a warning where ports shift against those of
                                     the schematic (see schematic_port_order_warning);
                                     without any, sort by name, ignoring case then comparing exact spelling
        :param schematic_net_names: of the nets of the extracted netlist, by cluster ID (see SchematicNames.net_names)
        :param summary: of the extraction result, shared with other netlist outputs and checks
        :param elements: of the summary if the caller has them, as sorting them takes seconds for a large layout
        """
        expanded_netlist: kdb.Netlist = extracted_netlist.dup()
        top_circuit: kdb.Circuit = expanded_netlist.circuit_by_name(top_cell_name)

        extracted_circuit = extracted_netlist.circuit_by_name(top_cell_name)
        for device in extracted_circuit.each_device():
            if device.id() in white_boxed_device_ids:
                info(f"Removing whiteboxed device {device.name or device.expanded_name()}")
        remove_devices(extracted_circuit, top_circuit, {*removed_device_ids, *white_boxed_device_ids})

        # create capacitor device class
        cap = kdb.DeviceClassCapacitor()
        # cap.name = 'KPEX_CAP'
        cap.name = PARASITIC_CAPACITOR_CLASS_NAME
        cap.description = "Extracted by KPEX/2.5D"
        expanded_netlist.add(cap)

        # create resistor device class
        res = kdb.DeviceClassResistor()
        # res.name = 'KPEX_RES'
        res.name = PARASITIC_RESISTOR_CLASS_NAME
        res.description = "Extracted by KPEX/2.5D"
        expanded_netlist.add(res)

        fc_gnd_net = top_circuit.create_net('FC_GND')  # create GROUND net

        cap_items, res_items = elements if elements is not None else ParasiticElements.of_summary(summary)

        # build table: name -> net
        name2net: Dict[str, kdb.Net] = {n.expanded_name(): n for n in top_circuit.each_net()}

        def add_net_if_needed(net_name: str):
            if net_name in name2net:
                return
            name2net[net_name] = top_circuit.create_net(net_name)

        # NOTE: the substrate net is a port, which the capacitances to the substrate need,
        #       also if the LVS netlist has it without pin or not at all
        #       (e.g. IHP's global net sub! in a metal test pattern without taps)
        if substrate_net_name is not None and any(substrate_net_name in (key.net1, key.net2) for key, _ in cap_items):
            substrate_net = name2net.get(substrate_net_name)
            if substrate_net is None:
                substrate_net = top_circuit.create_net(substrate_net_name)
                name2net[substrate_net_name] = substrate_net
            if substrate_net.pin_count() == 0:
                top_circuit.connect_pin(top_circuit.create_pin(substrate_net_name), substrate_net)

        # add additional nets for new nodes (e.g. created during R extraction of vias)
        for key, _ in cap_items:
            add_net_if_needed(key.net1)
            add_net_if_needed(key.net2)
        for key, _ in res_items:
            add_net_if_needed(key.net1)
            add_net_if_needed(key.net2)

        # connect each device terminal to its node of the resistor network (#211 §6),
        # a terminal without one stays on its net, which a node of the resistor network carries
        for key, node_name in sorted(summary.device_terminal_nodes.items()):
            device = top_circuit.device_by_id(key.device_id)
            if device is None:  # e.g. removed, as whiteboxed
                continue
            add_net_if_needed(node_name)
            device.connect_terminal(key.terminal_id, name2net[node_name])

        def cluster_id(net: Optional[kdb.Net]) -> int:
            # NOTE: 0 for a net of no LVS net, e.g. a new substrate net
            return net.cluster_id if net is not None else 0

        # the port name, the net of the port, and the cluster ID of the LVS net it is a port of (see
        # schematic_port_places), 0 for a port of an exclusion marker, which the schematic lacks
        ports: List[Tuple[str, Optional[kdb.Net], int]]
        exclusion_port_names = {name for names in summary.exclusion_ports.values() for name in names}
        # the pin of a net of several labels (e.g. A,B) becomes a port per label (#211 §11), in every mode (#1063)
        if summary.label_ports:
            ports = []
            nets_with_pin: Set[str] = set()
            for pin in top_circuit.each_pin():
                net = top_circuit.net_for_pin(pin.id())
                port_names = summary.label_ports.get(net.expanded_name(), None) if net else None
                if port_names is None:
                    ports.append((pin.name(), net, cluster_id(net)))
                    continue
                nets_with_pin.add(net.expanded_name())
                # NOTE: a net that only exclusion blocks give other ports stays a port, as what instantiates this
                #       connects it, also if its label has no pin shape, unless only a cut cell names it,
                #       and the substrate net also if no label names it, as its node has its capacitances
                if pin.name() not in port_names and \
                        set(port_names) <= set(summary.exclusion_ports.get(net.expanded_name(), ())) and \
                        (net.expanded_name() == substrate_net_name
                         or net.expanded_name() not in nets_only_named_by_cut_cells):
                    ports.append((pin.name(), net, cluster_id(net)))
                for port_name in port_names:
                    add_net_if_needed(port_name)
                    ports.append((port_name, name2net[port_name],
                                  0 if port_name in exclusion_port_names else cluster_id(net)))
            # NOTE: a net without a label has its ports at exclusion markers only
            for net_name, port_names in sorted(summary.exclusion_ports.items()):
                if net_name not in nets_with_pin:
                    for port_name in summary.label_ports[net_name]:
                        add_net_if_needed(port_name)
                        ports.append((port_name, name2net[port_name], 0))
        else:
            ports = []
            for pin in top_circuit.each_pin():
                net = top_circuit.net_for_pin(pin.id())
                ports.append((pin.name(), net, cluster_id(net)))

        # NOTE: the SPICE writer emits net names, which may differ from KLayout pin names,
        #       and several labels can remain a single exported port, e.g. one without a pin shape (P|Q, #405)
        exported_names = [net.expanded_name() if net is not None else pin_name for pin_name, net, _ in ports]
        places = schematic_port_places(ports=[(name, net_id) for name, (_, _, net_id) in zip(exported_names, ports)],
                                       schematic_port_names=schematic_port_names,
                                       schematic_net_names=schematic_net_names)

        def port_key(index: int) -> Tuple[int, str, str, str]:
            place = places[index]
            name = exported_names[index]
            return len(schematic_port_names) if place is None else place, name.casefold(), name, ports[index][0]

        order = sorted(range(len(ports)), key=port_key)
        order_warning = schematic_port_order_warning(ports=[(exported_names[index], places[index]) for index in order],
                                                     schematic_port_names=schematic_port_names)
        if order_warning is not None:
            warning(order_warning)

        for pin in list(top_circuit.each_pin()):
            top_circuit.remove_pin(pin.id())
        for index in order:
            port_name, net, _ = ports[index]
            pin = top_circuit.create_pin(port_name)
            if net is not None:
                top_circuit.connect_pin(pin, net)

        for idx, (key, cap_value_femto) in enumerate(cap_items):
            net1 = name2net[key.net1]
            net2 = name2net[key.net2]

            cap_value_farad = cap_value_femto / 1e15

            c: kdb.Device = top_circuit.create_device(cap, f"ext_{idx+1}")
            c.connect_terminal('A', net1)
            c.connect_terminal('B', net2)
            c.set_parameter('C', cap_value_farad)
            if net1 == net2:
                warning(f"Invalid attempt to create cap {c.name} between "
                        f"same net {net1} with value {'%.12g' % cap_value_femto} fF")

        for idx, (key, res_value) in enumerate(res_items):
            net1 = name2net[key.net1]
            net2 = name2net[key.net2]

            r: kdb.Device = top_circuit.create_device(res, f"ext_{idx+1}")
            r.connect_terminal('A', net1)
            r.connect_terminal('B', net2)
            r.set_parameter('R', res_value)
            if net1 == net2:
                warning(f"Invalid attempt to create resistor {r.name} between "
                        f"same net {net1} with value {'%.12g' % res_value}")

        return expanded_netlist
