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

"""
The reduced netlist of the field-solver engines (FasterCap, FastCap2, #738):
their parasitic capacitors reduced exactly to the nets a simulation can observe, the rest as it is.

Reduced:
    - only the parasitic capacitors KPEX added to the top circuit (device class PEX_CAP);
      the devices of the LVS netlist stay as they are, none are combined
    - parallel capacitors add up, a capacitor within one net is dropped, as it has no effect
    - every capacitor-only net is eliminated exactly, by the capacitive star-mesh
      (see rc_reduction.eliminate_capacitor_only_node): the capacitances between the other nets
      are the Schur complement of the capacitance matrix, at every frequency.
      E.g. a plate between two nets becomes their series capacitance, and floating nets
      that couple to only one observable net leave nothing
    - without a degree limit: the matrix of a field solver is dense, so an elimination adds no capacitors
    - then the capacitors below a threshold are left out (the expanded netlist keeps them)

Observable, and never eliminated, is a net with a pin, a subcircuit pin, a terminal of another device
(e.g. of the LVS netlist), or a name SPICE reads as ground (see GROUND_NODE_NAMES).

Not by KLayout's Netlist.combine_devices(), which on a copy of a netlist merges devices
of different classes by the rules of one of them (KLayout/klayout#2577).

The reduced capacitors are written as Cred_<n> (see NetlistPrinter), as the RC reduction names its
capacitors (see spice_rc_netlist), in the order of the names of their nets.
"""

from __future__ import annotations

import math
from typing import *

import klayout.db as kdb

from ..log import (
    info,
)
from ..netlist.rc_network import RCNetwork
from ..netlist.rc_reduction import eliminate_capacitor_only_nodes
from ..netlist.spice_rc_netlist import REDUCED_CAPACITOR_PREFIX, unused_names
from ..netlist.spice_syntax import GROUND_NODE_NAMES
from ..util.unit_formatter import format_spice_number
from .parasitic_device_classes import PARASITIC_CAPACITOR_CLASS_NAME


CAPACITOR_ELEMENT_LETTER = 'C'
"""NetlistPrinter writes a parasitic capacitor as this letter followed by the device name"""


class NetlistReducer:
    @staticmethod
    def reduce(netlist: kdb.Netlist,
               top_cell_name: str,
               cap_threshold: float = 0.05e-15) -> kdb.Netlist:
        """
        :param netlist: stays as it is
        :param cap_threshold: [F] the reduced capacitors below it are left out
        :return: a copy of the netlist, with the parasitic capacitors of the top circuit reduced (see the module docs)
        :raises ValueError: for a parasitic capacitance that is negative or not finite
        """
        reduced_netlist: kdb.Netlist = netlist.dup()
        top_circuit: kdb.Circuit = reduced_netlist.circuit_by_name(top_cell_name)

        # NOTE: a node per net, named by the index of the net: a kdb.Net has no identity to look it up by,
        #       and RCNetwork's names are case-insensitive, kdb's are not
        nets: List[kdb.Net] = list(top_circuit.each_net())
        network = RCNetwork()
        observable_net_indices: List[int] = []
        first_net_index_by_device_id: Dict[int, int] = {}
        for net_index, net in enumerate(nets):
            observable = net.pin_count() > 0 or net.subcircuit_pin_count() > 0 \
                or net.expanded_name().casefold() in GROUND_NODE_NAMES
            for terminal in net.each_terminal():
                # NOTE: the capacitors of the LVS netlist (e.g. MIM, MOM) stay, they may have no C parameter (#203)
                if terminal.device_class().name != PARASITIC_CAPACITOR_CLASS_NAME:
                    observable = True
                    continue
                device = terminal.device()
                device_id = device.id()
                other_net_index = first_net_index_by_device_id.pop(device_id, None)
                if other_net_index is None:
                    first_net_index_by_device_id[device_id] = net_index
                    continue
                capacitance = device.parameter('C')
                if not math.isfinite(capacitance) or capacitance < 0.0:
                    raise ValueError(f"Parasitic capacitor {device.expanded_name()} has capacitance "
                                     f"{capacitance!r}, it must be finite and ≥ 0")
                network.add(network.node(str(other_net_index)), network.node(str(net_index)),
                            capacitance=capacitance)
            if observable:
                observable_net_indices.append(net_index)
        for net_index in observable_net_indices:
            node = network.find_node(str(net_index))
            if node is not None:
                network.protect(node)

        # NOTE: no node has more neighbours than the network has nodes
        eliminated_net_count = eliminate_capacitor_only_nodes(network, max_degree=len(network.nodes()))

        parasitic_capacitors: List[kdb.Device] = []
        other_device_names: List[str] = []
        for device in top_circuit.each_device():
            if device.device_class().name == PARASITIC_CAPACITOR_CLASS_NAME:
                parasitic_capacitors.append(device)
            else:
                other_device_names.append(f"{CAPACITOR_ELEMENT_LETTER}{device.expanded_name()}")
        for device in parasitic_capacitors:
            top_circuit.remove_device(device)

        net_names = [net.expanded_name() for net in nets]

        def net_key(net_index: int) -> Tuple[str, str, int]:
            name = net_names[net_index]
            return name.casefold(), name, net_index

        capacitors: List[Tuple[int, int, float]] = []
        for node1, node2, branch in network.edges():
            net_index1, net_index2 = sorted((int(network.name(node1)), int(network.name(node2))), key=net_key)
            capacitors.append((net_index1, net_index2, branch.capacitance))
        capacitors.sort(key=lambda capacitor: (net_key(capacitor[0]), net_key(capacitor[1])))

        capacitor_class = reduced_netlist.device_class_by_name(PARASITIC_CAPACITOR_CLASS_NAME)
        # NOTE: skipping the names of the other devices as written, should they be capacitors
        names = unused_names(REDUCED_CAPACITOR_PREFIX, other_device_names)
        left_out_count = 0
        for net_index1, net_index2, capacitance in capacitors:
            if capacitance < cap_threshold:
                left_out_count += 1
                continue
            device = top_circuit.create_device(capacitor_class,
                                               next(names).removeprefix(CAPACITOR_ELEMENT_LETTER))
            device.connect_terminal('A', nets[net_index1])
            device.connect_terminal('B', nets[net_index2])
            device.set_parameter('C', capacitance)

        info(f"Reduced {len(parasitic_capacitors)} parasitic capacitors to {len(capacitors) - left_out_count}: "
             f"eliminated {eliminated_net_count} capacitor-only nets, "
             f"left out {left_out_count} capacitors below {format_spice_number(cap_threshold)}F")
        return reduced_netlist
