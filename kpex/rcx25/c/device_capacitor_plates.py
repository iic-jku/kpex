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
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Any, FrozenSet, Optional, Protocol, Set, TYPE_CHECKING

from kpex.common.connectivity_snapshot import snapshot_top_circuit
from kpex.types import DEVICE_CAPACITOR_PLATE_PROPERTY, NetName

if TYPE_CHECKING:
    from kpex_protobuf.kpex.connectivity.connectivity_snapshot_pb2 import ExtractionConnectivity
    from .device_capacitance_checks import DeviceCapacitanceChecks


class Shape(Protocol):
    """
    A polygon or an edge with its properties, e.g. of KLayout
    """
    def property(self, name: str, /) -> Any:
        ...


@dataclass
class DeviceCapacitorPlates:
    """
    The plates of the black-boxed capacitor devices, whose models have the capacitances between them
    (the shapes of KIND_DEVICE_CAPACITOR_PLATE, e.g. the fingers of a MOM cap),
    but not their capacitances to other nets (e.g. the substrate, a wire across), which are extracted.
    Unless the substrate is a terminal of the device: then its model has them too (e.g. a VPP cap).

    NOTE: a pair of plates is of a device if its nets are the terminal nets of a device,
          and not e.g. a wire of another net across the device, which is on its plate layers too
    """

    # the nets of the terminals of each device
    terminal_net_pairs: Set[FrozenSet[NetName]] = field(default_factory=set)
    checks: Optional[DeviceCapacitanceChecks] = None

    @classmethod
    def from_snapshot(cls,
                      snapshot: ExtractionConnectivity,
                      device_class_names: Set[str],
                      checks: Optional[DeviceCapacitanceChecks] = None) -> DeviceCapacitorPlates:
        """
        :param device_class_names: the device classes of the capacitors (e.g. the metal capacitors),
                                   whose terminal on the substrate net has the substrate shapes as a plate
        """
        terminal_net_pairs: Set[FrozenSet[NetName]] = set()
        circuit = snapshot_top_circuit(snapshot)
        class_ids = {c.id for c in snapshot.device_classes if c.name in device_class_names}
        names = {net.id: net.name for net in circuit.nets}
        for device in circuit.devices:
            if device.device_class_id not in class_ids:
                continue
            # A terminal with ID 0 for its net is unconnected. Shorted terminals name only one plate.
            net_names = sorted({names[net_id] for net_id in device.terminal_net_ids if net_id})
            terminal_net_pairs.update(frozenset(pair) for pair in combinations(net_names, 2))
        return cls(terminal_net_pairs=terminal_net_pairs, checks=checks)

    def are_plates_of_a_device(self, shape1: Shape, net1: NetName, shape2: Shape, net2: NetName) -> bool:
        """
        :return: whether the shapes are plates of a device between their nets,
                 whose model has the capacitance between them
        """
        return bool(shape1.property(DEVICE_CAPACITOR_PLATE_PROPERTY)) and \
               bool(shape2.property(DEVICE_CAPACITOR_PLATE_PROPERTY)) and \
               frozenset((net1, net2)) in self.terminal_net_pairs

    def is_plate_edge_of_a_device(self, edge: Shape, net1: NetName, net2: NetName) -> bool:
        """
        :return: whether the edge is one of a plate of a device between the nets,
                 whose model has the fringe from it to the other plate, also where that is metal beyond the device
                 (e.g. the perimeter capacitance of a MIM cap, whose bottom plate encloses the top plate)
        """
        return bool(edge.property(DEVICE_CAPACITOR_PLATE_PROPERTY)) and \
               frozenset((net1, net2)) in self.terminal_net_pairs
