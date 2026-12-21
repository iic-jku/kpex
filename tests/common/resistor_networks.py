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
Resistor networks of synthetic wires for extraction results, without KLayout
"""

from __future__ import annotations

from typing import List, Tuple, TYPE_CHECKING

import kpex_protobuf.kpex.layout.location_pb2 as location_pb2
import kpex_protobuf.kpex.r.r_network_pb2 as r_network_pb2

if TYPE_CHECKING:
    import kpex_protobuf.kpex.result.pex_result_pb2 as pex_result_pb2


def add_wire_network(r_result: pex_result_pb2.RExtractionResult,
                     net_name: str,
                     layer_name: str,
                     nodes: List[Tuple[int, int, str]]):
    """
    The resistor network of a wire, each node joined to the one before

    :param r_result: of extraction results, before their first capacitance (see CellExtractionResults)
    :param nodes: (x, y, node name) of a pin (the first node) and wire junctions
    """
    K = r_network_pb2.RNode.Kind
    network = r_result.networks.add(net_name=net_name)
    for node_id, (x, y, node_name) in enumerate(nodes, start=1):
        node = network.nodes.add(node_id=node_id, node_name=node_name, layer_name=layer_name,
                                 node_kind=K.KIND_PIN if node_id == 1 else K.KIND_WIRE_JUNCTION)
        if node_id > 1:
            node.net_name = f"{net_name}.{node_name}"
        node.location.kind = location_pb2.Location.Kind.LOCATION_KIND_POINT
        node.location.point.x, node.location.point.y = x, y
        if node_id > 1:
            element = network.elements.add(resistance=10.0)
            element.node_a.node_id = node_id - 1
            element.node_b.node_id = node_id
