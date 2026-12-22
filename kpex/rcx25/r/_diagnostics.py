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

"""Diagnostic markers of the resistor networks, in integer database units, without KLayout.

An adapter renders them (see kpex.klayout.diagnostic_markers). Boxes attached to nodes are
copied from the result. Point markers extend five database units on either side of the pin
or node for visibility, within the native coordinates.
"""

from typing import Iterator, Mapping

from kpex_protobuf.kpex.geometry.shapes_pb2 import Box, Path, Point
from kpex_protobuf.kpex.layout.location_pb2 import Location
from kpex_protobuf.kpex.r.r_network_pb2 import RElement, RNetwork, RNode
from kpex_protobuf.kpex.result.diagnostic_markers_pb2 import DiagnosticCategory, DiagnosticMarker, DiagnosticShape
from kpex_protobuf.kpex.result.pex_result_pb2 import RExtractionResult
from ...klayout.native_coordinates import NATIVE_COORDINATE_MAX, NATIVE_COORDINATE_MIN

# NOTE: of the path of a resistor between the centers of its nodes, in database units
ELEMENT_MARKER_WIDTH = 5


def point_marker_box(point: Point) -> Box:
    """
    :param point: within the native coordinates, e.g. the label point of a pin at the layout bounds, which the side halo
                  can keep closer to their ends than the marker extends (see check_side_halo)
    :return: the marker of the point, five database units on either side of it, cut at the ends of the native
             coordinates
    """
    radius = 5

    def native(coordinate: int) -> int:
        return min(max(coordinate, NATIVE_COORDINATE_MIN), NATIVE_COORDINATE_MAX)

    return Box(lower_left=Point(x=native(point.x - radius), y=native(point.y - radius)),
               upper_right=Point(x=native(point.x + radius), y=native(point.y + radius)),
               net=point.net)


def _node_box(node: RNode) -> Box:
    match node.location.kind:
        case Location.LOCATION_KIND_POINT:
            return point_marker_box(node.location.point)
        case Location.LOCATION_KIND_BOX:
            return node.location.box
        case _:
            raise NotImplementedError(f"Resistance marker for location kind {node.location.kind!r}")


def _center(box: Box) -> Point:
    """
    NOTE: rounded down to the database unit at half of it, as KLayout's Box.center does
    """
    return Point(x=(box.lower_left.x + box.upper_right.x) // 2, y=(box.lower_left.y + box.upper_right.y) // 2)


def node_marker(node: RNode) -> DiagnosticMarker:
    match node.node_kind:
        case RNode.KIND_UNSPECIFIED:
            kind = '???'
        case RNode.KIND_PIN:
            kind = 'Pin'
        case RNode.KIND_DEVICE_TERMINAL:
            kind = 'Device Terminal'
        case RNode.KIND_WIRE_JUNCTION:
            kind = 'Wire Junction'
        case RNode.KIND_VIA_JUNCTION:
            kind = 'Via Junction'
        case RNode.KIND_EXCLUSION_PORT:
            kind = 'Exclusion Port'
        case _:
            raise NotImplementedError(f"Resistance marker for node kind {node.node_kind!r}")
    return DiagnosticMarker(title=f"[{kind}] {node.node_name}, port net {node.net_name}, layer {node.layer_name}",
                            shapes=[DiagnosticShape(kind=DiagnosticShape.BOX, box=_node_box(node))])


def element_marker(element: RElement, nodes: Mapping[int, RNode]) -> DiagnosticMarker:
    """Resolve both ends by ID within this network, and join the centers of their boxes."""
    a = nodes[element.node_a.node_id]
    b = nodes[element.node_b.node_id]
    if element.resistance >= 0.001:
        resistance = f"{round(element.resistance, 3)} Ω"
    else:
        resistance = f"{round(element.resistance * 1000.0, 6)} mΩ"
    path = Path(points=[_center(_node_box(a)), _center(_node_box(b))], width=ELEMENT_MARKER_WIDTH)
    return DiagnosticMarker(title=f"{a.node_name} ({a.layer_name}) ↔︎ {b.node_name} ({b.layer_name}): {resistance}",
                            shapes=[DiagnosticShape(kind=DiagnosticShape.PATH, path=path)])


def network_diagnostics(network: RNetwork) -> DiagnosticCategory:
    """
    :return: the category of the net, with the markers of its nodes and resistors
    """
    nodes = {node.node_id: node for node in network.nodes}
    return DiagnosticCategory(name=f"Net {network.net_name}", categories=[
        DiagnosticCategory(name='Nodes', markers=[node_marker(node) for node in network.nodes]),
        DiagnosticCategory(name='Elements', markers=[element_marker(element, nodes) for element in network.elements]),
    ])


def resistance_diagnostics(result: RExtractionResult) -> Iterator[DiagnosticCategory]:
    """
    :return: a category of each resistor network, in their order, each as it is needed,
             so that a large result needs the memory of the markers of one network only
    """
    return (network_diagnostics(network) for network in result.networks)
