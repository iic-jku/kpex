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
The resistor network of one net, as a solver computes it from the shapes of the net, without KLayout types

RExtractor prepares the problem of each net, e.g. split at exclusion markers, and turns the network into the result
(see protos/kpex/r/r_network.proto): it names, orders and joins the nodes. A solver only places the nodes on the
shapes and computes the resistances between them.
"""

from dataclasses import dataclass
import enum
import math
from typing import Dict, Mapping, Optional, Protocol, Sequence, Set, Tuple

from kpex.common.planar_geometry import GridBox, GridPoint, GridPolygon
from kpex.rcx25.r._materials import RExtractionTechError
from kpex.types import NetName
from kpex_protobuf.kpex.request.pex_request_pb2 import RExtractionLayers


class TerminalContact(enum.Enum):
    """
    Where a rectangular polygon terminal contacts its conductor, as an ideal contact, instead of at its center. The
    center line of a rectangle of odd width lies between two database units
    """
    LINE_ALONG_X = 'line along x'  # the center line of the rectangle
    LINE_ALONG_Y = 'line along y'
    AREA = 'area'


@dataclass(frozen=True)
class ResistanceProblem:
    """
    The conductor and via shapes of one net, and the terminals its network connects. Coordinates are database units.
    The shapes and terminals are by the IDs of the layers, which give the sheet resistance of each conductor,
    and the resistance and the conductors of each via. A resistance of 0 joins ideally.
    """
    net_name: NetName  # for messages
    database_unit_um: float
    layers: RExtractionLayers  # not to be modified, as the problems of all nets share it
    shapes: Mapping[int, Sequence[GridPolygon]]  # of the conductors and vias of layers, which can overlap
    point_terminals: Mapping[int, Sequence[GridPoint]]
    polygon_terminals: Mapping[int, Sequence[GridPolygon]]
    # NOTE: of the polygon terminals that contact their conductor elsewhere than at their center, by layer and index,
    #       e.g. of a MOSFET gate along a line across its channel (see RExtractor.terminal_contacts)
    terminal_contacts: Mapping[int, Mapping[int, TerminalContact]]


class ResistanceNodeKind(enum.Enum):
    """The nodes of each layer of the result are in the order of these values (see RExtractor.ordered_nodes)"""
    INTERNAL = 1
    POLYGON_TERMINAL = 2
    POINT_TERMINAL = 3


@dataclass(frozen=True)
class ResistanceNode:
    node_id: int  # unique within the network
    kind: ResistanceNodeKind
    layer_id: int
    terminal_index: Optional[int]  # of a terminal: its index in the terminals of its kind on its layer
    location: GridBox  # what the node stands for, in database units


@dataclass(frozen=True)
class ResistanceElement:
    node_id_a: int
    node_id_b: int
    # NOTE: Ω, finite, 0 for an ideal connection. It can be negative: KLayout's tessellation gives negative ones
    #       between some of its nodes, e.g. of the ring of diagonal vias in tests/klayout/rex_core_test.py
    resistance: float


@dataclass(frozen=True)
class ResistanceNetwork:
    """The nodes of the shapes of a net, with the resistances between them. Unconnected nodes can still carry
    capacitance."""
    nodes: Tuple[ResistanceNode, ...]
    elements: Tuple[ResistanceElement, ...]


class ResistanceSolver(Protocol):
    def solve(self, problem: ResistanceProblem) -> ResistanceNetwork:
        """
        :return: one node for each terminal on a shape of its layer
        :raise RExtractionTechError: if the solver fails, naming it and the net
        """
        ...


def check_network(problem: ResistanceProblem, network: ResistanceNetwork):
    """
    :raise RExtractionTechError: if the network is no network of the problem, e.g. an element joins an unknown node
    """
    source = f"The resistance network of net {problem.net_name}"
    terminals: Dict[ResistanceNodeKind, Mapping[int, Sequence]] = {
        ResistanceNodeKind.POINT_TERMINAL: problem.point_terminals,
        ResistanceNodeKind.POLYGON_TERMINAL: problem.polygon_terminals,
    }
    layer_ids = {conductor.layer.id for conductor in problem.layers.conductors} | \
                {via.layer.id for via in problem.layers.vias}
    node_ids: Set[int] = set()
    # NOTE: a terminal is one of its kind, layer and index, e.g. of two pins with the same label
    terminal_node_ids: Dict[Tuple[ResistanceNodeKind, int, int], int] = {}
    for node in network.nodes:
        if node.node_id in node_ids:
            raise RExtractionTechError(f"{source} has more than one node {node.node_id}")
        node_ids.add(node.node_id)
        if node.layer_id not in layer_ids:
            raise RExtractionTechError(f"{source} has node {node.node_id} on unknown layer {node.layer_id}")
        match node.kind:
            case ResistanceNodeKind.INTERNAL:
                if node.terminal_index is not None:
                    raise RExtractionTechError(f"{source} has internal node {node.node_id} "
                                               f"of terminal {node.terminal_index}")
            case ResistanceNodeKind.POINT_TERMINAL | ResistanceNodeKind.POLYGON_TERMINAL:
                count = len(terminals[node.kind].get(node.layer_id, ()))
                kind = node.kind.name.lower().replace('_', ' ')
                if node.terminal_index is None or not 0 <= node.terminal_index < count:
                    raise RExtractionTechError(f"{source} has node {node.node_id} of terminal {node.terminal_index}, "
                                               f"but layer {node.layer_id} has {count} {kind}s")
                other = terminal_node_ids.setdefault((node.kind, node.layer_id, node.terminal_index), node.node_id)
                if other != node.node_id:
                    raise RExtractionTechError(f"{source} has nodes {other} and {node.node_id} of {kind} "
                                               f"{node.terminal_index} on layer {node.layer_id}, but needs one")
            case _:
                raise NotImplementedError(f"Checking resistance network node of kind {node.kind!r}")
    for element in network.elements:
        for node_id in (element.node_id_a, element.node_id_b):
            if node_id not in node_ids:
                raise RExtractionTechError(f"{source} has an element at unknown node {node_id}")
        if not math.isfinite(element.resistance):
            raise RExtractionTechError(f"{source} has a resistance of {element.resistance} Ω between nodes "
                                       f"{element.node_id_a} and {element.node_id_b}, but needs a finite one")
