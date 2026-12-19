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
Resistor networks for the KLayout resistance solver in place of KLayout's (klayout.pex.RNetwork), with the
resistors given by the test, between KLayout's nodes
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, List, Optional

import klayout.pex as klp


@dataclass(frozen=True)
class Resistor:
    """
    A resistor between two nodes, like KLayout's elements (klayout.pex.RElement)
    """
    node_a: klp.RNode
    node_b: klp.RNode
    value: float

    def a(self) -> klp.RNode:
        return self.node_a

    def b(self) -> klp.RNode:
        return self.node_b

    def resistance(self) -> float:
        return self.value


@dataclass(frozen=True)
class ResistorNetwork:
    """
    Nodes and the resistors between them, like KLayout's resistor network (klayout.pex.RNetwork)
    """
    nodes: List[klp.RNode]
    resistors: List[Resistor]
    # NOTE: the one of KLayout's nodes, which stay valid only as long as it exists
    klayout_network: Optional[klp.RNetwork] = None

    def each_node(self) -> Iterator[klp.RNode]:
        return iter(self.nodes)

    def each_element(self) -> Iterator[Resistor]:
        return iter(self.resistors)
