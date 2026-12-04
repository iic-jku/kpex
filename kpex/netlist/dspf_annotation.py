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
Back-annotates the parasitics of a DSPF netlist onto the subcircuit of the same name in a schematic netlist
(#702): the subcircuit keeps its ports, elements and parameters, but each net of the DSPF netlist becomes
its resistor network, with its capacitors, and each instance of the DSPF netlist is reconnected to its pins.

What the annotation settles:
    - names: the nets and instances of the DSPF netlist (as dspf_name escapes them) are those of the schematic,
      all names regardless of case, as SPICE reads them, also those of the nodes within the DSPF netlist
    - the node of a net that keeps the schematic's name: the one named after the net (e.g. a pin),
      else its first internal node (*|S), else its first instance pin (*|I)
    - a ground net (*|GROUND_NET) the schematic has no node of is ground (0), as is a node 0 or gnd
    - terminals: the terminals of an element take the pins of its instance in the order of the instance line,
      of the same device, but the pins of equivalent terminals (see EQUIVALENT_TERMINAL_NAMES) exchanged
      where only that matches the schematic's nets, as LVS matches them either way (e.g. D and S of a MOS)
    - other nodes of the DSPF netlist keep their names (e.g. N0:D, net1:3)
    - the other lines of the schematic stay as written, the elements of the subcircuit that the DSPF netlist
      has no instance of stay on their nodes (e.g. a voltage source to measure a current)

NOTE: imports neither KLayout nor generated protobuf code, so that format-only paths can use it
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import *

from .dspf_reader import unescaped_name
from .dspf_writer import DSPFElement, DSPFNet, DSPFNetlist, dspf_number
from .spice_syntax import GROUND_NODE_NAMES, SpiceLine, element_terminals, spice_lines, subcircuit_ports


# NOTE: the terminals that KLayout's LVS matches either way (see DeviceClass.equivalent_terminal_id),
#       by the names of the terminals of its device classes, which the instance pins of KPEX's DSPF netlists have:
#       drain and source of a MOS, the two terminals of a resistor, capacitor or inductor,
#       not those of a diode or bipolar transistor. The pins of other terminal names stay in their order
EQUIVALENT_TERMINAL_NAMES: Tuple[Tuple[str, str], ...] = (('D', 'S'), ('A', 'B'))


class AnnotationError(Exception):
    """
    The schematic and the DSPF netlist don't match, e.g. a net or an instance of the DSPF netlist
    the schematic doesn't have
    """
    pass


@dataclass(frozen=True)
class AnnotationSummary:
    subcircuit_name: str  # as the schematic has it
    net_count: int
    instance_count: int
    resistor_count: int
    capacitor_count: int


def annotated_netlist_path(schematic_path: str) -> str:
    base, extension = os.path.splitext(schematic_path)
    return f"{base}_annotated{extension or '.spice'}"


_GROUND_KEY = '0'


def _key(node: str) -> str:
    """
    The node regardless of case, ground as 0, as ngspice reads gnd
    """
    return _GROUND_KEY if node.casefold() in GROUND_NODE_NAMES else node.casefold()


def _statement_keyword(line: SpiceLine) -> str:
    return line.text.split(maxsplit=1)[0].lower() if line.text else ''


@dataclass
class _Subcircuit:
    """
    The lines of the subcircuit in the schematic, without those of the subcircuits it defines
    """
    name: str
    end: int  # the index of its .ENDS line
    ports: List[str]
    elements: List[int]  # the indices of its element lines


def _subcircuits(lines: Sequence[SpiceLine], name: str) -> List[_Subcircuit]:
    """
    :return: the subcircuits of the name, regardless of case, also those defined within others
    """
    found: List[_Subcircuit] = []
    open_subcircuits: List[_Subcircuit] = []
    for index, line in enumerate(lines):
        keyword = _statement_keyword(line)
        if keyword == '.subckt':
            tokens = line.text.split()
            open_subcircuits.append(_Subcircuit(name=tokens[1] if len(tokens) > 1 else '', end=-1,
                                                ports=subcircuit_ports(tokens), elements=[]))
        elif keyword == '.ends' and open_subcircuits:
            subcircuit = open_subcircuits.pop()
            subcircuit.end = index
            if subcircuit.name.casefold() == name.casefold():
                found.append(subcircuit)
        elif keyword and not keyword.startswith('.') and open_subcircuits:
            open_subcircuits[-1].elements.append(index)
    return found


def _global_nodes(lines: Sequence[SpiceLine]) -> List[str]:
    return [node for line in lines if _statement_keyword(line) == '.global' for node in line.text.split()[1:]]


class _Annotation:
    """
    The nodes and instances of the DSPF netlist matched to the subcircuit of the schematic
    """

    def __init__(self, lines: Sequence[SpiceLine], subcircuit: _Subcircuit, dspf: DSPFNetlist):
        self.lines = lines
        self.subcircuit = subcircuit
        self.dspf = dspf
        self.problems: List[str] = []

        self.schematic_nodes: Dict[str, str] = {}  # by key (see _key)
        self.terminals_by_element: Dict[int, List[str]] = {}
        for node in subcircuit.ports:
            self.schematic_nodes.setdefault(_key(node), node)
        for index in subcircuit.elements:
            terminals = element_terminals(lines[index].text)
            self.terminals_by_element[index] = terminals
            for node in terminals:
                self.schematic_nodes.setdefault(_key(node), node)

        # NOTE: the dictionaries of the DSPF netlist's nodes and nets are by key (see _key)
        self.net_by_node: Dict[str, str] = {}
        self.pin_name_by_node: Dict[str, str] = {}  # NOTE: of the instance pins, unescaped, regardless of case
        for net in dspf.nets:
            for node in (net.name, *(p.name for p in net.pins), *(p.node_name for p in net.instance_pins),
                         *(s.name for s in net.subnodes)):
                self.net_by_node.setdefault(_key(node), _key(net.name))
            for pin in net.instance_pins:
                self.pin_name_by_node[_key(pin.node_name)] = unescaped_name(pin.pin_name).casefold()
        for ground_net in dspf.ground_nets:
            self.net_by_node.setdefault(_key(ground_net), _key(ground_net))

        self.node_by_dspf_node: Dict[str, str] = {}  # NOTE: the nodes that get the names of the schematic
        self.schematic_node_by_net: Dict[str, str] = {}
        self._match_nets()
        self.terminal_nodes_by_element: Dict[int, List[str]] = {}
        self._match_instances()
        self._check_names()

    def _schematic_node_of_net(self, net_name: str) -> Optional[str]:
        """
        :return: the schematic's node of the net, ground for a ground net the schematic doesn't have
        """
        name = unescaped_name(net_name)
        node = self.schematic_nodes.get(_key(name), None)
        if node is None and _key(name) in {_key(unescaped_name(g)) for g in self.dspf.ground_nets}:
            node = '0'
        return node

    def _net_node(self, net: DSPFNet, element_nodes: Set[str]) -> str:
        """
        :param element_nodes: the nodes of the resistors and capacitors, by key
        :return: the node of the net that keeps the schematic's name (see the module docs)
        """
        net_key = _key(net.name)
        if net_key in element_nodes or any(_key(p.name) == net_key for p in net.pins) \
                or any(_key(s.name) == net_key for s in net.subnodes):
            return net.name
        if net.subnodes:
            return net.subnodes[0].name
        if net.instance_pins:
            return net.instance_pins[0].node_name
        return net.name

    def _match_nets(self):
        element_nodes = {_key(node) for net in self.dspf.nets for e in (*net.resistors, *net.capacitors)
                         for node in (e.node_a, e.node_b)}
        unmatched: List[str] = []
        for net in self.dspf.nets:
            node = self._schematic_node_of_net(net.name)
            if node is None:
                unmatched.append(unescaped_name(net.name))
                continue
            self.schematic_node_by_net[_key(net.name)] = node
            self.node_by_dspf_node[_key(self._net_node(net, element_nodes))] = node
        for ground_net in self.dspf.ground_nets:
            if _key(ground_net) not in self.schematic_node_by_net:
                node = self._schematic_node_of_net(ground_net)
                self.schematic_node_by_net[_key(ground_net)] = node
                self.node_by_dspf_node[_key(ground_net)] = node
        if unmatched:
            self.problems.append(f"nets the subcircuit {self.subcircuit.name} has no node of: "
                                 f"{', '.join(sorted(unmatched))}")

    def _match_instances(self):
        elements_by_key = {self.lines[index].text.split()[0].casefold(): index for index in self.subcircuit.elements}
        unmatched: List[str] = []
        pins_of_instances: Set[str] = set()
        for instance_line in self.dspf.instance_lines:
            name = unescaped_name(instance_line.split()[0])
            index = elements_by_key.get(name.casefold(), None)
            dspf_terminals = element_terminals(instance_line)
            pins_of_instances.update(_key(node) for node in dspf_terminals)
            if index is None:
                unmatched.append(name)
                continue
            terminal_nodes = self._terminal_nodes(name, self.terminals_by_element[index], dspf_terminals)
            if terminal_nodes is not None:
                self.terminal_nodes_by_element[index] = terminal_nodes
        if unmatched:
            self.problems.append(f"instances the subcircuit {self.subcircuit.name} has no element of: "
                                 f"{', '.join(sorted(unmatched))}")
        unconnected = sorted(p.node_name for net in self.dspf.nets for p in net.instance_pins
                             if _key(p.node_name) not in pins_of_instances)
        if unconnected:
            self.problems.append(f"instance pins of no line of the instance section: {', '.join(unconnected)}")

    def _terminal_nodes(self, element_name: str, schematic_terminals: Sequence[str],
                        dspf_terminals: Sequence[str]) -> Optional[List[str]]:
        """
        :return: the pins of the instance in the DSPF netlist the terminals of the element connect to
                 (see the module docs), None if their nets differ (see problems)
        """
        # NOTE: the schematic's node of the net of each pin, ? for a pin of no net the schematic has
        dspf_nets = [self.schematic_node_by_net.get(self.net_by_node.get(_key(node), ''), '?')
                     for node in dspf_terminals]
        if len(schematic_terminals) == len(dspf_terminals):
            def on_net(terminal: int, pin: int) -> bool:
                return _key(schematic_terminals[terminal]) == _key(dspf_nets[pin])

            pin_by_terminal = list(range(len(dspf_terminals)))  # NOTE: the positions in the instance line
            position_by_pin_name = {self.pin_name_by_node.get(_key(node), None): position
                                    for position, node in enumerate(dspf_terminals)}
            for name_a, name_b in EQUIVALENT_TERMINAL_NAMES:
                a = position_by_pin_name.get(name_a.casefold(), None)
                b = position_by_pin_name.get(name_b.casefold(), None)
                # NOTE: kept where both ways match, as the terminals are then on the same net
                if a is not None and b is not None and not (on_net(a, a) and on_net(b, b)) \
                        and on_net(a, b) and on_net(b, a):
                    pin_by_terminal[a], pin_by_terminal[b] = b, a
            if all(on_net(terminal, pin) for terminal, pin in enumerate(pin_by_terminal)):
                return [dspf_terminals[pin] for pin in pin_by_terminal]
        self.problems.append(f"{element_name} is on {' '.join(schematic_terminals)} in the schematic, "
                             f"on {' '.join(dspf_nets)} in the DSPF netlist")
        return None

    def _check_names(self):
        """
        The nodes and elements of the DSPF netlist that keep their names must not be those of the schematic
        """
        taken_nodes = {_key(node) for node in (*self.schematic_nodes.values(), *_global_nodes(self.lines))}
        nodes = [node for net in self.dspf.nets for e in (*net.resistors, *net.capacitors)
                 for node in (e.node_a, e.node_b)]
        nodes.extend(node for nodes in self.terminal_nodes_by_element.values() for node in nodes)
        # NOTE: as first written, ground is the schematic's
        clashing_nodes: Dict[str, str] = {}
        for node in nodes:
            key = _key(node)
            if key not in self.node_by_dspf_node and key != _GROUND_KEY and key in taken_nodes:
                clashing_nodes.setdefault(key, node)
        if clashing_nodes:
            self.problems.append(f"nodes of the DSPF netlist the schematic has as well: "
                                 f"{', '.join(sorted(clashing_nodes.values()))}")
        taken_elements = {self.lines[index].text.split()[0].casefold() for index in self.subcircuit.elements}
        clashing_elements = sorted(e.name for e in self.elements() if e.name.casefold() in taken_elements)
        if clashing_elements:
            self.problems.append(f"elements of the DSPF netlist the schematic has as well: "
                                 f"{', '.join(clashing_elements)}")

    def node(self, dspf_node: str) -> str:
        return self.node_by_dspf_node.get(_key(dspf_node), dspf_node)

    def elements(self) -> Iterator[DSPFElement]:
        for net in self.dspf.nets:
            yield from net.capacitors
            yield from net.resistors

    def element_statement(self, index: int) -> str:
        """
        :return: the element line with the new nodes of its terminals
        """
        tokens = self.lines[index].text.split()
        terminals = self.terminals_by_element[index]
        if tokens[1:1 + len(terminals)] != terminals:
            raise AnnotationError(f"Can't reconnect the terminals of {tokens[0]}, as written: {self.lines[index].text}")
        return ' '.join([tokens[0], *(self.node(n) for n in self.terminal_nodes_by_element[index]),
                         *tokens[1 + len(terminals):]])

    def parasitic_lines(self, dspf_label: str) -> List[str]:
        lines = [f"* Parasitics of {dspf_label} (netlist annotate)"]
        for element in self.elements():
            lines.append(f"{element.name} {self.node(element.node_a)} {self.node(element.node_b)} "
                         f"{dspf_number(element.value)}")
        return lines


def annotated_text(schematic_text: str, dspf: DSPFNetlist, dspf_label: str) -> Tuple[str, AnnotationSummary]:
    """
    :param dspf_label: names the DSPF netlist in the comment of its parasitics (e.g. its file name)
    :return: the schematic with the parasitics of the DSPF netlist (see the module docs)
    :raises AnnotationError: if the schematic has not one subcircuit of the DSPF netlist, or they don't match,
                             listing what doesn't match
    """
    lines = spice_lines(schematic_text)
    subcircuit_name = unescaped_name(dspf.subcircuit_name)
    subcircuits = _subcircuits(lines, subcircuit_name)
    if len(subcircuits) != 1:
        raise AnnotationError(f"The schematic has {len(subcircuits) or 'no'} subcircuits {subcircuit_name} "
                              f"of the DSPF netlist, rather than one")
    subcircuit, = subcircuits
    annotation = _Annotation(lines, subcircuit, dspf)
    if annotation.problems:
        raise AnnotationError("The schematic doesn't match the DSPF netlist: " + '; '.join(annotation.problems))

    output: List[str] = []
    for index, line in enumerate(lines):
        if index in annotation.terminal_nodes_by_element:
            output.append(annotation.element_statement(index))
            continue
        if index == subcircuit.end:
            output.extend(annotation.parasitic_lines(dspf_label))
        output.extend(line.physical_lines)
    elements = list(annotation.elements())
    summary = AnnotationSummary(subcircuit_name=subcircuit.name,
                                net_count=len(dspf.nets),
                                instance_count=len(annotation.terminal_nodes_by_element),
                                resistor_count=sum(1 for e in elements if e.name[0].upper() == 'R'),
                                capacitor_count=sum(1 for e in elements if e.name[0].upper() == 'C'))
    return '\n'.join(output) + '\n', summary


def annotate_schematic(schematic_path: str, dspf: DSPFNetlist, output_path: str, dspf_label: str) -> AnnotationSummary:
    """
    Writes the schematic with the parasitics of the DSPF netlist (see annotated_text) to the output path

    :raises AnnotationError: see annotated_text
    :raises SpiceSyntaxError: if the schematic has a continuation line without a line to continue
    :raises OSError: if a file can't be read or written
    """
    # NOTE: the bytes that are no UTF-8 stay as they are, as in the other lines of the schematic
    with open(schematic_path, encoding='utf-8', errors='surrogateescape', newline='') as f:
        text, summary = annotated_text(f.read(), dspf, dspf_label)
    with open(output_path, 'w', encoding='utf-8', errors='surrogateescape', newline='') as f:
        f.write(text)
    return summary
