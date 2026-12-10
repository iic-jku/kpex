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
Reads the DSPF netlists KPEX writes, independently of the writer, and checks their structure
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import math
import re
from typing import *

from kpex.netlist.dspf_writer import (
    DSPFElement,
    DSPFInstancePin,
    DSPFLocation,
    DSPFNet,
    DSPFNetlist,
    DSPFPin,
    DSPFSubnode,
)
from kpex.netlist.rc_reduction import TIE_RESISTANCE
from kpex.netlist.spice_netlist import SpiceElement, SpiceSubcircuit
from kpex.netlist.spice_reader import SpiceReader


MAX_LINE_LENGTH = 256


@dataclass
class DSPFElementLine:
    name: str
    node_a: str
    node_b: str
    value: float


@dataclass
class DSPFInstancePinLine:
    node: str
    instance: str
    pin: str
    coordinates: List[float]


@dataclass
class DSPFNetBlock:
    name: str
    total_capacitance: float
    pins: Dict[str, List[float]] = field(default_factory=dict)  # coordinates by node
    instance_pins: List[DSPFInstancePinLine] = field(default_factory=list)
    subnodes: Dict[str, List[float]] = field(default_factory=dict)  # coordinates by node
    capacitors: List[DSPFElementLine] = field(default_factory=list)
    resistors: List[DSPFElementLine] = field(default_factory=list)

    @property
    def nodes(self) -> List[str]:
        return [*self.pins, *(p.node for p in self.instance_pins), *self.subnodes]


@dataclass
class DSPFFile:
    physical_lines: List[str]
    header: Dict[str, str]  # by keyword, e.g. DSPF, DESIGN
    subcircuit: str
    ports: List[str]
    ground_nets: List[str]
    nets: Dict[str, DSPFNetBlock]
    instances: List[List[str]]  # the tokens of each line of the instance section

    @property
    def capacitors(self) -> List[DSPFElementLine]:
        return [c for net in self.nets.values() for c in net.capacitors]

    @property
    def resistors(self) -> List[DSPFElementLine]:
        return [r for net in self.nets.values() for r in net.resistors]

    @property
    def net_by_node(self) -> Dict[str, str]:
        """The net of each node, the ground nets of their own"""
        nets = {node: net.name for net in self.nets.values() for node in net.nodes}
        return {**{ground_net: ground_net for ground_net in self.ground_nets}, **nets}

    def capacitance_by_nets(self) -> Dict[FrozenSet[str], float]:
        """The sum of the capacitors between the nodes of two nets, or of one net (a set of one)"""
        net_by_node = self.net_by_node
        totals: Dict[FrozenSet[str], float] = defaultdict(float)
        for c in self.capacitors:
            totals[frozenset((net_by_node[c.node_a], net_by_node[c.node_b]))] += c.value
        return dict(totals)

    def instance_line(self, element_name: str) -> List[str]:
        return next(tokens for tokens in self.instances if tokens[0] == element_name)

    def without_statements(self) -> str:
        """
        :return: the netlist without the *| statements and their continuation lines, as SPICE reads it
        """
        return '\n'.join(line for line in self.physical_lines if not line.startswith(('*|', '*+'))) + '\n'


def inverter_netlist() -> DSPFNetlist:
    """
    An inverter whose input A has a resistor and a capacitor to the output Y
    """
    tie = 1e-3
    return DSPFNetlist(
        design='inv',
        program='KPEX',
        program_version='1.2.3',
        subcircuit_name='inv',
        ports=['A', 'Y', 'VSS'],
        ground_nets=['VSS'],
        nets=[
            DSPFNet(name='A', total_capacitance=1.5e-15,
                    pins=[DSPFPin('A', DSPFLocation(0.5, -1.25))],
                    instance_pins=[DSPFInstancePin('M1:G', 'M1', 'G', DSPFLocation(1.0, 2.0))],
                    subnodes=[DSPFSubnode('A:1')],
                    capacitors=[DSPFElement('Cext_1', 'A:1', 'VSS', 1e-15),
                                DSPFElement('Cext_2', 'A:1', 'Y', 5e-16)],
                    resistors=[DSPFElement('Rext_1', 'A', 'A:1', 12.5),
                               DSPFElement('Rext_2', 'A:1', 'M1:G', 3.0)]),
            DSPFNet(name='VSS', total_capacitance=1e-15,
                    pins=[DSPFPin('VSS')],
                    instance_pins=[DSPFInstancePin('M1:S', 'M1', 'S'), DSPFInstancePin('M1:B', 'M1', 'B')],
                    resistors=[DSPFElement('Rtie_1', 'VSS', 'M1:S', tie),
                               DSPFElement('Rtie_2', 'VSS', 'M1:B', tie)]),
            DSPFNet(name='Y', total_capacitance=5e-16,
                    pins=[DSPFPin('Y')],
                    instance_pins=[DSPFInstancePin('M1:D', 'M1', 'D')],
                    resistors=[DSPFElement('Rtie_3', 'Y', 'M1:D', tie)]),
        ],
        instance_lines=['XM1 M1:D M1:G M1:S M1:B nmos w=1e-06 l=1.3e-07'])


# NOTE: a testbench of two NMOS in series between Y and VSS, A and B their gates, mid between them,
#       with the subcircuit other, which has an element of the same name
STACK_SCHEMATIC = """\
* testbench
.param w=1u
.subckt stack A B Y VSS
XN1 Y A mid VSS nmos w=w ad=1p as=2p
XN2 mid B VSS VSS nmos w=w
Vprobe Y Yp 0
.ends
.subckt other A
XN1 A A A A nmos
.ends
X1 a b y 0 stack
.end
"""

# NOTE: the DSPF netlist of the layout of stack, where LVS exchanged the drain and the source of N1
#       (its D is on mid, its S on Y), and the bulk pins are tied to VSS, as KPEX writes them
STACK_DSPF = """\
*|DSPF 1.5
*|DESIGN "stack"
.SUBCKT stack A B Y VSS
*|GROUND_NET VSS

*|NET A 1e-15
*|P (A X 0)
*|I (N1:G N1 G X 0)
C1 A VSS 1e-15
R1 A N1:G 10

*|NET B 0
*|P (B X 0)
*|I (N2:G N2 G X 0)
R2 B N2:G 20

*|NET mid 2e-15
*|I (N1:D N1 D X 0)
*|I (N2:D N2 D X 0)
*|S (mid:1)
C2 mid:1 VSS 2e-15
R3 mid:1 N1:D 1
R4 mid:1 N2:D 2

*|NET VSS 3e-15
*|P (VSS X 0)
*|I (N2:S N2 S X 0)
*|I (N2:B N2 B X 0)
*|I (N1:B N1 B X 0)
R5 VSS N2:S 3
Rtie_1 VSS N2:B 1e-3
Rtie_2 VSS N1:B 1e-3

*|NET Y 1e-15
*|P (Y X 0)
*|I (N1:S N1 S X 0)
R6 Y N1:S 4

* Instance Section
XN1 N1:D N1:G N1:S N1:B nmos w=1e-06
XN2 N2:D N2:G N2:S N2:B nmos w=1e-06
.ENDS
"""


def logical_lines(text: str) -> List[str]:
    """
    The lines with their continuation lines joined: *+ continues a *| statement, + a SPICE line
    """
    lines: List[str] = []
    for line in text.splitlines():
        if line.startswith('*+'):
            assert lines and lines[-1].startswith('*|'), f"*+ continues no *| statement: {line}"
            lines[-1] += ' ' + line[2:].strip()
        elif line.startswith('+'):
            assert lines and not lines[-1].startswith('*'), f"+ continues no SPICE line: {line}"
            lines[-1] += ' ' + line[1:].strip()
        else:
            lines.append(line)
    return lines


def parenthesized_tokens(statement: str) -> List[str]:
    match = re.fullmatch(r'\*\|\w+ \((.*)\)', statement)
    assert match, f"not a parenthesized statement: {statement}"
    return match.group(1).split()


def read_dspf(text: str) -> DSPFFile:
    header: Dict[str, str] = {}
    subcircuit = ''
    ports: List[str] = []
    ground_nets: List[str] = []
    nets: Dict[str, DSPFNetBlock] = {}
    instances: List[List[str]] = []
    net: Optional[DSPFNetBlock] = None
    in_instance_section = False
    for line in logical_lines(text):
        tokens = line.split()
        if not tokens:
            continue
        keyword = tokens[0]
        if line == '* Instance Section':
            in_instance_section = True
            net = None
        elif keyword.startswith('*|') and not subcircuit:
            header[keyword[2:]] = line[len(keyword):].strip()
        elif keyword.upper() == '.SUBCKT':
            subcircuit, ports = tokens[1], tokens[2:]
        elif keyword.upper() == '.ENDS':
            break
        elif keyword == '*|GROUND_NET':
            ground_nets.append(tokens[1])
        elif keyword == '*|NET':
            assert not in_instance_section, f"a net in the instance section: {line}"
            net = DSPFNetBlock(name=tokens[1], total_capacitance=float(tokens[2]))
            assert net.name not in nets, f"two blocks of the net {net.name}"
            nets[net.name] = net
        elif keyword == '*|P':
            node, pin_type, capacitance, *coordinates = parenthesized_tokens(line)
            assert (pin_type, capacitance) == ('X', '0'), line
            net.pins[node] = [float(c) for c in coordinates]
        elif keyword == '*|I':
            node, instance, pin, pin_type, capacitance, *coordinates = parenthesized_tokens(line)
            assert (pin_type, capacitance) == ('X', '0'), line
            net.instance_pins.append(DSPFInstancePinLine(node, instance, pin, [float(c) for c in coordinates]))
        elif keyword == '*|S':
            node, *coordinates = parenthesized_tokens(line)
            net.subnodes[node] = [float(c) for c in coordinates]
        elif keyword.startswith('*'):
            continue
        elif in_instance_section:
            instances.append(tokens)
        else:
            assert net is not None, f"an element before the first net: {line}"
            assert len(tokens) == 4, f"not an element of a net: {line}"
            element = DSPFElementLine(tokens[0], tokens[1], tokens[2], float(tokens[3]))
            match keyword[0].upper():
                case 'C':
                    net.capacitors.append(element)
                case 'R':
                    net.resistors.append(element)
                case _:
                    raise AssertionError(f"not an element of a net: {line}")
    return DSPFFile(physical_lines=text.splitlines(), header=header, subcircuit=subcircuit, ports=ports,
                    ground_nets=ground_nets, nets=nets, instances=instances)


def assert_dspf_structure(dspf: DSPFFile):
    """
    Checks what makes a DSPF netlist consistent, as simulators and back-annotation read it
    """
    assert dspf.header['DSPF'] == '1.5'
    long_lines = [line for line in dspf.physical_lines if len(line) > MAX_LINE_LENGTH]
    assert not long_lines, f"lines longer than {MAX_LINE_LENGTH} characters: {long_lines}"

    # NOTE: each node is in one net, the ground net may be in a block too, if it has pins or resistors
    net_by_node: Dict[str, str] = {}
    for net in dspf.nets.values():
        for node in net.nodes:
            assert node not in net_by_node, f"the node {node} is in the nets {net_by_node[node]} and {net.name}"
            net_by_node[node] = net.name
    for ground_net in dspf.ground_nets:
        net_by_node.setdefault(ground_net, ground_net)

    for net in dspf.nets.values():
        for r in net.resistors:
            # NOTE: but a tie of the reduction, from a capacitor-only node of the net to a ground net
            nets = sorted([net_by_node.get(r.node_a), net_by_node.get(r.node_b)], key=lambda n: n != net.name)
            assert nets == [net.name, net.name] or \
                   (r.value == TIE_RESISTANCE and nets[0] == net.name and nets[1] in dspf.ground_nets), \
                f"the resistor {r.name} of {net.name} is not between nodes of the net"
        for c in net.capacitors:
            assert c.node_a in net_by_node and c.node_b in net_by_node, f"undeclared node of {c.name}"
            assert net.name in (net_by_node[c.node_a], net_by_node[c.node_b]), \
                f"the capacitor {c.name} of {net.name} has no node of the net"
        # NOTE: the subnodes of a net are numbered from 1, without gaps
        indices = sorted(int(node.rpartition(':')[2]) for node in net.subnodes)
        assert indices == list(range(1, len(indices) + 1)), f"subnodes of {net.name}: {sorted(net.subnodes)}"
        assert all(node.rpartition(':')[0] == net.name for node in net.subnodes), sorted(net.subnodes)
        for pin in net.instance_pins:
            assert pin.node == f"{pin.instance}:{pin.pin}", pin

    # NOTE: a capacitor between two nets is written once, but counts in the total capacitance of both
    totals: Dict[str, float] = defaultdict(float)
    # NOTE: also those of the instances, ignoring case, as SPICE does
    names = [c.name for c in dspf.capacitors] + [r.name for r in dspf.resistors] + [t[0] for t in dspf.instances]
    assert len(names) == len({name.casefold() for name in names}), f"element names are unique: {sorted(names)}"
    for c in dspf.capacitors:
        for net_name in {net_by_node[c.node_a], net_by_node[c.node_b]}:
            totals[net_name] += c.value
    for net in dspf.nets.values():
        assert math.isclose(net.total_capacitance, totals[net.name], rel_tol=1e-9, abs_tol=1e-30), \
            f"the total capacitance of {net.name}"

    # NOTE: the instance section connects each device to the nodes of its pins, by the name of the instance
    instance_pins = {pin.node: pin for net in dspf.nets.values() for pin in net.instance_pins}
    connected_pins: List[str] = []
    for tokens in dspf.instances:
        element = tokens[0]
        nodes = [t for t in tokens[1:] if t in instance_pins]
        assert nodes, f"the instance {element} connects to no instance pin"
        for node in nodes:
            instance = instance_pins[node].instance
            assert instance in (element, element[1:]) and (instance == element) == (element[0].upper() != 'X'), \
                f"the instance pin {node} of {element}"
        connected_pins.extend(nodes)
    assert sorted(connected_pins) == sorted(instance_pins), 'each instance pin is connected once'

    assert set(dspf.ports) == {node for net in dspf.nets.values() for node in net.pins}, \
        'the pins of the nets are the ports of the subcircuit'


def assert_dspf_is_the_spice_netlist(dspf_path: str, spice_path: str, cell_name: str):
    """
    Checks that the DSPF netlist, read as SPICE, is the SPICE netlist of the same run, up to the names of the nodes
    and the tie resistors of the instance pins: the same ports, the same resistors and capacitors (by name),
    between nodes that map one to one, and the same devices, on their instance pins, which are the nodes
    of their terminals or tied to them
    """
    def subcircuit(path: str) -> SpiceSubcircuit:
        return next(s for s in SpiceReader().read(path).subcircuits if s.name.casefold() == cell_name.casefold())

    def device_key(name: str) -> str:
        # NOTE: DSPF writes the names escaped (e.g. X\$1 of X$1)
        return name.replace('\\', '').casefold()

    # NOTE: the devices are the elements of the instance section, also the resistors without model
    #       (e.g. R$1 of a metal resistor, #689), the other elements are the parasitics
    with open(dspf_path, encoding='utf-8') as f:
        device_keys = {device_key(tokens[0]) for tokens in read_dspf(f.read()).instances}

    spice, dspf = subcircuit(spice_path), subcircuit(dspf_path)
    assert len(spice.ports) == len(dspf.ports), (spice.ports, dspf.ports)

    node_map: Dict[str, str] = {}  # NOTE: SPICE node → DSPF node

    def map_node(spice_node: str, dspf_node: str):
        assert node_map.setdefault(spice_node, dspf_node) == dspf_node, \
            f"the node {spice_node} is {node_map[spice_node]} and {dspf_node} in the DSPF netlist"

    for spice_port, dspf_port in zip(spice.ports, dspf.ports):
        map_node(spice_port, dspf_port)

    dspf_elements = {e.name: e for e in dspf.elements if device_key(e.name) not in device_keys}
    dspf_devices = {device_key(e.name): e for e in dspf.elements if device_key(e.name) in device_keys}
    spice_devices: List[SpiceElement] = []
    for element in spice.elements:
        if device_key(element.name) in device_keys:
            spice_devices.append(element)
            continue
        assert element.kind in ('C', 'R'), f"the DSPF netlist has no instance {element.name}"
        other = dspf_elements.pop(element.name, None)
        assert other is not None, f"the DSPF netlist has no {element.name}"
        # NOTE: the SPICE netlist has the values with 6 significant digits
        assert math.isclose(element.value, other.value, rel_tol=5e-6), (element, other)
        for spice_node, dspf_node in zip(element.nodes, other.nodes):
            map_node(spice_node, dspf_node)

    ties: Set[FrozenSet[str]] = set()
    for name, element in list(dspf_elements.items()):
        if element.kind == 'R':
            assert name.startswith('Rtie_') and element.value == 1e-3, f"the DSPF netlist has {name} in addition"
            ties.add(frozenset(element.nodes))
            del dspf_elements[name]

    assert dspf_elements == {}, f"the DSPF netlist has {sorted(dspf_elements)} in addition"
    assert len(spice_devices) == len(dspf_devices), (spice_devices, sorted(dspf_devices))
    used_ties: Set[FrozenSet[str]] = set()
    for device in spice_devices:
        other = dspf_devices[device_key(device.name)]
        assert (device.model, device.value, device.parameters) == (other.model, other.value, other.parameters), \
            (device, other)
        for spice_node, instance_pin in zip(device.nodes, other.nodes, strict=True):
            node = node_map.get(spice_node, None)
            if node is None:  # NOTE: a node of only this terminal
                map_node(spice_node, instance_pin)
            elif node != instance_pin:
                assert frozenset((node, instance_pin)) in ties, \
                    f"the instance pin {instance_pin} of {other.name} is not tied to {node} ({spice_node})"
                used_ties.add(frozenset((node, instance_pin)))
    assert used_ties == ties, f"ties of no instance pin: {ties - used_ties}"
    assert len(set(node_map.values())) == len(node_map), 'the nodes map one to one'
