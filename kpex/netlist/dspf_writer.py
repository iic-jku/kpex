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
Writes a netlist in the Detailed Standard Parasitic Format (DSPF), version 1.5.

A DSPF netlist is a SPICE subcircuit whose comment lines starting with *| describe each net:
its total capacitance, its pins (*|P), the pins of the device instances on it (*|I)
and its internal nodes (*|S), followed by the resistors and capacitors of the net.
The instance section after the nets has the devices, connected to the nodes of their pins.
A simulator can run it as a SPICE netlist, or back-annotate the parasitics of the nets
onto the schematic netlist, by the names of the nets and instances (see dspf_annotation.py).

What the writer settles:
    - names: see dspf_name, the model has them as written
    - numbers: exponential, in farads and ohms, as the *| statements read a single F as femto
    - lines: at most MAX_LINE_LENGTH characters, continued with *+ (statements) or + (SPICE)
    - pins: of type X (unknown direction), without pin capacitance, which only inputs and outputs have
    - no *|DATE, so that the same extraction gives the same file
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import *


DSPF_VERSION = '1.5'
HIERARCHY_DIVIDER = '/'
PIN_DELIMITER = ':'
BUS_BIT_BRACKETS = '[]'
ESCAPE_CHARACTER = '\\'

MAX_LINE_LENGTH = 256  # characters

# NOTE: the direction of a pin is unknown, a pin of type X has no pin capacitance
UNKNOWN_PIN_TYPE = 'X'

# characters written as they are, as in KPEX's SPICE netlists (see KLayout's SPICE writer)
_PLAIN_CHARACTERS = frozenset('abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_$!#&+.<>')
_ESCAPED_CHARACTERS = frozenset(HIERARCHY_DIVIDER + PIN_DELIMITER + BUS_BIT_BRACKETS + ESCAPE_CHARACTER)
_BUS_BITS = re.compile(r'(.+?)((?:\[[0-9]+\])+)')


def dspf_name(name: str) -> str:
    """
    The name as a DSPF identifier, which is also a SPICE name:
        - the hierarchy divider, the pin delimiter, the brackets and the escape character are escaped (\\:),
          but the brackets of bus bits at the end (e.g. D[3])
        - a comma, which SPICE reads as a separator, is |, as in KPEX's SPICE netlists (e.g. the net A,B)
        - other characters but letters, digits and _$!#&+.<> are written as \\xHH (their UTF-8 bytes),
          as in KPEX's SPICE netlists (e.g. whitespace, parentheses, quotes, -)
        - a name starting with another character than a letter, a digit or _ starts with \\,
          as SPICE reads a $ after whitespace as the start of a comment
    """
    match = _BUS_BITS.fullmatch(name)
    base, bus_bits = (match.group(1), match.group(2)) if match else (name, '')

    parts: List[str] = []
    for character in base:
        if character == ',':
            parts.append('|')
        elif character in _PLAIN_CHARACTERS:
            parts.append(character)
        elif character in _ESCAPED_CHARACTERS:
            parts.append(ESCAPE_CHARACTER + character)
        else:
            parts.extend(f"\\x{byte:02x}" for byte in character.encode('utf-8'))
    text = ''.join(parts) + bus_bits
    if text and not (text[0].isalnum() or text[0] in '_' + ESCAPE_CHARACTER):
        text = ESCAPE_CHARACTER + text
    return text


def subnode_name(net_name: str, index: int) -> str:
    """
    :param net_name: the net, as a DSPF identifier (see dspf_name)
    :param index: of the internal node of the net
    """
    return f"{net_name}{PIN_DELIMITER}{index}"


def instance_pin_name(instance_name: str, pin_name: str) -> str:
    """
    :param instance_name: the device instance, as a DSPF identifier (see dspf_name)
    :param pin_name: the pin of the instance, as a DSPF identifier
    """
    return f"{instance_name}{PIN_DELIMITER}{pin_name}"


def dspf_number(value: float) -> str:
    """
    In exponential notation, with 12 significant digits, as a *| statement reads a plain number
    with a trailing F as femtofarads, and SPICE reads it as well (e.g. 1.5e-15)
    """
    mantissa, exponent = f"{value:.11e}".split('e')
    if '.' in mantissa:
        mantissa = mantissa.rstrip('0').rstrip('.')
    return f"{mantissa}e{int(exponent)}"


def coordinate_number(value: float) -> str:
    return f"{value:.12g}"


@dataclass(frozen=True)
class DSPFLocation:
    x: float  # µm
    y: float  # µm


@dataclass(frozen=True)
class DSPFPin:
    """
    A pin of the subcircuit, a node of its net
    """
    name: str
    location: Optional[DSPFLocation] = None


@dataclass(frozen=True)
class DSPFInstancePin:
    """
    A pin of a device instance, a node of the net it is on, named <instance>:<pin> (see instance_pin_name),
    or with the delimiter another DSPF netlist declares (*|DELIMITER)
    """
    node_name: str
    instance_name: str
    pin_name: str
    location: Optional[DSPFLocation] = None


@dataclass(frozen=True)
class DSPFSubnode:
    """
    An internal node of a net, named <net>:<index> (see subnode_name)
    """
    name: str
    location: Optional[DSPFLocation] = None


@dataclass(frozen=True)
class DSPFElement:
    """
    A resistor or capacitor of a net, between two nodes
    """
    name: str  # NOTE: the SPICE name, with its prefix R or C
    node_a: str
    node_b: str
    value: float  # F or Ω


@dataclass
class DSPFNet:
    name: str
    total_capacitance: float  # F, to ground and to the other nets
    pins: List[DSPFPin] = field(default_factory=list)
    instance_pins: List[DSPFInstancePin] = field(default_factory=list)
    subnodes: List[DSPFSubnode] = field(default_factory=list)
    capacitors: List[DSPFElement] = field(default_factory=list)
    resistors: List[DSPFElement] = field(default_factory=list)


@dataclass
class DSPFNetlist:
    """
    The names are DSPF identifiers as written (see dspf_name), so that the instance lines,
    which are SPICE lines, connect to the nodes the nets declare
    """
    design: str
    program: str
    program_version: str
    subcircuit_name: str
    ports: List[str]
    ground_nets: List[str]
    nets: List[DSPFNet]
    instance_lines: List[str]


def wrapped_lines(tokens: Sequence[str], continuation: str) -> List[str]:
    """
    :param continuation: the start of a continuation line, *+ for a *| statement, + for a SPICE line
    :return: the tokens joined into lines of at most MAX_LINE_LENGTH characters, but a longer token
    """
    lines: List[str] = []
    line = tokens[0]
    for token in tokens[1:]:
        if len(line) + 1 + len(token) > MAX_LINE_LENGTH:
            lines.append(line)
            line = f"{continuation} {token}"
        else:
            line = f"{line} {token}"
    lines.append(line)
    return lines


def statement_lines(*tokens: str) -> List[str]:
    return wrapped_lines(tokens, '*+')


def spice_lines(*tokens: str) -> List[str]:
    return wrapped_lines(tokens, '+')


def location_tokens(location: Optional[DSPFLocation]) -> List[str]:
    if location is None:
        return []
    return [coordinate_number(location.x), coordinate_number(location.y)]


def parenthesized(tokens: Sequence[str]) -> List[str]:
    if len(tokens) == 1:
        return [f"({tokens[0]})"]
    return [f"({tokens[0]}", *tokens[1:-1], f"{tokens[-1]})"]


def net_lines(net: DSPFNet) -> List[str]:
    lines = statement_lines('*|NET', net.name, dspf_number(net.total_capacitance))
    for pin in net.pins:
        lines += statement_lines('*|P', *parenthesized([pin.name, UNKNOWN_PIN_TYPE, '0',
                                                        *location_tokens(pin.location)]))
    for instance_pin in net.instance_pins:
        lines += statement_lines('*|I', *parenthesized([instance_pin.node_name, instance_pin.instance_name,
                                                        instance_pin.pin_name, UNKNOWN_PIN_TYPE, '0',
                                                        *location_tokens(instance_pin.location)]))
    for subnode in net.subnodes:
        lines += statement_lines('*|S', *parenthesized([subnode.name, *location_tokens(subnode.location)]))
    for element in (*net.capacitors, *net.resistors):
        lines += spice_lines(element.name, element.node_a, element.node_b, dspf_number(element.value))
    return lines


def dspf_lines(netlist: DSPFNetlist) -> List[str]:
    lines = [f"*|DSPF {DSPF_VERSION}",
             f'*|DESIGN "{netlist.design}"',
             f'*|PROGRAM "{netlist.program}"',
             f'*|VERSION "{netlist.program_version}"',
             f"*|DIVIDER {HIERARCHY_DIVIDER}",
             f"*|DELIMITER {PIN_DELIMITER}",
             f"*|BUSBIT {BUS_BIT_BRACKETS}",
             '']
    lines += spice_lines('.SUBCKT', netlist.subcircuit_name, *netlist.ports)
    for ground_net in netlist.ground_nets:
        lines += statement_lines('*|GROUND_NET', ground_net)
    for net in netlist.nets:
        lines.append('')
        lines += net_lines(net)
    lines += ['', '* Instance Section']
    for instance_line in netlist.instance_lines:
        lines += spice_lines(*instance_line.split())
    lines.append('.ENDS')
    return lines


def write_dspf(netlist: DSPFNetlist, path: str):
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(dspf_lines(netlist)) + '\n')
