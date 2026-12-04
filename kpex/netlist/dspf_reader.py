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
Reads a DSPF netlist (see dspf_writer.py) into its model, with the names as written:
    - the *| statements, continued on lines starting with *+, and the SPICE lines, continued with +
    - the nets: their pins (*|P), instance pins (*|I), internal nodes (*|S), resistors and capacitors
    - the instance pins: named <instance><delimiter><pin>, with the delimiter of *|DELIMITER in the header,
      by default :
    - the instance section: the SPICE lines after the comment '* Instance Section', up to .ENDS
    - other *| statements (e.g. *|DATE) and comments are left out

NOTE: imports neither KLayout nor generated protobuf code, so that format-only paths can use it
"""

from __future__ import annotations

import re
from typing import *

from .dspf_writer import (
    PIN_DELIMITER,
    DSPFElement,
    DSPFInstancePin,
    DSPFLocation,
    DSPFNet,
    DSPFNetlist,
    DSPFPin,
    DSPFSubnode,
)
from .spice_syntax import strip_comment, subcircuit_ports
from ..util.unit_formatter import parse_spice_number


_INSTANCE_SECTION = re.compile(r'\*\s*instance\s+section\s*', re.IGNORECASE)
_ESCAPE = re.compile(r'\\x([0-9a-fA-F]{2})|\\(.)|(\|)', re.DOTALL)
_QUOTED = re.compile(r'"(.*)"')


class DSPFReadError(Exception):
    """A DSPF netlist that is no DSPF netlist, e.g. a resistor before the first net"""

    def __init__(self, line_number: int, message: str):
        super().__init__(f"line {line_number}: {message}")
        self.line_number = line_number
        self.message = message


def unescaped_name(name: str) -> str:
    """
    The name a DSPF identifier stands for, as the schematic has it (the inverse of dspf_name):
    \\x2d of its UTF-8 bytes, \\: of an escaped character, | of a comma, also as the escaped first character
    """
    data = bytearray()
    position = 0
    for match in _ESCAPE.finditer(name):
        data += name[position:match.start()].encode('utf-8', errors='surrogateescape')
        hex_byte, escaped, _comma = match.groups()
        if hex_byte is not None:
            data.append(int(hex_byte, 16))
        elif escaped is not None and escaped != '|':
            data += escaped.encode('utf-8', errors='surrogateescape')
        else:  # NOTE: also an escaped | at the start of a name (e.g. \|b of ,b)
            data += b','
        position = match.end()
    data += name[position:].encode('utf-8', errors='surrogateescape')
    return data.decode('utf-8', errors='surrogateescape')


def _logical_lines(text: str) -> List[Tuple[int, str]]:
    """
    :return: the statements and comment lines, by the numbers of their first lines,
             with the continuation lines joined and without the end-of-line comments of SPICE lines
    :raises DSPFReadError: for a continuation line without a line to continue
    """
    lines: List[Tuple[int, str]] = []
    statement_index: Optional[int] = None  # NOTE: of the last *| statement or SPICE line, comments in between
    for number, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if stripped.startswith('*+'):
            if statement_index is None or not lines[statement_index][1].startswith('*|'):
                raise DSPFReadError(number, "*+ continues no *| statement")
            previous_number, previous = lines[statement_index]
            lines[statement_index] = (previous_number, f"{previous} {stripped[2:].strip()}")
        elif stripped.startswith('*|'):
            statement_index = len(lines)
            lines.append((number, stripped))
        elif stripped.startswith('*'):
            lines.append((number, stripped))
        else:
            spice = strip_comment(line).strip()
            if not spice:
                continue
            if spice.startswith('+'):
                if statement_index is None or lines[statement_index][1].startswith('*'):
                    raise DSPFReadError(number, "+ continues no SPICE line")
                previous_number, previous = lines[statement_index]
                lines[statement_index] = (previous_number, f"{previous} {spice[1:].strip()}")
            else:
                statement_index = len(lines)
                lines.append((number, spice))
    return lines


def _number(line_number: int, text: str, what: str) -> float:
    try:
        return parse_spice_number(text)
    except ValueError:
        raise DSPFReadError(line_number, f"the {what} {text} is no number") from None


def _parenthesized(line_number: int, statement: str, minimum: int, maximum: int) -> List[str]:
    """
    :return: the tokens in the parentheses of the statement (e.g. *|P (A X 0 1.5 2)), at least minimum,
             at most maximum of them
    """
    keyword, _, rest = statement.partition(' ')
    rest = rest.strip()
    if not (rest.startswith('(') and rest.endswith(')')):
        raise DSPFReadError(line_number, f"{keyword} without parentheses: {statement}")
    tokens = rest[1:-1].split()
    if not minimum <= len(tokens) <= maximum:
        raise DSPFReadError(line_number, f"{keyword} with {len(tokens)} values: {statement}")
    return tokens


def _location(line_number: int, coordinates: Sequence[str]) -> Optional[DSPFLocation]:
    if not coordinates:
        return None
    if len(coordinates) != 2:
        raise DSPFReadError(line_number, f"a location of {len(coordinates)} coordinates: {' '.join(coordinates)}")
    return DSPFLocation(_number(line_number, coordinates[0], 'coordinate'),
                        _number(line_number, coordinates[1], 'coordinate'))


def _header_value(statement: str) -> str:
    value = statement.partition(' ')[2].strip()
    match = _QUOTED.fullmatch(value)
    return match.group(1) if match else value


def parse_dspf(text: str) -> DSPFNetlist:
    """
    :raises DSPFReadError: e.g. for a net statement without its values, or an element of no net
    """
    header: Dict[str, str] = {}
    subcircuit_name: Optional[str] = None
    ports: List[str] = []
    ground_nets: List[str] = []
    nets: List[DSPFNet] = []
    instance_lines: List[str] = []
    net: Optional[DSPFNet] = None
    pin_delimiter: Optional[str] = None  # NOTE: as declared, PIN_DELIMITER without
    in_instance_section = False
    ended = False

    def current_net(line_number: int, statement: str) -> DSPFNet:
        if net is None:
            raise DSPFReadError(line_number, f"{statement.split()[0]} of no net: {statement}")
        return net

    for number, statement in _logical_lines(text):
        tokens = statement.split()
        keyword = tokens[0].upper()
        if keyword == '.ENDS':
            if subcircuit_name is None:
                raise DSPFReadError(number, ".ENDS without .SUBCKT")
            ended = True
            break
        if _INSTANCE_SECTION.fullmatch(statement):
            in_instance_section = True
            net = None
        elif keyword in ('*|DESIGN', '*|PROGRAM', '*|VERSION') and subcircuit_name is None:
            header[keyword] = _header_value(statement)
        elif keyword == '*|DELIMITER':
            if subcircuit_name is not None or pin_delimiter is not None:
                raise DSPFReadError(number, f"*|DELIMITER after .SUBCKT or a second one: {statement}")
            if len(tokens) != 2 or len(tokens[1]) != 1:
                raise DSPFReadError(number, f"*|DELIMITER of no single character: {statement}")
            pin_delimiter = tokens[1]
        elif keyword == '.SUBCKT':
            if subcircuit_name is not None or len(tokens) < 2:
                raise DSPFReadError(number, f"a second or empty .SUBCKT: {statement}")
            subcircuit_name, ports = tokens[1], subcircuit_ports(tokens)
        elif keyword == '*|GROUND_NET':
            if len(tokens) != 2:
                raise DSPFReadError(number, f"*|GROUND_NET of {len(tokens) - 1} nets: {statement}")
            ground_nets.append(tokens[1])
        elif keyword == '*|NET':
            if in_instance_section or subcircuit_name is None:
                raise DSPFReadError(number, f"a net outside the nets of the subcircuit: {statement}")
            if len(tokens) != 3:
                raise DSPFReadError(number, f"*|NET without its name and total capacitance: {statement}")
            net = DSPFNet(name=tokens[1], total_capacitance=_number(number, tokens[2], 'total capacitance'))
            nets.append(net)
        elif keyword == '*|P':
            name, _pin_type, _capacitance, *coordinates = _parenthesized(number, statement, 3, 5)
            current_net(number, statement).pins.append(DSPFPin(name=name,
                                                               location=_location(number, coordinates)))
        elif keyword == '*|I':
            node, instance, pin, _pin_type, _capacitance, *coordinates = _parenthesized(number, statement, 5, 7)
            expected_node = f"{instance}{pin_delimiter or PIN_DELIMITER}{pin}"
            if node != expected_node:
                raise DSPFReadError(number, f"the instance pin {node} is not {expected_node}")
            current_net(number, statement).instance_pins.append(
                DSPFInstancePin(node_name=node, instance_name=instance, pin_name=pin,
                                location=_location(number, coordinates)))
        elif keyword == '*|S':
            name, *coordinates = _parenthesized(number, statement, 1, 3)
            current_net(number, statement).subnodes.append(DSPFSubnode(name=name,
                                                                       location=_location(number, coordinates)))
        elif keyword.startswith('*'):
            continue
        elif in_instance_section:
            instance_lines.append(statement)
        else:
            element_net = current_net(number, statement)
            if len(tokens) != 4 or keyword[0] not in 'RC':
                raise DSPFReadError(number, f"no resistor or capacitor of the net {element_net.name}: {statement}")
            element = DSPFElement(name=tokens[0], node_a=tokens[1], node_b=tokens[2],
                                  value=_number(number, tokens[3], 'value'))
            (element_net.resistors if keyword[0] == 'R' else element_net.capacitors).append(element)

    if not ended:
        raise DSPFReadError(len(text.splitlines()), "no subcircuit (.SUBCKT … .ENDS)")
    return DSPFNetlist(design=header.get('*|DESIGN', ''),
                       program=header.get('*|PROGRAM', ''),
                       program_version=header.get('*|VERSION', ''),
                       subcircuit_name=subcircuit_name,
                       ports=ports,
                       ground_nets=ground_nets,
                       nets=nets,
                       instance_lines=instance_lines)


def read_dspf(path: str) -> DSPFNetlist:
    """
    :raises DSPFReadError: see parse_dspf
    :raises OSError: if the file can't be read
    """
    with open(path, encoding='utf-8', errors='surrogateescape') as f:
        return parse_dspf(f.read())
