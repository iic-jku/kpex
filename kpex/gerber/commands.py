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

"""Positioned Gerber commands and image-independent X2 metadata."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
import re
from typing import Dict, Final, Iterator, List, Optional, Tuple

from kpex.klayout.native_coordinates import is_supported_native_coordinate

GRID_UM: Final[float] = 0.001
_MAX_REPEAT_COMMANDS: Final[int] = 1_000_000


class GerberError(ValueError):
    """The fabrication data cannot be interpreted unambiguously."""


@dataclass(frozen=True)
class Attribute:
    """An attribute event at a command offset in the original file, including TD."""

    command: str
    name: str
    values: Tuple[str, ...]
    offset: int
    line: int


@dataclass(frozen=True)
class Command:
    body: str
    extended: bool
    offset: int
    line: int

    def attribute(self) -> Optional[Attribute]:
        value = self.body
        if not self.extended:
            comment = re.fullmatch(r'G0?4\s*#@!\s*(.*)', value, re.DOTALL)
            if not comment:
                return None
            value = comment[1].strip()
        match = re.fullmatch(r'(TF|TA|TO|TD)([^,]*)(?:,(.*))?', value, re.DOTALL)
        if not match:
            return None
        values = tuple(match[3].split(',')) if match[3] is not None else ()
        return Attribute(match[1], match[2], values, self.offset, self.line)


def commands(text: str, filename: str) -> Iterator[Command]:
    """Keep aperture macros intact. Each macro primitive has its own internal '*'."""
    def breaks(start: int, stop: int) -> int:
        return text.count('\n', start, stop) + text.count('\r', start, stop) - text.count('\r\n', start, stop)

    index, line = 0, 1
    ended = False
    while index < len(text):
        start = index
        while index < len(text) and text[index].isspace():
            index += 1
        line += breaks(start, index)
        if index == len(text):
            return
        # Reject trailing metadata at the lexical boundary, before it
        # can change which members the inventory elects to render.
        if ended:
            raise GerberError(f'{filename}:{line}: command after M02')
        extended = text[index] == '%'
        end = text.find('%' if extended else '*', index + 1)
        if end < 0:
            raise GerberError(f'{filename}:{line}: unterminated Gerber command')
        # Embedded CR/LF are insignificant even inside attributes. Use
        # the unmodified text below for positions and source diagnostics.
        body = text[index + int(extended):end].replace('\r', '').replace('\n', '').strip()
        if extended:
            if not body.endswith('*'):
                raise GerberError(f'{filename}:{line}: extended command needs a terminating *')
            body = body[:-1]
            if '*' in body and not body.startswith('AM'):
                raise GerberError(f'{filename}:{line}: multiple extended commands in one block are unsupported')
        ended = not extended and ''.join(body.split()) in ('M2', 'M02')
        yield Command(body, extended, index, line)
        line += breaks(index, end + 1)
        index = end + 1


def nc_attributes(text: str) -> Iterator[Attribute]:
    """XNC and Excellon carry fabrication attributes inside semicolon comments."""
    offset = 0
    for line, value in enumerate(text.splitlines(keepends=True), 1):
        match = re.match(r'\s*;\s*#@!\s*(.+)', value)
        if match:
            event = Command(match[1].strip(), True, offset, line).attribute()
            if event:
                yield event
        offset += len(value)


def decode_attribute(value: str, where: str) -> str:
    """Decode after splitting the fields so an escaped comma stays in its field."""
    def decode(match: re.Match) -> str:
        code = int(match[1] or match[2], 16)
        if code > 0x10ffff or 0xd800 <= code <= 0xdfff:
            raise GerberError(f'{where}: invalid Unicode escape in attribute')
        return chr(code)

    return re.sub(r'\\u([0-9a-fA-F]{4})|\\U([0-9a-fA-F]{8})', decode, value)


def file_attributes(attributes: Tuple[Attribute, ...], filename: str) -> Dict[str, Tuple[str, ...]]:
    result: Dict[str, Tuple[str, ...]] = {}
    for item in attributes:
        if item.command == 'TF':
            values = tuple(decode_attribute(v, f'{filename}:{item.line}') for v in item.values)
            if item.name in result and result[item.name] != values:
                raise GerberError(f'{filename}:{item.line}: conflicting TF{item.name}')
            result[item.name] = values
    return result


@dataclass
class GerberCoordinates:
    """One coordinate convention for geometry validation and IPC pad registration."""

    digits: Dict[str, Tuple[int, int]] = field(default_factory=dict)
    trailing: bool = False
    scale: Optional[int] = None

    def declare(self, body: str, where: str):
        if body.startswith('FS'):
            fmt = re.fullmatch(r'FS([LTD]?)AX([0-6])([0-6])Y([0-6])([0-6])', body)
            if self.digits or not fmt:
                raise GerberError(f'{where}: unsupported coordinate format {body}')
            self.trailing = fmt[1] == 'T'
            self.digits = {'X': (int(fmt[2]), int(fmt[3])), 'Y': (int(fmt[4]), int(fmt[5]))}
        elif body.startswith('MO'):
            if self.scale is not None or body not in ('MOMM', 'MOIN'):
                raise GerberError(f'{where}: invalid or repeated units {body}')
            self.scale = round((1000 if body == 'MOMM' else 25400) / GRID_UM)

    def decode(self, axis: str, raw: str, where: str) -> int:
        return round(self.position(axis, raw, where))

    def position(self, axis: str, raw: str, where: str) -> Decimal:
        if not self.digits or self.scale is None:
            raise GerberError(f'{where}: specify coordinate format (FS) and units (MO) before drawing')
        whole, fraction = self.digits[axis]
        digits = raw.lstrip('+-')
        if len(digits) > whole + fraction:
            raise GerberError(f'{where}: {axis}{raw} exceeds declared coordinate format')
        if self.trailing:
            digits = digits.ljust(whole + fraction, '0')
        magnitude = Decimal(digits).scaleb(-fraction) * self.scale
        value = -magnitude if raw.startswith('-') else magnitude
        if not is_supported_native_coordinate(round(value)):
            raise GerberError(f'{where}: {axis}{raw} outside the supported artwork grid')
        return value


@dataclass
class _PlotState:
    """Modal values that an ordered step-and-repeat copy inherits from its start."""

    settings: Dict[str, str] = field(default_factory=lambda: {
        'LP': '%LPD*%', 'LM': '%LMN*%', 'LR': '%LR0*%', 'LS': '%LS1*%',
        'interpolation': 'G01*', 'quadrant': 'G75*'})
    x: str = '0'
    y: str = '0'

    def observe(self, text: str):
        if text.startswith('%'):
            if text[1:3] in ('LP', 'LM', 'LR', 'LS'):
                self.settings[text[1:3]] = text
            return
        for key, raw in re.findall(r'([GXYD])([+-]?\d+)', text):
            if key == 'G' and int(raw) in (1, 2, 3):
                self.settings['interpolation'] = 'G' + raw + '*'
            elif key == 'G' and int(raw) in (74, 75):
                self.settings['quadrant'] = 'G' + raw + '*'
            elif key == 'D' and int(raw) >= 10:
                self.settings['aperture'] = 'D' + raw + '*'
            elif key == 'X':
                self.x = raw
            elif key == 'Y':
                self.y = raw

    def snapshot(self) -> List[str]:
        return [*self.settings.values(), f'X{self.x}Y{self.y}D02*']


def ordered_repeats(stream: List[str], source_lines: Optional[List[int]] = None) -> List[str]:
    """KLayout repeats each primitive. Mixed polarity needs block-major order (§4.12)."""
    state = _PlotState()
    result: List[str] = []
    expanded: List[int] = []

    def emit(records: List[str], start: int, *, generated: bool = False):
        result.extend(records)
        if source_lines is not None:
            if generated:
                expanded.extend([source_lines[start]] * len(records))
            else:
                expanded.extend(source_lines[start:start + len(records)])

    position = 0
    while position < len(stream):
        record = stream[position]
        position += 1
        if not record.startswith('%SRX'):
            state.observe(record)
            emit([record], position - 1)
            continue
        end = stream.index('%SR*%', position)
        first = position
        block = stream[first:end]
        position = end + 1
        if not any(item.startswith('%LP') for item in block):
            emit(stream[first - 1:end + 1], first - 1)
        else:
            repeat = re.fullmatch(r'%SRX(\d+)Y(\d+)I([\d.]+)J([\d.]+)\*%', record)
            nx, ny = int(repeat[1]), int(repeat[2])
            dx, dy = Decimal(repeat[3]), Decimal(repeat[4])
            entry = state.snapshot()
            for ix in range(nx):
                for iy in range(ny):
                    # OF is generated only for KLayout. It translates all coordinates
                    # together without moving arc centers relative to their start.
                    emit([f'%OFA{ix * dx:f}B{iy * dy:f}*%', *entry], first - 1, generated=True)
                    emit(block, first)
            emit(['%OFA0B0*%'], end)
        for item in block:
            state.observe(item)
    if source_lines is not None:
        source_lines[:] = expanded
    return result


@dataclass
class CurrentPoint:
    """Gerber §4.7: a draw without X and Y ends at the current point.

    KLayout drops these draws, for example `G75` full circles and zero-length
    draws. Artwork and net attribution therefore write out the same modal coordinates.
    """

    x: str = '0'
    y: str = '0'
    operation: int = 2

    def materialized(self, command: str) -> str:
        """The command with the current point as end coordinates if it draws without them."""
        tokens = re.findall(r'([GXYIJD])([+-]?\d+)', command)
        codes = [int(raw) for key, raw in tokens if key == 'D']
        draws = 1 in codes or (not codes and self.operation == 1 and any(key in 'IJ' for key, _ in tokens))
        if draws and not any(key in 'XY' for key, _ in tokens):
            command = f'X{self.x}Y{self.y}{command}'
        for key, raw in tokens:
            if key == 'X':
                self.x = raw
            elif key == 'Y':
                self.y = raw
            elif key == 'D' and int(raw) in (1, 2, 3):
                self.operation = int(raw)
        return command


@dataclass
class _Contours:
    """A region consists of closed contours, each starting with a move."""

    start_line: Optional[int] = None
    start: Optional[Tuple[Decimal, Decimal]] = None
    point: Tuple[Decimal, Decimal] = (Decimal(0), Decimal(0))
    operation: int = 2
    interpolation: int = 1
    quadrant: Optional[int] = None
    drawn: bool = False

    def check_arc(self, x: Decimal, y: Decimal, i: Decimal, j: Decimal, where: str):
        if self.quadrant is None:
            raise GerberError(f'{where}: circular drawing requires a preceding G75')
        if self.quadrant == 75:
            return

        # Gerber §8.1. G74 offsets are unsigned. Among the centres with
        # least radial deviation, require the requested direction and a
        # sweep of at most 90°. Test before snapping inch data to the grid.
        dx, dy = x - self.point[0], y - self.point[1]
        radius = (i * i + j * j).sqrt()

        def candidate(a: Decimal, b: Decimal) -> Tuple[Decimal, bool]:
            ex, ey = dx - a, dy - b
            deviation = abs((ex * ex + ey * ey).sqrt() - radius)
            # Start and end radii are (-a, -b) and (ex, ey).
            cross = b * ex - a * ey
            forwards = cross < 0 if self.interpolation == 2 else cross > 0
            return deviation, not (forwards and a * ex + b * ey <= 0)

        _, invalid = min(candidate(a, b) for a in (i, -i) for b in (j, -j))
        if invalid or i < 0 or j < 0:
            raise GerberError(f'{where}: unsupported G74 arc, use G75 with signed offsets for sweeps over 90 degrees')

    def close(self, where: str):
        if not self.drawn or self.point != self.start:
            raise GerberError(f'{where}: empty or open region contour')
        self.start = None
        self.drawn = False

    def observe(self, text: str, line: int, filename: str, coordinates: GerberCoordinates):
        where = f'{filename}:{line}'
        if text == 'G36':
            if self.start_line is not None:
                raise GerberError(f'{where}: nested region')
            self.start_line = line
            return
        if text == 'G37':
            if self.start_line is None:
                raise GerberError(f'{where}: unmatched region end')
            self.close(where)
            self.start_line = None
            return
        if re.search(r'G0*3[67](?!\d)', text):
            raise GerberError(f'{where}: combined region delimiters are unsupported')

        x, y = self.point
        i = j = Decimal(0)
        moved = False
        for axis, raw in re.findall(r'([GDXYIJ])([+-]?\d+)', text):
            if axis == 'G':
                if int(raw) in (1, 2, 3):
                    self.interpolation = int(raw)
                elif int(raw) in (74, 75):
                    self.quadrant = int(raw)
            elif axis == 'D':
                if int(raw) in (1, 2, 3):
                    self.operation = int(raw)
                    moved = True
            elif axis in 'IJ':
                if axis == 'I':
                    i = coordinates.position('X', raw, where)
                else:
                    j = coordinates.position('Y', raw, where)
                moved = True
            else:
                value = coordinates.position(axis, raw, where)
                x, y = (value, y) if axis == 'X' else (x, value)
                moved = True
        # Gerber §4.7.2 requires the mode at the draw, not at G02/G03,
        # which may also precede moves, flashes or another mode change.
        if moved and self.operation == 1 and self.interpolation != 1:
            self.check_arc(x, y, i, j, where)
        if moved and self.start_line is not None:
            if self.operation == 2:
                if self.start is not None:
                    self.close(where)
                self.start = (x, y)
            elif self.operation == 1 and self.start is not None:
                self.drawn = True
            else:
                raise GerberError(f'{where}: expected a move followed by region contour draws')
        self.point = (x, y)


def normalized_artwork(text: str, filename: str, profile: bool, *,
                       source_lines: Optional[List[int]] = None) -> str:
    """Render geometry without name-dependent flushes or guessed first-clear polarity."""
    output: List[str] = ['%LPD*%']
    coordinates = GerberCoordinates()
    contours = _Contours()
    point = CurrentPoint()
    apertures = set()
    if source_lines is not None:
        source_lines[:] = [1]
    ended = False
    repeat_line: Optional[int] = None
    seen_repeat = False
    repeated_commands = 0
    for cmd in commands(text, filename):
        body = cmd.body
        # Check before skipping attributes, including comment attributes
        # (§5.4). KLayout applies the polarity at G37 to the whole fill.
        attribute = cmd.attribute()
        if contours.start_line is not None and (cmd.extended or attribute):
            raise GerberError(f'{filename}:{cmd.line}: {body[:40]} is not allowed inside a region')
        if attribute:
            if attribute.command == 'TA' and attribute.name == '.AperFunction' and attribute.values:
                purpose = decode_attribute(attribute.values[0], f'{filename}:{cmd.line}')
                if purpose == 'NonMaterial' or (purpose == 'Profile' and not profile):
                    raise GerberError(f'{filename}:{cmd.line}: unsupported drawing aperture {purpose} in material image')
            continue
        if not cmd.extended and re.match(r'^(?:G04|G4(?!\d))', body):
            continue
        if source_lines is not None:
            source_lines.append(cmd.line)
        if cmd.extended:
            kind = body[:2]
            if kind not in ('FS', 'MO', 'AD', 'AM', 'LP', 'LM', 'LR', 'LS', 'AB', 'SR'):
                raise GerberError(f'{filename}:{cmd.line}: unsupported extended command {kind}')
            coordinates.declare(body, f'{filename}:{cmd.line}')
            if kind == 'LP' and body not in ('LPD', 'LPC'):
                raise GerberError(f'{filename}:{cmd.line}: unsupported polarity {body}')
            if kind == 'SR':
                if body == 'SR' and repeat_line is not None:
                    # Bound both explicit mixed-polarity and native step-and-repeat
                    # expansion before handing the input to KLayout.
                    block_length = len(output) - repeat_start
                    repeated_commands += copies * max(1, block_length)
                    if repeated_commands > _MAX_REPEAT_COMMANDS:
                        raise GerberError(f'{filename}:{repeat_line}: step-and-repeat exceeds '
                                          f'{_MAX_REPEAT_COMMANDS} expanded commands')
                    repeat_line = None
                elif (repeat_line is None and
                      re.fullmatch(r'SRX[1-9]\d*Y[1-9]\d*I(?:\d+(?:\.\d*)?|\.\d+)J(?:\d+(?:\.\d*)?|\.\d+)', body)):
                    x, y = re.match(r'SRX(\d+)Y(\d+)', body).groups()
                    if max(len(x), len(y)) > len(str(_MAX_REPEAT_COMMANDS)):
                        raise GerberError(f'{filename}:{cmd.line}: excessive step-and-repeat count')
                    copies = int(x) * int(y)
                    repeat_start = len(output) + 1
                    repeat_line = cmd.line
                    seen_repeat = True
                else:
                    raise GerberError(f'{filename}:{cmd.line}: unsupported or unmatched step-and-repeat {body}')
            if repeat_line is not None and kind in ('AB', 'AM', 'AD'):
                raise GerberError(f'{filename}:{cmd.line}: {kind} definition inside step-and-repeat is unsupported')
            if kind == 'AM':
                for primitive in body.split('*')[1:]:
                    feature = primitive.strip()
                    if (feature and not feature.startswith(('$', '0')) and
                            feature.partition(',')[0] not in ('1', '2', '4', '5', '6', '7', '20', '21', '22')):
                        raise GerberError(f'{filename}:{cmd.line}: unsupported macro primitive {feature[:22]}')
            # The renderer fills the holes of R/P flashes and flattens
            # aperture blocks before compositing. A separate clear would
            # erase underlying copper, so fail before either polarity is drawn.
            if kind == 'AB':
                raise GerberError(f'{filename}:{cmd.line}: unsupported aperture block')
            if kind == 'AD':
                definition = re.fullmatch(r'ADD?(\d+)([^,]+)(?:,(.*))?', body)
                if not definition:
                    raise GerberError(f'{filename}:{cmd.line}: invalid aperture definition')
                apertures.add(int(definition[1]))
                count = len((definition[3] or '').split('X'))
                if (definition[2] == 'R' and count > 2) or (definition[2] == 'P' and count > 3):
                    raise GerberError(f'{filename}:{cmd.line}: unsupported {definition[2]} aperture hole')
            if kind == 'AD' and profile:
                aperture = re.fullmatch(r'ADD?(\d+)C(?:,[^*]+)?', body)
                if not aperture:
                    raise GerberError(f'{filename}:{cmd.line}: profile requires a circular drawing aperture')
                # The profile is its centerline, independent of plotting pen width.
                body = f'ADD{aperture[1]}C,0'
            output.append('%' + body + '*%')
        else:
            compact = ''.join(body.split())
            for code in re.findall(r'G(\d+)', compact):
                # Some writers set quadrant mode immediately before a contour arc.
                if contours.start_line is not None and int(code) not in (1, 2, 3, 36, 37, 74, 75):
                    raise GerberError(f'{filename}:{cmd.line}: G{code} is not allowed inside a region')
                if int(code) not in (1, 2, 3, 36, 37, 54, 74, 75):
                    raise GerberError(f'{filename}:{cmd.line}: unsupported command G{code}')
            for code in re.findall(r'D(\d+)', compact):
                if contours.start_line is not None and int(code) not in (1, 2):
                    raise GerberError(f'{filename}:{cmd.line}: D{code} is not allowed inside a region')
                if int(code) >= 10 and int(code) not in apertures:
                    raise GerberError(f'{filename}:{cmd.line}: undefined aperture D{code}')
                if int(code) == 0 or 4 <= int(code) <= 9:
                    raise GerberError(f'{filename}:{cmd.line}: unsupported command D{code}')
            if compact in ('M02', 'M2'):
                ended = True
            elif not re.fullmatch(r'(?:G\d+|D\d+|[XYIJ][+-]?\d+)+', compact):
                raise GerberError(f'{filename}:{cmd.line}: unsupported Gerber command {body[:40]}')
            compact = point.materialized(compact)
            contours.observe(compact, cmd.line, filename, coordinates)
            output.append(compact + '*')
    if contours.start_line is not None:
        raise GerberError(f'{filename}:{contours.start_line}: unclosed region, expected G37')
    if repeat_line is not None:
        raise GerberError(f'{filename}:{repeat_line}: unclosed SR block')
    if not (coordinates.digits and coordinates.scale and ended):
        raise GerberError(f'{filename}: expected coordinate format (FS), units (MO) and end (M02)')
    return '\n'.join(ordered_repeats(output, source_lines) if seen_repeat else output) + '\n'
