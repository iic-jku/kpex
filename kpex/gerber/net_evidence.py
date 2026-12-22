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

"""Surviving object net attributes and registered KiCad IPC-D-356A pad records."""

from __future__ import annotations

from dataclasses import dataclass, replace
from decimal import Decimal
from itertools import batched
from pathlib import Path
import re
from typing import Dict, Iterator, List, Optional, Set, Tuple

import klayout.db as kdb

from kpex.klayout.native_coordinates import is_supported_native_coordinate

from .artwork import BoardArtwork, render_images
from .commands import (GRID_UM, Attribute, CurrentPoint, GerberCoordinates, GerberError, commands, decode_attribute,
                       ordered_repeats)
from .drills import nc_image
from .inventory import ArtworkFile, is_nc_program


def _net_value(attr: Attribute, path: str) -> Optional[str]:
    if len(attr.values) > 1:
        raise GerberError(f'{path}:{attr.line}: multiple nets on one object (net tie) are unsupported')
    if not attr.values:
        return None
    name = decode_attribute(attr.values[0], f'{path}:{attr.line}')
    return None if name in ('', 'N/C') else name


def _attributed_program(item: ArtworkFile,
                        flash_groups: Optional[Dict[int, str]] = None) -> List[Tuple[Optional[str], str, str]]:
    """One parsed instruction stream shared by every net mask on this foil.

    Each instruction contains the owner of the depositing object, what to render
    for its owner, and what to render for everyone else. All erases are broadcast.
    Foreign deposits become moves so they preserve both XY and the preceding
    ownership. Consequently overlapping deposits can expose a short, and a
    deposit in a cleared opening never resurrects the earlier name.
    """
    result = []
    active = None
    point = CurrentPoint()
    in_region = False
    deposit = item.polarity == 'Positive'

    def append(text: str, other: Optional[str] = None):
        result.append((active, text, text if other is None or not deposit else other))

    # KLayout treats an initial clear mode as a negative-image convention.
    # Establish an empty positive canvas before any erases, as in read_artwork.
    append('%LPD*%')
    if not deposit:
        append('%LPC*%')
    for cmd in commands(item.text, item.path):
        body = cmd.body
        attr = cmd.attribute()
        if attr:
            is_name = attr.command == 'TO' and attr.name == '.N'
            deletes_name = attr.command == 'TD' and attr.name in ('.N', '')
            if is_name or deletes_name:
                if in_region:
                    raise GerberError(f'{item.path}:{cmd.line}: net change inside a region')
                active = _net_value(attr, item.path) if is_name else None
            continue
        if cmd.extended:
            if body.startswith('AB'):
                raise GerberError(f'{item.path}:{cmd.line}: net attribution through an aperture block is unsupported')
            if body in ('LPD', 'LPC'):
                deposit = (body == 'LPD') == (item.polarity == 'Positive')
                body = 'LPD' if deposit else 'LPC'
            append(f'%{body}*%')
            continue
        if re.match(r'^G0?4', body):
            continue
        if body in ('G36', 'G37'):
            in_region = body == 'G36'
            if flash_groups is not None:
                active = None
            append(body + '*', '')
            continue
        body = point.materialized(''.join(body.split()))
        tokens = re.findall(r'([GDXYIJM])([+-]?\d+)', body)
        if any(key == 'G' and int(v) in (36, 37) for key, v in tokens):
            raise GerberError(f'{item.path}:{cmd.line}: combined region delimiters unsupported for attribution')
        d = next((int(v) for key, v in tokens if key == 'D'), None)
        if d in (1, 2, 3) or any(key in 'XY' for key, v in tokens):
            if d and d >= 10:
                raise GerberError(f'{item.path}:{cmd.line}: combined aperture selection and coordinates')
            geometry = ''.join(key + v for key, v in tokens if key != 'D')
            move = ''.join(key + v for key, v in tokens if key not in 'DIJ')
            if flash_groups is not None:
                active = flash_groups.get(cmd.offset)
            append(f'{geometry}D{point.operation:02}*', f'{move}D02*')
        else:
            append(body + '*')
    return result


def object_evidence(board: BoardArtwork) -> Iterator[Tuple[int, str, kdb.Region]]:
    for item in board.files:
        if not item.function.startswith(('Copper,', 'Plated,')):
            continue
        names = sorted({name for attr in item.attributes if attr.command == 'TO' and attr.name == '.N'
                        if (name := _net_value(attr, item.path)) is not None})
        if not names:
            continue
        number = 0 if item.function.startswith('Plated,') else int(item.function.split(',')[1][1:])
        if is_nc_program(item.text):
            item = replace(item, text=nc_image(item, retain_names=True))
        for name, shape in _masks(item, names):
            yield number, name, (shape & board.copper[number]) if number else shape


def _masks(item: ArtworkFile, names: List[str],
           flash_groups: Optional[Dict[int, str]] = None) -> Iterator[Tuple[str, kdb.Region]]:
    program = _attributed_program(item, flash_groups)
    repeats = any(text.startswith('%SRX') for _, text, _ in program)
    def mask(name: str) -> str:
        source = [own if active == name else other for active, own, other in program]
        return '\n'.join(ordered_repeats(source) if repeats else source)
    # Each name replays the foil with foreign deposits suppressed. Avoid
    # holding a complete copy of the input and layout for every net at once.
    for batch in batched(names, 8):
        layout = render_images([(item.path, mask(name)) for name in batch], GRID_UM)
        top = layout.top_cell()
        if top:
            for index, name in enumerate(batch, 1):
                shape = kdb.Region(top.begin_shapes_rec(layout.layer(index, 0))).merged()
                yield name, shape


@dataclass(frozen=True)
class PadRecord:
    name: Optional[str]
    kind: int
    layer: int
    point: kdb.Point
    where: str
    tolerance: int


def ipc_pads(path: Path, dbu_um: float) -> Iterator[PadRecord]:
    """KiCad IPC-D-356A subset. CUST 0 uses decimils and a fixed 14-character net field."""
    unit = False
    ended = False
    aliases: Dict[str, str] = {}
    try:
        lines = path.read_text(encoding='ascii').splitlines()
    except (OSError, UnicodeError) as exc:
        raise GerberError(f'{path}: cannot read ASCII IPC-D-356A pads: {exc}') from exc
    for number, line in enumerate(lines, 1):
        where = f'{path}:{number}'
        line = line.rstrip()
        if not line or line.startswith('C'):
            continue
        if ended:
            raise GerberError(f'{where}: data after IPC-D-356A end')
        if line.startswith('P '):
            words = line.split()
            if words[1:] == ['UNITS', 'CUST', '0'] and not unit:
                unit = True
            elif len(words) >= 3 and words[1] == 'JOB':
                pass
            elif words[1:] in (['CODE', '00'], ['VER', 'IPC-D-356A'], ['IMAGE', 'PRIMARY'], ['arrayDim', 'N']):
                pass
            elif alias := re.fullmatch(r'P\s+NNAME\s*(\S+)\s+(\S+)', line):
                if alias[1] in aliases:
                    raise GerberError(f'{where}: duplicate IPC net alias {alias[1]}')
                aliases[alias[1]] = alias[2]
            else:
                raise GerberError(f'{where}: unsupported IPC-D-356 parameter {line}')
            continue
        if line == '999':
            ended = True
            continue
        if not unit or line[:3] not in ('317', '327', '367'):
            raise GerberError(f'{where}: unsupported IPC pad or missing CUST 0 units: {line[:18]}')
        access = re.match(r'A(\d\d)X([+-]\d{6})Y([+-]\d{6})(?=X)', line[38:])
        kind = int(line[:3])
        hole = line[32:38]
        valid_hole = (hole == '      ' if kind == 327 else
                      re.fullmatch(r'D\d{4}' + ('P' if kind == 317 else 'U'), hole))
        if not access or not valid_hole:
            raise GerberError(f'{where}: malformed IPC pad location or hole designation')
        name = line[3:17].strip()
        name = aliases.get(name, name)
        scale = Decimal('2.54') / Decimal(str(dbu_um))
        x, y = round(int(access[2]) * scale), round(int(access[3]) * scale)
        if not is_supported_native_coordinate(x) or not is_supported_native_coordinate(y):
            raise GerberError(f'{where}: IPC pad outside the supported artwork grid')
        point = kdb.Point(x, y)
        yield PadRecord(None if name in ('N/C', '') else name, int(line[:3]), int(access[1]), point, where,
                        round(scale / 2))
    if not unit or not ended:
        raise GerberError(f'{path}: incomplete IPC-D-356A file, expected CUST 0 units and 999 end')


def flash_centers(item: ArtworkFile) -> Set[Tuple[int, int]]:
    """Registration witnesses for IPC surface pads: explicit Gerber flash centres on that foil."""
    fmt = GerberCoordinates()
    coordinates = {'X': 0, 'Y': 0}
    operation = 2
    deposit = item.polarity == 'Positive'
    # Separate deposits across erases. A later trace, region or offset
    # flash cannot restore a previous pad as an IPC registration point.
    groups: Dict[int, str] = {}
    centres: Dict[str, Set[Tuple[int, int]]] = {}
    group = '0'

    for cmd in commands(item.text, item.path):
        body = cmd.body
        if cmd.extended:
            if body.startswith(('AB', 'SR')):
                raise GerberError(f'{item.path}:{cmd.line}: IPC registration with block/repeated flashes unsupported')
            fmt.declare(body, f'{item.path}:{cmd.line}')
            if body in ('LPD', 'LPC'):
                deposit = (body == 'LPD') == (item.polarity == 'Positive')
                if not deposit:
                    group = str(cmd.offset)
            continue
        if re.match(r'^G0?4', body):
            continue
        for axis, raw in re.findall(r'([XY])([+-]?\d+)', body):
            coordinates[axis] = fmt.decode(axis, raw, f'{item.path}:{cmd.line}')
        code = re.search(r'D(\d+)', body)
        if code and int(code[1]) in (1, 2, 3):
            operation = int(code[1])
        if operation == 3 and deposit and (re.search(r'[XY]', body) or (code and int(code[1]) == 3)):
            groups[cmd.offset] = group
            centres.setdefault(group, set()).add((coordinates['X'], coordinates['Y']))
    surviving = set()
    for group, mask in _masks(item, list(centres), groups):
        shapes = kdb.Shapes()
        for polygon in mask.each():
            shapes.insert(polygon)
        for xy in centres[group]:
            point = kdb.Point(*xy)
            if any(s.polygon.inside(point) for s in shapes.each_touching(kdb.Box(point, point))):
                surviving.add(xy)
    return surviving
