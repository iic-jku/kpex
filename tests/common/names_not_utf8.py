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
Layouts and LVS databases with names that aren't UTF-8 (labels, cells), as tools with Latin-1 write them,
which KLayout's Python module reads, but can't write
"""

from __future__ import annotations

import gzip
from pathlib import Path
import re
import struct
from typing import *

import klayout.db as kdb

# NOTE: the record types of the strings of GDS2: STRNAME and SNAME (cells), STRING (texts)
GDS_NAME_RECORD_TYPES = (0x0606, 0x1206, 0x1906)


def write_gds_with_names(layout: kdb.Layout, path: Path, names: Mapping[str, bytes]) -> Path:
    """
    :param names: the bytes of the labels and cells, by their names in the layout
    """
    options = kdb.SaveLayoutOptions()
    options.format = 'GDS2'
    data = layout.write_bytes(options)
    records: List[bytes] = []
    offset = 0
    while offset + 4 <= len(data):
        length, record_type = struct.unpack_from('>HH', data, offset)
        if length < 4:
            break  # NOTE: the padding after the end of the library
        content = data[offset + 4:offset + length]
        if record_type in GDS_NAME_RECORD_TYPES:
            name = content.rstrip(b'\0')
            name = names.get(name.decode('utf-8'), name)
            content = name + b'\0' * (len(name) % 2)
        records.append(struct.pack('>HH', len(content) + 4, record_type) + content)
        offset += length
    path.write_bytes(b''.join(records))
    return path


def write_lvsdb_with_names(lvsdb_path: str, path: Path, names: Mapping[str, bytes]) -> Path:
    r"""
    :param names: the bytes of the labels and cells, by their names in the LVS database,
                  which KLayout writes quoted there, with octal escapes, e.g. 'B\265'
    """
    text = gzip.decompress(Path(lvsdb_path).read_bytes()).decode('utf-8')
    replaced: Set[str] = set()

    def new_word(match: re.Match) -> str:
        new_name = names.get(match[0])
        if new_name is None:
            return match[0]
        replaced.add(match[0])
        escaped = re.sub(r"([\\'])", r'\\\1', new_name.decode('latin-1'))
        return "'" + re.sub(r'[\x80-\xff]', lambda byte: f'\\{ord(byte[0]):03o}', escaped) + "'"

    # NOTE: the quoted ones are messages, e.g. of the comparison with the schematic
    text = re.sub(r"'(?:[^'\\]|\\.)*'|[^\s()']+", new_word, text)
    assert replaced == set(names)
    path.write_bytes(gzip.compress(text.encode('ascii')))
    return path
