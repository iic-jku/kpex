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


from __future__ import annotations

from pathlib import Path

import allure
import klayout.db as kdb
import pytest

from kpex.klayout.strings import cell_name, text_string
from tests.common.names_not_utf8 import write_gds_with_names

# NOTE: as bytes, as no report takes them as text: UTF-8, Latin-1, and what KLayout or Python escapes,
#       with a digit after the byte, which isn't part of its octal escape
NAMES = [b'A', 'µ'.encode('utf-8'), b'B\xb5', b'\xb57', b'\x80\xff', b"\xb5'\"\\xb5\\265", b'\xb5\t(a),b c']


@allure.parent_suite("Unit Tests")
@allure.tag("KLayout", "Encoding")
@pytest.mark.parametrize('name', NAMES)
def test_names_of_a_layout_have_any_bytes(tmp_path: Path, name: bytes):
    layout = kdb.Layout()
    layout.create_cell('CELL').shapes(layout.layer(1, 0)).insert(kdb.Text('LABEL', kdb.Trans(kdb.Vector(10, -20))))
    path = write_gds_with_names(layout, tmp_path / 'layout.gds', {'CELL': name, 'LABEL': name})

    read = kdb.Layout()
    read.read(str(path))
    cell, = read.each_cell()
    text, = cell.shapes(read.layer(1, 0)).each()
    assert text_string(text).encode('utf-8', errors='surrogateescape') == name
    assert cell_name(cell).encode('utf-8', errors='surrogateescape') == name
