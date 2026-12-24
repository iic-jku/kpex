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
The names and texts of a layout, which can have any bytes, while KLayout's Python strings are UTF-8 only
(e.g. 'µ' as the byte B5, as tools with Latin-1 write it): KLayout raises a RuntimeError for such a one

NOTE: with the bytes that aren't UTF-8 as errors='surrogateescape' has them, like the names read from netlists,
      so that they compare as such, but no stream, file, protobuf message or KLayout object takes them
      (see kpex.util.stdio.printable)
"""

from __future__ import annotations

import ast
import re

import klayout.db as kdb
import klayout.tl as tl


def _unquoted(text: str) -> str:
    r"""
    :param text: as KLayout writes a text object, with each byte that isn't ASCII as octal escape,
                 e.g. ('B\265',r0 0,0)
    """
    quoted = re.match(r"\(('(?:[^'\\]|\\.)*')", text)[1]
    return ast.literal_eval(f'b{quoted}').decode('utf-8', errors='surrogateescape')


def text_string(shape: kdb.Shape) -> str:
    """
    :param shape: a text
    """
    try:
        return shape.text_string
    except RuntimeError:
        return _unquoted(str(shape.text))


def cell_name(cell: kdb.Cell) -> str:
    try:
        return cell.name
    except RuntimeError:
        # NOTE: an expression passes the name on to the text without making a Python string of it
        return _unquoted(tl.Expression('Text.new(cell.name, Trans.new).to_s', {'cell': cell}).eval())
