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
The standard streams of the command line tools, and what they can show
"""

import codecs
import io
import re
import sys


def use_utf8_stdio():
    """
    Makes stdout and stderr write UTF-8, as Python does by default from 3.15 on (PEP 686).

    A console takes any character anyway, but a pipe or a file gets the encoding of the locale,
    e.g. cp1252 on Windows, which has no ≥ or ∈ of the help and the messages:
    stdout fails on them (UnicodeEncodeError), stderr writes them as \\u2265.
    """
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper) and codecs.lookup(stream.encoding).name != 'utf-8':
            stream.reconfigure(encoding='utf-8', errors=stream.errors)


def is_utf8(text: str) -> bool:
    """
    :param text: read with errors='surrogateescape' (see printable)
    :return: whether all its bytes are UTF-8
    """
    return re.search(r'[\udc80-\udcff]', text) is None


def printable(text: str) -> str:
    r"""
    :param text: read with errors='surrogateescape', e.g. a name in a netlist, which can have any bytes.
                 No stream or file takes it as it is, if it has bytes that aren't UTF-8
    :return: the text with each such byte as escape, e.g. \xb5. Backslashes in front of it, or of characters that
             look like such an escape, are doubled, so that different texts stay different. Others are left as they are
    """
    def escape(match: re.Match) -> str:
        backslashes, end = match.groups()
        # NOTE: surrogateescape reads the byte B5 as U+DCB5
        return 2 * backslashes + (end if end.startswith('x') else f'\\x{ord(end) - 0xDC00:02x}')

    return re.sub(r'(\\*)([\udc80-\udcff]|x[89a-f][0-9a-f])', escape, text)
