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

"""Changes of saved extraction results, as an edit or a stale file would leave them."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Protocol

from kpex.common.artifacts import ProtobufEncoding, read_message, write_message
from kpex_protobuf.kpex.result.pex_result_pb2 import PEXResult


class SavedPEXResult(Protocol):
    path: Path
    encoding: ProtobufEncoding


def rewrite_result(saved: SavedPEXResult, change: Callable[[PEXResult], None]):
    """Changes the saved result itself, not the artifacts it references"""
    result = read_message(saved.path, PEXResult(), max_bytes=1 << 30, encoding=saved.encoding)
    change(result)
    write_message(saved.path, result, replace=True, encoding=saved.encoding)
