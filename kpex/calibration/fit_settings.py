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
"""Compare physical fit settings and validate exact holdout coordinates."""

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple

from google.protobuf.json_format import MessageToDict
from google.protobuf.message import Message

from .validation import CalibrationError
from ..pex25d.writer import format_exact


def require_available_coordinates(requested: Iterable[Fraction], available: Iterable[Fraction], label: str):
    available = set(available)
    missing = sorted(set(requested) - available)
    if missing:
        names = ', '.join(format_exact(value) for value in missing)
        choices = ', '.join(format_exact(value) for value in sorted(available)) or '(none)'
        raise CalibrationError(f'Unknown validation {label} in micrometers: {names}; valid {label}: {choices}')


def _difference(first: Any, other: Any, path: str) -> Optional[Tuple[str, Any, Any]]:
    # Reflection stays at this diagnostic boundary. The stored contracts remain protobuf messages.
    if isinstance(first, Message) and isinstance(other, Message):
        first = MessageToDict(first, preserving_proto_field_name=True)
        other = MessageToDict(other, preserving_proto_field_name=True)
    if isinstance(first, Mapping) and isinstance(other, Mapping):
        for name in dict.fromkeys([*first, *other]):
            difference = _difference(first.get(name), other.get(name), f'{path}.{name}' if path else name)
            if difference:
                return difference
    elif isinstance(first, (tuple, list)) and isinstance(other, (tuple, list)) and len(first) == len(other):
        for index, (left, right) in enumerate(zip(first, other)):
            difference = _difference(left, right, f'{path}[{index}]')
            if difference:
                return difference
    elif first != other:
        return path, first, other
    return None


def _display(value: Any) -> str:
    if value is None:
        return '(unset)'
    if isinstance(value, Fraction):
        return format_exact(value)
    return str(value)


@dataclass
class FitSettingsComparison:
    """Retain the first case so a mismatch identifies both cases and the exact setting."""

    case_id: str = ''
    values: Dict[str, Any] = field(default_factory=dict)

    def check(self, case_id: str, values: Dict[str, Any]):
        if not self.case_id:
            self.case_id, self.values = case_id, values
            return
        difference = _difference(self.values, values, '')
        if difference:
            name, first, other = difference
            raise CalibrationError(f"Cases '{self.case_id}' and '{case_id}' differ in {name}: "
                                   f'{_display(first)} != {_display(other)}')
