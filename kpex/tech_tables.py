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

"""Units, value domains and row keys that the technology schema declares for its tables."""

from __future__ import annotations

from collections import Counter
import math
from typing import Any, Dict, List, Optional, Tuple

from google.protobuf.descriptor import Descriptor, FieldDescriptor
from google.protobuf.message import Message

from kpex_protobuf.kpex.tech.table_schema_pb2 import Quantity, quantity, table_row


def declared_quantity(field: FieldDescriptor) -> Optional[Quantity]:
    """The unit and value domain of a numerical field, or None if it declares none."""
    options = field.GetOptions()
    return options.Extensions[quantity] if options.HasExtension(quantity) else None


def row_key_fields(descriptor: Descriptor) -> Tuple[str, ...]:
    """The fields identifying a row of this message type, empty if it declares none."""
    options = descriptor.GetOptions()
    return tuple(options.Extensions[table_row].key_fields) if options.HasExtension(table_row) else ()


def rows_ordered(descriptor: Descriptor) -> bool:
    """Whether the order of rows of this message type is part of the data."""
    options = descriptor.GetOptions()
    return options.HasExtension(table_row) and options.Extensions[table_row].ordered


def _key_value(row: Message, path: str) -> Any:
    value: Any = row
    for name in path.split('.'):
        value = getattr(value, name)
    return value


def row_key(row: Message) -> Tuple[Any, ...]:
    return tuple(_key_value(row, name) for name in row_key_fields(row.DESCRIPTOR))


def row_key_text(row: Message) -> Dict[str, str]:
    """The key fields and their values, enumerations by their names."""
    text: Dict[str, str] = {}
    for name in row_key_fields(row.DESCRIPTOR):
        *parents, last = name.split('.')
        owner = _key_value(row, '.'.join(parents)) if parents else row
        field = owner.DESCRIPTOR.fields_by_name[last]
        value = getattr(owner, last)
        text[name] = field.enum_type.values_by_number[value].name \
            if field.enum_type is not None and value in field.enum_type.values_by_number else str(value)
    return text


def row_label(row: Message) -> str:
    """Name a row by its directed key roles, e.g. top_layer_name='met2', bottom_layer_name='met1'."""
    return ', '.join(f'{name}={value!r}' for name, value in row_key_text(row).items())


def domain_description(domain: Quantity.Domain) -> str:
    match domain:
        case Quantity.DOMAIN_FINITE:
            return 'a finite value'
        case Quantity.DOMAIN_NONNEGATIVE:
            return 'a finite value >= 0'
        case Quantity.DOMAIN_POSITIVE:
            return 'a finite value > 0'
        case _:
            raise NotImplementedError(f'Value domain {domain} is not implemented')


def in_domain(value: float, domain: Quantity.Domain) -> bool:
    match domain:
        case Quantity.DOMAIN_FINITE:
            return math.isfinite(value)
        case Quantity.DOMAIN_NONNEGATIVE:
            return math.isfinite(value) and value >= 0.0
        case Quantity.DOMAIN_POSITIVE:
            return math.isfinite(value) and value > 0.0
        case _:
            raise NotImplementedError(f'Value domain {domain} is not implemented')


def _element_path(path: str, item: Message, index: int) -> str:
    return f'{path}[{row_label(item)}]' if row_key_fields(item.DESCRIPTOR) else f'{path}[{index}]'


def quantity_problems(message: Message, path: str) -> List[str]:
    """Report every value of the message and its submessages that lies outside its declared domain."""
    problems: List[str] = []
    for field in message.DESCRIPTOR.fields:
        field_path = f'{path}.{field.name}'
        repeated = field.is_repeated
        if field.message_type is not None:
            if field.message_type.GetOptions().map_entry:
                items = getattr(message, field.name)
                if field.message_type.fields_by_name['value'].message_type is not None:
                    for key in sorted(items):
                        problems.extend(quantity_problems(items[key], f'{field_path}[{key!r}]'))
            elif repeated:
                for index, item in enumerate(getattr(message, field.name)):
                    problems.extend(quantity_problems(item, _element_path(field_path, item, index)))
            elif message.HasField(field.name):
                problems.extend(quantity_problems(getattr(message, field.name), field_path))
            continue
        declared = declared_quantity(field)
        if declared is None:
            continue
        if field.cpp_type not in (FieldDescriptor.CPPTYPE_DOUBLE, FieldDescriptor.CPPTYPE_FLOAT):
            raise NotImplementedError(f'Quantity declared on non-floating-point field {field.full_name}')
        if field.has_presence and not message.HasField(field.name):
            continue  # An absent optional value makes no assertion.
        values = getattr(message, field.name) if repeated else [getattr(message, field.name)]
        for index, value in enumerate(values):
            if not in_domain(value, declared.domain):
                where = f'{field_path}[{index}]' if repeated else field_path
                problems.append(f'{where} is {value!r} {declared.unit}; '
                                f'expected {domain_description(declared.domain)}')
    return problems


def keyed_tables(message: Message) -> Dict[str, List[Message]]:
    """The rows of each repeated field with declared row keys, by field path, in singular submessages too."""
    tables: Dict[str, List[Message]] = {}

    def collect(item: Message, prefix: str):
        for field in item.DESCRIPTOR.fields:
            if field.message_type is None or field.message_type.GetOptions().map_entry:
                continue
            path = f'{prefix}{field.name}'
            if field.is_repeated:
                if row_key_fields(field.message_type):
                    tables[path] = list(getattr(item, field.name))
            elif item.HasField(field.name):
                collect(getattr(item, field.name), f'{path}.')

    collect(message, '')
    return tables


def row_key_problems(message: Message) -> List[str]:
    """Report the keyed tables of the message that have empty or repeated row keys."""
    problems: List[str] = []
    for path, rows in keyed_tables(message).items():
        if any(not all(row_key(row)) for row in rows):
            problems.append(f'The {path} table has an empty row key')
        counts = Counter(row_key(row) for row in rows)
        repeated = [row_label(row) for row in rows if counts.pop(row_key(row), 1) > 1]
        if repeated:
            problems.append(f'The {path} table has duplicate row keys: ' + '; '.join(repeated))
    return problems
