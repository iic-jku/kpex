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

"""Schema-based JSON checks for lossy numeric coercion and ambiguous field aliases."""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
import json
from typing import Any, Callable, Dict, Optional, TypeVar

from google.protobuf.descriptor import Descriptor, FieldDescriptor
from google.protobuf.descriptor_pool import Default
from google.protobuf.json_format import Parse, ParseError
from google.protobuf.message import Message


MessageType = TypeVar('MessageType', bound=Message)


def _read_through_double(token: Any) -> bool:
    """Whether the protobuf parser reads an integer token as a double: one with a fraction or an exponent."""
    if isinstance(token, str):
        try:
            int(token)
        except ValueError:
            return True
        return False
    return isinstance(token, Decimal)


def _check_representation(value: Any, descriptor: Descriptor):
    if not isinstance(value, dict):
        return  # The protobuf parser supplies the schema/type diagnostic.
    if descriptor.full_name == 'google.protobuf.Any':
        # Parse already resolved @type. Inspect that message too so fractional
        # integers and duplicate JSON aliases cannot bypass strict checks in Any.
        type_url = value.get('@type')
        if type_url is not None:
            payload_descriptor = Default().FindMessageTypeByName(type_url.rsplit('/', 1)[-1])
            _check_representation({name: item for name, item in value.items() if name != '@type'},
                                  payload_descriptor)
        return
    names: Dict[str, FieldDescriptor] = {
        name: field for field in descriptor.fields for name in (field.name, field.json_name)
    }
    seen = set()
    for name, item in value.items():
        field = names.get(name)
        if field is None:
            continue  # Unknown fields are rejected by Parse, never ignored.
        if field.number in seen:
            raise ParseError(f'Field {descriptor.full_name}.{field.name} occurs through multiple JSON aliases')
        seen.add(field.number)
        if field.message_type is not None and field.message_type.GetOptions().map_entry:
            values = list(item.values()) if isinstance(item, dict) else []
            member = field.message_type.fields_by_name['value']
        else:
            values = item if field.is_repeated and isinstance(item, list) else [item]
            member = field
        for scalar in values:
            if member.type in (FieldDescriptor.TYPE_FLOAT, FieldDescriptor.TYPE_DOUBLE) and isinstance(scalar, bool):
                raise ParseError(f'Boolean is not a number for {descriptor.full_name}.{field.name}')
            if member.type == FieldDescriptor.TYPE_ENUM and isinstance(scalar, bool):
                raise ParseError(f'Boolean is not an enum value for {descriptor.full_name}.{field.name}')
            integer_type = member.type in (
                FieldDescriptor.TYPE_ENUM, FieldDescriptor.TYPE_INT32, FieldDescriptor.TYPE_INT64,
                FieldDescriptor.TYPE_UINT32, FieldDescriptor.TYPE_UINT64, FieldDescriptor.TYPE_SINT32,
                FieldDescriptor.TYPE_SINT64, FieldDescriptor.TYPE_FIXED32, FieldDescriptor.TYPE_FIXED64,
                FieldDescriptor.TYPE_SFIXED32, FieldDescriptor.TYPE_SFIXED64)
            token = scalar
            # Parse also accepts quoted numeric values. Its float fallback
            # can round a fractional digit away before the integral check.
            if integer_type and isinstance(scalar, str) and (
                    member.enum_type is None or scalar not in member.enum_type.values_by_name):
                try:
                    scalar = Decimal(scalar)
                except InvalidOperation as exc:
                    raise ParseError(f'Invalid integer for {descriptor.full_name}.{field.name}') from exc
            if integer_type and isinstance(scalar, Decimal) and (
                    not scalar.is_finite() or scalar != scalar.to_integral_value()):
                raise ParseError(f'Nonintegral number for {descriptor.full_name}.{field.name}')
            # The double that Parse reads an integer with a fraction or an exponent as rounds it to another
            # integer beyond 2**53, e.g. "9007199254740993e0" to 9007199254740992, which may be another ID.
            if integer_type and isinstance(scalar, Decimal) and _read_through_double(token) and \
                    Decimal(float(scalar)) != scalar:
                raise ParseError(f'Integer {token} has no exact double value for {descriptor.full_name}.{field.name}, '
                                 f'unlike its decimal digits')
            if member.message_type is not None:
                _check_representation(scalar, member.message_type)


def _register_any_types(value: Any, descriptor: Descriptor, resolver: Callable[[str], None], depth: int = 0):
    if depth > 100:
        raise ParseError('Maximum protobuf JSON recursion depth exceeded')
    if not isinstance(value, dict):
        return
    if descriptor.full_name == 'google.protobuf.Any':
        url = value.get('@type')
        if not isinstance(url, str):
            return  # Parse supplies the schema diagnostic.
        full_name = url.rsplit('/', 1)[-1]
        try:
            payload = Default().FindMessageTypeByName(full_name)
        except KeyError:
            resolver(full_name)
            payload = Default().FindMessageTypeByName(full_name)
        _register_any_types({name: item for name, item in value.items() if name != '@type'},
                            payload, resolver, depth + 1)
        return
    for field in descriptor.fields:
        if field.message_type is None:
            continue
        for name in {field.name, field.json_name}:
            if name not in value:
                continue
            item = value[name]
            if field.message_type.GetOptions().map_entry:
                member = field.message_type.fields_by_name['value']
                values = list(item.values()) if isinstance(item, dict) else []
            else:
                member = field
                values = item if field.is_repeated and isinstance(item, list) else [item]
            if member.message_type is not None:
                for nested in values:
                    _register_any_types(nested, member.message_type, resolver, depth + 1)


def parse_protobuf_json(text: str, message: MessageType, *,
                        message_type_resolver: Optional[Callable[[str], None]] = None) -> MessageType:
    """Strict schema parsing, optionally registering encountered plugin payloads.

    Descriptor-guided discovery visits Any fields only. The final protobuf parser
    still rejects unknown fields, duplicate keys, oneof conflicts and invalid
    types. Exact decimal checks catch integer tokens that float parsing rounds.
    """
    if message_type_resolver is not None:
        _register_any_types(json.loads(text), message.DESCRIPTOR, message_type_resolver)
    parsed = Parse(text, message, ignore_unknown_fields=False)
    _check_representation(json.loads(text, parse_float=Decimal), message.DESCRIPTOR)
    return parsed
