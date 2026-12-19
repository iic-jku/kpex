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

"""Semantic comparison of technology catalogs and datasets, row by row and including provenance."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from google.protobuf.descriptor import Descriptor, FieldDescriptor
from google.protobuf.json_format import MessageToDict, ParseDict
from google.protobuf.message import Message
from google.protobuf.struct_pb2 import Value

from .tech_catalog import COMPONENT_KINDS, TechnologyCatalogContents, read_technology_catalog
from .tech_info import TechDefError
from .tech_tables import declared_quantity, row_key, row_key_fields, row_key_text, rows_ordered
from kpex_protobuf.kpex.tech.tech_catalog_pb2 import (
    TechnologyCatalog, TechnologyDataset, TechnologyDatasetFile, TechnologyProvenance, TechnologyScenario,
)
from kpex_protobuf.kpex.tech.tech_diff_pb2 import (
    TechnologyChange, TechnologyDiff, TechnologyDiffSide, TechnologyPathElement,
)
from kpex_protobuf.kpex.tech.tech_pb2 import Technology

ChangePath = Tuple[TechnologyPathElement, ...]

_EXACT_INTEGER_LIMIT: int = 2 ** 53  # Larger integers lose precision as a JSON number.


def _element(field: str, key: Optional[Dict[str, str]] = None, index: Optional[int] = None) -> TechnologyPathElement:
    element = TechnologyPathElement(field=field)
    for name, value in (key or {}).items():
        element.key.add(field=name, value=value)
    if index is not None:
        element.index = index
    return element


_DESCRIPTION_FIELD: str = 'description'  # Free text of any message, outside TechnologyProvenance.


def _aspect(field: FieldDescriptor, parent: TechnologyChange.Aspect) -> TechnologyChange.Aspect:
    """Everything within TechnologyProvenance is provenance, whatever its field names."""
    if parent != TechnologyChange.DATA:
        return parent
    if field.message_type is TechnologyProvenance.DESCRIPTOR:
        return TechnologyChange.PROVENANCE
    if field.name == _DESCRIPTION_FIELD and field.type == FieldDescriptor.TYPE_STRING:
        return TechnologyChange.DESCRIPTION
    return TechnologyChange.DATA


def _scalar_value(field: FieldDescriptor, value: Any) -> Value:
    if field.enum_type is not None:
        enum_value = field.enum_type.values_by_number.get(value)
        return Value(string_value=enum_value.name) if enum_value is not None else Value(number_value=value)
    match field.cpp_type:
        case FieldDescriptor.CPPTYPE_BOOL:
            return Value(bool_value=value)
        case FieldDescriptor.CPPTYPE_STRING:
            if field.type == FieldDescriptor.TYPE_BYTES:
                return Value(string_value=base64.b64encode(value).decode('ascii'))
            return Value(string_value=value)
        case FieldDescriptor.CPPTYPE_DOUBLE | FieldDescriptor.CPPTYPE_FLOAT:
            return Value(number_value=value)
        case (FieldDescriptor.CPPTYPE_INT32 | FieldDescriptor.CPPTYPE_INT64 | FieldDescriptor.CPPTYPE_UINT32
              | FieldDescriptor.CPPTYPE_UINT64):
            return Value(number_value=value) if abs(value) <= _EXACT_INTEGER_LIMIT else Value(string_value=str(value))
        case _:
            raise NotImplementedError(f'Comparing {field.full_name} of C++ type {field.cpp_type} is not implemented')


def _message_value(message: Message) -> Value:
    # Zero values are explicit data, e.g. a zero coefficient: keep them in added and removed rows.
    return ParseDict(MessageToDict(message, preserving_proto_field_name=True,
                                   always_print_fields_with_no_presence=True), Value())


def _value(field: FieldDescriptor, value: Any) -> Value:
    if field.is_repeated:
        items = [_message_value(item) if field.message_type is not None else _scalar_value(field, item)
                 for item in value]
        result = Value()
        result.list_value.values.extend(items)
        return result
    return _message_value(value) if field.message_type is not None else _scalar_value(field, value)


_DATA = TechnologyChange.DATA


class _Comparison:
    def __init__(self):
        self.changes: List[TechnologyChange] = []

    def add(self, kind: TechnologyChange.Kind, aspect: TechnologyChange.Aspect, path: ChangePath,
            before: Optional[Value], after: Optional[Value], unit: str = ''):
        change = TechnologyChange(kind=kind, aspect=aspect, path=path, unit=unit)
        if before is not None:
            change.before.CopyFrom(before)
        if after is not None:
            change.after.CopyFrom(after)
        self.changes.append(change)

    def messages(self, before: Message, after: Message, path: ChangePath, skip: Sequence[str] = (),
                 aspect: TechnologyChange.Aspect = _DATA):
        descriptor = before.DESCRIPTOR
        if after.DESCRIPTOR is not descriptor:
            raise TypeError(f'Cannot compare {descriptor.full_name} with {after.DESCRIPTOR.full_name}')
        compared_oneofs = set()
        for field in descriptor.fields:
            if field.name in skip:
                continue
            oneof = field.containing_oneof
            if oneof is not None and len(oneof.fields) > 1:
                if oneof.name not in compared_oneofs:
                    compared_oneofs.add(oneof.name)
                    self.oneof(before, after, oneof.name, path, aspect)
                continue
            self.field(before, after, field, path, aspect)

    def oneof(self, before: Message, after: Message, name: str, path: ChangePath, aspect: TechnologyChange.Aspect):
        old, new = before.WhichOneof(name), after.WhichOneof(name)
        if old == new:
            if old is not None:
                self.field(before, after, before.DESCRIPTOR.fields_by_name[old], path, aspect)
            return
        if old is not None:
            field = before.DESCRIPTOR.fields_by_name[old]
            self.add(TechnologyChange.REMOVED, _aspect(field, aspect), path + (_element(old),),
                     _value(field, getattr(before, old)), None, _unit(field))
        if new is not None:
            field = after.DESCRIPTOR.fields_by_name[new]
            self.add(TechnologyChange.ADDED, _aspect(field, aspect), path + (_element(new),),
                     None, _value(field, getattr(after, new)), _unit(field))

    def field(self, before: Message, after: Message, field: FieldDescriptor, path: ChangePath,
              aspect: TechnologyChange.Aspect):
        aspect = _aspect(field, aspect)
        here = path + (_element(field.name),)
        old, new = getattr(before, field.name), getattr(after, field.name)
        if field.message_type is not None and field.message_type.GetOptions().map_entry:
            self.map(field, old, new, path, aspect)
        elif field.is_repeated and field.message_type is not None:
            if row_key_fields(field.message_type):
                self.keyed_rows(field, old, new, path, aspect)
            else:
                self.positional_rows(field, old, new, path, aspect)
        elif field.is_repeated:
            if list(old) != list(new):
                self.add(TechnologyChange.CHANGED, aspect, here, _value(field, old), _value(field, new), _unit(field))
        elif field.has_presence and (not before.HasField(field.name) or not after.HasField(field.name)):
            if before.HasField(field.name):
                self.add(TechnologyChange.REMOVED, aspect, here, _value(field, old), None, _unit(field))
            elif after.HasField(field.name):
                self.add(TechnologyChange.ADDED, aspect, here, None, _value(field, new), _unit(field))
        elif field.message_type is not None:
            self.messages(old, new, here, aspect=aspect)
        elif old != new:
            self.add(TechnologyChange.CHANGED, aspect, here, _value(field, old), _value(field, new), _unit(field))

    def map(self, field: FieldDescriptor, old: Any, new: Any, path: ChangePath, aspect: TechnologyChange.Aspect):
        value_field = field.message_type.fields_by_name['value']
        for key in sorted(set(old) | set(new)):
            here = path + (_element(field.name, {'key': str(key)}),)
            if key not in new:
                self.add(TechnologyChange.REMOVED, aspect, here, _value(value_field, old[key]), None)
            elif key not in old:
                self.add(TechnologyChange.ADDED, aspect, here, None, _value(value_field, new[key]))
            elif value_field.message_type is not None:
                self.messages(old[key], new[key], here, aspect=aspect)
            elif old[key] != new[key]:
                self.add(TechnologyChange.CHANGED, aspect, here, _value(value_field, old[key]),
                         _value(value_field, new[key]), _unit(value_field))

    def keyed_rows(self, field: FieldDescriptor, old: Sequence[Message], new: Sequence[Message], path: ChangePath,
                   aspect: TechnologyChange.Aspect):
        before, after = _rows_by_key(field, old, path), _rows_by_key(field, new, path)
        for key in sorted(set(before) | set(after)):
            row = before.get(key, after.get(key))
            here = path + (_element(field.name, row_key_text(row)),)
            if key not in after:
                self.add(TechnologyChange.REMOVED, aspect, here, _message_value(before[key]), None)
            elif key not in before:
                self.add(TechnologyChange.ADDED, aspect, here, None, _message_value(after[key]))
            else:
                self.messages(before[key], after[key], here, skip=row_key_fields(field.message_type), aspect=aspect)
        # Where a row of an ordered table is added or removed is data too, e.g. a dielectric below or above a
        # metal, so any change of the key sequence reports the whole sequence.
        if rows_ordered(field.message_type) and list(before) != list(after):
            self.add(TechnologyChange.CHANGED, aspect, path + (_element(field.name),),
                     _key_list(before, list(before)), _key_list(after, list(after)))

    def positional_rows(self, field: FieldDescriptor, old: Sequence[Message], new: Sequence[Message],
                        path: ChangePath, aspect: TechnologyChange.Aspect):
        for index in range(max(len(old), len(new))):
            here = path + (_element(field.name, index=index),)
            if index >= len(new):
                self.add(TechnologyChange.REMOVED, aspect, here, _message_value(old[index]), None)
            elif index >= len(old):
                self.add(TechnologyChange.ADDED, aspect, here, None, _message_value(new[index]))
            else:
                self.messages(old[index], new[index], here, aspect=aspect)


def _unit(field: FieldDescriptor) -> str:
    quantity = declared_quantity(field)
    return quantity.unit if quantity is not None else ''


def _rows_by_key(field: FieldDescriptor, rows: Sequence[Message], path: ChangePath) -> Dict[Tuple[Any, ...], Message]:
    result: Dict[Tuple[Any, ...], Message] = {}
    for row in rows:
        key = row_key(row)
        if key in result:
            where = path_text(path + (_element(field.name, row_key_text(row)),))
            raise TechDefError(f'Cannot compare {where}: its key fields repeat')
        result[key] = row
    return result


def _key_list(rows: Dict[Tuple[Any, ...], Message], order: List[Tuple[Any, ...]]) -> Value:
    """The rows in order, each by its key value, or by its key fields if it has several."""
    result = Value()
    for key in order:
        fields = row_key_text(rows[key])
        item = result.list_value.values.add()
        if len(fields) == 1:
            item.string_value = next(iter(fields.values()))
        else:
            item.struct_value.update(fields)
    return result


def compare_messages(before: Message, after: Message, path: Sequence[TechnologyPathElement] = (),
                     skip: Sequence[str] = ()) -> List[TechnologyChange]:
    """Compare two messages of one type: rows by their declared keys, other repeated fields by position."""
    comparison = _Comparison()
    comparison.messages(before, after, tuple(path), skip)
    return comparison.changes


def _side(contents: TechnologyCatalogContents, scenario: Optional[TechnologyScenario]) -> TechnologyDiffSide:
    side = TechnologyDiffSide(catalog_path=str(contents.path), catalog_sha256=contents.sha256)
    if scenario is not None:
        side.scenario.CopyFrom(scenario)
    return side


def _scenario(contents: TechnologyCatalogContents, scenario_id: str) -> TechnologyScenario:
    scenarios = {scenario.id: scenario for scenario in contents.catalog.scenarios}
    if scenario_id not in scenarios:
        raise TechDefError(f"Unknown scenario '{scenario_id}' in {contents.path}; "
                           f"valid scenarios: {', '.join(sorted(scenarios))}")
    return scenarios[scenario_id]


def _kind_name(kind: TechnologyDatasetFile.Kind) -> str:
    return TechnologyDatasetFile.Kind.Name(kind)


def compare_catalogs(base_path: Path, candidate_path: Path, base_scenario: Optional[str] = None,
                     candidate_scenario: Optional[str] = None) -> TechnologyDiff:
    """
    Compare two validated catalogs: their datasets by kind and ID, or the datasets that one scenario
    of each selects, together with the shared technology and the catalog's own fields and provenance.
    """
    if (base_scenario is None) != (candidate_scenario is None):
        raise ValueError('Compare either whole catalogs or one scenario of each')
    base, candidate = read_technology_catalog(base_path), read_technology_catalog(candidate_path)
    comparison = _Comparison()
    if base_scenario is None:
        diff = TechnologyDiff(schema_version=1, base=_side(base, None), candidate=_side(candidate, None))
        comparison.messages(base.catalog, candidate.catalog, (), skip=('shared', 'datasets'))
        comparison.messages(base.shared, candidate.shared, (_element('shared'),))
        for kind, dataset_id in sorted(set(base.datasets) | set(candidate.datasets)):
            path = (_element('datasets', {'kind': _kind_name(kind), 'id': dataset_id}),)
            _compare_datasets(comparison, base.datasets.get((kind, dataset_id)),
                              candidate.datasets.get((kind, dataset_id)), path, skip=())
    else:
        old, new = _scenario(base, base_scenario), _scenario(candidate, candidate_scenario)
        diff = TechnologyDiff(schema_version=1, base=_side(base, old), candidate=_side(candidate, new))
        comparison.messages(base.catalog, candidate.catalog, (), skip=('shared', 'datasets', 'scenarios'))
        comparison.messages(old, new, (_element('scenarios'),), skip=('id', *COMPONENT_KINDS))
        comparison.messages(base.shared, candidate.shared, (_element('shared'),))
        for name, kind in COMPONENT_KINDS.items():
            path = (_element('datasets', {'kind': _kind_name(kind)}),)
            _compare_datasets(comparison, base.datasets.get((kind, getattr(old, name))),
                              candidate.datasets.get((kind, getattr(new, name))), path, skip=('id',))
    diff.changes.extend(comparison.changes)
    return diff


def _compare_datasets(comparison: _Comparison, before: Optional[TechnologyDataset],
                      after: Optional[TechnologyDataset], path: ChangePath, skip: Sequence[str]):
    if before is not None and after is not None:
        comparison.messages(before, after, path, skip)
    elif before is not None:
        comparison.add(TechnologyChange.REMOVED, _DATA, path, _message_value(before), None)
    elif after is not None:
        comparison.add(TechnologyChange.ADDED, _DATA, path, None, _message_value(after))


def path_text(path: Sequence[TechnologyPathElement]) -> str:
    """E.g. datasets[kind='CAPACITANCE', id='nominal'].capacitance.capacitance.overlaps[top_layer_name=...]."""
    parts = []
    for element in path:
        text = element.field
        if element.key:
            text += '[' + ', '.join(f'{key.field}={key.value!r}' for key in element.key) + ']'
        elif element.HasField('index'):
            text += f'[{element.index}]'
        parts.append(text)
    return '.'.join(parts)


# A catalog diff compares the contents of the referenced files in place of the references.
_CATALOG_CONTENTS: Dict[str, Descriptor] = {
    TechnologyCatalog.DESCRIPTOR.fields_by_name['shared'].name: Technology.DESCRIPTOR,
    TechnologyCatalog.DESCRIPTOR.fields_by_name['datasets'].name: TechnologyDataset.DESCRIPTOR,
}


def _value_descriptor(root: Descriptor, path: Sequence[TechnologyPathElement]) -> Optional[Descriptor]:
    descriptor: Optional[Descriptor] = root
    for position, element in enumerate(path):
        if position == 0 and root is TechnologyCatalog.DESCRIPTOR and element.field in _CATALOG_CONTENTS:
            descriptor = _CATALOG_CONTENTS[element.field]
            continue
        field = descriptor.fields_by_name[element.field]
        if field.message_type is not None and field.message_type.GetOptions().map_entry:
            field = field.message_type.fields_by_name['value']
        descriptor = field.message_type
        if descriptor is None:
            return None
    return descriptor


def _value_text(value: Value) -> str:
    match value.WhichOneof('kind'):
        case 'number_value':
            return repr(value.number_value)
        case 'string_value':
            return repr(value.string_value)
        case 'bool_value':
            return 'true' if value.bool_value else 'false'
        case 'null_value':
            return 'null'
        case 'list_value':
            return '[' + ', '.join(_value_text(item) for item in value.list_value.values) + ']'
        case 'struct_value':
            return json.dumps(MessageToDict(value), sort_keys=True, ensure_ascii=False)
        case kind:
            raise NotImplementedError(f'Text of a {kind} value is not implemented')


def _row_text(value: Value, descriptor: Optional[Descriptor]) -> str:
    """The non-key fields of an added or removed message, with the units of their numbers."""
    if descriptor is None or value.WhichOneof('kind') != 'struct_value':
        return _value_text(value)
    fields = value.struct_value.fields
    parts = []
    for field in descriptor.fields:
        if field.name in row_key_fields(descriptor) or field.name not in fields:
            continue
        item = fields[field.name]
        if field.is_repeated and field.message_type is not None and not field.message_type.GetOptions().map_entry:
            parts.append(f'{field.name}=[{len(item.list_value.values)} items]')
        elif field.message_type is not None:
            text = _value_text(item)
            parts.append(f'{field.name}={text if len(text) <= _INLINE_MESSAGE_CHARACTERS else "{...}"}')
        else:
            parts.append(f'{field.name}={_value_text(item)}' + (f' {_unit(field)}' if _unit(field) else ''))
    return ', '.join(parts)


_INLINE_MESSAGE_CHARACTERS: int = 120  # Longer submessages are in the saved report only.


def change_text(change: TechnologyChange, root: Descriptor) -> str:
    """One line for a reviewer, with units. root is the message type the change path starts from."""
    where = path_text(change.path)
    unit = f' {change.unit}' if change.unit else ''
    match change.kind:
        case TechnologyChange.CHANGED:
            return f'changed {where}: {_value_text(change.before)} -> {_value_text(change.after)}{unit}'
        case TechnologyChange.ADDED:
            return f'added {where}: {_row_text(change.after, _value_descriptor(root, change.path))}'
        case TechnologyChange.REMOVED:
            return f'removed {where}: {_row_text(change.before, _value_descriptor(root, change.path))}'
        case _:
            raise NotImplementedError(f'Text of change kind {change.kind} is not implemented')
