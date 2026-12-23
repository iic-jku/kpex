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

"""Fields of protobuf messages that their schema doesn't know, as the readers of kpex find them in either runtime."""

from __future__ import annotations

import json
from typing import Dict

import allure
from google.protobuf.struct_pb2 import Struct
import pytest

from tests.common.cli_runner import run_python_script

pytestmark = allure.parent_suite('Unit Tests')

# NOTE: field 1000, varint 1, which none of the messages of a Struct has
UNKNOWN_FIELD = b'\xc0\x3e\x01'
# NOTE: of a Struct with a list of a string and an empty Struct: where the unknown field is, if anywhere
POSITIONS = ['none', 'top level', 'value of a map', 'message within a value of a map', 'element of a repeated field',
             'message without other fields']


def struct_with_unknown_field(position: str) -> bytes:
    """
    :param position: one of POSITIONS
    :return: the encoded Struct
    """
    message = Struct()
    message.fields['list'].list_value.values.add(string_value='a')
    message.fields['empty'].struct_value.SetInParent()
    targets = {'top level': message,
               'value of a map': message.fields['list'],
               'message within a value of a map': message.fields['list'].list_value,
               'element of a repeated field': message.fields['list'].list_value.values[0],
               'message without other fields': message.fields['empty'].struct_value}
    if position != 'none':
        targets[position].MergeFromString(UNKNOWN_FIELD)
    return message.SerializeToString()


# NOTE: the pure Python runtime keeps ByteSize() from before DiscardUnknownFields(), also of the messages within
#       (#1105): an unknown field at each depth and in each kind of field that holds messages, and one in a message
#       that has nothing else. Each runtime in a fresh process, as protobuf chooses it on import. unknown_field_count
#       visits the fields itself, and has_unknown_fields leaves the message as it is
@pytest.mark.parametrize('runtime', ['upb', 'python'])
def test_unknown_fields_are_found_in_either_protobuf_runtime(runtime: str):
    encoded = {position: struct_with_unknown_field(position).hex() for position in POSITIONS}
    result = run_python_script(f"""
import json
from google.protobuf.internal import api_implementation
from google.protobuf.struct_pb2 import Struct
from kpex.util.protobuf_fields import discard_unknown_fields, has_unknown_fields, unknown_field_count
assert api_implementation.Type() == {runtime!r}, api_implementation.Type()
found = {{}}
for position, data in {encoded!r}.items():
    message = Struct.FromString(bytes.fromhex(data))
    found[position] = {{'unknown': unknown_field_count(message), 'has': has_unknown_fields(message),
                        'unknown after has': unknown_field_count(message), 'discarded': discard_unknown_fields(message),
                        'unknown after discarding': unknown_field_count(message)}}
print(json.dumps(found))
""", env={'PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION': runtime})
    assert result.returncode == 0, result.stderr

    def expected(unknown: int) -> Dict[str, object]:
        return {'unknown': unknown, 'has': unknown > 0, 'unknown after has': unknown, 'discarded': unknown > 0,
                'unknown after discarding': 0}

    assert json.loads(result.stdout) == {position: expected(0 if position == 'none' else 1) for position in POSITIONS}
