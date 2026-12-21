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

"""Strict schema checks of protobuf JSON: exact integers, also within typed protobuf Any payloads."""

import json
from typing import Optional

import pytest
from google.protobuf.any_pb2 import Any
from google.protobuf.json_format import MessageToJson, ParseError

from kpex.util.protobuf_json import parse_protobuf_json
from kpex_protobuf.kpex.fastercap.calibration_pb2 import CalibrationStatistics
from kpex_protobuf.kpex.layout.device_pb2 import Device


@pytest.mark.parametrize('mutation', ['unknown-field', 'unknown-type', 'alias', 'fractional', 'overflow', 'negative'])
def test_any_payload_is_strictly_schema_checked(mutation: str):
    message = Any()
    message.Pack(CalibrationStatistics(input_panels=10))
    data = json.loads(MessageToJson(message, preserving_proto_field_name=True))
    payload = data
    if mutation == 'unknown-field':
        payload['unrecognized'] = 1
    elif mutation == 'unknown-type':
        payload['@type'] = 'type.googleapis.com/unrecognized.Message'
    elif mutation == 'alias':
        payload['inputPanels'] = 10
    else:
        payload['input_panels'] = {'fractional': 'FRACTION', 'overflow': str(2**64), 'negative': '-1'}[mutation]
    # Decimal token rounds to an integer in a float parser. Strict protobuf
    # checking must also inspect the message inside Any with exact decimals.
    text = json.dumps(data).replace('"FRACTION"', '10.0000000000000000001')
    with pytest.raises(ParseError):
        parse_protobuf_json(text, Any())


def test_schema_loader_is_only_called_for_typed_any_fields():
    from kpex_protobuf.kpex.calibration.solving_pb2 import CalibrationRunManifest
    calls = []
    def resolve(name: str):
        calls.append(name)
        raise ValueError('schema provider unavailable')
    with pytest.raises(ValueError, match='schema provider unavailable'):
        parse_protobuf_json('{"options":{"solverControls":{"@type":"type.googleapis.com/not.installed.Controls"}}}',
                            CalibrationRunManifest(), message_type_resolver=resolve)
    assert calls == ['not.installed.Controls']
    calls.clear()
    with pytest.raises(ParseError):
        parse_protobuf_json('{"invented":{"@type":"type.googleapis.com/not.installed.Controls"}}',
                            CalibrationRunManifest(), message_type_resolver=resolve)
    assert calls == []


# NOTE: Parse reads an integer with an exponent or a fraction as a double, which is exact up to 2**53 only,
#       and its decimal digits exactly, also as a string
@pytest.mark.parametrize('written,expected', [
    ('9007199254740993', 2 ** 53 + 1),
    ('"9007199254740993"', 2 ** 53 + 1),
    ('"9007199254740992e0"', 2 ** 53),
    ('9007199254740992.0', 2 ** 53),
    ('"1e3"', 1000),
    ('"9007199254740993e0"', None),
    ('9007199254740993e0', None),
    ('"9007199254740993.0"', None),
    ('9007199254740993.0', None),
])
def test_integer_reads_as_written_or_is_rejected(written: str, expected: Optional[int]):
    text = f'{{"id": {written}}}'
    if expected is None:
        with pytest.raises(ParseError, match='has no exact double value for kpex.layout.Device.id'):
            parse_protobuf_json(text, Device())
    else:
        assert parse_protobuf_json(text, Device()).id == expected
