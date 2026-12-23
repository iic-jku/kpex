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

"""Checks of parsed protobuf messages that the parsers leave to their callers, and sizes of their encoding."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from google.protobuf.message import Message


def unknown_field_count(message: Message) -> int:
    """
    The fields of the message and of the messages within it that their schema doesn't know.
    Binary protobuf keeps them on parsing, where protobuf JSON rejects them.

    NOTE: it visits each message in Python, so that a large message takes long: tell whether there are any with
          discard_unknown_fields or has_unknown_fields first
    """
    from google.protobuf import unknown_fields
    count = len(unknown_fields.UnknownFieldSet(message))
    for field, value in message.ListFields():
        if field.message_type is None:
            continue
        if field.message_type.GetOptions().map_entry:
            if field.message_type.fields_by_name['value'].message_type is None:
                continue
            submessages = value.values()
        else:
            submessages = value if field.is_repeated else [value]
        for submessage in submessages:
            count += unknown_field_count(submessage)
    return count


def discard_unknown_fields(message: Message) -> bool:
    """
    Discards the fields of the message and of the messages within it that their schema doesn't know (see
    unknown_field_count), in the time protobuf takes to encode the message

    :return: whether there were any, as they are encoded with the message: discarding one shortens it
    """
    size = message.ByteSize()
    message.DiscardUnknownFields()
    # NOTE: the length of the encoding rather than ByteSize(), which the pure Python runtime of protobuf keeps from
    #       before DiscardUnknownFields() (#1105). That runtime also keeps the lengths of the messages within, so a
    #       message whose inner messages lost fields no longer encodes correctly: callers reject it or parse it again.
    #       It takes no longer with upb, whose ByteSize() encodes the message too
    return len(message.SerializePartialToString()) != size


def has_unknown_fields(message: Message) -> bool:
    """
    :return: whether the message or a message within it has fields that their schema doesn't know, as
             discard_unknown_fields tells of a copy, which leaves the message as it is
    """
    copy = type(message)()
    copy.CopyFrom(message)
    return discard_unknown_fields(copy)


def varint_size(value: int) -> int:
    """
    :param value: not negative
    :return: the bytes of the value as a varint, e.g. of a length or an unsigned field
    """
    return max(1, (value.bit_length() + 6) // 7)
