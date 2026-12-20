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

"""
Indexed files, independently of the reader under test: a file taken apart as protos/kpex/result/indexed_file.proto
describes it, with the stock protobuf runtime only, and put together again, e.g. with a changed header or index whose
digest still fits; and what readers read of their files
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import struct
from typing import BinaryIO, Iterable, List, Optional, Set, Tuple

import pytest

from kpex_protobuf.kpex.result.indexed_file_pb2 import IndexedFileRecordReference, IndexedFileTrailer

SIGNATURE = b'\x89KPBI\r\n\x1a'
PREAMBLE = struct.Struct('<8sI')
# Of the trailer of format version 1, as the schema documents it, and of the trailer and the closing signature
TRAILER_BYTES = 84
END_BYTES = TRAILER_BYTES + len(SIGNATURE)


def varint(value: int) -> bytes:
    encoded = bytearray()
    while True:
        byte, value = value & 0x7F, value >> 7
        encoded.append(byte | (0x80 if value else 0))
        if not value:
            return bytes(encoded)


def record_at(stream: BinaryIO, offset: int) -> Tuple[int, int]:
    """
    :return: the offset and length of the message of the record at the offset
    """
    stream.seek(offset)
    length, shift = 0, 0
    while True:
        byte = stream.read(1)[0]
        length |= (byte & 0x7F) << shift
        shift += 7
        if not byte & 0x80:
            return stream.tell(), length


@dataclass
class IndexedFileParts:
    """
    Its parts but the data records, which it reads only when asked, so that a sparse file is not read whole
    """
    path: Path
    preamble: bytes
    types: bytes   # the message of the types record
    header: bytes  # the message of the header record
    body_offset: int  # of what lies between the header record and the index records
    index_offset: int
    index: List[IndexedFileRecordReference]
    trailer: IndexedFileTrailer
    closing_signature: bytes
    _body: Optional[bytes] = None

    @classmethod
    def read(cls, path: Path) -> IndexedFileParts:
        with path.open('rb') as stream:
            size = stream.seek(0, os.SEEK_END)
            stream.seek(size - END_BYTES)
            end = stream.read(END_BYTES)
            trailer = IndexedFileTrailer.FromString(end[:TRAILER_BYTES])
            index_offset, index_length = trailer.index_offset, trailer.index_length
            stream.seek(0)
            preamble = stream.read(PREAMBLE.size)
            types_offset, types_length = record_at(stream, PREAMBLE.size)
            types = stream.read(types_length)
            header_offset, header_length = record_at(stream, types_offset + types_length)
            header = stream.read(header_length)
            index: List[IndexedFileRecordReference] = []
            position = index_offset
            while position < index_offset + index_length:
                message_offset, length = record_at(stream, position)
                index.append(IndexedFileRecordReference.FromString(stream.read(length)))
                position = message_offset + length
        return cls(path=path, preamble=preamble, types=types, header=header, body_offset=header_offset + header_length,
                   index_offset=index_offset, index=index, trailer=trailer, closing_signature=end[TRAILER_BYTES:])

    @property
    def body(self) -> bytes:
        if self._body is None:
            with self.path.open('rb') as stream:
                stream.seek(self.body_offset)
                self._body = stream.read(self.index_offset - self.body_offset)
        return self._body

    @body.setter
    def body(self, body: bytes):
        self._body = body

    def record(self, reference: IndexedFileRecordReference) -> bytes:
        """
        :return: the message of the data record
        """
        start = reference.offset - self.body_offset
        return self.body[start:start + reference.length]

    def replace_record(self, position: int, message: bytes):
        """
        Replace the message of the data record at the position of the index, and its index record so that its
        length and digest fit; the later data records move with it
        """
        reference = self.index[position]
        prefix = varint(reference.length)
        start = reference.offset - self.body_offset - len(prefix)
        end = reference.offset - self.body_offset + reference.length
        record = varint(len(message)) + message
        self.body = self.body[:start] + record + self.body[end:]
        reference.offset += len(record) - len(message) - len(prefix)
        reference.length, reference.sha256 = len(message), hashlib.sha256(message).hexdigest()
        for later in self.index[position + 1:]:
            later.offset += len(record) - (end - start)

    def write(self, path: Path, *, index: Optional[bytes] = None):
        """
        Write it as it is, with a digest that fits, and the data records where the index locates them,
        also with a types or header record of another length

        :param index: the index records, instead of those of the index
        """
        types_record = varint(len(self.types)) + self.types
        header_record = varint(len(self.header)) + self.header
        body_offset = PREAMBLE.size + len(types_record) + len(header_record)
        if index is None:
            messages = []
            for reference in self.index:
                moved = IndexedFileRecordReference()
                moved.CopyFrom(reference)
                moved.offset += body_offset - self.body_offset
                messages.append(moved.SerializeToString(deterministic=True))
            index = b''.join(varint(len(message)) + message for message in messages)
        trailer = IndexedFileTrailer(index_offset=body_offset + len(self.body), index_length=len(index),
                                     sha256=hashlib.sha256(types_record + header_record + index).hexdigest())
        path.write_bytes(self.preamble + types_record + header_record + self.body + index +
                         trailer.SerializeToString(deterministic=True) + self.closing_signature)


class ReadLog:
    """The byte ranges that readers of indexed files read from their files, while it is installed"""

    def __init__(self, monkeypatch: pytest.MonkeyPatch):
        import kpex.common.indexed_file as indexed_file
        self.ranges: List[Tuple[int, int]] = []
        read = indexed_file._RandomAccessFile.read

        def logged(file, offset: int, length: int) -> bytes:
            self.ranges.append((offset, offset + length))
            # NOTE: fail rather than fill the memory, e.g. with the hole of a sparse file
            assert length <= 1 << 20, f'a read of {length} bytes at {offset}'
            return read(file, offset, length)

        monkeypatch.setattr(indexed_file._RandomAccessFile, 'read', logged)

    def records_read(self, references: Iterable[IndexedFileRecordReference]) -> Set[int]:
        """
        :return: the offsets of the data records that a read covered in part, their lengths included
        """
        return {reference.offset for reference in references
                if any(start < reference.offset + reference.length and
                       reference.offset - len(varint(reference.length)) < end for start, end in self.ranges)}
