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
Write and read an indexed file (see protos/kpex/result/indexed_file.proto): independently serialized protobuf messages
with an index, from which a reader takes some data records without reading the others.

The reader checks the frame, the kind and the digest of the file, and where its index locates the data records,
when it opens the file, and each data record when it reads it. What the messages contain is the contract
of the kind of file, which its writer and reader check. Values are never repaired.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import struct
import threading
from typing import BinaryIO, Final, Generic, List, Optional, Tuple, Type, TypeVar, TYPE_CHECKING

from google.protobuf.message import DecodeError, Message

from ..util.protobuf_fields import discard_unknown_fields, has_unknown_fields, unknown_field_count, varint_size
from .artifacts import ArtifactError, is_sha256_digest

if TYPE_CHECKING:
    from kpex_protobuf.kpex.result.indexed_file_pb2 import IndexedFileTypes

INDEXED_FILE_SUFFIX: Final[str] = '.pbi'
INDEXED_FILE_SIGNATURE: Final[bytes] = b'\x89KPBI\r\n\x1a'
INDEXED_FILE_FORMAT_VERSION: Final[int] = 1
# The longest message of a record: protobuf serializes none longer
MAX_RECORD_MESSAGE_BYTES: Final[int] = 2 ** 31 - 1

_PREAMBLE: Final[struct.Struct] = struct.Struct('<8sI')
_TYPES_OFFSET: Final[int] = _PREAMBLE.size
# Of the length of a record whose message is at most MAX_RECORD_MESSAGE_BYTES long
_MAX_PREFIX_BYTES: Final[int] = 5

HeaderType = TypeVar('HeaderType', bound=Message)
RecordType = TypeVar('RecordType', bound=Message)
IndexEntryType = TypeVar('IndexEntryType', bound=Message)
MessageType = TypeVar('MessageType', bound=Message)


@dataclass(frozen=True)
class IndexedFileKind(Generic[HeaderType, RecordType, IndexEntryType]):
    """
    What an indexed file holds: the types of its header, its data records and their index entries
    """
    name: str  # in messages, after 'indexed', e.g. 'extraction geometry'
    header_type: Type[HeaderType]
    record_type: Type[RecordType]
    index_entry_type: Type[IndexEntryType]

    def types(self) -> IndexedFileTypes:
        """
        :return: the types record of a file of the kind
        """
        from kpex_protobuf.kpex.result.indexed_file_pb2 import IndexedFileTypes
        return IndexedFileTypes(header_type=self.header_type.DESCRIPTOR.full_name,
                                record_type=self.record_type.DESCRIPTOR.full_name,
                                index_entry_type=self.index_entry_type.DESCRIPTOR.full_name)


@dataclass(frozen=True)
class RecordReference(Generic[IndexEntryType]):
    """A data record of an indexed file, as its index record has it"""
    offset: int  # of its message
    length: int  # of its message
    sha256: str  # of its message
    index_entry: IndexEntryType


class IndexedFileWriter(Generic[HeaderType, RecordType, IndexEntryType]):
    """
    Writes an indexed file in one pass: the types and the header, then the data records, then the index and
    the trailer on closing. The contract of the messages is the caller's to keep. Messages of other types, and
    with fields unknown to their schema, which the reader rejects, it rejects before writing anything of them
    """

    def __init__(self, stream: BinaryIO, kind: IndexedFileKind[HeaderType, RecordType, IndexEntryType]):
        """
        :param stream: at the start of a new file, where it writes the preamble and the types; the offsets of the
                       records are its positions, so that records can be placed further on by seeking
        """
        if stream.tell() != 0:
            raise ValueError(f'the stream is at {stream.tell()}, not at the start of the file')
        self._stream = stream
        self._kind = kind
        self._digest = hashlib.sha256()
        self._index_records: List[bytes] = []  # the messages, in the order of the data records
        self._header_written = False
        self._closed = False
        stream.write(_PREAMBLE.pack(INDEXED_FILE_SIGNATURE, INDEXED_FILE_FORMAT_VERSION))
        self._digest.update(self._write_record(kind.types().SerializeToString(deterministic=True),
                                                'the types record')[1])

    def write_header(self, header: HeaderType):
        if self._header_written:
            raise ValueError('the header is written already')
        self._check_message(header, self._kind.header_type, 'the header')
        self._digest.update(self._write_record(header.SerializeToString(deterministic=True), 'the header')[1])
        self._header_written = True

    def write_record(self, record: RecordType, index_entry: IndexEntryType):
        """
        :param index_entry: what the record has, by which a reader selects it
        """
        if not self._header_written or self._closed:
            raise ValueError('data records follow the header, before closing')
        self._check_message(record, self._kind.record_type, 'a data record')
        self._check_message(index_entry, self._kind.index_entry_type, 'an index entry')
        from kpex_protobuf.kpex.result.indexed_file_pb2 import IndexedFileRecordReference
        data = record.SerializeToString(deterministic=True)
        offset, _ = self._write_record(data, f'a data record of {self._kind.record_type.DESCRIPTOR.full_name}')
        reference = IndexedFileRecordReference(offset=offset, length=len(data), sha256=hashlib.sha256(data).hexdigest(),
                                               index_entry=index_entry.SerializeToString(deterministic=True))
        self._index_records.append(reference.SerializeToString(deterministic=True))

    def close(self):
        """Write the index and the trailer"""
        if not self._header_written or self._closed:
            raise ValueError('the writer closes once, after the header')
        from kpex_protobuf.kpex.result.indexed_file_pb2 import IndexedFileTrailer
        index_offset = self._stream.tell()
        for message in self._index_records:
            self._digest.update(self._write_record(message, 'an index record')[1])
        trailer = IndexedFileTrailer(index_offset=index_offset, index_length=self._stream.tell() - index_offset,
                                     sha256=self._digest.hexdigest())
        self._stream.write(trailer.SerializeToString(deterministic=True) + INDEXED_FILE_SIGNATURE)
        self._closed = True

    @staticmethod
    def _check_message(message: Message, expected: Type[Message], what: str):
        """
        :raise TypeError: for a message of another type
        :raise ArtifactError: for a message with fields unknown to its schema
        """
        if not isinstance(message, expected):
            raise TypeError(f'{what} is a {message.DESCRIPTOR.full_name}, not a {expected.DESCRIPTOR.full_name}')
        if has_unknown_fields(message):
            raise ArtifactError(f'{what} has {unknown_field_count(message)} fields unknown to '
                                f'{message.DESCRIPTOR.full_name}, which the reader would reject')

    def _write_record(self, data: bytes, what: str) -> Tuple[int, bytes]:
        """
        :return: the offset of the message, and the record
        """
        if len(data) > MAX_RECORD_MESSAGE_BYTES:
            raise ArtifactError(f'{what} has {len(data)} bytes, more than the {MAX_RECORD_MESSAGE_BYTES} '
                                f'of a protobuf message')
        record = _varint(len(data)) + data
        offset = self._stream.tell() + len(record) - len(data)
        self._stream.write(record)
        return offset, record


class IndexedFileReader(Generic[HeaderType, RecordType, IndexEntryType]):
    """
    An indexed file, open for reading. Reads are independent of each other, so that threads may share a reader
    """

    def __init__(self, path: Path, kind: IndexedFileKind[HeaderType, RecordType, IndexEntryType], *,
                 sha256: Optional[str] = None):
        """
        :param sha256: the digest recorded for the file, which its bytes must have: checked on the file as opened,
                       whose bytes the reader reads from then on, so that a file replaced after the check isn't read
        :raise ArtifactError: for a file that is unreadable, of another kind, or whose frame, header or index
                              violate their contract, or whose bytes have another digest
        """
        self.path = path
        self.kind = kind
        try:
            self._file = _RandomAccessFile(path)
        except OSError as exc:
            raise ArtifactError(f"Cannot read indexed {kind.name} '{path}': {exc}") from exc
        try:
            if sha256 is not None and self._sha256() != sha256:
                raise ArtifactError(f"Artifact '{path}' has changed (SHA256 mismatch)")
            header, records = self._read_header_and_index()
        except BaseException:
            self._file.close()
            raise
        self.header: HeaderType = header
        self.records: List[RecordReference[IndexEntryType]] = records  # in the order of the file

    def __enter__(self) -> IndexedFileReader[HeaderType, RecordType, IndexEntryType]:
        return self

    def __exit__(self, *exc_info):
        self.close()

    def close(self):
        self._file.close()

    def read_record(self, record: RecordReference[IndexEntryType]) -> RecordType:
        """
        :param record: of the records of the reader
        :raise ArtifactError: for a data record that is unreadable or differs from its index record
        """
        what = f'the record at {record.offset}'
        prefix = _varint(record.length)
        data = self._read(record.offset - len(prefix), len(prefix) + record.length, what)
        if data[:len(prefix)] != prefix:
            raise self.error(f'{what} is not preceded by its length {record.length}')
        message = data[len(prefix):]
        if hashlib.sha256(message).hexdigest() != record.sha256:
            raise self.error(f'{what} differs from its digest')
        return self._parse(self.kind.record_type(), message, what)

    def _sha256(self) -> str:
        """
        :return: the digest of the bytes of the file
        :raise ArtifactError: for a file that cannot be read
        """
        digest = hashlib.sha256()
        block_bytes = 1 << 20
        for offset in range(0, self._file.size, block_bytes):
            digest.update(self._read(offset, min(block_bytes, self._file.size - offset), 'the file'))
        return digest.hexdigest()

    def error(self, problem: str) -> ArtifactError:
        """
        :return: the error of a file that violates its contract
        """
        return ArtifactError(f"Invalid indexed {self.kind.name} '{self.path}': {problem}")

    def _read_header_and_index(self) -> Tuple[HeaderType, List[RecordReference[IndexEntryType]]]:
        from kpex_protobuf.kpex.result.indexed_file_pb2 import IndexedFileTrailer, IndexedFileTypes
        size = self._file.size
        if size < _PREAMBLE.size:
            raise self.error(f'it has {size} bytes, fewer than the {_PREAMBLE.size} of its preamble')
        signature, version = _PREAMBLE.unpack(self._read(0, _PREAMBLE.size, 'the preamble'))
        if signature != INDEXED_FILE_SIGNATURE:
            raise self.error(f'its preamble has the signature {signature!r}, not {INDEXED_FILE_SIGNATURE!r}')
        if version != INDEXED_FILE_FORMAT_VERSION:
            raise self.error(f'its preamble has the unsupported format version {version}, '
                             f'supported: {INDEXED_FILE_FORMAT_VERSION}')
        trailer_bytes = _trailer_bytes()
        end_bytes = trailer_bytes + len(INDEXED_FILE_SIGNATURE)
        if size < _PREAMBLE.size + end_bytes:
            raise self.error(f'it has {size} bytes, fewer than the {_PREAMBLE.size + end_bytes} '
                             f'of its preamble, trailer and closing signature')
        trailer_offset = size - end_bytes
        end = self._read(trailer_offset, end_bytes, 'the trailer')
        if end[trailer_bytes:] != INDEXED_FILE_SIGNATURE:
            raise self.error(f'it ends with {end[trailer_bytes:]!r}, not with the signature '
                             f'{INDEXED_FILE_SIGNATURE!r}: it is truncated or no indexed file')
        trailer = self._parse(IndexedFileTrailer(), end[:trailer_bytes], 'the trailer')
        for field in trailer.DESCRIPTOR.fields:
            if not trailer.HasField(field.name):
                raise self.error(f'its trailer lacks {field.name}')
        if not is_sha256_digest(trailer.sha256):
            raise self.error(f"its trailer has no SHA256 digest: '{trailer.sha256}'")
        index_offset = trailer.index_offset
        if index_offset + trailer.index_length != trailer_offset:
            raise self.error(f'its trailer locates the index at {index_offset}, {trailer.index_length} bytes long, '
                             f'which does not end at the trailer at {trailer_offset}')

        types_offset, types_record = self._read_record(_TYPES_OFFSET, index_offset, 'the types record')
        header_start = _TYPES_OFFSET + len(types_record)
        header_offset, header_record = self._read_record(header_start, index_offset, 'the header')
        index = self._read(index_offset, trailer.index_length, 'the index')
        digest = hashlib.sha256(types_record)
        digest.update(header_record)
        digest.update(index)
        if digest.hexdigest() != trailer.sha256:
            raise self.error('its types, header or index differ from the digest of its trailer')

        self._check_types(self._parse(IndexedFileTypes(), types_record[types_offset - _TYPES_OFFSET:],
                                       'the types record'))
        header = self._parse(self.kind.header_type(), header_record[header_offset - header_start:], 'the header')
        return header, self._records_of_index(index, index_offset, header_start + len(header_record))

    def _check_types(self, types: IndexedFileTypes):
        expected = self.kind.types()
        if types != expected:
            def described(message: IndexedFileTypes) -> str:
                return f"header '{message.header_type}', record '{message.record_type}', " \
                       f"index entry '{message.index_entry_type}'"
            raise self.error(f'it is another kind of indexed file, with the types {described(types)}, '
                             f'not {described(expected)}')

    def _records_of_index(self, index: bytes, index_offset: int,
                          data_start: int) -> List[RecordReference[IndexEntryType]]:
        """
        :param index: the index records
        :param data_start: of the data records, after the header record
        """
        from kpex_protobuf.kpex.result.indexed_file_pb2 import IndexedFileRecordReference
        records: List[RecordReference[IndexEntryType]] = []
        end = data_start  # of the previous data record
        position = 0
        while position < len(index):
            what = f'the index record at {index_offset + position}'
            prefix_length, length = self._extent(index[position:position + _MAX_PREFIX_BYTES], index_offset + position,
                                                 index_offset + len(index), 'the index record')
            start = position + prefix_length
            reference = self._parse(IndexedFileRecordReference(), index[start:start + length], what)
            position = start + length
            record = f'the record at {reference.offset}'
            if reference.length > MAX_RECORD_MESSAGE_BYTES:
                raise self.error(f'{record} has the length {reference.length}, more than the '
                                 f'{MAX_RECORD_MESSAGE_BYTES} bytes of a protobuf message')
            if reference.offset - varint_size(reference.length) < end or \
                    reference.offset + reference.length > index_offset:
                raise self.error(f'{record}, {reference.length} bytes long, is not after the previous record '
                                 f'(ending at {end}) and before the index (at {index_offset})')
            end = reference.offset + reference.length
            if not is_sha256_digest(reference.sha256):
                raise self.error(f"the digest of {record} is no SHA256 digest: '{reference.sha256}'")
            index_entry = self._parse(self.kind.index_entry_type(), reference.index_entry,
                                      f'the index entry of {record}')
            records.append(RecordReference(offset=reference.offset, length=reference.length, sha256=reference.sha256,
                                           index_entry=index_entry))
        return records

    def _read_record(self, offset: int, end: int, what: str) -> Tuple[int, bytes]:
        """
        :param end: of the bytes in which the record must lie
        :return: the offset of its message, and the record
        """
        if offset >= end:
            raise self.error(f'{what} at {offset} lies beyond the end of its part of the file at {end}')
        # NOTE: a byte at a time, so that it reads nothing after the length, e.g. of the next record
        prefix = b''
        while len(prefix) < min(_MAX_PREFIX_BYTES, end - offset) and (not prefix or prefix[-1] & 0x80):
            prefix += self._read(offset + len(prefix), 1, what)
        prefix_length, length = self._extent(prefix, offset, end, what)
        return offset + prefix_length, prefix[:prefix_length] + self._read(offset + prefix_length, length, what)

    def _extent(self, prefix: bytes, offset: int, end: int, what: str) -> Tuple[int, int]:
        """
        :param prefix: the bytes of the record at the offset, at most as many as its length may take up to the end
        :param end: of the bytes in which the record must lie
        :return: the length of the length of the record, and of its message
        """
        length, prefix_length = _decode_varint(prefix)
        if prefix_length == 0 or prefix[:prefix_length] != _varint(length):
            raise self.error(f'{what} at {offset} does not start with its length')
        if length > MAX_RECORD_MESSAGE_BYTES or offset + prefix_length + length > end:
            raise self.error(f'{what} at {offset} has the length {length}, which exceeds '
                             f'{min(MAX_RECORD_MESSAGE_BYTES, end - offset - prefix_length)} bytes')
        return prefix_length, length

    def _read(self, offset: int, length: int, what: str) -> bytes:
        try:
            data = self._file.read(offset, length)
        except OSError as exc:
            raise ArtifactError(f"Cannot read indexed {self.kind.name} '{self.path}': {exc}") from exc
        if len(data) != length:
            raise self.error(f'it is truncated: {what} at {offset} has {len(data)} of {length} bytes')
        return data

    def _parse(self, message: MessageType, data: bytes, what: str) -> MessageType:
        try:
            message.ParseFromString(data)
        except (DecodeError, RecursionError) as exc:
            raise self.error(f'{what} cannot be parsed: {exc}') from exc
        if discard_unknown_fields(message):
            message.ParseFromString(data)
            raise self.error(f'{what} has {unknown_field_count(message)} fields unknown to '
                             f'{message.DESCRIPTOR.full_name}')
        return message


class _RandomAccessFile:
    """Reads of a file at offsets that don't depend on each other"""

    def __init__(self, path: Path):
        self._stream = path.open('rb')
        self.size = os.fstat(self._stream.fileno()).st_size
        # NOTE: without os.pread (Windows), a read seeks, so reads take turns
        self._lock = None if hasattr(os, 'pread') else threading.Lock()

    def read(self, offset: int, length: int) -> bytes:
        """
        :return: the bytes, fewer at the end of the file
        """
        if self._lock is None:
            parts = []
            while length > 0:
                part = os.pread(self._stream.fileno(), length, offset)
                if not part:
                    break
                parts.append(part)
                offset += len(part)
                length -= len(part)
            return b''.join(parts)
        with self._lock:
            self._stream.seek(offset)
            return self._stream.read(length)

    def close(self):
        self._stream.close()


def _trailer_bytes() -> int:
    """
    :return: the size of the trailer, the same in every file, as its fields have fixed sizes and are always present
    """
    from kpex_protobuf.kpex.result.indexed_file_pb2 import IndexedFileTrailer
    return IndexedFileTrailer(index_offset=0, index_length=0, sha256='0' * 64).ByteSize()


def _varint(value: int) -> bytes:
    encoded = bytearray()
    while value > 0x7F:
        encoded.append((value & 0x7F) | 0x80)
        value >>= 7
    encoded.append(value)
    return bytes(encoded)


def _decode_varint(data: bytes) -> Tuple[int, int]:
    """
    :return: the value of the varint at the start of the data, and its length, 0 if the data have none
    """
    value = 0
    for position, byte in enumerate(data):
        value |= (byte & 0x7F) << (7 * position)
        if not byte & 0x80:
            return value, position + 1
    return 0, 0
