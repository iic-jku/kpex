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

"""The indexed file container: its frame, and what its reader accepts and rejects, for a kind of stock messages."""

from __future__ import annotations

import io
import os
from pathlib import Path
import re
from typing import Callable, List, Optional

import allure
from google.protobuf.wrappers_pb2 import BytesValue, Int32Value, StringValue, UInt64Value
import pytest

from kpex.common.artifacts import ArtifactError, sha256_file
from kpex.common.indexed_file import (
    IndexedFileKind, IndexedFileReader, IndexedFileWriter, MAX_RECORD_MESSAGE_BYTES,
)
from kpex_protobuf.kpex.result.indexed_file_pb2 import IndexedFileTrailer, IndexedFileTypes
from tests.common.cli_runner import run_python_script
from tests.common.indexed_files import END_BYTES, IndexedFileParts, PREAMBLE, ReadLog, SIGNATURE, TRAILER_BYTES, varint

pytestmark = allure.parent_suite('Unit Tests')

KIND = IndexedFileKind(name='test file', header_type=StringValue, record_type=BytesValue,
                       index_entry_type=UInt64Value)
HEADER = StringValue(value='header')
# NOTE: messages of 127 and 128 bytes, the longest with a length of one byte and the shortest with two
RECORDS = [BytesValue(value=b'a'), BytesValue(value=b'b' * 125), BytesValue(value=b'c' * 126),
           BytesValue(value=b'd' * 3000)]


def entry(position: int) -> UInt64Value:
    # NOTE: the first is empty, as protobuf serializes 0
    return UInt64Value(value=position)


def write(path: Path, records: Optional[List[BytesValue]] = None, header: StringValue = HEADER) -> Path:
    with path.open('wb') as stream:
        writer = IndexedFileWriter(stream, KIND)
        writer.write_header(header)
        for position, record in enumerate(RECORDS if records is None else records):
            writer.write_record(record, entry(position))
        writer.close()
    return path


def open_reader(path: Path) -> IndexedFileReader:
    return IndexedFileReader(path, KIND)


def test_records_read_back_in_any_order(tmp_path: Path):
    with open_reader(write(tmp_path / 'file.pbi')) as reader:
        assert reader.header == HEADER
        assert [record.index_entry for record in reader.records] == [entry(p) for p in range(len(RECORDS))]
        assert [reader.read_record(record) for record in reversed(reader.records)] == RECORDS[::-1]


# NOTE: headers of 0 and 3 bytes, shorter than the longest length of a record, and of 8 bytes
@pytest.mark.parametrize('header', [StringValue(), StringValue(value='a'), HEADER], ids=['empty', 'a', 'header'])
def test_record_is_read_alone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, header: StringValue):
    # NOTE: opening reads no data record, not even its length, and reading one reads its record only,
    #       here with a length of two bytes
    path = write(tmp_path / 'file.pbi', header=header)
    log = ReadLog(monkeypatch)
    with open_reader(path) as reader:
        assert reader.header == header
        assert log.records_read(IndexedFileParts.read(path).index) == set()
        log.ranges.clear()
        record = reader.records[2]
        assert reader.read_record(record) == RECORDS[2]
    assert log.ranges == [(record.offset - 2, record.offset + record.length)]


def test_empty_records_read_back(tmp_path: Path):
    # NOTE: an empty message, all of whose fields have their default, is a record of any type: first, after another
    #       record, after an empty one, and last
    records = [BytesValue(), BytesValue(value=b'a'), BytesValue(), BytesValue()]
    with open_reader(write(tmp_path / 'file.pbi', records)) as reader:
        assert [record.length for record in reader.records] == [0, 3, 0, 0]
        assert [reader.read_record(record) for record in reader.records] == records


# NOTE: the bytes outside the messages, which a reader in another language takes from the schema's description:
#       a trailer without records has the index length 0, which must still be present to keep the trailer's size
@pytest.mark.parametrize('records', [RECORDS, []], ids=['records', 'no-records'])
def test_file_has_the_frame_the_schema_describes(tmp_path: Path, records: List[BytesValue]):
    path = write(tmp_path / 'file.pbi', records)
    parts = IndexedFileParts.read(path)
    assert parts.preamble == SIGNATURE + (1).to_bytes(4, 'little')
    assert IndexedFileTypes.FromString(parts.types) == IndexedFileTypes(
        header_type=StringValue.DESCRIPTOR.full_name, record_type=BytesValue.DESCRIPTOR.full_name,
        index_entry_type=UInt64Value.DESCRIPTOR.full_name)
    assert StringValue.FromString(parts.header) == HEADER
    assert parts.closing_signature == SIGNATURE
    assert [field.name for field, _ in parts.trailer.ListFields()] == ['index_offset', 'index_length', 'sha256']
    assert parts.trailer.index_offset + parts.trailer.index_length == path.stat().st_size - END_BYTES
    assert (parts.trailer.index_length == 0) == (not records)
    # An index record per data record, in the order of the file, without bytes between the records
    messages = [record.SerializeToString(deterministic=True) for record in records]
    assert [parts.record(reference) for reference in parts.index] == messages
    assert [UInt64Value.FromString(reference.index_entry) for reference in parts.index] == \
        [entry(p) for p in range(len(records))]
    assert parts.body == b''.join(varint(len(message)) + message for message in messages)


def described(types: IndexedFileTypes) -> str:
    return f"header '{types.header_type}', record '{types.record_type}', index entry '{types.index_entry_type}'"


# NOTE: each type alone, as a file whose header fits could still hold other records, and a file without types
@pytest.mark.parametrize('kind', [
    IndexedFileKind(name='other', header_type=Int32Value, record_type=BytesValue, index_entry_type=UInt64Value),
    IndexedFileKind(name='other', header_type=StringValue, record_type=Int32Value, index_entry_type=UInt64Value),
    IndexedFileKind(name='other', header_type=StringValue, record_type=BytesValue, index_entry_type=Int32Value),
    None,
], ids=['header', 'record', 'index-entry', 'none'])
def test_file_of_another_kind_is_rejected(tmp_path: Path, kind: Optional[IndexedFileKind]):
    path = write(tmp_path / 'file.pbi')
    types = IndexedFileTypes() if kind is None else kind.types()
    rewritten(lambda parts: setattr(parts, 'types', types.SerializeToString(deterministic=True)))(path)
    message = f'it is another kind of indexed file, with the types {described(types)}, not {described(KIND.types())}'
    with pytest.raises(ArtifactError, match=f"Invalid indexed test file '.*': {re.escape(message)}$"):
        open_reader(path)


# -----------------------------------------------------------------------------
# Rejected files
# -----------------------------------------------------------------------------

def flip(path: Path, offset: int):
    data = bytearray(path.read_bytes())
    data[offset] ^= 0x01
    path.write_bytes(bytes(data))


def header_start(path: Path) -> int:
    """
    :return: the offset of the header record, after the types record
    """
    types = IndexedFileParts.read(path).types
    return PREAMBLE.size + len(varint(len(types))) + len(types)


def rewritten(change: Callable[[IndexedFileParts], None]) -> Callable[[Path], None]:
    def corrupt(path: Path):
        parts = IndexedFileParts.read(path)
        change(parts)
        parts.write(path)
    return corrupt


def with_index(index: bytes) -> Callable[[Path], None]:
    """
    :param index: the index records
    """
    def corrupt(path: Path):
        IndexedFileParts.read(path).write(path, index=index)
    return corrupt


def unknown_field(message: bytes) -> bytes:
    # NOTE: field 1000, varint 1, unknown to every message of the format
    return message + varint(1000 << 3) + varint(1)


def set_reference(position: int, **fields) -> Callable[[Path], None]:
    def change(parts: IndexedFileParts):
        for name, value in fields.items():
            setattr(parts.index[position], name, value)
    return rewritten(change)


def set_end(trailer: Callable[[IndexedFileTrailer], bytes], closing_signature: bytes = SIGNATURE) \
        -> Callable[[Path], None]:
    """
    :param trailer: the bytes of the trailer, of the written one
    """
    def corrupt(path: Path):
        data = path.read_bytes()
        written = IndexedFileTrailer.FromString(data[-END_BYTES:-len(SIGNATURE)])
        path.write_bytes(data[:-END_BYTES] + trailer(written) + closing_signature)
    return corrupt


def set_trailer(**fields) -> Callable[[Path], None]:
    def trailer(written: IndexedFileTrailer) -> bytes:
        for name, value in fields.items():
            setattr(written, name, value)
        return written.SerializeToString(deterministic=True)
    return set_end(trailer)


def trailer_lacking_index_length(written: IndexedFileTrailer) -> bytes:
    # NOTE: of the size of the trailer, as the index offset is repeated, which protobuf takes as one
    return IndexedFileTrailer(index_offset=written.index_offset, sha256=written.sha256).SerializeToString() + \
        IndexedFileTrailer(index_offset=written.index_offset).SerializeToString()


def trailer_with_unknown_field(written: IndexedFileTrailer) -> bytes:
    # NOTE: of the size of the trailer, as its digest is shorter by the 3 bytes of the unknown field
    return unknown_field(IndexedFileTrailer(index_offset=written.index_offset, index_length=written.index_length,
                                            sha256=written.sha256[:-3]).SerializeToString())


def set_preamble(**fields) -> Callable[[Path], None]:
    def corrupt(path: Path):
        data = path.read_bytes()
        values = dict(zip(('signature', 'version'), PREAMBLE.unpack(data[:PREAMBLE.size])))
        values.update(fields)
        path.write_bytes(PREAMBLE.pack(*values.values()) + data[PREAMBLE.size:])
    return corrupt


def truncated(size: int) -> Callable[[Path], None]:
    def corrupt(path: Path):
        path.write_bytes(path.read_bytes()[:size])
    return corrupt


def first_into_header(parts: IndexedFileParts):
    # NOTE: the length of its record then takes the last byte of the header record
    parts.index[0].offset = parts.body_offset


def second_into_first(parts: IndexedFileParts):
    # NOTE: the length of its record then takes the last byte of the message of the first
    first, second = parts.index[:2]
    second.offset = first.offset + first.length + len(varint(second.length)) - 1


def last_into_index(parts: IndexedFileParts):
    parts.index[-1].length += 1


def unknown_field_in_index_record(path: Path):
    parts = IndexedFileParts.read(path)
    message = unknown_field(parts.index[0].SerializeToString(deterministic=True))
    rest = [reference.SerializeToString(deterministic=True) for reference in parts.index[1:]]
    parts.write(path, index=b''.join(varint(len(m)) + m for m in (message, *rest)))


# NOTE: each part of the frame, at both ends; truncation anywhere moves the trailer; each record whose bounds the
#       reader checks on opening (the types and header records, an index record, a data record) at the boundaries of
#       its place: 0, one byte beyond, an overlap by one byte; and an unknown field in each message
@pytest.mark.parametrize('corrupt,message', [
    (set_preamble(signature=b'\x89KPBI\r\n\x0a'), re.escape(r"its preamble has the signature b'\x89KPBI\r\n\n', "
                                                            r"not b'\x89KPBI\r\n\x1a'")),
    (set_preamble(version=0), 'its preamble has the unsupported format version 0, supported: 1'),
    (set_preamble(version=2), 'its preamble has the unsupported format version 2, supported: 1'),
    (set_end(lambda written: written.SerializeToString(), b'PK\x03\x04\0\0\0\0'),
     r"it ends with b'PK\\x03\\x04\\x00\\x00\\x00\\x00', not with the signature .*: it is truncated or no indexed"),
    (truncated(0), 'it has 0 bytes, fewer than the 12 of its preamble'),
    (truncated(PREAMBLE.size - 1), f'it has {PREAMBLE.size - 1} bytes, fewer than the 12 of its preamble'),
    (truncated(PREAMBLE.size), f'it has 12 bytes, fewer than the {PREAMBLE.size + END_BYTES} of its preamble, '
                               f'trailer and closing signature'),
    (truncated(PREAMBLE.size + END_BYTES - 1), f'fewer than the {PREAMBLE.size + END_BYTES} of its preamble'),
    (truncated(-1), 'not with the signature .*: it is truncated'),
    (truncated(200), 'not with the signature .*: it is truncated'),
    (set_end(lambda written: b'\xff' * TRAILER_BYTES), 'the trailer cannot be parsed'),
    (set_end(trailer_with_unknown_field), 'the trailer has 1 fields unknown to kpex.result.IndexedFileTrailer'),
    (set_end(trailer_lacking_index_length), 'its trailer lacks index_length'),
    (set_trailer(sha256='A' * 64), "its trailer has no SHA256 digest: 'A{64}'"),
    (set_trailer(index_offset=0), 'its trailer locates the index at 0'),
    (lambda path: set_trailer(index_offset=path.stat().st_size - END_BYTES, index_length=0)(path),
     'its types, header or index differ from the digest of its trailer'),
    (set_trailer(index_offset=PREAMBLE.size + 1, index_length=0), 'which does not end at the trailer'),
    (lambda path: set_trailer(index_offset=PREAMBLE.size,
                              index_length=path.stat().st_size - END_BYTES - PREAMBLE.size)(path),
     f'the types record at {PREAMBLE.size} lies beyond the end of its part of the file at {PREAMBLE.size}'),
    (lambda path: set_trailer(index_offset=header_start(path),
                              index_length=path.stat().st_size - END_BYTES - header_start(path))(path),
     r'the header at (\d+) lies beyond the end of its part of the file at \1'),
    (lambda path: set_trailer(index_offset=header_start(path) + 1,
                              index_length=path.stat().st_size - END_BYTES - header_start(path) - 1)(path),
     r'the header at \d+ has the length 8, which exceeds 0 bytes'),
    (set_trailer(sha256='0' * 64), 'its types, header or index differ from the digest of its trailer'),
    (lambda path: flip(path, PREAMBLE.size + 3), 'its types, header or index differ from the digest of its trailer'),
    (lambda path: flip(path, header_start(path) + 3), 'its types, header or index differ from the digest'),
    (lambda path: flip(path, IndexedFileParts.read(path).index_offset + 3), 'its types, header or index differ'),
    (rewritten(lambda parts: setattr(parts, 'types', unknown_field(parts.types))),
     'the types record has 1 fields unknown to kpex.result.IndexedFileTypes'),
    (rewritten(lambda parts: setattr(parts, 'header', unknown_field(parts.header))),
     'the header has 1 fields unknown to google.protobuf.StringValue'),
    (rewritten(lambda parts: setattr(parts, 'header', b'\x0a\x05ab')), 'the header cannot be parsed'),
    (unknown_field_in_index_record, r'the index record at \d+ has 1 fields unknown to kpex.result.IndexedFileRecord'),
    (with_index(varint(1) + b'\xff'), r'the index record at \d+ cannot be parsed'),
    (with_index(b'\x80\x00'), r'the index record at \d+ does not start with its length'),
    (with_index(varint(2) + b'\x08'), r'the index record at \d+ has the length 2, which exceeds 1 bytes'),
    (set_reference(0, index_entry=unknown_field(b'')),
     r'the index entry of the record at \d+ has 1 fields unknown to google.protobuf.UInt64Value'),
    (set_reference(1, index_entry=b'\xff'), r'the index entry of the record at \d+ cannot be parsed'),
    (set_reference(0, length=MAX_RECORD_MESSAGE_BYTES + 1),
     r'the record at \d+ has the length 2147483648, more than the 2147483647 bytes of a protobuf message'),
    (rewritten(first_into_header), r'is not after the previous record \(ending at \d+\) and before the index'),
    (rewritten(second_into_first), r'is not after the previous record'),
    (rewritten(last_into_index), r'is not after the previous record \(ending at \d+\) and before the index'),
    (set_reference(0, offset=2 ** 64 - 1), 'is not after the previous record'),
    (set_reference(0, sha256='0' * 63), r"the digest of the record at \d+ is no SHA256 digest: '0{63}'"),
    (set_reference(0, sha256='A' * 64), r"the digest of the record at \d+ is no SHA256 digest: 'A{64}'"),
])
def test_corrupt_file_is_rejected_on_opening(tmp_path: Path, corrupt: Callable[[Path], None], message: str):
    path = write(tmp_path / 'file.pbi')
    corrupt(path)
    with pytest.raises(ArtifactError, match=f"Invalid indexed test file '.*': .*{message}"):
        open_reader(path)


def first_shifted_by_one(parts: IndexedFileParts):
    # NOTE: its index record locates its message a byte later, after the length of its record
    start = parts.index[0].offset - parts.body_offset
    parts.body = parts.body[:start] + b'\0' + parts.body[start:]
    for reference in parts.index:
        reference.offset += 1


def unknown_field_in_second_record(parts: IndexedFileParts):
    parts.replace_record(1, unknown_field(parts.record(parts.index[1])))


# NOTE: what passes the checks on opening but not those of reading the record
@pytest.mark.parametrize('corrupt,message', [
    (lambda path: flip(path, IndexedFileParts.read(path).index[-1].offset + 2), r'the record at \d+ differs from its'),
    (rewritten(first_shifted_by_one), r'the record at \d+ is not preceded by its length 3'),
    (set_reference(0, length=0), r'the record at \d+ is not preceded by its length 0'),
    (rewritten(unknown_field_in_second_record),
     r'the record at \d+ has 1 fields unknown to google.protobuf.BytesValue'),
    (rewritten(lambda parts: parts.replace_record(1, b'\x0a\x05ab')), r'the record at \d+ cannot be parsed'),
])
def test_corrupt_record_is_rejected_on_reading(tmp_path: Path, corrupt: Callable[[Path], None], message: str):
    path = write(tmp_path / 'file.pbi')
    corrupt(path)
    with open_reader(path) as reader:
        with pytest.raises(ArtifactError, match=f"Invalid indexed test file '.*': {message}"):
            for record in reader.records:
                reader.read_record(record)


def test_missing_file_is_rejected(tmp_path: Path):
    with pytest.raises(ArtifactError, match="Cannot read indexed test file '.*missing.pbi'"):
        open_reader(tmp_path / 'missing.pbi')


def test_file_is_read_only_with_its_recorded_digest(tmp_path: Path):
    # NOTE: the digest of the file as written, and of that file with a byte more, which also breaks its frame:
    #       the reader checks the digest first, on the bytes up to the end of the file that it opened
    path = write(tmp_path / 'file.pbi')
    digest = sha256_file(path)
    with IndexedFileReader(path, KIND, sha256=digest) as reader:
        assert [reader.read_record(record) for record in reader.records] == RECORDS
    with path.open('ab') as stream:
        stream.write(b'\0')
    with pytest.raises(ArtifactError, match=r"Artifact '.*file\.pbi' has changed \(SHA256 mismatch\)"):
        IndexedFileReader(path, KIND, sha256=digest)


# NOTE: each step in each state of the writer: before the header, after it, after closing
@pytest.mark.parametrize('steps,message', [
    (['header', 'header'], 'the header is written already'),
    (['record'], 'data records follow the header, before closing'),
    (['header', 'close', 'record'], 'data records follow the header, before closing'),
    (['close'], 'the writer closes once, after the header'),
    (['header', 'close', 'close'], 'the writer closes once, after the header'),
])
def test_writer_takes_its_steps_in_order(steps: List[str], message: str):
    writer = IndexedFileWriter(io.BytesIO(), KIND)
    actions = {'header': lambda: writer.write_header(HEADER),
               'record': lambda: writer.write_record(RECORDS[0], entry(0)),
               'close': writer.close}
    for step in steps[:-1]:
        actions[step]()
    with pytest.raises(ValueError, match=message):
        actions[steps[-1]]()


@pytest.mark.parametrize('step,message', [
    (lambda writer: writer.write_header(BytesValue()),
     'the header is a google.protobuf.BytesValue, not a google.protobuf.StringValue'),
    (lambda writer: (writer.write_header(HEADER), writer.write_record(HEADER, entry(0))),
     'a data record is a google.protobuf.StringValue, not a google.protobuf.BytesValue'),
    (lambda writer: (writer.write_header(HEADER), writer.write_record(RECORDS[0], Int32Value())),
     'an index entry is a google.protobuf.Int32Value, not a google.protobuf.UInt64Value'),
])
def test_writer_rejects_messages_of_other_types(step: Callable[[IndexedFileWriter], None], message: str):
    with pytest.raises(TypeError, match=message):
        step(IndexedFileWriter(io.BytesIO(), KIND))


@pytest.mark.parametrize('position,message', [
    ('header', 'the header has 1 fields unknown to google.protobuf.StringValue, which the reader would reject'),
    ('record', 'a data record has 1 fields unknown to google.protobuf.BytesValue'),
    ('index entry', 'an index entry has 1 fields unknown to google.protobuf.UInt64Value'),
])
def test_writer_rejects_unknown_fields_before_writing(tmp_path: Path, position: str, message: str):
    # NOTE: in each message that the reader parses; the writer writes nothing of it and goes on with the file
    header, record, index_entry = StringValue(value='header'), BytesValue(value=b'a'), entry(1)
    {'header': header, 'record': record, 'index entry': index_entry}[position].MergeFromString(unknown_field(b''))
    path = tmp_path / 'file.pbi'
    with path.open('wb') as stream:
        writer = IndexedFileWriter(stream, KIND)
        if position != 'header':
            writer.write_header(HEADER)
        start = stream.tell()
        with pytest.raises(ArtifactError, match=message):
            if position == 'header':
                writer.write_header(header)
            else:
                writer.write_record(record, index_entry)
        assert stream.tell() == start
        if position == 'header':
            writer.write_header(HEADER)
        writer.write_record(RECORDS[0], entry(0))
        writer.close()
    with open_reader(path) as reader:
        assert [reader.read_record(record) for record in reader.records] == [RECORDS[0]]


# NOTE: the reader and the writer find unknown fields with discard_unknown_fields and has_unknown_fields, which
#       missed them in the pure Python runtime of protobuf (#1105). The other tests run in the runtime of the suite,
#       by default upb. In a fresh process, as protobuf chooses its runtime on import
def test_unknown_fields_are_refused_in_the_pure_python_runtime(tmp_path: Path):
    path = write(tmp_path / 'file.pbi')
    rewritten(unknown_field_in_second_record)(path)
    result = run_python_script(f"""
import io
from pathlib import Path
from google.protobuf.internal import api_implementation
from google.protobuf.wrappers_pb2 import BytesValue
import pytest
from kpex.common.artifacts import ArtifactError
from kpex.common.indexed_file import IndexedFileWriter
from tests.common.indexed_file_test import HEADER, KIND, entry, open_reader, unknown_field
assert api_implementation.Type() == 'python', api_implementation.Type()
with open_reader(Path({str(path)!r})) as reader:
    with pytest.raises(ArtifactError, match=r'the record at \\d+ has 1 fields unknown to google.protobuf.BytesValue'):
        for record in reader.records:
            reader.read_record(record)
writer = IndexedFileWriter(io.BytesIO(), KIND)
writer.write_header(HEADER)
with pytest.raises(ArtifactError, match='a data record has 1 fields unknown to google.protobuf.BytesValue'):
    writer.write_record(BytesValue.FromString(unknown_field(b'')), entry(1))
""", env={'PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION': 'python'})
    assert result.returncode == 0, result.stderr


def test_writer_starts_at_the_start_of_the_file():
    stream = io.BytesIO(b'x')
    stream.seek(1)
    with pytest.raises(ValueError, match='the stream is at 1, not at the start of the file'):
        IndexedFileWriter(stream, KIND)


def file_makes_holes(directory: Path) -> bool:
    """
    :return: whether a file with a hole of 64 MiB takes less than 1 MiB of disk in the directory
    """
    if not hasattr(os.stat_result, 'st_blocks'):
        return False  # NOTE: Windows, where NTFS fills a hole with zeros unless a file is marked as sparse
    probe = directory / 'probe'
    with probe.open('wb') as stream:
        stream.seek(64 << 20)
        stream.write(b'\0')
    try:
        return probe.stat().st_blocks * 512 < 1 << 20
    finally:
        probe.unlink()


def test_offsets_beyond_4_gib_of_a_sparse_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # NOTE: beyond the 2 GiB of a signed and the 4 GiB of an unsigned 32-bit offset, without writing them
    if not file_makes_holes(tmp_path):
        pytest.skip('the file system makes no sparse files')
    path = tmp_path / 'sparse.pbi'
    gap = (4 << 30) + 12345
    with path.open('wb') as stream:
        writer = IndexedFileWriter(stream, KIND)
        writer.write_header(HEADER)
        stream.seek(gap)
        for position, record in enumerate(RECORDS):
            writer.write_record(record, entry(position))
        writer.close()
    assert path.stat().st_size > gap and path.stat().st_blocks * 512 < 1 << 20
    parts = IndexedFileParts.read(path)
    assert min(reference.offset for reference in parts.index) > gap
    log = ReadLog(monkeypatch)
    with open_reader(path) as reader:
        assert reader.read_record(reader.records[-1]) == RECORDS[-1]
        assert [reader.read_record(record) for record in reader.records] == RECORDS
    hole = (parts.body_offset, gap)
    assert not [r for r in log.ranges if r[0] < hole[1] and hole[0] < r[1]], 'the hole is never read'
