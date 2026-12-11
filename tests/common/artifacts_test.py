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

"""Artifact creation must remain exclusive on filesystems without hard links."""

from contextlib import contextmanager
import errno
import os
from pathlib import Path
import tracemalloc
from typing import Any, BinaryIO, Iterator, List, TYPE_CHECKING
from unittest import mock

import pytest

from kpex.common.artifacts import ArtifactError, ProtobufEncoding, read_message, serialize_message, write_message
from kpex_protobuf.kpex.calibration.qualification_pb2 import CalibrationQualificationStudy
from tests.common.protobuf_binary import unknown_varint_field

if TYPE_CHECKING:
    from kpex_protobuf.kpex.calibration.overlap_fit_pb2 import CalibrationOverlapFitReport


@pytest.mark.parametrize('error', sorted({errno.EPERM, errno.ENOTSUP, errno.EOPNOTSUPP}))
def test_unsupported_hardlinks_fall_back_to_exclusive_protobuf_creation(tmp_path: Path, error: int):
    message = CalibrationQualificationStudy(schema_version=1)
    expected = write_message(tmp_path / 'ordinary.pb.json', message).read_bytes()
    target = tmp_path / 'portable.pb.json'
    with mock.patch('kpex.common.artifacts.os.link', side_effect=OSError(error, 'links unavailable')):
        assert write_message(target, message) == target
    assert target.read_bytes() == expected
    assert read_message(target, CalibrationQualificationStudy()) == message
    assert not list(tmp_path.glob('*.tmp'))


@pytest.mark.parametrize('unsupported_links', [False, True])
def test_existing_artifact_is_never_overwritten(tmp_path: Path, unsupported_links: bool):
    target = tmp_path / 'existing.pb.json'
    target.write_bytes(b'original evidence')
    with mock.patch('kpex.common.artifacts.os.link',
                    side_effect=OSError(errno.ENOTSUP, 'links unavailable') if unsupported_links else None,
                    wraps=os.link):
        with pytest.raises(ArtifactError, match='Cannot write protobuf artifact'):
            write_message(target, CalibrationQualificationStudy(schema_version=1))
    assert target.read_bytes() == b'original evidence'
    assert not list(tmp_path.glob('*.tmp'))


def test_fallback_does_not_overwrite_concurrently_created_name(tmp_path: Path):
    target = tmp_path / 'concurrent.pb.json'

    def race(source: Path, destination: Path):
        destination.write_bytes(b'other writer')
        raise OSError(errno.ENOTSUP, 'links unavailable')

    with mock.patch('kpex.common.artifacts.os.link', side_effect=race):
        with pytest.raises(ArtifactError, match='Cannot write protobuf artifact'):
            write_message(target, CalibrationQualificationStudy(schema_version=1))
    assert target.read_bytes() == b'other writer'


@pytest.mark.parametrize('error', [errno.EACCES, errno.EIO, errno.ENOSPC])
def test_other_link_failures_are_reported_without_fallback(tmp_path: Path, error: int):
    target = tmp_path / 'failed.pb.json'
    with mock.patch('kpex.common.artifacts.os.link', side_effect=OSError(error, 'real failure')):
        with pytest.raises(ArtifactError, match='real failure') as failure:
            write_message(target, CalibrationQualificationStudy(schema_version=1))
    assert failure.value.__cause__.errno == error
    assert not target.exists()
    assert not list(tmp_path.glob('*.tmp'))


@pytest.mark.parametrize('replace', [False, True])
def test_symlink_is_preserved_instead_of_written_through(tmp_path: Path, replace: bool):
    target = tmp_path / 'symlink.pb.json'
    original = tmp_path / 'original'
    original.write_bytes(b'original evidence')
    try:
        target.symlink_to(original)
    except OSError:
        pytest.skip('Creating symlinks is not available on this platform')
    with mock.patch('kpex.common.artifacts.os.link', side_effect=OSError(errno.ENOTSUP, 'no links')):
        with pytest.raises(ArtifactError):
            write_message(target, CalibrationQualificationStudy(schema_version=1), replace=replace)
    assert target.is_symlink()
    assert original.read_bytes() == b'original evidence'


def test_checkpoint_replacement_does_not_need_hardlinks(tmp_path: Path):
    target = tmp_path / 'checkpoint.pb.json'
    target.write_bytes(b'previous checkpoint')
    message = CalibrationQualificationStudy(schema_version=1)
    with mock.patch('kpex.common.artifacts.os.link', side_effect=AssertionError('must use replace')):
        write_message(target, message, replace=True)
    assert read_message(target, CalibrationQualificationStudy()) == message
    assert not list(tmp_path.glob('*.tmp'))


def test_interrupted_fallback_leaves_detectable_evidence_and_cannot_overwrite_it(tmp_path: Path):
    target = tmp_path / 'interrupted.pb.json'
    original_open = Path.open

    @contextmanager
    def interrupted_open(path: Path, *args: Any, **kwargs: Any) -> Iterator[BinaryIO]:
        with original_open(path, *args, **kwargs) as stream:
            if path == target:
                stream.write(b'{')
                raise OSError(errno.ENOSPC, 'disk full during fallback')
            yield stream

    message = CalibrationQualificationStudy(schema_version=1)
    with mock.patch('kpex.common.artifacts.os.link', side_effect=OSError(errno.ENOTSUP, 'no links')):
        with mock.patch.object(Path, 'open', interrupted_open):
            with pytest.raises(ArtifactError, match='disk full during fallback'):
                write_message(target, message)
        # Do not silently overwrite evidence left by a failed or interrupted write.
        with pytest.raises(ArtifactError):
            write_message(target, message)
    assert target.read_bytes() == b'{'
    with pytest.raises(ArtifactError, match='Cannot read protobuf artifact'):
        read_message(target, CalibrationQualificationStudy())
    assert not list(tmp_path.glob('*.tmp'))


@pytest.mark.parametrize('winerror,supported_fallback', [(1, True), (50, True), (87, False)])
def test_windows_unsupported_operation_is_distinct_from_invalid_argument(
    tmp_path: Path, winerror: int, supported_fallback: bool
):
    # Windows maps all three to EINVAL. Only invalid-function/not-supported
    # mean the filesystem cannot link; invalid-parameter must remain an error.
    error = OSError(errno.EINVAL, 'Windows filesystem error')
    error.winerror = winerror
    target = tmp_path / 'windows.pb.json'
    message = CalibrationQualificationStudy(schema_version=1)
    with mock.patch('kpex.common.artifacts.os.link', side_effect=error):
        if supported_fallback:
            write_message(target, message)
            assert read_message(target, CalibrationQualificationStudy()) == message
        else:
            with pytest.raises(ArtifactError):
                write_message(target, message)
            assert not target.exists()


def test_serialized_protobuf_bytes_preserve_unicode_and_match_written_evidence(tmp_path: Path):
    from kpex_protobuf.kpex.calibration.length_fit_pb2 import CalibrationLengthFitReport

    message = CalibrationLengthFitReport(schema_version=1, kpex_version='0.12.0-β')
    data = serialize_message(message)
    assert 'β'.encode('utf-8') in data
    assert b'\\u03b2' not in data
    assert data.endswith(b'\n')
    output = write_message(tmp_path / 'unicode.pb.json', message)
    assert output.read_bytes() == data
    assert read_message(output, CalibrationLengthFitReport()) == message


@pytest.mark.parametrize('limit_offset,accepted', [(1, True), (0, True), (-1, False)])
def test_read_limit_includes_a_file_of_exactly_that_size(tmp_path: Path, limit_offset: int, accepted: bool):
    # The limit bounds the memory of parsing; one byte over it must not be parsed at all
    message = CalibrationQualificationStudy(schema_version=1)
    path = write_message(tmp_path / 'limited.pb.json', message)
    max_bytes = path.stat().st_size + limit_offset
    if accepted:
        assert read_message(path, CalibrationQualificationStudy(), max_bytes=max_bytes) == message
    else:
        with pytest.raises(ArtifactError, match=f'exceeds {max_bytes} bytes'):
            read_message(path, CalibrationQualificationStudy(), max_bytes=max_bytes)


@pytest.mark.parametrize('encoding', list(ProtobufEncoding))
def test_reading_a_small_file_does_not_reserve_its_limit(tmp_path: Path, encoding: ProtobufEncoding):
    # read(n) reserves n bytes before it reads: bounded by the limit only, every read of a binary
    # extraction result reserved 2 GiB, which a tight commit limit (e.g. on Windows) refuses
    message = CalibrationQualificationStudy(schema_version=1)
    path = write_message(tmp_path / f'small{encoding.suffix}', message, encoding=encoding)
    tracemalloc.start()
    try:
        read = read_message(path, CalibrationQualificationStudy(), max_bytes=2 ** 31 - 1, encoding=encoding)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert read == message
    assert peak < 1024 * 1024


def _fit_report(case_names: List[str]) -> 'CalibrationOverlapFitReport':
    from kpex_protobuf.kpex.calibration.overlap_fit_pb2 import CalibrationOverlapFitReport
    message = CalibrationOverlapFitReport(schema_version=1, kpex_version='0.12.0-β')
    for name in case_names:
        message.case_technologies[name].resolved_technology_sha256 = name * 64
    return message


@pytest.mark.parametrize('encoding', list(ProtobufEncoding))
def test_encoding_does_not_depend_on_map_insertion_order(tmp_path: Path, encoding: ProtobufEncoding):
    # Saved artifacts are hashed: the same message must always give the same bytes
    first, second = _fit_report(['a', 'b', 'c']), _fit_report(['c', 'a', 'b'])
    assert serialize_message(first, encoding) == serialize_message(second, encoding)
    path = write_message(tmp_path / f'report{encoding.suffix}', second, encoding=encoding)
    assert path.read_bytes() == serialize_message(first, encoding)
    assert read_message(path, type(first)(), encoding=encoding) == first


def test_binary_artifact_with_unknown_field_in_a_map_value_is_rejected(tmp_path: Path):
    # Protobuf JSON rejects fields that the schema lacks; binary protobuf keeps them, also in the
    # messages that a map holds, so the reader must find them there to reject them likewise
    message = _fit_report(['a', 'b'])
    message.case_technologies['b'].MergeFromString(unknown_varint_field(999))
    path = write_message(tmp_path / 'report.pb', message, encoding=ProtobufEncoding.BINARY)
    with pytest.raises(ArtifactError, match='it has 1 fields unknown to kpex.calibration.CalibrationOverlapFitReport'):
        read_message(path, type(message)(), encoding=ProtobufEncoding.BINARY)
