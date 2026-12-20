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

"""
Portable, hashed protobuf artifacts: binary protobuf or strict protobuf JSON, safe relative paths
and SHA256 digests of the exact bytes, for calibration and extraction results.
"""

from __future__ import annotations

from enum import StrEnum
import errno
import hashlib
import os
from pathlib import Path, PurePosixPath
import re
from typing import BinaryIO, Callable, cast, Iterable, List, Optional, TypeVar, TYPE_CHECKING
from uuid import uuid4

from google.protobuf.json_format import MessageToJson, ParseError
from google.protobuf.message import DecodeError, Message

from ..util.protobuf_fields import unknown_field_count
from ..util.protobuf_json import parse_protobuf_json
from ..plugin.protobuf_registry import register_protobuf_message

if TYPE_CHECKING:
    from kpex_protobuf.kpex.result.artifact_pb2 import ArtifactReference

MessageType = TypeVar('MessageType', bound=Message)
MAX_MESSAGE_BYTES = 16 * 1024 * 1024
_WINDOWS_ERROR_INVALID_FUNCTION = 1
_WINDOWS_ERROR_NOT_SUPPORTED = 50


class ArtifactError(Exception):
    """
    A saved artifact is unreadable or unsafe, or differs from its recorded bytes or its contract
    """


class ProtobufEncoding(StrEnum):
    """
    The encodings of a saved message. Binary protobuf is compact and fast to read,
    protobuf JSON is readable and suits small files kept under version control.
    """
    BINARY = 'pb'
    JSON = 'json'

    @property
    def suffix(self) -> str:
        """That of the file names of the encoding"""
        match self:
            case ProtobufEncoding.BINARY:
                return '.pb'
            case ProtobufEncoding.JSON:
                return '.pb.json'
            case _:
                raise NotImplementedError(f"File name suffix of protobuf encoding {self!r}")

    @classmethod
    def of_path(cls, path: Path) -> ProtobufEncoding:
        """
        :raise ArtifactError: for a file name without the suffix of an encoding
        """
        for encoding in cls:
            if path.name.endswith(encoding.suffix):
                return encoding
        raise ArtifactError(f"Artifact '{path}' has no suffix of a protobuf encoding, valid are: "
                            f"{', '.join(f'{encoding.suffix} ({encoding.value})' for encoding in cls)}")


def read_message(path: Path, message: MessageType, *,
                 max_bytes: int = MAX_MESSAGE_BYTES,
                 encoding: ProtobufEncoding = ProtobufEncoding.JSON,
                 sha256: Optional[str] = None) -> MessageType:
    """
    :param max_bytes: the largest file accepted, which bounds the memory of parsing it
    :param encoding: either rejects fields that the schema doesn't know;
                     binary protobuf not within the payloads of google.protobuf.Any
    :param sha256: the digest recorded for the artifact, which the bytes parsed must have:
                   a check of the file before reading it doesn't cover a file replaced in between
    """
    try:
        if path.is_symlink():
            raise ArtifactError(f"Artifact '{path}' must not be a symlink")
        with path.open('rb') as stream:
            # NOTE: read(n) reserves n bytes before it reads, so not more than the file has
            data = stream.read(min(os.fstat(stream.fileno()).st_size, max_bytes) + 1)
        if len(data) > max_bytes:
            raise ArtifactError(f"Artifact '{path}' exceeds {max_bytes} bytes")
        if sha256 is not None and hashlib.sha256(data).hexdigest() != sha256:
            raise ArtifactError(f"Artifact '{path}' has changed (SHA256 mismatch)")
        match encoding:
            case ProtobufEncoding.JSON:
                return parse_protobuf_json(data.decode('utf-8'), message,
                                           message_type_resolver=register_protobuf_message)
            case ProtobufEncoding.BINARY:
                message.ParseFromString(data)
                unknown = unknown_field_count(message)
                if unknown:
                    raise ArtifactError(f"Cannot read protobuf artifact '{path}': it has {unknown} fields "
                                        f"unknown to {message.DESCRIPTOR.full_name}")
                return message
            case _:
                raise NotImplementedError(f"Reading protobuf encoding {encoding!r}")
    except (OSError, UnicodeError, ValueError, ParseError, DecodeError, RecursionError) as exc:
        raise ArtifactError(f"Cannot read protobuf artifact '{path}': {exc}") from exc


def _write_exclusive(path: Path, write: Callable[[BinaryIO], None]):
    with path.open('xb') as stream:
        write(stream)
        stream.flush()
        os.fsync(stream.fileno())


def serialize_message(message: Message, encoding: ProtobufEncoding = ProtobufEncoding.JSON) -> bytes:
    """Encode consistently for both hashing and artifact writing."""
    match encoding:
        case ProtobufEncoding.JSON:
            return (MessageToJson(message, preserving_proto_field_name=True, sort_keys=True, ensure_ascii=False,
                                  always_print_fields_with_no_presence=True) + '\n').encode('utf-8')
        case ProtobufEncoding.BINARY:
            return message.SerializeToString(deterministic=True)
        case _:
            raise NotImplementedError(f"Writing protobuf encoding {encoding!r}")


def write_message(path: Path, message: Message, *,
                  replace: bool = False,
                  encoding: ProtobufEncoding = ProtobufEncoding.JSON,
                  max_bytes: Optional[int] = None) -> Path:
    """
    :param max_bytes: the largest file that its reader accepts, if limited (see read_message):
                      a larger message is not written
    """
    return _write_data(path, _serialized(path, message, encoding, max_bytes), replace)


def write_message_artifact(path: Path, root: Path, message: Message, *,
                           replace: bool = False,
                           encoding: ProtobufEncoding = ProtobufEncoding.JSON,
                           max_bytes: Optional[int] = None) -> ArtifactReference:
    """
    Writes a message that a result in root refers to, as write_message

    :param path: below root
    :return: the reference with the digest of the bytes written, which a file read back after writing
             needn't have, if it was replaced in between
    """
    data = _serialized(path, message, encoding, max_bytes)
    return write_file_artifact(path, root, lambda stream: stream.write(data), replace=replace)


def write_file_artifact(path: Path, root: Path, write: Callable[[BinaryIO], None], *,
                        replace: bool = False) -> ArtifactReference:
    """
    Publishes a file that a result in root refers to, as write_message does: under a temporary name first

    :param path: below root
    :param write: writes the content into a new file, from its start, without seeking; may be called once more
                  where the file system cannot publish by a hard link
    :param replace: an earlier file, else the file must not exist
    :return: the reference with the digest of the bytes written, which a file read back after writing
             needn't have, if it was replaced in between
    """
    relative = _relative_artifact_path(path, root)
    digests: List[str] = []

    def hashed(stream: BinaryIO):
        hashing = _HashingStream(stream)
        write(cast(BinaryIO, hashing))
        digests.append(hashing.hexdigest())

    _write_file(path, hashed, replace)
    from kpex_protobuf.kpex.result.artifact_pb2 import ArtifactReference
    return ArtifactReference(path=relative, sha256=digests[-1])


class _HashingStream:
    """Passes the bytes written on to a stream, in order, and hashes them"""

    def __init__(self, stream: BinaryIO):
        self._stream = stream
        self._digest = hashlib.sha256()

    def write(self, data: bytes) -> int:
        self._digest.update(data)
        return self._stream.write(data)

    def tell(self) -> int:
        return self._stream.tell()

    def hexdigest(self) -> str:
        return self._digest.hexdigest()


def _serialized(path: Path, message: Message, encoding: ProtobufEncoding, max_bytes: Optional[int]) -> bytes:
    data = serialize_message(message, encoding)
    if max_bytes is not None and len(data) > max_bytes:
        raise ArtifactError(f"Artifact '{path}' would have {len(data)} bytes, its reader accepts {max_bytes}")
    return data


def _write_data(path: Path, data: bytes, replace: bool) -> Path:
    return _write_file(path, lambda stream: stream.write(data), replace)


def _write_file(path: Path, write: Callable[[BinaryIO], None], replace: bool) -> Path:
    """
    :param write: writes the content into a new file, from its start; may be called once more
                  where the file system cannot publish by a hard link
    """
    temporary = path.with_name(path.name + '.' + uuid4().hex + '.tmp')
    try:
        _write_exclusive(temporary, write)
        if replace:
            if path.is_symlink():
                raise ArtifactError(f"Artifact '{path}' must not be a symlink")
            os.replace(temporary, path)
        else:
            # A hard link creates the name exclusively; never overwrite existing evidence.
            try:
                os.link(temporary, path)
            except OSError as exc:
                # CPython maps these Win32 errors to EINVAL; ordinary invalid
                # arguments must still fail (CPython PC/errmap.h).
                unsupported_windows = getattr(exc, 'winerror', None) in (
                    _WINDOWS_ERROR_INVALID_FUNCTION, _WINDOWS_ERROR_NOT_SUPPORTED)
                if exc.errno not in (errno.EPERM, errno.ENOTSUP, errno.EOPNOTSUPP) and not unsupported_windows:
                    raise
                # exFAT/FAT and some shares cannot publish through a hard link.
                # Exclusive creation still protects existing evidence, including
                # a name created concurrently. Publication is not atomic here:
                # interruption may leave an incomplete file; never retry over it.
                _write_exclusive(path, write)
        return path
    except OSError as exc:
        raise ArtifactError(f"Cannot write protobuf artifact '{path}': {exc}") from exc
    finally:
        temporary.unlink(missing_ok=True)


def sha256_file(path: Path) -> str:
    try:
        with path.open('rb') as stream:
            return hashlib.file_digest(stream, 'sha256').hexdigest()
    except OSError as exc:
        raise ArtifactError(f"Cannot hash artifact '{path}': {exc}") from exc


def is_sha256_digest(text: str) -> bool:
    """
    :return: whether the text is a SHA256 digest in lowercase hex, as sha256_file gives it
    """
    return re.fullmatch(r'[0-9a-f]{64}', text) is not None


def artifact_reference(path: Path, root: Path) -> ArtifactReference:
    """
    :param path: of a file below root
    """
    from kpex_protobuf.kpex.result.artifact_pb2 import ArtifactReference
    return ArtifactReference(path=_relative_artifact_path(path, root), sha256=sha256_file(path))


def _relative_artifact_path(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError as exc:
        raise ArtifactError(f"Artifact '{path}' is not below '{root}'") from exc


def artifact_path(directory: Path, name: str, *, required: bool = True) -> Path:
    if (not name or '\\' in name or ':' in name or '\x00' in name
            or name != PurePosixPath(name).as_posix() or PurePosixPath(name).is_absolute()
            or any(part in ('.', '..') for part in PurePosixPath(name).parts)):
        raise ArtifactError(f"Invalid relative artifact path {name!r}")
    path = directory
    for part in PurePosixPath(name).parts:
        path = path / part
        if path.is_symlink():
            raise ArtifactError(f"Artifact path '{name}' must not contain symlinks")
    if required and not path.is_file():
        raise ArtifactError(f"Artifact '{name}' is missing or is not a regular file")
    return path


def verify_artifacts(directory: Path, records: Iterable[Message]) -> List[Path]:
    paths = []
    seen = set()
    for record in records:
        path = artifact_path(directory, record.path)
        if record.path.casefold() in seen:
            raise ArtifactError(f"Artifact path '{record.path}' repeats ignoring case")
        seen.add(record.path.casefold())
        if not is_sha256_digest(record.sha256):
            raise ArtifactError(f"Artifact '{record.path}' needs a lowercase SHA256 digest")
        if sha256_file(path) != record.sha256:
            raise ArtifactError(f"Artifact '{record.path}' has changed (SHA256 mismatch)")
        paths.append(path)
    return paths


def copy_artifact(source: Path, destination: Path, expected_hash: str) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with source.open('rb') as src, destination.open('xb') as dst:
        while chunk := src.read(1024 * 1024):
            dst.write(chunk)
    if sha256_file(destination) != expected_hash:
        raise ArtifactError(f"Artifact '{source}' changed during copying")
    return destination


def validate_output_directory(path: Path):
    if path.exists() or path.is_symlink():
        raise ArtifactError(f"Output path '{path}' already exists; choose a new directory")
    if not path.parent.is_dir():
        raise ArtifactError(f"Output parent '{path.parent}' must be an existing directory")
