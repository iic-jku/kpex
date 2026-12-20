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
Write and read an extraction geometry as an indexed file (see protos/kpex/layout/indexed_extraction_geometry.proto),
from which a reader takes the shapes of some nets, layers or an area without reading the others.

The reader checks the header and the index against their contract and the connectivity snapshot when it opens
the file, and each chunk when it reads it, without KLayout. Values are never repaired.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import struct
import threading
from typing import BinaryIO, Dict, Final, FrozenSet, Iterable, Iterator, List, NamedTuple, Optional, Sequence, \
    Set, Tuple, TypeVar, TYPE_CHECKING

from google.protobuf.message import DecodeError, Message

from ..util.protobuf_fields import unknown_field_count
from .artifacts import ArtifactError, is_sha256_digest, write_file_artifact
from .connectivity_snapshot import snapshot_top_circuit
from .extraction_geometry import check_polygons, validate_extraction_geometry
from .planar_geometry import GridBox

if TYPE_CHECKING:
    from kpex_protobuf.kpex.connectivity.connectivity_snapshot_pb2 import ExtractionConnectivity
    from kpex_protobuf.kpex.geometry.planar_shapes_pb2 import Box2D, Polygon2D
    from kpex_protobuf.kpex.layout.extraction_geometry_pb2 import ExtractionGeometry
    from kpex_protobuf.kpex.layout.indexed_extraction_geometry_pb2 import (
        ExtractionGeometryChunk, ExtractionGeometryIndex,
    )
    from kpex_protobuf.kpex.result.artifact_pb2 import ArtifactReference

INDEXED_EXTRACTION_GEOMETRY_SUFFIX: Final[str] = '.pbi'
INDEXED_EXTRACTION_GEOMETRY_SIGNATURE: Final[bytes] = b'\x89KGEO\r\n\x1a'
INDEXED_EXTRACTION_GEOMETRY_FORMAT_VERSION: Final[int] = 1
# The longest message of a record: protobuf serializes none longer
MAX_RECORD_MESSAGE_BYTES: Final[int] = 2 ** 31 - 1
# The size that the writer aims at for a chunk and a part of the index
DEFAULT_CHUNK_BYTES: Final[int] = 64 << 10
DEFAULT_INDEX_PART_BYTES: Final[int] = 1 << 20

_PREAMBLE: Final[struct.Struct] = struct.Struct('<8sI')
_HEADER_OFFSET: Final[int] = _PREAMBLE.size
# Of the length of a record whose message is at most MAX_RECORD_MESSAGE_BYTES long
_MAX_PREFIX_BYTES: Final[int] = 5
# Of the order of the units of a chunk along a Z-order curve: coordinates relative to the layout bounds, clipped
_MORTON_COORDINATE_MAX: Final[int] = 2 ** 32 - 1

Terminal = Tuple[int, int]  # device ID, terminal index
MessageType = TypeVar('MessageType', bound=Message)


@dataclass(frozen=True)
class GeometrySelection:
    """
    What to read of an indexed extraction geometry: the net shapes of the nets on the layers whose polygons have
    bounds that touch the window, and the terminal regions on the layers whose terminal connects to one of the nets
    and whose bounds touch the window, each whole. None selects everything of its kind
    """
    net_ids: Optional[FrozenSet[int]] = None    # of the top circuit of the snapshot
    layer_ids: Optional[FrozenSet[int]] = None  # of the layers of the geometry
    window: Optional[GridBox] = None            # in grid units, its edges included


def write_indexed_extraction_geometry(path: Path,
                                      root: Path,
                                      geometry: ExtractionGeometry,
                                      snapshot: ExtractionConnectivity,
                                      snapshot_sha256: str,
                                      *,
                                      chunk_bytes: int = DEFAULT_CHUNK_BYTES) -> ArtifactReference:
    """
    :param path: of the file, below the directory root of the result that refers to it;
                 an earlier file there is replaced
    :param snapshot: the connectivity snapshot whose IDs the geometry refers to, valid
    :param snapshot_sha256: the digest of the bytes of the snapshot
    :param chunk_bytes: the size of a chunk's message that the writer aims at: a polygon or a terminal region
                        that doesn't fit gets a chunk of its own
    :return: the reference to the file, for its result, with the digest of the bytes written
    :raise ArtifactError: for a geometry with fields unknown to its schema, which the reader would reject or the
                          header and chunks would lose, or that validate_extraction_geometry rejects,
                          which is not written, or a file that cannot be written
    """
    if chunk_bytes <= 0:
        raise ValueError(f'the chunk size is not positive: {chunk_bytes} bytes')
    unknown = unknown_field_count(geometry)
    if unknown:
        raise ArtifactError(f"Invalid extraction geometry for '{path}': it has {unknown} fields unknown to "
                            f"{geometry.DESCRIPTOR.full_name}")
    try:
        validate_extraction_geometry(geometry, snapshot, snapshot_sha256)
    except ValueError as exc:
        raise ArtifactError(f"Invalid extraction geometry for '{path}': {exc}") from exc

    def write(stream: BinaryIO):
        writer = IndexedExtractionGeometryWriter(stream)
        writer.write_header(_header_of(geometry))
        regions_by_layer: Dict[int, List[ExtractionGeometry.TerminalRegion]] = defaultdict(list)
        for region in geometry.terminal_regions:
            regions_by_layer[region.layer_id].append(region)
        origin = geometry.layout_bounds.lower_left
        for layer in geometry.layers:
            for chunk, bounds in _chunks_of_layer(layer, regions_by_layer.get(layer.id, []), chunk_bytes,
                                                  (origin.x, origin.y)):
                writer._write_chunk(chunk, bounds)
        writer.close()

    return write_file_artifact(path, root, write, replace=True)


class IndexedExtractionGeometryWriter:
    """
    Writes the records of an indexed extraction geometry in one pass: the header, then the chunks,
    then the index and the trailer on closing. Their contract is the caller's to keep
    (see write_indexed_extraction_geometry)
    """

    def __init__(self, stream: BinaryIO, *, index_part_bytes: int = DEFAULT_INDEX_PART_BYTES):
        """
        :param stream: at the start of a new file, where it writes the preamble; the offsets of the records
                       are its positions, so that records can be placed further on by seeking
        :param index_part_bytes: the size of a part of the index that the writer aims at
        """
        if stream.tell() != 0:
            raise ValueError(f'the stream is at {stream.tell()}, not at the start of the file')
        self._stream = stream
        self._index_part_bytes = index_part_bytes
        self._digest = hashlib.sha256()
        self._entries: List[ExtractionGeometryIndex.Chunk] = []
        self._header_written = False
        self._closed = False
        stream.write(_PREAMBLE.pack(INDEXED_EXTRACTION_GEOMETRY_SIGNATURE, INDEXED_EXTRACTION_GEOMETRY_FORMAT_VERSION))

    def write_header(self, header: ExtractionGeometry):
        """
        :param header: an extraction geometry without net shapes and terminal regions
        """
        if self._header_written:
            raise ValueError('the header is written already')
        self._digest.update(self._write_record(header.SerializeToString(deterministic=True), 'the header')[1])
        self._header_written = True

    def write_chunk(self, chunk: ExtractionGeometryChunk):
        self._write_chunk(chunk, _bounds_of_chunk(chunk))

    def _write_chunk(self, chunk: ExtractionGeometryChunk, bounds: Optional[GridBox]):
        """
        :param bounds: of the points of its polygons
        """
        if not self._header_written or self._closed:
            raise ValueError('chunks follow the header, before closing')
        from kpex_protobuf.kpex.layout.indexed_extraction_geometry_pb2 import ExtractionGeometryIndex
        data = chunk.SerializeToString(deterministic=True)
        offset, _ = self._write_record(data, f'a chunk of layer {chunk.layer_id}')
        entry = ExtractionGeometryIndex.Chunk(offset=offset, length=len(data), sha256=hashlib.sha256(data).hexdigest(),
                                              layer_id=chunk.layer_id,
                                              net_ids=[net_shapes.net_id for net_shapes in chunk.net_shapes])
        for region in chunk.terminal_regions:
            entry.terminals.add(device_id=region.device_id, terminal_index=region.terminal_index)
        if bounds is not None:
            _set_box(entry.bounds, bounds)
        self._entries.append(entry)

    def close(self):
        """Write the index and the trailer"""
        if not self._header_written or self._closed:
            raise ValueError('the writer closes once, after the header')
        from kpex_protobuf.kpex.layout.indexed_extraction_geometry_pb2 import (
            ExtractionGeometryIndex, ExtractionGeometryTrailer,
        )
        index_offset = self._stream.tell()
        part = ExtractionGeometryIndex()
        part_bytes = 0
        for entry in self._entries:
            entry_bytes = _field_bytes(entry.ByteSize())
            if part.chunks and part_bytes + entry_bytes > self._index_part_bytes:
                self._write_index_part(part)
                part, part_bytes = ExtractionGeometryIndex(), 0
            part.chunks.append(entry)
            part_bytes += entry_bytes
        if part.chunks:
            self._write_index_part(part)
        trailer = ExtractionGeometryTrailer(index_offset=index_offset, index_length=self._stream.tell() - index_offset,
                                            sha256=self._digest.hexdigest())
        self._stream.write(trailer.SerializeToString(deterministic=True) + INDEXED_EXTRACTION_GEOMETRY_SIGNATURE)
        self._closed = True

    def _write_index_part(self, part: ExtractionGeometryIndex):
        self._digest.update(self._write_record(part.SerializeToString(deterministic=True), 'a part of the index')[1])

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


@dataclass(frozen=True)
class _ChunkEntry:
    offset: int
    length: int
    sha256: str
    layer_id: int
    bounds: Optional[GridBox]
    net_ids: Tuple[int, ...]
    terminals: Tuple[Terminal, ...]


class IndexedExtractionGeometryReader:
    """
    An indexed extraction geometry, open for reading. Reads are independent of each other,
    so that threads may share a reader
    """

    def __init__(self, path: Path, snapshot: ExtractionConnectivity, snapshot_sha256: str):
        """
        :param snapshot: the connectivity snapshot whose IDs the geometry refers to, valid
                         (see validate_connectivity_snapshot)
        :param snapshot_sha256: the digest of the bytes of the snapshot, which the geometry must name
        :raise ArtifactError: for a file that is unreadable, or whose header or index violate their contract
                              or don't fit the snapshot
        """
        self.path = path
        top_circuit = snapshot_top_circuit(snapshot)
        self._net_ids: FrozenSet[int] = frozenset(net.id for net in top_circuit.nets)
        # NOTE: copies, which the caller's changes of the snapshot leave as checked
        self._terminal_net_ids: Dict[int, Tuple[int, ...]] = {device.id: tuple(device.terminal_net_ids)
                                                              for device in top_circuit.devices}
        try:
            self._file = _RandomAccessFile(path)
        except OSError as exc:
            raise ArtifactError(f"Cannot read indexed extraction geometry '{path}': {exc}") from exc
        try:
            self.header, self._entries = self._read_header_and_index(snapshot, snapshot_sha256)
        except BaseException:
            self._file.close()
            raise
        self._entries_by_layer: Dict[int, List[int]] = defaultdict(list)
        self._entries_by_net: Dict[int, List[int]] = defaultdict(list)
        for position, entry in enumerate(self._entries):
            self._entries_by_layer[entry.layer_id].append(position)
            nets = set(entry.net_ids)
            nets.update(self._terminal_net(terminal) for terminal in entry.terminals)
            for net_id in nets:
                self._entries_by_net[net_id].append(position)

    def __enter__(self) -> IndexedExtractionGeometryReader:
        return self

    def __exit__(self, *exc_info):
        self.close()

    def close(self):
        self._file.close()

    @property
    def chunk_count(self) -> int:
        return len(self._entries)

    def layer_ids_of_net(self, net_id: int) -> List[int]:
        """
        :return: the layers on which the net has shapes or terminal regions, in the order of the header
        """
        self._check_selection(GeometrySelection(net_ids=frozenset((net_id,))))
        layers = {self._entries[position].layer_id for position in self._entries_by_net.get(net_id, ())}
        return [layer.id for layer in self.header.layers if layer.id in layers]

    def net_ids_of_layer(self, layer_id: int) -> List[int]:
        """
        :return: the nets with shapes or terminal regions on the layer, in the order of the file
        """
        self._check_selection(GeometrySelection(layer_ids=frozenset((layer_id,))))
        net_ids: Dict[int, None] = {}
        for position in self._entries_by_layer.get(layer_id, ()):
            entry = self._entries[position]
            net_ids.update(dict.fromkeys(entry.net_ids))
            net_ids.update(dict.fromkeys(self._terminal_net(terminal) for terminal in entry.terminals))
        return list(net_ids)

    def chunks(self, selection: GeometrySelection = GeometrySelection()) -> Iterator[ExtractionGeometryChunk]:
        """
        :return: the selected shapes of each chunk that has some, in the order of the file,
                 without reading the chunks that the index rules out
        :raise ValueError: for a selection of a net that the top circuit of the snapshot lacks,
                           of a layer that the geometry lacks, or with an inverted window
        :raise ArtifactError: for a chunk that is unreadable or differs from its index entry
        """
        self._check_selection(selection)
        for position in self._selected_entries(selection):
            chunk = self._read_chunk(self._entries[position])
            selected = self._selected_shapes(chunk, selection)
            if selected is not None:
                yield selected

    def read(self, selection: GeometrySelection = GeometrySelection()) -> ExtractionGeometry:
        """
        :return: the header with the selected shapes, the net shapes of a net on a layer joined in the order
                 of the file, the terminal regions in the order of the file; all shapes by default
        :raise ValueError: see chunks
        :raise ArtifactError: see chunks
        """
        from kpex_protobuf.kpex.layout.extraction_geometry_pb2 import ExtractionGeometry
        geometry = ExtractionGeometry()
        geometry.CopyFrom(self.header)
        layers = {layer.id: layer for layer in geometry.layers}
        net_shapes: Dict[Tuple[int, int], ExtractionGeometry.NetShapes] = {}
        for chunk in self.chunks(selection):
            layer = layers[chunk.layer_id]
            for shapes in chunk.net_shapes:
                key = (chunk.layer_id, shapes.net_id)
                joined = net_shapes.get(key)
                if joined is None:
                    joined = net_shapes[key] = layer.net_shapes.add(net_id=shapes.net_id)
                joined.polygons.extend(shapes.polygons)
            geometry.terminal_regions.extend(chunk.terminal_regions)
        return geometry

    def _check_selection(self, selection: GeometrySelection):
        if selection.net_ids is not None:
            unknown = sorted(selection.net_ids - self._net_ids)
            if unknown:
                raise ValueError(f'the top circuit of the connectivity snapshot has no nets {unknown}')
        if selection.layer_ids is not None:
            layer_ids = {layer.id for layer in self.header.layers}
            unknown = sorted(selection.layer_ids - layer_ids)
            if unknown:
                valid = ', '.join(f"{layer.id} ('{layer.lvs_layer_name}')" for layer in self.header.layers)
                raise ValueError(f'the geometry has no layers {unknown}, valid are: {valid}')
        window = selection.window
        if window is not None and (window.lower_left[0] > window.upper_right[0] or
                                   window.lower_left[1] > window.upper_right[1]):
            raise ValueError(f'the window is inverted: lower left {window.lower_left}, '
                             f'upper right {window.upper_right}')

    def _selected_entries(self, selection: GeometrySelection) -> List[int]:
        positions: Optional[Set[int]] = None
        if selection.layer_ids is not None:
            positions = {position for layer_id in selection.layer_ids
                         for position in self._entries_by_layer.get(layer_id, ())}
        if selection.net_ids is not None:
            of_nets = {position for net_id in selection.net_ids for position in self._entries_by_net.get(net_id, ())}
            positions = of_nets if positions is None else positions & of_nets
        selected = range(len(self._entries)) if positions is None else sorted(positions)
        window = selection.window
        if window is None:
            return list(selected)
        return [position for position in selected
                if self._entries[position].bounds is not None and _touch(self._entries[position].bounds, window)]

    def _selected_shapes(self, chunk: ExtractionGeometryChunk,
                         selection: GeometrySelection) -> Optional[ExtractionGeometryChunk]:
        """
        :return: the chunk, or its selected shapes, None if it has none
        """
        if selection.net_ids is None and selection.window is None:
            return chunk
        from kpex_protobuf.kpex.layout.indexed_extraction_geometry_pb2 import ExtractionGeometryChunk
        selected = ExtractionGeometryChunk(layer_id=chunk.layer_id)
        for shapes in chunk.net_shapes:
            if selection.net_ids is not None and shapes.net_id not in selection.net_ids:
                continue
            if selection.window is None:
                selected.net_shapes.append(shapes)
                continue
            polygons = [polygon for polygon in shapes.polygons
                        if _touch(_bounds_of_polygon(polygon), selection.window)]
            if polygons:
                selected.net_shapes.add(net_id=shapes.net_id, polygons=polygons)
        for region in chunk.terminal_regions:
            if selection.net_ids is not None and \
                    self._terminal_net((region.device_id, region.terminal_index)) not in selection.net_ids:
                continue
            if selection.window is not None:
                bounds = _bounds_of_polygons(region.polygons)
                if bounds is None or not _touch(bounds, selection.window):
                    continue
            selected.terminal_regions.append(region)
        if not selected.net_shapes and not selected.terminal_regions:
            return None
        return selected

    def _terminal_net(self, terminal: Terminal) -> int:
        device_id, terminal_index = terminal
        return self._terminal_net_ids[device_id][terminal_index]

    def _error(self, problem: str) -> ArtifactError:
        return ArtifactError(f"Invalid indexed extraction geometry '{self.path}': {problem}")

    def _read_header_and_index(self, snapshot: ExtractionConnectivity,
                               snapshot_sha256: str) -> Tuple[ExtractionGeometry, List[_ChunkEntry]]:
        from kpex_protobuf.kpex.layout.extraction_geometry_pb2 import ExtractionGeometry
        from kpex_protobuf.kpex.layout.indexed_extraction_geometry_pb2 import (
            ExtractionGeometryIndex, ExtractionGeometryTrailer,
        )
        size = self._file.size
        if size < _PREAMBLE.size:
            raise self._error(f'it has {size} bytes, fewer than the {_PREAMBLE.size} of its preamble')
        signature, version = _PREAMBLE.unpack(self._read(0, _PREAMBLE.size, 'the preamble'))
        if signature != INDEXED_EXTRACTION_GEOMETRY_SIGNATURE:
            raise self._error(f'its preamble has the signature {signature!r}, '
                              f'not {INDEXED_EXTRACTION_GEOMETRY_SIGNATURE!r}')
        if version != INDEXED_EXTRACTION_GEOMETRY_FORMAT_VERSION:
            raise self._error(f'its preamble has the unsupported format version {version}, '
                              f'supported: {INDEXED_EXTRACTION_GEOMETRY_FORMAT_VERSION}')
        trailer_bytes = _trailer_bytes()
        end_bytes = trailer_bytes + len(INDEXED_EXTRACTION_GEOMETRY_SIGNATURE)
        if size < _PREAMBLE.size + end_bytes:
            raise self._error(f'it has {size} bytes, fewer than the {_PREAMBLE.size + end_bytes} '
                              f'of its preamble, trailer and closing signature')
        trailer_offset = size - end_bytes
        end = self._read(trailer_offset, end_bytes, 'the trailer')
        if end[trailer_bytes:] != INDEXED_EXTRACTION_GEOMETRY_SIGNATURE:
            raise self._error(f'it ends with {end[trailer_bytes:]!r}, not with the signature '
                              f'{INDEXED_EXTRACTION_GEOMETRY_SIGNATURE!r}: it is truncated or no indexed geometry')
        trailer = self._parse(ExtractionGeometryTrailer(), end[:trailer_bytes], 'the trailer')
        for field in trailer.DESCRIPTOR.fields:
            if not trailer.HasField(field.name):
                raise self._error(f'its trailer lacks {field.name}')
        if not is_sha256_digest(trailer.sha256):
            raise self._error(f"its trailer has no SHA256 digest: '{trailer.sha256}'")
        index_offset = trailer.index_offset
        if index_offset + trailer.index_length != trailer_offset:
            raise self._error(f'its trailer locates the index at {index_offset}, {trailer.index_length} bytes long, '
                              f'which does not end at the trailer at {trailer_offset}')

        header_offset, header_record = self._read_record(_HEADER_OFFSET, index_offset, 'the header')
        computed = hashlib.sha256(header_record)
        # The messages of the parts of the index by their offset, parsed once their digest is checked
        parts: List[Tuple[int, bytes]] = []
        position = index_offset
        while position < trailer_offset:
            message_offset, record = self._read_record(position, trailer_offset, 'a part of the index')
            computed.update(record)
            parts.append((position, record[message_offset - position:]))
            position += len(record)
        if computed.hexdigest() != trailer.sha256:
            raise self._error('its header or index differs from the digest of its trailer')

        header = self._parse(ExtractionGeometry(), header_record[header_offset - _HEADER_OFFSET:], 'the header')
        entries_messages: List[ExtractionGeometryIndex.Chunk] = []
        for position, message in parts:
            entries_messages.extend(self._parse(ExtractionGeometryIndex(), message,
                                                f'the part of the index at {position}').chunks)
        data_start = _HEADER_OFFSET + len(header_record)
        if any(layer.net_shapes for layer in header.layers) or header.terminal_regions:
            raise self._error('its header has shapes, which are in its chunks only')
        try:
            validate_extraction_geometry(header, snapshot, snapshot_sha256)
        except ValueError as exc:
            raise self._error(f'its header: {exc}') from exc
        return header, self._checked_entries(header, entries_messages, data_start, index_offset)

    def _checked_entries(self, header: ExtractionGeometry, messages: Iterable[ExtractionGeometryIndex.Chunk],
                         data_start: int, data_end: int) -> List[_ChunkEntry]:
        layer_ids = {layer.id for layer in header.layers}
        entries: List[_ChunkEntry] = []
        terminals_seen: Dict[Tuple[int, int, int], int] = {}
        end = data_start
        for message in messages:
            what = f'the chunk at {message.offset}'
            if not 0 < message.length <= MAX_RECORD_MESSAGE_BYTES:
                raise self._error(f'{what} has the length {message.length}, not within 1 to '
                                  f'{MAX_RECORD_MESSAGE_BYTES} bytes')
            record_start = message.offset - _varint_size(message.length)
            if record_start < end or message.offset + message.length > data_end:
                raise self._error(f'{what}, {message.length} bytes long, is not after the previous record '
                                  f'(ending at {end}) and before the index (at {data_end})')
            end = message.offset + message.length
            if not is_sha256_digest(message.sha256):
                raise self._error(f"the digest of {what} is no SHA256 digest: '{message.sha256}'")
            if message.layer_id not in layer_ids:
                raise self._error(f'{what} is on layer {message.layer_id}, which the header lacks')
            if not message.net_ids and not message.terminals:
                raise self._error(f'{what} has neither net shapes nor terminal regions')
            if len(set(message.net_ids)) != len(message.net_ids):
                raise self._error(f'{what} has the shapes of a net more than once')
            for net_id in message.net_ids:
                if net_id not in self._net_ids:
                    raise self._error(f'{what} has shapes of net {net_id}, which the top circuit of the snapshot lacks')
            for terminal in message.terminals:
                self._check_terminal(terminal.device_id, terminal.terminal_index, what)
                key = (terminal.device_id, terminal.terminal_index, message.layer_id)
                if key in terminals_seen:
                    raise self._error(f'the region of terminal {terminal.terminal_index} '
                                      f'of device {terminal.device_id} '
                                      f'on layer {message.layer_id} is in the chunks at {terminals_seen[key]} '
                                      f'and {message.offset}')
                terminals_seen[key] = message.offset
            bounds = None
            if message.HasField('bounds'):
                bounds = _grid_box(message.bounds)
                if bounds.lower_left[0] > bounds.upper_right[0] or bounds.lower_left[1] > bounds.upper_right[1]:
                    raise self._error(f'the bounds of {what} are inverted: {bounds}')
            entries.append(_ChunkEntry(offset=message.offset, length=message.length, sha256=message.sha256,
                                       layer_id=message.layer_id, bounds=bounds, net_ids=tuple(message.net_ids),
                                       terminals=tuple((t.device_id, t.terminal_index) for t in message.terminals)))
        return entries

    def _check_terminal(self, device_id: int, terminal_index: int, what: str):
        terminal_nets = self._terminal_net_ids.get(device_id)
        if terminal_nets is None:
            raise self._error(f'{what} has a region of device {device_id}, which the top circuit of the snapshot lacks')
        if terminal_index >= len(terminal_nets):
            raise self._error(f'{what} has a region of terminal {terminal_index} of device {device_id}, '
                              f'which has {len(terminal_nets)} terminals')
        if terminal_nets[terminal_index] == 0:
            raise self._error(f'{what} has a region of terminal {terminal_index} of device {device_id}, '
                              f'which is unconnected')

    def _read_chunk(self, entry: _ChunkEntry) -> ExtractionGeometryChunk:
        from kpex_protobuf.kpex.layout.indexed_extraction_geometry_pb2 import ExtractionGeometryChunk
        what = f'the chunk at {entry.offset}'
        prefix = _varint(entry.length)
        record = self._read(entry.offset - len(prefix), len(prefix) + entry.length, what)
        if record[:len(prefix)] != prefix:
            raise self._error(f'{what} is not preceded by its length {entry.length}')
        data = record[len(prefix):]
        if hashlib.sha256(data).hexdigest() != entry.sha256:
            raise self._error(f'{what} differs from its digest')
        chunk = self._parse(ExtractionGeometryChunk(), data, what)
        if chunk.layer_id != entry.layer_id:
            raise self._error(f'{what} is on layer {chunk.layer_id}, its index entry on {entry.layer_id}')
        net_ids = tuple(shapes.net_id for shapes in chunk.net_shapes)
        if net_ids != entry.net_ids:
            raise self._error(f'{what} has the shapes of nets {list(net_ids)}, '
                              f'its index entry of {list(entry.net_ids)}')
        terminals = tuple((region.device_id, region.terminal_index) for region in chunk.terminal_regions)
        if terminals != entry.terminals:
            raise self._error(f'{what} has the regions of terminals {list(terminals)}, '
                              f'its index entry of {list(entry.terminals)}')
        try:
            for shapes in chunk.net_shapes:
                check_polygons(shapes.polygons, f'net {shapes.net_id} on layer {chunk.layer_id}')
            for region in chunk.terminal_regions:
                where = f'terminal {region.terminal_index} of device {region.device_id}'
                if region.layer_id != chunk.layer_id:
                    raise ValueError(f'the region of {where} is on layer {region.layer_id}, '
                                     f'not on that of its chunk, {chunk.layer_id}')
                check_polygons(region.polygons, f'{where} on layer {region.layer_id}')
        except ValueError as exc:
            raise self._error(f'{what}: {exc}') from exc
        bounds = _bounds_of_chunk(chunk)
        if bounds != entry.bounds:
            raise self._error(f'{what} has the bounds {bounds}, its index entry {entry.bounds}')
        return chunk

    def _read_record(self, offset: int, end: int, what: str) -> Tuple[int, bytes]:
        """
        :param end: of the bytes in which the record must lie
        :return: the offset of its message, and the record
        """
        if offset >= end:
            raise self._error(f'{what} at {offset} lies beyond the end of its part of the file at {end}')
        prefix = self._read(offset, min(_MAX_PREFIX_BYTES, end - offset), what)
        length, prefix_length = _decode_varint(prefix)
        if prefix_length == 0 or prefix[:prefix_length] != _varint(length):
            raise self._error(f'{what} at {offset} does not start with its length')
        if length > MAX_RECORD_MESSAGE_BYTES or offset + prefix_length + length > end:
            raise self._error(f'{what} at {offset} has the length {length}, which exceeds '
                              f'{min(MAX_RECORD_MESSAGE_BYTES, end - offset - prefix_length)} bytes')
        return offset + prefix_length, prefix[:prefix_length] + self._read(offset + prefix_length, length, what)

    def _read(self, offset: int, length: int, what: str) -> bytes:
        try:
            data = self._file.read(offset, length)
        except OSError as exc:
            raise ArtifactError(f"Cannot read indexed extraction geometry '{self.path}': {exc}") from exc
        if len(data) != length:
            raise self._error(f'it is truncated: {what} at {offset} has {len(data)} of {length} bytes')
        return data

    def _parse(self, message: MessageType, data: bytes, what: str) -> MessageType:
        try:
            message.ParseFromString(data)
        except (DecodeError, RecursionError) as exc:
            raise self._error(f'{what} cannot be parsed: {exc}') from exc
        unknown = unknown_field_count(message)
        if unknown:
            raise self._error(f'{what} has {unknown} fields unknown to {message.DESCRIPTOR.full_name}')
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


def _header_of(geometry: ExtractionGeometry) -> ExtractionGeometry:
    """
    :return: the geometry without its shapes
    """
    from kpex_protobuf.kpex.layout.extraction_geometry_pb2 import ExtractionGeometry
    header = ExtractionGeometry(schema_version=geometry.schema_version,
                                kpex_version=geometry.kpex_version,
                                connectivity_snapshot_sha256=geometry.connectivity_snapshot_sha256,
                                database_unit_um=geometry.database_unit_um,
                                device_modeling=geometry.device_modeling)
    if geometry.HasField('layout_bounds'):
        header.layout_bounds.CopyFrom(geometry.layout_bounds)
    for layer in geometry.layers:
        header.layers.add(id=layer.id, lvs_layer_name=layer.lvs_layer_name)
    return header


def _trailer_bytes() -> int:
    """
    :return: the size of the trailer, the same in every file, as its fields have fixed sizes and are always present
    """
    from kpex_protobuf.kpex.layout.indexed_extraction_geometry_pb2 import ExtractionGeometryTrailer
    return ExtractionGeometryTrailer(index_offset=0, index_length=0, sha256='0' * 64).ByteSize()


class _Unit(NamedTuple):
    """What a chunk has whole: a terminal region, or the polygons of a net, which may continue in the next chunk"""
    key: int
    order: int
    net_id: int
    polygons: Sequence[Tuple[Optional[GridBox], Polygon2D]]  # each with its bounds
    region: Optional[ExtractionGeometry.TerminalRegion]
    region_bounds: Optional[GridBox]


def _chunks_of_layer(layer: ExtractionGeometry.Layer,
                     regions: Sequence[ExtractionGeometry.TerminalRegion],
                     chunk_bytes: int,
                     origin: Tuple[int, int]) -> Iterator[Tuple[ExtractionGeometryChunk, Optional[GridBox]]]:
    """
    :param regions: the terminal regions on the layer
    :param origin: of the Z-order curve along which nets, their polygons and terminal regions follow each other,
                   so that a chunk covers a compact area
    :return: the chunks, each with the bounds of its polygons
    """
    units: List[_Unit] = []
    for shapes in layer.net_shapes:
        polygons = sorted(((_bounds_of_polygon(polygon), polygon) for polygon in shapes.polygons),
                          key=lambda bounded: _morton_key(bounded[0], origin))
        bounds = _union(bounds for bounds, _ in polygons)
        units.append(_Unit(_morton_key(bounds, origin), len(units), shapes.net_id, polygons, None, None))
    for region in regions:
        bounds = _bounds_of_polygons(region.polygons)
        units.append(_Unit(_morton_key(bounds, origin), len(units), 0, (), region, bounds))
    units.sort(key=lambda unit: (unit.key, unit.order))

    builder = _ChunkBuilder(layer.id, chunk_bytes)
    for unit in units:
        if unit.region is not None:
            yield from builder.add_terminal_region(unit.region, unit.region_bounds)
        elif not unit.polygons:
            yield from builder.add_net(unit.net_id, None, None)
        else:
            for bounds, polygon in unit.polygons:
                yield from builder.add_net(unit.net_id, polygon, bounds)
    if not builder.empty:
        yield builder.chunk, builder.bounds


class _ChunkBuilder:
    """
    Fills chunks of a layer up to a size, with the exact size of the message, as protobuf encodes it
    """

    def __init__(self, layer_id: int, chunk_bytes: int):
        self._layer_id = layer_id
        self._chunk_bytes = chunk_bytes
        self._start()

    def _start(self):
        from kpex_protobuf.kpex.layout.indexed_extraction_geometry_pb2 import ExtractionGeometryChunk
        self.chunk = ExtractionGeometryChunk(layer_id=self._layer_id)
        self.bounds: Optional[GridBox] = None  # of the points of its polygons
        self.empty = True
        # Of the fields but the net shapes being filled
        self._closed_bytes = 1 + _varint_size(self._layer_id)
        self._open_net_id: Optional[int] = None
        self._open_bytes = 0  # of the message of the net shapes being filled

    def _size_with(self, closed_bytes: int, open_bytes: Optional[int]) -> int:
        return closed_bytes + (0 if open_bytes is None else _field_bytes(open_bytes))

    def _flush_if_over(self, size: int) -> Iterator[Tuple[ExtractionGeometryChunk, Optional[GridBox]]]:
        if not self.empty and size > self._chunk_bytes:
            yield self.chunk, self.bounds
            self._start()

    def add_net(self, net_id: int, polygon: Optional[Polygon2D],
                bounds: Optional[GridBox]) -> Iterator[Tuple[ExtractionGeometryChunk, Optional[GridBox]]]:
        """
        :param polygon: None for net shapes without polygons
        :param bounds: of the polygon
        """
        polygon_bytes = 0 if polygon is None else _field_bytes(polygon.ByteSize())
        if self._open_net_id == net_id:
            size = self._size_with(self._closed_bytes, self._open_bytes + polygon_bytes)
        else:
            size = self._size_with(self._closed_bytes + self._open_field_bytes(),
                                   _net_id_bytes(net_id) + polygon_bytes)
        yield from self._flush_if_over(size)
        if self._open_net_id != net_id:
            self._closed_bytes += self._open_field_bytes()
            self._open_net_id = net_id
            self._open_bytes = _net_id_bytes(net_id)
            self.chunk.net_shapes.add(net_id=net_id)
        if polygon is not None:
            self.chunk.net_shapes[-1].polygons.append(polygon)
            self._open_bytes += polygon_bytes
        self._add_bounds(bounds)
        self.empty = False

    def add_terminal_region(self, region: ExtractionGeometry.TerminalRegion, bounds: Optional[GridBox]) \
            -> Iterator[Tuple[ExtractionGeometryChunk, Optional[GridBox]]]:
        """
        :param bounds: of the region's polygons
        """
        region_bytes = _field_bytes(region.ByteSize())
        yield from self._flush_if_over(self._closed_bytes + self._open_field_bytes() + region_bytes)
        self._closed_bytes += self._open_field_bytes() + region_bytes
        self._open_net_id, self._open_bytes = None, 0
        self.chunk.terminal_regions.append(region)
        self._add_bounds(bounds)
        self.empty = False

    def _add_bounds(self, bounds: Optional[GridBox]):
        if bounds is None:
            return
        if self.bounds is None:
            self.bounds = bounds
            return
        (x1, y1), (x2, y2) = self.bounds
        (a1, b1), (a2, b2) = bounds
        if a1 < x1 or b1 < y1 or a2 > x2 or b2 > y2:
            self.bounds = GridBox((min(x1, a1), min(y1, b1)), (max(x2, a2), max(y2, b2)))

    def _open_field_bytes(self) -> int:
        return 0 if self._open_net_id is None else _field_bytes(self._open_bytes)


def _net_id_bytes(net_id: int) -> int:
    return 1 + _varint_size(net_id) if net_id else 0


def _field_bytes(length: int) -> int:
    """
    :return: the encoded size of a length-delimited field of a number below 16 whose content has the length
    """
    return 1 + _varint_size(length) + length


def _varint(value: int) -> bytes:
    encoded = bytearray()
    while value > 0x7F:
        encoded.append((value & 0x7F) | 0x80)
        value >>= 7
    encoded.append(value)
    return bytes(encoded)


def _varint_size(value: int) -> int:
    return max(1, (value.bit_length() + 6) // 7)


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


def _bounds_of_polygon(polygon: Polygon2D) -> Optional[GridBox]:
    xs = [point.x for point in polygon.outer.points]
    ys = [point.y for point in polygon.outer.points]
    for hole in polygon.holes:
        xs.extend([point.x for point in hole.points])
        ys.extend([point.y for point in hole.points])
    if not xs:
        return None
    return GridBox((min(xs), min(ys)), (max(xs), max(ys)))


def _union(boxes: Iterable[Optional[GridBox]]) -> Optional[GridBox]:
    """
    :return: the bounds of the boxes, None for none
    """
    present = [box for box in boxes if box is not None]
    if not present:
        return None
    if len(present) == 1:
        return present[0]
    return GridBox((min(box.lower_left[0] for box in present), min(box.lower_left[1] for box in present)),
                   (max(box.upper_right[0] for box in present), max(box.upper_right[1] for box in present)))


def _bounds_of_polygons(polygons: Iterable[Polygon2D]) -> Optional[GridBox]:
    return _union(_bounds_of_polygon(polygon) for polygon in polygons)


def _bounds_of_chunk(chunk: ExtractionGeometryChunk) -> Optional[GridBox]:
    return _union(_bounds_of_polygon(polygon)
                  for shapes in (*chunk.net_shapes, *chunk.terminal_regions) for polygon in shapes.polygons)


def _touch(first: GridBox, second: GridBox) -> bool:
    return first.lower_left[0] <= second.upper_right[0] and second.lower_left[0] <= first.upper_right[0] and \
        first.lower_left[1] <= second.upper_right[1] and second.lower_left[1] <= first.upper_right[1]


def _grid_box(message: Box2D) -> GridBox:
    return GridBox((message.lower_left.x, message.lower_left.y), (message.upper_right.x, message.upper_right.y))


def _set_box(message: Box2D, box: GridBox):
    message.lower_left.x, message.lower_left.y = box.lower_left
    message.upper_right.x, message.upper_right.y = box.upper_right


def _morton_key(bounds: Optional[GridBox], origin: Tuple[int, int]) -> int:
    """
    :return: the position of the centre of the bounds along a Z-order curve, 0 without bounds
    """
    if bounds is None:
        return 0
    x = (bounds.lower_left[0] + bounds.upper_right[0]) // 2 - origin[0]
    y = (bounds.lower_left[1] + bounds.upper_right[1]) // 2 - origin[1]
    return _spread(min(max(x, 0), _MORTON_COORDINATE_MAX)) | (_spread(min(max(y, 0), _MORTON_COORDINATE_MAX)) << 1)


def _spread(value: int) -> int:
    """
    :return: the 32 bits of the value at the even bit positions
    """
    value = (value | (value << 16)) & 0x0000FFFF0000FFFF
    value = (value | (value << 8)) & 0x00FF00FF00FF00FF
    value = (value | (value << 4)) & 0x0F0F0F0F0F0F0F0F
    value = (value | (value << 2)) & 0x3333333333333333
    value = (value | (value << 1)) & 0x5555555555555555
    return value
