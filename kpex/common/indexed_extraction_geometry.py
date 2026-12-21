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
Write and read an extraction geometry as an indexed file (see protos/kpex/layout/indexed_extraction_geometry.proto
and kpex.common.indexed_file), from which a reader takes the shapes of some nets, layers or an area without reading
the others.

The writer takes the geometry a layer at a time, as its producer has it, and checks it against its contract and the
connectivity snapshot as it writes it. The reader checks the header and the index when it opens the file, and each
chunk when it reads it, without KLayout. Values are never repaired.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import AbstractSet, BinaryIO, Callable, Dict, Final, FrozenSet, Generic, Iterable, Iterator, List, \
    NamedTuple, Optional, Sequence, Set, Tuple, TypeVar, TYPE_CHECKING

from google.protobuf.unknown_fields import UnknownFieldSet

from ..util.protobuf_fields import varint_size
from .artifacts import ArtifactError, write_file_artifact
from .connectivity_snapshot import snapshot_top_circuit
from .extraction_geometry import ExtractionGeometryChecker, check_polygons, validate_extraction_geometry
from .indexed_file import IndexedFileKind, IndexedFileReader, IndexedFileWriter, RecordReference
from .planar_geometry import GridBox

if TYPE_CHECKING:
    from kpex_protobuf.kpex.connectivity.connectivity_snapshot_pb2 import ExtractionConnectivity
    from kpex_protobuf.kpex.geometry.planar_shapes_pb2 import Box2D, Polygon2D
    from kpex_protobuf.kpex.layout.extraction_geometry_pb2 import ExtractionGeometry
    from kpex_protobuf.kpex.layout.indexed_extraction_geometry_pb2 import (
        ExtractionGeometryChunk, ExtractionGeometryChunkIndexEntry,
    )
    from kpex_protobuf.kpex.result.artifact_pb2 import ArtifactReference

# The size that the writer aims at for a chunk
DEFAULT_CHUNK_BYTES: Final[int] = 64 << 10

# Of the order of the units of a chunk along a Z-order curve: coordinates relative to the layout bounds, clipped
_MORTON_COORDINATE_MAX: Final[int] = 2 ** 32 - 1

Terminal = Tuple[int, int]  # device ID, terminal index
_Shapes = TypeVar('_Shapes')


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


class LayerShapes(NamedTuple):
    """
    The shapes on a layer of an extraction geometry, which write_indexed_extraction_geometry_layers takes
    a layer at a time
    """
    layer_id: int  # of the layers of the header
    net_shapes: Sequence[ExtractionGeometry.NetShapes]  # at most one per net
    terminal_regions: Sequence[ExtractionGeometry.TerminalRegion]  # on the layer


def write_indexed_extraction_geometry(path: Path,
                                      root: Path,
                                      geometry: ExtractionGeometry,
                                      snapshot: ExtractionConnectivity,
                                      snapshot_sha256: str,
                                      *,
                                      chunk_bytes: int = DEFAULT_CHUNK_BYTES) -> ArtifactReference:
    """
    Writes an extraction geometry that is in memory as one message (see write_indexed_extraction_geometry_layers)

    :raise ArtifactError: for a geometry with fields unknown to its schema, which the reader would reject or the
                          header and chunks would lose, or that validate_extraction_geometry rejects,
                          which is not written, or a file that cannot be written
    """
    # NOTE: the header rebuilds these messages, which would lose their own unknown fields; those of the messages
    #       within them, which the chunks copy, the writer rejects as the reader would
    for message, what in ((geometry, 'it has'), *((layer, f'layer {layer.id} has') for layer in geometry.layers)):
        unknown = len(UnknownFieldSet(message))
        if unknown:
            raise ArtifactError(f"Invalid extraction geometry for '{path}': {what} {unknown} fields unknown to "
                                f"{message.DESCRIPTOR.full_name}")
    regions_by_layer: Dict[int, List[ExtractionGeometry.TerminalRegion]] = defaultdict(list)
    for region in geometry.terminal_regions:
        regions_by_layer[region.layer_id].append(region)
    layers = [LayerShapes(layer.id, layer.net_shapes, regions_by_layer.pop(layer.id, ())) for layer in geometry.layers]
    # NOTE: the regions on layers that the geometry lacks, which the writer rejects
    layers.extend(LayerShapes(layer_id, (), regions) for layer_id, regions in regions_by_layer.items())
    return write_indexed_extraction_geometry_layers(path, root, _header_of(geometry), layers, snapshot,
                                                    snapshot_sha256, chunk_bytes=chunk_bytes)


def write_indexed_extraction_geometry_layers(path: Path,
                                             root: Path,
                                             header: ExtractionGeometry,
                                             layers: Iterable[LayerShapes],
                                             snapshot: ExtractionConnectivity,
                                             snapshot_sha256: str,
                                             *,
                                             chunk_bytes: int = DEFAULT_CHUNK_BYTES) -> ArtifactReference:
    """
    Writes an extraction geometry a layer at a time, as its producer has it, so that only one layer of it needs to
    be in memory, and checks it against its contract as validate_extraction_geometry does

    :param path: of the file, below the directory root of the result that refers to it;
                 an earlier file there is replaced, once the whole geometry is written
    :param header: the metadata and layers of the geometry, without their shapes
    :param layers: the shapes of the layers of the header, each once at most, taken one after another;
                   a layer without any may be left out. The writer keeps a layer no longer once written,
                   before it takes the next
    :param snapshot: the connectivity snapshot whose IDs the geometry refers to, valid
    :param snapshot_sha256: the digest of the bytes of the snapshot
    :param chunk_bytes: the size of a chunk's message that the writer aims at: a polygon or a terminal region
                        that doesn't fit gets a chunk of its own
    :return: the reference to the file, for its result, with the digest of the bytes written
    :raise ArtifactError: for a geometry that validate_extraction_geometry rejects, or with fields unknown to its
                          schema, which the reader would reject or the chunks would lose, of which nothing is
                          written, or a file that cannot be written
    """
    if chunk_bytes <= 0:
        raise ValueError(f'the chunk size is not positive: {chunk_bytes} bytes')
    if any(layer.net_shapes for layer in header.layers) or header.terminal_regions:
        raise ValueError('the header has shapes, which belong to the layers')

    def invalid(problem: str) -> ArtifactError:
        return ArtifactError(f"Invalid extraction geometry for '{path}': {problem}")

    try:
        checker = ExtractionGeometryChecker(header, snapshot, snapshot_sha256)
    except ValueError as exc:
        raise invalid(str(exc)) from exc
    layer_ids = {layer.id for layer in header.layers}
    written: Set[int] = set()

    def checked(layer: LayerShapes) -> Tuple[List[_Bounded[ExtractionGeometry.NetShapes]],
                                             List[_Bounded[ExtractionGeometry.TerminalRegion]]]:
        """
        :return: the net shapes and the terminal regions of the layer, each with the bounds of its polygons
        :raise ValueError: for shapes that the geometry must not have
        """
        regions = [_Bounded(region, checker.check_terminal_region(region)) for region in layer.terminal_regions]
        for region, _ in regions:
            if region.layer_id != layer.layer_id:
                raise ValueError(f'the region of terminal {region.terminal_index} of device {region.device_id} '
                                 f'is on layer {region.layer_id}, not on that of its shapes, {layer.layer_id}')
        if layer.layer_id not in layer_ids:
            raise ValueError(f'shapes are on layer {layer.layer_id}, which the geometry lacks')
        if layer.layer_id in written:
            raise ValueError(f'the shapes of layer {layer.layer_id} come twice')
        written.add(layer.layer_id)
        nets = []
        for net_shapes in layer.net_shapes:
            unknown = len(UnknownFieldSet(net_shapes))
            if unknown:
                raise ValueError(f'the shapes of net {net_shapes.net_id} on layer {layer.layer_id} have {unknown} '
                                 f'fields unknown to {net_shapes.DESCRIPTOR.full_name}')
            nets.append(_Bounded(net_shapes, checker.check_net_shapes(layer.layer_id, net_shapes)))
        return nets, regions

    def framed(method: Callable[..., None], *arguments):
        """
        Calls a method of the writer of the file, whose errors don't name it
        """
        try:
            method(*arguments)
        except ArtifactError as exc:
            raise invalid(str(exc)) from exc

    origin = (header.layout_bounds.lower_left.x, header.layout_bounds.lower_left.y)

    def write_layer(writer: IndexedExtractionGeometryWriter, layer: LayerShapes):
        """
        Writes the chunks of a layer, whose messages it keeps no longer
        """
        try:
            nets, regions = checked(layer)
        except ValueError as exc:
            raise invalid(str(exc)) from exc
        for chunk, bounds in _chunks_of_layer(layer.layer_id, nets, regions, chunk_bytes, origin):
            framed(writer._write_chunk, chunk, bounds)

    def write(stream: BinaryIO):
        # NOTE: called once, as the file replaces an earlier one (see write_file_artifact)
        writer = IndexedExtractionGeometryWriter(stream)
        framed(writer.write_header, header)
        for layer in layers:
            write_layer(writer, layer)
            # NOTE: released before the producer makes the next layer, so that one layer at a time is in memory
            del layer
        framed(writer.close)

    return write_file_artifact(path, root, write, replace=True)


class IndexedExtractionGeometryWriter:
    """
    Writes the records of an indexed extraction geometry in one pass: the header, then the chunks,
    then the index and the trailer on closing. Their contract is the caller's to keep
    (see write_indexed_extraction_geometry)
    """

    def __init__(self, stream: BinaryIO):
        """
        :param stream: at the start of a new file (see IndexedFileWriter)
        """
        self._file = IndexedFileWriter(stream, _kind())

    def write_header(self, header: ExtractionGeometry):
        """
        :param header: an extraction geometry without net shapes and terminal regions
        """
        self._file.write_header(header)

    def write_chunk(self, chunk: ExtractionGeometryChunk):
        self._write_chunk(chunk, _bounds_of_chunk(chunk))

    def _write_chunk(self, chunk: ExtractionGeometryChunk, bounds: Optional[GridBox]):
        """
        :param bounds: of the points of its polygons
        """
        from kpex_protobuf.kpex.layout.indexed_extraction_geometry_pb2 import ExtractionGeometryChunkIndexEntry
        entry = ExtractionGeometryChunkIndexEntry(layer_id=chunk.layer_id,
                                                  net_ids=[net_shapes.net_id for net_shapes in chunk.net_shapes])
        for region in chunk.terminal_regions:
            entry.terminals.add(device_id=region.device_id, terminal_index=region.terminal_index)
        if bounds is not None:
            _set_box(entry.bounds, bounds)
        self._file.write_record(chunk, entry)

    def close(self):
        """Write the index and the trailer"""
        self._file.close()


@dataclass(frozen=True)
class _ChunkEntry:
    record: RecordReference[ExtractionGeometryChunkIndexEntry]
    layer_id: int
    bounds: Optional[GridBox]
    net_ids: Tuple[int, ...]
    terminals: Tuple[Terminal, ...]


class IndexedExtractionGeometryReader:
    """
    An indexed extraction geometry, open for reading, and a source of its shapes (see ExtractionGeometrySource),
    which it reads as they are taken. Reads are independent of each other, so that threads may share a reader
    """

    def __init__(self, path: Path, snapshot: ExtractionConnectivity, snapshot_sha256: str, *,
                 sha256: Optional[str] = None):
        """
        :param snapshot: the connectivity snapshot whose IDs the geometry refers to, valid
                         (see validate_connectivity_snapshot)
        :param snapshot_sha256: the digest of the bytes of the snapshot, which the geometry must name
        :param sha256: the digest recorded for the file, which the bytes that the reader reads must have
                       (see IndexedFileReader)
        :raise ArtifactError: for a file that is unreadable, of another kind, or whose header or index violate
                              their contract or don't fit the snapshot, or whose bytes have another digest
        """
        self.path = path
        top_circuit = snapshot_top_circuit(snapshot)
        self._net_ids: FrozenSet[int] = frozenset(net.id for net in top_circuit.nets)
        # NOTE: copies, which the caller's changes of the snapshot leave as checked
        self._terminal_net_ids: Dict[int, Tuple[int, ...]] = {device.id: tuple(device.terminal_net_ids)
                                                              for device in top_circuit.devices}
        self._file = IndexedFileReader(path, _kind(), sha256=sha256)
        try:
            self.header = self._file.header
            self._entries = self._checked_entries(snapshot, snapshot_sha256)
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

    def layer_ids_with_net_shapes(self) -> FrozenSet[int]:
        """
        :return: the layers on which nets have shapes, as the index has them
        """
        return frozenset(entry.layer_id for entry in self._entries if entry.net_ids)

    def net_shapes(self, layer_id: int,
                   net_ids: Optional[AbstractSet[int]] = None) -> Iterator[ExtractionGeometry.NetShapes]:
        """
        :param net_ids: of the nets whose shapes to take, None for all
        :return: the shapes of the nets on the layer, a part for each chunk that has some, in the order of the file,
                 reading only the chunks with shapes of the nets on the layer
        :raise ValueError: for a layer that the geometry lacks, or a net that the top circuit of the snapshot lacks
        :raise ArtifactError: for a chunk that is unreadable or differs from its index entry
        """
        selection = GeometrySelection(net_ids=None if net_ids is None else frozenset(net_ids),
                                      layer_ids=frozenset((layer_id,)))
        self._check_selection(selection)
        for position in self._selected_entries(selection):
            entry = self._entries[position]
            if not entry.net_ids or (net_ids is not None and net_ids.isdisjoint(entry.net_ids)):
                continue
            for shapes in self._read_chunk(entry).net_shapes:
                if net_ids is None or shapes.net_id in net_ids:
                    yield shapes

    def terminal_regions(self, layer_ids: Optional[AbstractSet[int]] = None
                         ) -> Iterator[ExtractionGeometry.TerminalRegion]:
        """
        :param layer_ids: of the layers whose regions to take, None for all
        :return: the terminal regions on the layers, in the order of the file, reading only the chunks with
                 regions on the layers, each region a copy, which keeps no chunk in memory
        :raise ValueError: for a layer that the geometry lacks
        :raise ArtifactError: for a chunk that is unreadable or differs from its index entry
        """
        from kpex_protobuf.kpex.layout.extraction_geometry_pb2 import ExtractionGeometry
        selection = GeometrySelection(layer_ids=None if layer_ids is None else frozenset(layer_ids))
        self._check_selection(selection)
        for position in self._selected_entries(selection):
            entry = self._entries[position]
            if not entry.terminals:
                continue
            for region in self._read_chunk(entry).terminal_regions:
                copy = ExtractionGeometry.TerminalRegion()
                copy.CopyFrom(region)
                yield copy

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

    def _checked_entries(self, snapshot: ExtractionConnectivity, snapshot_sha256: str) -> List[_ChunkEntry]:
        header = self.header
        if any(layer.net_shapes for layer in header.layers) or header.terminal_regions:
            raise self._file.error('its header has shapes, which are in its chunks only')
        try:
            validate_extraction_geometry(header, snapshot, snapshot_sha256)
        except ValueError as exc:
            raise self._file.error(f'its header: {exc}') from exc
        layer_ids = {layer.id for layer in header.layers}
        entries: List[_ChunkEntry] = []
        terminals_seen: Dict[Tuple[int, int, int], int] = {}
        for record in self._file.records:
            what = f'the chunk at {record.offset}'
            entry = record.index_entry
            if entry.layer_id not in layer_ids:
                raise self._file.error(f'{what} is on layer {entry.layer_id}, which the header lacks')
            if not entry.net_ids and not entry.terminals:
                raise self._file.error(f'{what} has neither net shapes nor terminal regions')
            if len(set(entry.net_ids)) != len(entry.net_ids):
                raise self._file.error(f'{what} has the shapes of a net more than once')
            for net_id in entry.net_ids:
                if net_id not in self._net_ids:
                    raise self._file.error(f'{what} has shapes of net {net_id}, '
                                           f'which the top circuit of the snapshot lacks')
            for terminal in entry.terminals:
                self._check_terminal(terminal.device_id, terminal.terminal_index, what)
                key = (terminal.device_id, terminal.terminal_index, entry.layer_id)
                if key in terminals_seen:
                    raise self._file.error(f'the region of terminal {terminal.terminal_index} '
                                           f'of device {terminal.device_id} '
                                           f'on layer {entry.layer_id} is in the chunks at {terminals_seen[key]} '
                                           f'and {record.offset}')
                terminals_seen[key] = record.offset
            bounds = None
            if entry.HasField('bounds'):
                bounds = _grid_box(entry.bounds)
                if bounds.lower_left[0] > bounds.upper_right[0] or bounds.lower_left[1] > bounds.upper_right[1]:
                    raise self._file.error(f'the bounds of {what} are inverted: {bounds}')
            entries.append(_ChunkEntry(record=record, layer_id=entry.layer_id, bounds=bounds,
                                       net_ids=tuple(entry.net_ids),
                                       terminals=tuple((t.device_id, t.terminal_index) for t in entry.terminals)))
        return entries

    def _check_terminal(self, device_id: int, terminal_index: int, what: str):
        terminal_nets = self._terminal_net_ids.get(device_id)
        if terminal_nets is None:
            raise self._file.error(f'{what} has a region of device {device_id}, '
                                   f'which the top circuit of the snapshot lacks')
        if terminal_index >= len(terminal_nets):
            raise self._file.error(f'{what} has a region of terminal {terminal_index} of device {device_id}, '
                                   f'which has {len(terminal_nets)} terminals')
        if terminal_nets[terminal_index] == 0:
            raise self._file.error(f'{what} has a region of terminal {terminal_index} of device {device_id}, '
                                   f'which is unconnected')

    def _read_chunk(self, entry: _ChunkEntry) -> ExtractionGeometryChunk:
        what = f'the chunk at {entry.record.offset}'
        chunk = self._file.read_record(entry.record)
        if chunk.layer_id != entry.layer_id:
            raise self._file.error(f'{what} is on layer {chunk.layer_id}, its index entry on {entry.layer_id}')
        net_ids = tuple(shapes.net_id for shapes in chunk.net_shapes)
        if net_ids != entry.net_ids:
            raise self._file.error(f'{what} has the shapes of nets {list(net_ids)}, '
                                   f'its index entry of {list(entry.net_ids)}')
        terminals = tuple((region.device_id, region.terminal_index) for region in chunk.terminal_regions)
        if terminals != entry.terminals:
            raise self._file.error(f'{what} has the regions of terminals {list(terminals)}, '
                                   f'its index entry of {list(entry.terminals)}')
        polygon_bounds: List[GridBox] = []
        try:
            for shapes in chunk.net_shapes:
                polygon_bounds.extend(check_polygons(shapes.polygons, f'net {shapes.net_id} on layer {chunk.layer_id}'))
            for region in chunk.terminal_regions:
                where = f'terminal {region.terminal_index} of device {region.device_id}'
                if region.layer_id != chunk.layer_id:
                    raise ValueError(f'the region of {where} is on layer {region.layer_id}, '
                                     f'not on that of its chunk, {chunk.layer_id}')
                polygon_bounds.extend(check_polygons(region.polygons, f'{where} on layer {region.layer_id}'))
        except ValueError as exc:
            raise self._file.error(f'{what}: {exc}') from exc
        bounds = _union(polygon_bounds)
        if bounds != entry.bounds:
            raise self._file.error(f'{what} has the bounds {bounds}, its index entry {entry.bounds}')
        return chunk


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


def _kind() -> IndexedFileKind[ExtractionGeometry, ExtractionGeometryChunk, ExtractionGeometryChunkIndexEntry]:
    from kpex_protobuf.kpex.layout.extraction_geometry_pb2 import ExtractionGeometry
    from kpex_protobuf.kpex.layout.indexed_extraction_geometry_pb2 import (
        ExtractionGeometryChunk, ExtractionGeometryChunkIndexEntry,
    )
    return IndexedFileKind(name='extraction geometry', header_type=ExtractionGeometry,
                           record_type=ExtractionGeometryChunk, index_entry_type=ExtractionGeometryChunkIndexEntry)


class _Bounded(NamedTuple, Generic[_Shapes]):
    """Shapes with the bounds of each of their polygons"""
    shapes: _Shapes
    polygon_bounds: List[GridBox]


class _Unit(NamedTuple):
    """What a chunk has whole: a terminal region, or the polygons of a net, which may continue in the next chunk"""
    key: int
    order: int
    net: Optional[_Bounded[ExtractionGeometry.NetShapes]]
    region: Optional[ExtractionGeometry.TerminalRegion]
    bounds: Optional[GridBox]  # of its polygons


def _chunks_of_layer(layer_id: int,
                     nets: Sequence[_Bounded[ExtractionGeometry.NetShapes]],
                     regions: Sequence[_Bounded[ExtractionGeometry.TerminalRegion]],
                     chunk_bytes: int,
                     origin: Tuple[int, int]) -> Iterator[Tuple[ExtractionGeometryChunk, Optional[GridBox]]]:
    """
    :param nets: the net shapes on the layer
    :param regions: the terminal regions on the layer
    :param origin: of the Z-order curve along which nets and terminal regions follow each other, and the polygons
                   of a net that continues in the next chunk, so that a chunk covers a compact area
    :return: the chunks, each with the bounds of its polygons
    """
    units: List[_Unit] = []
    for net in nets:
        bounds = _union(net.polygon_bounds)
        units.append(_Unit(_morton_key(bounds, origin), len(units), net, None, bounds))
    for region, polygon_bounds in regions:
        bounds = _union(polygon_bounds)
        units.append(_Unit(_morton_key(bounds, origin), len(units), None, region, bounds))
    units.sort(key=lambda unit: (unit.key, unit.order))

    builder = _ChunkBuilder(layer_id, chunk_bytes, origin)
    for unit in units:
        if unit.region is not None:
            yield from builder.add_terminal_region(unit.region, unit.bounds)
        else:
            yield from builder.add_net_shapes(unit.net, unit.bounds)
    if not builder.empty:
        yield builder.chunk, builder.bounds


class _ChunkBuilder:
    """
    Fills chunks of a layer up to a size, with the exact size of the message, as protobuf encodes it
    """

    def __init__(self, layer_id: int, chunk_bytes: int, origin: Tuple[int, int]):
        """
        :param origin: see _chunks_of_layer
        """
        self._layer_id = layer_id
        self._chunk_bytes = chunk_bytes
        self._origin = origin
        self._start()

    def _start(self):
        from kpex_protobuf.kpex.layout.indexed_extraction_geometry_pb2 import ExtractionGeometryChunk
        self.chunk = ExtractionGeometryChunk(layer_id=self._layer_id)
        self.bounds: Optional[GridBox] = None  # of the points of its polygons
        self.empty = True
        self._bytes = 1 + varint_size(self._layer_id)  # of the chunk's message

    def add_net_shapes(self, net: _Bounded[ExtractionGeometry.NetShapes],
                       bounds: Optional[GridBox]) -> Iterator[Tuple[ExtractionGeometryChunk, Optional[GridBox]]]:
        """
        :param net: of a net that the chunks of the layer don't have yet
        :param bounds: of its polygons
        :return: the chunks that it fills
        """
        shapes, polygon_bounds = net
        net_bytes = _field_bytes(shapes.ByteSize())
        if self._bytes + net_bytes <= self._chunk_bytes or not shapes.polygons:
            yield from self._flush_unless_fits(net_bytes)
            self.chunk.net_shapes.append(shapes)
            self._add(net_bytes, bounds)
            return
        # NOTE: the polygons along the Z-order curve, as many at a time as fill a chunk
        origin = self._origin
        ordered = sorted(zip(polygon_bounds, shapes.polygons), key=lambda bounded: _morton_key(bounded[0], origin))
        net_id_bytes = _net_id_bytes(shapes.net_id)
        start = 0
        while start < len(ordered):
            content_bytes = net_id_bytes  # of the part of the net in the chunk
            end = start
            while end < len(ordered):
                with_polygon = content_bytes + _field_bytes(ordered[end][1].ByteSize())
                if self._bytes + _field_bytes(with_polygon) > self._chunk_bytes and not (self.empty and end == start):
                    break
                content_bytes = with_polygon
                end += 1
            if end > start:
                part = ordered[start:end]
                self.chunk.net_shapes.add(net_id=shapes.net_id).polygons.extend(polygon for _, polygon in part)
                self._add(_field_bytes(content_bytes), _union(bounds for bounds, _ in part))
                start = end
            if start < len(ordered):
                yield from self._flush()

    def add_terminal_region(self, region: ExtractionGeometry.TerminalRegion, bounds: Optional[GridBox]) \
            -> Iterator[Tuple[ExtractionGeometryChunk, Optional[GridBox]]]:
        """
        :param bounds: of the region's polygons
        """
        region_bytes = _field_bytes(region.ByteSize())
        yield from self._flush_unless_fits(region_bytes)
        self.chunk.terminal_regions.append(region)
        self._add(region_bytes, bounds)

    def _flush_unless_fits(self, field_bytes: int) -> Iterator[Tuple[ExtractionGeometryChunk, Optional[GridBox]]]:
        """
        :return: the chunk, unless a field of these bytes fits in it, see _flush
        """
        if self._bytes + field_bytes > self._chunk_bytes:
            yield from self._flush()

    def _flush(self) -> Iterator[Tuple[ExtractionGeometryChunk, Optional[GridBox]]]:
        """
        :return: the chunk, unless it is empty, after which another one starts
        """
        if not self.empty:
            yield self.chunk, self.bounds
            self._start()

    def _add(self, field_bytes: int, bounds: Optional[GridBox]):
        """
        Accounts for a field added to the chunk, with the bounds of its polygons
        """
        self._bytes += field_bytes
        self.empty = False
        if bounds is None:
            return
        if self.bounds is None:
            self.bounds = bounds
            return
        (x1, y1), (x2, y2) = self.bounds
        (a1, b1), (a2, b2) = bounds
        if a1 < x1 or b1 < y1 or a2 > x2 or b2 > y2:
            self.bounds = GridBox((min(x1, a1), min(y1, b1)), (max(x2, a2), max(y2, b2)))


def _net_id_bytes(net_id: int) -> int:
    return 1 + varint_size(net_id) if net_id else 0


def _field_bytes(length: int) -> int:
    """
    :return: the encoded size of a length-delimited field of a number below 16 whose content has the length
    """
    return 1 + varint_size(length) + length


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
    (left, bottom), (right, top) = bounds
    x = min(max((left + right) // 2 - origin[0], 0), _MORTON_COORDINATE_MAX)
    y = min(max((bottom + top) // 2 - origin[1], 0), _MORTON_COORDINATE_MAX)
    # NOTE: the 32 bits of each spread to the even bit positions of its own 64-bit lane at once
    lanes = x | (y << 64)
    lanes = (lanes | (lanes << 16)) & 0x0000FFFF0000FFFF0000FFFF0000FFFF
    lanes = (lanes | (lanes << 8)) & 0x00FF00FF00FF00FF00FF00FF00FF00FF
    lanes = (lanes | (lanes << 4)) & 0x0F0F0F0F0F0F0F0F0F0F0F0F0F0F0F0F
    lanes = (lanes | (lanes << 2)) & 0x33333333333333333333333333333333
    lanes = (lanes | (lanes << 1)) & 0x55555555555555555555555555555555
    return (lanes & 0xFFFFFFFFFFFFFFFF) | ((lanes >> 64) << 1)
