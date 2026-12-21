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
The indexed extraction geometry, independently of the reader under test: a file taken apart as
protos/kpex/layout/indexed_extraction_geometry.proto describes it, with the stock protobuf runtime only, and put
together again, e.g. with a changed header or index whose digest still fits; and what a selection of a geometry is
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from kpex.common.connectivity_snapshot import snapshot_top_circuit
from kpex.common.indexed_extraction_geometry import GeometrySelection
from kpex.common.planar_geometry import GridBox
from kpex_protobuf.kpex.connectivity.connectivity_snapshot_pb2 import ExtractionConnectivity
from kpex_protobuf.kpex.geometry.planar_shapes_pb2 import Box2D, Polygon2D
from kpex_protobuf.kpex.layout.extraction_geometry_pb2 import ExtractionGeometry
from kpex_protobuf.kpex.layout.indexed_extraction_geometry_pb2 import (
    ExtractionGeometryChunk, ExtractionGeometryChunkIndexEntry,
)
from kpex_protobuf.kpex.result.indexed_file_pb2 import IndexedFileRecordReference
from tests.common.indexed_files import IndexedFileParts


class WeaklyReferencedList(list):
    """
    A list, of protobuf messages for example, whose release a weak reference tells, as the messages take none
    """


@dataclass
class ChunkEntry:
    """A chunk, as the index has it"""
    reference: IndexedFileRecordReference
    index_entry: ExtractionGeometryChunkIndexEntry


@dataclass
class IndexedGeometryFile:
    """
    Its parts, with its header and its index entries parsed
    """
    parts: IndexedFileParts
    header: ExtractionGeometry
    entries: List[ChunkEntry]

    @classmethod
    def read(cls, path: Path) -> IndexedGeometryFile:
        parts = IndexedFileParts.read(path)
        return cls(parts=parts, header=ExtractionGeometry.FromString(parts.header),
                   entries=[ChunkEntry(reference, ExtractionGeometryChunkIndexEntry.FromString(reference.index_entry))
                            for reference in parts.index])

    def chunk(self, entry: ChunkEntry) -> ExtractionGeometryChunk:
        return ExtractionGeometryChunk.FromString(self.parts.record(entry.reference))

    def write(self, path: Path):
        """
        Write it with its header and index entries as they are (see IndexedFileParts.write)
        """
        self.parts.header = self.header.SerializeToString(deterministic=True)
        for entry in self.entries:
            entry.reference.index_entry = entry.index_entry.SerializeToString(deterministic=True)
        self.parts.write(path)


def terminal_net_ids(snapshot: ExtractionConnectivity) -> Dict[Tuple[int, int], int]:
    """
    :return: the net of each terminal of each device of the top circuit, by device ID and terminal index
    """
    return {(device.id, index): net_id for device in snapshot_top_circuit(snapshot).devices
            for index, net_id in enumerate(device.terminal_net_ids)}


def polygon_bytes(message: Polygon2D) -> bytes:
    return message.SerializeToString(deterministic=True)


def canonical(geometry: ExtractionGeometry):
    """
    :return: the geometry without the order of the polygons of a net on a layer and the order of the
             terminal regions, which the file doesn't keep; the order of the polygons of a region it keeps
    """
    header = ExtractionGeometry()
    header.CopyFrom(geometry)
    header.ClearField('terminal_regions')
    layers = {}
    for layer in header.layers:
        net_ids = [shapes.net_id for shapes in layer.net_shapes]
        assert len(net_ids) == len(set(net_ids)), f'layer {layer.id} has the shapes of a net more than once'
        layers[layer.id] = {shapes.net_id: sorted(polygon_bytes(p) for p in shapes.polygons)
                            for shapes in layer.net_shapes}
        layer.ClearField('net_shapes')
    regions = {(r.device_id, r.terminal_index, r.layer_id): [polygon_bytes(p) for p in r.polygons]
               for r in geometry.terminal_regions}
    assert len(regions) == len(geometry.terminal_regions)
    return header.SerializeToString(deterministic=True), layers, regions


def bounds(polygons: Iterable[Polygon2D]) -> Optional[GridBox]:
    points = [(point.x, point.y) for p in polygons for r in (p.outer, *p.holes) for point in r.points]
    if not points:
        return None
    return GridBox((min(x for x, _ in points), min(y for _, y in points)),
                   (max(x for x, _ in points), max(y for _, y in points)))


def box_of(message: Box2D) -> GridBox:
    return GridBox((message.lower_left.x, message.lower_left.y), (message.upper_right.x, message.upper_right.y))


def touch(box: Optional[GridBox], window: GridBox) -> bool:
    return box is not None and not (box.upper_right[0] < window.lower_left[0] or
                                    window.upper_right[0] < box.lower_left[0] or
                                    box.upper_right[1] < window.lower_left[1] or
                                    window.upper_right[1] < box.lower_left[1])


def selected(geometry: ExtractionGeometry, snapshot: ExtractionConnectivity,
             selection: GeometrySelection) -> ExtractionGeometry:
    """
    :param snapshot: of the geometry
    :return: the selection of the whole geometry, as GeometrySelection documents it
    """
    result = ExtractionGeometry()
    result.CopyFrom(geometry)
    result.ClearField('terminal_regions')

    def net_on(net_id: int) -> bool:
        return selection.net_ids is None or net_id in selection.net_ids

    def layer_on(layer_id: int) -> bool:
        return selection.layer_ids is None or layer_id in selection.layer_ids

    for layer, original in zip(result.layers, geometry.layers):
        layer.ClearField('net_shapes')
        if not layer_on(layer.id):
            continue
        for net_shapes in original.net_shapes:
            if not net_on(net_shapes.net_id):
                continue
            polygons = [p for p in net_shapes.polygons
                        if selection.window is None or touch(bounds((p,)), selection.window)]
            if polygons or selection.window is None:
                layer.net_shapes.add(net_id=net_shapes.net_id, polygons=polygons)
    nets = terminal_net_ids(snapshot)
    for region in geometry.terminal_regions:
        if layer_on(region.layer_id) and net_on(nets[(region.device_id, region.terminal_index)]) and \
                (selection.window is None or touch(bounds(region.polygons), selection.window)):
            result.terminal_regions.append(region)
    return result
