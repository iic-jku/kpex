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

"""The indexed extraction geometry: what its reader reads, skips, accepts and rejects, without KLayout."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Callable, Dict, Iterable, List, Set, Tuple

from google.protobuf.message import Message

import allure
from google.protobuf import text_format
import pytest

from examples.indexed_geometry import dump_geometry
from kpex.common.artifacts import ArtifactError
from kpex.common.connectivity_snapshot import read_connectivity_snapshot
from kpex.common.extraction_geometry import EXTRACTION_GEOMETRY_SCHEMA_VERSION
from kpex.common.indexed_extraction_geometry import (
    GeometrySelection, IndexedExtractionGeometryReader, IndexedExtractionGeometryWriter, MAX_RECORD_MESSAGE_BYTES,
    write_indexed_extraction_geometry,
)
import kpex.common.indexed_extraction_geometry as indexed
from kpex.common.planar_geometry import GridBox
from kpex_protobuf.kpex.connectivity.connectivity_snapshot_pb2 import ExtractionConnectivity
from kpex_protobuf.kpex.geometry.planar_shapes_pb2 import Polygon2D
from kpex_protobuf.kpex.layout.extraction_geometry_pb2 import ExtractionGeometry
from kpex_protobuf.kpex.layout.indexed_extraction_geometry_pb2 import (
    ExtractionGeometryChunk, ExtractionGeometryIndex, ExtractionGeometryTrailer,
)
from tests.common.cli_runner import run_cli_process
from tests.common.connectivity_snapshot_test import REPO_DIR, snapshot as base_snapshot
from tests.common.extraction_geometry_test import polygon, ring
from tests.common.indexed_geometry import (
    END_BYTES, IndexedGeometryFile, PREAMBLE, SIGNATURE, TRAILER_BYTES, box_of, canonical, selected, terminal_net_ids,
    touch, varint,
)

pytestmark = allure.parent_suite('Unit Tests')

# The nets of the snapshot's TOP by name
S, G, D, B, F, E = 1, 2, 3, 4, 5, 6
POLY, DIFF, MET1 = 1, 2, 3
# Small enough that the power net B spans many chunks of DIFF
SMALL_CHUNK_BYTES = 256


def snapshot() -> ExtractionConnectivity:
    """
    That of tests.common.connectivity_snapshot_test, with a floating net F, a net E without shapes, and
    a second MOSFET M2 on F, an unconnected gate, E and B
    """
    result = base_snapshot()
    top = result.circuits[0]
    top.nets.add(id=F, name='F')
    top.nets.add(id=E, name='E')
    top.devices.add(id=2, name='M2', device_class_id=1, terminal_net_ids=[F, 0, E, B], parameter_values=[1.0, 0.15])
    return result


SNAPSHOT_SHA256 = hashlib.sha256(snapshot().SerializeToString(deterministic=True)).hexdigest()


def square(x: int, y: int, size: int = 10) -> Polygon2D:
    return polygon(x, y, x + size, y, x + size, y + size, x, y + size)


def shapes() -> ExtractionGeometry:
    """
    The geometry of tests.common.extraction_geometry_test (S, G and D, regions of M1's gate and bulk), and:
    - the power net B as a grid of 12 × 12 squares at negative coordinates, on DIFF
    - the floating net F as two separate diagonal polygons, with a hole in one, on DIFF
    - a second, separate piece of the bulk region of M1, so that the region has two contacts
    - the region of the source of M2 on DIFF
    - the layer MET1 without any shapes
    """
    result = ExtractionGeometry(schema_version=EXTRACTION_GEOMETRY_SCHEMA_VERSION, kpex_version='0.0.0',
                                connectivity_snapshot_sha256=SNAPSHOT_SHA256, database_unit_um=0.001,
                                device_modeling=ExtractionGeometry.WHITE_BOX)
    result.layout_bounds.lower_left.x, result.layout_bounds.lower_left.y = -1000, -1000
    result.layout_bounds.upper_right.x, result.layout_bounds.upper_right.y = 200, 200
    poly = result.layers.add(id=POLY, lvs_layer_name='poly')
    poly.net_shapes.add(net_id=G).polygons.append(polygon(40, 0, 60, 0, 50, 90))
    diff = result.layers.add(id=DIFF, lvs_layer_name='diff')
    with_hole = polygon(0, 0, 40, 0, 40, 40, 0, 40)
    with_hole.holes.append(ring(10, 10, 20, 10, 20, 20))
    diff.net_shapes.add(net_id=S).polygons.append(with_hole)
    diff.net_shapes.add(net_id=D).polygons.extend([polygon(60, 0, 100, 0, 100, 40, 60, 40),
                                                   polygon(60, 50, 100, 50, 100, 90)])
    diff.net_shapes.add(net_id=B).polygons.extend(square(-1000 + 50 * i, -1000 + 50 * j)
                                                  for i in range(12) for j in range(12))
    diagonal = polygon(120, 0, 160, 40, 120, 80)
    diagonal.holes.append(ring(125, 30, 135, 40, 125, 50))
    diff.net_shapes.add(net_id=F).polygons.extend([diagonal, polygon(170, 100, 200, 130, 170, 160)])
    result.layers.add(id=MET1, lvs_layer_name='met1')
    result.terminal_regions.add(device_id=1, terminal_index=1, layer_id=POLY).polygons.append(
        polygon(40, 0, 60, 0, 50, 40))
    result.terminal_regions.add(device_id=1, terminal_index=3, layer_id=DIFF).polygons.extend(
        [polygon(0, 0, 10, 0, 10, 10), square(-500, -500)])
    result.terminal_regions.add(device_id=2, terminal_index=0, layer_id=DIFF).polygons.append(
        polygon(120, 0, 140, 20, 120, 20))
    return result


def expected(geometry: ExtractionGeometry, selection: GeometrySelection) -> ExtractionGeometry:
    return selected(geometry, snapshot(), selection)


def terminal_nets() -> Dict[Tuple[int, int], int]:
    return terminal_net_ids(snapshot())


def write(path: Path, geometry: ExtractionGeometry, chunk_bytes: int = SMALL_CHUNK_BYTES) -> Path:
    reference = write_indexed_extraction_geometry(path, path.parent, geometry, snapshot(), SNAPSHOT_SHA256,
                                                  chunk_bytes=chunk_bytes)
    return path.parent / reference.path


def open_reader(path: Path) -> IndexedExtractionGeometryReader:
    return IndexedExtractionGeometryReader(path, snapshot(), SNAPSHOT_SHA256)


@pytest.fixture(scope='module')
def small_chunks(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The file of shapes() in chunks of SMALL_CHUNK_BYTES, read only"""
    return write(tmp_path_factory.mktemp('indexed') / 'geometry.pbi', shapes())


class ReadLog:
    """The byte ranges that readers read from their files, while it is installed"""

    def __init__(self, monkeypatch: pytest.MonkeyPatch):
        self.ranges: List[Tuple[int, int]] = []
        read = indexed._RandomAccessFile.read

        def logged(file, offset: int, length: int) -> bytes:
            self.ranges.append((offset, offset + length))
            # NOTE: fail rather than fill the memory, e.g. with the hole of a sparse file
            assert length <= 1 << 20, f'a read of {length} bytes at {offset}'
            return read(file, offset, length)

        monkeypatch.setattr(indexed._RandomAccessFile, 'read', logged)

    def chunks_read(self, entries: Iterable[ExtractionGeometryIndex.Chunk]) -> Set[int]:
        """
        :return: the offsets of the entries whose chunk a read covered in part
        """
        return {entry.offset for entry in entries
                if any(start < entry.offset + entry.length and entry.offset < end for start, end in self.ranges)}


# NOTE: a unit at a time, a net across many chunks, and everything of a layer in one chunk
@pytest.mark.parametrize('chunk_bytes', [1, SMALL_CHUNK_BYTES, indexed.DEFAULT_CHUNK_BYTES])
def test_whole_geometry_reads_back(tmp_path: Path, chunk_bytes: int):
    path = write(tmp_path / 'geometry.pbi', shapes(), chunk_bytes)
    with open_reader(path) as reader:
        assert canonical(reader.read()) == canonical(shapes())
        assert canonical(reader.read(GeometrySelection())) == canonical(shapes())


# NOTE: the bytes outside the messages, which a reader in another language takes from the schema's description:
#       a trailer without chunks has the index length 0, which must still be present to keep the trailer's size
@pytest.mark.parametrize('layers', [True, False], ids=['chunks', 'no-chunks'])
def test_file_has_the_frame_the_schema_describes(tmp_path: Path, layers: bool):
    geometry = shapes()
    if not layers:
        geometry.ClearField('layers')
        geometry.ClearField('terminal_regions')
    path = write(tmp_path / 'geometry.pbi', geometry)
    file = IndexedGeometryFile.read(path)
    assert file.preamble == SIGNATURE + (1).to_bytes(4, 'little')
    assert file.closing_signature == SIGNATURE
    assert [field.name for field, _ in file.trailer.ListFields()] == ['index_offset', 'index_length', 'sha256']
    assert file.trailer.index_offset + file.trailer.index_length == path.stat().st_size - END_BYTES
    assert (file.trailer.index_length == 0) == (not layers)


def test_power_net_spans_many_chunks_each_within_their_size(small_chunks: Path):
    file = IndexedGeometryFile.read(small_chunks)
    with_b = [entry for entry in file.entries if B in entry.net_ids]
    assert len(with_b) > 10
    for entry in file.entries:
        chunk = file.chunk(entry)
        units = sum(len(net_shapes.polygons) for net_shapes in chunk.net_shapes) + len(chunk.terminal_regions)
        assert entry.length <= SMALL_CHUNK_BYTES or units == 1, 'only a single unit exceeds the chunk size'
        # Which the reader rechecks: a chunk is on one layer, has a net once, and each region whole
        assert {region.layer_id for region in chunk.terminal_regions} <= {chunk.layer_id}
        assert len({s.net_id for s in chunk.net_shapes}) == len(chunk.net_shapes)


def test_chunk_takes_what_fits_exactly(tmp_path: Path):
    # The size at which two polygons of a net fit into one chunk, one byte less splits them
    geometry = shapes()
    for layer in geometry.layers:
        layer.ClearField('net_shapes')
    geometry.ClearField('terminal_regions')
    first, second = square(0, 0), square(100, 0)
    geometry.layers[0].net_shapes.add(net_id=G).polygons.extend([first, second])
    both = ExtractionGeometryChunk(layer_id=POLY)
    both.net_shapes.add(net_id=G).polygons.extend([first, second])
    for chunk_bytes, chunk_count in ((both.ByteSize(), 1), (both.ByteSize() - 1, 2)):
        path = write(tmp_path / f'{chunk_bytes}.pbi', geometry, chunk_bytes)
        entries = IndexedGeometryFile.read(path).entries
        assert len(entries) == chunk_count
        assert all(entry.length <= chunk_bytes for entry in entries)


def test_index_parts_are_bounded(tmp_path: Path):
    # NOTE: a part of one entry each, then parts of up to 300 bytes
    for part_bytes in (1, 300):
        path = tmp_path / f'parts-{part_bytes}.pbi'
        with path.open('wb') as stream:
            writer = IndexedExtractionGeometryWriter(stream, index_part_bytes=part_bytes)
            writer.write_header(IndexedGeometryFile.read(write(tmp_path / f'{part_bytes}.pbi', shapes())).header)
            for chunk in chunks_of(shapes()):
                writer.write_chunk(chunk)
            writer.close()
        parts = IndexedGeometryFile.read(path).index
        assert len(parts) > 1
        assert all(len(part.chunks) == 1 or part.ByteSize() <= part_bytes for part in parts)
        with open_reader(path) as reader:
            assert canonical(reader.read()) == canonical(shapes())


def chunks_of(geometry: ExtractionGeometry) -> List[ExtractionGeometryChunk]:
    """
    :return: a chunk for each net on each layer, and one per terminal region
    """
    chunks = []
    for layer in geometry.layers:
        for net_shapes in layer.net_shapes:
            chunk = ExtractionGeometryChunk(layer_id=layer.id)
            chunk.net_shapes.append(net_shapes)
            chunks.append(chunk)
    for region in geometry.terminal_regions:
        chunk = ExtractionGeometryChunk(layer_id=region.layer_id)
        chunk.terminal_regions.append(region)
        chunks.append(chunk)
    return chunks


WINDOWS = {
    'everywhere': None,
    # A corner of the power grid and the second piece of M1's bulk region, but not its first piece
    'corner': GridBox((-1000, -1000), (-480, -480)),
    # The right edge of the poly gate's triangle at x = 60, and nothing beyond
    'edge': GridBox((60, 45), (60, 45)),
    'one-unit-beyond': GridBox((201, 201), (300, 300)),
}
NETS = {'all': None, 'G': frozenset({G}), 'B': frozenset({B}), 'S-D': frozenset({S, D}), 'F': frozenset({F}),
        'E-without-shapes': frozenset({E})}
LAYERS = {'all': None, 'poly': frozenset({POLY}), 'diff': frozenset({DIFF}), 'met1-without-shapes': frozenset({MET1})}


# NOTE: a decision table of the three interacting filters; the boundaries of the window are an edge it shares with
#       a polygon (inclusive), and a window one unit beyond the bounds of the layout
@pytest.mark.parametrize('window', list(WINDOWS))
@pytest.mark.parametrize('layers', list(LAYERS))
@pytest.mark.parametrize('nets', list(NETS))
def test_selection_reads_what_a_full_traversal_selects_and_only_its_chunks(
        small_chunks: Path, monkeypatch: pytest.MonkeyPatch, nets: str, layers: str, window: str):
    selection = GeometrySelection(net_ids=NETS[nets], layer_ids=LAYERS[layers], window=WINDOWS[window])
    file = IndexedGeometryFile.read(small_chunks)
    with open_reader(small_chunks) as reader:
        log = ReadLog(monkeypatch)
        result = reader.read(selection)
    assert canonical(result) == canonical(expected(shapes(), selection))
    nets_of = terminal_nets()
    relevant = {entry.offset for entry in file.entries
                if (selection.layer_ids is None or entry.layer_id in selection.layer_ids)
                and (selection.net_ids is None or
                     selection.net_ids & ({*entry.net_ids} |
                                          {nets_of[(t.device_id, t.terminal_index)] for t in entry.terminals}))
                and (selection.window is None or (entry.HasField('bounds') and touch(box_of(entry.bounds),
                                                                                      selection.window)))}
    assert log.chunks_read(file.entries) == relevant


def test_empty_selections_read_no_chunk(small_chunks: Path, monkeypatch: pytest.MonkeyPatch):
    file = IndexedGeometryFile.read(small_chunks)
    with open_reader(small_chunks) as reader:
        log = ReadLog(monkeypatch)
        for selection in (GeometrySelection(net_ids=frozenset({E})), GeometrySelection(layer_ids=frozenset({MET1})),
                          GeometrySelection(net_ids=frozenset({G}), layer_ids=frozenset({DIFF})),
                          GeometrySelection(window=WINDOWS['one-unit-beyond']), GeometrySelection(net_ids=frozenset())):
            assert list(reader.chunks(selection)) == []
    assert log.chunks_read(file.entries) == set()


def test_reads_keep_the_snapshot_that_the_reader_checked(small_chunks: Path):
    # NOTE: the reader opened the file with the snapshot: the caller's later changes of it must not change
    #       to which net a terminal region belongs
    opened = snapshot()
    selection = GeometrySelection(net_ids=frozenset({G}), layer_ids=frozenset({POLY}))
    with IndexedExtractionGeometryReader(small_chunks, opened, SNAPSHOT_SHA256) as reader:
        before = reader.read(selection)
        opened.circuits[0].devices[0].terminal_net_ids[1] = D
        after = reader.read(selection)
    assert [(region.device_id, region.terminal_index) for region in before.terminal_regions] == [(1, 1)]
    assert after == before


def test_terminal_region_is_read_whole_with_both_contacts(small_chunks: Path):
    # The window touches only the second piece of the bulk region of M1, far from its first
    window = GridBox((-505, -505), (-495, -495))
    with open_reader(small_chunks) as reader:
        regions = reader.read(GeometrySelection(window=window)).terminal_regions
    assert [(r.device_id, r.terminal_index) for r in regions] == [(1, 3)]
    assert regions[0] == shapes().terminal_regions[1]
    # Each region is in one chunk, whole
    file = IndexedGeometryFile.read(small_chunks)
    in_chunks = [region for entry in file.entries for region in file.chunk(entry).terminal_regions]
    assert sorted(r.SerializeToString(deterministic=True) for r in in_chunks) == \
        sorted(r.SerializeToString(deterministic=True) for r in shapes().terminal_regions)


def test_unrelated_corrupt_chunks_are_not_read(tmp_path: Path):
    # Each chunk of DIFF, where G has neither shapes nor terminal regions, is corrupted after the index was written:
    # only a full read notices
    path = write(tmp_path / 'geometry.pbi', shapes())
    file = IndexedGeometryFile.read(path)
    data = bytearray(path.read_bytes())
    unrelated = [entry for entry in file.entries if entry.layer_id == DIFF]
    assert len(unrelated) > 10
    for entry in unrelated:
        data[entry.offset + entry.length - 1] ^= 0xFF
    path.write_bytes(bytes(data))
    with open_reader(path) as reader:
        selection = GeometrySelection(net_ids=frozenset({G}))
        assert canonical(reader.read(selection)) == canonical(expected(shapes(), selection))
        with pytest.raises(ArtifactError, match=r'the chunk at \d+ differs from its digest'):
            reader.read()


def test_parallel_reads_of_one_reader(small_chunks: Path):
    selections = [GeometrySelection(net_ids=frozenset({net_id})) for net_id in (S, G, D, B, F, E)] * 4
    with open_reader(small_chunks) as reader:
        with ThreadPoolExecutor(max_workers=6) as pool:
            results = list(pool.map(reader.read, selections))
    for selection, result in zip(selections, results):
        assert canonical(result) == canonical(expected(shapes(), selection))


def test_nets_and_layers_are_listed_both_ways(small_chunks: Path):
    with open_reader(small_chunks) as reader:
        assert reader.layer_ids_of_net(G) == [POLY]
        assert reader.layer_ids_of_net(B) == [DIFF]  # its shapes, and the bulk region of M1
        assert reader.layer_ids_of_net(E) == []
        assert set(reader.net_ids_of_layer(DIFF)) == {S, D, B, F}
        assert reader.net_ids_of_layer(POLY) == [G]
        assert reader.net_ids_of_layer(MET1) == []


@pytest.mark.parametrize('selection,message', [
    (GeometrySelection(net_ids=frozenset({0, 7})),
     r'the top circuit of the connectivity snapshot has no nets \[0, 7\]'),
    (GeometrySelection(layer_ids=frozenset({4})),
     r"the geometry has no layers \[4\], valid are: 1 \('poly'\), 2 \('diff'\), 3 \('met1'\)"),
    (GeometrySelection(window=GridBox((1, 0), (0, 0))), r'the window is inverted'),
    (GeometrySelection(window=GridBox((0, 1), (0, 0))), r'the window is inverted'),
])
def test_invalid_selection_is_rejected_before_reading(small_chunks: Path, monkeypatch: pytest.MonkeyPatch,
                                                      selection: GeometrySelection, message: str):
    with open_reader(small_chunks) as reader:
        log = ReadLog(monkeypatch)
        with pytest.raises(ValueError, match=message):
            reader.read(selection)
    assert log.ranges == []


# NOTE: what the protobuf JSON and binary readers accept (see tests.common.extraction_geometry_test),
#       which the indexed file must keep, too
@pytest.mark.parametrize('change', [
    lambda g: g.layers[1].net_shapes[1].ClearField('polygons'),
    lambda g: g.layers[1].ClearField('net_shapes'),
    lambda g: (g.ClearField('layers'), g.ClearField('terminal_regions')),
    lambda g: setattr(g, 'device_modeling', ExtractionGeometry.BLACK_BOX),
    lambda g: g.layers[0].net_shapes[0].polygons.append(polygon(-2 ** 63, -2 ** 63, 2 ** 63 - 1, -2 ** 63,
                                                                2 ** 63 - 1, 2 ** 63 - 1)),
], ids=['net-without-polygons', 'layer-without-net-shapes', 'no-layers', 'black-box', 'int64-coordinates'])
def test_valid_geometry_reads_back(tmp_path: Path, change: Callable[[ExtractionGeometry], None]):
    changed = shapes()
    change(changed)
    with open_reader(write(tmp_path / 'geometry.pbi', changed)) as reader:
        assert canonical(reader.read()) == canonical(changed)


def test_header_keeps_all_but_the_shapes(small_chunks: Path):
    # NOTE: fails for a field added to the geometry or its layers that the header would leave out
    original = shapes()
    set_fields = {field.name for field, _ in original.ListFields()}
    assert set_fields == {field.name for field in ExtractionGeometry.DESCRIPTOR.fields}, \
        'shapes() sets each field of ExtractionGeometry'
    assert {field.name for field, _ in original.layers[0].ListFields()} == \
        {field.name for field in ExtractionGeometry.Layer.DESCRIPTOR.fields}
    header = IndexedGeometryFile.read(small_chunks).header
    without_shapes = ExtractionGeometry()
    without_shapes.CopyFrom(original)
    without_shapes.ClearField('terminal_regions')
    for layer in without_shapes.layers:
        layer.ClearField('net_shapes')
    assert header == without_shapes


def test_invalid_geometry_is_not_written(tmp_path: Path):
    changed = shapes()
    changed.layers[1].net_shapes[0].net_id = 7
    path = tmp_path / 'geometry.pbi'
    with pytest.raises(ArtifactError, match='Invalid extraction geometry .*refer to net 7, which the top circuit'):
        write(path, changed)
    assert list(tmp_path.iterdir()) == []


# NOTE: messages that the header and the chunks rebuild, which would lose the field, and messages that the chunks
#       copy, the deepest one included, whose field the reader would reject
UNKNOWN_FIELD_IN: Dict[str, Callable[[ExtractionGeometry], Message]] = {
    'geometry': lambda geometry: geometry,
    'layer': lambda geometry: geometry.layers[1],
    'net shapes': lambda geometry: geometry.layers[1].net_shapes[0],
    'point of a hole': lambda geometry: geometry.layers[1].net_shapes[0].polygons[0].holes[0].points[0],
    'terminal region': lambda geometry: geometry.terminal_regions[0],
}


@pytest.mark.parametrize('message', UNKNOWN_FIELD_IN)
def test_geometry_with_unknown_fields_does_not_replace_the_earlier_file(tmp_path: Path, message: str):
    path = write(tmp_path / 'geometry.pbi', shapes())
    before = path.read_bytes()
    changed = shapes()
    UNKNOWN_FIELD_IN[message](changed).MergeFromString(unknown_field(b''))
    with pytest.raises(ArtifactError, match='Invalid extraction geometry .*: it has 1 fields unknown to '
                                            'kpex.layout.ExtractionGeometry'):
        write(path, changed)
    assert path.read_bytes() == before
    assert sorted(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize('chunk_bytes', [0, -1])
def test_chunk_size_must_be_positive(tmp_path: Path, chunk_bytes: int):
    with pytest.raises(ValueError, match=f'the chunk size is not positive: {chunk_bytes} bytes'):
        write(tmp_path / 'geometry.pbi', shapes(), chunk_bytes)


def test_earlier_file_is_replaced_and_referenced_with_its_digest(tmp_path: Path):
    # NOTE: as a rerun saves it; the reference is that of a result in the parent directory
    path = tmp_path / 'run' / 'geometry.pbi'
    path.parent.mkdir()
    write(path, expected(shapes(), GeometrySelection(net_ids=frozenset({G}))))
    reference = write_indexed_extraction_geometry(path, tmp_path, shapes(), snapshot(), SNAPSHOT_SHA256)
    assert (reference.path, reference.sha256) == ('run/geometry.pbi', hashlib.sha256(path.read_bytes()).hexdigest())
    assert sorted(path.parent.iterdir()) == [path]
    with open_reader(path) as reader:
        assert canonical(reader.read()) == canonical(shapes())


def test_file_outside_its_root_or_at_a_symlink_is_not_written(tmp_path: Path):
    earlier = write(tmp_path / 'earlier.pbi', shapes())
    before = earlier.read_bytes()
    # NOTE: in a directory whose name has regex metacharacters, as the path in Windows has backslashes
    link = tmp_path / 'run+[1]' / 'geometry.pbi'
    link.parent.mkdir()
    link.symlink_to(earlier)
    with pytest.raises(ArtifactError, match=f"Artifact '{re.escape(str(link))}' must not be a symlink"):
        write(link, shapes())
    with pytest.raises(ArtifactError, match="is not below"):
        write_indexed_extraction_geometry(tmp_path / 'other.pbi', link.parent, shapes(), snapshot(), SNAPSHOT_SHA256)
    assert earlier.read_bytes() == before
    assert sorted(path.name for path in tmp_path.rglob('*')) == ['earlier.pbi', 'geometry.pbi', 'run+[1]']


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
        writer = IndexedExtractionGeometryWriter(stream)
        writer.write_header(IndexedGeometryFile.read(write(tmp_path / 'small.pbi', shapes())).header)
        stream.seek(gap)
        for chunk in chunks_of(shapes()):
            writer.write_chunk(chunk)
        writer.close()
    assert path.stat().st_size > gap and path.stat().st_blocks * 512 < 1 << 20
    file = IndexedGeometryFile.read(path)
    assert min(entry.offset for entry in file.entries) > gap
    log = ReadLog(monkeypatch)
    with open_reader(path) as reader:
        selection = GeometrySelection(net_ids=frozenset({D}))
        assert canonical(reader.read(selection)) == canonical(expected(shapes(), selection))
        assert canonical(reader.read()) == canonical(shapes())
    hole = (file.body_offset, gap)
    assert not [r for r in log.ranges if r[0] < hole[1] and hole[0] < r[1]], 'the hole is never read'


def test_reader_imports_no_klayout(tmp_path: Path):
    path = write(tmp_path / 'geometry.pbi', shapes())
    snapshot_path = tmp_path / 'connectivity.pb'
    snapshot_path.write_bytes(snapshot().SerializeToString(deterministic=True))
    script = f'''
import hashlib
import importlib.abc
import sys
class Forbidden(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] == 'klayout':
            raise AssertionError('imports ' + fullname)
sys.meta_path.insert(0, Forbidden())
from pathlib import Path
from kpex.common.connectivity_snapshot import read_connectivity_snapshot
from kpex.common.indexed_extraction_geometry import IndexedExtractionGeometryReader
assert 'kpex_protobuf.kpex.layout.indexed_extraction_geometry_pb2' not in sys.modules, 'imports the schema eagerly'
path, snapshot_path = Path({str(path)!r}), Path({str(snapshot_path)!r})
snapshot_sha256 = hashlib.sha256(snapshot_path.read_bytes()).hexdigest()
with IndexedExtractionGeometryReader(path, read_connectivity_snapshot(snapshot_path), snapshot_sha256) as reader:
    print(len(reader.read().layers[1].net_shapes))
'''
    result = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True, encoding='utf-8',
                            cwd=REPO_DIR)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == '4', result.stderr


def example_files(tmp_path: Path) -> Tuple[Path, Path]:
    """
    :return: the connectivity snapshot and the indexed geometry, as a run saves them
    """
    snapshot_path = tmp_path / 'connectivity.pb'
    snapshot_path.write_bytes(snapshot().SerializeToString(deterministic=True))
    return snapshot_path, write(tmp_path / 'geometry.pbi', shapes())


def test_example_lists_layers_and_nets(tmp_path: Path):
    snapshot_path, path = example_files(tmp_path)
    result = run_cli_process('examples.indexed_geometry.dump_geometry',
                             [str(path), '--connectivity', str(snapshot_path), '--list'], timeout=60)
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert lines[lines.index('Layers:') + 1:lines.index('Nets:')] == ['  poly: 1 nets', '  diff: 4 nets',
                                                                      '  met1: 0 nets']
    assert lines[lines.index('Nets:') + 1:] == ['  S: diff', '  G: poly', '  D: diff', '  B: diff', '  F: diff',
                                                '  E: -']


# NOTE: everything, and each filter alone and together; each of which names nets and layers rather than IDs
@pytest.mark.parametrize('options,selection', [
    ([], GeometrySelection()),
    (['--net', 'B', '--net', 'G'], GeometrySelection(net_ids=frozenset({B, G}))),
    (['--layer', 'diff'], GeometrySelection(layer_ids=frozenset({DIFF}))),
    (['--net', 'B', '--layer', 'diff', '--window', '-1000', '-1000', '-480', '-480'],
     GeometrySelection(net_ids=frozenset({B}), layer_ids=frozenset({DIFF}), window=WINDOWS['corner'])),
])
def test_example_prints_the_selection_as_protobuf_text(tmp_path: Path, options: List[str],
                                                       selection: GeometrySelection):
    snapshot_path, path = example_files(tmp_path)
    result = run_cli_process('examples.indexed_geometry.dump_geometry',
                             [str(path), '--connectivity', str(snapshot_path), *options], timeout=60)
    assert result.returncode == 0, result.stderr
    printed = text_format.Parse(result.stdout, ExtractionGeometry())
    assert canonical(printed) == canonical(expected(shapes(), selection))


def test_example_names_the_nets_of_the_snapshot_that_it_checked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                capsys: pytest.CaptureFixture):
    # NOTE: a rerun replaces the snapshot after the example parsed it, with that of the geometry,
    #       whose net 2 has another name: the names must remain those of the snapshot checked against the geometry
    snapshot_path, path = example_files(tmp_path)
    matching = snapshot_path.read_bytes()
    other = snapshot()
    other.circuits[0].nets[1].name = 'OTHER_GATE'
    other_bytes = other.SerializeToString(deterministic=True)
    snapshot_path.write_bytes(other_bytes)

    def replaced_after_parsing(snapshot_file: Path, **kwargs) -> ExtractionConnectivity:
        parsed = read_connectivity_snapshot(snapshot_file, **kwargs)
        snapshot_file.write_bytes(matching)
        return parsed

    monkeypatch.setattr(dump_geometry, 'read_connectivity_snapshot', replaced_after_parsing)
    code = dump_geometry.main([str(path), '--connectivity', str(snapshot_path), '--net', 'OTHER_GATE'])
    printed, error = capsys.readouterr()
    assert (code, printed) == (2, ''), error
    assert f'not of {hashlib.sha256(other_bytes).hexdigest()}' in error


@pytest.mark.parametrize('options,message', [
    (['--net', 'X'], 'unknown nets X, valid are: S, G, D, B, F, E'),
    (['--layer', 'met2'], 'unknown LVS layers met2, valid are: poly, diff, met1'),
    (['--window', '1', '0', '0', '0'], 'the window is inverted'),
])
def test_example_rejects_unknown_names(tmp_path: Path, options: List[str], message: str):
    snapshot_path, path = example_files(tmp_path)
    result = run_cli_process('examples.indexed_geometry.dump_geometry',
                             [str(path), '--connectivity', str(snapshot_path), *options], timeout=60)
    assert result.returncode == 2, result.stdout
    assert message in result.stderr


# -----------------------------------------------------------------------------
# Rejected files
# -----------------------------------------------------------------------------

def entry_of(file: IndexedGeometryFile, net_id: int) -> ExtractionGeometryIndex.Chunk:
    return next(entry for entry in file.entries if net_id in entry.net_ids)


def flip(path: Path, offset: int):
    data = bytearray(path.read_bytes())
    data[offset] ^= 0x01
    path.write_bytes(bytes(data))


def rewritten(change: Callable[[IndexedGeometryFile], None]) -> Callable[[Path], None]:
    def corrupt(path: Path):
        file = IndexedGeometryFile.read(path)
        change(file)
        file.write(path)
    return corrupt


def second_after_first(file: IndexedGeometryFile):
    first, second = file.entries[:2]
    second.offset = first.offset + first.length - 1


def with_shapes_in_header(file: IndexedGeometryFile):
    file.header.layers[0].net_shapes.add(net_id=G).polygons.append(square(0, 0))


def same_region_twice(file: IndexedGeometryFile):
    entries = file.entries
    entry = next(entry for entry in entries if entry.terminals and entry.layer_id == DIFF)
    other = next(e for e in entries if e.layer_id == DIFF and e.offset != entry.offset)
    other.terminals.append(entry.terminals[0])


def unknown_field(message: bytes) -> bytes:
    # NOTE: field 1000, varint 1, unknown to every message of the format
    return message + varint(1000 << 3) + varint(1)


def unknown_field_in_index(path: Path):
    file = IndexedGeometryFile.read(path)
    file.write(path, index=[unknown_field(part.SerializeToString(deterministic=True)) for part in file.index])


def unknown_field_in_header(path: Path):
    file = IndexedGeometryFile.read(path)
    file.write(path, header=unknown_field(file.header.SerializeToString(deterministic=True)))


def set_end(trailer: Callable[[ExtractionGeometryTrailer], bytes], closing_signature: bytes = SIGNATURE) \
        -> Callable[[Path], None]:
    """
    :param trailer: the bytes of the trailer, of the written one
    """
    def corrupt(path: Path):
        data = path.read_bytes()
        written = ExtractionGeometryTrailer.FromString(data[-END_BYTES:-len(SIGNATURE)])
        path.write_bytes(data[:-END_BYTES] + trailer(written) + closing_signature)
    return corrupt


def set_trailer(**fields) -> Callable[[Path], None]:
    def trailer(written: ExtractionGeometryTrailer) -> bytes:
        for name, value in fields.items():
            setattr(written, name, value)
        return written.SerializeToString(deterministic=True)
    return set_end(trailer)


def trailer_lacking_index_length(written: ExtractionGeometryTrailer) -> bytes:
    # NOTE: of the size of the trailer, as the index offset is repeated, which protobuf takes as one
    return ExtractionGeometryTrailer(index_offset=written.index_offset, sha256=written.sha256).SerializeToString() + \
        ExtractionGeometryTrailer(index_offset=written.index_offset).SerializeToString()


def trailer_with_unknown_field(written: ExtractionGeometryTrailer) -> bytes:
    # NOTE: of the size of the trailer, as its digest is shorter by the 3 bytes of the unknown field
    return unknown_field(ExtractionGeometryTrailer(index_offset=written.index_offset, index_length=written.index_length,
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


def flip_in_index(path: Path):
    flip(path, IndexedGeometryFile.read(path).index_offset + 3)


def set_entry(net_id: int, **fields) -> Callable[[Path], None]:
    def change(file: IndexedGeometryFile):
        entry = entry_of(file, net_id)
        for name, value in fields.items():
            if isinstance(value, list):
                entry.ClearField(name)
                getattr(entry, name).extend(value)
            else:
                setattr(entry, name, value)
    return rewritten(change)


def set_bounds(net_id: int, x0: int, y0: int, x1: int, y1: int) -> Callable[[Path], None]:
    def change(file: IndexedGeometryFile):
        box = entry_of(file, net_id).bounds
        box.lower_left.x, box.lower_left.y, box.upper_right.x, box.upper_right.y = x0, y0, x1, y1
    return rewritten(change)


def set_terminal(device_id: int, terminal_index: int) -> Callable[[Path], None]:
    def change(file: IndexedGeometryFile):
        entry = next(entry for entry in file.entries if entry.terminals)
        entry.terminals[0].device_id, entry.terminals[0].terminal_index = device_id, terminal_index
    return rewritten(change)


def last_entry_into_index(file: IndexedGeometryFile):
    file.entries[-1].length += 1


# NOTE: each part of the frame, at both ends; truncation anywhere moves the trailer; each kind of reference and
#       count of an index entry at its boundaries (0, 1 beyond, overlap by one byte), and the header
@pytest.mark.parametrize('corrupt,message', [
    (set_preamble(signature=b'\x89KGEO\r\n\x0a'), r"its preamble has the signature b'\\x89KGEO\\r\\n\\n'"),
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
    (set_end(trailer_with_unknown_field), 'the trailer has 1 fields unknown to kpex.layout.ExtractionGeometryTrailer'),
    (set_end(trailer_lacking_index_length), 'its trailer lacks index_length'),
    (set_trailer(sha256='A' * 64), "its trailer has no SHA256 digest: 'A{64}'"),
    (set_trailer(index_offset=0), 'its trailer locates the index at 0'),
    (lambda path: set_trailer(index_offset=path.stat().st_size - END_BYTES, index_length=0)(path),
     'its header or index differs from the digest of its trailer'),
    (set_trailer(index_offset=PREAMBLE.size + 1, index_length=0), 'which does not end at the trailer'),
    (lambda path: set_trailer(index_offset=PREAMBLE.size,
                              index_length=path.stat().st_size - END_BYTES - PREAMBLE.size)(path),
     f'the header at {PREAMBLE.size} lies beyond the end of its part of the file at {PREAMBLE.size}'),
    (set_trailer(sha256='0' * 64), 'its header or index differs from the digest of its trailer'),
    (flip_in_index, 'its header or index differs from the digest of its trailer'),
    (lambda path: flip(path, PREAMBLE.size + 3), 'its header or index differs from the digest of its trailer'),
    (unknown_field_in_header, 'the header has 1 fields unknown to kpex.layout.ExtractionGeometry'),
    (unknown_field_in_index, 'has 1 fields unknown to kpex.layout.ExtractionGeometryIndex'),
    (rewritten(with_shapes_in_header), 'its header has shapes, which are in its chunks only'),
    (rewritten(lambda f: setattr(f.header, 'schema_version', 2)), 'its header: unsupported schema version 2'),
    (rewritten(lambda f: setattr(f.header, 'connectivity_snapshot_sha256', '0' * 64)),
     f'its header: it is of the connectivity snapshot {"0" * 64}, not of {SNAPSHOT_SHA256}'),
    (set_entry(G, length=0), r'the chunk at \d+ has the length 0, not within 1 to 2147483647 bytes'),
    (set_entry(G, length=MAX_RECORD_MESSAGE_BYTES + 1), 'has the length 2147483648, not within 1 to 2147483647'),
    (rewritten(last_entry_into_index), r'is not after the previous record \(ending at \d+\) and before the index'),
    (rewritten(second_after_first), r'is not after the previous record'),
    (set_entry(G, offset=PREAMBLE.size + 1), 'is not after the previous record'),
    (set_entry(G, offset=2 ** 64 - 1), 'is not after the previous record'),
    (set_entry(G, sha256='0' * 63), "the digest of the chunk at .* is no SHA256 digest: '0{63}'"),
    (set_entry(G, layer_id=4), r'the chunk at \d+ is on layer 4, which the header lacks'),
    (set_entry(G, net_ids=[7]), r'the chunk at \d+ has shapes of net 7, which the top circuit of the snapshot lacks'),
    (set_entry(G, net_ids=[0]), 'has shapes of net 0, which the top circuit'),
    (set_entry(G, net_ids=[G, G]), r'the chunk at \d+ has the shapes of a net more than once'),
    (set_entry(G, net_ids=[], terminals=[]), r'the chunk at \d+ has neither net shapes nor terminal regions'),
    (set_terminal(3, 0), r'the chunk at \d+ has a region of device 3, which the top circuit of the snapshot lacks'),
    (set_terminal(1, 4), 'has a region of terminal 4 of device 1, which has 4 terminals'),
    (set_terminal(2, 1), 'has a region of terminal 1 of device 2, which is unconnected'),
    (rewritten(same_region_twice), r'the region of terminal \d of device \d on layer 2 is in the chunks at \d+ and'),
    (set_bounds(G, 1, 0, 0, 0), 'the bounds of the chunk at .* are inverted'),
    (set_bounds(G, 0, 1, 0, 0), 'the bounds of the chunk at .* are inverted'),
])
def test_corrupt_file_is_rejected_on_opening(tmp_path: Path, corrupt: Callable[[Path], None], message: str):
    path = write(tmp_path / 'geometry.pbi', shapes())
    corrupt(path)
    with pytest.raises(ArtifactError, match=f"Invalid indexed extraction geometry '.*': .*{message}"):
        open_reader(path)


def test_geometry_of_another_snapshot_is_rejected(small_chunks: Path):
    with pytest.raises(ArtifactError, match=f'its header: it is of the connectivity snapshot {SNAPSHOT_SHA256}'):
        IndexedExtractionGeometryReader(small_chunks, snapshot(), '0' * 64)


def test_missing_file_is_rejected(tmp_path: Path):
    with pytest.raises(ArtifactError, match="Cannot read indexed extraction geometry '.*missing.pbi'"):
        open_reader(tmp_path / 'missing.pbi')


def chunk_written_as(tmp_path: Path, chunk: ExtractionGeometryChunk) -> Path:
    """
    :return: a file of the header of shapes() and the chunk, as another producer might write it
    """
    path = tmp_path / 'produced.pbi'
    header = IndexedGeometryFile.read(write(tmp_path / 'geometry.pbi', shapes())).header
    with path.open('wb') as stream:
        writer = IndexedExtractionGeometryWriter(stream)
        writer.write_header(header)
        writer.write_chunk(chunk)
        writer.close()
    return path


def chunk_of_g() -> ExtractionGeometryChunk:
    chunk = ExtractionGeometryChunk(layer_id=POLY)
    chunk.net_shapes.add(net_id=G).polygons.append(polygon(40, 0, 60, 0, 50, 90))
    return chunk


def with_entry(change: Callable[[ExtractionGeometryIndex.Chunk], None]) -> Callable[[Path], None]:
    return rewritten(lambda file: change(file.entries[0]))


def with_chunk(change: Callable[[ExtractionGeometryChunk], None]) -> Callable[[Path], None]:
    """Change the chunk, and its index entry so that its length and digest fit"""
    def corrupt(path: Path):
        file = IndexedGeometryFile.read(path)
        entry = file.entries[0]
        chunk = file.chunk(entry)
        change(chunk)
        data = chunk.SerializeToString(deterministic=True) if not isinstance(chunk, bytes) else chunk
        start = entry.offset - file.body_offset
        prefix = varint(entry.length)
        file.body = file.body[:start - len(prefix)] + varint(len(data)) + data + file.body[start + entry.length:]
        entry.offset += len(varint(len(data))) - len(prefix)
        entry.length = len(data)
        entry.sha256 = hashlib.sha256(data).hexdigest()
        file.write(path)
    return corrupt


def unknown_field_in_chunk(path: Path):
    file = IndexedGeometryFile.read(path)
    entry = file.entries[0]
    start = entry.offset - file.body_offset
    data = unknown_field(file.body[start:start + entry.length])
    file.body = file.body[:start - 1] + varint(len(data)) + data + file.body[start + entry.length:]
    entry.length, entry.sha256 = len(data), hashlib.sha256(data).hexdigest()
    file.write(path)


def shift_entry_by_one(file: IndexedGeometryFile):
    # NOTE: the record of the chunk starts a byte later, where its message starts
    entry = file.entries[0]
    file.body = file.body[:entry.offset - file.body_offset] + b'\0' + file.body[entry.offset - file.body_offset:]
    entry.offset += 1


# NOTE: what passes the checks on opening but not those of reading the chunk: the content of the chunk against its
#       entry, and against the contract of the shapes
@pytest.mark.parametrize('chunk,corrupt,message', [
    (chunk_of_g(), lambda path: flip(path, IndexedGeometryFile.read(path).entries[0].offset + 2),
     r'the chunk at \d+ differs from its digest'),
    (chunk_of_g(), rewritten(shift_entry_by_one), r'the chunk at \d+ is not preceded by its length'),
    (chunk_of_g(), unknown_field_in_chunk,
     r'the chunk at \d+ has 1 fields unknown to kpex.layout.ExtractionGeometryChunk'),
    (chunk_of_g(), with_chunk(lambda c: setattr(c, 'layer_id', DIFF)), r'is on layer 2, its index entry on 1'),
    (chunk_of_g(), with_entry(lambda e: e.net_ids.append(S)),
     r'has the shapes of nets \[2\], its index entry of \[2, 1\]'),
    (chunk_of_g(), with_chunk(lambda c: c.net_shapes.add(net_id=S)),
     r'has the shapes of nets \[2, 1\], its index entry'),
    (chunk_of_g(), with_entry(lambda e: e.terminals.add(device_id=1, terminal_index=1)),
     r'has the regions of terminals \[\], its index entry of \[\(1, 1\)\]'),
    (chunk_of_g(), with_entry(lambda e: setattr(e.bounds.upper_right, 'y', 91)),
     r'has the bounds GridBox\(lower_left=\(40, 0\), upper_right=\(60, 90\)\), its index entry .*\(60, 91\)'),
    (chunk_of_g(), with_entry(lambda e: e.ClearField('bounds')), r'its index entry None'),
    (chunk_of_g(), with_chunk(lambda c: c.net_shapes[0].polygons[0].outer.points.pop()),
     r'the chunk at \d+: a polygon of net 2 on layer 1 has an outer ring of 2 points, not at least 3'),
    (ExtractionGeometryChunk(layer_id=POLY, terminal_regions=[ExtractionGeometry.TerminalRegion(
        device_id=1, terminal_index=1, layer_id=DIFF, polygons=[polygon(40, 0, 60, 0, 50, 40)])]),
     lambda path: None, r'the region of terminal 1 of device 1 is on layer 2, not on that of its chunk, 1'),
    (ExtractionGeometryChunk(layer_id=POLY, terminal_regions=[ExtractionGeometry.TerminalRegion(
        device_id=1, terminal_index=1, layer_id=POLY, polygons=[polygon(40, 0, 60, 0, 40, 0)])]),
     lambda path: None, r'a polygon of terminal 1 of device 1 on layer 1 has an outer ring that passes the point'),
])
def test_corrupt_chunk_is_rejected_on_reading(tmp_path: Path, chunk: ExtractionGeometryChunk,
                                              corrupt: Callable[[Path], None], message: str):
    path = chunk_written_as(tmp_path, chunk)
    corrupt(path)
    with open_reader(path) as reader:
        with pytest.raises(ArtifactError, match=f"Invalid indexed extraction geometry '.*': .*{message}"):
            reader.read()
