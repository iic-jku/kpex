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
from pathlib import Path
import re
import subprocess
import sys
from typing import Callable, Dict, Final, Iterable, Iterator, List, Optional, Tuple
import weakref

from google.protobuf.message import Message

import allure
from google.protobuf import text_format
import pytest

from examples.indexed_geometry import dump_geometry
from kpex.common.artifacts import ArtifactError
from kpex.common.connectivity_snapshot import read_connectivity_snapshot
from kpex.common.extraction_geometry import EXTRACTION_GEOMETRY_SCHEMA_VERSION
from kpex.common.indexed_extraction_geometry import (
    GeometrySelection, IndexedExtractionGeometryReader, IndexedExtractionGeometryWriter, LayerShapes,
    write_indexed_extraction_geometry, write_indexed_extraction_geometry_layers,
)
import kpex.common.indexed_extraction_geometry as indexed
from kpex.common.indexed_file import IndexedFileKind, IndexedFileWriter
from kpex.common.planar_geometry import GridBox
from kpex_protobuf.kpex.connectivity.connectivity_snapshot_pb2 import ExtractionConnectivity
from kpex_protobuf.kpex.geometry.planar_shapes_pb2 import Polygon2D
from kpex_protobuf.kpex.layout.extraction_geometry_pb2 import ExtractionGeometry
from kpex_protobuf.kpex.layout.indexed_extraction_geometry_pb2 import (
    ExtractionGeometryChunk, ExtractionGeometryChunkIndexEntry,
)
from tests.common.cli_runner import run_cli_process
from tests.common.connectivity_snapshot_test import REPO_DIR, snapshot as base_snapshot
from tests.common.extraction_geometry_test import polygon, ring
from tests.common.indexed_files import ReadLog, varint
from tests.common.indexed_geometry import (
    ChunkEntry, IndexedGeometryFile, WeaklyReferencedList, box_of, canonical, selected, terminal_net_ids, touch,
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


# NOTE: a unit at a time, a net across many chunks, and everything of a layer in one chunk
@pytest.mark.parametrize('chunk_bytes', [1, SMALL_CHUNK_BYTES, indexed.DEFAULT_CHUNK_BYTES])
def test_whole_geometry_reads_back(tmp_path: Path, chunk_bytes: int):
    path = write(tmp_path / 'geometry.pbi', shapes(), chunk_bytes)
    with open_reader(path) as reader:
        assert canonical(reader.read()) == canonical(shapes())
        assert canonical(reader.read(GeometrySelection())) == canonical(shapes())


def test_power_net_spans_many_chunks_each_within_their_size(small_chunks: Path):
    file = IndexedGeometryFile.read(small_chunks)
    with_b = [entry for entry in file.entries if B in entry.index_entry.net_ids]
    assert len(with_b) > 10
    for entry in file.entries:
        chunk = file.chunk(entry)
        units = sum(len(net_shapes.polygons) for net_shapes in chunk.net_shapes) + len(chunk.terminal_regions)
        assert entry.reference.length <= SMALL_CHUNK_BYTES or units == 1, 'only a single unit exceeds the chunk size'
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
        assert all(entry.reference.length <= chunk_bytes for entry in entries)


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
    relevant = {entry.reference.offset for entry in file.entries
                if (selection.layer_ids is None or entry.index_entry.layer_id in selection.layer_ids)
                and (selection.net_ids is None or
                     selection.net_ids & ({*entry.index_entry.net_ids} |
                                          {nets_of[(t.device_id, t.terminal_index)]
                                           for t in entry.index_entry.terminals}))
                and (selection.window is None or (entry.index_entry.HasField('bounds') and
                                                  touch(box_of(entry.index_entry.bounds), selection.window)))}
    assert log.records_read(entry.reference for entry in file.entries) == relevant


def test_empty_selections_read_no_chunk(small_chunks: Path, monkeypatch: pytest.MonkeyPatch):
    file = IndexedGeometryFile.read(small_chunks)
    with open_reader(small_chunks) as reader:
        log = ReadLog(monkeypatch)
        for selection in (GeometrySelection(net_ids=frozenset({E})), GeometrySelection(layer_ids=frozenset({MET1})),
                          GeometrySelection(net_ids=frozenset({G}), layer_ids=frozenset({DIFF})),
                          GeometrySelection(window=WINDOWS['one-unit-beyond']), GeometrySelection(net_ids=frozenset())):
            assert list(reader.chunks(selection)) == []
    assert log.records_read(entry.reference for entry in file.entries) == set()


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
    unrelated = [entry.reference for entry in file.entries if entry.index_entry.layer_id == DIFF]
    assert len(unrelated) > 10
    for reference in unrelated:
        data[reference.offset + reference.length - 1] ^= 0xFF
    path.write_bytes(bytes(data))
    with open_reader(path) as reader:
        selection = GeometrySelection(net_ids=frozenset({G}))
        assert canonical(reader.read(selection)) == canonical(expected(shapes(), selection))
        with pytest.raises(ArtifactError, match=r'the record at \d+ differs from its digest'):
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
# NOTE: the messages that the header and the chunks rebuild, which would lose the field, are checked themselves;
#       the writer of the file rejects a chunk with a copied message that has one, before the reader would
CHUNK_WITH_UNKNOWN_FIELD: Final[str] = ('a data record has 1 fields unknown to kpex.layout.ExtractionGeometryChunk, '
                                        'which the reader would reject')
UNKNOWN_FIELD_IN: Dict[str, Tuple[Callable[[ExtractionGeometry], Message], str]] = {
    'geometry': (lambda geometry: geometry, 'it has 1 fields unknown to kpex.layout.ExtractionGeometry'),
    'layer': (lambda geometry: geometry.layers[1],
              f'layer {DIFF} has 1 fields unknown to kpex.layout.ExtractionGeometry.Layer'),
    'net shapes': (lambda geometry: geometry.layers[1].net_shapes[0],
                   f'the shapes of net {S} on layer {DIFF} have 1 fields unknown to '
                   f'kpex.layout.ExtractionGeometry.NetShapes'),
    'point of a hole': (lambda geometry: geometry.layers[1].net_shapes[0].polygons[0].holes[0].points[0],
                        CHUNK_WITH_UNKNOWN_FIELD),
    'terminal region': (lambda geometry: geometry.terminal_regions[0], CHUNK_WITH_UNKNOWN_FIELD),
}


@pytest.mark.parametrize('message', UNKNOWN_FIELD_IN)
def test_geometry_with_unknown_fields_does_not_replace_the_earlier_file(tmp_path: Path, message: str):
    path = write(tmp_path / 'geometry.pbi', shapes())
    before = path.read_bytes()
    changed = shapes()
    accessor, problem = UNKNOWN_FIELD_IN[message]
    accessor(changed).MergeFromString(unknown_field(b''))
    with pytest.raises(ArtifactError, match=f"Invalid extraction geometry for '{re.escape(str(path))}': "
                                            f"{re.escape(problem)}$"):
        write(path, changed)
    assert path.read_bytes() == before
    assert sorted(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize('chunk_bytes', [0, -1])
def test_chunk_size_must_be_positive(tmp_path: Path, chunk_bytes: int):
    with pytest.raises(ValueError, match=f'the chunk size is not positive: {chunk_bytes} bytes'):
        write(tmp_path / 'geometry.pbi', shapes(), chunk_bytes)


def header_of(geometry: ExtractionGeometry) -> ExtractionGeometry:
    """:return: the metadata and the layers of the geometry, without their shapes"""
    header = ExtractionGeometry()
    header.CopyFrom(geometry)
    header.ClearField('terminal_regions')
    for layer in header.layers:
        layer.ClearField('net_shapes')
    return header


def layers_of(geometry: ExtractionGeometry) -> List[LayerShapes]:
    """:return: the shapes of each layer of the geometry, in its order"""
    return [LayerShapes(layer.id, layer.net_shapes,
                        [region for region in geometry.terminal_regions if region.layer_id == layer.id])
            for layer in geometry.layers]


def write_layers(path: Path, layers: Iterable[LayerShapes], header: Optional[ExtractionGeometry] = None) -> Path:
    header = header_of(shapes()) if header is None else header
    reference = write_indexed_extraction_geometry_layers(path, path.parent, header, layers, snapshot(), SNAPSHOT_SHA256,
                                                         chunk_bytes=SMALL_CHUNK_BYTES)
    return path.parent / reference.path


# NOTE: a producer has the layers in an order of its own, and none for a layer without shapes
@pytest.mark.parametrize('order', ['header', 'reversed', 'without-empty-layer'])
def test_layers_written_one_after_another_read_back_as_the_geometry(tmp_path: Path, order: str):
    layers = layers_of(shapes())
    if order == 'reversed':
        layers.reverse()
    elif order == 'without-empty-layer':
        layers = [layer for layer in layers if layer.layer_id != MET1]
    path = write_layers(tmp_path / 'geometry.pbi', iter(layers))
    with open_reader(path) as reader:
        assert canonical(reader.read()) == canonical(shapes())


def twice(layers: List[LayerShapes]) -> List[LayerShapes]:
    return layers + [LayerShapes(DIFF, (), ())]


def on_unknown_layer(layers: List[LayerShapes]) -> List[LayerShapes]:
    return layers + [LayerShapes(MET1 + 1, (), ())]


def with_region_of_another_layer(layers: List[LayerShapes]) -> List[LayerShapes]:
    poly, diff, met1 = layers
    return [LayerShapes(POLY, poly.net_shapes, ()), LayerShapes(DIFF, diff.net_shapes, [*diff.terminal_regions,
                                                                                       *poly.terminal_regions]), met1]


def with_net_twice_on_layer(layers: List[LayerShapes]) -> List[LayerShapes]:
    poly, diff, met1 = layers
    return [poly, LayerShapes(DIFF, [*diff.net_shapes, diff.net_shapes[0]], diff.terminal_regions), met1]


# NOTE: what only the order of the layers shows, after a valid layer, of which nothing must be written
@pytest.mark.parametrize('change,problem', [
    (twice, f'the shapes of layer {DIFF} come twice'),
    (on_unknown_layer, f'shapes are on layer {MET1 + 1}, which the geometry lacks'),
    (with_region_of_another_layer, f'the region of terminal 1 of device 1 is on layer {POLY}, not on that of its '
                                   f'shapes, {DIFF}'),
    (with_net_twice_on_layer, f"layer 'diff' has the shapes of net {S} more than once"),
], ids=['layer-twice', 'unknown-layer', 'region-of-another-layer', 'net-twice-on-layer'])
def test_invalid_layers_do_not_replace_the_earlier_file(tmp_path: Path, change: Callable[[List[LayerShapes]],
                                                                                          List[LayerShapes]],
                                                        problem: str):
    path = write(tmp_path / 'geometry.pbi', shapes())
    before = path.read_bytes()
    with pytest.raises(ArtifactError, match=f"Invalid extraction geometry for '{re.escape(str(path))}': "
                                            f"{re.escape(problem)}$"):
        write_layers(path, change(layers_of(shapes())))
    assert path.read_bytes() == before
    assert sorted(tmp_path.iterdir()) == [path]


def test_writer_releases_a_layer_before_it_takes_the_next(tmp_path: Path):
    # NOTE: so that a producer that releases its layers too has one at a time in memory: when the producer makes
    #       each layer after the first, the net shapes and terminal regions of the one before it are gone
    released: List[bool] = []

    def produce() -> Iterator[LayerShapes]:
        before: List[weakref.ref] = []
        for layer in layers_of(shapes()):
            released.extend(reference() is None for reference in before)
            net_shapes = WeaklyReferencedList(layer.net_shapes)
            regions = WeaklyReferencedList(layer.terminal_regions)
            before = [weakref.ref(net_shapes), weakref.ref(regions)]
            yield LayerShapes(layer.layer_id, net_shapes, regions)
            del net_shapes, regions

    path = write_layers(tmp_path / 'geometry.pbi', produce())
    assert released == [True] * 4
    with open_reader(path) as reader:
        assert canonical(reader.read()) == canonical(shapes())


def test_header_with_shapes_is_rejected_before_writing(tmp_path: Path):
    with pytest.raises(ValueError, match='the header has shapes, which belong to the layers'):
        write_layers(tmp_path / 'geometry.pbi', layers_of(shapes()), header=shapes())
    assert list(tmp_path.iterdir()) == []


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
for schema in ('layout.indexed_extraction_geometry_pb2', 'result.indexed_file_pb2'):
    assert 'kpex_protobuf.kpex.' + schema not in sys.modules, 'imports the schema eagerly: ' + schema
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

def entry_of(file: IndexedGeometryFile, net_id: int) -> ChunkEntry:
    return next(entry for entry in file.entries if net_id in entry.index_entry.net_ids)


def rewritten(change: Callable[[IndexedGeometryFile], None]) -> Callable[[Path], None]:
    def corrupt(path: Path):
        file = IndexedGeometryFile.read(path)
        change(file)
        file.write(path)
    return corrupt


def with_shapes_in_header(file: IndexedGeometryFile):
    file.header.layers[0].net_shapes.add(net_id=G).polygons.append(square(0, 0))


def same_region_twice(file: IndexedGeometryFile):
    entries = [entry for entry in file.entries if entry.index_entry.layer_id == DIFF]
    entry = next(entry for entry in entries if entry.index_entry.terminals)
    other = next(e for e in entries if e is not entry)
    other.index_entry.terminals.append(entry.index_entry.terminals[0])


def unknown_field(message: bytes) -> bytes:
    # NOTE: field 1000, varint 1, unknown to every message of the format
    return message + varint(1000 << 3) + varint(1)


def set_entry(net_id: int, **fields) -> Callable[[Path], None]:
    def change(file: IndexedGeometryFile):
        entry = entry_of(file, net_id).index_entry
        for name, value in fields.items():
            if isinstance(value, list):
                entry.ClearField(name)
                getattr(entry, name).extend(value)
            else:
                setattr(entry, name, value)
    return rewritten(change)


def set_bounds(net_id: int, x0: int, y0: int, x1: int, y1: int) -> Callable[[Path], None]:
    def change(file: IndexedGeometryFile):
        box = entry_of(file, net_id).index_entry.bounds
        box.lower_left.x, box.lower_left.y, box.upper_right.x, box.upper_right.y = x0, y0, x1, y1
    return rewritten(change)


def set_terminal(device_id: int, terminal_index: int) -> Callable[[Path], None]:
    def change(file: IndexedGeometryFile):
        entry = next(entry.index_entry for entry in file.entries if entry.index_entry.terminals)
        entry.terminals[0].device_id, entry.terminals[0].terminal_index = device_id, terminal_index
    return rewritten(change)


# NOTE: what the frame of the file leaves to the geometry (see tests.common.indexed_file_test): the header against
#       the snapshot, and each reference and count of an index entry at its boundaries (0, 1 beyond)
@pytest.mark.parametrize('corrupt,message', [
    (rewritten(with_shapes_in_header), 'its header has shapes, which are in its chunks only'),
    (rewritten(lambda f: setattr(f.header, 'schema_version', 2)), 'its header: unsupported schema version 2'),
    (rewritten(lambda f: setattr(f.header, 'connectivity_snapshot_sha256', '0' * 64)),
     f'its header: it is of the connectivity snapshot {"0" * 64}, not of {SNAPSHOT_SHA256}'),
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


def test_indexed_file_of_another_kind_is_rejected(tmp_path: Path):
    # NOTE: a file whose header would parse as an extraction geometry, too
    path = tmp_path / 'other.pbi'
    with path.open('wb') as stream:
        writer = IndexedFileWriter(stream, IndexedFileKind(name='other', header_type=ExtractionGeometry,
                                                           record_type=Polygon2D, index_entry_type=Polygon2D))
        writer.write_header(IndexedGeometryFile.read(write(tmp_path / 'geometry.pbi', shapes())).header)
        writer.write_record(square(0, 0), Polygon2D())
        writer.close()
    with pytest.raises(ArtifactError, match=f"Invalid indexed extraction geometry '{re.escape(str(path))}': "
                                            f"it is another kind of indexed file, with the types header "
                                            f"'kpex.layout.ExtractionGeometry', record 'kpex.geometry.Polygon2D'"):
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


def with_entry(change: Callable[[ExtractionGeometryChunkIndexEntry], None]) -> Callable[[Path], None]:
    return rewritten(lambda file: change(file.entries[0].index_entry))


def with_chunk(change: Callable[[ExtractionGeometryChunk], None]) -> Callable[[Path], None]:
    """Change the chunk, and its index record so that its length and digest fit"""
    def corrupt(path: Path):
        file = IndexedGeometryFile.read(path)
        chunk = file.chunk(file.entries[0])
        change(chunk)
        file.parts.replace_record(0, chunk.SerializeToString(deterministic=True))
        file.write(path)
    return corrupt


# NOTE: what passes the checks on opening but not those of reading the chunk: the content of the chunk against its
#       entry, and against the contract of the shapes
@pytest.mark.parametrize('chunk,corrupt,message', [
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
