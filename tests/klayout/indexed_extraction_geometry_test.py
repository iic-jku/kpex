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

"""The extraction geometries of layouts, written as indexed files: read whole, and by net and layer."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import re
from typing import List, Tuple
import weakref

import allure
from google.protobuf import text_format
import pytest

from examples.indexed_geometry import dump_geometry
from kpex.common.connectivity_snapshot import snapshot_top_circuit
from kpex.common.extraction_geometry import InMemoryExtractionGeometry
from kpex.common.indexed_extraction_geometry import (
    GeometrySelection, IndexedExtractionGeometryReader, write_indexed_extraction_geometry,
)
from kpex.klayout.extraction_geometry import ExtractionGeometryExport, ExtractionGeometryRegions
from kpex_protobuf.kpex.layout.extraction_geometry_pb2 import ExtractionGeometry
from tests.common.connectivity_snapshot_test import REPO_DIR
from tests.common.indexed_files import ReadLog
from tests.common.indexed_geometry import IndexedGeometryFile, WeaklyReferencedList, canonical, selected
from tests.common.pdk_test_config import PDKName
from tests.klayout.extraction_geometry_test import exported, prepared, tech_info

pytestmark = [allure.parent_suite('Unit Tests'), allure.tag('2.5D', 'Extraction geometry')]

# Small enough that nets span several chunks of a layer
CHUNK_BYTES = 256

A21O = ('sg13g2_a21o_1', 'sg13g2_a21o_1.gds.gz')


# NOTE: the geometric features that the file must keep, from tests.klayout.extraction_geometry_test
@pytest.mark.parametrize('pdk,design', [
    # MOSFETs, with gate regions whose contacts make the channels, and supply nets on several layers
    (PDKName.IHP_SG13G2, A21O),
    (PDKName.SKY130A, ('inv', 'inv.gds.gz')),
    # polygons with holes (ring vias), and diagonal edges
    (PDKName.IHP_SG13G2, ('test_patterns', 'r_ptap_ring_via_stack.gds.gz')),
    (PDKName.IHP_SG13G2, ('test_patterns', 'exclusion_wire_through_octagon.gds.gz')),
    # guard rings, whose holes the layout has as cutlines
    (PDKName.IHP_SG13G2, ('test_patterns', 'cap_svaricap_nwell_guard_ring.gds.gz')),
], ids=lambda value: value[-1] if isinstance(value, tuple) else None)
def test_layout_geometry_reads_back_whole_and_by_net_and_layer(tmp_path: Path, pdk: PDKName,
                                                                design: Tuple[str, ...]):
    snapshot, snapshot_sha256, geometry = exported(prepared(pdk, design, blackbox=False))
    path = tmp_path / write_indexed_extraction_geometry(tmp_path / 'geometry.pbi', tmp_path, geometry, snapshot,
                                                        snapshot_sha256, chunk_bytes=CHUNK_BYTES).path
    chunks_by_net_and_layer = Counter((net_id, entry.index_entry.layer_id)
                                      for entry in IndexedGeometryFile.read(path).entries
                                      for net_id in entry.index_entry.net_ids)
    for layer in geometry.layers:
        for net_shapes in layer.net_shapes:
            if len(net_shapes.polygons) > 1 and net_shapes.ByteSize() > CHUNK_BYTES:
                assert chunks_by_net_and_layer[(net_shapes.net_id, layer.id)] > 1, (net_shapes.net_id, layer.id)

    with IndexedExtractionGeometryReader(path, snapshot, snapshot_sha256) as reader:
        whole = reader.read()
        assert canonical(whole) == canonical(geometry)
        # The channels come from the contacts of the gate regions, which a chunk must not divide
        tech = tech_info(pdk)
        assert (ExtractionGeometryRegions(reader, snapshot, tech).mos_channels ^
                ExtractionGeometryRegions(InMemoryExtractionGeometry(geometry), snapshot, tech).mos_channels).is_empty()

        selections = [GeometrySelection(layer_ids=frozenset({layer.id})) for layer in geometry.layers]
        selections += [GeometrySelection(net_ids=frozenset({net.id})) for net in snapshot_top_circuit(snapshot).nets]
        selections += [GeometrySelection(net_ids=frozenset({net_id}), layer_ids=frozenset({layer_id}))
                       for net_id, layer_id in chunks_by_net_and_layer]
        for selection in selections:
            assert canonical(reader.read(selection)) == canonical(selected(geometry, snapshot, selection)), selection


def test_selection_of_the_example_has_shapes(tmp_path: Path, capsys: pytest.CaptureFixture):
    # NOTE: the design, net and layer of examples/indexed_geometry/README.md, which a run must have
    readme = (REPO_DIR / 'examples' / 'indexed_geometry' / 'README.md').read_text(encoding='utf-8')
    run = re.search(r'--pdk (\S+) .*?--layout testdata/designs/[^/\s]+/([^/\s]+)/(\S+)', readme, re.DOTALL)
    assert run, 'the example runs no layout of the tests'
    pdk, cell, gds = run.groups()
    net_name, layer_name = re.search(r'--net (\S+) --layer (\S+)', readme).groups()
    snapshot, snapshot_sha256, geometry = exported(prepared(PDKName(pdk), (cell, gds), blackbox=False))
    snapshot_path = tmp_path / 'connectivity.pb'
    snapshot_path.write_bytes(snapshot.SerializeToString(deterministic=True))
    path = tmp_path / write_indexed_extraction_geometry(tmp_path / 'geometry.pbi', tmp_path, geometry, snapshot,
                                                        snapshot_sha256).path
    code = dump_geometry.main([str(path), '--connectivity', str(snapshot_path), '--net', net_name,
                               '--layer', layer_name])
    printed, error = capsys.readouterr()
    assert code == 0, error
    layers = text_format.Parse(printed, ExtractionGeometry()).layers
    assert [layer.lvs_layer_name for layer in layers if layer.net_shapes] == [layer_name]


# NOTE: terminal regions of MOSFETs on several layers, and polygons with holes, which the layers of a run's export
#       must have in the order of its message
@pytest.mark.parametrize('pdk,design', [
    (PDKName.IHP_SG13G2, A21O),
    (PDKName.IHP_SG13G2, ('test_patterns', 'cap_svaricap_nwell_guard_ring.gds.gz')),
], ids=lambda value: value[-1] if isinstance(value, tuple) else None)
def test_export_written_a_layer_at_a_time_is_the_file_of_its_message(tmp_path: Path, pdk: PDKName,
                                                                      design: Tuple[str, ...]):
    context = prepared(pdk, design, blackbox=False)
    snapshot, snapshot_sha256, geometry = exported(context)
    whole = write_indexed_extraction_geometry(tmp_path / 'whole.pbi', tmp_path, geometry, snapshot, snapshot_sha256)
    export = ExtractionGeometryExport(context, snapshot, snapshot_sha256, '0.0.0')
    streamed = export.write(tmp_path / 'streamed.pbi', tmp_path, snapshot, snapshot_sha256)
    assert (tmp_path / streamed.path).read_bytes() == (tmp_path / whole.path).read_bytes()
    assert streamed.sha256 == whole.sha256
    # NOTE: the polygons are released as they are written
    with pytest.raises(ValueError, match='the export has written and released its shapes'):
        export.message()


def test_export_makes_the_messages_of_a_layer_once_those_of_the_one_before_are_gone(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # NOTE: the export and its writer hold the messages of one layer at a time: the net shapes of each layer after
    #       the first are made once those of the layer before are released, which a weak reference tells
    context = prepared(PDKName.IHP_SG13G2, A21O, blackbox=False)
    snapshot, snapshot_sha256, geometry = exported(context)
    net_shapes = ExtractionGeometryExport._net_shapes
    made: List[weakref.ref] = []
    released: List[bool] = []

    def tracked(export: ExtractionGeometryExport, layer_id: int) -> List[ExtractionGeometry.NetShapes]:
        released.extend(reference() is None for reference in made)
        shapes = WeaklyReferencedList(net_shapes(export, layer_id))
        made[:] = [weakref.ref(shapes)]
        return shapes

    monkeypatch.setattr(ExtractionGeometryExport, '_net_shapes', tracked)
    export = ExtractionGeometryExport(context, snapshot, snapshot_sha256, '0.0.0')
    export.write(tmp_path / 'geometry.pbi', tmp_path, snapshot, snapshot_sha256)
    assert len(released) == len(geometry.layers) - 1 and all(released), released


def test_regions_read_only_the_chunks_of_what_they_convert(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # NOTE: #995: the extraction converts the layers of a GDS pair at a time, and the gate regions of the MOSFETs on
    #       the gate poly for their channels; a geometry in memory is the reference
    pdk = PDKName.IHP_SG13G2
    snapshot, snapshot_sha256, geometry = exported(prepared(pdk, A21O, blackbox=False))
    path = tmp_path / write_indexed_extraction_geometry(tmp_path / 'geometry.pbi', tmp_path, geometry, snapshot,
                                                        snapshot_sha256, chunk_bytes=CHUNK_BYTES).path
    file = IndexedGeometryFile.read(path)
    references = [entry.reference for entry in file.entries]
    layer_ids = {layer.lvs_layer_name: layer.id for layer in geometry.layers}
    tech = tech_info(pdk)
    in_memory = ExtractionGeometryRegions(InMemoryExtractionGeometry(geometry), snapshot, tech)
    gate_poly = tech.gds_pair(tech.gate_poly_layer.name)
    gate_layer_ids = {layer.id for layer in geometry.layers
                      if tech.gds_pair_for_computed_layer_name.get(layer.lvs_layer_name) == gate_poly}
    with IndexedExtractionGeometryReader(path, snapshot, snapshot_sha256) as reader:
        regions = ExtractionGeometryRegions(reader, snapshot, tech)
        log = ReadLog(monkeypatch)
        # The index has the layers with net shapes
        assert regions.lvs_layer_names_by_gds_pair == in_memory.lvs_layer_names_by_gds_pair
        assert log.ranges == []
        partial = 0
        for gds_pair, names in regions.lvs_layer_names_by_gds_pair.items():
            log.ranges.clear()
            shapes = regions.shapes_of_layer(gds_pair)
            ids = {layer_ids[name] for name in names}
            expected = {entry.reference.offset for entry in file.entries
                        if entry.index_entry.layer_id in ids and entry.index_entry.net_ids}
            assert log.records_read(references) == expected, gds_pair
            assert (shapes ^ in_memory.shapes_of_layer(gds_pair)).is_empty(), gds_pair
            partial += 1 < len(expected) < len(references)
        assert partial, 'no GDS pair has several chunks among others'
        log.ranges.clear()
        for gds_pair in regions.lvs_layer_names_by_gds_pair:
            regions.shapes_of_layer(gds_pair)
        assert log.ranges == [], 'converted again'

        assert gate_layer_ids
        log.ranges.clear()
        channels = regions.mos_channels
        assert log.records_read(references) == {entry.reference.offset for entry in file.entries
                                                if entry.index_entry.layer_id in gate_layer_ids and
                                                entry.index_entry.terminals}
        assert not channels.is_empty() and (channels ^ in_memory.mos_channels).is_empty()
