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
from typing import Tuple

import allure
from google.protobuf import text_format
import pytest

from examples.indexed_geometry import dump_geometry
from kpex.common.connectivity_snapshot import snapshot_top_circuit
from kpex.common.indexed_extraction_geometry import (
    GeometrySelection, IndexedExtractionGeometryReader, write_indexed_extraction_geometry,
)
from kpex.klayout.extraction_geometry import ExtractionGeometryRegions
from kpex_protobuf.kpex.layout.extraction_geometry_pb2 import ExtractionGeometry
from tests.common.connectivity_snapshot_test import REPO_DIR
from tests.common.indexed_geometry import IndexedGeometryFile, canonical, selected
from tests.common.pdk_test_config import PDKName
from tests.klayout.extraction_geometry_test import exported, prepared, tech_info

pytestmark = [allure.parent_suite('Unit Tests'), allure.tag('2.5D', 'Extraction geometry')]

# Small enough that nets span several chunks of a layer
CHUNK_BYTES = 256


# NOTE: the geometric features that the file must keep, from tests.klayout.extraction_geometry_test
@pytest.mark.parametrize('pdk,design', [
    # MOSFETs, with gate regions whose contacts make the channels, and supply nets on several layers
    (PDKName.IHP_SG13G2, ('sg13g2_a21o_1', 'sg13g2_a21o_1.gds.gz')),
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
        assert (ExtractionGeometryRegions(whole, snapshot, tech).mos_channels ^
                ExtractionGeometryRegions(geometry, snapshot, tech).mos_channels).is_empty()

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
