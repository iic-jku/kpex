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

"""Exclusions saved from a layout are those prepared from it"""

from typing import Dict

import allure
import klayout.db as kdb
import pytest

from kpex.common.extraction_exclusions import validate_extraction_exclusions
from kpex.klayout.extraction_exclusions import export_extraction_exclusions, restore_exclusions
from kpex.rcx25.exclusion import BlockKind, BlockLabel, ExcludedBlock, Exclusions
from tests.common.connectivity_snapshot_test import device, snapshot
from kpex_protobuf.kpex.layout.extraction_exclusions_pb2 import ExtractionExclusions

pytestmark = allure.parent_suite('Unit Tests')


@pytest.mark.parametrize('ports_at_markers', [False, True])
def test_restored_blocks_have_the_shapes_layers_and_shared_regions_of_the_saved_ones(ports_at_markers: bool):
    # NOTE: the blocks the frontend makes: a marker on each layer, one on some layers, which share its region, one of
    #       a capacitance pair, and a cut cell, whose layers of the same shapes share a region
    #       (see blocks_of_cut_cells), with a layer that --cut-keep-net emptied, a label, and a device, and the labels
    #       outside, of the same text at two positions. Its boxes touch at a corner, so that the merged polygon passes
    #       the point twice, which a saved polygon may not. The marker mode of the settings, not the file, decides
    #       whether the markers have ports, which a cut cell always has, and a marker of a capacitance pair never
    on_some_layers = kdb.Region(kdb.Box(200, 0, 300, 100))
    pair = kdb.Region(kdb.Box(400, 0, 500, 100))
    diffusion = kdb.Region(kdb.Box(0, 200, 10, 210))
    cut = kdb.Region([kdb.Box(0, 200, 10, 210), kdb.Box(10, 210, 20, 220)]).merged()
    blocks = [
        ExcludedBlock('m0', kdb.Region(kdb.Box(0, 0, 100, 100)), ports=ports_at_markers),
        ExcludedBlock('m1', on_some_layers, layer_regions={'met1': on_some_layers, 'met2': on_some_layers},
                      ports=ports_at_markers),
        ExcludedBlock('m2', pair, layer_regions={'met1': pair, 'met2': pair},
                      capacitance_pair=frozenset({'met1', 'met2'})),
        ExcludedBlock('X_1', cut, layer_regions={'ndiff': diffusion, 'pdiff': diffusion, 'met1': cut,
                                                 'met2': kdb.Region()},
                      ports=True, kind=BlockKind.CUT, labels=[BlockLabel('A', kdb.Point(5, 205), 'met1')]),
    ]
    assert len(list(cut.each())) == 1
    exclusions = Exclusions(blocks, 'VSUBS')
    connectivity = snapshot()
    exclusions.removed_device_blocks = {device(connectivity).id: 3}
    exclusions.labels_of_rest = {('A', kdb.Point(-5, 0)), ('A', kdb.Point(5, 0)), ('B', kdb.Point(0, 0))}

    message = export_extraction_exclusions(exclusions)
    validate_extraction_exclusions(message, connectivity, {'ndiff', 'pdiff', 'met1', 'met2'})
    restored = restore_exclusions(message, 'VSUBS', ports_at_markers)

    assert restored.substrate_layer_name == 'VSUBS'
    assert restored.removed_device_blocks == exclusions.removed_device_blocks
    assert restored.labels_of_rest == exclusions.labels_of_rest
    assert restored.bbox == exclusions.bbox
    for original, block in zip(blocks, restored.blocks, strict=True):
        assert (block.name, block.kind, block.ports, block.capacitance_pair, block.labels) == \
               (original.name, original.kind, original.ports, original.capacitance_pair, original.labels)
        assert (block.region ^ original.region).is_empty()
        assert (block.layer_regions is None) == (original.layer_regions is None)
        layer_regions: Dict[str, kdb.Region] = block.layer_regions or {}
        assert layer_regions.keys() == (original.layer_regions or {}).keys()
        for layer_name, region in layer_regions.items():
            assert (region ^ original.layer_regions[layer_name]).is_empty(), layer_name
    m1, x1 = restored.blocks[1], restored.blocks[3]
    assert m1.layer_regions['met1'] is m1.layer_regions['met2'] is m1.region
    assert x1.layer_regions['ndiff'] is x1.layer_regions['pdiff']
    assert x1.layer_regions['met1'] is x1.region
    assert x1.layer_regions['met2'].is_empty()


# NOTE: the IDs of the devices of a snapshot have 64 bits, so a removed device may have an ID just beyond 32 bits
@pytest.mark.parametrize('device_id', [(1 << 32) - 1, 1 << 32, (1 << 64) - 1])
def test_removed_device_keeps_an_id_of_the_snapshot(device_id: int):
    connectivity = snapshot()
    device(connectivity).id = device_id
    cut = kdb.Region(kdb.Box(0, 0, 10, 10))
    exclusions = Exclusions([ExcludedBlock('X_1', cut, layer_regions={'met1': cut}, ports=True, kind=BlockKind.CUT)],
                            'VSUBS')
    exclusions.removed_device_blocks = {device_id: 0}

    message = ExtractionExclusions.FromString(export_extraction_exclusions(exclusions).SerializeToString())
    validate_extraction_exclusions(message, connectivity, {'met1'})
    assert restore_exclusions(message, 'VSUBS', False).removed_device_blocks == {device_id: 0}
