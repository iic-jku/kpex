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
Check the exclusions of an extraction (see protos/kpex/layout/extraction_exclusions.proto) against their contract,
their connectivity snapshot and their technology, without KLayout
"""

from __future__ import annotations

from typing import Collection, Set, TYPE_CHECKING

from .connectivity_snapshot import snapshot_top_circuit
from .extraction_geometry import check_polygons
from kpex_protobuf.kpex.layout.extraction_exclusions_pb2 import ExtractionExclusions

if TYPE_CHECKING:
    from kpex_protobuf.kpex.connectivity.connectivity_snapshot_pb2 import ExtractionConnectivity


def validate_extraction_exclusions(exclusions: ExtractionExclusions, snapshot: ExtractionConnectivity,
                                   layer_names: Collection[str]):
    """
    :param snapshot: whose devices the exclusions refer to
    :param layer_names: of the technology, which the exclusions refer to
    :raise ValueError: naming the first violation of the contract
    """
    def check_layer_name(name: str, what: str):
        if name not in layer_names:
            raise ValueError(f"{what} is on layer '{name}', which the technology lacks")

    block_names: Set[str] = set()
    for index, block in enumerate(exclusions.blocks):
        what = f"block {index} '{block.name}'"
        if not block.name:
            raise ValueError(f'block {index} has no name')
        if block.name in block_names:
            raise ValueError(f'{what} has the name of another')
        block_names.add(block.name)
        if block.kind not in (ExtractionExclusions.BLOCK_KIND_MARKER, ExtractionExclusions.BLOCK_KIND_CUT):
            raise ValueError(f'{what} is of unsupported kind {block.kind}')
        if not block.polygons:
            raise ValueError(f'{what} has no polygons')
        check_polygons(block.polygons, what)
        if block.on_each_layer and block.layers:
            raise ValueError(f'{what} is on each layer, but has the shapes of {len(block.layers)} layers')
        layers: Set[str] = set()
        for layer in block.layers:
            check_layer_name(layer.layer_name, what)
            if layer.layer_name in layers:
                raise ValueError(f"{what} has the shapes of layer '{layer.layer_name}' more than once")
            layers.add(layer.layer_name)
            check_polygons(layer.polygons, f"{what} on layer '{layer.layer_name}'")
        pair = block.capacitance_pair_layer_names
        if pair:
            if block.kind != ExtractionExclusions.BLOCK_KIND_MARKER:
                raise ValueError(f"{what} leaves out the capacitances between {', '.join(pair)}, "
                                 f"which only a marker can")
            if len(pair) != 2 or pair[0] == pair[1]:
                raise ValueError(f"{what} leaves out the capacitances between {', '.join(pair)}, not two layers")
            for name in pair:
                check_layer_name(name, f'the capacitance pair of {what}')
        for label in block.labels:
            check_layer_name(label.layer_name, f"label '{label.text}' of {what}")

    device_ids = {device.id for device in snapshot_top_circuit(snapshot).devices}
    removed_ids: Set[int] = set()
    for removed in exclusions.removed_devices:
        if removed.device_id not in device_ids:
            raise ValueError(f'removed device {removed.device_id} is no device of the top circuit of the snapshot')
        if removed.device_id in removed_ids:
            raise ValueError(f'device {removed.device_id} is removed more than once')
        removed_ids.add(removed.device_id)
        if removed.block_index >= len(exclusions.blocks):
            raise ValueError(f'device {removed.device_id} is removed with block {removed.block_index}, '
                             f'of {len(exclusions.blocks)} blocks')
        if exclusions.blocks[removed.block_index].kind != ExtractionExclusions.BLOCK_KIND_CUT:
            raise ValueError(f'device {removed.device_id} is removed with block {removed.block_index}, '
                             f'which is no cut cell')
