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
Save the exclusions of an extraction as prepared from a layout (see protos/kpex/layout/extraction_exclusions.proto),
and restore them without the layout
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Tuple

import klayout.db as kdb

from ..rcx25.exclusion import BlockKind, BlockLabel, ExcludedBlock, Exclusions, block_ports
from ..types import LayerName
from .extraction_geometry import klayout_point, klayout_polygon, polygon_message, simple_polygons
from kpex_protobuf.kpex.geometry.planar_shapes_pb2 import Point2D, Polygon2D
from kpex_protobuf.kpex.layout.extraction_exclusions_pb2 import ExtractionExclusions


def _block_kind_message(kind: BlockKind) -> int:
    match kind:
        case BlockKind.MARKER:
            return ExtractionExclusions.BLOCK_KIND_MARKER
        case BlockKind.CUT:
            return ExtractionExclusions.BLOCK_KIND_CUT
    raise NotImplementedError(f"Saving exclusion blocks of kind {kind}")


def _block_kind(kind: int) -> BlockKind:
    match kind:
        case ExtractionExclusions.BLOCK_KIND_MARKER:
            return BlockKind.MARKER
        case ExtractionExclusions.BLOCK_KIND_CUT:
            return BlockKind.CUT
    raise NotImplementedError(f"Restoring exclusion blocks of kind {kind}")


def _polygon_messages(region: kdb.Region) -> List[Polygon2D]:
    return [polygon_message(piece) for polygon in region.each() for piece in simple_polygons(polygon)]


def export_extraction_exclusions(exclusions: Exclusions) -> ExtractionExclusions:
    """
    :param exclusions: as prepared from the layout (see prepare_exclusions), in the coordinates of the geometry
    :return: their blocks, and of the cut cells their devices and the labels outside them
    """
    message = ExtractionExclusions()
    for block in exclusions.blocks:
        saved = message.blocks.add(name=block.name, kind=_block_kind_message(block.kind),
                                   polygons=_polygon_messages(block.region),
                                   on_each_layer=block.layer_regions is None)
        for layer_name, region in (block.layer_regions or {}).items():
            saved.layers.add(layer_name=layer_name, polygons=_polygon_messages(region))
        if block.capacitance_pair is not None:
            saved.capacitance_pair_layer_names.extend(sorted(block.capacitance_pair))
        for label in block.labels:
            saved.labels.add(text=label.text, position=Point2D(x=label.position.x, y=label.position.y),
                             layer_name=label.layer_name)
    for device_id, block_index in sorted(exclusions.removed_device_blocks.items()):
        message.removed_devices.add(device_id=device_id, block_index=block_index)
    for text, position in sorted(exclusions.labels_of_rest, key=lambda label: (label[0], label[1].x, label[1].y)):
        message.labels_outside_cut_cells.add(text=text, position=Point2D(x=position.x, y=position.y))
    return message


def restore_exclusions(message: ExtractionExclusions, substrate_layer_name: LayerName,
                       ports_at_markers: bool) -> Exclusions:
    """
    :param message: validated (see validate_extraction_exclusions)
    :param substrate_layer_name: see Exclusions
    :param ports_at_markers: whether a net that enters a marker has a port there, by the settings (see block_ports)
    :return: the exclusions as prepared from the layout, but without what the snapshot and geometry tell
             (see prepare_nets_of_exclusions), and without the cells of the cut cells, as their devices are known
    :raise ArtifactError: for a coordinate that KLayout can't represent
    """
    blocks: List[ExcludedBlock] = []
    for saved in message.blocks:
        what = f"exclusion block '{saved.name}'"
        # NOTE: the layers of a block with the same shapes share their region, as those of the layout do,
        #       since a region goes by its identity (see blocks_of_cut_cells)
        regions: Dict[Tuple[bytes, ...], kdb.Region] = {}

        def region_of(polygons: Iterable[Polygon2D], of: str) -> kdb.Region:
            polygons = list(polygons)
            key = tuple(polygon.SerializeToString(deterministic=True) for polygon in polygons)
            if key not in regions:
                regions[key] = kdb.Region([klayout_polygon(polygon, of) for polygon in polygons]).merged()
            return regions[key]

        layer_regions = None if saved.on_each_layer else \
            {layer.layer_name: region_of(layer.polygons, f"{what} on layer '{layer.layer_name}'")
             for layer in saved.layers}
        kind = _block_kind(saved.kind)
        capacitance_pair = frozenset(saved.capacitance_pair_layer_names) or None
        blocks.append(ExcludedBlock(
            name=saved.name,
            region=region_of(saved.polygons, what),
            layer_regions=layer_regions,
            capacitance_pair=capacitance_pair,
            ports=block_ports(kind, capacitance_pair, ports_at_markers),
            kind=kind,
            labels=[BlockLabel(label.text, klayout_point(label.position, f"Label '{label.text}' of {what}"),
                               label.layer_name)
                    for label in saved.labels]))
    exclusions = Exclusions(blocks, substrate_layer_name)
    exclusions.removed_device_blocks = {removed.device_id: removed.block_index for removed in message.removed_devices}
    exclusions.labels_of_rest = {(label.text, klayout_point(label.position, f"Label '{label.text}' outside cut cells"))
                                 for label in message.labels_outside_cut_cells}
    return exclusions
