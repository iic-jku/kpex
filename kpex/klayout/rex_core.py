#
# --------------------------------------------------------------------------------
# SPDX-FileCopyrightText: 2024 Martin Jan Köhler and Harald Pretl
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

from typing import Dict, List, Tuple

import klayout.db as kdb
import klayout.pex as klp

from kpex.klayout.via_geometry import (
    INTERIOR_CONTACT_SCALE, partition_via_cuts, via_contact, via_grid_scale, via_grid_transform,
)

from kpex_protobuf.kpex.klayout.r_extractor_tech_pb2 import RExtractorTech as pb_RExtractorTech


def klayout_r_extractor_tech(pb_tech: pb_RExtractorTech) -> klp.RExtractorTech:
    kly_tech = klp.RExtractorTech()
    kly_tech.skip_simplify = pb_tech.skip_simplify

    for pb_c in pb_tech.conductors:
        kly_c = klp.RExtractorTechConductor()
        kly_c.layer = pb_c.layer.id
        match pb_c.algorithm:
            case pb_RExtractorTech.Algorithm.ALGORITHM_SQUARE_COUNTING:
                kly_c.algorithm = klp.Algorithm.SquareCounting
            case pb_RExtractorTech.Algorithm.ALGORITHM_TESSELATION:
                kly_c.algorithm = klp.Algorithm.Tesselation
        kly_c.triangulation_min_b = pb_c.triangulation_min_b
        kly_c.triangulation_max_area = pb_c.triangulation_max_area
        kly_c.resistance = pb_c.resistance
        kly_tech.add_conductor(kly_c)

    for pb_v in pb_tech.vias:
        kly_v = klp.RExtractorTechVia()
        kly_v.cut_layer = pb_v.layer.id
        kly_v.bottom_conductor = pb_v.bottom_conductor.id
        kly_v.top_conductor = pb_v.top_conductor.id
        kly_v.resistance = pb_v.resistance
        kly_v.merge_distance = pb_v.merge_distance
        kly_tech.add_via(kly_v)

    return kly_tech


def _separate_conductor_point_contacts(metal: kdb.Region) -> kdb.Region:
    """A shared point has no conducting cross-section; a shared edge does."""
    if metal.is_box() or (metal.merged_semantics and metal.min_coherence):
        return metal
    if metal.merged_semantics:
        result = metal.dup()
        result.min_coherence = True
        return result

    # Raw regions retain each input shape separately. Split a pinched
    # outline within each shape without joining it to its neighbors.
    result = kdb.Region()
    result.merged_semantics = False
    for polygon in metal.each():
        result.insert(kdb.Region(polygon).merged(True, 0))
    return result


def prepare_via_regions(tech: pb_RExtractorTech,
                        regions: Dict[int, kdb.Region]) -> Tuple[pb_RExtractorTech, Dict[int, kdb.Region]]:
    """Keep via connection points on the cut geometry, including rings and bent cuts.

    KLayout's RNetExtractor places each via connection at its bounding-box centre.
    For a ring this lies in the hole, outside both conductors (#717). Partition
    merged cuts using the same partition as exclusion classification. Manhattan
    cuts keep their centres on the via and preserve total area and conductance.
    The extraction wrapper refines the grid for diagonal cuts.
    Disable aggregation on partitioned layers to retain these connection points;
    a large merge distance can bridge holes even in ordinary via arrays. Ordinary
    arrays retain their requested merge distance. Caller-owned inputs stay unchanged.
    """
    result_tech = pb_RExtractorTech()
    result_tech.CopyFrom(tech)
    result_regions = dict(regions)
    # Square counting also decomposes the metal itself (KLayout/klayout#2574).
    # Its contours must be simple regardless of the presence or shape of vias.
    for conductor in tech.conductors:
        layer = conductor.layer.id
        if layer in regions:
            result_regions[layer] = _separate_conductor_point_contacts(regions[layer])
    for via in result_tech.vias:
        region = regions.get(via.layer.id)
        if region is not None:
            pieces = partition_via_cuts(region)
            if not region.merged_semantics or pieces.count() != region.merged().count():
                # Re-merging the pieces would recreate the original ring.
                pieces.merged_semantics = False
                result_regions[via.layer.id] = pieces
                via.merge_distance = 0.0
    return result_tech, result_regions


def _via_ports(cuts: kdb.Region, scale: int) -> kdb.Region:
    """Encode the area and contact point consumed by RNetExtractor.create_via_ports.

    Without aggregation KLayout uses each polygon only for its area and box
    centre. Translate a private copy to encode an interior contact. Never use
    these copies for geometry operations, merging or exclusion footprints.
    """
    ports = kdb.Region()
    ports.merged_semantics = False
    for cut in cuts.each_merged():
        box = cut.bbox()
        offset = via_contact(cut, scale) - box.center()
        # At the negative grid limit even a one-step shift can underflow.
        if box.left + offset.x < kdb.Box.world().left or box.bottom + offset.y < kdb.Box.world().bottom:
            raise RuntimeError('Interior via contact exceeds KLayout coordinate limits')
        ports.insert(cut.moved(offset))
    return ports


def extract_resistor_network(tech: pb_RExtractorTech,
                             regions: Dict[int, kdb.Region],
                             vertex_ports: Dict[int, List[kdb.Point]],
                             polygon_ports: Dict[int, List[kdb.Polygon]],
                             dbu: float) -> klp.RNetwork:
    """Scale conductors, cuts and ports together while retaining physical units."""
    net_tech, net_regions = prepare_via_regions(tech, regions)
    cut_layers = {via.layer.id for via in net_tech.vias}.intersection(net_regions)
    scales = {layer: via_grid_scale(net_regions[layer].each_merged()) for layer in cut_layers}
    scale = max(scales.values(), default=1)
    if scale > 1:
        bounds = kdb.Box()
        for region in net_regions.values():
            bounds += region.bbox()
        for points in vertex_ports.values():
            for point in points:
                bounds += point
        for polygons in polygon_ports.values():
            for polygon in polygons:
                bounds += polygon.bbox()
        transform = via_grid_transform(bounds, scale)
        net_regions = {layer: region.transformed(transform) for layer, region in net_regions.items()}
        vertex_ports = {layer: [transform * point for point in points] for layer, points in vertex_ports.items()}
        polygon_ports = {layer: [polygon.transformed(transform) for polygon in polygons]
                         for layer, polygons in polygon_ports.items()}
        for layer, layer_scale in scales.items():
            if layer_scale >= INTERIOR_CONTACT_SCALE:
                net_regions[layer] = _via_ports(net_regions[layer], scale)
                for via in net_tech.vias:
                    if via.layer.id == layer:
                        via.merge_distance = 0.0
        dbu /= scale
    return klp.RNetExtractor(dbu).extract(klayout_r_extractor_tech(net_tech), net_regions,
                                         vertex_ports, polygon_ports)
