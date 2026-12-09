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

from typing import Dict, Tuple

import klayout.db as kdb
import klayout.pex as klp

from kpex.klayout.via_geometry import partition_via_cuts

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


def prepare_via_regions(tech: pb_RExtractorTech,
                        regions: Dict[int, kdb.Region]) -> Tuple[pb_RExtractorTech, Dict[int, kdb.Region]]:
    """Keep via connection points on the cut geometry, including rings and bent cuts.

    KLayout's RNetExtractor places each via connection at its bounding-box centre.
    For a ring this lies in the hole, outside both conductors (#717). Partition
    merged cuts using the same partition as exclusion classification. Manhattan
    cuts keep their centres on the via and preserve total area and conductance.
    Diagonal cuts still need metal enclosure against integer-centre rounding.
    Disable aggregation on partitioned layers to retain these connection points;
    a large merge distance can bridge holes even in ordinary via arrays. Ordinary
    arrays retain their requested merge distance. Caller-owned inputs stay unchanged.
    """
    result_tech = pb_RExtractorTech()
    result_tech.CopyFrom(tech)
    result_regions = dict(regions)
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
