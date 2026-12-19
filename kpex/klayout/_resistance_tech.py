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

"""Translate the conductor and via layers of a resistance extraction and KLayout's settings to KLayout's input."""

from dataclasses import dataclass
import sys
from typing import Optional

from kpex.rcx25.r._materials import RExtractionTechError
from kpex.util.number_range import DELAUNAY_B, NON_NEGATIVE_MICROMETERS, NON_NEGATIVE_SQUARE_MICROMETERS
from kpex_protobuf.kpex.klayout.r_extractor_tech_pb2 import RExtractorTech
from kpex_protobuf.kpex.request.pex_request_pb2 import RExtractionLayers


@dataclass(frozen=True)
class KLayoutResistanceOptions:
    """
    The settings of KLayout's resistance extraction (klayout.pex)

    :param substrate_algorithm: how KLayout divides the wells, implants and substrate into resistors.
                                Square counting by default (https://github.com/KLayout/klayout/issues/2100)
    :param wire_algorithm: square counting or tessellation for every wire layer of every net,
                           rather than the choice by the geometry of each
    :param delaunay_b: of the triangulation, the minimum ratio of the shortest edge of a triangle to its circumradius
    :param delaunay_amax: of the triangulation, the maximum area of a triangle, in µm², 0 for none
    :param via_merge_distance: the maximum distance of the via cuts that KLayout merges, in µm
    :param skip_simplify: keep KLayout from simplifying the network
    """
    substrate_algorithm: RExtractorTech.Algorithm = RExtractorTech.ALGORITHM_SQUARE_COUNTING
    wire_algorithm: Optional[RExtractorTech.Algorithm] = None
    delaunay_b: float = 0.5
    delaunay_amax: float = 0.0  # µm²
    via_merge_distance: float = 0.0  # µm
    skip_simplify: bool = True

    def __post_init__(self):
        # Unknown enum numbers would silently select the native default algorithm.
        algorithms = (RExtractorTech.ALGORITHM_SQUARE_COUNTING, RExtractorTech.ALGORITHM_TESSELATION)
        for name, value in (('substrate_algorithm', self.substrate_algorithm), ('wire_algorithm', self.wire_algorithm)):
            if name == 'wire_algorithm' and value is None:
                continue
            if type(value) is not int or value not in algorithms:
                choices = ', '.join(RExtractorTech.Algorithm.Name(option) for option in algorithms)
                raise RExtractionTechError(f"{name} must be one of {choices}")
        for name, value, bounds in (('delaunay_b', self.delaunay_b, DELAUNAY_B),
                                    ('delaunay_amax', self.delaunay_amax, NON_NEGATIVE_SQUARE_MICROMETERS),
                                    ('via_merge_distance', self.via_merge_distance, NON_NEGATIVE_MICROMETERS)):
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or abs(value) > sys.float_info.max or value not in bounds):
                raise RExtractionTechError(f"{name} must be a finite number {bounds.text}")
        if not isinstance(self.skip_simplify, bool):
            raise RExtractionTechError("skip_simplify must be a boolean")

    def populate(self, tech: RExtractorTech, layers: RExtractionLayers):
        """:param layers: validated (see check_layers)"""
        K = RExtractionLayers.Conductor.Kind
        tech.skip_simplify = self.skip_simplify
        for conductor in layers.conductors:
            match conductor.kind:
                case K.KIND_WIRE:
                    algorithm = self.wire_algorithm
                case K.KIND_WELL | K.KIND_IMPLANT | K.KIND_SUBSTRATE:
                    algorithm = self.substrate_algorithm
                case _:
                    raise NotImplementedError(f"KLayout resistance algorithm for conductor kind {conductor.kind!r}")
            entry = tech.conductors.add()
            entry.layer.CopyFrom(conductor.layer)
            entry.resistance = conductor.sheet_resistance_ohm_per_square
            # The default wire algorithm depends on each net's geometry.
            if algorithm is not None:
                entry.algorithm = algorithm
            entry.triangulation_min_b = self.delaunay_b
            entry.triangulation_max_area = self.delaunay_amax
        for via in layers.vias:
            entry = tech.vias.add()
            entry.layer.CopyFrom(via.layer)
            entry.bottom_conductor.id = via.bottom_conductor.id
            entry.top_conductor.id = via.top_conductor.id
            entry.resistance = via.resistance_ohm_um2
            entry.merge_distance = self.via_merge_distance
