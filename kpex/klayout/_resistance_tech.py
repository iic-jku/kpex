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

"""Translate resistance materials and KLayout solver settings to the existing request."""

import dataclasses
from dataclasses import dataclass
import sys
from typing import Callable, Dict, Optional, Union

from kpex.rcx25.r._materials import Conductor, RExtractionTechError, ResistanceMaterials, Via
from kpex.util.number_range import DELAUNAY_B, NON_NEGATIVE_MICROMETERS, NON_NEGATIVE_SQUARE_MICROMETERS
from kpex_protobuf.kpex.klayout.r_extractor_tech_pb2 import RExtractorTech


@dataclass(frozen=True)
class KLayoutResistanceOptions:
    substrate_algorithm: RExtractorTech.Algorithm
    wire_algorithm: Optional[RExtractorTech.Algorithm]
    delaunay_b: float
    delaunay_amax: float  # µm²
    via_merge_distance: float  # µm
    skip_simplify: bool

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

    def populate(self, tech: RExtractorTech, materials: ResistanceMaterials, layer_id: Callable[[int, int], int]):
        """
        Adds one conductor or via per GDS pair, which stands for all LVS layers on it:
        KLayout joins each cut once per via of its layer, in parallel (#930)
        """
        def model(layer: Union[Conductor, Via]) -> Union[Conductor, Via]:
            return dataclasses.replace(layer, canonical_layer_name='', lvs_layer_name='')

        # Looking up a layer can allocate its ID. Visit the cut before either of its conductors.
        tech.skip_simplify = self.skip_simplify
        first_by_id: Dict[int, Union[Conductor, Via]] = {}
        for layer in materials.layers:
            identifier = layer_id(*layer.gds_pair)
            first = first_by_id.setdefault(identifier, layer)
            if first is not layer:
                if model(first) != model(layer):
                    raise RExtractionTechError(
                        f"{layer.canonical_layer_name} (LVS {layer.lvs_layer_name}): its resistance model differs "
                        f"from the one of LVS layer {first.lvs_layer_name}, on the same GDS pair {layer.gds_pair}, "
                        f"but the resistance extraction has one per GDS pair")
                continue
            match layer:
                case Conductor():
                    entry = tech.conductors.add()
                    entry.resistance = layer.sheet_resistance_ohms
                    # The default wire algorithm depends on each net's geometry.
                    algorithm = self.wire_algorithm if layer.is_wire else self.substrate_algorithm
                    if algorithm is not None:
                        entry.algorithm = algorithm
                    entry.triangulation_min_b = self.delaunay_b
                    entry.triangulation_max_area = self.delaunay_amax
                case Via():
                    entry = tech.vias.add()
                    entry.bottom_conductor.id = layer_id(*layer.bottom)
                    entry.top_conductor.id = layer_id(*layer.top)
                    entry.resistance = layer.resistance_ohm_um2
                    entry.merge_distance = self.via_merge_distance
                case _:
                    raise NotImplementedError(f"Preparing KLayout resistance technology for {layer!r}")
            entry.layer.id = identifier
            entry.layer.canonical_layer_name = layer.canonical_layer_name
            entry.layer.lvs_layer_name = layer.lvs_layer_name
