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
"""
Random rectilinear layouts on the stack of tests.common.analytical_capacitance, the same ones for a seed

Most coordinates are on a coarse grid, so that edges line up, shapes of a net overlap or touch, and shapes of
different nets touch. Some are one or two database units beside it. As in LVS databases, shapes of a layer on
different nets, or with and without the mark of a device plate, may touch, but never overlap.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import random
from typing import Dict, List, Sequence, Tuple

import klayout.db as kdb

from kpex.rcx25.c.device_capacitor_plates import DeviceCapacitorPlates
from kpex.rcx25.exclusion import Exclusions, NetPiece
from kpex.tech_info import TechInfo
import kpex_protobuf.kpex.result.pex_result_pb2 as pex_result_pb2

from tests.common.analytical_capacitance import (
    Conductor, METAL_LAYERS, SUBSTRATE_LAYER, SUBSTRATE_NET, analytical_inputs, analytical_results,
)
from tests.common.capacitance_comparison import CapacitanceInputs
from tests.common.resistor_networks import add_wire_network

GRID = 250  # DBU
SIZE = 24  # of the layout, in GRID
NETS = ('A', 'B', 'C', SUBSTRATE_NET)

# NOTE: without a sidewall offset, the capacitance of touching shapes would be infinite
SEPARATED_LAYERS = ('m3',)


@dataclass(frozen=True)
class RandomLayout:
    conductors: Tuple[Conductor, ...]
    channels: Tuple[kdb.Box, ...]  # of transistors, on shapes of the lowest metal
    markers: Tuple[kdb.Box, ...]  # exclusion markers
    left_part: kdb.Box  # where net A is on another piece of the net than in the rest of the layout
    nodes: Dict[str, Tuple[Tuple[int, int], ...]]  # of the resistor networks, by net

    @classmethod
    def of_seed(cls, seed: int) -> RandomLayout:
        rng = random.Random(seed)

        # NOTE: the middle of an edge decides whether it is along a channel. Between two grid points, it rounds
        #       to another one after a quarter turn, so layouts with channels have even coordinates only
        has_channels = seed % 2 == 0
        offset = 2 if has_channels else 1

        def length(low: int, high: int) -> int:
            return rng.randint(low, high) * GRID + (rng.choice((-offset, offset)) if rng.random() < 0.15 else 0)

        def random_polygon() -> kdb.Polygon:
            left, bottom = length(0, SIZE - 2), length(0, SIZE - 2)
            shape = kdb.Box(left, bottom, left + length(1, 8), bottom + length(1, 8))
            hole = shape.enlarged(-GRID, -GRID)
            if rng.random() < 0.3 and not hole.empty() and hole.area() > 0:
                polygon = kdb.Polygon(shape)
                polygon.insert_hole(hole)
                return polygon
            return kdb.Polygon(shape)

        conductors: List[Conductor] = []
        for layer, count in ((SUBSTRATE_LAYER, 2), *((metal, 16) for metal in METAL_LAYERS)):
            on_layer: Dict[Tuple[str, bool], kdb.Region] = {}
            for _ in range(count):
                conductor = Conductor(layer, rng.choice(NETS), random_polygon(),
                                      is_device_plate=layer != SUBSTRATE_LAYER and rng.random() < 0.3)
                key = conductor.net, conductor.is_device_plate
                gap = 1 if layer in SEPARATED_LAYERS else 0
                region = kdb.Region(conductor.polygon.sized(gap) if gap else conductor.polygon)
                if all((region & other).is_empty() for k, other in on_layer.items() if k != key):
                    on_layer.setdefault(key, kdb.Region()).insert(conductor.polygon)
                    conductors.append(conductor)

        def random_box(low: int, high: int) -> kdb.Box:
            left, bottom = length(0, SIZE - low), length(0, SIZE - low)
            return kdb.Box(left, bottom, left + length(low, high), bottom + length(low, high))

        channels = []
        for conductor in conductors:
            if has_channels and conductor.layer == METAL_LAYERS[0] and conductor.polygon.is_box():
                gate = conductor.polygon.bbox()
                channels.append(kdb.Box(gate.left, gate.bottom + gate.height() // 4, gate.right, gate.top))
        # NOTE: not on the grid, where edges would often be as near to one node as to another one
        nodes = {net: tuple((rng.randrange(SIZE * GRID), rng.randrange(SIZE * GRID))
                            for _ in range(rng.randint(2, 4)))
                 for net in NETS[:2]}
        return cls(conductors=tuple(conductors), channels=tuple(channels),
                   markers=tuple(random_box(4, 12) for _ in range(2)),
                   left_part=kdb.Box(-GRID, -GRID, length(8, 16), 2 * SIZE * GRID), nodes=nodes)

    def transformed(self, trans: kdb.Trans) -> RandomLayout:
        def moved(x: int, y: int) -> Tuple[int, int]:
            point = trans * kdb.Point(x, y)
            return point.x, point.y

        return RandomLayout(conductors=tuple(conductor.transformed(trans) for conductor in self.conductors),
                            channels=tuple(trans * box for box in self.channels),
                            markers=tuple(trans * box for box in self.markers),
                            left_part=trans * self.left_part,
                            nodes={net: tuple(moved(*point) for point in points)
                                   for net, points in self.nodes.items()})

    def in_pieces(self) -> RandomLayout:
        """
        The conductors drawn in pieces, which overlap one another
        """
        size = 5 * GRID
        pieces: List[Conductor] = []
        for conductor in self.conductors:
            box = conductor.polygon.bbox()
            for left in range(box.left, box.right, size):
                for bottom in range(box.bottom, box.top, size):
                    window = kdb.Box(left, bottom, left + size + GRID // 2, bottom + size + GRID // 2)
                    pieces += [replace(conductor, polygon=piece.downcast())
                               for piece in (kdb.Region(conductor.polygon) & kdb.Region(window)).each()]
        return replace(self, conductors=tuple(pieces))

    def of_net(self, net: str) -> Dict[str, kdb.Region]:
        """
        :return: the shapes of the net by layer
        """
        return {layer: kdb.Region([c.polygon for c in self.conductors if c.net == net and c.layer == layer])
                for layer in (SUBSTRATE_LAYER, *METAL_LAYERS)}

    def exclusions(self) -> Exclusions:
        """
        :return: blocks of the markers, with net A in two pieces and net C, which nothing connects to the netlist
        """
        exclusions = Exclusions.from_region(kdb.Region(list(self.markers)), substrate_layer_name=SUBSTRATE_LAYER)
        left_part = kdb.Region(self.left_part)
        shapes = self.of_net('A')
        exclusions.pieces_by_net['A'] = [
            NetPiece('A#left', {layer: region & left_part for layer, region in shapes.items()}),
            NetPiece('A#right', {layer: region - left_part for layer, region in shapes.items()})]
        exclusions.floating_net_names = {'C'}
        return exclusions

    def inputs(self,
               technology: TechInfo,
               *,
               distribute_by_geometry: bool = False,
               with_exclusions: bool = False,
               device_net_pairs: Sequence[Tuple[str, str]] = (),
               scale_ratio_to_fit_halo: bool = True) -> CapacitanceInputs:
        """
        :param distribute_by_geometry: onto the nodes of the resistor networks, as in RC mode
        :param device_net_pairs: the nets of the plates of each device
        """
        r_result = pex_result_pb2.RExtractionResult()
        if distribute_by_geometry:
            for (net, points), layer in zip(self.nodes.items(), METAL_LAYERS):
                add_wire_network(r_result, net, layer, [(x, y, str(index) if index else net)
                                                        for index, (x, y) in enumerate(points)])
        results = analytical_results(exclusions=self.exclusions() if with_exclusions else None,
                                     distribute_by_geometry=distribute_by_geometry, r_result=r_result)
        return analytical_inputs(
            self.conductors, technology, results, mos_channels=kdb.Region(list(self.channels)).merged(),
            device_capacitor_plates=DeviceCapacitorPlates({frozenset(pair) for pair in device_net_pairs}),
            scale_ratio_to_fit_halo=scale_ratio_to_fit_halo)
