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
The sidewall and fringe capacitances of the edges of rectilinear shapes, by the sweep along each edge (see edge_sweep),
in this process or split over several. Without KLayout, as each of these imports this module
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction
from functools import cached_property, lru_cache
import math
from typing import Any, Callable, Dict, Final, List, Optional, Sequence, Set, Tuple

from ...common.planar_geometry import GridPolygon, GridRectangle, GridSegment
from ...common.processes import results_of_processes
from ...types import LayerName
from ..extraction_results import EdgeCapacitances, SideOverlapCap, SidewallCap
from ..side_halo import edge_search_reach
from .edge_couplings import EdgeCouplings, FringeCoupling, SidewallCoupling
from .edge_strip_model import EdgeStripModel, FringePart
from .edge_sweep import EdgeFrame, EdgeInterval, EdgeSweep, RectangleIndex, SweptShape, edge_middle

EdgeOfShape = Tuple[int, GridSegment]  # with the index of its shape

# NOTE: the capacitances of an edge take about 0.1 ms, so a block some 30 ms, and a new process some 300 ms to start
EDGES_PER_BLOCK: Final[int] = 256
MIN_EDGES_PER_PROCESS: Final[int] = 2048


@dataclass(frozen=True)
class ShapeProperties:
    """
    The properties of the shapes of a kind (see SweptShape), e.g. their net
    """
    value_by_name: Dict[str, Any]

    def property(self, name: str) -> Any:
        """
        :return: None without the property, like that of a KLayout polygon
        """
        return self.value_by_name.get(name)


@dataclass(frozen=True)
class SweptLayout:
    """
    The shapes that the edges can reach, in database units
    """
    layer_names: Sequence[LayerName]  # from the bottom of the stack
    shapes: Sequence[SweptShape]
    properties_by_kind: Sequence[ShapeProperties]
    channels: Sequence[GridRectangle]  # of the transistors, whose gate edges have no fringe to the substrate there
    dbu: float
    halo_grid: Fraction


class SweptEdgeExtractor:
    """
    Adds the capacitances of the edges to the results of the couplings
    """

    def __init__(self, layout: SweptLayout, couplings: EdgeCouplings):
        self.layout = layout
        self.couplings = couplings
        self.reach = edge_search_reach(layout.halo_grid)

    @cached_property
    def sweep(self) -> EdgeSweep:
        return EdgeSweep(self.layout.shapes, len(self.layout.layer_names), self.reach)

    @cached_property
    def channels(self) -> RectangleIndex:
        return RectangleIndex(self.layout.channels)

    @cached_property
    def model(self) -> EdgeStripModel:
        layer_names, properties_by_kind = self.layout.layer_names, self.layout.properties_by_kind

        @lru_cache(maxsize=None)
        def sidewall_coupling(layer_index: int, kind: int, outside_kind: int) -> Optional[SidewallCoupling]:
            return self.couplings.sidewall(layer_names[layer_index], properties_by_kind[kind],
                                           properties_by_kind[outside_kind])

        @lru_cache(maxsize=None)
        def fringe_coupling(layer_index: int, kind: int,
                            outside_layer_index: int, outside_kind: int) -> Optional[FringeCoupling]:
            return self.couplings.fringe(layer_names[layer_index], properties_by_kind[kind],
                                         layer_names[outside_layer_index], properties_by_kind[outside_kind])

        return EdgeStripModel(dbu=self.layout.dbu, halo_dbu=float(self.layout.halo_grid),
                              layer_count=len(layer_names),
                              sidewall_coupling=sidewall_coupling, fringe_coupling=fringe_coupling)

    def extract(self, layer_indexes: Set[int], process_count: int):
        """
        The capacitances of the edges on the layers

        :param process_count: at most, as few edges take less time than to start a process. The results are the same
                              for any number, to the last bit
        """
        edges = list(self.sweep.edges(layer_indexes))
        process_count = min(process_count, len(edges) // MIN_EDGES_PER_PROCESS)
        if process_count < 2 or not self.couplings.can_leave_process:
            self.extract_edges(edges)
            return

        results = self.couplings.results
        net_names = {properties.property('net') for properties in self.layout.properties_by_kind}
        couplings = replace(self.couplings, results=results.for_edges_in_another_process(net_names))
        for capacitances in results_of_processes(_capacitances_of_blocks, (self.layout, couplings, layer_indexes),
                                                 task_count=math.ceil(len(edges) / EDGES_PER_BLOCK),
                                                 process_count=process_count):
            results.add_edge_capacitances(capacitances)

    def extract_edges(self, edges: Sequence[EdgeOfShape]):
        for shape_index, edge in edges:
            shape, frame = self.layout.shapes[shape_index], EdgeFrame(edge)
            intervals = list(self.sweep.intervals(shape_index, frame))
            if self.couplings.diagnostics.edge_neighborhoods:
                self.report_neighborhood(shape, edge, frame, intervals)
            for interval in intervals:
                if interval.stop - interval.start > 1:  # NOTE: the visitor skips the shorter ones, too
                    self.add_sidewalls(shape, frame, interval)
                    self.add_fringes(shape, frame, interval)

    def report_neighborhood(self, shape: SweptShape, edge: GridSegment, frame: EdgeFrame,
                            intervals: Sequence[EdgeInterval]):
        layer_names = self.layout.layer_names
        self.couplings.diagnostics.add_edge_neighborhood(
            inside_layer=layer_names[shape.layer_index], layer_names=layer_names, edge=edge,
            net=self.layout.properties_by_kind[shape.kind].property('net'),
            neighborhood=[((start, stop), {child_index: [frame.rectangle(start, stop, strip.near, strip.far).polygon()
                                                         for strip in strips]
                                           for child_index, strips in sorted(strips_by_child.items())})
                          for start, stop, strips_by_child in intervals])

    def add_sidewalls(self, shape: SweptShape, frame: EdgeFrame, interval: EdgeInterval):
        """
        :param shape: that the edge belongs to
        :param frame: of the edge
        """
        start, stop, _ = interval
        dbu, properties_by_kind = self.layout.dbu, self.layout.properties_by_kind
        for part in self.model.sidewall_parts(shape.layer_index, shape.kind, interval):
            cap = SidewallCap(key=part.coupling.key, cap_value=part.cap_value, distance=part.strip.near * dbu,
                              length=(stop - start) * dbu, tech_spec=part.coupling.tech_spec)
            if self.couplings.needs_geometry:
                cap.inside_edge = frame.segment(start, stop, 0)
                cap.outside_edge = frame.segment(start, stop, part.strip.near)
            self.couplings.add_sidewall(part.coupling, cap, properties_by_kind[shape.kind],
                                        properties_by_kind[part.strip.kind])

    def add_fringes(self, shape: SweptShape, frame: EdgeFrame, interval: EdgeInterval):
        """
        :param shape: that the edge belongs to
        :param frame: of the edge
        """
        start, stop, _ = interval
        properties_by_kind = self.layout.properties_by_kind
        parts = self.model.fringe_parts(shape.layer_index, shape.kind, interval)

        # NOTE: the fringe of a gate edge along the channel, over the source/drain,
        #       to the substrate or well beyond (#290)
        def is_to_substrate(part: FringePart) -> bool:
            return self.layout.layer_names[part.layer_index] == \
                self.couplings.tech_info.internal_substrate_layer_name

        if any(map(is_to_substrate, parts)) and self.channels.covers(*edge_middle(frame.segment(start, stop, 0))):
            parts = [part for part in parts if not is_to_substrate(part)]

        def lateral_shield() -> Optional[GridPolygon]:
            distance = self.model.lateral_distance(shape.layer_index, interval)
            return None if distance is None else frame.rectangle(start, stop, distance, self.reach).polygon()

        for part in parts:
            near, far = part.near, part.far
            cap = SideOverlapCap(key=part.coupling.key, cap_value=part.cap_value)
            if self.couplings.needs_geometry:
                cap.inside_edge = frame.segment(start, stop, 0)
                cap.outside_edge = frame.segment(start, stop, int((near + far) // 2))
                cap.near_edge = frame.segment(start, stop, near)
            self.couplings.add_fringe(part.coupling, cap, properties_by_kind[shape.kind],
                                      properties_by_kind[part.strip.kind],
                                      visible_part=lambda: frame.rectangle(start, stop, near, round(far)).polygon(),
                                      lateral_shield=lateral_shield)


def _capacitances_of_blocks(layout: SweptLayout, couplings: EdgeCouplings,
                            layer_indexes: Set[int]) -> Callable[[int], EdgeCapacitances]:
    """
    :param couplings: with the results of a process of its own (see SweptEdgeExtractor.extract)
    :return: gives the capacitances of a block of the edges by its index
    """
    extractor = SweptEdgeExtractor(layout, couplings)
    edges = list(extractor.sweep.edges(layer_indexes))

    def capacitances_of_block(block_index: int) -> EdgeCapacitances:
        start = block_index * EDGES_PER_BLOCK
        extractor.extract_edges(edges[start:start + EDGES_PER_BLOCK])
        return couplings.results.take_edge_capacitances()

    return capacitances_of_block
