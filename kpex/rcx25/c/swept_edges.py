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
one part of the layout after the other (see layout_parts), in this process or in several. Without KLayout, as each of
these imports this module
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction
from functools import cached_property, lru_cache
from typing import Any, Callable, Dict, Final, Optional, Sequence

from ...common.planar_geometry import GridPolygon, GridSegment
from ...common.processes import results_of_processes
from ...types import LayerName
from ..extraction_results import EdgeCapacitances, SideOverlapCap, SidewallCap
from ..side_halo import edge_search_reach
from .edge_couplings import EdgeCouplings, FringeCoupling, SidewallCoupling
from .edge_strip_model import EdgeStripModel, FringePart
from .edge_sweep import EdgeFrame, EdgeInterval, EdgeSweep, RectangleIndex, SweptShape, edge_middle
from .layout_parts import LayoutPart, layout_parts

# NOTE: the capacitances of an edge take 0.2 to 0.8 ms, so a full part about 1 s, and a new process some 300 ms to start
MAX_EDGES_PER_PART: Final[int] = 2048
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
class SweptEdgeExtractor:
    """
    Adds the capacitances of the edges to the results of the couplings
    """
    layer_names: Sequence[LayerName]  # from the bottom of the stack
    properties_by_kind: Sequence[ShapeProperties]
    dbu: float
    halo_grid: Fraction
    couplings: EdgeCouplings

    @property
    def reach(self) -> int:
        return edge_search_reach(self.halo_grid)

    def extract(self, layout: LayoutPart, process_count: int):
        """
        The capacitances of all edges of the layout

        :param process_count: at most, as few edges take less time than to start a process. The results are the same
                              for any number, to the last bit, as each adds up the same parts in the same order
        """
        parts = layout_parts(layout, self.reach, MAX_EDGES_PER_PART)
        process_count = min(process_count, layout.edge_count() // MIN_EDGES_PER_PROCESS)
        if process_count < 2 or not self.couplings.can_leave_process:
            for part in parts:
                _PartExtractor(self, part).extract()
            return

        results = self.couplings.results
        net_names = {properties.property('net') for properties in self.properties_by_kind}
        couplings = replace(self.couplings, results=results.for_edges_in_another_process(net_names))
        for capacitances in results_of_processes(_capacitances_of_parts, (replace(self, couplings=couplings),),
                                                 tasks=parts, process_count=process_count):
            results.add_edge_capacitances(capacitances)


def _capacitances_of_parts(extractor: SweptEdgeExtractor) -> Callable[[LayoutPart], EdgeCapacitances]:
    """
    :param extractor: whose couplings have the results of a process of its own (see SweptEdgeExtractor.extract)
    :return: gives the capacitances of a part of the layout
    """
    def capacitances_of_part(part: LayoutPart) -> EdgeCapacitances:
        _PartExtractor(extractor, part).extract()
        return extractor.couplings.results.take_edge_capacitances()

    return capacitances_of_part


class _PartExtractor:
    """
    Adds the capacitances of the edges of a part of the layout. It knows only the couplings there, as those between all
    nets of a large layout take much memory
    """

    def __init__(self, extractor: SweptEdgeExtractor, part: LayoutPart):
        self.layer_names = extractor.layer_names
        self.properties_by_kind = extractor.properties_by_kind
        self.dbu = extractor.dbu
        self.halo_grid = extractor.halo_grid
        self.couplings = extractor.couplings
        self.reach = extractor.reach
        self.shapes = part.shapes
        self.sweep = EdgeSweep(part.shapes, len(self.layer_names), self.reach)
        self.channels = RectangleIndex(part.channels)

    @cached_property
    def model(self) -> EdgeStripModel:
        # NOTE: the functions don't refer to this object, which so frees the couplings as soon as its part is done
        layer_names, properties_by_kind, couplings = self.layer_names, self.properties_by_kind, self.couplings

        @lru_cache(maxsize=None)
        def sidewall_coupling(layer_index: int, kind: int, outside_kind: int) -> Optional[SidewallCoupling]:
            return couplings.sidewall(layer_names[layer_index], properties_by_kind[kind],
                                      properties_by_kind[outside_kind])

        @lru_cache(maxsize=None)
        def fringe_coupling(layer_index: int, kind: int,
                            outside_layer_index: int, outside_kind: int) -> Optional[FringeCoupling]:
            return couplings.fringe(layer_names[layer_index], properties_by_kind[kind],
                                    layer_names[outside_layer_index], properties_by_kind[outside_kind])

        return EdgeStripModel(dbu=self.dbu, halo_dbu=float(self.halo_grid), layer_count=len(layer_names),
                              sidewall_coupling=sidewall_coupling, fringe_coupling=fringe_coupling)

    def extract(self):
        for shape_index, shape in enumerate(self.shapes):
            for edge in shape.edges:
                frame = EdgeFrame(edge)
                intervals = list(self.sweep.intervals(shape_index, frame))
                if self.couplings.diagnostics.edge_neighborhoods:
                    self.report_neighborhood(shape, edge, frame, intervals)
                for interval in intervals:
                    if interval.stop - interval.start > 1:  # NOTE: the visitor skips the shorter ones, too
                        self.add_sidewalls(shape, frame, interval)
                        self.add_fringes(shape, frame, interval)

    def report_neighborhood(self, shape: SweptShape, edge: GridSegment, frame: EdgeFrame,
                            intervals: Sequence[EdgeInterval]):
        layer_names = self.layer_names
        self.couplings.diagnostics.add_edge_neighborhood(
            inside_layer=layer_names[shape.layer_index], layer_names=layer_names, edge=edge,
            net=self.properties_by_kind[shape.kind].property('net'),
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
        dbu, properties_by_kind = self.dbu, self.properties_by_kind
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
        properties_by_kind = self.properties_by_kind
        parts = self.model.fringe_parts(shape.layer_index, shape.kind, interval)

        # NOTE: the fringe of a gate edge along the channel, over the source/drain,
        #       to the substrate or well beyond (#290)
        def is_to_substrate(part: FringePart) -> bool:
            return self.layer_names[part.layer_index] == \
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
