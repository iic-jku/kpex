#! /usr/bin/env python3
#
# --------------------------------------------------------------------------------
# SPDX-FileCopyrightText: 2024-2025 Martin Jan Köhler and Harald Pretl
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

from __future__ import annotations

from typing import Any, Iterator, Tuple

import klayout.db as kdb

from kpex.common.planar_geometry import GridArea, GridRectangle
from kpex.klayout.planar_geometry import grid_area, grid_polygon, grid_rectangles, klayout_region
from kpex.tech_info import TechInfo

from kpex.rcx25.c.capacitance_integrals import _overlap_capacitance
from kpex.rcx25.c.device_capacitor_plates import DeviceCapacitorPlates
from kpex.rcx25.c.overlap_distribution import (
    MIN_RECTANGLES_PER_PROCESS, RectangularOverlap, add_overlaps_in_processes
)
from kpex.rcx25.c.overlap_sweep import StackedShape, overlap_areas, overlap_rectangles
from kpex.rcx25.c.polygon_utils import polygon_order
from kpex.rcx25.types import PolygonNeighborhood
from kpex.rcx25.extraction_results import *
from kpex.rcx25.c._diagnostics import CapacitanceDiagnostics


class OverlapExtractor:
    """
    The overlap capacitances of each shape with those that it sees above it. A sweep in plain Python finds these
    (see overlap_sweep), but for layers with sloping shapes on or above them. There KLayout's neighborhood visitor
    does, as the points where sloping edges cross others round to the grid
    """

    def __init__(self,
                 all_layer_names: List[LayerName],
                 layer_regions_by_name: Dict[LayerName, kdb.Region],
                 dbu: float,
                 tech_info: TechInfo,
                 device_capacitor_plates: DeviceCapacitorPlates,
                 results: CellExtractionResults,
                 diagnostics: CapacitanceDiagnostics,
                 process_count: int = 1):
        """
        :param process_count: that the distribution of the capacitances of the sweep onto the nodes of the resistor
                              networks can use at most, as few take less time than to start a process
        """
        self.all_layer_names = all_layer_names
        self.layer_regions_by_name = layer_regions_by_name
        self.dbu = dbu
        self.tech_info = tech_info
        self.device_capacitor_plates = device_capacitor_plates
        self.results = results
        self.diagnostics = diagnostics
        self.process_count = process_count

    def extract(self):
        swept_layer_indexes = self.swept_layer_indexes()
        for layer_index in range(len(self.all_layer_names)):
            if layer_index not in swept_layer_indexes:
                self.extract_with_visitor(layer_index)
        self.extract_with_sweep(swept_layer_indexes)

    def swept_layer_indexes(self) -> Set[int]:
        """
        :return: the layers whose shapes are rectilinear, as are all shapes above that they meet
        """
        swept: Set[int] = set()
        sloping_above = kdb.Region()
        for layer_index, region in reversed(list(enumerate(self.layer_regions_by_name.values()))):
            sloping = region.non_rectilinear()
            if sloping.is_empty() and region.interacting(sloping_above).is_empty():
                swept.add(layer_index)
            sloping.remove_properties()
            sloping_above += sloping
        return swept

    def extract_with_sweep(self, layer_indexes: Set[int]):
        """
        The overlap capacitances of the shapes on the layers with those above them, see swept_layer_indexes
        """
        polygons: List[kdb.PolygonWithProperties] = []
        shapes: List[StackedShape] = []
        for layer_index, region in enumerate(self.layer_regions_by_name.values()):
            if not layer_indexes or layer_index < min(layer_indexes):
                continue
            # NOTE: in the same order for the same layout (see PEXPolygonNeighborhoodVisitor.neighbors)
            for polygon in sorted(region.each_merged(), key=polygon_order):
                if polygon.is_rectilinear():  # NOTE: the others are not above the layers
                    polygons.append(polygon)
                    shapes.append(StackedShape(layer_index, grid_rectangles(polygon)))

        needs_areas = self.needs_overlap_areas
        overlaps = overlap_rectangles(shapes) if needs_areas else overlap_areas(shapes)
        process_count = min(self.process_count, sum(map(len, overlaps.values())) // MIN_RECTANGLES_PER_PROCESS) \
            if self.can_leave_process else 1

        def coupled_plates() -> Iterator[Tuple[Tuple[kdb.PolygonWithProperties, int,
                                                     kdb.PolygonWithProperties, int], Any]]:
            """
            :return: the polygons that can couple, each with its layer index, and their overlap
            """
            for bottom, top in sorted(overlaps):
                overlap = overlaps.pop((bottom, top))  # NOTE: those of a large layout take a gigabyte
                plates = polygons[bottom], shapes[bottom].layer_index, polygons[top], shapes[top].layer_index
                if shapes[bottom].layer_index in layer_indexes and self.can_couple(*plates):
                    yield plates, overlap

        def area_of(rectangles: Sequence[GridRectangle]) -> int:
            return sum((right - left) * (top - bottom) for left, bottom, right, top in rectangles)

        if process_count > 1:
            add_overlaps_in_processes(
                self.results,
                (RectangularOverlap.with_rectangles(cap, rectangles) for plates, rectangles in coupled_plates()
                 if (cap := self.overlap_cap(*plates, area_of(rectangles))) is not None),
                net_names={polygon.property('net') for polygon in polygons}, process_count=process_count)
            return
        for plates, overlap in coupled_plates():
            if needs_areas:
                # NOTE: not merged, as small polygons are faster to distribute onto the nodes of a large net
                self.add_overlap(*plates, area_of(overlap), tuple(rectangle.polygon() for rectangle in overlap))
            else:
                self.add_overlap(*plates, overlap, None)

    def extract_with_visitor(self, layer_index: int):
        """
        The overlap capacitances of the shapes on the layer with those above them
        """
        layer_region = list(self.layer_regions_by_name.values())[layer_index]
        ovl_visitor = self.PEXPolygonNeighborhoodVisitor(self, layer_index)

        # NOTE: the layers are in the stack order, so the input index is also the layer index
        ovl_children = [kdb.CompoundRegionOperationNode.new_secondary(r)
                        for r in self.layer_regions_by_name.values()]

        # We don't use a distance - hence only true overlaps will be considered
        ovl_node = kdb.CompoundRegionOperationNode.new_polygon_neighborhood(ovl_children, ovl_visitor)

        # Return ownership to Python, keeping the visitor alive through complex_op.
        # https://github.com/KLayout/klayout/issues/2542#issuecomment-6778761319
        ovl_visitor._manage()

        layer_region.complex_op(ovl_node)

    @property
    def needs_overlap_areas(self) -> bool:
        """
        Whether the capacitances need the geometry of the overlaps, and not only the size of their areas
        """
        return self.results.needs_capacitance_geometry or self.diagnostics.contributions

    @property
    def can_leave_process(self) -> bool:
        """
        :return: whether other processes can distribute the capacitances, by the same rule as for those of the edges
                 (see EdgeCouplings.can_leave_process). In CC mode there is nothing to distribute
        """
        return self.results.distribute_by_geometry and self.results.exclusions is None and \
            self.device_capacitor_plates.checks is None and not self.diagnostics.contributions

    def can_couple(self,
                   bottom_polygon: kdb.PolygonWithProperties,
                   bottom_layer_index: int,
                   top_polygon: kdb.PolygonWithProperties,
                   top_layer_index: int) -> bool:
        """
        :return: whether the polygons have an overlap capacitance to extract where they see each other,
                 by their nets and layers
        """
        bottom_net = bottom_polygon.property('net')  # NOTE: the substrate's is the one of its well or the substrate net
        bottom_layer_name = self.all_layer_names[bottom_layer_index]
        top_net = top_polygon.property('net')

        # NOTE: but for those that count (e.g. of the parts of a net that are apart in the netlist)
        if top_net == bottom_net and not self.results.has_capacitances_within_net(top_net, bottom_layer_name):
            return False

        # NOTE: the capacitance of a device, which its model has (e.g. the junction of the diffusion
        #       and the substrate), but the shape above shields (e.g. the substrate from the metal above)
        return not self.tech_info.is_device_capacitance(self.all_layer_names[top_layer_index], bottom_layer_name)

    def add_overlap(self,
                    bottom_polygon: kdb.PolygonWithProperties,
                    bottom_layer_index: int,
                    top_polygon: kdb.PolygonWithProperties,
                    top_layer_index: int,
                    area_dbu2: int,
                    overlap_area: Optional[GridArea]):
        """
        Adds the capacitance between two polygons that can couple to the results

        :param area_dbu2: where the polygons see each other
        :param overlap_area: the same as geometry, only if needs_overlap_areas
        """
        cap = self.overlap_cap(bottom_polygon, bottom_layer_index, top_polygon, top_layer_index, area_dbu2)
        if cap is None:
            return
        if self.results.needs_capacitance_geometry:
            cap.area = overlap_area
        self.results.add_overlap_cap(cap)
        if self.diagnostics.contributions:
            self.diagnostics.add_overlap(cap=cap, bottom_polygon=grid_polygon(bottom_polygon),
                                         top_polygon=grid_polygon(top_polygon),
                                         overlap_area=grid_area(klayout_region(overlap_area).merged()))

    def overlap_cap(self,
                    bottom_polygon: kdb.PolygonWithProperties,
                    bottom_layer_index: int,
                    top_polygon: kdb.PolygonWithProperties,
                    top_layer_index: int,
                    area_dbu2: int) -> Optional[OverlapCap]:
        """
        :param area_dbu2: where the polygons, which can couple, see each other
        :return: the capacitance between them, without its area. None if there is none, or the model of a device
                 has it, which the checks of the device record
        """
        net_bot = bottom_polygon.property('net')
        net_top = top_polygon.property('net')
        bot_layer_name = self.all_layer_names[bottom_layer_index]
        top_layer_name = self.all_layer_names[top_layer_index]

        # NOTE: RCX25Extractor checked that the tech info has the overlap capacitance of each layer pair
        overlap_cap_spec = self.tech_info.overlap_cap_by_layer_names[top_layer_name][bot_layer_name]
        cap_femto = _overlap_capacitance(area_dbu2, self.dbu, overlap_cap_spec.capacitance)

        # NOTE: the model of a device has the capacitance between its plates,
        #       but the plate above still shields the one below from the layers further above
        if self.device_capacitor_plates.are_plates_of_a_device(bottom_polygon, net_bot, top_polygon, net_top):
            if self.device_capacitor_plates.checks is not None:
                self.device_capacitor_plates.checks.record(
                    bottom_polygon, net_bot, top_polygon, net_top, 'overlap', cap_femto)
            return None

        if cap_femto <= 0.0:
            return None
        ovk = OverlapKey(layer_top=top_layer_name,
                         net_top=net_top,
                         layer_bot=bot_layer_name,
                         net_bot=net_bot)
        return OverlapCap(key=ovk,
                          cap_value=cap_femto,
                          shielded_area=0.0,  # TODO shielded_area_um2,
                          unshielded_area=0.0,  # TODO unshielded_area_um2,
                          tech_spec=overlap_cap_spec)

    class PEXPolygonNeighborhoodVisitor(kdb.PolygonNeighborhoodVisitor):
        def __init__(self, extractor: OverlapExtractor, inside_layer_index: int):
            super().__init__()
            self.extractor = extractor
            self.inside_layer_index = inside_layer_index

        def neighbors(self,
                      layout: kdb.Layout,
                      cell: kdb.Cell,
                      polygon: kdb.PolygonWithProperties,
                      neighborhood: PolygonNeighborhood):
            # We just look "upwards", as we don't want to count areas twice

            extractor = self.extractor
            layer_names = extractor.all_layer_names
            bottom_region = kdb.Region(polygon)

            # NOTE: each polygon above shields the bottom polygon from the polygons above after it
            #       (e.g. on the layers above) where they overlap, whatever its net, as a conductor shields
            #       whatever its potential (e.g. VDD over its nwell, or met1 over li1 of the same net, #299).
            #       So only the shields near a polygon above are subtracted (found by their boxes),
            #       rather than all shields before it, which is quadratic in the size of the neighborhood
            #       (e.g. the whole layout above the substrate)
            # NOTE: the polygons above in an order of their points and properties, rather than in the order of
            #       the shapes: of the area that overlapping shapes of a net share, the first one takes the overlap
            #       with the bottom polygon, so the parts of the capacitances, and by their rounding the sums, would
            #       depend on the order of the shapes, e.g. of a saved indexed geometry and of the layout (#1023)
            polygons_above_by_layer = {
                other_layer_index: sorted(neighborhood[other_layer_index], key=polygon_order)
                for other_layer_index in range(self.inside_layer_index + 1, len(layer_names))
                if other_layer_index in neighborhood
            }

            shields = kdb.Shapes()
            shield_count = 0
            for other_layer_index in range(self.inside_layer_index + 1, len(layer_names)):
                for polygon_above in polygons_above_by_layer.get(other_layer_index, []):
                    shields.insert(kdb.PolygonWithProperties(polygon_above, {'shield_index': shield_count}))
                    shield_count += 1
            shield_count = 0

            for other_layer_index in range(self.inside_layer_index + 1, len(layer_names)):
                polygons_above = polygons_above_by_layer.get(other_layer_index, None)
                if polygons_above is None:
                    continue

                for polygon_above in polygons_above:
                    shields_before = shield_count
                    shield_count += 1

                    # NOTE: saves the booleans below
                    if not extractor.can_couple(polygon, self.inside_layer_index, polygon_above, other_layer_index):
                        continue

                    top_region = kdb.Region(polygon_above)

                    shielded_region = kdb.Region([
                        shield.polygon
                        for shield in shields.each_touching(kdb.Shapes.SAll, polygon_above.bbox())
                        if shield.property('shield_index') < shields_before
                    ])

                    overlap_area = top_region.__and__(bottom_region) - shielded_region

                    extractor.add_overlap(polygon, self.inside_layer_index, polygon_above, other_layer_index,
                                          overlap_area.area(),
                                          grid_area(overlap_area) if extractor.needs_overlap_areas else None)
