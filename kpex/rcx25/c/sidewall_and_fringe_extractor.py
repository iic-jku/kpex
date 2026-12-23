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

from fractions import Fraction
from functools import cached_property, lru_cache, partial
import math

import klayout.db as kdb

from kpex.log import (
    debug,
    info,
)
from kpex.common.planar_geometry import GridPolygon
from kpex.klayout.planar_geometry import grid_polygon, grid_rectangles, grid_segment
from kpex.tech_info import TechInfo

from kpex.rcx25.c.device_capacitor_plates import DeviceCapacitorPlates
from kpex.rcx25.c.device_capacitance_checks import CHECK_DEVICE_PROPERTY
from kpex.rcx25.c.capacitance_integrals import (
    EdgeCapacitanceProfile, _unshielded_fringe_intervals, fringe_capacitance, sidewall_capacitance,
    sidewall_separation, within_distance
)
from kpex.rcx25.c.edge_couplings import EdgeCouplings, FringeCoupling, SidewallCoupling
from kpex.rcx25.c.edge_strip_model import FRINGE_CUTOFF, EdgeStripModel, FringePart
from kpex.rcx25.c.edge_sweep import (
    EdgeFrame, EdgeInterval as SweptInterval, EdgeSweep, RectangleIndex, SweptShape, edge_middle
)
from kpex.rcx25.c.geometry_restorer import GeometryRestorer
from kpex.rcx25.extraction_results import *
from kpex.rcx25.side_halo import edge_search_distance, edge_search_reach, side_halo_grid
from kpex.rcx25.c._diagnostics import CapacitanceDiagnostics
from kpex.rcx25.c.polygon_utils import (
    Trapezoid, find_polygon_with_nearest_edge, nearest_edge, polygon_order, properties_key, vertical_trapezoids
)
from kpex.rcx25.types import EdgeInterval, EdgeNeighborhood


class SidewallAndFringeExtractor:
    """
    The sidewall and fringe capacitances of each edge to the shapes beside it within the halo. A sweep in plain Python
    finds these (see edge_sweep), but for layers with sloping shapes, or near sloping ones on others. There KLayout's
    neighborhood visitor does, as the frame of a sloping edge or shape rounds to the grid
    """

    def __init__(self,
                 all_layer_names: List[LayerName],
                 layer_regions_by_name: Dict[LayerName, kdb.Region],
                 dbu: float,
                 scale_ratio_to_fit_halo: bool,
                 tech_info: TechInfo,
                 device_capacitor_plates: DeviceCapacitorPlates,
                 mos_channels: kdb.Region,
                 results: CellExtractionResults,
                 diagnostics: CapacitanceDiagnostics):
        """
        :param mos_channels: the channels of the transistors, whose gate edges along them have no fringe
                             to the substrate and wells (see emit_fringe)
        """
        self.all_layer_names = all_layer_names
        self.layer_regions_by_name = layer_regions_by_name
        self.dbu = dbu
        self.scale_ratio_to_fit_halo = scale_ratio_to_fit_halo
        self.tech_info = tech_info
        self.device_capacitor_plates = device_capacitor_plates
        self.results = results
        self.diagnostics = diagnostics

        self.mos_channel_region = mos_channels
        # NOTE: found by their boxes, as each gate edge looks them up
        self.mos_channels = kdb.Shapes()
        for channel in mos_channels.each():
            self.mos_channels.insert(channel)

        self.all_layer_regions = layer_regions_by_name.values()

    @staticmethod
    def has_fringe(tech_info: TechInfo, layer_name: LayerName) -> bool:
        """
        Whether the edges of the layer have a fringe to the other layers

        NOTE: the substrate (with its wells) and the diffusion are the bottom plates of the capacitances
              of the layers above, whose fringe ends at them, while their own edges have none
              (like in the magic techs): those between them are the devices' (e.g. the junctions)
        """
        return layer_name != tech_info.internal_substrate_layer_name and \
            layer_name not in tech_info.process_diffusion_layer_names

    def extract(self):
        swept_layer_indexes = self.swept_layer_indexes()
        bounded_neighbors: Optional[List[kdb.Region]] = None
        for layer_index in self.fringe_layer_indexes():
            if layer_index not in swept_layer_indexes:
                if bounded_neighbors is None:
                    bounded_neighbors = [self.bounded_neighbors(region) for region in self.all_layer_regions]
                self.extract_with_visitor(layer_index, bounded_neighbors)
        if swept_layer_indexes:
            self.extract_with_sweep(swept_layer_indexes)

    def fringe_layer_indexes(self) -> List[int]:
        return [index for index, layer_name in enumerate(self.all_layer_names)
                if self.has_fringe(self.tech_info, layer_name)]

    @cached_property
    def halo_grid(self) -> Fraction:
        return side_halo_grid(self.tech_info.tech.process_parasitics.side_halo, self.dbu)

    @cached_property
    def couplings(self) -> EdgeCouplings:
        return EdgeCouplings(tech_info=self.tech_info, scale_ratio_to_fit_halo=self.scale_ratio_to_fit_halo,
                             device_capacitor_plates=self.device_capacitor_plates, results=self.results,
                             diagnostics=self.diagnostics)

    def swept_layer_indexes(self) -> Set[int]:
        """
        :return: the layers whose edges have no sloping shapes in their neighborhood, nor are sloping themselves
        """
        near_sloping_shapes = kdb.Region()
        for region in (*self.all_layer_regions, self.mos_channel_region):
            near_sloping_shapes += region.non_rectilinear().extents(edge_search_reach(self.halo_grid))
        near_sloping_shapes.remove_properties()
        regions = list(self.all_layer_regions)
        return {index for index in self.fringe_layer_indexes()
                if regions[index].interacting(near_sloping_shapes).is_empty()}

    def extract_with_sweep(self, layer_indexes: Set[int]):
        """
        The capacitances of the edges on the layers, see swept_layer_indexes
        """
        shapes: List[SweptShape] = []
        kinds: Dict[str, int] = {}
        polygon_by_kind: List[kdb.PolygonWithProperties] = []  # any one of each kind, for the properties
        for layer_index, region in enumerate(self.all_layer_regions):
            # NOTE: in the same order for the same layout, for the same sums
            for polygon in sorted(region.each_merged(), key=polygon_order):
                if polygon.is_rectilinear():  # NOTE: the others are beyond the reach of the edges
                    kind = kinds.setdefault(properties_key(polygon), len(kinds))
                    if kind == len(polygon_by_kind):
                        polygon_by_kind.append(polygon)
                    shapes.append(SweptShape(layer_index, kind, grid_polygon(polygon), grid_rectangles(polygon)))

        @lru_cache(maxsize=None)
        def sidewall_coupling(layer_index: int, kind: int, outside_kind: int) -> Optional[SidewallCoupling]:
            return self.couplings.sidewall(self.all_layer_names[layer_index], polygon_by_kind[kind],
                                           polygon_by_kind[outside_kind])

        @lru_cache(maxsize=None)
        def fringe_coupling(layer_index: int, kind: int,
                            outside_layer_index: int, outside_kind: int) -> Optional[FringeCoupling]:
            return self.couplings.fringe(self.all_layer_names[layer_index], polygon_by_kind[kind],
                                         self.all_layer_names[outside_layer_index], polygon_by_kind[outside_kind])

        layer_count = len(self.all_layer_names)
        model = EdgeStripModel(dbu=self.dbu, halo_dbu=float(self.halo_grid), layer_count=layer_count,
                               sidewall_coupling=sidewall_coupling, fringe_coupling=fringe_coupling)
        channels = RectangleIndex([rectangle for channel in self.mos_channel_region.each()
                                   if channel.is_rectilinear() for rectangle in grid_rectangles(channel)])
        sweep = EdgeSweep(shapes, layer_count, edge_search_reach(self.halo_grid))
        for shape_index, edge in sweep.edges(layer_indexes):
            shape, frame = shapes[shape_index], EdgeFrame(edge)
            intervals = list(sweep.intervals(shape_index, frame))
            if self.diagnostics.edge_neighborhoods:
                self.report_neighborhood(shape.layer_index, edge, polygon_by_kind[shape.kind].property('net'),
                                         frame, intervals)
            for interval in intervals:
                if interval.stop - interval.start > 1:  # NOTE: the visitor skips the shorter ones, too
                    self.add_sidewalls(shape, frame, interval, model, polygon_by_kind)
                    self.add_fringes(shape, frame, interval, model, polygon_by_kind, channels)

    def report_neighborhood(self, layer_index: int, edge: GridSegment, net_name: NetName, frame: EdgeFrame,
                            intervals: Sequence[SweptInterval]):
        self.diagnostics.add_edge_neighborhood(
            inside_layer=self.all_layer_names[layer_index], layer_names=self.all_layer_names, edge=edge, net=net_name,
            neighborhood=[((start, stop), {child_index: [frame.rectangle(start, stop, strip.near, strip.far).polygon()
                                                         for strip in strips]
                                           for child_index, strips in sorted(strips_by_child.items())})
                          for start, stop, strips_by_child in intervals])

    def add_sidewalls(self, shape: SweptShape, frame: EdgeFrame, interval: SweptInterval, model: EdgeStripModel,
                      polygon_by_kind: Sequence[kdb.PolygonWithProperties]):
        """
        :param shape: that the edge belongs to
        :param frame: of the edge
        """
        start, stop, _ = interval
        for part in model.sidewall_parts(shape.layer_index, shape.kind, interval):
            cap = SidewallCap(key=part.coupling.key, cap_value=part.cap_value, distance=part.strip.near * self.dbu,
                              length=(stop - start) * self.dbu, tech_spec=part.coupling.tech_spec)
            if self.couplings.needs_geometry:
                cap.inside_edge = frame.segment(start, stop, 0)
                cap.outside_edge = frame.segment(start, stop, part.strip.near)
            self.couplings.add_sidewall(part.coupling, cap, polygon_by_kind[shape.kind],
                                        polygon_by_kind[part.strip.kind])

    def add_fringes(self, shape: SweptShape, frame: EdgeFrame, interval: SweptInterval, model: EdgeStripModel,
                    polygon_by_kind: Sequence[kdb.PolygonWithProperties], channels: RectangleIndex):
        """
        :param shape: that the edge belongs to
        :param frame: of the edge
        """
        start, stop, _ = interval
        parts = model.fringe_parts(shape.layer_index, shape.kind, interval)

        # NOTE: the fringe of a gate edge along the channel, over the source/drain,
        #       to the substrate or well beyond (#290)
        def is_to_substrate(part: FringePart) -> bool:
            return self.all_layer_names[part.layer_index] == self.tech_info.internal_substrate_layer_name

        if any(map(is_to_substrate, parts)) and channels.covers(*edge_middle(frame.segment(start, stop, 0))):
            parts = [part for part in parts if not is_to_substrate(part)]

        def lateral_shield() -> Optional[GridPolygon]:
            distance = model.lateral_distance(shape.layer_index, interval)
            return None if distance is None else \
                frame.rectangle(start, stop, distance, edge_search_reach(self.halo_grid)).polygon()

        for part in parts:
            near, far = part.near, part.far
            cap = SideOverlapCap(key=part.coupling.key, cap_value=part.cap_value)
            if self.couplings.needs_geometry:
                cap.inside_edge = frame.segment(start, stop, 0)
                cap.outside_edge = frame.segment(start, stop, int((near + far) // 2))
                cap.near_edge = frame.segment(start, stop, near)
            self.couplings.add_fringe(part.coupling, cap, polygon_by_kind[shape.kind],
                                      polygon_by_kind[part.strip.kind],
                                      visible_part=lambda: frame.rectangle(start, stop, near, round(far)).polygon(),
                                      lateral_shield=lateral_shield)

    def extract_with_visitor(self, layer_index: int, bounded_neighbors: Sequence[kdb.Region]):
        """
        The capacitances of the edges on the layer

        :param bounded_neighbors: of each layer, see bounded_neighbors
        """
        layer_region = self.layer_regions_by_name[self.all_layer_names[layer_index]]

        # NOTE: rotating split polygons for a slanted source edge can round the new vertices differently.
        #       For rectilinear source edges, splitting rectilinear neighbors preserves their geometry exactly.
        neighbors = bounded_neighbors if layer_region.non_rectilinear().is_empty() else self.all_layer_regions

        en_visitor = self.PEXEdgeNeighborhoodVisitor(
            all_layer_names=self.all_layer_names,
            inside_layer_index=layer_index,
            dbu=self.dbu,
            scale_ratio_to_fit_halo=self.scale_ratio_to_fit_halo,
            tech_info=self.tech_info,
            device_capacitor_plates=self.device_capacitor_plates,
            mos_channels=self.mos_channels,
            results=self.results,
            diagnostics=self.diagnostics
        )

        en_children = [kdb.CompoundRegionOperationNode.new_secondary(r)
                       for r in neighbors]
        # NOTE: sidewall of other nets on the same layer
        en_children[layer_index] = kdb.CompoundRegionOperationNode.new_foreign()
        en_children.append(kdb.CompoundRegionOperationNode.new_primary()) # opposing structures of the same polygon

        side_halo_um = self.tech_info.tech.process_parasitics.side_halo

        en_node = kdb.CompoundRegionOperationNode.new_edge_neighborhood(
            children=en_children,
            visitor=en_visitor,
            bext=-1, # NOTE: -1 dbu, suppresses quasi-empty contributions (will also suppress 90° edges)
            eext=-1, # NOTE: -1 dbu, suppresses quasi-empty contributions (will also suppress 90° edges)
            din=-1,  # NOTE: -1 dbu, suppresses the edge itself appearing as a pseudo-polygon in new_primary()
            dout=edge_search_distance(side_halo_grid(side_halo_um, self.dbu))
        )

        # Return ownership to Python, keeping the visitor alive through complex_op.
        # https://github.com/KLayout/klayout/issues/2542#issuecomment-6778761319
        en_visitor._manage()

        layer_region.complex_op(en_node)

    @staticmethod
    def bounded_neighbors(region: kdb.Region) -> kdb.Region:
        """
        Splits large rectilinear neighbor polygons so that an edge visits only their nearby parts.
        KLayout merges the parts by their properties when clipping the edge neighborhood, so no artificial
        edges reach the visitor. The source polygons stay whole, including their opposing edges.
        """
        bounded = kdb.Region()
        bounded.enable_properties()
        changed = False
        for polygon in region.each_merged():
            if polygon.num_points() > 64 and polygon.is_rectilinear():
                for part in polygon.break_(64, 0):
                    bounded.insert(kdb.PolygonWithProperties(part, polygon.properties()))
                changed = True
            else:
                bounded.insert(polygon)
        if not changed:
            return region
        # NOTE: otherwise complex_op merges these parts back before looking up an edge's neighbors
        bounded.merged_semantics = False
        return bounded

    # ------------------------------------------------------------------------

    class PEXEdgeNeighborhoodVisitor(kdb.EdgeNeighborhoodVisitor):
        def __init__(self,
                     all_layer_names: List[LayerName],
                     inside_layer_index: int,
                     dbu: float,
                     tech_info: TechInfo,
                     scale_ratio_to_fit_halo: bool,
                     device_capacitor_plates: DeviceCapacitorPlates,
                     mos_channels: kdb.Shapes,
                     results: CellExtractionResults,
                     diagnostics: CapacitanceDiagnostics):
            super().__init__()

            self.all_layer_names = all_layer_names
            self.inside_layer_index = inside_layer_index
            self.dbu = dbu
            self.tech_info = tech_info
            self.scale_ratio_to_fit_halo = scale_ratio_to_fit_halo
            self.device_capacitor_plates = device_capacitor_plates
            self.mos_channels = mos_channels
            self.results = results
            self.diagnostics = diagnostics

            # NOTE: prepare layers below and layers above the "inside" layer,
            #       each prepared for iteration that allows iterativly growing a shield region
            self.layer_below_indices = reversed(range(0, inside_layer_index))
            self.layer_above_indices = range(inside_layer_index,
                                             len(all_layer_names) - inside_layer_index)

        @cached_property
        def inside_layer_name(self) -> LayerName:
            return self.all_layer_names[self.inside_layer_index]

        @property
        def couplings(self) -> EdgeCouplings:
            return EdgeCouplings(tech_info=self.tech_info, scale_ratio_to_fit_halo=self.scale_ratio_to_fit_halo,
                                 device_capacitor_plates=self.device_capacitor_plates, results=self.results,
                                 diagnostics=self.diagnostics)

        def begin_polygon(self,
                          layout: kdb.Layout,
                          cell: kdb.Cell,
                          polygon: kdb.Polygon):
            pass

        def end_polygon(self):
            pass

        @cached_property
        def side_halo(self) -> float:
            return self.tech_info.tech.process_parasitics.side_halo

        @cached_property
        def halo_dbu(self) -> float:
            return float(side_halo_grid(self.side_halo, self.dbu))

        @cached_property
        def search_reach(self) -> int:
            return edge_search_reach(side_halo_grid(self.side_halo, self.dbu))

        def on_edge(self,
                    layout: kdb.Layout,
                    cell: kdb.Cell,
                    edge: kdb.EdgeWithProperties,
                    neighborhood: EdgeNeighborhood):
            #
            # NOTE: this complex operation will automatically rotate every edge to be on the x-axis
            #       going from 0 to edge.length
            #       so we only have to consider the y-axis to get the near and far distances
            #
            geometry_restorer = GeometryRestorer(self.to_original_trans(edge))

            if self.diagnostics.edge_neighborhoods:
                self.diagnostics.add_edge_neighborhood(
                    inside_layer=self.inside_layer_name, layer_names=self.all_layer_names, edge=grid_segment(edge),
                    net=edge.property('net'),
                    neighborhood=[(interval, {child_index: [grid_polygon(geometry_restorer.restore_polygon(polygon))
                                                            for polygon in polygons]
                                              for child_index, polygons in polygons_by_child.items()})
                                  for interval, polygons_by_child in neighborhood])

            for edge_interval, polygons_by_child in neighborhood:
                if not polygons_by_child:
                    continue

                edge_interval_length = edge_interval[1] - edge_interval[0]
                if edge_interval_length <= 1:
                    # NOTE: expected, so no warning, which would train to ignore warnings
                    debug(f"Short edge interval {edge_interval} "
                          f"(length {edge_interval_length * self.dbu * 1000} nm), "
                          f"expected to be dropped due to bext/eext parameters, skipping…")
                    continue

                # NOTE: lateral fringe shielding, can be caused by
                #         - sidewall (other net)
                #         - same net "sidewall" (other polygons)
                #         - even opposing edges of the same polygon of the same net!
                #       fringe to shapes on other layers will be limited by this distance
                #       (i.e., fringe is shielded beyond this distance)

                nearest_distance: Optional[float] = None
                nearest_lateral_edge: Optional[kdb.EdgeWithProperties] = None
                nearest_of_same_polygon: Optional[Tuple[float, kdb.PolygonWithProperties]] = None
                nearest_of_other_polygons: Optional[float] = None

                for child_index, polygons in polygons_by_child.items():
                    if child_index == len(self.all_layer_names):  # TODO, fix index, same layer, same polygon
                        distance, nearby_polygon = find_polygon_with_nearest_edge(polygons_on_same_layer=polygons)

                        if nearest_distance is None or \
                           distance < nearest_distance:
                            nearest_distance = distance
                            nearest_lateral_edge = nearest_edge(nearby_polygon)

                        nearest_of_same_polygon = distance, nearby_polygon
                    elif self.inside_layer_index == child_index:   # SIDEWALL!
                        # NOTE: use only the nearest polygon,
                        #       as the others are laterally shielded by the nearer ones
                        distance, nearby_polygon = find_polygon_with_nearest_edge(polygons_on_same_layer=polygons)

                        if nearest_distance is None or \
                           distance < nearest_distance:
                            nearest_distance = distance
                            nearest_lateral_edge = nearest_edge(nearby_polygon)
                        nearest_of_other_polygons = distance

                        self.emit_sidewall(
                            layer_name=self.inside_layer_name,
                            edge=edge,
                            edge_interval=edge_interval,
                            polygon=nearby_polygon,
                            geometry_restorer=geometry_restorer
                        )

                # NOTE: parts of a polygon can be apart in the netlist, e.g. the leads of a coil,
                #       as far as no nearer polygon shields them from each other
                if nearest_of_same_polygon is not None and self.results.has_net_pieces(edge.property('net')) and \
                        (nearest_of_other_polygons is None or nearest_of_same_polygon[0] < nearest_of_other_polygons):
                    self.emit_sidewall(
                        layer_name=self.inside_layer_name,
                        edge=edge,
                        edge_interval=edge_interval,
                        polygon=nearest_of_same_polygon[1],
                        geometry_restorer=geometry_restorer
                    )

                # NOTE: up to where the search clips the receivers, staying within the coordinates
                #       of the halo's checked range (see check_side_halo)
                lateral_shield: Optional[kdb.Polygon] = None
                if nearest_lateral_edge is not None:
                    lateral_shield = kdb.Polygon([
                        nearest_lateral_edge.p2,
                        nearest_lateral_edge.p1,
                        kdb.Point(nearest_lateral_edge.p1.x, self.search_reach),
                        kdb.Point(nearest_lateral_edge.p2.x, self.search_reach),
                    ])

                # Accumulate the intervening layers once in each direction. The
                # current outside layer becomes a shield only for layers beyond it.
                fringe_shields: Dict[int, kdb.Region] = {}
                for indices in (range(self.inside_layer_index - 1, -1, -1),
                                range(self.inside_layer_index + 1, len(self.all_layer_names))):
                    shield = kdb.Region()
                    if lateral_shield is not None:
                        shield.insert(lateral_shield)
                    for idx in indices:
                        if idx in polygons_by_child:
                            fringe_shields[idx] = shield.dup()
                            shield.insert(polygons_by_child[idx])

                for child_index, polygons in polygons_by_child.items():
                    if self.inside_layer_index == child_index:
                        continue  # already handled above
                    elif child_index < len(self.all_layer_names): # FRINGE!
                        # NOTE:
                        #    polygons can have different nets
                        #    polygons can be segmented after shield is applied

                        self.emit_fringe(
                            inside_layer_name=self.inside_layer_name,
                            outside_layer_name=self.all_layer_names[child_index],
                            edge=edge,
                            edge_interval=edge_interval,
                            outside_polygons=polygons,
                            shield=fringe_shields[child_index],
                            lateral_shield=lateral_shield,
                            geometry_restorer=geometry_restorer)

        def emit_sidewall(self,
                          layer_name: LayerName,
                          edge: kdb.EdgeWithProperties,
                          edge_interval: EdgeInterval,
                          polygon: kdb.PolygonWithProperties,
                          geometry_restorer: GeometryRestorer):
            couplings = self.couplings
            coupling = couplings.sidewall(layer_name, edge, polygon)
            if coupling is None:
                return
            sidewall_cap_spec = coupling.tech_spec

            outside_edge = nearest_edge(polygon)
            first, last = outside_edge.p2.y, outside_edge.p1.y  # facing the start and the end of the edge interval
            # NOTE: the search reports a neighbor up to one DBU beyond the halo (see edge_search_distance),
            #       where the part of a slanted one doesn't couple
            start, stop = within_distance(first, last, self.halo_dbu)
            if start >= stop:
                return
            if (start, stop) != (0.0, 1.0):
                def along(p: float, q: float, fraction: float) -> float:
                    return p + (q - p) * fraction

                edge_interval = (along(*edge_interval, start), along(*edge_interval, stop))
                first, last = along(first, last, start), along(first, last, stop)
                # NOTE: rounded to the grid, for the geometry only
                outside_edge = kdb.EdgeWithProperties(
                    kdb.Edge(along(outside_edge.p2.x, outside_edge.p1.x, stop), last,
                             along(outside_edge.p2.x, outside_edge.p1.x, start), first),
                    outside_edge.properties())
            first_um = first * self.dbu
            last_um = last * self.dbu
            length_um = (edge_interval[1] - edge_interval[0]) * self.dbu
            distance_um = (first_um + last_um) / 2.0

            cap_femto = sidewall_capacitance(length_um, first_um, last_um,
                                             sidewall_cap_spec.capacitance, sidewall_cap_spec.offset)
            profile = None
            if first_um != last_um and self.results.needs_capacitance_geometry:
                profile = EdgeCapacitanceProfile(partial(sidewall_capacitance, length_um, first_um, last_um,
                                                         sidewall_cap_spec.capacitance, sidewall_cap_spec.offset))

            sw_cap = SidewallCap(key=coupling.key,
                                 cap_value=cap_femto,
                                 distance=distance_um,
                                 length=length_um,
                                 tech_spec=sidewall_cap_spec,
                                 profile=profile)
            if couplings.needs_geometry:
                sw_cap.inside_edge = grid_segment(geometry_restorer.restore_edge_interval(edge_interval))
                # NOTE: the part of the other net facing the edge interval
                sw_cap.outside_edge = grid_segment(
                    geometry_restorer.restore_edge(kdb.Edge(outside_edge.p2, outside_edge.p1)))
            couplings.add_sidewall(coupling, sw_cap, edge, polygon)

        def is_gate_edge(self, edge: kdb.Edge) -> bool:
            """
            Whether the edge runs along the channel of a transistor (its middle is on the channel's boundary)
            """
            middle = edge.bbox().center()
            return any(shape.polygon.inside(middle)
                       for shape in self.mos_channels.each_touching(kdb.Shapes.SAll, kdb.Box(middle, middle)))

        def emit_fringe(self,
                        inside_layer_name: LayerName,
                        outside_layer_name: LayerName,
                        edge: kdb.EdgeWithProperties,
                        edge_interval: EdgeInterval,
                        outside_polygons: List[kdb.PolygonWithProperties],
                        shield: kdb.Region,
                        lateral_shield: kdb.Polygon,
                        geometry_restorer: GeometryRestorer):
            # NOTE: the fringe of a gate edge along the channel, over the source/drain,
            #       to the substrate or well beyond (#290)
            if outside_layer_name == self.tech_info.internal_substrate_layer_name and \
                    self.is_gate_edge(geometry_restorer.restore_edge_interval(edge_interval)):
                return

            # NOTE: each polygon in outside_polygons
            #          - could have a different net (e.g. the wells of the substrate and the rest, the substrate net)
            #          - could be segmented by a shield into multiple polygons
            #            each with different near/far regions
            candidates: List[Tuple[NetName, kdb.PolygonWithProperties]] = []
            coupling_by_net: Dict[NetName, FringeCoupling] = {}
            checks = self.device_capacitor_plates.checks
            couplings = self.couplings
            for polygon in outside_polygons:
                coupling = couplings.fringe(inside_layer_name, edge, outside_layer_name, polygon)
                if coupling is not None:
                    coupling_by_net[coupling.key.net_outside] = coupling
                    candidates.append((coupling.key.net_outside, polygon))
            if not candidates:
                return

            polygons_by_net: Dict[NetName, List[kdb.PolygonWithProperties]] = defaultdict(list)
            shield_is_empty = shield.is_empty()
            shield_intervals = self._full_width_shield_intervals(shield, edge_interval) if not shield_is_empty else None

            for outside_net, p in candidates:
                if shield_is_empty:
                    polygons_by_net[outside_net].append(p)
                else:
                    box = p.bbox() if shield_intervals is not None and p.is_box() else None
                    if box is not None and edge_interval[0] <= box.left and box.right <= edge_interval[1]:
                        intervals = _unshielded_fringe_intervals(box.bottom, box.top, shield_intervals)
                        unshielded_polygons = (kdb.Box(box.left, near, box.right, far) for near, far in intervals)
                    else:
                        unshielded_region = kdb.Region(p)
                        unshielded_region.enable_properties()
                        unshielded_region -= shield
                        unshielded_polygons = unshielded_region.each()

                    for part in unshielded_polygons:
                        properties = {'net': outside_net}
                        if checks is not None and p.property(CHECK_DEVICE_PROPERTY) is not None:
                            properties[CHECK_DEVICE_PROPERTY] = p.property(CHECK_DEVICE_PROPERTY)
                        polygons_by_net[outside_net].append(kdb.PolygonWithProperties(part, properties))

            halo_dbu = self.halo_dbu
            for outside_net_name, polygons in polygons_by_net.items():
                coupling = coupling_by_net[outside_net_name]
                alpha, coefficient, normalization = coupling.alpha, coupling.coefficient, coupling.normalization
                for p in polygons:
                    if p.is_box():
                        bbox = p.bbox()
                        near, far = max(0, bbox.bottom), min(halo_dbu, bbox.top)
                        if near >= far:
                            continue
                        near_um, far_um = near * self.dbu, far * self.dbu
                        cap_femto = fringe_capacitance(bbox.width() * self.dbu, near_um, near_um, far_um, far_um,
                                                       alpha, coefficient, normalization)
                        if cap_femto > FRINGE_CUTOFF:
                            if bbox.top > far:
                                bbox.top = round(far)
                                p = kdb.PolygonWithProperties(bbox, p.properties())
                            middle = (near + far) // 2
                            self._record_fringe(coupling, edge, cap_femto, p, (bbox.left, bbox.right),
                                                kdb.Edge(bbox.left, near, bbox.right, near),
                                                kdb.Edge(bbox.left, middle, bbox.right, middle),
                                                None, lateral_shield, geometry_restorer)
                        continue

                    # Shield subtraction can leave concave polygons and holes.
                    # Keep the cutoff on each original polygon, not on its pieces.
                    parts = []
                    for trapezoid in vertical_trapezoids(p, max_y=halo_dbu):
                        integral = partial(fringe_capacitance,
                                           (trapezoid.right - trapezoid.left) * self.dbu,
                                           trapezoid.near_left * self.dbu, trapezoid.near_right * self.dbu,
                                           trapezoid.far_left * self.dbu, trapezoid.far_right * self.dbu,
                                           alpha, coefficient, normalization)
                        parts.append((trapezoid, integral, integral(0.0, 1.0)))
                    if math.fsum(cap for _, _, cap in parts) <= FRINGE_CUTOFF:
                        continue
                    for trapezoid, integral, cap_femto in parts:
                        if cap_femto <= 0.0:
                            continue
                        profile = None
                        if self.results.needs_capacitance_geometry:
                            profile = EdgeCapacitanceProfile(integral)
                        self._record_fringe(
                            coupling, edge, cap_femto, kdb.PolygonWithProperties(trapezoid.polygon(), p.properties()),
                            (trapezoid.left, trapezoid.right),
                            kdb.Edge(trapezoid.left, trapezoid.near_left,
                                      trapezoid.right, trapezoid.near_right),
                            kdb.Edge(trapezoid.left, (trapezoid.near_left + trapezoid.far_left) / 2,
                                      trapezoid.right, (trapezoid.near_right + trapezoid.far_right) / 2),
                            profile, lateral_shield, geometry_restorer,
                            self._fringe_exclusion_span(trapezoid, geometry_restorer)
                            if self.results.exclusions is not None else None)

        @staticmethod
        def _fringe_exclusion_span(trapezoid: Trapezoid, restorer: GeometryRestorer) -> Optional[FringeExclusionSpan]:
            # Intersect markers with grid-aligned endpoints on the two supporting lines.
            # A one-DBU span can still round to a point when rotated back to layout coordinates.
            left, right = math.floor(trapezoid.left), math.ceil(trapezoid.right)
            if right - left == 1:
                right += 1
            elif left == trapezoid.left and right == trapezoid.right:
                return None
            slope = (trapezoid.near_right - trapezoid.near_left) / (trapezoid.right - trapezoid.left)
            facing = kdb.Edge(left, trapezoid.near_left + (left - trapezoid.left) * slope,
                              right, trapezoid.near_right + (right - trapezoid.right) * slope)
            width = right - left
            return FringeExclusionSpan(grid_segment(restorer.restore_edge_interval((left, right))),
                                       grid_segment(restorer.restore_edge(facing)),
                                       ((trapezoid.left - left) / width, (trapezoid.right - left) / width))

        @staticmethod
        def _full_width_shield_intervals(shield: kdb.Region,
                                         edge_interval: EdgeInterval) -> Optional[List[Tuple[int, int]]]:
            # Rectilinear edge neighborhoods contain boxes spanning the whole
            # interval. Their union only cuts the vertical extent of a box, so
            # subtraction needs no general polygon operation per candidate.
            intervals = []
            for polygon in shield.each():
                if not polygon.is_box():
                    return None
                box = polygon.bbox()
                if box.left > edge_interval[0] or box.right < edge_interval[1]:
                    return None
                intervals.append((box.bottom, box.top))
            return sorted(intervals)

        def _record_fringe(self, coupling: FringeCoupling, edge: kdb.EdgeWithProperties,
                           cap_femto: float, polygon: kdb.PolygonWithProperties,
                           interval: EdgeInterval, near_edge: kdb.Edge, outside_edge: kdb.Edge,
                           profile: Optional[EdgeCapacitanceProfile], lateral_shield: Optional[kdb.Polygon],
                           geometry_restorer: GeometryRestorer, fringe_span: Optional[FringeExclusionSpan] = None):
            def restored(shape: Optional[kdb.Polygon]) -> Optional[GridPolygon]:
                return None if shape is None else grid_polygon(geometry_restorer.restore_polygon(shape))

            couplings = self.couplings
            cap = SideOverlapCap(key=coupling.key, cap_value=cap_femto, profile=profile)
            if couplings.needs_geometry:
                cap.inside_edge = grid_segment(geometry_restorer.restore_edge_interval(interval))
                cap.outside_edge = grid_segment(geometry_restorer.restore_edge(outside_edge))
                cap.near_edge = grid_segment(geometry_restorer.restore_edge(near_edge))
            couplings.add_fringe(coupling, cap, edge, polygon, visible_part=lambda: restored(polygon),
                                 lateral_shield=lambda: restored(lateral_shield), fringe_span=fringe_span)
