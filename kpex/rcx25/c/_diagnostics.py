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
Diagnostic markers of the capacitance contributions, in integer database units, without KLayout.

The capacitance extractors hand each contribution over as they find it, with its shapes, and an adapter renders
the categories (see kpex.klayout.diagnostic_markers), as those of the resistor networks (see kpex.rcx25.r._diagnostics).
"""

from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Sequence, Tuple, TYPE_CHECKING

from ...common.planar_geometry import GridArea, GridPolygon, GridSegment, Interval, Ring
from ...types import LayerName, NetName
from kpex_protobuf.kpex.geometry.planar_shapes_pb2 import Point2D, Polygon2D, Ring as RingMessage
from kpex_protobuf.kpex.geometry.shapes_pb2 import Edge, Point
from kpex_protobuf.kpex.result.diagnostic_markers_pb2 import (
    DiagnosticCategory, DiagnosticMarker, DiagnosticPolygon, DiagnosticShape
)

if TYPE_CHECKING:
    from ..extraction_results import OverlapCap, SideOverlapCap, SidewallCap

OVERLAP_CATEGORY_NAME = '[C] Overlap'
SIDEWALL_CATEGORY_NAME = '[C] Sidewall'
FRINGE_CATEGORY_NAME = '[C] Fringe / Side Overlap'
EDGE_NEIGHBORHOOD_CATEGORY_NAME = '[C] Edge Neighborhood Visitor'


def _ring(ring: Ring) -> RingMessage:
    return RingMessage(points=[Point2D(x=x, y=y) for x, y in ring])


def polygon_shape(polygon: GridPolygon, net: Optional[NetName] = None) -> DiagnosticShape:
    """
    :return: the shape of the polygon, with its holes and points as they are, and its net, if given
    """
    return DiagnosticShape(kind=DiagnosticShape.POLYGON, polygon=DiagnosticPolygon(
        polygon=Polygon2D(outer=_ring(polygon.outer), holes=[_ring(hole) for hole in polygon.holes]),
        net=net or ''))


def edge_shape(segment: GridSegment, net: Optional[NetName] = None) -> DiagnosticShape:
    """
    :return: the shape of the segment, from its first to its second point, and its net, if given
    """
    return DiagnosticShape(kind=DiagnosticShape.EDGE, edge=Edge(p1=Point(x=segment.x1, y=segment.y1),
                                                                p2=Point(x=segment.x2, y=segment.y2),
                                                                net=net or ''))


def _marker(title: str, shapes: List[DiagnosticShape]) -> DiagnosticMarker:
    return DiagnosticMarker(title=title, shapes=shapes)


class CapacitanceDiagnostics:
    """
    The markers of the capacitance contributions, in categories by their layers and nets,
    each numbered in the order the extractors find them, e.g. '[C] Overlap' / 'top_layer=met2' / 'bot_layer=met1' /
    'A – B' / '#1 0.123 fF' with the top and bottom polygon and their overlap area
    """

    def __init__(self, contributions: bool, edge_neighborhoods: bool):
        """
        :param contributions: whether the extractors add each capacitance contribution (overlap, sidewall, fringe),
                              with its shapes, which takes much memory and time on large layouts (see --report-caps)
        :param edge_neighborhoods: whether the sidewall and fringe extractor adds the neighborhood of each edge,
                                   as its sweep or visitor finds it, for debugging
        """
        self.contributions = contributions
        self.edge_neighborhoods = edge_neighborhoods
        self._categories: List[DiagnosticCategory] = []
        self._category_by_path: Dict[Tuple[str, ...], DiagnosticCategory] = {}

    def categories(self) -> List[DiagnosticCategory]:
        """
        :return: the top-level categories, in the order of their first marker
        """
        return self._categories

    def _category(self, *path: str) -> DiagnosticCategory:
        category = self._category_by_path.get(path)
        if category is None:
            if len(path) == 1:
                category = DiagnosticCategory(name=path[0])
                self._categories.append(category)
            else:
                category = self._category(*path[:-1]).categories.add(name=path[-1])
            self._category_by_path[path] = category
        return category

    def add_overlap(self,
                    cap: OverlapCap,
                    bottom_polygon: GridPolygon,
                    top_polygon: GridPolygon,
                    overlap_area: GridArea):
        """
        :param overlap_area: of the polygons, where no other polygon in between shields them
        """
        key = cap.key
        nets = self._category(OVERLAP_CATEGORY_NAME, f"top_layer={key.layer_top}", f"bot_layer={key.layer_bot}",
                              f"{key.net_top} – {key.net_bot}")
        nets.categories.add(name=f"#{len(nets.categories) + 1} {round(cap.cap_value, 3)} fF", markers=[
            _marker('Top Polygon', [polygon_shape(top_polygon, key.net_top)]),
            _marker('Bottom Polygon', [polygon_shape(bottom_polygon, key.net_bot)]),
            _marker('Overlap Area', [polygon_shape(polygon) for polygon in overlap_area]),
        ])

    def add_sidewall(self,
                     cap: SidewallCap,
                     inside_edge: GridSegment,
                     outside_edge: GridSegment):
        """
        :param inside_edge: the part of the edge of net1 that faces the polygon of net2
        :param outside_edge: of the polygon of net2, nearest to the inside edge
        """
        key = cap.key
        nets = self._category(SIDEWALL_CATEGORY_NAME, f"layer={key.layer}", f"inside={key.net1}",
                              f"outside={key.net2}")
        nets.markers.append(_marker(f"#{len(nets.markers) + 1}: len {cap.length} µm, distance {cap.distance} µm, "
                                    f"{round(cap.cap_value, 3)} fF",
                                    [edge_shape(inside_edge), edge_shape(outside_edge)]))

    def add_side_overlap(self,
                         cap: SideOverlapCap,
                         inside_edge: GridSegment,
                         outside_polygon: GridPolygon,
                         lateral_shield: Optional[GridPolygon]):
        """
        :param inside_edge: the part of the edge of the inside net, which the fringe goes from
        :param outside_polygon: of the outside net, which the fringe goes to
        :param lateral_shield: of the inside layer, between the edge and the outside polygon, if any
        """
        key = cap.key
        nets = self._category(FRINGE_CATEGORY_NAME, f"inside_layer={key.layer_inside}",
                              f"inside_net={key.net_inside}", f"outside_layer={key.layer_outside}",
                              f"outside_net={key.net_outside}")
        markers = [_marker('Inside Edge', [edge_shape(inside_edge)]),
                   _marker('Outside Polygon', [polygon_shape(outside_polygon)])]
        if lateral_shield is not None:
            markers.append(_marker('Lateral Shield', [polygon_shape(lateral_shield)]))
        nets.categories.add(name=f"#{len(nets.categories) + 1}: {round(cap.cap_value, 3)} fF", markers=markers)

    def add_edge_neighborhood(self,
                              inside_layer: LayerName,
                              layer_names: Sequence[LayerName],
                              edge: GridSegment,
                              net: Optional[NetName],
                              neighborhood: Sequence[Tuple[Interval, Mapping[int, Sequence[GridPolygon]]]]):
        """
        :param layer_names: of the children of the visitor, by their index
        :param net: of the edge
        :param neighborhood: the polygons of each child in reach of each interval of the edge
        """
        path = (EDGE_NEIGHBORHOOD_CATEGORY_NAME, f"inside_layer={inside_layer}", f"inside_net={net}")
        self._category(*path)  # NOTE: also for an edge without intervals
        for (start, stop), polygons_by_child in neighborhood:
            interval_category = self._category(*path, f"Edge Interval: {[float(start), float(stop)]}")
            markers = [_marker('Edge', [edge_shape(edge, net)])]
            for child_index, polygons in polygons_by_child.items():
                layer_name = layer_names[child_index] if child_index < len(layer_names) else None
                markers.append(_marker(f"Child {child_index}: {layer_name or 'None'}",
                                       [polygon_shape(polygon) for polygon in polygons]))
            interval_category.categories.add(name=f"#{len(interval_category.categories) + 1}", markers=markers)
