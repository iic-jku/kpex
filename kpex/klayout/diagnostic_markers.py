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
Renders portable diagnostic markers (see kpex.result.DiagnosticCategory) in a KLayout report database
"""

from itertools import groupby
from typing import Iterable, Optional

import klayout.db as kdb
import klayout.rdb as rdb
from google.protobuf.message import Message

from .planar_geometry import klayout_polygon
from ..common.planar_geometry import GridPolygon
from kpex_protobuf.kpex.geometry.shapes_pb2 import Point
from kpex_protobuf.kpex.result.diagnostic_markers_pb2 import DiagnosticCategory, DiagnosticShape


def _klayout_point(point: Point) -> kdb.Point:
    return kdb.Point(point.x, point.y)


def klayout_shape(shape: DiagnosticShape) -> kdb.Polygon | kdb.Edge:
    """
    :return: the polygon or edge of the shape, with its net as property, if it has one
    :raise ValueError: for a shape without kind, or without the shape its kind names

    NOTE: boxes and paths as polygons, as a report keeps the properties of polygons, not of boxes, and has boxes
          as polygons
    """
    match shape.kind:
        case DiagnosticShape.BOX:
            box = _shape_of_kind(shape, 'box')
            net = box.net
            polygon = kdb.Polygon(kdb.Box(_klayout_point(box.lower_left), _klayout_point(box.upper_right)))
        case DiagnosticShape.PATH:
            path = _shape_of_kind(shape, 'path')
            net = path.net
            polygon = kdb.Path([_klayout_point(point) for point in path.points], path.width).polygon()
        case DiagnosticShape.POLYGON:
            diagnostic_polygon = _shape_of_kind(shape, 'polygon')
            net = diagnostic_polygon.net
            polygon = klayout_polygon(GridPolygon.of_message(diagnostic_polygon.polygon))
        case DiagnosticShape.EDGE:
            edge = _shape_of_kind(shape, 'edge')
            klayout_edge = kdb.Edge(_klayout_point(edge.p1), _klayout_point(edge.p2))
            return kdb.EdgeWithProperties(klayout_edge, {'net': edge.net}) if edge.net else klayout_edge
        case DiagnosticShape.KIND_UNSPECIFIED:
            raise ValueError("diagnostic shape without kind")
        case _:
            raise NotImplementedError(f"KLayout report shape of the diagnostic shape kind {shape.kind!r}")
    return kdb.PolygonWithProperties(polygon, {'net': net}) if net else polygon


def _shape_of_kind(shape: DiagnosticShape, field: str) -> Message:
    """
    :param field: of the shape that its kind names
    :raise ValueError: if the shape has another or no shape
    """
    given = shape.WhichOneof('shape')
    if given != field:
        kind = DiagnosticShape.Kind.Name(shape.kind)
        raise ValueError(f"diagnostic shape of kind {kind} with {given if given else 'no shape'} instead of {field}")
    return getattr(shape, field)


def add_diagnostic_categories(report: rdb.ReportDatabase,
                              cell: rdb.RdbCell,
                              parent: Optional[rdb.RdbCategory],
                              categories: Iterable[DiagnosticCategory],
                              dbu: float):
    """
    Adds the categories below the parent, with a category of each marker, named by its title,
    which has an item of each of its shapes, in their order

    :param cell: of the report, which the markers are in
    :param parent: of the categories, or None for top-level categories
    :param dbu: the database unit of the layout, in µm
    """
    trans = kdb.CplxTrans(mag=dbu)
    for category in categories:
        rdb_category = report.create_category(parent, category.name)
        add_diagnostic_categories(report, cell, rdb_category, category.categories, dbu)
        for marker in category.markers:
            marker_category = report.create_category(rdb_category, marker.title)
            # NOTE: KLayout creates the items of a list of one type, e.g. of edges with properties
            for _, shapes in groupby((klayout_shape(shape) for shape in marker.shapes), key=type):
                report.create_items(cell.rdb_id(), marker_category.rdb_id(), trans, list(shapes))
