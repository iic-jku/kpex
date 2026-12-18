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

from typing import Iterable

import klayout.db as kdb
import klayout.rdb as rdb

from kpex_protobuf.kpex.geometry.shapes_pb2 import Point
from kpex_protobuf.kpex.result.diagnostic_markers_pb2 import DiagnosticCategory, DiagnosticShape


def _klayout_point(point: Point) -> kdb.Point:
    return kdb.Point(point.x, point.y)


def klayout_outline(shape: DiagnosticShape) -> kdb.Polygon:
    """
    :return: the outline of the shape, with its net as property, if it has one

    NOTE: a polygon, as a report keeps the properties of polygons, not of boxes, and has boxes as polygons
    """
    match shape.kind:
        case DiagnosticShape.BOX:
            net = shape.box.net
            polygon = kdb.Polygon(kdb.Box(_klayout_point(shape.box.lower_left), _klayout_point(shape.box.upper_right)))
        case DiagnosticShape.PATH:
            net = shape.path.net
            polygon = kdb.Path([_klayout_point(point) for point in shape.path.points], shape.path.width).polygon()
        case _:
            raise NotImplementedError(f"KLayout report shape of the diagnostic shape kind {shape.kind!r}")
    return kdb.PolygonWithProperties(polygon, {'net': net}) if net else polygon


def add_diagnostic_categories(report: rdb.ReportDatabase,
                              cell: rdb.RdbCell,
                              parent: rdb.RdbCategory,
                              categories: Iterable[DiagnosticCategory],
                              dbu: float):
    """
    Adds the categories below the parent, with a category of each marker, named by its title,
    which has an item of the outline of each of its shapes

    :param cell: of the report, which the markers are in
    :param dbu: the database unit of the layout, in µm
    """
    trans = kdb.CplxTrans(mag=dbu)
    for category in categories:
        rdb_category = report.create_category(parent, category.name)
        add_diagnostic_categories(report, cell, rdb_category, category.categories, dbu)
        for marker in category.markers:
            report.create_items(cell.rdb_id(), report.create_category(rdb_category, marker.title).rdb_id(),
                                trans, [klayout_outline(shape) for shape in marker.shapes])
