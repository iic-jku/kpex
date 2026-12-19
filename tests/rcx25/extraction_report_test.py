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
from __future__ import annotations

import os
import tempfile
from typing import *

import allure
import klayout.rdb as rdb
import pytest

from kpex.kpex_cli import KpexCLI
from tests.common.lvsdb_fixtures import lvsdb_fixture_path


CELL = 'sideoverlap_simple_plates_li1_m1'
GDS_PATH = os.path.realpath(os.path.join(__file__, '..', '..', '..', 'testdata', 'designs', 'sky130A',
                                         'test_patterns', f"{CELL}.gds.gz"))


def extraction_report(*report_caps_args: str) -> rdb.ReportDatabase:
    with tempfile.TemporaryDirectory() as out_dir:
        KpexCLI().main(['main', 'extract',
                        '--pdk', 'sky130A',
                        '--lvsdb', lvsdb_fixture_path('sky130A', GDS_PATH),
                        '--out-dir', out_dir,
                        '--2.5D',
                        '--mode', 'CC',
                        *report_caps_args])
        report = rdb.ReportDatabase('')
        report.load(os.path.join(out_dir, f"{CELL}__{CELL}", f"{CELL}_k25d_pex_report.rdb.gz"))
        return report


def item_values(report: rdb.ReportDatabase, category: rdb.RdbCategory) -> List[List[str]]:
    return [[value.to_s() for value in item.each_value()] for item in report.each_item_per_category(category.rdb_id())]


@allure.parent_suite("kpex/2.5D Extraction Tests")
@allure.tag("PEX", "2.5D", "Report")
def test_report_has_the_capacitances_only_with_report_caps():
    # NOTE: a category for each capacitance contribution takes much memory and time on large layouts
    names = [c.name() for c in extraction_report().each_category()]
    assert [n for n in names if n.startswith('[C]')] == []

    report = extraction_report('--report-caps', 'y')
    categories = {c.name(): c for c in report.each_category()}
    assert '[C] Overlap' in categories
    assert '[C] Fringe / Side Overlap' in categories

    # NOTE: the polygons of an overlap have their nets, which the category names, and their overlap area none
    contributions = [contribution
                     for top in categories['[C] Overlap'].each_sub_category()
                     for bottom in top.each_sub_category()
                     for nets in bottom.each_sub_category()
                     for contribution in nets.each_sub_category()]
    assert contributions
    for contribution in contributions:
        net_top, net_bot = contribution.parent().name().split(' – ')
        top, bottom, area = contribution.each_sub_category()
        assert (top.name(), bottom.name(), area.name()) == ('Top Polygon', 'Bottom Polygon', 'Overlap Area')
        assert [values[1:] for values in item_values(report, top)] == [[f"text: {net_top}"]]
        assert [values[1:] for values in item_values(report, bottom)] == [[f"text: {net_bot}"]]
        assert item_values(report, area)
        assert all(len(values) == 1 and values[0].startswith('polygon: ') for values in item_values(report, area))

    # NOTE: a fringe goes from an edge to a polygon
    fringes = [contribution
               for inside_layer in categories['[C] Fringe / Side Overlap'].each_sub_category()
               for inside_net in inside_layer.each_sub_category()
               for outside_layer in inside_net.each_sub_category()
               for outside_net in outside_layer.each_sub_category()
               for contribution in outside_net.each_sub_category()]
    assert fringes
    for contribution in fringes:
        inside_edge, outside_polygon, *lateral_shield = contribution.each_sub_category()
        assert [values for values in item_values(report, inside_edge)
                if not (len(values) == 1 and values[0].startswith('edge: '))] == []
        assert [values for values in item_values(report, outside_polygon)
                if not (len(values) == 1 and values[0].startswith('polygon: '))] == []


@allure.parent_suite("kpex/2.5D Extraction Tests")
@allure.tag("PEX", "2.5D", "Report")
def test_report_caps_rejects_an_invalid_value(capsys: pytest.CaptureFixture):
    with pytest.raises(SystemExit):
        KpexCLI().main(['main', 'extract', '--pdk', 'sky130A', '--layout', GDS_PATH, '--2.5D', '--report-caps', 'maybe'])
    assert "argument --report-caps: Boolean value expected" in capsys.readouterr().err
