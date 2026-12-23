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

import contextlib
import os
from pathlib import Path
from typing import *
from unittest import mock

import allure
import klayout.rdb as rdb
import pytest

from kpex.env import Env
from kpex.kpex_cli import KpexCLI
from kpex.pex25d.diagnostics import ExitCode
from kpex.rcx25.c._diagnostics import CapacitanceDiagnostics
from kpex.rcx25.extraction_reporter import ReportRequest
from kpex.rcx25.extractor import RCX25Extractor
from kpex.rcx25.r.r_extractor import RExtractionTechError
from kpex.run_result import FileKind
from tests.common.cli_runner import run_cli
from tests.common.lvsdb_fixtures import lvsdb_fixture_path


CELL = 'sideoverlap_simple_plates_li1_m1'
GDS_PATH = os.path.realpath(os.path.join(__file__, '..', '..', '..', 'testdata', 'designs', 'sky130A',
                                         'test_patterns', f"{CELL}.gds.gz"))


def extract(out_dir: Path, *arguments: str) -> Tuple[KpexCLI, int, str]:
    """
    :return: the run, its exit code and its output
    """
    cli = KpexCLI()
    code, output = run_cli(cli.main, ['kpex', 'extract', '--pdk', 'sky130A', '--2.5D',
                                      '--lvsdb', lvsdb_fixture_path('sky130A', GDS_PATH),
                                      '--out-dir', str(out_dir), *arguments])
    return cli, code, output


def report_path(out_dir: Path) -> Path:
    return out_dir / f"{CELL}__{CELL}" / f"{CELL}_k25d_pex_report.rdb.gz"


def listed_reports(cli: KpexCLI) -> List[str]:
    """
    :return: the paths of the reports that the result file of the run lists
    """
    return [item.path for item in cli.run_result.files if item.kind == FileKind.REPORT]


def extraction_report(out_dir: Path, *arguments: str) -> rdb.ReportDatabase:
    cli, code, output = extract(out_dir, *arguments)
    assert code == 0, output
    assert listed_reports(cli) == [str(report_path(out_dir))]
    report = rdb.ReportDatabase('')
    report.load(str(report_path(out_dir)))
    return report


def item_values(report: rdb.ReportDatabase, category: rdb.RdbCategory) -> List[List[str]]:
    return [[value.to_s() for value in item.each_value()] for item in report.each_item_per_category(category.rdb_id())]


@allure.parent_suite("kpex/2.5D Extraction Tests")
@allure.tag("PEX", "2.5D", "Report")
@pytest.mark.parametrize('options,markers', [
    (('--report-resistances', 'y'), {'[R] Extraction Result'}),
    (('--report-caps', 'y'), {'[C] Overlap', '[C] Fringe / Side Overlap'}),
    (('--report-caps', 'y', '--log-level', 'debug'),
     {'[C] Overlap', '[C] Fringe / Side Overlap', '[C] Edge Neighborhood Visitor'}),
    (('--report-resistances', 'y', '--report-caps', 'y'),
     {'[R] Extraction Result', '[C] Overlap', '[C] Fringe / Side Overlap'}),
])
def test_report_has_the_markers_its_options_ask_for(tmp_path: Path, options: Tuple[str, ...], markers: Set[str]):
    # NOTE: the resistor networks and the contributions each take much memory and time on large layouts (#1104), so
    #       neither comes with the other. Any report of the mode has the request
    report = extraction_report(tmp_path, '--mode', 'RC', *options)
    assert {c.name() for c in report.each_category()} == {'[R] Extraction Request', *markers}


@allure.parent_suite("kpex/2.5D Extraction Tests")
@allure.tag("PEX", "2.5D", "Report", "Memory")
@pytest.mark.parametrize('options', [
    (), ('--report-resistances', 'n', '--report-caps', 'n'), ('--log-level', 'debug'),
], ids=['default', 'off', 'debug'])
def test_run_without_a_report_makes_nothing_of_it(tmp_path: Path, options: Tuple[str, ...]):
    # NOTE: #1104: for a digital block, the report took some 8 GB in memory, whether anyone opens it or not.
    #       At debug level, the neighborhoods of the edges are for the report only
    diagnostics: List[CapacitanceDiagnostics] = []
    initialize = CapacitanceDiagnostics.__init__

    def record(self: CapacitanceDiagnostics, *args, **kwargs):
        initialize(self, *args, **kwargs)
        diagnostics.append(self)

    with mock.patch.object(rdb, 'ReportDatabase', side_effect=AssertionError('makes a report')), \
         mock.patch.object(CapacitanceDiagnostics, '__init__', record):
        cli, code, output = extract(tmp_path, '--mode', 'RC', *options)
    assert code == 0, output
    assert diagnostics and not any(d.categories() for d in diagnostics)
    assert listed_reports(cli) == [] and not report_path(tmp_path).exists()


@allure.parent_suite("kpex/2.5D Extraction Tests")
@allure.tag("PEX", "2.5D", "Report")
@pytest.mark.parametrize('fail', [False, True])
@pytest.mark.parametrize('again', ['--lvsdb', '--from-pex-input'])
def test_rerun_leaves_no_report_of_the_earlier_run(tmp_path: Path, again: str, fail: bool):
    # NOTE: the report has the name of the cell, so that of an earlier run would pass as the report of the rerun,
    #       also if the rerun fails, and also in the run directory of a prepared input, which has the input's name
    source = tmp_path / f'{CELL}.pb'
    extraction_report(tmp_path, '--mode', 'RC', '--report-resistances', 'y', '--out-pex-input', str(source))
    failure = RExtractionTechError("the tech info has no sheet resistance of li1")
    with mock.patch.object(RCX25Extractor, 'extract', side_effect=failure) if fail else contextlib.nullcontext():
        if again == '--lvsdb':
            cli, code, output = extract(tmp_path, '--mode', 'RC')
        else:
            cli = KpexCLI()
            code, output = run_cli(cli.main, ['kpex', 'extract', '--2.5D', again, str(source),
                                              '--out-dir', str(tmp_path)])
    assert code == (ExitCode.DIAGNOSTIC_ERRORS if fail else 0), output
    assert cli.run_result.run_dir == str(report_path(tmp_path).parent)
    assert listed_reports(cli) == [] and not report_path(tmp_path).exists()


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "PEX", "2.5D", "Report")
@pytest.mark.parametrize('arguments,message', [
    (('--2.5D', '--report-resistances', 'y'), '--report-resistances needs --mode R or RC; CC extracts'),
    (('--2.5D', '--mode', 'C', '--report-resistances', 'y'), '--report-resistances needs --mode R or RC; C extracts'),
    (('--2.5D', '--mode', 'R', '--report-caps', 'y'), '--report-caps needs --mode C, CC or RC; R extracts'),
    (('--magic', '--report-resistances', 'y'), '--report-resistances: only the 2.5D engine writes a report'),
    (('--magic', '--report-caps', 'y'), '--report-caps: only the 2.5D engine writes a report'),
])
def test_report_options_need_what_they_report(arguments: Tuple[str, ...], message: str,
                                              capsys: pytest.CaptureFixture):
    def parse(*options: str):
        KpexCLI.parse_args(['extract', '--pdk', 'sky130A', '--layout', GDS_PATH, *options], Env.from_os_environ())

    with pytest.raises(SystemExit) as exit_info:
        parse(*arguments)
    assert exit_info.value.code == ExitCode.USAGE
    assert message in ' '.join(capsys.readouterr().err.split())
    parse(*arguments[:-1], 'n')  # NOTE: only a report that is on needs something


@allure.parent_suite("Unit Tests")
@allure.tag("PEX", "2.5D", "Report")
def test_request_of_an_empty_report_is_rejected():
    with pytest.raises(ValueError, match='needs the resistances, the capacitances or both'):
        ReportRequest(path='report.rdb.gz', resistances=False, capacitances=False)


@allure.parent_suite("kpex/2.5D Extraction Tests")
@allure.tag("PEX", "2.5D", "Report")
def test_report_shows_the_shapes_of_each_capacitance(tmp_path: Path):
    report = extraction_report(tmp_path, '--mode', 'CC', '--report-caps', 'y')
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
@pytest.mark.parametrize('option', ['--report-resistances', '--report-caps'])
def test_report_options_reject_an_invalid_value(option: str, capsys: pytest.CaptureFixture):
    with pytest.raises(SystemExit):
        KpexCLI().main(['main', 'extract', '--pdk', 'sky130A', '--layout', GDS_PATH, '--2.5D', option, 'maybe'])
    assert f"argument {option}: Boolean value expected" in capsys.readouterr().err
