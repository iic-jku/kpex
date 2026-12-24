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
The kpex command line tool, run more than once in a process (e.g. by tests or by a script)
"""

from __future__ import annotations

import contextlib
from decimal import Decimal
import gzip
import json
import logging
import os
from pathlib import Path
import re
import shutil
import sys
from typing import *
from unittest import mock
import weakref

import allure
import pytest

import klayout.db as kdb
import klayout.rdb as rdb

from kpex.common.pex_result import read_pex_result
from kpex.fastercap.fastercap_error import FasterCapError
from kpex.klayout.lvsdb_extractor import KLayoutExtractionContext, labels_of_texts
from kpex.klayout.netlist_csv import NetlistCSVWriter
from kpex.kpex_cli import ArgumentValidationError, KpexCLI, halo_default_help, side_halo_by_pdk
from kpex.log import LogLevel
from kpex.netlist.spice_reader import SpiceReader
from kpex.pdk_config import PDK
from kpex.pex25d.diagnostics import ExitCode
from kpex.pex25d.reader import read_pex25d_text
from kpex.rcx25._summary import ParasiticElements
from kpex.rcx25.extraction_result import rcx25_result_summary
from kpex.rcx25.extraction_results import ExtractionSummary, NetworkNodeNames
from kpex.rcx25.extractor import RCX25Extractor
from kpex.rcx25.r.r_extractor import RExtractionTechError
from kpex.run_result import RESULT_FILE_NAME
from kpex.tech_info import TechDefError, TechInfo
from kpex.util.protobuf_json import parse_protobuf_json
from kpex.version import __version__
from tests.common.file_system import file_system_identifies, file_tree
from kpex_protobuf.kpex.r.r_network_pb2 import RNetwork
from kpex_protobuf.kpex.result.pex_result_pb2 import PEXResult
from kpex_protobuf.kpex.tech.tech_catalog_pb2 import TechnologyCatalog
import kpex_protobuf.kpex.tech.tech_pb2 as tech_pb2
from tests.common.cli_runner import run_cli, run_cli_process, run_python_script, run_result
from tests.common.device_model_mappings import NMOS, device_models
from tests.common.lvsdb_fixtures import lvsdb_fixture_path
from tests.common.pdk_test_config import PDKName, PDKTestConfig
from tests.common.saved_fastercap_result import identified_fastercap
from tests.rcx25.rcx25_test_helpers import spice_netlist_ports


NFET_GDS_PATH = PDKTestConfig(PDKName.SKY130A).gds_path('test_patterns', 'nfet_li1.gds.gz')
NFET_IN_SUBCELL_GDS_PATH = PDKTestConfig(PDKName.SKY130A).gds_path('test_patterns', 'nfet_li1_in_subcell.gds.gz')
INV_1_GDS_PATH = PDKTestConfig(PDKName.SKY130A).gds_path('sky130_fd_sc_hd__inv_1', 'sky130_fd_sc_hd__inv_1.gds.gz')

SCHEMATIC_WARNING = "--schematic supplies matched names of nets without a label, and device names and port order " \
                    "for 2.5D output. --check checks device classes, totals and top pins. " \
                    "Use regular LVS for full verification"

PEAK_MEMORY_LINE = re.compile(r"Peak memory \(resident set size\) after (.+): \d+(\.\d)? (B|KiB|MiB|GiB)"
                              r"(, largest subprocess \d+(\.\d)? (B|KiB|MiB|GiB))?")


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Ports")
@pytest.mark.parametrize('command', ['extract', 'pex25d'])
@pytest.mark.parametrize('policy, message', [
    ('unknown', r"invalid choice: 'unknown' \(choose from '?auto'?, '?top'?\)"),
    ('top', '--port-labels top needs --layout'),
])
def test_port_policy_is_validated_before_loading_inputs(command: str, policy: str, message: str, tmp_path: Path):
    with mock.patch.object(kdb.LayoutVsSchematic, 'read', side_effect=AssertionError('must not load LVSDB')):
        code, output = run_cli(KpexCLI().main, ['kpex', command, '--pdk', 'sky130A',
                                                '--lvsdb', '/nonexistent/layout.lvsdb',
                                                '--port-labels', policy, '--out-dir', str(tmp_path)])
    assert code == ExitCode.USAGE, output
    assert re.search(message, ' '.join(output.split())), output


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "PEX25D", "Ports")
@pytest.mark.parametrize('pattern, policy, pin_names', [
    ('internal_child_labels', 'auto', ['pin:outer']),
    ('label_only_in_child_cell', 'auto', ['pin:inner']),
    ('label_only_in_child_cell', 'top', []),
])
def test_pex25d_terminals_follow_the_port_label_policy(pattern: str, policy: str, pin_names: List[str], tmp_path: Path):
    gds = PDKTestConfig(PDKName.IHP_SG13G2).gds_path('test_patterns', f'{pattern}.gds.gz')
    path = tmp_path / 'ports.pex25d'
    code, output = run_cli(KpexCLI().main, ['kpex', 'pex25d', '--pdk', 'ihp-sg13g2',
                                            '--lvsdb', lvsdb_fixture_path('ihp-sg13g2', gds), '--layout', gds,
                                            '--port-labels', policy, '--out-file', str(path),
                                            '--out-dir', str(tmp_path)])
    assert code == 0, output
    scene = read_pex25d_text(path.read_bytes(), str(path))
    assert sorted(terminal.name for terminal in scene.terminals if terminal.name.startswith('pin:')) == pin_names


def logged_peak_memory_stages(output: str) -> List[str]:
    """
    :return: the stages that the output of run_cli logs the peak memory after
    """
    return [match.group(1) for match in map(PEAK_MEMORY_LINE.fullmatch, output.splitlines()) if match]


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Logging")
@pytest.mark.parametrize('gds_path, log_dir', [
    (None, ''),  # NOTE: an error before the run directory is known, the logs stay in --out-dir
    (NFET_GDS_PATH, 'nfet_li1__nfet_li1'),  # NOTE: an error after, the logs move to the run directory
], ids=['missing layout', 'missing KLayout'])
def test_log_files_hold_their_own_run_only(gds_path: Optional[str], log_dir: str,
                                           tmp_path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv('KPEX_KLAYOUT_EXE', str(tmp_path / 'no_klayout'))
    for run in ('first', 'second'):
        out_dir = str(tmp_path / run)
        code, output = run_cli(KpexCLI().main, ['kpex', 'extract', '--pdk', 'sky130A', '--2.5D',
                                                '--layout', gds_path or os.path.join(out_dir, 'missing.gds'),
                                                '--out-dir', out_dir])
        assert code == 1, output
    for log_name in ('kpex.log', 'kpex_plain.log'):
        with open(tmp_path / 'first' / log_dir / log_name, encoding='utf-8') as f:
            log = f.read()
        assert log.count('Layout input file passed, running in LVS mode') == 1, log


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Logging")
def test_written_netlist_csv_is_logged_as_written(tmp_path):
    # NOTE: read as UTF-8, which it is written in, and so are the log files,
    #       also where the platform's encoding differs (cp1252 on Windows, which has no Ω)
    code, output = run_cli(KpexCLI().main, ['kpex', 'extract', '--pdk', 'sky130A', '--2.5D',
                                            '--lvsdb', lvsdb_fixture_path('sky130A', NFET_GDS_PATH),
                                            '--out-dir', str(tmp_path)])
    assert code == 0, output
    header = 'Device;Net1;Net2;Capacitance [fF];Resistance [Ω]'
    assert header in output.splitlines(), output
    for log_name in ('kpex.log', 'kpex_plain.log'):
        with open(tmp_path / 'nfet_li1__nfet_li1' / log_name, encoding='utf-8') as f:
            log_lines = f.read().splitlines()
        assert any(line.endswith(header) for line in log_lines), log_lines


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "PEX", "2.5D")
@pytest.mark.parametrize('mode', ['CC', 'R', 'RC'])
def test_extraction_summary_is_computed_once_for_all_netlist_outputs(mode: str, tmp_path: Path):
    summaries: List[ExtractionSummary] = []
    net_names: List[Collection[str]] = []
    port_labels: List[Mapping[str, Sequence[str]]] = []

    def record_summary(result: PEXResult, circuit_net_names: Collection[str],
                       port_labels_by_net: Mapping[str, Sequence[str]],
                       node_names_by_net: Mapping[str, NetworkNodeNames]) -> ExtractionSummary:
        summary = rcx25_result_summary(result, circuit_net_names, port_labels_by_net, node_names_by_net)
        summaries.append(summary)
        net_names.append(circuit_net_names)
        port_labels.append(port_labels_by_net)
        return summary

    cli = KpexCLI()
    with mock.patch('kpex.kpex_cli.rcx25_result_summary', side_effect=record_summary) as summarize_mock, \
            mock.patch.object(ParasiticElements, 'of_summary', side_effect=ParasiticElements.of_summary) as sort_mock:
        code, output = run_cli(cli.main, ['kpex', 'extract', '--pdk', 'sky130A', '--2.5D', '--mode', mode,
                                         '--lvsdb', lvsdb_fixture_path('sky130A', NFET_GDS_PATH),
                                         '--out-dir', str(tmp_path)])
    assert code == 0, output
    assert summarize_mock.call_count == 1
    assert sort_mock.call_count == 1
    # NOTE: CSV writing, expansion and checks leave the shared summary's values unchanged, bit for bit,
    #       which is that of the result as saved
    saved = read_pex_result(tmp_path / 'nfet_li1__nfet_li1' / 'nfet_li1_k25d_pex_result.pb')
    assert summaries[0] == rcx25_result_summary(saved, net_names[0], port_labels[0])


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "PEX", "2.5D")
@pytest.mark.parametrize('mode', ['R', 'RC'])
def test_nodes_are_named_once_for_the_extraction_and_all_netlists(mode: str, tmp_path: Path):
    # NOTE: it takes seconds for a large layout. DSPF needs the names too, for the locations of the nodes
    name_nodes = NetworkNodeNames.from_network
    named: Counter[str] = Counter()

    def count_names(network: RNetwork, *args: Any) -> NetworkNodeNames:
        named[network.net_name] += 1
        return name_nodes(network, *args)

    lvsdb_options = ['--lvsdb', lvsdb_fixture_path('sky130A', NFET_GDS_PATH)]
    options = ['kpex', 'extract', '--pdk', 'sky130A', '--2.5D', '--mode', mode, '--netlist-format', 'dspf',
               *lvsdb_options]
    with mock.patch.object(NetworkNodeNames, 'from_network', count_names):
        code, output = run_cli(KpexCLI().main, [*options, '--out-dir', str(tmp_path / 'live')])
        assert code == 0, output
        assert named and set(named.values()) == {1}, named

        named.clear()
        result_path = tmp_path / 'live' / 'nfet_li1__nfet_li1' / 'nfet_li1_k25d_pex_result.pb'
        code, output = run_cli(KpexCLI().main, [*options, '--from-result', str(result_path),
                                                '--out-dir', str(tmp_path / 'again')])
        assert code == 0, output
        assert named and set(named.values()) == {1}, named


@allure.parent_suite("Unit Tests")
@allure.tag("CLI")
def test_run_without_subcommand_is_an_extraction_with_a_warning(tmp_path):
    # NOTE: the former command line, deprecated, which no other test uses
    code, output = run_cli(KpexCLI().main, ['kpex', '--pdk', 'sky130A', '--2.5D',
                                            '--lvsdb', lvsdb_fixture_path('sky130A', NFET_GDS_PATH),
                                            '--out-dir', str(tmp_path)])
    assert code == 0, output
    assert "Calling kpex without a subcommand is deprecated; treating this run as 'kpex extract …'" in output
    assert os.path.isfile(tmp_path / 'nfet_li1__nfet_li1' / 'nfet_li1_k25d_pex_netlist.spice'), output


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Logging")
def test_log_names_the_peak_memory_after_each_stage(tmp_path):
    code, output = run_cli(KpexCLI().main, ['kpex', 'extract', '--pdk', 'sky130A', '--2.5D', '--mode', 'RC',
                                            '--reduce', 'floating',
                                            '--lvsdb', lvsdb_fixture_path('sky130A', NFET_GDS_PATH),
                                            '--out-dir', str(tmp_path)])
    assert code == 0, output
    assert logged_peak_memory_stages(output) == ['preparing the LVSDB', 'the resistance extraction',
                                                 'the capacitance extraction', 'the netlist', 'the netlist reduction',
                                                 'the run'], output


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Memory")
def test_netlists_are_written_without_report_databases_in_memory(tmp_path, monkeypatch):
    # NOTE: #1035: the report of a large layout, loaded to check it, took hundreds of MiB that the netlists had to
    #       fit beside. Checked by whether any report database is alive, as the resident memory depends on the
    #       platform and its allocator, and on the layout being large
    created: List[Tuple] = []
    alive: weakref.WeakSet = weakref.WeakSet()

    class TrackedReportDatabase(rdb.ReportDatabase):
        def __init__(self, *args):
            super().__init__(*args)
            created.append(args)
            alive.add(self)

    alive_while_writing: List[str] = []
    write_netlists = KpexCLI.write_kpex_2_5d_netlists

    def write_netlists_checked(cli: KpexCLI, *args, **kwargs):
        alive_while_writing.extend(report.filename() or report.name() for report in alive)
        write_netlists(cli, *args, **kwargs)

    monkeypatch.setattr(rdb, 'ReportDatabase', TrackedReportDatabase)
    monkeypatch.setattr(KpexCLI, 'write_kpex_2_5d_netlists', write_netlists_checked)
    code, output = run_cli(KpexCLI().main, ['kpex', 'extract', '--pdk', 'sky130A', '--2.5D', '--mode', 'R',
                                            '--report-resistances', 'y',
                                            '--lvsdb', lvsdb_fixture_path('sky130A', NFET_GDS_PATH),
                                            '--out-dir', str(tmp_path)])
    assert code == 0, output
    assert len(created) >= 2, created  # NOTE: the one written, and the one loaded to check it
    assert alive_while_writing == []


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Logging")
def test_log_names_the_peak_memory_of_a_failed_run(tmp_path):
    # NOTE: e.g. to size the next run
    failure = FasterCapError("FasterCap failed with exit code 75 (GMRES didn't converge) after 1s, see log file: x")
    with mock.patch.object(KpexCLI, 'run_extraction', side_effect=failure):
        code, output = run_cli(KpexCLI().main, ['kpex', 'extract', '--pdk', 'sky130A', '--2.5D',
                                                '--lvsdb', lvsdb_fixture_path('sky130A', NFET_GDS_PATH),
                                                '--out-dir', str(tmp_path)])
    assert code == ExitCode.DIAGNOSTIC_ERRORS, output
    assert logged_peak_memory_stages(output) == ['the run'], output


@allure.parent_suite("Unit Tests")
@allure.tag("CLI")
def test_extraction_loads_no_modules_only_help_or_calibration_need():
    # NOTE: they took 35 ms of each run, also of short ones (#1038)
    result = run_python_script("import sys\n"
                               "from kpex.env import Env\n"
                               "from kpex.kpex_cli import KpexCLI\n"
                               "args = KpexCLI.parse_args(['extract', '--pdk', 'sky130A', '--2.5D'], "
                               "Env.from_os_environ())\n"
                               "assert args.command == 'extract'\n"
                               "loaded = [m for m in sys.modules if m.startswith(('rich.markdown', 'markdown_it', "
                               "'kpex.calibration'))]\n"
                               "assert not loaded, loaded\n")
    assert result.returncode == 0, result.stderr


@allure.parent_suite("Unit Tests")
@allure.tag("CLI")
def test_only_the_program_collects_garbage_less_often():
    # NOTE: a program that imports KPEX, and even runs its CLI class, keeps its own settings, and its objects stay
    #       frozen or not. Their number says nothing, as Python can start with some, and frees them while it runs
    result = run_python_script("import gc\n"
                               "from unittest import mock\n"
                               "gc.set_threshold(500, 7, 8)\n"
                               "frozen = []\n"
                               "gc.freeze()\n"
                               "collected = []\n"
                               "def settings():\n"
                               "    ids = set(map(id, gc.get_objects()))\n"
                               "    of_objects = id(frozen) in ids, id(collected) in ids\n"
                               "    return gc.get_threshold(), gc.isenabled(), *of_objects\n"
                               "before = settings()\n"
                               "assert before == ((500, 7, 8), True, False, True), before\n"
                               "import kpex.__main__\n"
                               "import kpex.common.processes\n"
                               "from kpex.kpex_cli import KpexCLI\n"
                               "assert settings() == before, settings()\n"
                               "try:\n"
                               "    KpexCLI().main(['kpex', '--version'])\n"
                               "except SystemExit as exit:\n"
                               "    assert not exit.code, exit.code\n"
                               "assert settings() == before, settings()\n"
                               "with mock.patch.object(KpexCLI, 'main') as run:\n"
                               "    run.side_effect = lambda argv: print('program', *settings()[:2])\n"
                               "    kpex.__main__.main()\n")
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines()[-1] == 'program (100000, 7, 8) True'


@allure.parent_suite("Unit Tests")
@allure.tag("CLI")
@pytest.mark.parametrize('arguments, expected', [
    (['--help'], ['calibrate Prepare, solve, collect', 'PDK_ROOT Optional (required for default magicrc)']),
    (['calibrate', '--help'], ['Prepare patterns, run bounded field solves', 'export-candidate Assemble replayed']),
    (['help', 'calibrate'], ['Prepare patterns, run bounded field solves', 'export-candidate Assemble replayed']),
])
def test_help_shows_tables_and_calibration_commands(arguments: List[str], expected: List[str]):
    code, output = run_cli(KpexCLI().main, ['kpex', *arguments])
    assert code == 0, output
    for text in expected:
        assert text in ' '.join(output.split()), output
    assert '| ---' not in output  # NOTE: Markdown of a table that wasn't rendered


@allure.parent_suite("Unit Tests")
@allure.tag("CLI")
def test_help_names_the_default_halo_of_the_tech_infos():
    code, output = run_cli(KpexCLI().main, ['kpex', 'extract', '--help'])
    assert code == 0, output
    assert "(default is the tech info's, 8 µm in all PDKs)" in ' '.join(output.split()), output


@allure.parent_suite("Unit Tests")
@allure.tag("CLI")
@pytest.mark.parametrize('halo_by_pdk, default_help', [
    ({'gf180mcuD': 8.0, 'sky130A': 8.0}, "the tech info's, 8 µm in all PDKs"),
    ({'sky130A': 10.0, 'gf180mcuD': 8.0}, "the tech info's, 8 µm in gf180mcuD, 10 µm in sky130A"),
    ({}, "the tech info's"),
], ids=['same halo', 'different halos', 'no tech info'])
def test_halo_default_help_names_the_halo_of_each_pdk(halo_by_pdk: Dict[str, float], default_help: str):
    assert halo_default_help(halo_by_pdk) == default_help


@allure.parent_suite("Unit Tests")
@allure.tag("CLI")
@pytest.mark.parametrize('failure', [FileNotFoundError('missing'), TechDefError('broken')], ids=['missing', 'broken'])
def test_pdk_without_readable_tech_info_is_left_out_of_the_halo_help(failure: Exception):
    # NOTE: its runs fail with an error (validate_args), the help and the runs of the other PDKs don't
    parse_tech_def = TechInfo.parse_tech_def

    def parse_but_sky130A(jsonpb_path: str) -> tech_pb2.Technology:
        if jsonpb_path == PDK.SKY130A.config.tech_pb_json_path:
            raise failure
        return parse_tech_def(jsonpb_path)

    side_halo_by_pdk.cache_clear()
    try:
        with mock.patch.object(TechInfo, 'parse_tech_def', side_effect=parse_but_sky130A):
            assert sorted(side_halo_by_pdk()) == sorted(set(PDK) - {PDK.SKY130A})
    finally:
        side_halo_by_pdk.cache_clear()


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Logging")
@pytest.mark.parametrize('halo_args, logged_halo', [
    ([], "Sidewall halo: 8 µm (tech info of sky130A)"),
    (['--halo', '2.5'], "Sidewall halo: 2.5 µm (--halo)"),
], ids=['tech info', 'custom'])
def test_log_names_the_halo_of_the_run(halo_args: List[str], logged_halo: str, tmp_path):
    code, output = run_cli(KpexCLI().main, ['kpex', 'extract', '--pdk', 'sky130A', '--2.5D', *halo_args,
                                            '--lvsdb', lvsdb_fixture_path('sky130A', NFET_GDS_PATH),
                                            '--out-dir', str(tmp_path)])
    assert code == 0, output
    assert logged_halo in output.splitlines(), output


@allure.parent_suite("Unit Tests")
@allure.tag("CLI")
@pytest.mark.parametrize('halo', ['0', '-1', 'nan', 'inf'])
def test_halo_that_is_not_positive_is_a_usage_error(halo: str, tmp_path):
    # NOTE: 0 failed the extraction with a ZeroDivisionError, -1 left out all capacitances (#419)
    code, output = run_cli(KpexCLI().main, ['kpex', 'extract', '--pdk', 'sky130A', '--2.5D', f'--halo={halo}',
                                            '--lvsdb', lvsdb_fixture_path('sky130A', NFET_GDS_PATH),
                                            '--out-dir', str(tmp_path)])
    assert code == ExitCode.USAGE, output
    assert f"argument --halo: must be a finite number > 0 (in µm), got '{halo}'" in output
    assert list(tmp_path.iterdir()) == []  # NOTE: before the run, which writes its logs into --out-dir


@allure.parent_suite("Unit Tests")
@allure.tag("CLI")
def test_halo_beyond_the_coordinate_range_is_rejected_before_the_extraction(tmp_path):
    # NOTE: 1e300 µm failed in KLayout's Box.enlarged, 2147483 µm wrapped around in it and lost all
    #       capacitances (#959). The largest halo below the range that the error states extracts them.
    def extract(halo: str) -> Tuple[int, str]:
        return run_cli(KpexCLI().main, ['kpex', 'extract', '--pdk', 'sky130A', '--2.5D', '--mode', 'CC',
                                        '--halo', halo, '--lvsdb', lvsdb_fixture_path('sky130A', NFET_GDS_PATH),
                                        '--out-dir', str(tmp_path / halo)])

    limits = set()
    for halo in ('1e300', '2147483'):
        code, output = extract(halo)
        assert code == 1, output
        match = re.search(r"--halo: Side halo must be > 0 and < ([0-9.]+) µm", output)
        assert match, output
        limits.add(match.group(1))
        assert 'Sidewall halo:' not in output, output  # NOTE: logged by the extraction
    [limit] = limits
    code, output = extract(limit)
    assert code == 1, output

    below = str(Decimal(limit) - Decimal('0.001'))  # NOTE: one DBU of sky130A below the limit
    code, output = extract(below)
    assert code == 0, output
    with open(tmp_path / below / 'nfet_li1__nfet_li1' / 'nfet_li1_k25d_pex_netlist.spice', encoding='utf-8') as f:
        capacitors = [line.split()[1:3] for line in f if line.startswith('C')]
    assert sorted(capacitors) == [['D', 'G'], ['D', 'S'], ['D', 'VNB'], ['G', 'S'], ['G', 'VNB'], ['S', 'VNB']]


@allure.parent_suite("Unit Tests")
@allure.tag("CLI")
@pytest.mark.parametrize('value', ['xml', 'PB', 'pb.json', ''])
def test_unknown_result_encoding_is_a_usage_error_listing_the_encodings(value: str, tmp_path: Path):
    # NOTE: the suffix and a name of another case are no encoding either
    code, output = run_cli(KpexCLI().main, ['kpex', 'extract', '--pdk', 'sky130A', '--2.5D',
                                            f'--pex-result-format={value}',
                                            '--lvsdb', lvsdb_fixture_path('sky130A', NFET_GDS_PATH),
                                            '--out-dir', str(tmp_path)])
    assert code == ExitCode.USAGE, output
    # NOTE: whether argparse quotes the choices differs between Python patch releases
    assert re.search(rf"argument --pex-result-format: invalid choice: '{value}' \(choose from '?pb'?, '?json'?\)",
                     output), output
    assert list(tmp_path.iterdir()) == []  # NOTE: before the run, which writes its logs into --out-dir


@allure.parent_suite("Unit Tests")
@allure.tag("CLI")
@pytest.mark.parametrize('command_args', [['extract', '--2.5D'], ['pex25d', '--out-file', 'x.pex25d']],
                         ids=['extract', 'pex25d'])
@pytest.mark.parametrize('pattern, reason', [
    ('all,none', "Multiple choice pattern can't have both subpatterns all and none"),
    ('al', "Multiple choice pattern can only have the subpatterns all, none, +name and -name, not 'al'"),
], ids=['all and none', 'typo'])
def test_invalid_dielectric_filter_is_a_usage_error(command_args: List[str], pattern: str, reason: str, tmp_path,
                                                    monkeypatch: pytest.MonkeyPatch):
    # NOTE: the message of the pattern only showed in a traceback, after the input was read (#431),
    #       a typo was ignored (#451)
    monkeypatch.chdir(tmp_path)  # NOTE: where a run that isn't stopped would write x.pex25d
    code, output = run_cli(KpexCLI().main, ['kpex', *command_args, '--pdk', 'sky130A', '--diel', pattern,
                                            '--lvsdb', lvsdb_fixture_path('sky130A', NFET_GDS_PATH),
                                            '--out-dir', str(tmp_path)])
    assert code == ExitCode.USAGE, output
    assert (f"argument --diel: {reason}, got '{pattern}': "
            "give all, optionally with -name subpatterns to exclude, or none, optionally with +name subpatterns "
            "to include, e.g. 'all,-name1,-name2' or 'none,+name1', or the subpatterns alone, "
            "e.g. '-name1,-name2'") in output
    assert 'Traceback' not in output
    assert list(tmp_path.iterdir()) == []  # NOTE: before the run, which writes its logs into --out-dir


@allure.parent_suite("Unit Tests")
@allure.tag("CLI")
# The console and the log show a CSV netlist of at most 100 lines, its header included, a line at a time (#1020):
# one without elements, and just below, at and just above the limit
@pytest.mark.parametrize('line_count', [1, 99, 100, 101])
def test_csv_netlist_is_printed_up_to_100_lines(tmp_path: Path, caplog: pytest.LogCaptureFixture, line_count: int):
    resistor_count = (line_count - 1) // 3
    capacitor_count = line_count - 1 - resistor_count
    lines = (['Device;Net1;Net2;Capacitance [fF];Resistance [Ω]']
             + [f'C{i};A;B.{i};0.5;' for i in range(1, capacitor_count + 1)]
             + [f'R{i};B.{i};B.{i + 1};;2.5' for i in range(1, resistor_count + 1)])
    path = tmp_path / 'netlist.csv'
    path.write_text(''.join(f'{line}\n' for line in lines), encoding='utf-8')

    with caplog.at_level(LogLevel.SUBPROCESS):
        KpexCLI.print_netlist_csv(str(path), capacitor_count, resistor_count)

    printed = [record.getMessage() for record in caplog.records if record.levelno == LogLevel.SUBPROCESS]
    if line_count <= 100:
        assert printed == lines
    else:
        assert printed == [f'Not shown, as it has more than 100 lines: 67 capacitors and 33 resistors, in {path}']


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Field Solver")
def test_csv_netlist_of_field_solver_tells_its_number_of_capacitors(tmp_path: Path):
    # NOTE: the number the console shows for a CSV netlist of more than 100 lines (#1020), which has the capacitors
    #       of the field solver, but not the capacitors of the devices
    netlist = kdb.Netlist()
    circuit = kdb.Circuit()
    circuit.name = 'TOP'
    netlist.add(circuit)
    pex_capacitor, device_capacitor = kdb.DeviceClassCapacitor(), kdb.DeviceClassCapacitor()
    pex_capacitor.name, device_capacitor.name = 'PEX_CAP', 'cap_cmim'
    netlist.add(pex_capacitor)
    netlist.add(device_capacitor)
    a, b = circuit.create_net('A'), circuit.create_net('B')
    for name, device_class in (('C1', pex_capacitor), ('C2', pex_capacitor), ('C3', device_capacitor)):
        device = circuit.create_device(device_class, name)
        device.connect_terminal('A', a)
        device.connect_terminal('B', b)
        device.set_parameter('C', 1e-15)
    path = tmp_path / 'netlist.csv'

    count = NetlistCSVWriter.write_csv(netlist, 'TOP', str(path))

    assert path.read_text(encoding='utf-8').splitlines() == ['Device;Net1;Net2;Capacitance [fF]',
                                                           'C1;A;B;1.0', 'C2;A;B;1.0']
    assert count == 2


@allure.parent_suite("Unit Tests")
@allure.tag("CLI")
def test_dielectric_filter_naming_no_dielectric_is_reported_before_the_input_is_read(tmp_path, caplog):
    # NOTE: such names were ignored, the field oxide is never left out (#451)
    lvsdb_path = tmp_path / 'missing.lvsdb.gz'
    code, output = run_cli(KpexCLI().main, ['kpex', 'extract', '--pdk', 'sky130A', '--2.5D',
                                            '--diel', 'all,-fox,-nild7', '--lvsdb', str(lvsdb_path),
                                            '--out-dir', str(tmp_path)])
    assert code == 1, output
    errors = [message for _, level, message in caplog.record_tuples if level == logging.ERROR]
    assert len(errors) == 2 and errors[1] == f"Can't read KLayout LVSDB file at path {lvsdb_path}", errors
    assert errors[0].startswith("--diel all,-fox,-nild7: the tech info of sky130A has no dielectric to filter "
                                "named fox, nild7, only: iox, spnit, psg, lint, nild2, "), errors


@allure.parent_suite("Unit Tests")
@allure.tag("CLI")
@pytest.mark.parametrize('command, option, value, expected', [
    pytest.param(command, option, value, expected, id=f'{option}={value}')
    for command, option, values, expected in (
        ('extract', '--delaunay-amax', ('-1', 'nan', 'inf'), ">= 0 (in µm²)"),
        ('extract', '--delaunay-b', ('-1', '1.5', 'nan', 'inf'), "from 0 to 1.1"),
        ('extract', '--k-void', ('0.5', '0', '-1', 'nan', 'inf'), ">= 1"),
        ('extract', '--tolerance', ('0', '1', '-1', 'nan', 'inf'), "> 0 and < 1"),
        ('extract', '--d-coeff', ('0', '-1', 'nan', 'inf'), "> 0"),
        ('extract', '--ooc', ('-1', 'nan', 'inf'), ">= 0"),
        ('pex25d', '--domain-margin', ('-1', 'nan', 'inf'), ">= 0 (in µm)"),
    )
    for value in values
])
def test_number_out_of_range_is_a_usage_error(command: str, option: str, value: str, expected: str, tmp_path):
    # NOTE: a --delaunay-b of 1.5 kept the triangulation from finishing, a negative --domain-margin
    #       turned the domain inside out, the others were ignored or failed with a traceback (#432);
    #       with a --tolerance of 0 FasterCap didn't finish, the other FasterCap options gave wrong
    #       capacitances or failed FasterCap (#446)
    code, output = run_cli(KpexCLI().main, ['kpex', command, '--pdk', 'sky130A', f'{option}={value}',
                                            '--lvsdb', lvsdb_fixture_path('sky130A', NFET_GDS_PATH),
                                            '--out-dir', str(tmp_path)])
    assert code == ExitCode.USAGE, output
    assert re.search(rf"argument {option}(/-\w)?: must be a finite number {re.escape(expected)}, got '{value}'",
                     output), output
    assert list(tmp_path.iterdir()) == []  # NOTE: before the run, which writes its logs into --out-dir


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "PEX25D")
@pytest.mark.parametrize('pattern', ['all,-topnit', '-topnit'])
def test_dielectric_filter_leaves_out_the_excluded_dielectrics(pattern: str, tmp_path):
    # NOTE: -topnit left out all dielectrics (#451)
    output_path = tmp_path / 'nfet_li1.pex25d'
    code, output = run_cli(KpexCLI().main, ['kpex', 'pex25d', '--pdk', 'sky130A', f'--diel={pattern}',
                                            '--lvsdb', lvsdb_fixture_path('sky130A', NFET_GDS_PATH),
                                            '--out-dir', str(tmp_path), '--out-file', str(output_path)])
    assert code == 0, output
    dielectric_names = [d.name for d in read_pex25d_text(output_path.read_bytes(), str(output_path)).dielectrics]
    # NOTE: without --diel, the film topnit wraps topox
    assert 'topox' in dielectric_names and 'topnit' not in dielectric_names, dielectric_names


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "FasterCap")
def test_mesh_is_deprecated_as_it_has_no_effect(tmp_path):
    # NOTE: FasterCap's automatic refinement (-a, which kpex always passes) overrides -m (#452)
    advice = "it has no effect, as FasterCap's automatic refinement (--tolerance) overrides it"
    code, output = run_cli(KpexCLI().main, ['kpex', 'extract', '--help'])
    assert code == 0, output
    assert f"FasterCap -m mesh relative refinement value, deprecated: {advice}" in ' '.join(output.split()), output

    code, output = run_cli(KpexCLI().main, ['kpex', 'extract', '--pdk', 'sky130A', '--2.5D', '--mesh', '0.1',
                                            '--lvsdb', lvsdb_fixture_path('sky130A', NFET_GDS_PATH),
                                            '--out-dir', str(tmp_path)])
    assert code == 0, output
    assert f"--mesh is deprecated, {advice}" in output.splitlines(), output


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Windows")
def test_klayout_writes_no_gzip_files(tmp_path):
    # NOTE: on Windows, KLayout leaks a C runtime stream with each gzip file it writes, of which a process has 512,
    #       so that the extractions after the first 250 or so failed (#361)
    written_paths: List[str] = []

    def recording(write: Callable[..., object]) -> Callable[..., object]:
        def record(self, path: str, *args) -> object:
            written_paths.append(path)
            return write(self, path, *args)
        return record

    with mock.patch.object(kdb.Layout, 'write', recording(kdb.Layout.write)), \
         mock.patch.object(rdb.ReportDatabase, 'save', recording(rdb.ReportDatabase.save)):
        code, output = run_cli(KpexCLI().main, ['kpex', 'extract', '--pdk', 'sky130A', '--2.5D',
                                                '--report-caps', 'y',
                                                '--lvsdb', lvsdb_fixture_path('sky130A', NFET_GDS_PATH),
                                                '--out-dir', str(tmp_path)])
    assert code == 0, output
    assert [p for p in written_paths if p.endswith('.gz')] == []
    # NOTE: compressed by Python instead
    assert sorted(p.name for p in (tmp_path / 'nfet_li1__nfet_li1').glob('*.gz')) == \
           ['nfet_li1_k25d_pex_report.rdb.gz', 'nfet_li1_nonempty_LVS_layers.gds.gz',
            'nfet_li1_unnamed_LVS_layers.gds.gz']


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "FasterCap", "FastCap2")
@pytest.mark.parametrize('engine', ['--fastercap', '--fastcap'])
def test_field_solver_blackbox_mim_fails_before_geometry_or_solver(engine: str, tmp_path: Path):
    pdk = PDKTestConfig(PDKName.IHP_SG13G2)
    gds = pdk.gds_path('sg13g2_pr__cmim', 'cmim.gds.gz')
    cli = KpexCLI()
    with mock.patch.dict(os.environ, {'KPEX_FASTCAP_EXE': sys.executable, 'KPEX_FASTERCAP_EXE': sys.executable}), \
         identified_fastercap(), \
         mock.patch('kpex.kpex_cli.check_tool_versions', return_value=True), \
         mock.patch.object(KpexCLI, 'build_physical_scene', side_effect=AssertionError('must not build geometry')), \
         mock.patch('kpex.common.field_solver_run.execute_run_case') as fastercap, \
         mock.patch('kpex.kpex_cli.run_fastcap') as fastcap:
        code, output = run_cli(cli.main, ['kpex', 'extract', '--pdk', pdk.name,
                                                '--lvsdb', lvsdb_fixture_path(pdk.name, gds),
                                                engine, '--blackbox', 'y', '--out-dir', str(tmp_path)])
    assert code == ExitCode.DIAGNOSTIC_ERRORS, output
    assert 'cap_cmim' in output
    assert 'count it twice' in output
    assert '--2.5D --blackbox y' in output
    assert '--blackbox n' in output
    assert 'Traceback' not in output
    fastercap.assert_not_called()
    fastcap.assert_not_called()
    assert not list(tmp_path.rglob('*Netlist.cir'))
    result = json.loads((Path(cli.run_result.run_dir) / RESULT_FILE_NAME).read_text(encoding='utf-8'))
    assert result['exit_code'] == ExitCode.DIAGNOSTIC_ERRORS


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "FasterCap")
def test_fastercap_failure_is_an_error_not_a_traceback(tmp_path):
    failure = FasterCapError("FasterCap failed with exit code 75 (GMRES didn't converge) after 1s, see log file: x")
    with mock.patch.object(KpexCLI, 'run_extraction', side_effect=failure):
        code, output = run_cli(KpexCLI().main, ['kpex', 'extract', '--pdk', 'sky130A', '--2.5D',
                                                '--lvsdb', lvsdb_fixture_path('sky130A', NFET_GDS_PATH),
                                                '--out-dir', str(tmp_path)])
    assert code == ExitCode.DIAGNOSTIC_ERRORS, output
    assert str(failure) in output
    assert 'Traceback' not in output


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "PEX25D")
def test_pex25d_outputs_are_named_as_their_kind(tmp_path):
    # NOTE: the readers take the kind from the name, binary protobuf doesn't record it (#328)
    code, output = run_cli(KpexCLI().main, ['kpex', 'pex25d', '--pdk', 'sky130A', '--layout', str(tmp_path / 'missing.gds'),
                                            '--out-dir', str(tmp_path),
                                            '--out-file', 'x.pex25d.scene.pb', '--out-scene', 'x.scene.pex25d.pb'])
    assert code == 1, output
    assert ("--out-file x.pex25d.scene.pb is named as a PEX25D scene (.pex25d.scene.pb), which pex25d would read it as; "
            "name a file with one of: .pex25d, .pex25d.pb, .pex25d.textpb") in output
    assert ("--out-scene x.scene.pex25d.pb is named as a PEX25D file (.pex25d.pb), which pex25d would read it as; "
            "name a scene with one of: .pex25d.scene.pb, .pex25d.scene.textpb") in output


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "PEX25D", "LVS")
@pytest.mark.parametrize('option', ['--out-file', '--out-scene'])
def test_pex25d_rechecks_links_created_during_lvs(tmp_path: Path, option: str):
    # Both destinations were free at validation. A link at the second must also
    # prevent the first artifact from being written before the error.
    saved = tmp_path / 'earlier.pb'
    saved.write_bytes(b'earlier result')
    file = tmp_path / 'file.pex25d.pb'
    scene = tmp_path / 'scene.pex25d.scene.pb'
    linked, other = (file, scene) if option == '--out-file' else (scene, file)
    database = lvsdb_fixture_path('sky130A', NFET_GDS_PATH)

    def simulate_lvs(*, lvsdb_path: str, **kwargs: Any):
        linked.hardlink_to(saved)
        shutil.copyfile(database, lvsdb_path)

    with mock.patch.dict(os.environ, KPEX_KLAYOUT_EXE=sys.executable), \
            mock.patch('kpex.kpex_cli.check_tool_versions', return_value=True), \
            mock.patch('kpex.kpex_cli.LVSRunner.run_klayout_lvs', side_effect=simulate_lvs) as lvs:
        code, output = run_cli(KpexCLI().main, ['kpex', 'pex25d', '--pdk', 'sky130A', '--layout', NFET_GDS_PATH,
                                                '--cache-lvs', 'n', '--out-dir', str(tmp_path),
                                                '--out-file', str(file), '--out-scene', str(scene)])
    lvs.assert_called_once()
    assert linked.samefile(saved) and saved.read_bytes() == b'earlier result'
    assert not other.exists()
    assert code == ExitCode.DIAGNOSTIC_ERRORS, output
    assert f'{option} {linked}' in ' '.join(output.split())


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "PEX25D", "Schematic")
def test_pex25d_takes_no_schematic(tmp_path):
    # NOTE: it writes no netlist, which a schematic is checked against (#428)
    code, output = run_cli(KpexCLI().main, ['kpex', 'pex25d', '--pdk', 'sky130A',
                                            '--lvsdb', lvsdb_fixture_path('sky130A', NFET_GDS_PATH),
                                            '--schematic', str(tmp_path / 'nfet_li1.spice'),
                                            '--out-dir', str(tmp_path), '--out-file', str(tmp_path / 'x.pex25d')])
    assert code == ExitCode.USAGE, output
    assert "unrecognized arguments: --schematic" in output


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "LVS")
def test_schematic_is_no_input_of_the_pex_lvs(tmp_path, monkeypatch: pytest.MonkeyPatch):
    # NOTE: the PEX-LVS compares the layout with a dummy schematic only (#330)
    monkeypatch.setenv('KPEX_KLAYOUT_EXE', str(tmp_path / 'no_klayout'))
    schematic_path = tmp_path / 'nfet_li1.spice'
    schematic_path.write_text('.subckt nfet_li1 D G S\n.ends\n', encoding='utf-8')
    code, output = run_cli(KpexCLI().main, ['kpex', 'extract', '--pdk', 'sky130A', '--2.5D',
                                            '--layout', NFET_GDS_PATH, '--schematic', str(schematic_path),
                                            '--out-dir', str(tmp_path)])
    assert code == 1, output  # NOTE: no KLayout
    assert SCHEMATIC_WARNING in output
    assert os.path.isfile(tmp_path / 'nfet_li1__nfet_li1' / 'nfet_li1_dummy_schematic.spice')


@allure.parent_suite("kpex/2.5D Extraction Tests [PEX-LVS]")
@allure.tag("PEX", "2.5D", "LVS")
@pytest.mark.klayout_exe
def test_pex_lvs_flattens_the_cells_a_schematic_has_as_subcircuits(tmp_path):
    # NOTE: the alignment with a schematic kept the cells it has as subcircuits, and the RC netlist
    #       called SUBNFET without defining it, its nfet cut off from the nets (#330)
    gds_path = NFET_IN_SUBCELL_GDS_PATH
    code, output = run_cli(KpexCLI().main, ['kpex', 'extract', '--pdk', 'sky130A', '--2.5D', '--mode', 'RC',
                                            '--layout', gds_path,
                                            '--schematic', gds_path.replace('.gds.gz', '.spice'),
                                            '--out-dir', str(tmp_path)])
    assert code == 0, output
    run_dir = tmp_path / 'nfet_li1_in_subcell__nfet_li1_in_subcell'
    with open(run_dir / 'nfet_li1_in_subcell_k25d_pex_netlist.spice', encoding='utf-8') as f:
        netlist = f.read()
    assert 'sky130_fd_pr__nfet_01v8' in netlist and 'SUBNFET' not in netlist, netlist
    with open(run_dir / 'nfet_li1_in_subcell_lvs.log', encoding='utf-8') as f:
        assert "Netlists don't match" not in f.read()


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Schematic", "Pins")
@pytest.mark.parametrize('mode', ['CC', 'R', 'RC'])
def test_ports_of_labels_only_in_a_subcell_are_named_after_them(mode: str, tmp_path):
    # NOTE: the PEX-LVS flattens SUBNFET, whose nets KLayout names after the subcircuit and the labels,
    #       $1.D, $1.G and $1.S, unlike the pins D, G and S of the schematic, which --check compares the ports with
    #       (#417), with a warning, as other tools make ports of the labels of the top cell only
    gds_path = NFET_IN_SUBCELL_GDS_PATH
    code, output = run_cli(KpexCLI().main, ['kpex', 'extract', '--pdk', 'sky130A', '--2.5D', '--mode', mode,
                                            '--lvsdb', lvsdb_fixture_path('sky130A', gds_path),
                                            '--schematic', gds_path.replace('.gds.gz', '.spice'), '--check', 'y',
                                            '--out-dir', str(tmp_path)])
    assert code == 0, output
    netlist_path = tmp_path / 'nfet_li1_in_subcell__nfet_li1_in_subcell' / 'nfet_li1_in_subcell_k25d_pex_netlist.spice'
    with open(netlist_path, encoding='utf-8') as f:
        netlist = f.read()
    # NOTE: the schematic names the substrate VNB (#1108)
    assert re.search(r'^\.SUBCKT nfet_li1_in_subcell D G S VNB$', netlist, re.MULTILINE), netlist
    assert "Ports named after labels in subcells: D, G, S (label them in the top cell to name ports explicitly)" \
           in output


A21O_WITHOUT_TAPS_GDS_PATH = PDKTestConfig(PDKName.IHP_SG13G2).gds_path('test_patterns',
                                                                        'a21o_without_taps_nwell_label.gds.gz')


def a21o_without_taps_netlist(tmp_path: Path, mode: str, schematic: Optional[str] = None) -> Tuple[List[str], str]:
    """
    Extracts the test pattern a21o_without_taps_nwell_label, whose nwell and substrate are floating,
    with its label nwell, with --layout and --check y, and its schematic, whose substrate is sub!

    :param schematic: instead of that schematic
    :return: the lines of the 2.5D SPICE netlist, and the output
    """
    schematic_path = A21O_WITHOUT_TAPS_GDS_PATH.replace('.gds.gz', '.spice')
    if schematic is not None:
        schematic_path = str(tmp_path / 'a21o_without_taps_nwell_label.spice')
        Path(schematic_path).write_text(schematic, encoding='utf-8')
    code, output = run_cli(KpexCLI().main, ['kpex', 'extract', '--pdk', 'ihp-sg13g2', '--2.5D', '--mode', mode,
                                            '--lvsdb', lvsdb_fixture_path('ihp-sg13g2', A21O_WITHOUT_TAPS_GDS_PATH),
                                            '--layout', A21O_WITHOUT_TAPS_GDS_PATH, '--schematic', schematic_path,
                                            '--check', 'y', '--out-dir', str(tmp_path / 'out')])
    assert code == 0, output
    netlist_path = tmp_path / 'out' / 'a21o_without_taps_nwell_label__a21o_without_taps_nwell_label' / \
        'a21o_without_taps_nwell_label_k25d_pex_netlist.spice'
    return netlist_path.read_text(encoding='utf-8').splitlines(), output


def a21o_without_taps_schematic(*replacements: Tuple[str, str]) -> str:
    """
    :param replacements: of texts of the schematic of a21o_without_taps_nwell_label, in order, e.g. of sub!
    :return: that schematic with them
    """
    text = Path(A21O_WITHOUT_TAPS_GDS_PATH.replace('.gds.gz', '.spice')).read_text(encoding='utf-8')
    for old, new in replacements:
        assert old in text, old
        text = text.replace(old, new)
    return text


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Schematic", "Pins", "Wells")
@pytest.mark.parametrize('mode', ['CC', 'R', 'RC'])
def test_label_on_a_well_keeps_its_port_beside_pin_labels(mode: str, tmp_path):
    # NOTE: the label nwell names the floating nwell of a cell without taps, the bulk of its PMOS transistors.
    #       With --layout, the pin labels of the top cell make --port-labels auto keep only the ports of nets
    #       named by labels of the top cell, which left out those named by labels off metal (#1108)
    lines, _ = a21o_without_taps_netlist(tmp_path, mode)
    subckt_line, = [line for line in lines if line.startswith('.SUBCKT ')]
    assert subckt_line == '.SUBCKT a21o_without_taps_nwell_label VSS sub! VDD nwell A1 A2 B1 X'


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Schematic", "Substrate")
@pytest.mark.parametrize('mode', ['CC', 'R', 'RC'])
def test_substrate_without_label_has_name_of_schematic(mode: str, tmp_path):
    # NOTE: no label names the floating substrate, the bulk of the NMOS transistors, so the LVS script names it sub!.
    #       The schematic names it substrate, which its port, the bulks and the capacitances to the substrate get,
    #       in the order of the schematic's ports, rather than sub! after them (#1108)
    lines, _ = a21o_without_taps_netlist(tmp_path, mode, a21o_without_taps_schematic(('sub!', 'substrate')))
    subckt_line, = [line for line in lines if line.startswith('.SUBCKT ')]
    assert subckt_line == '.SUBCKT a21o_without_taps_nwell_label VSS substrate VDD nwell A1 A2 B1 X'
    assert [line for line in lines if 'sub!' in line] == []
    nmos_bulks = [line.split()[4] for line in lines if line.startswith('X') and 'sg13_lv_nmos' in line.split()]
    assert nmos_bulks == ['substrate'] * 4, lines
    substrate_capacitors = [line for line in lines if line.startswith('C') and 'substrate' in line.split()[1:3]]
    assert bool(substrate_capacitors) == (mode != 'R'), lines


SRAM_WL_DRIVER_CELL = 'SP6TWLDriver_N26L100WP26L200W'

# NOTE: followed by the schematic pin from which on the ports shift (#1157)
PORT_ORDER_WARNING = 'The port order differs from the schematic'


def sram_wl_driver_inputs(layout_file_name: str = f'{SRAM_WL_DRIVER_CELL}.oas',
                          schematic_path: Optional[str] = None) -> List[str]:
    """
    The arguments of kpex extract for the word line driver of an SRAM from #1108
    (see test_ports_of_sram_word_line_driver_follow_its_schematic), or a variant of its layout

    :param schematic_path: instead of its schematic
    """
    layout_path = PDKTestConfig(PDKName.IHP_SG13G2).gds_path('sram_wl_driver', layout_file_name)
    if schematic_path is None:
        schematic_path = PDKTestConfig(PDKName.IHP_SG13G2).gds_path('sram_wl_driver', f'{SRAM_WL_DRIVER_CELL}.spi')
    return ['--lvsdb', lvsdb_fixture_path('ihp-sg13g2', layout_path), '--layout', layout_path,
            '--schematic', schematic_path]


def sram_wl_driver_extraction(out_dir: Path, mode: str, arguments: Sequence[str], check: str = 'y') \
        -> Tuple[int, str, Optional[List[str]]]:
    """
    :param arguments: the inputs of kpex extract, e.g. sram_wl_driver_inputs()
    :return: the exit code, the output, and the ports of the 2.5D SPICE netlist, None without one
    """
    code, output = run_cli(KpexCLI().main, ['kpex', 'extract', '--pdk', 'ihp-sg13g2', '--2.5D', '--mode', mode,
                                            *arguments, '--check', check, '--out-dir', str(out_dir)])
    netlist_paths = list(out_dir.glob(f'*/{SRAM_WL_DRIVER_CELL}_k25d_pex_netlist.spice'))
    return code, output, spice_netlist_ports(str(netlist_paths[0])) if netlist_paths else None


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Schematic", "Substrate")
@pytest.mark.parametrize('mode', ['CC', 'R', 'RC'])
def test_ports_of_sram_word_line_driver_follow_its_schematic(mode: str, tmp_path):
    # NOTE: the word line driver of an SRAM from #1108, its layout and schematic as the reporter shared them,
    #       committed with their permission (https://github.com/iic-jku/kpex/issues/1108#issuecomment-8025999707).
    #       Its substrate and nwell are floating, joined only by the bulks of its transistors, and have no label.
    #       The ports follow the schematic's order, which an instance of the netlist connects by position:
    #       the substrate second and the nwell fourth. The nwell had no port (before #1113),
    #       and the substrate was sub! after the others (before #1127)
    code, output, ports = sram_wl_driver_extraction(tmp_path, mode, sram_wl_driver_inputs())
    assert code == 0, output
    assert ports == ['vss', 'substrate', 'vdd', 'nwell', 'wl_n', 'wl_drive']
    assert PORT_ORDER_WARNING not in output


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Schematic", "Substrate")
@pytest.mark.parametrize('mode', ['CC', 'R', 'RC'])
@pytest.mark.parametrize('layout_file_name, check, expected_ports', [
    (f'{SRAM_WL_DRIVER_CELL}_sub_label.gds', 'y', ['vss', 'sub!', 'vdd', 'nwell', 'wl_n', 'wl_drive']),
    (f'{SRAM_WL_DRIVER_CELL}_wl_in_label.gds', 'n', ['vss', 'substrate', 'vdd', 'nwell', 'wl_in', 'wl_drive']),
], ids=['substrate-label', 'net-label'])
def test_port_named_unlike_its_matched_schematic_pin_takes_its_place(
        layout_file_name: str, check: str, expected_ports: Sequence[str], mode: str, tmp_path):
    # NOTE: the layout of the word line driver of #1108 with a label in the top cell that names a net unlike the
    #       schematic pin that LVS matched to it: sub! on Substrate.text (40/25) for the substrate, or wl_in for wl_n.
    #       The port keeps the name of the label, but takes the place of the pin, as an instance of the netlist
    #       connects by position, rather than following the others (#1157).
    #       --check y compares the pins by name, so it reports wl_in, unlike the substrate, which a schematic may
    #       leave global, hence --check n for wl_in
    code, output, ports = sram_wl_driver_extraction(tmp_path, mode, sram_wl_driver_inputs(layout_file_name), check)
    assert code == 0, output
    assert ports == expected_ports
    assert PORT_ORDER_WARNING not in output


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Schematic", "Substrate")
@pytest.mark.parametrize('mode', ['CC', 'R', 'RC'])
def test_schematic_pin_without_port_warns_of_shifted_ports(mode: str, tmp_path):
    # NOTE: this schematic of the word line driver of #1108 has vss as bulk of one NMOS transistor, so LVS can't
    #       match it, and the substrate, matched to no schematic pin, keeps the name sub! of the LVS script.
    #       It follows the other ports, which shift, as no port takes the place of the schematic pin substrate,
    #       so an instance of the netlist that connects by position would connect the wrong nets (#1157)
    original = Path(PDKTestConfig(PDKName.IHP_SG13G2).gds_path('sram_wl_driver', f'{SRAM_WL_DRIVER_CELL}.spi'))
    schematic_path = tmp_path / f'{SRAM_WL_DRIVER_CELL}.spi'
    schematic_path.write_text(original.read_text(encoding='utf-8').replace('Xnmos1 vss wl_n wl_drive substrate',
                                                                           'Xnmos1 vss wl_n wl_drive vss'),
                              encoding='utf-8')
    code, output, ports = sram_wl_driver_extraction(tmp_path / 'out', mode,
                                                    sram_wl_driver_inputs(schematic_path=str(schematic_path)))
    assert code == 0, output
    assert ports == ['vss', 'vdd', 'nwell', 'wl_n', 'wl_drive', 'sub!']
    assert f"{PORT_ORDER_WARNING} from its pin substrate on, as these schematic pins have no port, so that the ports " \
           f"after them shift: substrate. LVS matched these ports to no schematic pin, so they follow the others: " \
           f"sub!" in output


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Schematic", "Substrate", "PEX input")
@pytest.mark.parametrize('mode', ['CC', 'R', 'RC'])
def test_port_of_saved_pex_input_takes_place_of_its_matched_schematic_pin(mode: str, tmp_path):
    # NOTE: an extraction from a saved PEX input runs without LVS, so the input keeps the schematic pin that LVS
    #       matched to the net that the label sub! names on the layout of the word line driver of #1108 (#1157)
    pex_input_path = tmp_path / 'pex_input.pb'
    code, output, ports = sram_wl_driver_extraction(
        tmp_path / 'saved', mode,
        [*sram_wl_driver_inputs(f'{SRAM_WL_DRIVER_CELL}_sub_label.gds'), '--out-pex-input', str(pex_input_path)])
    assert code == 0, output
    code, output, ports_again = sram_wl_driver_extraction(tmp_path / 'again', mode,
                                                          ['--from-pex-input', str(pex_input_path)])
    assert code == 0, output
    assert ports_again == ports == ['vss', 'sub!', 'vdd', 'nwell', 'wl_n', 'wl_drive']
    assert PORT_ORDER_WARNING not in output


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Schematic", "Substrate")
@pytest.mark.parametrize('replacements, mode, ports, warning', [
    ((('VSS sub! VDD', 'VSS VDD'), ('sub!', 'substrate'), ('.subckt', '.global substrate\n.subckt')), 'CC',
     'VSS VDD nwell A1 A2 B1 X sub!', None),
    ((('VSS sub! VDD', 'VSS VDD'), ('sub!', '0')), 'CC', 'VSS VDD nwell A1 A2 B1 X sub!', None),
    *[((('sub!', 'substrate'), ('net1', 'sub!')), mode, 'VSS sub! VDD nwell A1 A2 B1 X',
       'Schematic net names retained from layout: names would collide: sub!') for mode in ('CC', 'R', 'RC')],
], ids=['global-CC', 'ground-CC', 'reused-CC', 'reused-R', 'reused-RC'])
def test_substrate_keeps_name_of_lvs_script_without_unique_schematic_name(
        replacements: Sequence[Tuple[str, str]], mode: str, ports: str, warning: Optional[str], tmp_path):
    # NOTE: a global or ground node of the schematic would connect the substrate outside the circuit, and the name
    #       the LVS script gives the substrate (sub!), by which the extraction finds it, is no other net's, as its
    #       capacitances and port went to that net (net1) otherwise. So the substrate keeps its name sub!,
    #       which follows the schematic's ports, shifting none of them, but takes the place of the schematic's port
    #       substrate, which LVS matched to it, where it is a port (#1157) (other collisions: see
    #       SchematicNetNamesTest, a schematic that doesn't match names no net: see schematic_names_test)
    lines, output = a21o_without_taps_netlist(tmp_path, mode, a21o_without_taps_schematic(*replacements))
    subckt_line, = [line for line in lines if line.startswith('.SUBCKT ')]
    assert subckt_line == f'.SUBCKT a21o_without_taps_nwell_label {ports}', output
    assert PORT_ORDER_WARNING not in output
    nmos_bulks = [line.split()[4] for line in lines if line.startswith('X') and 'sg13_lv_nmos' in line.split()]
    assert nmos_bulks == ['sub!'] * 4, lines
    substrate_capacitors = [line for line in lines if line.startswith('C') and 'sub!' in line.split()[1:3]]
    assert bool(substrate_capacitors) == (mode != 'R'), lines
    assert not [line for line in lines if 'substrate' in line.split()], lines
    if warning is not None:
        assert warning in output


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Pins")
def test_text_of_a_layer_without_label_layer_keeps_no_port(tmp_path):
    # NOTE: the tech info gives the MIM top plate no label layer, whose unset GDS pair reads as 0/0. A text B on 0/0
    #       in the top cell, over the top plate of net B, whose label is in a child cell only, kept its port
    gds_path = PDKTestConfig(PDKName.IHP_SG13G2).gds_path('test_patterns', 'cap_cmim_20um_x_20um_over_m4_wire.gds.gz')
    layout = kdb.Layout()
    layout.read(gds_path)
    top = layout.top_cell()
    child = layout.create_cell('label_of_b')
    label_layer = layout.layer(126, 25)  # NOTE: TopMetal1.text
    for shape in list(top.shapes(label_layer).each(kdb.Shapes.STexts)):
        if shape.text_string == 'B':
            child.shapes(label_layer).insert(shape.text)
            shape.delete()
    top.insert(kdb.CellInstArray(child.cell_index(), kdb.Trans()))
    top.shapes(layout.layer(0, 0)).insert(kdb.Text('B', kdb.Trans(12000, 12000)))
    layout_path = tmp_path / 'cap_cmim_20um_x_20um_over_m4_wire.gds'
    layout.write(str(layout_path))
    code, output = run_cli(KpexCLI().main, ['kpex', 'extract', '--pdk', 'ihp-sg13g2', '--2.5D', '--mode', 'CC',
                                            '--lvsdb', lvsdb_fixture_path('ihp-sg13g2', gds_path),
                                            '--layout', str(layout_path), '--out-dir', str(tmp_path / 'out')])
    assert code == 0, output
    netlist_path = tmp_path / 'out' / 'cap_cmim_20um_x_20um_over_m4_wire__cap_cmim_20um_x_20um_over_m4_wire' / \
        'cap_cmim_20um_x_20um_over_m4_wire_k25d_pex_netlist.spice'
    subckt_line, = [line for line in netlist_path.read_text(encoding='utf-8').splitlines()
                    if line.startswith('.SUBCKT ')]
    assert subckt_line == '.SUBCKT cap_cmim_20um_x_20um_over_m4_wire A D sub!'


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Schematic", "Pins", "Wells")
@pytest.mark.parametrize('mode', ['CC', 'R', 'RC'])
@pytest.mark.parametrize('pdk, directory, cell, markers, ports', [
    (PDKName.SKY130A, 'sky130_fd_sc_hd__fill_1', 'sky130_fd_sc_hd__fill_1', [], ['VGND', 'VNB', 'VPB', 'VPWR']),
    (PDKName.SKY130A, 'test_patterns', 'fill_1_substrate_label_sky130_gnd', [], ['VGND', 'sky130_gnd', 'VPB', 'VPWR']),
    (PDKName.SKY130A, 'sky130_fd_sc_hd__fill_1', 'sky130_fd_sc_hd__fill_1',
     ['--exclusion-markers', 'tie', '--exclusion-marker-layer', '64/20'],
     ['VGND', 'VNB', 'VPB', 'VPWR']),
    (PDKName.GF180MCUD, 'gf180mcu_fd_sc_mcu7t5v0__fill_1', 'gf180mcu_fd_sc_mcu7t5v0__fill_1', [],
     ['VDD', 'VNW', 'VPW', 'VSS']),
    (PDKName.GF180MCUD, 'test_patterns', 'fill_1_substrate_label_sub', [], ['VDD', 'VNW', 'SUB', 'VSS']),
    (PDKName.GF180MCUD, 'gf180mcu_fd_sc_mcu7t5v0__inv_1', 'gf180mcu_fd_sc_mcu7t5v0__inv_1', [],
     ['I', 'ZN', 'VDD', 'VNW', 'VPW', 'VSS']),
], ids=['sky130A VNB', 'sky130A sky130_gnd', 'sky130A nwell in tie marker', 'gf180mcuD VPW', 'gf180mcuD SUB',
        'gf180mcuD inv_1'])
def test_well_labels_are_ports(pdk: PDKName, directory: str, cell: str, markers: List[str], ports: List[str],
                               mode: str, tmp_path):
    # NOTE: the labels of standard cells on the nwell (VPB, VNW) and on the p-well outside a deep nwell,
    #       i.e. on the substrate (VNB, VPW). A cell without devices (fill_1) gave KLayout no reason to make ports
    #       of them (#1074, #1102). The substrate also in R, which has no capacitances to the substrate, which make
    #       a port of it otherwise, also where its label has the name of the LVS script (sky130_gnd, SUB), as it
    #       names the net all the same. A marker that ties the nwell, with its pin, gave R the pin on the ideal copy
    #       of the nwell, which crashed. As the tech info gave the wells of gf180mcuD no label layers, its pin labels
    #       in the top cell (of --layout) also made --port-labels auto drop the port of the nwell of inv_1,
    #       the bulk of its PMOS transistor (#1102)
    gds_path = PDKTestConfig(pdk).gds_path(directory, f'{cell}.gds.gz')
    code, output = run_cli(KpexCLI().main, ['kpex', 'extract', '--pdk', pdk, '--2.5D', '--mode', mode,
                                            '--lvsdb', lvsdb_fixture_path(pdk, gds_path), '--layout', gds_path,
                                            *markers,
                                            '--schematic', gds_path.replace('.gds.gz', '.spice'), '--check', 'y',
                                            '--out-dir', str(tmp_path)])
    assert code == 0, output
    assert 'without port' not in output, output
    assert spice_netlist_ports(str(tmp_path / f'{cell}__{cell}' / f'{cell}_k25d_pex_netlist.spice')) == ports


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Pins", "Substrate")
@pytest.mark.parametrize('cell', [
    'fill_1_without_substrate_label', 'fill_1_in_subcell', 'fill_1_in_subcell_substrate_label_sky130_gnd',
    'fill_1_in_subcell_substrate_label_sky130_gnd_text_drawing',
], ids=['no label', 'subcell', 'subcell sky130_gnd', 'subcell sky130_gnd, text.drawing'])
def test_substrate_pin_without_label_in_top_cell_is_no_port_in_r(cell: str, tmp_path):
    # NOTE: the p-well pin of sky130_fd_sc_hd__fill_1 is on the substrate, which the LVS script names sky130_gnd,
    #       here without its label VNB, or with it in a subcell, which names no port of the substrate (#1108),
    #       also renamed to sky130_gnd, the name the substrate has either way, which only the original layout
    #       tells apart from a label in the top cell, also beside a text sky130_gnd at the same point in the top cell,
    #       but on text.drawing (83/44), which the LVS script doesn't connect. So R, without capacitances to the
    #       substrate, which make a port of it otherwise, has none, unlike with a label in the top cell, also one of
    #       the name sky130_gnd (see test_well_labels_are_ports)
    gds_path = PDKTestConfig(PDKName.SKY130A).gds_path('test_patterns', f'{cell}.gds.gz')
    code, output = run_cli(KpexCLI().main, ['kpex', 'extract', '--pdk', 'sky130A', '--2.5D', '--mode', 'R',
                                            '--lvsdb', lvsdb_fixture_path('sky130A', gds_path), '--layout', gds_path,
                                            '--out-dir', str(tmp_path)])
    assert code == 0, output
    assert spice_netlist_ports(str(tmp_path / f'{cell}__{cell}' / f'{cell}_k25d_pex_netlist.spice')) == \
        ['VGND', 'VPB', 'VPWR']


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Pins", "Substrate")
def test_substrate_label_of_name_of_lvs_script_in_subcell_is_port_in_r_without_layout(tmp_path):
    # NOTE: the LVS database alone has flattened the labels, so it can't tell a label sky130_gnd in a subcell,
    #       which names no port of the substrate with the original layout
    #       (see test_substrate_pin_without_label_in_top_cell_is_no_port_in_r), from one in the top cell,
    #       and retains it, as it retains the labels of the whole hierarchy as ports (see --port-labels)
    cell = 'fill_1_in_subcell_substrate_label_sky130_gnd'
    gds_path = PDKTestConfig(PDKName.SKY130A).gds_path('test_patterns', f'{cell}.gds.gz')
    code, output = run_cli(KpexCLI().main, ['kpex', 'extract', '--pdk', 'sky130A', '--2.5D', '--mode', 'R',
                                            '--lvsdb', lvsdb_fixture_path('sky130A', gds_path),
                                            '--out-dir', str(tmp_path)])
    assert code == 0, output
    assert spice_netlist_ports(str(tmp_path / f'{cell}__{cell}' / f'{cell}_k25d_pex_netlist.spice')) == \
        ['sky130_gnd', 'VGND', 'VPB', 'VPWR']


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Schematic", "Pins", "Substrate")
@pytest.mark.parametrize('mode', ['CC', 'R'])
@pytest.mark.parametrize('pdk, cell, schematic, layout, ports', [
    (PDKName.SKY130A, 'inv_1_in_subcell', True, False, ['A', 'VGND', 'vsub', 'VPB', 'VPWR', 'Y']),
    (PDKName.SKY130A, 'inv_1_in_subcell', False, False, ['A', 'sky130_gnd', 'VGND', 'VPB', 'VPWR', 'Y']),
    (PDKName.SKY130A, 'inv_1_in_subcell_substrate_label', True, False, ['A', 'VGND', 'VSUBS', 'VPB', 'VPWR', 'Y']),
    (PDKName.SKY130A, 'inv_1_in_subcell_substrate_label_sky130_gnd', True, True,
     ['A', 'VGND', 'vsub', 'VPB', 'VPWR', 'Y']),
    (PDKName.SKY130A, 'inv_1_in_subcell_substrate_label_sky130_gnd_text_drawing', True, True,
     ['A', 'VGND', 'vsub', 'VPB', 'VPWR', 'Y']),
    (PDKName.GF180MCUD, 'inv_1_in_subcell', True, False, ['I', 'ZN', 'VDD', 'VNW', 'vsub', 'VSS']),
    (PDKName.GF180MCUD, 'inv_1_in_subcell', False, False, ['I', 'SUB', 'VDD', 'VNW', 'VSS', 'ZN']),
    (PDKName.GF180MCUD, 'inv_1_in_subcell_substrate_label', True, False, ['I', 'ZN', 'VDD', 'VNW', 'VSUBS', 'VSS']),
    (PDKName.GF180MCUD, 'inv_1_in_subcell_substrate_label_sub_unrelated_text', True, True,
     ['I', 'ZN', 'VDD', 'VNW', 'vsub', 'VSS']),
], ids=['sky130A subcell label, schematic', 'sky130A subcell label',
        'sky130A top-level label beside subcell label, schematic',
        'sky130A subcell label sky130_gnd, schematic, layout',
        'sky130A subcell label sky130_gnd, text.drawing, schematic, layout',
        'gf180mcuD subcell label, schematic', 'gf180mcuD subcell label',
        'gf180mcuD top-level label beside subcell label, schematic',
        'gf180mcuD subcell label SUB, unrelated text, schematic, layout'])
def test_only_label_in_top_cell_names_substrate(pdk: PDKName, cell: str, schematic: bool, layout: bool,
                                                ports: List[str], mode: str, tmp_path):
    # NOTE: the label of the standard cell inv_1 on the substrate (VNB on the p-well pin of sky130_fd_sc_hd__inv_1,
    #       VPW on the LVPWELL outside a deep nwell of gf180mcu_fd_sc_mcu7t5v0__inv_1, see test_well_labels_are_ports)
    #       is in a subcell, so it names neither the substrate, which the LVS script names sky130_gnd or SUB,
    #       nor a port, and it doesn't keep the schematic from naming them (vsub). A label in the top cell
    #       on the substrate (VSUBS) names both, before the schematic (#1108), and its port takes the place
    #       of the schematic's port vsub, which LVS matched to it (#1157). Nor does the label renamed
    #       to sky130_gnd, the name the substrate has either way, which only the original layout tells apart
    #       from one in the top cell, also beside a text sky130_gnd at the same point in the top cell,
    #       on text.drawing (83/44), nor the label VPW renamed to SUB beside a text SUB on 999/0 in the top cell.
    #       The other ports are named after their labels in the subcell (#417)
    gds_path = PDKTestConfig(pdk).gds_path('test_patterns', f'{cell}.gds.gz')
    args = ['kpex', 'extract', '--pdk', pdk, '--2.5D', '--mode', mode,
            '--lvsdb', lvsdb_fixture_path(pdk, gds_path), '--check', 'y', '--out-dir', str(tmp_path / 'out')]
    if layout:
        args += ['--layout', gds_path]
    if schematic:
        # NOTE: the schematic of inv_1_in_subcell, of the same cell of the other layout
        text = Path(PDKTestConfig(pdk).gds_path('test_patterns', 'inv_1_in_subcell.spice')).read_text(encoding='utf-8')
        schematic_path = tmp_path / f'{cell}.spice'
        schematic_path.write_text(text.replace('inv_1_in_subcell', cell), encoding='utf-8')
        args += ['--schematic', str(schematic_path)]
    code, output = run_cli(KpexCLI().main, args)
    assert code == 0, output
    assert 'retained from layout' not in output, output
    assert spice_netlist_ports(str(tmp_path / 'out' / f'{cell}__{cell}' / f'{cell}_k25d_pex_netlist.spice')) == ports


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Pins", "Substrate")
@pytest.mark.parametrize('pdk', [PDKName.IHP_SG13G2, PDKName.IHP_SG13CMOS5L])
@pytest.mark.parametrize('cell, ports, other_name', [
    ('nmos_metal1_substrate_label', ['D', 'G', 'S', 'substrate'], 'sub!'),
    ('nmos_metal1_substrate_label_in_subcell', ['D', 'G', 'S', 'sub!'], 'substrate'),
], ids=['top cell', 'subcell'])
def test_only_substrate_label_in_top_cell_names_substrate(pdk: PDKName, cell: str, ports: List[str], other_name: str,
                                                          tmp_path):
    # NOTE: a label substrate on Substrate.text names the substrate net and its port, rather than sub! of the LVS
    #       script, but only in the top cell, not in a subcell (here the transistor's), unlike the labels of the other
    #       nets (#417, #1108). The capacitances to the substrate go to the net of that name only
    gds_path = PDKTestConfig(pdk).gds_path('test_patterns', f'{cell}.gds.gz')
    lvsdb_path = lvsdb_fixture_path(pdk, gds_path)
    # NOTE: in both, the label is on the substrate net
    lvsdb = kdb.LayoutVsSchematic()
    lvsdb.read(lvsdb_path)
    assert 'substrate' in labels_of_texts(KLayoutExtractionContext.label_texts_of_nets(lvsdb)).get(ports[-1], set())
    code, output = run_cli(KpexCLI().main, ['kpex', 'extract', '--pdk', pdk, '--2.5D', '--mode', 'CC',
                                            '--lvsdb', lvsdb_path, '--layout', gds_path,
                                            '--out-dir', str(tmp_path / 'out')])
    assert code == 0, output
    netlist_path = tmp_path / 'out' / f'{cell}__{cell}' / f'{cell}_k25d_pex_netlist.spice'
    assert spice_netlist_ports(str(netlist_path)) == ports
    netlist = netlist_path.read_text(encoding='utf-8')
    assert any(line.startswith('C') and ports[-1] in line.split()[1:3] for line in netlist.splitlines()), netlist
    assert other_name not in netlist.split(), netlist


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Substrate")
@pytest.mark.parametrize('mode', ['CC', 'RC'])
@pytest.mark.parametrize('pdk', [PDKName.IHP_SG13G2, PDKName.IHP_SG13CMOS5L])
def test_capacitances_above_digisub_go_to_net_of_its_pwell(pdk: PDKName, mode: str, tmp_path):
    # NOTE: the p-well within digiSub is a net of its own, DS by its p-tap, apart from the substrate outside (VSS),
    #       so the plate A over it couples to DS, and only its fringe beyond digiSub to VSS, rather than all to VSS,
    #       as neither the LVS script nor the tech info had a layer of that p-well among the substrate's wells (#1149)
    gds_path = PDKTestConfig(pdk).gds_path('test_patterns', 'plates_m1_over_digisub.gds.gz')
    code, output = run_cli(KpexCLI().main, ['kpex', 'extract', '--pdk', pdk, '--2.5D', '--mode', mode,
                                            '--lvsdb', lvsdb_fixture_path(pdk, gds_path), '--layout', gds_path,
                                            '--out-dir', str(tmp_path)])
    assert code == 0, output
    netlist_path = tmp_path / 'plates_m1_over_digisub__plates_m1_over_digisub' / \
        'plates_m1_over_digisub_k25d_pex_netlist.spice'
    capacitance_of_a: Dict[str, float] = {}
    for element in SpiceReader().read(str(netlist_path)).subcircuits[0].elements:
        if element.kind == 'C' and 'A' in element.nodes:
            other, = (node for node in element.nodes if node != 'A')
            capacitance_of_a[other] = capacitance_of_a.get(other, 0.0) + float(element.value)
    assert capacitance_of_a['DS'] > 10 * capacitance_of_a['VSS'], capacitance_of_a


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Schematic", "Substrate")
@pytest.mark.parametrize('mode', ['CC', 'R', 'RC'])
@pytest.mark.parametrize('pdk', [PDKName.IHP_SG13G2, PDKName.IHP_SG13CMOS5L])
@pytest.mark.parametrize('cell, substrate', [
    ('nmos_metal1_substrate_label', 'substrate'),
    ('nmos_metal1_substrate_label_in_subcell', 'vsub'),
], ids=['top cell', 'subcell'])
def test_substrate_label_in_top_cell_names_substrate_before_schematic(pdk: PDKName, cell: str, substrate: str,
                                                                      mode: str, tmp_path):
    # NOTE: the schematic calls the substrate vsub. A label substrate on Substrate.text in the top cell names it
    #       before the schematic, but one in a subcell, which the LVS script joins to the substrate all the same,
    #       doesn't keep the schematic from naming it, its port and the bulk of the transistor (#1108)
    gds_path = PDKTestConfig(pdk).gds_path('test_patterns', f'{cell}.gds.gz')
    schematic_path = tmp_path / f'{cell}.spice'
    schematic_path.write_text(f'.subckt {cell} D G S vsub\n'
                              f'XN0 D G S vsub sg13_lv_nmos w=150n l=130n ng=1 m=1\n'
                              f'.ends\n', encoding='utf-8')
    code, output = run_cli(KpexCLI().main, ['kpex', 'extract', '--pdk', pdk, '--2.5D', '--mode', mode,
                                            '--lvsdb', lvsdb_fixture_path(pdk, gds_path), '--layout', gds_path,
                                            '--schematic', str(schematic_path), '--check', 'y',
                                            '--out-dir', str(tmp_path / 'out')])
    assert code == 0, output
    assert 'retained from layout' not in output, output
    netlist_path = tmp_path / 'out' / f'{cell}__{cell}' / f'{cell}_k25d_pex_netlist.spice'
    assert spice_netlist_ports(str(netlist_path)) == ['D', 'G', 'S', substrate]
    lines = netlist_path.read_text(encoding='utf-8').splitlines()
    nmos_bulks = [line.split()[4] for line in lines if line.startswith('X') and 'sg13_lv_nmos' in line.split()]
    assert nmos_bulks == [substrate], lines


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Pins", "Substrate")
@pytest.mark.parametrize('cell, label', [
    ('r_single_wire_m1_substrate_label', 'substrate'),
    ('r_single_wire_m1_substrate_label_sub', 'sub!'),
], ids=['substrate', 'sub!'])
def test_substrate_label_in_top_cell_makes_port_without_devices(cell: str, label: str, tmp_path):
    # NOTE: a label on Substrate.text in the top cell names the substrate and makes a port of it, also in R,
    #       without devices and without capacitances to the substrate, which make a port of it otherwise,
    #       also with the name of the LVS script, sub!, as it names the net all the same (#1108)
    gds_path = PDKTestConfig(PDKName.IHP_SG13G2).gds_path('test_patterns', f'{cell}.gds.gz')
    code, output = run_cli(KpexCLI().main, ['kpex', 'extract', '--pdk', 'ihp-sg13g2', '--2.5D', '--mode', 'R',
                                            '--lvsdb', lvsdb_fixture_path('ihp-sg13g2', gds_path),
                                            '--layout', gds_path, '--out-dir', str(tmp_path / 'out')])
    assert code == 0, output
    assert spice_netlist_ports(str(tmp_path / 'out' / f'{cell}__{cell}' / f'{cell}_k25d_pex_netlist.spice')) == \
        ['A', 'B', label]


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Substrate")
@pytest.mark.parametrize('mode', ['CC', 'R', 'RC'])
def test_lvpwell_in_isolated_substrate_is_no_part_of_global_substrate(mode: str, tmp_path):
    # NOTE: an LVPWELL outside a deep nwell is the substrate (#1102), but within an isolated substrate (isosub, 23/5)
    #       the isolated one, as the p-taps there are (see substrate_connections.lvs), rather than the global one
    #       (SUB). So its p-tap ISO stays a net apart from the p-tap VSS outside, coupled by a capacitance, rather than
    #       shorted to it, which the ports, the same either way, don't show. R leaves isosub out, as it has no sheet
    #       resistance, and says so, rather than failing for its layer, which the tech info didn't have (#1143)
    cell = 'ptap_pair_lvpwell_in_isosub'
    gds_path = PDKTestConfig(PDKName.GF180MCUD).gds_path('test_patterns', f'{cell}.gds.gz')
    lvsdb_path = lvsdb_fixture_path('gf180mcuD', gds_path)
    lvsdb = kdb.LayoutVsSchematic()
    lvsdb.read(lvsdb_path)
    assert sorted(net.name for net in lvsdb.netlist().top_circuit().each_net() if net.name) == ['ISO', 'VSS']
    code, output = run_cli(KpexCLI().main, ['kpex', 'extract', '--pdk', 'gf180mcuD', '--2.5D', '--mode', mode,
                                            '--lvsdb', lvsdb_path, '--layout', gds_path,
                                            '--out-dir', str(tmp_path)])
    assert code == 0, output
    assert ('ISOSUB (LVS isosub)' in output) == (mode != 'CC'), output
    netlist_path = tmp_path / f'{cell}__{cell}' / f'{cell}_k25d_pex_netlist.spice'
    elements = SpiceReader().read(str(netlist_path)).subcircuits[0].elements
    assert [element.name for element in elements if element.kind == 'R'] == []
    capacitor_nodes = [sorted(element.nodes) for element in elements if element.kind == 'C']
    if mode == 'R':
        assert capacitor_nodes == []
    else:
        assert capacitor_nodes and all(nodes == ['ISO', 'VSS'] for nodes in capacitor_nodes), capacitor_nodes


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Pins", "Substrate")
@pytest.mark.parametrize('mode', ['CC', 'R', 'RC'])
@pytest.mark.parametrize('cell', ['plate_m1_over_lvpwell_in_isosub_label', 'plate_m1_over_lvpwell_in_isosub_label_ptap'],
                         ids=['label', 'label and p-tap'])
def test_label_on_lvpwell_in_isolated_substrate_makes_one_port(cell: str, mode: str, tmp_path):
    # NOTE: the label ISO of an LVPWELL within an isolated substrate (isosub) names their net and makes its port,
    #       as on an LVPWELL within a DNWELL, rather than leaving the net without port (#1151),
    #       and one port with the label ISO of a p-tap within it
    gds_path = PDKTestConfig(PDKName.GF180MCUD).gds_path('test_patterns', f'{cell}.gds.gz')
    code, output = run_cli(KpexCLI().main, ['kpex', 'extract', '--pdk', 'gf180mcuD', '--2.5D', '--mode', mode,
                                            '--lvsdb', lvsdb_fixture_path('gf180mcuD', gds_path), '--layout', gds_path,
                                            '--out-dir', str(tmp_path)])
    assert code == 0, output
    netlist_path = tmp_path / f'{cell}__{cell}' / f'{cell}_k25d_pex_netlist.spice'
    assert spice_netlist_ports(str(netlist_path)) == ['A', 'ISO', 'VSS']


def schematic_problems(schematic_path: str, port_names: Sequence[str]) -> List[str]:
    """
    :return: the problems of the schematic of the cell chip, against a netlist without devices with these ports
    """
    return KpexCLI.schematic_problems(schematic_netlist=Path(schematic_path).read_bytes(),
                                      schematic_source=schematic_path, lvs_netlist=kdb.Netlist(),
                                      device_models=device_models(NMOS), top_cell_name='chip', port_names=port_names)


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Schematic")
def test_unreadable_schematic_is_a_check_problem(tmp_path):
    schematic_path = tmp_path / 'chip.spice'
    schematic_path.write_text('.subckt chip a b\n.include models.lib\n.ends chip\n', encoding='utf-8')
    assert schematic_problems(str(schematic_path), ['a', 'b']) == [
        f"kpex can't read the schematic, so neither pins nor device classes are compared: "
        f"{schematic_path}: line 2: .include is not supported"]


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Schematic")
def test_schematic_without_value_is_a_check_problem(tmp_path):
    schematic_path = tmp_path / 'chip.spice'
    schematic_path.write_text('.subckt chip a b\nXM1 a b b b nmos w={w0*2}\n.ends chip\n', encoding='utf-8')
    assert schematic_problems(str(schematic_path), ['a', 'b']) == [
        f"kpex can't evaluate the schematic, so no device classes are compared: "
        f"{schematic_path}: the parameter w = w0*2 of XM1: the parameter w0 is not defined"]


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Schematic")
def test_schematic_with_diode_of_three_nodes_is_no_check_problem(tmp_path):
    # NOTE: the reader took the third node as the model and the model as the area, which it couldn't evaluate (#368)
    schematic_path = tmp_path / 'chip.spice'
    schematic_path.write_text('.subckt chip a b vss\nDD1 a b vss schottky_nbl1\n.ends chip\n', encoding='utf-8')
    assert schematic_problems(str(schematic_path), ['a', 'b', 'vss']) == []


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Schematic")
@pytest.mark.parametrize('ports, device', [
    # NOTE: the reader stopped at the perimeter, which the CDL of the gf180mcuD standard cells writes
    #       after the area, so no cell of the library was checked (#1061)
    (['VPW', 'I'], 'd0 VPW I diode_nd2ps_06v0 0.2052p 1.86u $m=1'),
    # NOTE: the reader took IHP's inductor3 as a two-terminal L and stopped at its third node (#1062),
    #       also at nodes that read as numbers: ground and numbered ones
    (['la', 'lb', 'lc', 'VSS'], 'LL1 la lc lb VSS inductor3 w=4e-6 s=4e-6 d=52e-6 nr_r=2 m=1'),
    (['la', 'lb', 'lc'], 'LL1 la lc lb 0 inductor3 w=4e-6 s=4e-6 d=52e-6 nr_r=2 m=1'),
    (['1', '2', '3'], 'LL1 1 2 3 0 inductor3 w=4e-6 s=4e-6 d=52e-6 nr_r=2 m=1'),
], ids=['diode_with_perimeter', 'inductor3', 'inductor3_to_ground', 'inductor3_of_numbered_nodes'])
def test_schematic_with_cdl_devices_is_no_check_problem(ports: List[str], device: str, tmp_path):
    schematic_path = tmp_path / 'chip.spice'
    schematic_path.write_text(f".subckt chip {' '.join(ports)}\n{device}\n.ends chip\n", encoding='utf-8')
    assert schematic_problems(str(schematic_path), ports) == []


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Schematic")
def test_pins_of_the_schematic_other_than_the_ports_are_check_problems(tmp_path):
    # NOTE: regardless of case, as SPICE reads names (#406)
    schematic_path = tmp_path / 'chip.spice'
    schematic_path.write_text('.subckt chip a b\n.ends chip\n', encoding='utf-8')
    assert schematic_problems(str(schematic_path), ['A', 'c']) == [
        "the schematic has pins without port in the netlist: b",
        "the netlist has ports without pin in the schematic: c"]


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Schematic")
def test_devices_of_models_without_mapping_are_a_warning(tmp_path, caplog):
    # NOTE: e.g. a standard cell, which the schematic calls, but doesn't define
    schematic_path = tmp_path / 'chip.spice'
    schematic_path.write_text('.subckt chip a b\nXinv a b sg13g2_inv_1\n.ends chip\n', encoding='utf-8')
    schematic_problems(str(schematic_path), ['a', 'b'])
    assert ('__kpex__', logging.WARNING,
            "The device class check leaves out the devices of the schematic of models without device model "
            "mapping:\n  - sg13g2_inv_1: Xinv") in caplog.record_tuples


def rc_run_from_lvsdb(gds_path: str, tmp_path: Path, *args: str) -> Tuple[int, str]:
    """
    :return: the exit code and the output (see run_cli) of the RC extraction of the sky130A design
             from its committed LVS database, with these further arguments
    """
    return run_cli(KpexCLI().main, ['kpex', 'extract', '--pdk', 'sky130A', '--2.5D', '--mode', 'RC',
                                    '--lvsdb', lvsdb_fixture_path('sky130A', gds_path), *args,
                                    '--out-dir', str(tmp_path)])


@allure.parent_suite('Unit Tests')
@allure.tag('CLI', 'Device Models')
def test_unmapped_device_policy_is_validated_before_loading_input(tmp_path: Path):
    code, output = run_cli(KpexCLI().main, ['kpex', 'extract', '--2.5D', '--layout', 'missing.gds',
                                            '--unmapped-devices', 'ignore', '--out-dir', str(tmp_path)])
    assert code == 2, output
    assert '--unmapped-devices' in output and 'error' in output and 'keep' in output
    assert not (tmp_path / RESULT_FILE_NAME).exists()


@allure.parent_suite('Unit Tests')
@allure.tag('CLI', 'Device Models')
@pytest.mark.parametrize('mode', ['C', 'CC', 'RC'])
@pytest.mark.parametrize('policy', [None, 'error', 'keep'])
def test_unmapped_devices_need_explicit_keep_policy(mode: str, policy: Optional[str], tmp_path: Path):
    # Reuse a real LVS database but remove its model mapping: the missing model
    # must not change extraction, terminal connectivity or parasitic writing.
    path = tmp_path / 'netlist.spice'
    arguments = ['--mode', mode, '--out-netlist', str(path)]
    if policy is not None:
        arguments += ['--unmapped-devices', policy]
    with mock.patch.object(TechInfo, 'device_models', new_callable=mock.PropertyMock, return_value=device_models()):
        code, output = rc_run_from_lvsdb(NFET_GDS_PATH, tmp_path, *arguments)
    result = run_result(tmp_path / 'nfet_li1__nfet_li1')
    if policy == 'keep':
        assert code == 0, output
        lines = path.read_text(encoding='utf-8').splitlines()
        assert any(line.startswith('M') and 'sky130_fd_pr__nfet_01v8 ' in line for line in lines)
        assert any(line.startswith('C') for line in lines)
        assert any('Keeping unmapped devices' in warning for warning in result['warnings'])
        assert not result['errors']
    else:
        assert code == ExitCode.DIAGNOSTIC_ERRORS, output
        assert 'sky130_fd_pr__nfet_01v8 (1 devices): no mapping' in output
        assert not path.exists()


def edited_schematic_path(gds_path: str, tmp_path: Path, old: str, new: str) -> str:
    """
    :return: the path of a copy of the schematic of the design (next to its layout), with old replaced by new
    """
    source_path = gds_path.replace('.gds.gz', '.spice')
    with open(source_path, encoding='utf-8') as f:
        schematic = f.read()
    schematic_path = tmp_path / os.path.basename(source_path)
    schematic_path.write_text(schematic.replace(old, new), encoding='utf-8')
    return str(schematic_path)


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Schematic")
@pytest.mark.parametrize('mode', ['CC', 'RC'])
@pytest.mark.parametrize('hierarchical', [False, True])
def test_schematic_names_reach_the_extracted_netlist(mode: str, hierarchical: bool, tmp_path: Path):
    # Schematic naming and port ordering must retain the RC nodes and geometry.
    # Child labels exercise the difference between LVS pins and ports.
    # The hierarchical schematic names the substrate VNB, the flat one sky130_gnd, as the LVS script does (#1108).
    gds_path = NFET_IN_SUBCELL_GDS_PATH if hierarchical else NFET_GDS_PATH
    if hierarchical:
        schematic_path = edited_schematic_path(gds_path, tmp_path, 'XM1', 'Xtail')
        expected_name = 'X1.Xtail'
    else:
        schematic_path = str(tmp_path / 'schematic.spice')
        Path(schematic_path).write_text('.subckt nfet_li1 S G D\n'
                                        'Xtail S G D sky130_gnd sky130_fd_pr__nfet_01v8 L=0.15 W=0.65\n'
                                        '.ends\n', encoding='utf-8')
        expected_name = 'Xtail'
    outputs = []
    for with_schematic in (False, True):
        destination = tmp_path / f'extracted_{with_schematic}.spice'
        args = ['--mode', mode, '--out-netlist', str(destination)]
        if with_schematic:
            args += ['--schematic', schematic_path]
        code, output = rc_run_from_lvsdb(gds_path, tmp_path / str(with_schematic), *args)
        assert code == 0, output
        assert 'retained from layout' not in output, output
        outputs.append(SpiceReader().read(str(destination)))
    before, after = outputs
    old_device = next(device for device in before.subcircuits[0].elements if device.kind == 'X')
    new_device = next(device for device in after.subcircuits[0].elements if device.kind == 'X')
    assert new_device.name == expected_name, after
    assert after.subcircuits[0].ports[:3] == (['D', 'G', 'S'] if hierarchical else ['S', 'G', 'D'])
    schematic_names = {'sky130_gnd': 'VNB'} if hierarchical else {}
    assert {schematic_names.get(port, port) for port in before.subcircuits[0].ports} == \
        set(after.subcircuits[0].ports)
    new_device.name = old_device.name
    after.subcircuits[0].ports = before.subcircuits[0].ports
    layout_names = {new: old for old, new in schematic_names.items()}
    for subcircuit in after.subcircuits:
        for element in subcircuit.elements:
            element.nodes = [layout_names.get(node, node) for node in element.nodes]
    assert before == after


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Schematic")
@pytest.mark.parametrize('instances, reason', [
    (['X S G D sky130_gnd sky130_fd_pr__nfet_01v8 L=0.15 W=0.65'],
     'the schematic instance has no name after its SPICE designator'),
    (['Xa S G D sky130_gnd sky130_fd_pr__nfet_01v8 L=0.15 W=0.325',
      'Xb S G D sky130_gnd sky130_fd_pr__nfet_01v8 L=0.15 W=0.325'],
     'indistinguishable parallel schematic instances: Xa, Xb'),
], ids=['nameless instance', 'parallel instances'])
@pytest.mark.parametrize('prepare_only', [False, True], ids=['netlist', 'prepared input'])
def test_retained_schematic_device_names_are_reported(instances: List[str], reason: str, prepare_only: bool,
                                                      tmp_path: Path):
    # Both schematics match the layout's only device, but name it ambiguously, so its netlist keeps the layout
    # name (#934). A prepared input has no netlist, and its replay doesn't compare the schematic again.
    schematic_path = tmp_path / 'schematic.spice'
    schematic_path.write_text('.subckt nfet_li1 S G D\n' + ''.join(f'{instance}\n' for instance in instances) +
                              '.ends\n', encoding='utf-8')
    args = ['--prepare-only'] if prepare_only else []
    code, output = rc_run_from_lvsdb(NFET_GDS_PATH, tmp_path, *args, '--schematic', str(schematic_path))
    assert code == 0, output
    message = f'Schematic device names retained from layout: {reason}'
    assert message in output, output
    assert run_result(tmp_path / 'nfet_li1__nfet_li1')['warnings'].count(message) == 1, output


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Schematic")
@pytest.mark.parametrize('gds_args', [[], ['--layout', NFET_IN_SUBCELL_GDS_PATH]], ids=['lvsdb', 'lvsdb and gds'])
def test_device_class_of_the_schematic_missing_in_the_layout_fails_the_rc_run(gds_args: List[str], tmp_path):
    # NOTE: e.g. a device the PEX-LVS doesn't recognize, which the extraction then misses (#345),
    #       also from an LVSDB, which has the LVS netlist the checks compare with (#418)
    schematic_path = edited_schematic_path(NFET_IN_SUBCELL_GDS_PATH, tmp_path, '.ends SUBNFET',
                                           'XM2 S G D VNB sky130_fd_pr__pfet_01v8 L=0.15 W=0.65\n.ends SUBNFET')
    code, output = rc_run_from_lvsdb(NFET_IN_SUBCELL_GDS_PATH, tmp_path, *gds_args, '--schematic', schematic_path)
    assert code == ExitCode.DIAGNOSTIC_ERRORS, output
    assert SCHEMATIC_WARNING in output
    assert "the schematic has devices of class sky130_fd_pr__pfet_01v8 (X1.XM2), the LVS netlist none" in output


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Schematic")
def test_device_totals_of_the_schematic_that_differ_from_the_layout_fail_the_rc_run(tmp_path):
    # NOTE: e.g. a device the PEX-LVS doesn't recognize in a class it recognizes otherwise (#345)
    schematic_path = edited_schematic_path(NFET_IN_SUBCELL_GDS_PATH, tmp_path, 'W=0.65', 'W=0.65 m=2')
    code, output = rc_run_from_lvsdb(NFET_IN_SUBCELL_GDS_PATH, tmp_path, '--schematic', schematic_path)
    assert code == ExitCode.DIAGNOSTIC_ERRORS, output
    assert "the schematic has Σ W·L = 0.195 of class sky130_fd_pr__nfet_01v8, the LVS netlist 0.0975" in output
    assert "the schematic has Σ W = 1.3 of class sky130_fd_pr__nfet_01v8, the LVS netlist 0.65" in output


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Schematic")
def test_schematic_devices_of_further_models_are_checked_as_their_device_classes(tmp_path: Path):
    # NOTE: the flip-flops and latches of sky130_fd_sc_hd have these models, whose layout LVS extracts as
    #       nfet_01v8 and pfet_01v8_hvt. The check left them out, and failed on the totals (#1060)
    schematic_path = tmp_path / 'sky130_fd_sc_hd__inv_1.spice'
    schematic_path.write_text('.subckt sky130_fd_sc_hd__inv_1 A VGND VNB VPB VPWR Y\n'
                              'X0 VGND A Y VNB sky130_fd_pr__special_nfet_01v8 w=650000u l=150000u\n'
                              'X1 VPWR A Y VPB sky130_fd_pr__special_pfet_01v8_hvt w=1e+06u l=150000u\n'
                              '.ends\n', encoding='utf-8')
    netlist_path = tmp_path / 'extracted.spice'
    code, output = rc_run_from_lvsdb(INV_1_GDS_PATH, tmp_path / 'out', '--schematic', str(schematic_path),
                                     '--out-netlist', str(netlist_path))
    assert code == 0, output
    assert 'retained from layout' not in output and 'leaves out' not in output, output
    # NOTE: with the names of the schematic, but the models of the device classes
    devices = [e for e in SpiceReader().read(str(netlist_path)).subcircuits[0].elements if e.kind == 'X']
    assert sorted((d.name, d.model) for d in devices) == [('X0', 'sky130_fd_pr__nfet_01v8'),
                                                          ('X1', 'sky130_fd_pr__pfet_01v8_hvt')]


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Schematic")
def test_missing_schematic_is_an_error_also_with_lvsdb_input(tmp_path):
    schematic_path = tmp_path / 'missing.spice'
    code, output = rc_run_from_lvsdb(NFET_GDS_PATH, tmp_path, '--schematic', str(schematic_path))
    assert code == 1, output
    assert f"Can't read schematic at path {schematic_path}" in output
    assert SCHEMATIC_WARNING not in output  # NOTE: nothing is checked


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Schematic")
def test_missing_schematic_is_reported_before_the_input_is_read(tmp_path, caplog):
    schematic_path = tmp_path / 'missing.spice'
    lvsdb_path = tmp_path / 'missing.lvsdb.gz'
    code, output = run_cli(KpexCLI().main, ['kpex', 'extract', '--pdk', 'sky130A', '--2.5D',
                                            '--lvsdb', str(lvsdb_path), '--schematic', str(schematic_path),
                                            '--out-dir', str(tmp_path)])
    assert code == 1, output
    assert [message for _, level, message in caplog.record_tuples if level == logging.ERROR] == [
        f"Can't read schematic at path {schematic_path}",
        f"Can't read KLayout LVSDB file at path {lvsdb_path}"], output


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Result File")
@pytest.mark.parametrize('layout, lvsdb', [
    ('missing', None),
    (None, 'missing'),
    ('existing', 'missing'),
    ('missing', 'existing'),
], ids=['layout', 'lvsdb', 'lvsdb of existing layout', 'layout of existing lvsdb'])
def test_missing_input_is_reported_once_by_an_engine_that_saves_a_result(layout: Optional[str],
                                                                        lvsdb: Optional[str],
                                                                        tmp_path: Path, caplog,
                                                                        monkeypatch: pytest.MonkeyPatch):
    # NOTE: the inputs that the saved result records were fingerprinted before they were checked, which failed
    #       first (#1003). Also next to an existing input, which the fingerprint reads before or after the missing one
    no_klayout = str(tmp_path / 'no_klayout')
    monkeypatch.setenv('KPEX_KLAYOUT_EXE', no_klayout)  # NOTE: as on CI, where the unit tests have none
    missing_layout, missing_lvsdb = str(tmp_path / 'missing.gds'), str(tmp_path / 'missing.lvsdb.gz')
    arguments: List[str] = []
    if layout is not None:
        arguments += ['--layout', missing_layout if layout == 'missing' else NFET_GDS_PATH]
    if lvsdb is not None:
        arguments += ['--lvsdb',
                      missing_lvsdb if lvsdb == 'missing' else lvsdb_fixture_path('sky130A', NFET_GDS_PATH)]
    code, output = run_cli(KpexCLI().main, ['kpex', 'extract', '--pdk', 'sky130A', '--2.5D', *arguments,
                                            '--out-dir', str(tmp_path)])
    assert code == ExitCode.DIAGNOSTIC_ERRORS, output
    expected = [f"Can't read layout file at path {missing_layout}" if layout == 'missing' else
                f"Can't read KLayout LVSDB file at path {missing_lvsdb}"]
    if lvsdb is None:  # NOTE: LVS of the layout needs the executable
        expected.append(f"Can't locate KLayout executable at {no_klayout} (see KPEX_KLAYOUT_EXE)")
    assert [message for _, level, message in caplog.record_tuples if level == logging.ERROR] == expected, output


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Schematic")
def test_pins_of_the_schematic_other_than_the_ports_fail_the_rc_run(tmp_path):
    # NOTE: e.g. a label of the layout other than the pin of the schematic, by which a netlist that replaces
    #       the schematic is connected (#406), but not the substrate VNB, which the schematic leaves global
    schematic_path = tmp_path / 'nfet_li1.spice'
    schematic_path.write_text('.subckt nfet_li1 D G SRC\n'
                              'XM1 SRC G D sky130_gnd sky130_fd_pr__nfet_01v8 L=0.15 W=0.65\n'
                              '.ends nfet_li1\n', encoding='utf-8')
    code, output = rc_run_from_lvsdb(NFET_GDS_PATH, tmp_path, '--schematic', str(schematic_path))
    assert code == ExitCode.DIAGNOSTIC_ERRORS, output
    assert "The extracted netlist is inconsistent with the LVS netlist (--check n to accept it):\n" \
           "  - the schematic has pins without port in the netlist: SRC\n" \
           "  - the netlist has ports without pin in the schematic: S" in output


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Result File")
@pytest.mark.parametrize('mode,report', [('CC', '--report-caps'), ('RC', '--report-resistances')])
def test_result_file_names_the_outputs_and_ports_of_the_run(mode: str, report: str, tmp_path):
    out_result_path = tmp_path / 'results' / 'nfet_li1.json'
    code, output = run_cli(KpexCLI().main, ['kpex', 'extract', '--pdk', 'sky130A', '--2.5D', '--mode', mode,
                                            report, 'y',
                                            '--lvsdb', lvsdb_fixture_path('sky130A', NFET_GDS_PATH),
                                            '--out-dir', str(tmp_path), '--out-result', str(out_result_path)])
    assert code == 0, output
    run_dir = tmp_path / 'nfet_li1__nfet_li1'
    result = run_result(run_dir)
    for path in (run_dir / RESULT_FILE_NAME, out_result_path):
        assert f"Wrote result file to: {path}" in output.splitlines()
    with open(out_result_path, encoding='utf-8') as f:
        assert json.load(f) == result
    assert {key: result[key] for key in ('format_version', 'kpex_version', 'command', 'pdk', 'cell', 'engines',
                                         'mode', 'inputs', 'run_dir', 'stage', 'exit_code', 'halo_um', 'devices',
                                         'check_problems', 'errors')} == {
        'format_version': 2, 'kpex_version': __version__, 'command': 'extract', 'pdk': 'sky130A', 'cell': 'nfet_li1',
        'engines': ['KPEX/2.5D'], 'mode': mode,
        'inputs': {'layout': None, 'lvsdb': os.path.abspath(lvsdb_fixture_path('sky130A', NFET_GDS_PATH)),
                   'schematic': None},
        'run_dir': str(run_dir), 'stage': 'done', 'exit_code': 0, 'halo_um': 8.0,
        'devices': {'black_boxed': 0, 'white_boxed': 0, 'excluded': 0}, 'check_problems': [], 'errors': []}
    assert result['peak_memory']['process_bytes'] > 0
    assert [(written['kind'], written['engine'], os.path.basename(written['path']))
            for written in result['files']] == [
        ('log', None, 'kpex_plain.log'), ('log', None, 'kpex.log'),
        ('connectivity_snapshot', 'KPEX/2.5D', 'nfet_li1_k25d_pex_connectivity.pb'),
        ('extraction_geometry', 'KPEX/2.5D', 'nfet_li1_k25d_pex_geometry.pbi'),
        ('report', 'KPEX/2.5D', 'nfet_li1_k25d_pex_report.rdb.gz'),
        ('pex_result', 'KPEX/2.5D', 'nfet_li1_k25d_pex_result.pb'),
        ('netlist_csv', 'KPEX/2.5D', 'nfet_li1_k25d_pex_netlist.csv'),
        ('netlist', 'KPEX/2.5D', 'nfet_li1_k25d_pex_netlist.spice')]
    assert all(os.path.isfile(written['path']) for written in result['files'])
    netlist = result['files'][-1]
    assert (netlist['format'], netlist['reduced']) == ('spice', False)
    assert netlist['ports'] == spice_netlist_ports(netlist['path']) == ['D', 'G', 'S', 'VNB']


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "PEX", "2.5D")
@pytest.mark.parametrize('earlier,rerun', [('pb', 'json'), ('json', 'pb')])
@pytest.mark.parametrize('fail', [False, True])
def test_2_5d_rerun_leaves_no_result_of_the_earlier_run(tmp_path: Path, earlier: str, rerun: str, fail: bool):
    # A result that outlived a rerun would describe netlists that the rerun replaced,
    # also if it was saved in the other encoding, and also if the rerun failed before saving its own
    run_dir = tmp_path / 'nfet_li1__nfet_li1'

    def extract(encoding: str) -> Tuple[int, str]:
        return run_cli(KpexCLI().main, ['kpex', 'extract', '--pdk', 'sky130A', '--2.5D',
                                        '--lvsdb', lvsdb_fixture_path('sky130A', NFET_GDS_PATH),
                                        '--pex-result-format', encoding, '--out-dir', str(tmp_path)])

    code, output = extract(earlier)
    assert code == 0, output
    assert [path.name for path in run_dir.glob('nfet_li1_k25d_pex_result.pb*')] == [
        f'nfet_li1_k25d_pex_result.{"pb" if earlier == "pb" else "pb.json"}']
    failure = RExtractionTechError("the tech info has no sheet resistance of li1")
    with mock.patch.object(RCX25Extractor, 'extract', side_effect=failure) if fail else contextlib.nullcontext():
        code, output = extract(rerun)
    assert code == (ExitCode.DIAGNOSTIC_ERRORS if fail else 0), output
    suffix = "pb" if rerun == "pb" else "pb.json"
    expected = [] if fail else [f'nfet_li1_k25d_pex_result.{suffix}']
    assert [path.name for path in run_dir.glob('nfet_li1_k25d_pex_result.pb*')] == expected
    # NOTE: the rerun saves its own before it extracts, indexed for a binary result
    assert [path.name for path in run_dir.glob('nfet_li1_k25d_pex_geometry.*')] == \
        [f'nfet_li1_k25d_pex_geometry.{"pbi" if rerun == "pb" else "pb.json"}']


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Result File")
def test_result_file_of_a_failed_run_has_its_stage_and_exit_code(tmp_path):
    # NOTE: and while in the stage, the result file has it without exit code, which a run killed by the OS leaves
    run_dir = tmp_path / 'nfet_li1__nfet_li1'
    results_in_stage: List[Dict[str, Any]] = []
    failure = RExtractionTechError("the tech info has no sheet resistance of li1")

    def fail(**kwargs):
        results_in_stage.append(run_result(run_dir))
        raise failure

    with mock.patch.object(KpexCLI, 'run_kpex_2_5d_engine', side_effect=fail):
        code, output = run_cli(KpexCLI().main, ['kpex', 'extract', '--pdk', 'sky130A', '--2.5D',
                                                '--lvsdb', lvsdb_fixture_path('sky130A', NFET_GDS_PATH),
                                                '--out-dir', str(tmp_path)])
    assert code == ExitCode.DIAGNOSTIC_ERRORS, output
    assert [(result['stage'], result['exit_code']) for result in results_in_stage] == [('2.5d', None)]
    result = run_result(run_dir)
    assert (result['stage'], result['exit_code'], result['errors']) == ('2.5d', ExitCode.DIAGNOSTIC_ERRORS,
                                                                        [str(failure)])
    assert all(os.path.isfile(written['path']) for written in result['files'])


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Result File")
def test_result_file_of_a_run_with_invalid_arguments_has_their_errors(tmp_path):
    schematic_path = tmp_path / 'missing.spice'
    code, output = rc_run_from_lvsdb(NFET_GDS_PATH, tmp_path, '--schematic', str(schematic_path))
    assert code == 1, output
    result = run_result(tmp_path / 'nfet_li1__nfet_li1')
    assert (result['stage'], result['exit_code'], result['cell']) == ('arguments', 1, 'nfet_li1')
    assert result['errors'] == [f"Can't read schematic at path {schematic_path}"]
    # NOTE: no warning of what --schematic is checked for, as there is none to check (#425)
    assert result['warnings'] == []


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Result File", "Schematic")
def test_result_file_of_a_failed_check_has_its_problems(tmp_path):
    schematic_path = edited_schematic_path(NFET_IN_SUBCELL_GDS_PATH, tmp_path, 'W=0.65', 'W=0.65 m=2')
    code, output = rc_run_from_lvsdb(NFET_IN_SUBCELL_GDS_PATH, tmp_path, '--schematic', schematic_path)
    assert code == ExitCode.DIAGNOSTIC_ERRORS, output
    result = run_result(tmp_path / 'nfet_li1_in_subcell__nfet_li1_in_subcell')
    assert (result['stage'], result['exit_code']) == ('2.5d', ExitCode.DIAGNOSTIC_ERRORS)
    assert "the schematic has Σ W = 1.3 of class sky130_fd_pr__nfet_01v8, the LVS netlist 0.65" \
           in result['check_problems']
    assert result['errors'] == ["The extracted netlist is inconsistent with the LVS netlist (--check n to accept it):\n" +
                                '\n'.join(f"  - {problem}" for problem in result['check_problems'])]
    assert SCHEMATIC_WARNING in result['warnings']
    # NOTE: written before the check fails the run
    assert 'netlist' in [written['kind'] for written in result['files']]


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Result File")
@pytest.mark.parametrize('out_dir', ['out', '.'], ids=['outside', 'below'])
@pytest.mark.parametrize('destination', ['file/result.json', 'dir'], ids=['in-file', 'directory'])
def test_out_result_that_cannot_be_written_fails_before_the_run(tmp_path, out_dir: str, destination: str):
    # NOTE: below --out-dir, once the checks of the arguments have found it to be no file of the run (#804).
    #       In a file, the OS can't create its directory, which is checked first (#814)
    (tmp_path / 'file').write_text('', encoding='utf-8')
    (tmp_path / 'dir').mkdir()
    out_result_path = tmp_path / destination
    with mock.patch.object(KpexCLI, 'run_kpex_2_5d_engine', side_effect=AssertionError('runs')):
        code, output = run_cli(KpexCLI().main, ['kpex', 'extract', '--pdk', 'sky130A', '--2.5D',
                                                '--lvsdb', lvsdb_fixture_path('sky130A', NFET_GDS_PATH),
                                                '--out-dir', str(tmp_path / out_dir),
                                                '--out-result', str(out_result_path)])
    assert code == ExitCode.USAGE, output
    problem = f"Can't write the result file to: {out_result_path}: " if destination == 'dir' else \
        f"--out-result {str(out_result_path)!r}: can't write the result file there"
    assert problem in ' '.join(output.split()), output
    if out_dir == 'out':
        # NOTE: before the run, which writes its logs into --out-dir, created before, as its run directories decide
        #       whether --out-result could be a file of the run (#811)
        assert list((tmp_path / 'out').iterdir()) == []


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Result File")
@pytest.mark.parametrize('out_dir', ['out', '.'], ids=['outside', 'below'])
def test_out_result_of_arguments_that_name_no_run_directory(tmp_path, out_dir: str):
    # NOTE: below --out-dir, --out-result could be a file of a run directory that the arguments don't name:
    #       a missing layout, of which the run doesn't know the cell (#804)
    out_result_path = tmp_path / 'run.json'
    gds_path = tmp_path / 'missing.gds'
    code, output = run_cli(KpexCLI().main, ['kpex', 'extract', '--pdk', 'sky130A', '--2.5D', '--layout', str(gds_path),
                                            '--out-dir', str(tmp_path / out_dir),
                                            '--out-result', str(out_result_path)])
    assert code == 1, output
    if out_dir == 'out':
        with open(out_result_path, encoding='utf-8') as f:
            result = json.load(f)
        assert result['exit_code'] == 1
        assert f"Can't read layout file at path {gds_path}" in result['errors']
    else:
        assert not out_result_path.exists()


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Result File")
@pytest.mark.parametrize('input_option', ['--lvsdb', '--layout'])
def test_out_result_records_early_failure_after_success(tmp_path: Path, input_option: str):
    out = tmp_path / 'out'
    result = tmp_path / 'run.json'
    code, output = rc_run_from_lvsdb(NFET_GDS_PATH, out, '--out-result', str(result))
    assert code == 0, output
    assert json.loads(result.read_text(encoding='utf-8'))['stage'] == 'done'
    # A symlink in an unrelated project tree must not suppress the new result.
    if input_option == '--layout':
        unrelated = out / '__pycache__'
        unrelated.mkdir()
        (unrelated / 'link').symlink_to(tmp_path, target_is_directory=True)
    else:
        earlier = tmp_path / 'earlier'
        earlier.mkdir()
        (out / 'other__cell').symlink_to(earlier, target_is_directory=True)
    cache = tmp_path / 'separate-cache'
    cache.mkdir()
    missing = tmp_path / ('missing.gds' if input_option == '--layout' else 'missing.lvsdb.gz')
    code, output = run_cli(KpexCLI().main, ['kpex', 'extract', '--pdk', 'sky130A', '--2.5D',
                                            input_option, str(missing), '--out-dir', str(out),
                                            '--cache-dir', str(cache), '--out-result', str(result)])
    assert code == 1, output
    failure = json.loads(result.read_text(encoding='utf-8'))
    assert (failure['exit_code'], failure['stage']) == (1, 'arguments')
    assert failure['inputs'][input_option[2:]] == str(missing)
    assert any("Can't read" in message and str(missing) in message for message in failure['errors'])
    assert run_result(out / 'nfet_li1__nfet_li1')['stage'] == 'done'


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Result File")
@pytest.mark.parametrize('link', ['symlink', 'hardlink', 'parent', 'cache', 'linked-run', 'cycle',
                                  'hidden', 'leading-underscores', 'linked-engine'])
def test_early_failure_preserves_earlier_run_links(tmp_path: Path, link: str):
    out = tmp_path / 'out'
    cache = tmp_path / 'separate-cache'
    # A hidden layout has an empty stem. Leading double underscores in a stem are legal too.
    run = out / {'hidden': '__nfet_li1', 'leading-underscores': '__input__nfet_li1'}.get(link, 'nfet_li1__nfet_li1')
    generated = run / 'nfet_li1_k25d_pex_netlist.spice'
    if link == 'cache':
        generated = cache / 'sky130A' / 'nested' / 'input.lvsdb.gz'
    if link == 'linked-engine':
        generated = run / 'magic_CC' / 'nfet_li1.ext'
    if link in ('linked-run', 'linked-engine'):
        earlier = tmp_path / 'earlier'
        earlier.mkdir()
        generated.parent.parent.mkdir(parents=True)
        generated.parent.symlink_to(earlier, target_is_directory=True)
    else:
        generated.parent.mkdir(parents=True)
    target = tmp_path / 'external'
    if link != 'parent':
        target.write_bytes(b'earlier output')
    if link == 'hardlink':
        generated.hardlink_to(target)
    elif link == 'cycle':
        generated.symlink_to(generated.name)
    else:
        generated.symlink_to(target)
    result = target / 'subdir' / 'run.json' if link == 'parent' else target
    code, output = run_cli(KpexCLI().main, ['kpex', 'extract', '--pdk', 'sky130A', '--2.5D',
                                            '--layout', str(tmp_path / 'missing.gds'), '--out-dir', str(out),
                                            '--cache-dir', str(cache), '--out-result', str(result)])
    assert code == 1, output
    assert f'--out-result {result} was not updated' in ' '.join(output.split())
    if link == 'parent':
        assert not target.exists()
    elif link == 'cycle':
        assert generated.is_symlink() and target.read_bytes() == b'earlier output'
    else:
        assert generated.samefile(target) and target.read_bytes() == b'earlier output'


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Result File")
def test_result_writes_leave_every_reported_spice_netlist_readable(tmp_path: Path):
    # The last metadata write used to rename the requested netlist over run.json (#810).
    result_path = tmp_path / 'run.json'
    netlist_path = tmp_path / 'run.json.tmp'
    code, output = rc_run_from_lvsdb(NFET_GDS_PATH, tmp_path / 'out', '--out-result', str(result_path),
                                     '--out-netlist', str(netlist_path))
    assert code == 0, output
    result = json.loads(result_path.read_text(encoding='utf-8'))
    netlists = [item for item in result['files'] if item['kind'] in ('netlist', 'out_netlist')]
    assert [(item['kind'], item['format']) for item in netlists] == [('netlist', 'spice'), ('out_netlist', 'spice')]
    assert netlists[-1]['path'] == str(netlist_path)
    for item in netlists:
        assert spice_netlist_ports(item['path']) == item['ports'] == ['D', 'G', 'S', 'VNB']


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Result File")
@pytest.mark.parametrize('option', ['--out-netlist', '--out_spice'])
def test_netlist_cannot_replace_default_result_file(tmp_path: Path, option: str):
    destination = tmp_path / 'nfet_li1__nfet_li1' / RESULT_FILE_NAME
    destination.parent.mkdir()
    destination.write_bytes(b'earlier output')
    code, output = rc_run_from_lvsdb(NFET_GDS_PATH, tmp_path, option, str(destination))
    assert code == 1, output
    assert f'{option} {destination} would overwrite the result file {destination}' in ' '.join(output.split())
    assert destination.read_bytes() == b'earlier output'
    assert not (destination.parent / 'nfet_li1_k25d_pex_netlist.spice').exists()


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Result File")
def test_out_result_may_name_default_metadata_but_not_generated_netlist(tmp_path: Path):
    run_dir = tmp_path / 'nfet_li1__nfet_li1'
    code, output = rc_run_from_lvsdb(NFET_GDS_PATH, tmp_path, '--out-result', str(run_dir / RESULT_FILE_NAME))
    assert code == 0, output
    netlist = run_dir / 'nfet_li1_k25d_pex_netlist.spice'
    original = netlist.read_bytes()
    code, output = rc_run_from_lvsdb(NFET_GDS_PATH, tmp_path, '--out-result', str(netlist))
    assert code == 1, output
    assert f'--out-result {netlist} would overwrite' in ' '.join(output.split())
    assert netlist.read_bytes() == original


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Result File")
@pytest.mark.parametrize('below', [False, True], ids=['file', 'directory'])
def test_result_preserves_external_netlist_target(tmp_path: Path, below: bool):
    # The run directory is ordinary. Only the generated netlist links outside --out-dir.
    out_dir = tmp_path / 'out'
    netlist = out_dir / 'nfet_li1__nfet_li1' / 'nfet_li1_k25d_pex_netlist.spice'
    netlist.parent.mkdir(parents=True)
    target = tmp_path / 'external'
    netlist.symlink_to(target)
    original_link = netlist.readlink()
    if not below:
        target.write_bytes(b'earlier netlist')
    destination = target / 'run.json' if below else target
    code, output = rc_run_from_lvsdb(NFET_GDS_PATH, out_dir, '--out-result', str(destination))
    assert code == 1, output
    assert f'--out-result {destination} would' in ' '.join(output.split())
    assert netlist.readlink() == original_link
    if below:
        assert not target.exists()
    else:
        assert target.read_bytes() == b'earlier netlist'
    code, output = rc_run_from_lvsdb(NFET_GDS_PATH, out_dir)
    assert code == 0, output
    # On retry the netlist writer may replace the link (Windows) or follow it (POSIX).
    assert spice_netlist_ports(str(netlist)) == ['D', 'G', 'S', 'VNB']
    if netlist.is_symlink():
        assert netlist.samefile(target)
    elif below:
        assert not target.exists()
    else:
        assert target.read_bytes() == b'earlier netlist'


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Result File")
@pytest.mark.parametrize('alias', ['input', 'netlist'])
def test_unsafe_default_result_stays_unwritten_on_failure(tmp_path: Path, alias: str):
    out_dir = tmp_path / 'out'
    metadata = out_dir / 'nfet_li1__nfet_li1' / RESULT_FILE_NAME
    metadata.parent.mkdir(parents=True)
    database = tmp_path / 'nfet_li1.lvsdb.gz'
    original = Path(lvsdb_fixture_path('sky130A', NFET_GDS_PATH)).read_bytes()
    if alias == 'input':
        metadata.write_bytes(original)
        database.symlink_to(metadata)
    else:
        database.write_bytes(original)
        (metadata.parent / 'nfet_li1_k25d_pex_netlist.spice').symlink_to(metadata)
    # The safe second copy still records why validation failed.
    other = tmp_path / 'other.json'
    code, output = run_cli(KpexCLI().main, ['kpex', 'extract', '--pdk', 'sky130A', '--2.5D', '--mode', 'RC',
                                            '--lvsdb', str(database), '--out-dir', str(out_dir),
                                            '--out-result', str(other)])
    assert code == 1, output
    assert f'the result file {metadata} of the run would overwrite' in ' '.join(output.split())
    assert database.read_bytes() == original
    assert metadata.exists() == (alias == 'input')
    assert json.loads(other.read_text(encoding='utf-8'))['exit_code'] == 1


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Result File")
def test_rejected_encoding_change_keeps_earlier_geometry_replayable(tmp_path: Path):
    code, output = rc_run_from_lvsdb(NFET_GDS_PATH, tmp_path, '--pex-result-format', 'json')
    assert code == 0, output
    run_dir = tmp_path / 'nfet_li1__nfet_li1'
    geometry = run_dir / 'nfet_li1_k25d_pex_geometry.pb.json'
    original = geometry.read_bytes()
    code, output = rc_run_from_lvsdb(NFET_GDS_PATH, tmp_path, '--pex-result-format', 'pb',
                                     '--out-result', str(geometry), '--out-netlist', str(run_dir / RESULT_FILE_NAME))
    assert code == 1, output
    assert geometry.read_bytes() == original
    code, output = rc_run_from_lvsdb(NFET_GDS_PATH, tmp_path, '--from-result',
                                     str(run_dir / 'nfet_li1_k25d_pex_result.pb.json'))
    assert code == 0, output


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Result File")
def test_reported_netlist_follows_link_before_parent_where_os_does(tmp_path: Path):
    run_dir = tmp_path / 'nfet_li1__nfet_li1'
    run_dir.mkdir()
    child = tmp_path / 'external' / 'child'
    child.mkdir(parents=True)
    link = run_dir / 'link'
    link.symlink_to(child, target_is_directory=True)
    requested = link / '..' / RESULT_FILE_NAME
    code, output = rc_run_from_lvsdb(NFET_GDS_PATH, tmp_path, '--out-netlist', str(requested))
    if requested.parent.samefile(run_dir):
        assert code == 1, output  # Windows drops link and '..', leaving the default metadata path.
    else:
        assert code == 0, output
        written = next(item for item in run_result(run_dir)['files'] if item['kind'] == 'out_netlist')
        assert requested.samefile(written['path'])
        assert spice_netlist_ports(written['path']) == written['ports']


def run_to_engine_validation(out_dir: Path, engine: str, *options: str) -> Tuple[int, str]:
    args = ['kpex', 'extract', '--pdk', 'sky130A', engine, '--out-dir', str(out_dir), *options]
    if engine == '--magic':
        magicrc = out_dir / 'magicrc'
        magicrc.touch()
        args += ['--layout', NFET_GDS_PATH, '--magicrc', str(magicrc)]
        if '--magic-mode' not in options:
            args += ['--magic-mode', 'CC']
    else:
        args += ['--lvsdb', lvsdb_fixture_path('sky130A', NFET_GDS_PATH)]
    with mock.patch.dict(os.environ, {'KPEX_MAGIC_EXE': sys.executable, 'KPEX_FASTCAP_EXE': sys.executable,
                                     'KPEX_FASTERCAP_EXE': sys.executable}), \
            identified_fastercap(), \
            mock.patch('kpex.kpex_cli.check_tool_versions', return_value=True), \
            mock.patch.object(KpexCLI, 'run_extraction', side_effect=AssertionError('runs')):
        return run_cli(KpexCLI().main, args)


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Options")
def test_corner_help_names_the_scenarios_of_every_bundled_catalog(tmp_path: Path):
    # NOTE: the help said that the bundled catalogs provide nominal only, which they outgrew: it names the scenarios
    #       that each of them has, and refers to the message of an unknown scenario for the others
    catalogs = [parse_protobuf_json(Path(pdk.config.tech_catalog_path).read_text(encoding='utf-8'),
                                    TechnologyCatalog()) for pdk in PDK]
    scenarios = [{scenario.id for scenario in catalog.scenarios} for catalog in catalogs]
    code, output = run_cli(KpexCLI().main, ['kpex', 'extract', '--help'])
    assert code == 0, output
    words = set(re.findall(r'[\w.-]+', output))
    assert words & set.union(*scenarios) == set.intersection(*scenarios), output
    assert {catalog.default_scenario for catalog in catalogs} == {'nominal'}
    code, output = run_to_engine_validation(tmp_path, '--2.5D', '--corner', 'typo')
    assert "Unknown corner 'typo'" in output and ', '.join(sorted(scenarios[list(PDK).index(PDK.SKY130A)])) in \
        ' '.join(output.split()), output


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Options")
@pytest.mark.parametrize('engine', ['--magic', '--fastercap', '--field-solver=palace'])
@pytest.mark.parametrize('mode', ['R', 'RC', 'CC', 'C'])
def test_mode_needs_the_analytical_engine(tmp_path: Path, engine: str, mode: str):
    # NOTE: the other engines extract capacitances only, so they ignored --mode R and RC without a word. C, which
    #       grounds the coupling, was rejected, and CC, the default, means nothing for them either
    code, output = run_to_engine_validation(tmp_path, engine, '--mode', mode)
    assert code == ExitCode.USAGE, output
    assert '--mode and --coupling apply to the analytical engine and need --2.5D' in output


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Options")
@pytest.mark.parametrize('mode', ['R', 'RC'])
def test_mode_of_the_analytical_engine_beside_another(tmp_path: Path, mode: str):
    # NOTE: with --2.5D, --mode chooses what the analytical engine extracts, beside the capacitances of the other
    with pytest.raises(AssertionError, match='runs'):
        run_to_engine_validation(tmp_path, '--fastercap', '--2.5D', '--mode', mode)


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Result File")
@pytest.mark.parametrize('engine, relative', [
    ('--magic', 'magic_CC/nfet_li1_MAGIC_CC_Script.tcl'),
    ('--fastcap', 'nfet_li1_FastCap2_Output.txt'),
    ('--fastcap', 'FasterCap_Input_Files/FasterCap_Input.pex25d.scene.pb'),
    ('--fastcap', 'FasterCap_Input_Files/FasterCap_Input_.lst'),
    ('--fastcap', 'FasterCap_Input_Files/FasterCap_Input_body_names.json'),
    ('--fastcap', 'FasterCap_Input_Files/FasterCap_Input_accounting.json'),
    ('--fastcap', 'Geometries/cond_N.stl'),
    ('--fastcap', 'nfet_li1_FastCap2_Expanded_Netlist.cir'),
    ('--fastercap', 'nfet_li1_FasterCap_Expanded_Netlist.cir'),
    ('--magic', 'magic_CC/'),
    ('--fastcap', 'FasterCap_Input_Files/'),
    ('--fastcap', 'Geometries/'),
])
def test_result_directory_preserves_engine_outputs(tmp_path: Path, engine: str, relative: str):
    destination = tmp_path / 'nfet_li1__nfet_li1' / relative
    directory = relative.endswith('/')
    result = destination if directory else destination / 'run.json'
    code, output = run_to_engine_validation(tmp_path, engine, '--out-result', str(result))
    assert code == 1, output
    problem = f'would overwrite the directory {destination}' if directory else \
        f'would use the file {destination} as a directory'
    assert problem in ' '.join(output.split())
    assert not destination.exists()


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Result File", "MAGIC")
@pytest.mark.parametrize('engine, relative', [
    ('--magic', 'magic_CC/nfet_li1.ext'),
    ('--magic', 'magic_RC/nfet_li1.ext'),
    ('--magic', 'magic_R/nfet_li1.res.ext'),
    ('--2.5D', 'magic_RC/nfet_li1.res.ext'),
    ('--2.5D', 'magic_CC/nfet_li1.ext'),
    ('--2.5D', 'magic_RC/nfet_li1.pex.spice'),
    ('--fastercap', 'magic_R/nfet_li1_MAGIC_report.rdb.gz'),
    ('--fastcap', 'magic_CC/nfet_li1.gds'),
    ('--magic', 'nfet_li1_FasterCap_Result_Matrix_Raw.csv'),
    ('--2.5D', 'nfet_li1_FastCap2_Expanded_Netlist.cir'),
    ('--magic', 'nfet_li1.lvsdb.gz'),
    ('--magic', 'nfet_li1_lvs.log'),
    ('--magic', 'nfet_li1_k25d_pex_result.pb'),
    ('--magic', 'nfet_li1_k25d_pex_netlist_reduced.options.inc'),
])
@pytest.mark.parametrize('below', [False, True], ids=['file', 'directory'])
def test_result_reserves_engine_files_across_runs(tmp_path: Path, engine: str, relative: str, below: bool):
    # Metadata from one engine must not prevent a later run of a different mode or engine.
    extracted = tmp_path / 'nfet_li1__nfet_li1' / relative
    result = extracted / 'run.json' if below else extracted
    code, output = run_to_engine_validation(tmp_path, engine, '--out-result', str(result))
    assert code == 1, output
    assert f'--out-result {result} would' in ' '.join(output.split())
    assert not extracted.exists()


@pytest.mark.parametrize('suffix', ['dummy_schematic.spice', 'exported.gds.gz'])
@pytest.mark.parametrize('below', [False, True], ids=['file', 'directory'])
def test_result_preserves_layout_preparation_on_retry(tmp_path: Path, suffix: str, below: bool):
    # A layout and its saved LVS database share a run directory. The database run
    # must leave both files free, even though it doesn't prepare a layout itself.
    run = tmp_path / 'nfet_li1__nfet_li1'
    run.mkdir()
    prepared = run / f'nfet_li1_{suffix}'
    if not below:
        prepared.write_bytes(b'earlier preparation')
    result = prepared / 'run.json' if below else prepared
    code, output = run_to_engine_validation(tmp_path, '--2.5D', '--out-result', str(result))
    assert code == 1, output
    assert f'--out-result {result} would' in ' '.join(output.split())
    if below:
        assert not prepared.exists()
    else:
        assert prepared.read_bytes() == b'earlier preparation'

    layout = kdb.Layout()
    layout.read(NFET_GDS_PATH)
    layout.create_cell('OTHER')
    gds = tmp_path / 'nfet_li1.gds'
    layout.write(str(gds))
    magicrc = tmp_path / 'magicrc'
    magicrc.touch()
    metadata = tmp_path / 'other.json'
    with mock.patch.dict(os.environ, KPEX_MAGIC_EXE=sys.executable), \
            mock.patch('kpex.kpex_cli.check_tool_versions', return_value=True), \
            mock.patch.object(KpexCLI, 'run_magic_extraction') as launch:
        code, output = run_cli(KpexCLI().main, ['kpex', 'extract', '--pdk', 'sky130A', '--magic',
                                                '--layout', str(gds), '--cell', 'nfet_li1', '--magicrc', str(magicrc),
                                                '--out-dir', str(tmp_path), '--out-result', str(metadata)])
    assert code == 0, output
    launch.assert_called_once()
    assert prepared.is_file() and prepared.read_bytes() != b'earlier preparation'
    assert json.loads(metadata.read_text(encoding='utf-8'))['stage'] == 'done'


@pytest.mark.parametrize('name', ['subcell.ext', 'nfet_li1.res.ext'])
def test_result_allows_unrelated_magic_names(tmp_path: Path, name: str):
    # MAGIC flattens before extraction, and CC never writes the resistance file.
    metadata = tmp_path / 'nfet_li1__nfet_li1' / 'magic_CC' / name / 'run.json'
    magicrc = tmp_path / 'magicrc'
    magicrc.touch()

    def extract(**kwargs: str):
        (metadata.parent.parent / 'nfet_li1.ext').write_text('timestamp 1\n', encoding='utf-8')

    with mock.patch.dict(os.environ, KPEX_MAGIC_EXE=sys.executable), \
            mock.patch('kpex.kpex_cli.check_tool_versions', return_value=True), \
            mock.patch('kpex.kpex_cli.run_magic', side_effect=extract) as launch:
        code, output = run_cli(KpexCLI().main, ['kpex', 'extract', '--pdk', 'sky130A', '--magic',
                                                '--layout', NFET_GDS_PATH, '--magicrc', str(magicrc),
                                                '--magic-mode', 'CC', '--out-dir', str(tmp_path),
                                                '--out-result', str(metadata)])
    assert code == 0, output
    launch.assert_called_once()
    assert json.loads(metadata.read_text(encoding='utf-8'))['stage'] == 'done'


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Result File", "MAGIC")
def test_result_preserves_external_magic_extraction_target(tmp_path: Path):
    out = tmp_path / 'out'
    extracted = out / 'nfet_li1__nfet_li1' / 'magic_RC' / 'nfet_li1.res.ext'
    extracted.parent.mkdir(parents=True)
    target = tmp_path / 'external'
    extracted.symlink_to(target)
    code, output = run_to_engine_validation(out, '--magic', '--out-result', str(target / 'run.json'))
    assert code == 1, output
    assert f'would use the file {extracted} as a directory' in ' '.join(output.split())
    assert extracted.is_symlink() and not target.exists()


@pytest.mark.parametrize('mode', ['CC', 'RC'])
def test_unresolvable_magic_link_keeps_both_results_unwritten(tmp_path: Path, mode: str):
    run = tmp_path / 'nfet_li1__nfet_li1'
    extracted = run / f'magic_{mode}' / 'nfet_li1.ext'
    extracted.parent.mkdir(parents=True)
    extracted.symlink_to(extracted.name)
    result = tmp_path / 'external' / 'run.json'
    code, output = run_to_engine_validation(tmp_path, '--magic', '--out-result', str(result))
    assert code == 1, output
    assert f'Cannot check engine output {extracted}' in ' '.join(output.split())
    assert extracted.is_symlink() and not result.parent.exists()
    assert not (run / RESULT_FILE_NAME).exists()


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Result File")
@pytest.mark.parametrize('relative, collision', [
    ('FasterCap_Input_Files/FasterCap_Input_1_outside=(void)_net=N.geo', 'parent'),
    ('FasterCap_Input_Files/FasterCap_Input_1_outside=(void)_net=N.geo', 'default'),
    ('FasterCap_Input_Files/FasterCap_Input_cond_N.stl', 'file'),
    ('FasterCap_Input_Files/FasterCap_Input_cond_N.stl', 'hardlink'),
    ('Geometries/cond_N.stl', 'parent'),
])
def test_result_preserves_linked_solver_outputs(tmp_path: Path, relative: str, collision: str):
    # Neither the external target nor the default result has the suffix of the generated file.
    out = tmp_path / 'out'
    run = out / 'nfet_li1__nfet_li1'
    generated = run / relative
    generated.parent.mkdir(parents=True)
    target = run / RESULT_FILE_NAME if collision == 'default' else tmp_path / 'external'
    if collision == 'hardlink':
        target.write_bytes(b'earlier preview')
        generated.hardlink_to(target)
    else:
        generated.symlink_to(target)
    result = target / 'subdir' / 'result.json' if collision == 'parent' else target
    options = [] if collision == 'default' else ['--out-result', str(result)]
    code, output = run_to_engine_validation(out, '--fastcap', *options)
    assert code == 1, output
    problem = 'would use' if collision == 'parent' else 'would overwrite'
    assert f'{problem} the file {generated}' in ' '.join(output.split())
    if collision == 'hardlink':
        assert generated.samefile(target) and target.read_bytes() == b'earlier preview'
    else:
        assert generated.is_symlink() and not target.exists()


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Result File")
def test_unresolvable_panel_link_keeps_both_results_unwritten(tmp_path: Path):
    out = tmp_path / 'out'
    run = out / 'nfet_li1__nfet_li1'
    panel = run / 'FasterCap_Input_Files' / 'unused.geo'
    panel.parent.mkdir(parents=True)
    panel.symlink_to(panel.name)
    result = tmp_path / 'external' / 'run.json'
    code, output = run_to_engine_validation(out, '--fastcap', '--out-result', str(result))
    assert code == 1, output
    assert f'Cannot check solver output {panel}' in ' '.join(output.split())
    assert panel.is_symlink()
    assert not result.parent.exists()
    assert not (run / RESULT_FILE_NAME).exists()


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Result File")
@pytest.mark.parametrize('engine, relative', [
    ('--fastercap', 'nfet_li1_FasterCap_Result_Matrix_Raw.csv'),
    ('--fastercap', 'nfet_li1_FasterCap_Result_Matrix_Avg.csv'),
    ('--fastercap', 'nfet_li1_FasterCap_Expanded_Netlist.csv'),
    ('--fastcap', 'nfet_li1_FastCap2_Result_Matrix_Raw.csv'),
    ('--fastcap', 'nfet_li1_FastCap2_Result_Matrix_Avg.csv'),
    ('--fastcap', 'nfet_li1_FastCap2_Output.txt'),
    ('--magic', 'magic_CC/nfet_li1_MAGIC_CC_Script.tcl'),
    ('--magic', 'magic_CC/nfet_li1_MAGIC_CC_Output.txt'),
    ('--magic', 'magic_CC/nfet_li1.pex.spice'),
    ('--magic', 'magic_CC/nfet_li1.ext'),
    ('--magic', 'magic_R/nfet_li1.res.ext'),
    ('--magic', 'magic_RC/nfet_li1.res.ext'),
    ('--magic', 'magic_CC/nfet_li1_MAGIC_report.rdb.gz'),
    ('--magic', 'copy.spice'),
])
def test_engine_output_link_cannot_destroy_an_earlier_result(tmp_path: Path, engine: str, relative: str):
    # An unrelated saved result isn't among the inputs or metadata of this run.
    saved = tmp_path / 'earlier.pb'
    saved.write_bytes(b'earlier result')
    path = tmp_path / 'nfet_li1__nfet_li1' / relative
    path.parent.mkdir(parents=True)
    path.hardlink_to(saved)
    options = ['--magic-analyze', 'y'] if engine == '--magic' else []
    if relative == 'copy.spice':
        options += ['--out-netlist', str(path)]
    elif relative.endswith('.res.ext'):
        options += ['--magic-mode', relative.split('/')[0].removeprefix('magic_')]
    code, output = run_to_engine_validation(tmp_path, engine, *options)
    assert code == 1, output
    assert f'Unsafe output file {path}' in ' '.join(output.split())
    if relative == 'copy.spice':
        assert '--out-netlist' in output
    assert path.samefile(saved) and saved.read_bytes() == b'earlier result'


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Result File")
@pytest.mark.parametrize('option, relative, code, problem', [
    # A netlist through a link in a loop, which the writer can't follow: the link itself, or a directory on its way
    pytest.param('--out-netlist', 'loop.spice', 1, 'Unsafe output file {path}', id='netlist-link'),
    # NOTE: Windows reports a file below a link loop as missing, POSIX the loop
    pytest.param('--out-netlist', 'loop/copy.spice',
                 *((2, '--out-netlist {path}: choose a file in an existing directory') if os.name == 'nt' else
                   (1, 'Cannot check output file {path}')), id='netlist-below-link'),
    # The result replaces the link, as one to another file, but can't be written below it
    pytest.param('--out-result', 'loop.json', None, None, id='result-link'),
    pytest.param('--out-result', 'loop/run.json', 2, "--out-result {quoted}: can't write the result file there",
                 id='result-below-link'),
])
def test_output_through_link_loop_is_checked_before_extraction(tmp_path: Path, option: str, relative: str,
                                                               code: Optional[int], problem: Optional[str]):
    # Up to Python 3.12, Path.resolve raises a RuntimeError for a link in a loop, with which the checks of the
    # directories that the outputs need failed instead of reporting them (#982)
    loop, *below = relative.split('/')
    loop = tmp_path / loop
    # NOTE: a link that is used as a directory is one to a directory, as Windows distinguishes them
    loop.symlink_to(loop.name, target_is_directory=bool(below))
    path = tmp_path / relative
    if code is None:
        with pytest.raises(AssertionError, match='runs'):
            run_to_engine_validation(tmp_path / 'out', '--2.5D', option, str(path))
        return
    exit_code, output = run_to_engine_validation(tmp_path / 'out', '--2.5D', option, str(path))
    assert exit_code == code, output
    assert problem.format(path=path, quoted=repr(str(path))) in ' '.join(output.split()), output
    assert loop.is_symlink() and not path.exists()


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Result File")
@pytest.mark.parametrize('engine', ['--fastercap', '--fastcap'])
def test_solver_netlist_must_not_follow_a_symlink(tmp_path: Path, engine: str):
    # KLayout replaces hard links safely but can follow a symbolic link to its target.
    saved = tmp_path / 'earlier.pb'
    saved.write_bytes(b'earlier result')
    path = tmp_path / 'copy.spice'
    path.symlink_to(saved)
    code, output = run_to_engine_validation(tmp_path, engine, '--out-netlist', str(path))
    assert code == 1, output
    assert str(path) in ' '.join(output.split())
    assert path.is_symlink() and saved.read_bytes() == b'earlier result'


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Result File", "MAGIC")
@pytest.mark.parametrize('linked', ['nfet_li1_MAGIC_CC_Script.tcl', 'copy.spice', 'subcell.ext'])
def test_magic_rechecks_links_before_writing(tmp_path: Path, linked: str):
    saved = tmp_path / 'earlier.pb'
    saved.write_bytes(b'earlier result\xff')
    directory = tmp_path / 'nfet_li1__nfet_li1' / 'magic_CC'
    directory.mkdir(parents=True)
    copy = tmp_path / 'copy.spice'

    def after_validation(**kwargs: Any) -> bool:
        # The script writes the flattened top cell only. An unrelated .ext file is harmless.
        if linked != 'copy.spice':
            (directory / linked).hardlink_to(saved)
        return True

    def simulate_magic(**kwargs: str):
        assert not linked.endswith('.tcl'), 'the script already overwrote the saved result'
        (directory / 'nfet_li1.ext').write_text('timestamp 1\n', encoding='utf-8')
        (directory / 'nfet_li1.pex.spice').write_text('.subckt nfet_li1 D S\n.ends\n', encoding='utf-8')
        if linked == 'copy.spice':
            copy.hardlink_to(saved)

    magicrc = tmp_path / 'magicrc'
    magicrc.touch()
    with mock.patch.dict(os.environ, KPEX_MAGIC_EXE=sys.executable), \
            mock.patch('kpex.kpex_cli.check_tool_versions', side_effect=after_validation), \
            mock.patch('kpex.kpex_cli.run_magic', side_effect=simulate_magic):
        code, output = run_cli(KpexCLI().main, ['kpex', 'extract', '--pdk', 'sky130A', '--magic',
                                                '--layout', NFET_GDS_PATH, '--magicrc', str(magicrc),
                                                '--magic-mode', 'CC', '--out-dir', str(tmp_path),
                                                '--out-netlist', str(copy)])
    assert saved.read_bytes() == b'earlier result\xff'
    if linked == 'subcell.ext':
        assert code == 0 and copy.is_file(), output
    else:
        assert code == 1 and linked in output, output


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Result File", "FastCap2")
@pytest.mark.parametrize('phase', ['log', 'matrix'])
def test_fastcap_rechecks_outputs_before_and_after_launch(tmp_path: Path, phase: str):
    from argparse import Namespace
    from kpex.common.artifacts import ArtifactError

    args = Namespace(output_dir_path=str(tmp_path), effective_cell_name='cell', fastcap_exe_path=sys.executable)
    saved = tmp_path / 'earlier.pb'
    saved.write_bytes(b'earlier result')
    log = tmp_path / 'cell_FastCap2_Output.txt'
    matrix = tmp_path / 'cell_FastCap2_Result_Matrix_Raw.csv'
    if phase == 'log':
        log.hardlink_to(saved)

    def simulate_fastcap(**kwargs: str):
        assert phase == 'matrix', 'FastCap2 would overwrite its linked log'
        matrix.hardlink_to(saved)

    with mock.patch('kpex.kpex_cli.run_fastcap', side_effect=simulate_fastcap) as launch, \
            pytest.raises(ArtifactError) as failure:
        KpexCLI().run_fastcap_extraction(args, mock.Mock(), 'unused.lst', None)
    assert launch.called == (phase == 'matrix')
    assert str(log if phase == 'log' else matrix) in str(failure.value)
    assert saved.read_bytes() == b'earlier result'


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Result File", "FasterCap")
def test_fastercap_rechecks_matrix_link_created_during_solve(tmp_path: Path):
    from tests.common.saved_fastercap_result import simulated_fastercap

    saved = tmp_path / 'earlier.pb'
    saved.write_bytes(b'earlier result')
    matrix = tmp_path / 'nfet_li1__nfet_li1' / 'nfet_li1_FasterCap_Result_Matrix_Raw.csv'
    # NOTE: resolved before the FasterCap process is substituted, as it can rebuild the LVS database
    lvsdb = lvsdb_fixture_path('sky130A', NFET_GDS_PATH)
    with mock.patch('kpex.kpex_cli.check_tool_versions', return_value=True), simulated_fastercap() as launch:
        process = launch.side_effect

        def link_matrix(*args: Any, **kwargs: Any) -> mock.Mock:
            matrix.hardlink_to(saved)
            return process(*args, **kwargs)

        launch.side_effect = link_matrix
        code, output = run_cli(KpexCLI().main, ['kpex', 'extract', '--pdk', 'sky130A', '--fastercap',
                                                '--lvsdb', lvsdb, '--out-dir', str(tmp_path)])
    assert code == 1, output
    assert launch.called
    assert str(matrix) in ' '.join(output.split()), output
    assert matrix.samefile(saved) and saved.read_bytes() == b'earlier result'


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "FasterCap")
def test_fastercap_extraction_fingerprints_its_inputs_before_reading_them(tmp_path: Path):
    # The saved result records the LVS database and technology that the solver input derives from, as
    # one of the 2.5D engine does: fingerprinted in argument validation, before they are read
    from kpex.common.artifacts import is_sha256_digest, sha256_file

    lvsdb = lvsdb_fixture_path('sky130A', NFET_GDS_PATH)
    recorded = []

    class SolverReached(Exception):
        pass

    def run(cli: KpexCLI, args: Any, **arguments: Any):
        recorded.append(args.extraction_inputs)
        raise SolverReached

    with mock.patch.dict(os.environ, KPEX_FASTERCAP_EXE=sys.executable), identified_fastercap(), \
            mock.patch('kpex.kpex_cli.check_tool_versions', return_value=True), \
            mock.patch.object(KpexCLI, 'run_field_solver_extraction', autospec=True, side_effect=run), \
            pytest.raises(SolverReached):
        run_cli(KpexCLI().main, ['kpex', 'extract', '--pdk', 'sky130A', '--fastercap',
                                 '--lvsdb', lvsdb, '--out-dir', str(tmp_path)])
    inputs, = recorded
    assert (inputs.lvs_database_input.path, inputs.lvs_database_input.sha256) == (lvsdb, sha256_file(Path(lvsdb)))
    assert not inputs.HasField('lvs_database_artifact') and not inputs.HasField('layout')
    # NOTE: KPEX does not know the inputs of the LVS that wrote a given database
    assert not inputs.HasField('lvs_inputs')
    assert inputs.technology.technology_id == 'sky130A'
    assert is_sha256_digest(inputs.technology.resolved_technology_sha256)


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "FasterCap")
def test_fastercap_extraction_from_layout_records_its_lvs(tmp_path: Path):
    # The LVS of the run writes the database that the solver input derives from: the inputs name it and the
    # inputs of that LVS before the backend prepares it, as those of the 2.5D engine do. Without the KLayout
    # executable (CI)
    from kpex.common.artifacts import sha256_file
    from kpex.klayout.lvs_cache import deck_fingerprint

    lvsdb = lvsdb_fixture_path('sky130A', NFET_GDS_PATH)
    executable = tmp_path / 'tools' / 'klayout'
    executable.parent.mkdir()
    executable.touch()
    recorded = []

    class SolverReached(Exception):
        pass

    def run(cli: KpexCLI, args: Any, **arguments: Any):
        recorded.append(args.extraction_inputs)
        raise SolverReached

    def run_lvs(*, lvsdb_path: str, **kwargs: Any):
        shutil.copyfile(lvsdb, lvsdb_path)

    with mock.patch.dict(os.environ, KPEX_FASTERCAP_EXE=sys.executable, KPEX_KLAYOUT_EXE=str(executable)), \
            identified_fastercap(), \
            mock.patch('kpex.kpex_cli.check_tool_versions', return_value=True), \
            mock.patch('kpex.kpex_cli.LVSRunner.run_klayout_lvs', side_effect=run_lvs), \
            mock.patch.object(KpexCLI, 'run_field_solver_extraction', autospec=True, side_effect=run), \
            pytest.raises(SolverReached):
        run_cli(KpexCLI().main, ['kpex', 'extract', '--pdk', 'sky130A', '--fastercap', '--layout', NFET_GDS_PATH,
                                 '--cache-lvs', 'n', '--out-dir', str(tmp_path / 'out')])
    inputs, = recorded
    assert inputs.layout.sha256 == sha256_file(Path(NFET_GDS_PATH))
    assert inputs.HasField('lvs_database_artifact') and not inputs.HasField('lvs_database_input')
    assert inputs.lvs_inputs.deck == deck_fingerprint(PDK.SKY130A.config.pex_lvs_script_path)
    assert inputs.lvs_inputs.layout == inputs.layout


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Result File", "PEX25D")
@pytest.mark.parametrize('name', ['nfet_li1_lvs.log', 'nfet_li1_dummy_schematic.spice', 'nfet_li1.lvsdb.gz',
                                  'file.pex25d.pb', 'scene.pex25d.scene.pb'])
def test_pex25d_preserves_earlier_results_behind_output_links(tmp_path: Path, name: str):
    saved = tmp_path / 'earlier.pb'
    saved.write_bytes(b'earlier result')
    run = tmp_path / 'nfet_li1__nfet_li1'
    run.mkdir()
    path = run / name
    path.hardlink_to(saved)
    options = ['--out-file', str(run / 'file.pex25d.pb'), '--out-scene', str(run / 'scene.pex25d.scene.pb')]
    if name.endswith('.pb'):
        options += ['--lvsdb', lvsdb_fixture_path('sky130A', NFET_GDS_PATH)]
    else:
        options += ['--layout', NFET_GDS_PATH, '--cache-lvs', 'n']
    with mock.patch.dict(os.environ, KPEX_KLAYOUT_EXE=sys.executable), \
            mock.patch('kpex.kpex_cli.check_tool_versions', return_value=True), \
            mock.patch('kpex.kpex_cli.LVSRunner.run_klayout_lvs', side_effect=AssertionError('starts LVS')):
        code, output = run_cli(KpexCLI().main, ['kpex', 'pex25d', '--pdk', 'sky130A',
                                                '--out-dir', str(tmp_path), *options])
    assert saved.read_bytes() == b'earlier result'
    assert code == 1 and str(path) in ' '.join(output.split()), output


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Result File")
@pytest.mark.parametrize('name, target', [('1_outside=(void)_inside=oxide.geo', 'metadata'),
                                          ('diel_oxide.stl', 'metadata'), ('diel_oxide.stl', 'loop'),
                                          ('1_outside=(void)_inside=oxide.geo', 'earlier')])
def test_solver_output_linked_during_export_cannot_truncate_files(tmp_path: Path, name: str, target: str):
    from kpex.fastercap.fastercap_model_generator import FasterCapModelGenerator, HDielKey, Point, Triangle

    run = tmp_path / 'nfet_li1__nfet_li1'
    path = run / 'FasterCap_Input_Files' / f'FasterCap_Input_{name}'
    metadata = run / RESULT_FILE_NAME
    saved = tmp_path / 'earlier.pb'
    saved.write_bytes(b'earlier result')

    def build(*args: Any) -> FasterCapModelGenerator:
        # Enter the real writers with one triangle and a link that appeared after argument validation.
        path.parent.mkdir(exist_ok=True)
        if target == 'earlier':
            path.hardlink_to(saved)
        else:
            path.symlink_to(path.name if target == 'loop' else metadata)
        generator = FasterCapModelGenerator(0.001, 1.0, 0.1, 0.5, {'oxide': 4.0}, [])
        generator.diel_data[HDielKey(None, 'oxide')] = [Triangle(Point(0, 0, 0), Point(1, 0, 0), Point(0, 1, 0))]
        return generator

    with mock.patch.dict(os.environ, KPEX_FASTCAP_EXE=sys.executable), \
            mock.patch('kpex.kpex_cli.check_tool_versions', return_value=True), \
            mock.patch('kpex.fastercap.pex25d_exporter.build_fastercap_model', side_effect=build), \
            mock.patch.object(KpexCLI, 'run_fastcap_extraction', side_effect=AssertionError('solver')):
        code, output = run_cli(KpexCLI().main, ['kpex', 'extract', '--pdk', 'sky130A', '--fastcap',
                                                '--lvsdb', lvsdb_fixture_path('sky130A', NFET_GDS_PATH),
                                                '--out-dir', str(tmp_path)])
    assert code == 1, output
    assert saved.read_bytes() == b'earlier result'
    problem = {'loop': f'Cannot check solver output {path}', 'metadata': f'{path} would overwrite',
               'earlier': f'Unsafe output file {path}'}[target]
    assert problem in ' '.join(output.split())
    assert run_result(run)['exit_code'] == 1


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Result File")
@pytest.mark.parametrize('name, subdir', [('kpex_plain.log', ''), ('kpex.log', 'nested')])
def test_out_result_below_log_is_rejected_and_retry_succeeds(tmp_path: Path, name: str, subdir: str):
    # The preliminary log moves into the run directory. Recreating its old name as a directory breaks
    # the next run even if this one succeeds (#819).
    out_dir = tmp_path / 'out'
    log = out_dir / name
    destination = log / subdir / 'run.json'
    code, output = rc_run_from_lvsdb(NFET_GDS_PATH, out_dir, '--out-result', str(destination))
    assert code == ExitCode.USAGE, output
    assert f'--out-result {destination} would use the file {log} as a directory' in ' '.join(output.split())
    assert not log.exists()
    code, output = rc_run_from_lvsdb(NFET_GDS_PATH, out_dir)
    assert code == 0, output
    assert (out_dir / 'nfet_li1__nfet_li1' / name).is_file()


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Result File")
@pytest.mark.parametrize('name', ['kpex.log', RESULT_FILE_NAME, 'nfet_li1_k25d_pex_result.pb',
                                  'nfet_li1_k25d_pex_connectivity.pb', 'nfet_li1_k25d_pex_geometry.pbi',
                                  'nfet_li1_k25d_pex_geometry.pb.json', 'nfet_li1_k25d_pex_netlist.spice',
                                  'nfet_li1_k25d_pex_netlist_reduced.options.inc', 'nfet_li1_l2n_internal.oas'])
def test_out_result_cannot_create_directories_at_run_files(tmp_path: Path, name: str):
    # The cell and its files are known only after reading the database. A rerun removes both encodings.
    out_dir = tmp_path / 'out'
    reserved = out_dir / 'nfet_li1__nfet_li1' / name
    destination = reserved / 'nested' / 'run.json'
    with mock.patch.object(KpexCLI, 'run_extraction', side_effect=AssertionError('runs')):
        code, output = rc_run_from_lvsdb(NFET_GDS_PATH, out_dir, '--out-result', str(destination),
                                         '--reduce', 'floating', '--netlist-format', 'vacask')
    assert code == 1, output
    assert f'--out-result {destination} would use the file {reserved} as a directory' in ' '.join(output.split())
    assert not reserved.is_dir()


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Result File")
def test_result_cannot_take_parent_of_requested_netlist(tmp_path: Path):
    destination = tmp_path / 'new'
    netlist = destination / 'subdir' / 'output.spice'
    code, output = rc_run_from_lvsdb(NFET_GDS_PATH, tmp_path / 'out', '--out-result', str(destination),
                                     '--out-netlist', str(netlist))
    assert code == ExitCode.USAGE, output
    assert f'--out-result {destination} would overwrite the directory {destination}' in ' '.join(output.split())
    assert not destination.exists()


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Result File")
def test_out_result_below_netlist_outside_output_directory(tmp_path: Path):
    netlist = tmp_path / 'circuit.spice'
    destination = netlist / 'results' / 'run.json'
    code, output = rc_run_from_lvsdb(NFET_GDS_PATH, tmp_path / 'out', '--out-netlist', str(netlist),
                                     '--out-result', str(destination))
    assert code == ExitCode.USAGE, output
    assert f'--out-result {destination} would use the file {netlist} as a directory' in ' '.join(output.split())
    assert not netlist.exists()


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Netlist")
@pytest.mark.parametrize('engine', ['--2.5D', '--magic', '--fastercap', '--fastcap'])
def test_missing_netlist_directory_fails_before_extraction(tmp_path: Path, engine: str):
    destination = tmp_path / 'missing' / 'nested' / 'net.spice'
    code, output = run_to_engine_validation(tmp_path, engine, '--out-netlist', str(destination))
    assert code == ExitCode.USAGE, output
    assert '--out-netlist' in output and str(destination) in ' '.join(output.split())
    assert not destination.parent.exists()


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Netlist")
@pytest.mark.parametrize('option', ['--out-netlist', '--out_spice'])
def test_netlist_can_use_run_directory_created_during_validation(tmp_path: Path, option: str):
    destination = tmp_path / 'nfet_li1__nfet_li1' / 'copy.spice'
    code, output = rc_run_from_lvsdb(NFET_GDS_PATH, tmp_path, option, str(destination))
    assert code == 0, output
    assert spice_netlist_ports(str(destination)) == ['D', 'G', 'S', 'VNB']


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Result File")
@pytest.mark.parametrize('target_exists', [True, False])
def test_out_result_directory_in_linked_run_directory(tmp_path: Path, target_exists: bool):
    # The target lies outside --out-dir. Only a higher ancestor of the result is the linked run directory.
    out_dir, linked = tmp_path / 'out', tmp_path / 'linked'
    out_dir.mkdir()
    if target_exists:
        linked.mkdir()
    (out_dir / 'nfet_li1__nfet_li1').symlink_to(linked, target_is_directory=True)
    geometry = linked / 'nfet_li1_k25d_pex_geometry.pbi'
    code, output = rc_run_from_lvsdb(NFET_GDS_PATH, out_dir, '--out-result', str(geometry / 'nested' / 'run.json'))
    assert code == 1, output
    assert linked.exists() == target_exists
    assert not geometry.exists()
    linked.mkdir(exist_ok=True)
    destination = linked / 'results' / 'nested' / 'run.json'
    code, output = rc_run_from_lvsdb(NFET_GDS_PATH, out_dir, '--out-result', str(destination))
    assert code == 0, output
    assert geometry.is_file()
    assert json.loads(destination.read_text(encoding='utf-8')) == run_result(linked)


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Result File")
def test_out_result_checks_parent_reference_before_run_directory_exists(tmp_path: Path):
    # On POSIX a missing directory followed by '..' is invalid even if the run would create it later (#814).
    out_dir = tmp_path / 'out'
    out_dir.mkdir()
    run_dir = out_dir / 'nfet_li1__nfet_li1'
    destination = run_dir / '..' / 'run.json'
    traversable = destination.parent.is_dir()
    code, output = rc_run_from_lvsdb(NFET_GDS_PATH, out_dir, '--out-result', str(destination))
    if traversable:
        assert code == 0, output
        assert json.loads(destination.read_text(encoding='utf-8')) == run_result(run_dir)
    else:
        assert code == ExitCode.USAGE, output
        assert list(out_dir.iterdir()) == []


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Result File")
def test_outputs_that_alias_each_other_are_a_usage_error(tmp_path):
    # NOTE: --out-result is written first, and then at each stage, over the netlist
    out_result_path = tmp_path / 'run.json'
    netlist_path = tmp_path / 'sub' / '..' / 'run.json'
    code, output = run_cli(KpexCLI().main, ['kpex', 'extract', '--pdk', 'sky130A', '--2.5D',
                                            '--lvsdb', lvsdb_fixture_path('sky130A', NFET_GDS_PATH),
                                            '--out-dir', str(tmp_path / 'out'), '--out-result', str(out_result_path),
                                            '--out-netlist', str(netlist_path)])
    assert code == ExitCode.USAGE, output
    assert f"--out-netlist {netlist_path} would overwrite --out-result {out_result_path}" in ' '.join(output.split())
    assert not out_result_path.exists() and not (tmp_path / 'out').exists()


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Result File")
def test_first_run_output_in_other_case_of_its_result(tmp_path):
    # NOTE: neither exists yet: the file system of the run directory decides whether they are one file (#804)
    out_dir = tmp_path / 'out'
    netlist_path = out_dir / 'nfet_li1__nfet_li1' / 'NFET_LI1_K25D_PEX_RESULT.PB'
    result_path = out_dir / 'nfet_li1__nfet_li1' / 'nfet_li1_k25d_pex_result.pb'
    code, output = run_cli(KpexCLI().main, ['kpex', 'extract', '--pdk', 'sky130A', '--2.5D', '--mode', 'CC',
                                            '--lvsdb', lvsdb_fixture_path('sky130A', NFET_GDS_PATH),
                                            '--out-dir', str(out_dir), '--out-netlist', str(netlist_path)])
    if file_system_identifies(tmp_path, result_path.name, netlist_path.name):
        assert code == 1, output
        assert (f"--out-netlist {netlist_path} would overwrite the 2.5D extraction result {result_path} of the run"
                in ' '.join(output.split()))
        assert not result_path.exists()
    else:
        assert code == 0, output
        read_pex_result(result_path)
        assert netlist_path.is_file()


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Result File")
@pytest.mark.parametrize('out_result_name, netlist_name',
                         [('caf\u00e9.txt', 'cafe\u0301.txt'),
                          ('a' * 195 + 'strasse.txt', 'a' * 195 + 'stra\u00dfe.txt'),
                          ('a' * 195 + 'stra\u00dfe.txt', 'a' * 195 + 'strasse.txt')],
                         ids=['normalization', 'long-case-folding', 'long-case-folding-reversed'])
def test_outputs_by_names_that_the_file_system_may_take_for_one(tmp_path, out_result_name: str, netlist_name: str):
    # NOTE: neither exists yet: the file system decides whether the composed é and e with a combining accent, or ß
    #       and ss, are one file, as on macOS, where the netlist would replace the result file, or two, as on Linux;
    #       also for names of 205 and 206 characters, which a comparison under a prefix took for two (#804)
    out_dir = tmp_path / 'out'
    out_dir.mkdir()
    out_result_path, netlist_path = out_dir / out_result_name, out_dir / netlist_name
    one_file = file_system_identifies(out_dir, out_result_path.name, netlist_path.name)
    code, output = run_cli(KpexCLI().main, ['kpex', 'extract', '--pdk', 'sky130A', '--2.5D', '--mode', 'CC',
                                            '--lvsdb', lvsdb_fixture_path('sky130A', NFET_GDS_PATH),
                                            '--out-dir', str(out_dir), '--out-result', str(out_result_path),
                                            '--out-netlist', str(netlist_path)])
    if one_file is not False:  # NOTE: also where the file system rejects a name, which the run can't write then
        assert code == ExitCode.USAGE, output
        assert (f'--out-netlist {netlist_path} would overwrite --out-result {out_result_path}'
                in ' '.join(output.split()))
        assert list(out_dir.iterdir()) == []
    else:
        assert code == 0, output
        assert json.loads(out_result_path.read_text(encoding='utf-8'))['exit_code'] == 0
        assert netlist_path.read_text(encoding='utf-8').startswith('*')


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Result File")
def test_out_result_through_symbolic_link_and_parent_reference(tmp_path):
    # NOTE: POSIX follows `link` before `..`, unlike os.path.abspath, so the result goes beside `child`, where the
    #       checks find no input, while Windows drops `link\..` from the name first, so it would be the LVS
    #       database beside `link`, which stays either way (#804)
    lvs_database = tmp_path / 'nfet_li1.lvsdb.gz'
    shutil.copyfile(lvsdb_fixture_path('sky130A', NFET_GDS_PATH), lvs_database)
    original = lvs_database.read_bytes()
    (tmp_path / 'dir' / 'child').mkdir(parents=True)
    link = tmp_path / 'link'
    link.symlink_to(tmp_path / 'dir' / 'child', target_is_directory=True)
    (link / '..' / 'probe').touch()
    follows_link = (tmp_path / 'dir' / 'probe').exists()
    out_result_path = link / '..' / lvs_database.name
    code, output = run_cli(KpexCLI().main, ['kpex', 'extract', '--pdk', 'sky130A', '--2.5D', '--mode', 'CC',
                                            '--lvsdb', str(lvs_database), '--out-dir', str(tmp_path / 'out'),
                                            '--out-result', str(out_result_path)])
    assert lvs_database.read_bytes() == original
    if follows_link:
        assert code == 0, output
        assert json.loads((tmp_path / 'dir' / lvs_database.name).read_text(encoding='utf-8'))['exit_code'] == 0
    else:
        assert code == ExitCode.USAGE, output
        assert f'--out-result {out_result_path} would overwrite --lvsdb {lvs_database}' in ' '.join(output.split())


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Result File")
@pytest.mark.parametrize('spelling', ['file/../run.json', 'dangling/../run.json', 'missing/../run.json', 'link/',
                                      'link/.'],
                         ids=['parent-of-file', 'parent-of-link-to-nothing', 'parent-of-missing-directory',
                              'directory-link-with-separator', 'directory-link-with-dot'])
def test_out_result_goes_where_the_os_writes_it(tmp_path, spelling: str):
    # NOTE: POSIX finds no directory for `..` after a file, a symbolic link to nothing or a missing directory, where
    #       os.path.realpath took a step back, and the result file replaced `run.json` beside `file`, or beside the
    #       target of the link, and os.makedirs would create the missing one, where the run may need a file. A
    #       separator or `.` at the end names the directory of the link, which Path drops, so that the result file
    #       replaced the link (#814). Windows drops a name with the `..` after it, and so writes the first three
    oracle, tested = tmp_path / 'oracle', tmp_path / 'tested'
    for root in (oracle, tested):
        (root / 'dir' / 'child').mkdir(parents=True)
        (root / 'link').symlink_to(Path('dir', 'child'), target_is_directory=True)
        (root / 'dangling').symlink_to(Path('dir', 'removed'), target_is_directory=True)
        (root / 'file').touch()
        for earlier in (root / 'run.json', root / 'dir' / 'run.json'):
            earlier.write_text('earlier', encoding='utf-8')
    untouched = file_tree(oracle)
    try:
        with open(os.path.join(oracle, spelling), 'w', encoding='utf-8') as f:
            f.write('written')
    except OSError:
        pass
    written = [path for path, content in file_tree(oracle).items() if untouched.get(path) != content]
    out_result_path = os.path.join(tested, spelling)  # NOTE: as given, with its separator or `.` at the end
    with mock.patch.object(KpexCLI, 'run_kpex_2_5d_engine', side_effect=AssertionError('runs')) \
            if not written else contextlib.nullcontext():
        code, output = run_cli(KpexCLI().main, ['kpex', 'extract', '--pdk', 'sky130A', '--2.5D', '--mode', 'CC',
                                                '--lvsdb', lvsdb_fixture_path('sky130A', NFET_GDS_PATH),
                                                '--out-dir', str(tmp_path / 'out'), '--out-result', out_result_path])
    tree = file_tree(tested)
    if written:
        assert code == 0, output
        assert len(written) == 1 and json.loads(tree.pop(written[0]))['exit_code'] == 0
        untouched.pop(written[0], None)
    else:
        assert code == ExitCode.USAGE, output
        assert f"--out-result {out_result_path!r}: can't write the result file there" in ' '.join(output.split())
    assert tree == untouched


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Result File")
@pytest.mark.skipif(os.name != 'nt', reason='a drive letter that names no drive exists only on Windows')
def test_out_result_on_drive_that_is_not_available_is_a_usage_error(tmp_path):
    # NOTE: the drive is its own parent and doesn't exist: the search for an existing directory ends there, and
    #       the timeout fails a regression rather than hanging
    letter = next(letter for letter in 'ZYXWVUTSRQPONMLKJIHGFED' if not Path(f'{letter}:/').exists())
    out_result_path = Path(f'{letter}:/results/run.json')
    process = run_cli_process('kpex', ['extract', '--pdk', 'sky130A', '--2.5D', '--mode', 'CC',
                                       '--lvsdb', lvsdb_fixture_path('sky130A', NFET_GDS_PATH),
                                       '--out-dir', str(tmp_path / 'out'), '--out-result', str(out_result_path)],
                              timeout=300)
    assert process.returncode == ExitCode.USAGE, process.stderr
    assert (f'--out-result {out_result_path} lies on {letter}:\\, which is not available'
            in ' '.join(process.stderr.split())), process.stderr


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "FasterCap")
def test_output_that_aliases_the_fastercap_result_is_rejected(tmp_path):
    # NOTE: rejected before FasterCap runs (#804)
    destination = tmp_path / 'nfet_li1__nfet_li1' / 'nfet_li1_FasterCap_Result.pb.json'
    with identified_fastercap(), mock.patch('kpex.common.field_solver_run.execute_run_case') as fastercap:
        code, output = run_cli(KpexCLI().main, ['kpex', 'extract', '--pdk', 'sky130A', '--fastercap',
                                                '--lvsdb', lvsdb_fixture_path('sky130A', NFET_GDS_PATH),
                                                '--out-dir', str(tmp_path), '--pex-result-format', 'json',
                                                '--out-netlist', str(destination)])
    fastercap.assert_not_called()
    assert code == 1, output
    assert (f"--out-netlist {destination} would overwrite the FasterCap result {destination} of the run"
            in ' '.join(output.split()))


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "PEX25D")
@pytest.mark.parametrize('option', ['--out-file', '--out-scene'])
def test_pex25d_output_that_aliases_its_lvs_database_is_a_usage_error(option: str, tmp_path):
    # A hard link to a copy of the LVS database, which pex25d would overwrite otherwise
    lvs_database = tmp_path / 'nfet_li1.lvsdb.gz'
    shutil.copyfile(lvsdb_fixture_path('sky130A', NFET_GDS_PATH), lvs_database)
    destination = tmp_path / ('nfet_li1.pex25d' if option == '--out-file' else 'nfet_li1.pex25d.scene.pb')
    os.link(lvs_database, destination)
    original = lvs_database.read_bytes()
    code, output = run_cli(KpexCLI().main, ['kpex', 'pex25d', '--pdk', 'sky130A', '--lvsdb', str(lvs_database),
                                            '--out-dir', str(tmp_path / 'out'), option, str(destination)])
    assert code == ExitCode.USAGE, output
    assert f"{option} {destination} would overwrite --lvsdb {lvs_database}" in ' '.join(output.split())
    assert lvs_database.read_bytes() == original


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "VACASK")
@pytest.mark.parametrize('alias', [True, False], ids=['hard-link', 'distinct'])
def test_vacask_options_file_that_aliases_an_input_is_a_usage_error(tmp_path, alias: bool):
    # NOTE: --out-netlist names the circuit, and beside it its options file, which a hard link can make an input
    lvs_database = tmp_path / 'nfet_li1.lvsdb.gz'
    shutil.copyfile(lvsdb_fixture_path('sky130A', NFET_GDS_PATH), lvs_database)
    circuit_path, options_path = tmp_path / 'circuit.inc', tmp_path / 'circuit.options.inc'
    if alias:
        os.link(lvs_database, options_path)
    original = lvs_database.read_bytes()
    code, output = run_cli(KpexCLI().main, ['kpex', 'extract', '--pdk', 'sky130A', '--2.5D', '--mode', 'CC',
                                            '--lvsdb', str(lvs_database), '--out-dir', str(tmp_path / 'out'),
                                            '--netlist-format', 'vacask', '--out-netlist', str(circuit_path)])
    assert lvs_database.read_bytes() == original
    if alias:
        assert code == ExitCode.USAGE, output
        assert (f"the VACASK options file {options_path} of --out-netlist {circuit_path} would overwrite "
                f"--lvsdb {lvs_database}") in ' '.join(output.split())
        assert not circuit_path.exists()
    else:
        assert code == 0, output
        assert circuit_path.is_file() and options_path.is_file()


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "PEX25D")
@pytest.mark.parametrize('scene', ['-', 'nfet_li1.pex25d.scene.pb'], ids=['standard-output', 'file'])
def test_pex25d_standard_output_takes_one_artifact(tmp_path, scene: str):
    # NOTE: '-' for --out-file and --out-scene: the second would follow the first, which no reader takes apart
    scene_path = scene if scene == '-' else str(tmp_path / scene)
    run = run_cli_process('kpex', ['pex25d', '--pdk', 'sky130A',
                                   '--lvsdb', lvsdb_fixture_path('sky130A', NFET_GDS_PATH),
                                   '--out-dir', str(tmp_path / 'out'), '--out-file', '-', '--out-scene', scene_path],
                          env={'COLUMNS': '300'})
    if scene == '-':
        assert run.returncode == ExitCode.USAGE, run.stderr
        assert '--out-file - and --out-scene - would both write to standard output' in run.stderr, run.stderr
        assert run.stdout == ''
    else:
        assert run.returncode == 0, run.stderr
        assert read_pex25d_text(run.stdout.encode('utf-8'), '<stdout>').conductors, run.stderr
        assert Path(scene_path).is_file()


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Result File", "PEX25D")
def test_result_file_of_pex25d_names_its_outputs(tmp_path):
    pex25d_path = tmp_path / 'nfet_li1.pex25d'
    code, output = run_cli(KpexCLI().main, ['kpex', 'pex25d', '--pdk', 'sky130A',
                                            '--lvsdb', lvsdb_fixture_path('sky130A', NFET_GDS_PATH),
                                            '--out-dir', str(tmp_path), '--out-file', str(pex25d_path)])
    assert code == 0, output
    result = run_result(tmp_path / 'nfet_li1__nfet_li1')
    assert (result['command'], result['engines'], result['stage'], result['exit_code']) == ('pex25d', [], 'done', 0)
    assert [(written['kind'], written['path']) for written in result['files'] if written['kind'] != 'log'] == \
           [('pex25d_file', str(pex25d_path))]


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "FasterCap")
def test_exporter_triangulates_fastercap_input_like_extract_by_default():
    # NOTE: pex25d export and the exporter API used b = 1 (30 degrees), kpex extract b = 0.5: for the same scene,
    #       FasterCap got initial meshes so dense that its automatic refinement stopped without refining
    from kpex.env import Env
    from kpex.fastercap.pex25d_exporter import FasterCapExporterOptions
    args = KpexCLI.parse_args(['extract', '--pdk', 'sky130A', '--fastercap',
                              '--lvsdb', lvsdb_fixture_path('sky130A', NFET_GDS_PATH)], Env.from_os_environ())
    assert FasterCapExporterOptions().delaunay_b == args.delaunay_b


@pytest.mark.parametrize('version,accepted', [('0.30.13', False), ('0.30.14', True), ('0.30.15', True)])
def test_lvsdb_input_checks_python_module_without_needing_executable(version: str, accepted: bool):
    from kpex.env import Env
    from kpex.tool_version_constraints import Tool
    args = KpexCLI.parse_args(['extract', '--pdk', 'sky130A', '--2.5D',
                              '--lvsdb', lvsdb_fixture_path('sky130A', NFET_GDS_PATH)], Env.from_os_environ())
    args.magic_exe_path = '/nonexistent/magic'
    args.klayout_exe_path = '/nonexistent/klayout'
    with mock.patch.object(kdb, '__version__', version), \
            mock.patch.object(Tool, 'detect_version', side_effect=AssertionError('LVSDB needs no executable')), \
            mock.patch('kpex.tool_version_constraints.error') as error:
        if accepted:
            KpexCLI.validate_args(args)
        else:
            with pytest.raises(ArgumentValidationError):
                KpexCLI.validate_args(args)
    messages = [call.args[0] for call in error.call_args_list]
    assert any('KLayout Python module' in message and '0.30.14' in message for message in messages) == (not accepted)


def magic_layout_input(path: Path, out: Path, *options: str) -> Tuple[int, str, Optional[Path]]:
    magicrc = path.parent / 'magicrc'
    magicrc.touch()
    argv = ['kpex', 'extract', '--pdk', 'sky130A', '--magic', '--layout', str(path),
            '--magicrc', str(magicrc), '--out-dir', str(out), *options]
    with mock.patch.dict(os.environ, KPEX_MAGIC_EXE=sys.executable), \
            mock.patch('kpex.kpex_cli.check_tool_versions', return_value=True), \
            mock.patch('kpex.kpex_cli.run_magic') as launch, mock.patch('kpex.kpex_cli.parse_magic_pex_run'):
        code, output = run_cli(KpexCLI().main, argv)
    if not launch.called:
        return code, output, None
    launch.assert_called_once()
    script = Path(launch.call_args.kwargs['script_path']).read_text(encoding='utf-8')
    command, = (line for line in script.splitlines() if line.startswith('gds read '))
    return code, output, Path(command.removeprefix('gds read '))


@pytest.mark.parametrize('extension,mode', [
    ('oas', 'auto'), ('oas.gz', 'auto'), ('oas', 'renamed'), ('oas', 'flatten'),
    ('oas', 'explicit'), ('oas', 'multiple'), ('gds', 'multiple'),
    ('gds', 'auto'), ('gds.gz', 'auto'),
])
def test_magic_checks_the_actual_input_format(tmp_path: Path, extension: str, mode: str):
    # Labels in child cells must reach MAGIC in their original hierarchy. Pre-flattening
    # changes the extracted devices and capacitances and must remain a separate request.
    layout = kdb.Layout()
    layout.read(NFET_IN_SUBCELL_GDS_PATH)
    top = layout.top_cell().name
    options = []
    if mode == 'multiple':
        layout.create_cell('OTHER')
    if mode in ('explicit', 'multiple'):
        options += ['--cell', top]
    if mode == 'flatten':
        options.append('--magic-pre-flatten')
    path = tmp_path / f'input.{extension}'
    layout.write(str(path))
    if mode == 'renamed':
        path = path.rename(tmp_path / 'renamed.gds')
    original = path.read_bytes()
    code, output, actual = magic_layout_input(path, tmp_path / 'out', *options)
    assert code == 0 and actual is not None, output
    assert path.read_bytes() == original
    assert actual.samefile(path) == (extension.startswith('gds') and mode == 'auto')
    with (gzip.open if actual.suffix == '.gz' else open)(actual, 'rb') as stream:
        assert stream.read(4) == b'\x00\x06\x00\x02'
    exported = kdb.Layout()
    exported.read(str(actual))
    assert exported.top_cell().name == top
    if mode == 'flatten':
        assert exported.top_cell().is_leaf()
    else:
        expected = kdb.Layout()
        # Compare with the input as written. OASIS can normalize the source GDS2 representation.
        expected.read(str(path))
        assert kdb.LayoutDiff().compare(expected.cell(top), exported.top_cell(), 0)


@pytest.mark.parametrize('options,problem', [
    ([], 'Could not determine the default top cell'),
    (['--cell', 'missing'], 'Could not find cell missing'),
])
def test_magic_conversion_requires_a_valid_top_cell(tmp_path: Path, options: List[str], problem: str):
    layout = kdb.Layout()
    layout.read(NFET_GDS_PATH)
    layout.create_cell('OTHER')
    source = tmp_path / 'input.oas'
    layout.write(str(source))
    code, output, actual = magic_layout_input(source, tmp_path / 'out', *options)
    assert code == 1 and actual is None, output
    assert problem in ' '.join(output.split())
    assert 'Exporting cell' not in ' '.join(output.split())
    assert not list(tmp_path.rglob('*_exported.gds.gz'))


@pytest.mark.parametrize('collision', ['symlink', 'hardlink', '--out-result', '--out-netlist'])
def test_magic_layout_export_protects_existing_files(tmp_path: Path, collision: str):
    source = tmp_path / 'input.oas'
    layout = kdb.Layout()
    layout.read(NFET_GDS_PATH)
    layout.write(str(source))
    out = tmp_path / 'out'
    exported = out / 'input__nfet_li1' / 'nfet_li1_exported.gds.gz'
    exported.parent.mkdir(parents=True)
    previous = tmp_path / 'saved.pb'
    previous.write_bytes(b'earlier result')
    options = []
    if collision == 'symlink':
        exported.symlink_to(previous)
    elif collision == 'hardlink':
        exported.hardlink_to(previous)
    else:
        options += [collision, str(exported)]
    code, output, actual = magic_layout_input(source, out, *options)
    assert previous.read_bytes() == b'earlier result'
    assert code == 1 and actual is None and str(exported) in ' '.join(output.split()), output
    assert exported.samefile(previous) if not options else not exported.exists()


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Tool Versions", "MAGIC")
@pytest.mark.parametrize('version,mode,prune,accepted', [
    ('8.3.692', None, None, False), ('8.3.693', None, None, True),
    ('8.3.692', 'warn', None, True), ('8.3.692', 'off', None, True),
    # An omitted option preserves the baseline. Explicit zero still needs the
    # command, so test both sides of the introduction revision and overrides.
    ('8.3.697', None, None, True), ('8.3.697', None, '0', False),
    ('8.3.697', None, '0.01', False), ('8.3.698', None, '0', True),
    ('8.3.698', None, '0.01', True), ('8.4.0', None, '0.999', True),
    ('8.3.697', 'warn', '0', True), ('8.3.697', 'off', '0', True),
    (None, None, '0', True),
])
def test_magic_version_check_precedes_extraction(
        version: Optional[str], mode: Optional[str], prune: Optional[str], accepted: bool, tmp_path: Path):
    from packaging.version import Version
    from kpex.tool_version_constraints import Tool

    # Keep parsing and validation real: the CLI must reject an affected
    # installation by default, while explicit warning/off overrides still run.
    executable = tmp_path / 'magic.exe'
    executable.touch()
    magicrc = tmp_path / 'magicrc'
    magicrc.write_text('# test configuration\n', encoding='utf-8')
    argv = ['kpex', 'extract', '--pdk', 'sky130A', '--magic', '--layout', NFET_GDS_PATH,
            '--magicrc', str(magicrc), '--out-dir', str(tmp_path / 'output')]
    if prune is not None:
        argv.extend(['--magic-prune', prune])
    if mode is not None:
        argv.extend(['--tool-version-checks', mode])
    with mock.patch.dict(os.environ, {'KPEX_MAGIC_EXE': str(executable), 'KPEX_KLAYOUT_EXE': '/nonexistent'}), \
            mock.patch.object(kdb, '__version__', '0.30.14'), \
            mock.patch.object(Tool, 'detect_version', autospec=True, return_value=Version(version) if version else None) as detect, \
            mock.patch.object(KpexCLI, 'run_magic_extraction') as extract:
        code, output = run_cli(KpexCLI().main, argv)
    assert code == (0 if accepted else 1), output
    assert extract.call_count == int(accepted), output
    if mode == 'off':
        detect.assert_not_called()
    else:
        detect.assert_called_once_with(Tool.MAGIC, str(executable))
    minimum = '8.3.698' if prune is not None else '8.3.693'
    violation = version is not None and Version(version) < Version(minimum) and mode != 'off'
    assert (f'does not satisfy >= {minimum}' in output) == violation, output
    assert ('requirements stay unchecked' in output) == (version is None), output
    if accepted:
        assert extract.call_args.args[0].magic_prune == (float(prune) if prune is not None else None)


@pytest.mark.parametrize('environment,options,expected', [
    ('ihp-sg13g2', ['--pdk', 'sky130A'], 'sky130A'),
    (None, ['--pdk', 'sky130A'], 'sky130A'),
    ('ihp-sg13g2', [], 'ihp-sg13g2'),
    ('ihp-sg13g2', ['--pdk', 'sky130A', '--magicrc', 'custom.rc'], None),
])
def test_magicrc_follows_selected_pdk(
        tmp_path: Path, environment: Optional[str], options: List[str], expected: Optional[str]):
    from kpex.env import Env

    with mock.patch.dict(os.environ, {'PDK_ROOT': str(tmp_path)}):
        if environment is None:
            os.environ.pop('PDK', None)
        else:
            os.environ['PDK'] = environment
        args = KpexCLI.parse_args(['extract', '--magic', '--layout', NFET_GDS_PATH, *options], Env.from_os_environ())
    if expected is None:
        assert args.magicrc_path == 'custom.rc'
    else:
        assert args.magicrc_path == str(tmp_path / expected / 'libs.tech' / 'magic' / f'{expected}.magicrc')


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Ports")
@pytest.mark.parametrize('mode,reduction', [
    ('CC', 'none'), ('R', 'none'), ('R', 'floating'), ('RC', 'none'), ('RC', 'floating'),
])
@pytest.mark.parametrize('output_format', ['spice', 'vacask'])
def test_schematic_port_order_reaches_exports_and_result_metadata(
        mode: str, reduction: str, output_format: str, tmp_path: Path):
    from tests.common.vacask import read_vacask_subcircuits
    schematic = tmp_path / 'ordered.spice'
    schematic.write_text('.subckt nfet_li1 s G d\n'
                          'XM1 s G d sky130_gnd sky130_fd_pr__nfet_01v8 L=0.15 W=0.65\n'
                          '.ends\n', encoding='utf-8')
    destination = tmp_path / ('export.spice' if output_format == 'spice' else 'export.inc')
    code, output = rc_run_from_lvsdb(
        NFET_GDS_PATH, tmp_path, '--mode', mode, '--schematic', str(schematic),
        '--reduce', reduction, '--netlist-format', output_format, '--out-netlist', str(destination))
    assert code == 0, output
    expected = ['S', 'G', 'D', 'VNB']
    result = run_result(tmp_path / 'nfet_li1__nfet_li1')
    assert result['check_problems'] == []
    exported = [item for item in result['files'] if item['kind'] in ('netlist', 'out_netlist')]
    assert exported
    assert any(item['reduced'] for item in exported) == (reduction != 'none')
    for item in exported:
        if item['format'] == 'spice':
            assert item['ports'] == spice_netlist_ports(item['path']) == expected
        else:
            text = Path(item['path']).read_text(encoding='utf-8')
            assert read_vacask_subcircuits(text)['nfet_li1'].ports == expected


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Ports")
def test_unreadable_schematic_retains_sorted_output_and_existing_check_problem(tmp_path: Path):
    schematic = tmp_path / 'unsupported.spice'
    schematic.write_text('.include models.lib\n', encoding='utf-8')
    destination = tmp_path / 'export.spice'
    code, output = rc_run_from_lvsdb(
        NFET_GDS_PATH, tmp_path, '--schematic', str(schematic), '--check', 'n', '--out-netlist', str(destination))
    assert code == 0, output
    assert "Can't read schematic for names and port order" in output
    assert spice_netlist_ports(str(destination)) == ['D', 'G', 'S', 'VNB']
    assert any("can't read the schematic" in problem
               for problem in run_result(tmp_path / 'nfet_li1__nfet_li1')['check_problems'])
