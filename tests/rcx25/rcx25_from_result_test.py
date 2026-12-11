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
Netlists written again from a saved result of the 2.5D engine (kpex extract --from-result):
byte for byte those of a direct extraction, apart from the date, and only of the inputs and options
the result was extracted with.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
import shutil
from typing import Callable, Dict, List, Optional, Sequence, Tuple
from unittest import mock

import allure
from google.protobuf.descriptor import FieldDescriptor
import pytest

from kpex.common.pex_result import read_pex_result
from kpex.kpex_cli import KpexCLI
from kpex.pex25d.diagnostics import ExitCode
from kpex.rcx25.extraction_result import rcx25_result_summary
from kpex.run_result import NETLIST_KINDS, FileKind
from kpex_protobuf.kpex.r.r_network_pb2 import RNetwork, RNode
from kpex_protobuf.kpex.result.pex_result_pb2 import PEXResult, RCX25ExtractionSettings
from tests.common.cli_runner import run_cli
from tests.common.lvsdb_fixtures import lvsdb_fixture_path
from tests.common.pdk_test_config import PDKName, PDKTestConfig
from tests.common.saved_fastercap_result import save_fastercap_result
from tests.common.saved_pex_result import rewrite_result

pytestmark = [allure.parent_suite('Integration Tests'), allure.tag('CLI', 'PEX', '2.5D')]

DATE_LINE = re.compile(r'\*\*\*\s+Date: ')


@dataclass(frozen=True)
class Design:
    pdk: PDKName
    path_components: Tuple[str, ...]

    @property
    def gds_path(self) -> str:
        return PDKTestConfig(self.pdk).gds_path(*self.path_components)

    @property
    def lvsdb_path(self) -> str:
        return lvsdb_fixture_path(str(self.pdk), self.gds_path)


A21O = Design(PDKName.IHP_SG13G2, ('sg13g2_a21o_1', 'sg13g2_a21o_1.gds.gz'))
A21O_SCHEMATIC = PDKTestConfig(PDKName.IHP_SG13G2).gds_path('sg13g2_a21o_1', 'sg13g2_a21o_1.spice')
NMOS_DIODE = Design(PDKName.IHP_SG13G2, ('test_patterns', 'exclusion_nmos_diode2.gds.gz'))
NFET_BESIDE_CUT = Design(PDKName.SKY130A, ('test_patterns', 'cut_nfet_finger_beside_top.gds.gz'))
NFET = Design(PDKName.SKY130A, ('test_patterns', 'nfet_li1.gds.gz'))


@dataclass(frozen=True)
class Run:
    cli: KpexCLI
    code: int
    output: str

    @property
    def result_path(self) -> Path:
        return Path(self.cli.rcx25_result_path)

    def written(self) -> Dict[Tuple[FileKind, str], str]:
        """
        :return: the netlists, by kind and name
        """
        return {(written.kind, os.path.basename(written.path)): written.path
                for written in self.cli.run_result.files if written.kind in (*NETLIST_KINDS, FileKind.NETLIST_CSV)}


def extract(out_dir: Path, design: Design, *arguments: str, lvsdb_path: Optional[str] = None) -> Run:
    """
    :param lvsdb_path: else that of the design
    """
    cli = KpexCLI()
    code, output = run_cli(cli.main, ['kpex', 'extract', '--pdk', str(design.pdk), '--2.5D',
                                      '--lvsdb', lvsdb_path or design.lvsdb_path, '--out-dir', str(out_dir),
                                      *arguments])
    return Run(cli, code, output)


def extract_again(out_dir: Path, design: Design, result_path: Path, *arguments: str,
                  lvsdb_path: Optional[str] = None) -> Run:
    """
    Writes the netlists of a saved result, failing if it extracts
    """
    with mock.patch('kpex.kpex_cli.RCX25Extractor', side_effect=AssertionError('extracts')), \
            mock.patch.object(KpexCLI, 'create_lvsdb', side_effect=AssertionError('runs LVS')):
        return extract(out_dir, design, *arguments, '--from-result', str(result_path), lvsdb_path=lvsdb_path)


@pytest.mark.parametrize('input_option', ['--lvsdb', '--gds', '--schematic'])
def test_changed_input_cannot_be_attributed_to_extracted_values(tmp_path: Path, input_option: str):
    source = {'--lvsdb': A21O.lvsdb_path, '--gds': A21O.gds_path, '--schematic': A21O_SCHEMATIC}[input_option]
    changed = tmp_path / Path(source).name
    shutil.copyfile(source, changed)
    lvsdb_path = str(changed) if input_option == '--lvsdb' else A21O.lvsdb_path
    options = [] if input_option == '--lvsdb' else [input_option, str(changed)]
    save_result = KpexCLI.save_kpex_2_5d_result

    def replace_before_save(*args, **kwargs):
        changed.write_bytes(b'changed after extraction')
        return save_result(*args, **kwargs)

    with mock.patch.object(KpexCLI, 'save_kpex_2_5d_result', replace_before_save):
        run = extract(tmp_path / 'output', A21O, '--mode', 'RC', *options, lvsdb_path=lvsdb_path)

    assert run.code == ExitCode.DIAGNOSTIC_ERRORS, run.output
    assert changed.name in run.output and 'changed' in run.output, run.output
    assert not run.written() and not any(f.kind == FileKind.PEX_RESULT for f in run.cli.run_result.files)


def test_changed_companion_database_cannot_be_attributed_to_extracted_values(tmp_path: Path, monkeypatch):
    executable = tmp_path / 'klayout'
    executable.touch()
    monkeypatch.setenv('KPEX_KLAYOUT_EXE', str(executable))
    save_result = KpexCLI.save_kpex_2_5d_result

    def run_lvs(*, lvsdb_path: str, **kwargs):
        shutil.copyfile(NFET.lvsdb_path, lvsdb_path)

    def replace_before_save(cli, args, *rest, **kwargs):
        Path(cli.run_lvs_database_path(args)).write_bytes(b'changed companion')
        return save_result(cli, args, *rest, **kwargs)

    cli = KpexCLI()
    with mock.patch('kpex.kpex_cli.LVSRunner.run_klayout_lvs', side_effect=run_lvs), \
            mock.patch.object(KpexCLI, 'save_kpex_2_5d_result', replace_before_save):
        code, output = run_cli(cli.main, ['kpex', 'extract', '--pdk', 'sky130A', '--gds', NFET.gds_path,
                                         '--2.5D', '--mode', 'RC', '--tool-version-checks', 'off',
                                         '--cache-lvs', 'n', '--out-dir', str(tmp_path / 'output')])
    assert code == ExitCode.DIAGNOSTIC_ERRORS, output
    assert 'nfet_li1.lvsdb.gz' in output and 'changed' in output, output
    assert not Run(cli, code, output).written() and not any(f.kind == FileKind.PEX_RESULT for f in cli.run_result.files)


def test_replay_rechecks_the_supplied_database_after_preparing_the_netlist(tmp_path: Path, nfet_result: Path):
    relocated = tmp_path / 'relocated.lvsdb.gz'
    shutil.copyfile(NFET.lvsdb_path, relocated)
    rewrite = KpexCLI.rewrite_kpex_2_5d_netlists

    def replace_before_write(*args, **kwargs):
        relocated.write_bytes(b'changed during replay')
        return rewrite(*args, **kwargs)

    with mock.patch.object(KpexCLI, 'rewrite_kpex_2_5d_netlists', replace_before_write):
        run = extract_again(tmp_path / 'again', NFET, nfet_result, '--mode', 'RC', lvsdb_path=str(relocated))
    assert run.code == ExitCode.DIAGNOSTIC_ERRORS, run.output
    assert relocated.name in run.output and 'changed' in run.output, run.output
    assert not run.written()


def text_without_date(path: str) -> str:
    with open(path, encoding='utf-8') as f:
        return ''.join(line for line in f if not DATE_LINE.match(line))


def assert_same_netlists(direct: Run, again: Run):
    assert direct.code == 0, direct.output
    assert again.code == 0, again.output
    written, written_again = direct.written(), again.written()
    assert written and written.keys() == written_again.keys()
    for key, path in written.items():
        assert text_without_date(written_again[key]) == text_without_date(path), key
    assert [(f.kind, f.netlist_format, f.reduced, f.ports) for f in again.cli.run_result.files
            if f.kind in NETLIST_KINDS] == [(f.kind, f.netlist_format, f.reduced, f.ports)
                                            for f in direct.cli.run_result.files if f.kind in NETLIST_KINDS]
    for attribute in ('devices', 'halo_um', 'check_problems'):
        assert getattr(again.cli.run_result, attribute) == getattr(direct.cli.run_result, attribute), attribute


@pytest.fixture(scope='module')
def plain_extraction(tmp_path_factory: pytest.TempPathFactory) -> Callable[..., Run]:
    """
    One extraction of each design and extraction options, with the default netlist options,
    whose saved result the tests write the netlists of again
    """
    runs: Dict[Tuple[Design, Tuple[str, ...]], Run] = {}

    def extraction(design: Design, *arguments: str) -> Run:
        key = (design, arguments)
        if key not in runs:
            runs[key] = extract(tmp_path_factory.mktemp('plain'), design, *arguments)
            assert runs[key].code == 0, runs[key].output
        return runs[key]

    return extraction


# NOTE: the options the result depends on, and those of the netlists only, which may differ when written again
@pytest.mark.parametrize('design,extraction_arguments,netlist_arguments', [
    # names and port order of the schematic, in every netlist format
    (A21O, ('--mode', 'RC', '--schematic', A21O_SCHEMATIC), ()),
    (A21O, ('--mode', 'RC', '--schematic', A21O_SCHEMATIC), ('--netlist-format', 'vacask')),
    (A21O, ('--mode', 'RC', '--schematic', A21O_SCHEMATIC), ('--netlist-format', 'dspf')),
    # the reductions, of the SPICE and the DSPF netlist
    (A21O, ('--mode', 'RC', '--schematic', A21O_SCHEMATIC), ('--reduce', 'floating')),
    (A21O, ('--mode', 'RC', '--schematic', A21O_SCHEMATIC), ('--reduce', 'ticer', '--netlist-format', 'dspf')),
    # without capacitances, and without resistor networks, with the coupling kept or grounded
    (A21O, ('--mode', 'R'), ()),
    (A21O, ('--mode', 'CC'), ()),
    (A21O, ('--mode', 'CC'), ('--coupling', 'grounded')),
    (A21O, ('--mode', 'C'), ()),
    # ports at an exclusion marker, of the terminals of a device within it
    (NMOS_DIODE, ('--mode', 'RC', '--gds', NMOS_DIODE.gds_path, '--exclusion-markers', 'ports'), ()),
    # a device that a cut removes, left to its model
    (NFET_BESIDE_CUT, ('--mode', 'R', '--blackbox', 'y', '--gds', NFET_BESIDE_CUT.gds_path, '--cut', 'block=X'), ()),
], ids=lambda value: ' '.join(value) if isinstance(value, tuple) else None)
def test_netlists_written_again_are_those_of_the_extraction(tmp_path: Path, plain_extraction: Callable[..., Run],
                                                             design: Design, extraction_arguments: Sequence[str],
                                                             netlist_arguments: Sequence[str]):
    plain = plain_extraction(design, *extraction_arguments)
    direct = extract(tmp_path / 'direct', design, *extraction_arguments, *netlist_arguments) \
        if netlist_arguments else plain
    again = extract_again(tmp_path / 'again', design, plain.result_path, *extraction_arguments, *netlist_arguments)
    assert_same_netlists(direct, again)
    # NOTE: the netlist options leave the result unchanged, but for the node IDs, which differ from run to run
    saved, saved_plain = read_pex_result(direct.result_path), read_pex_result(plain.result_path)
    assert rcx25_result_summary(saved) == rcx25_result_summary(saved_plain)
    assert saved.top_cell_extraction_result.rcx25_extraction == saved_plain.top_cell_extraction_result.rcx25_extraction
    assert saved.inputs == saved_plain.inputs


def test_result_as_json_writes_the_same_netlists(tmp_path: Path, plain_extraction: Callable[..., Run]):
    plain = plain_extraction(NFET, '--mode', 'RC')
    direct = extract(tmp_path / 'direct', NFET, '--mode', 'RC', '--pex-result-format', 'json')
    assert direct.result_path.name == 'nfet_li1_k25d_pex_result.pb.json'
    again = extract_again(tmp_path / 'again', NFET, direct.result_path, '--mode', 'RC')
    assert_same_netlists(plain, again)


def test_result_of_the_lvs_of_its_run_reads_its_lvs_database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # The GDS mode: the result refers to the LVS database that the LVS of its run wrote, next to it.
    # Written again into the run directory, the result and that database stay as they are.
    # Without LVS, the netlists are written again without the KLayout executable (as in CI)
    executable = tmp_path / 'tools' / 'klayout'
    executable.parent.mkdir()
    executable.touch()
    monkeypatch.setenv('KPEX_KLAYOUT_EXE', str(executable))
    cli = KpexCLI()

    def run_lvs(*, lvsdb_path: str, **kwargs):
        shutil.copyfile(NFET.lvsdb_path, lvsdb_path)

    arguments = ['kpex', 'extract', '--pdk', 'sky130A', '--2.5D', '--mode', 'RC', '--gds', NFET.gds_path,
                 '--cache-lvs', 'n', '--out-dir', str(tmp_path / 'output')]
    with mock.patch('kpex.kpex_cli.LVSRunner.run_klayout_lvs', side_effect=run_lvs):
        code, output = run_cli(cli.main, [*arguments, '--tool-version-checks', 'off'])
    direct = Run(cli, code, output)
    assert code == 0, output
    lvs_database = direct.result_path.parent / 'nfet_li1.lvsdb.gz'
    saved = direct.result_path.read_bytes(), lvs_database.read_bytes()
    written = {key: text_without_date(path) for key, path in direct.written().items()}

    monkeypatch.setenv('KPEX_KLAYOUT_EXE', '/nonexistent')
    again_cli = KpexCLI()
    with mock.patch('kpex.kpex_cli.RCX25Extractor', side_effect=AssertionError('extracts')), \
            mock.patch.object(KpexCLI, 'create_lvsdb', side_effect=AssertionError('runs LVS')):
        code, output = run_cli(again_cli.main, [*arguments, '--from-result', str(direct.result_path)])
    again = Run(again_cli, code, output)
    assert code == 0, output
    assert {key: text_without_date(path) for key, path in again.written().items()} == written
    assert (direct.result_path.read_bytes(), lvs_database.read_bytes()) == saved
    assert again_cli.run_result.inputs['pex_result'] == str(direct.result_path)

    # Its LVS database is an artifact of the result, not an input: --lvsdb, even with that database, is another run
    output = rejected(tmp_path, direct.result_path, '--mode', 'RC', '--gds', NFET.gds_path,
                      lvsdb_path=str(lvs_database))
    assert f'--lvsdb {lvs_database}: the result was extracted without --lvsdb' in output, output


# -------------------------------------------------------------------------------------------------------------------
# Rejected before the layout or the LVS database is read


@pytest.fixture(scope='module')
def nfet_result(plain_extraction: Callable[..., Run]) -> Path:
    return plain_extraction(NFET, '--mode', 'RC').result_path


@pytest.mark.parametrize('arguments,name,message', [
    ((), 'nfet_li1_k25d_pex_result.pb', '--from-result writes the netlists of a saved result of the 2.5D engine, '
                                        'it needs --2.5D'),
    (('--2.5D', '--magic'), 'nfet_li1_k25d_pex_result.pb',
     '--from-result writes netlists without extracting, not with --magic'),
    (('--2.5D', '--fastercap', '--fastcap'), 'nfet_li1_k25d_pex_result.pb', 'not with --fastercap, --fastcap'),
    (('--2.5D', '--report-caps', 'y'), 'nfet_li1_k25d_pex_result.pb', 'not with --report-caps'),
    (('--2.5D', '--check-device-caps'), 'nfet_li1_k25d_pex_result.pb', 'not with --check-device-caps'),
    (('--2.5D',), 'nfet_li1_k25d_pex_result.json', 'valid are: .pb (pb), .pb.json (json)'),
])
def test_options_that_extract_are_a_usage_error(tmp_path: Path, arguments: Sequence[str], name: str, message: str):
    # NOTE: no result exists, as none is read
    code, output = run_cli(KpexCLI().main, ['kpex', 'extract', '--pdk', 'sky130A', '--lvsdb', NFET.lvsdb_path,
                                            '--out-dir', str(tmp_path), *arguments,
                                            '--from-result', str(tmp_path / name)])
    assert code == ExitCode.USAGE, output
    assert message in ' '.join(output.split()), output
    assert not (tmp_path / name).exists()


@pytest.mark.parametrize('option', ['--out-result', '--out-netlist', '--out_spice'])
@pytest.mark.parametrize('alias', [False, True], ids=['same-path', 'hard-link'])
def test_replay_preserves_input_when_output_aliases_it(tmp_path: Path, nfet_result: Path, option: str, alias: bool):
    source = tmp_path / 'saved.pb'
    original = nfet_result.read_bytes()
    source.write_bytes(original)
    destination = tmp_path / 'other' if alias else source
    if alias:
        os.link(source, destination)
    run = extract_again(tmp_path / 'output', NFET, source, '--mode', 'RC', option, str(destination))
    assert run.code == ExitCode.USAGE, run.output
    assert option in run.output and '--from-result' in run.output
    assert source.read_bytes() == destination.read_bytes() == original


def test_other_arguments_are_checked_before_the_result_is_read(tmp_path: Path):
    # Reading the result and hashing the inputs takes long for a large layout: an error that the arguments
    # alone show comes first, and alone
    result_path = tmp_path / 'nfet_li1_k25d_pex_result.pb'
    with mock.patch('kpex.kpex_cli.read_pex_result', side_effect=AssertionError('reads the result')):
        run = extract_again(tmp_path / 'again', NFET, result_path, '--mode', 'RC', '--cut-keep-net', 'D')
    output = ' '.join(run.output.split())
    assert run.code == 1, output
    assert '--cut-keep-net D needs --cut' in output and 'reads the result' not in output, output


def rejected(tmp_path: Path, result_path: Path, *arguments: str, design: Design = NFET,
             lvsdb_path: Optional[str] = None) -> str:
    """
    :return: the output of writing the netlists of the result again, which validation rejects before reading
             the LVS database
    """
    with mock.patch('kpex.kpex_cli.kdb.LayoutVsSchematic',
                    **{'return_value.read.side_effect': AssertionError('reads the LVS database')}):
        run = extract_again(tmp_path / 'again', design, result_path, *arguments, lvsdb_path=lvsdb_path)
    assert run.code == 1, run.output
    assert not run.written(), run.output
    return ' '.join(run.output.split())


@pytest.mark.parametrize('arguments,messages', [
    (('--mode', 'CC'), ['--mode: the result was extracted with RC, this run has CC']),
    (('--mode', 'RC', '--halo', '3'), ['--halo: the result was extracted with 8 µm, this run has 3 µm']),
    (('--mode', 'RC', '--scale', 'n', '--blackbox', 'y'),
     ['--blackbox: the result was extracted with n, this run has y',
      '--scale: the result was extracted with y, this run has n']),
    (('--mode', 'RC', '--diel', 'none'), ['--diel: the result was extracted with all, this run has none']),
    (('--mode', 'RC', '--exclude-net', 'D'), ['--exclude-net: the result was extracted with none, this run has D']),
    (('--mode', 'RC', '--gds', NFET.gds_path), [f'--gds {NFET.gds_path}: the result was extracted without --gds']),
    (('--mode', 'RC', '--schematic', A21O_SCHEMATIC),
     [f'--schematic {A21O_SCHEMATIC}: the result was extracted without --schematic']),
])
def test_other_options_and_inputs_are_rejected_listing_each(tmp_path: Path, nfet_result: Path,
                                                             arguments: Sequence[str], messages: List[str]):
    output = rejected(tmp_path, nfet_result, *arguments)
    for message in messages:
        assert message in output, output


def test_other_lvs_database_is_rejected(tmp_path: Path, nfet_result: Path):
    other = tmp_path / 'nfet_li1.lvsdb.gz'
    other.write_bytes(Path(NFET.lvsdb_path).read_bytes() + b'\0')
    output = rejected(tmp_path, nfet_result, '--mode', 'RC', lvsdb_path=str(other))
    assert f'--lvsdb {other}: the result was extracted from another LVS database' in output, output


def test_unreadable_input_is_rejected(tmp_path: Path, nfet_result: Path):
    # NOTE: as a file without read permission, which os.path.isfile still finds, also on Windows
    with mock.patch('kpex.kpex_cli.file_fingerprint', side_effect=PermissionError(13, 'Permission denied')):
        output = rejected(tmp_path, nfet_result, '--mode', 'RC')
    assert f"--lvsdb {NFET.lvsdb_path}: can't be read: [Errno 13] Permission denied" in output, output


def test_input_left_out_is_rejected(tmp_path: Path, plain_extraction: Callable[..., Run]):
    result_path = plain_extraction(A21O, '--mode', 'R', '--schematic', A21O_SCHEMATIC).result_path
    output = rejected(tmp_path, result_path, '--mode', 'R', design=A21O)
    assert f'the result was extracted with --schematic {os.path.abspath(A21O_SCHEMATIC)}, give it' in output, output


def test_other_technology_is_rejected(tmp_path: Path, nfet_result: Path):
    copy = saved_copy(tmp_path, nfet_result,
                      lambda result: setattr(result.inputs.technology, 'resolved_technology_sha256', '0' * 64))
    output = rejected(tmp_path, copy, '--mode', 'RC')
    assert f'the result was extracted with the technology' in output and '(SHA256 ' + '0' * 64 in output, output


@pytest.mark.parametrize('name,message', [
    ('missing_k25d_pex_result.pb', 'missing_k25d_pex_result.pb'),
])
def test_unreadable_result_is_rejected(tmp_path: Path, name: str, message: str):
    output = rejected(tmp_path, tmp_path / name, '--mode', 'RC')
    assert message in output, output


def test_result_of_a_field_solver_is_rejected(tmp_path: Path):
    saved = save_fastercap_result(tmp_path / 'run', [[2e-15, -1e-15], [-1e-15, 2e-15]])
    output = rejected(tmp_path, saved.path, '--mode', 'RC')
    assert 'the result is of a field solver, not of the 2.5D engine' in output, output


def test_lvs_database_left_out_is_rejected(tmp_path: Path, nfet_result: Path):
    # A result of --lvsdb has no LVS database next to it: without --lvsdb, the run would have to run LVS
    with mock.patch('kpex.kpex_cli.RCX25Extractor', side_effect=AssertionError('extracts')), \
            mock.patch.object(KpexCLI, 'create_lvsdb', side_effect=AssertionError('runs LVS')):
        code, output = run_cli(KpexCLI().main, ['kpex', 'extract', '--pdk', 'sky130A', '--2.5D', '--mode', 'RC',
                                                '--gds', NFET.gds_path, '--out-dir', str(tmp_path / 'again'),
                                                '--from-result', str(nfet_result)])
    output = ' '.join(output.split())
    assert code == 1, output
    assert f'the result was extracted from the LVS database {NFET.lvsdb_path}, give it with --lvsdb' in output, \
        output


@pytest.mark.parametrize('layout', [(), ('--gds', NFET.gds_path)], ids=['lvsdb', 'gds-and-lvsdb'])
def test_other_cell_is_rejected_before_the_layout_is_read(tmp_path: Path, nfet_result: Path, layout: Tuple[str, ...]):
    output = rejected(tmp_path, nfet_result, '--mode', 'RC', *layout, '--cell', 'other')
    assert '--cell other: the result is of the cell nfet_li1' in output, output
    assert 'Could not find cell other' not in output, output


@pytest.mark.parametrize('field', list(RCX25ExtractionSettings.DESCRIPTOR.fields), ids=lambda field: field.name)
def test_each_saved_setting_names_its_option(field: FieldDescriptor):
    # A difference of any setting is reported by its option: a setting or a value added to the schema needs one.
    # The unspecified value of an enum is no setting of an extraction
    option, shown = KpexCLI.saved_setting_option(field.name)
    assert option.startswith('--'), option
    values = [value.number for value in field.enum_type.values if value.number != 0] if field.enum_type \
        else [getattr(RCX25ExtractionSettings(), field.name)]
    for value in values:
        assert isinstance(shown(value), str), value


# -------------------------------------------------------------------------------------------------------------------
# Rejected after the LVS netlist is prepared again, which the result is of: a stale result


def saved_copy(tmp_path: Path, result_path: Path, change: Callable[[PEXResult], None]) -> Path:
    """
    :return: a copy of the result, changed, without its LVS database (the run gives it with --lvsdb)
    """
    copy = tmp_path / 'saved' / result_path.name
    copy.parent.mkdir()
    shutil.copyfile(result_path, copy)
    rewrite_result(copy, change)
    return copy


def _network(result: PEXResult, net_name: str) -> RNetwork:
    return next(network for network in result.top_cell_extraction_result.r_result.networks
                if network.net_name == net_name)


def _renamed_net(result: PEXResult, net_name: str, new_name: str):
    """
    As a result of an LVS netlist that names the net otherwise
    """
    network = _network(result, net_name)
    network.net_name = new_name
    for node in network.nodes:
        node.net_name = new_name
    for capacitance in result.top_cell_extraction_result.c_result.analytical_result.capacitances:
        for reference in (capacitance.node_a, capacitance.node_b):
            if reference.net_name == net_name:
                reference.net_name = new_name


def _capacitance_on_net(result: PEXResult, net_name: str):
    node = result.top_cell_extraction_result.c_result.analytical_result.capacitances[0].node_a
    node.net_name = net_name
    node.ClearField('node_id')  # NOTE: a node of a network on that net would be another contract violation


def _terminal_node(result: PEXResult) -> RNode:
    return next(node for node in _network(result, 'D').nodes if node.HasField('device_terminal'))


@pytest.mark.parametrize('change,message', [
    (lambda node: node.ClearField('device_terminal'), 'missing device terminal'),
    (lambda node: setattr(node, 'node_kind', RNode.KIND_UNSPECIFIED), 'unsupported node kind'),
    (lambda node: setattr(node, 'node_kind', 999), 'unsupported node kind'),
    (lambda node: setattr(node, 'node_kind', RNode.KIND_WIRE_JUNCTION), 'inconsistent node parameters'),
])
def test_invalid_terminal_cannot_bypass_extracted_resistance(tmp_path: Path, nfet_result: Path,
                                                             change: Callable[[RNode], None], message: str):
    # Losing a terminal silently reconnects the transistor to its external net instead of its RC node.
    path = saved_copy(tmp_path, nfet_result, lambda result: change(_terminal_node(result)))
    assert message in rejected(tmp_path, path, '--mode', 'RC')


@pytest.mark.parametrize('change,message', [
    (lambda result: _renamed_net(result, 'D', 'GHOST'), 'the LVS netlist has no net GHOST of a resistor network'),
    (lambda result: _capacitance_on_net(result, 'GHOST'), 'the LVS netlist has no net GHOST of a capacitance'),
    (lambda result: setattr(_terminal_node(result).device_terminal, 'device_id', 99),
     'the device 99 of the LVS netlist has no terminal'),
    (lambda result: setattr(_terminal_node(result).device_terminal, 'terminal_id', 1),
     'of the LVS netlist has no terminal'),
    (lambda result: result.top_cell_extraction_result.rcx25_extraction.exclusion_outcome.removed_device_ids
     .append(99), 'the LVS netlist has no device 99 that the exclusions removed'),
    (lambda result: setattr(result.top_cell_extraction_result.c_result.analytical_result, 'substrate_net_name',
                            'VSUBS'), 'the result has its capacitances to VSUBS'),
])
def test_stale_result_writes_no_netlist(tmp_path: Path, nfet_result: Path, change: Callable[[PEXResult], None],
                                        message: str):
    copy = saved_copy(tmp_path, nfet_result, change)
    run = extract_again(tmp_path / 'again', NFET, copy, '--mode', 'RC')
    output = ' '.join(run.output.split())
    assert run.code == ExitCode.DIAGNOSTIC_ERRORS, output
    assert message in output and 'the result is stale' in output, output
    assert not run.written(), output


def test_result_of_another_cell_is_rejected(tmp_path: Path, nfet_result: Path):
    copy = saved_copy(tmp_path, nfet_result,
                      lambda result: setattr(result.top_cell_extraction_result, 'cell_name', 'other'))
    run = extract_again(tmp_path / 'again', NFET, copy, '--mode', 'RC')
    assert run.code == 1, run.output
    assert 'the result is of the cell other, not of nfet_li1' in ' '.join(run.output.split()), run.output
