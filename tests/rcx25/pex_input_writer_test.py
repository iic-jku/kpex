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

"""CLI preparation, publication and file safety of self-contained analytical inputs."""

from __future__ import annotations

from copy import deepcopy
import gzip
from pathlib import Path
import shutil
from typing import Any, Tuple
from unittest import mock

import allure
import klayout.db as kdb
import pytest

from kpex.common import pex_input
from kpex.common.artifacts import ArtifactError, ProtobufEncoding, sha256_file
from kpex.common.extraction_geometry import InMemoryExtractionGeometry
from kpex.common.pex_input import connectivity_sha256, pex_input_technology, read_pex_input
from kpex.common.pex_result import read_pex_result
from kpex.klayout.lvs_cache import deck_fingerprint
from kpex.klayout.lvsdb_extractor import KLayoutExtractionContext
from kpex.kpex_cli import KpexCLI
from kpex.pdk_config import PDK
from kpex.pex25d.diagnostics import ExitCode
from kpex.rcx25._capacitance_inputs import prepare_extraction
from kpex.rcx25.extractor import RCX25Extractor
from kpex.run_result import FileKind
from kpex.tech_identity import message_sha256
from kpex_protobuf.kpex.request.pex_input_pb2 import PEXInput
from kpex_protobuf.kpex.result.pex_result_pb2 import RCX25ExtractionSettings as Settings
from tests.common.cli_runner import run_cli
from tests.common.numeric_assertions import approx
from tests.common.pdk_test_config import PDKName
from tests.common.pex_input_test import prepared
from tests.rcx25.rcx25_from_result_test import (Design, NFET, extract, extract_again_with_its_lvs,
                                               extract_with_its_lvs)


pytestmark = [allure.parent_suite('Integration Tests'), allure.tag('CLI', 'PEX', '2.5D')]


PLATES = Design(PDKName.SKY130A, ('test_patterns', 'overlap_plates_100um_x_100um_li1_m1.gds.gz'))


def extractor_from_input(message: PEXInput) -> RCX25Extractor:
    return prepare_extraction(
        message.connectivity, InMemoryExtractionGeometry(message.extraction_geometry), pex_input_technology(message),
        message.technology_selection, message.settings, snapshot_sha256=connectivity_sha256(message.connectivity))


def test_extractor_rejects_geometry_of_another_snapshot(prepared: PEXInput):
    # The same net IDs can refer to a different circuit after the components have been validated separately.
    prepared.connectivity.circuits[0].name = 'OTHER'
    with pytest.raises(ArtifactError, match='another connectivity snapshot'):
        extractor_from_input(prepared)


@pytest.mark.parametrize('snapshot_version,geometry_version', [('0.0.1', '0.0.2'), ('', '')])
def test_extractor_requires_matching_nonempty_producer_versions(
        prepared: PEXInput, snapshot_version: str, geometry_version: str):
    prepared.connectivity.kpex_version = snapshot_version
    prepared.extraction_geometry.kpex_version = geometry_version
    prepared.extraction_geometry.connectivity_snapshot_sha256 = connectivity_sha256(prepared.connectivity)
    with pytest.raises(ArtifactError, match='producer versions'):
        extractor_from_input(prepared)


def test_extractor_rejects_black_box_settings_for_white_box_geometry(prepared: PEXInput):
    prepared.settings.blackbox_devices = True
    with pytest.raises(ArtifactError, match='disagree on device modeling'):
        extractor_from_input(prepared)


def test_extractor_reports_invalid_side_halo_as_input_error(prepared: PEXInput):
    prepared.settings.side_halo_um = 0
    with pytest.raises(ArtifactError, match='Side halo must be finite and > 0') as raised:
        extractor_from_input(prepared)
    assert isinstance(raised.value.__cause__, ValueError)


@pytest.mark.parametrize('mode', [Settings.MODE_UNSPECIFIED, 99])
def test_extractor_rejects_unsupported_mode(prepared: PEXInput, mode: int):
    prepared.settings.mode = mode
    with pytest.raises(ArtifactError, match=f'Unsupported extraction mode {mode}'):
        extractor_from_input(prepared)


def test_restored_coefficients_give_same_live_and_saved_capacitances(tmp_path: Path):
    run_engine = KpexCLI.run_kpex_2_5d_engine

    def restore_before_extraction(cli: KpexCLI, **arguments: Any):
        selected = arguments['tech_info']
        table = selected.tech.process_parasitics.capacitance
        original = deepcopy(table)
        for row in table.overlaps:
            row.capacitance *= 2
        # A lookup during a trial must not keep the trial coefficients after restoring the table.
        _ = selected.overlap_cap_by_layer_names
        table.CopyFrom(original)
        assert message_sha256(selected.tech) == selected.selection.resolved_technology_sha256
        run_engine(cli, **arguments)

    saved = tmp_path / 'input.pb'
    with mock.patch.object(KpexCLI, 'run_kpex_2_5d_engine', restore_before_extraction):
        live = extract(tmp_path, PLATES, '--mode', 'C', '--out-pex-input', str(saved))
    assert live.code == 0, live.output
    message = read_pex_input(saved)
    assert read_pex_result(live.result_path).inputs.technology == message.technology_selection
    assert message.settings.side_halo_um == message.technology.process_parasitics.side_halo
    pairs = extractor_from_input(message).extract().summarize().capacitances
    assert len(pairs) == 3
    assert live.cli.rcx25_extraction_results.summarize().capacitances == approx(pairs)


def test_prepare_only_rejects_unmapped_layout_before_publication(tmp_path: Path):
    # Both conductors have shapes but neither is mapped by this technology.
    args = ('--pdk', str(PDKName.GF180MCUD), '--mode', 'C')
    live = extract(tmp_path / 'live', PLATES, *args)
    assert live.code == 1 and 'No extracted layers found' in live.output, live.output
    saved = tmp_path / 'input.pb'
    prep = extract(tmp_path / 'prepare', PLATES, *args, '--prepare-only', '--out-pex-input', str(saved))
    assert prep.code == live.code and 'No extracted layers found' in prep.output, prep.output
    assert not saved.exists() and not prep.written()


def test_prepare_only_records_input_and_preserves_previous_results(tmp_path: Path):
    run_dir = tmp_path / 'nfet_li1__nfet_li1'
    run_dir.mkdir()
    previous = [run_dir / f'nfet_li1_k25d_pex_{name}'
                for name in ('result.pb', 'result.pb.json', 'connectivity.pb', 'connectivity.pb.json', 'geometry.pbi',
                             'geometry.pb.json')]
    for path in previous:
        path.write_bytes(b'earlier run')
    with mock.patch.object(RCX25Extractor, '__init__', side_effect=AssertionError('extracts')), \
            mock.patch.object(KpexCLI, 'write_kpex_2_5d_netlists', side_effect=AssertionError('writes netlists')), \
            mock.patch.object(KpexCLI, 'save_kpex_2_5d_result', side_effect=AssertionError('saves result')):
        run = extract(tmp_path, NFET, '--prepare-only', '--halo', '4.5', '--scale', 'n')
    assert run.code == 0, run.output
    assert not run.written()
    saved = run_dir / 'nfet_li1_k25d_pex_input.pb'
    assert [(f.kind, f.path) for f in run.cli.run_result.files if f.kind != FileKind.LOG] == [
        (FileKind.PEX_INPUT, str(saved))]
    message = read_pex_input(saved)
    assert message.settings.mode == Settings.MODE_CC
    assert message.settings.side_halo_um == 4.5
    assert not message.settings.scale_ratio_to_fit_halo
    assert message.technology.process_parasitics.side_halo == 8
    assert message.lvs_database.sha256 == sha256_file(Path(NFET.lvsdb_path))
    assert not message.HasField('layout')
    # NOTE: the LVS rule deck of a supplied database is unknown
    assert not message.HasField('lvs_inputs')
    assert all(path.read_bytes() == b'earlier run' for path in previous)
    before = saved.read_bytes()
    retry = extract(tmp_path, NFET, '--prepare-only', '--mode', 'C')
    assert retry.code != 0 and 'already exists' in retry.output, retry.output
    assert saved.read_bytes() == before


def test_output_input_and_continue_rebinds_only_the_result_geometry(tmp_path: Path):
    saved = tmp_path / 'separate' / 'prepared.pb'
    run = extract(tmp_path, NFET, '--mode', 'C', '--out-pex-input', str(saved), '--pex-result-format', 'json')
    assert run.code == 0 and run.written(), run.output
    message = read_pex_input(saved)
    result = read_pex_result(run.result_path)
    assert result.inputs.technology == message.technology_selection
    assert result.top_cell_extraction_result.rcx25_extraction.settings == message.settings
    assert message.extraction_geometry.connectivity_snapshot_sha256 == connectivity_sha256(message.connectivity)
    # Result companions refer to the bytes actually emitted in JSON. The embedded link uses binary.
    assert result.inputs.connectivity_snapshot.sha256 != message.extraction_geometry.connectivity_snapshot_sha256
    assert not result.inputs.connectivity_snapshot.path.endswith('.pb')
    assert any(f.kind == FileKind.PEX_INPUT and f.path == str(saved) for f in run.cli.run_result.files)


def test_prepare_only_keeps_layout_and_generated_database_provenance(tmp_path: Path):
    saved = tmp_path / 'prepared.pb.json'
    run = extract_with_its_lvs(tmp_path / 'output', '--mode', 'CC', '--prepare-only', '--out-pex-input', str(saved))
    assert run.code == 0, run.output
    message = read_pex_input(saved)
    assert message.layout.sha256 == sha256_file(Path(NFET.gds_path))
    assert message.lvs_database.sha256 == sha256_file(Path(NFET.lvsdb_path))
    assert message.lvs_database.path == next(f.path for f in run.cli.run_result.files if f.kind == FileKind.LVSDB)


def test_layout_run_records_its_lvs_inputs_in_input_and_result(tmp_path: Path):
    saved = tmp_path / 'prepared.pb'
    run = extract_with_its_lvs(tmp_path / 'output', '--mode', 'CC', '--out-pex-input', str(saved))
    assert run.code == 0 and run.written(), run.output
    recorded = read_pex_input(saved).lvs_inputs
    assert read_pex_result(run.result_path).inputs.lvs_inputs == recorded
    assert recorded.deck == deck_fingerprint(PDK.SKY130A.config.pex_lvs_script_path)
    assert (recorded.pdk, recorded.cell_name) == ('sky130A', 'nfet_li1')
    assert recorded.layout.sha256 == sha256_file(Path(NFET.gds_path))
    # NOTE: without --schematic, LVS compares with the dummy schematic of the run
    assert recorded.schematic.path.startswith(str(tmp_path / 'output'))


@pytest.mark.parametrize('prepare_only', [True, False])
def test_lvs_deck_changed_during_the_run_publishes_nothing(tmp_path: Path, prepare_only: bool):
    saved = tmp_path / 'prepared.pb'
    changed = deck_fingerprint(PDK.SKY130A.config.pex_lvs_script_path)
    changed.sha256_by_relative_path['sky130.lvs'] = '0' * 64
    # NOTE: the deck as hashed again before publication, after LVS read it
    with mock.patch('kpex.kpex_cli.deck_fingerprint', return_value=changed):
        run = extract_with_its_lvs(tmp_path / 'output', '--mode', 'CC',
                                   *(['--prepare-only', '--out-pex-input', str(saved)] if prepare_only else []))
    assert run.code != 0 and 'changed during the run' in run.output, run.output
    assert not saved.exists() and not run.written()
    assert not list((tmp_path / 'output').rglob('*_k25d_pex_result.pb*'))


@pytest.mark.parametrize('arguments', [
    ('--from-result', 'missing.pb'), ('--magic',), ('--fastercap',), ('--check-device-caps',),
    ('--report-caps', 'y'), ('--report-resistances', 'y'), ('--out-netlist', 'out.spice'), ('--coupling', 'grounded'),
    ('--out-pex-input', 'invalid.txt'), ('--jobs', '2'),
])
def test_unsupported_preparation_options_fail_before_loading_inputs(tmp_path: Path, arguments: Tuple[str, ...]):
    with mock.patch.object(KpexCLI, 'validate_args', side_effect=AssertionError('loads inputs')):
        run = extract(tmp_path, NFET, '--prepare-only', *arguments)
    assert run.code == ExitCode.USAGE, run.output
    assert '--prepare-only' in run.output or '--out-pex-input' in run.output
    assert not run.written()


def test_prepare_only_requires_analytical_engine(tmp_path: Path):
    code, output = run_cli(KpexCLI().main, ['kpex', 'extract', '--pdk', 'sky130A', '--prepare-only',
                                            '--lvsdb', NFET.lvsdb_path, '--out-dir', str(tmp_path)])
    assert code == ExitCode.USAGE and 'needs --2.5D' in output, output


@pytest.mark.parametrize('suffix', ['result.pb', 'result.pb.json', 'connectivity.pb', 'geometry.pb.json'])
def test_pex_input_cannot_replace_result_files(tmp_path: Path, suffix: str):
    output = tmp_path / 'nfet_li1__nfet_li1' / ('nfet_li1_k25d_pex_' + suffix)
    run = extract(tmp_path, NFET, '--out-pex-input', str(output))
    assert run.code != 0 and 'would overwrite' in run.output, run.output
    assert not output.exists()


@pytest.mark.parametrize('alias', ['original', 'hard-link', 'symlink'])
def test_pex_input_cannot_replace_source(tmp_path: Path, alias: str):
    database = tmp_path / 'source.pb'
    original = Path(NFET.lvsdb_path).read_bytes()
    database.write_bytes(original)
    saved = tmp_path / 'input.pb'
    if alias == 'original':
        saved = database
    elif alias == 'hard-link':
        saved.hardlink_to(database)
    else:
        saved.symlink_to(database)
    run = extract(tmp_path, NFET, '--out-pex-input', str(saved), lvsdb_path=str(database))
    assert run.code == ExitCode.USAGE, run.output
    assert saved.read_bytes() == database.read_bytes() == original


@pytest.mark.parametrize('implicit', [True, False])
def test_metadata_cannot_take_pex_input_path(tmp_path: Path, implicit: bool):
    saved = tmp_path / 'nfet_li1__nfet_li1' / 'nfet_li1_k25d_pex_input.pb'
    options = [] if implicit else ['--out-pex-input', str(saved)]
    run = extract(tmp_path, NFET, '--prepare-only', '--out-result', str(saved), *options)
    assert run.code != 0 and 'would overwrite' in run.output, run.output
    assert not saved.exists()


@pytest.mark.parametrize('alias', ['report', 'initial-log', 'kpex.log', 'kpex_plain.log', 'below-result'])
def test_pex_input_cannot_take_run_paths(tmp_path: Path, alias: str):
    output = tmp_path / 'run'
    run_dir = output / 'nfet_li1__nfet_li1'
    run_dir.mkdir(parents=True)
    saved = tmp_path / 'input.pb'
    if alias == 'report':
        (run_dir / 'nfet_li1_k25d_pex_report.rdb.gz').symlink_to(saved)
    elif alias == 'initial-log':
        (output / 'kpex.log').symlink_to(saved)
    elif alias in ('kpex.log', 'kpex_plain.log'):
        # Recreating the preliminary log as a directory would break the next run.
        saved = output / alias / 'input.pb'
    else:
        saved = run_dir / 'nfet_li1_k25d_pex_result.pb' / 'input.pb'
    run = extract(output, NFET, '--out-pex-input', str(saved))
    assert run.code != 0, run.output
    assert not saved.exists() and not run.written()


@pytest.mark.parametrize('name,format_name', [
    ('nfet_li1_k25d_pex_report.rdb.gz', 'spice'),
    ('nfet_li1_k25d_pex_netlist.csv', 'spice'),
    ('nfet_li1_unnamed_LVS_layers.gds.gz', 'spice'),
    ('nfet_li1_nonempty_LVS_layers.gds.gz', 'spice'),
    ('nfet_li1_k25d_pex_netlist.dspf', 'dspf'),
    ('nfet_li1_k25d_pex_netlist.inc', 'vacask'),
    ('nfet_li1_k25d_pex_netlist.options.inc', 'vacask'),
    ('out.spice', 'spice'),
    ('out.dspf', 'dspf'),
    ('out.inc', 'vacask'),
    ('out.options.inc', 'vacask'),
])
def test_saving_input_and_continuing_cannot_clobber_another_input(
        tmp_path: Path, name: str, format_name: str):
    previous = tmp_path / 'previous.pb'
    first = extract(tmp_path / 'first', NFET, '--prepare-only', '--out-pex-input', str(previous))
    assert first.code == 0, first.output
    original = previous.read_bytes()
    run_dir = tmp_path / 'nfet_li1__nfet_li1'
    run_dir.mkdir()
    (run_dir / name).hardlink_to(previous)
    fresh = tmp_path / 'fresh.pb'
    args = ['--netlist-format', format_name, '--report-caps', 'y']
    if name.startswith('out.'):
        args += ['--out-netlist', str(run_dir / ('out.inc' if format_name == 'vacask' else name))]
    run = extract(tmp_path, NFET, '--out-pex-input', str(fresh), *args)
    assert previous.read_bytes() == original
    assert run.code != 0 and not fresh.exists() and not run.written(), run.output


@pytest.mark.parametrize('name', ['l2n_extracted.oas', 'l2n_internal.oas', 'k25d_pex_netlist.spice'])
def test_saving_input_preserves_targets_of_symbolic_links(tmp_path: Path, name: str):
    previous = tmp_path / 'previous.pb'
    first = extract(tmp_path / 'first', NFET, '--prepare-only', '--out-pex-input', str(previous))
    assert first.code == 0, first.output
    original = previous.read_bytes()
    # Hard links survive replacement, but KLayout can follow a symbolic link before replacing the file.
    output = tmp_path / 'nfet_li1__nfet_li1' / f'nfet_li1_{name}'
    output.parent.mkdir()
    output.symlink_to(previous)
    fresh = tmp_path / 'fresh.pb'
    run = extract(tmp_path, NFET, '--out-pex-input', str(fresh))
    assert previous.read_bytes() == original
    assert run.code == 0, run.output
    assert output.is_file() and not output.is_symlink()
    assert read_pex_input(previous).connectivity == read_pex_input(fresh).connectivity


def test_prepared_input_is_validated_once(tmp_path: Path):
    # NOTE: a second time takes as long as the rest of the preparation, and a copy of the whole input (#1080)
    saved = tmp_path / 'input.pb'
    with mock.patch.object(pex_input, 'validate_extraction_geometry',
                           wraps=pex_input.validate_extraction_geometry) as validated:
        run = extract(tmp_path, NFET, '--prepare-only', '--out-pex-input', str(saved))
    assert run.code == 0, run.output
    assert validated.call_count == 1
    assert read_pex_input(saved).extraction_geometry.layers


def test_prepare_only_rechecks_source_before_publication(tmp_path: Path):
    from kpex.common.pex_input import prepare_pex_input

    database = tmp_path / 'source.lvsdb.gz'
    shutil.copyfile(NFET.lvsdb_path, database)
    saved = tmp_path / 'input.pb'

    def change_source(**arguments: Any) -> PEXInput:
        message = prepare_pex_input(**arguments)
        database.write_bytes(b'changed')
        return message

    with mock.patch('kpex.kpex_cli.prepare_pex_input', change_source):
        run = extract(tmp_path, NFET, '--prepare-only', '--out-pex-input', str(saved), lvsdb_path=str(database))
    assert run.code != 0 and 'SHA256 mismatch' in run.output, run.output
    assert not saved.exists() and not run.written()


@pytest.mark.parametrize('name', ['kpex.log', 'kpex_plain.log'])
@pytest.mark.parametrize('explicit', [False, True])
def test_linked_initial_log_cannot_modify_previous_artifact(tmp_path: Path, name: str, explicit: bool):
    suffix = 'result' if explicit else 'input'
    saved = tmp_path / 'nfet_li1__nfet_li1' / f'nfet_li1_k25d_pex_{suffix}.pb'
    saved.parent.mkdir()
    saved.write_bytes(b'earlier artifact')
    (tmp_path / name).hardlink_to(saved)
    options = ['--out-pex-input', str(tmp_path / 'fresh.pb')] if explicit else []
    run = extract(tmp_path, NFET, '--prepare-only', *options)
    assert saved.read_bytes() == b'earlier artifact'
    assert run.code != 0, run.output


@pytest.mark.parametrize('encoding', ['pb', 'json'])
def test_prepare_only_preserves_generated_lvs_database_of_previous_result(tmp_path: Path, encoding: str):
    output = tmp_path / 'output'
    earlier = extract_with_its_lvs(output, '--mode', 'CC', '--pex-result-format', encoding)
    assert earlier.code == 0, earlier.output
    database = next(Path(f.path) for f in earlier.cli.run_result.files if f.kind == FileKind.LVSDB)
    original = database.read_bytes()
    # Even another compression of the same database breaks the original result's byte fingerprint.
    another = tmp_path / 'another.lvsdb.gz'
    another.write_bytes(gzip.compress(gzip.decompress(original), mtime=1))
    assert another.read_bytes() != original
    with mock.patch.object(Design, 'lvsdb_path', another):
        retry = extract_with_its_lvs(output, '--mode', 'CC', '--prepare-only')
    assert database.read_bytes() == original
    assert retry.code != 0 and '--out-dir' in retry.output, retry.output
    assert not (database.parent / 'nfet_li1_k25d_pex_input.pb').exists()
    replay = extract_again_with_its_lvs(tmp_path / 'replay', earlier.result_path, '--mode', 'CC')
    assert replay.code == 0 and replay.written(), replay.output


@pytest.mark.parametrize('encoding,alias', [('pb', False), ('json', True)])
def test_preparation_metadata_preserves_previous_generated_database(tmp_path: Path, encoding: str, alias: bool):
    output = tmp_path / 'run'
    earlier = extract_with_its_lvs(output, '--mode', 'CC', '--pex-result-format', encoding)
    assert earlier.code == 0, earlier.output
    database = next(Path(f.path) for f in earlier.cli.run_result.files if f.kind == FileKind.LVSDB)
    original = database.read_bytes()
    destination = database
    if alias:
        directory = tmp_path / 'alias'
        directory.symlink_to(database.parent, target_is_directory=True)
        destination = directory / database.name
    # Reading an external database skips LVS but still uses the previous run directory.
    prep = extract(output, NFET, '--prepare-only', '--out-result', str(destination))
    replay = extract_again_with_its_lvs(tmp_path / 'replay', earlier.result_path, '--mode', 'CC')
    assert database.read_bytes() == original and replay.code == 0 and replay.written(), replay.output
    assert prep.code != 0 and '--out-result' in prep.output, prep.output
    assert not (database.parent / 'nfet_li1_k25d_pex_input.pb').exists()


@pytest.mark.parametrize('parent', ['file', 'cycle', 'dangling'])
def test_impossible_input_parent_preserves_previous_result(tmp_path: Path, parent: str):
    initial = extract(tmp_path, NFET)
    assert initial.code == 0, initial.output
    original = initial.result_path.read_bytes()
    existing = tmp_path / 'existing'
    if parent == 'file':
        existing.write_bytes(b'file')
    else:
        existing.symlink_to(existing if parent == 'cycle' else tmp_path / 'absent', target_is_directory=True)
    retry = extract(tmp_path, NFET, '--out-pex-input', str(existing / 'other.pb'))
    assert initial.result_path.is_file() and initial.result_path.read_bytes() == original, retry.output
    assert retry.code == ExitCode.USAGE and '--out-pex-input' in retry.output, retry.output


def test_pex_input_cannot_be_its_output_directory(tmp_path: Path):
    # Reject before the CLI creates a directory in place of the requested file.
    path = tmp_path / 'input.pb'
    run = extract(path, NFET, '--out-pex-input', str(path))
    assert run.code == ExitCode.USAGE, run.output
    assert not path.exists()


def test_pex_input_does_not_replace_a_file_created_during_preparation(tmp_path: Path):
    from kpex.common.pex_input import write_pex_input

    saved = tmp_path / 'input.pb'

    def publish(path: Path, message: PEXInput) -> Path:
        saved.write_bytes(b'previous preparation')
        return write_pex_input(path, message)

    with mock.patch('kpex.kpex_cli._write_validated_pex_input', publish):
        run = extract(tmp_path, NFET, '--out-pex-input', str(saved))
    assert run.code != 0 and not run.written(), run.output
    assert saved.read_bytes() == b'previous preparation'
    assert not any(file.kind in (FileKind.PEX_INPUT, FileKind.PEX_RESULT) for file in run.cli.run_result.files)


@pytest.mark.parametrize('scratch, target', [
    ('dummy_schematic.spice', 'default'),
    ('dummy_schematic.spice', 'new'),
    ('dummy_schematic.spice', 'result'),
    ('exported.gds.gz', 'result'),
])
def test_gds_preparation_cannot_truncate_linked_files(tmp_path: Path, scratch: str, target: str):
    output = tmp_path / 'output'
    run_dir = output / 'nfet_li1__nfet_li1'
    options = ['--mode', 'CC', '--prepare-only']
    fresh = tmp_path / 'input.pb'
    if target == 'default':
        earlier = extract(output, NFET, '--prepare-only')
        assert earlier.code == 0, earlier.output
        previous = run_dir / 'nfet_li1_k25d_pex_input.pb'
    else:
        run_dir.mkdir(parents=True)
        options += ['--out-pex-input', str(fresh)]
        previous = run_dir / 'nfet_li1_k25d_pex_result.pb'
        previous.write_bytes(b'earlier result')
    original = previous.read_bytes()
    path = run_dir / ('nfet_li1_' + scratch)
    if target == 'new':
        path.symlink_to(fresh)
    else:
        path.hardlink_to(previous)
    if scratch == 'exported.gds.gz':
        # A selected cell among several top cells needs an intermediate layout before LVS.
        layout = kdb.Layout()
        layout.read(NFET.gds_path)
        layout.create_cell('OTHER')
        source = tmp_path / 'nfet_li1.gds'
        layout.write(str(source))
        options += ['--layout', str(source), '--cell', 'nfet_li1']
    run = extract_with_its_lvs(output, *options)
    assert previous.read_bytes() == original
    assert not fresh.exists()
    assert run.code != 0, run.output


def test_failed_full_rerun_removes_old_result_before_checking_coupling(tmp_path: Path):
    design = Design(NFET.pdk, ('test_patterns', 'cap_mim_m3_20um_x_20um_over_m2_wire.gds.gz'))
    earlier = extract(tmp_path, design, '--mode', 'CC', '--blackbox', 'n', '--pex-result-format', 'json')
    assert earlier.code == 0, earlier.output
    previous = [Path(f.path) for f in earlier.cli.run_result.files
                if f.kind in (FileKind.PEX_RESULT, FileKind.CONNECTIVITY_SNAPSHOT, FileKind.EXTRACTION_GEOMETRY)]
    assert len(previous) == 3 and all(path.exists() for path in previous)
    retry = extract(tmp_path, design, '--mode', 'CC', '--blackbox', 'n', '--coupling', 'grounded',
                    '--pex-result-format', 'pb')
    assert retry.code == ExitCode.DIAGNOSTIC_ERRORS and 'use --blackbox y' in ' '.join(retry.output.split())
    assert not any(path.exists() for path in previous)


@pytest.mark.parametrize('first,second', [('json', 'pb'), ('pb', 'json')])
def test_failed_export_of_rerun_leaves_no_earlier_result(tmp_path: Path, first: str, second: str):
    # The export of the connectivity snapshot and geometry is the first step of a live 2.5D run that can fail, and
    # it precedes the exclusions and field solvers. The rerun writes another encoding, so that a stale file of
    # either encoding would pass for its result or companions.
    earlier = extract(tmp_path, NFET, '--mode', 'CC', '--pex-result-format', first)
    assert earlier.code == 0, earlier.output
    previous = [Path(f.path) for f in earlier.cli.run_result.files
                if f.kind in (FileKind.PEX_RESULT, FileKind.CONNECTIVITY_SNAPSHOT, FileKind.EXTRACTION_GEOMETRY)]
    assert len(previous) == 3 and all(path.exists() for path in previous)
    with mock.patch.object(KLayoutExtractionContext, 'top_cell_bbox', return_value=kdb.Box()):
        retry = extract(tmp_path, NFET, '--mode', 'CC', '--pex-result-format', second)
    assert retry.code != 0 and 'no shapes to extract' in ' '.join(retry.output.split()), retry.output
    suffix = ProtobufEncoding(first).suffix
    stems = [str(path)[:-len(suffix)] for path in previous]
    assert [stem + encoding.suffix for stem in stems for encoding in ProtobufEncoding
            if Path(stem + encoding.suffix).exists()] == []
