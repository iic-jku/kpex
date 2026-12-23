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

"""Standalone analytical extraction and netlist replay from one relocated input."""

import gzip
import io
import json
import math
import os
from pathlib import Path
import shutil
from typing import Callable, Dict, List, Optional, Tuple
from unittest import mock

import allure
from google.protobuf.message import Message
import klayout.db as kdb
import numpy as np
import pytest

from kpex.common.artifacts import ArtifactError, ProtobufEncoding, sha256_file
from kpex.common.connectivity_snapshot import snapshot_top_circuit
from kpex.common.pex_input import read_pex_input, write_pex_input
from kpex.common.pex_result import read_pex_result
from kpex.klayout.native_coordinates import NATIVE_COORDINATE_MAX
from kpex.klayout.shapes_pb2_converter import ShapesConverter
from kpex.kpex_cli import CLI_LOG_NAMES, KpexCLI
from kpex.netlist.netlist_format import NetlistFormat
from kpex.pdk_config import PDK
from kpex.pex25d.diagnostics import ExitCode
from kpex.rcx25.extraction_results import ExtractionResults
from kpex.rcx25.extractor import RCX25Extractor
from kpex.run_result import FileKind, RESULT_FILE_NAME
from kpex.tech_info import TechInfo
from kpex_protobuf.kpex.geometry.planar_shapes_pb2 import Point2D
from kpex_protobuf.kpex.geometry.shapes_pb2 import Point, Region, Shape
from kpex_protobuf.kpex.layout.device_pb2 import Device
from kpex_protobuf.kpex.layout.extraction_exclusions_pb2 import ExtractionExclusions
from kpex_protobuf.kpex.layout.layer_ref_pb2 import LayerRef
from kpex_protobuf.kpex.layout.layer_region_pb2 import LayerRegion
from kpex_protobuf.kpex.layout.pin_pb2 import Pin
from kpex_protobuf.kpex.request.pex_input_pb2 import PEXInput
from kpex_protobuf.kpex.request.pex_request_pb2 import RExtractionLayers, RNetExtractionRequest
from kpex_protobuf.kpex.result.pex_result_pb2 import ExclusionOutcome, PEXResult, RCX25ExtractionSettings
from tests.common.cli_runner import run_cli
from tests.common.numeric_assertions import approx
from tests.common.pdk_test_config import PDKName
from tests.common.pex_input_test import seal
from tests.common.saved_pex_result import rewrite_result
from tests.common.vacask import requires_vacask, vacask_port_admittance
from tests.rcx25.rcx25_coupling_test import PLATES, network_of
from tests.rcx25.rcx25_from_result_test import (
    A21O, A21O_SCHEMATIC, FLOATING_METAL, NFET, VARACTOR, Design, Run, assert_same_netlists, extract,
    extract_with_its_lvs, text_without_date,
)
from tests.rcx25.rcx25_simulation_test import SIMULATORS

pytestmark = [allure.parent_suite('Integration Tests'), allure.tag('CLI', 'PEX', '2.5D')]

PLATE = Design(PDKName.SKY130A, ('test_patterns', PLATES))
DEVICE = Design(PDKName.SKY130A, ('test_patterns', 'cap_vpp_04p4x04p6_l1m1m2_noshield_m2_wire.gds.gz'))
MIM_CAP = Design(PDKName.GF180MCUD, ('test_patterns', 'cap_mim_m4m5.gds.gz'))
# NOTE: the bulk of the varactor, without a ptap ring, is unconnected
UNCONNECTED_BULK = Design(PDKName.SKY130A, ('test_patterns', 'cap_var_lvt_without_ptap_ring.gds.gz'))
INDUCTOR = Design(PDKName.IHP_SG13G2, ('test_patterns', 'inductor2_w2u_d15u48_tm2_wires_50u.gds.gz'))
OPTIONS = ('--halo', '10000', '--scale', 'n')


@pytest.fixture(scope='module')
def prepared_inputs(tmp_path_factory: pytest.TempPathFactory) -> Callable[..., bytes]:
    """Reuse only immutable file bytes. Every replay gets a new directory and a fresh path."""
    inputs: Dict[Tuple[Design, Tuple[str, ...], str], bytes] = {}

    def prepare(design: Design = PLATE, arguments: Tuple[str, ...] = ('--mode', 'CC'),
                suffix: str = '.pb') -> bytes:
        key = design, arguments, suffix
        if key not in inputs:
            work = tmp_path_factory.mktemp('prepare')
            source = work / 'original.lvsdb.gz'
            shutil.copyfile(design.lvsdb_path, source)
            path = work / ('input' + suffix)
            prepared = extract(work / 'out', design, *OPTIONS, *arguments,
                               '--prepare-only', '--out-pex-input', str(path), lvsdb_path=str(source))
            assert prepared.code == 0, prepared.output
            assert not any(item.kind == FileKind.PEX_RESULT for item in prepared.cli.run_result.files)
            inputs[key] = path.read_bytes()
            shutil.rmtree(work)
        return inputs[key]

    return prepare


def replay(root: Path, source: Path, *options: str) -> Run:
    cli = KpexCLI()
    with mock.patch.object(TechInfo, 'from_catalog', side_effect=AssertionError('resolved a live catalog')), \
         mock.patch.object(TechInfo, 'parse_tech_def', side_effect=AssertionError('read a live technology')), \
         mock.patch.object(KpexCLI, 'create_lvsdb', side_effect=AssertionError('opened an LVS database')):
        code, output = run_cli(cli.main, ['kpex', 'extract', '--2.5D', '--from-pex-input', str(source),
                                         '--out-dir', str(root), *options])
    return Run(cli, code, output)


@pytest.mark.parametrize('design,arguments,suffix,encoding,pairs', [
    (PLATE, ('--mode', 'C', '--corner', 'capiche-low-c'), '.pb.json', ProtobufEncoding.BINARY, 3),
    (DEVICE, ('--mode', 'CC', '--blackbox', 'y'), '.pb', ProtobufEncoding.JSON, 6),
])
def test_extract_from_one_relocated_input(tmp_path: Path, prepared_inputs: Callable[..., bytes],
                                          design: Design, arguments: Tuple[str, ...], suffix: str,
                                          encoding: ProtobufEncoding, pairs: int):
    source = tmp_path / ('relocated' + suffix)
    source.write_bytes(prepared_inputs(design, arguments, suffix))
    assert list(tmp_path.iterdir()) == [source]
    # The producer's directory is gone. A different ambient default must not
    # select the technology, corner, halo, device policy or coupling mode.
    with mock.patch.dict(os.environ, {'PDK': 'ihp-sg13g2'}):
        again = replay(tmp_path / 'again', source, '--pex-result-format', encoding.value)
    assert again.code == 0, again.output
    message = read_pex_input(source)
    result = read_pex_result(again.result_path)
    assert result.inputs.pex_input.sha256 == sha256_file(source)
    assert result.inputs.technology == message.technology_selection
    extraction = result.top_cell_extraction_result.rcx25_extraction
    assert extraction.settings == message.settings
    assert extraction.database_unit_um == message.extraction_geometry.database_unit_um
    assert again.cli.run_result.inputs['pex_input'] == str(source)
    assert again.cli.run_result.pdk == str(design.pdk)
    assert {field.name for field, _ in result.inputs.ListFields()} == {'technology', 'pex_input'}
    assert not any(item.kind in (FileKind.LVSDB, FileKind.CONNECTIVITY_SNAPSHOT, FileKind.EXTRACTION_GEOMETRY)
                   for item in again.cli.run_result.files)
    # Run the live reference only after replay, so it cannot supply a previous result.
    direct = extract(tmp_path / 'direct', design, *OPTIONS, *arguments)
    assert_same_netlists(direct, again)
    expected = direct.cli.rcx25_extraction_results.summarize().capacitances
    assert len(expected) == pairs
    assert again.cli.rcx25_extraction_results.summarize().capacitances == approx(expected)


def test_input_prepared_with_schematic_replays_its_names_and_port_order(
        tmp_path: Path, prepared_inputs: Callable[..., bytes]):
    # NOTE: the schematic orders the ports otherwise than by name, and names the devices otherwise than the layout:
    #       the replay, which takes no schematic, writes both as the live run does
    arguments = ('--mode', 'CC', '--schematic', A21O_SCHEMATIC)
    source = tmp_path / 'input.pb'
    source.write_bytes(prepared_inputs(A21O, arguments))
    message = read_pex_input(source)
    assert message.schematic.sha256 == sha256_file(Path(A21O_SCHEMATIC))
    assert list(message.connectivity.schematic_port_names) == ['X', 'A1', 'A2', 'B1', 'VDD', 'VSS']
    assert {device.schematic_name for device in snapshot_top_circuit(message.connectivity).devices} == \
        {f"{kind}{index}" for kind in 'NP' for index in range(4)}
    again = replay(tmp_path / 'again', source)
    direct = extract(tmp_path / 'direct', A21O, *OPTIONS, *arguments)
    assert_same_netlists(direct, again)
    assert [f.ports for f in again.cli.run_result.files if f.ports] == [['X', 'A1', 'A2', 'B1', 'VDD', 'VSS']]


def test_input_prepared_by_lvs_with_schematic_records_both_and_replays_elsewhere(tmp_path: Path):
    # NOTE: the LVS inputs and the schematic are each provenance of the same prepared input: the replay from another
    #       directory, without the schematic and the LVS database, keeps the schematic's port order
    producer = tmp_path / 'producer'
    producer.mkdir()
    schematic = producer / 'nfet_li1.spice'
    schematic.write_text('.subckt nfet_li1 S G D\n.ends\n', encoding='utf-8')
    prepared = producer / 'input.pb'
    run = extract_with_its_lvs(producer / 'output', '--mode', 'CC', '--prepare-only', '--out-pex-input', str(prepared),
                               '--schematic', str(schematic))
    assert run.code == 0, run.output
    message = read_pex_input(prepared)
    assert message.schematic.sha256 == sha256_file(schematic)
    # NOTE: LVS compares with the dummy schematic of the run, --schematic names the netlists
    assert message.lvs_inputs.layout == message.layout
    assert message.lvs_inputs.schematic.path.startswith(str(producer / 'output'))
    assert list(message.connectivity.schematic_port_names) == ['S', 'G', 'D']
    moved = tmp_path / 'moved.pb'
    shutil.move(prepared, moved)
    shutil.rmtree(producer)
    again = replay(tmp_path / 'again', moved)
    assert again.code == 0, again.output
    # NOTE: the substrate, which the schematic lacks, follows its ports
    assert [f.ports for f in again.cli.run_result.files if f.ports] == [['S', 'G', 'D', 'sky130_gnd']]


@pytest.mark.slow
@pytest.mark.parametrize('simulator', [*SIMULATORS, pytest.param(vacask_port_admittance, marks=requires_vacask,
                                                                 id='VACASK')])
def test_replayed_plates_load_the_same_ports(tmp_path: Path, prepared_inputs: Callable[..., bytes],
                                              simulator: Callable):
    source = tmp_path / 'input.pb'
    source.write_bytes(prepared_inputs())
    # Compare port responses to the independently extracted live circuit, including
    # transfer terms. The two paths serialize the same values at SPICE precision.
    live = extract(tmp_path / 'live', PLATE, *OPTIONS, '--mode', 'CC')
    saved = replay(tmp_path / 'saved', source)
    assert_same_netlists(live, saved)
    responses = []
    for run in (live, saved):
        scope = network_of(run.cli)
        path = run.cli.rcx25_netlist_paths[NetlistFormat.SPICE]
        frequencies, matrix = simulator(path, scope.name, scope.ports, (3, 9), str(Path(path).parent))
        assert len(frequencies) and np.isfinite(matrix).all()
        assert np.all(abs(matrix[:, scope.ports.index('LOWER'), scope.ports.index('UPPER')]) > 0)
        responses.append((frequencies, matrix))
    np.testing.assert_array_equal(responses[0][0], responses[1][0])
    np.testing.assert_allclose(responses[0][1], responses[1][1], rtol=1e-12, atol=0)


@pytest.fixture(scope='module')
def result_bytes(tmp_path_factory: pytest.TempPathFactory, prepared_inputs: Callable[..., bytes]) -> bytes:
    work = tmp_path_factory.mktemp('saved')
    source = work / 'original.pb'
    source.write_bytes(prepared_inputs())
    saved = replay(work / 'first', source, '--pex-result-format', 'pb')
    assert saved.code == 0, saved.output
    data = saved.result_path.read_bytes()
    shutil.rmtree(work)
    return data


@pytest.fixture
def relocated(tmp_path: Path, prepared_inputs: Callable[..., bytes], result_bytes: bytes) -> Tuple[Path, Path]:
    source = tmp_path / 'one' / 'moved.pb'
    result = tmp_path / 'two' / 'renamed.pb'
    for path, data in ((source, prepared_inputs()), (result, result_bytes)):
        path.parent.mkdir()
        path.write_bytes(data)
    return source, result


def assert_rejected(run: Run, reason: str):
    assert run.code != 0, run.output
    assert 'Traceback' not in run.output
    assert reason in ' '.join(run.output.split()), run.output
    assert not run.written()
    assert not any(item.kind == FileKind.PEX_RESULT for item in run.cli.run_result.files)


@pytest.mark.parametrize('empty', [False, True], ids=['unmapped', 'empty'])
@pytest.mark.parametrize('reemit', [False, True], ids=['extract', 'from-result'])
def test_replay_rejects_unmapped_plates(tmp_path: Path, relocated: Tuple[Path, Path], empty: bool, reemit: bool):
    source, result = relocated
    message = read_pex_input(source)
    # Neither plate maps to this technology. An earlier preparation could also drop both layers.
    technology = TechInfo.from_catalog(PDK.GF180MCUD.config.tech_catalog_path, None)
    message.technology.CopyFrom(technology.tech)
    message.technology_selection.CopyFrom(technology.selection.to_proto())
    if empty:
        message.extraction_geometry.ClearField('layers')
    seal(message)
    unmapped = write_pex_input(tmp_path / 'unmapped.pb', message)

    def empty_result(saved: PEXResult):
        # A previous replay could save an empty result matching this exact file.
        saved.inputs.pex_input.sha256 = sha256_file(unmapped)
        saved.inputs.technology.CopyFrom(message.technology_selection)
        saved.top_cell_extraction_result.c_result.analytical_result.ClearField('capacitances')

    if reemit:
        rewrite_result(result, empty_result)
        read_pex_result(result)
    options = ('--from-result', str(result)) if reemit else ()
    assert_rejected(replay(tmp_path / 'out', unmapped, *options), 'No extracted layers found')


@pytest.mark.parametrize('case', ['no-nets', 'no-polygons', 'device-internal', 'one-plate'])
def test_replay_requires_selected_polygons(tmp_path: Path, relocated: Tuple[Path, Path], case: str):
    source, _ = relocated
    message = read_pex_input(source)
    # An auxiliary layer with shapes and a mapped layer without any usable shapes are insufficient.
    # One mapped plate alongside an auxiliary layer is sufficient.
    for layer in message.extraction_geometry.layers:
        if layer.lvs_layer_name != 'met1_con':
            layer.lvs_layer_name = f'auxiliary_{layer.id}'
        elif case == 'no-nets':
            layer.ClearField('net_shapes')
        elif case == 'no-polygons':
            for shapes in layer.net_shapes:
                shapes.ClearField('polygons')
        elif case == 'device-internal':
            layer.lvs_layer_name = 'via2_ind'
    seal(message)
    mixed = write_pex_input(tmp_path / 'mixed.pb', message)
    run = replay(tmp_path / 'out', mixed)
    if case == 'one-plate':
        assert run.code == 0, run.output
        assert len(run.cli.rcx25_extraction_results.summarize().capacitances) == 1
    else:
        assert_rejected(run, 'No extracted layers found')


def test_rewrite_grounded_netlists_after_independent_moves(tmp_path: Path, relocated: Tuple[Path, Path]):
    source, result = relocated
    message = read_pex_input(source)
    saved = read_pex_result(result)
    audit = {message.lvs_database.path, message.technology_selection.catalog_path, saved.inputs.pex_input.path}
    assert all(audit)
    assert not Path(saved.inputs.pex_input.path).exists()
    options = ('--coupling', 'grounded', '--netlist-format', 'vacask')
    with mock.patch('builtins.open', wraps=open) as files, mock.patch('io.open', wraps=io.open) as streams, \
            mock.patch.object(RCX25Extractor, '__init__', side_effect=AssertionError('extracted again')):
        written = replay(tmp_path / 'out', source, '--from-result', str(result), *options)
    assert written.code == 0, written.output
    assert audit.isdisjoint(str(call.args[0]) for opened in (files, streams) for call in opened.call_args_list)
    assert written.cli.rcx25_netlist_paths[NetlistFormat.VACASK]
    assert not any(item.kind in (FileKind.PEX_RESULT, FileKind.REPORT) for item in written.cli.run_result.files)
    assert_same_netlists(extract(tmp_path / 'live', PLATE, *OPTIONS, *options), written)


def test_result_never_opens_recorded_input_in_place_of_explicit_source(tmp_path: Path, relocated: Tuple[Path, Path]):
    source, result = relocated
    rewrite_result(result, lambda saved: setattr(saved.inputs.pex_input, 'path', str(source)))
    # Even a readable path to the exact original bytes is only an audit field.
    with mock.patch('builtins.open', wraps=open) as files, mock.patch('io.open', wraps=io.open) as streams:
        refused = extract(tmp_path / 'out', PLATE, '--from-result', str(result))
    assert_rejected(refused, 'give its PEX input with --from-pex-input')
    assert all(str(call.args[0]) != str(source) for opened in (files, streams) for call in opened.call_args_list)


def test_live_result_cannot_be_rebound_to_matching_pex_input(tmp_path: Path, prepared_inputs: Callable[..., bytes]):
    live = extract(tmp_path / 'live', PLATE, *OPTIONS)
    assert live.code == 0, live.output
    source = tmp_path / 'input.pb'
    source.write_bytes(prepared_inputs())
    refused = replay(tmp_path / 'out', source, '--from-result', str(live.result_path))
    assert_rejected(refused, 'not extracted from a PEX input')


@pytest.mark.parametrize('field', ['layout', 'schematic', 'lvs_database_input', 'lvs_database_artifact',
                                   'connectivity_snapshot', 'extraction_geometry'])
def test_result_sources_are_exclusive(relocated: Tuple[Path, Path], field: str):
    _, result = relocated
    rewrite_result(result, lambda saved: getattr(saved.inputs, field).SetInParent())
    with pytest.raises(ArtifactError, match='cannot be combined'):
        read_pex_result(result)


@pytest.mark.parametrize('change,reason', [
    (lambda r: r.inputs.ClearField('pex_input'), 'connectivity snapshot'),
    (lambda r: setattr(r.inputs.pex_input, 'sha256', 'f' * 64), 'another PEX input'),
    (lambda r: setattr(r.inputs.pex_input, 'path', ''), 'file name'),
    (lambda r: setattr(r.inputs.technology, 'scenario_id', 'other'), 'technology selection'),
    (lambda r: setattr(r.top_cell_extraction_result.rcx25_extraction.settings, 'side_halo_um', 1), 'settings'),
    (lambda r: setattr(r.top_cell_extraction_result.rcx25_extraction, 'database_unit_um', 1), 'database unit'),
    (lambda r: setattr(r.top_cell_extraction_result, 'cell_name', '../elsewhere'), 'the result is of the cell'),
    (lambda r: r.top_cell_extraction_result.rcx25_extraction.exclusion_outcome.floating_net_names.append('LOWER'),
     'exclusions'),
    (lambda r: setattr(r.top_cell_extraction_result.c_result.analytical_result.capacitances[0].node_a,
                       'net_name', 'unrelated'), 'no net unrelated'),
])
def test_reject_inconsistent_result(tmp_path: Path, relocated: Tuple[Path, Path], change: Callable, reason: str):
    source, result = relocated
    rewrite_result(result, change)
    assert_rejected(replay(tmp_path / 'out', source, '--from-result', str(result)), reason)


def test_equivalent_json_is_a_different_file(tmp_path: Path, prepared_inputs: Callable[..., bytes]):
    source = tmp_path / 'input.pb.json'
    source.write_bytes(prepared_inputs(suffix='.pb.json'))
    original = replay(tmp_path / 'first', source, '--pex-result-format', 'json')
    assert original.code == 0, original.output
    digest = read_pex_input(source).content_sha256
    source.write_bytes(source.read_bytes() + b' ')
    assert read_pex_input(source).content_sha256 == digest
    assert_rejected(replay(tmp_path / 'out', source, '--from-result', str(original.result_path)), 'SHA256 mismatch')


@pytest.mark.parametrize('extra', [0, 1, 2])
def test_replay_byte_limit_includes_whitespace(tmp_path: Path, prepared_inputs: Callable[..., bytes], extra: int):
    data = prepared_inputs(suffix='.pb.json')
    source = tmp_path / 'input.pb.json'
    source.write_bytes(data + b' ' * extra)
    with mock.patch('kpex.common.pex_input.MAX_PEX_INPUT_BYTES', len(data) + 1):
        run = replay(tmp_path / 'out', source)
    if extra == 2:
        assert_rejected(run, 'exceeds')
    else:
        assert run.code == 0, run.output
        assert read_pex_result(run.result_path).inputs.pex_input.sha256 == sha256_file(source)


def test_result_alone_asks_for_source_before_catalog_access(tmp_path: Path, relocated: Tuple[Path, Path]):
    _, result = relocated
    with mock.patch.dict(os.environ, {'PDK': str(PLATE.pdk)}), \
            mock.patch.object(TechInfo, 'from_catalog', side_effect=AssertionError('resolved a live catalog')):
        code, output = run_cli(KpexCLI().main, ['kpex', 'extract', '--2.5D', '--from-result', str(result),
                                               '--out-dir', str(tmp_path / 'out')])
    assert code != 0 and '--from-pex-input' in output, output


def test_failed_retry_removes_result_only(tmp_path: Path, prepared_inputs: Callable[..., bytes]):
    # Grounding a white-boxed capacitor loses its intentional coupling. A failed
    # retry must not leave the old successful result available under either suffix.
    source = tmp_path / 'input.pb'
    source.write_bytes(prepared_inputs(DEVICE))
    first = replay(tmp_path / 'out', source, '--pex-result-format', 'json')
    assert first.code == 0, first.output
    assert first.result_path.exists()
    previous = [first.result_path.with_name(first.result_path.name.replace('result.pb.json', name))
                for name in ('connectivity.pb', 'geometry.pb.json')]
    for path in previous:
        path.write_bytes(b'earlier companion')
    retry = replay(tmp_path / 'out', source, '--pex-result-format', 'pb', '--coupling', 'grounded')
    assert_rejected(retry, 'use --blackbox y')
    assert not first.result_path.exists()
    assert all(path.read_bytes() == b'earlier companion' for path in previous)
    assert source.read_bytes() == prepared_inputs(DEVICE)


# NOTE: the message shows both values as the option takes them, y or n rather than True or False, and the halo
#       in µm as given rather than as a float. Values beside the saved one in the seventh significant digit
#       still differ in the message, which 6 significant digits would show as the saved value
@pytest.mark.parametrize('arguments,message', [
    (('--mode', 'C'), '--mode C conflicts with the saved value CC'),
    (('--pdk', 'ihp-sg13g2'), '--pdk ihp-sg13g2 conflicts with the saved value sky130A'),
    (('--corner', 'capiche-low-c'), '--corner capiche-low-c conflicts with the saved value {corner}'),
    (('-c', 'OTHER'), '--cell OTHER conflicts with the saved value {cell}'),
    (('--halo', '9999'), '--halo 9999 conflicts with the saved value 10000'),
    (('--halo', '9999.999'), '--halo 9999.999 conflicts with the saved value 10000'),
    (('--halo', '10000.001'), '--halo 10000.001 conflicts with the saved value 10000'),
    (('--scale', 'y'), '--scale y conflicts with the saved value n'),
    (('--blackbox', 'y'), '--blackbox y conflicts with the saved value n'),
    (('--port-labels', 'top'), '--port-labels top conflicts with the saved value auto'),
    (('--diel', 'none'), '--diel none conflicts with the saved value all'),
])
def test_preparation_options_must_match_saved_values(tmp_path: Path, prepared_inputs: Callable[..., bytes],
                                                    arguments: Tuple[str, ...], message: str):
    source = tmp_path / 'input.pb'
    source.write_bytes(prepared_inputs())
    saved = read_pex_input(source)
    assert_rejected(replay(tmp_path / 'out', source, *arguments),
                    message.format(corner=saved.technology_selection.scenario_id,
                                   cell=snapshot_top_circuit(saved.connectivity).name))


def test_matching_explicit_options_and_fresh_report(tmp_path: Path, prepared_inputs: Callable[..., bytes]):
    source = tmp_path / 'input.pb'
    source.write_bytes(prepared_inputs())
    message = read_pex_input(source)
    run = replay(tmp_path / 'out', source, *OPTIONS, '--mode', 'CC', '--pdk', str(PLATE.pdk),
                 '--corner', message.technology_selection.scenario_id, '--port-labels', 'auto',
                 '--cell', snapshot_top_circuit(message.connectivity).name, '--diel', 'all',
                 '--blackbox', 'n', '--report-caps', 'y', '--out-result', str(tmp_path / 'run.json'))
    assert run.code == 0, run.output
    assert (tmp_path / 'run.json').is_file()
    assert any(item.kind == FileKind.REPORT and Path(item.path).is_file() for item in run.cli.run_result.files)


def exclusion_outcome(run: Run) -> ExclusionOutcome:
    return read_pex_result(run.result_path).top_cell_extraction_result.rcx25_extraction.exclusion_outcome


# NOTE: each kind of block that the input saves from the layout: a marker with ports, and cut cells with their devices,
#       of which --cut-keep-net takes a net, and the labels that name their ports, also of nets that only cut cells
#       name (#417). The nets of --exclude-net, and those that nothing connects to the netlist within the blocks, the
#       replay finds again. Both runs that write an input prepare the exclusions: an extraction, and one that only
#       prepares
@pytest.mark.parametrize('cell,arguments,kind,removed_devices,prepare_only', [
    ('exclusion_wire_through', ('--exclusion-markers', 'ports'), ExtractionExclusions.BLOCK_KIND_MARKER, False, False),
    ('cut_coil', ('--cut', 'coil=xind', '--cut-keep-net', 'VDD'), ExtractionExclusions.BLOCK_KIND_CUT, False, False),
    ('cut_block_with_mos', ('--cut', 'block=X', '--exclude-net', 'A'), ExtractionExclusions.BLOCK_KIND_CUT, True,
     True),
    ('cut_block_x2_wired_in_top', ('--cut', 'block=X'), ExtractionExclusions.BLOCK_KIND_CUT, False, False),
])
def test_exclusions_of_an_input_are_those_of_its_layout(tmp_path: Path, cell: str, arguments: Tuple[str, ...],
                                                        kind: int, removed_devices: bool, prepare_only: bool):
    design = Design(PDKName.IHP_SG13G2, ('test_patterns', f'{cell}.gds.gz'))
    source = tmp_path / 'input.pb'
    options = ('--mode', 'CC', '--layout', design.gds_path, *arguments)
    if prepare_only:
        prepared = extract(tmp_path / 'prepared', design, *options, '--prepare-only', '--out-pex-input', str(source))
        assert prepared.code == 0, prepared.output
        direct = extract(tmp_path / 'direct', design, *options)
    else:
        direct = extract(tmp_path / 'direct', design, *options, '--out-pex-input', str(source))
    assert direct.code == 0, direct.output
    with mock.patch.object(kdb.Layout, 'read', side_effect=AssertionError('read a layout')):
        again = replay(tmp_path / 'again', source)
    assert_same_netlists(direct, again)
    saved = read_pex_input(source).exclusions
    assert {block.kind for block in saved.blocks} == {kind}
    assert bool(saved.removed_devices) == removed_devices
    assert exclusion_outcome(again) == exclusion_outcome(direct)
    rewritten = replay(tmp_path / 'rewritten', source, '--from-result', str(again.result_path))
    assert_same_netlists(direct, rewritten)


# NOTE: the resistance extraction from a saved request, also of the parts of the layout that the LVS database lacks:
#       device terminals and pins (nfet), wells joined at their taps through the substrate, with a reduced netlist
#       (varactor), a standard cell with the names and port order of its schematic (a21o), diagonal wires through an
#       exclusion marker with ports, joined by the model of the block (octagon), cut cells, whose labels make the only
#       names of two nets ports (#417), labels without pin shapes as the nodes of ports (#405), a wire with a dangling
#       branch, the same label in two child cells on separate nets, which a top label keeps from being ports,
#       floating met1 and met2 that only labels join to the net of a p-tap: a network of pieces joined through the
#       substrate, whose resistors touch no net, which a live run reports (--check n accepts it in both runs), and the
#       plates of a MIM cap, on LVS layers that share a GDS pair (metal4_n_cap and metal4_cap). Each compares the
#       extraction result, with the networks, their nodes and the capacitances at them, not only the netlists written
#       from it
@pytest.mark.parametrize('design,preparation,netlist_options,prepare_only', [
    (NFET, ('--mode', 'R'), (), True),
    (VARACTOR, ('--mode', 'RC'), ('--reduce', 'floating'), False),
    (A21O, ('--mode', 'RC', '--schematic', A21O_SCHEMATIC), (), False),
    (Design(PDKName.IHP_SG13G2, ('test_patterns', 'exclusion_wire_through_octagon.gds.gz')),
     ('--mode', 'RC', '--exclusion-markers', 'ports'), (), False),
    (Design(PDKName.IHP_SG13G2, ('test_patterns', 'cut_block_x2_wired_in_top.gds.gz')),
     ('--mode', 'R', '--cut', 'block=X'), (), False),
    (Design(PDKName.IHP_SG13G2, ('test_patterns', 'labels_without_pin_shapes.gds.gz')), ('--mode', 'R'), (), False),
    (Design(PDKName.SKY130A, ('test_patterns', 'r_wire_and_floating_branch_li1.gds.gz')), ('--mode', 'R'), (),
     False),
    (Design(PDKName.IHP_SG13G2, ('test_patterns', 'internal_child_labels.gds.gz')), ('--mode', 'RC'), (), False),
    (FLOATING_METAL, ('--mode', 'RC'), ('--check', 'n'), False),
    (MIM_CAP, ('--mode', 'RC'), (), False),
])
def test_resistances_of_an_input_are_those_of_its_layout(tmp_path: Path, design: Design,
                                                         preparation: Tuple[str, ...],
                                                         netlist_options: Tuple[str, ...], prepare_only: bool):
    source = tmp_path / 'input.pb'
    options = ('--layout', design.gds_path, *preparation)
    if prepare_only:
        prepared = extract(tmp_path / 'prepared', design, *options, '--prepare-only', '--out-pex-input', str(source))
        assert prepared.code == 0, prepared.output
        direct = extract(tmp_path / 'direct', design, *options, *netlist_options)
    else:
        direct = extract(tmp_path / 'direct', design, *options, *netlist_options, '--out-pex-input', str(source))
    assert direct.code == 0, direct.output
    assert read_pex_input(source).HasField('r_extraction_request')
    with mock.patch.object(kdb.Layout, 'read', side_effect=AssertionError('read a layout')):
        again = replay(tmp_path / 'again', source, *netlist_options)
    assert_same_netlists(direct, again)
    direct_cell = read_pex_result(direct.result_path).top_cell_extraction_result
    again_cell = read_pex_result(again.result_path).top_cell_extraction_result
    assert direct_cell.r_result.networks
    assert again_cell == direct_cell


def test_replay_reports_the_netlist_problems_of_its_layout(tmp_path: Path):
    # NOTE: the checks of the RC netlist (#215) find the floating met1 and met2 of a replay, which only labels join to
    #       the net of the p-tap, as in a live run, rather than leaving their missing contact to the simulation
    source = tmp_path / 'input.pb'
    direct = extract(tmp_path / 'direct', FLOATING_METAL, '--layout', FLOATING_METAL.gds_path, '--mode', 'RC',
                     '--out-pex-input', str(source))
    again = replay(tmp_path / 'again', source)
    assert direct.code == ExitCode.DIAGNOSTIC_ERRORS, direct.output
    assert again.code == ExitCode.DIAGNOSTIC_ERRORS, again.output
    assert again.cli.rcx25_netlist_problems == direct.cli.rcx25_netlist_problems == [
        'resistors of the nodes A.$11.met2, A.$5.met1 touch no net']


def nfet_schematic(tmp_path: Path, width: str) -> Path:
    """
    :param width: of the MOS of the schematic in µm, the layout has 0.65
    """
    path = tmp_path / 'nfet_li1.spice'
    path.write_text('.subckt nfet_li1 S G D\n'
                    f'Xtail S G D sky130_gnd sky130_fd_pr__nfet_01v8 L=0.15 W={width}\n'
                    '.ends\n', encoding='utf-8')
    return path


# NOTE: the replay of an input prepared with a schematic of twice the width of the layout passed without comparing it
#       (#1057). It compares the schematic that the input carries, as the run from the layout does: the default check of
#       --mode RC fails both, --check n leaves the problems as a warning, and the netlists written again from the
#       result compare it again. A schematic that agrees with the layout is the control
@pytest.mark.parametrize('width,options,code', [
    ('1.3', (), ExitCode.DIAGNOSTIC_ERRORS),
    ('1.3', ('--check', 'n'), 0),
    ('0.65', (), 0),
], ids=['wrong', 'wrong-unchecked', 'right'])
def test_replay_compares_the_schematic_of_its_input(tmp_path: Path, width: str, options: Tuple[str, ...], code: int):
    schematic = nfet_schematic(tmp_path, width)
    source = tmp_path / 'input.pb'
    direct = extract(tmp_path / 'direct', NFET, '--mode', 'RC', '--schematic', str(schematic), *options,
                     '--out-pex-input', str(source))
    schematic.unlink()
    again = replay(tmp_path / 'again', source, *options)
    rewritten = replay(tmp_path / 'rewritten', source, '--from-result', str(again.result_path), *options)
    for run in (direct, again, rewritten):
        assert run.code == code, run.output
        assert run.cli.rcx25_netlist_problems == direct.cli.rcx25_netlist_problems
    if width == '1.3':
        assert "the schematic has Σ W = 1.3 of class sky130_fd_pr__nfet_01v8, the LVS netlist 0.65" in \
            again.cli.rcx25_netlist_problems
        assert all(problem in again.output for problem in again.cli.rcx25_netlist_problems)
    else:
        assert not again.cli.rcx25_netlist_problems


def test_replay_of_an_earlier_input_asks_to_prepare_it_again(tmp_path: Path):
    # NOTE: an input of kpex 0.16.3 has schema version 1 and only the fingerprint of its schematic, so its replay,
    #       which couldn't compare the schematic, is refused before its digest rather than passing as if it agreed
    source = tmp_path / 'input.pb'
    prepared = extract(tmp_path / 'direct', NFET, '--mode', 'RC', '--schematic', str(nfet_schematic(tmp_path, '1.3')),
                       '--prepare-only', '--out-pex-input', str(source))
    assert prepared.code == 0, prepared.output
    earlier = PEXInput.FromString(source.read_bytes())
    earlier.schema_version = 1
    earlier.ClearField('schematic_netlist')
    source.write_bytes(earlier.SerializeToString())
    assert_rejected(replay(tmp_path / 'again', source),
                    'Unsupported PEX input schema version 1, supported: 2; prepare the input again with this kpex')


def test_reduction_needs_an_input_of_resistances(tmp_path: Path, prepared_inputs: Callable[..., bytes]):
    source = tmp_path / 'input.pb'
    source.write_bytes(prepared_inputs(PLATE, ('--mode', 'CC')))
    assert_rejected(replay(tmp_path / 'out', source, '--reduce', 'floating'),
                    '--reduce floating needs an input of --mode R or RC')


# NOTE: the input gives the mode, so the options that need capacitances are checked against it, as a live run
#       checks them against --mode: either coupling policy, and the device capacitance checks, also of an input with
#       the device layer shapes, which a black-box preparation from the layout saves. A replay without them is the
#       control
@pytest.mark.parametrize('options,reason', [
    ((), None),
    (('--coupling', 'coupled'), '--coupling needs an input of --mode C, CC or RC'),
    (('--coupling', 'grounded'), '--coupling needs an input of --mode C, CC or RC'),
    (('--check-device-caps',), '--check-device-caps needs an input of --mode C, CC or RC'),
])
def test_capacitance_options_need_an_input_of_capacitances(tmp_path: Path, prepared_inputs: Callable[..., bytes],
                                                           options: Tuple[str, ...], reason: Optional[str]):
    source = tmp_path / 'input.pb'
    source.write_bytes(prepared_inputs(NFET, ('--mode', 'R', '--layout', NFET.gds_path, '--blackbox', 'y')))
    assert read_pex_input(source).HasField('device_layer_shapes')
    run = replay(tmp_path / 'out', source, *options)
    if reason is None:
        assert run.code == 0, run.output
        assert run.written()
    else:
        assert_rejected(run, reason)


def rewritten_input(tmp_path: Path, source: bytes, change: Callable[[PEXInput], None]) -> Path:
    """
    :return: the input with the change, sealed as a separate producer could
    """
    message = PEXInput.FromString(source)
    change(message)
    seal(message)
    return write_pex_input(tmp_path / 'changed.pb', message)


def without_net(name: str) -> Callable[[PEXInput], None]:
    def change(message: PEXInput):
        requests = message.r_extraction_request.net_extraction_requests
        index = next(index for index, request in enumerate(requests) if request.net_name == name)
        del requests[index]
    return change


# NOTE: a preparation from the layout requests each net with shapes on the extracted layers or a device terminal,
#       which the replay extracts and the netlist has, so a request without one would leave it out silently: the
#       gate with its shapes, the bulk on the substrate without any, and all nets. The unchanged input is the
#       control, and a net without either (varactor in test_resistances_of_an_input_are_those_of_its_layout) has none
@pytest.mark.parametrize('change,reason', [
    (None, None),
    (without_net('G'), 'it lacks the nets G,'),
    (without_net('sky130_gnd'), 'it lacks the nets sky130_gnd,'),
    (lambda m: m.r_extraction_request.ClearField('net_extraction_requests'), 'it lacks the nets D, G, S, sky130_gnd,'),
])
def test_request_has_each_net_with_shapes_or_device_terminals(tmp_path: Path, prepared_inputs: Callable[..., bytes],
                                                              change: Optional[Callable[[PEXInput], None]],
                                                              reason: Optional[str]):
    source = prepared_inputs(NFET, ('--mode', 'R'))
    run = replay(tmp_path / 'out', rewritten_input(tmp_path, source, change or (lambda m: None)))
    if reason is None:
        assert run.code == 0, run.output
        networks = read_pex_result(run.result_path).top_cell_extraction_result.r_result.networks
        assert {'D', 'G', 'S'} <= {network.net_name for network in networks}
    else:
        assert_rejected(run, reason)


# NOTE: an unconnected device terminal refers to no net, ID 0, so the request needs none for it
def test_request_needs_no_net_for_an_unconnected_terminal(tmp_path: Path, prepared_inputs: Callable[..., bytes]):
    source = tmp_path / 'input.pb'
    source.write_bytes(prepared_inputs(UNCONNECTED_BULK, ('--mode', 'R')))
    devices = snapshot_top_circuit(read_pex_input(source).connectivity).devices
    assert any(net_id == 0 for device in devices for net_id in device.terminal_net_ids)
    run = replay(tmp_path / 'out', source)
    assert run.code == 0, run.output


def conductor(message: PEXInput, name: str) -> RExtractionLayers.Conductor:
    return next(entry for entry in message.r_extraction_request.layers.conductors
                if entry.layer.canonical_layer_name == name)


def via(message: PEXInput, name: str) -> RExtractionLayers.Via:
    return next(entry for entry in message.r_extraction_request.layers.vias if entry.layer.lvs_layer_name == name)


def swap_ends(entry: RExtractionLayers.Via):
    bottom, top = entry.bottom_conductor.id, entry.top_conductor.id
    entry.bottom_conductor.id, entry.top_conductor.id = top, bottom


def tie_tap_to(name: str) -> Callable[[PEXInput], None]:
    def change(message: PEXInput):
        message.r_extraction_request.tap_connections[0].conductor.CopyFrom(conductor(message, name).layer)
    return change


# NOTE: the request has the resistances of the conductors and vias that the technology gives the extracted layers,
#       so it must not contradict it, even where it keeps its own contract (see check_request): in a sheet
#       resistance, also by the least amount, which the same computation from the same technology never gives, in the
#       kind of a conductor, a via resistance or the conductors a via joins, or a tap connection to another conductor
#       than that of the technology. The unchanged input is the control
@pytest.mark.parametrize('change,reason', [
    (None, None),
    (lambda m: setattr(conductor(m, 'li1'), 'sheet_resistance_ohm_per_square', 25.6),
     'resistances of li1 (LVS li_con)'),
    (lambda m: setattr(conductor(m, 'li1'), 'sheet_resistance_ohm_per_square',
                       math.nextafter(conductor(m, 'li1').sheet_resistance_ohm_per_square, math.inf)),
     'resistances of li1 (LVS li_con)'),
    (lambda m: setattr(conductor(m, 'poly'), 'kind', RExtractionLayers.Conductor.KIND_WELL),
     'resistances of poly (LVS poly_con)'),
    (lambda m: setattr(via(m, 'licon_poly_con'), 'resistance_ohm_um2', 2 * via(m, 'licon_poly_con').resistance_ohm_um2),
     'resistances of licon1 (LVS licon_poly_con)'),
    (lambda m: swap_ends(via(m, 'licon_nsd_con')), 'resistances of licon1 (LVS licon_nsd_con)'),
    (tie_tap_to('poly'), 'in the tap connection of licon_ptap_con to poly'),
])
def test_request_has_the_resistances_of_the_technology(tmp_path: Path, prepared_inputs: Callable[..., bytes],
                                                       change: Optional[Callable[[PEXInput], None]],
                                                       reason: Optional[str]):
    source = prepared_inputs(NFET, ('--mode', 'R'))
    run = replay(tmp_path / 'out', rewritten_input(tmp_path, source, change or (lambda m: None)))
    if reason is None:
        assert run.code == 0, run.output
    else:
        assert_rejected(run, reason)


def net_shapes(message: PEXInput, net_name: str, lvs_layer_name: str) -> LayerRegion:
    request = next(request for request in message.r_extraction_request.net_extraction_requests
                   if request.net_name == net_name)
    return next(entry for entry in request.region_by_layer if entry.layer.lvs_layer_name == lvs_layer_name)


def gate_shapes(change: Callable[[LayerRegion, PEXInput], None]) -> Callable[[PEXInput], None]:
    return lambda message: change(net_shapes(message, 'G', 'li_con'), message)


def shift(entry: LayerRegion):
    for point in entry.region.shapes[0].polygon.hull_points:
        point.x += 1


def at_layout_bounds(region: Region, message: PEXInput, side: str, offset: int, polygon: bool,
                     heights: Optional[Tuple[int, int]] = None):
    """
    Replace the shapes of the region with one rectangle, a box or a polygon, 100 grid units wide, on the side ('left'
    or 'right') of the layout bounds of the saved geometry, beyond them by the offset

    :param heights: the bottom and top of the rectangle, those of the shapes of the region if None
    """
    bounds = message.extraction_geometry.layout_bounds
    if heights is None:
        shapes = ShapesConverter(dbu=message.r_extraction_request.database_unit_um).klayout_region(region).bbox()
        heights = shapes.bottom, shapes.top
    bottom, top = heights
    left = bounds.lower_left.x - offset if side == 'left' else bounds.upper_right.x + offset - 100
    right = left + 100
    region.ClearField('shapes')
    shape = region.shapes.add()
    if polygon:
        shape.kind = Shape.SHAPE_KIND_POLYGON
        for x, y in ((left, bottom), (left, top), (right, top), (right, bottom)):
            shape.polygon.hull_points.add(x=x, y=y)
    else:
        shape.kind = Shape.SHAPE_KIND_BOX
        shape.box.lower_left.x, shape.box.lower_left.y = left, bottom
        shape.box.upper_right.x, shape.box.upper_right.y = right, top


def alone_on(net_name: str, lvs_layer_name: str, conductor_name: str) -> Callable[[PEXInput], None]:
    """
    :return: a change that puts the shapes of the net on the LVS layer on the ID of the conductor, without those of the
             net there, which would be a second region of the layer (see check_request)
    """
    def change(message: PEXInput):
        request = next(request for request in message.r_extraction_request.net_extraction_requests
                       if request.net_name == net_name)
        target_id = conductor(message, conductor_name).layer.id
        indexes = [index for index, entry in enumerate(request.region_by_layer) if entry.layer.id == target_id]
        moved, = [entry for entry in request.region_by_layer if entry.layer.lvs_layer_name == lvs_layer_name]
        moved.layer.id = target_id
        for index in reversed(indexes):
            del request.region_by_layer[index]
    return change


# NOTE: the request has the shapes of each net on each of its layers as the saved geometry has them, on the one
#       layer ID of their GDS pair, so it must neither leave out the shapes of the gate, all or but its name, nor put
#       them on the ID of another layer (poly, of the gate too, whose own shapes leave it), on another layer, or by
#       a grid unit elsewhere. All but its name leaves out the gate terminal too, which the replay finds first, as it
#       needs no shapes. Neither may they reach beyond the layout bounds, like the terminals
#       (see test_request_has_no_terminal_beyond_the_layout_bounds). An ID of no layer of the request, or a second
#       region of a layer, is no valid request (see check_request). The unchanged input is the control
@pytest.mark.parametrize('change,reason', [
    (None, None),
    (lambda m: next(request for request in m.r_extraction_request.net_extraction_requests
                    if request.net_name == 'G').ClearField('region_by_layer'),
     'it lacks the shapes of net G on LVS layer li_con, net G on LVS layer licon_poly_con, '
     'net G on LVS layer poly_con'),
    (lambda m: [request.Clear() or setattr(request, 'net_name', 'G')
                for request in m.r_extraction_request.net_extraction_requests if request.net_name == 'G'],
     'it lacks the device terminals G of device $1 among those of its nets'),
    (alone_on('G', 'li_con', 'poly'), 'of the shapes of net G on LVS layer li_con differs from'),
    (gate_shapes(lambda entry, m: setattr(entry.layer, 'canonical_layer_name', 'met1')),
     'it has the shapes of net G on LVS layer li_con on met1 rather than li1'),
    (gate_shapes(lambda entry, m: shift(entry)),
     'it has the shapes of net G on LVS layer li_con that differ from those of the saved geometry'),
    (gate_shapes(lambda entry, m: at_layout_bounds(entry.region, m, 'right', 1, True)),
     'it has the shapes of net G on LVS layer li_con outside the layout bounds of the saved geometry'),
    (gate_shapes(lambda entry, m: at_layout_bounds(entry.region, m, 'left', 2 ** 32, False)),
     'it has the shapes of net G on LVS layer li_con outside the layout bounds of the saved geometry'),
])
def test_request_has_the_shapes_of_the_saved_geometry(tmp_path: Path, prepared_inputs: Callable[..., bytes],
                                                      change: Optional[Callable[[PEXInput], None]],
                                                      reason: Optional[str]):
    source = prepared_inputs(NFET, ('--mode', 'R'))
    run = replay(tmp_path / 'out', rewritten_input(tmp_path, source, change or (lambda m: None)))
    if reason is None:
        assert run.code == 0, run.output
    else:
        assert_rejected(run, reason)


def gate_net(message: PEXInput) -> RNetExtractionRequest:
    return next(request for request in message.r_extraction_request.net_extraction_requests
                if request.net_name == 'G')


def gate_pins(message: PEXInput, of_net: bool = True, of_request: bool = False) -> List[Pin]:
    """The pins of the gate, among those of its net, which the extraction takes, and among those of the request"""
    pins = list(gate_net(message).pins) if of_net else []
    if of_request:
        pins += [pin for pin in message.r_extraction_request.pins if pin.net_name == 'G']
    return pins


def gate_pin_layers(message: PEXInput, with_request: bool) -> List[LayerRef]:
    """The layers of the pins of the gate, of its net, and those of the request too (see gate_pins)"""
    return [pin.layer for pin in gate_pins(message, of_request=with_request)]


def gate_terminal_layers(message: PEXInput, with_request: bool) -> List[LayerRef]:
    """The layers of the regions of the gate terminal, of its net, and those of the request too"""
    layers = [entry.layer for terminal in gate_net(message).device_terminals for entry in terminal.region_by_layer]
    if with_request:
        layers += [entry.layer for device in message.r_extraction_request.devices for terminal in device.terminals
                   if terminal.net_name == 'G' for entry in terminal.region_by_layer]
    return layers


def on_gate(layers: Callable[[PEXInput, bool], List[LayerRef]], with_request: bool,
            change: Callable[[LayerRef, PEXInput], None]) -> Callable[[PEXInput], None]:
    def apply(message: PEXInput):
        references = layers(message, with_request)
        assert references
        for reference in references:
            change(reference, message)
    return apply


def layer_id_of(name: Optional[str]) -> Callable[[LayerRef, PEXInput], None]:
    """
    :param name: of the conductor whose ID the layer gets, None for an ID of no layer
    """
    return lambda reference, message: setattr(reference, 'id', 50001 if name is None else
                                              conductor(message, name).layer.id)


# NOTE: the extraction attaches a pin or device terminal to the shapes on its layer ID only, so it must be on the ID of
#       the layer it names, as the gate pin on li1 and the gate terminal on poly: neither an ID of no layer, where it
#       would be none without notice, in the copy of the net that the extraction takes alone or in that of the request
#       too, nor the ID of another layer, nor a layer of other names than those of its GDS pair, an LVS name on a
#       terminal included. A pin has the LVS name of its GDS pair (li_vpp), rather than that of the shapes (li_con).
#       The order of the shapes doesn't matter. The unchanged input is the control
@pytest.mark.parametrize('change,reason', [
    (None, None),
    (lambda m: gate_net(m).region_by_layer.reverse(), None),
    (on_gate(gate_pin_layers, False, layer_id_of(None)),
     'the layer ID 50001 of the pin G among the pins of net G differs from'),
    (on_gate(gate_pin_layers, True, layer_id_of(None)), 'the layer ID 50001 of the pin G of net G differs from'),
    (on_gate(gate_pin_layers, False, layer_id_of('poly')), 'of the pin G among the pins of net G differs from'),
    (on_gate(gate_pin_layers, False, lambda reference, m: setattr(reference, 'canonical_layer_name', 'met1')),
     'the pin G among the pins of net G is on met1 (LVS li_vpp) rather than li1 (LVS li_vpp)'),
    (on_gate(gate_terminal_layers, False, layer_id_of(None)), 'has the layer ID 50001, which poly lacks'),
    (on_gate(gate_terminal_layers, True, layer_id_of(None)), 'has the layer ID 50001, which poly lacks'),
    (on_gate(gate_terminal_layers, False, layer_id_of('li1')), 'which is the one of li1'),
    (on_gate(gate_terminal_layers, False, lambda reference, m: setattr(reference, 'lvs_layer_name', 'poly_con')),
     'is on no layer of the technology, by its name alone'),
])
def test_request_has_the_layers_of_pins_and_terminals(tmp_path: Path, prepared_inputs: Callable[..., bytes],
                                                      change: Optional[Callable[[PEXInput], None]],
                                                      reason: Optional[str]):
    source = prepared_inputs(NFET, ('--mode', 'R'))
    run = replay(tmp_path / 'out', rewritten_input(tmp_path, source, change or (lambda m: None)))
    if reason is None:
        control = tmp_path / 'control.pb'
        control.write_bytes(source)
        assert_same_netlists(replay(tmp_path / 'control', control), run)
    else:
        assert_rejected(run, reason)


def terminal_copies(message: PEXInput, name: str, of_devices: bool = True, of_nets: bool = True) \
        -> List[Device.Terminal]:
    """
    :return: the copies of the device terminal of the name: that of its net, which the extraction takes, and that of
             its device
    """
    request = message.r_extraction_request
    copies = [terminal for net in request.net_extraction_requests for terminal in net.device_terminals
              if terminal.name == name] if of_nets else []
    if of_devices:
        copies += [terminal for device in request.devices for terminal in device.terminals if terminal.name == name]
    assert copies
    return copies


def move_terminal(name: str, dx: int, of_devices: bool = True) -> Callable[[PEXInput], None]:
    def change(message: PEXInput):
        for terminal in terminal_copies(message, name, of_devices):
            assert terminal.region_by_layer
            for entry in terminal.region_by_layer:
                for shape in entry.region.shapes:
                    points = (shape.box.lower_left, shape.box.upper_right) if shape.kind == Shape.SHAPE_KIND_BOX \
                        else shape.polygon.hull_points
                    for point in points:
                        point.x += dx
    return change


def split_terminal(name: str) -> Callable[[PEXInput], None]:
    """
    :return: a change that splits each region of the terminal into its right part and its left half, which the right
             part overlaps by a grid unit
    """
    def change(message: PEXInput):
        converter = ShapesConverter(dbu=message.r_extraction_request.database_unit_um)
        for terminal in terminal_copies(message, name):
            for entry in terminal.region_by_layer:
                region = converter.klayout_region(entry.region)
                box = region.bbox()
                middle = box.center().x
                entry.region.ClearField('shapes')
                for part in (kdb.Box(middle - 1, box.bottom, box.right, box.top),
                             kdb.Box(box.left, box.bottom, middle, box.top)):
                    converter.klayout_region_to_pb(region & kdb.Region(part), entry.region)
                assert len(entry.region.shapes) == 2
    return change


def terminal_on(name: str, conductor_name: str) -> Callable[[PEXInput], None]:
    def change(message: PEXInput):
        layer = conductor(message, conductor_name).layer
        for terminal in terminal_copies(message, name):
            for entry in terminal.region_by_layer:
                entry.layer.CopyFrom(LayerRef(id=layer.id, canonical_layer_name=layer.canonical_layer_name))
    return change


def terminal_on_layer_the_request_lacks(name: str, canonical_layer_name: str) -> Callable[[PEXInput], None]:
    """
    :return: a change that puts the regions of the terminal onto a layer of the name that the request lacks, with an ID
             that none of its layers has, as a preparation does
    """
    def change(message: PEXInput):
        request = message.r_extraction_request
        layers = [*(entry.layer for entry in request.layers.conductors),
                  *(entry.layer for entry in request.layers.vias),
                  *(entry.tap_layer for entry in request.tap_connections)]
        assert canonical_layer_name not in {layer.canonical_layer_name for layer in layers}
        layer = LayerRef(id=max(layer.id for layer in layers) + 1, canonical_layer_name=canonical_layer_name)
        for terminal in terminal_copies(message, name):
            for entry in terminal.region_by_layer:
                entry.layer.CopyFrom(layer)
    return change


def without_terminal(name: str, of_devices: bool = True) -> Callable[[PEXInput], None]:
    def change(message: PEXInput):
        request = message.r_extraction_request
        lists = [net.device_terminals for net in request.net_extraction_requests]
        if of_devices:
            lists += [device.terminals for device in request.devices]
        for terminals in lists:
            for index in reversed([index for index, terminal in enumerate(terminals) if terminal.name == name]):
                del terminals[index]
    return change


def repeat_terminal(name: str) -> Callable[[PEXInput], None]:
    def change(message: PEXInput):
        terminal, = terminal_copies(message, name, of_devices=False)
        net = next(net for net in message.r_extraction_request.net_extraction_requests
                   if net.net_name == terminal.net_name)
        net.device_terminals.add().CopyFrom(terminal)
    return change


def set_terminal(terminal_name: str, of_devices: bool, of_nets: bool, **values: object) -> Callable[[PEXInput], None]:
    def change(message: PEXInput):
        for terminal in terminal_copies(message, terminal_name, of_devices, of_nets):
            for field, value in values.items():
                setattr(terminal, field, value)
    return change


def unconnected_terminal(message: PEXInput):
    """Add the terminal that the top circuit leaves unconnected to the device terminals of a net"""
    circuit = snapshot_top_circuit(message.connectivity)
    device, index = next((device, index) for device in circuit.devices
                         for index, net_id in enumerate(device.terminal_net_ids) if net_id == 0)
    device_class = next(c for c in message.connectivity.device_classes if c.id == device.device_class_id)
    net = message.r_extraction_request.net_extraction_requests[0]
    net.device_terminals.add(device_id=device.id, terminal_id=index, name=device_class.terminal_names[index],
                             net_name=net.net_name)


# NOTE: the request has the device terminals of the top circuit, with the regions that the shapes of the terminals in
#       the saved geometry give, as a preparation puts them (see device_terminal_regions), in each copy, those of the
#       nets, which the extraction takes, and those of the devices (#975). An input that another producer changed and
#       sealed again would extract the nfet without its gate resistor, where it moves the gate on poly by 100000,
#       beyond the layout bounds, or leaves the terminal out, or a different result, where it moves it by a grid unit
#       or puts it on another layer (li1), or contacts the gate at the center of its box rather than along a line, as
#       a terminal of no particular kind, or the source along a line, as a MOSFET gate, or the drain across its area, as
#       a plate of a MIM capacitor, or such a plate at the center of its box. A replay rejects it, naming the
#       device, the terminal and what differs, in either mode, also where the change is in the copy of the net alone.
#       Neither may it repeat a terminal, add one of an unknown device, or of an unknown terminal, or one the top
#       circuit leaves unconnected, or name or connect a terminal otherwise. The unchanged input is the control
@pytest.mark.parametrize('mode', ['R', 'RC'])
@pytest.mark.parametrize('design,change,reason', [
    (NFET, None, None),
    (NFET, move_terminal('G', 1),
     'the terminal G of device $1 has a region on poly that differs from the saved geometry'),
    (NFET, move_terminal('G', 100000),
     'the terminal G of device $1 has a region on poly outside the layout bounds of the saved geometry'),
    (NFET, move_terminal('G', 1, of_devices=False),
     'the terminal G of device $1 among the device terminals of net G has a region on poly that differs from the '
     'saved geometry'),
    (NFET, without_terminal('G'), 'it lacks the device terminals G of device $1 among those of its devices'),
    (NFET, without_terminal('G', of_devices=False),
     'it lacks the device terminals G of device $1 among those of its nets'),
    (NFET, terminal_on('G', 'li1'),
     'the terminal G of device $1 has a region on li1 that the saved geometry lacks, lacks the region on poly of the '
     'saved geometry'),
    (NFET, repeat_terminal('G'),
     'the terminal G of device $1 among the device terminals of net G is there more than once'),
    (NFET, set_terminal('G', False, True, device_id=2),
     'the terminal G of device 2 among the device terminals of net G refers to a device that the top circuit lacks'),
    (NFET, set_terminal('G', True, False, device_id=2), 'the terminal G of device $1 refers to device 2'),
    (NFET, set_terminal('G', False, True, terminal_id=4),
     'has the terminal ID 4, which its device lacks, valid IDs: 0 to 3'),
    (NFET, set_terminal('G', True, True, name='D'),
     'the terminal D of device $1 has the terminal ID 1, of terminal G'),
    (NFET, set_terminal('G', True, False, net_name='D'), 'the terminal G of device $1 is on net D rather than G'),
    (NFET, set_terminal('G', False, True, net_name='D'),
     'the terminal G of device $1 among the device terminals of net G is on net D'),
    (NFET, set_terminal('G', True, True, kind=Device.Terminal.KIND_UNSPECIFIED),
     'the terminal G of device $1 is of kind KIND_UNSPECIFIED rather than KIND_MOSFET_GATE'),
    (NFET, set_terminal('S', False, True, kind=Device.Terminal.KIND_MOSFET_GATE),
     'the terminal S of device $1 among the device terminals of net S is of kind KIND_MOSFET_GATE rather than '
     'KIND_UNSPECIFIED'),
    (MIM_CAP, set_terminal('A', True, True, kind=Device.Terminal.KIND_UNSPECIFIED),
     'is of kind KIND_UNSPECIFIED rather than KIND_MIM_CAPACITOR_PLATE'),
    (NFET, set_terminal('D', True, True, kind=Device.Terminal.KIND_MIM_CAPACITOR_PLATE),
     'the terminal D of device $1 is of kind KIND_MIM_CAPACITOR_PLATE rather than KIND_UNSPECIFIED'),
    (UNCONNECTED_BULK, unconnected_terminal, 'is unconnected in the top circuit'),
])
def test_request_has_the_device_terminals_of_the_saved_geometry(tmp_path: Path, prepared_inputs: Callable[..., bytes],
                                                                mode: str, design: Design,
                                                                change: Optional[Callable[[PEXInput], None]],
                                                                reason: Optional[str]):
    source = prepared_inputs(design, ('--mode', mode))
    run = replay(tmp_path / 'out', rewritten_input(tmp_path, source, change or (lambda m: None)))
    if reason is None:
        control = tmp_path / 'control.pb'
        control.write_bytes(source)
        assert_same_netlists(replay(tmp_path / 'control', control), run)
    else:
        assert_rejected(run, reason)


def lvsdb_with_gds_pair(path: Path, design: Design, lvs_layer_name: str, gds_pair: Tuple[int, int]) -> Path:
    """
    :return: the path of the copy of the LVS database of the design, in which the LVS layer has the GDS pair
    """
    with gzip.open(design.lvsdb_path, 'rt', encoding='utf-8', newline='') as file:
        text = file.read()
    declaration = f" L({lvs_layer_name})\n"
    assert text.count(declaration) == 1
    with gzip.open(path, 'wt', encoding='utf-8', newline='') as file:
        file.write(text.replace(declaration, f" L({lvs_layer_name} '{gds_pair[0]}/{gds_pair[1]}')\n"))
    return path


# NOTE: the ports of the IHP inductor are on an LVS layer that the technology doesn't name (ind2_ports), so a
#       preparation puts them where they overlap or abut a conductor of their nets (TopMetal2), also where the LVS
#       database has a GDS pair for that layer, which the saved geometry doesn't record (#975): here that of TopMetal1,
#       which their nets lack there. So the extraction, and a replay of the input that it saves, give the netlist of
#       the LVS database without the GDS pair. A replay rejects a request with the ports on TopMetal1, where a
#       preparation put them that took the GDS pair of the LVS database, though the layout has no TopMetal1. The mode
#       changes neither where the ports are nor the shapes of the request, which come from the LVS layers that the
#       technology names alone
def test_terminals_on_unnamed_lvs_layers_are_on_their_nets(tmp_path: Path):
    tech = TechInfo.from_catalog(PDK.IHP_SG13G2.config.tech_catalog_path, None)
    lvsdb_path = lvsdb_with_gds_pair(tmp_path / 'ports.lvsdb.gz', INDUCTOR, 'ind2_ports',
                                     tech.gds_pair_for_computed_layer_name['topmetal1_con'])
    source = tmp_path / 'input.pb'
    extracted = extract(tmp_path / 'extracted', INDUCTOR, *OPTIONS, '--mode', 'R', '--out-pex-input', str(source),
                        lvsdb_path=str(lvsdb_path))
    assert_same_netlists(extract(tmp_path / 'expected', INDUCTOR, *OPTIONS, '--mode', 'R'), extracted)
    assert_same_netlists(extracted, replay(tmp_path / 'replayed', source))
    assert_rejected(replay(tmp_path / 'rejected',
                           rewritten_input(tmp_path, source.read_bytes(),
                                           terminal_on_layer_the_request_lacks('inductor_1', 'TopMetal1'))),
                    'the terminal inductor_1 of device $1 has a region on TopMetal1 that the saved geometry lacks, '
                    'lacks the region on TopMetal2 of the saved geometry')


# NOTE: the saved geometry splits the shapes of a terminal into simple polygons, and a request needn't split them
#       alike: the area of a region counts, whatever polygons it is split into, overlapping or not. The extraction
#       attaches the terminal to each of them, though their edges change its tessellation, and with it, for RC, how
#       the capacitances of a wire distribute among its nodes
@pytest.mark.parametrize('mode', ['R', 'RC'])
def test_request_may_split_the_regions_of_device_terminals(tmp_path: Path, prepared_inputs: Callable[..., bytes],
                                                           mode: str):
    run = replay(tmp_path / 'out', rewritten_input(tmp_path, prepared_inputs(NFET, ('--mode', mode)),
                                                   split_terminal('G')))
    assert run.code == 0, run.output
    assert run.written()


def terminal_at_layout_bounds(name: str, side: str, offset: int, polygon: bool) -> Callable[[PEXInput], None]:
    def change(message: PEXInput):
        for terminal in terminal_copies(message, name):
            for entry in terminal.region_by_layer:
                at_layout_bounds(entry.region, message, side, offset, polygon)
    return change


# NOTE: a preparation has no shapes beyond the layout bounds, around which the input keeps the geometry operations
#       within the coordinates of KLayout (#959). Beyond them, its booleans can hang or fail, and from 2³¹ on, it
#       can't represent a coordinate, which protobuf can. So a replay rejects a terminal a grid unit beyond the bounds
#       on either side, as a box or a polygon, in either mode, also 2³² beyond them, rather than failing in KLayout.
#       On the bounds, it compares the region with the saved geometry, from which it differs
@pytest.mark.parametrize('mode', ['R', 'RC'])
@pytest.mark.parametrize('polygon', [False, True], ids=['box', 'polygon'])
@pytest.mark.parametrize('side,offset,reason', [
    ('left', 0, 'the terminal G of device $1 has a region on poly that differs from the saved geometry'),
    ('left', 1, 'the terminal G of device $1 has a region on poly outside the layout bounds of the saved geometry'),
    ('left', 2 ** 32, 'the terminal G of device $1 has a region on poly outside the layout bounds'),
    ('right', 0, 'the terminal G of device $1 has a region on poly that differs from the saved geometry'),
    ('right', 1, 'the terminal G of device $1 has a region on poly outside the layout bounds of the saved geometry'),
    ('right', 2 ** 32, 'the terminal G of device $1 has a region on poly outside the layout bounds'),
])
def test_request_has_no_terminal_beyond_the_layout_bounds(tmp_path: Path, prepared_inputs: Callable[..., bytes],
                                                          mode: str, polygon: bool, side: str, offset: int,
                                                          reason: str):
    change = terminal_at_layout_bounds('G', side, offset, polygon)
    run = replay(tmp_path / 'out', rewritten_input(tmp_path, prepared_inputs(NFET, ('--mode', mode)), change))
    assert_rejected(run, reason)


def gate_pins_at_layout_bounds(part: str, copies: str, side: str, offset: int) -> Callable[[PEXInput], None]:
    """
    :param part: 'label' to put the label point of each pin, 'region' to give each pin a region of one box of the height
                 of the layout bounds, on the side ('left' or 'right') of the layout bounds, beyond them by the offset
    :param copies: of the pins to change: 'net', those of the net, which the extraction takes, 'request', those of the
                   request, or 'both'
    """
    def change(message: PEXInput):
        bounds = message.extraction_geometry.layout_bounds
        pins = gate_pins(message, of_net=copies != 'request', of_request=copies != 'net')
        assert pins
        for pin in pins:
            if part == 'label':
                pin.label_point.x = bounds.lower_left.x - offset if side == 'left' else bounds.upper_right.x + offset
            else:
                at_layout_bounds(pin.pin_region, message, side, offset, False,
                                 (bounds.lower_left.y, bounds.upper_right.y))
    return change


# NOTE: a preparation takes the labels on pin shapes and metal as pins, so their label points are within the layout
#       bounds, as are their regions, which it leaves empty. The extraction converts the pins of the nets, and the
#       report of the request those of the request, to the coordinates of KLayout, which can't represent 2³¹ and more
#       (#1010). So a replay rejects a label point or region a grid unit beyond the bounds, on either side, in either
#       copy, which it checks in turn, also 2³² beyond them, rather than extracting with a pin elsewhere or failing in
#       KLayout. On the bounds, it accepts them. The unchanged input is the control
@pytest.mark.parametrize('part,copies,side,offset,reason', [
    (None, None, None, None, None),
    ('label', 'both', 'left', 0, None),
    ('label', 'both', 'left', 1,
     'the pin G of net G has its label point outside the layout bounds of the saved geometry'),
    ('label', 'net', 'right', 0, None),
    ('label', 'net', 'right', 1,
     'the pin G among the pins of net G has its label point outside the layout bounds of the saved geometry'),
    ('label', 'request', 'right', 1, 'the pin G of net G has its label point outside the layout bounds'),
    ('label', 'both', 'right', 2 ** 32, 'the pin G of net G has its label point outside the layout bounds'),
    ('region', 'both', 'left', 0, None),
    ('region', 'net', 'left', 1,
     'the pin G among the pins of net G has its region outside the layout bounds of the saved geometry'),
    ('region', 'request', 'right', 1, 'the pin G of net G has its region outside the layout bounds'),
    ('region', 'both', 'left', 2 ** 32, 'the pin G of net G has its region outside the layout bounds'),
])
def test_request_has_no_pin_beyond_the_layout_bounds(tmp_path: Path, prepared_inputs: Callable[..., bytes],
                                                     part: Optional[str], copies: Optional[str], side: Optional[str],
                                                     offset: Optional[int], reason: Optional[str]):
    change = (lambda m: None) if part is None else gate_pins_at_layout_bounds(part, copies, side, offset)
    run = replay(tmp_path / 'out', rewritten_input(tmp_path, prepared_inputs(NFET, ('--mode', 'R')), change))
    if reason is None:
        assert run.code == 0, run.output
        assert run.written()
    else:
        assert_rejected(run, reason)


def with_other_kind(shape: Shape):
    """Give the shape the other kind than that of its coordinates"""
    shape.kind = Shape.SHAPE_KIND_POLYGON if shape.kind == Shape.SHAPE_KIND_BOX else Shape.SHAPE_KIND_BOX


def gate_pin_regions_of_other_kind(copies: str, offset: int) -> Callable[[PEXInput], None]:
    """
    :return: a change that gives the pins of the gate in the copies (see gate_pins_at_layout_bounds) a region of a box,
             beyond the right side of the layout bounds by the offset, of the kind of a polygon
    """
    def change(message: PEXInput):
        gate_pins_at_layout_bounds('region', copies, 'right', offset)(message)
        for pin in gate_pins(message, of_net=copies != 'request', of_request=copies != 'net'):
            with_other_kind(pin.pin_region.shapes[0])
    return change


def without_coordinates(message: PEXInput):
    shape = net_shapes(message, 'G', 'li_con').region.shapes[0]
    shape.ClearField('box' if shape.WhichOneof('shape') == 'box' else 'polygon')


# NOTE: the kind of a shape selects its coordinates, a box or a polygon, so a check that reads those of its kind reads
#       nothing of the others, which may be beyond the layout bounds (#1010): a pin region of a box beyond them by a
#       grid unit of the kind of a polygon, which has no points, in either copy. So a replay rejects a shape of another
#       kind than its coordinates, also within the bounds, and one without coordinates, of a pin region or the shapes of
#       a net, which the same check reads
@pytest.mark.parametrize('change,reason', [
    pytest.param(gate_pin_regions_of_other_kind('net', 1),
                 'the pin G among the pins of net G has its region of kind polygon with the coordinates of a box',
                 id='net pin beyond'),
    pytest.param(gate_pin_regions_of_other_kind('request', 1),
                 'the pin G of net G has its region of kind polygon with the coordinates of a box',
                 id='request pin beyond'),
    pytest.param(gate_pin_regions_of_other_kind('both', -200),
                 'the pin G of net G has its region of kind polygon with the coordinates of a box', id='pins within'),
    pytest.param(gate_shapes(lambda entry, m: with_other_kind(entry.region.shapes[0])),
                 'it has the shapes of net G on LVS layer li_con of kind box with the coordinates of a polygon',
                 id='net shapes of other kind'),
    pytest.param(without_coordinates,
                 'it has the shapes of net G on LVS layer li_con of kind polygon with no coordinates',
                 id='net shapes without coordinates'),
])
def test_request_has_shapes_of_their_kind(tmp_path: Path, prepared_inputs: Callable[..., bytes],
                                          change: Callable[[PEXInput], None], reason: str):
    run = replay(tmp_path / 'out', rewritten_input(tmp_path, prepared_inputs(NFET, ('--mode', 'R')), change))
    assert_rejected(run, reason)


def translate(message: Message, offset: int):
    """Move each point of the message, and of the messages within it, to the right by the offset"""
    if isinstance(message, (Point, Point2D)):
        message.x += offset
        return
    for field, value in message.ListFields():
        if field.message_type is not None:
            assert not field.message_type.GetOptions().map_entry
            for nested in (value if field.is_repeated else (value,)):
                translate(nested, offset)


def gate_labels_near_the_coordinate_limit(margin: int, copies: str) -> Callable[[PEXInput], None]:
    """
    :return: a change that moves the geometry and request right, with a side halo of one grid unit, up to the margin
             below the largest native coordinate, and the label points of the pins of the gate in the copies
             (see gate_pins_at_layout_bounds) to the right side of the layout bounds
    """
    def change(message: PEXInput):
        geometry = message.extraction_geometry
        message.settings.side_halo_um = geometry.database_unit_um
        offset = NATIVE_COORDINATE_MAX - margin - geometry.layout_bounds.upper_right.x
        translate(geometry, offset)
        translate(message.r_extraction_request, offset)
        for pin in gate_pins(message, of_net=copies != 'request', of_request=copies != 'net'):
            pin.label_point.x = geometry.layout_bounds.upper_right.x
    return change


# NOTE: a side halo of one grid unit lets the layout bounds come up to three grid units below the end of the native
#       coordinates (see check_side_halo), closer than the markers of the report extend around a label point on them
#       (#1010): five grid units below their end, the marker of the request copy fits, four below, it would end beyond
#       them, as would that of a pin node of the copy of the net, also three below. So the report cuts the markers at
#       the end of the native coordinates
@pytest.mark.parametrize('margin,copies', [(5, 'request'), (4, 'request'), (4, 'both'), (3, 'both')])
def test_report_marks_pins_near_the_coordinate_limit(tmp_path: Path, prepared_inputs: Callable[..., bytes],
                                                     margin: int, copies: str):
    change = gate_labels_near_the_coordinate_limit(margin, copies)
    run = replay(tmp_path / 'out', rewritten_input(tmp_path, prepared_inputs(NFET, ('--mode', 'R')), change))
    assert run.code == 0, run.output
    assert run.written()


PTAP = Design(PDKName.SKY130A, ('test_patterns', 'r_ptap_li1_m1_two_wires.gds.gz'))


def move_tap_shapes(message: PEXInput, identifier: Optional[int]):
    """Put the shapes on the tap layer on another layer ID, or leave them out without one"""
    tap_layer_id = message.r_extraction_request.tap_connections[0].tap_layer.id
    for request in message.r_extraction_request.net_extraction_requests:
        entries: List[LayerRegion] = []
        for entry in request.region_by_layer:
            if entry.layer.id == tap_layer_id and identifier is None:
                continue
            entries.append(LayerRegion())
            entries[-1].CopyFrom(entry)
            if entry.layer.id == tap_layer_id:
                entries[-1].layer.id = identifier
        request.ClearField('region_by_layer')
        request.region_by_layer.extend(entries)


def tap_layer_id(identifier: int) -> Callable[[PEXInput], None]:
    def change(message: PEXInput):
        move_tap_shapes(message, identifier)
        message.r_extraction_request.tap_connections[0].tap_layer.id = identifier
    return change


def without_tap_connections(message: PEXInput):
    move_tap_shapes(message, None)
    message.r_extraction_request.ClearField('tap_connections')


def repeat_tap_connection(message: PEXInput):
    connections = message.r_extraction_request.tap_connections
    connections.add().CopyFrom(connections[0])


# NOTE: the request connects each tap layer with shapes to its conductor, on the layer ID of its shapes, so it must
#       neither leave out the connection of the ptap ring, with the shapes on its layer, which no other layer of the
#       request may have (see check_request), nor repeat it, nor put the shapes of the ring on the ID of the conductor,
#       which would join them to it as metal, where those of its net leave it. A layer ID is a name within the request,
#       so the ring and its shapes may move to another one together. A preparation connects a tap layer without shapes
#       too where the layout has the layer, as of the NFET, whose connection only the layout tells, so the request may
#       leave it out or put it on an ID of its own. The unchanged inputs are the controls
@pytest.mark.parametrize('design,change,reason', [
    (PTAP, None, None),
    (PTAP, without_tap_connections,
     'it lacks the tap connections of licon_ptap_con to li1, whose tap layers have shapes'),
    (PTAP, tap_layer_id(50000), None),
    (PTAP, repeat_tap_connection, 'in the tap connection of licon_ptap_con to li1'),
    (PTAP, alone_on('$2', 'licon_ptap_con', 'li1'), 'on LVS layer licon_ptap_con differs from'),
    (NFET, without_tap_connections, None),
    (NFET, tap_layer_id(50000), None),
])
def test_request_connects_each_tap_layer_with_shapes(tmp_path: Path, prepared_inputs: Callable[..., bytes],
                                                     design: Design, change: Optional[Callable[[PEXInput], None]],
                                                     reason: Optional[str]):
    source = prepared_inputs(design, ('--mode', 'R'))
    run = replay(tmp_path / 'out', rewritten_input(tmp_path, source, change or (lambda m: None)))
    if reason is None:
        assert run.code == 0, run.output
    else:
        assert_rejected(run, reason)


def shapes_named(old: str, new: str) -> Callable[[PEXInput], None]:
    def change(message: PEXInput):
        entries = [entry for request in message.r_extraction_request.net_extraction_requests
                   for entry in request.region_by_layer if entry.layer.lvs_layer_name == old]
        assert entries
        for entry in entries:
            entry.layer.lvs_layer_name = new
    return change


# NOTE: the LVS layers metal4_n_cap and metal4_cap of the MIM cap share a GDS pair, whose conductor stands for both, so
#       the request has the shapes of a net on both in one region, named after the first of them in the LVS database,
#       as a preparation names it. The unchanged input, with the union of the shapes of both, is the control
@pytest.mark.parametrize('change,reason', [
    (None, None),
    (shapes_named('metal4_n_cap', 'metal4_cap'),
     'rather than on metal4_n_cap, the first LVS layer of GDS pair (46, 0)'),
])
def test_request_has_the_shapes_of_a_gds_pair_in_one_region(tmp_path: Path, prepared_inputs: Callable[..., bytes],
                                                             change: Optional[Callable[[PEXInput], None]],
                                                             reason: Optional[str]):
    source = prepared_inputs(MIM_CAP, ('--mode', 'R'))
    run = replay(tmp_path / 'out', rewritten_input(tmp_path, source, change or (lambda m: None)))
    if reason is None:
        assert run.code == 0, run.output
    else:
        assert_rejected(run, reason)


# NOTE: whether a net that enters a marker has a port there follows from the marker mode of the settings, not from
#       the saved blocks: an input prepared with ports, its settings changed to tie, extracts as a live run that ties.
#       Only a resistance network shows the difference, which the live runs confirm first
def test_marker_ports_follow_the_saved_marker_mode(tmp_path: Path):
    design = Design(PDKName.IHP_SG13G2, ('test_patterns', 'exclusion_wire_through_octagon.gds.gz'))
    source = tmp_path / 'ports.pb'
    options = ('--layout', design.gds_path, '--mode', 'RC')
    ports = extract(tmp_path / 'ports', design, *options, '--exclusion-markers', 'ports',
                    '--out-pex-input', str(source))
    tie = extract(tmp_path / 'tie', design, *options, '--exclusion-markers', 'tie')
    assert ports.code == 0, ports.output
    assert tie.code == 0, tie.output
    assert [text_without_date(path) for path in ports.written().values()] != \
           [text_without_date(path) for path in tie.written().values()]

    def tied(message: PEXInput):
        message.settings.exclusion_marker_mode = RCX25ExtractionSettings.EXCLUSION_MARKER_MODE_TIE

    assert_same_netlists(tie, replay(tmp_path / 'again', rewritten_input(tmp_path, source.read_bytes(), tied)))


CUT_MOS = Design(PDKName.IHP_SG13G2, ('test_patterns', 'cut_block_with_mos.gds.gz'))


# NOTE: the netlists of a result leave out the devices it removes, which must be those the input cut: without the
#       MOSFET of the cut cell, a rewrite would put it back into the netlist, and with it twice, the result would claim
#       to remove a device more often than the cut cells have it. The unchanged result is the control
@pytest.mark.parametrize('change', ['none', 'missing', 'repeated'])
def test_result_removes_exactly_the_devices_of_the_cut_cells(tmp_path: Path, prepared_inputs: Callable[..., bytes],
                                                             change: str):
    source = tmp_path / 'input.pb'
    source.write_bytes(prepared_inputs(CUT_MOS, ('--mode', 'CC', '--layout', CUT_MOS.gds_path, '--cut', 'block=X')))
    first = replay(tmp_path / 'first', source)
    assert first.code == 0, first.output
    cut_device_ids = [removed.device_id for removed in read_pex_input(source).exclusions.removed_devices]
    assert len(cut_device_ids) == 1 and list(exclusion_outcome(first).removed_device_ids) == cut_device_ids

    def alter(result: PEXResult):
        removed = result.top_cell_extraction_result.rcx25_extraction.exclusion_outcome.removed_device_ids
        if change == 'missing':
            del removed[:]
        elif change == 'repeated':
            removed.append(removed[0])

    rewrite_result(first.result_path, alter)
    rewritten = replay(tmp_path / 'rewritten', source, '--from-result', str(first.result_path))
    if change == 'none':
        assert rewritten.code == 0, rewritten.output
        assert_same_netlists(first, rewritten)
    else:
        problem = {'missing': f'the result keeps the device {cut_device_ids[0]} of the cut cells',
                   'repeated': f'the result removes the device {cut_device_ids[0]} more than once'}[change]
        assert_rejected(rewritten, f'The devices the result removes differ from those of the cut cells of the PEX '
                                   f'input: {problem}')


def test_grounded_input_cannot_request_coupled_output(tmp_path: Path, prepared_inputs: Callable[..., bytes]):
    source = tmp_path / 'input.pb.json'
    source.write_bytes(prepared_inputs(PLATE, ('--mode', 'C', '--corner', 'capiche-low-c'), '.pb.json'))
    assert_rejected(replay(tmp_path / 'out', source, '--coupling', 'coupled'), 'grounded coupling')


@pytest.mark.parametrize('arguments', [
    ('--lvsdb', 'other'), ('--layout', 'other'), ('--tech-catalog', 'other'),
    ('--schematic', 'other'), ('--magic',), ('--fastercap',),
    ('--prepare-only',), ('--out-pex-input', 'other.pb'), ('--cut', 'CELL'),
])
def test_unsupported_options_rejected_before_reading_input(tmp_path: Path, arguments: Tuple[str, ...]):
    run = replay(tmp_path / 'out', tmp_path / 'missing.pb', *arguments)
    assert_rejected(run, arguments[0])
    assert 'Cannot read PEX input' not in run.output


@pytest.mark.parametrize('option,target', [('--out-result', 'source'), ('--out-netlist', 'source'),
                                           ('--out-result', 'result'), ('--out-netlist', 'result')])
def test_replay_never_writes_to_either_supplied_file(tmp_path: Path, relocated: Tuple[Path, Path],
                                                     option: str, target: str):
    source, result = relocated
    before = source.read_bytes(), result.read_bytes()
    path = tmp_path / 'other'
    path.hardlink_to(source if target == 'source' else result)
    run = replay(tmp_path / 'out', source, '--from-result', str(result), option, str(path))
    assert_rejected(run, 'would overwrite')
    assert (source.read_bytes(), result.read_bytes()) == before


def replay_directory_and_cell(output: Path, source: Path) -> Tuple[Path, str]:
    cell = snapshot_top_circuit(read_pex_input(source).connectivity).name
    return output / f'{source.stem}__{cell}', cell


@pytest.mark.parametrize('name', [*CLI_LOG_NAMES, 'final-log', RESULT_FILE_NAME, 'report.rdb.gz', 'netlist.spice',
                                  'result.pb', 'result.pb.json'])
def test_fresh_extraction_protects_input_from_run_files(tmp_path: Path, prepared_inputs: Callable[..., bytes],
                                                       name: str):
    source = tmp_path / 'input.pb'
    source.write_bytes(prepared_inputs())
    output = tmp_path / 'out'
    directory, cell = replay_directory_and_cell(output, source)
    directory.mkdir(parents=True)
    if name in CLI_LOG_NAMES:
        path = output / name
    elif name == 'final-log':
        path = directory / CLI_LOG_NAMES[0]
    elif name == RESULT_FILE_NAME:
        path = directory / name
    else:
        path = directory / f'{cell}_k25d_pex_{name}'
    path.hardlink_to(source)
    run = replay(output, source)
    assert_rejected(run, 'would overwrite')
    assert source.read_bytes() == prepared_inputs() and path.samefile(source)


@pytest.mark.parametrize('reemit', [False, True])
def test_input_replaced_after_validation(tmp_path: Path, relocated: Tuple[Path, Path], reemit: bool):
    source, result = relocated
    run_extraction = KpexCLI.run_extraction

    def replace_before_use(cli: KpexCLI, **kwargs: object):
        source.write_bytes(b'different')
        run_extraction(cli, **kwargs)

    arguments = ('--from-result', str(result)) if reemit else ()
    with mock.patch.object(KpexCLI, 'run_extraction', replace_before_use):
        refused = replay(tmp_path / 'out', source, *arguments)
    assert_rejected(refused, 'SHA256 mismatch')


def test_input_changed_during_extraction_cannot_back_a_result(tmp_path: Path, prepared_inputs: Callable[..., bytes]):
    source = tmp_path / 'input.pb'
    source.write_bytes(prepared_inputs())
    extract_values = RCX25Extractor.extract

    def replace_during_run(extractor: RCX25Extractor) -> ExtractionResults:
        values = extract_values(extractor)
        source.write_bytes(b'changed')
        return values

    with mock.patch.object(RCX25Extractor, 'extract', replace_during_run):
        refused = replay(tmp_path / 'out', source)
    assert_rejected(refused, 'SHA256 mismatch')
    assert not list((tmp_path / 'out').rglob('*_k25d_pex_result.*'))
    assert not list((tmp_path / 'out').rglob('*_k25d_pex_netlist.*'))


@pytest.mark.parametrize('state', ['missing', 'malformed', 'stale'])
def test_unusable_input_in_two_file_replay(tmp_path: Path, relocated: Tuple[Path, Path], state: str):
    source, result = relocated
    if state == 'missing':
        source.unlink()
    elif state == 'malformed':
        source.write_bytes(b'\xff')
    else:
        message = read_pex_input(source)
        message.settings.side_halo_um *= 2
        source.write_bytes(message.SerializeToString(deterministic=True))
    refused = replay(tmp_path / 'out', source, '--from-result', str(result))
    assert_rejected(refused, 'SHA256 mismatch' if state == 'stale' else '--from-pex-input')


@pytest.mark.parametrize('name,fmt', [
    *((name, 'spice') for name in CLI_LOG_NAMES),
    ('report.rdb.gz', 'spice'), ('netlist.spice', 'spice'), ('netlist.csv', 'spice'),
    ('netlist.dspf', 'dspf'), ('netlist.inc', 'vacask'), ('netlist.options.inc', 'vacask'),
    ('copy.spice', 'spice'), ('copy.dspf', 'dspf'), ('copy.inc', 'vacask'), ('copy.options.inc', 'vacask'),
])
def test_linked_output_cannot_corrupt_a_different_previous_result(tmp_path: Path, relocated: Tuple[Path, Path],
                                                                 name: str, fmt: str):
    source, result = relocated
    before = result.read_bytes()
    output = tmp_path / 'out'
    directory, cell = replay_directory_and_cell(output, source)
    directory.mkdir(parents=True)
    options = ['--netlist-format', fmt]
    if name.startswith('copy.'):
        path = tmp_path / name
        options.extend(['--out-netlist', str(tmp_path / name.replace('.options.inc', '.inc'))])
    elif name in CLI_LOG_NAMES:
        path = output / name
    else:
        path = directory / f'{cell}_k25d_pex_{name}'
    path.hardlink_to(result)
    run = replay(output, source, *options)
    assert result.read_bytes() == before
    if name == 'netlist.spice':
        # Atomic replacement is safe if the original link is no longer the output.
        assert run.code == 0, run.output
        assert not path.samefile(result)
    else:
        assert_rejected(run, 'Unsafe output file')


@pytest.mark.parametrize('reemit', [False, True], ids=['extract', 'from-result'])
def test_default_spice_symlink_preserves_previous_result(tmp_path: Path, relocated: Tuple[Path, Path],
                                                        reemit: bool):
    source, result = relocated
    earlier = tmp_path / 'earlier.pb'
    before = result.read_bytes()
    earlier.write_bytes(before)
    root = tmp_path / 'out'
    directory, cell = replay_directory_and_cell(root, source)
    directory.mkdir(parents=True)
    output = directory / f'{cell}_k25d_pex_netlist.spice'
    output.symlink_to(earlier)
    options = ('--from-result', str(result)) if reemit else ()
    run = replay(root, source, *options)
    assert run.code == 0, run.output
    assert earlier.read_bytes() == before
    assert not output.is_symlink() and not output.samefile(earlier)
    assert network_of(run.cli).name == cell


@pytest.mark.parametrize('fmt,suffix,reemit', [
    ('spice', 'csv', True), ('spice', 'spice', True),
    ('dspf', 'dspf', False), ('vacask', 'inc', True), ('vacask', 'options.inc', True),
    # The circuit name differs, but the writer derives the very same .options.inc file.
    ('vacask', 'copy', False),
    # A generated file must not also be the directory needed for the requested copy.
    ('spice', 'csv/copy.spice', True),
])
def test_replay_rejects_netlist_copy_over_run_files(tmp_path: Path, relocated: Tuple[Path, Path],
                                                    fmt: str, suffix: str, reemit: bool):
    source, result = relocated
    output = tmp_path / 'out'
    directory, cell = replay_directory_and_cell(output, source)
    destination = directory / f'{cell}_k25d_pex_netlist.{suffix}'
    options = ('--from-result', str(result)) if reemit else ()
    run = replay(output, source, *options, '--netlist-format', fmt, '--out-netlist', str(destination))
    assert_rejected(run, 'would overwrite')
    assert '--out-netlist' in run.output
    assert not list(directory.glob('*_k25d_pex_netlist.*'))


def test_replay_allows_distinct_copy_and_options_in_run_directory(tmp_path: Path, relocated: Tuple[Path, Path]):
    source, result = relocated
    output = tmp_path / 'out'
    directory, _ = replay_directory_and_cell(output, source)
    destination = directory / 'copy.inc'
    run = replay(output, source, '--from-result', str(result), '--netlist-format', 'vacask',
                 '--out-netlist', str(destination), '--out-result', str(directory / RESULT_FILE_NAME))
    assert run.code == 0, run.output
    assert destination.is_file() and (directory / 'copy.options.inc').is_file()
    assert (directory / RESULT_FILE_NAME).is_file()


@pytest.mark.skipif(os.name != 'posix', reason="POSIX follows a directory link before processing '..'")
def test_metadata_identifies_pex_input_through_directory_link(tmp_path: Path, relocated: Tuple[Path, Path]):
    source, _ = relocated
    child = source.parent / 'child'
    child.mkdir()
    link = tmp_path / 'link'
    link.symlink_to(child, target_is_directory=True)
    supplied = link / '..' / source.name
    assert supplied.samefile(source)
    metadata = tmp_path / 'run.json'
    run = replay(tmp_path / 'out', supplied, '--out-result', str(metadata))
    assert run.code == 0, run.output
    fingerprint = read_pex_result(run.result_path).inputs.pex_input
    assert Path(fingerprint.path).samefile(source)
    recorded = Path(json.loads(metadata.read_text(encoding='utf-8'))['inputs']['pex_input'])
    assert recorded.is_absolute() and recorded.exists() and recorded.samefile(source)


@pytest.mark.parametrize('option', ['--from-pex-input', '--from-result'])
def test_looping_replay_source_is_an_input_error(tmp_path: Path, relocated: Tuple[Path, Path], option: str):
    source, _ = relocated
    loop = tmp_path / 'loop.pb'
    loop.symlink_to(loop)
    if option == '--from-pex-input':
        run = replay(tmp_path / 'out', loop)
    else:
        run = replay(tmp_path / 'out', source, '--from-result', str(loop), '--out-result', str(tmp_path / 'run.json'))
    assert_rejected(run, option)
    assert str(loop) in ' '.join(run.output.split())


def test_relocated_layout_input_needs_no_source_or_catalog(tmp_path: Path):
    # A top label policy needs live layout information during preparation only.
    work = tmp_path / 'original'
    work.mkdir()
    layout = work / 'layout.gds.gz'
    database = work / 'original.lvsdb.gz'
    shutil.copyfile(PLATE.gds_path, layout)
    shutil.copyfile(PLATE.lvsdb_path, database)
    saved = tmp_path / 'input.pb'
    live = extract(work / 'out', PLATE, '--layout', str(layout), '--port-labels', 'top', '--mode', 'CC',
                   '--prepare-only', '--out-pex-input', str(saved), lvsdb_path=str(database))
    assert live.code == 0, live.output
    message = read_pex_input(saved)
    shutil.rmtree(work)
    audit = {message.layout.path, message.lvs_database.path, message.technology_selection.catalog_path}
    assert str(layout) in audit and str(database) in audit
    with mock.patch('builtins.open', wraps=open) as files, mock.patch('io.open', wraps=io.open) as streams:
        fresh = replay(tmp_path / 'out', saved, '--port-labels', 'top')
    assert fresh.code == 0, fresh.output
    assert audit.isdisjoint(str(call.args[0]) for opened in (files, streams) for call in opened.call_args_list)
    assert read_pex_result(fresh.result_path).top_cell_extraction_result.rcx25_extraction.settings == message.settings
