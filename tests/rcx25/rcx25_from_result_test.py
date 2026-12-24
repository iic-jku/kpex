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

from collections import defaultdict
import contextlib
from dataclasses import dataclass
from datetime import datetime
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
from typing import Callable, Dict, List, MutableSequence, Optional, Sequence, Tuple
from unittest import mock

import allure
from google.protobuf import text_format
from google.protobuf.descriptor import FieldDescriptor
import klayout.db as kdb
import klayout.pex as klp
import pytest

from kpex.common import pex_result
from kpex.common.artifacts import ProtobufEncoding, serialize_message, sha256_file
from kpex.common.connectivity_snapshot import (
    read_connectivity_snapshot, snapshot_device_name, snapshot_subcircuit_instance_name, snapshot_top_circuit,
    write_connectivity_snapshot,
)
from kpex.common.extraction_geometry import (
    InMemoryExtractionGeometry, read_extraction_geometry, write_extraction_geometry,
)
from kpex.common.indexed_extraction_geometry import IndexedExtractionGeometryReader, write_indexed_extraction_geometry
from kpex.common.indexed_file import INDEXED_FILE_SUFFIX
from kpex.common.pex_result import read_pex_result
from kpex.klayout.extraction_geometry import ExtractionGeometryExport
from kpex.klayout.lvsdb_extractor import KLayoutExtractionContext
from kpex.klayout.rex_core import extract_resistor_network
from kpex.kpex_cli import KpexCLI
from kpex.pex25d.diagnostics import ExitCode
from kpex.rcx25.extraction_results import CellExtractionResults
from kpex.rcx25.extractor import RCX25Extractor
from kpex.run_result import NETLIST_KINDS, RESULT_FILE_NAME, FileKind
from kpex.util.disjoint_sets import DisjointSets
from kpex_protobuf.kpex.connectivity.connectivity_snapshot_pb2 import ExtractionConnectivity
from kpex_protobuf.kpex.layout.extraction_geometry_pb2 import ExtractionGeometry
from kpex_protobuf.kpex.r.r_network_pb2 import RNetwork, RNode
from kpex_protobuf.kpex.result.artifact_pb2 import ArtifactReference
from kpex_protobuf.kpex.result.pex_result_pb2 import (
    ExclusionOutcome, ExtractionInputProvenance, PEXResult, RCX25ExtractionSettings,
)
from tests.common.cli_runner import run_cli, run_cli_process
from tests.common.file_system import LISTING_CAN_BE_DENIED, directory_the_os_creates, file_tree, without_listing
from tests.common.klayout_resistor_networks import Resistor, ResistorNetwork
from tests.common.lvsdb_fixtures import lvsdb_fixture_path
from tests.common.numeric_assertions import approx
from tests.common.pdk_test_config import PDKName, PDKTestConfig
from tests.common.saved_fastercap_result import save_fastercap_result
from tests.common.saved_pex_result import rewrite_result
from tests.rcx25.rcx25_test_helpers import ExtractionKeepingCLI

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
SCHOTTKY = Design(PDKName.IHP_SG13G2, ('schottky_sealring', 'schottky_nbl1_strap.gds.gz'))
NFET_BESIDE_CUT = Design(PDKName.SKY130A, ('test_patterns', 'cut_nfet_finger_beside_top.gds.gz'))
NFET = Design(PDKName.SKY130A, ('test_patterns', 'nfet_li1.gds.gz'))
MIM_CAP = Design(PDKName.SKY130A, ('cap_mim_m3_w18p9_l5p1', 'cap_mim_m3_w18p9_l5p1.gds.gz'))
VARACTOR = Design(PDKName.SKY130A, ('test_patterns', 'cap_var_lvt_w1_l2_hvt_w2_l0p5.gds.gz'))
FLOATING_METAL = Design(PDKName.SKY130A, ('test_patterns', 'r_ptap_li1_m1_and_floating_m1_m2.gds.gz'))


@dataclass(frozen=True)
class Run:
    cli: ExtractionKeepingCLI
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
    cli = ExtractionKeepingCLI()
    code, output = run_cli(cli.main, ['kpex', 'extract', '--pdk', str(design.pdk), '--2.5D',
                                      '--lvsdb', lvsdb_path or design.lvsdb_path, '--out-dir', str(out_dir),
                                      *arguments])
    return Run(cli, code, output)


def extract_again(out_dir: Path, design: Design, result_path: Path, *arguments: str,
                  lvsdb_path: Optional[str] = None) -> Run:
    """
    Writes the netlists of a saved result, failing if it extracts, or reads or prepares an LVS database,
    or reads the schematic for names and port order, which the connectivity snapshot of the result has
    """
    with mock.patch.object(RCX25Extractor, '__init__', side_effect=AssertionError('extracts')), \
            mock.patch('klayout.db.LayoutVsSchematic', side_effect=AssertionError('reads an LVS database')), \
            mock.patch.object(KpexCLI, 'read_schematic', side_effect=AssertionError('reads the schematic')), \
            mock.patch.object(KLayoutExtractionContext, 'prepare_extraction',
                              side_effect=AssertionError('prepares an LVS database')):
        return extract(out_dir, design, *arguments, '--from-result', str(result_path), lvsdb_path=lvsdb_path)


@pytest.mark.parametrize('input_option', ['--lvsdb', '--layout', '--schematic'])
def test_changed_input_cannot_be_attributed_to_extracted_values(tmp_path: Path, input_option: str):
    source = {'--lvsdb': A21O.lvsdb_path, '--layout': A21O.gds_path, '--schematic': A21O_SCHEMATIC}[input_option]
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

    cli = ExtractionKeepingCLI()
    with mock.patch('kpex.kpex_cli.LVSRunner.run_klayout_lvs', side_effect=run_lvs), \
            mock.patch.object(KpexCLI, 'save_kpex_2_5d_result', replace_before_save):
        code, output = run_cli(cli.main, ['kpex', 'extract', '--pdk', 'sky130A', '--layout', NFET.gds_path,
                                         '--2.5D', '--mode', 'RC', '--tool-version-checks', 'off',
                                         '--cache-lvs', 'n', '--out-dir', str(tmp_path / 'output')])
    assert code == ExitCode.DIAGNOSTIC_ERRORS, output
    assert 'nfet_li1.lvsdb.gz' in output and 'changed' in output, output
    assert not Run(cli, code, output).written() and not any(f.kind == FileKind.PEX_RESULT for f in cli.run_result.files)


def test_replay_rechecks_the_supplied_database_before_writing_the_netlists(tmp_path: Path, nfet_result: Path):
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


def test_capacitances_of_the_saved_result_are_validated_once(tmp_path: Path, nfet_result: Path):
    # NOTE: it takes 20 s for the 7 million of a large layout
    validate = pex_result._validate_analytical_capacitances
    with mock.patch.object(pex_result, '_validate_analytical_capacitances', side_effect=validate) as validate_mock:
        run = extract_again(tmp_path / 'again', NFET, nfet_result, '--mode', 'RC')
    assert run.code == 0, run.output
    assert validate_mock.call_count == 1


def changed_transistor_length(snapshot: ExtractionConnectivity) -> ExtractionConnectivity:
    """
    :return: a copy of the snapshot of NFET, valid, but with a transistor length that its netlist would show
    """
    changed = ExtractionConnectivity()
    changed.CopyFrom(snapshot)
    top = next(circuit for circuit in changed.circuits if circuit.id == changed.top_circuit_id)
    transistor, = top.devices
    device_class = next(c for c in changed.device_classes if c.id == transistor.device_class_id)
    length = [p.name for p in device_class.parameter_definitions].index('L')
    transistor.parameter_values[length] *= 2
    return changed


# NOTE: the netlists derive from the snapshot, so one that changed is not used. The snapshot can change before
#       the result is read, and after the check of its digest before it is parsed: a valid snapshot of the same
#       cell then, with another transistor length, which only the digest of the bytes parsed tells apart
@pytest.mark.parametrize('when', ['before', 'before-parsing'])
def test_changed_connectivity_snapshot_writes_no_netlist(tmp_path: Path, nfet_result: Path, when: str):
    copy = saved_copy(tmp_path, nfet_result, lambda result: None)
    snapshot = copy.parent / 'nfet_li1_k25d_pex_connectivity.pb'
    changed = serialize_message(changed_transistor_length(read_connectivity_snapshot(snapshot)),
                                ProtobufEncoding.BINARY)
    if when == 'before':
        snapshot.write_bytes(changed)
        output = rejected(tmp_path, copy, '--mode', 'RC')
    else:
        def replace_before_parsing(path: Path, **keywords) -> ExtractionConnectivity:
            snapshot.write_bytes(changed)
            return read_connectivity_snapshot(path, **keywords)

        with mock.patch('kpex.kpex_cli.read_connectivity_snapshot', replace_before_parsing):
            run = extract_again(tmp_path / 'again', NFET, copy, '--mode', 'RC')
        assert run.code == ExitCode.DIAGNOSTIC_ERRORS, run.output
        assert not run.written(), run.output
        output = ' '.join(run.output.split())
    assert f"{snapshot.name}' has changed (SHA256 mismatch)" in output, output


def test_result_of_earlier_snapshot_schema_writes_no_netlist(tmp_path: Path, plain_extraction: Callable[..., Run]):
    # NOTE: a snapshot of schema version 1 has no schematic port order, also of a run with a schematic: its netlists
    #       would have the layout's port order, with X, the schematic's first port, last. A snapshot of the current
    #       version has none either without a schematic, or of one without an unambiguous top circuit
    arguments = ('--mode', 'RC', '--schematic', A21O_SCHEMATIC)
    direct = plain_extraction(A21O, *arguments)
    current = extract_again(tmp_path / 'current', A21O, direct.result_path, *arguments)
    assert current.code == 0, current.output
    assert [f.ports for f in current.cli.run_result.files if f.ports] == [['X', 'A1', 'A2', 'B1', 'VDD', 'VSS']]
    copy = saved_copy(tmp_path, direct.result_path, lambda result: None)
    snapshot = copy.parent / read_pex_result(copy).inputs.connectivity_snapshot.path
    earlier = read_connectivity_snapshot(snapshot)
    earlier.schema_version = 1
    del earlier.schematic_port_names[:]
    snapshot.write_bytes(serialize_message(earlier, ProtobufEncoding.of_path(snapshot)))
    rewrite_result(copy, lambda result: setattr(result.inputs.connectivity_snapshot, 'sha256', sha256_file(snapshot)))
    output = rejected(tmp_path, copy, *arguments, design=A21O)
    assert 'unsupported schema version 1, supported: 3, regenerate it from the original inputs' in output, output


def test_connectivity_snapshot_replaced_after_writing_is_not_published(tmp_path: Path):
    # NOTE: the netlists of the extraction derive from the snapshot as written: its result must not record
    #       the digest of a valid snapshot that replaced it, from which the netlists of the result would differ
    def replace_after_writing(path: Path, root: Path, snapshot: ExtractionConnectivity) -> ArtifactReference:
        reference = write_connectivity_snapshot(path, root, snapshot)
        write_connectivity_snapshot(path, root, changed_transistor_length(snapshot))
        return reference

    with mock.patch('kpex.kpex_cli.write_connectivity_snapshot', replace_after_writing):
        run = extract(tmp_path, NFET, '--mode', 'RC')
    assert run.code == ExitCode.DIAGNOSTIC_ERRORS, run.output
    assert not run.written(), run.output
    assert not any(f.kind == FileKind.PEX_RESULT for f in run.cli.run_result.files), run.output
    assert "nfet_li1_k25d_pex_connectivity.pb' has changed (SHA256 mismatch)" in ' '.join(run.output.split())


@pytest.mark.parametrize('change', ['other-catalog', 'changed-coefficients'])
def test_extraction_rejects_technology_swapped_after_preparation(tmp_path: Path, change: str):
    from typing import Any
    from kpex.pdk_config import PDK
    from kpex.tech_info import TechInfo

    # This other technology maps none of the plates. Previously that yielded a successful empty result.
    design = Design(PDKName.SKY130A, ('test_patterns', 'overlap_plates_100um_x_100um_li1_m1.gds.gz'))
    if change == 'other-catalog':
        other = TechInfo.from_catalog(PDK.GF180MCUD.config.tech_catalog_path, None)
    else:
        # A stale selection still names the original digest after an in-place edit.
        other = TechInfo.from_catalog(PDK.SKY130A.config.tech_catalog_path, None)
        for row in other.tech.process_parasitics.capacitance.overlaps:
            row.capacitance *= 2
    run_engine = KpexCLI.run_kpex_2_5d_engine

    def with_other_technology(cli: KpexCLI, **arguments: Any):
        arguments['tech_info'] = other
        run_engine(cli, **arguments)

    with mock.patch.object(KpexCLI, 'run_kpex_2_5d_engine', with_other_technology):
        run = extract(tmp_path, design, '--mode', 'C')
    assert run.code == ExitCode.DIAGNOSTIC_ERRORS, run.output
    assert 'technology' in run.output and other.selection.resolved_technology_sha256 in run.output, run.output
    assert not run.written(), run.output
    assert not any(f.kind == FileKind.PEX_RESULT for f in run.cli.run_result.files), run.output


def changed_bounds(geometry: ExtractionGeometry) -> ExtractionGeometry:
    changed = ExtractionGeometry()
    changed.CopyFrom(geometry)
    changed.layout_bounds.upper_right.x += 1
    return changed


def replace_indexed_geometry_after_writing() -> contextlib.AbstractContextManager:
    """The streamed geometry of a binary result, replaced by a valid one right after writing"""
    write = ExtractionGeometryExport.write

    def replace_after_writing(export: ExtractionGeometryExport, path: Path, root: Path,
                              snapshot: ExtractionConnectivity, snapshot_sha256: str) -> ArtifactReference:
        reference = write(export, path, root, snapshot, snapshot_sha256)
        with IndexedExtractionGeometryReader(path, snapshot, snapshot_sha256) as reader:
            written = reader.read()
        write_indexed_extraction_geometry(path, root, changed_bounds(written), snapshot, snapshot_sha256)
        return reference

    return mock.patch.object(ExtractionGeometryExport, 'write', replace_after_writing)


def replace_json_geometry_after_writing() -> contextlib.AbstractContextManager:
    """The geometry message of a JSON result, replaced by a valid one right after writing"""
    def replace_after_writing(path: Path, root: Path, geometry: ExtractionGeometry, snapshot: ExtractionConnectivity,
                              snapshot_sha256: str) -> ArtifactReference:
        reference = write_extraction_geometry(path, root, geometry, snapshot, snapshot_sha256)
        write_extraction_geometry(path, root, changed_bounds(geometry), snapshot, snapshot_sha256)
        return reference

    return mock.patch('kpex.kpex_cli.write_extraction_geometry', replace_after_writing)


@pytest.mark.parametrize('result_format,replaced,name', [
    ('pb', replace_indexed_geometry_after_writing, 'nfet_li1_k25d_pex_geometry.pbi'),
    ('json', replace_json_geometry_after_writing, 'nfet_li1_k25d_pex_geometry.pb.json'),
], ids=['indexed', 'json'])
def test_extraction_geometry_replaced_after_writing_is_not_published(
        tmp_path: Path, result_format: str, replaced: Callable[[], contextlib.AbstractContextManager], name: str):
    # NOTE: the capacitances derive from the geometry as written: its result must not record the digest of
    #       a valid geometry that replaced it
    with replaced():
        run = extract(tmp_path, NFET, '--mode', 'RC', '--pex-result-format', result_format)
    assert run.code == ExitCode.DIAGNOSTIC_ERRORS, run.output
    assert not run.written(), run.output
    assert not any(f.kind == FileKind.PEX_RESULT for f in run.cli.run_result.files), run.output
    assert f"{name}' has changed (SHA256 mismatch)" in ' '.join(run.output.split())


def test_pex_input_is_not_prepared_from_a_replaced_indexed_geometry(tmp_path: Path):
    # NOTE: a binary result's run reads the geometry for the PEX input from its file, which must be the one written
    pex_input = tmp_path / 'prepared.pb'
    with replace_indexed_geometry_after_writing():
        run = extract(tmp_path / 'run', NFET, '--mode', 'C', '--out-pex-input', str(pex_input))
    assert run.code == ExitCode.DIAGNOSTIC_ERRORS, run.output
    assert "nfet_li1_k25d_pex_geometry.pbi' has changed (SHA256 mismatch)" in ' '.join(run.output.split())
    assert not pex_input.exists(), run.output
    assert not any(f.kind in (FileKind.PEX_INPUT, FileKind.PEX_RESULT) for f in run.cli.run_result.files), run.output


# NOTE: #995: with exclusions, which take shapes from the geometry before the extraction, and without; the
#       capacitances and resistances of the geometry in memory, which a JSON result keeps, are the reference
@pytest.mark.parametrize('arguments', [('--mode', 'RC'), ('--mode', 'CC', '--exclude-net', 'G')],
                         ids=['RC', 'CC-excluding-net'])
def test_binary_result_extracts_from_its_saved_geometry_without_the_whole_geometry(tmp_path: Path,
                                                                                    arguments: Sequence[str]):
    reference = extract(tmp_path / 'json', NFET, *arguments, '--pex-result-format', 'json')
    assert reference.code == 0, reference.output
    with mock.patch.object(ExtractionGeometryExport, 'message',
                           side_effect=AssertionError('makes the whole geometry')), \
            mock.patch.object(IndexedExtractionGeometryReader, 'read',
                              side_effect=AssertionError('reads the whole geometry')), \
            mock.patch.object(InMemoryExtractionGeometry, '__init__',
                              side_effect=AssertionError('holds the geometry in memory')):
        run = extract(tmp_path / 'pb', NFET, *arguments, '--pex-result-format', 'pb')
    assert run.code == 0, run.output
    inputs = read_pex_result(run.result_path).inputs
    assert inputs.extraction_geometry.path == 'nfet_li1_k25d_pex_geometry.pbi'
    summary = run.cli.rcx25_extraction_results.summarize()
    expected = reference.cli.rcx25_extraction_results.summarize()
    assert summary.capacitances == approx(expected.capacitances)
    assert summary.resistances == approx(expected.resistances)


def test_changed_extraction_geometry_writes_no_netlist(tmp_path: Path, nfet_result: Path):
    # NOTE: the replay doesn't read the geometry, but a result is only used with the artifacts it refers to
    copy = saved_copy(tmp_path, nfet_result, lambda result: None)
    geometry = copy.parent / 'nfet_li1_k25d_pex_geometry.pbi'
    geometry.write_bytes(geometry.read_bytes() + b'\0')
    assert f"{geometry.name}' has changed (SHA256 mismatch)" in rejected(tmp_path, copy, '--mode', 'RC')


def test_result_without_extraction_geometry_writes_the_same_netlists(tmp_path: Path,
                                                                     plain_extraction: Callable[..., Run]):
    # NOTE: the netlists derive from the snapshot and the result alone
    copy = saved_copy(tmp_path, plain_extraction(NFET, '--mode', 'RC').result_path,
                      lambda result: result.inputs.ClearField('extraction_geometry'))
    (copy.parent / 'nfet_li1_k25d_pex_geometry.pbi').unlink()
    assert_same_netlists(plain_extraction(NFET, '--mode', 'RC'),
                         extract_again(tmp_path / 'again', NFET, copy, '--mode', 'RC'))


def renumbered_devices(tmp_path: Path, result_path: Path) -> Path:
    """
    :return: a copy of the result whose connectivity snapshot numbers the devices and subcircuit instances
             of its top circuit as another producer may: from other than 1, beyond 32 bits, with gaps,
             in descending order in the snapshot, and with the names that KLayout's numbering gives them,
             and its extraction geometry and result renumbered alike
    """
    def renumbered(object_id: int) -> int:
        return 2 ** 32 + 10 * object_id + 3

    copy = saved_copy(tmp_path, result_path, lambda result: None)
    inputs = read_pex_result(copy).inputs
    # NOTE: the extraction geometry refers to the devices and the snapshot as well, and a run finds the devices of the
    #       cut cells in it
    geometry = saved_geometry(copy)
    snapshot_path = copy.parent / inputs.connectivity_snapshot.path
    snapshot = read_connectivity_snapshot(snapshot_path)
    top = snapshot_top_circuit(snapshot)
    assert top.devices
    for objects, name in ((top.devices, snapshot_device_name),
                          (top.subcircuit_instances, snapshot_subcircuit_instance_name)):
        changed = [type(message)() for message in objects]
        for message, copied in zip(objects, changed, strict=True):
            copied.CopyFrom(message)
            copied.id = renumbered(message.id)
            copied.name = name(message)
        del objects[:]
        objects.extend(reversed(changed))
    reference = write_connectivity_snapshot(snapshot_path, copy.parent, snapshot)
    assert reference.path == inputs.connectivity_snapshot.path
    for region in geometry.terminal_regions:
        region.device_id = renumbered(region.device_id)
    geometry.connectivity_snapshot_sha256 = reference.sha256
    geometry_reference = write_saved_geometry(copy, inputs, geometry)

    def change(result: PEXResult):
        result.inputs.extraction_geometry.sha256 = geometry_reference.sha256
        result.inputs.connectivity_snapshot.sha256 = reference.sha256
        for network in result.top_cell_extraction_result.r_result.networks:
            for node in network.nodes:
                if node.HasField('device_terminal'):
                    node.device_terminal.device_id = renumbered(node.device_terminal.device_id)
        extraction = result.top_cell_extraction_result.rcx25_extraction
        for device_ids in (extraction.exclusion_outcome.removed_device_ids, extraction.white_boxed_device_ids):
            changed_ids = [renumbered(device_id) for device_id in device_ids]
            del device_ids[:]
            device_ids.extend(changed_ids)

    rewrite_result(copy, change)
    return copy


# NOTE: KLayout numbers the devices of a netlist itself, from 1 (#931), and results refer to devices by the 64-bit IDs
#       of their snapshot (#1013). The cases: device terminals of resistor networks and devices of schematic names,
#       in every netlist that names them, a device within an exclusion marker, a device that a cut removes,
#       and a metal capacitor that white-box mode removes
@pytest.mark.parametrize('design,extraction_arguments,netlist_arguments', [
    (A21O, ('--mode', 'RC', '--schematic', A21O_SCHEMATIC), ()),
    (A21O, ('--mode', 'RC', '--schematic', A21O_SCHEMATIC), ('--netlist-format', 'dspf')),
    (NMOS_DIODE, ('--mode', 'RC', '--layout', NMOS_DIODE.gds_path, '--exclusion-markers', 'ports'), ()),
    (NFET_BESIDE_CUT, ('--mode', 'R', '--blackbox', 'y', '--layout', NFET_BESIDE_CUT.gds_path, '--cut', 'block=X'), ()),
    (MIM_CAP, ('--mode', 'CC'), ()),
], ids=lambda value: ' '.join(value) if isinstance(value, tuple) else None)
def test_snapshot_of_other_device_ids_writes_the_same_netlists(tmp_path: Path, plain_extraction: Callable[..., Run],
                                                               design: Design, extraction_arguments: Sequence[str],
                                                               netlist_arguments: Sequence[str]):
    result_path = plain_extraction(design, *extraction_arguments).result_path
    arguments = (*extraction_arguments, *netlist_arguments)
    assert_same_netlists(extract_again(tmp_path / 'again', design, result_path, *arguments),
                         extract_again(tmp_path / 'renumbered', design, renumbered_devices(tmp_path, result_path),
                                       *arguments))


def saved_geometry(result_path: Path) -> ExtractionGeometry:
    """
    :return: the extraction geometry that the result refers to, as read for its connectivity snapshot
    """
    inputs = read_pex_result(result_path).inputs
    snapshot = read_connectivity_snapshot(result_path.parent / inputs.connectivity_snapshot.path,
                                          sha256=inputs.connectivity_snapshot.sha256)
    path = result_path.parent / inputs.extraction_geometry.path
    if path.name.endswith(INDEXED_FILE_SUFFIX):
        assert sha256_file(path) == inputs.extraction_geometry.sha256
        with IndexedExtractionGeometryReader(path, snapshot, inputs.connectivity_snapshot.sha256) as reader:
            return reader.read()
    return read_extraction_geometry(path, sha256=inputs.extraction_geometry.sha256, snapshot=snapshot,
                                    snapshot_sha256=inputs.connectivity_snapshot.sha256)


def write_saved_geometry(result_path: Path, inputs: ExtractionInputProvenance,
                         geometry: ExtractionGeometry) -> ArtifactReference:
    """
    Writes the extraction geometry in place of the one that the result refers to, in its encoding, for the connectivity
    snapshot of the result, which the geometry names

    :param inputs: of the result, as read before its artifacts changed
    :return: the reference to the geometry, for the result
    """
    snapshot = read_connectivity_snapshot(result_path.parent / inputs.connectivity_snapshot.path,
                                          sha256=geometry.connectivity_snapshot_sha256)
    path = result_path.parent / inputs.extraction_geometry.path
    write = write_indexed_extraction_geometry if path.name.endswith(INDEXED_FILE_SUFFIX) else write_extraction_geometry
    reference = write(path, result_path.parent, geometry, snapshot, geometry.connectivity_snapshot_sha256)
    assert reference.path == inputs.extraction_geometry.path
    return reference


def assert_geometry_of_its_snapshot(result_path: Path):
    """The geometry that the result refers to is that of its connectivity snapshot"""
    assert saved_geometry(result_path).layers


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


def assert_same_result(path: Path, expected_path: Path):
    """Asserts that two saved results are the same, byte for byte"""
    # NOTE: as text first, whose differing lines the assertion shows
    assert text_format.MessageToString(read_pex_result(path)) == \
           text_format.MessageToString(read_pex_result(expected_path))
    assert path.read_bytes() == expected_path.read_bytes()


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
    (NMOS_DIODE, ('--mode', 'RC', '--layout', NMOS_DIODE.gds_path, '--exclusion-markers', 'ports'), ()),
    # a device that a cut removes, left to its model
    (NFET_BESIDE_CUT, ('--mode', 'R', '--blackbox', 'y', '--layout', NFET_BESIDE_CUT.gds_path, '--cut', 'block=X'), ()),
    # a metal capacitor that white-box mode removes, and one that keeps its model
    (MIM_CAP, ('--mode', 'CC'), ()),
    (MIM_CAP, ('--mode', 'CC', '--blackbox', 'y'), ()),
], ids=lambda value: ' '.join(value) if isinstance(value, tuple) else None)
def test_netlists_written_again_are_those_of_the_extraction(tmp_path: Path, plain_extraction: Callable[..., Run],
                                                             design: Design, extraction_arguments: Sequence[str],
                                                             netlist_arguments: Sequence[str]):
    plain = plain_extraction(design, *extraction_arguments)
    direct = extract(tmp_path / 'direct', design, *extraction_arguments, *netlist_arguments) \
        if netlist_arguments else plain
    # Replay must use the snapshot it checked, without decoding it twice.
    with mock.patch('kpex.kpex_cli.read_connectivity_snapshot', wraps=read_connectivity_snapshot) as read_snapshot:
        again = extract_again(tmp_path / 'again', design, plain.result_path, *extraction_arguments, *netlist_arguments)
    assert_same_netlists(direct, again)
    read_snapshot.assert_called_once()
    # NOTE: the netlist options leave the result unchanged
    assert_same_result(direct.result_path, plain.result_path)


def test_names_that_only_the_extraction_avoids_change_neither_the_result_nor_the_netlists(
        tmp_path: Path, plain_extraction: Callable[..., Run]):
    # NOTE: e.g. of a piece of a net at an exclusion marker, here also those of all nodes, which so get other ones
    direct = plain_extraction(NFET, '--mode', 'RC')
    results, = direct.cli.rcx25_extraction_results.cell_extraction_results.values()
    names = {name for nodes in results.node_names(results.net_names()).values() for name in nodes.by_node_id.values()}
    with mock.patch.object(CellExtractionResults, '_piece_names', return_value=frozenset(names)):
        run = extract(tmp_path, NFET, '--mode', 'RC')
        avoiding, = run.cli.rcx25_extraction_results.cell_extraction_results.values()
        others = {name for nodes in avoiding.node_names(avoiding.net_names()).values()
                  for name in nodes.by_node_id.values()}
    assert others - names and names - others
    assert_same_result(run.result_path, direct.result_path)
    assert_same_netlists(direct, run)


def test_netlists_written_again_report_the_part_of_a_network_cut_off_from_its_net(tmp_path: Path):
    # NOTE: the result keeps the part of the network of A, of met1 and met2, that only labels join to its net in LVS,
    #       as it is on no tap, and the netlists written from it report that part as the extraction does (#974)
    arguments = ('--mode', 'RC', '--check', 'n')
    direct = extract(tmp_path / 'direct', FLOATING_METAL, *arguments)
    again = extract_again(tmp_path / 'again', FLOATING_METAL, direct.result_path, *arguments)
    assert_same_netlists(direct, again)
    assert again.cli.rcx25_netlist_problems == ['resistors of the nodes A.$11.met2, A.$5.met1 touch no net']


# NOTE: KLayout's object IDs of the nodes and elements of a resistor network are addresses, and the order it creates
#       them in can differ as well, in each extraction (#792). The cases: a cell with device terminals of several nodes,
#       whose capacitances are on the lowest node ID of their netlist node, and the nodes, ties and model joins
#       that the extraction adds to KLayout's at an exclusion marker and at a cut
@pytest.mark.parametrize('design,arguments', [
    (A21O, ('--mode', 'RC', '--schematic', A21O_SCHEMATIC)),
    (NMOS_DIODE, ('--mode', 'RC', '--layout', NMOS_DIODE.gds_path, '--exclusion-markers', 'ports')),
    (NFET_BESIDE_CUT, ('--mode', 'R', '--blackbox', 'y', '--layout', NFET_BESIDE_CUT.gds_path, '--cut', 'block=X')),
], ids=lambda value: ' '.join(value) if isinstance(value, tuple) else None)
def test_identical_extractions_save_the_same_result(tmp_path: Path, plain_extraction: Callable[..., Run],
                                                     design: Design, arguments: Sequence[str]):
    first = plain_extraction(design, *arguments)
    second = extract(tmp_path / 'second', design, *arguments)
    assert second.code == 0, second.output
    assert_same_result(second.result_path, first.result_path)


# NOTE: KLayout's square counting orders the parts of a polygon by their addresses, which the hash seed of the process
#       and the length of the output directory change. That changed the last bit of a resistance of these designs
#       between such extractions (#951)
@pytest.mark.slow
@pytest.mark.parametrize('design,arguments', [
    (NMOS_DIODE, ('--mode', 'RC', '--layout', NMOS_DIODE.gds_path, '--exclusion-markers', 'ports')),
    (SCHOTTKY, ('--mode', 'RC')),
], ids=lambda value: ' '.join(value) if isinstance(value, tuple) else None)
def test_extractions_in_new_processes_save_the_same_result(tmp_path: Path, design: Design, arguments: Sequence[str]):
    saved = []
    for hash_seed, name in enumerate(['a', 'bb', 'ccc', 'dddd', 'eeeee', 'ffffff']):
        record = tmp_path / f'{name}.json'
        process = run_cli_process('kpex', ['extract', '--pdk', str(design.pdk), '--2.5D', '--lvsdb', design.lvsdb_path,
                                           '--out-dir', str(tmp_path / name), '--out-result', str(record), *arguments],
                                  env={'PYTHONHASHSEED': str(hash_seed)})
        assert process.returncode == 0, process.stdout + process.stderr
        with open(record, encoding='utf-8') as f:
            path, = [Path(file['path']) for file in json.load(f)['files'] if file['kind'] == FileKind.PEX_RESULT]
        saved.append(path)
    for path in saved[1:]:
        assert_same_result(path, saved[0])


def reattached_at_shorted_nodes(network: klp.RNetwork,
                                ends: Callable[[List[klp.RNode]], List[klp.RNode]]) -> ResistorNetwork:
    """
    The network with each resistor at nodes that KLayout shorts attached to the given ones of them instead,
    in parallel to several, and the resistors in parallel between two nodes as one, like KLayout's

    :param ends: of the shorted nodes, in the order of their layers, port indexes and locations
    """
    shorted = DisjointSets(node.object_id() for node in network.each_node())
    for element in network.each_element():
        if element.resistance() == 0.0:
            shorted.union(element.a().object_id(), element.b().object_id())

    def key(node: klp.RNode) -> Tuple:
        box = node.location()
        return node.layer(), str(node.type()), node.port_index(), box.left, box.bottom, box.right, box.top

    nodes_by_root: Dict[int, List[klp.RNode]] = defaultdict(list)
    for node in sorted(network.each_node(), key=key):
        nodes_by_root[shorted.find(node.object_id())].append(node)

    def node_ends(node: klp.RNode) -> List[klp.RNode]:
        nodes = nodes_by_root[shorted.find(node.object_id())]
        return ends(nodes) if len(nodes) > 1 else [node]

    resistors: List[Resistor] = []
    parallel: Dict[Tuple[int, int], List[Tuple[klp.RNode, klp.RNode, float]]] = defaultdict(list)
    for element in network.each_element():
        a, b, resistance = element.a(), element.b(), element.resistance()
        if resistance in (0.0, math.inf) or shorted.find(a.object_id()) == shorted.find(b.object_id()):
            resistors.append(Resistor(a, b, resistance))
            continue
        ends_a, ends_b = node_ends(a), node_ends(b)
        for end_a in ends_a:
            for end_b in ends_b:
                key_ab = tuple(sorted((end_a.object_id(), end_b.object_id())))
                parallel[key_ab].append((end_a, end_b, resistance * len(ends_a) * len(ends_b)))
    for resistances in parallel.values():
        end_a, end_b, resistance = resistances[0]
        if len(resistances) > 1:
            resistance = 1.0 / math.fsum(1.0 / r for _, _, r in resistances)
        resistors.append(Resistor(end_a, end_b, resistance))
    return ResistorNetwork(list(network.each_node()), resistors, klayout_network=network)


def extract_reattached(out_dir: Path, ends: Callable[[List[klp.RNode]], List[klp.RNode]]) -> Run:
    """
    Extracts the varactor, with each resistor at nodes that KLayout shorts attached to the given ones of them
    """
    def reattaching_extraction(*arguments, **keywords) -> ResistorNetwork:
        return reattached_at_shorted_nodes(extract_resistor_network(*arguments, **keywords), ends)

    with mock.patch('kpex.klayout.rex_core.extract_resistor_network', reattaching_extraction):
        run = extract(out_dir, VARACTOR, '--mode', 'RC')
    assert run.code == 0, run.output
    return run


# NOTE: KLayout attaches each resistor at nodes that it shorts to one of them, which can differ from run to run (#792),
#       e.g. at the met1 contacts of HVT_C1, 1.18 µm apart. Here it's the first of them in every extraction,
#       the last, or both in parallel, so the test doesn't depend on the order KLayout creates them in
def test_resistors_at_either_shorted_node_save_the_same_result(tmp_path: Path):
    first = extract_reattached(tmp_path / 'first', lambda nodes: nodes[:1])
    last = extract_reattached(tmp_path / 'last', lambda nodes: nodes[-1:])
    both = extract_reattached(tmp_path / 'both', lambda nodes: [nodes[0], nodes[-1]])
    assert_same_result(last.result_path, first.result_path)
    assert_same_result(both.result_path, first.result_path)
    assert_same_netlists(last, extract_again(tmp_path / 'again', VARACTOR, first.result_path, '--mode', 'RC'))


def test_result_as_json_writes_the_same_netlists(tmp_path: Path, plain_extraction: Callable[..., Run]):
    plain = plain_extraction(NFET, '--mode', 'RC')
    direct = extract(tmp_path / 'direct', NFET, '--mode', 'RC', '--pex-result-format', 'json')
    assert direct.result_path.name == 'nfet_li1_k25d_pex_result.pb.json'
    inputs = read_pex_result(direct.result_path).inputs
    assert inputs.connectivity_snapshot.path == 'nfet_li1_k25d_pex_connectivity.pb.json'
    assert inputs.extraction_geometry.path == 'nfet_li1_k25d_pex_geometry.pb.json'
    assert read_pex_result(plain.result_path).inputs.extraction_geometry.path == 'nfet_li1_k25d_pex_geometry.pbi'
    assert_geometry_of_its_snapshot(direct.result_path)
    assert_geometry_of_its_snapshot(plain.result_path)
    again = extract_again(tmp_path / 'again', NFET, direct.result_path, '--mode', 'RC')
    assert_same_netlists(plain, again)


def test_rerun_in_out_dir_spelled_with_parent_reference_is_written_again(tmp_path: Path):
    # NOTE: `work/../out` names the run directory of `out` (#807). The rerun removes the result and snapshot of the
    #       first run before it saves its own: a failure to reference its snapshot below the run directory lost both
    (tmp_path / 'work').mkdir()
    first = extract(tmp_path / 'out', NFET, '--mode', 'RC')
    assert first.code == 0, first.output
    rerun = extract(tmp_path / 'work' / '..' / 'out', NFET, '--mode', 'RC')
    assert rerun.code == 0, rerun.output
    assert rerun.result_path.resolve() == first.result_path.resolve()
    assert_same_netlists(rerun, extract_again(tmp_path / 'again', NFET, rerun.result_path, '--mode', 'RC'))


@pytest.mark.parametrize('existing', [False, True], ids=['new-directories', 'existing-directories'])
def test_out_dir_through_symbolic_link_and_parent_reference_gets_cached_lvs_database(tmp_path: Path,
                                                                                     existing: bool):
    # NOTE: with `work` a symbolic link to `elsewhere/work`, POSIX follows it before `..`, so `work/../out` is
    #       `elsewhere/out`, which os.path.abspath spells `out`, while Windows drops `work\..` from the name first.
    #       The logs, the LVS database from the cache and the result go where the OS writes, and the directory of
    #       the other spelling stays as it is: also where both exist, as in a retry, with the logs of a run that
    #       failed its input check in one, and another LVS database in a run directory of the same name in the
    #       other (#811)
    (tmp_path / 'elsewhere' / 'work').mkdir(parents=True)
    link = tmp_path / 'work'
    link.symlink_to(tmp_path / 'elsewhere' / 'work', target_is_directory=True)
    (link / '..' / 'probe').touch()
    follows_link = (tmp_path / 'elsewhere' / 'probe').exists()
    out_dir, other = ((tmp_path / 'elsewhere' / 'out', tmp_path / 'out') if follows_link
                      else (tmp_path / 'out', tmp_path / 'elsewhere' / 'out'))
    other_database = other / 'nfet_li1__nfet_li1' / 'nfet_li1.lvsdb.gz'
    if existing:
        out_dir.mkdir()
        for name in ('kpex_plain.log', 'kpex.log'):
            (out_dir / name).write_text('input check failed\n', encoding='utf-8')
        other_database.parent.mkdir(parents=True)
        other_database.write_bytes(b'another LVS database')
    cache = ('--cache-lvs', 'y', '--cache-dir', str(tmp_path / 'cache'))
    seed = extract_with_its_lvs(tmp_path / 'seed', *cache)
    assert seed.code == 0, seed.output

    run = extract_with_its_lvs(link / '..' / 'out', *cache)
    assert run.code == 0, run.output
    assert 'Cache hit' in run.output, run.output
    run_directory = out_dir / 'nfet_li1__nfet_li1'
    assert run.result_path.parent.samefile(run_directory)
    assert (run_directory / 'nfet_li1.lvsdb.gz').read_bytes() == Path(NFET.lvsdb_path).read_bytes()
    assert (run_directory / 'kpex.log').is_file()
    if existing:
        assert sorted(other.rglob('*')) == [other_database.parent, other_database]
        assert other_database.read_bytes() == b'another LVS database'
    else:
        assert not other.exists()
    again = extract_again_with_its_lvs(tmp_path / 'again', run.result_path)
    assert again.code == 0, again.output


def spell_out_dir_of_no_directory(root: Path, scenario: str) -> str:
    """
    Creates what an --out-dir below the root names no directory by, as POSIX takes it

    :return: that --out-dir, relative to the root
    """
    match scenario:
        case 'empty':
            return ''
        case 'parent-of-file':
            (root / 'work').touch()
            return 'work/../out'
        case 'parent-of-link-to-nothing':
            (root / 'elsewhere').mkdir()
            (root / 'work').symlink_to(Path('elsewhere', 'removed'), target_is_directory=True)
            return 'work/../out'
        case 'parent-of-file-below-missing-directory':
            (root / 'work').touch()
            return 'missing/../work/../out'
    raise NotImplementedError(f'no --out-dir for scenario {scenario!r}')


# NOTE: os.path.realpath takes each for a directory: the working directory, `out` or `elsewhere/out`, where a retry
#       removed the result and the snapshot of an earlier run in the other encoding. That directory stays as it
#       is, as the run stops before it writes or removes any of its files there, nor writes --out-result, which
#       names the snapshot there, and which it can't compare with files of its own (#811)
@pytest.mark.parametrize('scenario', ['empty', 'parent-of-file', 'parent-of-link-to-nothing',
                                      'parent-of-file-below-missing-directory'])
def test_out_dir_that_names_no_directory_keeps_result_of_earlier_run(tmp_path: Path,
                                                                     monkeypatch: pytest.MonkeyPatch, scenario: str):
    probe, root = tmp_path / 'probe', tmp_path / 'run'
    probe.mkdir()
    out_dir = spell_out_dir_of_no_directory(probe, scenario)
    if directory_the_os_creates(probe, out_dir) is not None:
        pytest.skip(f'the OS creates the directory {out_dir}, dropping `..` with the name before it, as Windows does')
    root.mkdir()
    spell_out_dir_of_no_directory(root, scenario)
    monkeypatch.chdir(root)
    taken_for = Path(os.path.realpath(out_dir))
    earlier = extract(taken_for, NFET, '--mode', 'RC', '--pex-result-format', 'json')
    assert earlier.code == 0, earlier.output
    snapshot = earlier.result_path.parent / read_pex_result(earlier.result_path).inputs.connectivity_snapshot.path
    tree = file_tree(taken_for)

    cli = KpexCLI()
    code, output = run_cli(cli.main, ['kpex', 'extract', '--pdk', 'sky130A', '--2.5D', '--mode', 'RC',
                                      '--lvsdb', NFET.lvsdb_path, '--out-dir', out_dir, '--out-result', str(snapshot)])
    assert code == ExitCode.USAGE, output
    assert f"--out-dir {out_dir!r}: can't create the directory" in ' '.join(output.split()), output
    assert file_tree(taken_for) == tree
    again = extract_again(tmp_path / 'again', NFET, earlier.result_path, '--mode', 'RC')
    assert again.code == 0, again.output


def extract_with_its_lvs(out_dir: Path, *arguments: str) -> Run:
    """
    Extracts NFET in the GDS mode, whose result refers to the LVS database that the LVS of its run wrote,
    next to it: a copy of that of the design, without the KLayout executable (as in CI)
    """
    executable = out_dir.with_name(out_dir.name + '-tools') / 'klayout'
    executable.parent.mkdir(exist_ok=True)
    executable.touch()
    cli = ExtractionKeepingCLI()

    def run_lvs(*, lvsdb_path: str, **kwargs):
        shutil.copyfile(NFET.lvsdb_path, lvsdb_path)

    with mock.patch.dict(os.environ, {'KPEX_KLAYOUT_EXE': str(executable)}), \
            mock.patch('kpex.kpex_cli.LVSRunner.run_klayout_lvs', side_effect=run_lvs):
        code, output = run_cli(cli.main, ['kpex', 'extract', '--pdk', 'sky130A', '--2.5D', '--mode', 'RC',
                                          '--layout', NFET.gds_path, '--cache-lvs', 'n', '--out-dir', str(out_dir),
                                          '--tool-version-checks', 'off', *arguments])
    return Run(cli, code, output)


def extract_again_with_its_lvs(out_dir: Path, result_path: Path, *arguments: str) -> Run:
    """
    Writes the netlists of a result of extract_with_its_lvs again, failing if it extracts, runs LVS or reads an
    LVS database, without the KLayout executable
    """
    cli = ExtractionKeepingCLI()
    with mock.patch.dict(os.environ, {'KPEX_KLAYOUT_EXE': '/nonexistent'}), \
            mock.patch.object(RCX25Extractor, '__init__', side_effect=AssertionError('extracts')), \
            mock.patch.object(KpexCLI, 'create_lvsdb', side_effect=AssertionError('runs LVS')), \
            mock.patch('klayout.db.LayoutVsSchematic', side_effect=AssertionError('reads an LVS database')):
        code, output = run_cli(cli.main, ['kpex', 'extract', '--pdk', 'sky130A', '--2.5D', '--mode', 'RC',
                                          '--layout', NFET.gds_path, '--out-dir', str(out_dir),
                                          '--from-result', str(result_path), *arguments])
    return Run(cli, code, output)


def nfet_cache_directory(cache: Path) -> Path:
    return cache.joinpath('sky130A', *Path(NFET.gds_path).parts[1:])


@pytest.mark.parametrize('name,hit', [
    ('nfet_li1.lvsdb.gz', True), ('nfet_li1.lvs_fingerprint.pb.json', True),
    ('nfet_li1_lvs.log', True), ('nfet_li1_extracted.cir', True),
    ('nfet_li1.lvsdb.gz', False), ('nfet_li1.lvs_fingerprint.pb.json', False),
])
def test_linked_files_safe_for_lvs_cache(tmp_path: Path, name: str, hit: bool):
    cache = tmp_path / 'cache'
    options = ('--mode', 'CC', '--cache-lvs', 'y', '--cache-dir', str(cache))
    seed = extract_with_its_lvs(tmp_path / 'seed', *options)
    assert seed.code == 0, seed.output
    output = tmp_path / 'out'
    if name.endswith(('.gz', '.json')):
        # A cache hit reads this file. A miss replaces its directory entry.
        path = nfet_cache_directory(cache) / name
        backup = tmp_path / 'backup'
        backup.hardlink_to(path)
        if not hit:
            other = 'nfet_li1.lvs_fingerprint.pb.json' if name.endswith('.gz') else 'nfet_li1.lvsdb.gz'
            path.with_name(other).unlink()
    else:
        # A cache hit writes neither the log nor the extracted circuit.
        backup = seed.result_path
        path = output / 'nfet_li1__nfet_li1' / name
        path.parent.mkdir(parents=True)
        path.hardlink_to(backup)
    original = backup.read_bytes()
    run = extract_with_its_lvs(output, *options)
    assert backup.read_bytes() == original
    assert run.code == 0, run.output
    assert ('Cache hit' if hit else 'Cache miss') in run.output, run.output
    assert path.samefile(backup) == hit
    read_pex_result(run.result_path)


def test_out_result_records_unsafe_cache_after_run_directory_is_known(tmp_path: Path):
    output, cache, metadata = tmp_path / 'out', tmp_path / 'cache', tmp_path / 'run.json'
    options = ('--mode', 'CC', '--cache-lvs', 'y', '--cache-dir', str(cache), '--out-result', str(metadata))
    first = extract_with_its_lvs(output, *options)
    assert first.code == 0, first.output
    assert json.loads(metadata.read_text(encoding='utf-8'))['stage'] == 'done'
    # Validation rejects this link after identifying the run but before deciding on metadata.
    database = nfet_cache_directory(cache) / 'nfet_li1.lvsdb.gz'
    external = database.rename(tmp_path / 'earlier.lvsdb.gz')
    database.symlink_to(external)
    retry = extract_with_its_lvs(output, *options)
    assert retry.code == 1, retry.output
    failure = json.loads(metadata.read_text(encoding='utf-8'))
    assert (failure['stage'], failure['exit_code']) == ('arguments', 1)
    assert Path(failure['run_dir']).samefile(first.result_path.parent)
    assert any('Unsafe preparation file' in message and str(database) in message for message in failure['errors'])
    assert database.samefile(external)


@pytest.mark.parametrize('case,created_by', [
    ('database-directory', None), ('fingerprint-directory', None), ('same-database', None),
    ('same-directory', None), ('fingerprint-pipe', None), ('linked-pipe', None),
    ('database-directory', 'metadata'), ('fingerprint-directory', 'metadata'), ('fingerprint-pipe', 'metadata'),
    ('database-directory', 'cache'), ('fingerprint-directory', 'cache'),
    ('database-directory', 'reachable'), ('fingerprint-directory', 'reachable-link'),
    ('database-directory', 'link'), ('fingerprint-directory', 'link'), ('fingerprint-pipe', 'link'),
])
def test_reject_unsafe_lvs_cache_entry(tmp_path: Path, case: str, created_by: Optional[str]):
    pipe = case.endswith('-pipe')
    if pipe and os.name != 'posix':
        pytest.skip('POSIX named pipe')
    cache = tmp_path / 'cache'
    options = ('--mode', 'CC', '--cache-lvs', 'y', '--cache-dir', str(cache))
    output = tmp_path / 'out'
    seed = extract_with_its_lvs(output, *options)
    assert seed.code == 0, seed.output
    previous = seed.result_path.read_bytes()
    directory = nfet_cache_directory(cache)
    database = directory / 'nfet_li1.lvsdb.gz'
    fingerprint = directory / 'nfet_li1.lvs_fingerprint.pb.json'
    if case == 'same-directory':
        # The file looks regular even though a parent link makes the copy source and destination identical.
        shutil.copyfile(fingerprint, seed.result_path.parent / fingerprint.name)
        directory.rename(tmp_path / 'old-cache')
        directory.symlink_to(seed.result_path.parent, target_is_directory=True)
    elif case == 'same-database':
        database.unlink()
        database.symlink_to(seed.result_path.parent / database.name)
    elif pipe:
        fingerprint.unlink()
        fifo = tmp_path / 'pipe' if case == 'linked-pipe' else fingerprint
        os.mkfifo(fifo)
        if fifo != fingerprint:
            fingerprint.symlink_to(fifo)
    else:
        path = database if case == 'database-directory' else fingerprint
        path.unlink()
        path.mkdir()

    if created_by:
        new = tmp_path / 'new'
        # Include an ordinary cache path so both lookup outcomes are exercised on POSIX.
        cache_path = cache if created_by.startswith('reachable') else new / '..' / cache.name
        if created_by in ('link', 'reachable-link'):
            # Hide the spelling of the cache path from the command line.
            alias = tmp_path / 'alias'
            alias.symlink_to(cache_path, target_is_directory=True)
            cache_path = alias
        # Windows normalizes 'new/..' before lookup. On POSIX creating 'new'
        # can expose a cache entry for the first time, even through a link.
        reachable = cache_path.is_dir()
        options += ('--cache-dir', str(cache_path))
        if created_by != 'cache':
            options += ('--out-result', str(new / 'metadata.json'))

    def deadline(signum: int, frame: object):
        raise AssertionError('opening the fingerprint waited for a pipe writer')

    # A FIFO without a writer would otherwise block the test indefinitely.
    if pipe:
        original_handler = signal.signal(signal.SIGALRM, deadline)
        signal.alarm(5)
    try:
        retry = extract_with_its_lvs(output, *options)
    finally:
        if pipe:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, original_handler)
    assert retry.code == ExitCode.DIAGNOSTIC_ERRORS, retry.output
    diagnostic = ' '.join(retry.output.split())
    assert 'Unsafe preparation file' in diagnostic or "also the run's database" in diagnostic, retry.output
    if not created_by:
        assert str(directory) in diagnostic, retry.output
    elif created_by == 'cache' or not reachable:
        assert not new.exists()
    else:
        # The failure copy can safely create its own parent when doing so
        # cannot expose a previously hidden cache entry.
        failure = json.loads((new / 'metadata.json').read_text(encoding='utf-8'))
        assert (failure['stage'], failure['exit_code']) == ('arguments', retry.code)
        assert any('Unsafe preparation file' in message for message in failure['errors'])
    if case in ('database-directory', 'fingerprint-directory'):
        assert path.is_dir() and not any(path.iterdir())
    assert seed.result_path.read_bytes() == previous


@pytest.mark.parametrize('exists,linked', [(True, False), (False, False), (True, True), (False, True)])
def test_cache_parent_with_regular_entries(tmp_path: Path, exists: bool, linked: bool):
    # Missing parents before '..' are safe when creating them exposes ordinary cache files.
    parent = tmp_path / 'parent'
    if exists:
        parent.mkdir()
    cache = parent / '..' / 'cache'
    if linked:
        alias = tmp_path / 'alias'
        alias.symlink_to(cache, target_is_directory=True)
        cache = alias
    options = ('--mode', 'CC', '--cache-lvs', 'y', '--cache-dir', str(cache))
    first = extract_with_its_lvs(tmp_path / 'first', '--mode', 'CC', '--cache-lvs', 'y',
                                 '--cache-dir', str(tmp_path / 'cache'))
    assert first.code == 0 and 'Cache miss' in first.output, first.output
    second = extract_with_its_lvs(tmp_path / 'second', *options, '--out-result', str(parent / 'metadata.json'))
    assert second.code == 0 and 'Cache hit' in second.output, second.output


def test_binary_lvs_fingerprint_is_a_cache_miss(tmp_path: Path):
    cache = tmp_path / 'cache'
    options = ('--mode', 'CC', '--cache-lvs', 'y', '--cache-dir', str(cache))
    seed = extract_with_its_lvs(tmp_path / 'seed', *options)
    assert seed.code == 0, seed.output
    previous = seed.result_path.read_bytes()
    fingerprint = nfet_cache_directory(cache) / 'nfet_li1.lvs_fingerprint.pb.json'
    fingerprint.unlink()
    fingerprint.hardlink_to(seed.result_path)

    retry = extract_with_its_lvs(tmp_path / 'out', *options)
    assert retry.code == 0 and 'Cache miss' in retry.output, retry.output
    assert seed.result_path.read_bytes() == previous
    assert not fingerprint.samefile(seed.result_path)
    again = extract_with_its_lvs(tmp_path / 'again', *options)
    assert again.code == 0 and 'Cache hit' in again.output, again.output


@pytest.mark.parametrize('name', ['nfet_li1_lvs.log', 'nfet_li1_extracted.cir'])
def test_cache_miss_protects_files_written_by_lvs(tmp_path: Path, name: str):
    first = extract(tmp_path / 'first', NFET, '--mode', 'CC')
    assert first.code == 0, first.output
    original = first.result_path.read_bytes()
    output = tmp_path / 'out'
    path = output / 'nfet_li1__nfet_li1' / name
    path.parent.mkdir(parents=True)
    path.hardlink_to(first.result_path)
    run = extract_with_its_lvs(output, '--cache-lvs', 'y', '--cache-dir', str(tmp_path / 'empty'))
    assert first.result_path.read_bytes() == original
    assert run.code == ExitCode.DIAGNOSTIC_ERRORS, run.output
    assert str(path) in ' '.join(run.output.split()), run.output


@pytest.mark.parametrize('separate, name', [(False, 'nfet_li1.lvsdb.gz'), (True, 'nfet_li1.lvsdb.gz'),
                                            (True, 'nfet_li1.lvs_fingerprint.pb.json')])
def test_result_preserves_lvs_cache_on_retry(tmp_path: Path, separate: bool, name: str):
    # A separate cache can be hit even before the first run in this output directory. If its fingerprint
    # survives but its database is replaced, every later hit tries to read JSON as an LVS database.
    out_dir = tmp_path / 'out'
    cache = tmp_path / 'cache' if separate else out_dir / '.kpex_cache'
    options = ['--cache-lvs', 'y']
    if separate:
        options += ['--cache-dir', str(cache)]
    seed = extract_with_its_lvs(tmp_path / 'seed' if separate else out_dir, *options)
    assert seed.code == 0, seed.output
    cached = nfet_cache_directory(cache) / name
    original = cached.read_bytes()
    retry = extract_with_its_lvs(out_dir, *options, '--out-result', str(cached))
    assert retry.code == 1, retry.output
    assert f'--out-result {cached} would overwrite' in ' '.join(retry.output.split())
    assert cached.read_bytes() == original
    again = extract_with_its_lvs(out_dir, *options)
    assert again.code == 0 and 'Cache hit' in again.output, again.output


@pytest.mark.parametrize('default', [False, True])
def test_result_preserves_cache_traversal_before_parent(tmp_path: Path, default: bool):
    out = tmp_path / 'out'
    result = out / 'nfet_li1__nfet_li1' / RESULT_FILE_NAME if default else tmp_path / 'meta'
    cache = result / 'child' / '..' / '..' / 'cache'
    options = ['--cache-lvs', 'y', '--cache-dir', str(cache)]
    # On Windows the OS drops the names before '..'. On POSIX the writer must traverse both.
    drops_names = (tmp_path / 'missing' / '..').is_dir()
    extra = [] if default else ['--out-result', str(result)]
    first = extract_with_its_lvs(out, *options, *extra)
    if drops_names:
        assert first.code == 0, first.output
        assert result.is_file()
    else:
        assert first.code == 1, first.output
        assert f'would overwrite the directory {result}' in ' '.join(first.output.split())
        assert not result.exists()
    retry = extract_with_its_lvs(out) if default else extract_with_its_lvs(out, *options)
    assert retry.code == 0, retry.output


@pytest.mark.parametrize('collision', ['database', 'directory', 'default'])
def test_result_cannot_take_lvs_cache_directories(tmp_path: Path, collision: str):
    out_dir = tmp_path / 'out'
    metadata = out_dir / 'nfet_li1__nfet_li1' / RESULT_FILE_NAME
    cache = metadata if collision == 'default' else tmp_path / 'cache'
    database = nfet_cache_directory(cache) / 'nfet_li1.lvsdb.gz'
    destination = database / 'run.json' if collision == 'database' else cache
    options = [] if collision == 'default' else ['--out-result', str(destination)]
    run = extract_with_its_lvs(out_dir, '--cache-lvs', 'y', '--cache-dir', str(cache), *options)
    assert run.code == 1, run.output
    problem = f'would use the file {database} as a directory' if collision == 'database' else \
        f'would overwrite the directory {cache}'
    assert problem in ' '.join(run.output.split())
    assert not cache.exists()


@pytest.mark.parametrize('out_dir', ['output', 'work/../output'])
def test_result_of_the_lvs_of_its_run_checks_its_lvs_database(tmp_path: Path, out_dir: str):
    # The GDS mode: the result refers to the LVS database that the LVS of its run wrote, next to it,
    # whose SHA256 is checked, but not read, as the connectivity snapshot next to it replaces it.
    # Written again into the run directory, the result, the snapshot and that database stay as they are.
    # Both artifacts are referenced below the run directory however --out-dir spells it (#807)
    (tmp_path / 'work').mkdir()
    direct = extract_with_its_lvs(tmp_path / out_dir)
    assert direct.code == 0, direct.output
    lvs_database = direct.result_path.parent / 'nfet_li1.lvsdb.gz'
    snapshot = direct.result_path.parent / 'nfet_li1_k25d_pex_connectivity.pb'
    saved = direct.result_path.read_bytes(), lvs_database.read_bytes(), snapshot.read_bytes()
    written = {key: text_without_date(path) for key, path in direct.written().items()}

    again = extract_again_with_its_lvs(tmp_path / out_dir, direct.result_path)
    assert again.code == 0, again.output
    assert {key: text_without_date(path) for key, path in again.written().items()} == written
    assert (direct.result_path.read_bytes(), lvs_database.read_bytes(), snapshot.read_bytes()) == saved
    assert again.cli.run_result.inputs['pex_result'] == str(direct.result_path)

    # Its LVS database is an artifact of the result, not an input: --lvsdb, even with that database, is another run
    output = rejected(tmp_path, direct.result_path, '--mode', 'RC', '--layout', NFET.gds_path,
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
    (('--2.5D', '--report-resistances', 'y'), 'nfet_li1_k25d_pex_result.pb', 'not with --report-resistances'),
    (('--2.5D', '--check-device-caps'), 'nfet_li1_k25d_pex_result.pb', 'not with --check-device-caps'),
    (('--2.5D', '--jobs', '2'), 'nfet_li1_k25d_pex_result.pb', 'not with --jobs'),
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


@pytest.mark.parametrize('name,format_name,expected', [
    ('kpex_plain.log', 'spice', ExitCode.USAGE), ('kpex.log', 'spice', ExitCode.USAGE),
    ('unnamed_LVS_layers.gds.gz', 'spice', ExitCode.DIAGNOSTIC_ERRORS),
    ('nonempty_LVS_layers.gds.gz', 'spice', ExitCode.DIAGNOSTIC_ERRORS),
    ('k25d_pex_report.rdb.gz', 'spice', ExitCode.DIAGNOSTIC_ERRORS),
    ('k25d_pex_netlist.csv', 'spice', ExitCode.DIAGNOSTIC_ERRORS),
    ('k25d_pex_netlist.dspf', 'dspf', ExitCode.DIAGNOSTIC_ERRORS),
    ('k25d_pex_netlist.inc', 'vacask', ExitCode.DIAGNOSTIC_ERRORS),
    ('k25d_pex_netlist.options.inc', 'vacask', ExitCode.DIAGNOSTIC_ERRORS),
    # Reduction uses a different writer even for SPICE, and changes the base name for conversions.
    ('k25d_pex_netlist_reduced.spice', 'spice', ExitCode.DIAGNOSTIC_ERRORS),
    ('k25d_pex_netlist_reduced.dspf', 'dspf', ExitCode.DIAGNOSTIC_ERRORS),
    ('k25d_pex_netlist_reduced.inc', 'vacask', ExitCode.DIAGNOSTIC_ERRORS),
    ('k25d_pex_netlist_reduced.options.inc', 'vacask', ExitCode.DIAGNOSTIC_ERRORS),
    ('external.spice', 'spice', ExitCode.DIAGNOSTIC_ERRORS),
    ('external.dspf', 'dspf', ExitCode.DIAGNOSTIC_ERRORS),
    ('external.inc', 'vacask', ExitCode.DIAGNOSTIC_ERRORS),
    ('external.options.inc', 'vacask', ExitCode.DIAGNOSTIC_ERRORS),
    # These writers already replace their destinations and can safely break a hard link.
    ('k25d_pex_netlist.spice', 'spice', 0), ('l2n_extracted.oas', 'spice', 0),
    ('l2n_internal.oas', 'spice', 0), (RESULT_FILE_NAME, 'spice', 0), ('run.json', 'spice', 0),
])
def test_linked_extraction_output_preserves_previous_result(tmp_path: Path, name: str, format_name: str,
                                                           expected: int):
    # The first result is unrelated to the second run, so checking only the command-line inputs misses it.
    first = extract(tmp_path / 'first', NFET, '--mode', 'CC')
    assert first.code == 0, first.output
    saved = first.result_path.read_bytes()
    result = read_pex_result(first.result_path)
    output = tmp_path / 'second'
    directory = output / 'nfet_li1__nfet_li1'
    directory.mkdir(parents=True)
    options = ['--mode', 'RC', '--reduce', 'floating'] if '_reduced' in name else ['--mode', 'CC']
    options.extend(['--netlist-format', format_name])
    if name.startswith('external.'):
        path = output / name
        options.extend(['--out-netlist', str(output / name.replace('.options.inc', '.inc'))])
    elif name == 'run.json':
        path = output / name
        options.extend(['--out-result', str(path)])
    elif name.endswith('.log'):
        path = output / name
    elif name == RESULT_FILE_NAME:
        path = directory / name
    else:
        path = directory / f'nfet_li1_{name}'
    path.hardlink_to(first.result_path)

    run = extract(output, NFET, *options)
    assert first.result_path.read_bytes() == saved
    assert read_pex_result(first.result_path) == result
    assert run.code == expected, run.output
    if expected:
        assert str(path) in ' '.join(run.output.split()), run.output
        assert not run.written() and not any(f.kind == FileKind.PEX_RESULT for f in run.cli.run_result.files)
    else:
        assert path.is_file() and not path.samefile(first.result_path)
        assert_same_netlists(first, run)


@pytest.mark.parametrize('name', ['k25d_pex_netlist.spice', 'l2n_extracted.oas', 'l2n_internal.oas', 'replay'])
def test_symbolic_link_to_saved_result(tmp_path: Path, name: str):
    # KLayout replaces hard links safely, but follows a symbolic link before replacing its target.
    first = extract(tmp_path / 'first', NFET, '--mode', 'CC')
    assert first.code == 0, first.output
    saved = first.result_path.read_bytes()
    out = tmp_path / 'second'
    directory = out / 'nfet_li1__nfet_li1'
    directory.mkdir(parents=True)
    suffix = 'k25d_pex_netlist.spice' if name == 'replay' else name
    link = directory / f'nfet_li1_{suffix}'
    link.symlink_to(first.result_path)
    if name == 'replay':
        run = extract_again(out, NFET, first.result_path, '--mode', 'CC')
    else:
        run = extract(out, NFET, '--mode', 'CC')
    assert first.result_path.read_bytes() == saved
    read_pex_result(first.result_path)
    assert not link.is_symlink() and link.is_file()
    assert_same_netlists(first, run)


@pytest.mark.parametrize('case', ['spice', 'vacask-options', 'rotated-log'])
def test_linked_netlist_after_validation(tmp_path: Path, case: str):
    first = extract(tmp_path / 'first', NFET, '--mode', 'CC')
    assert first.code == 0, first.output
    saved = first.result_path.read_bytes()
    out = tmp_path / 'second'
    directory = out / 'nfet_li1__nfet_li1'
    directory.mkdir(parents=True)
    options = ['--mode', 'CC']
    if case == 'rotated-log':
        # Log rotation moves the hard link to a previously absent destination after validation.
        old = directory / 'kpex.log'
        old.hardlink_to(first.result_path)
        stamp = datetime.fromtimestamp(old.stat().st_ctime).strftime('%Y-%m-%d_%H-%M-%S')
        destination = directory / f'kpex_{stamp}.bak.log'
        assert not destination.exists()
    else:
        # Saving the input creates 'new'. Only then can POSIX look up the link through 'new/..'.
        linked = 'external.spice' if case == 'spice' else 'external.options.inc'
        (out / linked).hardlink_to(first.result_path)
        destination = out / 'new' / '..' / ('external.spice' if case == 'spice' else 'external.inc')
        options.extend(['--out-pex-input', str(out / 'new' / 'input.pb')])
        if case == 'vacask-options':
            options.extend(['--netlist-format', 'vacask'])
    run = extract(out, NFET, *options, '--out-netlist', str(destination))
    assert first.result_path.read_bytes() == saved
    read_pex_result(first.result_path)
    assert run.code == ExitCode.DIAGNOSTIC_ERRORS, run.output
    assert not run.written()


@pytest.mark.parametrize('case', ['dummy', 'replay', 'export', 'cache-hit'])
def test_linked_gds_output(tmp_path: Path, case: str):
    # Replay can refer to its own input through an unused scratch file. It need not write that file.
    first = extract_with_its_lvs(tmp_path / 'first', '--mode', 'CC')
    assert first.code == 0, first.output
    saved = first.result_path.read_bytes()
    out = tmp_path / 'second'
    directory = out / 'nfet_li1__nfet_li1'
    directory.mkdir(parents=True)
    if case == 'export':
        layout = kdb.Layout()
        layout.read(NFET.gds_path)
        layout.create_cell('OTHER')
        source = tmp_path / 'nfet_li1.gds'
        layout.write(str(source))
        (directory / 'nfet_li1_exported.gds.gz').hardlink_to(first.result_path)
        run = extract(out, NFET, '--mode', 'CC', '--layout', str(source), '--cell', 'nfet_li1')
    elif case == 'cache-hit':
        options = ('--mode', 'CC', '--cache-lvs', 'y', '--cache-dir', str(tmp_path / 'cache'))
        seed = extract_with_its_lvs(tmp_path / 'seed', *options)
        assert seed.code == 0, seed.output
        (directory / 'nfet_li1.lvsdb.gz').hardlink_to(first.result_path)
        run = extract_with_its_lvs(out, *options)
    else:
        (directory / 'nfet_li1_dummy_schematic.spice').hardlink_to(first.result_path)
        if case == 'replay':
            run = extract_again_with_its_lvs(out, first.result_path, '--mode', 'CC')
        else:
            run = extract_with_its_lvs(out, '--mode', 'CC')
    assert first.result_path.read_bytes() == saved
    read_pex_result(first.result_path)
    if case == 'replay':
        assert_same_netlists(first, run)
    else:
        assert run.code == ExitCode.DIAGNOSTIC_ERRORS, run.output
        assert not run.written()


@pytest.mark.parametrize('format_name', ['spice', 'dspf', 'vacask'])
def test_regular_extraction_outputs_allow_rerun(tmp_path: Path, format_name: str):
    options = ('--mode', 'CC', '--netlist-format', format_name, '--out-netlist', str(tmp_path / 'external.inc'),
               '--report-caps', 'y')
    first = extract(tmp_path, NFET, *options)
    assert first.code == 0, first.output
    directory = first.result_path.parent
    for name in ('kpex_plain.log', 'kpex.log'):
        (tmp_path / name).write_text('previous log', encoding='utf-8')
    for name in ('report.rdb.gz', 'netlist.csv'):
        (directory / f'nfet_li1_k25d_pex_{name}').write_bytes(b'previous output')
    again = extract(tmp_path, NFET, *options)
    assert again.code == 0, again.output
    read_pex_result(again.result_path)
    for name in ('report.rdb.gz', 'netlist.csv'):
        assert (directory / f'nfet_li1_k25d_pex_{name}').read_bytes() not in (b'', b'previous output')


def test_netlist_rewrite_skips_linked_report_but_protects_csv(tmp_path: Path):
    first = extract(tmp_path / 'first', NFET, '--mode', 'CC')
    assert first.code == 0, first.output
    saved = first.result_path.read_bytes()
    output = tmp_path / 'again'
    directory = output / 'nfet_li1__nfet_li1'
    directory.mkdir(parents=True)
    (directory / 'nfet_li1_k25d_pex_report.rdb.gz').hardlink_to(first.result_path)
    rewritten = extract_again(output, NFET, first.result_path, '--mode', 'CC')
    assert_same_netlists(first, rewritten)
    assert first.result_path.read_bytes() == saved

    csv = directory / 'nfet_li1_k25d_pex_netlist.csv'
    csv.unlink()
    csv.hardlink_to(first.result_path)
    refused = extract_again(output, NFET, first.result_path, '--mode', 'CC')
    assert first.result_path.read_bytes() == saved
    read_pex_result(first.result_path)
    assert refused.code == ExitCode.DIAGNOSTIC_ERRORS, refused.output
    assert str(csv) in ' '.join(refused.output.split()), refused.output


# NOTE: the inputs on the command line are checked before the first write, to --out-result, before the result is read.
#       A copy of the LVS database, which the replay would overwrite otherwise
@pytest.mark.parametrize('option', ['--out-result', '--out-netlist', '--out_spice'])
@pytest.mark.parametrize('alias', [False, True], ids=['same-path', 'hard-link'])
@pytest.mark.parametrize('input_option', ['--from-result', '--lvsdb'])
def test_replay_preserves_input_when_output_aliases_it(tmp_path: Path, nfet_result: Path, input_option: str,
                                                       option: str, alias: bool):
    result, lvs_database = tmp_path / 'saved.pb', tmp_path / 'nfet_li1.lvsdb.gz'
    shutil.copyfile(nfet_result, result)
    shutil.copyfile(NFET.lvsdb_path, lvs_database)
    source = result if input_option == '--from-result' else lvs_database
    original = source.read_bytes()
    destination = tmp_path / 'other' if alias else source
    if alias:
        os.link(source, destination)
    run = extract_again(tmp_path / 'output', NFET, result, '--mode', 'RC', option, str(destination),
                        lvsdb_path=str(lvs_database))
    assert run.code == ExitCode.USAGE, run.output
    assert f'{option} {destination} would overwrite {input_option} {source}' in ' '.join(run.output.split())
    assert source.read_bytes() == destination.read_bytes() == original


@pytest.fixture(scope='module')
def result_of_its_lvs(tmp_path_factory: pytest.TempPathFactory) -> Path:
    run = extract_with_its_lvs(tmp_path_factory.mktemp('its-lvs') / 'output')
    assert run.code == 0, run.output
    return run.result_path


# NOTE: the artifacts of the result, its LVS database, connectivity snapshot and extraction geometry, are known once
#       it is read, and --out-result is written only after, as it could name one. A hard link elsewhere is one of
#       them, which its replacement would keep, as the netlist doesn't, but the checks don't tell how a file is
#       written. A file beside the artifacts, which is none, is written
@pytest.mark.parametrize('artifact_name', ['nfet_li1.lvsdb.gz', 'nfet_li1_k25d_pex_connectivity.pb',
                                           'nfet_li1_k25d_pex_geometry.pbi'])
@pytest.mark.parametrize('option,alias,code', [
    ('--out-netlist', 'same-path', 1),
    ('--out-netlist', 'hard-link', 1),
    ('--out-result', 'same-path', 1),
    ('--out-result', 'relative-path', 1),
    ('--out-result', 'hard-link', 1),
    ('--out-result', 'beside', 0),
])
def test_replay_preserves_artifact_of_the_result_when_output_aliases_it(tmp_path: Path, result_of_its_lvs: Path,
                                                                        monkeypatch: pytest.MonkeyPatch,
                                                                        option: str, alias: str, code: int,
                                                                        artifact_name: str):
    shutil.copytree(result_of_its_lvs.parent, tmp_path / 'saved')
    result = tmp_path / 'saved' / result_of_its_lvs.name
    if alias == 'relative-path':
        monkeypatch.chdir(tmp_path)
        result = result.relative_to(tmp_path)
    artifact = result.parent / artifact_name
    original = artifact.read_bytes()
    destination = {'hard-link': tmp_path / 'other', 'beside': result.parent / 'run.json'}.get(alias, artifact)
    if alias == 'hard-link':
        os.link(artifact, destination)
    run = extract_again_with_its_lvs(tmp_path / 'output', result, option, str(destination))
    assert run.code == code, run.output
    rejection = f'{option} {destination} would overwrite the artifact {artifact_name} of --from-result {result}'
    assert (rejection in ' '.join(run.output.split())) == (code != 0), run.output
    assert artifact.read_bytes() == original
    if option == '--out-result' and code == 0:
        assert json.loads(destination.read_text(encoding='utf-8'))['exit_code'] == 0
    again = extract_again_with_its_lvs(tmp_path / 'again', result)
    assert again.code == 0, again.output


# NOTE: a retry in the run directory of an earlier run (#804): its result and the connectivity snapshot that it refers
#       to, each in either encoding, its extraction geometry, which is named like the snapshot, and in the GDS mode
#       the LVS database that it refers to, which a rejected retry must keep, also from --out-result, which it writes
#       before it knows the run directory, if that couldn't be in it
@pytest.mark.parametrize('option', ['--out-result', '--out-netlist'])
@pytest.mark.parametrize('saved', ['result-json', 'result-pb', 'snapshot-json', 'snapshot-pb', 'geometry-pb',
                                   'lvs-database'])
def test_retry_preserves_result_when_output_aliases_it(tmp_path: Path, option: str, saved: str):
    out_dir = tmp_path / 'output'
    kind, _, result_format = saved.partition('-')
    if saved == 'lvs-database':
        def run(*arguments: str) -> Run:
            return extract_with_its_lvs(out_dir, *arguments)
    else:
        def run(*arguments: str) -> Run:
            return extract(out_dir, NFET, '--mode', 'RC', '--pex-result-format', result_format, *arguments)
    first = run()
    assert first.code == 0, first.output
    inputs = read_pex_result(first.result_path).inputs
    snapshot = first.result_path.parent / inputs.connectivity_snapshot.path
    geometry = first.result_path.parent / inputs.extraction_geometry.path
    destination, description = {'result': (first.result_path, 'the 2.5D extraction result'),
                                'snapshot': (snapshot, 'the connectivity snapshot'),
                                'geometry': (geometry, 'the extraction geometry'),
                                'lvs': (first.result_path.parent / 'nfet_li1.lvsdb.gz', 'the LVS database')}[kind]
    saved_files = {path: path.read_bytes() for path in {first.result_path, snapshot, geometry, destination}}

    retry = run(option, str(destination))
    assert retry.code == 1, retry.output
    assert (f'{option} {destination} would overwrite {description} {destination} of the run'
            in ' '.join(retry.output.split())), retry.output
    assert not retry.written() and not any(f.kind == FileKind.PEX_RESULT for f in retry.cli.run_result.files)
    assert {path: path.read_bytes() for path in saved_files} == saved_files
    if saved == 'lvs-database':
        again = extract_again_with_its_lvs(tmp_path / 'again', first.result_path)
    else:
        again = extract_again(tmp_path / 'again', NFET, first.result_path, '--mode', 'RC')
    assert again.code == 0, again.output


# NOTE: an input in the run directory, which its name gives, at the path of a result or artifact of the run: one in
#       the encoding of the run, which it would overwrite, or in the other, which a rerun removes (see
#       remove_pex_result), so that a run failing after either would lose the input
@pytest.mark.parametrize('written', [True, False], ids=['written', 'removed'])
@pytest.mark.parametrize('kind,description,binary_suffix', [('result', 'the 2.5D extraction result', '.pb'),
                                                            ('connectivity', 'the connectivity snapshot', '.pb'),
                                                            ('geometry', 'the extraction geometry', '.pbi')])
def test_input_at_a_path_of_the_results_of_the_run_is_kept(tmp_path: Path, kind: str, description: str,
                                                           binary_suffix: str, written: bool):
    suffix = binary_suffix if written else '.pb.json'
    stem = f'nfet_li1_k25d_pex_{kind}'
    lvs_database = tmp_path / f'{stem}__nfet_li1' / f'{stem}{suffix}'
    lvs_database.parent.mkdir()
    shutil.copyfile(NFET.lvsdb_path, lvs_database)
    run = extract(tmp_path, NFET, '--mode', 'RC', '--pex-result-format', 'pb', lvsdb_path=str(lvs_database))
    assert run.code == 1, run.output
    assert (f'{description} {lvs_database} of the run would overwrite --lvsdb {lvs_database}'
            in ' '.join(run.output.split())), run.output
    assert lvs_database.read_bytes() == Path(NFET.lvsdb_path).read_bytes()
    assert sorted(path.name for path in lvs_database.parent.iterdir() if '_k25d_pex_' in path.name) == \
        [lvs_database.name]


def test_replay_rejected_before_reading_its_result_keeps_its_artifacts(tmp_path: Path, result_of_its_lvs: Path):
    # NOTE: an argument error comes before the result is read (see the next test), so its artifacts are unknown,
    #       and --out-result, which could be one of them, stays unwritten (#804)
    shutil.copytree(result_of_its_lvs.parent, tmp_path / 'saved')
    result = tmp_path / 'saved' / result_of_its_lvs.name
    artifact = result.parent / 'nfet_li1.lvsdb.gz'
    original = artifact.read_bytes()
    run = extract_again_with_its_lvs(tmp_path / 'output', result, '--out-result', str(artifact),
                                     '--cut-keep-net', 'D')
    assert run.code == 1, run.output
    assert '--cut-keep-net D needs --cut' in ' '.join(run.output.split()), run.output
    assert artifact.read_bytes() == original
    again = extract_again_with_its_lvs(tmp_path / 'again', result)
    assert again.code == 0, again.output


NEEDS_LISTING_DENIED = pytest.mark.skipif(not LISTING_CAN_BE_DENIED,
                                          reason='needs POSIX permissions of directories, which root bypasses')


@pytest.mark.parametrize('out_dir', ['output', 'missing/../output', 'work/../output'],
                         ids=['out-dir', 'parent-of-missing-directory', 'parent-of-directory'])
@pytest.mark.parametrize('spelling, listed', [('run-directory', True), ('link-target', True),
                                              pytest.param('run-directory', False, marks=NEEDS_LISTING_DENIED)],
                         ids=['run-directory', 'link-target', 'run-directory-unlisted'])
def test_retry_preserves_result_in_linked_run_directory(tmp_path: Path, spelling: str, listed: bool, out_dir: str):
    # NOTE: the run directory is a symbolic link out of --out-dir, and --out-result names the connectivity snapshot
    #       through it or in the directory it links to: below --out-dir only by the link (#804), which isn't found
    #       if --out-dir can't be listed (#812), nor before --out-dir is created, as `missing/..` (#811). A retry that
    #       fails as --out-result is a file of the run writes it neither before nor after its check
    (tmp_path / 'output').mkdir()
    (tmp_path / 'work').mkdir()
    (tmp_path / 'linked').mkdir()
    (tmp_path / 'output' / 'nfet_li1__nfet_li1').symlink_to(tmp_path / 'linked', target_is_directory=True)
    first = extract(tmp_path / 'output', NFET, '--mode', 'RC')
    assert first.code == 0, first.output
    snapshot = first.result_path.parent / read_pex_result(first.result_path).inputs.connectivity_snapshot.path
    destination = snapshot if spelling == 'run-directory' else tmp_path / 'linked' / snapshot.name
    saved = first.result_path.read_bytes(), snapshot.read_bytes()
    with contextlib.nullcontext() if listed else without_listing(tmp_path / 'output'):
        retry = extract(tmp_path.joinpath(*out_dir.split('/')), NFET, '--mode', 'RC', '--out-result', str(destination))
    assert retry.code == 1, retry.output
    assert f'--out-result {destination} would overwrite the connectivity snapshot' in ' '.join(retry.output.split()), \
        retry.output
    assert (first.result_path.read_bytes(), snapshot.read_bytes()) == saved
    again = extract_again(tmp_path / 'again', NFET, first.result_path, '--mode', 'RC')
    assert again.code == 0, again.output


@NEEDS_LISTING_DENIED
def test_run_in_out_dir_that_cannot_be_listed_writes_its_result_file(tmp_path: Path):
    # NOTE: the run may create and open its files in --out-dir, but not list them, so --out-result, elsewhere,
    #       is written once the files of the run are known (#812)
    out_dir = tmp_path / 'output'
    out_dir.mkdir()
    out_result_path = tmp_path / 'run.json'
    with without_listing(out_dir):
        run = extract(out_dir, NFET, '--mode', 'RC', '--out-result', str(out_result_path))
        assert run.code == 0, run.output
        assert json.loads(out_result_path.read_text(encoding='utf-8'))['exit_code'] == 0
        read_pex_result(run.result_path)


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
    # NOTE: beside the saved halo in the seventh significant digit, which 6 significant digits would show as it
    (('--mode', 'RC', '--halo', '8.000001'), ['--halo: the result was extracted with 8 µm, this run has 8.000001 µm']),
    (('--mode', 'RC', '--scale', 'n', '--blackbox', 'y'),
     ['--blackbox: the result was extracted with n, this run has y',
      '--scale: the result was extracted with y, this run has n']),
    (('--mode', 'RC', '--diel', 'none'), ['--diel: the result was extracted with all, this run has none']),
    (('--mode', 'RC', '--exclude-net', 'D'), ['--exclude-net: the result was extracted with none, this run has D']),
    (('--mode', 'RC', '--layout', NFET.gds_path), [f'--layout {NFET.gds_path}: the result was extracted without --layout']),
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
    with mock.patch.object(RCX25Extractor, '__init__', side_effect=AssertionError('extracts')), \
            mock.patch.object(KpexCLI, 'create_lvsdb', side_effect=AssertionError('runs LVS')):
        code, output = run_cli(KpexCLI().main, ['kpex', 'extract', '--pdk', 'sky130A', '--2.5D', '--mode', 'RC',
                                                '--layout', NFET.gds_path, '--out-dir', str(tmp_path / 'again'),
                                                '--from-result', str(nfet_result)])
    output = ' '.join(output.split())
    assert code == 1, output
    assert f'the result was extracted from the LVS database {NFET.lvsdb_path}, give it with --lvsdb' in output, \
        output


@pytest.mark.parametrize('layout', [(), ('--layout', NFET.gds_path)], ids=['lvsdb', 'gds-and-lvsdb'])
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
# Rejected as inconsistent with its connectivity snapshot


def saved_copy(tmp_path: Path, result_path: Path, change: Callable[[PEXResult], None]) -> Path:
    """
    :return: a copy of the result, changed, with its connectivity snapshot and extraction geometry,
             without its LVS database (the run gives it with --lvsdb)
    """
    copy = tmp_path / 'saved' / result_path.name
    copy.parent.mkdir()
    shutil.copyfile(result_path, copy)
    inputs = read_pex_result(result_path).inputs
    for artifact in (inputs.connectivity_snapshot, inputs.extraction_geometry):
        shutil.copyfile(result_path.parent / artifact.path, copy.parent / artifact.path)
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
    (lambda result: _renamed_net(result, 'D', 'GHOST'), 'the connectivity snapshot has no net GHOST of a resistor network'),
    (lambda result: _capacitance_on_net(result, 'GHOST'), 'the connectivity snapshot has no net GHOST of a capacitance'),
    (lambda result: setattr(_terminal_node(result).device_terminal, 'device_id', 99),
     'the device 99 of the connectivity snapshot has no terminal'),
    (lambda result: setattr(_terminal_node(result).device_terminal, 'terminal_id', 1),
     'of the connectivity snapshot has no terminal'),
    (lambda result: result.top_cell_extraction_result.rcx25_extraction.exclusion_outcome.removed_device_ids
     .append(99), 'the connectivity snapshot has no device 99 that the exclusions removed'),
    # NOTE: the netlists would lose the model of the transistor
    (lambda result: result.top_cell_extraction_result.rcx25_extraction.white_boxed_device_ids.append(1),
     'which is no metal capacitor'),
    (lambda result: setattr(result.top_cell_extraction_result.c_result.analytical_result, 'substrate_net_name',
                            'VSUBS'), 'the result has its capacitances to VSUBS'),
])
def test_result_inconsistent_with_its_snapshot_writes_no_netlist(tmp_path: Path, nfet_result: Path,
                                                                  change: Callable[[PEXResult], None], message: str):
    copy = saved_copy(tmp_path, nfet_result, change)
    assert_inconsistent_snapshot(tmp_path, NFET, copy, message, '--mode', 'RC')


@pytest.mark.parametrize('blackbox', ['n', 'y'])
def test_result_names_the_devices_that_white_box_mode_removes(plain_extraction: Callable[..., Run], blackbox: str):
    # The capacitances of white-box mode have the capacitance between the plates of the MIM capacitor,
    # so its netlists leave the device out; those of black-box mode leave it to its model
    run = plain_extraction(MIM_CAP, '--mode', 'CC', '--blackbox', blackbox)
    result = read_pex_result(run.result_path)
    snapshot = read_connectivity_snapshot(run.result_path.parent / result.inputs.connectivity_snapshot.path)
    top = next(circuit for circuit in snapshot.circuits if circuit.id == snapshot.top_circuit_id)
    mim_cap, = (device.id for device in top.devices)
    extraction = result.top_cell_extraction_result.rcx25_extraction
    assert list(extraction.white_boxed_device_ids) == ([mim_cap] if blackbox == 'n' else [])
    netlist, = (path for (kind, _), path in run.written().items() if kind == FileKind.NETLIST)
    assert ('sky130_fd_pr__cap_mim_m3_1' in Path(netlist).read_text(encoding='utf-8')) == (blackbox == 'y')


def test_result_that_keeps_a_white_boxed_device_writes_no_netlist(tmp_path: Path, plain_extraction: Callable[..., Run]):
    # Its model and the capacitances of its plates would count its capacitance twice
    direct = plain_extraction(MIM_CAP, '--mode', 'CC')
    copy = saved_copy(tmp_path, direct.result_path,
                      lambda result: result.top_cell_extraction_result.rcx25_extraction.ClearField(
                          'white_boxed_device_ids'))
    assert_inconsistent_snapshot(tmp_path, MIM_CAP, copy, 'white-box mode did not remove the metal capacitor',
                                 '--mode', 'CC')


def assert_rejected_before_netlists(tmp_path: Path, design: Design, copy: Path, messages: Sequence[str],
                                    *arguments: str):
    with mock.patch('kpex.kpex_cli.connectivity_netlist', side_effect=AssertionError('rebuilt an inconsistent result')):
        run = extract_again(tmp_path / 'again', design, copy, *arguments)
    output = ' '.join(run.output.split())
    assert run.code == ExitCode.DIAGNOSTIC_ERRORS, output
    for message in messages:
        assert message in output, output
    assert not run.written(), output


def assert_inconsistent_snapshot(tmp_path: Path, design: Design, copy: Path, message: str, *arguments: str):
    assert_rejected_before_netlists(tmp_path, design, copy,
                                    [message, 'the result is inconsistent with its connectivity snapshot'], *arguments)


def top_device_ids(result_path: Path) -> List[int]:
    """
    :return: the devices of the top circuit of the connectivity snapshot of the saved result
    """
    result = read_pex_result(result_path)
    return [device.id for device in snapshot_top_circuit(
        read_connectivity_snapshot(result_path.parent / result.inputs.connectivity_snapshot.path)).devices]


def removed_device_ids(result: PEXResult) -> MutableSequence[int]:
    return result.top_cell_extraction_result.rcx25_extraction.exclusion_outcome.removed_device_ids


CUT_NFET_ARGUMENTS = ('--mode', 'R', '--blackbox', 'y', '--layout', NFET_BESIDE_CUT.gds_path, '--cut', 'block=X')


# NOTE: the netlists leave out the devices that a result removes, which must be those of its cut cells, each once
#       (#1036). The cut cell has one of the two transistors. Without it, the netlists would have it besides the model
#       of the cell, and with the other one, they would lack that one. A comparison of their numbers would accept the
#       other one instead, and the one of the cell twice once their sets are compared. The run finds the one of the cell
#       at the device terminals of the saved geometry: of a binary result in its indexed file, of a JSON result in its
#       message. A result without geometry is rejected. The snapshot check rejects a device just above its IDs.
#       The unchanged results are the controls
@pytest.mark.parametrize('encoding,change,messages', [
    ('pb', 'none', None),
    ('json', 'none', None),
    ('pb', 'extra', ['the result removes the device {kept}, which no cut cell has']),
    ('pb', 'missing', ['the result keeps the device {cut} of the cut cells']),
    ('pb', 'other', ['the result removes the device {kept}, which no cut cell has',
                     'the result keeps the device {cut} of the cut cells']),
    ('pb', 'repeated', ['the result removes the device {cut} more than once']),
    ('pb', 'unknown', ['the connectivity snapshot has no device {unknown} that the exclusions removed',
                       'the result is inconsistent with its connectivity snapshot']),
    ('pb', 'without-geometry', ['the result has no extraction geometry']),
])
def test_result_removes_exactly_the_devices_of_its_cut_cells(tmp_path: Path, plain_extraction: Callable[..., Run],
                                                             encoding: str, change: str,
                                                             messages: Optional[Sequence[str]]):
    # NOTE: the binary result of the default format is that of the other tests
    arguments = CUT_NFET_ARGUMENTS if encoding == 'pb' else (*CUT_NFET_ARGUMENTS, '--pex-result-format', encoding)
    direct = plain_extraction(NFET_BESIDE_CUT, *arguments)
    cut, = removed_device_ids(read_pex_result(direct.result_path))
    kept, = (device_id for device_id in top_device_ids(direct.result_path) if device_id != cut)
    unknown = max(cut, kept) + 1

    def changed(result: PEXResult):
        removed = removed_device_ids(result)
        match change:
            case 'extra':
                removed.append(kept)
            case 'missing':
                del removed[:]
            case 'other':
                removed[:] = [kept]
            case 'repeated':
                removed.append(cut)
            case 'unknown':
                removed.append(unknown)
            case 'without-geometry':
                result.inputs.ClearField('extraction_geometry')

    copy = saved_copy(tmp_path, direct.result_path, changed)
    if messages is None:
        assert_same_netlists(direct, extract_again(tmp_path / 'again', NFET_BESIDE_CUT, copy, *arguments))
    else:
        assert_rejected_before_netlists(
            tmp_path, NFET_BESIDE_CUT, copy,
            [message.format(cut=cut, kept=kept, unknown=unknown) for message in messages], *arguments)


# NOTE: a result and its geometry come from one extraction, on one grid. The run scales the blocks of the cut cells
#       from the layout to the grid of the geometry, but the netlists take that of the result: with the geometry on a
#       twice as coarse grid, it would find no device in the cut cell and accept a result that keeps it, the transistor
#       beside the model of the cell, and with the result on it, the coordinates of a DSPF netlist would double.
#       So either is rejected before any netlist, whether the result removes the device of the cell or not, of a binary
#       and a JSON result. The unchanged results are the controls of
#       test_result_removes_exactly_the_devices_of_its_cut_cells
@pytest.mark.parametrize('encoding,changed,missing', [
    ('pb', 'geometry', False),
    ('pb', 'geometry', True),
    ('json', 'geometry', True),
    ('pb', 'result', False),
])
def test_result_and_its_geometry_are_on_one_grid(tmp_path: Path, plain_extraction: Callable[..., Run], encoding: str,
                                                 changed: str, missing: bool):
    arguments = CUT_NFET_ARGUMENTS if encoding == 'pb' else (*CUT_NFET_ARGUMENTS, '--pex-result-format', encoding)
    direct = plain_extraction(NFET_BESIDE_CUT, *arguments)
    unit = read_pex_result(direct.result_path).top_cell_extraction_result.rcx25_extraction.database_unit_um
    copy = saved_copy(tmp_path, direct.result_path, lambda result: None)
    geometry_reference: Optional[ArtifactReference] = None
    if changed == 'geometry':
        geometry = saved_geometry(copy)
        geometry.database_unit_um = 2 * unit
        geometry_reference = write_saved_geometry(copy, read_pex_result(copy).inputs, geometry)

    def change(result: PEXResult):
        if geometry_reference is None:
            result.top_cell_extraction_result.rcx25_extraction.database_unit_um = 2 * unit
        else:
            result.inputs.extraction_geometry.CopyFrom(geometry_reference)
        if missing:
            del removed_device_ids(result)[:]

    rewrite_result(copy, change)
    geometry_unit, result_unit = (2 * unit, unit) if changed == 'geometry' else (unit, 2 * unit)
    assert_rejected_before_netlists(tmp_path, NFET_BESIDE_CUT, copy,
                                    [f'the database unit of its extraction geometry, {geometry_unit} µm, differs from '
                                     f'that of the result, {result_unit} µm'], *arguments)


# NOTE: without cut cells, a result removes no device (#1036), else the netlists would lack it: here the only
#       transistor, also if the result has it twice
@pytest.mark.parametrize('removed,messages', [
    ([1], ['the result removes the device 1, which no cut cell has']),
    ([1, 1], ['the result removes the device 1 more than once', 'the result removes the device 1, which no cut cell has']),
])
def test_result_without_cut_cells_removes_no_device(tmp_path: Path, nfet_result: Path, removed: List[int],
                                                    messages: List[str]):
    assert top_device_ids(nfet_result) == [1]
    copy = saved_copy(tmp_path, nfet_result, lambda result: removed_device_ids(result).extend(removed))
    assert_rejected_before_netlists(tmp_path, NFET, copy,
                                    ['the devices the result removes differ from those of its cut cells', *messages],
                                    '--mode', 'RC')


def test_replay_rejects_swapped_terminals_on_same_net(tmp_path: Path, plain_extraction: Callable[..., Run]):
    # The drain and bulk both connect to VSS, but only the drain sees the extracted resistance.
    direct = plain_extraction(A21O, '--mode', 'RC')
    assert_same_netlists(direct, extract_again(tmp_path / 'control', A21O, direct.result_path, '--mode', 'RC'))

    def move_drain_to_bulk(result: PEXResult):
        terminal = next(node.device_terminal for node in _network(result, 'VSS').nodes
                        if node.device_terminal.device_id == 1 and node.device_terminal.name == 'D')
        assert terminal.terminal_id == 2
        terminal.terminal_id = 3

    copy = saved_copy(tmp_path, direct.result_path, move_drain_to_bulk)
    assert_inconsistent_snapshot(tmp_path, A21O, copy, 'terminal 3 is B, the result names it D', '--mode', 'RC')


@pytest.mark.parametrize('cell,mode,names', [
    ('cut_block_x2_wired_in_top', 'R', lambda outcome: outcome.nets_only_named_by_cut_cells),
    ('cut_plate_with_fill', 'CC', lambda outcome: outcome.floating_net_names),
])
def test_replay_rejects_unknown_exclusion_net(tmp_path: Path, plain_extraction: Callable[..., Run],
                                               cell: str, mode: str,
                                               names: Callable[[ExclusionOutcome], MutableSequence[str]]):
    # Losing a cut-cell label can add a port. A missing floating net can change which nets are grounded.
    design = Design(PDKName.IHP_SG13G2, ('test_patterns', cell + '.gds.gz'))
    args = ('--mode', mode, '--layout', design.gds_path, '--exclusion-markers', 'ignore', '--cut', 'block=X')
    direct = plain_extraction(design, *args)
    assert_same_netlists(direct, extract_again(tmp_path / 'control', design, direct.result_path, *args))

    def change(result: PEXResult):
        names(result.top_cell_extraction_result.rcx25_extraction.exclusion_outcome)[0] = 'GHOST'

    copy = saved_copy(tmp_path, direct.result_path, change)
    assert_inconsistent_snapshot(tmp_path, design, copy, 'the connectivity snapshot has no net GHOST', *args)


def test_result_of_another_cell_is_rejected(tmp_path: Path, nfet_result: Path):
    # The LVS database is not read: the cell of the result is compared with its connectivity snapshot
    copy = saved_copy(tmp_path, nfet_result,
                      lambda result: setattr(result.top_cell_extraction_result, 'cell_name', 'other'))
    run = extract_again(tmp_path / 'again', NFET, copy, '--mode', 'RC')
    output = ' '.join(run.output.split())
    assert run.code == 1, output
    assert not run.written(), output
    assert 'the result is of the cell other, the connectivity snapshot of the cell nfet_li1' in output, output
