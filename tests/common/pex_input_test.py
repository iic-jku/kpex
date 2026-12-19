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

"""Self-contained analytical input validation, independent of KLayout."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Callable
from unittest import mock

import allure
import pytest

from kpex.common import pex_input
from kpex.common.artifacts import ArtifactError, ProtobufEncoding, serialize_message
from kpex.common.pex_input import prepare_pex_input, read_pex_input, write_pex_input
from kpex.tech_catalog import load_technology_catalog
from kpex.tech_identity import message_sha256
from kpex_protobuf.kpex.klayout.lvs_input_fingerprint_pb2 import FileFingerprint
from kpex_protobuf.kpex.request.pex_input_pb2 import PEXInput
from kpex_protobuf.kpex.result.pex_result_pb2 import RCX25ExtractionSettings as Settings
from kpex_protobuf.kpex.tech.tech_catalog_pb2 import CapacitanceDataset
from kpex_protobuf.kpex.tech.tech_pb2 import Technology
from tests.common.cli_runner import run_python_script
from tests.common.connectivity_snapshot_test import device, snapshot
from tests.common.extraction_geometry_test import geometry
from tests.common.lvs_inputs import lvs_inputs
from tests.common.tech_catalog import small_catalog


pytestmark = allure.parent_suite('Unit Tests')


@pytest.fixture
def prepared(tmp_path: Path) -> PEXInput:
    selected = load_technology_catalog(small_catalog(tmp_path / 'tech'))
    record = selected.selection.to_proto()
    record.catalog_provenance.sources[0].options.update({'z': '1', 'a': '2'})
    settings = Settings(mode=Settings.MODE_CC, side_halo_um=4.5, dielectric_filter='all',
                        port_label_policy=Settings.PORT_LABEL_POLICY_AUTO,
                        exclusion_marker_mode=Settings.EXCLUSION_MARKER_MODE_IGNORE)
    return prepare_pex_input(connectivity=snapshot(), extraction_geometry=geometry(), technology=selected.tech,
                             technology_selection=record, settings=settings)


def seal(message: PEXInput):
    # Rebuild the checksum as a separate producer could. Invalid semantics must still fail.
    message.ClearField('content_sha256')
    message.content_sha256 = hashlib.sha256(message.SerializeToString(deterministic=True)).hexdigest()


def test_input_integrity_is_independent_of_encoding_and_map_order(tmp_path: Path, prepared: PEXInput):
    before = prepared.SerializeToString(deterministic=True)
    for encoding in ProtobufEncoding:
        path = tmp_path / ('input' + encoding.suffix)
        assert write_pex_input(path, prepared) == path
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert read_pex_input(path, sha256=digest) == prepared
        assert prepared.SerializeToString(deterministic=True) == before
        with pytest.raises(ArtifactError, match='SHA256 mismatch'):
            read_pex_input(path, sha256=prepared.content_sha256)
    # Reverse the actual on-disk map order, not just insertion order into a protobuf map.
    path = tmp_path / 'input.pb.json'
    old_digest = hashlib.sha256(path.read_bytes()).hexdigest()
    reverse = json.loads(path.read_bytes(), object_pairs_hook=lambda pairs: dict(reversed(pairs)))
    path.write_text(json.dumps(reverse, separators=(',', ':')) + '  ', encoding='utf-8')
    assert read_pex_input(path) == prepared
    with pytest.raises(ArtifactError, match='SHA256 mismatch'):
        read_pex_input(path, sha256=old_digest)
    assert prepared.technology.process_parasitics.side_halo != prepared.settings.side_halo_um
    assert prepared.technology_selection.resolved_technology_sha256 == message_sha256(prepared.technology)


def test_nested_unknown_fields_cannot_enter_a_prepared_input(tmp_path: Path, prepared: PEXInput):
    # Unknown wire fields survive a binary write but disappear from protobuf JSON.
    point = prepared.extraction_geometry.layers[0].net_shapes[0].polygons[0].outer.points[0]
    point.MergeFromString(b'\xf8\x07\x01')  # field 127, varint 1
    seal(prepared)
    before = prepared.SerializeToString(deterministic=True)
    rejected(tmp_path, prepared, '(?i)unknown')
    with pytest.raises(ArtifactError, match='(?i)unknown'):
        prepare_pex_input(connectivity=prepared.connectivity, extraction_geometry=prepared.extraction_geometry,
                          technology=prepared.technology, technology_selection=prepared.technology_selection,
                          settings=prepared.settings)
    assert prepared.SerializeToString(deterministic=True) == before


def test_input_reader_needs_neither_klayout_nor_source_files(tmp_path: Path, prepared: PEXInput):
    prepared.technology_selection.catalog_path = 'missing/catalog.pb.json'
    prepared.lvs_database.path = 'missing/source.lvsdb'
    prepared.lvs_database.sha256 = 'f' * 64
    seal(prepared)
    path = write_pex_input(tmp_path / 'input.pb', prepared)
    check = run_python_script(f"""
import sys
sys.modules['klayout'] = None
from pathlib import Path
from kpex.common.pex_input import read_pex_input, pex_input_technology
message = read_pex_input(Path({str(path)!r}))
assert pex_input_technology(message).selection.scenario_id == 'nominal'
""")
    assert check.returncode == 0, check.stderr


@pytest.mark.parametrize('encoding', list(ProtobufEncoding))
@pytest.mark.parametrize('remaining', [-1, 0, 1])
def test_input_size_limit_is_inclusive_for_both_directions(
        tmp_path: Path, prepared: PEXInput, encoding: ProtobufEncoding, remaining: int):
    path = tmp_path / ('input' + encoding.suffix)
    data = serialize_message(prepared, encoding)
    with mock.patch.object(pex_input, 'MAX_PEX_INPUT_BYTES', len(data) + remaining):
        if remaining < 0:
            with pytest.raises(ArtifactError, match='reader accepts'):
                write_pex_input(path, prepared)
            assert not path.exists()
            path.write_bytes(data)
            with pytest.raises(ArtifactError, match='exceeds'):
                read_pex_input(path)
        else:
            assert read_pex_input(write_pex_input(path, prepared)) == prepared


def rejected(tmp_path: Path, prepared: PEXInput, problem: str):
    path = tmp_path / 'input.pb'
    with pytest.raises(ArtifactError, match=problem):
        write_pex_input(path, prepared)
    assert not path.exists()
    path.write_bytes(prepared.SerializeToString())
    with pytest.raises(ArtifactError, match=problem):
        read_pex_input(path)


@pytest.mark.parametrize('change', [
    lambda m: setattr(m.settings, 'scale_ratio_to_fit_halo', True),
    lambda m: setattr(m.settings, 'side_halo_um', 5.0),
    lambda m: setattr(m.technology_selection, 'scenario_id', 'other'),
    lambda m: setattr(m.extraction_geometry, 'database_unit_um', 0.002),
])
def test_input_rejects_mixed_unmodified_components(
        tmp_path: Path, prepared: PEXInput, change: Callable[[PEXInput], None]):
    change(prepared)
    rejected(tmp_path, prepared, 'content SHA256 mismatch')


def disconnect_gate(message: PEXInput):
    device(message.connectivity).terminal_net_ids[1] = 0
    message.extraction_geometry.connectivity_snapshot_sha256 = pex_input.connectivity_sha256(message.connectivity)


@pytest.mark.parametrize('change,problem', [
    (lambda m: setattr(m, 'schema_version', 2), 'schema version'),
    (lambda m: m.ClearField('connectivity'), 'Missing PEX input field'),
    (lambda m: m.ClearField('technology'), 'Missing PEX input field'),
    (lambda m: m.ClearField('settings'), 'Missing PEX input field'),
    (lambda m: m.ClearField('kpex_version'), 'producer versions'),
    (lambda m: setattr(m.extraction_geometry, 'kpex_version', 'different'), 'producer versions'),
    (lambda m: setattr(m.connectivity, 'top_circuit_id', 99), 'not a circuit'),
    (lambda m: setattr(m.connectivity.circuits[0], 'name', '../outside'), 'Unsafe top cell'),
    (lambda m: setattr(m.extraction_geometry, 'connectivity_snapshot_sha256', 'a' * 64), 'connectivity snapshot'),
    (lambda m: setattr(m.extraction_geometry, 'database_unit_um', math.nan), 'database unit'),
    (disconnect_gate, 'unconnected'),
    (lambda m: m.layout.SetInParent(), 'layout fingerprint'),
    (lambda m: m.schematic.SetInParent(), 'schematic fingerprint'),
    (lambda m: m.schematic.CopyFrom(FileFingerprint(path='a.spice', sha256='A' * 64)), 'schematic fingerprint'),
    (lambda m: setattr(m.technology_selection, 'resolved_technology_sha256', 'a' * 64), 'Resolved technology'),
    (lambda m: setattr(m.technology_selection.datasets.capacitance, 'sha256', 'a' * 64), 'capacitance dataset'),
    (lambda m: m.technology_selection.ClearField('catalog_sha256'), 'catalog SHA256'),
    (lambda m: m.technology_selection.ClearField('catalog_provenance'), 'catalog data revision'),
    (lambda m: m.technology_selection.datasets.resistance.provenance.ClearField('sources'), 'at least one source'),
    (lambda m: setattr(m.settings, 'blackbox_devices', True), 'device modeling'),
    (lambda m: setattr(m.settings, 'side_halo_um', math.inf), 'Side halo'),
    (lambda m: setattr(m.settings, 'side_halo_um', 0), 'Side halo'),
    (lambda m: setattr(m.settings, 'dielectric_filter', '+unavailable'), 'Invalid dielectric filter'),
    (lambda m: setattr(m.settings, 'mode', Settings.MODE_RC), 'C or CC'),
    (lambda m: m.settings.ClearField('port_label_policy'), 'port label policy'),
    (lambda m: m.settings.excluded_net_patterns.append('G'), 'exclusions or cuts'),
])
def test_invalid_input_rejected_even_with_matching_digest(
        tmp_path: Path, prepared: PEXInput, change: Callable[[PEXInput], None], problem: str):
    change(prepared)
    seal(prepared)
    rejected(tmp_path, prepared, problem)


def with_lvs_run(message: PEXInput):
    """KPEX ran LVS of the layout, which wrote the LVS database"""
    message.layout.CopyFrom(FileFingerprint(path='/designs/nfet.gds', sha256='d' * 64))
    message.lvs_database.CopyFrom(FileFingerprint(path='/run/nfet.lvsdb.gz', sha256='e' * 64))
    message.lvs_inputs.CopyFrom(lvs_inputs(message.layout))


@pytest.mark.parametrize('change', [
    lambda m: None,
    # Recorded on Windows: the script is the deck file after the last separator of either kind
    lambda m: setattr(m.lvs_inputs.deck, 'script_path', 'C:\\pdk\\lvs\\sky130A.lvs'),
    # An undetected KLayout version is unknown, not invalid
    lambda m: m.lvs_inputs.ClearField('klayout_version'),
])
def test_lvs_inputs_are_provenance_of_the_layout_run(
        tmp_path: Path, prepared: PEXInput, change: Callable[[PEXInput], None]):
    with_lvs_run(prepared)
    change(prepared)
    seal(prepared)
    for encoding in ProtobufEncoding:
        path = write_pex_input(tmp_path / ('input' + encoding.suffix), prepared)
        assert read_pex_input(path).lvs_inputs == prepared.lvs_inputs


@pytest.mark.parametrize('change,problem', [
    # Only KPEX's own LVS run of the recorded layout has known inputs
    (lambda m: m.ClearField('lvs_database'), 'LVS inputs need the LVS database and the layout of their run'),
    (lambda m: m.ClearField('layout'), 'LVS inputs need the LVS database and the layout of their run'),
    (lambda m: setattr(m.lvs_inputs.layout, 'sha256', 'f' * 64), 'another layout than the extraction'),
    # The deck digests cover the script and every file it may include
    (lambda m: m.lvs_inputs.deck.sha256_by_relative_path.pop('sky130A.lvs'),
     "the LVS deck lacks the digest of its script 'sky130A.lvs'"),
    (lambda m: m.lvs_inputs.deck.sha256_by_relative_path.clear(), 'lacks the digest of its script'),
    (lambda m: m.lvs_inputs.deck.sha256_by_relative_path.__setitem__('rules/devices.rb', 'B' * 64),
     "the LVS deck file 'rules/devices.rb' needs a lowercase SHA256 digest"),
    (lambda m: m.lvs_inputs.deck.sha256_by_relative_path.__setitem__('', 'b' * 64),
     "the LVS deck file '' needs a lowercase SHA256 digest"),
    (lambda m: m.lvs_inputs.deck.ClearField('script_path'), 'the LVS inputs have no LVS script path'),
    (lambda m: setattr(m.lvs_inputs, 'pdk', ' '), 'the LVS inputs have no PDK'),
    (lambda m: m.lvs_inputs.ClearField('cell_name'), 'the LVS inputs have no cell'),
    (lambda m: setattr(m.lvs_inputs.schematic, 'sha256', 'c' * 63), 'the LVS schematic needs a path and a lowercase'),
    (lambda m: m.lvs_inputs.layout.ClearField('path'), 'the LVS layout needs a path and a lowercase'),
])
def test_invalid_lvs_inputs_rejected(
        tmp_path: Path, prepared: PEXInput, change: Callable[[PEXInput], None], problem: str):
    with_lvs_run(prepared)
    change(prepared)
    seal(prepared)
    rejected(tmp_path, prepared, problem)


def duplicate_overlap(tech: Technology):
    overlaps = tech.process_parasitics.capacitance.overlaps
    overlaps.append(overlaps[0])
    overlaps[-1].capacitance += 1


@pytest.mark.parametrize('change,problem', [
    (duplicate_overlap, 'overlaps table has duplicate row keys'),
    (lambda t: setattr(t.process_parasitics.capacitance.overlaps[0], 'top_layer_name', 'FAKE'), 'unknown layers'),
    (lambda t: setattr(t.process_parasitics.capacitance.sidewalls[0], 'offset', math.inf), r'\.offset is inf um'),
    (lambda t: setattr(t.process_parasitics.resistance.layers[0], 'resistance', -1), r'\.resistance is -1\.0 mOhm/sq'),
])
def test_replay_checks_resolved_technology_values(
        tmp_path: Path, prepared: PEXInput, change: Callable[[Technology], None], problem: str):
    # All digests match. The tables must meet the same requirements as at catalog resolution.
    tech = prepared.technology
    change(tech)
    parasitics = tech.process_parasitics
    selection = prepared.technology_selection
    selection.resolved_technology_sha256 = message_sha256(tech)
    selection.datasets.resistance.sha256 = message_sha256(parasitics.resistance)
    selection.datasets.capacitance.sha256 = message_sha256(
        CapacitanceDataset(capacitance=parasitics.capacitance, side_halo=parasitics.side_halo))
    seal(prepared)
    rejected(tmp_path, prepared, problem)


@pytest.mark.parametrize('change,problem', [
    (lambda t: setattr(t.lvs_computed_layers[0], 'kind', 999), 'kind'),
    (lambda t: setattr(t.device_models.device_model_mappings[0], 'kind', 999), 'kind'),
    (lambda t: setattr(t.device_models.device_model_mappings[0], 'element', 999), 'element'),
    (lambda t: t.device_models.device_model_mappings[0].capacitance_references[0].terminal_names.append('INVALID'),
     'capacitance reference terminals'),
])
def test_resealed_technology_must_still_define_layer_and_model_semantics(
        tmp_path: Path, prepared: PEXInput, change: Callable[[Technology], None], problem: str):
    change(prepared.technology)
    prepared.technology_selection.resolved_technology_sha256 = message_sha256(prepared.technology)
    seal(prepared)
    rejected(tmp_path, prepared, problem)


def test_device_references_need_recorded_dataset(tmp_path: Path, prepared: PEXInput):
    prepared.technology_selection.datasets.ClearField('device_references')
    seal(prepared)
    rejected(tmp_path, prepared, 'device reference')
