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
from typing import Callable, List, Optional, Tuple
from unittest import mock

import allure
from google.protobuf.message import Message
import pytest

from kpex.common import pex_input
from kpex.common.artifacts import ArtifactError, ProtobufEncoding, serialize_message
from kpex.common.pex_input import prepare_pex_input, read_pex_input, write_pex_input
from kpex.tech_catalog import load_technology_catalog
from kpex.tech_identity import message_sha256
from kpex_protobuf.kpex.geometry.planar_shapes_pb2 import Point2D, Polygon2D
from kpex_protobuf.kpex.geometry.shapes_pb2 import Shape
from kpex_protobuf.kpex.klayout.lvs_input_fingerprint_pb2 import FileFingerprint
from kpex_protobuf.kpex.layout.extraction_exclusions_pb2 import ExtractionExclusions
from kpex_protobuf.kpex.layout.extraction_geometry_pb2 import ExtractionGeometry
from kpex_protobuf.kpex.request.pex_input_pb2 import PEXInput
from kpex_protobuf.kpex.request.pex_request_pb2 import RExtractionLayers, RExtractionRequest, RNetExtractionRequest
from kpex_protobuf.kpex.result.pex_result_pb2 import RCX25ExtractionSettings as Settings
from kpex_protobuf.kpex.tech.tech_catalog_pb2 import CapacitanceDataset
from kpex_protobuf.kpex.tech.tech_pb2 import Technology
from tests.common.cli_runner import run_python_script
from tests.common.connectivity_snapshot_test import device, snapshot
from tests.common.extraction_geometry_test import geometry, polygon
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
    # Rebuild the checksum as a separate producer could, from its definition. Invalid semantics must still fail.
    # Each field is framed by its number and the length of its payload: the message_sha256 of the parts that can
    # have maps, the deterministic binary of the other messages, or the bytes of a scalar.
    message.ClearField('content_sha256')
    digest = hashlib.sha256()
    for field, value in sorted(message.ListFields(), key=lambda item: item[0].number):
        if field.name in ('technology', 'technology_selection', 'lvs_inputs'):
            payload = message_sha256(value).encode('ascii')
        elif field.message_type is not None:
            payload = value.SerializeToString(deterministic=True)
        elif isinstance(value, bytes):
            payload = value
        else:
            payload = str(value).encode('utf-8')
        digest.update(field.number.to_bytes(8, 'big') + len(payload).to_bytes(8, 'big') + payload)
    message.content_sha256 = digest.hexdigest()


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


# NOTE: the runtimes of protobuf order the entries of a map differently in their deterministic binary encoding:
#       upb writes combine_devices before combine, the pure Python runtime the other way round (#1079). An input
#       is prepared by this runtime and read by the other, in either encoding, as a replay elsewhere does
@pytest.mark.parametrize('encoding', list(ProtobufEncoding))
def test_input_of_one_protobuf_runtime_is_read_by_the_other(tmp_path: Path, prepared: PEXInput,
                                                             encoding: ProtobufEncoding):
    from google.protobuf.internal import api_implementation
    other = 'upb' if api_implementation.Type() == 'python' else 'python'
    with_lvs_run(prepared)
    prepared.lvs_inputs.script_parameters.update({'combine': 'false', 'combine_devices': 'false'})
    message = prepare_pex_input(connectivity=prepared.connectivity, extraction_geometry=prepared.extraction_geometry,
                                technology=prepared.technology, technology_selection=prepared.technology_selection,
                                settings=prepared.settings, layout=prepared.layout,
                                lvs_database=prepared.lvs_database, lvs_inputs=prepared.lvs_inputs)
    path = write_pex_input(tmp_path / ('input' + encoding.suffix), message)
    check = run_python_script(f"""
import os
os.environ['PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION'] = {other!r}
from pathlib import Path
from google.protobuf.internal import api_implementation
assert api_implementation.Type() == {other!r}, api_implementation.Type()
from kpex.common.pex_input import read_pex_input
assert read_pex_input(Path({str(path)!r})).lvs_inputs.script_parameters['combine_devices'] == 'false'
""")
    assert check.returncode == 0, check.stderr


def with_schematic(fingerprinted: bytes, carried: Optional[bytes]) -> Callable[[PEXInput], None]:
    """
    :param fingerprinted: the bytes of the schematic of the fingerprint
    :param carried: the bytes of the schematic in the input, if any
    """
    def change(message: PEXInput):
        message.schematic.CopyFrom(FileFingerprint(path='a.spice', sha256=hashlib.sha256(fingerprinted).hexdigest()))
        if carried is not None:
            message.schematic_netlist = carried
    return change


# NOTE: CR LF and a byte that isn't UTF-8 (Latin-1 é), which a schematic may have, survive either encoding exactly,
#       as the extraction reads the bytes as it reads the file of --schematic. An empty schematic is still carried
@pytest.mark.parametrize('schematic', [b'* caf\xe9\r\n.subckt chip a\r\n.ends\r\n', b''], ids=['latin-1', 'empty'])
def test_input_carries_the_exact_bytes_of_its_schematic(tmp_path: Path, prepared: PEXInput, schematic: bytes):
    with_schematic(schematic, schematic)(prepared)
    seal(prepared)
    for encoding in ProtobufEncoding:
        again = read_pex_input(write_pex_input(tmp_path / ('input' + encoding.suffix), prepared))
        assert again.HasField('schematic_netlist')
        assert again.schematic_netlist == schematic


# NOTE: the digest of another version need not be computed as this one does, so the version comes first: the
#       user of an earlier input learns to prepare it again rather than that its content changed
@pytest.mark.parametrize('version', [pex_input.PEX_INPUT_SCHEMA_VERSION - 1, pex_input.PEX_INPUT_SCHEMA_VERSION + 1])
def test_input_of_another_version_is_prepared_again(tmp_path: Path, prepared: PEXInput, version: int):
    prepared.schema_version = version
    rejected(tmp_path, prepared, f'Unsupported PEX input schema version {version}, supported: '
                                 f'{pex_input.PEX_INPUT_SCHEMA_VERSION}; prepare the input again')


# NOTE: in a part hashed as binary, in one hashed as JSON for its maps, and in the input itself, which are found
#       in different ways. Only the parts can enter a preparation
@pytest.mark.parametrize('part', [
    lambda m: m.extraction_geometry.layers[0].net_shapes[0].polygons[0].outer.points[0],
    lambda m: m.technology,
    lambda m: m,
], ids=['geometry', 'technology', 'input'])
def test_nested_unknown_fields_cannot_enter_a_prepared_input(tmp_path: Path, prepared: PEXInput,
                                                             part: Callable[[PEXInput], Message]):
    # Unknown wire fields survive a binary write but disappear from protobuf JSON.
    part(prepared).MergeFromString(b'\xf8\x07\x01')  # field 127, varint 1
    seal(prepared)
    before = prepared.SerializeToString(deterministic=True)
    rejected(tmp_path, prepared, '(?i)unknown')
    if part(prepared) is not prepared:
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


# NOTE: only the preparation itself may skip the validation, as it has just done it. A caller can't mark a message as
#       validated: neither with True, for a message changed since then, nor with a string, which would be true as well
@pytest.mark.parametrize('validated', [True, 'false'])
def test_caller_cannot_mark_changed_input_as_validated(tmp_path: Path, prepared: PEXInput, validated: object):
    prepared.settings.side_halo_um = 5
    path = tmp_path / 'input.pb'
    with pytest.raises(TypeError, match='validated'):
        write_pex_input(path, prepared, validated=validated)
    assert not path.exists()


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
    (lambda m: setattr(m, 'schema_version', pex_input.PEX_INPUT_SCHEMA_VERSION + 1), 'schema version'),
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
    # NOTE: the bytes of a schematic that isn't the one of the fingerprint, those of a schematic without one, and a
    #       fingerprint without them, even of an empty schematic
    (with_schematic(b'.subckt chip a\n.ends\n', b'.subckt chip b\n.ends\n'), 'schematic netlist differs'),
    (with_schematic(b'', b'\n'), 'schematic netlist differs'),
    (lambda m: setattr(m, 'schematic_netlist', b''), 'if and only if the schematic fingerprint'),
    (with_schematic(b'', None), 'if and only if the schematic fingerprint'),
    (lambda m: setattr(m.technology_selection, 'resolved_technology_sha256', 'a' * 64), 'Resolved technology'),
    (lambda m: setattr(m.technology_selection.datasets.capacitance, 'sha256', 'a' * 64), 'capacitance dataset'),
    (lambda m: m.technology_selection.ClearField('catalog_sha256'), 'catalog SHA256'),
    (lambda m: m.technology_selection.ClearField('catalog_provenance'), 'catalog data revision'),
    (lambda m: m.technology_selection.datasets.resistance.provenance.ClearField('sources'), 'at least one source'),
    (lambda m: setattr(m.settings, 'blackbox_devices', True), 'device modeling'),
    (lambda m: m.device_layer_shapes.SetInParent(), 'Device layer shapes need black-box device modeling'),
    (lambda m: setattr(m.settings, 'side_halo_um', math.inf), 'Side halo'),
    (lambda m: setattr(m.settings, 'side_halo_um', 0), 'Side halo'),
    (lambda m: setattr(m.settings, 'side_halo_um', 1e300), 'Side halo must be > 0 and < 1073741.768 µm'),
    (lambda m: setattr(m.settings, 'dielectric_filter', '+unavailable'), 'Invalid dielectric filter'),
    (lambda m: m.settings.ClearField('mode'), 'require mode C, CC, R or RC, got mode 0'),
    (lambda m: m.settings.ClearField('port_label_policy'), 'port label policy'),
])
def test_invalid_input_rejected_even_with_matching_digest(
        tmp_path: Path, prepared: PEXInput, change: Callable[[PEXInput], None], problem: str):
    change(prepared)
    seal(prepared)
    rejected(tmp_path, prepared, problem)


@pytest.mark.parametrize('side_halo_um, valid', [(1073741.767, True), (1073741.768, False)])
def test_side_halo_up_to_the_coordinate_range_around_the_layout(tmp_path: Path, prepared: PEXInput,
                                                                side_halo_um: float, valid: bool):
    # The layout from (-10, -10) to (100, 100) DBU leaves (2**31 - 1 - 110) // 2 DBU on each side
    # to the extent of KLayout's boolean operations, for an edge search one DBU beyond the halo (#959)
    prepared.settings.side_halo_um = side_halo_um
    seal(prepared)
    if valid:
        path = tmp_path / 'input.pb'
        assert read_pex_input(write_pex_input(path, prepared)) == prepared
    else:
        rejected(tmp_path, prepared, 'Side halo must be > 0 and < 1073741.768 µm')


@pytest.mark.parametrize('side_halo_um', [0.0, math.inf])
def test_side_halo_that_is_not_positive_rejected_on_the_coarsest_grid(tmp_path: Path, prepared: PEXInput,
                                                                      side_halo_um: float):
    # A database unit of 1e300 µm passes the validation of the geometry. Its range of the halo
    # exceeds the largest float, and the rejection of a halo outside any range must not depend on it
    prepared.extraction_geometry.database_unit_um = 1e300
    prepared.settings.side_halo_um = side_halo_um
    seal(prepared)
    rejected(tmp_path, prepared, 'Side halo must be finite and > 0 µm')


# NOTE: the device layer shapes of a layout without metal capacitors are none, and a ring has at least 3 points.
#       A layer is the GDS pair, which another of the same GDS layer number doesn't repeat
@pytest.mark.parametrize('layers,problem', [
    ([], None),
    ([((99, 40), 3), ((99, 39), 3)], None),
    ([((99, 40), 2)], 'Invalid device layer shapes: a polygon of device layer 99/40 has an outer ring of 2 points'),
    ([((99, 40), 3), ((99, 40), 3)], 'Invalid device layer shapes: the shapes of device layer 99/40 are there more'),
])
def test_device_layer_shapes_are_checked(tmp_path: Path, prepared: PEXInput,
                                         layers: List[Tuple[Tuple[int, int], int]], problem: Optional[str]):
    prepared.settings.blackbox_devices = True
    prepared.extraction_geometry.device_modeling = ExtractionGeometry.BLACK_BOX
    prepared.device_layer_shapes.SetInParent()
    for (layer, datatype), points in layers:
        shapes = prepared.device_layer_shapes.layers.add(polygons=[polygon(*(0, 0, 10, 0, 0, 10)[:2 * points])])
        shapes.gds_pair.layer, shapes.gds_pair.datatype = layer, datatype
    seal(prepared)
    if problem is None:
        assert read_pex_input(write_pex_input(tmp_path / 'input.pb', prepared)) == prepared
    else:
        rejected(tmp_path, prepared, problem)


MARKER, CUT = ExtractionExclusions.BLOCK_KIND_MARKER, ExtractionExclusions.BLOCK_KIND_CUT


def triangle() -> Polygon2D:
    return polygon(0, 0, 10, 0, 0, 10)


def cut_cell(message: PEXInput):
    """A cut cell on met1 with the MOSFET of the snapshot, the least the exclusions of a cut have"""
    message.settings.cut_specifications.append('CELL')
    block = message.exclusions.blocks.add(name='CELL_1', kind=CUT, polygons=[triangle()])
    block.layers.add(layer_name='met1', polygons=[triangle()])
    message.exclusions.removed_devices.add(device_id=device(message.connectivity).id, block_index=0)
    message.exclusions.labels_outside_cut_cells.add(text='A', position=Point2D(x=-5, y=0))


def add_marker(message: PEXInput):
    message.settings.exclusion_marker_mode = Settings.EXCLUSION_MARKER_MODE_TIE
    message.exclusions.blocks.add(name='m1', kind=MARKER, polygons=[triangle()], on_each_layer=True)


def block(message: PEXInput) -> ExtractionExclusions.Block:
    return message.exclusions.blocks[0]


def marker(message: PEXInput) -> ExtractionExclusions.Block:
    add_marker(message)
    return message.exclusions.blocks[-1]


# NOTE: what the frontend never writes, but a changed file can have: settings and exclusions that disagree,
#       references just beyond their range (the index of a block at the count of blocks), names that another block
#       has, or that the technology lacks, and pairs of other than 2 layers. A block may take all of its shapes out
#       of a layer (--cut-keep-net), so a layer without polygons is valid, and a --cut may match no cell, leaving only
#       the labels outside the cut cells. Only a marker leaves out the capacitances of a pair of layers. A marker mode
#       must be one of the settings, neither unset nor unknown, as it decides whether the markers have ports
@pytest.mark.parametrize('change,problem', [
    (lambda m: None, None),
    (lambda m: block(m).layers[0].ClearField('polygons'), None),
    (lambda m: marker(m).capacitance_pair_layer_names.extend(['met1', 'met2']), None),
    (lambda m: block(m).capacitance_pair_layer_names.extend(['met1', 'met2']), 'which only a marker can'),
    (lambda m: setattr(m.settings, 'exclusion_marker_mode', 0), 'unsupported exclusion marker mode 0'),
    (lambda m: setattr(m.settings, 'exclusion_marker_mode', 437), 'unsupported exclusion marker mode 437'),
    (lambda m: (add_marker(m), setattr(m.exclusions.removed_devices[0], 'block_index', 0)), None),
    (lambda m: m.ClearField('exclusions'), 'Exclusions are saved if and only if'),
    (lambda m: m.settings.ClearField('cut_specifications'), 'Exclusions are saved if and only if'),
    (lambda m: (m.settings.ClearField('cut_specifications'), m.settings.excluded_net_patterns.append('G')),
     'blocks of cut cells, or the labels outside them, need settings that cut cells'),
    (lambda m: (m.exclusions.ClearField('blocks'), m.exclusions.ClearField('removed_devices')), None),
    (lambda m: (m.exclusions.ClearField('blocks'), m.exclusions.ClearField('removed_devices'),
                m.settings.ClearField('cut_specifications'), m.settings.excluded_net_patterns.append('G')),
     'blocks of cut cells, or the labels outside them, need settings that cut cells'),
    (lambda m: m.exclusions.blocks.add(name='m1', kind=MARKER, polygons=[triangle()]),
     'blocks of markers need settings that honor the exclusion markers'),
    (lambda m: m.exclusions.blocks.add(name='CELL_1', kind=CUT, polygons=[triangle()]), 'has the name of another'),
    (lambda m: setattr(block(m), 'name', ''), 'block 0 has no name'),
    (lambda m: setattr(block(m), 'kind', ExtractionExclusions.BLOCK_KIND_UNSPECIFIED), 'unsupported kind 0'),
    (lambda m: block(m).ClearField('polygons'), 'has no polygons'),
    (lambda m: block(m).polygons.append(polygon(0, 0, 10, 0)), 'has an outer ring of 2 points'),
    (lambda m: setattr(block(m), 'on_each_layer', True), 'is on each layer, but has the shapes of 1 layers'),
    (lambda m: block(m).layers.add(layer_name='met1'), "has the shapes of layer 'met1' more than once"),
    (lambda m: setattr(block(m).layers[0], 'layer_name', 'met3'), "on layer 'met3', which the technology lacks"),
    (lambda m: marker(m).capacitance_pair_layer_names.append('met1'), 'between met1, not two layers'),
    (lambda m: marker(m).capacitance_pair_layer_names.extend(['met1', 'met1']), 'between met1, met1, not two'),
    (lambda m: marker(m).capacitance_pair_layer_names.extend(['met1', 'met2', 'met1']),
     'between met1, met2, met1, not two'),
    (lambda m: block(m).labels.add(text='A', layer_name='poly'), "label 'A' of block 0 'CELL_1' is on layer 'poly'"),
    (lambda m: setattr(m.exclusions.removed_devices[0], 'device_id', 99), 'is no device of the top circuit'),
    (lambda m: m.exclusions.removed_devices.append(m.exclusions.removed_devices[0]), 'removed more than once'),
    (lambda m: setattr(m.exclusions.removed_devices[0], 'block_index', 1), 'with block 1, of 1 blocks'),
    (lambda m: (add_marker(m), setattr(m.exclusions.removed_devices[0], 'block_index', 1)), 'which is no cut cell'),
])
def test_saved_exclusions_are_checked(tmp_path: Path, prepared: PEXInput, change: Callable[[PEXInput], None],
                                      problem: Optional[str]):
    cut_cell(prepared)
    change(prepared)
    seal(prepared)
    if problem is None:
        assert read_pex_input(write_pex_input(tmp_path / 'input.pb', prepared)) == prepared
    else:
        rejected(tmp_path, prepared, problem)


def resistance_request(message: PEXInput, mode: int = Settings.MODE_R):
    """The least request of a resistance extraction: an ideal conductor, and a net of the snapshot"""
    message.settings.mode = mode
    request = message.r_extraction_request
    request.database_unit_um = message.extraction_geometry.database_unit_um
    conductor = request.layers.conductors.add(kind=RExtractionLayers.Conductor.KIND_WIRE)
    conductor.layer.id = 1
    request.net_extraction_requests.add(net_name='S')


def request(message: PEXInput) -> RExtractionRequest:
    return message.r_extraction_request


# NOTE: the request is saved exactly for the modes with resistances. Its coordinates are in the unit of the geometry,
#       so a unit just beside it is wrong too. A net of another circuit than the top one (X of SUB) is no net of the
#       extraction. The layer IDs end just below 2^24, where the extraction's ideal copies of the layers begin
@pytest.mark.parametrize('change,problem', [
    (lambda m: resistance_request(m), None),
    (lambda m: resistance_request(m, Settings.MODE_RC), None),
    (lambda m: (resistance_request(m), setattr(request(m).layers.conductors[0].layer, 'id', (1 << 24) - 1)), None),
    (lambda m: (resistance_request(m), setattr(m.settings, 'mode', Settings.MODE_CC)),
     'saved if and only if the mode is R or RC'),
    (lambda m: setattr(m.settings, 'mode', Settings.MODE_R), 'saved if and only if the mode is R or RC'),
    (lambda m: (resistance_request(m), setattr(request(m), 'database_unit_um', math.nextafter(0.001, 1))),
     r'database unit 0.001 µm differs from the one of the geometry, 0.001 µm'),
    (lambda m: (resistance_request(m), setattr(request(m), 'database_unit_um', 0.0)),
     'Invalid resistance extraction request: database unit'),
    (lambda m: (resistance_request(m), request(m).net_extraction_requests.add(net_name='X')),
     "net 'X', which the top circuit of the snapshot lacks"),
    (lambda m: (resistance_request(m), request(m).net_extraction_requests.add(net_name='S')),
     "net 'S' more than once"),
    (lambda m: (resistance_request(m), setattr(request(m).layers.conductors[0].layer, 'id', 1 << 24)),
     'the layer ID must be below 16777216'),
    (lambda m: (resistance_request(m),
                setattr(request(m).layers.conductors[0], 'sheet_resistance_ohm_per_square', -0.1)),
     'sheet resistance'),
])
def test_saved_resistance_request_is_checked(tmp_path: Path, prepared: PEXInput, change: Callable[[PEXInput], None],
                                             problem: Optional[str]):
    change(prepared)
    seal(prepared)
    if problem is None:
        assert read_pex_input(write_pex_input(tmp_path / 'input.pb', prepared)) == prepared
    else:
        rejected(tmp_path, prepared, problem)


def full_resistance_request(message: PEXInput) -> RExtractionRequest:
    """The request of resistance_request as an extraction has it, with a shape and a device terminal of its net"""
    resistance_request(message)
    full = RExtractionRequest()
    full.CopyFrom(request(message))
    net, = full.net_extraction_requests
    net.device_terminals.add(net_name='S', name='S')
    shape = net.region_by_layer.add(layer=full.layers.conductors[0].layer).region.shapes.add(
        kind=Shape.SHAPE_KIND_BOX)
    shape.box.upper_right.x = shape.box.upper_right.y = 1
    return full


# NOTE: the input leaves out the shapes and the device terminals of the nets, for which it rebuilds the request and its
#       nets. Protobuf copies unknown fields only with the message that has them, so those of either, or of what is left
#       out, would be lost unnoticed. A request without shapes and terminals is copied as it is, and the conductor in
#       either case. The unchanged requests are the controls
@pytest.mark.parametrize('full,unknown_in', [
    pytest.param(True, None, id='full'),
    pytest.param(True, lambda r: r, id='full request'),
    pytest.param(True, lambda r: r.layers.conductors[0], id='conductor of full request'),
    pytest.param(True, lambda r: r.net_extraction_requests[0], id='net of full request'),
    pytest.param(True, lambda r: r.net_extraction_requests[0].device_terminals[0], id='terminal of net'),
    pytest.param(True, lambda r: r.net_extraction_requests[0].region_by_layer[0].region.shapes[0].box.upper_right,
                 id='shape of net'),
    pytest.param(False, None, id='without shapes'),
    pytest.param(False, lambda r: r, id='request without shapes'),
    pytest.param(False, lambda r: r.net_extraction_requests[0], id='net without shapes'),
])
def test_unknown_fields_of_a_resistance_request_are_not_lost(
        prepared: PEXInput, full: bool, unknown_in: Optional[Callable[[RExtractionRequest], Message]]):
    r_request = full_resistance_request(prepared)
    if not full:
        r_request = prepared.r_extraction_request
    if unknown_in is not None:
        unknown_in(r_request).MergeFromString(b'\xf8\x07\x01')  # field 127, varint 1
    before = r_request.SerializeToString(deterministic=True)

    def prepare() -> PEXInput:
        return prepare_pex_input(connectivity=prepared.connectivity, extraction_geometry=prepared.extraction_geometry,
                                 technology=prepared.technology, technology_selection=prepared.technology_selection,
                                 settings=prepared.settings, r_extraction_request=r_request)

    if unknown_in is None:
        net, = prepare().r_extraction_request.net_extraction_requests
        assert net == RNetExtractionRequest(net_name='S')
    else:
        with pytest.raises(ArtifactError, match='Cannot prepare PEX input: Unknown protobuf fields'):
            prepare()
    assert r_request.SerializeToString(deterministic=True) == before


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
