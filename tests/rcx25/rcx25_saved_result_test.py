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
The saved result of the 2.5D engine: what the reader accepts and rejects, without KLayout,
and that the netlists of an extraction derive from the result as saved.
"""

from collections import Counter
from dataclasses import fields
import math
import os
from pathlib import Path
import re
from typing import Any, Callable, List, Optional, Sequence, Tuple, Union
from unittest import mock
import weakref

import allure
from google.protobuf.internal.containers import RepeatedCompositeFieldContainer
import pytest

from kpex.common.artifacts import ArtifactError, ProtobufEncoding
from kpex.common.connectivity_snapshot import (
    read_connectivity_snapshot, snapshot_net_names, snapshot_port_labels_by_net_name, validate_connectivity_snapshot,
)
from kpex.common.pex_result import read_pex_result, stale_result_problems
from kpex.rcx25.extraction_result import FEMTOFARADS_PER_FARAD, node_name_of, node_names_by_network, \
    rcx25_result_summary
from kpex.rcx25.coupling import CouplingPolicy, CouplingPolicyError, apply_coupling_policy
from kpex.rcx25._summary import DeviceTerminalKey, NetCoupleKey
from kpex.rcx25.pex_mode import PEXMode
from kpex_protobuf.kpex.connectivity.connectivity_snapshot_pb2 import DeviceClass
from kpex_protobuf.kpex.klayout.lvs_input_fingerprint_pb2 import FileFingerprint
from kpex_protobuf.kpex.layout.device_pb2 import Device
from kpex_protobuf.kpex.r.r_network_pb2 import RNetwork, RNode, RNodeRef
from kpex_protobuf.kpex.result.pex_result_pb2 import NodeCapacitance, NodeReference, PEXResult, \
    RCX25ExtractionSettings as Settings
from tests.common.cli_runner import run_cli, run_python_script
from tests.common.device_model_mappings import device_models
from tests.common.lvs_inputs import lvs_inputs
from tests.common.numeric_assertions import approx
from tests.common.pdk_test_config import PDKName, PDKTestConfig
from tests.common.saved_pex_result import rewrite_result
from tests.common.saved_rcx25_result import SavedRCX25Result, rcx25_result, save_rcx25_result

pytestmark = allure.parent_suite('Unit Tests')

MODES = [Settings.MODE_R, Settings.MODE_C, Settings.MODE_CC, Settings.MODE_RC]

# NOTE: the device classes of rcx25_result's technology, which has no metal capacitors
NO_METAL_CAPACITORS = device_models()
MIM_CAP_MODELS = device_models({'lvs_device_class_name': 'mim', 'kind': 'KIND_METAL_CAPACITOR'})


@pytest.fixture
def saved(tmp_path: Path) -> SavedRCX25Result:
    return save_rcx25_result(tmp_path / 'run')


def network(result: PEXResult, net_name: str) -> RNetwork:
    return next(n for n in result.top_cell_extraction_result.r_result.networks if n.net_name == net_name)


def capacitances(result: PEXResult) -> RepeatedCompositeFieldContainer[NodeCapacitance]:
    return result.top_cell_extraction_result.c_result.analytical_result.capacitances


def settings(result: PEXResult) -> Settings:
    return result.top_cell_extraction_result.rcx25_extraction.settings


LAYOUT = FileFingerprint(path='/designs/nfet.gds', sha256='d' * 64)


def _lvs_run(result: PEXResult):
    """The run's LVS wrote the result's LVS database from the layout"""
    result.inputs.layout.CopyFrom(LAYOUT)
    result.inputs.lvs_inputs.CopyFrom(lvs_inputs(LAYOUT))


def _lvs_run_of_supplied_database(result: PEXResult):
    _lvs_run(result)
    result.inputs.lvs_database_input.CopyFrom(FileFingerprint(path='/designs/nfet.lvsdb.gz', sha256='e' * 64))


def _lvs_run_of_other_layout(result: PEXResult):
    _lvs_run(result)
    result.inputs.layout.sha256 = 'f' * 64


def _pex_input_with_lvs_run(result: PEXResult):
    inputs = result.inputs
    for field in ('lvs_database_artifact', 'connectivity_snapshot', 'extraction_geometry'):
        inputs.ClearField(field)
    inputs.pex_input.CopyFrom(FileFingerprint(path='input.pb', sha256='d' * 64))
    inputs.lvs_inputs.CopyFrom(lvs_inputs(LAYOUT))


@pytest.mark.parametrize('mode,encoding', [*((mode, ProtobufEncoding.BINARY) for mode in MODES),
                                           (Settings.MODE_RC, ProtobufEncoding.JSON)])
def test_saved_result_reads_back_unchanged(tmp_path: Path, mode: Settings.Mode, encoding: ProtobufEncoding):
    saved = save_rcx25_result(tmp_path / 'run', mode=mode, encoding=encoding)
    assert read_pex_result(saved.path) == rcx25_result(saved.path.parent, saved.lvs_database,
                                                       saved.connectivity_snapshot, saved.extraction_geometry, mode)


def test_result_matches_snapshot_without_klayout(saved: SavedRCX25Result):
    # A synthetic substrate may receive capacitances even though it has no net in the snapshot.
    check = run_python_script(f"""
import sys
sys.modules['klayout'] = None
from pathlib import Path
from kpex.common.connectivity_snapshot import read_connectivity_snapshot
from kpex.common.pex_result import read_pex_result, stale_result_problems
from kpex.device_models import DeviceModels
from kpex_protobuf.kpex.tech.device_models_pb2 import DeviceModelsInfo

result = read_pex_result(Path({str(saved.path)!r}))
snapshot = read_connectivity_snapshot(Path({str(saved.connectivity_snapshot)!r}))
models = DeviceModels(DeviceModelsInfo())
assert stale_result_problems(result, snapshot, models) == []
result.top_cell_extraction_result.c_result.analytical_result.substrate_net_name = 'B'
assert 'the substrate net is VSUBS' in stale_result_problems(result, snapshot, models)[0]
""")
    assert check.returncode == 0, check.stderr


@pytest.mark.parametrize('terminal_id,net_name,second_net_id,valid', [
    (0, 'A', 2, True),   # First terminal
    (1, 'B', 2, True),   # Last terminal
    (2, 'B', 2, False),  # One past the last
    (0, 'B', 2, False),  # Right device, wrong net
    (1, 'B', 0, False),  # Unconnected
])
def test_terminal_must_connect_to_network_in_top_circuit(saved: SavedRCX25Result, terminal_id: int,
                                                         net_name: str, second_net_id: int, valid: bool):
    result = read_pex_result(saved.path)
    snapshot = read_connectivity_snapshot(saved.connectivity_snapshot)
    snapshot.device_classes.add(id=1, name='R', type=DeviceClass.RESISTOR, terminal_names=['P', 'N'])
    top, = snapshot.circuits
    top.devices.add(id=7, device_class_id=1, terminal_net_ids=[1, second_net_id])
    # The child reuses the device ID and reverses the connections. Circuit order must not select the top.
    child = snapshot.circuits.add(id=2, name='child')
    child.nets.extend(top.nets)
    child.devices.add(id=7, device_class_id=1, terminal_net_ids=[2, 1])
    top.subcircuit_instances.add(id=1, circuit_id=child.id)
    snapshot.circuits.reverse()
    validate_connectivity_snapshot(snapshot)

    node = network(result, net_name).nodes[0]
    node.node_kind = RNode.KIND_DEVICE_TERMINAL
    node.device_terminal.device_id = 7
    node.device_terminal.terminal_id = terminal_id
    node.device_terminal.name = 'P' if terminal_id == 0 else 'N'
    problems = stale_result_problems(result, snapshot, NO_METAL_CAPACITORS)
    if valid:
        assert problems == []
    else:
        assert problems == ['the device 7 of the connectivity snapshot has no terminal '
                            f'{node.device_terminal.name} on the net {net_name}']


@pytest.mark.parametrize('encoding', list(ProtobufEncoding))
@pytest.mark.parametrize('device_id', [2 ** 32 - 1, 2 ** 32, 2 ** 64 - 1])
def test_result_refers_to_devices_by_any_id_of_its_snapshot(tmp_path: Path, device_id: int,
                                                            encoding: ProtobufEncoding):
    # NOTE: a snapshot gives its devices any positive 64-bit ID: the largest of 32 bits, the next one,
    #       and the largest of 64 bits
    saved = save_rcx25_result(tmp_path / 'run', encoding=encoding)

    def terminal_of_device(result: PEXResult):
        node = network(result, 'A').nodes[0]
        node.node_kind = RNode.KIND_DEVICE_TERMINAL
        node.device_terminal.CopyFrom(Device.Terminal(device_id=device_id, terminal_id=0, name='P'))

    rewrite_result(saved.path, terminal_of_device)
    result = read_pex_result(saved.path)
    snapshot = read_connectivity_snapshot(saved.connectivity_snapshot)
    snapshot.device_classes.add(id=1, name='R', type=DeviceClass.RESISTOR, terminal_names=['P', 'N'])
    snapshot.circuits[0].devices.add(id=device_id, device_class_id=1, terminal_net_ids=[1, 2])
    validate_connectivity_snapshot(snapshot)
    assert network(result, 'A').nodes[0].device_terminal.device_id == device_id
    assert stale_result_problems(result, snapshot, NO_METAL_CAPACITORS) == []
    if encoding == ProtobufEncoding.JSON:
        # NOTE: protobuf JSON writes 64-bit integers as strings
        assert f'"device_id": "{device_id}"' in saved.path.read_text(encoding='utf-8')


# NOTE: protobuf JSON reads an integer with an exponent or a fraction as a double, which rounds 2**53 + 1 to 2**53,
#       the ID of another device: its decimal digits read exactly, so does an exponent of an exact double
@pytest.mark.parametrize('written,device_id', [
    ('"9007199254740993"', 2 ** 53 + 1),
    ('"9007199254740992e0"', 2 ** 53),
    ('"9007199254740993e0"', None),
    ('9007199254740993e0', None),
    ('9007199254740993.0', None),
])
def test_result_refers_to_no_other_device_than_the_id_written(tmp_path: Path, written: str, device_id: Optional[int]):
    saved = save_rcx25_result(tmp_path / 'run', encoding=ProtobufEncoding.JSON)
    snapshot = read_connectivity_snapshot(saved.connectivity_snapshot)
    snapshot.device_classes.add(id=1, name='R', type=DeviceClass.RESISTOR, terminal_names=['P', 'N'])
    for snapshot_device_id in (2 ** 53, 2 ** 53 + 1):
        snapshot.circuits[0].devices.add(id=snapshot_device_id, device_class_id=1, terminal_net_ids=[1, 2])
    validate_connectivity_snapshot(snapshot)

    def terminal_of_device(result: PEXResult):
        node = network(result, 'A').nodes[0]
        node.node_kind = RNode.KIND_DEVICE_TERMINAL
        node.device_terminal.CopyFrom(Device.Terminal(device_id=1, terminal_id=0, name='P'))

    rewrite_result(saved.path, terminal_of_device)
    text = saved.path.read_text(encoding='utf-8')
    assert text.count('"device_id": "1"') == 1
    saved.path.write_text(text.replace('"device_id": "1"', f'"device_id": {written}'), encoding='utf-8')
    if device_id is None:
        with pytest.raises(ArtifactError, match='has no exact double value for kpex.layout.Device.Terminal.device_id'):
            read_pex_result(saved.path)
        return
    result = read_pex_result(saved.path)
    assert network(result, 'A').nodes[0].device_terminal.device_id == device_id
    assert stale_result_problems(result, snapshot, NO_METAL_CAPACITORS) == []


def test_substrate_id_selects_top_net_by_id(saved: SavedRCX25Result):
    result = read_pex_result(saved.path)
    snapshot = read_connectivity_snapshot(saved.connectivity_snapshot)
    top, = snapshot.circuits
    top.nets.add(id=91, name='VSUBS')
    snapshot.substrate_net_id = 91
    validate_connectivity_snapshot(snapshot)
    assert stale_result_problems(result, snapshot, NO_METAL_CAPACITORS) == []
    snapshot.substrate_net_id = 2
    assert stale_result_problems(result, snapshot, NO_METAL_CAPACITORS) == [
        'the substrate net is B, the result has its capacitances to VSUBS'
    ]


@pytest.mark.parametrize('blackbox,white_boxed,removed,problems', [
    # White-box mode removes the metal capacitors, but those that a cut removes for its model
    (False, [3, 4], [], []),
    (False, [3], [4], []),
    # Black-box mode keeps them with their models
    (True, [], [], []),
    # A kept metal capacitor counts twice: its model and the capacitances of its plates
    (False, [3], [], ['white-box mode did not remove the metal capacitor C2 of the class mim']),
    (False, [], [], ['white-box mode did not remove the metal capacitor C1 of the class mim',
                     'white-box mode did not remove the metal capacitor C2 of the class mim']),
    # Another device would lose its model
    (False, [3, 4, 7], [], ['white-box mode removed the device R1 of the class R, which is no metal capacitor']),
    # Device IDs are those of the top circuit, the child reuses them
    (False, [3, 4, 9], [], ['the connectivity snapshot has no device 9 that white-box mode removed']),
])
def test_white_boxed_devices_are_the_metal_capacitors_of_the_top_circuit(saved: SavedRCX25Result, blackbox: bool,
                                                                         white_boxed: List[int], removed: List[int],
                                                                         problems: List[str]):
    result = read_pex_result(saved.path)
    extraction = result.top_cell_extraction_result.rcx25_extraction
    extraction.settings.blackbox_devices = blackbox
    extraction.white_boxed_device_ids.extend(white_boxed)
    extraction.exclusion_outcome.removed_device_ids.extend(removed)
    snapshot = read_connectivity_snapshot(saved.connectivity_snapshot)
    snapshot.device_classes.add(id=1, name='mim', type=DeviceClass.CAPACITOR, terminal_names=['A', 'B'])
    snapshot.device_classes.add(id=2, name='R', type=DeviceClass.RESISTOR, terminal_names=['P', 'N'])
    top, = snapshot.circuits
    for device_id, name, class_id in ((3, 'C1', 1), (4, 'C2', 1), (7, 'R1', 2)):
        top.devices.add(id=device_id, name=name, device_class_id=class_id, terminal_net_ids=[1, 2])
    child = snapshot.circuits.add(id=2, name='child')
    child.nets.extend(top.nets)
    child.devices.add(id=9, name='C9', device_class_id=1, terminal_net_ids=[1, 2])
    top.subcircuit_instances.add(id=1, circuit_id=child.id)
    validate_connectivity_snapshot(snapshot)
    assert stale_result_problems(result, snapshot, MIM_CAP_MODELS) == problems


def _set(field: str, value: Union[int, float]) -> Callable[[PEXResult], None]:
    def change(result: PEXResult):
        setattr(settings(result), field, value)
    return change


def _database_unit(value: float) -> Callable[[PEXResult], None]:
    def change(result: PEXResult):
        result.top_cell_extraction_result.rcx25_extraction.database_unit_um = value
    return change


def _resistance(value: float) -> Callable[[PEXResult], None]:
    def change(result: PEXResult):
        network(result, 'A').elements[0].resistance = value
    return change


def _capacitance(value: float) -> Callable[[PEXResult], None]:
    def change(result: PEXResult):
        capacitances(result)[0].capacitance = value
    return change


def _second_network_of_a(result: PEXResult):
    result.top_cell_extraction_result.r_result.networks.add().CopyFrom(network(result, 'A'))


def _repeated_pair(result: PEXResult, reversed_ends: bool):
    first = capacitances(result)[0]
    capacitances(result).add(node_a=first.node_b if reversed_ends else first.node_a,
                             node_b=first.node_a if reversed_ends else first.node_b, capacitance=1e-18)


def _node_on_net_without_network(result: PEXResult):
    capacitances(result)[1].node_b.node_id = 1


def _node_kinds_and_names(*kinds_and_names: Tuple[RNode.Kind, str]) -> Callable[[PEXResult], None]:
    """
    :return: a change of the kinds and names of the nodes 1 and 2 of A, which a resistor joins
    """
    def change(result: PEXResult):
        for node, (kind, name) in zip(network(result, 'A').nodes, kinds_and_names):
            node.node_kind, node.node_name = kind, name
            if kind == RNode.KIND_DEVICE_TERMINAL:
                node.device_terminal.SetInParent()
    return change


def _model_joins(*joins: Sequence[int]) -> Callable[[PEXResult], None]:
    """
    :return: a change that adds these model joins to A, each of these node IDs
    """
    def change(result: PEXResult):
        for node_ids in joins:
            network(result, 'A').model_joins.add(node_ids=node_ids)
    return change


def _changed_mode(mode: Settings.Mode) -> Callable[[PEXResult], None]:
    return _set('mode', mode)


def _white_boxed(*device_ids: int, removed: Sequence[int] = ()) -> Callable[[PEXResult], None]:
    """
    :return: a change to white-box mode, with these white-boxed devices, and those that the exclusions removed
    """
    def change(result: PEXResult):
        extraction = result.top_cell_extraction_result.rcx25_extraction
        extraction.settings.blackbox_devices = False
        extraction.white_boxed_device_ids.extend(device_ids)
        extraction.exclusion_outcome.removed_device_ids.extend(removed)
    return change


@pytest.mark.parametrize('change,message', [
    # Settings that no extraction has: an unset or unknown enum value
    (_set('mode', Settings.MODE_UNSPECIFIED), 'unsupported mode 0, supported: MODE_C, MODE_CC, MODE_RC, MODE_R'),
    (_set('mode', 99), 'unsupported mode 99'),
    (_set('port_label_policy', Settings.PORT_LABEL_POLICY_UNSPECIFIED), 'unsupported port-label policy 0'),
    (_set('exclusion_marker_mode', 7), 'unsupported exclusion marker mode 7'),
    # Lengths: zero is the boundary, as are the non-finite values
    (_set('side_halo_um', 0.0), 'side halo must be finite and > 0'),
    (_set('side_halo_um', -8.0), 'side halo must be finite and > 0'),
    (_set('side_halo_um', math.inf), 'side halo must be finite and > 0'),
    (_set('side_halo_um', math.nan), 'side halo must be finite and > 0'),
    (_database_unit(0.0), 'the database unit must be finite and > 0'),
    (_database_unit(math.inf), 'the database unit must be finite and > 0'),
    # White-boxed devices: the netlists leave them out, so each once, of white-box mode, not left to a model
    (lambda result: result.top_cell_extraction_result.rcx25_extraction.white_boxed_device_ids.append(3),
     'a result of black-box mode \\(--blackbox y\\) has no white-boxed devices'),
    (_white_boxed(3, 3), 'the white-boxed devices repeat a device'),
    (_white_boxed(3, 4, removed=[4]), 'the exclusions removed the white-boxed devices \\[4\\]'),
    # Content of another mode: a netlist from it would silently lack R or C
    (_changed_mode(Settings.MODE_CC), 'a result of mode MODE_CC has no resistor networks'),
    (_changed_mode(Settings.MODE_R), 'a result of mode MODE_R has no capacitances'),
    (lambda result: result.top_cell_extraction_result.c_result.ClearField('analytical_result'),
     'a result of mode MODE_RC needs its capacitances'),
    (lambda result: result.top_cell_extraction_result.c_result.field_solver_result.SetInParent(),
     'a result of the 2.5D engine has no field-solver capacitance result'),
    # Resistor networks
    (lambda result: setattr(network(result, 'A').nodes[0], 'node_kind', RNode.KIND_DEVICE_TERMINAL),
     'missing device terminal'),
    (lambda result: network(result, 'A').nodes[0].via.SetInParent(),
     'inconsistent node parameters for KIND_WIRE_JUNCTION'),
    (lambda result: setattr(network(result, 'B'), 'net_name', ''), 'a resistor network has no net name'),
    (_second_network_of_a, "the net 'A' has more than one resistor network"),
    (lambda result: setattr(network(result, 'A').nodes[1], 'node_id', 1),
     "the resistor network of 'A' has the node ID 1 twice"),
    (lambda result: network(result, 'A').elements[0].node_b.CopyFrom(RNodeRef(node_id=5)),
     "a resistor of the network of 'A' is on the node 5, which the network lacks"),
    (_resistance(-5e-324), 'not a finite value ≥ 0'),
    (_resistance(math.inf), 'not a finite value ≥ 0'),
    (_resistance(math.nan), 'not a finite value ≥ 0'),
    (lambda result: network(result, 'A').substrate_joined_node_ids.append(3),
     "the resistor network of 'A' joins the node 3, which it lacks"),
    (lambda result: network(result, 'B').model_joins.add(node_ids=[5, 7]),
     "the resistor network of 'B' joins the node 7, which it lacks"),
    # The parts of a network (#974): the netlists join the nodes of one name, so only ports may share one,
    # and a model join needs 2 nodes, each node once in the joins
    (_node_kinds_and_names((RNode.KIND_WIRE_JUNCTION, 'n'), (RNode.KIND_VIA_JUNCTION, 'n')),
     "the nodes 1 and 2 of the resistor network of 'A' are no ports, but have the same name 'n'"),
    (_model_joins([]), "a model join of the resistor network of 'A' has fewer than 2 nodes"),
    (_model_joins([1]), "a model join of the resistor network of 'A' has fewer than 2 nodes"),
    (_model_joins([1, 1]), "the model joins of the resistor network of 'A' have the node 1 twice"),
    (_model_joins([1, 2], [2, 1]), "the model joins of the resistor network of 'A' have the node 1 twice"),
    (lambda result: network(result, 'A').substrate_joined_node_ids.extend([2, 1, 2]),
     "the substrate joins of the resistor network of 'A' have the node 2 twice"),
    # Capacitances
    (lambda result: setattr(result.top_cell_extraction_result.c_result.analytical_result, 'substrate_net_name', ''),
     'the net of the capacitances to the substrate is missing'),
    (lambda result: setattr(capacitances(result)[0].node_b, 'node_id', 7),
     "a capacitance is on the node 7 of the resistor network of 'B', which the network lacks"),
    (_node_on_net_without_network,
     "a capacitance is on the node 1 of the resistor network of 'VSUBS', which the network lacks"),
    (lambda result: setattr(capacitances(result)[0].node_a, 'net_name', ''), 'a capacitance is on a node without net'),
    (lambda result: capacitances(result)[0].node_b.CopyFrom(NodeReference(net_name='A', node_id=1)),
     "between the node \\('A', 1\\) and itself"),
    (lambda result: _repeated_pair(result, reversed_ends=False), 'repeats'),
    (lambda result: _repeated_pair(result, reversed_ends=True), 'repeats'),
    (_capacitance(-5e-324), 'not a finite value ≥ 0'),
    (_capacitance(math.inf), 'not a finite value ≥ 0'),
    (_capacitance(math.nan), 'not a finite value ≥ 0'),
    # Inputs: without them, a netlist written again from the result could be of other inputs
    (lambda result: result.ClearField('inputs'), 'the inputs it derives from are missing'),
    (lambda result: setattr(result.inputs.technology, 'resolved_technology_sha256', ''),
     'the technology needs the SHA256 digest'),
    (lambda result: setattr(result.inputs.technology, 'resolved_technology_sha256', 'AB' * 32),
     'the technology needs the SHA256 digest'),
    (lambda result: result.inputs.ClearField('lvs_database_artifact'), 'the LVS database it derives from is missing'),
    (lambda result: result.inputs.ClearField('connectivity_snapshot'),
     'the connectivity snapshot it refers to is missing'),
    (lambda result: setattr(result.inputs.lvs_database_input, 'sha256', 'a' * 63),
     'the LVS database needs a lowercase SHA256 digest'),
    (lambda result: setattr(result.inputs.layout, 'path', 'cell.gds'), 'the layout needs a lowercase SHA256'),
    (lambda result: setattr(result.inputs.schematic, 'sha256', 'a' * 65), 'the schematic needs a lowercase SHA256'),
    # LVS inputs: only of the run's own LVS, of the layout it records
    (_lvs_run_of_supplied_database, 'the LVS inputs need the LVS database that their run wrote and its layout'),
    (lambda result: result.inputs.lvs_inputs.CopyFrom(lvs_inputs(LAYOUT)),
     'the LVS inputs need the LVS database that their run wrote and its layout'),
    (_lvs_run_of_other_layout, 'the LVS inputs have another layout than the extraction'),
    (_pex_input_with_lvs_run, 'a PEX input cannot be combined with layout, schematic, LVS or separate artifacts'),
])
def test_invalid_result_is_rejected(saved: SavedRCX25Result, change: Callable[[PEXResult], None], message: str):
    rewrite_result(saved.path, change)
    with pytest.raises(ArtifactError, match=f"Invalid extraction result '{re.escape(str(saved.path))}': .*{message}"):
        read_pex_result(saved.path)


@pytest.mark.parametrize('change', [
    # Just inside the bounds that the rejections above are just outside of
    lambda result: network(result, 'A').nodes[0].wire_junction.SetInParent(),
    lambda result: setattr(network(result, 'A').nodes[0], 'node_kind', RNode.KIND_EXCLUSION_PORT),
    _set('side_halo_um', 5e-324),
    _database_unit(5e-324),
    _white_boxed(),
    _white_boxed(3, 4, removed=[5]),
    _resistance(0.0),
    _resistance(-0.0),
    _resistance(1.7976931348623157e308),
    # Ports of one name, a port of the name of a node that is no port, a model join of 2 nodes, each node once
    _node_kinds_and_names((RNode.KIND_PIN, 'n'), (RNode.KIND_PIN, 'n')),
    _node_kinds_and_names((RNode.KIND_EXCLUSION_PORT, 'n'), (RNode.KIND_EXCLUSION_PORT, 'n')),
    _node_kinds_and_names((RNode.KIND_PIN, 'n'), (RNode.KIND_EXCLUSION_PORT, 'n')),
    _node_kinds_and_names((RNode.KIND_PIN, 'n'), (RNode.KIND_DEVICE_TERMINAL, 'n')),
    _model_joins([1, 2]),
    lambda result: network(result, 'A').substrate_joined_node_ids.extend([2, 1]),
    _capacitance(0.0),
    _capacitance(1.7976931348623157e308),
    lambda result: setattr(result.inputs.layout, 'sha256', '0' * 64),
    _lvs_run,
])
def test_values_at_their_bounds_are_accepted(saved: SavedRCX25Result, change: Callable[[PEXResult], None]):
    rewrite_result(saved.path, change)
    read_pex_result(saved.path)


def test_summary_keeps_the_resistors_of_the_networks(saved: SavedRCX25Result):
    # Each node of the networks is a netlist node of its own, the first of a network that of its net:
    # none of their resistors is shorted
    summary = rcx25_result_summary(read_pex_result(saved.path), saved.net_names(), saved.port_labels_by_net_name())
    assert summary.resistances == {NetCoupleKey('A', 'A.n2').normed(): 1.5, NetCoupleKey('B', 'B.n6').normed(): 1.5}


def test_saved_summary_and_grounding_without_klayout(saved: SavedRCX25Result):
    def distributed(result: PEXResult):
        # The label a collides with net A. Both labels share a node, while the
        # two ports of one device terminal put 1.5 and 3 ohms in parallel.
        a = network(result, 'A')
        pin, terminal = a.nodes
        pin.node_kind, pin.node_name = RNode.KIND_PIN, 'a'
        terminal.node_kind = RNode.KIND_DEVICE_TERMINAL
        terminal.device_terminal.device_id = 7
        terminal.device_terminal.terminal_id = 1
        terminal.device_terminal.name = 'N'
        a.nodes.add(node_id=3, node_kind=RNode.KIND_PIN, node_name='Q')
        a.nodes.add(node_id=4, node_kind=RNode.KIND_EXCLUSION_PORT, node_name='P')
        a.nodes.add(node_id=7, node_kind=RNode.KIND_DEVICE_TERMINAL, node_name='n7',
                    device_terminal=terminal.device_terminal)
        for start, end, resistance in [(1, 3, 0), (1, 7, 3), (4, 7, 2)]:
            a.elements.add(element_id=len(a.elements) + 1, node_a=RNodeRef(node_id=start),
                           node_b=RNodeRef(node_id=end), resistance=resistance)

        # Only the branch below 0.001 fF merges. The intra-net capacitance
        # stays on its nodes even when inter-net capacitance is grounded.
        caps = capacitances(result)
        caps[1].capacitance = 5e-16
        for net, node_id, farads in [('B', 5, 5e-19), ('B', 6, 1e-18), ('A', 4, 2e-15)]:
            caps.add(node_a=NodeReference(net_name='A', node_id=2),
                     node_b=NodeReference(net_name=net, node_id=node_id), capacitance=farads)

    rewrite_result(saved.path, distributed)
    check = run_python_script(f"""
import sys
sys.modules['klayout'] = None
from pathlib import Path
from tests.rcx25.rcx25_saved_result_test import _check_saved_summary
_check_saved_summary(Path({str(saved.path)!r}), Path({str(saved.connectivity_snapshot)!r}))
""")
    assert check.returncode == 0, check.stderr


def _check_saved_summary(path: Path, snapshot_path: Path):
    result = read_pex_result(path)
    snapshot = read_connectivity_snapshot(snapshot_path)
    net_names = snapshot_net_names(snapshot)
    summary = rcx25_result_summary(result, net_names, snapshot_port_labels_by_net_name(snapshot))
    reference = result.top_cell_extraction_result.c_result.analytical_result.substrate_net_name
    assert apply_coupling_policy(summary, CouplingPolicy.COUPLED, reference) is summary
    # Declared ports protect A even if the caller considers it floating.
    grounded = apply_coupling_policy(summary, CouplingPolicy.GROUNDED, reference, floating_net_names=['A'])
    for view in (summary, grounded):
        assert list(view.resistances.items()) == [
            (NetCoupleKey('Q', 'a$1'), 0.001), (NetCoupleKey('A', 'Q'), 1),
            (NetCoupleKey('A', 'P'), 2), (NetCoupleKey('B', 'B.n6'), 1.5)]
        assert view.device_terminal_nodes == {DeviceTerminalKey(7, 1): 'A'}
        assert view.label_ports == {'A': ['P', 'Q', 'a$1']}
        assert view.exclusion_ports == {'A': ['P']}
        assert view.net_by_node == {'A': 'A', 'Q': 'A', 'P': 'A', 'B': 'B', 'B.n6': 'B'}

    assert list(summary.capacitances.items()) == [
        (NetCoupleKey('A', 'B.n6'), 0.001), (NetCoupleKey('B', 'Q'), 1.0005), (NetCoupleKey('A', 'P'), 2),
        (NetCoupleKey('A', 'VSUBS'), 0.5), (NetCoupleKey('B.n6', 'VSUBS'), 0)]
    assert list(grounded.capacitances.items()) == [
        (NetCoupleKey('A', 'VSUBS'), 0.501), (NetCoupleKey('B.n6', 'VSUBS'), 0.001),
        (NetCoupleKey('B', 'VSUBS'), 1.0005), (NetCoupleKey('Q', 'VSUBS'), 1.0005), (NetCoupleKey('A', 'P'), 2)]

    with pytest.raises(CouplingPolicyError, match='floating resistive nets.*B'):
        apply_coupling_policy(summary, CouplingPolicy.GROUNDED, reference, floating_net_names=['B'])
    capacitances(result)[0].node_a.node_id = 3
    with pytest.raises(ArtifactError, match='on the netlist node Q as A, node 3, not as A, node 1'):
        rcx25_result_summary(result, net_names, snapshot_port_labels_by_net_name(snapshot))


def _joined_nodes_of_a(result: PEXResult):
    # An element without resistance makes the two nodes of A one netlist node, of the lowest node ID 1
    network(result, 'A').elements[0].resistance = 0.0


@pytest.mark.parametrize('change,message', [
    # A capacitance on node 2 would be summed with those of node 1, or dropped as on a single node
    (_joined_nodes_of_a, 'on the netlist node A as A, node 2, not as A, node 1'),
    # The net alone is the node of the network that carries the name of the net, if any
    (lambda result: capacitances(result)[0].node_a.ClearField('node_id'),
     'on the netlist node A as A alone, not as A, node 1'),
    # The next value after the largest that is finite in fF
    (_capacitance(1.797693134862316e+293), 'is not finite in fF'),
])
def test_capacitance_the_netlist_cannot_have_is_rejected(saved: SavedRCX25Result,
                                                         change: Callable[[PEXResult], None], message: str):
    # The reader can't name the netlist nodes: each reference of a capacitance must be that of its netlist node
    rewrite_result(saved.path, change)
    result = read_pex_result(saved.path)
    with pytest.raises(ArtifactError, match=message):
        rcx25_result_summary(result, saved.net_names(), saved.port_labels_by_net_name())


def test_largest_capacitance_finite_in_ff_is_accepted(saved: SavedRCX25Result):
    rewrite_result(saved.path, _capacitance(1.7976931348623157e+293))
    summary = rcx25_result_summary(read_pex_result(saved.path), saved.net_names(), saved.port_labels_by_net_name())
    assert math.isfinite(max(summary.capacitances.values()))


def test_result_of_the_2_5d_engine_has_no_solver_conductors(saved: SavedRCX25Result):
    with pytest.raises(ArtifactError, match='a result of the 2.5D engine, without conductors of a solver input'):
        read_pex_result(saved.path, conductor_ids=['A', 'B'])


@pytest.mark.parametrize('artifact', ['lvs_database', 'connectivity_snapshot', 'extraction_geometry'])
def test_changed_artifact_is_a_stale_result(saved: SavedRCX25Result, artifact: str):
    path: Path = getattr(saved, artifact)
    path.write_bytes(b'of another run')
    with pytest.raises(ArtifactError, match=re.escape(f"Artifact '{path.name}' has changed")):
        read_pex_result(saved.path)


@pytest.mark.parametrize('artifact', ['lvs_database', 'connectivity_snapshot', 'extraction_geometry'])
def test_missing_artifact_is_rejected(saved: SavedRCX25Result, artifact: str):
    path: Path = getattr(saved, artifact)
    path.unlink()
    with pytest.raises(ArtifactError, match=re.escape(f"Artifact '{path.name}' is missing or is not a regular file")):
        read_pex_result(saved.path)


@pytest.mark.skipif(os.name == 'nt', reason='creating symlinks needs a privilege on Windows')
def test_lvs_database_symlink_is_rejected(saved: SavedRCX25Result, tmp_path: Path):
    # NOTE: a link could make an LVS database outside the result's directory pass as its artifact
    target = tmp_path / 'elsewhere.lvsdb.gz'
    target.write_bytes(saved.lvs_database.read_bytes())
    saved.lvs_database.unlink()
    saved.lvs_database.symlink_to(target)
    with pytest.raises(ArtifactError, match='symlink'):
        read_pex_result(saved.path)


# NOTE: they take the most memory of the run, while the extraction of a large layout held 5 GB (#1112)
@allure.parent_suite('Integration Tests')
@pytest.mark.parametrize('pex_mode', [PEXMode.C, PEXMode.RC])
def test_extraction_is_released_before_the_netlists_are_written(tmp_path: Path, pex_mode: PEXMode):
    from kpex.kpex_cli import KpexCLI
    from kpex.rcx25.extraction_results import ExtractionResults
    from kpex.rcx25.extractor import RCX25Extractor
    from tests.common.lvsdb_fixtures import lvsdb_fixture_path

    extract, write_netlists = RCX25Extractor.extract, KpexCLI.write_kpex_2_5d_netlists
    references: List[weakref.ref] = []
    alive: List[Any] = []

    def referenced_extract(extractor: RCX25Extractor) -> ExtractionResults:
        results = extract(extractor)
        cell_results, = results.cell_extraction_results.values()
        references.extend(weakref.ref(part) for part in (extractor, results, cell_results))
        return results

    def write_without_extraction(cli: KpexCLI, **arguments: Any):
        alive.extend(part for part in (reference() for reference in references) if part is not None)
        write_netlists(cli, **arguments)

    pdk = PDKTestConfig(PDKName.SKY130A)
    lvsdb_path = lvsdb_fixture_path(pdk.name, pdk.gds_path('test_patterns', 'nfet_li1.gds.gz'))
    with mock.patch.object(RCX25Extractor, 'extract', referenced_extract), \
            mock.patch.object(KpexCLI, 'write_kpex_2_5d_netlists', write_without_extraction):
        code, output = run_cli(KpexCLI().main, ['kpex', 'extract', '--pdk', pdk.name, '--2.5D', '--mode', pex_mode,
                                                '--lvsdb', lvsdb_path, '--out-dir', str(tmp_path)])
    assert code == 0, output
    assert len(references) == 3
    assert not alive


@allure.parent_suite('Integration Tests')
@pytest.mark.parametrize('pex_mode', [PEXMode.R, PEXMode.C, PEXMode.CC, PEXMode.RC])
def test_netlists_derive_from_the_saved_result(pex_mode: PEXMode):
    from tests.rcx25.rcx25_test_helpers import RCX25Extraction

    # A cell with device terminals of several network nodes and nets coupled to the substrate
    extraction = RCX25Extraction(PDKTestConfig(PDKName.IHP_SG13G2), pex_mode, blackbox=True)
    cli = extraction.run_kpex('sg13g2_a21o_1', 'sg13g2_a21o_1.gds.gz')
    result_path = Path(cli.rcx25_result_path)
    result = read_pex_result(result_path)
    cell_results, = cli.rcx25_extraction_results.cell_extraction_results.values()
    # NOTE: the netlists of the saved result name the nodes as the extraction does, avoiding the same names
    snapshot = read_connectivity_snapshot(result_path.parent / result.inputs.connectivity_snapshot.path)
    net_names = snapshot_net_names(snapshot)
    assert cell_results.net_names() == net_names
    from_result = rcx25_result_summary(result, net_names, snapshot_port_labels_by_net_name(snapshot))
    from_extraction = cli.rcx25_extraction_results.summarize()

    for field in fields(from_result):
        if field.name != 'capacitances':
            assert getattr(from_result, field.name) == getattr(from_extraction, field.name), field.name
    assert bool(from_result.capacitances) == pex_mode.need_capacitance()
    assert bool(from_result.resistances) == pex_mode.need_resistance()

    # Each saved capacitance (F) differs from the extraction's (fF) by the rounding of the conversion only:
    # at most one unit in the last place
    extracted = cell_results.distributed_capacitances()
    names = node_names_by_network(result.top_cell_extraction_result.r_result.networks, net_names,
                                  snapshot_port_labels_by_net_name(snapshot))
    saved = {NetCoupleKey(node_name_of(c.node_a, names), node_name_of(c.node_b, names)).normed():
             c.capacitance * FEMTOFARADS_PER_FARAD for c in capacitances(result)}
    assert saved.keys() == extracted.keys()
    for key, capacitance in saved.items():
        assert abs(capacitance - extracted[key]) <= math.ulp(extracted[key]), key

    # The merge of small capacitances sums the saved ones between a pair of nets in the same order.
    # As each is positive and at most 2**-52 off relatively, a sum of n is at most n * 2**-52 off
    def nets(key: NetCoupleKey) -> NetCoupleKey:
        return NetCoupleKey(from_extraction.net_by_node.get(key.net1, key.net1),
                            from_extraction.net_by_node.get(key.net2, key.net2)).normed()

    count_by_nets = Counter(nets(key) for key in extracted)
    assert from_result.capacitances.keys() == from_extraction.capacitances.keys()
    for key, capacitance in from_result.capacitances.items():
        assert capacitance == approx(from_extraction.capacitances[key], rel=count_by_nets[nets(key)] * 2 ** -52), key

    # The capacitances are on the lowest node ID of a netlist node that several network nodes form
    lowest_node_ids = {}
    for node_names in names.values():
        for node_id, node_name in node_names.by_node_id.items():
            lowest_node_ids[node_name] = min(node_id, lowest_node_ids.get(node_name, node_id))
    references = [reference for capacitance in capacitances(result)
                  for reference in (capacitance.node_a, capacitance.node_b) if reference.HasField('node_id')]
    assert bool(references) == (pex_mode == PEXMode.RC)
    for reference in references:
        assert reference.node_id == lowest_node_ids[names[reference.net_name].by_node_id[reference.node_id]]
