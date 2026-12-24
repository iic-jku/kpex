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

"""The connectivity snapshot: what its reader accepts and rejects, without KLayout."""

import math
from pathlib import Path
import subprocess
import sys
from typing import Callable

import allure
import pytest

from kpex.common.artifacts import ArtifactError, ProtobufEncoding
from kpex.common.connectivity_snapshot import (
    CONNECTIVITY_SNAPSHOT_SCHEMA_VERSION, read_connectivity_snapshot, snapshot_device_parameter,
    write_connectivity_snapshot,
)
from kpex_protobuf.kpex.connectivity.connectivity_snapshot_pb2 import Circuit, ExtractionConnectivity, DeviceClass

pytestmark = allure.parent_suite('Unit Tests')

REPO_DIR = Path(__file__).resolve().parents[2]


def snapshot() -> ExtractionConnectivity:
    """
    A circuit TOP with a MOSFET on the nets S, G, D and B, which is the substrate, and an instance of SUB.
    Each ID is the smallest valid one, 1, or the next.
    """
    result = ExtractionConnectivity(schema_version=CONNECTIVITY_SNAPSHOT_SCHEMA_VERSION, kpex_version='0.0.0',
                                  top_circuit_id=1, substrate_net_id=4)
    mos = result.device_classes.add(id=1, name='nfet', type=DeviceClass.MOSFET_4,
                                    terminal_names=['S', 'G', 'D', 'B'])
    mos.parameter_definitions.add(name='W', is_primary=True, si_scaling=1e-6, geo_scaling_exponent=1.0)
    mos.parameter_definitions.add(name='L', is_primary=True, si_scaling=1e-6, geo_scaling_exponent=1.0)
    top = result.circuits.add(id=1, name='TOP')
    for net_id, name in enumerate(('S', 'G', 'D', 'B'), start=1):
        top.nets.add(id=net_id, name=name)
        top.ports.add(id=net_id, name=name, net_id=net_id)
    top.devices.add(id=1, name='M1', device_class_id=1, terminal_net_ids=[1, 2, 3, 4],
                    parameter_values=[1.0, 0.15], schematic_name='M0')
    sub = result.circuits.add(id=2, name='SUB')
    sub.nets.add(id=1, name='X')
    sub.ports.add(id=1, name='X', net_id=1)
    top.subcircuit_instances.add(id=1, name='I1', circuit_id=2, port_net_ids=[2])
    return result


def top(changed: ExtractionConnectivity) -> Circuit:
    return changed.circuits[0]


def device(changed: ExtractionConnectivity) -> Circuit.Device:
    return changed.circuits[0].devices[0]


def written(tmp_path: Path, changed: ExtractionConnectivity) -> Path:
    """
    :return: the path of the snapshot written to tmp_path, in binary protobuf
    """
    return tmp_path / write_connectivity_snapshot(tmp_path / 'connectivity.pb', tmp_path, changed).path


def test_device_parameter_is_found_by_its_name_in_the_class():
    changed = snapshot()
    assert snapshot_device_parameter(changed.device_classes[0], device(changed), 'W') == 1.0
    assert snapshot_device_parameter(changed.device_classes[0], device(changed), 'L') == 0.15


@pytest.mark.parametrize('name', [
    'w',  # as KLayout's Device.parameter, the name is case-sensitive
    'M',  # a parameter of other device classes
    '',
])
def test_unknown_device_parameter_names_those_of_the_class(name: str):
    changed = snapshot()
    with pytest.raises(ValueError, match=f"device class 'nfet' has no parameter '{name}', valid parameters: W, L"):
        snapshot_device_parameter(changed.device_classes[0], device(changed), name)


@pytest.mark.parametrize('encoding', list(ProtobufEncoding))
def test_snapshot_reads_back_unchanged(tmp_path: Path, encoding: ProtobufEncoding):
    reference = write_connectivity_snapshot(tmp_path / f'connectivity{encoding.suffix}', tmp_path, snapshot())
    assert reference.path == f'connectivity{encoding.suffix}'
    assert read_connectivity_snapshot(tmp_path / reference.path, sha256=reference.sha256) == snapshot()


def clear_substrate(changed: ExtractionConnectivity):
    changed.ClearField('substrate_net_id')


def number_otherwise(changed: ExtractionConnectivity):
    """
    Two devices and two subcircuit instances in TOP, whose IDs have gaps and descend
    """
    circuit = top(changed)
    circuit.devices.add().CopyFrom(device(changed))
    circuit.devices[1].ClearField('name')
    circuit.subcircuit_instances.add().CopyFrom(circuit.subcircuit_instances[0])
    circuit.subcircuit_instances[1].ClearField('name')
    for objects, ids in ((circuit.devices, (9, 4)), (circuit.subcircuit_instances, (5, 2))):
        for message, object_id in zip(objects, ids, strict=True):
            message.id = object_id


def instantiate(changed: ExtractionConnectivity, parent: int, child: int):
    port_count = len(changed.circuits[child - 1].ports)
    changed.circuits[parent - 1].subcircuit_instances.add(id=9, name='I9', circuit_id=child,
                                                          port_net_ids=[0] * port_count)


# NOTE: what the netlist writer would otherwise resolve wrongly or not at all: the IDs and references
#       that attach parasitics to devices and nets, at the boundaries of their ranges and counts
@pytest.mark.parametrize('change,message', [
    # NOTE: an earlier version, which has no schematic port order or no port labels, is to be regenerated,
    #       an unset or later one not
    (lambda s: setattr(s, 'schema_version', 0), 'unsupported schema version 0, supported: 3'),
    (lambda s: setattr(s, 'schema_version', 1),
     'unsupported schema version 1, supported: 3, regenerate it from the original inputs'),
    (lambda s: setattr(s, 'schema_version', 2),
     'unsupported schema version 2, supported: 3, regenerate it from the original inputs'),
    (lambda s: setattr(s, 'schema_version', 4), 'unsupported schema version 4, supported: 3'),
    (lambda s: setattr(s.device_classes[0], 'id', 0), 'a device class has ID 0, IDs are positive'),
    (lambda s: s.device_classes.add().CopyFrom(s.device_classes[0]), 'a device class has the ID 1 of another'),
    (lambda s: s.device_classes.add(id=2, name='nfet', type=DeviceClass.GENERIC),
     "the device class name 'nfet' is not unique"),
    (lambda s: setattr(s.device_classes[0], 'type', DeviceClass.TYPE_UNSPECIFIED),
     "device class 'nfet' has unsupported type 0, supported: GENERIC, MOSFET_3"),
    (lambda s: setattr(s.device_classes[0], 'type', 99), "device class 'nfet' has unsupported type 99"),
    (lambda s: s.device_classes[0].terminal_names.pop(),
     "device class 'nfet' of type MOSFET_4 has 3 terminals, not at least 4"),
    (lambda s: s.device_classes[0].terminal_names.__setitem__(3, 'S'),
     "device class 'nfet' has terminal names that are not unique"),
    (lambda s: setattr(s.device_classes[0].parameter_definitions[1], 'name', ''),
     "device class 'nfet' has a parameter without name"),
    (lambda s: setattr(s.device_classes[0].parameter_definitions[0], 'si_scaling', math.nan),
     "the SI scaling of parameter 'W' of device class 'nfet' is not finite"),
    (lambda s: setattr(s.circuits[1], 'id', 0), 'a circuit has ID 0, IDs are positive'),
    (lambda s: setattr(s.circuits[1], 'name', 'TOP'), "the circuit name 'TOP' is not unique"),
    (lambda s: setattr(top(s).nets[3], 'id', 3), "a net of circuit 'TOP' has the ID 3 of another"),
    (lambda s: setattr(top(s).nets[3], 'name', 'g'), "the net name 'g' of circuit 'TOP' is not unique regardless"),
    (lambda s: setattr(top(s).nets[3], 'name', ''), "net 4 of circuit 'TOP' has no name"),
    # NOTE: readers compare the labels as sets, and only those of the top circuit name its nets
    (lambda s: top(s).nets[0].labels.extend(['b', 'A']), "the labels of net 1 of circuit 'TOP' are not each once"),
    (lambda s: top(s).nets[0].labels.extend(['A', 'A']), "the labels of net 1 of circuit 'TOP' are not each once"),
    (lambda s: s.circuits[1].nets[0].labels.append('X'),
     "net 1 of circuit 'SUB' has labels, which only nets of the top circuit have"),
    # NOTE: the port labels of a net, each a port of its own, are labels of the net, and a net of one is a port of it
    (lambda s: (top(s).nets[0].labels.extend(['A', 'B']), top(s).nets[0].port_labels.extend(['B', 'A'])),
     "the port labels of net 1 of circuit 'TOP' are not each once in code point order"),
    (lambda s: (top(s).nets[0].labels.extend(['A', 'B']), top(s).nets[0].port_labels.extend(['A', 'A'])),
     "the port labels of net 1 of circuit 'TOP' are not each once in code point order"),
    (lambda s: (top(s).nets[0].labels.extend(['A', 'B']), top(s).nets[0].port_labels.append('A')),
     "net 1 of circuit 'TOP' has one port label, which only a net of several has"),
    (lambda s: (top(s).nets[0].labels.extend(['A', 'B']), top(s).nets[0].port_labels.extend(['A', 'B', 'a'])),
     "the port labels a of net 1 of circuit 'TOP' are no labels of the net"),
    (lambda s: (s.circuits[1].nets[0].labels.extend(['X', 'Y']), s.circuits[1].nets[0].port_labels.extend(['X', 'Y'])),
     "net 1 of circuit 'SUB' has labels, which only nets of the top circuit have"),
    (lambda s: setattr(top(s).ports[0], 'net_id', 5), "port 'S' of circuit 'TOP' refers to net 5, which the"),
    (lambda s: setattr(top(s).ports[1], 'id', 1), "a port of circuit 'TOP' has the ID 1 of another"),
    (lambda s: setattr(device(s), 'id', 0), "a device of circuit 'TOP' has ID 0, IDs are positive"),
    (lambda s: top(s).devices.add().CopyFrom(device(s)), "a device of circuit 'TOP' has the ID 1 of another"),
    (lambda s: setattr(top(s).subcircuit_instances[0], 'id', 0),
     "a subcircuit instance of circuit 'TOP' has ID 0, IDs are positive"),
    (lambda s: top(s).subcircuit_instances.add().CopyFrom(top(s).subcircuit_instances[0]),
     "a subcircuit instance of circuit 'TOP' has the ID 1 of another"),
    (lambda s: setattr(device(s), 'device_class_id', 2),
     "device 1 of circuit 'TOP' refers to device class 2, which the snapshot lacks"),
    (lambda s: device(s).terminal_net_ids.pop(),
     "device 1 of circuit 'TOP' has 3 terminal nets, its class 'nfet' has 4 terminals"),
    (lambda s: device(s).terminal_net_ids.append(1),
     "device 1 of circuit 'TOP' has 5 terminal nets, its class 'nfet' has 4 terminals"),
    (lambda s: device(s).terminal_net_ids.__setitem__(2, 5), "device 1 of circuit 'TOP' refers to net 5"),
    (lambda s: device(s).parameter_values.pop(),
     "device 1 of circuit 'TOP' has 1 parameter values, its class 'nfet' defines 2 parameters"),
    (lambda s: device(s).parameter_values.__setitem__(1, math.inf),
     "device 1 of circuit 'TOP' has a parameter L that is not finite: inf"),
    (lambda s: device(s).parameter_values.__setitem__(0, math.nan),
     "device 1 of circuit 'TOP' has a parameter W that is not finite: nan"),
    (lambda s: setattr(top(s).subcircuit_instances[0], 'circuit_id', 3),
     "subcircuit instance 1 of circuit 'TOP' refers to circuit 3, which the snapshot lacks"),
    (lambda s: top(s).subcircuit_instances[0].port_net_ids.append(1),
     "subcircuit instance 1 of circuit 'TOP' has 2 port nets, its circuit 'SUB' has 1 ports"),
    (lambda s: instantiate(s, 2, 2), "circuit 'SUB' instantiates itself"),
    (lambda s: instantiate(s, 2, 1), "instantiates itself"),
    (lambda s: setattr(s, 'top_circuit_id', 3), 'the top circuit 3 is not a circuit of the snapshot'),
    (clear_substrate, 'the substrate net is missing'),
    (lambda s: setattr(s, 'substrate_net_id', 5), 'the substrate net 5 is not a net of the top circuit'),
    (lambda s: setattr(s, 'new_substrate_net_name', ''), 'the new substrate net has no name'),
    (lambda s: setattr(s, 'new_substrate_net_name', 'b'),
     "the new substrate net 'b' is a net of the top circuit, refer to it by substrate_net_id"),
    # NOTE: the netlist writers rank ports by these names regardless of case: a second spelling would be ambiguous
    (lambda s: s.schematic_port_names.extend(['A', '']), 'a port of the schematic has no name'),
    (lambda s: s.schematic_port_names.extend(['VDD', 'A', 'vdd']),
     "the schematic port name 'vdd' is not unique regardless of case"),
    # NOTE: a schematic net corresponds to one net of the top circuit, whose port takes its place (#1157)
    (lambda s: (setattr(top(s).nets[0], 'schematic_name', 'a'), setattr(top(s).nets[1], 'schematic_name', 'A')),
     "the schematic name 'A' of net 2 of circuit 'TOP' is not unique regardless of case"),
    (lambda s: setattr(s.circuits[1].nets[0], 'schematic_name', 'X'),
     "net 1 of circuit 'SUB' has a schematic name, which only nets of the top circuit have"),
])
def test_invalid_snapshot_is_rejected(tmp_path: Path, change: Callable[[ExtractionConnectivity], None], message: str):
    changed = snapshot()
    change(changed)
    path = tmp_path / 'connectivity.pb'
    with pytest.raises(ArtifactError, match='Invalid connectivity snapshot') as written:
        write_connectivity_snapshot(path, tmp_path, changed)
    assert message in str(written.value)
    assert not path.exists()
    # NOTE: as another producer could write it
    path.write_bytes(changed.SerializeToString())
    with pytest.raises(ArtifactError, match='Invalid connectivity snapshot') as read:
        read_connectivity_snapshot(path)
    assert message in str(read.value)


@pytest.mark.parametrize('version', [0, 4])
def test_unset_or_later_schema_version_is_not_to_be_regenerated(tmp_path: Path, version: int):
    # NOTE: only an earlier version is a snapshot that the original inputs give again in the current one
    path = tmp_path / 'connectivity.pb'
    changed = snapshot()
    changed.schema_version = version
    path.write_bytes(changed.SerializeToString())
    with pytest.raises(ArtifactError, match=f'unsupported schema version {version}, supported: 3') as read:
        read_connectivity_snapshot(path)
    assert 'regenerate' not in str(read.value)


@pytest.mark.parametrize('change', [
    # unconnected terminals and ports
    lambda s: device(s).terminal_net_ids.__setitem__(3, 0),
    lambda s: setattr(top(s).ports[0], 'net_id', 0),
    lambda s: top(s).subcircuit_instances[0].port_net_ids.__setitem__(0, 0),
    # terminals that a rule deck adds to those of the type (e.g. a bulk of a resistor)
    lambda s: (s.device_classes[0].terminal_names.append('W'), device(s).terminal_net_ids.append(4)),
    # a substrate net that the netlist lacks, and names that differ from each other in case only elsewhere
    lambda s: setattr(s, 'new_substrate_net_name', 'VSUBS'),
    lambda s: setattr(s.circuits[1].nets[0], 'name', 's'),
    # labels in code point order, a text without characters, which a layout can have, and a label of another net
    lambda s: (top(s).nets[0].labels.extend(['', 'A', 'S', 'a']), top(s).nets[1].labels.append('S')),
    # the ports of two labels of a net, beside a label of no port of its own, and of labels of another case
    lambda s: (top(s).nets[0].labels.extend(['A', 'P', 'Q', 'a']), top(s).nets[0].port_labels.extend(['A', 'P', 'a'])),
    # a circuit instantiated twice, without a cycle
    lambda s: instantiate(s, 1, 2),
    # schematic ports in an order of their own, of another spelling, and ports the layout lacks
    lambda s: s.schematic_port_names.extend(['d', 'G', 'S', 'VDD']),
    # schematic nets of other names than their nets, also of one another's, and nets without
    lambda s: (setattr(top(s).nets[0], 'schematic_name', 'G'), setattr(top(s).nets[1], 'schematic_name', 's'),
               setattr(top(s).nets[3], 'schematic_name', 'substrate')),
    # the largest IDs, and IDs of another numbering than KLayout's
    lambda s: (setattr(device(s), 'id', 2 ** 64 - 1), setattr(s.circuits[1], 'id', 2 ** 64 - 1),
               setattr(top(s).subcircuit_instances[0], 'circuit_id', 2 ** 64 - 1)),
    number_otherwise,
], ids=['terminal', 'port', 'subcircuit-port', 'added-terminal', 'new-substrate', 'case-in-other-circuit',
        'labels', 'port-labels', 'instantiated-twice', 'schematic-ports', 'schematic-nets', 'largest-ids',
        'other-numbering'])
def test_valid_snapshot_is_accepted(tmp_path: Path, change: Callable[[ExtractionConnectivity], None]):
    changed = snapshot()
    change(changed)
    assert read_connectivity_snapshot(written(tmp_path, changed)) == changed


@pytest.mark.parametrize('encoding,message', [
    (ProtobufEncoding.BINARY, 'unsupported schema version 0'),
    (ProtobufEncoding.JSON, 'Cannot read protobuf artifact'),
])
def test_empty_file_is_rejected(tmp_path: Path, encoding: ProtobufEncoding, message: str):
    path = tmp_path / f'connectivity{encoding.suffix}'
    path.write_bytes(b'')
    with pytest.raises(ArtifactError, match=message):
        read_connectivity_snapshot(path)


def test_reader_imports_no_klayout(tmp_path: Path):
    path = written(tmp_path, snapshot())
    script = f'''
import importlib.abc
import sys
class Forbidden(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] == 'klayout':
            raise AssertionError('imports ' + fullname)
sys.meta_path.insert(0, Forbidden())
from pathlib import Path
from kpex.common.connectivity_snapshot import read_connectivity_snapshot
print(read_connectivity_snapshot(Path({str(path)!r})).circuits[0].name)
'''
    result = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True, encoding='utf-8',
                            cwd=REPO_DIR)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == 'TOP', result.stderr
