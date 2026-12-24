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

"""
The connectivity snapshot of KLayout netlists: exported and rebuilt, it gives the same netlist,
with the IDs that saved results refer to
"""

from datetime import datetime
from pathlib import Path
import re
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import allure
import klayout.db as kdb
import pytest

from kpex.common.artifacts import ArtifactError, ProtobufEncoding
from kpex.common.connectivity_snapshot import (
    fixed_terminal_count, read_connectivity_snapshot, snapshot_labels_by_net_name, validate_connectivity_snapshot,
    write_connectivity_snapshot,
)
from kpex.klayout.connectivity_snapshot import (
    DEVICE_CLASS_TYPE_BY_KLAYOUT_CLASS, connectivity_netlist, export_connectivity_snapshot,
)
from kpex.klayout.lvsdb_extractor import KLayoutExtractionContext
from kpex.klayout.netlist_printer import NetlistHeader, NetlistPrinter, UnmappedDevicePolicy
from kpex.netlist.spice_reader import SpiceReader
from kpex.pdk_config import PDK
from kpex.schematic_names import SchematicNames
from kpex.tech_info import TechInfo
from kpex_protobuf.kpex.connectivity.connectivity_snapshot_pb2 import ExtractionConnectivity, DeviceClass
from tests.common.lvsdb_fixtures import lvsdb_fixture_path
from tests.common.pdk_test_config import PDKName, PDKTestConfig

pytestmark = [allure.parent_suite('Unit Tests'), allure.tag('Netlist', 'Connectivity snapshot')]

A21O_SCHEMATIC = ('sg13g2_a21o_1', 'sg13g2_a21o_1.spice')


# NOTE: one design of each PDK, and those of the features that the netlist writing depends on
@pytest.mark.parametrize('pdk,design,schematic', [
    # devices, with the names of the schematic
    (PDKName.IHP_SG13G2, ('sg13g2_a21o_1', 'sg13g2_a21o_1.gds.gz'), A21O_SCHEMATIC),
    # device classes whose terminals the LVS rule deck renames (isolbox) and extends (rsil)
    (PDKName.IHP_SG13G2, ('test_patterns', 'r_single_wire_m1.gds.gz'), None),
    # labels without pin shapes, and a floating plate next to an exclusion marker
    (PDKName.IHP_SG13G2, ('test_patterns', 'labels_without_pin_shapes.gds.gz'), None),
    (PDKName.IHP_SG13G2, ('test_patterns', 'exclusion_floating_plate_neighbor.gds.gz'), None),
    # net names that differ in case only, and a substrate net that the netlist lacks
    (PDKName.SKY130A, ('test_patterns', 'net_names_A_and_a_m2.gds.gz'), None),
    (PDKName.SKY130A, ('inductor_substrate_pin', 'inductor_substrate_pin.gds.gz'), None),
    # a transistor beside a cut cell, unnamed devices
    (PDKName.SKY130A, ('test_patterns', 'cut_nfet_finger_beside_top.gds.gz'), None),
    (PDKName.SKY130A, ('inv', 'inv.gds.gz'), None),
    (PDKName.GF180MCUD, ('test_patterns', 'nfet_10v0_asym_pair_m1.gds.gz'), None),
    (PDKName.IHP_SG13CMOS5L, ('inductor3_w2u_d25u85_2_turns', 'inductor3_w2u_d25u85_2_turns.gds.gz'), None),
], ids=lambda value: value[-1] if isinstance(value, tuple) else None)
def test_prepared_netlist_round_trips(tmp_path: Path, pdk: PDKName, design: Tuple[str, ...],
                                      schematic: Optional[Tuple[str, ...]]):
    config = PDKTestConfig(pdk)
    tech = TechInfo.from_json(PDK.from_string(str(pdk)).config.tech_pb_json_path, dielectric_filter=None)
    lvsdb = kdb.LayoutVsSchematic()
    lvsdb.read(lvsdb_fixture_path(str(pdk), config.gds_path(*design)))
    top_cell_name = lvsdb.internal_top_cell().name
    context = KLayoutExtractionContext.prepare_extraction(
        lvsdb=lvsdb, top_cell=top_cell_name, tech=tech, blackbox_devices=False,
        schematic=SpiceReader().read(config.gds_path(*schematic)) if schematic else None)
    snapshot = export_connectivity_snapshot(netlist=context.lvsdb.netlist(), top_cell_name=top_cell_name,
                                            substrate_net_name=context.substrate_net_name,
                                            labels_by_net_name=context.labels_by_net_name,
                                            port_labels_by_net_name=context.port_labels_by_net_name(),
                                            schematic_names=context.schematic_names, kpex_version='0.0.0')
    if schematic:
        assert context.schematic_names.device_names, 'the design tests the schematic names'
        assert context.schematic_names.port_names, 'the design tests the schematic port order'
        assert context.schematic_names.net_names, 'the design tests the schematic nets of the port order'

    for encoding in ProtobufEncoding:
        reference = write_connectivity_snapshot(tmp_path / f'connectivity{encoding.suffix}', tmp_path, snapshot)
        assert read_connectivity_snapshot(tmp_path / reference.path, sha256=reference.sha256) == snapshot, encoding
    rebuilt = connectivity_netlist(read_connectivity_snapshot(tmp_path / 'connectivity.pb'))

    original = context.lvsdb.netlist()
    assert rebuilt.netlist.to_s() == original.to_s()
    assert rebuilt.top_cell_name == top_cell_name
    assert rebuilt.substrate_net_name == context.substrate_net_name
    assert rebuilt.schematic_names.device_names == context.schematic_names.device_names
    assert rebuilt.schematic_names.port_names == context.schematic_names.port_names
    # NOTE: by the cluster IDs of the LVS nets, which are the IDs of the snapshot in the rebuilt netlist
    assert schematic_net_names(rebuilt.netlist, top_cell_name, rebuilt.schematic_names.net_names) == \
        schematic_net_names(context.lvsdb.netlist(), top_cell_name, context.schematic_names.net_names)
    # NOTE: exclusions tell nets named only by labels of cut cells by these (#417)
    net_names = {net.name for net in original.circuit_by_name(top_cell_name).each_net()}
    assert snapshot_labels_by_net_name(snapshot) == {name: set(labels) for name, labels
                                                     in context.labels_by_net_name.items() if name in net_names}
    original_top, rebuilt_top = original.circuit_by_name(top_cell_name), rebuilt.top_circuit
    # NOTE: saved results refer to devices by their IDs, the netlist checks find nets by their cluster IDs
    assert devices(rebuilt_top) == devices(original_top)
    assert ports(rebuilt_top) == ports(original_top)
    cluster_ids = [net.cluster_id for net in rebuilt_top.each_net()]
    assert 0 not in cluster_ids and len(set(cluster_ids)) == len(cluster_ids)
    assert written(tmp_path / 'rebuilt.spice', rebuilt.netlist, tech) == \
        written(tmp_path / 'original.spice', original, tech)


def schematic_net_names(netlist: kdb.Netlist, top_cell_name: str, names: Mapping[int, str]) -> Dict[str, str]:
    """
    :param names: by cluster ID (see SchematicNames.net_names)
    :return: by the names of the nets of the top circuit
    """
    return {net.name: names[net.cluster_id] for net in netlist.circuit_by_name(top_cell_name).each_net()
            if net.cluster_id in names}


def devices(circuit: kdb.Circuit) -> List[tuple]:
    return [(device.id(), device.expanded_name(), device.device_class().name, type(device.device_class()),
             [(t.name, net.expanded_name() if (net := device.net_for_terminal(t.id())) else None)
              for t in device.device_class().terminal_definitions()],
             [(p.name, device.parameter(p.id())) for p in device.device_class().parameter_definitions()])
            for device in circuit.each_device()]


def ports(circuit: kdb.Circuit) -> List[Tuple[str, Optional[str]]]:
    return [(pin.name(), net.expanded_name() if (net := circuit.net_for_pin(pin.id())) else None)
            for pin in circuit.each_pin()]


def written(path: Path, netlist: kdb.Netlist, tech: TechInfo) -> str:
    """
    :return: the netlist as KPEX writes it, unmapped devices as KLayout writes them
    """
    printer = NetlistPrinter(header=NetlistHeader(kpex_version='0.0.0', extraction_engine='test', tech='test',
                                                  date=datetime(2026, 1, 1)),
                             device_models=tech.device_models, unmapped_devices=UnmappedDevicePolicy.KEEP)
    printer.write(netlist, path)
    return path.read_text(encoding='utf-8')


def test_type_of_each_klayout_class_fixes_its_terminals():
    # The reader checks the terminal count of a type without KLayout: it must be that of KLayout's class
    for klayout_class, device_type in DEVICE_CLASS_TYPE_BY_KLAYOUT_CLASS.items():
        assert len(klayout_class().terminal_definitions()) == fixed_terminal_count(device_type), klayout_class
    assert set(DEVICE_CLASS_TYPE_BY_KLAYOUT_CLASS.values()) == \
        {value for value in DeviceClass.Type.values() if value != DeviceClass.TYPE_UNSPECIFIED}


def hierarchical_netlist() -> kdb.Netlist:
    """
    A circuit TOP with a device of a class of its own and an instance of SUB, whose port is unconnected in TOP
    """
    netlist = kdb.Netlist()
    generic = kdb.DeviceClass()
    generic.name = 'probe'
    for name in ('P', 'Q'):
        generic.add_terminal(kdb.DeviceTerminalDefinition(name))
    generic.add_parameter(kdb.DeviceParameterDefinition('gain', 'the gain', 2.0, True, 1.0, 0.0))
    netlist.add(generic)
    resistor = kdb.DeviceClassResistor()
    resistor.name = 'res'
    netlist.add(resistor)

    sub = kdb.Circuit()
    sub.name = 'SUB'
    netlist.add(sub)
    sub_nets = [sub.create_net(name) for name in ('X', 'Y')]
    for net in sub_nets:
        sub.connect_pin(sub.create_pin(net.name), net)
    r = sub.create_device(resistor, 'R1')
    r.connect_terminal('A', sub_nets[0])
    r.connect_terminal('B', sub_nets[1])
    r.set_parameter('R', 50.0)

    top = kdb.Circuit()
    top.name = 'TOP'
    netlist.add(top)
    a, b = top.create_net('A'), top.create_net('B')
    top.connect_pin(top.create_pin('A'), a)
    top.create_pin('NC')
    probe = top.create_device(generic, '')
    probe.connect_terminal('P', a)
    probe.connect_terminal('Q', b)
    probe.set_parameter('gain', 3.5)
    instance = top.create_subcircuit(sub, 'I1')
    instance.connect_pin(sub.pin_by_name('X'), a)
    return netlist


def test_hierarchy_and_classes_of_their_own_round_trip(tmp_path: Path):
    # No LVS database of the tests has either: subcircuits stay, and a generic class keeps its terminals
    netlist = hierarchical_netlist()
    # NOTE: labels of a net named otherwise, of several texts, and of a net of SUB, which only the top circuit keeps,
    #       as it does the port labels
    snapshot = export_connectivity_snapshot(netlist=netlist, top_cell_name='TOP', substrate_net_name='VSS',
                                            labels_by_net_name={'A': ['b', 'X', 'b'], 'X': ['X']},
                                            port_labels_by_net_name={'A': ['b', 'X'], 'X': ['X', 'Y']},
                                            schematic_names=SchematicNames(device_names={1: 'X0'},
                                                                           port_names=['B', 'A']),
                                            kpex_version='0.0.0')
    validate_connectivity_snapshot(snapshot)
    assert snapshot.new_substrate_net_name == 'VSS'
    assert [(c.name, c.type) for c in snapshot.device_classes] == [('probe', DeviceClass.GENERIC),
                                                                  ('res', DeviceClass.RESISTOR)]
    rebuilt = connectivity_netlist(snapshot)
    assert rebuilt.netlist.to_s() == netlist.to_s()
    assert rebuilt.schematic_names.device_names == {1: 'X0'}
    assert rebuilt.schematic_names.port_names == ['B', 'A']
    assert {net.name: list(net.labels) for circuit in snapshot.circuits for net in circuit.nets if net.labels} == \
        {'A': ['X', 'b']}
    assert {net.name: list(net.port_labels) for circuit in snapshot.circuits for net in circuit.nets
            if net.port_labels} == {'A': ['X', 'b']}
    assert rebuilt.port_labels_by_net_name == {'A': ['X', 'b']}
    assert type(rebuilt.netlist.device_class_by_name('probe')) is kdb.DeviceClass
    writer = kdb.NetlistSpiceWriter()
    netlist.write(str(tmp_path / 'original.cir'), writer)
    rebuilt.netlist.write(str(tmp_path / 'rebuilt.cir'), writer)
    assert (tmp_path / 'rebuilt.cir').read_text(encoding='utf-8') == \
        (tmp_path / 'original.cir').read_text(encoding='utf-8')


def numbered_snapshot(device_ids: Sequence[int], instance_ids: Sequence[int]) -> ExtractionConnectivity:
    """
    :param device_ids: of the resistors of TOP, in the order of the snapshot: of 10 Ω without name,
                       of 20 Ω named R2, and of 30 Ω without name, which corresponds to the schematic's X0
    :param instance_ids: of the instances of SUB in TOP, in the order of the snapshot: without name, and named I2
    :return: of a circuit TOP, whose devices and subcircuit instances have these IDs,
             and SUB, whose resistor has the ID 1, as each circuit numbers its devices
    """
    netlist = kdb.Netlist()
    resistor = kdb.DeviceClassResistor()
    resistor.name = 'res'
    netlist.add(resistor)
    sub = kdb.Circuit()
    sub.name = 'SUB'
    netlist.add(sub)
    x = sub.create_net('X')
    sub.connect_pin(sub.create_pin('X'), x)
    sub.create_device(resistor, 'R1').connect_terminal('A', x)

    top = kdb.Circuit()
    top.name = 'TOP'
    netlist.add(top)
    a, b = top.create_net('A'), top.create_net('B')
    for name, resistance in (('', 10.0), ('R2', 20.0), ('', 30.0)):
        device = top.create_device(resistor, name)
        device.connect_terminal('A', a)
        device.connect_terminal('B', b)
        device.set_parameter('R', resistance)
    for name, net in (('', a), ('I2', b)):
        top.create_subcircuit(sub, name).connect_pin(sub.pin_by_name('X'), net)

    snapshot = export_connectivity_snapshot(netlist=netlist, top_cell_name='TOP', substrate_net_name='VSS',
                                            labels_by_net_name={}, port_labels_by_net_name={},
                                            schematic_names=SchematicNames(device_names={3: 'X0'}),
                                            kpex_version='0.0.0')
    top_message = next(circuit for circuit in snapshot.circuits if circuit.name == 'TOP')
    for objects, ids in ((top_message.devices, device_ids), (top_message.subcircuit_instances, instance_ids)):
        for message, object_id in zip(objects, ids, strict=True):
            message.id = object_id
    validate_connectivity_snapshot(snapshot)
    return snapshot


def element_names(path: Path, circuit_name: str) -> List[str]:
    """
    :param path: of a SPICE netlist
    :return: the names of the devices and subcircuit instances of the circuit, as the netlist has them
    """
    statements = [line.split() for line in path.read_text(encoding='utf-8').splitlines()]
    start = next(index for index, words in enumerate(statements) if words[:2] == ['.SUBCKT', circuit_name])
    end = statements.index(['.ENDS', circuit_name], start)
    return [words[0] for words in statements[start + 1:end] if words and words[0][0] in ('R', 'X')]


# NOTE: KLayout numbers the devices and subcircuit instances of each circuit from 1, in the order it creates them.
#       The snapshot's IDs are its own, also with gaps, in any order, and of 64 bits, beyond those of KLayout's
#       numbering of the netlists of LVS databases: the netlists keep its names, $ and the ID without name,
#       and the order of its IDs, and the results refer to its IDs
@pytest.mark.parametrize('device_ids,instance_ids', [
    ([1, 2, 3], [1, 2]),
    ([2, 3, 4], [2, 3]),
    ([2, 5, 9], [4, 10]),
    ([9, 2, 5], [10, 4]),
    ([2 ** 64 - 1, 2 ** 32, 1], [2 ** 64 - 1, 2 ** 32]),
], ids=['klayout-numbering', 'first-missing', 'gaps', 'unordered', 'largest'])
def test_netlist_keeps_the_ids_and_names_of_the_snapshot(tmp_path: Path, device_ids: List[int],
                                                         instance_ids: List[int]):
    rebuilt = connectivity_netlist(numbered_snapshot(device_ids, instance_ids))
    spice_path = tmp_path / 'netlist.cir'
    rebuilt.netlist.write(str(spice_path), kdb.NetlistSpiceWriter())

    devices = sorted(zip(device_ids, ['', 'R2', ''], [10.0, 20.0, 30.0]))
    expected_names = [name or f'${device_id}' for device_id, name, _ in devices]
    assert [(d.expanded_name(), d.parameter('R')) for d in rebuilt.top_circuit.each_device()] == \
        [(name, resistance) for name, (_, _, resistance) in zip(expected_names, devices)]
    instances = sorted(zip(instance_ids, ['', 'I2']))
    expected_instance_names = [name or f'${instance_id}' for instance_id, name in instances]
    assert element_names(spice_path, 'TOP') == [f'X{name}' for name in expected_instance_names] + \
        [f'R{name}' for name in expected_names]
    assert element_names(spice_path, 'SUB') == ['RR1']

    klayout_ids = {device_id: klayout_id for klayout_id, (device_id, _, _) in enumerate(devices, start=1)}
    assert dict(rebuilt.device_ids) == klayout_ids
    assert rebuilt.netlist_device_ids([device_ids[1]]) == {klayout_ids[device_ids[1]]}
    assert rebuilt.snapshot_device_ids(rebuilt.netlist_device_ids(device_ids)) == sorted(device_ids)
    assert rebuilt.schematic_names.device_names == {klayout_ids[device_ids[2]]: 'X0'}


def test_devices_that_the_snapshot_lacks_have_no_netlist_ids():
    # NOTE: below the first ID, within a gap and above the last one
    rebuilt = connectivity_netlist(numbered_snapshot([2, 5, 9], [1, 2]))
    with pytest.raises(ArtifactError, match=re.escape('The top circuit TOP of the connectivity snapshot '
                                                      'has no devices [1, 4, 10]')):
        rebuilt.netlist_device_ids([5, 1, 4, 10])


def test_klayout_class_of_its_own_is_not_exported():
    class Custom(kdb.DeviceClassResistor):
        pass

    netlist = kdb.Netlist()
    custom = Custom()
    custom.name = 'custom'
    netlist.add(custom)
    top = kdb.Circuit()
    top.name = 'TOP'
    netlist.add(top)
    with pytest.raises(NotImplementedError, match='device class custom of KLayout class Custom'):
        export_connectivity_snapshot(netlist=netlist, top_cell_name='TOP', substrate_net_name='VSS',
                                     labels_by_net_name={}, port_labels_by_net_name={},
                                     schematic_names=SchematicNames(), kpex_version='0.0.0')
