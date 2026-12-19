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
from typing import List, Optional, Tuple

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
                                            schematic_names=context.schematic_names, kpex_version='0.0.0')
    if schematic:
        assert context.schematic_names.device_names, 'the design tests the schematic names'
        assert context.schematic_names.port_names, 'the design tests the schematic port order'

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
    # NOTE: labels of a net named otherwise, of several texts, and of a net of SUB, which only the top circuit keeps
    snapshot = export_connectivity_snapshot(netlist=netlist, top_cell_name='TOP', substrate_net_name='VSS',
                                            labels_by_net_name={'A': ['b', 'X', 'b'], 'X': ['X']},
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
    assert type(rebuilt.netlist.device_class_by_name('probe')) is kdb.DeviceClass
    writer = kdb.NetlistSpiceWriter()
    netlist.write(str(tmp_path / 'original.cir'), writer)
    rebuilt.netlist.write(str(tmp_path / 'rebuilt.cir'), writer)
    assert (tmp_path / 'rebuilt.cir').read_text(encoding='utf-8') == \
        (tmp_path / 'original.cir').read_text(encoding='utf-8')


@pytest.mark.parametrize('device_ids', [[2], [1, 3]], ids=['first-missing', 'gap'])
def test_sparse_device_ids_are_rejected(device_ids: List[int]):
    # KLayout numbers the devices of a circuit from 1: other IDs would detach the devices from the results
    snapshot = export_connectivity_snapshot(netlist=hierarchical_netlist(), top_cell_name='TOP',
                                            substrate_net_name='A', labels_by_net_name={},
                                            schematic_names=SchematicNames(),
                                            kpex_version='0.0.0')
    top = next(circuit for circuit in snapshot.circuits if circuit.name == 'TOP')
    device = top.devices[0]
    del top.devices[:]
    for device_id in device_ids:
        top.devices.add().CopyFrom(device)
        top.devices[-1].id = device_id
    validate_connectivity_snapshot(snapshot)
    with pytest.raises(ArtifactError, match=f'device {device_ids[-1]} of circuit TOP .* becomes'):
        connectivity_netlist(snapshot)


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
                                     labels_by_net_name={}, schematic_names=SchematicNames(), kpex_version='0.0.0')
