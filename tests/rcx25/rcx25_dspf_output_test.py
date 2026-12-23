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
import cmath
import math
import os
from typing import *

import allure
import numpy as np
import pytest

from kpex.netlist.netlist_cli import NetlistCLI
from kpex.netlist.netlist_format import NetlistFormat
from kpex.netlist.netlist_reduction import ReductionMode
from kpex.netlist.rc_network import RCNetwork
from kpex.netlist.rc_reduction import ReductionOptions
from kpex.netlist.spice_rc_netlist import SpiceRCNetlist
from kpex.netlist.spice_reader import SpiceReader
from kpex.rcx25.exclusion import ExclusionMarkerMode
from kpex.rcx25.pex_mode import PEXMode
from tests.common.cli_runner import run_cli
from tests.common.dspf import DSPFFile, assert_dspf_is_the_spice_netlist, assert_dspf_structure, read_dspf
from tests.common.ngspice import (
    ngspice_port_admittance,
    read_wrdata,
    requires_ngspice,
    run_ngspice,
    write_spiceinit,
)
from tests.common.numeric_assertions import approx
from tests.common.pdk_test_config import PDKName, PDKTestConfig
from tests.common.rc_networks import relative_admittance_error, schur_complement_conductances
from tests.rcx25.rcx25_test_helpers import RCX25Extraction


parent_suite = "kpex/2.5D Extraction Tests [DSPF netlist]"
tags = ("PEX", "2.5D", "DSPF")

IHP_SG13G2 = PDKTestConfig(PDKName.IHP_SG13G2)
SKY130A = PDKTestConfig(PDKName.SKY130A)

A21O_SCHEMATIC_PATH = IHP_SG13G2.gds_path('sg13g2_a21o_1', 'sg13g2_a21o_1.spice')


def dspf_and_spice_netlists(extraction: RCX25Extraction,
                            *path_components,
                            extra_args: Sequence[str] = (),
                            reduce_mode: ReductionMode = ReductionMode.NONE) -> Tuple[str, str]:
    """
    :return: the paths of the DSPF and the SPICE netlist of the extraction, both reduced with --reduce
    """
    cli = extraction.run_kpex(*path_components,
                              extra_args=['--netlist-format', NetlistFormat.DSPF, '--reduce', reduce_mode, *extra_args])
    dspf_path = cli.rcx25_netlist_paths[NetlistFormat.DSPF]
    spice_path = cli.rcx25_reduced_netlist_path or cli.rcx25_netlist_paths[NetlistFormat.SPICE]
    assert dspf_path == spice_path.removesuffix('.spice') + '.dspf'
    assert [(f.path, f.reduced) for f in cli.run_result.files if f.netlist_format == NetlistFormat.DSPF] == \
           [(dspf_path, reduce_mode != ReductionMode.NONE)]
    return dspf_path, spice_path


def assert_dspf_is_consistent(extraction: RCX25Extraction,
                              *path_components,
                              extra_args: Sequence[str] = (),
                              reduce_mode: ReductionMode = ReductionMode.NONE) -> Tuple[DSPFFile, str, str]:
    """
    Checks the structure of the DSPF netlist, and that it is the SPICE netlist without reduction.
    A reduced one is compared electrically, as the SPICE netlist's reduction starts from its values,
    rounded to 6 significant digits, which may change the names and the values of the reduced elements.

    :return: the DSPF netlist, read, and the paths of the DSPF and the SPICE netlist
    """
    dspf_path, spice_path = dspf_and_spice_netlists(extraction, *path_components, extra_args=extra_args,
                                                    reduce_mode=reduce_mode)
    with open(dspf_path, encoding='utf-8') as f:
        dspf = read_dspf(f.read())
    assert_dspf_structure(dspf)
    if reduce_mode == ReductionMode.NONE:
        assert_dspf_is_the_spice_netlist(dspf_path, spice_path,
                                         cell_name=path_components[-1].removesuffix('.gds.gz'))
    return dspf, dspf_path, spice_path


def dspf_network(dspf: DSPFFile) -> RCNetwork:
    """
    The resistors and capacitors of the DSPF netlist, read as SPICE, as one network
    """
    scopes = [s for s in SpiceRCNetlist.parse(dspf.without_statements()).scopes if s.network.nodes()]
    assert len(scopes) == 1, [s.title for s in scopes]
    return scopes[0].network


def assert_nets_are_single_nodes(dspf: DSPFFile):
    """
    Checks the DSPF netlist of a mode without resistor networks (--mode C, CC): each net is one node,
    its port, otherwise <net>:1, or the node of its instance pin if it has only one,
    with its other instance pins tied to it, and the capacitors are between these nodes
    """
    net_nodes: Set[str] = set(dspf.ground_nets)
    for net in dspf.nets.values():
        nodes = [*net.pins, *net.subnodes] or [pin.node for pin in net.instance_pins]
        assert len(nodes) == 1, f"the nodes of {net.name}: {nodes}"
        node = nodes[0]
        if net.pins:
            assert node == net.name, f"the port {node} of {net.name}"
        net_nodes.add(node)
        assert sorted(tuple(sorted((r.node_a, r.node_b))) for r in net.resistors) == \
               sorted(tuple(sorted((node, pin.node))) for pin in net.instance_pins if pin.node != node), \
               f"the instance pins of {net.name} are tied to its node {node}"
        assert all(r.name.startswith('Rtie_') and r.value == 1e-3 for r in net.resistors), net.resistors
    for c in dspf.capacitors:
        assert {c.node_a, c.node_b} <= net_nodes, f"the capacitor {c.name} is not between the nodes of nets"


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
def test_dspf_of_nmos_ihp_sg13g2():
    # NOTE: the device $1 of LVS: its drain and source on nodes of their resistor networks,
    #       its gate on the net $1 without port, its bulk on the substrate port sub!, tied to it
    extraction = RCX25Extraction(pdk=IHP_SG13G2, pex_mode=PEXMode.RC, blackbox=True)
    dspf, _, _ = assert_dspf_is_consistent(extraction, 'test_patterns', 'nmos_metal1_redux.gds.gz')
    assert dspf.subcircuit == 'nmos_metal1_redux'
    assert dspf.ports == ['D', 'S', 'sub!']
    assert dspf.ground_nets == ['sub!']
    assert dspf.instance_line('X\\$1')[1:6] == ['\\$1:D', '\\$1:G', '\\$1:S', '\\$1:B', 'sg13_lv_nmos']
    assert {(pin.instance, pin.pin) for pin in dspf.nets['D'].instance_pins} == {('\\$1', 'D')}
    assert [p.node for p in dspf.nets['sub!'].instance_pins] == ['\\$1:B']
    assert [r.name for r in dspf.nets['sub!'].resistors] == ['Rtie_1']
    # NOTE: the labels and the device terminals have locations, in µm
    assert len(dspf.nets['D'].pins['D']) == 2
    assert all(len(pin.coordinates) == 2 for pin in dspf.nets['D'].instance_pins)
    # NOTE: the capacitances to the substrate are in the blocks of the other nets
    assert dspf.nets['sub!'].capacitors == []
    assert dspf.nets['sub!'].total_capacitance > 0


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
def test_dspf_of_standard_cell_ihp_sg13g2():
    # NOTE: several devices on shared nodes of their nets, internal nets, coupling between the nets:
    #       an AOI21 (6 MOS) and an inverter (2 MOS)
    extraction = RCX25Extraction(pdk=IHP_SG13G2, pex_mode=PEXMode.RC, blackbox=True)
    dspf, _, _ = assert_dspf_is_consistent(extraction, 'sg13g2_a21o_1', 'sg13g2_a21o_1.gds.gz')
    assert len(dspf.instances) == 8
    assert any(c.node_a not in dspf.ground_nets and c.node_b not in dspf.ground_nets for c in dspf.capacitors)


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
def test_dspf_of_standard_cell_with_schematic_names_ihp_sg13g2():
    # NOTE: the nets without a label (net1 to net3, not $4, $7 and $9) and the devices have the names
    #       of the schematic (#243, #704), which a back-annotation matches the nets and instances by
    extraction = RCX25Extraction(pdk=IHP_SG13G2, pex_mode=PEXMode.RC, blackbox=True)
    dspf, _, spice_path = assert_dspf_is_consistent(extraction, 'sg13g2_a21o_1', 'sg13g2_a21o_1.gds.gz',
                                                    extra_args=['--schematic', A21O_SCHEMATIC_PATH])
    assert set(dspf.nets) == {'A1', 'A2', 'B1', 'VDD', 'VSS', 'X', 'net1', 'net2', 'net3'}
    assert sorted(line[0] for line in dspf.instances) == [f"X{name}" for name in
                                                          ('N0', 'N1', 'N2', 'N3', 'P0', 'P1', 'P2', 'P3')]
    assert {pin.instance for pin in dspf.nets['net2'].instance_pins} == {'N0', 'N1'}
    # NOTE: the nodes of the resistor networks of the SPICE netlist are named after their nets (e.g. net1.P0.nSD)
    spice = SpiceReader().read(spice_path)
    nodes = {node for element in spice.subcircuits[0].elements for node in element.nodes}
    assert not [node for node in nodes if node.startswith('$')], nodes
    assert any(node.startswith('net1.') for node in nodes), nodes


def annotated_standard_cell_schematic(out_dir: str) -> Tuple[DSPFFile, str, str]:
    """
    Extracts the DSPF netlist of sg13g2_a21o_1 with the names of its schematic, and annotates the schematic with it

    :return: the DSPF netlist, read, its path and the path of the annotated schematic
    """
    extraction = RCX25Extraction(pdk=IHP_SG13G2, pex_mode=PEXMode.RC, blackbox=True)
    dspf, dspf_path, _ = assert_dspf_is_consistent(extraction, 'sg13g2_a21o_1', 'sg13g2_a21o_1.gds.gz',
                                                   extra_args=['--schematic', A21O_SCHEMATIC_PATH, '--out-dir', out_dir])
    annotated_path = os.path.join(out_dir, 'sg13g2_a21o_1_annotated.spice')
    code, output = run_cli(NetlistCLI().main, ['netlist', 'annotate', A21O_SCHEMATIC_PATH, '--dspf', dspf_path,
                                               '--out-netlist', annotated_path])
    assert code == 0, output
    return dspf, dspf_path, annotated_path


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
def test_annotated_schematic_of_standard_cell_ihp_sg13g2(tmp_path):
    # NOTE: each device of the schematic, with its parameters, is on the pins of its instance on its nets,
    #       also where LVS exchanged its drain and source (#702), and the parasitics are those of the DSPF netlist,
    #       between its nodes, but the ones named after the schematic's nets
    dspf, _, annotated_path = annotated_standard_cell_schematic(str(tmp_path))
    schematic = SpiceReader().read(A21O_SCHEMATIC_PATH).subcircuits[0]
    annotated = SpiceReader().read(annotated_path).subcircuits[0]
    assert annotated.ports == schematic.ports

    devices = {e.name: e for e in annotated.elements if e.kind == 'X'}
    assert sorted(devices) == sorted(e.name for e in schematic.elements)
    for element in schematic.elements:
        device = devices[element.name]
        assert (device.model, device.parameters) == (element.model, element.parameters)
        for net, node in zip(element.nodes, device.nodes, strict=True):
            assert node in {p.node for p in dspf.nets[net].instance_pins if p.instance == element.name[1:]}, \
                (element.name, net, node)
    assert sorted(node for d in devices.values() for node in d.nodes) == \
           sorted(p.node for net in dspf.nets.values() for p in net.instance_pins)
    assert any(device.nodes[0].endswith(':S') for device in devices.values()), 'no drain on an S pin'

    node_map: Dict[str, str] = {}  # NOTE: DSPF node → node of the annotated schematic
    dspf_elements = {e.name: e for e in (*dspf.capacitors, *dspf.resistors)}
    parasitics = [e for e in annotated.elements if e.kind in ('C', 'R')]
    assert sorted(e.name for e in parasitics) == sorted(dspf_elements)
    for element in parasitics:
        other = dspf_elements[element.name]
        assert element.value == approx(other.value)
        for dspf_node, node in zip((other.node_a, other.node_b), element.nodes):
            assert node_map.setdefault(dspf_node, node) == node, dspf_node
    assert len(set(node_map.values())) == len(node_map), 'the nodes map one to one'
    assert {dspf_node: node for dspf_node, node in node_map.items() if dspf_node != node} == \
           {f"{net}:1": net for net in ('net1', 'net2', 'net3')}


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
@pytest.mark.slow
@requires_ngspice
@IHP_SG13G2.requires_simulator_models('ngspice')
def test_ngspice_simulates_the_annotated_schematic_as_the_dspf_netlist_ihp_sg13g2(tmp_path):
    # NOTE: the reference is the DSPF netlist, as SPICE, with the parameters of the schematic for its instances,
    #       which are the same for the drain and the source (AD and AS, PD and PS), so that it is the same circuit,
    #       also where LVS exchanged them. A2 at half the supply, so that the AND conducts and amplifies.
    dspf, dspf_path, annotated_path = annotated_standard_cell_schematic(str(tmp_path))
    parameters = {e.name: e.parameters for e in SpiceReader().read(A21O_SCHEMATIC_PATH).subcircuits[0].elements}
    assert all(p['ad'] == p['as'] and p['pd'] == p['ps'] for p in parameters.values()), parameters
    with open(A21O_SCHEMATIC_PATH, encoding='utf-8') as f:
        schematic_lines = {tokens[0]: tokens for tokens in (line.split() for line in f) if tokens and tokens[0][0] == 'X'}
    reference = dspf.without_statements()
    for tokens in dspf.instances:
        assert ' '.join(tokens) in reference, tokens  # NOTE: the instance lines are short enough for one line
        reference = reference.replace(' '.join(tokens), ' '.join([*tokens[:6], *schematic_lines[tokens[0]][6:]]))
    reference_path = str(tmp_path / 'reference.spice')
    with open(reference_path, 'w', encoding='utf-8') as f:
        f.write(reference)

    models = IHP_SG13G2.simulator_models_dir('ngspice')
    write_spiceinit(str(tmp_path), models)
    results = {}
    for name, path in (('annotated', annotated_path), ('reference', reference_path)):
        with open(tmp_path / f"tb_{name}.cir", 'w', encoding='utf-8') as f:
            f.write(f"""sg13g2_a21o_1 ({name})
.lib {models}/models/cornerMOSlv.lib mos_tt
.include {path}
Vdd vdd 0 dc 1.2
Va1 a1 0 dc 1.2
Va2 a2 0 dc 0.6 ac 1
Vb1 b1 0 dc 0
X1 x a1 a2 b1 vdd 0 sg13g2_a21o_1
.control
set wr_singlescale
set wr_vecnames
op
wrdata op_{name}.txt i(vdd) v(x)
ac dec 1 1e3 1e10
wrdata ac_{name}.txt v(x)
.endc
.end
""")
        run_ngspice(str(tmp_path / f"tb_{name}.cir"))
        results[name] = (read_wrdata(str(tmp_path / f"op_{name}.txt")), read_wrdata(str(tmp_path / f"ac_{name}.txt")))

    # NOTE: the same circuit, up to the names of its nodes and the order of its elements, which change the iterations
    #       by far less than the tolerance of the simulator (reltol 1e-3), and than the parasitics change V(X)
    #       (by 1.6 % at the operating point, against the schematic)
    (annotated_op, annotated_ac), (reference_op, reference_ac) = results['annotated'], results['reference']
    assert annotated_op[0] == pytest.approx(reference_op[0], rel=1e-4)
    assert len(annotated_ac) == len(reference_ac) == 8
    for (frequency, real, imag), (_, reference_real, reference_imag) in zip(annotated_ac, reference_ac):
        assert cmath.isclose(complex(real, imag), complex(reference_real, reference_imag), rel_tol=1e-4), \
            f"{frequency:g} Hz"


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
def test_reduced_dspf_of_standard_cell_ihp_sg13g2(tmp_path):
    # NOTE: the nets of several device terminals, coupled to each other, none floating (#701):
    #       TICER keeps the ports and the instance pins, at their locations, and the locations of the nodes it keeps,
    #       DC exactly (to the 12 digits of the values), the capacitance between each pair of nets,
    #       and Y at the ports and instance pins within its error bound (2π f τ, see rc_reduction.py).
    #       It drops capacitances within a net where a resistor shorts them: those of the metal of VSS
    #       to the substrate, which is VSS
    extraction = RCX25Extraction(pdk=IHP_SG13G2, pex_mode=PEXMode.RC, blackbox=True)
    path_components = ('sg13g2_a21o_1', 'sg13g2_a21o_1.gds.gz')
    out_dir = ['--out-dir', str(tmp_path)]
    unreduced, _, _ = assert_dspf_is_consistent(extraction, *path_components, extra_args=out_dir)
    dspf, _, _ = assert_dspf_is_consistent(extraction, *path_components, extra_args=out_dir,
                                           reduce_mode=ReductionMode.TICER)

    assert (dspf.ports, dspf.ground_nets, dspf.instances) == \
           (unreduced.ports, unreduced.ground_nets, unreduced.instances)
    assert list(dspf.nets) == list(unreduced.nets)
    for net in dspf.nets.values():
        other = unreduced.nets[net.name]
        assert (net.pins, net.instance_pins) == (other.pins, other.instance_pins), net.name
        locations = [tuple(location) for location in net.subnodes.values()]
        assert set(locations) <= {tuple(location) for location in other.subnodes.values()}, net.name
    between_nets = {nets: c for nets, c in unreduced.capacitance_by_nets().items() if len(nets) == 2}
    assert {nets: c for nets, c in dspf.capacitance_by_nets().items() if len(nets) == 2} == \
           {nets: approx(c, rel=1e-9) for nets, c in between_nets.items()}
    assert {nets for nets in dspf.capacitance_by_nets() if len(nets) == 1} == {frozenset(['VSS'])}
    assert sum(len(net.subnodes) for net in dspf.nets.values()) < \
           sum(len(net.subnodes) for net in unreduced.nets.values()) / 2
    assert len(dspf.resistors) < len(unreduced.resistors)

    terminals = [*dspf.ports, *(pin.node for net in dspf.nets.values() for pin in net.instance_pins)]
    original, reduced = dspf_network(unreduced), dspf_network(dspf)
    np.testing.assert_allclose(schur_complement_conductances(reduced, terminals),
                               schur_complement_conductances(original, terminals), rtol=1e-9, atol=1e-12)
    for frequency in (1e9, 1e10, 1e11):
        error = relative_admittance_error(original, reduced, terminals, frequency)
        assert error <= 2 * math.pi * frequency * ReductionOptions().ticer_tau, frequency


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
def test_dspf_of_metal_resistors_ihp_sg13g2():
    # NOTE: the metal resistors (res_metal1 to res_topmetal2) are resistors without model (#689, #697):
    #       their instances have the value of the SPICE netlist, no model of their LVS device class
    extraction = RCX25Extraction(pdk=IHP_SG13G2, pex_mode=PEXMode.RC, blackbox=False)
    dspf, _, _ = assert_dspf_is_consistent(extraction, 'test_patterns', 'res_lvsres_metal1_to_topmetal2.gds.gz')
    assert len(dspf.instances) == 7
    for name, *nodes, value in dspf.instances:
        assert name[0] == 'R' and nodes == [f"{name}:A", f"{name}:B"], (name, nodes)
        assert float(value) > 0, (name, value)


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
@pytest.mark.parametrize('pex_mode', [PEXMode.C, PEXMode.CC, PEXMode.R, PEXMode.RC])
def test_dspf_of_net_of_two_labels_ihp_sg13g2(pex_mode: PEXMode):
    # NOTE: each label of the net is a port (#211 §11), in every mode (#1063), so the net has two pins
    extraction = RCX25Extraction(pdk=IHP_SG13G2, pex_mode=pex_mode, blackbox=True)
    dspf, _, _ = assert_dspf_is_consistent(extraction, 'test_patterns', 'nmos_metal1_redux_two_drain_labels.gds.gz')
    nets_with_pins = {net.name: sorted(net.pins) for net in dspf.nets.values() if len(net.pins) > 1}
    assert list(nets_with_pins.values()) == [['D', 'X']], nets_with_pins


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
def test_dspf_of_ports_at_exclusion_markers_ihp_sg13g2():
    # NOTE: the net A,B, cut at the marker: its labels A and B and the cut A_B__m0_0 are its pins,
    #       a mode without capacitances
    extraction = RCX25Extraction(pdk=IHP_SG13G2, pex_mode=PEXMode.R, blackbox=False)
    path_components = ('test_patterns', 'exclusion_via_across.gds.gz')
    dspf, _, _ = assert_dspf_is_consistent(extraction, *path_components,
                                           extra_args=['--layout', IHP_SG13G2.gds_path(*path_components),
                                                       '--exclusion-markers', ExclusionMarkerMode.PORTS])
    assert sorted(dspf.nets['A|B'].pins) == ['A', 'A_B__m0_0', 'B']
    assert dspf.capacitors == []
    assert all(net.total_capacitance == 0.0 for net in dspf.nets.values())


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
@pytest.mark.parametrize('pex_mode', [PEXMode.C, PEXMode.CC])
def test_dspf_of_standard_cell_without_resistor_networks_ihp_sg13g2(pex_mode: PEXMode):
    # NOTE: the modes without resistor networks, whose nets are single nodes (#700):
    #       the ports, and the internal nets of several device terminals as <net>:1,
    #       the capacitances of --mode C all to the ground net, of CC also between the other nets
    extraction = RCX25Extraction(pdk=IHP_SG13G2, pex_mode=pex_mode, blackbox=True)
    dspf, _, _ = assert_dspf_is_consistent(extraction, 'sg13g2_a21o_1', 'sg13g2_a21o_1.gds.gz')
    assert_nets_are_single_nodes(dspf)
    assert len(dspf.instances) == 8
    assert dspf.ground_nets == ['VSS']
    assert sorted(node for net in dspf.nets.values() for node in net.subnodes) == ['\\$4:1', '\\$7:1', '\\$9:1']
    coupling_capacitors = [c for c in dspf.capacitors if 'VSS' not in (c.node_a, c.node_b)]
    assert bool(coupling_capacitors) == (pex_mode == PEXMode.CC), coupling_capacitors


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
def test_dspf_of_nfet_without_resistor_networks_sky130A():
    # NOTE: the drain and source nets $3 and $2, without port, are each the node of their only device terminal,
    #       as a node of a resistor network that one terminal is on, coupled to each other (#700),
    #       the gate and bulk terminals are tied to the ports G and sky130_gnd
    extraction = RCX25Extraction(pdk=SKY130A, pex_mode=PEXMode.CC, blackbox=True)
    dspf, _, _ = assert_dspf_is_consistent(extraction, 'test_patterns', 'nfet_li1_redux.gds.gz')
    assert_nets_are_single_nodes(dspf)
    assert dspf.ports == ['G', 'sky130_gnd']
    for net_name, node in (('\\$3', '\\$1:D'), ('\\$2', '\\$1:S')):
        net = dspf.nets[net_name]
        assert ([pin.node for pin in net.instance_pins], net.pins, net.subnodes) == ([node], {}, {}), net
    assert any({c.node_a, c.node_b} == {'\\$1:D', '\\$1:S'} for c in dspf.capacitors)
    assert sorted((r.node_a, r.node_b) for r in dspf.resistors) == [('G', '\\$1:G'), ('sky130_gnd', '\\$1:B')]


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
@requires_ngspice
@pytest.mark.parametrize('reduce_mode', [ReductionMode.NONE, ReductionMode.TICER])
def test_ngspice_reads_the_dspf_as_the_spice_netlist_sky130A(reduce_mode: ReductionMode, tmp_path):
    # NOTE: the T junction of the net A,B,C of three labels, without devices, so without models:
    #       ngspice reads the *| statements as comments and the escaped names as they are,
    #       also of the reduced netlists, where TICER eliminates the nodes of the wires (#701)
    extraction = RCX25Extraction(pdk=SKY130A, pex_mode=PEXMode.RC, blackbox=False)
    dspf, dspf_path, spice_path = assert_dspf_is_consistent(extraction, 'test_patterns',
                                                            'r_wire_voltage_divider_li1.gds.gz',
                                                            extra_args=['--out-dir', str(tmp_path)],
                                                            reduce_mode=reduce_mode)
    assert dspf.instances == []
    assert bool(dspf.nets['A|B|C'].subnodes) == (reduce_mode == ReductionMode.NONE), dspf.nets['A|B|C'].subnodes
    y = {}
    for name, path in (('dspf', dspf_path), ('spice', spice_path)):
        frequencies, y[name] = ngspice_port_admittance(path, 'r_wire_voltage_divider_li1', dspf.ports,
                                                       decades=(0, 10), work_dir=str(tmp_path))
    # NOTE: the SPICE netlist has the values with 6 significant digits, its reduction starts from them
    np.testing.assert_allclose(y['dspf'], y['spice'], rtol=1e-5, atol=1e-15)


@allure.parent_suite(parent_suite)
@allure.tag(*tags)
@pytest.mark.slow
@requires_ngspice
@IHP_SG13G2.requires_simulator_models('ngspice')
@pytest.mark.parametrize('pex_mode, reduce_mode', [(PEXMode.RC, ReductionMode.NONE),
                                                    (PEXMode.CC, ReductionMode.NONE),
                                                    (PEXMode.RC, ReductionMode.TICER)])
def test_ngspice_simulates_the_dspf_of_an_nmos_as_the_spice_netlist_ihp_sg13g2(pex_mode: PEXMode,
                                                                              reduce_mode: ReductionMode):
    # NOTE: the diode-connected NMOS between VDD and VSS, with the parasitic resistances and capacitances,
    #       or the capacitances only, whose nets are single nodes (#700), or both netlists reduced (#701),
    #       the DSPF netlist with the instance pins tied to their nodes
    extraction = RCX25Extraction(pdk=IHP_SG13G2, pex_mode=pex_mode, blackbox=True)
    dspf, dspf_path, spice_path = assert_dspf_is_consistent(extraction, 'nmos_diode2', 'nmos_diode2.gds.gz',
                                                            reduce_mode=reduce_mode)
    run_dir = os.path.join(os.path.dirname(dspf_path), 'simulation')
    os.makedirs(run_dir, exist_ok=True)
    models = IHP_SG13G2.simulator_models_dir('ngspice')
    write_spiceinit(run_dir, models)

    # NOTE: by the names of the ports, which both netlists have in the same order (sub! VDD VSS),
    #       the bulk on VSS, as by position it would be on VDD, forward-biasing its junctions
    node_by_port = {'VDD': 'vdd', 'VSS': '0', 'sub!': '0'}
    subcircuit_nodes = ' '.join(node_by_port[port] for port in dspf.ports)

    results = {}
    for name, path in (('dspf', dspf_path), ('spice', spice_path)):
        with open(os.path.join(run_dir, f"tb_{name}.cir"), 'w', encoding='utf-8') as f:
            f.write(f"""nmos_diode2 ({name})
.lib {models}/models/cornerMOSlv.lib mos_tt
.include {path}
Vdd vdd 0 dc 1.2 ac 1
X1 {subcircuit_nodes} nmos_diode2
.control
set wr_singlescale
set wr_vecnames
op
wrdata op_{name}.txt i(vdd)
ac dec 1 1e3 1e10
wrdata ac_{name}.txt i(vdd)
.endc
.end
""")
        run_ngspice(os.path.join(run_dir, f"tb_{name}.cir"))
        results[name] = (read_wrdata(os.path.join(run_dir, f"op_{name}.txt")),
                         read_wrdata(os.path.join(run_dir, f"ac_{name}.txt")))

    # NOTE: the tie resistors (1 mΩ) and the rounding of the SPICE netlist (6 significant digits)
    #       change the currents by far less than the tolerance of the simulator (reltol 1e-3)
    (dspf_op, dspf_ac), (spice_op, spice_ac) = results['dspf'], results['spice']
    assert dspf_op[0][1] == pytest.approx(spice_op[0][1], rel=1e-4)
    assert len(dspf_ac) == len(spice_ac) == 8
    for (frequency, dspf_real, dspf_imag), (_, spice_real, spice_imag) in zip(dspf_ac, spice_ac):
        assert cmath.isclose(complex(dspf_real, dspf_imag), complex(spice_real, spice_imag), rel_tol=1e-4), \
            f"{frequency:g} Hz"
