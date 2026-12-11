#
# --------------------------------------------------------------------------------
# SPDX-FileCopyrightText: 2024-2025 Martin Jan Köhler and Harald Pretl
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
from __future__ import annotations

import allure
from datetime import datetime
import math
import os
from pathlib import Path
import tempfile
from typing import *
import unittest

import klayout.db as kdb
import numpy as np
import pytest

from kpex.device_models import DeviceModels
from kpex.log import (
    LogLevel,
    set_log_level,
)
from kpex.klayout.netlist_printer import NetlistHeader, NetlistPrinter, UnmappedDevicePolicy
from kpex.klayout.netlist_reducer import NetlistReducer
from kpex.klayout.parasitic_device_classes import PARASITIC_CAPACITOR_CLASS_NAME
from kpex.netlist.rc_reduction import ReductionOptions
from kpex.util.unit_formatter import format_spice_number
from tests.common.ngspice import ngspice_port_admittance, requires_ngspice
from tests.common.numeric_assertions import approx
import kpex_protobuf.kpex.tech.device_models_pb2 as device_models_pb2


@allure.parent_suite("Unit Tests")
@allure.tag("Netlist", "Netlist Reduction")
class Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        set_log_level(LogLevel.DEBUG)

    @property
    def klayout_testdata_dir(self) -> str:
        return os.path.realpath(os.path.join(__file__, '..', '..', '..',
                                             'testdata', 'klayout', 'netlists'))

    def _test_netlist_reduction(self, netlist_path: str, cell_name: str):
        netlist = kdb.Netlist()
        reader = kdb.NetlistSpiceReader()
        netlist.read(netlist_path, reader)

        reducer = NetlistReducer()
        reduced_netlist = reducer.reduce(netlist=netlist, top_cell_name=cell_name)

        out_path = tempfile.mktemp(prefix=f"{cell_name}_Reduced_Netlist_", suffix=".cir")
        spice_writer = kdb.NetlistSpiceWriter()
        reduced_netlist.write(out_path, spice_writer)
        print(f"Wrote reduced netlist to: {out_path}")
        allure.attach.file(out_path, attachment_type=allure.attachment_type.TEXT)

    def test_netlist_reduction_1(self):
        netlist_path = os.path.join(self.klayout_testdata_dir, 'nmos_diode2_Expanded_Netlist.cir')
        self._test_netlist_reduction(netlist_path=netlist_path, cell_name='nmos_diode2')

    def test_netlist_reduction_2(self):
        netlist_path = os.path.join(self.klayout_testdata_dir, 'cap_vpp_Expanded_Netlist.cir')
        self._test_netlist_reduction(netlist_path=netlist_path, cell_name='TOP')

    def test_only_parasitic_capacitors_are_reduced(self):
        netlist = kdb.Netlist()
        circuit = kdb.Circuit()
        circuit.name = 'TOP'
        netlist.add(circuit)
        a = circuit.create_net('a')
        b = circuit.create_net('b')

        # NOTE: a capacitor of the LVS netlist may have no C parameter, e.g. the IHP MIM (#203)
        mim = kdb.DeviceClassCapacitor()
        mim.name = 'cap_cmim'
        mim.clear_parameters()
        for name in ('w', 'l'):
            mim.add_parameter(kdb.DeviceParameterDefinition(name, name, 0.0))
        netlist.add(mim)
        d = circuit.create_device(mim, 'MIM')
        d.connect_terminal('A', a)
        d.connect_terminal('B', b)

        cap = kdb.DeviceClassCapacitor()
        cap.name = PARASITIC_CAPACITOR_CLASS_NAME
        netlist.add(cap)
        c = circuit.create_device(cap, 'ext_1')
        c.connect_terminal('A', a)
        c.connect_terminal('B', b)
        c.set_parameter('C', 0.01e-15)  # below the threshold

        reduced_netlist = NetlistReducer().reduce(netlist=netlist, top_cell_name='TOP')
        self.assertEqual(['MIM'], [d.name for d in reduced_netlist.circuit_by_name('TOP').each_device()])


SUBSTRATE = 'sub!'

# NOTE: the parasitic capacitors of the expanded netlist of #738 (ihp-sg13g2 cmim,
#       see tests/fastercap/fastercap_blackbox_test.py): sub! and the plates $2 and $3 of cap_cmim
ISSUE_738_CAPACITORS: Tuple[Tuple[str, str, float], ...] = (
    (SUBSTRATE, '$2', 1.15107e-15),
    (SUBSTRATE, '$3', 0.514948e-15),
    ('$2', '$3', 75.2822e-15),
    ('$2', SUBSTRATE, 0.173645e-15),
    ('$3', SUBSTRATE, 0.365568e-15),
)


def pair(net1: str, net2: str) -> FrozenSet[str]:
    return frozenset((net1, net2))


# NOTE: the parallel capacitors of ISSUE_738_CAPACITORS added up
ISSUE_738_PLATE_CAPACITANCES: Dict[FrozenSet[str], float] = {
    pair(SUBSTRATE, '$2'): 1.15107e-15 + 0.173645e-15,
    pair(SUBSTRATE, '$3'): 0.514948e-15 + 0.365568e-15,
    pair('$2', '$3'): 75.2822e-15,
}


def series(*capacitances: float) -> float:
    return 1.0 / sum(1.0 / c for c in capacitances)


class NetlistBuilder:
    """
    A netlist with the circuit TOP, and the device classes of an LVS resistor, an LVS MIM capacitor
    and the parasitic capacitors, added in this order: as in KLayout/klayout#2577, where a copy
    of such a netlist combines capacitors by the rules of the resistor
    """

    def __init__(self):
        self.netlist = kdb.Netlist()
        self.resistor_class = kdb.DeviceClassResistor()
        self.resistor_class.name = 'rppd'
        self.netlist.add(self.resistor_class)
        # NOTE: as the IHP MIM, without C parameter (#203)
        self.mim_class = kdb.DeviceClassCapacitor()
        self.mim_class.name = 'cap_cmim'
        self.mim_class.clear_parameters()
        for name in ('w', 'l'):
            self.mim_class.add_parameter(kdb.DeviceParameterDefinition(name, name, 0.0))
        self.netlist.add(self.mim_class)
        self.capacitor_class = kdb.DeviceClassCapacitor()
        self.capacitor_class.name = PARASITIC_CAPACITOR_CLASS_NAME
        self.netlist.add(self.capacitor_class)
        self.circuit = kdb.Circuit()
        self.circuit.name = 'TOP'
        self.netlist.add(self.circuit)
        self.nets: Dict[str, kdb.Net] = {}
        self.capacitor_count = 0

    def net(self, name: str) -> kdb.Net:
        if name not in self.nets:
            self.nets[name] = self.circuit.create_net(name)
        return self.nets[name]

    def pins(self, *net_names: str) -> NetlistBuilder:
        for name in net_names:
            self.circuit.connect_pin(self.circuit.create_pin(name), self.net(name))
        return self

    def device(self, device_class: kdb.DeviceClass, name: str, net1: str, net2: str, **parameters: float):
        device = self.circuit.create_device(device_class, name)
        device.connect_terminal('A', self.net(net1))
        device.connect_terminal('B', self.net(net2))
        for parameter_name, value in parameters.items():
            device.set_parameter(parameter_name, value)

    def capacitors(self, capacitors: Iterable[Tuple[str, str, float]]) -> NetlistBuilder:
        """Parasitic capacitors, named as the expander names them"""
        for net1, net2, capacitance in capacitors:
            self.capacitor_count += 1
            self.device(self.capacitor_class, f"Cext_{self.capacitor_count}", net1, net2, C=capacitance)
        return self

    def reduce(self, cap_threshold: float = 0.05e-15) -> kdb.Netlist:
        return NetlistReducer.reduce(netlist=self.netlist, top_cell_name='TOP', cap_threshold=cap_threshold)


def threshold_bridge(floating_nets: Tuple[str, str]) -> NetlistBuilder:
    # Both floating nets sit at the midpoint voltage, so the 15 aF bridge carries no current.
    # The coupling is exactly 6 + 10/2 + 78/2 = 50 aF, the default threshold.
    builder = NetlistBuilder().pins('A', 'B')
    for name in floating_nets:
        builder.net(name)
    return builder.capacitors((('A', 'B', 6e-18), ('A', 'F1', 10e-18), ('A', 'F2', 78e-18),
                               ('B', 'F1', 10e-18), ('B', 'F2', 78e-18), ('F1', 'F2', 15e-18)))


def write_netlist(netlist: kdb.Netlist, path: Path):
    NetlistPrinter(header=NetlistHeader(kpex_version='1.2.3', extraction_engine='KPEX/FasterCap',
                                        tech='ihp_sg13g2', date=datetime(2026, 12, 11)),
                   device_models=DeviceModels(device_models_pb2.DeviceModelsInfo()),
                   unmapped_devices=UnmappedDevicePolicy.KEEP).write(netlist, path)


DeviceRecord = Tuple[str, str, Tuple[str, ...], Dict[str, float]]


def device_records(netlist: kdb.Netlist, parasitic: bool) -> List[DeviceRecord]:
    """
    The parasitic capacitors, or the other devices, of the circuit TOP:
    class, name, nets by terminal, parameters
    """
    records: List[DeviceRecord] = []
    for device in netlist.circuit_by_name('TOP').each_device():
        device_class = device.device_class()
        if (device_class.name == PARASITIC_CAPACITOR_CLASS_NAME) != parasitic:
            continue
        records.append((device_class.name, device.name,
                        tuple(device.net_for_terminal(t.id()).expanded_name()
                              for t in device_class.terminal_definitions()),
                        {p.name: device.parameter(p.name) for p in device_class.parameter_definitions()}))
    return records


def parasitic_capacitances(netlist: kdb.Netlist) -> Dict[FrozenSet[str], float]:
    """The parasitic capacitors of the circuit TOP by the names of their nets, at most one per pair"""
    capacitances: Dict[FrozenSet[str], float] = {}
    for _, name, nets, parameters in device_records(netlist, parasitic=True):
        assert len(set(nets)) == 2, f"{name} is within net {nets[0]}"
        assert pair(*nets) not in capacitances, f"{name} is parallel to another capacitor"
        capacitances[pair(*nets)] = parameters['C']
    return capacitances


@allure.parent_suite("Unit Tests")
@allure.tag("Netlist", "Netlist Reduction")
class TestExactCapacitanceReduction:
    # NOTE: regressions of #738: on a copy of the netlist, KLayout's combine_devices() merged
    #       the parasitic capacitors with LVS devices of other classes (KLayout/klayout#2577).
    #       The device classes of the copy have no defined IDs: always 0 on macOS, where the first
    #       two tests fail without the fix, on Linux they depend on the heap and mostly differ

    def test_parallel_lvs_resistor_stays_as_it_is(self):
        builder = NetlistBuilder().pins(SUBSTRATE).capacitors(ISSUE_738_CAPACITORS)
        builder.device(builder.resistor_class, 'R1', '$2', '$3', R=1e3)

        reduced = builder.reduce()

        assert device_records(reduced, parasitic=False) == device_records(builder.netlist, parasitic=False)
        assert parasitic_capacitances(reduced) == approx(ISSUE_738_PLATE_CAPACITANCES)

    def test_blackboxed_mim_keeps_its_nets_and_parameters(self):
        builder = NetlistBuilder().pins(SUBSTRATE).capacitors(ISSUE_738_CAPACITORS)
        builder.device(builder.mim_class, 'C1', '$2', '$3', w=7e-6, l=7e-6)

        reduced = builder.reduce()

        assert device_records(reduced, parasitic=False) == device_records(builder.netlist, parasitic=False)
        assert parasitic_capacitances(reduced) == approx(ISSUE_738_PLATE_CAPACITANCES)

    def test_capacitor_only_net_is_eliminated_exactly(self):
        # NOTE: #738 in white-box mode (without cap_cmim), with the plate $3 observable
        reduced = NetlistBuilder().pins(SUBSTRATE, '$3').capacitors(ISSUE_738_CAPACITORS).reduce()

        plates = ISSUE_738_PLATE_CAPACITANCES
        expected = plates[pair(SUBSTRATE, '$3')] + series(plates[pair(SUBSTRATE, '$2')], plates[pair('$2', '$3')])
        assert parasitic_capacitances(reduced) == approx({pair(SUBSTRATE, '$3'): expected})
        assert format_spice_number(expected) == '2.18232f'  # NOTE: of the rounded values of #738

    def test_floating_nets_coupled_to_one_observable_net_leave_nothing(self):
        # NOTE: #738 in white-box mode: the plates couple to sub! only, the capacitors have no effect
        reduced = NetlistBuilder().pins(SUBSTRATE).capacitors(ISSUE_738_CAPACITORS).reduce()

        assert list(reduced.circuit_by_name('TOP').each_device()) == []

    def test_dense_matrix_reduces_to_its_schur_complement(self):
        # NOTE: the independent reference: the Schur complement of the capacitance matrix (its Laplacian)
        #       at the observable nets. Nets whose names differ by case only are different nets in KLayout.
        #       Values over three decades, all above the threshold, as are the reduced ones (they only grow).
        #       The tolerance covers the rounding of the two orders of operations.
        names = ['A', 'a', SUBSTRATE, 'F0', 'F1', 'F2', 'F3', 'F4']
        observable_count = 3
        rng = np.random.default_rng(738)
        for _ in range(12):
            laplacian = np.zeros((len(names), len(names)))
            capacitors: List[Tuple[str, str, float]] = []
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    value = 10.0 ** rng.uniform(-1, 2) * 1e-15
                    laplacian[[i, j], [i, j]] += value
                    laplacian[[i, j], [j, i]] -= value
                    capacitors.append((names[i], names[j], value))
            builder = NetlistBuilder().pins(*names[:observable_count]).capacitors(capacitors)

            k = observable_count
            schur = laplacian[:k, :k] - laplacian[:k, k:] @ np.linalg.solve(laplacian[k:, k:], laplacian[k:, :k])
            expected = {pair(names[i], names[j]): -schur[i, j] for i in range(k) for j in range(i + 1, k)}
            assert parasitic_capacitances(builder.reduce()) == approx(expected, rel=1e-12)

    def test_net_with_more_neighbours_than_the_rc_reduction_limit_is_eliminated(self):
        # NOTE: just above the degree limit of the RC reduction, which bounds the fill-in of sparse networks,
        #       but a field-solver matrix is dense
        neighbour_count = ReductionOptions().floating_max_degree + 1
        pins = [f"P{i}" for i in range(neighbour_count)]
        reduced = NetlistBuilder().pins(*pins).capacitors((p, 'F', 10e-15) for p in pins).reduce()

        assert parasitic_capacitances(reduced) == approx({pair(p, q): 10e-15 / neighbour_count
                                                          for i, p in enumerate(pins) for q in pins[i + 1:]})

    @pytest.mark.parametrize('observable_by', ['pin', 'subcircuit pin', 'LVS device', 'SPICE ground name', None])
    def test_observable_net_is_kept(self, observable_by: Optional[str]):
        # NOTE: one case per way a simulation of the netlist sees a net, and one for none
        net = 'GND' if observable_by == 'SPICE ground name' else 'X'
        builder = NetlistBuilder().pins('A', 'B').capacitors((('A', net, 2e-15), (net, 'B', 3e-15)))
        match observable_by:
            case 'pin':
                builder.pins(net)
            case 'subcircuit pin':
                child = kdb.Circuit()
                child.name = 'CHILD'
                builder.netlist.add(child)
                pin = child.create_pin('P')
                builder.circuit.create_subcircuit(child, 'X1').connect_pin(pin, builder.net(net))
            case 'LVS device':
                builder.device(builder.resistor_class, 'R1', net, 'B', R=1e3)
            case 'SPICE ground name' | None:
                pass
            case _:
                raise NotImplementedError(f"Observable by {observable_by!r}")

        expected = {pair('A', 'B'): series(2e-15, 3e-15)} if observable_by is None \
            else {pair('A', net): 2e-15, pair(net, 'B'): 3e-15}
        assert parasitic_capacitances(builder.reduce()) == approx(expected)

    @pytest.mark.parametrize('capacitances, kept', [
        ((math.nextafter(50e-18, 0.0),), False),
        ((0.05e-15,), True),
        ((math.nextafter(50e-18, math.inf),), True),
        ((1e-18, 1e-18, 48e-18), True),
        ((48e-18, 1e-18, 1e-18), True),
        ((0.03e-15, 0.03e-15), True),  # NOTE: each below the threshold, but not in parallel
    ])
    def test_threshold_applies_to_reduced_capacitance(self, capacitances: Tuple[float, ...], kept: bool):
        reduced = NetlistBuilder().pins('A', 'B').capacitors(('A', 'B', c) for c in capacitances).reduce()

        assert parasitic_capacitances(reduced) == (approx({pair('A', 'B'): math.fsum(capacitances)}) if kept else {})

    @pytest.mark.parametrize('floating_nets', [('F1', 'F2'), ('F2', 'F1')])
    def test_coupling_at_threshold_survives_either_net_order(self, floating_nets: Tuple[str, str]):
        builder = threshold_bridge(floating_nets)

        assert parasitic_capacitances(builder.reduce()) == approx({pair('A', 'B'): 50e-18})
        assert parasitic_capacitances(builder.reduce(cap_threshold=math.nextafter(50e-18, math.inf))) == {}

    @requires_ngspice
    def test_reduced_bridge_retains_coupling_at_threshold(self, tmp_path: Path):
        path = tmp_path / 'bridge.cir'
        write_netlist(threshold_bridge(('F2', 'F1')).reduce(), path)

        frequencies, y = ngspice_port_admittance(str(path), 'TOP', ('A', 'B'), (9, 9), str(tmp_path))

        # ngspice writes nine significant digits for the transfer admittance.
        coupling = -y[0, 0, 1].imag / (2 * math.pi * frequencies[0])
        assert coupling == approx(50e-18, rel=1e-8)

    def test_threshold_applies_after_elimination(self):
        # NOTE: each capacitor above the threshold, but in series below
        builder = NetlistBuilder().pins('A', 'B').capacitors((('A', 'X', 0.08e-15), ('X', 'B', 0.08e-15)))

        assert parasitic_capacitances(builder.reduce()) == {}
        assert parasitic_capacitances(builder.reduce(cap_threshold=0.0)) == approx({pair('A', 'B'): 0.04e-15})

    def test_input_netlist_stays_as_it_is(self):
        builder = NetlistBuilder().pins(SUBSTRATE, '$3').capacitors(ISSUE_738_CAPACITORS)
        builder.device(builder.resistor_class, 'R1', '$2', '$3', R=1e3)
        before = [device_records(builder.netlist, parasitic=p) for p in (False, True)]

        builder.reduce()

        assert [device_records(builder.netlist, parasitic=p) for p in (False, True)] == before

    def test_result_does_not_depend_on_the_order_of_nets_and_devices(self):
        # NOTE: the reduced netlist of #738 differed between runs and platforms;
        #       include a second capacitor-only net to exercise the elimination order
        capacitors = ISSUE_738_CAPACITORS + (('$4', SUBSTRATE, 3e-15), ('$4', '$2', 2e-15), ('$4', '$3', 1e-15))
        forward = NetlistBuilder().pins(SUBSTRATE, '$3').capacitors(capacitors)
        backward = NetlistBuilder()
        for name in ('$4', '$3', '$2', SUBSTRATE):
            backward.net(name)
        backward.pins('$3', SUBSTRATE).capacitors(reversed(capacitors))

        forward_records, backward_records = (device_records(b.reduce(), parasitic=True) for b in (forward, backward))
        assert [r[:3] for r in backward_records] == [r[:3] for r in forward_records]
        assert [r[3]['C'] for r in backward_records] == approx([r[3]['C'] for r in forward_records])

    def test_reduced_capacitors_are_named_in_the_order_of_their_nets(self, tmp_path: Path):
        # NOTE: an LVS capacitor written as CRED_1 takes the name Cred_1, as SPICE ignores the case of names
        builder = NetlistBuilder().pins('A', 'b', 'c')
        lvs_capacitor_class = kdb.DeviceClassCapacitor()
        lvs_capacitor_class.name = 'mim'
        builder.netlist.add(lvs_capacitor_class)
        builder.device(lvs_capacitor_class, 'RED_1', 'A', 'c', C=1e-15)
        builder.capacitors((('c', 'b', 3e-15), ('c', 'A', 2e-15), ('b', 'A', 1e-15)))

        reduced = builder.reduce()

        assert [r[1:3] for r in device_records(reduced, parasitic=True)] == \
               [('red_2', ('A', 'b')), ('red_3', ('A', 'c')), ('red_4', ('b', 'c'))]
        path = tmp_path / 'reduced.cir'
        write_netlist(reduced, path)
        lines = path.read_text(encoding='utf-8').splitlines()
        assert [line for line in lines if line.startswith('Cred_')] == \
               ['Cred_2 A b 1f', 'Cred_3 A c 2f', 'Cred_4 b c 3f']

    @pytest.mark.parametrize('capacitance', [-1e-15, math.nan, math.inf])
    def test_invalid_parasitic_capacitance_is_rejected(self, capacitance: float):
        builder = NetlistBuilder().pins('A', 'B').capacitors((('A', 'B', 1e-15), ('A', 'B', capacitance)))

        with pytest.raises(ValueError, match='Cext_2'):
            builder.reduce()
