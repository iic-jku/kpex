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
from typing import *
import unittest

import allure
import klayout.db as kdb

from kpex.device_models import DeviceModels
from kpex.rcx25.extraction_results import ExtractionSummary, NetCoupleKey
from kpex.rcx25.netlist_expander import RCX25NetlistExpander
import kpex_protobuf.kpex.tech.device_models_pb2 as device_models_pb2


class Results:
    """
    Extraction results of a given summary
    """
    def __init__(self, summary: ExtractionSummary):
        self.summary = summary

    def summarize(self) -> ExtractionSummary:
        return self.summary


def netlist() -> kdb.Netlist:
    """
    The nets D and B, with a pin each
    """
    netlist = kdb.Netlist()
    circuit = kdb.Circuit()
    circuit.name = 'chip'
    netlist.add(circuit)
    for name in ('D', 'B'):
        circuit.connect_pin(circuit.create_pin(name), circuit.create_net(name))
    return netlist


def capacitances(expanded: kdb.Netlist) -> dict:
    circuit = expanded.circuit_by_name('chip')
    return {frozenset((d.net_for_terminal('A').name, d.net_for_terminal('B').name)): d.parameter('C') * 1e15
            for d in circuit.each_device() if d.device_class().name == 'PEX_CAP'}


def expand(lvs_netlist: kdb.Netlist, substrate_net_name: str,
           summary: Optional[ExtractionSummary] = None) -> kdb.Netlist:
    """
    :param summary: the capacitances, by default those of D and B to the substrate net
    :return: the expanded netlist
    """
    if summary is None:
        summary = ExtractionSummary(capacitances={NetCoupleKey('D', substrate_net_name): 1.0,
                                                  NetCoupleKey('B', substrate_net_name): 2.0},
                                    resistances={})
    return RCX25NetlistExpander.expand(lvs_netlist, 'chip', Results(summary), blackbox_devices=True,
                                       device_models=DeviceModels(device_models_pb2.DeviceModelsInfo()),
                                       substrate_net_name=substrate_net_name)


@allure.parent_suite("Unit Tests")
@allure.tag("RCX25", "Netlist Expansion")
class Test(unittest.TestCase):
    def test_substrate_net_of_the_layout_keeps_its_pin(self):
        lvs_netlist = netlist()
        lvs_circuit = lvs_netlist.circuit_by_name('chip')
        lvs_circuit.connect_pin(lvs_circuit.create_pin('VSS'), lvs_circuit.create_net('VSS'))
        expanded = expand(lvs_netlist, 'VSS')
        circuit = expanded.circuit_by_name('chip')
        self.assertEqual({frozenset(('D', 'VSS')): 1.0, frozenset(('B', 'VSS')): 2.0},
                         capacitances(expanded))
        self.assertEqual(['B', 'D', 'VSS'], [p.name() for p in circuit.each_pin()])
        self.assertEqual(1, len([n for n in circuit.each_net() if n.name == 'VSS']))

    def test_substrate_without_net_is_a_port(self):
        # e.g. a metal test pattern, without taps or transistors
        expanded = expand(netlist(), 'sky130_gnd')
        circuit = expanded.circuit_by_name('chip')
        self.assertEqual({frozenset(('D', 'sky130_gnd')): 1.0, frozenset(('B', 'sky130_gnd')): 2.0},
                         capacitances(expanded))
        self.assertEqual(['B', 'D', 'sky130_gnd'], [p.name() for p in circuit.each_pin()])
        self.assertEqual('sky130_gnd', circuit.net_for_pin(circuit.pin_by_name('sky130_gnd').id()).name)

    def test_substrate_net_without_pin_is_a_port(self):
        # e.g. IHP's global net sub!, which the LVS creates without shapes in a metal test pattern
        lvs_netlist = netlist()
        lvs_netlist.circuit_by_name('chip').create_net('sub!')
        expanded = expand(lvs_netlist, 'sub!')
        circuit = expanded.circuit_by_name('chip')
        self.assertEqual({frozenset(('D', 'sub!')): 1.0, frozenset(('B', 'sub!')): 2.0},
                         capacitances(expanded))
        self.assertEqual(['B', 'D', 'sub!'], [p.name() for p in circuit.each_pin()])
        self.assertEqual('sub!', circuit.net_for_pin(circuit.pin_by_name('sub!').id()).name)
        self.assertEqual(1, len([n for n in circuit.each_net() if n.name == 'sub!']))

    def test_substrate_without_capacitances_is_no_port(self):
        # e.g. what an exclusion marker leaves out of the capacitances to the substrate
        expanded = expand(netlist(), 'sub!', ExtractionSummary(capacitances={NetCoupleKey('B', 'D'): 1.0},
                                                               resistances={}))
        circuit = expanded.circuit_by_name('chip')
        self.assertEqual({frozenset(('B', 'D')): 1.0}, capacitances(expanded))
        self.assertEqual(['B', 'D'], [p.name() for p in circuit.each_pin()])
        self.assertIsNone(circuit.net_by_name('sub!'))
