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
The resistance at the plates of the MIM capacitors of each PDK, in whole extractions from their LVS databases

Each plate contacts its conductor as one node (see RExtractor.terminal_contacts), whether the model of the capacitor
stays in the netlist (--blackbox y) or its extracted capacitance replaces it (n). The expected resistances follow from
the layout and the sheet and via resistances of the PDK, but for one from a finite-volume solution of its own.
"""

from collections import defaultdict
from typing import Dict, FrozenSet, List, Tuple

import allure
import pytest

from kpex.rcx25.pex_mode import PEXMode
from kpex_protobuf.kpex.r.r_network_pb2 import RNetwork, RNode
from tests.common.pdk_test_config import PDKName, PDKTestConfig
from tests.rcx25.rcx25_test_helpers import RCX25Extraction, effective_resistance


pytestmark = [allure.parent_suite("kpex/2.5D Extraction Tests [MIM capacitor plates]"),
              allure.tag("PEX", "2.5D", "R", "RC", "MIM")]

BOTH_MODES = pytest.mark.parametrize('blackbox', [False, True], ids=['white-box', 'black-box'])


def extracted_networks(blackbox: bool, pdk: PDKName, *path_components: str) -> List[RNetwork]:
    extraction = RCX25Extraction(pdk=PDKTestConfig(pdk), pex_mode=PEXMode.R, blackbox=blackbox)
    results, _ = extraction.run_rcx25d_single_cell(*path_components)
    return list(results.r_extraction_result.networks)


def resistance_to_joined_nodes(network: RNetwork, plate: RNode, joined: List[RNode]) -> float:
    """
    :return: the resistance from the plate to the nodes, which an ideal conductor joins
    """
    conductances: Dict[FrozenSet[str], float] = defaultdict(float)
    shorts = set()
    for element in network.elements:
        nodes = frozenset((str(element.node_a.node_id), str(element.node_b.node_id)))
        if element.resistance == 0.0:
            shorts.add(nodes)
        else:
            conductances[nodes] += 1.0 / element.resistance
    resistances = {nodes: 1.0 / conductance for nodes, conductance in conductances.items()}
    resistances.update((nodes, 0.0) for nodes in shorts)
    ids = [str(node.node_id) for node in joined]
    return effective_resistance(resistances, str(plate.node_id), ids[0], joined=ids)


def plates_on(networks: List[RNetwork], layer_name: str) -> List[Tuple[RNetwork, RNode]]:
    return [(network, node) for network in networks for node in network.nodes
            if node.node_kind == RNode.Kind.KIND_DEVICE_TERMINAL and node.layer_name == layer_name]


# NOTE: the current of the capacitor enters its top plate all over its area, and each via leaves it. As one node, the
#       plate leaves only the cuts, all in parallel, up to the metal above, here joined. From a point at the center of
#       the plate, its sheet resistance added a multiple of that: 0.611 rather than 0.006 Ω (sky130A, 5.8 Ω/sq), 1.187
#       rather than 0.088 Ω and 1.485 rather than 0.061 Ω (sg13g2, 13.36 Ω/sq), 0.210 rather than 0.125 Ω and 0.185
#       rather than 0.015 Ω (gf180mcuD, 0.5 Ω/sq)
@BOTH_MODES
@pytest.mark.parametrize('pdk, path_components, plate_layer, metal_above, expected', [
    pytest.param(PDKName.SKY130A, ('cap_mim_m3_w18p9_l5p1', 'cap_mim_m3_w18p9_l5p1.gds.gz'), 'capm', 'met4',
                 [3.41 / 552], id='sky130A'),
    pytest.param(PDKName.IHP_SG13G2, ('sg13g2_pr__cmim', 'cmim.gds.gz'), 'MIM', 'TopMetal1',
                 [2.2 / 25], id='sg13g2 cmim'),
    pytest.param(PDKName.IHP_SG13G2, ('sg13g2_pr__rfcmim', 'rfcmim.gds.gz'), 'MIM', 'TopMetal1',
                 [2.2 / 36], id='sg13g2 rfcmim'),
    pytest.param(PDKName.GF180MCUD, ('test_patterns', 'cap_mim_m4m5.gds.gz'), 'FuseTop', 'Metal5',
                 [4.5 / 300, 4.5 / 36], id='gf180mcuD'),
])
def test_top_plate_leaves_its_cuts_in_parallel(pdk: PDKName, path_components: Tuple[str, str], plate_layer: str,
                                               metal_above: str, expected: List[float], blackbox: bool):
    obtained = [resistance_to_joined_nodes(network, plate, [n for n in network.nodes if n.layer_name == metal_above])
                for network, plate in plates_on(extracted_networks(blackbox, pdk, *path_components), plate_layer)]
    assert sorted(obtained) == pytest.approx(expected, rel=1e-6)


@BOTH_MODES
def test_bottom_plate_of_sky130a(blackbox: bool):
    # The met3 below the plate continues beyond both ends of it, to 48 via3 of 3.41 Ω beside capm. These in parallel are
    # 71.0 mΩ. With the met3 up to them, a finite-volume grid of its own, with the plate as one node, gives 73.9 mΩ.
    # From the center of the plate, there were 79.0 mΩ, with a part of the met3 below it, which the model of the
    # capacitor has as a resistor in series (rm3·lc/wc)
    networks = extracted_networks(blackbox, PDKName.SKY130A, 'cap_mim_m3_w18p9_l5p1', 'cap_mim_m3_w18p9_l5p1.gds.gz')
    (network, plate), = plates_on(networks, 'met3')
    met4 = [node for node in network.nodes if node.layer_name == 'met4']
    assert resistance_to_joined_nodes(network, plate, met4) == pytest.approx(0.0739, rel=5e-3)


@BOTH_MODES
def test_bottom_plate_of_sg13g2(blackbox: bool):
    # From the pin, the feed of the rfcmim is 4 µm of Metal5 3 µm wide, up to its side of 8.2 µm, 0.6 µm from the plate,
    # at 88 mΩ/sq. From the center of the plate, half of its 7 µm came on top: 161 mΩ
    networks = extracted_networks(blackbox, PDKName.IHP_SG13G2,
                                  'test_patterns', 'cap_rfcmim_w7u_l7u_over_m4_wire.gds.gz')
    (network, plate), = plates_on(networks, 'Metal5')
    pins = [node for node in network.nodes if node.node_kind == RNode.Kind.KIND_PIN]
    assert resistance_to_joined_nodes(network, plate, pins) == pytest.approx(0.088 * (4 / 3 + 0.6 / 8.2), rel=1e-6)


@BOTH_MODES
def test_bottom_plate_of_gf180mcud(blackbox: bool):
    # The pins are at a corner of the plate, so on it. From its center, half of the Metal4 below the plate came on top:
    # 45 mΩ, which the model of the capacitor lacks. As one node, the plate misses it (see RExtractor.terminal_contacts)
    networks = extracted_networks(blackbox, PDKName.GF180MCUD, 'test_patterns', 'tm11k_lead_over_mim.gds.gz')
    (network, plate), = plates_on(networks, 'Metal4')
    pins = [node for node in network.nodes if node.node_kind == RNode.Kind.KIND_PIN]
    assert resistance_to_joined_nodes(network, plate, pins) == 0.0


def test_white_boxed_capacitance_at_the_bottom_plate_of_sg13g2():
    # The extracted capacitance of the rfcmim is on the node of its bottom plate, but for less than 1 % on the pin, in
    # proportion to their areas. It thus sees the feed up to the plate, as the model in black-box mode, and nothing of
    # the metal below the plate, which no model has here. From the center of the plate, it saw 161 mΩ
    extraction = RCX25Extraction(pdk=PDKTestConfig(PDKName.IHP_SG13G2), pex_mode=PEXMode.RC, blackbox=False)
    rows = extraction.written_netlist_rows('test_patterns', 'cap_rfcmim_w7u_l7u_over_m4_wire.gds.gz')
    capacitances: Dict[str, float] = defaultdict(float)
    for row in rows:
        nodes = {row['Net1'].split('.')[0]: row['Net1'], row['Net2'].split('.')[0]: row['Net2']}
        if row['Capacitance [fF]'] and nodes.keys() == {'PLUS', 'MINUS'}:
            capacitances[nodes['MINUS']] += float(row['Capacitance [fF]'])
    assert capacitances['MINUS.P0.Metal5'] > 0.99 * sum(capacitances.values())
    resistances = [float(row['Resistance [Ω]']) for row in rows
                   if {row['Net1'], row['Net2']} == {'MINUS', 'MINUS.P0.Metal5'} and row['Resistance [Ω]']]
    # NOTE: the CSV netlist has three decimals
    assert resistances == pytest.approx([0.088 * (4 / 3 + 0.6 / 8.2)], abs=0.5e-3)
