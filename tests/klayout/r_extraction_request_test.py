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

from typing import Dict, List, Tuple

import allure
import pytest

from kpex.klayout.r_extraction_request import prepare_r_extraction_request
from kpex.rcx25.r.r_extraction_request import check_request
from tests.common.pdk_test_config import PDKName
from tests.klayout.lvsdb_extractor_test import pattern_context


@allure.parent_suite("Unit Tests")
@allure.tag("R", "LVSDB")
@pytest.mark.parametrize('pdk_name,cell_name,tap_connections', [
    (PDKName.SKY130A, 'nfet_li1_redux_orientations', [('licon_ptap_con', 'li_con')]),
    (PDKName.IHP_SG13G2, 'cut_abutting_std_cells', [('cont_ptap_con', 'metal1_n_mom'), ('cont_ntap_con', 'metal1_n_mom'),
                                                    ('ptap', 'nsd_fet'), ('ntap', 'psd_fet')]),
    # NOTE: without Metal1 and the implants, the tap connections of the tech info join no conductor
    (PDKName.IHP_SG13G2, 'labels_in_child_cells', []),
])
def test_request_has_the_tap_connections_of_its_conductors(pdk_name: PDKName, cell_name: str,
                                                           tap_connections: List[Tuple[str, str]]):
    context, _ = pattern_context(pdk_name, cell_name)
    request = prepare_r_extraction_request(context)
    check_request(request)
    assert request.database_unit_um == context.dbu
    conductors = {c.layer.id: c.layer for c in request.layers.conductors}
    assert [(c.tap_layer.lvs_layer_name, conductors[c.conductor.id].lvs_layer_name)
            for c in request.tap_connections] == tap_connections
    assert all(c.conductor == conductors[c.conductor.id] for c in request.tap_connections)


@allure.parent_suite("Unit Tests")
@allure.tag("R", "LVSDB", "Pins")
@pytest.mark.parametrize('pdk_name,cell_name,pins', [
    # NOTE: with top labels, the labels in subcells name only the ports of the models within exclusion markers
    (PDKName.IHP_SG13G2, 'internal_child_labels',
     {'outer': ('', ['outer'], []), '$1.inner': ('', [], ['inner']), '$2.inner': ('', [], ['inner'])}),
    # NOTE: without top labels, all labels can be ports. KPEX names the nets after the labels in subcells,
    #       whose names in the LVS netlist decide the ports (#404)
    (PDKName.IHP_SG13G2, 'labels_in_child_cells', {'a,b': ('$2', ['a', 'b'], [])}),
])
def test_request_has_the_port_labels_and_lvs_names(pdk_name: PDKName, cell_name: str,
                                                          pins: Dict[str, Tuple[str, List[str], List[str]]]):
    context, _ = pattern_context(pdk_name, cell_name, port_labels='auto')
    request = prepare_r_extraction_request(context)
    assert {net.net_name: (net.lvs_name, sorted(p.label for p in net.pins), [p.label for p in net.subcell_pins])
            for net in request.net_extraction_requests if net.pins or net.subcell_pins} == pins
    assert list(request.circuit_net_names) == sorted(net.name for net in context.top_circuit.each_net())
