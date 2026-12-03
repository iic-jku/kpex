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

"""The IHP metal resistors (lvsres) in the extracted netlist (#689)."""

from __future__ import annotations

from typing import *

import allure
import pytest

from kpex.pdk_config import PDK
from kpex.rcx25.pex_mode import PEXMode
from kpex.tech_info import TechInfo
from tests.common.numeric_assertions import approx
from tests.common.pdk_test_config import PDKName, PDKTestConfig
from tests.rcx25.rcx25_test_helpers import RCX25Extraction


# The layer of each metal resistor class, and the drawn length L and width W (µm) of its resistor
# in the test patterns res_lvsres_metal1_to_topmetal2 and res_lvsres_metal1_to_topmetal1
# (scripts/gen_test_patterns/ihp_sg13g2.py, LVSRES_WIRES), TopMetal1 and TopMetal2 those of #689
DRAWN_METAL_RESISTORS: Dict[str, Tuple[str, float, float]] = {
    'res_metal1': ('Metal1', 0.5, 1.0),
    'res_metal2': ('Metal2', 2.0, 1.0),
    'res_metal3': ('Metal3', 1.0, 2.0),
    'res_metal4': ('Metal4', 1.5, 0.5),
    'res_metal5': ('Metal5', 1.0, 4.0),
    'res_topmetal1': ('TopMetal1', 1.64, 4.0),
    'res_topmetal2': ('TopMetal2', 2.0, 4.0),
}


@allure.parent_suite('kpex/2.5D Extraction Tests [PDK ihp-sg13g2, ihp-sg13cmos5l]')
@allure.tag('PEX', '2.5D', 'Device Models')
@pytest.mark.parametrize('pdk, cell_name, mode, class_names', [
    # NOTE: each mode writes the netlist of other nets: of the LVS nets (CC),
    #       of the nodes of the resistance networks (R, RC), with the capacitances (RC)
    *(pytest.param(PDKName.IHP_SG13G2, 'res_lvsres_metal1_to_topmetal2', mode, sorted(DRAWN_METAL_RESISTORS),
                   id=f"ihp-sg13g2-{mode}")
      for mode in (PEXMode.CC, PEXMode.R, PEXMode.RC)),
    # NOTE: the tech info of the variant without Metal5 and TopMetal2
    pytest.param(PDKName.IHP_SG13CMOS5L, 'res_lvsres_metal1_to_topmetal1', PEXMode.RC,
                 ['res_metal1', 'res_metal2', 'res_metal3', 'res_metal4', 'res_topmetal1'],
                 id='ihp-sg13cmos5l-RC'),
])
def test_metal_resistors_are_resistors_without_model(pdk: PDKName, cell_name: str, mode: PEXMode,
                                                     class_names: List[str]):
    # The netlist export stopped on any layout with a metal resistor, whose LVS device classes had no device model
    # mapping, while --unmapped-devices keep wrote it with a model of its class name, which no PDK has (#689).
    # Its value must be the sheet resistance of the tech info times the drawn L / W, independently of
    # the LVS deck's own sheet resistances and of the L and W that LVS measures
    extraction = RCX25Extraction(pdk=PDKTestConfig(pdk), pex_mode=mode, blackbox=False)
    path_components = ('test_patterns', f"{cell_name}.gds.gz")
    lvsdb = extraction.read_lvsdb(*path_components)
    class_names_by_device_name = {d.expanded_name(): d.device_class().name
                                  for d in lvsdb.netlist().top_circuit().each_device()}
    _, spice_lines = extraction.written_netlist_lines(*path_components)

    tech = TechInfo.from_json(PDK.from_string(pdk).config.tech_pb_json_path, dielectric_filter=None)
    tokens_by_name = {line.split()[0]: line.split() for line in spice_lines if line[:1] == 'R'}
    values_by_class_name: Dict[str, float] = {}
    for device_name, class_name in class_names_by_device_name.items():
        tokens = tokens_by_name[f"R{device_name}"]
        assert len(tokens) == 4, f"no resistor of a value only: {' '.join(tokens)}"
        values_by_class_name[class_name] = float(tokens[3])
    assert sorted(values_by_class_name) == class_names

    for class_name, value in values_by_class_name.items():
        layer_name, length, width = DRAWN_METAL_RESISTORS[class_name]
        sheet_resistance = tech.layer_resistance_by_layer_name[layer_name].resistance * 1e-3  # mΩ/square → Ω
        # NOTE: within the rounding of the 12 significant digits that the netlist has
        assert value == approx(sheet_resistance * length / width, rel=1e-11), class_name
