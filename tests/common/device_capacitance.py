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

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import klayout.db as kdb

from kpex.klayout.extraction_geometry import (
    ExtractionGeometryRegions, export_device_layer_shapes, extraction_geometry_regions,
)
from kpex.klayout.lvsdb_extractor import KLayoutExtractionContext
from kpex.pdk_config import PDK
from kpex.rcx25.c.device_capacitance_checks import device_capacitance_gds_pairs
from kpex.rcx25.c.device_capacitance_references import DeviceCapacitanceReference
from kpex.rcx25.pex_mode import PEXMode
from kpex.tech_info import TechInfo
from kpex_protobuf.kpex.connectivity.connectivity_snapshot_pb2 import Circuit, ExtractionConnectivity
from kpex_protobuf.kpex.layout.device_layer_shapes_pb2 import DeviceLayerShapes
from tests.common.pdk_test_config import PDKName, PDKTestConfig
from tests.rcx25.rcx25_test_helpers import RCX25Extraction


REFERENCE = DeviceCapacitanceReference('$1', 'metal_cap', ('A', 'B'), 1e-15)
PDK_CONFIG = PDKTestConfig(PDKName.IHP_SG13G2)
DESIGN = 'cap_cmomf_w10u_l25u_m2_m4_m5_wire.gds.gz'


def reference_document(**changes: Any) -> Dict[str, Any]:
    item = dict(device='$1', device_class='metal_cap', terminals=['A', 'B'], capacitance='1f')
    item.update(changes)
    return dict(format_version=1, references=[item])



def write_references(path: Path, document: Dict[str, Any]) -> str:
    path.write_text(json.dumps(document), encoding='utf-8')
    return str(path)



def layout_geometry(design: str = DESIGN) -> Tuple[ExtractionGeometryRegions, kdb.Layout, kdb.Cell]:
    """
    :return: the extraction geometry of a test pattern, with its connectivity snapshot and tech info,
             the layout and its top cell, with the recognition markers of the devices
    """
    extraction = RCX25Extraction(PDK_CONFIG, PEXMode.CC, blackbox=True)
    lvsdb = extraction.read_lvsdb('test_patterns', design)
    tech = TechInfo.from_json(PDK.IHP_SG13G2.config.tech_pb_json_path, dielectric_filter=None)
    context = KLayoutExtractionContext.prepare_extraction(
        lvsdb, lvsdb.internal_top_cell().name, tech, blackbox_devices=True)
    layout = kdb.Layout()
    layout.read(PDK_CONFIG.gds_path('test_patterns', design))
    # The cell is owned by the layout, which the test must keep alive too.
    return extraction_geometry_regions(context), layout, layout.cell(context.annotated_top_cell.name)


def device_layer_shapes(geometry: ExtractionGeometryRegions, top_cell: kdb.Cell) -> DeviceLayerShapes:
    """
    :param top_cell: of the layout of the geometry, as a test may have changed its recognition markers
    :return: the shapes of the layout for the device capacitance checks, as the frontend exports them
    """
    return export_device_layer_shapes(top_cell, geometry.dbu, device_capacitance_gds_pairs(geometry.snapshot,
                                                                                           geometry.tech))


def set_device_parameter(snapshot: ExtractionConnectivity, device: Circuit.Device, name: str, value: float):
    """Set the value of a parameter of a device of the snapshot, by its name in the device's class."""
    device_class = next(c for c in snapshot.device_classes if c.id == device.device_class_id)
    names = [definition.name for definition in device_class.parameter_definitions]
    device.parameter_values[names.index(name)] = value
