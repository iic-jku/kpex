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

from dataclasses import dataclass
from functools import cached_property

import klayout.rdb as rdb
import klayout.db as kdb

from .extraction_results import *
from .c._diagnostics import CapacitanceDiagnostics
from .r._diagnostics import point_marker_box, resistance_diagnostics
from ..types import LayerName
from kpex.klayout.diagnostic_markers import add_diagnostic_categories
from kpex.klayout.output_files import write_output_file
from kpex.klayout.shapes_pb2_converter import ShapesConverter

import kpex_protobuf.kpex.layout.device_pb2 as device_pb2
import kpex_protobuf.kpex.layout.pin_pb2 as pin_pb2
import kpex_protobuf.kpex.request.pex_request_pb2 as pex_request_pb2
import kpex_protobuf.kpex.result.pex_result_pb2 as pex_result_pb2

VarShapes = kdb.Shapes | kdb.Region | List[kdb.Edge] | List[kdb.Polygon | kdb.Box]


@dataclass(frozen=True)
class ReportRequest:
    """
    The KLayout report to write of an extraction. In modes R and RC, it also has the request of the resistance
    extraction: its layers, devices and pins, and the shapes of each net
    """
    path: str
    resistances: bool  # NOTE: each node and resistor of the resistor networks, about 2 kB each in memory (#1104)
    capacitances: bool  # NOTE: each capacitance contribution with its shapes (see CapacitanceDiagnostics)

    def __post_init__(self):
        if not self.resistances and not self.capacitances:
            raise ValueError(f"Report {self.path} needs the resistances, the capacitances or both")


class ExtractionReporter:
    def __init__(self,
                 cell_name: str,
                 dbu: float):
        self.report = rdb.ReportDatabase(f"PEX {cell_name}")
        self.cell = self.report.create_cell(cell_name)
        self.dbu = dbu
        self.dbu_trans = kdb.CplxTrans(mag=dbu)
        self.category_name_counter: Dict[str, int] = defaultdict(int)
        self.shapes_converter = ShapesConverter(dbu=dbu)

    @cached_property
    def cat_common(self) -> rdb.RdbCategory:
        return self.report.create_category('Common')

    @cached_property
    def cat_pins(self) -> rdb.RdbCategory:
        return self.report.create_category("Pins")

    @cached_property
    def cat_rex_request(self) -> rdb.RdbCategory:
        return self.report.create_category("[R] Extraction Request")

    @cached_property
    def cat_rex_layers(self) -> rdb.RdbCategory:
        return self.report.create_category(self.cat_rex_request, "[R] Extraction Layers")

    @cached_property
    def cat_rex_request_devices(self) -> rdb.RdbCategory:
        return self.report.create_category(self.cat_rex_request, "Devices")

    @cached_property
    def cat_rex_request_pins(self) -> rdb.RdbCategory:
        return self.report.create_category(self.cat_rex_request, "Pins")

    @cached_property
    def cat_rex_request_network_extraction(self) -> rdb.RdbCategory:
            return self.report.create_category(self.cat_rex_request, "Network Extraction Request")

    @cached_property
    def cat_rex_result(self) -> rdb.RdbCategory:
        return self.report.create_category("[R] Extraction Result")

    @cached_property
    def cat_rex_result_networks(self) -> rdb.RdbCategory:
        return self.report.create_category(self.cat_rex_result, "Networks")

    @cached_property
    def cat_rex_nodes(self) -> rdb.RdbCategory:
        return self.report.create_category(self.cat_rex_result, "Nodes")

    @cached_property
    def cat_rex_elements(self) -> rdb.RdbCategory:
        return self.report.create_category(self.cat_rex_result, "Net Elements (Edges)")

    @cached_property
    def cat_devices(self) -> rdb.RdbCategory:
        return self.report.create_category("Devices")

    @cached_property
    def cat_vias(self) -> rdb.RdbCategory:
        return self.report.create_category("Vias")

    def save(self, path: str):
        write_output_file(self.report.save, path)

    def output_shapes(self,
                      parent_category: rdb.RdbCategory,
                      category_name: str,
                      shapes: VarShapes) -> rdb.RdbCategory:
        rdb_cat = self.report.create_category(parent_category, category_name)
        self.report.create_items(self.cell.rdb_id(),  ## TODO: if later hierarchical mode is introduced
                                 rdb_cat.rdb_id(),
                                 self.dbu_trans,
                                 shapes)
        return rdb_cat

    def output_capacitance_diagnostics(self, diagnostics: CapacitanceDiagnostics):
        """
        :param diagnostics: of the capacitance extraction, rendered as top-level categories
        """
        add_diagnostic_categories(self.report, self.cell, None, diagnostics.categories(), self.dbu)

    def output_devices(self,
                       devices: List[device_pb2.Device]):
        for d in devices:
            self.output_device(d)

    def output_device_terminals(self,
                                terminals: List[device_pb2.Device.Terminal],
                                category: rdb.RdbCategory):
        for t in terminals:
            for l2r in t.region_by_layer:
                r = self.shapes_converter.klayout_region(l2r.region)

                self.output_shapes(
                    category,
                    f"{t.name}: net {t.net_name}, layer {l2r.layer.canonical_layer_name}",
                    r
                )

    def output_device(self,
                      device: device_pb2.Device):
        cat_device = self.report.create_category(
            self.cat_rex_request_devices,
            f"{device.device_name}: {device.device_class_name}"
        )
        cat_device_params = self.report.create_category(cat_device, 'Params')
        for p in device.parameters:
            self.report.create_category(cat_device_params, f"{p.name}: {p.value}")

        cat_device_terminals = self.report.create_category(cat_device, 'Terminals')
        self.output_device_terminals(terminals=device.terminals, category=cat_device_terminals)

    def output_pins(self, pins: List[pin_pb2.Pin], category: rdb.RdbCategory):
        for p in pins:
            self.output_pb_pin(p, category)

    def output_pb_pin(self, pin: pin_pb2.Pin, category: rdb.RdbCategory):
        cat_pin = self.report.create_category(
            category,
            f"{pin.label} (net {pin.net_name} on layer {pin.layer.canonical_layer_name})"
        )
        marker_box = point_marker_box(pin.label_point)
        self.output_shapes(cat_pin, "label point",
                           [self.shapes_converter.klayout_box(marker_box)])

    def output_via(self,
                   via_name: LayerName,
                   bottom_layer: LayerName,
                   top_layer: LayerName,
                   net: str,
                   via_width: float,
                   via_spacing: float,
                   via_border: float,
                   polygon: kdb.Polygon,
                   ohm: float,
                   comment: str):
        cat_via_layers = self.report.create_category(
            self.cat_vias,
            f"{via_name} ({bottom_layer} ↔ {top_layer}) (w={via_width}, sp={via_spacing}, b={via_border})"
        )

        self.category_name_counter[cat_via_layers.path()] += 1

        self.output_shapes(
            cat_via_layers,
            f"#{self.category_name_counter[cat_via_layers.path()]} "
            f"{ohm} Ω  (net {net}) | {comment}",
            [polygon]
        )

    def output_pin(self,
                   layer_name: LayerName,
                   pin_point: kdb.Box,
                   label: kdb.Text):
        cat_pin_layer = self.report.create_category(self.cat_pins, layer_name)
        sh = kdb.Shapes()
        sh.insert(pin_point)
        self.output_shapes(cat_pin_layer, label.string, sh)

    def output_rex_layers(self, layers: pex_request_pb2.RExtractionLayers):
        layer_by_id = {c.layer.id: c.layer for c in layers.conductors}

        cat_conductors = self.report.create_category(self.cat_rex_layers, 'Conductors')
        cat_vias = self.report.create_category(self.cat_rex_layers, 'Vias')
        for c in layers.conductors:
            self.report.create_category(
                cat_conductors,
                f"{c.layer.id}: {c.layer.canonical_layer_name} (LVS {c.layer.lvs_layer_name}), "
                f"{round(c.sheet_resistance_ohm_per_square, 3)} Ω/□"
            )
        for v in layers.vias:
            bot = layer_by_id[v.bottom_conductor.id].canonical_layer_name
            top = layer_by_id[v.top_conductor.id].canonical_layer_name
            self.report.create_category(
                cat_vias,
                f"{v.layer.id}: {v.layer.canonical_layer_name} (LVS {v.layer.lvs_layer_name}, "
                f"{bot}↔︎{top}), "
                f"{round(v.resistance_ohm_um2, 3)} Ω·µm²"
            )

    def output_net_extraction_request(self, request: pex_request_pb2.RNetExtractionRequest):
        cat_req = self.report.create_category(self.cat_rex_request_network_extraction, f"Net {request.net_name}")
        cat_pins = self.report.create_category(cat_req, "Pins")
        cat_device_terminals = self.report.create_category(cat_req, "Device Terminals")
        cat_layer_regions = self.report.create_category(cat_req, "Layer Regions")
        self.output_pins(request.pins, cat_pins)
        if request.subcell_pins:
            self.output_pins(request.subcell_pins, self.report.create_category(cat_req, "Subcell Pins"))
        self.output_device_terminals(terminals=request.device_terminals, category=cat_device_terminals)
        for l2r in request.region_by_layer:
            self.output_shapes(cat_layer_regions, f"Layer {l2r.layer.canonical_layer_name}",
                               self.shapes_converter.klayout_region(l2r.region))

    def output_rex_request(self, request: pex_request_pb2.RExtractionRequest):
        self.output_rex_layers(request.layers)
        self.output_devices(request.devices)
        self.output_pins(request.pins, category=self.cat_rex_request_pins)

        for r in request.net_extraction_requests:
            self.output_net_extraction_request(r)

    def output_rex_result(self,
                          result: pex_result_pb2.RExtractionResult):
        # NOTE: no empty categories for a result without networks
        if result.networks:
            add_diagnostic_categories(self.report, self.cell, self.cat_rex_result_networks,
                                      resistance_diagnostics(result), self.dbu)
