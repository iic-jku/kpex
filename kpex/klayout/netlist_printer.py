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
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import *

import klayout.db as kdb

from ..device_models import DeviceModels
from ..log import warning
from .parasitic_device_classes import (
    PARASITIC_CAPACITOR_CLASS_NAME,
    PARASITIC_DEVICE_CLASS_NAMES,
    PARASITIC_RESISTOR_CLASS_NAME,
)
from ..util.unit_formatter import format_spice_number, format_spice_resistance

import kpex_protobuf.kpex.tech.device_models_pb2 as device_models_pb2


class UnmappedDevicePolicy(StrEnum):
    ERROR = 'error'
    KEEP = 'keep'


@dataclass
class NetlistHeader:
    kpex_version: str
    extraction_engine: str
    tech: str
    date: datetime


class NetlistPrinter:
    def __init__(self,
                 header: NetlistHeader,
                 device_models: DeviceModels,
                 unmapped_devices: UnmappedDevicePolicy = UnmappedDevicePolicy.ERROR):
        """
        :param header: written as comments at the top of the netlist
        :param device_models: how to write the devices of the LVS netlist
                              (the parasitics KPEX added are written as they are)
        :param unmapped_devices: whether missing mappings stop export or retain KLayout's
                                 native LVS representation, without supplying simulation models
        """
        self.header = header
        self.device_models = device_models
        self.unmapped_devices = unmapped_devices

    def write(self,
              netlist: kdb.Netlist,
              output_path: str | Path):
        # NOTE: the final netlist, the netlist expanders may have removed (whitebox) devices
        unmapped_class_names: Set[str] = set()
        match self.unmapped_devices:
            case UnmappedDevicePolicy.ERROR:
                pass
            case UnmappedDevicePolicy.KEEP:
                unmapped_class_names = {
                    device.device_class().name
                    for circuit in netlist.each_circuit() for device in circuit.each_device()
                    if device.device_class().name not in self.device_models.mapping_by_lvs_device_class_name
                    and device.device_class().name not in PARASITIC_DEVICE_CLASS_NAMES
                }
            case _:
                raise NotImplementedError(f'Netlist export: unsupported unmapped-device policy {self.unmapped_devices!r}')
        # Missing mappings may be retained; an existing, invalid mapping must still fail
        # before opening the output, rather than silently falling back to a different model.
        self.device_models.check_mappings(
            netlist, ignored_device_class_names=PARASITIC_DEVICE_CLASS_NAMES | unmapped_class_names)
        if unmapped_class_names:
            warning('Keeping unmapped devices in native LVS representation: ' +
                    ', '.join(sorted(unmapped_class_names)) +
                    '. No simulation models are supplied. Provide compatible models and verify '
                    'device types, terminal order, parameters and units before simulation.')
        # NOTE: KLayout's writer owns its delegate. A pair for each netlist: kept on the printer, they would keep
        #       each other, the printer and its device models alive from C++, where gc can't see them (#940)
        spice_writer = kdb.NetlistSpiceWriter(_SpiceWriterDelegate(self, unmapped_class_names))
        spice_writer.use_net_names = True
        spice_writer.with_comments = False
        netlist.write(output_path, spice_writer)


class _SpiceWriterDelegate(kdb.NetlistSpiceWriterDelegate):
    """
    Writes the header and the devices of a netlist as its printer has them
    """

    def __init__(self,
                 printer: NetlistPrinter,
                 unmapped_class_names: Set[str]):
        """
        :param unmapped_class_names: the device classes of the netlist that keep their native LVS representation
        """
        super().__init__()
        self.printer = printer
        self.unmapped_class_names = unmapped_class_names

    # --------------------------------------------------------------------------------
    # NetlistSpiceWriterDelegate overwrites

    def write_header(self, *args, **kwargs):
        header = self.printer.header
        header_date = header.date.strftime("%Y-%m-%d %H:%M:%S")

        self.emit_line(f"*********************************************************")
        self.emit_line(f"*** NGSPICE file created by KPEX {header.kpex_version}")
        self.emit_line(f"*** -----------------------------------------------------")
        self.emit_line(f"***     Extraction Engine: {header.extraction_engine}")
        self.emit_line(f"***     Technology: {header.tech}")
        self.emit_line(f"***     Date: {header_date}")
        self.emit_line(f"*********************************************************")
        for class_name in sorted(self.unmapped_class_names):
            self.emit_line(f"* Unmapped LVS device: {class_name}")
        if self.unmapped_class_names:
            self.emit_line('* No simulation models supplied for unmapped devices. Verify device types,')
            self.emit_line('* terminal order, parameters and units before providing compatible models.')

    def write_device(self, device: kdb.Device):
        dc = device.device_class()
        if dc.name == PARASITIC_CAPACITOR_CLASS_NAME:
            c_farad = device.parameter('C')
            net1 = self.net_to_string(device.net_for_terminal(0))
            net2 = self.net_to_string(device.net_for_terminal(1))
            self.emit_line(f"C{device.name} {net1} {net2} {format_spice_number(c_farad)}")
        elif dc.name == PARASITIC_RESISTOR_CLASS_NAME:
            # NOTE: without a model name (KLayout's writer adds the device class name, which ngspice rejects)
            r_ohm = device.parameter('R')
            net1 = self.net_to_string(device.net_for_terminal(0))
            net2 = self.net_to_string(device.net_for_terminal(1))
            self.emit_line(f"R{device.name} {net1} {net2} {format_spice_resistance(r_ohm)}")
        elif dc.name in self.unmapped_class_names:
            # Native writing uses LVS class names and native SPICE parameter conventions.
            # KLayout writes custom classes as X instances instead of dropping them.
            super().write_device(device)
        else:
            device_models = self.printer.device_models
            mapping = device_models.mapping_by_lvs_device_class_name[dc.name]
            self.emit_line(mapped_device_line(
                device_models=device_models,
                device_model_mapping=mapping,
                device=device,
                device_name=self.format_name(device.expanded_name()),
                terminal_node=lambda t: self.net_to_string(device.net_for_terminal(dc.terminal_id(t))),
                model_name=self.format_name(mapping.model_name or dc.name)
            ))


def mapped_device_line(device_models: DeviceModels,
                       device_model_mapping: device_models_pb2.DeviceModelMapping,
                       device: kdb.Device,
                       device_name: str,
                       terminal_node: Callable[[str], str],
                       model_name: str) -> str:
    """
    The SPICE line of a device of the LVS netlist, as its model mapping has it,
    e.g. XM1 d g s b sg13_lv_nmos w=1e-06 l=7.2e-07,
    or R$1 a b 0.0055 of an element without model (see DeviceModelMapping.ELEMENT_WITHOUT_MODEL)

    :param device_name: as written, without the SPICE prefix of the mapping
    :param terminal_node: the node of each LVS terminal, by its name, as written
    :param model_name: as written, of a mapping with a model
    """
    items = [f"{device_model_mapping.spice_prefix}{device_name}"]
    items += [terminal_node(t) for t in device_model_mapping.terminal_names]
    match device_model_mapping.element:
        case device_models_pb2.DeviceModelMapping.ELEMENT_UNSPECIFIED:
            items.append(model_name)
            for name, value in device_models.model_parameter_values(device_model_mapping, device.parameter).items():
                items.append(f"{name}={value:.12g}")
        case device_models_pb2.DeviceModelMapping.ELEMENT_WITHOUT_MODEL:
            items.append(f"{device.parameter(device_model_mapping.value_lvs_parameter_name):.12g}")
        case element:
            raise NotImplementedError(f"Netlist export: unsupported element {element} "
                                      f"of the device model mapping of {device.device_class().name}")
    return ' '.join(items)
