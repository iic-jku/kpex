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
Resistance extraction requests built from shapes, and the KLayout solver, for the tests of the extraction
and its solvers without an LVS database
"""

from typing import Collection, Mapping, Optional, Sequence, Tuple, Union

import klayout.db as kdb

from kpex.klayout._resistance_tech import KLayoutResistanceOptions
from kpex.klayout.rex_core import KLayoutResistanceSolver
from kpex.klayout.shapes_pb2_converter import ShapesConverter
from kpex_protobuf.kpex.klayout.r_extractor_tech_pb2 import RExtractorTech
from kpex_protobuf.kpex.layout.device_pb2 import Device
from kpex_protobuf.kpex.request.pex_request_pb2 import RExtractionLayers, RExtractionRequest, RNetExtractionRequest

# NOTE: the layer ID, the x and y coordinates in database units and the label
PinSpecification = Tuple[int, int, int, str]

# NOTE: the layer ID, the shape and the name of a terminal of device 1
TerminalSpecification = Tuple[int, Union[kdb.Box, kdb.Polygon], str]


def resistance_layers(sheet_resistances: Sequence[float],
                      vias: Sequence[Tuple[int, int, float]] = ()) -> RExtractionLayers:
    """
    :param sheet_resistances: of the wires on the layers 0, 1, …, in Ω per square, named metal0, metal1, …
    :param vias: the bottom and the top wire, and the resistance in Ω·µm², of the vias on the layers after the wires
    """
    layers = RExtractionLayers()
    for layer_id, sheet_resistance in enumerate(sheet_resistances):
        conductor = layers.conductors.add(kind=RExtractionLayers.Conductor.KIND_WIRE,
                                          sheet_resistance_ohm_per_square=sheet_resistance)
        conductor.layer.id = layer_id
        conductor.layer.canonical_layer_name = f'metal{layer_id}'
    for layer_id, (bottom, top, resistance) in enumerate(vias, start=len(sheet_resistances)):
        via = layers.vias.add(resistance_ohm_um2=resistance)
        via.layer.id = layer_id
        via.layer.canonical_layer_name = f'via{layer_id}'
        via.bottom_conductor.id = bottom
        via.top_conductor.id = top
    return layers


def add_net(request: RExtractionRequest,
            regions: Mapping[int, kdb.Region],
            pins: Sequence[PinSpecification] = (),
            terminals: Sequence[TerminalSpecification] = (),
            net_name: Optional[str] = None,
            mosfet_gates: Collection[str] = (),
            mim_capacitor_plates: Collection[str] = ()) -> RNetExtractionRequest:
    """
    :param net_name: by default the labels of the pins, as LVS names a net of several labels, so all are pins
    :param mosfet_gates: the names of the terminals that are MOSFET gates
    :param mim_capacitor_plates: those that are plates of MIM capacitors, the others are of no particular kind
    """
    shapes_converter = ShapesConverter(dbu=request.database_unit_um)
    if net_name is None:
        net_name = ','.join(pin[3] for pin in pins)
    net = request.net_extraction_requests.add(net_name=net_name)
    for layer_id, region in regions.items():
        entry = net.region_by_layer.add()
        entry.layer.id = layer_id
        shapes_converter.klayout_region_to_pb(region, entry.region)
    for layer_id, x, y, label in pins:
        pin = net.pins.add(label=label, net_name=net.net_name)
        pin.layer.id = layer_id
        pin.label_point.x = x
        pin.label_point.y = y
    for terminal_id, (layer_id, shape, name) in enumerate(terminals):
        terminal = net.device_terminals.add(device_id=1, terminal_id=terminal_id, name=name, net_name=net.net_name)
        if name in mosfet_gates:
            terminal.kind = Device.Terminal.KIND_MOSFET_GATE
        elif name in mim_capacitor_plates:
            terminal.kind = Device.Terminal.KIND_MIM_CAPACITOR_PLATE
        entry = terminal.region_by_layer.add()
        entry.layer.id = layer_id
        shapes_converter.klayout_region_to_pb(kdb.Region(shape), entry.region)
    return net


def klayout_solver(algorithm: RExtractorTech.Algorithm, skip_simplify: bool = True) -> KLayoutResistanceSolver:
    """
    :param algorithm: for the wires and the substrate
    """
    return KLayoutResistanceSolver(KLayoutResistanceOptions(substrate_algorithm=algorithm, wire_algorithm=algorithm,
                                                            delaunay_b=0.5, delaunay_amax=0.0, via_merge_distance=0.0,
                                                            skip_simplify=skip_simplify))
