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
Checks of a resistance extraction request (`kpex.request.RExtractionRequest`) from whichever producer,
e.g. read from a saved PEX input. They need no KLayout bindings
"""

from typing import Set

from kpex.rcx25.r._materials import LAYER_ID_LIMIT, RExtractionTechError, check_layers
from kpex.util.number_range import POSITIVE_NUMBER
from kpex_protobuf.kpex.layout.device_pb2 import Device
from kpex_protobuf.kpex.request.pex_request_pb2 import RExtractionRequest


def check_request(request: RExtractionRequest):
    """
    Checks a resistance extraction request before an extraction uses it

    :raises RExtractionTechError: where the request violates its contract
    """
    if request.database_unit_um not in POSITIVE_NUMBER:
        raise RExtractionTechError(
            f"database unit {POSITIVE_NUMBER.error_message(f'{request.database_unit_um} µm')}")
    check_layers(request.layers)
    conductor_ids = {c.layer.id for c in request.layers.conductors}
    layer_ids = conductor_ids | {v.layer.id for v in request.layers.vias}
    # NOTE: an absent layer reference reads as layer 0. Such a tap layer, or one that is a conductor,
    #       would join each shape of the conductor to the substrate (see RExtractor.substrate_joined_node_ids)
    for index, connection in enumerate(request.tap_connections):
        if not connection.HasField('tap_layer'):
            raise RExtractionTechError(f"tap connection {index}: no tap layer")
        tap_layer = connection.tap_layer
        text = f"tap connection of layer {tap_layer.id} ({tap_layer.lvs_layer_name or '?'})"
        if tap_layer.id in layer_ids:
            raise RExtractionTechError(f"{text}: the tap layer is a conductor or via of the request")
        if tap_layer.id >= LAYER_ID_LIMIT:
            raise RExtractionTechError(f"{text}: the layer ID must be below {LAYER_ID_LIMIT}")
        if not connection.HasField('conductor'):
            raise RExtractionTechError(f"{text}: no conductor")
        if connection.conductor.id not in conductor_ids:
            raise RExtractionTechError(f"{text}: its layer {connection.conductor.id} is no conductor")
    declared_layer_ids = layer_ids | {c.tap_layer.id for c in request.tap_connections}
    for net in request.net_extraction_requests:
        # NOTE: one region per layer, with all shapes of the net on it, as the extraction takes one per layer
        layer_ids_with_shapes: Set[int] = set()
        for l2r in net.region_by_layer:
            if not l2r.HasField('layer'):
                raise RExtractionTechError(f"net '{net.net_name}': shapes without a layer")
            text = f"net '{net.net_name}': shapes on layer {l2r.layer.id} ({l2r.layer.lvs_layer_name or '?'})"
            if l2r.layer.id not in declared_layer_ids:
                raise RExtractionTechError(f"{text}, which is no conductor, via or tap layer of the request")
            if l2r.layer.id in layer_ids_with_shapes:
                raise RExtractionTechError(f"{text}, in a second region of the layer")
            layer_ids_with_shapes.add(l2r.layer.id)

    # NOTE: the extraction puts the ideal copies of the layers from the limit on (see RExtractor.add_ideal_layers),
    #       so a pin or the region of a device terminal there would be on one of them. Each copy counts, those of the
    #       nets, which the extraction takes, and those of the request
    pins = [*request.pins,
            *(pin for net in request.net_extraction_requests for pin in (*net.pins, *net.subcell_pins))]
    for pin in pins:
        if pin.layer.id >= LAYER_ID_LIMIT:
            raise RExtractionTechError(f"pin '{pin.label}' of net '{pin.net_name}': "
                                       f"the layer ID must be below {LAYER_ID_LIMIT}")
    terminals = [*(terminal for device in request.devices for terminal in device.terminals),
                 *(terminal for net in request.net_extraction_requests for terminal in net.device_terminals)]
    kinds = (Device.Terminal.KIND_UNSPECIFIED, Device.Terminal.KIND_MOSFET_GATE,
             Device.Terminal.KIND_MIM_CAPACITOR_PLATE)
    for terminal in terminals:
        text = f"terminal '{terminal.name}' of device {terminal.device_id}"
        if terminal.kind not in kinds:
            raise RExtractionTechError(f"{text}: unsupported kind {terminal.kind}, supported: " +
                                       ', '.join(Device.Terminal.Kind.Name(kind) for kind in kinds))
        for entry in terminal.region_by_layer:
            if entry.layer.id >= LAYER_ID_LIMIT:
                raise RExtractionTechError(f"{text}: the layer ID must be below {LAYER_ID_LIMIT}")
