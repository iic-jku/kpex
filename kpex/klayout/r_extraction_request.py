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

"""Prepare the resistance extraction request of the top circuit of an LVS database, or restore a saved one."""

from typing import Dict, Set

import klayout.db as kdb

from kpex.klayout.extraction_geometry import ExtractionGeometryRegions
from kpex.klayout.lvsdb_extractor import KLayoutExtractionContext
from kpex.klayout.shapes_pb2_converter import ShapesConverter
from kpex.log import info, warning
from kpex.rcx25.r._materials import RExtractionTechError, resistance_materials
from kpex.types import GDSPair, NetName
import kpex_protobuf.kpex.request.pex_request_pb2 as pex_request_pb2
from kpex_protobuf.kpex.request.pex_request_pb2 import RExtractionLayers
import kpex_protobuf.kpex.tech.tech_pb2 as tech_pb2


def prepare_layers(pex_context: KLayoutExtractionContext, layers: RExtractionLayers) -> RExtractionLayers:
    """
    Adds the conductors and vias of the layout, with their resistances from the tech info.
    Their IDs are the layer indexes of the annotated layout.
    """
    materials = resistance_materials(
        tech=pex_context.tech,
        sources=((layer.gds_pair, layer.lvs_layer_name)
                 for merged in pex_context.extracted_layers.values() for layer in merged.source_layers)
    )
    unmodeled_layers = [*pex_context.unmodeled_layers, *materials.unmodeled_layers]
    wells_without_resistance = materials.wells_without_resistance
    if wells_without_resistance:
        warning("The resistance network leaves out these wells, as the tech info has no sheet resistance "
                "for them, so the device terminals on them (e.g. the PMOS bulks) are ideally on their nets:\n" +
                '\n'.join(f"  - {well}" for well in sorted(wells_without_resistance)))

    if unmodeled_layers:
        raise RExtractionTechError(
            "The tech info can't model these layers of the layout for the resistance extraction, "
            "so their connections would be missing from the resistance network:\n" +
            '\n'.join(f"  - {layer}" for layer in unmodeled_layers)
        )

    materials.populate(layers, pex_context.annotated_layout.layer)

    # NOTE: a via joins the conductors below and above it, but the layout may have none on one side,
    #       e.g. a via without metal below, or a tech info that puts the layer below on another GDS pair
    #       (gf180mcuD before #229), so the resistance network would miss the connection there
    conductor_layer_ids = {c.layer.id for c in layers.conductors}
    vias_without_conductor: Set[str] = set()
    for via in layers.vias:
        for side, conductor in (('below', via.bottom_conductor), ('above', via.top_conductor)):
            if conductor.id in conductor_layer_ids:
                continue
            layer_info = pex_context.annotated_layout.get_info(conductor.id)
            gds_pair = (layer_info.layer, layer_info.datatype)
            layer_name = pex_context.tech.canonical_layer_name_by_gds_pair.get(gds_pair, '?')
            problem = 'has no shapes' if gds_pair not in pex_context.extracted_layers else 'is no conductor'
            vias_without_conductor.add(f"{via.layer.canonical_layer_name} (LVS {via.layer.lvs_layer_name}): "
                                       f"the layer {side} it, {layer_name} {gds_pair}, {problem}")

    if vias_without_conductor:
        raise RExtractionTechError(
            "These vias have no conductor to join on one side, "
            "so their connections would be missing from the resistance network:\n" +
            '\n'.join(f"  - {via}" for via in sorted(vias_without_conductor))
        )
    return layers


def prepare_r_extraction_request(pex_context: KLayoutExtractionContext, *,
                                 for_pex_input: bool = False) -> pex_request_pb2.RExtractionRequest:
    """
    :param for_pex_input: without the shapes and the device terminals of the nets, which a PEX input has in its
                          extraction geometry and in the devices of the request (see restored_r_extraction_request)
    """
    info(f"LVSDB: found {pex_context.top_circuit.pin_count()}pins")
    shapes_converter = ShapesConverter(dbu=pex_context.dbu)
    rex_request = pex_request_pb2.RExtractionRequest(database_unit_um=pex_context.dbu)

    prepare_layers(pex_context, rex_request.layers)

    # prepare devices
    rex_request.devices.MergeFrom(pex_context.devices_by_name.values())

    # prepare pins
    # NOTE: a label without a pin shape makes no port of its net (e.g. of a wire without devices) (#405)
    rex_request.pins.extend(pex_context.port_pins_pb2())

    net_request_by_name: Dict[NetName, pex_request_pb2.RNetExtractionRequest] = {}

    def get_or_create_net_request(net_name: str):
        v = net_request_by_name.get(net_name, None)
        if not v:
            v = rex_request.net_extraction_requests.add()
            v.net_name = net_name
            lvs_name = pex_context.klayout_net_names.get(net_name, net_name)
            if lvs_name != net_name:
                v.lvs_name = lvs_name
            net_request_by_name[net_name] = v
        return v

    for pin in rex_request.pins:
        net_request = get_or_create_net_request(pin.net_name)
        pins = net_request.pins if pex_context.pin_can_be_port(pin) else net_request.subcell_pins
        pins.add().CopyFrom(pin)

    for device in rex_request.devices:
        for terminal in device.terminals:
            net_request = get_or_create_net_request(terminal.net_name)
            if not for_pex_input:
                net_request.device_terminals.add().CopyFrom(terminal)

    tech = pex_context.tech
    layout = pex_context.annotated_layout
    conductors = {c.layer.id: c.layer for c in rex_request.layers.conductors}
    for connection in tech.tech.substrate.tap_connections:
        conductor_layer_id = layout.find_layer(*tech.gds_pair(connection.conductor_layer_name))
        tap_layer_id = layout.find_layer(*tech.gds_pair(connection.tap_lvs_layer_name))
        if conductor_layer_id not in conductors or tap_layer_id is None:
            continue  # NOTE: the layout has none
        entry = rex_request.tap_connections.add()
        entry.tap_layer.id = tap_layer_id
        entry.tap_layer.lvs_layer_name = connection.tap_lvs_layer_name
        entry.conductor.CopyFrom(conductors[conductor_layer_id])

    # NOTE: only the shapes of the layers the request declares, not those of other layers of the net,
    #       e.g. of a well without sheet resistance or of the diffusion of a tap
    declared_layer_ids = {*conductors, *(v.layer.id for v in rex_request.layers.vias),
                          *(c.tap_layer.id for c in rex_request.tap_connections)}

    netlist = pex_context.lvsdb.netlist()
    circuit = netlist.circuit_by_name(pex_context.annotated_top_cell.name)
    # https://www.klayout.de/doc-qt5/code/class_Circuit.html
    if not circuit:
        circuits = [c.name for c in netlist.each_circuit()]
        raise Exception(f"Expected circuit called {pex_context.annotated_top_cell.name} in extracted netlist, "
                        f"only available circuits are: {circuits}")
    LK = tech_pb2.ComputedLayerInfo.Kind
    for net in circuit.each_net():
        net_name = net.name or f"${net.cluster_id}"
        # NOTE: one region per GDS pair, with the shapes of all its LVS layers, as the conductor or via of the
        #       request stands for all of them (see resistance_materials): LVS layers can alias the same shapes,
        #       e.g. metal4_cap and metal4_n_cap in gf180mcuD
        for lvs_gds_pair, lyr_info in pex_context.extracted_layers.items():
            li = pex_context.tech.computed_layer_info_by_gds_pair[lvs_gds_pair]
            match li.kind:
                case LK.KIND_PIN:
                    continue  # skip
                case LK.KIND_REGULAR | LK.KIND_DEVICE_CAPACITOR | LK.KIND_DEVICE_CAPACITOR_PLATE | \
                     LK.KIND_DEVICE_RESISTOR:
                    layer_id = layout.find_layer(*lvs_gds_pair)
                    if layer_id not in declared_layer_ids:
                        continue
                    r = pex_context.shapes_of_net(lvs_gds_pair, net)
                    if not r:
                        continue
                    net_request = get_or_create_net_request(net_name)
                    if for_pex_input:
                        continue
                    l2r = net_request.region_by_layer.add()
                    l2r.layer.id = layer_id
                    l2r.layer.canonical_layer_name = pex_context.tech.canonical_layer_name_by_gds_pair[lvs_gds_pair]
                    l2r.layer.lvs_layer_name = lyr_info.source_layers[0].lvs_layer_name
                    shapes_converter.klayout_region_to_pb(r, l2r.region)
                case _:
                    raise NotImplementedError(f"Preparing the shapes of the resistance extraction request "
                                              f"for layer kind {LK.Name(li.kind)} of GDS pair {lvs_gds_pair}")

    rex_request.circuit_net_names.extend(sorted({net.name for net in pex_context.top_circuit.each_net() if net.name}))
    return rex_request


def restored_r_extraction_request(saved: pex_request_pb2.RExtractionRequest,
                                  geometry: ExtractionGeometryRegions) -> pex_request_pb2.RExtractionRequest:
    """
    :param saved: of a PEX input, whose devices and layers agree with its geometry (see PEXInputReplay.select)
    :param geometry: of the same PEX input
    :return: the request with the device terminals of its nets, from its devices, and with their shapes, from the
             geometry, in the order of prepare_r_extraction_request
    """
    tech = geometry.tech
    request = pex_request_pb2.RExtractionRequest()
    request.CopyFrom(saved)
    net_request_by_name = {net_request.net_name: net_request for net_request in request.net_extraction_requests}
    for device in request.devices:
        for terminal in device.terminals:
            net_request_by_name[terminal.net_name].device_terminals.add().CopyFrom(terminal)

    layer_id_by_gds_pair: Dict[GDSPair, int] = {
        tech.gds_pair(layer.lvs_layer_name): layer.id
        for layer in (*(conductor.layer for conductor in request.layers.conductors),
                      *(via.layer for via in request.layers.vias),
                      *(connection.tap_layer for connection in request.tap_connections))}
    shapes_converter = ShapesConverter(dbu=request.database_unit_um)
    for gds_pair, lvs_layer_names in geometry.lvs_layer_names_by_gds_pair.items():
        layer_id = layer_id_by_gds_pair.get(gds_pair, None)
        if layer_id is None or \
                tech.computed_layer_info_by_gds_pair[gds_pair].kind == tech_pb2.ComputedLayerInfo.Kind.KIND_PIN:
            continue
        shapes_by_net_name: Dict[NetName, kdb.Region] = {}
        for lvs_layer_name in lvs_layer_names:
            for net_name, shapes in geometry.shapes_by_net_name(lvs_layer_name).items():
                shapes_by_net_name.setdefault(net_name, kdb.Region()).insert(shapes)
        for net_name, shapes in shapes_by_net_name.items():
            entry = net_request_by_name[net_name].region_by_layer.add()
            entry.layer.id = layer_id
            entry.layer.canonical_layer_name = tech.canonical_layer_name_by_gds_pair[gds_pair]
            entry.layer.lvs_layer_name = lvs_layer_names[0]
            shapes_converter.klayout_region_to_pb(shapes, entry.region)
    return request
