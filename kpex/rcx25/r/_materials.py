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
Resolve the sheet and cut resistances of the selected LVS layers in layout order,
and check the layers of the resistance extraction requests that carry them
"""

from collections import defaultdict
import dataclasses
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Set, Tuple, Union

from kpex.tech_info import TechInfo
from kpex.types import CanonicalLayerName, GDSPair, LayerName, LVSLayerName
from kpex.util.number_range import NON_NEGATIVE_NUMBER, POSITIVE_MICROMETERS, POSITIVE_NUMBER
from kpex_protobuf.kpex.layout.layer_ref_pb2 import LayerRef
from kpex_protobuf.kpex.request.pex_request_pb2 import RExtractionLayers
import kpex_protobuf.kpex.tech.tech_pb2 as tech_pb2

ConductorKind = RExtractionLayers.Conductor.Kind

# The layer IDs of a request are below it. The extraction adds its own layers from it on (see ideal_layer_id)
LAYER_ID_LIMIT = 1 << 24


class RExtractionTechError(Exception):
    """The resistance extractor cannot model the requested layers or settings."""


@dataclass(frozen=True)
class _Layer:
    gds_pair: GDSPair
    canonical_layer_name: CanonicalLayerName
    lvs_layer_name: LVSLayerName


@dataclass(frozen=True)
class Conductor(_Layer):
    sheet_resistance_ohms: float  # Ω per square, zero for an ideal endpoint
    kind: ConductorKind


@dataclass(frozen=True)
class Via(_Layer):
    bottom: GDSPair
    top: GDSPair
    resistance_ohm_um2: float  # resistance of a contact or via cut times its area


@dataclass
class ResistanceMaterials:
    layers: List[Union[Conductor, Via]]
    unmodeled_layers: List[str]
    wells_without_resistance: Set[str]

    def populate(self, layers: RExtractionLayers, layer_id: Callable[[int, int], int]):
        """
        Adds one conductor or via per GDS pair, which stands for all LVS layers on it:
        KLayout joins each cut once per via of its layer, in parallel (#930)

        :param layer_id: the ID of the layer of a GDS pair, which looking it up can allocate
        """
        def model(layer: Union[Conductor, Via]) -> Union[Conductor, Via]:
            return dataclasses.replace(layer, canonical_layer_name='', lvs_layer_name='')

        first_by_id: Dict[int, Union[Conductor, Via]] = {}
        # Visit the cut before either of its conductors, which keeps the order of allocation.
        for layer in self.layers:
            identifier = layer_id(*layer.gds_pair)
            first = first_by_id.setdefault(identifier, layer)
            if first is not layer:
                if model(first) != model(layer):
                    raise RExtractionTechError(
                        f"{layer.canonical_layer_name} (LVS {layer.lvs_layer_name}): its resistance model differs "
                        f"from the one of LVS layer {first.lvs_layer_name}, on the same GDS pair {layer.gds_pair}, "
                        f"but the resistance extraction has one per GDS pair")
                continue
            match layer:
                case Conductor():
                    entry = layers.conductors.add(kind=layer.kind,
                                                  sheet_resistance_ohm_per_square=layer.sheet_resistance_ohms)
                case Via():
                    entry = layers.vias.add(resistance_ohm_um2=layer.resistance_ohm_um2)
                    entry.bottom_conductor.id = layer_id(*layer.bottom)
                    entry.top_conductor.id = layer_id(*layer.top)
                case _:
                    raise NotImplementedError(f"Preparing the resistance extraction layers for {layer!r}")
            entry.layer.id = identifier
            entry.layer.canonical_layer_name = layer.canonical_layer_name
            entry.layer.lvs_layer_name = layer.lvs_layer_name


def check_layers(layers: RExtractionLayers):
    """
    Checks the conductors and vias of a request, from whichever producer, before an extraction uses them
    """
    kinds = [kind for kind in ConductorKind.values() if kind != ConductorKind.KIND_UNSPECIFIED]
    layer_ids: Set[int] = set()

    def description(kind: str, layer: LayerRef) -> str:
        return f"{kind} layer {layer.id} ({layer.canonical_layer_name or '?'})"

    def check_id(text: str, layer_id: int):
        if layer_id in layer_ids:
            raise RExtractionTechError(f"{text}: the layer ID repeats")
        if layer_id >= LAYER_ID_LIMIT:
            raise RExtractionTechError(f"{text}: the layer ID must be below {LAYER_ID_LIMIT}")
        layer_ids.add(layer_id)

    # NOTE: an absent layer reference reads as layer 0, which can be a layer of the request
    for index, conductor in enumerate(layers.conductors):
        if not conductor.HasField('layer'):
            raise RExtractionTechError(f"conductor {index}: no layer")
        text = description('conductor', conductor.layer)
        check_id(text, conductor.layer.id)
        if conductor.kind not in kinds:
            raise RExtractionTechError(f"{text}: unsupported kind {conductor.kind}, supported: " +
                                       ', '.join(ConductorKind.Name(kind) for kind in kinds))
        resistance = conductor.sheet_resistance_ohm_per_square
        if resistance not in NON_NEGATIVE_NUMBER:
            raise RExtractionTechError(f"{text}: sheet resistance "
                                       f"{NON_NEGATIVE_NUMBER.error_message(f'{resistance} Ω per square')}")
        if conductor.kind == ConductorKind.KIND_IMPLANT and resistance != 0:
            raise RExtractionTechError(f"{text}: an implant has no sheet resistance, got {resistance} Ω per square")
    conductor_ids = set(layer_ids)
    for index, via in enumerate(layers.vias):
        if not via.HasField('layer'):
            raise RExtractionTechError(f"via {index}: no layer")
        text = description('via', via.layer)
        check_id(text, via.layer.id)
        if via.resistance_ohm_um2 not in NON_NEGATIVE_NUMBER:
            raise RExtractionTechError(f"{text}: resistance times cut area "
                                       f"{NON_NEGATIVE_NUMBER.error_message(f'{via.resistance_ohm_um2} Ω·µm²')}")
        for side, field in (('below', 'bottom_conductor'), ('above', 'top_conductor')):
            if not via.HasField(field):
                raise RExtractionTechError(f"{text}: no layer {side} it")
            conductor = getattr(via, field)
            if conductor.id not in conductor_ids:
                raise RExtractionTechError(f"{text}: the layer {side} it, {conductor.id}, is no conductor")
        if via.bottom_conductor.id == via.top_conductor.id:
            raise RExtractionTechError(f"{text}: the layers below and above it are the same, {via.top_conductor.id}")


def _endpoint(tech: TechInfo, description: str, side: str, name: LayerName) -> GDSPair:
    pair = tech.gds_pair(name)
    if pair is None:
        raise RExtractionTechError(f"{description}: no GDS layer for the conductor {side} it, {name!r}")
    return pair


def _resistance(description: str, milliohms: float, convert: Callable[[], float],
                width: Optional[float] = None) -> float:
    if width is not None and width not in POSITIVE_MICROMETERS:
        raise RExtractionTechError(f"{description}: cut width {POSITIVE_MICROMETERS.error_message(str(width))}")
    if milliohms not in NON_NEGATIVE_NUMBER:
        raise RExtractionTechError(f"{description}: resistance {NON_NEGATIVE_NUMBER.error_message(str(milliohms))}")
    # Only an explicitly ideal material can give a zero. Keep the existing conversion order for real sheets and cuts.
    if milliohms == 0:
        return 0.0
    problem = f"{description}: positive resistance is not representable in {'Ω per square' if width is None else 'Ω·µm²'}"
    try:
        value = convert()
    except OverflowError as exc:
        raise RExtractionTechError(problem) from exc
    if value not in POSITIVE_NUMBER:
        raise RExtractionTechError(problem)
    return value


def resistance_materials(tech: TechInfo,
                         sources: Iterable[Tuple[GDSPair, LVSLayerName]]) -> ResistanceMaterials:
    """Keep the original order, including multiple LVS layers sharing the same GDS pair."""
    layers: List[Union[Conductor, Via]] = []
    LP = tech_pb2.LayerInfo.Purpose
    LK = tech_pb2.ComputedLayerInfo.Kind

    # NOTE: a layer that can't be modeled is not part of the resistance network,
    #       e.g. a via that joins nothing, which splits the networks of its nets.
    #       This is never intended, so it's an error rather than a warning (#217).
    #       It includes the LVS layers the tech info has no layer for (e.g. a via with another name)
    unmodeled_layers: List[str] = []

    # NOTE: the resistance extraction works on the layer of a GDS pair, with the shapes of all its LVS layers,
    #       so one model covers them all, including a via within a capacitor on the GDS pair of a regular via
    unmodeled_layers_by_gds_pair: Dict[GDSPair, List[str]] = defaultdict(list)

    substrate_gds_pairs = {tech.gds_pair_for_computed_layer_name[name]
                           for name in tech.tech.substrate.lvs_layer_names
                           if name in tech.gds_pair_for_computed_layer_name}
    wells_without_resistance: Set[str] = set()

    for gds_pair, lvs_layer_name in sources:
        computed_layer_info = tech.computed_layer_info_by_name.get(lvs_layer_name, None)
        if computed_layer_info is None:
            unmodeled_layers_by_gds_pair[gds_pair].append(f"LVS {lvs_layer_name} {gds_pair}: "
                                                          f"no computed layer info")
            continue

        # Device modeling already selected the layers. Ignore pin and label annotations.
        if computed_layer_info.kind in (LK.KIND_PIN, LK.KIND_LABEL):
            continue

        canonical_layer_name = tech.canonical_layer_name_by_gds_pair[gds_pair]
        layer_description = f"{canonical_layer_name} (LVS {lvs_layer_name})"
        match computed_layer_info.layer_info.purpose:
            case LP.PURPOSE_NWELL | LP.PURPOSE_PWELL:
                # A well conducts between tap contacts and device terminals. The ideal bulk substrate
                # can share a GDS pair with a well. It is not a sheet, so its terminals stay on their net.
                if gds_pair in substrate_gds_pairs:
                    continue

                layer_resistance = tech.layer_resistance_by_layer_name.get(canonical_layer_name, None)
                if layer_resistance is None:
                    wells_without_resistance.add(layer_description)
                    continue

                milliohms = layer_resistance.resistance
                resistance = _resistance(layer_description, milliohms, lambda: tech.milliohm_to_ohm(milliohms))
                layers.append(Conductor(gds_pair, canonical_layer_name, lvs_layer_name, sheet_resistance_ohms=resistance,
                                        kind=ConductorKind.KIND_WELL))

            case LP.PURPOSE_DNWELL:
                # No via joins the deep well to the well over it. Its terminals stay on their net (#292).
                continue

            case LP.PURPOSE_NTAP | LP.PURPOSE_PTAP:
                # The contact lands on the well below the tap, neglecting the tap's own resistance.
                continue

            case LP.PURPOSE_N_IMPLANT | LP.PURPOSE_P_IMPLANT:
                # Implants only locate device terminals and have no resistive wires.
                layers.append(Conductor(gds_pair, canonical_layer_name, lvs_layer_name,
                                        sheet_resistance_ohms=0.0, kind=ConductorKind.KIND_IMPLANT))

            case LP.PURPOSE_METAL | LP.PURPOSE_MIM_CAP:
                # NOTE: the top plate of a MIM cap is a thin metal, which the white-box extraction keeps
                #       (the MIM cap layers are no part of the extraction in the black-box mode)
                layer_resistance = tech.layer_resistance_by_layer_name.get(canonical_layer_name, None)
                if layer_resistance is None:
                    unmodeled_layers_by_gds_pair[gds_pair].append(f"{layer_description}: no sheet resistance")
                    continue

                milliohms = layer_resistance.resistance
                resistance = _resistance(layer_description, milliohms, lambda: tech.milliohm_to_ohm(milliohms))
                kind = ConductorKind.KIND_SUBSTRATE \
                    if canonical_layer_name == tech.internal_substrate_layer_name else ConductorKind.KIND_WIRE
                layers.append(Conductor(gds_pair, canonical_layer_name, lvs_layer_name, sheet_resistance_ohms=resistance,
                                        kind=kind))

            case LP.PURPOSE_CONTACT:
                contact = tech.contact_by_contact_lvs_layer_name.get(lvs_layer_name, None)
                if contact is None:
                    unmodeled_layers_by_gds_pair[gds_pair].append(f"{layer_description}: no contact")
                    continue

                bottom = _endpoint(tech, layer_description, 'below', contact.layer_below)
                top = _endpoint(tech, layer_description, 'above', contact.metal_above)
                contact_resistance = tech.contact_resistance_by_device_layer_name.get(contact.layer_below)
                if contact_resistance is None:
                    unmodeled_layers_by_gds_pair[gds_pair].append(
                        f"{layer_description}: no contact resistance for {contact.layer_below}")
                    continue

                resistance = _resistance(
                    layer_description, contact_resistance.resistance,
                    lambda: tech.milliohm_per_cut_to_ohm_um2_for_contact(contact, contact_resistance), contact.width)
                layers.append(Via(gds_pair, canonical_layer_name, lvs_layer_name, bottom, top, resistance))

            case LP.PURPOSE_VIA:
                via_resistance = tech.via_resistance_by_layer_name.get(canonical_layer_name, None)
                if via_resistance is None:
                    unmodeled_layers_by_gds_pair[gds_pair].append(f"{layer_description}: no via resistance")
                    continue
                # NOTE: the via of the process stack on the GDS pair, if it has none named after the LVS layer
                #       (e.g. the vias of a device, which the LVS deck has apart from the others)
                via_name = tech.process_layer_name_by_lvs_layer_name.get(lvs_layer_name, lvs_layer_name)
                bot_top = tech.bottom_and_top_layer_name_by_via_computed_layer_name.get(via_name, None)
                if bot_top is None:
                    unmodeled_layers_by_gds_pair[gds_pair].append(f"{layer_description}: no bottom/top layers")
                    continue
                bottom = _endpoint(tech, layer_description, 'below', bot_top[0])
                top = _endpoint(tech, layer_description, 'above', bot_top[1])
                contact = tech.contact_by_contact_lvs_layer_name[via_name]
                resistance = _resistance(
                    layer_description, via_resistance.resistance,
                    lambda: tech.milliohm_per_cut_to_ohm_um2_for_via(contact, via_resistance), contact.width)
                layers.append(Via(gds_pair, canonical_layer_name, lvs_layer_name, bottom, top, resistance))

            case _:
                unmodeled_layers_by_gds_pair[gds_pair].append(
                    f"{layer_description}: unhandled layer purpose {LP.Name(computed_layer_info.layer_info.purpose)}")

    modeled_gds_pairs = {layer.gds_pair for layer in layers}
    for gds_pair, descriptions in unmodeled_layers_by_gds_pair.items():
        if gds_pair not in modeled_gds_pairs:
            unmodeled_layers.extend(descriptions)

    return ResistanceMaterials(layers, unmodeled_layers, wells_without_resistance)
