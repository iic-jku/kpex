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
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import cached_property, partial
import re
import tempfile
from typing import *

from rich.pretty import pprint

import klayout.db as kdb

from ..log import (
    console,
    debug,
    info,
    warning,
    error,
    rule
)

from .shapes_pb2_converter import ShapesConverter
from .strings import cell_name, text_string

from ..netlist._names import unique_name
from ..netlist.spice_netlist import SpiceNetlist
from ..schematic_names import SchematicNameError, SchematicNames, match_schematic_names, schematic_port_names
from ..tech_info import TechInfo
from ..types import DEVICE_CAPACITOR_PLATE_PROPERTY, GDSPair, Label, LayerName, LVSLayerName, NetName
from ..util.stdio import is_utf8, printable
import kpex_protobuf.kpex.geometry.shapes_pb2 as shapes_pb2
import kpex_protobuf.kpex.layout.device_pb2 as device_pb2
import kpex_protobuf.kpex.layout.pin_pb2 as pin_pb2
import kpex_protobuf.kpex.layout.location_pb2 as location_pb2
import kpex_protobuf.kpex.tech.tech_pb2 as tech_pb2


LayerIndexMap = Dict[int, int]  # maps layer indexes of LVSDB to annotated_layout
LVSDBRegions = Dict[int, kdb.Region]  # maps layer index of annotated_layout to LVSDB region
PortLabelKey = Tuple[int, int, int, Label]  # annotated layer ID, x, y, label, in extraction DBU
LabelText = Tuple[GDSPair, int, int, Label]  # layer, x, y, label of a text, in extraction DBU


def pin_label_key(pin: pin_pb2.Pin) -> PortLabelKey:
    return pin.layer.id, pin.label_point.x, pin.label_point.y, pin.label
PORT_LABEL_MODES = ('auto', 'top')


class LVSDBError(Exception):
    """
    The LVS database lacks what the extraction depends on.
    """
    pass


def label_names_net(label: Label, net_name: NetName) -> bool:
    """
    :return: whether KLayout named the net after the label, regardless of case, as SPICE reads names:
             A of A,B (a net of several labels), vss of vss$1 (islands of one name),
             VDD of $1.VDD (a net within a subcircuit, which keeps that name where the label isn't unique,
             see KLayoutExtractionContext.name_nets_after_subcell_labels)
    """
    label = label.casefold()
    for name in net_name.casefold().split(','):
        for candidate in (name, re.sub(r'\$\d+$', '', name)):
            if candidate == label or candidate.endswith(f".{label}"):
                return True
    return False


def labels_of_texts(texts_by_net_name: Mapping[NetName, Set[LabelText]],
                    selection: Optional[Set[LabelText]] = None) -> Dict[NetName, Set[Label]]:
    """
    :param texts_by_net_name: the texts on each net (see KLayoutExtractionContext.label_texts_of_nets)
    :param selection: only these texts, if given (e.g. those of the top cell, see top_cell_texts)
    :return: the labels on each net with any
    """
    labels_by_net_name: Dict[NetName, Set[Label]] = {}
    for net_name, texts in texts_by_net_name.items():
        labels = {text[-1] for text in texts if selection is None or text in selection}
        if labels:
            labels_by_net_name[net_name] = labels
    return labels_by_net_name


def top_cell_texts(source_top_cell: kdb.Cell, dbu: float) -> Set[LabelText]:
    """
    The texts of the top cell itself of the original layout, with their layers, in the DBU of the extraction,
    which the LVS database has flattened with those of its subcells (see label_texts_of_nets)
    """
    layout = source_top_cell.layout()
    scale = kdb.ICplxTrans(layout.dbu / dbu)
    texts: Set[LabelText] = set()
    for layer_index in layout.layer_indexes():
        info = layout.get_info(layer_index)
        for shape in source_top_cell.shapes(layer_index).each(kdb.Shapes.STexts):
            point = scale * shape.text.position()
            texts.add(((info.layer, info.datatype), point.x, point.y, text_string(shape)))
    return texts


def labels_not_utf8(top_cell: kdb.Cell, layer_index: int) -> Iterator[Tuple[Label, kdb.Point, kdb.Cell, kdb.Point]]:
    """
    :return: each label of the layer in the hierarchy of the cell that isn't UTF-8 (see kpex.klayout.strings),
             with its position there, and the cell that has it, with its position in that one
    """
    texts = top_cell.begin_shapes_rec(layer_index)
    texts.shape_flags = kdb.Shapes.STexts
    while not texts.at_end():
        label = text_string(texts.shape())
        if not is_utf8(label):
            position = texts.shape().text.position()
            yield label, texts.trans() * position, texts.cell(), position
        texts.next()


def check_labels_are_utf8(lvsdb: kdb.LayoutToNetlist, source_top_cell: Optional[kdb.Cell]):
    """
    Checks the labels that can name nets and ports, as neither KLayout's Python strings nor protobuf messages
    take names that aren't UTF-8

    :param lvsdb: as read from its file, which only has the labels on nets, so neither one on a layer that
                  the LVS script doesn't read, nor one beside the metal, which only LVS tells.
                  One extracted in memory still has the latter, so only one without labels can be passed
                  (e.g. of KLayoutExtractionContext.from_isolated_plates)
    :param source_top_cell: of the original layout, if there is one, which has the cells of the labels,
                            as the LVS database has flattened them
    :raises LVSDBError: if there are any, with the layer, position and cell of each
    """
    layout, top_cell = lvsdb.internal_layout(), lvsdb.internal_top_cell()
    source_layout = source_top_cell.layout() if source_top_cell is not None else None
    unknown_cell = f"{printable(cell_name(top_cell))} or one below it"
    # NOTE: by label, layer and cell, as each instance of the cell has the label
    positions: Dict[Tuple[str, str, str], Set[Tuple[float, float]]] = defaultdict(set)
    for layer_index in lvsdb.layer_indexes():
        labels = [(label, point) for label, point, _, _ in labels_not_utf8(top_cell, layer_index)]
        if not labels:
            continue
        layer = layout.get_info(layer_index)
        # NOTE: several, if cells have the same label at the same position in the top cell
        sources: Dict[Tuple[Label, kdb.Point], Set[Tuple[str, kdb.DPoint]]] = defaultdict(set)
        source_layer_index = source_layout.find_layer(layer) if source_layout is not None else None
        if source_layer_index is not None:
            scale = kdb.ICplxTrans(source_layout.dbu / layout.dbu)
            for label, point, cell, position in labels_not_utf8(source_top_cell, source_layer_index):
                sources[label, scale * point].add((printable(cell_name(cell)), position.to_dtype(source_layout.dbu)))
        layer_name = str(layer) or lvsdb.layer_name(layer_index)
        for label, point in labels:
            for cell, position in sources.get((label, point), {(unknown_cell, point.to_dtype(layout.dbu))}):
                positions[printable(label), layer_name, cell].add((position.x, position.y))
    if positions:
        lines: List[str] = []
        for (label, layer, cell), points in sorted(positions.items()):
            x, y = min(points)
            more = {1: "", 2: " and 1 more position"}.get(len(points), f" and {len(points) - 1} more positions")
            lines.append(f"  - '{label}' on layer {layer} at {x:.12g},{y:.12g} µm{more} in the cell {cell}")
        raise LVSDBError("Labels on nets have to be UTF-8, but these aren't:\n" + '\n'.join(lines))


def net_named_by_label(net_name: NetName, labels_by_net_name: Mapping[NetName, Set[Label]]) -> bool:
    """
    :param labels_by_net_name: the labels on each net (see labels_of_texts), for the substrate those that can name it
                               (see substrate_labels_by_net_name)
    :return: whether KLayout named the net after a label on it (see label_names_net), i.e. one in the top cell for
             the substrate, rather than one in a subcell (e.g. VNB of each standard cell), whatever its name.
             The substrate has the name of the LVS script (e.g. sky130_gnd) either way, so for a label of that name,
             only the given labels tell them apart
    """
    return any(label_names_net(label, net_name) for label in labels_by_net_name.get(net_name, ()))


def substrate_labels_by_net_name(labels_by_net_name: Mapping[NetName, Set[Label]],
                                 top_cell_labels_by_net_name: Optional[Mapping[NetName, Set[Label]]]) \
        -> Mapping[NetName, Set[Label]]:
    """
    The labels that can name the substrate net (see net_named_by_label): those in the top cell of the original layout,
    else those of the whole hierarchy, as the LVS database has flattened them, as for the ports (see
    KLayoutExtractionContext.select_port_labels), so also one in a subcell with the name of the LVS script
    (e.g. sky130_gnd)

    :param labels_by_net_name: the labels on each net, of the whole hierarchy (see labels_of_texts)
    :param top_cell_labels_by_net_name: those in the top cell, None without the original layout (see top_cell_texts)
    """
    return labels_by_net_name if top_cell_labels_by_net_name is None else top_cell_labels_by_net_name


def subcell_label_name(net_name: NetName, labels: Collection[Label]) -> Optional[NetName]:
    """
    The name of the labels in subcells on a net of their parent, which KLayout named the net after,
    with the path of the subcircuit, as it flattens it (e.g. $1.D of the label D in the subcircuit $1, #330),
    or left unnamed, where the parent joins the net, whose empty name the flattening keeps (e.g. $I1)

    NOTE: like label_names_net, regardless of case and of a number that makes the name unique (e.g. $1.D$1),
          and of several labels, as KLayout names a net after all of them (e.g. A,B of $1.A,B or $1.A,$2.B),
          after each name once (e.g. VDD of the labels VDD of abutting cells)

    :param labels: the labels on the net
    :return: the name of the labels (e.g. D), None if the net has no such name,
             also if labels of its own circuit name it (e.g. bus.0, or $1)
    """
    folded_labels = {label.casefold() for label in labels}

    # NOTE: the name KLayout gives a net without a name (Net.expanded_name)
    if re.fullmatch(r'\$I?\d+', net_name):
        if not labels or net_name.casefold() in folded_labels:
            return None
        return ','.join(sorted(set(labels)))

    def label_of(part: str) -> Optional[Label]:
        # NOTE: the longest one, e.g. a.b of $1.a.b
        for start in [0, *(match.end() for match in re.finditer(r'\.', part))]:
            if part[start:].casefold() in folded_labels:
                return part[start:]
        return None

    parts = [re.sub(r'\$\d+$', '', part) for part in net_name.split(',')]
    part_labels = [label_of(part) for part in parts]
    if None in part_labels or part_labels == parts:
        return None
    return ','.join(part_labels)


def device_list(device_names: List[str]) -> str:
    """
    The first device names, for a message (e.g. 'M1, M2, M3 and 7 more')
    """
    listed = ', '.join(device_names[:3])
    return listed if len(device_names) <= 3 else f"{listed} and {len(device_names) - 3} more"


def net_polygons(region: kdb.Region) -> Iterator[Tuple[NetName, kdb.Polygon]]:
    """
    The polygons of a region of net shapes, with the name of their net (the property 'net'),
    in the order of the region, which is that of a layout the nets were built into (see prepare_extraction)

    NOTE: with Region.each, as an iterator over the shapes of the region takes several calls for each of them

    :param region: with its properties enabled
    """
    for polygon in region.each():
        yield polygon.property('net'), kdb.Polygon(polygon)


def black_boxed(computed_layer_info: tech_pb2.ComputedLayerInfo, blackbox_devices: bool) -> bool:
    """
    Whether --blackbox leaves out the LVS layer, of device resistors or capacitors, as the device models have them
    """
    return blackbox_devices and computed_layer_info.kind in (tech_pb2.ComputedLayerInfo.Kind.KIND_DEVICE_RESISTOR,
                                                             tech_pb2.ComputedLayerInfo.Kind.KIND_DEVICE_CAPACITOR)


def extracted_lvs_layer_names(lvs_layer_names: Iterable[LVSLayerName],
                              tech: TechInfo,
                              blackbox_devices: bool) -> Tuple[Dict[GDSPair, List[LVSLayerName]], List[LVSLayerName]]:
    """
    The LVS layers with shapes that an extraction takes, by the drawn GDS pair of the tech info that they are on,
    which several of them can share (e.g. sky130A met3_cap and met3_ncap), but those that the device models have
    (KIND_DEVICE_INTERNAL, and with --blackbox, the layers of device resistors and capacitors)

    :param lvs_layer_names: with shapes, in the order of the LVS database, which is kept
    :return: the LVS layers by GDS pair, and those the tech info doesn't name (see check_unnamed_layers)
    """
    names_by_gds_pair: Dict[GDSPair, List[LVSLayerName]] = {}
    unnamed: List[LVSLayerName] = []
    for name in lvs_layer_names:
        computed_layer_info = tech.computed_layer_info_by_name.get(name, None)
        if not computed_layer_info:
            unnamed.append(name)
            continue
        if computed_layer_info.kind == tech_pb2.ComputedLayerInfo.Kind.KIND_DEVICE_INTERNAL:
            continue  # NOTE: the device model has its resistance and capacitance
        if black_boxed(computed_layer_info, blackbox_devices):
            continue
        gds_pair = (computed_layer_info.layer_info.drw_gds_pair.layer,
                    computed_layer_info.layer_info.drw_gds_pair.datatype)
        names_by_gds_pair.setdefault(gds_pair, []).append(name)
    return names_by_gds_pair, unnamed


def layer_region(source_layers: Sequence[Tuple[LVSLayerName, kdb.Region]],
                 tech: TechInfo,
                 mark_device_capacitor_plates: bool) -> kdb.Region:
    """
    The shapes of LVS layers that share a GDS pair, as one region

    :param source_layers: the LVS layers with their net shapes (see net_polygons), at least one
    :param mark_device_capacitor_plates: see KLayoutExtractionContext.shapes_of_layer
    """
    def is_plate(lvs_layer_name: LVSLayerName) -> bool:
        return mark_device_capacitor_plates and \
               tech.computed_layer_info_by_name[lvs_layer_name].kind == \
               tech_pb2.ComputedLayerInfo.Kind.KIND_DEVICE_CAPACITOR_PLATE

    match source_layers:
        case [(lvs_layer_name, region)] if not is_plate(lvs_layer_name):
            return region
        case _:
            # NOTE: currently a bug, for now use polygon-per-polygon workaround
            # shapes = kdb.Region()
            # for sl in source_layers:
            #     shapes += sl.region
            shapes = kdb.Region()
            shapes.enable_properties()
            for lvs_layer_name, region in source_layers:
                plate_properties = {DEVICE_CAPACITOR_PLATE_PROPERTY: True} if is_plate(lvs_layer_name) else {}
                for net_name, polygon in net_polygons(region):
                    shapes.insert(kdb.PolygonWithProperties(polygon, {'net': net_name, **plate_properties}))
            return shapes


def terminal_region_on_conductor(terminal_shapes: kdb.Region,
                                 net_shapes_by_gds_pair: Mapping[GDSPair, kdb.Region]
                                 ) -> Optional[Tuple[GDSPair, kdb.Region]]:
    """
    Choose one conductor on the terminal's net, in process order from the bottom up.
    Only when no conductor overlaps, compare the strips of one database unit where they abut.

    :param net_shapes_by_gds_pair: of the terminal's net, on the conductors of the process stack, from the bottom up
    """
    def largest_overlap(shapes: kdb.Region) -> Optional[Tuple[GDSPair, kdb.Region]]:
        best: Optional[Tuple[float, GDSPair, kdb.Region]] = None
        for gds_pair, net_shapes in net_shapes_by_gds_pair.items():
            overlap = shapes & net_shapes
            area = overlap.area()
            if area > 0 and (best is None or area > best[0]):
                best = (area, gds_pair, overlap)
        return None if best is None else (best[1], best[2])

    return largest_overlap(terminal_shapes) or largest_overlap(terminal_shapes.sized(1))


def is_mosfet_gate(gate_of_mosfet: bool, gds_pairs: Sequence[Optional[GDSPair]], tech: TechInfo) -> bool:
    """
    Whether a device terminal is the gate of a MOSFET, with its shapes on the gate poly alone: its channels, as a
    preparation marks it (see device_pb2.Device.Terminal.KIND_MOSFET_GATE)

    NOTE: by the shapes on the gate poly, as the device class doesn't tell
          (e.g. sky130A reads VPP caps and inductors as MOS4, whose terminals are on the metal)

    :param gate_of_mosfet: whether it is the gate terminal of a device of KLayout's MOS3 or MOS4 classes
    :param gds_pairs: of the LVS layers with shapes of the terminal, None for one that the tech info lacks
    """
    if not gate_of_mosfet or not gds_pairs:
        return False
    gate_poly_gds_pair = tech.gds_pair(tech.gate_poly_layer.name)
    return all(gds_pair == gate_poly_gds_pair for gds_pair in gds_pairs)


def opposite_plate_index(terminal_index: int) -> Optional[int]:
    """
    :param terminal_index: of a device of KLayout's capacitor classes, whose first two terminals are its plates,
                           whatever a rule deck names them, before a bulk or further terminals
    :return: the index of the terminal of the other plate, or None for a terminal that is no plate
    """
    match terminal_index:
        case kdb.DeviceClassCapacitor.TERMINAL_A:
            return kdb.DeviceClassCapacitor.TERMINAL_B
        case kdb.DeviceClassCapacitor.TERMINAL_B:
            return kdb.DeviceClassCapacitor.TERMINAL_A
        case _:
            return None


def is_mim_capacitor_plate(lvs_layer_names: Sequence[LVSLayerName],
                           opposite_lvs_layer_names: Sequence[LVSLayerName],
                           tech: TechInfo) -> bool:
    """
    Whether a plate terminal of a device of KLayout's capacitor classes (see opposite_plate_index) is a plate of
    a MIM capacitor, as a preparation marks it (see device_pb2.Device.Terminal.KIND_MIM_CAPACITOR_PLATE)

    NOTE: by the layers of both plates, as neither the device class nor the layer of one plate tells: MOM capacitors
          and varactors have the same classes, the fingers of a MOM capacitor can be on layers of capacitor plates too
          (e.g. met2_vpp of sky130A), and the bottom plate is part of an ordinary metal (e.g. met3). Only a MIM
          capacitor has a plate on a layer of its own over the metal (see LayerInfo.PURPOSE_MIM_CAP)

    :param lvs_layer_names: with shapes of the terminal
    :param opposite_lvs_layer_names: with shapes of the other plate terminal, none for an unconnected one, which leaves
                                     the terminal without current
    """
    if not lvs_layer_names or not opposite_lvs_layer_names:
        return False
    infos = [[tech.computed_layer_info_by_name.get(name, None) for name in names]
             for names in (lvs_layer_names, opposite_lvs_layer_names)]
    return all(info is not None and info.kind == tech_pb2.ComputedLayerInfo.Kind.KIND_DEVICE_CAPACITOR_PLATE
               for plate in infos for info in plate) and \
        any(all(info.layer_info.purpose == tech_pb2.LayerInfo.Purpose.PURPOSE_MIM_CAP for info in plate)
            for plate in infos)


def device_terminal_regions(terminal_shapes: Iterable[Tuple[LVSLayerName, kdb.Region]],
                            region_on_net: Callable[[kdb.Region], Optional[Tuple[GDSPair, kdb.Region]]],
                            tech: TechInfo,
                            blackbox_devices: bool) -> Tuple[List[Tuple[GDSPair, kdb.Region]], List[LVSLayerName]]:
    """
    Where the resistance extraction connects a device terminal to its net, from the terminal's shapes alone, which
    the extraction geometry records too, so that a replay can tell where a preparation puts them (see devices_by_name):
    - on an LVS layer that the tech info names, its shapes there, on the drawn GDS pair of the layer, but with
      --blackbox on the layers of device resistors and capacitors, which the extraction leaves out
    - on another one, the part on a conductor of its net (see terminal_region_on_conductor), whatever GDS pair the
      LVS database has for the layer, which the extraction geometry doesn't record

    :param terminal_shapes: the shapes of the terminal, by LVS layer
    :param region_on_net: the part of shapes on a conductor of the terminal's net (see terminal_region_on_conductor)
    :return: the region on each GDS pair, in the order of the LVS layers,
             and the LVS layers whose shapes neither overlap nor abut a conductor of the net
    """
    regions: List[Tuple[GDSPair, kdb.Region]] = []
    unconnected: List[LVSLayerName] = []
    for lvs_layer_name, shapes in terminal_shapes:
        computed_layer_info = tech.computed_layer_info_by_name.get(lvs_layer_name, None)
        if computed_layer_info is not None and not black_boxed(computed_layer_info, blackbox_devices):
            gds_pair = (computed_layer_info.layer_info.drw_gds_pair.layer,
                        computed_layer_info.layer_info.drw_gds_pair.datatype)
            regions.append((gds_pair, shapes))
            continue
        gds_pair_and_region = region_on_net(shapes)
        if gds_pair_and_region is None:
            unconnected.append(lvs_layer_name)
        else:
            regions.append(gds_pair_and_region)
    return regions, unconnected


@dataclass
class KLayoutExtractedLayerInfo:
    index: int
    lvs_layer_name: LVSLayerName  # NOTE: this can be computed, so gds_pair is preferred
    gds_pair: GDSPair
    region: kdb.Region


@dataclass
class KLayoutMergedExtractedLayerInfo:
    source_layers: List[KLayoutExtractedLayerInfo]
    gds_pair: GDSPair


@dataclass
class KLayoutNonemptyExtractedLayers:
    extracted_layers: Dict[GDSPair, KLayoutMergedExtractedLayerInfo]
    unnamed_layers: List[KLayoutExtractedLayerInfo]   # not in the tech info
    unmodeled_layers: List[str]                        # unnamed layers the tech info has no layer for


@dataclass
class KLayoutExtractionContext:
    lvsdb: kdb.LayoutToNetlist
    tech: TechInfo
    dbu: float
    layer_index_map: LayerIndexMap
    lvsdb_regions: LVSDBRegions
    cell_mapping: kdb.CellMapping
    annotated_top_cell: kdb.Cell
    annotated_layout: kdb.Layout
    extracted_layers: Dict[GDSPair, KLayoutMergedExtractedLayerInfo]
    unnamed_layers: List[KLayoutExtractedLayerInfo]
    # unnamed layers the tech info has no layer for (derived from the same original layer)
    unmodeled_layers: List[str]
    # the devices are black-boxed (--blackbox), their models have their capacitances (see ComputedLayerInfo.Kind)
    blackbox_devices: bool
    # the names KLayout gave the nets named after labels in subcells, by their names
    # (see name_nets_after_subcell_labels)
    klayout_net_names: Dict[NetName, NetName] = field(default_factory=dict)
    # the labels on each net of the top circuit, of the whole hierarchy, by its name (see label_texts_of_nets)
    labels_by_net_name: Dict[NetName, Set[Label]] = field(default_factory=dict)
    # those of texts in the top cell of the original layout (see top_cell_texts), which name the substrate,
    # None without that layout (see substrate_labels_by_net_name)
    top_cell_labels_by_net_name: Optional[Dict[NetName, Set[Label]]] = None
    # None allows labels of the whole hierarchy, otherwise only these top-level labels can be ports
    port_label_keys: Optional[Set[PortLabelKey]] = None
    # the schematic names of the nets and devices of the top circuit (see match_schematic_names),
    # the nets without a label have them (see name_nets_after_schematic)
    schematic_names: SchematicNames = field(default_factory=SchematicNames)
    # (device abstract cell index, terminal ID) -> shapes by LVS layer index, see shapes_of_terminal
    terminal_shapes_by_abstract: Dict[Tuple[int, int], Dict[int, kdb.Region]] = field(default_factory=dict,
                                                                                       init=False, repr=False)

    @classmethod
    def from_isolated_plates(cls, tech: TechInfo, dbu: float,
                             plates: Mapping[NetName, Tuple[LVSLayerName, kdb.Polygon, kdb.Point]]
                             ) -> KLayoutExtractionContext:
        """Build a flat extraction context for isolated conductors.

        Each probe identifies a distinct net and its port. Several disconnected
        polygons may share the same drawing and computed layer.
        """
        layout = kdb.Layout()
        layout.dbu = dbu
        top = layout.create_cell('plates')
        drawings = {}
        for net_name, (layer, shape, _) in plates.items():
            pair = tech.gds_pair_for_computed_layer_name.get(layer)
            if pair is None:
                raise LVSDBError(f"Unknown computed layer '{layer}' for conductor '{net_name}'")
            drawing = layout.layer(*pair)
            if drawing in drawings and drawings[drawing] != layer:
                raise LVSDBError(f"Conductors on drawing {pair} resolve to different computed layers")
            drawings[drawing] = layer
            top.shapes(drawing).insert(shape)

        lvsdb = kdb.LayoutVsSchematic(kdb.RecursiveShapeIterator(layout, top, []))
        computed_layers = {}
        for drawing, layer in drawings.items():
            conductor = lvsdb.make_polygon_layer(drawing, layer)
            lvsdb.connect(conductor)
            computed_layers[layer] = conductor
        lvsdb.extract_netlist()
        probed_nets = {}
        cluster_ids = set()
        for name, (layer, _, probe) in plates.items():
            net = lvsdb.probe_net(computed_layers[layer], probe)
            if net is None:
                raise LVSDBError(f"Cannot locate conductor '{name}' on '{layer}' at {probe}")
            if net.cluster_id in cluster_ids:
                raise LVSDBError(f"Conductors must be electrically distinct; '{name}' overlaps another conductor")
            probed_nets[name] = net
            cluster_ids.add(net.cluster_id)
        for name, net in probed_nets.items():
            net.name = name
            net.circuit().connect_pin(net.circuit().create_pin(name), net)
        return cls.prepare_extraction(lvsdb, top.name, tech, blackbox_devices=False)

    @classmethod
    def prepare_extraction(cls,
                           lvsdb: kdb.LayoutToNetlist,
                           top_cell: str,
                           tech: TechInfo,
                           blackbox_devices: bool,
                           source_top_cell: Optional[kdb.Cell] = None,
                           port_labels: str = 'auto',
                           schematic: Optional[SpiceNetlist] = None) -> KLayoutExtractionContext:
        """
        :param schematic: whose names the nets without a label and the devices of the top circuit get,
                          where they match it unambiguously (see match_schematic_names),
                          and whose port order the ports of the netlists follow (see schematic_port_names)
        """
        if port_labels not in PORT_LABEL_MODES:
            raise LVSDBError(f"Unknown port-label policy {port_labels!r}, choose from: {', '.join(PORT_LABEL_MODES)}")
        if port_labels == 'top' and source_top_cell is None:
            raise LVSDBError("The top port-label policy needs the original layout (--layout), "
                            "as the LVS database has flattened its labels")
        check_labels_are_utf8(lvsdb, source_top_cell)

        # NOTE: e.g. the abstract of a device the LVS script removed from the netlist is left as a top cell
        internal_top_cell = lvsdb.internal_top_cell()
        extra_top_cells = [c.name for c in lvsdb.internal_layout().top_cells()
                           if c.cell_index() != internal_top_cell.cell_index()]
        if extra_top_cells:
            warning(f"Ignoring the LVS database top cells besides {internal_top_cell.name}: "
                    f"{', '.join(extra_top_cells)}")

        cls.make_net_names_unique(lvsdb.netlist())
        texts_by_net_name = cls.label_texts_of_nets(lvsdb)
        labels_by_net_name = labels_of_texts(texts_by_net_name)
        top_cell_labels_by_net_name = None
        if source_top_cell is not None:
            top_cell_labels_by_net_name = labels_of_texts(texts_by_net_name,
                                                          top_cell_texts(source_top_cell, lvsdb.internal_layout().dbu))
        klayout_net_names = cls.name_nets_after_subcell_labels(lvsdb, labels_by_net_name)
        new_net_names = {klayout_name: name for name, klayout_name in klayout_net_names.items()}
        labels_by_net_name = {new_net_names.get(name, name): labels for name, labels in labels_by_net_name.items()}
        if top_cell_labels_by_net_name is not None:
            top_cell_labels_by_net_name = {new_net_names.get(name, name): labels
                                           for name, labels in top_cell_labels_by_net_name.items()}
        # NOTE: after naming the nets after labels in subcells, as the comparison is anchored at the pins of the ports
        schematic_names = SchematicNames()
        if schematic is not None:
            try:
                schematic_names, device_warnings = match_schematic_names(lvs_netlist=lvsdb.netlist(),
                                                                         schematic=schematic,
                                                                         device_models=tech.device_models,
                                                                         top_cell_name=top_cell)
            except SchematicNameError as exc:
                warning(f"Schematic net and device names retained from layout: {printable(str(exc))}")
            else:
                for message in device_warnings:
                    warning(message)
            for message in cls.name_nets_after_schematic(lvsdb.netlist().circuit_by_name(top_cell),
                                                         schematic_names.net_names, labels_by_net_name,
                                                         tech.tech.substrate.net_names,
                                                         top_cell_labels_by_net_name):
                warning(message)
            port_names = schematic_port_names(schematic, top_cell)
            if port_names is None:
                warning(f"No unambiguous schematic circuit for {top_cell}. Sorting extracted ports by name")
            else:
                schematic_names.port_names = port_names

        dbu = lvsdb.internal_layout().dbu
        annotated_layout = kdb.Layout()
        annotated_layout.dbu = dbu
        top_cell = annotated_layout.create_cell(top_cell)

        # CellMapping
        #   mapping of internal layout to target layout for the circuit mapping
        #   https://www.klayout.de/doc-qt5/code/class_CellMapping.html
        # ---
        # https://www.klayout.de/doc-qt5/code/class_LayoutToNetlist.html#method18
        # Creates a cell mapping for copying shapes from the internal layout to the given target layout
        cm = lvsdb.cell_mapping_into(annotated_layout,  # target layout
                                     top_cell,
                                     not blackbox_devices)  # with_device_cells

        lvsdb_regions, layer_index_map = cls.build_LVS_layer_map(annotated_layout=annotated_layout,
                                                                 lvsdb=lvsdb,
                                                                 tech=tech,
                                                                 blackbox_devices=blackbox_devices)

        # NOTE: GDS only supports integer properties to GDS,
        #       as GDS does not support string keys,
        #       like OASIS does.
        net_name_prop = "net"

        # Build a full hierarchical representation of the nets
        # https://www.klayout.de/doc-qt5/code/class_LayoutToNetlist.html#method14
        # hier_mode = None
        hier_mode = kdb.LayoutToNetlist.BuildNetHierarchyMode.BNH_Flatten
        # hier_mode = kdb.LayoutToNetlist.BuildNetHierarchyMode.BNH_SubcircuitCells

        lvsdb.build_all_nets(
            cmap=cm,               # mapping of internal layout to target layout for the circuit mapping
            target=annotated_layout,  # target layout
            lmap=lvsdb_regions,    # maps: target layer index => net regions
            hier_mode=hier_mode,   # hier mode
            netname_prop=net_name_prop,  # property name to which to attach the net name
            circuit_cell_name_prefix="CIRCUIT_", # NOTE: generates a cell for each circuit
            net_cell_name_prefix=None,    # NOTE: this would generate a cell for each net
            device_cell_name_prefix=None  # NOTE: this would create a cell for each device (e.g. transistor)
        )

        nonempty_layers = cls.nonempty_extracted_layers(lvsdb=lvsdb,
                                                        tech=tech,
                                                        annotated_layout=annotated_layout,
                                                        layer_index_map=layer_index_map,
                                                        blackbox_devices=blackbox_devices)

        context = KLayoutExtractionContext(
            lvsdb=lvsdb,
            tech=tech,
            dbu=dbu,
            annotated_top_cell=top_cell,
            layer_index_map=layer_index_map,
            lvsdb_regions=lvsdb_regions,
            cell_mapping=cm,
            annotated_layout=annotated_layout,
            extracted_layers=nonempty_layers.extracted_layers,
            unnamed_layers=nonempty_layers.unnamed_layers,
            unmodeled_layers=nonempty_layers.unmodeled_layers,
            blackbox_devices=blackbox_devices,
            klayout_net_names=klayout_net_names,
            labels_by_net_name=labels_by_net_name,
            top_cell_labels_by_net_name=top_cell_labels_by_net_name,
            schematic_names=schematic_names
        )
        context.select_port_labels(source_top_cell, port_labels)
        context.make_pins_of_pin_labels()

        # NOTE: a warning, as other tools (e.g. Magic, SPEF writers, commercial ones) make ports of the labels
        #       of the top cell only, and none drops the path of the subcell
        ports = sorted(name for name in klayout_net_names
                       if context.top_circuit.net_by_name(name).pin_count() > 0)
        if ports:
            warning(f"Ports named after labels in subcells: {', '.join(ports)} "
                    f"(label them in the top cell to name ports explicitly)")
        return context

    def select_port_labels(self, source_top_cell: Optional[kdb.Cell], policy: str):
        """
        Keeps ports of top-level labels, always for top, or for auto if the top has a pin label.
        Without the original layout, auto retains the labels of the whole hierarchy: the LVS database
        has flattened them and no longer records which cell they came from.
        Text-only labels preserve existing ports, but don't create ports of their own, also those off metal
        (e.g. on a well).
        """
        if source_top_cell is None:
            return
        source_layout = source_top_cell.layout()
        scale = kdb.ICplxTrans(source_layout.dbu / self.dbu)
        top_texts_by_layer: Dict[GDSPair, Set[Tuple[int, int, Label]]] = {}
        for gds_pair, _ in self.label_layers():
            if gds_pair in top_texts_by_layer:
                continue
            layer_info = self.tech.layer_info_by_gds_pair[gds_pair]
            texts: Set[Tuple[int, int, Label]] = set()
            # NOTE: a layer without a label layer has no texts, rather than those of 0/0, as its unset pair reads
            if layer_info.HasField('label_gds_pair'):
                label_pair = layer_info.label_gds_pair
                index = source_layout.find_layer(label_pair.layer, label_pair.datatype)
                if index is not None:
                    for shape in source_top_cell.shapes(index).each(kdb.Shapes.STexts):
                        point = scale * shape.text.position()
                        texts.add((point.x, point.y, text_string(shape)))
            top_texts_by_layer[gds_pair] = texts

        top_pins: List[pin_pb2.Pin] = []
        top_text_pins: List[pin_pb2.Pin] = []
        for by_layer, selected in ((self.pins_pb2_by_layer, top_pins),
                                   (self.text_label_pins_pb2_by_layer, top_text_pins)):
            for gds_pair, pins in by_layer.items():
                selected.extend(pin for pin in pins
                                if (pin.label_point.x, pin.label_point.y, pin.label) in top_texts_by_layer[gds_pair])
        if policy == 'auto' and not top_pins:
            return
        self.port_label_keys = {pin_label_key(pin) for pin in (*top_pins, *top_text_pins)}
        # NOTE: a label off metal names its net too (e.g. nwell, the bulk of PMOS transistors, #1108),
        #       but is no node of it (see text_label_pins_pb2_by_layer), so it only keeps the port of the net
        named_net_names: Set[NetName] = set()
        for gds_pair, texts in top_texts_by_layer.items():
            for x, y, label in texts:
                net_name = self.net_at(gds_pair, kdb.Point(x, y))
                if net_name is not None and label_names_net(label, net_name):
                    named_net_names.add(net_name)
        port_net_names = {pin.net_name for pin in (*top_pins, *top_text_pins)} | named_net_names | \
                         {self.substrate_net_name}
        for pin in list(self.top_circuit.each_pin()):
            if self.top_circuit.net_for_pin(pin.id()).name not in port_net_names:
                self.top_circuit.remove_pin(pin.id())

    def pin_can_be_port(self, pin: pin_pb2.Pin) -> bool:
        return self.port_label_keys is None or pin_label_key(pin) in self.port_label_keys

    def make_pins_of_pin_labels(self):
        """
        Gives each net of the top circuit with a label on a pin shape a pin, if it has none,
        as KLayout's make_top_level_pins makes none for a net without devices (e.g. a wire between two pins).
        So also the substrate net, if a label names it (see substrate_named_by_label), e.g. VNB on the p-well pin
        of a standard cell without devices (#1074), as a port without capacitances to the substrate too
        (e.g. of --mode R), which make a port of it otherwise
        """
        circuit = self.top_circuit
        net_names = {pin.net_name for pins in self.pins_pb2_by_layer.values() for pin in pins
                     if pin.net_name and self.pin_can_be_port(pin)}
        if self.substrate_named_by_label():
            net_names.add(self.substrate_net_name)
        for name in sorted(net_names):
            net = circuit.net_by_name(name)
            if net is not None and net.pin_count() == 0:
                circuit.connect_pin(circuit.create_pin(name), net)

    @staticmethod
    def make_net_names_unique(netlist: kdb.Netlist):
        """
        Names each net of a circuit uniquely, as KLayout's SPICE writer does (e.g. vss, vss$1),
        but regardless of case, as SPICE reads names (e.g. A, a$1)

        NOTE: nets can share a name, e.g. the metal islands of a supply, joined only in the parent
              (unless the LVS script connects them implicitly), but the extraction identifies a net by its name,
              and the annotated layout has the name on the shapes of the net (#211 §10)

        NOTE: a net without a label gets its expanded name (e.g. $2) as its name, as KLayout 0.30.4 reads it
              from the LVSDB without one (newer versions with the expanded name)
        """
        for circuit in netlist.each_circuit():
            names: Set[str] = set()  # NOTE: case-folded
            for net in list(circuit.each_net()):
                name = unique_name(net.expanded_name(), names)
                names.add(name.casefold())
                if name != net.name:
                    net.name = name

    @staticmethod
    def label_texts_of_nets(lvsdb: kdb.LayoutToNetlist) -> Dict[NetName, Set[LabelText]]:
        """
        The texts on the shapes of each net of the top circuit, by its name, flattened, so also those of subcells,
        with their labels at their positions in the top cell (see labels_of_texts), and their original layers,
        which the LVS database records for the layers the LVS script reads (e.g. 64/59 of pwell_label of sky130A)

        NOTE: a text layer the LVS script derives, rather than reads, has no original layer, (-1, -1),
              so its labels match no text of the top cell (see top_cell_texts)

        NOTE: in one pass over the LVS layers with texts, rather than one for each net,
              as a large design has many nets (e.g. those without a name), and only these layers,
              as the other layers of a large net have many shapes
        """
        internal_top_cell = lvsdb.internal_top_cell()
        layout = kdb.Layout()
        layout.dbu = lvsdb.internal_layout().dbu
        top_cell = layout.create_cell(internal_top_cell.name)
        text_layers: LVSDBRegions = {}
        gds_pairs: Dict[int, GDSPair] = {}
        for layer_index in lvsdb.layer_indexes():
            texts = internal_top_cell.begin_shapes_rec(layer_index)
            texts.shape_flags = kdb.Shapes.STexts
            if not texts.at_end():
                text_layer_index = layout.layer()
                text_layers[text_layer_index] = lvsdb.layer_by_index(layer_index)
                info = lvsdb.internal_layout().get_info(layer_index)
                gds_pairs[text_layer_index] = info.layer, info.datatype
        if not text_layers:
            return {}

        lvsdb.build_all_nets(cmap=lvsdb.cell_mapping_into(layout, top_cell, False),
                             target=layout,
                             lmap=text_layers,
                             hier_mode=kdb.LayoutToNetlist.BuildNetHierarchyMode.BNH_Flatten,
                             netname_prop='net',
                             circuit_cell_name_prefix=None,
                             net_cell_name_prefix=None,
                             device_cell_name_prefix=None)
        texts_by_net_name: Dict[NetName, Set[LabelText]] = defaultdict(set)
        for layer_index in text_layers:
            texts = top_cell.begin_shapes_rec(layer_index)
            texts.shape_flags = kdb.Shapes.STexts
            while not texts.at_end():
                point = texts.trans() * texts.shape().text.position()
                texts_by_net_name[texts.shape().property('net')].add(
                    (gds_pairs[layer_index], point.x, point.y, texts.shape().text_string))
                texts.next()
        return texts_by_net_name

    @staticmethod
    def name_nets_after_subcell_labels(lvsdb: kdb.LayoutToNetlist,
                                       labels_by_net_name: Mapping[NetName, Set[Label]]) -> Dict[NetName, NetName]:
        """
        Names each net of the top circuit that KLayout named after labels in subcells (e.g. $1.D),
        or left unnamed, as the top cell joins them (e.g. $I1 of the labels VDD of abutting cells,
        see subcell_label_name), after the labels (D, VDD), so that its port is named like the pin of a schematic
        (#417), where that name is unique among the nets, regardless of case, as SPICE reads names,
        else it keeps its name (e.g. $1.D and $2.D of two instances of a cell, or $1.D beside a net D)

        A renamed net with devices gets a pin, if it has none (e.g. as it had no name), as KLayout's
        make_top_level_pins gives the named ones, so that it is a port (one without devices gets one of a pin label,
        see make_pins_of_pin_labels)

        NOTE: before the extraction takes the names (e.g. the annotated layout, see build_all_nets),
              so of the nets without a port too, as a pin label makes one later

        :param labels_by_net_name: the labels on each net (see labels_of_texts)
        :return: the names KLayout gave the renamed nets, by their new names
        """
        circuit = lvsdb.netlist().top_circuit()
        new_names: List[Tuple[kdb.Net, NetName]] = []
        for net in circuit.each_net():
            new_name = subcell_label_name(net.name, labels_by_net_name.get(net.name, ()))
            if new_name is not None:
                new_names.append((net, new_name))

        taken_names = {net.name.casefold() for net in circuit.each_net()}  # NOTE: case-folded
        counts = Counter(new_name.casefold() for _, new_name in new_names)
        klayout_net_names: Dict[NetName, NetName] = {}
        for net, new_name in new_names:
            if counts[new_name.casefold()] > 1 or new_name.casefold() in taken_names:
                continue
            klayout_net_names[new_name] = net.name
            for pin_ref in list(net.each_pin()):
                if circuit.pin_by_id(pin_ref.pin_id()).name() == net.name:
                    circuit.rename_pin(pin_ref.pin_id(), new_name)
            net.name = new_name
            if net.pin_count() == 0 and net.terminal_count() + net.subcircuit_pin_count() > 0:
                circuit.connect_pin(circuit.create_pin(new_name), net)
        return klayout_net_names

    @staticmethod
    def name_nets_after_schematic(circuit: kdb.Circuit,
                                  schematic_net_names: Mapping[int, NetName],
                                  labels_by_net_name: Mapping[NetName, Set[Label]],
                                  substrate_net_names: Collection[NetName],
                                  top_cell_labels_by_net_name: Optional[Mapping[NetName, Set[Label]]] = None) \
            -> List[str]:
        """
        Names each net that KLayout named (e.g. $4), as it has no label, and that has no pin, after its schematic net
        (#704), so that the output of every engine has it, and the nodes of its RC network (e.g. net1.P0.nSD)

        The substrate net is named by a label, else by its schematic net, else by the LVS script (e.g. sub!), so the
        one without a label gets the name of its schematic net, and so does its port (e.g. substrate, #1108).
        Only a label that KLayout named it after counts, i.e. one in the top cell, not one in a subcell
        (e.g. VNB of each standard cell), which names no port either (see label_names_net),
        also one with the name of the LVS script (e.g. sky130_gnd), with the original layout
        (see substrate_labels_by_net_name)

        NOTE: before the extraction takes the names (e.g. the annotated layout, see build_all_nets).
              The labeled nets, the ports and the other nets the LVS script names keep their names,
              as do the names of their ports (e.g. A and B of the net A,B, see label_port_names)

        :param circuit: the top circuit, with unique names (see make_net_names_unique)
        :param schematic_net_names: by cluster ID (see match_schematic_names)
        :param labels_by_net_name: the labels on each net (see labels_of_texts)
        :param substrate_net_names: the names the LVS script gives the substrate net (see TechInfo substrate.net_names)
        :param top_cell_labels_by_net_name: those of labels_by_net_name in the top cell, None without the original
                                            layout (see KLayoutExtractionContext.top_cell_labels_by_net_name)
        :return: why the nets keep their layout names: a name that collides, regardless of case, as SPICE reads names,
                 with another net, a label, or a name of the substrate net of the LVS script, which identifies it
                 (see substrate_net_name), rejects the whole assignment
        """
        new_names = [(net, schematic_net_names[net.cluster_id]) for net in circuit.each_net()
                     if net.cluster_id in schematic_net_names
                     and ((net.name.startswith('$') and net.pin_count() == 0 and not labels_by_net_name.get(net.name))
                          or (net.name in substrate_net_names
                              and not net_named_by_label(net.name, substrate_labels_by_net_name(
                                  labels_by_net_name, top_cell_labels_by_net_name))))]
        renamed = {net.cluster_id for net, _ in new_names}
        # NOTE: the labels of a renamed net named neither it nor a port (e.g. VNB in a subcell on the substrate)
        renamed_names = {net.name for net, _ in new_names}
        taken_names = {net.name.casefold() for net in circuit.each_net() if net.cluster_id not in renamed} | \
                      {label.casefold() for name, labels in labels_by_net_name.items() if name not in renamed_names
                       for label in labels}
        substrate_names = {name.casefold() for name in substrate_net_names}
        counts = Counter(new_name.casefold() for _, new_name in new_names)
        collisions = sorted({new_name.casefold() for net, new_name in new_names
                             if counts[new_name.casefold()] > 1 or new_name.casefold() in taken_names
                             or (new_name.casefold() in substrate_names and net.name not in substrate_net_names)})
        if collisions:
            return [f"Schematic net names retained from layout: names would collide: {', '.join(collisions)}"]
        for net, new_name in new_names:
            for pin_ref in list(net.each_pin()):
                if circuit.pin_by_id(pin_ref.pin_id()).name() == net.name:
                    circuit.rename_pin(pin_ref.pin_id(), new_name)
            net.name = new_name
        return []

    @staticmethod
    def build_LVS_layer_map(annotated_layout: kdb.Layout,
                            lvsdb: kdb.LayoutToNetlist,
                            tech: TechInfo,
                            blackbox_devices: bool) -> Tuple[LVSDBRegions, LayerIndexMap]:
        # NOTE: currently, the layer numbers are auto-assigned
        # by the sequence they occur in the LVS script, hence not well defined!
        # build a layer map for the layers that correspond to original ones.

        # https://www.klayout.de/doc-qt5/code/class_LayerInfo.html
        lvsdb_regions: LVSDBRegions = {}
        layer_index_map: LayerIndexMap = {}

        if not hasattr(lvsdb, "layer_indexes"):
            raise Exception("Needs at least KLayout version 0.29.2")

        for layer_index in lvsdb.layer_indexes():
            lname = lvsdb.layer_name(layer_index)

            computed_layer_info = tech.computed_layer_info_by_name.get(lname, None)
            if computed_layer_info and black_boxed(computed_layer_info, blackbox_devices):
                continue

            gds_pair = tech.gds_pair_for_computed_layer_name.get(lname, None)
            if not gds_pair:
                li = lvsdb.internal_layout().get_info(layer_index)
                if li != kdb.LayerInfo():
                    gds_pair = (li.layer, li.datatype)

            if gds_pair is not None:
                annotated_layer_index = annotated_layout.layer()  # creates new index each time!
                # Creates a new internal layer! because multiple layers with the same gds_pair are possible!
                annotated_layout.set_info(annotated_layer_index, kdb.LayerInfo(*gds_pair))
                region = lvsdb.layer_by_index(layer_index)
                lvsdb_regions[annotated_layer_index] = region
                layer_index_map[layer_index] = annotated_layer_index

        return lvsdb_regions, layer_index_map

    @staticmethod
    def nonempty_extracted_layers(lvsdb: kdb.LayoutToNetlist,
                                  tech: TechInfo,
                                  annotated_layout: kdb.Layout,
                                  layer_index_map: LayerIndexMap,
                                  blackbox_devices: bool) -> KLayoutNonemptyExtractedLayers:
        # https://www.klayout.de/doc-qt5/code/class_LayoutToNetlist.html#method18
        regions_by_name: Dict[LVSLayerName, Tuple[int, kdb.Region, int]] = {}
        lvsdb_layer_indexes = lvsdb.layer_indexes()
        for idx, ln in enumerate(lvsdb.layer_names()):
            li = lvsdb_layer_indexes[idx]
            if li not in layer_index_map:
                continue
            li = layer_index_map[li]
            layer = kdb.Region(annotated_layout.top_cell().begin_shapes_rec(li))
            layer.enable_properties()
            if layer.count() >= 1:
                regions_by_name[ln] = (idx, layer, li)

        names_by_gds_pair, unnamed_names = extracted_lvs_layer_names(regions_by_name.keys(), tech, blackbox_devices)

        unnamed_layers: List[KLayoutExtractedLayerInfo] = []
        original_gds_pair_by_unnamed_layer_name: Dict[str, GDSPair] = {}
        for ln in unnamed_names:
            idx, layer, li = regions_by_name[ln]
            unnamed_layers.append(KLayoutExtractedLayerInfo(index=idx, lvs_layer_name=ln, gds_pair=(1000 + idx, 20),
                                                            region=layer))
            original_info = annotated_layout.get_info(li)
            original_gds_pair_by_unnamed_layer_name[ln] = (original_info.layer, original_info.datatype)

        nonempty_layers: Dict[GDSPair, KLayoutMergedExtractedLayerInfo] = {
            gds_pair: KLayoutMergedExtractedLayerInfo(
                source_layers=[KLayoutExtractedLayerInfo(index=regions_by_name[ln][0], lvs_layer_name=ln,
                                                         gds_pair=gds_pair, region=regions_by_name[ln][1])
                               for ln in names],
                gds_pair=gds_pair)
            for gds_pair, names in names_by_gds_pair.items()
        }

        unmodeled_layers = KLayoutExtractionContext.check_unnamed_layers(
            lvsdb=lvsdb,
            tech=tech,
            annotated_layout=annotated_layout,
            layer_index_map=layer_index_map,
            unnamed_layers=unnamed_layers,
            original_gds_pair_by_unnamed_layer_name=original_gds_pair_by_unnamed_layer_name
        )

        return KLayoutNonemptyExtractedLayers(extracted_layers=nonempty_layers,
                                              unnamed_layers=unnamed_layers,
                                              unmodeled_layers=unmodeled_layers)

    @staticmethod
    def check_unnamed_layers(lvsdb: kdb.LayoutToNetlist,
                             tech: TechInfo,
                             annotated_layout: kdb.Layout,
                             layer_index_map: LayerIndexMap,
                             unnamed_layers: List[KLayoutExtractedLayerInfo],
                             original_gds_pair_by_unnamed_layer_name: Dict[str, GDSPair]) -> List[str]:
        """
        An LVS layer the tech info doesn't know is left out of the extraction.
        That's fine where the tech info has layers derived from the same original layer
        that cover it (e.g. the raw contact layer, and the contacts to diffusion and poly).

        :return: the layers the tech info has no derived layer for, which the LVS deck defines
        """
        lvsdb_layer_index_by_name = {lvsdb.layer_name(li): li for li in lvsdb.layer_indexes()}

        def region(lvs_layer_name: str) -> kdb.Region:
            li = layer_index_map.get(lvsdb_layer_index_by_name[lvs_layer_name], None)
            if li is None:
                return kdb.Region()
            return kdb.Region(annotated_layout.top_cell().begin_shapes_rec(li))

        unmodeled_layers: List[str] = []
        partly_covered_layers: List[str] = []

        for ul in unnamed_layers:
            gds_pair = original_gds_pair_by_unnamed_layer_name[ul.lvs_layer_name]
            original_layer = tech.layer_info_by_gds_pair.get(gds_pair, None)
            description = f"{ul.lvs_layer_name} ({original_layer.name if original_layer else '%d/%d' % gds_pair})"

            # NOTE: the LVS deck may not define the layers the tech info derives (e.g. differently named ones)
            derived_layer_names = [] if original_layer is None else [
                name for name, info in tech.computed_layer_info_by_name.items()
                if info.original_layer_name == original_layer.name and name in lvsdb_layer_index_by_name
            ]
            if not derived_layer_names:
                unmodeled_layers.append(f"{description}: the tech info has no layer derived from it")
                continue

            covered = kdb.Region()
            for name in derived_layer_names:
                covered += region(name)
            uncovered = ul.region.dup()
            uncovered.remove_properties()
            uncovered -= covered
            if uncovered.is_empty():
                debug(f"The LVS layer {description} is covered by {', '.join(derived_layer_names)}")
            else:
                partly_covered_layers.append(f"{description}: {uncovered.count()} of {ul.region.count()} shapes "
                                             f"are not within {', '.join(derived_layer_names)}")

        if unmodeled_layers or partly_covered_layers:
            warning("The extraction leaves out these LVS layers, as the tech info doesn't know them:\n" +
                    '\n'.join(f"  - {layer}" for layer in unmodeled_layers + partly_covered_layers))

        return unmodeled_layers

    def top_cell_bbox(self) -> kdb.Box:
        b1: kdb.Box = self.annotated_layout.top_cell().bbox()
        b2: kdb.Box = self.lvsdb.internal_top_cell().bbox()
        if b1.area() > b2.area():
            return b1
        else:
            return b2

    @cached_property
    def shapes_by_net_name_by_lvs_layer(self) -> Dict[LVSLayerName, Dict[NetName, kdb.Region]]:
        """
        The shapes of each net on each extracted LVS layer
        (several of them can share a GDS pair, e.g. sky130A met3_cap and met3_ncap)

        NOTE: in one pass over the shapes of a layer, rather than one for each net,
              which is quadratic in the size of the layout (e.g. for the resistance extraction of each net)
        """
        shapes_by_net_name_by_lvs_layer: Dict[LVSLayerName, Dict[NetName, kdb.Region]] = {}

        for lyr in self.extracted_layers.values():
            if not lyr.source_layers:
                raise AssertionError('Internal error: Empty list of source_layers')
            for sl in lyr.source_layers:
                shapes_by_net_name: Dict[NetName, kdb.Region] = {}
                for net_name, polygon in net_polygons(sl.region):
                    shapes = shapes_by_net_name.get(net_name, None)
                    if shapes is None:
                        shapes = kdb.Region()
                        shapes.enable_properties()
                        shapes_by_net_name[net_name] = shapes
                    shapes.insert(polygon)
                shapes_by_net_name_by_lvs_layer[sl.lvs_layer_name] = shapes_by_net_name

        return shapes_by_net_name_by_lvs_layer

    def source_layers(self,
                      gds_pair: GDSPair,
                      lvs_layer_names: Optional[Collection[LVSLayerName]] = None) \
            -> List[KLayoutExtractedLayerInfo]:
        """
        The extracted LVS layers of a GDS pair

        :param lvs_layer_names: only these of them, default is all
        """
        lyr = self.extracted_layers.get(gds_pair, None)
        if not lyr:
            return []
        if lvs_layer_names is None:
            return lyr.source_layers
        return [sl for sl in lyr.source_layers if sl.lvs_layer_name in lvs_layer_names]

    def shapes_of_net(self,
                      gds_pair: GDSPair,
                      net: kdb.Net | NetName,
                      lvs_layer_names: Optional[Collection[LVSLayerName]] = None) -> Optional[kdb.Region]:
        """
        :param lvs_layer_names: only the shapes of these of the GDS pair's LVS layers, default is all of them
                                (e.g. a layer of the process stack sharing its GDS pair with another one)
        :return: a copy, as the caller may change it, None if the GDS pair has none of the LVS layers
        """
        source_layers = self.source_layers(gds_pair, lvs_layer_names)
        if not source_layers:
            return None

        requested_net_name = net.name if isinstance(net, kdb.Net) else net

        shapes = kdb.Region()
        shapes.enable_properties()
        for sl in source_layers:
            net_shapes = self.shapes_by_net_name_by_lvs_layer[sl.lvs_layer_name].get(requested_net_name, None)
            if net_shapes is not None:
                shapes += net_shapes
        return shapes

    def shapes_of_layer(self,
                        gds_pair: GDSPair,
                        mark_device_capacitor_plates: bool = False,
                        lvs_layer_names: Optional[Collection[LVSLayerName]] = None) -> Optional[kdb.Region]:
        """
        :param mark_device_capacitor_plates: give the shapes of the layers of KIND_DEVICE_CAPACITOR_PLATE
                                             (e.g. the fingers of a MOM cap) the property
                                             DEVICE_CAPACITOR_PLATE_PROPERTY, so that they are kept apart
                                             from the other shapes of their nets
        :param lvs_layer_names: only the shapes of these of the GDS pair's LVS layers, default is all of them
                                (e.g. a layer of the process stack sharing its GDS pair with another one)
        """
        source_layers = self.source_layers(gds_pair, lvs_layer_names)
        if not source_layers:
            return None
        return layer_region([(sl.lvs_layer_name, sl.region) for sl in source_layers], self.tech,
                            mark_device_capacitor_plates)

    def pins_of_layer(self, gds_pair: GDSPair) -> kdb.Region:
        pin_gds_pair = self.tech.layer_info_by_gds_pair[gds_pair].pin_gds_pair
        pin_gds_pair = pin_gds_pair.layer, pin_gds_pair.datatype
        # NOTE: the pin layer can have several LVS layers, where it's the drawn layer
        #       (e.g. gf180mcuD, without pin layers, with Metal4 split under the MIM caps)
        pins = self.shapes_of_layer(pin_gds_pair)
        if pins is None:
            return kdb.Region()
        return pins

    def labels_of_layer(self, gds_pair: GDSPair) -> kdb.Texts:
        labels_gds_pair = self.tech.layer_info_by_gds_pair[gds_pair].label_gds_pair
        labels_gds_pair = labels_gds_pair.layer, labels_gds_pair.datatype

        lay: kdb.Layout = self.annotated_layout
        label_layer_idx = lay.find_layer(labels_gds_pair)  # sky130 layer dt = 5
        if label_layer_idx is None:
            return kdb.Texts()

        sh_it = lay.begin_shapes(self.lvsdb.internal_top_cell(), label_layer_idx)
        labels: kdb.Texts = kdb.Texts(sh_it)
        return labels

    @cached_property
    def top_circuit(self) -> kdb.Circuit:
        return self.lvsdb.netlist().top_circuit()

    @cached_property
    def substrate_net_name(self) -> str:
        """
        The net the capacitances to the substrate go to: the substrate net of the LVS netlist
        (see layout_substrate_net_name), else the first name of the tech info,
        for a port of its own (e.g. a metal test pattern without taps or transistors)
        """
        name = self.layout_substrate_net_name
        if name is not None:
            return name
        substrate = self.tech.tech.substrate
        if not substrate.net_names:
            raise LVSDBError("The tech info names no substrate net (substrate.net_names), "
                             "which the capacitances to the substrate need, as the layout has none")
        return substrate.net_names[0]

    @cached_property
    def layout_substrate_net_name(self) -> Optional[NetName]:
        """
        The substrate net of the LVS netlist, by a name of the tech info (e.g. sky130_gnd), or by a shape on its
        LVS layers, when a label or the schematic names it otherwise (e.g. VSS, through the taps),
        or None, if the layout has none
        """
        substrate = self.tech.tech.substrate
        for name in substrate.net_names:
            if self.top_circuit.net_by_name(name) is not None:
                return name

        lvs_layer_names = set(self.lvsdb.layer_names())
        for lvs_layer_name in substrate.lvs_layer_names:
            if lvs_layer_name not in lvs_layer_names:
                continue
            region = self.lvsdb.layer_by_name(lvs_layer_name)
            if region.is_empty():
                continue
            # NOTE: a point within the first shape, the vertices of a trapezoid surround their average
            trapezoid = next(iter(region.each())).decompose_trapezoids()[0]
            points = list(trapezoid.each_point())
            point = kdb.Point(sum(p.x for p in points) // len(points), sum(p.y for p in points) // len(points))
            subcircuit_path: List[kdb.SubCircuit] = []
            net = self.lvsdb.probe_net(region, point, subcircuit_path)
            # NOTE: the net of the shape may be within a subcircuit, the substrate is a pin of it
            for subcircuit in reversed(subcircuit_path):
                pins = list(net.each_pin()) if net is not None else []
                net = subcircuit.net_for_pin(pins[0].pin_id()) if pins else None
            if net is not None:
                return net.expanded_name()
        return None

    def substrate_named_by_label(self) -> bool:
        """
        Whether a label names the substrate net, by the rule of its schematic name (see name_nets_after_schematic):
        KLayout named it after a label on it, i.e. one in the top cell, whatever its name and layer
        (e.g. VNB on the p-well pin of a standard cell, sky130_gnd, the name of the LVS script, or a label on the
        substrate's text layer), see net_named_by_label and substrate_labels_by_net_name
        """
        # NOTE: not the name of the tech info, of a layout without a substrate net (e.g. isolated plates)
        name = self.layout_substrate_net_name
        net = self.top_circuit.net_by_name(name) if name is not None else None
        return net is not None and bool(net.name) and \
            net_named_by_label(net.name, substrate_labels_by_net_name(self.labels_by_net_name,
                                                                      self.top_cell_labels_by_net_name))

    @cached_property
    def terminal_refs(self) -> Dict[Tuple[int, int], List[kdb.NetTerminalRef]]:
        """
        The references of the device terminals by (device ID, terminal ID)

        NOTE: in one pass over the nets, rather than one over the terminals of its net for each terminal,
              which is quadratic in the size of a net (e.g. the bulk terminals on a supply)
        """
        terminal_refs: Dict[Tuple[int, int], List[kdb.NetTerminalRef]] = defaultdict(list)
        for net in self.top_circuit.each_net():
            for nt in net.each_terminal():
                terminal_refs[(nt.device().id(), nt.terminal_id())].append(nt)
        return terminal_refs

    def is_mosfet_gate_terminal(self, device_class: kdb.DeviceClass, terminal_id: int,
                                shapes_by_layer_index: Dict[int, kdb.Region]) -> bool:
        """
        Whether a terminal is the gate of a MOSFET (see is_mosfet_gate)

        :param shapes_by_layer_index: of the terminal, by LVS layer index (see shapes_of_terminal)
        """
        return is_mosfet_gate(
            isinstance(device_class, kdb.DeviceClassMOS3Transistor) and terminal_id == device_class.terminal_id('G'),
            [self.tech.gds_pair_for_computed_layer_name.get(self.lvsdb.layer_name(index))
             for index, shapes in shapes_by_layer_index.items() if not shapes.is_empty()],
            self.tech)

    def is_mim_capacitor_plate_terminal(self, device: kdb.Device, terminal_id: int) -> bool:
        """
        Whether a terminal is a plate of a MIM capacitor (see is_mim_capacitor_plate)
        """
        opposite = opposite_plate_index(terminal_id)
        if opposite is None or not isinstance(device.device_class(), kdb.DeviceClassCapacitor):
            return False
        lvs_layer_names, opposite_lvs_layer_names = (
            [self.lvsdb.layer_name(index) for nt in self.terminal_refs[(device.id(), plate_id)]
             for index, shapes in self.shapes_of_terminal(device, nt).items() if not shapes.is_empty()]
            for plate_id in (terminal_id, opposite))
        return is_mim_capacitor_plate(lvs_layer_names, opposite_lvs_layer_names, self.tech)

    @cached_property
    def mos_channels(self) -> kdb.Region:
        """
        The channels of the MOS transistors, the shapes of their gate terminals (see is_mosfet_gate)
        over the active area, whose capacitances (of the gate oxide, the overlap and the fringe)
        the transistor models have (#290)
        """
        channels = kdb.Region()
        for device in self.top_circuit.each_device():
            device_class = device.device_class()
            if not isinstance(device_class, kdb.DeviceClassMOS3Transistor):
                continue
            terminal_id = device_class.terminal_id('G')
            for nt in self.terminal_refs[(device.id(), terminal_id)]:
                shapes_by_layer_index = self.shapes_of_terminal(device, nt)
                if self.is_mosfet_gate_terminal(device_class, terminal_id, shapes_by_layer_index):
                    for shapes in shapes_by_layer_index.values():
                        channels += shapes
        return channels.merged()

    def shapes_of_terminal(self, device: kdb.Device, nt: kdb.NetTerminalRef) -> Dict[int, kdb.Region]:
        """
        The shapes of a device terminal by LVS layer index, like LayoutToNetlist.shapes_of_terminal

        NOTE: LayoutToNetlist.shapes_of_terminal takes long (e.g. 0.1 s for each terminal of gcd, sky130A),
              so the shapes of each terminal of a device abstract are taken once, and moved to each device of it,
              but for a device of several abstracts (combined devices), or a non-orthogonal or magnifying placement
        """
        trans = kdb.ICplxTrans(device.trans, self.dbu)
        if any(True for _ in device.each_combined_abstract()) or not trans.is_ortho() or trans.is_mag():
            return self.lvsdb.shapes_of_terminal(nt)
        key = (device.device_abstract.cell_index(), nt.terminal_id())
        shapes_by_lyr_idx = self.terminal_shapes_by_abstract.get(key, None)
        if shapes_by_lyr_idx is None:
            shapes_by_lyr_idx = self.lvsdb.shapes_of_terminal(nt, trans.inverted())  # of the abstract
            self.terminal_shapes_by_abstract[key] = shapes_by_lyr_idx
        return {idx: shapes.transformed(trans) for idx, shapes in shapes_by_lyr_idx.items()}

    @cached_property
    def devices_by_name(self) -> Dict[str, device_pb2.Device]:
        # NOTE: a device the LVS script created, rather than extracted, has no abstract,
        #       so no terminal geometry to connect it to the resistor network
        #       (e.g. a model mapping that replaces extracted devices with ones of another class)
        created_devices = [f"{d.expanded_name()} ({d.device_class().name})"
                           for d in self.top_circuit.each_device() if d.device_abstract is None]
        if created_devices:
            raise LVSDBError(f"The LVS database has devices without layout geometry, "
                             f"which the resistance extraction depends on: {', '.join(created_devices)}. "
                             f"They were created by the LVS script rather than extracted from the layout, "
                             f"e.g. to replace extracted devices with another device class")

        dd = {}

        shapes_converter = ShapesConverter(dbu=self.dbu)

        # (device class, terminal, LVS layer) -> device names
        devices_by_unknown_terminal_layer: Dict[Tuple[str, str, str], List[str]] = defaultdict(list)
        # (device class, terminal) -> device names
        devices_by_unconnected_terminal: Dict[Tuple[str, str], List[str]] = defaultdict(list)

        terminal_refs = self.terminal_refs

        for d_kly in self.top_circuit.each_device():
            # https://www.klayout.de/doc-qt5/code/class_Device.html
            d_kly: kdb.Device

            d = device_pb2.Device()
            d.id = d_kly.id()
            d.device_name = d_kly.expanded_name()
            d.device_class_name = d_kly.device_class().name
            d.device_abstract_name = d_kly.device_abstract.name

            for pd in d_kly.device_class().parameter_definitions():
                p = d.parameters.add()
                p.id = pd.id()
                p.name = pd.name
                p.value = d_kly.parameter(pd.id())

            for td in d_kly.device_class().terminal_definitions():
                n: Optional[kdb.Net] = d_kly.net_for_terminal(td.id())
                if n is None:
                    # NOTE: the LVS netlist leaves the terminal unconnected, as its shapes touch no conductor
                    #       (e.g. the bulk of a sky130A varactor without a ptap ring around it),
                    #       so the RC netlist leaves it unconnected too
                    devices_by_unconnected_terminal[(d.device_class_name, td.name)].append(d.device_name)
                    continue
                net_name = n.name or f"${n.cluster_id}"

                for nt in terminal_refs[(d_kly.id(), td.id())]:
                    terminal = d.terminals.add()
                    terminal.device_id = d.id
                    terminal.terminal_id = td.id()
                    terminal.name = td.name
                    terminal.net_name = net_name
                    shapes_by_layer_index = self.shapes_of_terminal(d_kly, nt)
                    if self.is_mosfet_gate_terminal(d_kly.device_class(), td.id(), shapes_by_layer_index):
                        terminal.kind = device_pb2.Device.Terminal.KIND_MOSFET_GATE
                    elif self.is_mim_capacitor_plate_terminal(d_kly, td.id()):
                        terminal.kind = device_pb2.Device.Terminal.KIND_MIM_CAPACITOR_PLATE

                    # NOTE: where the tech info has no layer for the LVS layer of the terminal
                    #       (e.g. the ports of a MOM cap, the metal pins within its marker),
                    #       the terminal is where it overlaps or abuts a conductor of its net,
                    #       which LVS connected it to (e.g. the metal of the pins)
                    regions, unconnected_layers = device_terminal_regions(
                        terminal_shapes=((self.lvsdb.layer_name(idx), shapes)
                                         for idx, shapes in shapes_by_layer_index.items()),
                        region_on_net=partial(self.terminal_region_on_net, net_name=net_name),
                        tech=self.tech,
                        blackbox_devices=self.blackbox_devices,
                    )
                    for gds_pair, region in regions:
                        region_by_layer = terminal.region_by_layer.add()
                        # NOTE: the annotated layout has a layer for each LVS layer, so several for a GDS pair
                        #       (e.g. poly_con and poly_vpp), but the resistance extraction has the wires
                        #       of a GDS pair on one of them, so the terminal must be on that one to be a port
                        region_by_layer.layer.id = self.annotated_layout.layer(*gds_pair)
                        region_by_layer.layer.canonical_layer_name = self.tech.canonical_layer_name_by_gds_pair[gds_pair]
                        shapes_converter.klayout_region_to_pb(region, region_by_layer.region)
                    for lvs_layer_name in unconnected_layers:
                        key = (d.device_class_name, td.name, lvs_layer_name)
                        devices_by_unknown_terminal_layer[key].append(d.device_name)

            dd[d.device_name] = d

        if devices_by_unconnected_terminal:
            warning("These device terminals are unconnected in the LVS netlist, "
                    "so they stay unconnected in the extracted netlist:\n" +
                    '\n'.join(f"  - {device_class} terminal {terminal}: {device_list(device_names)}"
                              for (device_class, terminal), device_names
                              in sorted(devices_by_unconnected_terminal.items())))

        # NOTE: a terminal without a node stays on its net, which a node of the resistance network carries
        #       (#211 §6), so it misses only the resistance to where it is
        if devices_by_unknown_terminal_layer:
            warning("The resistance network has no nodes for these device terminals, "
                    "as the tech info has no layer for their LVS layer, "
                    "and they neither overlap nor abut a conductor of their net "
                    "(e.g. a terminal on the substrate or a well):\n" +
                    '\n'.join(f"  - {device_class} terminal {terminal} on LVS layer {lvs_layer}: "
                              f"{device_list(device_names)}"
                              for (device_class, terminal, lvs_layer), device_names
                              in sorted(devices_by_unknown_terminal_layer.items())))

        return dd

    def terminal_region_on_net(self,
                               terminal_shapes: kdb.Region,
                               net_name: str) -> Optional[Tuple[GDSPair, kdb.Region]]:
        """
        :return: the part of the terminal shapes on the conductor of its net they overlap most,
                 the lowest of equals, else the strip of 1 dbu of the conductor of its net they abut most
                 (e.g. the ports of an IHP inductor, within its marker, at the ends of their leads outside it,
                 which LVS joins by a pin layer over both), or None if they neither overlap nor abut
                 a conductor of their net

        NOTE: one conductor, as the ports of a terminal are one node, which would short the resistance
              between the conductors (e.g. a pin on the top metal of a MOM cap, over the fingers below)
        """
        lvsdb_layer_indexes = self.lvsdb.layer_indexes()
        bbox = terminal_shapes.bbox()
        net_shapes_by_gds_pair: Dict[GDSPair, kdb.Region] = {}
        for gds_pair in self.tech.process_conductor_gds_pairs:
            lyr = self.extracted_layers.get(gds_pair, None)
            if lyr is None:
                continue
            net_shapes = kdb.Region()
            for sl in lyr.source_layers:
                computed_layer_info = self.tech.computed_layer_info_by_name[sl.lvs_layer_name]
                if computed_layer_info.kind == tech_pb2.ComputedLayerInfo.Kind.KIND_PIN:
                    continue
                annotated_layer_index = self.layer_index_map[lvsdb_layer_indexes[sl.index]]
                # NOTE: the shapes near the terminal only, the net may be huge (e.g. a supply)
                iter = self.annotated_top_cell.begin_shapes_rec_touching(annotated_layer_index, bbox)
                while not iter.at_end():
                    shape = iter.shape()
                    if shape.property('net') == net_name and not shape.is_text():
                        net_shapes.insert(iter.trans() * shape.polygon)
                    iter.next()
            net_shapes_by_gds_pair[gds_pair] = net_shapes

        return terminal_region_on_conductor(terminal_shapes, net_shapes_by_gds_pair)

    def label_layers(self) -> Iterator[Tuple[GDSPair, KLayoutExtractedLayerInfo]]:
        """
        Each drawn layer of the tech info, of the labels (see labels_of_layer), with each of its extracted LVS layers,
        which the pins of the labels are on (see pin_pb2)
        """
        for lvs_gds_pair, lyr_info in self.extracted_layers.items():
            canonical_layer_name = self.tech.canonical_layer_name_by_gds_pair[lvs_gds_pair]
            # NOTE: LVS GDS Pair differs from real GDS Pair,
            #       as in some cases we want to split a layer into different regions (ptap vs ntap, cap vs ncap)
            #       so invent new datatype numbers, like adding 100 to the real GDS datatype
            gds_pair = self.tech.gds_pair_for_layer_name.get(canonical_layer_name, None)
            if gds_pair is None:
                continue
            if gds_pair not in self.tech.layer_info_by_gds_pair:
                continue

            for lyr in lyr_info.source_layers:
                yield gds_pair, lyr

    def pin_pb2(self, label: kdb.Text, net_name: Optional[NetName], lyr: KLayoutExtractedLayerInfo) -> pin_pb2.Pin:
        """
        The label as a pin of the net, on the layer of the LVS layer
        """
        # NOTE: because we want more like a point as a junction
        #       and folx create huge pins (covering the whole metal)
        #       we create our own "mini squares"
        #    (ResistorExtractor will subtract the pins from the metal polygons,
        #     so in the extreme case the polygons could become empty)

        pin = pin_pb2.Pin()
        pin.label = label.string
        if net_name is not None:
            pin.net_name = net_name

        pos = label.position()

        canonical_layer_name = self.tech.canonical_layer_name_by_gds_pair[lyr.gds_pair]
        lvs_layer_name = self.tech.computed_layer_info_by_gds_pair[lyr.gds_pair].layer_info.name
        pin.layer.id = self.annotated_layout.layer(*lyr.gds_pair)
        pin.layer.canonical_layer_name = canonical_layer_name
        pin.layer.lvs_layer_name = lvs_layer_name

        pin.label_point.x = pos.x
        pin.label_point.y = pos.y
        pin.label_point.net = pin.net_name
        return pin

    @cached_property
    def pins_pb2_by_layer(self) -> Dict[GDSPair, List[pin_pb2.Pin]]:
        """
        The labels on pin shapes, as pins of the nets of the pin shapes
        """
        d = defaultdict(list)

        for gds_pair, lyr in self.label_layers():
            pins = self.pins_of_layer(gds_pair)
            labels = self.labels_of_layer(gds_pair)

            # NOTE: the pins at a label are found by their boxes, rather than by going through all pins
            #       for each label, which is quadratic in the number of pins (e.g. the ones of standard cells)
            pin_polygons: List[kdb.PolygonWithProperties] = list(pins.each())
            pin_boxes = kdb.Shapes()
            for pin_index, p in enumerate(pin_polygons):
                pin_boxes.insert(kdb.BoxWithProperties(p.bbox(), {'pin_index': pin_index}))

            pin_labels: kdb.Texts = labels & pins
            for l in pin_labels:
                l: kdb.Text
                pos = l.position()

                # NOTE: the first pin the label is inside of
                net_name: Optional[NetName] = None
                for pin_index in sorted(shape.property('pin_index')
                                        for shape in pin_boxes.each_touching(kdb.Shapes.SAll, kdb.Box(pos, pos))):
                    p = pin_polygons[pin_index]
                    if p.inside(pos):
                        net_name = p.property('net')
                        break

                d[gds_pair].append(self.pin_pb2(l, net_name, lyr))

        return d

    @cached_property
    def text_label_pins_pb2_by_layer(self) -> Dict[GDSPair, List[pin_pb2.Pin]]:
        """
        The labels without a pin shape (text labels) on metal, as pins of the nets of the metal they are on

        NOTE: a text label names its net, but makes no port of it (see make_pins_of_pin_labels),
              like a label of the text layer of Magic (e.g. MET1TXT of sky130A), rather than of its pin layer

        NOTE: on metal only: a label on a well joins it to its net by its name rather than at the label
              (e.g. VPB of a standard cell), so the well is ideal there (see RExtractor.isolated_well_node_ids)
        """
        d = defaultdict(list)

        for gds_pair, lyr in self.label_layers():
            if self.tech.layer_info_by_gds_pair[gds_pair].purpose != tech_pb2.LayerInfo.Purpose.PURPOSE_METAL:
                continue
            labels = self.labels_of_layer(gds_pair)
            pins = self.pins_of_layer(gds_pair)
            # NOTE: KLayout 0.30.12 takes out all texts, rather than none, where there are no polygons to take out
            text_labels: kdb.Texts = labels if pins.is_empty() else labels - pins
            for l in text_labels:
                l: kdb.Text
                d[gds_pair].append(self.pin_pb2(l, self.net_at(gds_pair, l.position()), lyr))

        return d

    def port_pins_pb2(self) -> List[pin_pb2.Pin]:
        """
        The labels of the ports: those on pin shapes (see pins_pb2_by_layer), and those without one (see
        text_label_pins_pb2_by_layer) that name a net that has a port anyway (e.g. as it has devices),
        but that no label on a pin shape that can be a port names, so that the label is the node of that port,
        rather than a device terminal (#405)

        NOTE: a label without a pin shape stands in for a missing pin label only: beside a pin label that names
              the net, it would short the metal to that one (of its name) or be a port of its own (of another name)

        NOTE: of the ports of the top circuit as prepared (see prepare_extraction)
        """
        pins = [pin for pin_list in self.pins_pb2_by_layer.values() for pin in pin_list]
        nets_named_by_pins = {pin.net_name for pin in pins
                              if self.pin_can_be_port(pin) and label_names_net(pin.label, pin.net_name)}
        for pin_list in self.text_label_pins_pb2_by_layer.values():
            for pin in pin_list:
                net = self.top_circuit.net_by_name(pin.net_name) if pin.net_name else None
                if net is not None and net.pin_count() > 0 and pin.net_name not in nets_named_by_pins and \
                        label_names_net(pin.label, pin.net_name):
                    pins.append(pin)
        return pins

    def port_labels_by_net_name(self) -> Dict[NetName, List[Label]]:
        """
        The labels of the ports of the nets of several (see Circuit.Net.port_labels of the connectivity snapshot),
        by net name: of the labels of the ports (see port_pins_pb2) that can be ports and that KLayout named
        the net after, as the resistor networks keep them (see keep_pins_of_top_circuit), so that a net
        has the same ports in every mode (#1063). Not a label in a subcell on a net that KLayout left unnamed,
        which kpex names after them (e.g. a,b, see name_nets_after_subcell_labels), one port of that name
        """
        labels: Dict[NetName, Set[Label]] = defaultdict(set)
        for pin in self.port_pins_pb2():
            if pin.net_name and self.pin_can_be_port(pin) and \
                    label_names_net(pin.label, self.klayout_net_names.get(pin.net_name, pin.net_name)):
                labels[pin.net_name].add(pin.label)
        return {net_name: sorted(net_labels) for net_name, net_labels in sorted(labels.items()) if len(net_labels) > 1}

    def net_at(self, gds_pair: GDSPair, point: kdb.Point) -> Optional[NetName]:
        """
        :return: the net of the shape of the GDS pair that the point is inside of (e.g. of the metal at a label),
                 as the shapes of the layer have it (see shapes_of_layer), None if there is none

        NOTE: by the shapes at the point, rather than by going through all shapes of the layer,
              which a large layout has millions of
        """
        lvsdb_layer_indexes = self.lvsdb.layer_indexes()
        for sl in self.source_layers(gds_pair):
            annotated_layer_index = self.layer_index_map[lvsdb_layer_indexes[sl.index]]
            iter = self.annotated_top_cell.begin_shapes_rec_touching(annotated_layer_index, kdb.Box(point, point))
            while not iter.at_end():
                shape = iter.shape()
                if not shape.is_text() and (iter.trans() * shape.polygon).inside(point):
                    return shape.property('net')
                iter.next()
        return None
