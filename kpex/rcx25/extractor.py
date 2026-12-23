#! /usr/bin/env python3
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

from typing import Optional, TYPE_CHECKING

import klayout.db as kdb

from ..common.artifacts import ArtifactError
from ..common.connectivity_snapshot import (
    snapshot_device_name, snapshot_net_names, snapshot_port_labels_by_net_name, snapshot_substrate_net_name,
    snapshot_top_circuit,
)
from ..klayout.extraction_geometry import ExtractionGeometryRegions
from ..log import (
    debug,
    get_log_level,
    LogLevel,
    warning,
    error,
    info,
    subproc,
    rule
)
from ..tech_info import TechInfo
from ..types import DEVICE_CAPACITOR_PLATE_PROPERTY, GDSPair, LVSLayerName
from ..util.peak_memory import log_peak_memory
from .extraction_results import *
from .c._diagnostics import CapacitanceDiagnostics
from .extraction_reporter import ExtractionReporter, ReportRequest
from .exclusion import BlockKind, CutLayers, ExcludedBlock, Exclusions, listed_names
from .netlist_expander import RCX25NetlistExpander
from .pex_mode import PEXMode
from .side_halo import side_halo_grid, substrate_margin
from kpex.rcx25.c.device_capacitor_plates import DeviceCapacitorPlates
from kpex.rcx25.c.device_capacitance_checks import DeviceCapacitanceChecks
from kpex.rcx25.c.overlap_extractor import OverlapExtractor
from kpex.rcx25.c.sidewall_and_fringe_extractor import SidewallAndFringeExtractor

import kpex_protobuf.kpex.tech.tech_pb2 as tech_pb2

if TYPE_CHECKING:
    from .r.r_extractor import RExtractor
    from kpex_protobuf.kpex.connectivity.connectivity_snapshot_pb2 import Circuit
    from kpex_protobuf.kpex.request.pex_request_pb2 import RExtractionRequest
    from kpex_protobuf.kpex.tech.tech_selection_pb2 import TechnologySelectionRecord


class CExtractionTechError(Exception):
    """
    The tech info can't model the capacitances of the layout
    """
    pass


def is_on_tap(lvs_layer_name: LVSLayerName, tech_info: TechInfo) -> bool:
    LP = tech_pb2.LayerInfo.Purpose
    computed_layer_info = tech_info.computed_layer_info_by_name.get(lvs_layer_name, None)
    return computed_layer_info is not None and \
        computed_layer_info.layer_info.purpose in (LP.PURPOSE_NTAP, LP.PURPOSE_PTAP, LP.PURPOSE_NTAP_OR_PTAP)


def is_on_well(lvs_layer_name: LVSLayerName, tech_info: TechInfo) -> bool:
    LP = tech_pb2.LayerInfo.Purpose
    computed_layer_info = tech_info.computed_layer_info_by_name.get(lvs_layer_name, None)
    return computed_layer_info is not None and \
        computed_layer_info.layer_info.purpose in (LP.PURPOSE_NWELL, LP.PURPOSE_PWELL, LP.PURPOSE_DNWELL)


def devices_of_cut_cells(exclusions: Exclusions, geometry: ExtractionGeometryRegions) -> Dict[int, int]:
    """
    :param geometry: of the extraction, with its connectivity snapshot and tech info
    :return: the devices of the top circuit within the cut cells by their IDs, with the indexes of their blocks:
             those that a cell draws, by the layers that LVS makes them from (see TechInfo.device_gds_pairs),
             at their terminals, but those on the substrate, and on a tap, which goes on beyond the cell,
             unless the device is a tap (see CutCellInstance.draws_device)

    NOTE: by geometry, as the LVS netlist is flat
    """
    cut_block_indexes = {index for index, block in enumerate(exclusions.blocks) if block.kind == BlockKind.CUT}
    if not cut_block_indexes:
        return {}

    tech_info = geometry.tech
    substrate_lvs_layer_names = set(tech_info.tech.substrate.lvs_layer_names)
    device_classes = {device_class.id: device_class for device_class in geometry.snapshot.device_classes}
    gds_pairs_by_class: Dict[str, Optional[Set[GDSPair]]] = {}
    blocks: Dict[int, int] = {}
    for device in snapshot_top_circuit(geometry.snapshot).devices:
        device_class = device_classes[device.device_class_id]
        class_name = device_class.name
        if class_name not in gds_pairs_by_class:
            gds_pairs_by_class[class_name] = tech_info.device_gds_pairs(class_name)
        gds_pairs = gds_pairs_by_class[class_name]
        if gds_pairs is None:
            continue

        terminals: List[kdb.Region] = []
        on_taps: List[kdb.Region] = []
        is_a_tap = True
        bbox = kdb.Box()
        for terminal_index in range(len(device_class.terminal_names)):
            for lvs_layer_name, shapes in geometry.terminal_shapes(device.id, terminal_index):
                if shapes.is_empty() or lvs_layer_name in substrate_lvs_layer_names:
                    continue
                if is_on_tap(lvs_layer_name, tech_info):
                    on_taps.append(shapes)
                    continue
                terminals.append(shapes)
                bbox += shapes.bbox()
                is_a_tap &= is_on_well(lvs_layer_name, tech_info)
        if is_a_tap:
            terminals += on_taps
            for shapes in on_taps:
                bbox += shapes.bbox()

        block_index = next((index for index in exclusions.block_indexes_touching(bbox)
                            if index in cut_block_indexes
                            and exclusions.blocks[index].cell_instance.draws_device(gds_pairs, terminals)), None)
        if block_index is not None:
            blocks[device.id] = block_index

    unknown_classes = sorted(name for name, gds_pairs in gds_pairs_by_class.items() if gds_pairs is None)
    if unknown_classes:
        warning(f"The tech info doesn't tell what LVS makes these device classes from, so the netlist keeps "
                f"their devices, also of the cut cells: {', '.join(unknown_classes)}")
    return blocks


def add_filled_diffusion_to_cut_cells(exclusions: Exclusions, geometry: ExtractionGeometryRegions):
    """
    The cut cells stand for what LVS computes of their devices where the layout draws no diffusion,
    e.g. the drain of an LDMOS, across the gap to its gate

    :param geometry: of the extraction, with its connectivity snapshot and tech info
    """
    tech_info = geometry.tech
    diffusion_layer_names = set(tech_info.process_diffusion_layer_names)
    diffusion_gds_pairs = CutLayers.of_tech(tech_info).diffusion_gds_pairs
    terminal_counts = {device_class.id: len(device_class.terminal_names)
                       for device_class in geometry.snapshot.device_classes}
    for device in snapshot_top_circuit(geometry.snapshot).devices:
        block_index = exclusions.removed_device_blocks.get(device.id, None)
        if block_index is None:
            continue
        instance = exclusions.blocks[block_index].cell_instance
        for terminal_index in range(terminal_counts[device.device_class_id]):
            for lvs_layer_name, shapes in geometry.terminal_shapes(device.id, terminal_index):
                computed_layer_info = tech_info.computed_layer_info_by_name.get(lvs_layer_name, None)
                layer_name = computed_layer_info.original_layer_name if computed_layer_info is not None else None
                # NOTE: not the box of a ring (e.g. the collector of a Schottky diode), which is no gap of a device
                if layer_name in diffusion_layer_names and not is_on_tap(lvs_layer_name, tech_info):
                    filled = shapes - instance.shapes_of_layout(diffusion_gds_pairs, shapes.bbox())
                    if not filled.is_empty():
                        exclusions.add_to_cut_cell(block_index, layer_name, filled)


def net_shapes_by_conductor_layer(geometry: ExtractionGeometryRegions,
                                  net_name: NetName) -> Dict[LayerName, kdb.Region]:
    """
    :return: the shapes of the net by layer of the process stack (its diffusion and metal layers),
             and by layer of its wells
    """
    tech_info = geometry.tech
    lvs_layer_names_by_gds_pair = geometry.lvs_layer_names_by_gds_pair
    well_gds_pairs = [gds_pair for gds_pair, lvs_layer_names in lvs_layer_names_by_gds_pair.items()
                      if any(is_on_well(lvs_layer_name, tech_info) for lvs_layer_name in lvs_layer_names)]
    shapes_by_layer: Dict[LayerName, kdb.Region] = {}
    for gds_pair in [*tech_info.process_conductor_gds_pairs, *well_gds_pairs]:
        shapes = kdb.Region()
        for lvs_layer_name in lvs_layer_names_by_gds_pair.get(gds_pair, []):
            net_shapes = geometry.shapes_by_net_name(lvs_layer_name, (net_name,)).get(net_name, None)
            if net_shapes is not None:
                shapes += net_shapes
        if not shapes.is_empty():
            shapes_by_layer[tech_info.canonical_layer_name_by_gds_pair[gds_pair]] = shapes
    return shapes_by_layer


def prepare_exclusions(exclusions: Exclusions, geometry: ExtractionGeometryRegions):
    """
    Finds the devices of the cut cells, by the cells of the layout, and the nets within the exclusion blocks that
    nothing connects to the netlist, and warns of what the extraction leaves out with the markers beyond what they
    stand for

    :param geometry: of the extraction, with its connectivity snapshot and tech info
    """
    if not exclusions.blocks:
        return
    exclusions.removed_device_blocks = devices_of_cut_cells(exclusions, geometry)
    if exclusions.removed_device_blocks:
        add_filled_diffusion_to_cut_cells(exclusions, geometry)
    prepare_nets_of_exclusions(exclusions, geometry)


def prepare_nets_of_exclusions(exclusions: Exclusions, geometry: ExtractionGeometryRegions):
    """
    Finds the nets within the exclusion blocks that nothing connects to the netlist, and warns of what the extraction
    leaves out with the markers beyond what they stand for, also of exclusions saved without the layout
    (see restore_exclusions)

    :param exclusions: with their blocks and the devices of their cut cells
    :param geometry: of the extraction, with its connectivity snapshot and tech info
    """
    if not exclusions.blocks:
        return
    if exclusions.removed_device_blocks:
        info(f"The netlist leaves out the {len(exclusions.removed_device_blocks)} devices of the cut cells")

    tech_info = geometry.tech
    K = tech_pb2.ComputedLayerInfo.Kind
    layers_within: Dict[NetName, Set[LayerName]] = defaultdict(set)
    layers_within_markers: Dict[NetName, Set[LayerName]] = defaultdict(set)
    nets_outside: Set[NetName] = set()
    nets_outside_markers: Set[NetName] = set()
    # NOTE: not the wells and the substrate below the markers, which are in the models of what they stand for
    for gds_pair in tech_info.process_conductor_gds_pairs:
        lvs_layer_names = geometry.lvs_layer_names_by_gds_pair.get(gds_pair, None)
        if lvs_layer_names is None:
            continue
        layer_name = tech_info.canonical_layer_name_by_gds_pair[gds_pair]
        mask = exclusions.mask(layer_name)
        marker_mask = exclusions.mask(layer_name, kind=BlockKind.MARKER)
        for lvs_layer_name in lvs_layer_names:
            kind = tech_info.computed_layer_info_by_name[lvs_layer_name].kind
            if kind in (K.KIND_PIN, K.KIND_LABEL):
                continue
            for net_name, shapes in geometry.shapes_by_net_name(lvs_layer_name).items():
                for region, within, outside in ((mask, layers_within, nets_outside),
                                                (marker_mask, layers_within_markers, nets_outside_markers)):
                    box = shapes.bbox()
                    if not box.touches(region.bbox()):
                        outside.add(net_name)
                        continue
                    near = exclusions.regions.near(region, box)
                    if not (shapes & near).is_empty():
                        within[net_name].add(layer_name)
                    if not (shapes - near).is_empty():
                        outside.add(net_name)

    circuit = snapshot_top_circuit(geometry.snapshot)
    device_classes = {device_class.id: device_class for device_class in geometry.snapshot.device_classes}
    whiteboxed_class_ids = set() if geometry.blackbox_devices else \
        {device_class.id for device_class in geometry.snapshot.device_classes
         if RCX25NetlistExpander.is_whiteboxed(device_class.name, tech_info.device_models)}

    def is_removed(device: Circuit.Device) -> bool:
        return device.id in exclusions.removed_device_blocks or device.device_class_id in whiteboxed_class_ids

    net_ids_by_name = {net.name: net.id for net in circuit.nets}
    # the nets of the ports of the circuit and its subcircuit instances, and of the terminals of the devices it keeps
    connected_net_ids = {port.net_id for port in circuit.ports} | \
                        {net_id for instance in circuit.subcircuit_instances for net_id in instance.port_net_ids} | \
                        {net_id for device in circuit.devices if not is_removed(device)
                         for net_id in device.terminal_net_ids}

    def is_connected(net_name: NetName) -> bool:
        net_id = net_ids_by_name.get(net_name, None)
        return net_id is None or net_id in connected_net_ids

    exclusions.floating_net_names = {net_name for net_name in layers_within
                                     if net_name not in nets_outside and not is_connected(net_name)}

    nets_across = sorted(net_name for net_name in layers_within_markers if net_name in nets_outside_markers)
    if nets_across:
        listed_count = 20
        warning("These nets are partly within exclusion markers, so the extraction leaves out their parasitics "
                "there, for the model of what the markers stand for (a wire across a marker loses them too):\n" +
                '\n'.join(f"  - {net_name}: {', '.join(sorted(layers_within_markers[net_name]))}"
                           for net_name in nets_across[:listed_count]) +
                (f"\n  - and {len(nets_across) - listed_count} more" if len(nets_across) > listed_count else ''))
    if exclusions.floating_net_names:
        info(f"Nothing connects these nets within exclusion markers to the netlist, "
             f"so their capacitances to the rest of the layout go to the substrate: "
             f"{listed_names(sorted(exclusions.floating_net_names))}")

    substrate_lvs_layer_names = set(tech_info.tech.substrate.lvs_layer_names)

    def is_plate_within(block: ExcludedBlock, lvs_layer_name: LVSLayerName, shapes: kdb.Region) -> bool:
        computed_layer_info = tech_info.computed_layer_info_by_name.get(lvs_layer_name, None)
        region = block.region if computed_layer_info is None \
            else block.region_of(computed_layer_info.original_layer_name)
        return region is not None and not (shapes & exclusions.regions.near(region, shapes.bbox())).is_empty()

    def has_plates_within_a_block(device: Circuit.Device) -> bool:
        """
        NOTE: all of them, as what a capacitance is left out by has both of its plates within one block
        """
        plates: List[List[Tuple[LVSLayerName, kdb.Region]]] = []
        box = kdb.Box()
        for terminal_index in range(len(device_classes[device.device_class_id].terminal_names)):
            plate: List[Tuple[LVSLayerName, kdb.Region]] = []
            for lvs_layer_name, shapes in geometry.terminal_shapes(device.id, terminal_index):
                if not shapes.is_empty() and lvs_layer_name not in substrate_lvs_layer_names:
                    plate.append((lvs_layer_name, shapes))
                    box += shapes.bbox()
            if plate:
                plates.append(plate)
        return any(block.capacitance_pair is None and
                   all(any(is_plate_within(block, *part) for part in plate) for plate in plates)
                   for block in exclusions.blocks_touching(box))

    lost_devices = [snapshot_device_name(device) for device in circuit.devices
                    if device.device_class_id in whiteboxed_class_ids
                    and device.id not in exclusions.removed_device_blocks
                    and has_plates_within_a_block(device)]
    if lost_devices:
        warning(f"The netlist loses these devices within exclusion markers, as white-box mode (--blackbox n) "
                f"removes them, and the capacitances of their plates are left out, use --blackbox y to keep them: "
                f"{listed_names(sorted(lost_devices))}")


def warn_of_ports_without_nodes(exclusions: Exclusions, netlist_description: str):
    """
    :param netlist_description: of a netlist with one node per net
    """
    if any(block.ports for block in exclusions.blocks):
        warning(f"{netlist_description} has one node per net, so the netlist has no ports where nets enter "
                f"what is left out, use --mode R or RC of the 2.5D engine to connect a model")


class RCX25Extractor:
    def __init__(self,
                 geometry: ExtractionGeometryRegions,
                 pex_mode: PEXMode,
                 scale_ratio_to_fit_halo: bool,
                 r_extractor: Optional[RExtractor] = None,
                 r_request: Optional[RExtractionRequest] = None,
                 exclusions: Optional[Exclusions] = None,
                 device_capacitance_checks: Optional[DeviceCapacitanceChecks] = None,
                 *,
                 recorded_technology: Optional[TechnologySelectionRecord],
                 report: Optional[ReportRequest] = None,
                 process_count: int = 1):
        """
        :param geometry: the validated geometry, connectivity snapshot and resolved technology
        :param recorded_technology: the selection recorded with the inputs. Pass None only for inputs
                                    prepared together in memory from the same technology.
        :param r_extractor: only for R and RC modes, prepared with the same exclusions
        :param r_request: only for R and RC modes, of the same layout (see prepare_r_extraction_request)
        :param exclusions: what a model has the parasitics of (see exclusion.py), after prepare_exclusions
        :param report: to write, of what the mode extracts. Without it, nothing of a report is made, not even in memory
        :param process_count: that the capacitances can use at most (see OverlapExtractor and
                              SweptEdgeExtractor.extract). With more than one, the script that Python runs needs the
                              usual guard by __name__, as each imports it
        """
        if recorded_technology is not None and not geometry.tech.matches_recorded_technology(recorded_technology):
            selection = geometry.tech.selection
            actual = (f"{selection.technology_id} (SHA256 {selection.resolved_technology_sha256})"
                      if selection is not None else "no catalog selection")
            raise ArtifactError(f"Extraction inputs require technology {recorded_technology.technology_id} "
                                f"(SHA256 {recorded_technology.resolved_technology_sha256}), got {actual}")
        if pex_mode.need_resistance() and (r_extractor is None or r_request is None):
            raise ValueError(f"Mode {pex_mode} requires a resistance extractor and its request")
        if not pex_mode.need_resistance() and (r_extractor is not None or r_request is not None):
            raise ValueError(f"Mode {pex_mode} does not use a resistance extractor")
        if report is not None and (report.resistances and not pex_mode.need_resistance()
                                   or report.capacitances and not pex_mode.need_capacitance()):
            raise ValueError(f"Mode {pex_mode} does not extract all that the report has: {report}")
        self.r_extractor = r_extractor
        self.r_request = r_request
        self.geometry = geometry
        self.substrate_net_name = snapshot_substrate_net_name(geometry.snapshot)
        self.pex_mode = pex_mode
        self.scale_ratio_to_fit_halo = scale_ratio_to_fit_halo
        self.tech_info = geometry.tech
        self.report = report
        self.exclusions = exclusions
        self.device_capacitance_checks = device_capacitance_checks
        self.process_count = process_count

        if "PolygonWithProperties" not in kdb.__all__:
            raise Exception("KLayout version does not support properties (needs 0.30 at least)")

    # TODO: remove this function by inlining
    def gds_pair(self, layer_name) -> Optional[GDSPair]:
        return self.tech_info.gds_pair(layer_name)

    def shapes_of_layer(self, layer_name: str, mark_device_capacitor_plates: bool = False) -> Optional[kdb.Region]:
        gds_pair = self.gds_pair(layer_name=layer_name)
        if not gds_pair:
            return None

        shapes = self.geometry.shapes_of_layer(gds_pair=gds_pair,
                                               mark_device_capacitor_plates=mark_device_capacitor_plates)
        if not shapes:
            debug(f"Nothing extracted for layer {layer_name}")

        return shapes

    def substrate_region(self) -> kdb.Region:
        """
        The substrate below the layout (and its halo), the bottom plate of the capacitances to the substrate,
        split into its wells, of the nets of the wells (e.g. VDD), and the rest, of the substrate net
        (e.g. VSS or sky130_gnd, see KLayoutExtractionContext.substrate_net_name)

        NOTE: with --blackbox, its shapes are plates of the capacitor devices with a terminal on the substrate
              (e.g. a VPP cap), see DeviceCapacitorPlates
        """
        side_halo_um = self.tech_info.tech.process_parasitics.side_halo
        rest = kdb.Region(self.geometry.layout_bounds.enlarged(
            substrate_margin(side_halo_grid(side_halo_um, self.geometry.dbu))))

        # NOTE: the channels of the transistors aren't substrate the gate poly couples to,
        #       their capacitances are the transistor models' (#290)
        rest -= self.geometry.mos_channels

        substrate_region = kdb.Region()
        substrate_region.enable_properties()

        plate_properties = {DEVICE_CAPACITOR_PLATE_PROPERTY: True} if self.geometry.blackbox_devices else {}

        def insert(region: kdb.Region, net_name: NetName):
            for polygon in region.each():
                substrate_region.insert(kdb.PolygonWithProperties(polygon.downcast(),
                                                                  {'net': net_name, **plate_properties}))

        # NOTE: where wells overlap (e.g. an nwell within a deep nwell), the first one is at the surface
        for well_layer_name in self.tech_info.tech.substrate.well_lvs_layer_names:
            gds_pair = self.gds_pair(layer_name=well_layer_name)
            if gds_pair is None:
                continue
            # NOTE: the well's LVS layer only, not the others of its GDS pair (e.g. the pwell around an isolated pwell)
            wells = self.geometry.shapes_of_layer(gds_pair=gds_pair, lvs_layer_names=[well_layer_name])
            if wells is None:
                continue
            for well in wells.merged().each():  # NOTE: merged per net
                well_region = kdb.Region(well.downcast()) & rest
                rest -= well_region
                insert(well_region, well.property('net'))

        insert(rest, self.substrate_net_name)
        return substrate_region

    def extract(self) -> ExtractionResults:
        extraction_results = ExtractionResults()

        # TODO: for now, we always flatten and have only 1 cell
        cell_name = snapshot_top_circuit(self.geometry.snapshot).name
        reporter = ExtractionReporter(cell_name=cell_name, dbu=self.geometry.dbu) if self.report is not None else None
        reports_capacitances = self.report is not None and self.report.capacitances
        diagnostics = CapacitanceDiagnostics(
            contributions=reports_capacitances,
            edge_neighborhoods=reports_capacitances and get_log_level() == LogLevel.DEBUG)
        # NOTE: in RC mode, the capacitances go onto the resistor network, by their geometry
        cell_extraction_results = CellExtractionResults(
            cell_name=cell_name,
            distribute_by_geometry=self.pex_mode == PEXMode.RC,
            substrate_layer_name=self.tech_info.internal_substrate_layer_name,
            substrate_net_name=self.substrate_net_name,
            substrate_well_layer_names=self.tech_info.substrate_well_layer_names,
            exclusions=self.exclusions,
            circuit_net_names=snapshot_net_names(self.geometry.snapshot),
            circuit_port_labels=snapshot_port_labels_by_net_name(self.geometry.snapshot),
        )

        # Explicitly log the stacktrace here, because otherwise Exceptions 
        # raised in the callbacks of *NeighborhoodVisitors can cause RuntimeErrors
        # that are not traceable beyond the Region.complex_op() calls
        try:
            self.extract_cell(results=cell_extraction_results,
                              reporter=reporter,
                              diagnostics=diagnostics)
        except RuntimeError as e:
            import traceback
            print(f"Caught a RuntimeError: {e}")
            traceback.print_exc()
            raise

        extraction_results.cell_extraction_results[cell_name] = cell_extraction_results

        if reporter is not None:
            reporter.output_capacitance_diagnostics(diagnostics)
            reporter.save(self.report.path)

        return extraction_results

    def extract_cell(self,
                     results: CellExtractionResults,
                     reporter: Optional[ExtractionReporter],
                     diagnostics: CapacitanceDiagnostics):
        dbu = self.geometry.dbu

        if self.exclusions is not None and not self.pex_mode.need_resistance():
            warn_of_ports_without_nodes(self.exclusions, f"--mode {self.pex_mode}")
        # ------------------------------------------------------------------------

        layer_regions_by_name: Dict[LayerName, kdb.Region] = defaultdict(kdb.Region)

        all_region = kdb.Region()
        all_region.enable_properties()

        layer_regions_by_name[self.tech_info.internal_substrate_layer_name] = self.substrate_region()

        # NOTE: the diffusion (the source/drain of the transistors) is above the substrate, which it shields,
        #       and below the metal layers, of whose capacitances it's the bottom plate
        for diffusion_layer in self.tech_info.process_diffusion_layers:
            diffusion_shapes = self.shapes_of_layer(diffusion_layer.name)
            if diffusion_shapes is not None:
                diffusion_shapes.enable_properties()
                gds_pair = self.gds_pair(diffusion_layer.name)
                canonical_layer_name = self.tech_info.canonical_layer_name_by_gds_pair[gds_pair]
                layer_regions_by_name[canonical_layer_name] += diffusion_shapes
                layer_regions_by_name[canonical_layer_name].enable_properties()

        via_name_below_layer_name: Dict[LayerName, Optional[LayerName]] = {}
        via_name_above_layer_name: Dict[LayerName, Optional[LayerName]] = {}
        via_regions_by_via_name: Dict[LayerName, kdb.Region] = defaultdict(kdb.Region)

        previous_via_name: Optional[str] = None

        for metal_layer in self.tech_info.process_metal_layers:
            layer_name = metal_layer.name
            gds_pair = self.gds_pair(layer_name)
            canonical_layer_name = self.tech_info.canonical_layer_name_by_gds_pair[gds_pair]

            # NOTE: with --blackbox, the plates of the capacitor devices are marked (see DeviceCapacitorPlates)
            all_layer_shapes = self.shapes_of_layer(layer_name,
                                                    mark_device_capacitor_plates=self.geometry.blackbox_devices)
            if all_layer_shapes is not None:
                all_layer_shapes.enable_properties()

                layer_regions_by_name[canonical_layer_name] += all_layer_shapes
                layer_regions_by_name[canonical_layer_name].enable_properties()
                all_region += all_layer_shapes

            if metal_layer.metal_layer.HasField('contact_above'):
                contact = metal_layer.metal_layer.contact_above

                via_regions = self.shapes_of_layer(contact.name)
                if via_regions is not None:
                    via_regions.enable_properties()
                    via_regions_by_via_name[contact.name] += via_regions
                via_name_above_layer_name[canonical_layer_name] = contact.name
                via_name_below_layer_name[canonical_layer_name] = previous_via_name

                previous_via_name = contact.name
            else:
                previous_via_name = None

        all_layer_names = list(layer_regions_by_name.keys())

        if self.device_capacitance_checks is not None:
            layer_regions_by_name = {
                name: self.device_capacitance_checks.marked_plates(region)
                for name, region in layer_regions_by_name.items()}

        # ------------------------------------------------------------------------
        # NOTE: before the capacitances, which go by the pieces of the nets with ports at exclusion markers (NetPiece)
        if self.r_extractor is not None:
            if reporter is not None:
                reporter.output_rex_request(request=self.r_request)

            rex_result = self.r_extractor.extract(self.r_request)
            if reporter is not None and self.report.resistances:
                reporter.output_rex_result(result=rex_result)

            #
            # node_by_id: Dict[int, r_network_pb2.RNode] = {}
            # subproc("\tNodes:")
            # for node in rex_result.nodes:
            #     node_by_id[node.node_id] = node
            #
            #     msg = f"\t\tNode #{hex(node.node_id)} '{node.node_name}' " \
            #           f"of net '{node.net_name}' " \
            #           f"on layer '{node.layer_name}' "
            #     match node.location.kind:
            #         case location_pb2.Location.Kind.LOCATION_KIND_POINT:
            #             p = node.location.point
            #             msg += f"at {p.x},{p.y} ({p.x * dbu} µm, {p.y * dbu} µm)"
            #         case location_pb2.Location.Kind.LOCATION_KIND_BOX:
            #             b = node.location.box
            #             msg += f"at {b.lower_left.x},{b.lower_left.y};{b.upper_right.x},{b.upper_right.y} (" \
            #                    f"B/L {round(b.lower_left.x * dbu, 3)},"\
            #                    f"{round(b.lower_left.y * dbu, 3)} µm, " \
            #                    f"T/R {round(b.upper_right.x * dbu, 3)},"\
            #                    f"{round(b.upper_right.y * dbu)} µm)"
            #     subproc(msg)
            #
            # subproc("\tElements:")
            # for element in rex_result.elements:
            #     node_a = node_by_id[element.node_a.node_id]
            #     node_b = node_by_id[element.node_b.node_id]
            #     subproc(f"\t\t{node_a.node_name} (port net '{node_a.net_name}') "
            #             f"↔︎ {node_b.node_name} (port net '{node_b.net_name}') "
            #             f"{round(element.resistance, 3)} Ω")

            results.r_extraction_result = rex_result

            nets_joined_by_substrate = results.nets_joined_by_substrate()
            if nets_joined_by_substrate:
                warning("Only the substrate, a well or a tap joins pieces of the metal of these nets, which the "
                        "resistance network has no resistance for, so the pieces are ideally on their nets: " +
                        ', '.join(nets_joined_by_substrate))
            log_peak_memory('the resistance extraction')

        # ------------------------------------------------------------------------
        if self.pex_mode.need_capacitance():
            # NOTE: a layer pair without an overlap capacitance would miss its capacitances,
            #       which is never intended (#217), e.g. the plates of a MIM cap in white-box mode,
            #       but for the capacitances of the devices (e.g. of the diffusion to the substrate)
            missing_overlap_caps = [f"{top_layer_name} over {bottom_layer_name}"
                                    for idx, bottom_layer_name in enumerate(all_layer_names)
                                    for top_layer_name in all_layer_names[idx + 1:]
                                    if not self.tech_info.overlap_cap_by_layer_names
                                                         .get(top_layer_name, {}).get(bottom_layer_name, None)
                                    and not self.tech_info.is_device_capacitance(top_layer_name, bottom_layer_name)]
            if missing_overlap_caps:
                raise CExtractionTechError(
                    "The tech info has no overlap capacitance for these layer pairs of the layout, "
                    "so their capacitances would be missing (e.g. the plates of a MIM cap, "
                    "which --blackbox leaves to the device model):\n" +
                    '\n'.join(f"  - {pair}" for pair in missing_overlap_caps)
                )
            # NOTE: and the fringe from the edges of a layer to another without a side overlap capacitance
            #       would fail the extraction (see SidewallAndFringeExtractor.emit_fringe)
            missing_side_overlap_caps = [f"{inside_layer_name} to {outside_layer_name}"
                                         for inside_layer_name in all_layer_names
                                         if SidewallAndFringeExtractor.has_fringe(self.tech_info, inside_layer_name)
                                         for outside_layer_name in all_layer_names
                                         if outside_layer_name != inside_layer_name
                                         and not self.tech_info.side_overlap_cap_by_layer_names
                                                              .get(inside_layer_name, {}).get(outside_layer_name, None)
                                         and not self.tech_info.is_device_capacitance(inside_layer_name,
                                                                                      outside_layer_name)]
            if missing_side_overlap_caps:
                raise CExtractionTechError(
                    "The tech info has no side overlap capacitance for these layer pairs of the layout, "
                    "so the fringe from the edges of the first to the second can't be extracted:\n" +
                    '\n'.join(f"  - {pair}" for pair in missing_side_overlap_caps)
                )

            # NOTE: with --blackbox, the capacitances between the plates of a capacitor device
            #       (e.g. the fingers of a MOM cap) are left to its model,
            #       and those to the substrate, if the substrate is a terminal of the device (e.g. of a VPP cap)
            device_capacitor_plates = DeviceCapacitorPlates.from_snapshot(
                snapshot=self.geometry.snapshot,
                device_class_names=self.tech_info.device_models.metal_capacitor_class_names,
                checks=self.device_capacitance_checks
            ) if self.geometry.blackbox_devices else DeviceCapacitorPlates()

            overlap_extractor = OverlapExtractor(
                all_layer_names=all_layer_names,
                layer_regions_by_name=layer_regions_by_name,
                dbu=dbu,
                tech_info=self.tech_info,
                device_capacitor_plates=device_capacitor_plates,
                results=results,
                diagnostics=diagnostics,
                process_count=self.process_count
            )
            overlap_extractor.extract()

            sidewall_and_fringe_extractor = SidewallAndFringeExtractor(
                all_layer_names=all_layer_names,
                layer_regions_by_name=layer_regions_by_name,
                dbu=dbu,
                scale_ratio_to_fit_halo=self.scale_ratio_to_fit_halo,
                tech_info=self.tech_info,
                device_capacitor_plates=device_capacitor_plates,
                mos_channels=self.geometry.mos_channels,
                results=results,
                diagnostics=diagnostics,
                process_count=self.process_count
            )
            sidewall_and_fringe_extractor.extract()
            log_peak_memory('the capacitance extraction')

        return results
