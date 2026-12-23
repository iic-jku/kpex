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

"""Select a saved analytical input before opening any live design or technology files."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
import stat
from typing import Any, Dict, Final, Iterable, List, Optional, Set, Tuple, TYPE_CHECKING, Union

from .common.artifacts import ArtifactError, sha256_file
from .common.connectivity_snapshot import snapshot_device_name, snapshot_top_circuit
from .log import warning
from .pdk_config import PDK
from .netlist.coupling import CouplingPolicy
from .rcx25.extraction_result import mode_setting, port_label_policy_setting
from .rcx25.pex_mode import PEXMode

if TYPE_CHECKING:
    import klayout.db as kdb
    from kpex_protobuf.kpex.connectivity.connectivity_snapshot_pb2 import DeviceClass
    from kpex_protobuf.kpex.geometry.shapes_pb2 import Point, Region
    from kpex_protobuf.kpex.layout.device_pb2 import Device
    from kpex_protobuf.kpex.layout.layer_ref_pb2 import LayerRef
    from kpex_protobuf.kpex.request.pex_input_pb2 import PEXInput
    from kpex_protobuf.kpex.request.pex_request_pb2 import RExtractionRequest
    from kpex_protobuf.kpex.result.pex_result_pb2 import ExtractionInputProvenance, PEXResult
    from .device_models import DeviceModels
    from .klayout.extraction_geometry import ExtractionGeometryRegions
    from .klayout.shapes_pb2_converter import ShapesConverter
    from .tech_info import TechInfo
    from .types import CanonicalLayerName, GDSPair, LVSLayerName, NetName


class PreparationOption(argparse.Action):
    """Distinguish a requested setting, even its ordinary default, from an omitted one."""

    def __call__(self, parser: argparse.ArgumentParser, namespace: argparse.Namespace,
                 values: Any, option_string: Optional[str] = None):
        setattr(namespace, self.dest, values)
        if not hasattr(namespace, 'preparation_options'):
            namespace.preparation_options = set()
        namespace.preparation_options.add(self.option_strings[0])


def _file_digest(path: Path) -> str:
    from .common.pex_input import MAX_PEX_INPUT_BYTES

    try:
        entry = path.lstat()
    except OSError as exc:
        raise ArtifactError(f"Cannot read PEX input '{path}': {exc}") from exc
    if not stat.S_ISREG(entry.st_mode):
        raise ArtifactError(f"PEX input '{path}' must be a regular file")
    if entry.st_size > MAX_PEX_INPUT_BYTES:
        raise ArtifactError(f"PEX input '{path}' exceeds {MAX_PEX_INPUT_BYTES} bytes")
    return sha256_file(path)


_REQUEST_PROBLEM: Final[str] = \
    'The resistance extraction request differs from the one of the saved layers and technology'


class _LayerIDs:
    """The layer ID of each GDS pair of a resistance extraction request, which has one for each"""

    def __init__(self):
        self.id_by_gds_pair: Dict[GDSPair, int] = {}
        self._gds_pair_by_id: Dict[int, GDSPair] = {}

    def identify(self, gds_pair: GDSPair, identifier: int, what: str):
        """
        :param what: has the layer ID, for the message
        """
        known = self.id_by_gds_pair.setdefault(gds_pair, identifier)
        if known != identifier:
            raise ArtifactError(f"{_REQUEST_PROBLEM}: the layer ID {identifier} of {what} differs from {known}, "
                                f"of the other layers on GDS pair {gds_pair}")
        other = self._gds_pair_by_id.setdefault(identifier, gds_pair)
        if other != gds_pair:
            raise ArtifactError(f"{_REQUEST_PROBLEM}: the layer ID {identifier} of {what} is the one of the layers "
                                f"on GDS pair {other}")

    def gds_pair(self, identifier: int) -> Optional[GDSPair]:
        """
        :return: the GDS pair of the layer ID, None if no layer of the request has it
        """
        return self._gds_pair_by_id.get(identifier, None)


@dataclass
class _DeviceTerminal:
    """A connected terminal of a device of the top circuit, with its copies in a resistance extraction request"""
    device_id: int
    terminal_index: int  # in the terminal order of the device's class
    device_name: str
    name: str
    net_name: NetName
    device_type: DeviceClass.Type
    # each with the words that name it in a message
    copies: List[Tuple[Device.Terminal, str]] = field(default_factory=list)


def _terminal_kind(tech: TechInfo, geometry: ExtractionGeometryRegions, terminal: _DeviceTerminal,
                   terminal_shapes: List[Tuple[LVSLayerName, kdb.Region]]) -> Device.Terminal.Kind:
    """
    :param terminal_shapes: of the terminal in the saved geometry
    :return: the kind that a preparation gives the terminal, from the shapes of its device in the saved geometry
             (see is_mosfet_gate and is_mim_capacitor_plate)
    """
    from .klayout.extraction_geometry import MOSFET_GATE_TERMINAL_INDEX
    from .klayout.lvsdb_extractor import is_mim_capacitor_plate, is_mosfet_gate, opposite_plate_index
    from kpex_protobuf.kpex.connectivity.connectivity_snapshot_pb2 import DeviceClass
    from kpex_protobuf.kpex.layout.device_pb2 import Device

    def lvs_layer_names(shapes_by_layer: List[Tuple[LVSLayerName, kdb.Region]]) -> List[LVSLayerName]:
        return [name for name, shapes in shapes_by_layer if not shapes.is_empty()]

    if is_mosfet_gate(terminal.device_type in (DeviceClass.MOSFET_3, DeviceClass.MOSFET_4) and
                      terminal.terminal_index == MOSFET_GATE_TERMINAL_INDEX,
                      [tech.gds_pair_for_computed_layer_name.get(name) for name in lvs_layer_names(terminal_shapes)],
                      tech):
        return Device.Terminal.KIND_MOSFET_GATE
    if terminal.device_type in (DeviceClass.CAPACITOR, DeviceClass.CAPACITOR_WITH_BULK):
        opposite = opposite_plate_index(terminal.terminal_index)
        if opposite is not None and is_mim_capacitor_plate(
                lvs_layer_names(terminal_shapes),
                lvs_layer_names(geometry.terminal_shapes(terminal.device_id, opposite)), tech):
            return Device.Terminal.KIND_MIM_CAPACITOR_PLATE
    return Device.Terminal.KIND_UNSPECIFIED


def _check_points_within_bounds(points: Iterable[Point], bounds: kdb.Box, what: str):
    """
    :param bounds: the layout bounds of the saved geometry, around which the input keeps the geometry operations within
                   the coordinates of KLayout (see check_side_halo), and beyond which a preparation has no shapes or
                   pins
    :param what: the words that name the points in a message, e.g. 'it has the shapes of net A on LVS layer li_con'
    :raise ArtifactError: for a point beyond the bounds
    """
    for point in points:
        if not (bounds.left <= point.x <= bounds.right and bounds.bottom <= point.y <= bounds.top):
            raise ArtifactError(f"{_REQUEST_PROBLEM}: {what} outside the layout bounds of the saved geometry, "
                                f"({bounds.left}, {bounds.bottom}) to ({bounds.right}, {bounds.top}): "
                                f"the point ({point.x}, {point.y})")


def _check_region_within_bounds(region: Region, bounds: kdb.Box, what: str):
    """
    :param bounds: see _check_points_within_bounds
    :param what: the words that name the region in a message, e.g. 'it has the shapes of net A on LVS layer li_con'
    :raise ArtifactError: for shapes of no known kind or with the coordinates of another, which the conversion to
                          KLayout would leave out for those of its kind, or a point beyond the bounds
    """
    from kpex_protobuf.kpex.geometry.shapes_pb2 import Shape

    for shape in region.shapes:
        # NOTE: the kind selects the coordinates, so those of another kind, which no check reads, mustn't be there
        match shape.kind:
            case Shape.Kind.SHAPE_KIND_BOX:
                coordinates = 'box'
                points = [shape.box.lower_left, shape.box.upper_right]
            case Shape.Kind.SHAPE_KIND_POLYGON:
                coordinates = 'polygon'
                points = list(shape.polygon.hull_points)
            case _:
                raise ArtifactError(f"{_REQUEST_PROBLEM}: {what} of no known kind")
        present = shape.WhichOneof('shape')
        if present != coordinates:
            raise ArtifactError(f"{_REQUEST_PROBLEM}: {what} of kind {coordinates} with "
                                f"{'the coordinates of a ' + present if present else 'no coordinates'}")
        _check_points_within_bounds(points, bounds, what)


def _klayout_region(converter: ShapesConverter, region: Region, bounds: kdb.Box, what: str) -> kdb.Region:
    """
    :param bounds: see _check_points_within_bounds
    :param what: see _check_region_within_bounds
    :raise ArtifactError: see _check_region_within_bounds
    """
    _check_region_within_bounds(region, bounds, what)
    return converter.klayout_region(region)


def _tap_gds_pairs(tech: TechInfo, conductor_by_gds_pair: Dict[GDSPair, LayerRef]) \
        -> Dict[Tuple[LVSLayerName, int], GDSPair]:
    """
    :param conductor_by_gds_pair: the conductors of the request
    :return: the GDS pair of each tap layer of the technology by its LVS name and the ID of its conductor in the request
    """
    tap_gds_pairs: Dict[Tuple[LVSLayerName, int], GDSPair] = {}
    for connection in tech.tech.substrate.tap_connections:
        conductor = conductor_by_gds_pair.get(tech.gds_pair(connection.conductor_layer_name), None)
        tap_gds_pair = tech.gds_pair(connection.tap_lvs_layer_name)
        if conductor is not None and tap_gds_pair is not None:
            tap_gds_pairs[(connection.tap_lvs_layer_name, conductor.id)] = tap_gds_pair
    return tap_gds_pairs


def _check_tap_connections(request: RExtractionRequest, conductor_by_gds_pair: Dict[GDSPair, LayerRef],
                           tap_gds_pairs: Dict[Tuple[LVSLayerName, int], GDSPair], shape_gds_pairs: Set[GDSPair],
                           layer_ids: _LayerIDs):
    """
    Like a preparation, the request connects each tap layer of the technology with shapes to its conductor, where the
    request has that. A preparation connects a tap layer without shapes too, where the layout has the layer, which only
    the layout tells, so the request may connect it, on a layer ID of its own.

    :param conductor_by_gds_pair: the conductors of the request
    :param tap_gds_pairs: of the tap layers of the conductors of the request (see _tap_gds_pairs)
    :param shape_gds_pairs: the extracted layers with shapes of nets
    """
    from kpex_protobuf.kpex.layout.layer_ref_pb2 import LayerRef

    conductors = {conductor.id: conductor for conductor in conductor_by_gds_pair.values()}
    connected: Set[Tuple[LVSLayerName, int]] = set()
    for connection in request.tap_connections:
        key = (connection.tap_layer.lvs_layer_name, connection.conductor.id)
        what = f"the tap connection of {key[0]} to {connection.conductor.canonical_layer_name}"
        tap_gds_pair = tap_gds_pairs.get(key, None)
        if tap_gds_pair is None or key in connected or connection.conductor != conductors[connection.conductor.id] \
                or connection.tap_layer != LayerRef(id=connection.tap_layer.id, lvs_layer_name=key[0]):
            raise ArtifactError(f"{_REQUEST_PROBLEM}, in {what}")
        layer_ids.identify(tap_gds_pair, connection.tap_layer.id, what)
        connected.add(key)
    missing = sorted(f"{name} to {conductors[conductor_id].canonical_layer_name}"
                     for (name, conductor_id), tap_gds_pair in tap_gds_pairs.items()
                     if (name, conductor_id) not in connected and tap_gds_pair in shape_gds_pairs)
    if missing:
        raise ArtifactError(f"{_REQUEST_PROBLEM}: it lacks the tap connections of {', '.join(missing)}, "
                            f"whose tap layers have shapes")


def _check_pins_and_terminals(request: RExtractionRequest, tech: TechInfo, layer_ids: _LayerIDs, bounds: kdb.Box):
    """
    Like a preparation, the request puts each pin on the layer ID of the GDS pair of its LVS layer, named after the GDS
    pair, and each region of a device terminal on the layer ID of the layer it names, without an LVS name. The
    extraction attaches them to the shapes on their IDs only, so a pin or terminal on another one would silently be
    none. A terminal on a layer that the request lacks, e.g. a well without sheet resistance, has no shapes to attach to,
    on its ID in the annotated layout of the preparation, which only the layout tells, so its region may be on any ID
    that no layer of the request has. A preparation takes the labels on pin shapes and metal as pins, so their label
    points are within the layout bounds, which the extraction and the report of the request convert to the coordinates
    of KLayout. Their regions, which it leaves empty and nothing converts, are within the bounds as well. This holds
    for each copy: those of the nets, which the extraction takes, and those of the request.

    :param layer_ids: of the layers of the request, its conductors, vias, tap layers and shapes of nets
    :param bounds: see _check_points_within_bounds
    """
    from kpex_protobuf.kpex.layout.layer_ref_pb2 import LayerRef

    pins = [*((pin, f"the pin {pin.label} of net {pin.net_name}") for pin in request.pins),
            *((pin, f"the pin {pin.label} among the {kind} of net {net.net_name}")
              for net in request.net_extraction_requests
              for kind, net_pins in (('pins', net.pins), ('subcell pins', net.subcell_pins)) for pin in net_pins)]
    for pin, what in pins:
        _check_points_within_bounds([pin.label_point], bounds, f"{what} has its label point")
        _check_region_within_bounds(pin.pin_region, bounds, f"{what} has its region")
        info = tech.computed_layer_info_by_name.get(pin.layer.lvs_layer_name, None)
        if info is None:
            raise ArtifactError(f"{_REQUEST_PROBLEM}: {what} is on LVS layer {pin.layer.lvs_layer_name or '?'}, "
                                f"which the technology lacks")
        gds_pair = (info.layer_info.drw_gds_pair.layer, info.layer_info.drw_gds_pair.datatype)
        expected = LayerRef(id=pin.layer.id, canonical_layer_name=tech.canonical_layer_name_by_gds_pair[gds_pair],
                            lvs_layer_name=tech.computed_layer_info_by_gds_pair[gds_pair].layer_info.name)
        if pin.layer != expected:
            raise ArtifactError(f"{_REQUEST_PROBLEM}: {what} is on {pin.layer.canonical_layer_name or '?'} "
                                f"(LVS {pin.layer.lvs_layer_name}) rather than {expected.canonical_layer_name} "
                                f"(LVS {expected.lvs_layer_name})")
        layer_ids.identify(gds_pair, pin.layer.id, what)

    gds_pairs_by_name: Dict[str, Set[GDSPair]] = {}
    for gds_pair, name in tech.canonical_layer_name_by_gds_pair.items():
        gds_pairs_by_name.setdefault(name, set()).add(gds_pair)
    terminals = [*(terminal for device in request.devices for terminal in device.terminals),
                 *(terminal for net in request.net_extraction_requests for terminal in net.device_terminals)]
    for terminal in terminals:
        for entry in terminal.region_by_layer:
            name = entry.layer.canonical_layer_name
            what = f"the region on {name or '?'} of terminal {terminal.name} of device {terminal.device_id}"
            candidates = gds_pairs_by_name.get(name, set())
            if not candidates or entry.layer != LayerRef(id=entry.layer.id, canonical_layer_name=name):
                raise ArtifactError(f"{_REQUEST_PROBLEM}: {what} is on no layer of the technology, "
                                    f"by its name alone")
            gds_pair = layer_ids.gds_pair(entry.layer.id)
            if gds_pair is None:
                if all(candidate in layer_ids.id_by_gds_pair for candidate in candidates):
                    raise ArtifactError(f"{_REQUEST_PROBLEM}: {what} has the layer ID {entry.layer.id}, "
                                        f"which {name} lacks")
            elif gds_pair not in candidates:
                raise ArtifactError(f"{_REQUEST_PROBLEM}: {what} has the layer ID {entry.layer.id}, "
                                    f"which is the one of {tech.canonical_layer_name_by_gds_pair[gds_pair]}")


@dataclass(frozen=True)
class PEXInputReplay:
    path: Path
    sha256: str
    message: PEXInput

    @classmethod
    def read(cls, path: Path) -> PEXInputReplay:
        from .common.pex_input import read_pex_input

        digest = _file_digest(path)
        message = read_pex_input(path, sha256=digest)
        return cls(path, digest, message)

    def provenance(self) -> ExtractionInputProvenance:
        from kpex_protobuf.kpex.result.pex_result_pb2 import ExtractionInputProvenance

        inputs = ExtractionInputProvenance(technology=self.message.technology_selection)
        inputs.pex_input.path = str(self.path.absolute())
        inputs.pex_input.sha256 = self.sha256
        return inputs

    def schematic(self) -> Optional[Tuple[bytes, str]]:
        """
        :return: the bytes of the schematic that the input carries, and its source for the messages, if any
        """
        if not self.message.HasField('schematic'):
            return None
        if not self.message.HasField('schematic_netlist'):
            warning(f"PEX input '{self.path}' has only the fingerprint of the schematic {self.message.schematic.path}, "
                    f"so neither its pins nor its devices are compared with the netlist. Prepare the input again "
                    f"to compare them")
            return None
        return self.message.schematic_netlist, f"{self.message.schematic.path} of PEX input '{self.path}'"

    def verify_file(self):
        if _file_digest(self.path) != self.sha256:
            raise ArtifactError(f"PEX input '{self.path}' changed during the run (SHA256 mismatch)")

    def select(self, args: argparse.Namespace):
        """Explicit preparation options are assertions about the file, never overrides."""
        from .common.pex_input import pex_input_technology
        from .klayout.lvsdb_extractor import PORT_LABEL_MODES, extracted_lvs_layer_names
        from .netlist.netlist_reduction import ReductionMode
        from .tech_info import TechDefError

        cell = snapshot_top_circuit(self.message.connectivity).name
        selection = self.message.technology_selection
        try:
            pdk = PDK.from_string(selection.technology_id)
        except ValueError as exc:
            raise ArtifactError(f"Unknown technology {selection.technology_id!r}, valid values: "
                                f"{', '.join(PDK)}") from exc

        settings = self.message.settings
        mode = next(m for m in PEXMode if mode_setting(m) == settings.mode)
        labels = next(p for p in PORT_LABEL_MODES if port_label_policy_setting(p) == settings.port_label_policy)
        for option, given, saved in (
                ('--pdk', args.pdk, pdk), ('--corner', args.corner, selection.scenario_id),
                ('--cell', args.cell_name, cell), ('--mode', args.pex_mode, mode),
                ('--port-labels', args.port_labels, labels), ('--halo', args.halo, settings.side_halo_um),
                ('--blackbox', args.blackbox_devices, settings.blackbox_devices),
                ('--scale', args.scale_ratio_to_fit_halo, settings.scale_ratio_to_fit_halo),
                ('--diel', args.dielectric_filter.pattern if args.dielectric_filter is not None else None,
                 settings.dielectric_filter)):
            if option in getattr(args, 'preparation_options', ()) and given != saved:
                raise ArtifactError(f"{option} {given} conflicts with the saved value {saved}")
        if mode == PEXMode.C and args.coupling_policy == CouplingPolicy.COUPLED:
            raise ArtifactError('--mode C means grounded coupling, use a CC input for coupled output')
        # NOTE: checked here rather than with the other options, as the input has the mode
        if args.reduce_mode != ReductionMode.NONE and not mode.need_resistance():
            raise ArtifactError(f"--reduce {args.reduce_mode} needs an input of --mode R or RC, "
                                f"a {mode} netlist has no nodes to reduce")
        if not mode.need_capacitance():
            for option, given in (('--coupling', args.coupling_policy is not None),
                                  ('--check-device-caps', args.device_capacitance_reference_path is not None)):
                if given:
                    raise ArtifactError(f"{option} needs an input of --mode C, CC or RC, "
                                        f"a {mode} extraction has no capacitances")

        tech = pex_input_technology(self.message)
        if args.device_capacitance_reference_path is not None:
            if not self.message.HasField('device_layer_shapes'):
                raise ArtifactError('--check-device-caps needs the device layer shapes of the layout, '
                                    'which an input prepared from --layout with --blackbox y has')
            if not args.device_capacitance_reference_path:
                try:
                    tech.selection.require_device_references()
                except TechDefError as exc:
                    raise ArtifactError(str(exc)) from exc
        # Like live extraction, both CLI replay paths require a selected layer with shapes.
        # The geometry itself may legitimately contain only auxiliary layers or empty nets.
        nonempty = (layer.lvs_layer_name for layer in self.message.extraction_geometry.layers
                    if any(shapes.polygons for shapes in layer.net_shapes))
        selected, _ = extracted_lvs_layer_names(nonempty, tech, settings.blackbox_devices)
        if not selected:
            raise ArtifactError('No extracted layers found')
        if self.message.HasField('r_extraction_request'):
            self._check_r_extraction_request(tech, selected)

        args.tech_info = tech
        args.pdk = pdk
        args.corner = selection.scenario_id
        args.effective_cell_name = cell
        args.pex_mode = mode
        args.port_labels = labels
        args.blackbox_devices = settings.blackbox_devices
        args.halo = settings.side_halo_um
        args.scale_ratio_to_fit_halo = settings.scale_ratio_to_fit_halo
        args.dielectric_filter = args.tech_info.dielectric_filter
        if args.coupling_policy is None:
            args.coupling_policy = CouplingPolicy.GROUNDED if mode == PEXMode.C else CouplingPolicy.COUPLED

    def _check_r_extraction_request(self, tech: TechInfo, names_by_gds_pair: Dict[GDSPair, List[LVSLayerName]]):
        """
        Compare the saved request to the one a preparation from the layout gives
        (see prepare_r_extraction_request): the conductors and vias of the extracted layers, with the resistances of
        the technology, the tap connections of the technology, and a request for each net with shapes on these
        conductors, vias or tap layers or a device terminal, with the shapes of the saved geometry on them. A net with
        neither, e.g. with shapes only on a well without sheet resistance or the diffusion of a tap, has none. Like the
        layers of the annotated layout of a preparation, each GDS pair has one layer ID, of its conductor or via, the
        shapes of the nets on it, the tap connections of it and the pins and device terminals on it, with the pins
        within the layout bounds of the saved geometry (see _check_pins_and_terminals). The device terminals are those
        of the top circuit (see _device_terminals), with the regions that the shapes of the terminals in the saved
        geometry give (see _check_terminal_regions).

        :param names_by_gds_pair: the extracted layers with shapes (see extracted_lvs_layer_names)
        """
        from .common.extraction_geometry import InMemoryExtractionGeometry
        from .klayout.extraction_geometry import ExtractionGeometryRegions
        from .rcx25.r._materials import RExtractionTechError, resistance_materials
        from kpex_protobuf.kpex.request.pex_request_pb2 import RExtractionLayers
        import kpex_protobuf.kpex.tech.tech_pb2 as tech_pb2

        request = self.message.r_extraction_request
        layer_ids = _LayerIDs()
        conductor_by_gds_pair: Dict[GDSPair, LayerRef] = {}
        for entries in (request.layers.conductors, request.layers.vias):
            for entry in entries:
                info = tech.computed_layer_info_by_name.get(entry.layer.lvs_layer_name, None)
                if info is None:
                    raise ArtifactError(f"{_REQUEST_PROBLEM}: the technology has no layer {entry.layer.lvs_layer_name}")
                gds_pair = (info.layer_info.drw_gds_pair.layer, info.layer_info.drw_gds_pair.datatype)
                layer_ids.identify(gds_pair, entry.layer.id,
                                   f"{entry.layer.canonical_layer_name} (LVS {entry.layer.lvs_layer_name})")
                if entries is request.layers.conductors:
                    conductor_by_gds_pair[gds_pair] = entry.layer

        def layer_id(layer: int, datatype: int) -> int:
            identifier = layer_ids.id_by_gds_pair.get((layer, datatype), None)
            if identifier is None:
                raise ArtifactError(f"{_REQUEST_PROBLEM}: it lacks the conductor or via on GDS pair "
                                    f"{(layer, datatype)}")
            return identifier

        try:
            materials = resistance_materials(tech, ((gds_pair, name) for gds_pair, names in names_by_gds_pair.items()
                                                    for name in names))
            if materials.unmodeled_layers:
                raise ArtifactError(f"{_REQUEST_PROBLEM}: the technology can't model the layers "
                                    f"{', '.join(materials.unmodeled_layers)}")
            expected = RExtractionLayers()
            materials.populate(expected, layer_id)
        except RExtractionTechError as exc:
            raise ArtifactError(f"{_REQUEST_PROBLEM}: {exc}") from exc
        differing = sorted({f"{entry.layer.canonical_layer_name} (LVS {entry.layer.lvs_layer_name})"
                            for entries, others in ((request.layers.conductors, expected.conductors),
                                                    (expected.conductors, request.layers.conductors),
                                                    (request.layers.vias, expected.vias),
                                                    (expected.vias, request.layers.vias))
                            for entry in entries if not any(entry == other for other in others)})
        if differing:
            raise ArtifactError(f"{_REQUEST_PROBLEM}, in the resistances of {', '.join(differing)}")

        top_circuit = snapshot_top_circuit(self.message.connectivity)
        net_names = {net.id: net.name for net in top_circuit.nets}
        geometry_layers = {layer.lvs_layer_name: layer for layer in self.message.extraction_geometry.layers}
        # NOTE: like a preparation, a request has no shapes on the GDS pairs of pin layers (see shapes_of_net)
        net_ids_by_gds_pair = {gds_pair: {shapes.net_id for name in names
                                          for shapes in geometry_layers[name].net_shapes if shapes.polygons}
                               for gds_pair, names in names_by_gds_pair.items()
                               if tech.computed_layer_info_by_gds_pair[gds_pair].kind !=
                               tech_pb2.ComputedLayerInfo.Kind.KIND_PIN}
        shape_gds_pairs = {gds_pair for gds_pair, net_ids in net_ids_by_gds_pair.items() if net_ids}
        tap_gds_pairs = _tap_gds_pairs(tech, conductor_by_gds_pair)
        # NOTE: only the layers that the request declares, its conductors, vias and tap layers, have shapes of the nets,
        #       not e.g. a well without sheet resistance or the diffusion of a tap
        declared_gds_pairs = {*layer_ids.id_by_gds_pair, *(tap_gds_pair for tap_gds_pair in tap_gds_pairs.values()
                                                            if tap_gds_pair in shape_gds_pairs)}
        net_ids_by_gds_pair = {gds_pair: net_ids for gds_pair, net_ids in net_ids_by_gds_pair.items()
                               if gds_pair in declared_gds_pairs}
        expected_nets: Set[str] = {net_names[net_id] for net_ids in net_ids_by_gds_pair.values() for net_id in net_ids}
        # NOTE: an unconnected terminal refers to net 0, which is none
        expected_nets.update(net_names[net_id] for device in top_circuit.devices for net_id in device.terminal_net_ids
                             if net_id != 0)
        missing = expected_nets - {net.net_name for net in request.net_extraction_requests}
        if missing:
            raise ArtifactError(f"{_REQUEST_PROBLEM}: it lacks the nets {', '.join(sorted(missing))}, "
                                f"which have shapes on the layers of the request or device terminals")

        # NOTE: the identities of the device terminals first, which need no shapes
        terminals = self._device_terminals()
        # NOTE: the tap connections first, as without them, the request has no tap layers for their shapes
        _check_tap_connections(request, conductor_by_gds_pair, tap_gds_pairs, shape_gds_pairs, layer_ids)
        geometry = ExtractionGeometryRegions(InMemoryExtractionGeometry(self.message.extraction_geometry),
                                             self.message.connectivity, tech)
        self._check_net_shapes(tech, geometry,
                               {gds_pair: names for gds_pair, names in names_by_gds_pair.items()
                                if gds_pair in shape_gds_pairs and gds_pair in declared_gds_pairs},
                               layer_ids)
        _check_pins_and_terminals(request, tech, layer_ids, geometry.layout_bounds)
        self._check_terminal_regions(tech, geometry, terminals, layer_ids)

    def _device_terminals(self) -> List[_DeviceTerminal]:
        """
        Check that each copy of the device terminals of the request, those of its devices and those of its nets, has
        those a preparation gives: one for each connected terminal of each device of the top circuit, with the ID of
        the device, the index of the terminal in the order of the device's class as its ID, its name there and the name
        of its net, and among those of its device and of its net

        :return: the device terminals of the top circuit, each with its copies in the request
        """
        request = self.message.r_extraction_request
        circuit = snapshot_top_circuit(self.message.connectivity)
        classes = {device_class.id: device_class for device_class in self.message.connectivity.device_classes}
        net_names = {net.id: net.name for net in circuit.nets}
        devices = {device.id: device for device in circuit.devices}
        expected = {(device.id, index): _DeviceTerminal(device.id, index, snapshot_device_name(device),
                                                        classes[device.device_class_id].terminal_names[index],
                                                        net_names[net_id], classes[device.device_class_id].type)
                    for device in circuit.devices for index, net_id in enumerate(device.terminal_net_ids)
                    if net_id != 0}

        def device_name(device_id: int) -> str:
            device = devices.get(device_id, None)
            return str(device_id) if device is None else snapshot_device_name(device)

        of_devices: List[Tuple[Device.Terminal, str]] = []
        for device in request.devices:
            for terminal in device.terminals:
                what = f"the terminal {terminal.name or '?'} of device {device_name(device.id)}"
                if terminal.device_id != device.id:
                    raise ArtifactError(f"{_REQUEST_PROBLEM}: {what} refers to device "
                                        f"{device_name(terminal.device_id)}")
                of_devices.append((terminal, what))
        of_nets: List[Tuple[Device.Terminal, str]] = []
        for net in request.net_extraction_requests:
            for terminal in net.device_terminals:
                what = f"the terminal {terminal.name or '?'} of device {device_name(terminal.device_id)} " \
                       f"among the device terminals of net {net.net_name}"
                if terminal.net_name != net.net_name:
                    raise ArtifactError(f"{_REQUEST_PROBLEM}: {what} is on net {terminal.net_name or '?'}")
                of_nets.append((terminal, what))

        for copy_name, terminals in (('of its devices', of_devices), ('of its nets', of_nets)):
            found: Set[Tuple[int, int]] = set()
            for terminal, what in terminals:
                key = (terminal.device_id, terminal.terminal_id)
                device = devices.get(terminal.device_id, None)
                if device is None:
                    raise ArtifactError(f"{_REQUEST_PROBLEM}: {what} refers to a device that the top circuit lacks")
                if terminal.terminal_id >= len(device.terminal_net_ids):
                    raise ArtifactError(f"{_REQUEST_PROBLEM}: {what} has the terminal ID {terminal.terminal_id}, "
                                        f"which its device lacks, valid IDs: 0 to {len(device.terminal_net_ids) - 1}")
                connected = expected.get(key, None)
                if connected is None:
                    raise ArtifactError(f"{_REQUEST_PROBLEM}: {what} is unconnected in the top circuit")
                if key in found:
                    raise ArtifactError(f"{_REQUEST_PROBLEM}: {what} is there more than once")
                found.add(key)
                if terminal.name != connected.name:
                    raise ArtifactError(f"{_REQUEST_PROBLEM}: {what} has the terminal ID {terminal.terminal_id}, "
                                        f"of terminal {connected.name}")
                if terminal.net_name != connected.net_name:
                    raise ArtifactError(f"{_REQUEST_PROBLEM}: {what} is on net {terminal.net_name or '?'} rather than "
                                        f"{connected.net_name}")
                connected.copies.append((terminal, what))
            missing = [terminal for key, terminal in sorted(expected.items()) if key not in found]
            if missing:
                raise ArtifactError(f"{_REQUEST_PROBLEM}: it lacks the device terminals " +
                                    ', '.join(f"{terminal.name} of device {terminal.device_name}"
                                              for terminal in missing) +
                                    f" among those {copy_name}")
        return list(expected.values())

    def _check_terminal_regions(self, tech: TechInfo, geometry: ExtractionGeometryRegions,
                                terminals: List[_DeviceTerminal], layer_ids: _LayerIDs):
        """
        Compare the kind of each copy of each device terminal (see _device_terminals) with the one that a preparation
        gives from the shapes of the terminal in the saved geometry (see _terminal_kind), and its regions with those
        that a preparation gives from them (see device_terminal_regions), by their area on
        each GDS pair, whatever the order of the regions or the polygons they split the area into. The layer ID of a GDS
        pair that no layer of the request has is any other (see _check_pins_and_terminals), so the regions on these
        GDS pairs, to which the extraction attaches nothing, are compared by their canonical layer name alone.

        :param layer_ids: of the layers of the request (see _check_r_extraction_request)
        """
        from .klayout.lvsdb_extractor import device_terminal_regions, terminal_region_on_conductor
        from .klayout.shapes_pb2_converter import ShapesConverter
        import klayout.db as kdb
        from kpex_protobuf.kpex.layout.device_pb2 import Device
        import kpex_protobuf.kpex.tech.tech_pb2 as tech_pb2

        # NOTE: like a preparation (see terminal_region_on_net), the conductors of the process stack with shapes, from
        #       the bottom up, with the shapes of their LVS layers but those of pin layers
        conductors = [(gds_pair, [name for name in geometry.lvs_layer_names_by_gds_pair[gds_pair]
                                  if tech.computed_layer_info_by_name[name].kind !=
                                  tech_pb2.ComputedLayerInfo.Kind.KIND_PIN])
                      for gds_pair in tech.process_conductor_gds_pairs
                      if gds_pair in geometry.lvs_layer_names_by_gds_pair]
        shapes_by_net_by_name: Dict[LVSLayerName, Dict[NetName, kdb.Region]] = {}
        conductor_shapes_by_net: Dict[NetName, Dict[GDSPair, kdb.Shapes]] = {}

        def region_on_net(net_name: NetName, shapes: kdb.Region) -> Optional[Tuple[GDSPair, kdb.Region]]:
            conductor_shapes = conductor_shapes_by_net.get(net_name, None)
            if conductor_shapes is None:
                conductor_shapes = {}
                for gds_pair, names in conductors:
                    conductor_shapes[gds_pair] = kdb.Shapes()
                    for name in names:
                        if name not in shapes_by_net_by_name:
                            # NOTE: those of all nets at once, rather than going through the layer for each net
                            shapes_by_net_by_name[name] = geometry.shapes_by_net_name(name)
                        conductor_shapes[gds_pair].insert(shapes_by_net_by_name[name].get(net_name, kdb.Region()))
                conductor_shapes_by_net[net_name] = conductor_shapes
            # NOTE: like a preparation, the shapes near the terminal only, as the net may be huge (e.g. a supply)
            bbox = shapes.bbox()
            return terminal_region_on_conductor(
                shapes, {gds_pair: kdb.Region([shape.polygon for shape in net_shapes.each_touching(kdb.Shapes.SAll,
                                                                                                  bbox)])
                         for gds_pair, net_shapes in conductor_shapes.items()})

        def layer_name(key: Union[GDSPair, CanonicalLayerName]) -> CanonicalLayerName:
            return key if isinstance(key, str) else tech.canonical_layer_name_by_gds_pair[key]

        converter = ShapesConverter(dbu=self.message.r_extraction_request.database_unit_um)
        bounds = geometry.layout_bounds

        def kind_name(kind: int) -> str:
            return Device.Terminal.Kind.Name(kind) if kind in Device.Terminal.Kind.values() else str(kind)

        for terminal in terminals:
            terminal_shapes = geometry.terminal_shapes(terminal.device_id, terminal.terminal_index)
            kind = _terminal_kind(tech, geometry, terminal, terminal_shapes)
            for copy, what in terminal.copies:
                if copy.kind != kind:
                    raise ArtifactError(f"{_REQUEST_PROBLEM}: {what} is of kind {kind_name(copy.kind)} rather than "
                                        f"{kind_name(kind)}")
            gds_pairs_and_regions, _ = device_terminal_regions(
                terminal_shapes=terminal_shapes,
                region_on_net=partial(region_on_net, terminal.net_name),
                tech=tech,
                blackbox_devices=geometry.blackbox_devices,
            )
            expected: Dict[Union[GDSPair, CanonicalLayerName], kdb.Region] = {}
            for gds_pair, region in gds_pairs_and_regions:
                key = gds_pair if gds_pair in layer_ids.id_by_gds_pair else \
                    tech.canonical_layer_name_by_gds_pair[gds_pair]
                expected.setdefault(key, kdb.Region()).insert(region)
            for copy, what in terminal.copies:
                regions: Dict[Union[GDSPair, CanonicalLayerName], kdb.Region] = {}
                for entry in copy.region_by_layer:
                    key = layer_ids.gds_pair(entry.layer.id) or entry.layer.canonical_layer_name
                    regions.setdefault(key, kdb.Region()).insert(_klayout_region(
                        converter, entry.region, bounds, f"{what} has a region on {entry.layer.canonical_layer_name}"))
                problems: List[str] = []
                for key in sorted({*expected, *regions}, key=layer_name):
                    region, saved = regions.get(key, kdb.Region()), expected.get(key, kdb.Region())
                    if not (region ^ saved).is_empty():
                        problems.append(f"has a region on {layer_name(key)} that the saved geometry lacks"
                                        if saved.is_empty() else
                                        f"lacks the region on {layer_name(key)} of the saved geometry"
                                        if region.is_empty() else
                                        f"has a region on {layer_name(key)} that differs from the saved geometry")
                if problems:
                    raise ArtifactError(f"{_REQUEST_PROBLEM}: {what} {', '.join(problems)}")

    def _check_net_shapes(self, tech: TechInfo, geometry: ExtractionGeometryRegions,
                          names_by_gds_pair: Dict[GDSPair, List[LVSLayerName]], layer_ids: _LayerIDs):
        """
        :param names_by_gds_pair: the extracted layers with shapes of nets on the GDS pairs that the request declares,
                                  but those of pin layers, in the order of the LVS database
        """
        from .klayout.shapes_pb2_converter import ShapesConverter
        import klayout.db as kdb
        from kpex_protobuf.kpex.layout.layer_ref_pb2 import LayerRef

        request = self.message.r_extraction_request
        shapes_by_net_by_gds_pair: Dict[GDSPair, Dict[str, kdb.Region]] = {}
        for gds_pair, names in names_by_gds_pair.items():
            shapes_by_net = shapes_by_net_by_gds_pair.setdefault(gds_pair, {})
            for name in names:
                for net_name, shapes in geometry.shapes_by_net_name(name).items():
                    shapes_by_net.setdefault(net_name, kdb.Region()).insert(shapes)
        # NOTE: like a preparation, a request has the shapes of a net on all extracted layers of a GDS pair in one
        #       region, named after the first of them (see prepare_r_extraction_request), as the conductor or via
        #       stands for all of them
        gds_pair_by_name = {name: gds_pair for gds_pair, names in names_by_gds_pair.items() for name in names}
        unrequested = {(net_name, gds_pair) for gds_pair, shapes_by_net in shapes_by_net_by_gds_pair.items()
                       for net_name, shapes in shapes_by_net.items() if not shapes.is_empty()}
        converter = ShapesConverter(dbu=request.database_unit_um)
        bounds = geometry.layout_bounds
        for net_request in request.net_extraction_requests:
            for entry in net_request.region_by_layer:
                name = entry.layer.lvs_layer_name
                what = f"the shapes of net {net_request.net_name} on LVS layer {name}"
                gds_pair = gds_pair_by_name.get(name, None)
                if gds_pair is None or (net_request.net_name, gds_pair) not in unrequested:
                    raise ArtifactError(f"{_REQUEST_PROBLEM}: it has {what}, which the saved geometry lacks, "
                                        f"or has them more than once")
                unrequested.remove((net_request.net_name, gds_pair))
                first_name = names_by_gds_pair[gds_pair][0]
                if name != first_name:
                    raise ArtifactError(f"{_REQUEST_PROBLEM}: it has {what}, rather than on {first_name}, "
                                        f"the first LVS layer of GDS pair {gds_pair}")
                canonical_layer_name = tech.canonical_layer_name_by_gds_pair[gds_pair]
                if entry.layer != LayerRef(id=entry.layer.id, canonical_layer_name=canonical_layer_name,
                                           lvs_layer_name=name):
                    raise ArtifactError(f"{_REQUEST_PROBLEM}: it has {what} on "
                                        f"{entry.layer.canonical_layer_name or '?'} rather than {canonical_layer_name}")
                layer_ids.identify(gds_pair, entry.layer.id, what)
                # NOTE: only the area counts, as the saved geometry splits the shapes into simple polygons
                shapes = _klayout_region(converter, entry.region, bounds, f"it has {what}")
                expected = shapes_by_net_by_gds_pair[gds_pair][net_request.net_name]
                if not (shapes ^ expected).is_empty():
                    raise ArtifactError(f"{_REQUEST_PROBLEM}: it has {what} that differ from those of the "
                                        f"saved geometry")
        if unrequested:
            raise ArtifactError(f"{_REQUEST_PROBLEM}: it lacks the shapes of " +
                                ', '.join(f"net {net_name} on LVS layer {name}" for net_name, name in
                                          sorted((net_name, names_by_gds_pair[gds_pair][0])
                                                 for net_name, gds_pair in unrequested)))

    def verify_result(self, result: PEXResult, device_models: DeviceModels):
        """Compare a result to the file the caller supplied, never to its recorded path.

        :param device_models: of the technology of the input, which tell the devices that white-box mode removes
        """
        from .common.pex_result import removed_device_problems, stale_result_problems

        if not result.inputs.HasField('pex_input'):
            raise ArtifactError('The result was not extracted from a PEX input')
        if result.inputs.pex_input.sha256 != self.sha256:
            raise ArtifactError('The result was extracted from another PEX input (SHA256 mismatch)')
        if result.inputs.technology != self.message.technology_selection:
            raise ArtifactError('The technology selection of the result differs from the PEX input')
        extraction = result.top_cell_extraction_result.rcx25_extraction
        if extraction.settings != self.message.settings:
            raise ArtifactError('The extraction settings of the result differ from the PEX input')
        if extraction.database_unit_um != self.message.extraction_geometry.database_unit_um:
            raise ArtifactError('The database unit of the result differs from the PEX input')
        if extraction.exclusion_outcome.ListFields() and not self.message.HasField('exclusions'):
            raise ArtifactError('The result records exclusions absent from the PEX input')
        problems = removed_device_problems(extraction.exclusion_outcome.removed_device_ids,
                                           [removed.device_id for removed in self.message.exclusions.removed_devices])
        if problems:
            raise ArtifactError('The devices the result removes differ from those of the cut cells of the PEX input: '
                                + '; '.join(problems))
        problems = stale_result_problems(result, self.message.connectivity, device_models)
        if problems:
            raise ArtifactError('The result differs from the PEX input: ' + ', '.join(problems))
