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
from dataclasses import dataclass
from pathlib import Path
import stat
from typing import Any, Dict, Final, List, Optional, Set, Tuple, TYPE_CHECKING

from .common.artifacts import ArtifactError, sha256_file
from .common.connectivity_snapshot import snapshot_top_circuit
from .pdk_config import PDK
from .netlist.coupling import CouplingPolicy
from .rcx25.extraction_result import mode_setting, port_label_policy_setting
from .rcx25.pex_mode import PEXMode

if TYPE_CHECKING:
    from kpex_protobuf.kpex.layout.layer_ref_pb2 import LayerRef
    from kpex_protobuf.kpex.request.pex_input_pb2 import PEXInput
    from kpex_protobuf.kpex.request.pex_request_pb2 import RExtractionRequest
    from kpex_protobuf.kpex.result.pex_result_pb2 import ExtractionInputProvenance, PEXResult
    from .device_models import DeviceModels
    from .tech_info import TechInfo
    from .types import GDSPair, LVSLayerName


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


def _check_pins_and_terminals(request: RExtractionRequest, tech: TechInfo, layer_ids: _LayerIDs):
    """
    Like a preparation, the request puts each pin on the layer ID of the GDS pair of its LVS layer, named after the GDS
    pair, and each region of a device terminal on the layer ID of the layer it names, without an LVS name. The
    extraction attaches them to the shapes on their IDs only, so a pin or terminal on another one would silently be
    none. A terminal on a layer that the request lacks, e.g. a well without sheet resistance, has no shapes to attach to,
    on its ID in the annotated layout of the preparation, which only the layout tells, so its region may be on any ID
    that no layer of the request has. This holds for each copy: those of the nets, which the extraction takes, and those
    of the request.

    :param layer_ids: of the layers of the request, its conductors, vias, tap layers and shapes of nets
    """
    from kpex_protobuf.kpex.layout.layer_ref_pb2 import LayerRef

    pins = [*((pin, pin.net_name) for pin in request.pins),
            *((pin, net.net_name) for net in request.net_extraction_requests for pin in (*net.pins, *net.subcell_pins))]
    for pin, net_name in pins:
        what = f"the pin {pin.label} of net {net_name}"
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
        shapes of the nets on it, the tap connections of it and the pins and device terminals on it
        (see _check_pins_and_terminals).

        :param names_by_gds_pair: the extracted layers with shapes (see extracted_lvs_layer_names)
        """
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

        # NOTE: the tap connections first, as without them, the request has no tap layers for their shapes
        _check_tap_connections(request, conductor_by_gds_pair, tap_gds_pairs, shape_gds_pairs, layer_ids)
        self._check_net_shapes(tech, {gds_pair: names for gds_pair, names in names_by_gds_pair.items()
                                      if gds_pair in shape_gds_pairs and gds_pair in declared_gds_pairs},
                               layer_ids)
        _check_pins_and_terminals(request, tech, layer_ids)

    def _check_net_shapes(self, tech: TechInfo, names_by_gds_pair: Dict[GDSPair, List[LVSLayerName]],
                          layer_ids: _LayerIDs):
        """
        :param names_by_gds_pair: the extracted layers with shapes of nets on the GDS pairs that the request declares,
                                  but those of pin layers, in the order of the LVS database
        """
        from .klayout.extraction_geometry import ExtractionGeometryRegions
        from .klayout.shapes_pb2_converter import ShapesConverter
        import klayout.db as kdb
        from kpex_protobuf.kpex.geometry.shapes_pb2 import Shape
        from kpex_protobuf.kpex.layout.layer_ref_pb2 import LayerRef

        request = self.message.r_extraction_request
        geometry = ExtractionGeometryRegions(self.message.extraction_geometry, self.message.connectivity, tech)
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
                if any(shape.kind not in (Shape.Kind.SHAPE_KIND_BOX, Shape.Kind.SHAPE_KIND_POLYGON)
                       for shape in entry.region.shapes):
                    raise ArtifactError(f"{_REQUEST_PROBLEM}: it has {what} of no known kind")
                expected = shapes_by_net_by_gds_pair[gds_pair][net_request.net_name]
                if not (converter.klayout_region(entry.region) ^ expected).is_empty():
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
        from .common.pex_result import stale_result_problems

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
        # NOTE: the netlists of a result leave out the devices it removes, so they must be those of the cut cells
        cut_device_ids = sorted(removed.device_id for removed in self.message.exclusions.removed_devices)
        if sorted(extraction.exclusion_outcome.removed_device_ids) != cut_device_ids:
            raise ArtifactError('The devices the result removes differ from those of the cut cells of the PEX input')
        problems = stale_result_problems(result, self.message.connectivity, device_models)
        if problems:
            raise ArtifactError('The result differs from the PEX input: ' + ', '.join(problems))
