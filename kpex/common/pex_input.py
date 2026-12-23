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

"""Prepare and verify a self-contained analytical extraction input without loading a layout or a catalog."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Final, Optional, Set, Tuple, TYPE_CHECKING

from google.protobuf.descriptor import FieldDescriptor
from google.protobuf.json_format import MessageToDict
from google.protobuf.unknown_fields import UnknownFieldSet

from .artifacts import ArtifactError, ProtobufEncoding, is_sha256_digest, read_message, write_message
from .connectivity_snapshot import snapshot_top_circuit, validate_connectivity_snapshot
from .extraction_exclusions import validate_extraction_exclusions
from .extraction_geometry import layout_bounds, validate_device_layer_shapes, validate_extraction_geometry
from .pex_result import validate_rcx25_setting_choices
from ..klayout.lvs_cache import validate_lvs_input_fingerprint
from ..tech_catalog import DatasetIdentity, TechnologySelection, _device_references, _id, _provenance, _validate_values
from ..tech_identity import message_sha256
from ..tech_info import TechDefError, TechInfo
from ..rcx25.r.r_extraction_request import RExtractionTechError, check_request
from ..rcx25.side_halo import check_side_halo
from ..util.multiple_choice import MultipleChoicePattern
from ..util.protobuf_fields import discard_unknown_fields
from kpex_protobuf.kpex.layout.extraction_exclusions_pb2 import ExtractionExclusions
from kpex_protobuf.kpex.layout.extraction_geometry_pb2 import ExtractionGeometry
from kpex_protobuf.kpex.request.pex_input_pb2 import PEXInput
from kpex_protobuf.kpex.request.pex_request_pb2 import RExtractionRequest, RNetExtractionRequest
from kpex_protobuf.kpex.result.pex_result_pb2 import RCX25ExtractionSettings as Settings
from kpex_protobuf.kpex.tech.tech_catalog_pb2 import CapacitanceDataset, TechnologyDataset
from kpex_protobuf.kpex.tech.tech_pb2 import Technology

if TYPE_CHECKING:
    from google.protobuf.descriptor import Descriptor
    from google.protobuf.message import Message
    from kpex_protobuf.kpex.connectivity.connectivity_snapshot_pb2 import ExtractionConnectivity
    from kpex_protobuf.kpex.klayout.lvs_input_fingerprint_pb2 import FileFingerprint, LVSInputFingerprint
    from kpex_protobuf.kpex.layout.device_layer_shapes_pb2 import DeviceLayerShapes
    from kpex_protobuf.kpex.tech.tech_selection_pb2 import SelectedDatasetIdentity, TechnologySelectionRecord

# NOTE: 2 carries the bytes of the schematic, the resistance extraction request without the shapes of its nets,
#       and a digest that no protobuf runtime changes
PEX_INPUT_SCHEMA_VERSION: Final[int] = 2
# Of a net of the resistance extraction request: the extraction geometry has its shapes, and the devices of the request
# have its device terminals, from which an extraction restores them (see restored_r_extraction_request).
_UNSAVED_NET_REQUEST_FIELDS: Final[Tuple[str, ...]] = ('region_by_layer', 'device_terminals')
# The complete input must fit in memory along with its decoded polygons and the extraction regions.
MAX_PEX_INPUT_BYTES: Final[int] = 256 * 1024 * 1024


def connectivity_sha256(connectivity: ExtractionConnectivity) -> str:
    """The embedded geometry always names the binary snapshot, even for an outer JSON encoding."""
    return hashlib.sha256(connectivity.SerializeToString(deterministic=True)).hexdigest()


def _can_have_maps(descriptor: Descriptor, enclosing: Set[str]) -> bool:
    """
    :param enclosing: the full names of the message types around this one, of which a recursive type consists
    :return: whether a message of the type can have a map at any depth
    """
    if descriptor.full_name in enclosing:
        return False
    nested = enclosing | {descriptor.full_name}
    return any(field.message_type is not None
               and (field.message_type.GetOptions().map_entry or _can_have_maps(field.message_type, nested))
               for field in descriptor.fields)


def _serialized_without_unknown_fields(message: Message) -> bytes:
    """Unknown fields would be lost in JSON, so they are rejected rather than hashed."""
    # Dropping even one unknown field shortens the message. Let protobuf check nested messages
    # here instead of visiting every polygon vertex again in Python.
    size = message.ByteSize()
    message.DiscardUnknownFields()
    data = message.SerializeToString(deterministic=True)
    if len(data) != size:
        raise ValueError("Unknown protobuf fields")
    return data


def _content_sha256(unsigned: PEXInput) -> str:
    """
    Hash an input without content_sha256, independently of the protobuf runtime: the runtimes write the entries
    of a map in different orders, even deterministically (#1079).

    Each set field, in the order of the field numbers, is hashed as its number and the length of its payload, then the
    payload: the message_sha256 (canonical protobuf JSON) of a message that can have maps, which are small, the
    deterministic binary of another message, such as the geometry, or the encoding of a scalar.
    Unknown fields would be lost in JSON, so they are discarded to find them, and a caller validating an input passes
    a private copy.
    """
    if len(UnknownFieldSet(unsigned)):
        raise ValueError("Unknown protobuf fields")
    digest = hashlib.sha256()
    for field, value in sorted(unsigned.ListFields(), key=lambda item: item[0].number):
        if field.is_repeated:
            raise NotImplementedError(f"Digest of the repeated field {field.name}")
        match field.type:
            case FieldDescriptor.TYPE_MESSAGE:
                # NOTE: also serialized if it can have maps, to find its unknown fields
                payload = _serialized_without_unknown_fields(value)
                if _can_have_maps(field.message_type, set()):
                    payload = message_sha256(value).encode('ascii')
            case FieldDescriptor.TYPE_BYTES:
                payload = value
            case FieldDescriptor.TYPE_STRING:
                payload = value.encode('utf-8')
            case FieldDescriptor.TYPE_UINT32:
                payload = str(value).encode('ascii')
            case _:
                raise NotImplementedError(f"Digest of the field {field.name} of type {field.type}")
        digest.update(field.number.to_bytes(8, 'big'))
        digest.update(len(payload).to_bytes(8, 'big'))
        digest.update(payload)
    return digest.hexdigest()


def _check_technology_enums(message: Message):
    """Binary protobuf can carry undeclared numeric enum values. Only walk the technology."""
    for field, value in message.ListFields():
        if field.enum_type is not None:
            for number in value if field.is_repeated else (value,):
                if number not in field.enum_type.values_by_number:
                    raise ValueError(f"Unknown {field.full_name} value {number}")
        elif field.message_type is not None and not field.message_type.GetOptions().map_entry:
            for child in value if field.is_repeated else (value,):
                _check_technology_enums(child)


def _check_device_references(tech: Technology, record: TechnologySelectionRecord):
    # The catalog can select an empty dataset. Its original row order cannot be recovered from
    # the resolved mappings, which the full technology digest covers.
    dataset = TechnologyDataset()
    for mapping in tech.device_models.device_model_mappings:
        if mapping.capacitance_references:
            if not record.datasets.HasField('device_references'):
                raise ValueError("Embedded device references need a selected device reference dataset")
            dataset.device_references.devices.add(lvs_device_class_name=mapping.lvs_device_class_name,
                                                  capacitance_references=mapping.capacitance_references)
    _device_references(Technology(device_models=tech.device_models), dataset)


def _selection(tech: Technology, record: TechnologySelectionRecord) -> TechnologySelection:
    """Restore catalog evidence without resolving its audit path or inferring a physical corner."""
    _id(record.technology_id, 'technology ID')
    _id(record.scenario_id, 'corner ID')
    _provenance(record.catalog_provenance, 'Technology catalog')
    if tech.name != record.technology_id:
        raise ValueError(f"Selected technology {record.technology_id!r} differs from {tech.name!r}")
    if not is_sha256_digest(record.catalog_sha256):
        raise ValueError("Missing or invalid catalog SHA256")

    def identity(dataset: SelectedDatasetIdentity, name: str) -> DatasetIdentity:
        _id(dataset.id, f'{name} dataset ID')
        _provenance(dataset.provenance, f'{name} dataset')
        if not is_sha256_digest(dataset.sha256):
            raise ValueError(f"Missing or invalid {name} dataset identity")
        return DatasetIdentity(dataset.id, dataset.sha256,
                               MessageToDict(dataset.provenance, preserving_proto_field_name=True))

    datasets = record.datasets
    parasitics = tech.process_parasitics
    capacitance = CapacitanceDataset(capacitance=parasitics.capacitance, side_halo=parasitics.side_halo)
    for name, dataset, payload in (('resistance', datasets.resistance, parasitics.resistance),
                                   ('capacitance', datasets.capacitance, capacitance),
                                   ('process stack', datasets.process_stack, tech.process_stack)):
        if message_sha256(payload) != dataset.sha256:
            raise ValueError(f"Resolved technology differs from the selected {name} dataset")
    return TechnologySelection(
        technology_id=record.technology_id, scenario_id=record.scenario_id,
        catalog_path=record.catalog_path, catalog_sha256=record.catalog_sha256,
        resolved_technology_sha256=record.resolved_technology_sha256,
        resistance=identity(datasets.resistance, 'resistance'),
        capacitance=identity(datasets.capacitance, 'capacitance'),
        process_stack=identity(datasets.process_stack, 'process stack'),
        device_references=identity(datasets.device_references, 'device references')
        if datasets.HasField('device_references') else None,
        physical_stack_matches=record.physical_stack_matches, catalog_description=record.catalog_description,
        catalog_provenance=MessageToDict(record.catalog_provenance, preserving_proto_field_name=True))


def pex_input_technology(message: PEXInput) -> TechInfo:
    """Restore the selected technology. The effective halo is applied only at extraction."""
    tech = message.technology
    try:
        _check_technology_enums(tech)
        _validate_values(tech, 'PEX input')
        _check_device_references(tech, message.technology_selection)
        selection = _selection(tech, message.technology_selection)
    except TechDefError as exc:
        raise ValueError(str(exc)) from exc
    if message_sha256(tech) != selection.resolved_technology_sha256:
        raise ValueError('Resolved technology differs from the recorded SHA256')
    pattern = MultipleChoicePattern(message.settings.dielectric_filter)
    selected = TechInfo(tech, pattern, selection=selection)
    names = [layer.name for layer in selected.filterable_dielectric_layers]
    if pattern.unknown_choices(names):
        raise ValueError(f"Invalid dielectric filter {pattern.pattern!r}, valid names: {', '.join(names)}")
    return selected


def _validate_components(message: PEXInput):
    for field in ('connectivity', 'extraction_geometry', 'technology', 'technology_selection', 'settings'):
        if not message.HasField(field):
            raise ValueError(f"Missing PEX input field {field}")
    snapshot, geometry, settings = message.connectivity, message.extraction_geometry, message.settings
    if not message.kpex_version.strip() or message.kpex_version != snapshot.kpex_version or \
            message.kpex_version != geometry.kpex_version:
        raise ValueError("Missing or inconsistent producer versions")
    for field in ('layout', 'schematic', 'lvs_database'):
        if message.HasField(field):
            fingerprint = getattr(message, field)
            if not fingerprint.path.strip() or not is_sha256_digest(fingerprint.sha256):
                raise ValueError(f"Invalid {field} fingerprint")
    if message.HasField('schematic_netlist') != message.HasField('schematic'):
        raise ValueError("The schematic netlist is saved if and only if the schematic fingerprint is")
    if message.HasField('schematic_netlist') and \
            hashlib.sha256(message.schematic_netlist).hexdigest() != message.schematic.sha256:
        raise ValueError("The schematic netlist differs from the one of the schematic fingerprint (SHA256 mismatch)")
    if message.HasField('lvs_inputs'):
        if not message.HasField('lvs_database') or not message.HasField('layout'):
            raise ValueError("LVS inputs need the LVS database and the layout of their run")
        validate_lvs_input_fingerprint(message.lvs_inputs, message.layout)
    if settings.mode not in (Settings.MODE_C, Settings.MODE_CC, Settings.MODE_R, Settings.MODE_RC):
        raise ValueError(f"Saved inputs require mode C, CC, R or RC, got mode {settings.mode}")
    if (settings.mode in (Settings.MODE_R, Settings.MODE_RC)) != message.HasField('r_extraction_request'):
        raise ValueError("A resistance extraction request is saved if and only if the mode is R or RC")
    if settings.port_label_policy not in (Settings.PORT_LABEL_POLICY_AUTO, Settings.PORT_LABEL_POLICY_TOP):
        raise ValueError("Saved inputs require port label policy auto or top")
    validate_rcx25_setting_choices(settings)
    honors_markers = settings.exclusion_marker_mode != Settings.EXCLUSION_MARKER_MODE_IGNORE
    excludes = bool(honors_markers or settings.exclusion_marker_layers or settings.cut_specifications or
                    settings.cut_kept_net_patterns or settings.excluded_net_patterns)
    if excludes != message.HasField('exclusions'):
        raise ValueError("Exclusions are saved if and only if the settings leave something out of the extraction")
    validate_connectivity_snapshot(snapshot)
    # The cell names the run directory and its files on the machine performing extraction.
    cell = snapshot_top_circuit(snapshot).name
    if cell in ('.', '..') or any(char in cell for char in ('/', '\\', ':', '\x00')):
        raise ValueError(f"Unsafe top cell name {cell!r}")
    validate_extraction_geometry(geometry, snapshot, connectivity_sha256(snapshot))
    check_side_halo(settings.side_halo_um, geometry.database_unit_um, layout_bounds(geometry))
    if (geometry.device_modeling == ExtractionGeometry.BLACK_BOX) != settings.blackbox_devices:
        raise ValueError("Extraction geometry and settings disagree on device modeling")
    if message.HasField('exclusions'):
        kinds = {block.kind for block in message.exclusions.blocks}
        if ExtractionExclusions.BLOCK_KIND_MARKER in kinds and not honors_markers:
            raise ValueError("Exclusions with blocks of markers need settings that honor the exclusion markers")
        if (ExtractionExclusions.BLOCK_KIND_CUT in kinds or message.exclusions.labels_outside_cut_cells) \
                and not settings.cut_specifications:
            raise ValueError("Exclusions with blocks of cut cells, or the labels outside them, "
                             "need settings that cut cells")
        layer_names = {layer.name for layer in message.technology.layers} | \
                      {layer.name for layer in message.technology.process_stack.layers}
        try:
            validate_extraction_exclusions(message.exclusions, snapshot, layer_names)
        except ValueError as exc:
            raise ValueError(f"Invalid exclusions: {exc}") from exc
    if message.HasField('r_extraction_request'):
        try:
            _validate_r_extraction_request(message.r_extraction_request, snapshot, geometry)
        except (ValueError, RExtractionTechError) as exc:
            raise ValueError(f"Invalid resistance extraction request: {exc}") from exc
    if message.HasField('device_layer_shapes'):
        if not settings.blackbox_devices:
            raise ValueError("Device layer shapes need black-box device modeling, for the device capacitance checks")
        try:
            validate_device_layer_shapes(message.device_layer_shapes)
        except ValueError as exc:
            raise ValueError(f"Invalid device layer shapes: {exc}") from exc
    pex_input_technology(message)


def validate_pex_input(message: PEXInput):
    """Check a sealed input without modifying the caller's message."""
    # NOTE: before the digest, which an input of another version need not have computed as this one does
    if message.schema_version != PEX_INPUT_SCHEMA_VERSION:
        raise ValueError(f"Unsupported PEX input schema version {message.schema_version}, "
                         f"supported: {PEX_INPUT_SCHEMA_VERSION}; prepare the input again with this kpex")
    unsigned = PEXInput()
    unsigned.CopyFrom(message)
    unsigned.ClearField('content_sha256')
    if not is_sha256_digest(message.content_sha256) or message.content_sha256 != _content_sha256(unsigned):
        raise ValueError("PEX input content SHA256 mismatch")
    del unsigned
    _validate_components(message)


def _validate_r_extraction_request(request: RExtractionRequest, snapshot: ExtractionConnectivity,
                                   geometry: ExtractionGeometry):
    """
    :raise ValueError: if the request disagrees with the connectivity and geometry it was prepared with
    :raise RExtractionTechError: if it breaks its own contract (see check_request)
    """
    check_request(request)
    if request.database_unit_um != geometry.database_unit_um:
        raise ValueError(f"its database unit {request.database_unit_um:g} µm differs from the one of the geometry, "
                         f"{geometry.database_unit_um:g} µm")
    net_names = {net.name for net in snapshot_top_circuit(snapshot).nets}
    requested: Set[str] = set()
    for net_request in request.net_extraction_requests:
        if net_request.net_name not in net_names:
            raise ValueError(f"it has net {net_request.net_name!r}, which the top circuit of the snapshot lacks")
        if net_request.net_name in requested:
            raise ValueError(f"it has net {net_request.net_name!r} more than once")
        requested.add(net_request.net_name)
        for field in _UNSAVED_NET_REQUEST_FIELDS:
            if len(getattr(net_request, field)) > 0:
                raise ValueError(f"it has {field} of net {net_request.net_name!r}, which the input has elsewhere")


def _saved_r_extraction_request(request: RExtractionRequest) -> RExtractionRequest:
    """
    :return: the request without what a PEX input has elsewhere, the request itself if it has nothing of it
    :raise ValueError: for fields unknown to the schema that it would lose, which _content_sha256 can't find then
    """
    if not any(len(getattr(net_request, field)) > 0
               for net_request in request.net_extraction_requests for field in _UNSAVED_NET_REQUEST_FIELDS):
        return request
    if len(UnknownFieldSet(request)) > 0:
        raise ValueError("Unknown protobuf fields")
    nets_field = RExtractionRequest.DESCRIPTOR.fields_by_number[RExtractionRequest.NET_EXTRACTION_REQUESTS_FIELD_NUMBER]
    saved = RExtractionRequest(**{field.name: value for field, value in request.ListFields() if field != nets_field})
    # NOTE: net by net, as a copy of the whole request would have the shapes of all nets
    for net_request in request.net_extraction_requests:
        saved_net_request = RNetExtractionRequest()
        saved_net_request.CopyFrom(net_request)
        if discard_unknown_fields(saved_net_request):
            raise ValueError("Unknown protobuf fields")
        for field in _UNSAVED_NET_REQUEST_FIELDS:
            saved_net_request.ClearField(field)
        saved.net_extraction_requests.append(saved_net_request)
    return saved


def prepare_pex_input(*, connectivity: ExtractionConnectivity, extraction_geometry: ExtractionGeometry,
                      technology: Technology, technology_selection: TechnologySelectionRecord,
                      settings: Settings, lvs_database: Optional[FileFingerprint] = None,
                      layout: Optional[FileFingerprint] = None,
                      device_layer_shapes: Optional[DeviceLayerShapes] = None,
                      exclusions: Optional[ExtractionExclusions] = None,
                      r_extraction_request: Optional[RExtractionRequest] = None,
                      schematic: Optional[FileFingerprint] = None,
                      schematic_netlist: Optional[bytes] = None,
                      lvs_inputs: Optional[LVSInputFingerprint] = None) -> PEXInput:
    """
    Copy the prepared messages and seal their relationship before any run-specific overrides.

    :param device_layer_shapes: of the layout of a black-box extraction, for the device capacitance checks
    :param exclusions: of the layout, if the settings leave anything out of the extraction
    :param r_extraction_request: of the layout, for the modes R and RC (see prepare_r_extraction_request), of which the
                                 input leaves out the shapes and the device terminals of the nets
    :param schematic: of the names and the port order of the connectivity, if any
    :param schematic_netlist: the bytes of that schematic, which the extraction compares with its netlist
    :param lvs_inputs: of the LVS run that wrote the LVS database from the layout, if KPEX ran it
    """
    try:
        saved_r_extraction_request = None if r_extraction_request is None else \
            _saved_r_extraction_request(r_extraction_request)
    except ValueError as exc:
        raise ArtifactError(f"Cannot prepare PEX input: {exc}") from exc
    message = PEXInput(schema_version=PEX_INPUT_SCHEMA_VERSION, kpex_version=connectivity.kpex_version,
                       connectivity=connectivity, extraction_geometry=extraction_geometry,
                       technology=technology, technology_selection=technology_selection, settings=settings,
                       lvs_database=lvs_database, layout=layout, schematic=schematic,
                       device_layer_shapes=device_layer_shapes, exclusions=exclusions,
                       r_extraction_request=saved_r_extraction_request, lvs_inputs=lvs_inputs)
    if schematic_netlist is not None:
        message.schematic_netlist = schematic_netlist
    try:
        message.content_sha256 = _content_sha256(message)
        _validate_components(message)
    except ValueError as exc:
        raise ArtifactError(f"Cannot prepare PEX input: {exc}") from exc
    return message


def write_pex_input(path: Path, message: PEXInput) -> Path:
    """Write a new file without replacing an earlier preparation."""
    ProtobufEncoding.of_path(path)  # NOTE: a wrong suffix is reported before the validation, which takes longer
    try:
        validate_pex_input(message)
    except ValueError as exc:
        raise ArtifactError(f"Invalid PEX input for '{path}': {exc}") from exc
    return _write_validated_pex_input(path, message)


def _write_validated_pex_input(path: Path, message: PEXInput) -> Path:
    """
    Only for a message as prepare_pex_input returned it, unchanged: validating it again takes as long
    as preparing it, and a second copy of a large message.
    """
    return write_message(path, message, encoding=ProtobufEncoding.of_path(path), max_bytes=MAX_PEX_INPUT_BYTES)


def read_pex_input(path: Path, *, sha256: Optional[str] = None) -> PEXInput:
    """Verify the exact bytes when a digest is supplied, then validate the embedded messages."""
    message = read_message(path, PEXInput(), encoding=ProtobufEncoding.of_path(path),
                           max_bytes=MAX_PEX_INPUT_BYTES, sha256=sha256)
    try:
        validate_pex_input(message)
    except ValueError as exc:
        raise ArtifactError(f"Invalid PEX input '{path}': {exc}") from exc
    return message
