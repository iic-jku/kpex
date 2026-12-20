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

"""
Write and read the extraction geometry of an extraction (see protos/kpex/layout/extraction_geometry.proto),
checked against its contract and its connectivity snapshot without KLayout. Values are never repaired.

NOTE: the polygons are checked for what can be checked in time linear in their points: a ring has
      at least 3 points. That rings are simple and holes lie inside their hull, the frontend that
      produced them guarantees, and the geometry libraries that read them normalize.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Final, Iterable, Set, Tuple, TYPE_CHECKING

from .artifacts import ArtifactError, ProtobufEncoding, is_sha256_digest, read_message, write_message_artifact
from .connectivity_snapshot import snapshot_top_circuit
from .pex_result import pex_result_max_bytes

if TYPE_CHECKING:
    from kpex_protobuf.kpex.connectivity.connectivity_snapshot_pb2 import ExtractionConnectivity
    from kpex_protobuf.kpex.geometry.planar_shapes_pb2 import Polygon2D
    from kpex_protobuf.kpex.layout.device_layer_shapes_pb2 import DeviceLayerShapes
    from kpex_protobuf.kpex.layout.extraction_geometry_pb2 import ExtractionGeometry
    from kpex_protobuf.kpex.result.artifact_pb2 import ArtifactReference

EXTRACTION_GEOMETRY_SCHEMA_VERSION: Final[int] = 1


def write_extraction_geometry(path: Path,
                              root: Path,
                              geometry: ExtractionGeometry,
                              snapshot: ExtractionConnectivity,
                              snapshot_sha256: str) -> ArtifactReference:
    """
    :param path: of the geometry, below the directory root of the result that refers to it,
                 whose suffix names its encoding; an earlier geometry there is replaced
    :param snapshot: the connectivity snapshot whose IDs the geometry refers to, valid
    :param snapshot_sha256: the digest of the bytes of the snapshot
    :return: the reference to the geometry, for its result, with the digest of the bytes written
    :raise ArtifactError: for a geometry that read_extraction_geometry rejects, which is not written
    """
    try:
        validate_extraction_geometry(geometry, snapshot, snapshot_sha256)
    except ValueError as exc:
        raise ArtifactError(f"Invalid extraction geometry for '{path}': {exc}") from exc
    encoding = ProtobufEncoding.of_path(path)
    return write_message_artifact(path, root, geometry, replace=True, encoding=encoding,
                                  max_bytes=pex_result_max_bytes(encoding))


def read_extraction_geometry(path: Path,
                             *,
                             sha256: str,
                             snapshot: ExtractionConnectivity,
                             snapshot_sha256: str) -> ExtractionGeometry:
    """
    :param path: of the geometry, whose suffix names its encoding
    :param sha256: the digest that its result records, which the bytes read must have
    :param snapshot: the connectivity snapshot whose IDs the geometry refers to, valid
    :param snapshot_sha256: the digest of the bytes of the snapshot, which the geometry must name
    :raise ArtifactError: for a geometry that is unreadable, differs from its digest, violates its contract
                          or doesn't fit the snapshot
    """
    from kpex_protobuf.kpex.layout.extraction_geometry_pb2 import ExtractionGeometry
    encoding = ProtobufEncoding.of_path(path)
    geometry = read_message(path, ExtractionGeometry(), max_bytes=pex_result_max_bytes(encoding), encoding=encoding,
                            sha256=sha256)
    try:
        validate_extraction_geometry(geometry, snapshot, snapshot_sha256)
    except ValueError as exc:
        raise ArtifactError(f"Invalid extraction geometry '{path}': {exc}") from exc
    return geometry


def layout_bounds(geometry: ExtractionGeometry) -> Tuple[int, int, int, int]:
    """
    :return: the bounds of the layout (in database units): left, bottom, right and top
    """
    bounds = geometry.layout_bounds
    return bounds.lower_left.x, bounds.lower_left.y, bounds.upper_right.x, bounds.upper_right.y


def validate_extraction_geometry(geometry: ExtractionGeometry,
                                 snapshot: ExtractionConnectivity,
                                 snapshot_sha256: str):
    """
    :param snapshot: the connectivity snapshot whose IDs the geometry refers to, valid
                     (see validate_connectivity_snapshot)
    :param snapshot_sha256: the digest of the bytes of the snapshot, which the geometry must name
    :raise ValueError: naming the first violation of the contract
    """
    from kpex_protobuf.kpex.layout.extraction_geometry_pb2 import ExtractionGeometry
    if geometry.schema_version != EXTRACTION_GEOMETRY_SCHEMA_VERSION:
        raise ValueError(f'unsupported schema version {geometry.schema_version}, '
                         f'supported: {EXTRACTION_GEOMETRY_SCHEMA_VERSION}')
    if not is_sha256_digest(geometry.connectivity_snapshot_sha256):
        raise ValueError(f"the digest of its connectivity snapshot is no SHA256 digest: "
                         f"'{geometry.connectivity_snapshot_sha256}'")
    if geometry.connectivity_snapshot_sha256 != snapshot_sha256:
        raise ValueError(f"it is of the connectivity snapshot {geometry.connectivity_snapshot_sha256}, "
                         f"not of {snapshot_sha256}")
    if not (math.isfinite(geometry.database_unit_um) and geometry.database_unit_um > 0):
        raise ValueError(f'the database unit is not positive and finite: {geometry.database_unit_um} µm')
    if not geometry.HasField('layout_bounds'):
        raise ValueError('the layout bounds are missing')
    lower_left, upper_right = geometry.layout_bounds.lower_left, geometry.layout_bounds.upper_right
    if lower_left.x > upper_right.x or lower_left.y > upper_right.y:
        raise ValueError(f'the layout bounds are inverted: lower left ({lower_left.x}, {lower_left.y}), '
                         f'upper right ({upper_right.x}, {upper_right.y})')
    if geometry.device_modeling == ExtractionGeometry.DEVICE_MODELING_UNSPECIFIED or \
            geometry.device_modeling not in ExtractionGeometry.DeviceModeling.values():
        supported = ', '.join(name for name, number in ExtractionGeometry.DeviceModeling.items() if number)
        raise ValueError(f'unsupported device modeling {geometry.device_modeling}, supported: {supported}')

    top_circuit = snapshot_top_circuit(snapshot)
    net_ids = {net.id for net in top_circuit.nets}
    terminal_nets_by_device = {device.id: device.terminal_net_ids for device in top_circuit.devices}

    layer_ids: Set[int] = set()
    layer_names: Set[str] = set()
    for layer in geometry.layers:
        if layer.id == 0:
            raise ValueError('a layer has ID 0, IDs are positive')
        if layer.id in layer_ids:
            raise ValueError(f'a layer has the ID {layer.id} of another')
        if not layer.lvs_layer_name:
            raise ValueError(f'layer {layer.id} has no LVS layer name')
        if layer.lvs_layer_name in layer_names:
            raise ValueError(f"the LVS layer name '{layer.lvs_layer_name}' is not unique")
        layer_ids.add(layer.id)
        layer_names.add(layer.lvs_layer_name)
        where = f"layer '{layer.lvs_layer_name}'"
        nets_of_layer: Set[int] = set()
        for net_shapes in layer.net_shapes:
            if net_shapes.net_id not in net_ids:
                raise ValueError(f'shapes on {where} refer to net {net_shapes.net_id}, '
                                 f'which the top circuit of the snapshot lacks')
            if net_shapes.net_id in nets_of_layer:
                raise ValueError(f'{where} has the shapes of net {net_shapes.net_id} more than once')
            nets_of_layer.add(net_shapes.net_id)
            check_polygons(net_shapes.polygons, f'net {net_shapes.net_id} on {where}')

    terminal_layers: Set[Tuple[int, int, int]] = set()
    for region in geometry.terminal_regions:
        what = f'the region of terminal {region.terminal_index} of device {region.device_id}'
        terminal_nets = terminal_nets_by_device.get(region.device_id)
        if terminal_nets is None:
            raise ValueError(f'{what} refers to a device that the top circuit of the snapshot lacks')
        if region.terminal_index >= len(terminal_nets):
            raise ValueError(f'{what} refers to a terminal its device lacks, which has {len(terminal_nets)} terminals')
        if terminal_nets[region.terminal_index] == 0:
            raise ValueError(f'terminal {region.terminal_index} of device {region.device_id} is unconnected '
                             f'and cannot have a region')
        if region.layer_id not in layer_ids:
            raise ValueError(f'{what} refers to layer {region.layer_id}, which the geometry lacks')
        key = (region.device_id, region.terminal_index, region.layer_id)
        if key in terminal_layers:
            raise ValueError(f'{what} on layer {region.layer_id} is there more than once')
        terminal_layers.add(key)
        check_polygons(region.polygons, f'{what} on layer {region.layer_id}')


def check_polygons(polygons: Iterable[Polygon2D], what: str):
    """
    :param what: whose polygons they are, for the message of the error
    :raise ValueError: for a polygon that breaks the contract of Polygon2D, as far as this module checks it
    """
    for polygon in polygons:
        for ring_kind, ring in (('an outer ring', polygon.outer), *(('a hole', hole) for hole in polygon.holes)):
            if len(ring.points) < 3:
                raise ValueError(f'a polygon of {what} has {ring_kind} of {len(ring.points)} points, '
                                 f'not at least 3')
            # NOTE: which a simple ring never does, unlike one with a cutline to a hole (see planar_shapes.proto);
            #       the exporter makes them simple, which a check of their edges would take quadratic time to tell
            points = set()
            for point in ring.points:
                if (point.x, point.y) in points:
                    raise ValueError(f'a polygon of {what} has {ring_kind} that passes the point '
                                     f'({point.x}, {point.y}) twice, which a simple ring does not')
                points.add((point.x, point.y))


def validate_device_layer_shapes(shapes: DeviceLayerShapes):
    """
    :raise ValueError: naming the first violation of the contract (see protos/kpex/layout/device_layer_shapes.proto)
    """
    gds_pairs: Set[Tuple[int, int]] = set()
    for layer in shapes.layers:
        gds_pair = (layer.gds_pair.layer, layer.gds_pair.datatype)
        what = f'device layer {gds_pair[0]}/{gds_pair[1]}'
        if gds_pair in gds_pairs:
            raise ValueError(f'the shapes of {what} are there more than once')
        gds_pairs.add(gds_pair)
        check_polygons(layer.polygons, what)
