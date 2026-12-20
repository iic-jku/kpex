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
checked against its contract and its connectivity snapshot without KLayout, and take its shapes by layer and net
(see ExtractionGeometrySource). Values are never repaired.

NOTE: the polygons are checked for what can be checked in time linear in their points: a ring has
      at least 3 points. That rings are simple and holes lie inside their hull, the frontend that
      produced them guarantees, and the geometry libraries that read them normalize.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import AbstractSet, Dict, Final, FrozenSet, Iterable, Iterator, List, Optional, Protocol, \
    Sequence, Set, Tuple, TYPE_CHECKING

from .artifacts import ArtifactError, ProtobufEncoding, is_sha256_digest, read_message, write_message_artifact
from .connectivity_snapshot import snapshot_top_circuit
from .pex_result import pex_result_max_bytes
from .planar_geometry import GridBox

if TYPE_CHECKING:
    from kpex_protobuf.kpex.connectivity.connectivity_snapshot_pb2 import ExtractionConnectivity
    from kpex_protobuf.kpex.geometry.planar_shapes_pb2 import Polygon2D, Ring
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


class ExtractionGeometrySource(Protocol):
    """
    The shapes of a valid extraction geometry, by layer and net, as an extraction takes them: of a message in memory
    (InMemoryExtractionGeometry), or of an indexed file, read as they are taken (IndexedExtractionGeometryReader),
    so that the shapes not taken are not in memory
    """

    @property
    def header(self) -> ExtractionGeometry:
        """
        Its metadata and layers, with or without their shapes, which the methods take
        """

    def layer_ids_with_net_shapes(self) -> FrozenSet[int]:
        """
        :return: the layers on which nets have shapes
        """

    def net_shapes(self, layer_id: int,
                   net_ids: Optional[AbstractSet[int]] = None) -> Iterator[ExtractionGeometry.NetShapes]:
        """
        :param net_ids: of the nets whose shapes to take, None for all
        :return: the shapes of the nets on the layer, those of a net in one part or several, to convert as they are
                 taken: a part keeps what the source read with it in memory, as long as it is kept
        :raise ValueError: for a layer that the geometry lacks
        :raise ArtifactError: for shapes that cannot be read
        """

    def terminal_regions(self, layer_ids: Optional[AbstractSet[int]] = None
                         ) -> Iterator[ExtractionGeometry.TerminalRegion]:
        """
        :param layer_ids: of the layers whose regions to take, None for all
        :return: the terminal regions on the layers, each whole, which may be kept: a region keeps nothing else
                 of the source in memory
        :raise ValueError: for a layer that the geometry lacks
        :raise ArtifactError: for regions that cannot be read
        """

    def read(self) -> ExtractionGeometry:
        """
        :return: the whole geometry as one message: the own one of a source in memory, which a change of it changes,
                 else a new one
        :raise ArtifactError: for shapes that cannot be read
        """


class InMemoryExtractionGeometry:
    """
    An extraction geometry in memory, as one message (see ExtractionGeometrySource)
    """

    def __init__(self, message: ExtractionGeometry):
        """
        :param message: valid (see validate_extraction_geometry)
        """
        self.message = message

    @property
    def header(self) -> ExtractionGeometry:
        return self.message

    def layer_ids_with_net_shapes(self) -> FrozenSet[int]:
        return frozenset(layer.id for layer in self.message.layers if layer.net_shapes)

    def net_shapes(self, layer_id: int,
                   net_ids: Optional[AbstractSet[int]] = None) -> Iterator[ExtractionGeometry.NetShapes]:
        layer = next((layer for layer in self.message.layers if layer.id == layer_id), None)
        if layer is None:
            raise ValueError(f'the geometry has no layer {layer_id}')
        return (net_shapes for net_shapes in layer.net_shapes if net_ids is None or net_shapes.net_id in net_ids)

    def terminal_regions(self, layer_ids: Optional[AbstractSet[int]] = None
                         ) -> Iterator[ExtractionGeometry.TerminalRegion]:
        if layer_ids is not None:
            unknown = sorted(layer_ids - {layer.id for layer in self.message.layers})
            if unknown:
                raise ValueError(f'the geometry has no layers {unknown}')
        return (region for region in self.message.terminal_regions
                if layer_ids is None or region.layer_id in layer_ids)

    def read(self) -> ExtractionGeometry:
        return self.message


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
    checker = ExtractionGeometryChecker(geometry, snapshot, snapshot_sha256)
    for layer in geometry.layers:
        for net_shapes in layer.net_shapes:
            checker.check_net_shapes(layer.id, net_shapes)
    for region in geometry.terminal_regions:
        checker.check_terminal_region(region)


class ExtractionGeometryChecker:
    """
    Checks an extraction geometry against its contract and its connectivity snapshot in parts, as a writer that
    streams it has them: its header first, then the net shapes and the terminal regions, in any order
    """

    def __init__(self,
                 header: ExtractionGeometry,
                 snapshot: ExtractionConnectivity,
                 snapshot_sha256: str):
        """
        :param header: the geometry, whose metadata and layers it checks, but not their shapes
        :param snapshot: the connectivity snapshot whose IDs the geometry refers to, valid
                         (see validate_connectivity_snapshot)
        :param snapshot_sha256: the digest of the bytes of the snapshot, which the geometry must name
        :raise ValueError: naming the first violation of the contract
        """
        from kpex_protobuf.kpex.layout.extraction_geometry_pb2 import ExtractionGeometry
        if header.schema_version != EXTRACTION_GEOMETRY_SCHEMA_VERSION:
            raise ValueError(f'unsupported schema version {header.schema_version}, '
                             f'supported: {EXTRACTION_GEOMETRY_SCHEMA_VERSION}')
        if not is_sha256_digest(header.connectivity_snapshot_sha256):
            raise ValueError(f"the digest of its connectivity snapshot is no SHA256 digest: "
                             f"'{header.connectivity_snapshot_sha256}'")
        if header.connectivity_snapshot_sha256 != snapshot_sha256:
            raise ValueError(f"it is of the connectivity snapshot {header.connectivity_snapshot_sha256}, "
                             f"not of {snapshot_sha256}")
        if not (math.isfinite(header.database_unit_um) and header.database_unit_um > 0):
            raise ValueError(f'the database unit is not positive and finite: {header.database_unit_um} µm')
        if not header.HasField('layout_bounds'):
            raise ValueError('the layout bounds are missing')
        lower_left, upper_right = header.layout_bounds.lower_left, header.layout_bounds.upper_right
        if lower_left.x > upper_right.x or lower_left.y > upper_right.y:
            raise ValueError(f'the layout bounds are inverted: lower left ({lower_left.x}, {lower_left.y}), '
                             f'upper right ({upper_right.x}, {upper_right.y})')
        if header.device_modeling == ExtractionGeometry.DEVICE_MODELING_UNSPECIFIED or \
                header.device_modeling not in ExtractionGeometry.DeviceModeling.values():
            supported = ', '.join(name for name, number in ExtractionGeometry.DeviceModeling.items() if number)
            raise ValueError(f'unsupported device modeling {header.device_modeling}, supported: {supported}')

        top_circuit = snapshot_top_circuit(snapshot)
        self._net_ids: Set[int] = {net.id for net in top_circuit.nets}
        self._terminal_nets_by_device: Dict[int, Sequence[int]] = {device.id: device.terminal_net_ids
                                                                   for device in top_circuit.devices}
        # The LVS layer names by layer ID
        self._layer_names: Dict[int, str] = {}
        layer_names: Set[str] = set()
        for layer in header.layers:
            if layer.id == 0:
                raise ValueError('a layer has ID 0, IDs are positive')
            if layer.id in self._layer_names:
                raise ValueError(f'a layer has the ID {layer.id} of another')
            if not layer.lvs_layer_name:
                raise ValueError(f'layer {layer.id} has no LVS layer name')
            if layer.lvs_layer_name in layer_names:
                raise ValueError(f"the LVS layer name '{layer.lvs_layer_name}' is not unique")
            self._layer_names[layer.id] = layer.lvs_layer_name
            layer_names.add(layer.lvs_layer_name)
        self._nets_of_layers: Set[Tuple[int, int]] = set()  # layer ID, net ID
        self._terminal_layers: Set[Tuple[int, int, int]] = set()  # device ID, terminal index, layer ID

    def check_net_shapes(self, layer_id: int, net_shapes: ExtractionGeometry.NetShapes) -> List[GridBox]:
        """
        :param layer_id: of a layer of the header
        :return: the bounds of each polygon (see _check_polygon)
        :raise ValueError: for net shapes that violate the contract, or a net whose shapes on the layer it checked
        """
        where = f"layer '{self._layer_names[layer_id]}'"
        if net_shapes.net_id not in self._net_ids:
            raise ValueError(f'shapes on {where} refer to net {net_shapes.net_id}, '
                             f'which the top circuit of the snapshot lacks')
        key = (layer_id, net_shapes.net_id)
        if key in self._nets_of_layers:
            raise ValueError(f'{where} has the shapes of net {net_shapes.net_id} more than once')
        self._nets_of_layers.add(key)
        return check_polygons(net_shapes.polygons, f'net {net_shapes.net_id} on {where}')

    def check_terminal_region(self, region: ExtractionGeometry.TerminalRegion) -> List[GridBox]:
        """
        :return: the bounds of each polygon (see _check_polygon)
        :raise ValueError: for a region that violates the contract, or of a terminal whose region on its layer
                           it checked
        """
        what = f'the region of terminal {region.terminal_index} of device {region.device_id}'
        terminal_nets = self._terminal_nets_by_device.get(region.device_id)
        if terminal_nets is None:
            raise ValueError(f'{what} refers to a device that the top circuit of the snapshot lacks')
        if region.terminal_index >= len(terminal_nets):
            raise ValueError(f'{what} refers to a terminal its device lacks, which has {len(terminal_nets)} terminals')
        if terminal_nets[region.terminal_index] == 0:
            raise ValueError(f'terminal {region.terminal_index} of device {region.device_id} is unconnected '
                             f'and cannot have a region')
        if region.layer_id not in self._layer_names:
            raise ValueError(f'{what} refers to layer {region.layer_id}, which the geometry lacks')
        key = (region.device_id, region.terminal_index, region.layer_id)
        if key in self._terminal_layers:
            raise ValueError(f'{what} on layer {region.layer_id} is there more than once')
        self._terminal_layers.add(key)
        return check_polygons(region.polygons, f'{what} on layer {region.layer_id}')


def check_polygons(polygons: Iterable[Polygon2D], what: str) -> List[GridBox]:
    """
    :param what: whose polygons they are, for the message of the error
    :return: the bounds of the points of each polygon
    :raise ValueError: for a polygon that breaks the contract of Polygon2D, as far as this module checks it
    """
    return [_check_polygon(polygon, what) for polygon in polygons]


def _check_polygon(polygon: Polygon2D, what: str) -> GridBox:
    """
    :param what: whose polygon it is, for the message of the error
    :return: the bounds of its points, of the holes too
    :raise ValueError: for a polygon that breaks the contract of Polygon2D, as far as this module checks it
    """
    # NOTE: in one pass over the points of a ring, as reading them from their messages takes most of the time
    points = _checked_ring(polygon.outer, 'an outer ring', what)
    for hole in polygon.holes:
        points += _checked_ring(hole, 'a hole', what)
    xs, ys = zip(*points)
    return GridBox((min(xs), min(ys)), (max(xs), max(ys)))


def _checked_ring(ring: Ring, ring_kind: str, what: str) -> List[Tuple[int, int]]:
    """
    :return: its points
    :raise ValueError: see _check_polygon
    """
    points = [(point.x, point.y) for point in ring.points]
    if len(points) < 3:
        raise ValueError(f'a polygon of {what} has {ring_kind} of {len(points)} points, not at least 3')
    # NOTE: which a simple ring never does, unlike one with a cutline to a hole (see planar_shapes.proto);
    #       the exporter makes them simple, which a check of their edges would take quadratic time to tell
    if len(set(points)) != len(points):
        seen: Set[Tuple[int, int]] = set()
        for x, y in points:
            if (x, y) in seen:
                raise ValueError(f'a polygon of {what} has {ring_kind} that passes the point ({x}, {y}) twice, '
                                 f'which a simple ring does not')
            seen.add((x, y))
    return points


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
