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

"""Saved results of the 2.5D engine, of small hand-built resistor networks, without KLayout."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, FrozenSet, List, Sequence

from kpex.common.artifacts import ProtobufEncoding, artifact_reference, write_message
from kpex.common.connectivity_snapshot import (
    CONNECTIVITY_SNAPSHOT_SCHEMA_VERSION, read_connectivity_snapshot, snapshot_net_names,
    snapshot_port_labels_by_net_name, write_connectivity_snapshot,
)
from kpex.common.extraction_geometry import EXTRACTION_GEOMETRY_SCHEMA_VERSION, write_extraction_geometry
from kpex.common.indexed_extraction_geometry import write_indexed_extraction_geometry
from kpex.common.indexed_file import INDEXED_FILE_SUFFIX
from kpex.common.pex_result import PEX_RESULT_SCHEMA_VERSION
from kpex_protobuf.kpex.connectivity.connectivity_snapshot_pb2 import ExtractionConnectivity
from kpex_protobuf.kpex.layout.extraction_geometry_pb2 import ExtractionGeometry
from kpex_protobuf.kpex.r.r_network_pb2 import RNode, RNodeRef
from kpex_protobuf.kpex.result.pex_result_pb2 import NodeReference, PEXResult, RCX25ExtractionSettings as Settings
from kpex.types import Label, NetName
from tests.common.saved_pex_result import TECHNOLOGY_SHA256

CELL_NAME = 'cell'
SUBSTRATE_NET_NAME = 'VSUBS'


@dataclass(frozen=True)
class SavedRCX25Result:
    path: Path
    encoding: ProtobufEncoding
    lvs_database: Path
    connectivity_snapshot: Path
    extraction_geometry: Path

    def net_names(self) -> FrozenSet[NetName]:
        """
        :return: the names of the nets of the circuit of its connectivity snapshot, which the netlists of the result
                 name no other node with (see snapshot_net_names)
        """
        return snapshot_net_names(read_connectivity_snapshot(self.connectivity_snapshot))

    def port_labels_by_net_name(self) -> Dict[NetName, List[Label]]:
        """
        :return: the labels of the ports of the nets of several of its connectivity snapshot
                 (see snapshot_port_labels_by_net_name)
        """
        return snapshot_port_labels_by_net_name(read_connectivity_snapshot(self.connectivity_snapshot))


def connectivity_snapshot(other_net_names: Sequence[NetName] = ()) -> ExtractionConnectivity:
    """
    The circuit of rcx25_result: the nets A and B, without devices, and the substrate net, which it lacks

    :param other_net_names: of nets of the circuit without shapes, each with a port of its name
    """
    snapshot = ExtractionConnectivity(schema_version=CONNECTIVITY_SNAPSHOT_SCHEMA_VERSION, kpex_version='0.0.0',
                                    top_circuit_id=1, new_substrate_net_name=SUBSTRATE_NET_NAME)
    circuit = snapshot.circuits.add(id=1, name=CELL_NAME)
    for net_id, net_name in enumerate(('A', 'B', *other_net_names), start=1):
        circuit.nets.add(id=net_id, name=net_name)
        circuit.ports.add(id=net_id, name=net_name, net_id=net_id)
    return snapshot


def extraction_geometry(snapshot_sha256: str) -> ExtractionGeometry:
    """
    The shapes of the circuit of rcx25_result: a wire of each net A and B, side by side
    """
    geometry = ExtractionGeometry(schema_version=EXTRACTION_GEOMETRY_SCHEMA_VERSION, kpex_version='0.0.0',
                                  connectivity_snapshot_sha256=snapshot_sha256, database_unit_um=0.001,
                                  device_modeling=ExtractionGeometry.BLACK_BOX)
    geometry.layout_bounds.upper_right.x, geometry.layout_bounds.upper_right.y = 1000, 300
    layer = geometry.layers.add(id=1, lvs_layer_name='metal1')
    for net_id, bottom in ((1, 0), (2, 200)):
        outer = layer.net_shapes.add(net_id=net_id).polygons.add().outer
        for x, y in ((0, bottom), (1000, bottom), (1000, bottom + 100), (0, bottom + 100)):
            outer.points.add(x=x, y=y)
    return geometry


def rcx25_result(root: Path, lvs_database: Path, snapshot: Path, geometry: Path,
                 mode: Settings.Mode = Settings.MODE_RC) -> PEXResult:
    """
    A result of the nets A and B, each with a resistor network of two nodes, A of IDs 1 and 2, B of 5 and 6,
    coupled to each other and to the substrate

    :param root: the result's directory
    :param lvs_database: in the result's directory, the LVS database that the run's LVS wrote
    :param snapshot: in the result's directory, the connectivity snapshot of the run (see connectivity_snapshot)
    :param geometry: in the result's directory, the extraction geometry of the run (see extraction_geometry)
    :param mode: R leaves out the capacitances, C and CC the resistor networks
    """
    result = PEXResult(schema_version=PEX_RESULT_SCHEMA_VERSION, kpex_version='0.0.0')
    result.inputs.technology.resolved_technology_sha256 = TECHNOLOGY_SHA256
    result.inputs.lvs_database_artifact.CopyFrom(artifact_reference(lvs_database, root))
    result.inputs.connectivity_snapshot.CopyFrom(artifact_reference(snapshot, root))
    result.inputs.extraction_geometry.CopyFrom(artifact_reference(geometry, root))
    cell = result.top_cell_extraction_result
    cell.cell_name = CELL_NAME
    extraction = cell.rcx25_extraction
    extraction.settings.CopyFrom(Settings(mode=mode, blackbox_devices=True, side_halo_um=8.0,
                                          port_label_policy=Settings.PORT_LABEL_POLICY_AUTO,
                                          exclusion_marker_mode=Settings.EXCLUSION_MARKER_MODE_IGNORE))
    extraction.database_unit_um = 0.001
    has_networks = mode in (Settings.MODE_R, Settings.MODE_RC)
    if has_networks:
        for net_name, first_node_id in (('A', 1), ('B', 5)):
            network = cell.r_result.networks.add(net_name=net_name)
            for node_id in (first_node_id, first_node_id + 1):
                # NOTE: as the R extractor names them, each a netlist node of its own
                network.nodes.add(node_id=node_id, node_name=f'n{node_id}', net_name=f'{net_name}.n{node_id}',
                                  node_kind=RNode.KIND_WIRE_JUNCTION)
            network.elements.add(element_id=1, node_a=RNodeRef(node_id=first_node_id),
                                 node_b=RNodeRef(node_id=first_node_id + 1), resistance=1.5)
    if mode != Settings.MODE_R:
        def node(net_name: str, node_id: int) -> NodeReference:
            if has_networks:
                return NodeReference(net_name=net_name, node_id=node_id)
            return NodeReference(net_name=net_name)

        substrate = NodeReference(net_name=SUBSTRATE_NET_NAME)
        analytical = cell.c_result.analytical_result
        analytical.substrate_net_name = SUBSTRATE_NET_NAME
        analytical.capacitances.add(node_a=node('A', 1), node_b=node('B', 5), capacitance=1.0e-15)
        analytical.capacitances.add(node_a=node('A', 2), node_b=substrate, capacitance=2.0e-16)
        analytical.capacitances.add(node_a=node('B', 6), node_b=substrate, capacitance=0.0)
    return result


def save_rcx25_result(directory: Path, *,
                      mode: Settings.Mode = Settings.MODE_RC,
                      encoding: ProtobufEncoding = ProtobufEncoding.BINARY,
                      other_net_names: Sequence[NetName] = ()) -> SavedRCX25Result:
    """
    The result of rcx25_result, saved with the LVS database, the connectivity snapshot and the extraction geometry
    it derives from

    :param other_net_names: see connectivity_snapshot
    """
    directory.mkdir(parents=True)
    lvs_database = directory / f'{CELL_NAME}.lvsdb.gz'
    lvs_database.write_bytes(b'LVS database of the run')
    snapshot = connectivity_snapshot(other_net_names)
    snapshot_reference = write_connectivity_snapshot(
        directory / f'{CELL_NAME}_k25d_pex_connectivity{encoding.suffix}', directory, snapshot)
    # NOTE: as a run saves it: indexed for a binary result
    if encoding == ProtobufEncoding.BINARY:
        write_geometry, geometry_suffix = write_indexed_extraction_geometry, INDEXED_FILE_SUFFIX
    else:
        write_geometry, geometry_suffix = write_extraction_geometry, encoding.suffix
    geometry = directory / write_geometry(
        directory / f'{CELL_NAME}_k25d_pex_geometry{geometry_suffix}', directory,
        extraction_geometry(snapshot_reference.sha256), snapshot, snapshot_reference.sha256).path
    snapshot_path = directory / snapshot_reference.path
    path = write_message(directory / f'{CELL_NAME}_k25d_pex_result{encoding.suffix}',
                         rcx25_result(directory, lvs_database, snapshot_path, geometry, mode), encoding=encoding)
    return SavedRCX25Result(path=path, encoding=encoding, lvs_database=lvs_database,
                            connectivity_snapshot=snapshot_path, extraction_geometry=geometry)
