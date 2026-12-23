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
The saved result of the 2.5D engine: what extraction saves, before any netlist is written,
and the summary that the netlists derive from it, also when they are written again from a saved result.
"""

from __future__ import annotations

import math
from typing import Collection, Dict, Final, List, Mapping, Optional, Sequence, TYPE_CHECKING

from ._summary import (
    ExtractionSummary, NetCoupleKey, NetworkNodeNames, node_names_by_network, summarize_networks,
)
from .pex_mode import PEXMode
from ..common.artifacts import ArtifactError
from ..common.pex_result import PEX_RESULT_SCHEMA_VERSION
from ..types import Label, NetName
from ..version import __version__

import kpex_protobuf.kpex.r.r_network_pb2 as r_network_pb2
from kpex_protobuf.kpex.result.pex_result_pb2 import (
    ExclusionOutcome, ExtractionInputProvenance, NodeReference, PEXResult, RCX25ExtractionSettings, RExtractionResult,
)

if TYPE_CHECKING:
    from .exclusion import ExclusionMarkerMode, Exclusions

# NOTE: the extraction has the capacitances in fF, the saved result in F, and the summary that the netlists
#       derive from it in fF again. The constant is exact, but each conversion rounds once: read back,
#       a capacitance differs from the extraction's by at most one unit in the last place
FEMTOFARADS_PER_FARAD: Final[float] = 1e15


def mode_setting(pex_mode: PEXMode) -> RCX25ExtractionSettings.Mode:
    Mode = RCX25ExtractionSettings.Mode
    match pex_mode:
        case PEXMode.C:
            return Mode.MODE_C
        case PEXMode.CC:
            return Mode.MODE_CC
        case PEXMode.RC:
            return Mode.MODE_RC
        case PEXMode.R:
            return Mode.MODE_R
        case _:
            raise NotImplementedError(f"Saved setting of the 2.5D mode {pex_mode!r}")


def port_label_policy_setting(port_labels: str) -> RCX25ExtractionSettings.PortLabelPolicy:
    """
    :param port_labels: one of PORT_LABEL_MODES
    """
    Policy = RCX25ExtractionSettings.PortLabelPolicy
    match port_labels:
        case 'auto':
            return Policy.PORT_LABEL_POLICY_AUTO
        case 'top':
            return Policy.PORT_LABEL_POLICY_TOP
        case _:
            raise NotImplementedError(f"Saved setting of the port-label policy {port_labels!r}")


def exclusion_marker_mode_setting(mode: ExclusionMarkerMode) -> RCX25ExtractionSettings.ExclusionMarkerMode:
    from .exclusion import ExclusionMarkerMode

    Mode = RCX25ExtractionSettings.ExclusionMarkerMode
    match mode:
        case ExclusionMarkerMode.IGNORE:
            return Mode.EXCLUSION_MARKER_MODE_IGNORE
        case ExclusionMarkerMode.TIE:
            return Mode.EXCLUSION_MARKER_MODE_TIE
        case ExclusionMarkerMode.PORTS:
            return Mode.EXCLUSION_MARKER_MODE_PORTS
        case _:
            raise NotImplementedError(f"Saved setting of the exclusion marker mode {mode!r}")


def rcx25_extraction_settings(*,
                              pex_mode: PEXMode,
                              blackbox_devices: bool,
                              side_halo_um: float,
                              scale_ratio_to_fit_halo: bool,
                              port_labels: str,
                              dielectric_filter: str,
                              exclusion_marker_mode: ExclusionMarkerMode,
                              exclusion_marker_layers: Sequence[str],
                              cut_specifications: Sequence[str],
                              cut_kept_net_patterns: Sequence[str],
                              excluded_net_patterns: Sequence[str]) -> RCX25ExtractionSettings:
    """
    :param side_halo_um: of the technology, or of --halo
    :param dielectric_filter: the pattern of --diel
    """
    return RCX25ExtractionSettings(mode=mode_setting(pex_mode),
                                   blackbox_devices=blackbox_devices,
                                   side_halo_um=side_halo_um,
                                   scale_ratio_to_fit_halo=scale_ratio_to_fit_halo,
                                   port_label_policy=port_label_policy_setting(port_labels),
                                   dielectric_filter=dielectric_filter,
                                   exclusion_marker_mode=exclusion_marker_mode_setting(exclusion_marker_mode),
                                   exclusion_marker_layers=exclusion_marker_layers,
                                   cut_specifications=cut_specifications,
                                   cut_kept_net_patterns=cut_kept_net_patterns,
                                   excluded_net_patterns=excluded_net_patterns)


def exclusion_outcome(exclusions: Optional[Exclusions]) -> ExclusionOutcome:
    """
    :param exclusions: what the extraction left out, None if nothing
    """
    if exclusions is None:
        return ExclusionOutcome()
    return ExclusionOutcome(
        removed_device_ids=sorted(exclusions.removed_device_blocks),
        floating_net_names=sorted(exclusions.floating_net_names),
        nets_only_named_by_cut_cells=sorted(net_name for net_name in exclusions.labels_by_net_name
                                            if exclusions.is_only_named_by_cut_cells(net_name)))


def node_references(networks: Sequence[r_network_pb2.RNetwork],
                    circuit_net_names: Collection[NetName],
                    port_labels_by_net: Mapping[NetName, Sequence[Label]]) -> Dict[NetName, NodeReference]:
    """
    :param circuit_net_names: see node_names_by_network
    :param port_labels_by_net: see label_port_names
    :return: the reference of each node of the netlist that the resistor networks have:
             of the nodes it is, that of the lowest node ID
    """
    references: Dict[NetName, NodeReference] = {}
    for net_name, names in node_names_by_network(networks, circuit_net_names, port_labels_by_net).items():
        for node_id in sorted(names.by_node_id):
            references.setdefault(names.by_node_id[node_id], NodeReference(net_name=net_name, node_id=node_id))
    return references


def rcx25_pex_result(*,
                     cell_name: str,
                     r_result: RExtractionResult,
                     capacitances: Optional[Dict[NetCoupleKey, float]],
                     circuit_net_names: Collection[NetName],
                     port_labels_by_net: Mapping[NetName, Sequence[Label]],
                     substrate_net_name: Optional[NetName],
                     settings: RCX25ExtractionSettings,
                     exclusions: Optional[Exclusions],
                     white_boxed_device_ids: Sequence[int],
                     database_unit_um: float,
                     inputs: ExtractionInputProvenance) -> PEXResult:
    """
    :param r_result: the resistor networks, empty without resistances (C and CC modes)
    :param capacitances: on the nodes of the netlist (in fF), before small ones are merged
                         (see CellExtractionResults.distributed_capacitances), None without capacitances (R mode)
    :param circuit_net_names: that the capacitances name their nodes with (see CellExtractionResults.net_names)
    :param port_labels_by_net: of the connectivity snapshot (see CellExtractionResults.circuit_port_labels)
    :param substrate_net_name: the net of the capacitances to the substrate
    :param white_boxed_device_ids: see RCX25NetlistExpander.white_boxed_device_ids
    :param database_unit_um: of the locations of the nodes of the resistor networks (the DBU)
    """
    result = PEXResult(schema_version=PEX_RESULT_SCHEMA_VERSION, kpex_version=__version__, inputs=inputs)
    cell = result.top_cell_extraction_result
    cell.cell_name = cell_name
    cell.r_result.CopyFrom(r_result)
    extraction = cell.rcx25_extraction
    extraction.settings.CopyFrom(settings)
    extraction.exclusion_outcome.CopyFrom(exclusion_outcome(exclusions))
    extraction.white_boxed_device_ids.extend(white_boxed_device_ids)
    extraction.database_unit_um = database_unit_um
    if capacitances is not None:
        references = node_references(r_result.networks, circuit_net_names, port_labels_by_net)

        def reference(node_name: NetName) -> NodeReference:
            return references.get(node_name, None) or NodeReference(net_name=node_name)

        analytical = cell.c_result.analytical_result
        analytical.substrate_net_name = substrate_net_name or ''
        for key, capacitance in capacitances.items():
            analytical.capacitances.add(node_a=reference(key.net1), node_b=reference(key.net2),
                                        capacitance=capacitance / FEMTOFARADS_PER_FARAD)
    return result


def node_name_of(reference: NodeReference, names: Dict[NetName, NetworkNodeNames]) -> NetName:
    """
    :param names: of the nodes of the resistor networks, by net
    """
    if not reference.HasField('node_id'):
        return reference.net_name
    return names[reference.net_name].by_node_id[reference.node_id]


def rcx25_result_summary(result: PEXResult,
                         circuit_net_names: Collection[NetName],
                         port_labels_by_net: Mapping[NetName, Sequence[Label]]) -> ExtractionSummary:
    """
    The summary of a saved result of the 2.5D engine, which its netlists derive from

    :param result: as read_pex_result validated it
    :param circuit_net_names: of its connectivity snapshot (see snapshot_net_names)
    :param port_labels_by_net: of its connectivity snapshot (see snapshot_port_labels_by_net_name)
    :raise ArtifactError: for a capacitance of a reference other than its netlist node's (see node_references),
                          or too large to be finite in fF
    """
    cell = result.top_cell_extraction_result
    networks = cell.r_result.networks
    names = node_names_by_network(networks, circuit_net_names, port_labels_by_net)
    references = node_references(networks, circuit_net_names, port_labels_by_net)

    def netlist_node(reference: NodeReference) -> NetName:
        # NOTE: the reader can't name the nodes of the netlist, as several network nodes may form one
        node_name = node_name_of(reference, names)
        expected = references.get(node_name, None) or NodeReference(net_name=node_name)
        if reference != expected:
            raise ArtifactError(f"Invalid extraction result: a capacitance is on the netlist node {node_name} "
                                f"as {_shown(reference)}, not as {_shown(expected)}")
        return node_name

    # NOTE: as each netlist node has one reference, the reader's rejection of a capacitance between
    #       a reference and itself, or between a pair of references twice, holds for the netlist nodes
    capacitances: Dict[NetCoupleKey, float] = {}
    for capacitance in cell.c_result.analytical_result.capacitances:
        key = NetCoupleKey(netlist_node(capacitance.node_a), netlist_node(capacitance.node_b)).normed()
        value = capacitance.capacitance * FEMTOFARADS_PER_FARAD
        if not math.isfinite(value):
            raise ArtifactError(f"Invalid extraction result: the capacitance between the netlist nodes "
                                f"{key.net1} and {key.net2} of {capacitance.capacitance} F is not finite in fF")
        capacitances[key] = value
    return summarize_networks(networks, capacitances, circuit_net_names, port_labels_by_net)


def _shown(reference: NodeReference) -> str:
    return f"{reference.net_name}, node {reference.node_id}" if reference.HasField('node_id') \
        else f"{reference.net_name} alone"


def network_net_names(result: PEXResult) -> List[NetName]:
    return [network.net_name for network in result.top_cell_extraction_result.r_result.networks]
