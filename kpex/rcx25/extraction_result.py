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
from typing import Dict, Final, List, Optional, Sequence, TYPE_CHECKING

from .extraction_results import (
    ExtractionSummary, NetCoupleKey, NetworkNodeNames, label_port_names, summarize_networks,
)
from .exclusion import ExclusionMarkerMode, Exclusions
from .pex_mode import PEXMode
from ..common.artifacts import ArtifactError
from ..common.pex_result import PEX_RESULT_SCHEMA_VERSION
from ..klayout.lvs_cache import file_fingerprint
from ..types import NetName
from ..version import __version__

import klayout.db as kdb

import kpex_protobuf.kpex.r.r_network_pb2 as r_network_pb2
from kpex_protobuf.kpex.result.pex_result_pb2 import (
    ExclusionOutcome, ExtractionInputs, NodeReference, PEXResult, RCX25ExtractionSettings, RExtractionResult,
)

if TYPE_CHECKING:
    from kpex_protobuf.kpex.result.artifact_pb2 import ArtifactReference
    from kpex_protobuf.kpex.tech.tech_selection_pb2 import TechnologySelectionRecord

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


def extraction_inputs(*,
                      technology: TechnologySelectionRecord,
                      lvs_database_artifact: Optional[ArtifactReference] = None,
                      lvs_database_path: Optional[str] = None,
                      layout_path: Optional[str] = None,
                      schematic_path: Optional[str] = None) -> ExtractionInputs:
    """
    :param lvs_database_artifact: of the LVS database that the LVS of the run wrote
    :param lvs_database_path: of the LVS database given to the run instead (--lvsdb)
    """
    if (lvs_database_artifact is None) == (lvs_database_path is None):
        raise ValueError("An extraction starts from one LVS database, written by its LVS or given to it")
    inputs = ExtractionInputs(technology=technology)
    if lvs_database_artifact is not None:
        inputs.lvs_database_artifact.CopyFrom(lvs_database_artifact)
    else:
        inputs.lvs_database_input.CopyFrom(file_fingerprint(lvs_database_path))
    if layout_path is not None:
        inputs.layout.CopyFrom(file_fingerprint(layout_path))
    if schematic_path is not None:
        inputs.schematic.CopyFrom(file_fingerprint(schematic_path))
    return inputs


def node_names_by_network(networks: Sequence[r_network_pb2.RNetwork]) -> Dict[NetName, NetworkNodeNames]:
    port_names_by_net = label_port_names(networks)
    return {network.net_name: NetworkNodeNames.from_network(network, port_names_by_net.get(network.net_name, {}))
            for network in networks}


def node_references(networks: Sequence[r_network_pb2.RNetwork]) -> Dict[NetName, NodeReference]:
    """
    :return: the reference of each node of the netlist that the resistor networks have:
             of the nodes it is, that of the lowest node ID
    """
    references: Dict[NetName, NodeReference] = {}
    for net_name, names in node_names_by_network(networks).items():
        for node_id in sorted(names.by_node_id):
            references.setdefault(names.by_node_id[node_id], NodeReference(net_name=net_name, node_id=node_id))
    return references


def rcx25_pex_result(*,
                     cell_name: str,
                     r_result: RExtractionResult,
                     capacitances: Optional[Dict[NetCoupleKey, float]],
                     substrate_net_name: Optional[NetName],
                     settings: RCX25ExtractionSettings,
                     exclusions: Optional[Exclusions],
                     database_unit_um: float,
                     inputs: ExtractionInputs) -> PEXResult:
    """
    :param r_result: the resistor networks, empty without resistances (C and CC modes)
    :param capacitances: on the nodes of the netlist (in fF), before small ones are merged
                         (see CellExtractionResults.distributed_capacitances), None without capacitances (R mode)
    :param substrate_net_name: the net of the capacitances to the substrate
    :param database_unit_um: of the locations of the nodes of the resistor networks (the DBU)
    """
    result = PEXResult(schema_version=PEX_RESULT_SCHEMA_VERSION, kpex_version=__version__, inputs=inputs)
    cell = result.top_cell_extraction_result
    cell.cell_name = cell_name
    cell.r_result.CopyFrom(r_result)
    extraction = cell.rcx25_extraction
    extraction.settings.CopyFrom(settings)
    extraction.exclusion_outcome.CopyFrom(exclusion_outcome(exclusions))
    extraction.database_unit_um = database_unit_um
    if capacitances is not None:
        references = node_references(r_result.networks)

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


def rcx25_result_summary(result: PEXResult) -> ExtractionSummary:
    """
    The summary of a saved result of the 2.5D engine, which its netlists derive from

    :param result: as read_pex_result validated it
    :raise ArtifactError: for a capacitance of a reference other than its netlist node's (see node_references),
                          or too large to be finite in fF
    """
    cell = result.top_cell_extraction_result
    networks = cell.r_result.networks
    names = node_names_by_network(networks)
    references = node_references(networks)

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
    return summarize_networks(networks, capacitances)


def _shown(reference: NodeReference) -> str:
    return f"{reference.net_name}, node {reference.node_id}" if reference.HasField('node_id') \
        else f"{reference.net_name} alone"


def network_net_names(result: PEXResult) -> List[NetName]:
    return [network.net_name for network in result.top_cell_extraction_result.r_result.networks]


def stale_result_problems(result: PEXResult,
                          top_circuit: kdb.Circuit,
                          substrate_net_name: Optional[NetName]) -> List[str]:
    """
    A saved result is of nets, devices and device terminals of the LVS netlist as prepared for its extraction.
    Its netlists can be written again only on the same: of the same inputs, kpex could prepare another.

    :param top_circuit: of the LVS netlist, as prepared again (see KLayoutExtractionContext.prepare_extraction)
    :return: what the LVS netlist lacks of the result
    """
    cell = result.top_cell_extraction_result
    net_names = {net.expanded_name() for net in top_circuit.each_net()}
    problems: List[str] = []
    capacitances = cell.c_result.analytical_result
    if cell.c_result.HasField('analytical_result') and capacitances.substrate_net_name != (substrate_net_name or ''):
        problems.append(f"the substrate net is {substrate_net_name}, "
                        f"the result has its capacitances to {capacitances.substrate_net_name}")
    for network in cell.r_result.networks:
        if network.net_name not in net_names:
            problems.append(f"the LVS netlist has no net {network.net_name} of a resistor network")
            continue
        for node in network.nodes:
            if not node.HasField('device_terminal'):
                continue
            terminal = node.device_terminal
            device = top_circuit.device_by_id(terminal.device_id)
            net = device.net_for_terminal(terminal.terminal_id) if device is not None and \
                terminal.terminal_id < len(device.device_class().terminal_definitions()) else None
            if net is None or net.expanded_name() != network.net_name:
                problems.append(f"the device {terminal.device_id} of the LVS netlist has no terminal "
                                f"{terminal.name} on the net {network.net_name}")
    for capacitance in capacitances.capacitances:
        for reference in (capacitance.node_a, capacitance.node_b):
            if reference.net_name not in net_names and reference.net_name != capacitances.substrate_net_name:
                problems.append(f"the LVS netlist has no net {reference.net_name} of a capacitance")
    for device_id in cell.rcx25_extraction.exclusion_outcome.removed_device_ids:
        if top_circuit.device_by_id(device_id) is None:
            problems.append(f"the LVS netlist has no device {device_id} that the exclusions removed")
    return list(dict.fromkeys(problems))
