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
Which shapes an edge has a sidewall or fringe capacitance to, by their nets, layers and devices, what its model needs
to know of them besides the geometry, and where the capacitance goes: to the results or the checks of a device
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, TYPE_CHECKING

from ...common.planar_geometry import GridPolygon, GridSegment
from ...types import LayerName
from ..extraction_results import (
    CellExtractionResults, FringeExclusionSpan, SideOverlapCap, SideOverlapKey, SidewallCap, SidewallKey
)
from ._diagnostics import CapacitanceDiagnostics
from .capacitance_integrals import fringe_alpha, fringe_normalization

if TYPE_CHECKING:
    from ...tech_info import TechInfo
    from .device_capacitor_plates import DeviceCapacitorPlates, Shape
    import kpex_protobuf.kpex.tech.process_parasitics_pb2 as process_parasitics_pb2


@dataclass(frozen=True)
class SidewallCoupling:
    key: SidewallKey
    tech_spec: process_parasitics_pb2.CapacitanceInfo.SidewallCapacitance
    is_within_device: bool  # NOTE: only for the checks of the device (see DeviceCapacitanceChecks)


@dataclass(frozen=True)
class FringeCoupling:
    key: SideOverlapKey
    # see fringe_capacitance
    alpha: float
    coefficient: float
    normalization: float
    is_within_device: bool  # NOTE: only for the checks of the device (see DeviceCapacitanceChecks)


@dataclass(frozen=True)
class EdgeCouplings:
    tech_info: TechInfo
    scale_ratio_to_fit_halo: bool
    device_capacitor_plates: DeviceCapacitorPlates
    results: CellExtractionResults  # with the exclusions, which decide whether capacitances within a net count
    diagnostics: CapacitanceDiagnostics

    @property
    def needs_geometry(self) -> bool:
        """
        :return: whether the capacitances need the edges that they are between
        """
        return self.results.needs_capacitance_geometry or self.diagnostics.contributions

    @property
    def can_leave_process(self) -> bool:
        """
        :return: whether another process can find the capacitances: the exclusions and the checks of the devices
                 have regions of KLayout, and the report has the edges of all layers in one tree
        """
        return self.results.exclusions is None and self.device_capacitor_plates.checks is None and \
            not self.diagnostics.contributions and not self.diagnostics.edge_neighborhoods

    def sidewall(self, layer_name: LayerName, edge: Shape, polygon: Shape) -> Optional[SidewallCoupling]:
        """
        :param layer_name: of the edge and of the polygon that faces it
        :return: None without a capacitance to extract
        """
        net1, net2 = edge.property('net'), polygon.property('net')

        # NOTE: but for the parts of a net that are apart in the netlist
        if net1 == net2 and not self.results.has_net_pieces(net1):
            return None

        # NOTE: the model of a device has the capacitance between its plates
        plates = self.device_capacitor_plates
        is_within_device = plates.are_plates_of_a_device(edge, net1, polygon, net2)
        if is_within_device and (plates.checks is None or not plates.checks.indexes_for(edge, net1, polygon, net2)):
            return None

        return SidewallCoupling(key=SidewallKey(layer=layer_name, net1=net1, net2=net2),
                                tech_spec=self.tech_info.sidewall_cap_by_layer_name[layer_name],
                                is_within_device=is_within_device)

    def fringe(self,
               inside_layer_name: LayerName,
               edge: Shape,
               outside_layer_name: LayerName,
               polygon: Shape) -> Optional[FringeCoupling]:
        """
        :param polygon: on another layer than the edge
        :return: None without a capacitance to extract
        """
        # NOTE: e.g. the fringe of the gate poly to the source/drain, which the transistor model has
        if self.tech_info.is_device_capacitance(inside_layer_name, outside_layer_name):
            return None

        # NOTE: the model of a device has the capacitance between its plates, so they are like one net,
        #       with the fringe from the edge of a plate to the other plate beyond it
        # NOTE: and the parts of a net that are apart in the netlist are like nets of their own,
        #       and so is the rest of the substrate on the substrate net (see has_capacitances_within_net)
        inside_net, outside_net = edge.property('net'), polygon.property('net')
        if inside_net == outside_net and \
                not self.results.has_capacitances_within_net(inside_net, outside_layer_name):
            return None
        plates = self.device_capacitor_plates
        is_within_device = plates.is_plate_edge_of_a_device(edge, inside_net, outside_net)
        if is_within_device and \
                (plates.checks is None or not plates.checks.indexes_for(edge, inside_net, polygon, outside_net)):
            return None

        # NOTE: overlap_cap_by_layer_names is top/bot (dict is not symmetric)
        overlap_cap_spec = self.tech_info.overlap_cap_by_layer_names[inside_layer_name].get(outside_layer_name, None)
        if not overlap_cap_spec:
            overlap_cap_spec = self.tech_info.overlap_cap_by_layer_names[outside_layer_name][inside_layer_name]
        side_overlap_cap_spec = self.tech_info.side_overlap_cap_by_layer_names[inside_layer_name][outside_layer_name]

        alpha = fringe_alpha(overlap_cap_spec.capacitance)
        return FringeCoupling(
            key=SideOverlapKey(inside_layer_name, inside_net, outside_layer_name, outside_net),
            alpha=alpha,
            coefficient=side_overlap_cap_spec.capacitance,
            normalization=fringe_normalization(alpha, self.tech_info.tech.process_parasitics.side_halo,
                                               self.scale_ratio_to_fit_halo),
            is_within_device=is_within_device)

    def add_sidewall(self, coupling: SidewallCoupling, cap: SidewallCap, edge: Shape, polygon: Shape):
        """
        :param cap: with its edges if needed (see needs_geometry)
        """
        key = coupling.key
        if coupling.is_within_device:
            self.device_capacitor_plates.checks.record(edge, key.net1, polygon, key.net2, 'sidewall', cap.cap_value)
            return
        self.results.add_sidewall_cap(cap)
        if self.diagnostics.contributions:
            x1, y1, x2, y2 = cap.outside_edge
            self.diagnostics.add_sidewall(cap=cap, inside_edge=cap.inside_edge,
                                          outside_edge=GridSegment(x2, y2, x1, y1))

    def add_fringe(self,
                   coupling: FringeCoupling,
                   cap: SideOverlapCap,
                   edge: Shape,
                   polygon: Shape,
                   visible_part: Callable[[], GridPolygon],
                   lateral_shield: Callable[[], Optional[GridPolygon]],
                   fringe_span: Optional[FringeExclusionSpan] = None):
        """
        :param cap: with its edges if needed (see needs_geometry)
        :param visible_part: of the polygon, for the report
        :param lateral_shield: on the layer of the edge, for the report
        """
        key = coupling.key
        if coupling.is_within_device:
            self.device_capacitor_plates.checks.record(edge, key.net_inside, polygon, key.net_outside, 'fringe',
                                                       cap.cap_value)
            return
        self.results.add_sideoverlap_cap(cap, fringe_span)
        if self.diagnostics.contributions:
            self.diagnostics.add_side_overlap(cap=cap, inside_edge=cap.inside_edge, outside_polygon=visible_part(),
                                              lateral_shield=lateral_shield())
