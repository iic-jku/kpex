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
Analytical capacitance extraction of synthetic conductors, without a layout or LVS

The stack has the substrate and three metal layers with distinct coefficients,
so that a contribution attributed to the wrong layer, net or direction changes the result.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, fields, replace
import math
from typing import Dict, Mapping, Optional, Sequence, Tuple, Union

import klayout.db as kdb

from kpex.rcx25.c._diagnostics import CapacitanceDiagnostics
from kpex.rcx25.c.device_capacitor_plates import DeviceCapacitorPlates
from kpex.rcx25.c.overlap_extractor import OverlapExtractor
from kpex.rcx25.c.sidewall_and_fringe_extractor import SidewallAndFringeExtractor
from kpex.rcx25.exclusion import Exclusions
from kpex.rcx25.extraction_results import CellExtractionResults, OverlapKey, SideOverlapKey, SidewallKey
from kpex.rcx25.side_halo import side_halo_grid, substrate_margin
from kpex.tech_info import TechInfo
import kpex_protobuf.kpex.result.pex_result_pb2 as pex_result_pb2
import kpex_protobuf.kpex.tech.tech_pb2 as tech_pb2

from tests.common.recorded_capacitances import RecordingCellExtractionResults

DBU = 0.001  # µm
SUBSTRATE_LAYER = 'VSUBS'
SUBSTRATE_NET = 'VSUBS'
METAL_LAYERS = ('m1', 'm2', 'm3')  # bottom to top
LAYER_NAMES = (SUBSTRATE_LAYER, *METAL_LAYERS)

CapacitanceKey = Union[OverlapKey, SidewallKey, SideOverlapKey]

# Coefficients in aF/µm² (overlap, substrate area), aF/µm (perimeter, side overlap) and aF (sidewall numerator,
# multiplied by length / effective separation)
_OVERLAPS = {('m2', 'm1'): 40.0, ('m3', 'm1'): 15.0, ('m3', 'm2'): 35.0}
_SUBSTRATES = {'m1': (30.0, 40.0), 'm2': (12.0, 30.0), 'm3': (8.0, 25.0)}
_SIDEWALLS = {'m1': (50.0, 0.05), 'm2': (45.0, 0.02), 'm3': (40.0, 0.0)}
_SIDE_OVERLAPS = {('m1', 'm2'): 30.0, ('m2', 'm1'): 28.0, ('m1', 'm3'): 12.0,
                  ('m3', 'm1'): 10.0, ('m2', 'm3'): 25.0, ('m3', 'm2'): 22.0}


@dataclass(frozen=True)
class Conductor:
    layer: str
    net: str
    polygon: kdb.Polygon  # in DBU

    def moved(self, dx: int, dy: int) -> Conductor:
        return replace(self, polygon=self.polygon.moved(dx, dy))

    def transformed(self, trans: kdb.Trans) -> Conductor:
        return replace(self, polygon=self.polygon.transformed(trans))


def box(layer: str, net: str, left: int, bottom: int, right: int, top: int) -> Conductor:
    return Conductor(layer, net, kdb.Polygon(kdb.Box(left, bottom, right, top)))


def analytical_technology(side_halo_um: float = 2.0) -> TechInfo:
    tech = tech_pb2.Technology()
    tech.process_parasitics.side_halo = side_halo_um
    caps = tech.process_parasitics.capacitance
    for (top, bottom), capacitance in _OVERLAPS.items():
        caps.overlaps.add(top_layer_name=top, bottom_layer_name=bottom, capacitance=capacitance)
    for layer, (area, perimeter) in _SUBSTRATES.items():
        caps.substrates.add(layer_name=layer, area_capacitance=area, perimeter_capacitance=perimeter)
    for layer, (capacitance, offset) in _SIDEWALLS.items():
        caps.sidewalls.add(layer_name=layer, capacitance=capacitance, offset=offset)
    for (inside, outside), capacitance in _SIDE_OVERLAPS.items():
        caps.sideoverlaps.add(in_layer_name=inside, out_layer_name=outside, capacitance=capacitance)
    return TechInfo(tech, None)


def layer_regions(conductors: Sequence[Conductor], technology: TechInfo) -> Dict[str, kdb.Region]:
    """
    The regions in stack order, with the substrate below the conductors and their halo, on its net
    """
    regions = {name: kdb.Region() for name in LAYER_NAMES}
    for region in regions.values():
        region.enable_properties()
    bounds = kdb.Box()
    for conductor in conductors:
        regions[conductor.layer].insert(kdb.PolygonWithProperties(conductor.polygon, {'net': conductor.net}))
        bounds += conductor.polygon.bbox()
    if not bounds.empty():
        margin = substrate_margin(side_halo_grid(technology.tech.process_parasitics.side_halo, DBU))
        regions[SUBSTRATE_LAYER].insert(kdb.PolygonWithProperties(kdb.Polygon(bounds.enlarged(margin, margin)),
                                                                  {'net': SUBSTRATE_NET}))
    return regions


def extract_analytical(conductors: Sequence[Conductor],
                       technology: TechInfo,
                       *,
                       exclusions: Optional[Exclusions] = None,
                       distribute_by_geometry: bool = False,
                       r_result: Optional[pex_result_pb2.RExtractionResult] = None,
                       recording: bool = False) -> CellExtractionResults:
    """
    The overlap, sidewall and fringe contributions of the conductors, as RCX25Extractor extracts them

    :param distribute_by_geometry: see CellExtractionResults, as in RC mode
    :param r_result: the resistor networks, which the capacitances go onto
    :param recording: whether the results record the parts of the capacitances (see RecordingCellExtractionResults)
    """
    regions = layer_regions(conductors, technology)
    results = (RecordingCellExtractionResults if recording else CellExtractionResults)(
        cell_name='TOP',
        distribute_by_geometry=distribute_by_geometry,
        substrate_layer_name=SUBSTRATE_LAYER,
        substrate_net_name=SUBSTRATE_NET,
        exclusions=exclusions)
    if r_result is not None:
        results.r_extraction_result = r_result
    diagnostics = CapacitanceDiagnostics(contributions=False, edge_neighborhoods=False)
    common = dict(all_layer_names=list(regions), layer_regions_by_name=regions, dbu=DBU, tech_info=technology,
                  device_capacitor_plates=DeviceCapacitorPlates(), results=results, diagnostics=diagnostics)
    OverlapExtractor(**common).extract()
    SidewallAndFringeExtractor(scale_ratio_to_fit_halo=True, mos_channels=kdb.Region(), **common).extract()
    return results


def capacitances(results: CellExtractionResults) -> Dict[CapacitanceKey, float]:
    """
    The sum of each kind of capacitance by its key, in fF
    """
    totals: Dict[CapacitanceKey, float] = defaultdict(float)
    for table in (results.overlap_table, results.sidewall_table, results.sideoverlap_table):
        for key, entries in table.items():
            totals[key] += math.fsum(entries.values)
    return dict(totals)


def renamed(key: CapacitanceKey, net_names: Mapping[str, str]) -> CapacitanceKey:
    """
    The key with the nets of the mapping renamed, its layers unchanged
    """
    return replace(key, **{field.name: net_names.get(getattr(key, field.name), getattr(key, field.name))
                           for field in fields(key) if field.name.startswith('net')})


def by_kind(values: Mapping[CapacitanceKey, float]) -> Dict[Tuple[str, ...], float]:
    """
    The values by kind and layers, summed over the nets, e.g. ('overlap', 'm2', 'm1')
    """
    totals: Dict[Tuple[str, ...], float] = defaultdict(float)
    for key, value in values.items():
        if isinstance(key, OverlapKey):
            totals[('overlap', key.layer_top, key.layer_bot)] += value
        elif isinstance(key, SidewallKey):
            totals[('sidewall', key.layer)] += value
        else:
            totals[('fringe', key.layer_inside, key.layer_outside)] += value
    return dict(totals)
