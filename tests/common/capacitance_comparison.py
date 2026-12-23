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
Comparison of two ways to extract the capacitances of the 2.5D engine from the same inputs: another implementation
of its geometry operations, or the same one on the same shapes in another form

The inputs come from synthetic conductors (see tests.common.analytical_capacitance) or from a run of kpex, which
prepares them as for users, with its options, e.g. for exclusion markers. Compared are, as far as the inputs have them:

- the sums per kind, layers and nets
- the geometry of the contributions: each edge interval with its capacitance, and the area of the overlaps.
  The division of an area into polygons may differ
- the capacitances on the nodes of the resistor networks
- the capacitances within the models of devices (see kpex --check-device-caps)
"""

from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
import copy
from dataclasses import dataclass, fields, replace
import math
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, TypeVar
from unittest import mock

import klayout.db as kdb

from kpex.kpex_cli import KpexCLI
from kpex.pdk_config import PDK
from kpex.klayout.planar_geometry import klayout_region
from kpex.rcx25 import extractor as extractor_module
from kpex.rcx25.c._diagnostics import CapacitanceDiagnostics
from kpex.rcx25.c.device_capacitor_plates import DeviceCapacitorPlates
from kpex.rcx25.c.overlap_extractor import OverlapExtractor
from kpex.rcx25.c.sidewall_and_fringe_extractor import SidewallAndFringeExtractor
from kpex.rcx25.extraction_results import CellExtractionResults
from kpex.tech_info import TechInfo
from kpex.types import LayerName
import kpex_protobuf.kpex.result.pex_result_pb2 as pex_result_pb2

from tests.common.lvsdb_fixtures import LVSDBFixture
from tests.common.pdk_test_config import PDKName, PDKTestConfig
from tests.common.recorded_capacitances import RecordingCellExtractionResults

ResultsType = TypeVar('ResultsType', bound=CellExtractionResults)

# of the sums and contributions, which differ by the rounding of the additions in another order
RELATIVE_TOLERANCE = 1e-12

# in fF, of the capacitance of a pair of nodes: the distribution splits areas by floating-point cuts, so slivers at
# their rounding limit come and go with the division of an area into polygons. A million of them are 1 aF
SLIVER = 1e-9


@dataclass(frozen=True)
class CapacitanceInputs:
    """
    What the capacitance extractors work on (see RCX25Extractor.extract_cell)
    """
    layer_regions_by_name: Dict[LayerName, kdb.Region]  # in stack order
    dbu: float
    tech_info: TechInfo
    scale_ratio_to_fit_halo: bool
    mos_channels: kdb.Region
    device_capacitor_plates: DeviceCapacitorPlates
    results: CellExtractionResults  # without capacitances, with the resistor networks and exclusions

    def results_without_capacitances(self, results_type: Callable[..., ResultsType]) -> ResultsType:
        """
        :param results_type: CellExtractionResults or a subclass
        """
        tables = ('overlap_table', 'sidewall_table', 'sideoverlap_table')
        return results_type(**{field.name: getattr(self.results, field.name) for field in fields(CellExtractionResults)
                               if field.init and field.name not in tables})

    def with_shapes(self, changed: Callable[[kdb.Region], kdb.Region]) -> CapacitanceInputs:
        """
        :param changed: gives the shapes of a layer another form, with their properties
        """
        return replace(self, layer_regions_by_name={name: changed(region)
                                                    for name, region in self.layer_regions_by_name.items()})

    def without_networks(self, distribute_by_geometry: bool) -> CapacitanceInputs:
        """
        The same inputs without resistor networks. Their capacitances have the same geometry as those with networks,
        without the time it takes to split them onto the nodes

        :param distribute_by_geometry: whether the capacitances have their geometry, as in RC mode, or only their
                                       values, as in CC mode (exclusions need the geometry in either mode)
        """
        results = self.results_without_capacitances(CellExtractionResults)
        results.distribute_by_geometry = distribute_by_geometry
        results.r_extraction_result = pex_result_pb2.RExtractionResult()
        return replace(self, results=results)


CapacitanceExtraction = Callable[[CapacitanceInputs, CellExtractionResults], None]


def without_report() -> CapacitanceDiagnostics:
    return CapacitanceDiagnostics(contributions=False, edge_neighborhoods=False)


def extract_as_kpex(inputs: CapacitanceInputs, results: CellExtractionResults,
                    diagnostics: Optional[CapacitanceDiagnostics] = None, process_count: int = 1):
    """
    Adds the capacitances to the results as RCX25Extractor does

    :param diagnostics: for the report, if any
    """
    if diagnostics is None:
        diagnostics = without_report()
    common = dict(all_layer_names=list(inputs.layer_regions_by_name),
                  layer_regions_by_name=inputs.layer_regions_by_name, dbu=inputs.dbu, tech_info=inputs.tech_info,
                  device_capacitor_plates=inputs.device_capacitor_plates, results=results,
                  diagnostics=diagnostics, process_count=process_count)
    OverlapExtractor(**common).extract()
    SidewallAndFringeExtractor(scale_ratio_to_fit_halo=inputs.scale_ratio_to_fit_halo,
                               mos_channels=inputs.mos_channels, **common).extract()


@contextmanager
def visitors_on_all_layers() -> Iterator[None]:
    """
    The capacitance extractors use KLayout's neighborhood visitors on all layers, as on those with sloping shapes
    """
    with mock.patch.object(OverlapExtractor, 'swept_layer_indexes', lambda self: set()), \
         mock.patch.object(SidewallAndFringeExtractor, 'swept_layer_indexes', lambda self: set()):
        yield


def extract_with_visitors(inputs: CapacitanceInputs, results: CellExtractionResults):
    """
    Adds the capacitances to the results as RCX25Extractor does, but without its sweeps
    """
    with visitors_on_all_layers():
        extract_as_kpex(inputs, results)


def with_reversed_shapes(inputs: CapacitanceInputs) -> CapacitanceInputs:
    """
    The same inputs with the shapes of each layer in the reverse order, e.g. of another encoding of a saved geometry
    """
    def is_reversed(region: kdb.Region) -> kdb.Region:
        shapes = kdb.Region()
        shapes.enable_properties()
        for polygon in reversed(list(region.each())):
            shapes.insert(polygon)
        return shapes

    return inputs.with_shapes(is_reversed)


# ------------------------------------------------------------------------------------------ inputs of kpex


class _InputsCaptured(BaseException):
    """
    Ends a run of kpex at the capacitance extraction. No Exception, which the run would report
    """

    def __init__(self, inputs: CapacitanceInputs):
        self.inputs = inputs


class _SkippedOverlapExtractor(OverlapExtractor):
    def extract(self):
        pass


class _CapturingSidewallAndFringeExtractor(SidewallAndFringeExtractor):
    def __init__(self, **arguments: Any):
        raise _InputsCaptured(CapacitanceInputs(
            layer_regions_by_name=dict(arguments['layer_regions_by_name']),
            **{field.name: arguments[field.name] for field in fields(CapacitanceInputs)
               if field.name != 'layer_regions_by_name'}))


def capacitance_inputs_of_kpex(arguments: Sequence[str]) -> CapacitanceInputs:
    """
    :param arguments: of kpex extract --2.5D, in a mode with capacitances
    :return: the inputs of its capacitance extraction, without running that, and without its outputs
    """
    with mock.patch.object(extractor_module, 'OverlapExtractor', _SkippedOverlapExtractor), \
         mock.patch.object(extractor_module, 'SidewallAndFringeExtractor', _CapturingSidewallAndFringeExtractor):
        try:
            KpexCLI().main(['kpex', 'extract', '--2.5D', *arguments])
        except _InputsCaptured as captured:
            return captured.inputs
    raise AssertionError(f"kpex didn't extract capacitances: {' '.join(arguments)}")


def fixture_of_design(pdk_name: PDKName, design: str) -> LVSDBFixture:
    """
    :param design: the path of a test layout of the PDK, without its suffix
    """
    return LVSDBFixture(PDK.from_string(pdk_name), PDKTestConfig(pdk_name).gds_path(*f"{design}.gds.gz".split('/')))


def inputs_of_design(fixture: LVSDBFixture, out_dir: Path, *options: str) -> CapacitanceInputs:
    """
    :param options: of kpex extract --2.5D
    """
    return capacitance_inputs_of_kpex([
        '--pdk', str(fixture.pdk), '--cell', fixture.cell_name, '--lvsdb', fixture.up_to_date_lvsdb_path(),
        '--layout', fixture.gds_path, '--out-dir', str(out_dir), *options])


# ------------------------------------------------------------------------------------------ comparison


def contributions(results: CellExtractionResults) -> Tuple[List[Any], ...]:
    """
    :return: everything that the netlists derive from, in its order, which the sums depend on, too: the contributions
             of the overlaps, the sidewalls and the fringes, and the pairs of nodes
    """
    return *([(key, contributions.values, contributions.node_pair_indexes, contributions.node_pair_values)
              for key, contributions in table.items()]
             for table in (results.overlap_table, results.sidewall_table, results.sideoverlap_table)), \
        results._distribution.node_pairs


Values = Dict[Tuple[Any, ...], float]


@dataclass(frozen=True)
class ExtractedCapacitances:
    """
    The capacitances of an extraction in a comparable form
    """
    values: Values  # in fF, the overlap areas in DBU²
    node_values: Values  # in fF, by pairs of nodes, only with resistor networks

    def without_geometry(self) -> ExtractedCapacitances:
        """
        The values that don't depend on where the layout is, and that an extraction has without the geometry, too
        """
        return replace(self, values={where: value for where, value in self.values.items()
                                     if where[0] in ('sum', 'within a device')})


def extracted_capacitances(inputs: CapacitanceInputs, extraction: CapacitanceExtraction) -> ExtractedCapacitances:
    plates = inputs.device_capacitor_plates
    if plates.checks is not None:
        # NOTE: they add up what each extraction records
        checks = copy.copy(plates.checks)
        checks.values = [dict.fromkeys(values, 0.0) for values in checks.values]
        plates = replace(plates, checks=checks)
    results = inputs.results_without_capacitances(RecordingCellExtractionResults)
    extraction(replace(inputs, device_capacitor_plates=plates, results=results), results)

    values: Values = {}
    for table in (results.overlap_table, results.sidewall_table, results.sideoverlap_table):
        for key, contributions in table.items():
            values['sum', key] = math.fsum(contributions.values)
    if plates.checks is not None:
        for index, value_by_kind in enumerate(plates.checks.values):
            for kind, value in value_by_kind.items():
                values['within a device', index, kind] = value

    if results.needs_capacitance_geometry:
        edges: Dict[Tuple[Any, ...], List[float]] = defaultdict(list)
        for part in results.sidewall_parts:
            edges['sidewall', part.key, part.inside_edge, part.outside_edge].append(part.cap_value)
        for part in results.sideoverlap_parts:
            edges['fringe', part.key, part.inside_edge, part.outside_edge, part.near_edge].append(part.cap_value)
        values.update((where, math.fsum(caps)) for where, caps in edges.items())

        areas: Dict[Any, kdb.Region] = defaultdict(kdb.Region)
        for part in results.overlap_parts:
            areas[part.key] += klayout_region(part.area)
        for key, area in areas.items():
            # NOTE: the sum of the polygons, which counts an area twice that two of them share
            area.merged_semantics = False
            polygons = tuple(sorted(str(polygon) for polygon in area.merged().each()))
            values['overlap area', key, polygons] = float(area.area())

    return ExtractedCapacitances(
        values=values,
        node_values={('nodes', pair): value for pair, value in results.distributed_capacitances().items()}
        if results.r_extraction_result.networks else {})


def _differences(expected: Mapping[Tuple[Any, ...], float],
                 obtained: Mapping[Tuple[Any, ...], float],
                 relative: float,
                 absolute: float) -> List[Tuple[float, str]]:
    found: List[Tuple[float, str]] = []
    for where in {**expected, **obtained}:
        a, b = expected.get(where, None), obtained.get(where, None)
        # NOTE: no tolerance applies to NaN and infinity, which are wrong even if both have them
        if not (math.isfinite(a or 0.0) and math.isfinite(b or 0.0)):
            difference = math.inf
        else:
            difference = abs((a or 0.0) - (b or 0.0))
        if difference == math.inf or \
                difference > max(absolute, relative * max(abs(a or 0.0), abs(b or 0.0))) or \
                (absolute == 0.0 and (a is None or b is None)):
            found.append((difference, f"{' '.join(str(part) for part in where)}: expected {a}, got {b}"))
    return found


def capacitance_differences(expected: ExtractedCapacitances,
                            obtained: ExtractedCapacitances,
                            relative_tolerance: float = RELATIVE_TOLERANCE) -> List[str]:
    """
    :return: what differs by more than rounding, missing and additional capacitances included, the largest first
    """
    found = _differences(expected.values, obtained.values, relative_tolerance, 0.0) + \
        _differences(expected.node_values, obtained.node_values, relative_tolerance, SLIVER)
    return [text for _, text in sorted(found, key=lambda item: (-item[0], item[1]))]


def assert_same_capacitances(expected: ExtractedCapacitances,
                             obtained: ExtractedCapacitances,
                             relative_tolerance: float = RELATIVE_TOLERANCE,
                             listed_count: int = 10):
    differences = capacitance_differences(expected, obtained, relative_tolerance)
    assert not differences, '\n'.join([f"{len(differences)} differences:", *differences[:listed_count]])
