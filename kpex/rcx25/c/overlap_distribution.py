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
Puts the overlap capacitances of a large layout onto the nodes of its resistor networks in several processes, as most
of their time goes to cutting the overlaps at the nodes (see CapacitanceDistributor.area_fractions). Without KLayout,
as each process imports this module
"""

from __future__ import annotations

from array import array
from dataclasses import replace
from itertools import chain
from typing import Callable, Collection, Final, Iterable, Iterator, List, NamedTuple, Optional

from ...common.planar_geometry import GridRectangle
from ...common.processes import results_of_processes
from ...types import NetName
from ..extraction_results import CellExtractionResults, OverlapCap, PartCapacitances

# NOTE: a rectangle takes some 10 µs, so a full part 0.1 s, and a new process some 300 ms to start
MAX_RECTANGLES_PER_PART: Final[int] = 8192
MIN_RECTANGLES_PER_PROCESS: Final[int] = 65536


class RectangularOverlap(NamedTuple):
    """
    An overlap capacitance with an area of rectangles, in the form that takes little time to send to a process
    """
    cap: OverlapCap  # without its area
    corners: array  # left, bottom, right and top of one rectangle after the other

    @classmethod
    def with_rectangles(cls, cap: OverlapCap, rectangles: Iterable[GridRectangle]) -> RectangularOverlap:
        return cls(cap, array('q', chain.from_iterable(rectangles)))

    @property
    def rectangle_count(self) -> int:
        return len(self.corners) // 4

    def cap_with_area(self) -> OverlapCap:
        corners = iter(self.corners)
        return replace(self.cap, area=tuple(GridRectangle(*rectangle).polygon()
                                            for rectangle in zip(corners, corners, corners, corners)))


def add_overlaps_in_processes(results: CellExtractionResults,
                              overlaps: Iterable[RectangularOverlap],
                              net_names: Collection[Optional[NetName]],
                              process_count: int):
    """
    Adds the capacitances to the results as CellExtractionResults.add_overlap_cap does for one after the other. The
    results are the same for any number of processes, to the last bit

    :param results: that distribute the capacitances by their geometry, without exclusions
    :param net_names: of all plates
    """
    parts = _parts(overlaps)
    first_part = next(parts, None)
    if first_part is None:  # NOTE: e.g. of a power grid, whose layers overlap on the same net
        return
    for capacitances in results_of_processes(_capacitances_of_parts, (results.for_another_process(net_names),),
                                             tasks=chain([first_part], parts), process_count=process_count):
        results.add_part_capacitances(capacitances)


def _parts(overlaps: Iterable[RectangularOverlap]) -> Iterator[List[RectangularOverlap]]:
    """
    :return: the overlaps in their order, each part with as many as it takes to have MAX_RECTANGLES_PER_PART
    """
    part: List[RectangularOverlap] = []
    rectangle_count = 0
    for overlap in overlaps:
        part.append(overlap)
        rectangle_count += overlap.rectangle_count
        if rectangle_count >= MAX_RECTANGLES_PER_PART:
            yield part
            part, rectangle_count = [], 0
    if part:
        yield part


def _capacitances_of_parts(
        results: CellExtractionResults) -> Callable[[List[RectangularOverlap]], PartCapacitances]:
    """
    :param results: of a process of its own (see CellExtractionResults.for_another_process)
    :return: gives the capacitances of a part of the overlaps
    """
    def capacitances_of_part(part: List[RectangularOverlap]) -> PartCapacitances:
        for overlap in part:
            results.add_overlap_cap(overlap.cap_with_area())
        return results.take_part_capacitances()

    return capacitances_of_part
