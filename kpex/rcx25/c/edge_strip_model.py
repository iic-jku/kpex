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
The sidewall and fringe capacitances of an edge interval to the strips beside it, as the edge sweep finds them (see
edge_sweep): the model of the 2.5D engine for rectangles in the frame of the edge, without KLayout
"""

from __future__ import annotations

from dataclasses import dataclass
from operator import attrgetter
from typing import Callable, List, NamedTuple, Optional, Tuple

from .capacitance_integrals import fringe_capacitance, sidewall_capacitance
from .edge_couplings import FringeCoupling, SidewallCoupling
from .edge_sweep import EdgeInterval, Strip

# in fF, for the whole visible part of a shape beside an edge interval: up to it, its fringe is left out
FRINGE_CUTOFF = 0.0001


# visible beyond the layers between, from its near to its far distance
Gap = Tuple[int, float]


class SidewallPart(NamedTuple):
    coupling: SidewallCoupling
    cap_value: float  # in fF
    strip: Strip


class FringePart(NamedTuple):
    coupling: FringeCoupling
    cap_value: float  # in fF
    layer_index: int  # of the strip
    strip: Strip
    near: int  # of the visible part of the strip
    far: float  # NOTE: the halo can end between grid points


@dataclass(frozen=True)
class EdgeStripModel:
    dbu: float
    halo_dbu: float
    layer_count: int
    # for the layer and kind of the edge and the kind of a strip on its layer
    sidewall_coupling: Callable[[int, int, int], Optional[SidewallCoupling]]
    # for the layer and kind of the edge, and those of a strip
    fringe_coupling: Callable[[int, int, int, int], Optional[FringeCoupling]]

    def lateral_distance(self, layer_index: int, interval: EdgeInterval) -> Optional[int]:
        """
        :param layer_index: of the edge
        :return: the distance to the nearest shape on the layer, beyond which there is no fringe
        """
        distances = [strip.near for child_index in (layer_index, self.layer_count)
                     for strip in interval.strips_by_child.get(child_index, ())]
        return min(distances) if distances else None

    def sidewall_parts(self, layer_index: int, kind: int, interval: EdgeInterval) -> List[SidewallPart]:
        """
        :param layer_index: of the edge
        :param kind: of the shape of the edge
        :return: the capacitance to the nearest one of the other shapes on the layer, as it shields those beyond it,
                 and to the shape of the edge itself if that is nearer
        """
        start, stop, strips_by_child = interval
        others, own = (min(strips_by_child[child_index], key=attrgetter('near')) if child_index in strips_by_child
                       else None for child_index in (layer_index, self.layer_count))
        if own is not None and others is not None and own.near >= others.near:
            own = None
        parts: List[SidewallPart] = []
        for strip in (others, own):
            if strip is None or strip.near > self.halo_dbu:
                continue
            coupling = self.sidewall_coupling(layer_index, kind, strip.kind)
            if coupling is not None:
                distance_um = strip.near * self.dbu
                cap_value = sidewall_capacitance((stop - start) * self.dbu, distance_um, distance_um,
                                                 coupling.tech_spec.capacitance, coupling.tech_spec.offset)
                parts.append(SidewallPart(coupling, cap_value, strip))
        return parts

    def fringe_parts(self, layer_index: int, kind: int, interval: EdgeInterval) -> List[FringePart]:
        """
        :param layer_index: of the edge
        :param kind: of the shape of the edge
        :return: the capacitance to each visible part of the shapes on the layers below, and on those above. Shapes on
                 the layers between shield them, and all beyond the nearest shape on the layer of the edge
        """
        start, stop, strips_by_child = interval
        dbu, fringe_coupling = self.dbu, self.fringe_coupling
        length_um = (stop - start) * dbu
        lateral_distance = self.lateral_distance(layer_index, interval)
        limit = self.halo_dbu if lateral_distance is None else min(self.halo_dbu, lateral_distance)
        parts: List[FringePart] = []
        for outside_layer_indexes in (range(layer_index - 1, -1, -1), range(layer_index + 1, self.layer_count)):
            gaps: List[Gap] = [(0, limit)] if limit > 0 else []
            for outside_layer_index in outside_layer_indexes:
                strips = strips_by_child.get(outside_layer_index)
                if strips is None:
                    continue
                for strip in strips:
                    coupling = fringe_coupling(layer_index, kind, outside_layer_index, strip.kind)
                    if coupling is None:
                        continue
                    _, strip_near, strip_far = strip
                    for near, far in gaps:
                        if far <= strip_near:
                            continue
                        if near >= strip_far:
                            break
                        near, far = max(near, strip_near), min(far, strip_far)
                        near_um, far_um = near * dbu, far * dbu
                        cap_value = fringe_capacitance(length_um, near_um, near_um, far_um, far_um,
                                                       coupling.alpha, coupling.coefficient, coupling.normalization)
                        if cap_value > FRINGE_CUTOFF:
                            parts.append(FringePart(coupling, cap_value, outside_layer_index, strip, near, far))
                gaps = _remaining_gaps(gaps, strips)
                if not gaps:
                    break
        return parts


def _remaining_gaps(gaps: List[Gap], strips: List[Strip]) -> List[Gap]:
    """
    :param gaps: between the shields so far, by their distance
    :return: those that the strips leave
    """
    for _, strip_near, strip_far in strips:
        remaining: List[Gap] = []
        for near, far in gaps:
            if far <= strip_near or near >= strip_far:
                remaining.append((near, far))
                continue
            if near < strip_near:
                remaining.append((near, strip_near))
            if strip_far < far:
                remaining.append((strip_far, far))
        gaps = remaining
    return gaps
