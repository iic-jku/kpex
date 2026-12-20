#! /usr/bin/env python3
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
The side halo of the 2.5D engine on the grid of the database unit
"""

from fractions import Fraction
import math
from typing import Tuple

from ..klayout.native_coordinates import NATIVE_COORDINATE_MAX, NATIVE_COORDINATE_MIN, NATIVE_EXTENT_MAX

GridBox = Tuple[int, int, int, int]
"""A box in database units: left, bottom, right and top"""


def side_halo_grid(side_halo_um: float, dbu: float) -> Fraction:
    """
    :param side_halo_um: the side halo (in µm), finite and > 0
    :param dbu: the database unit (in µm)
    :return: the side halo in database units, of the decimals as written: 0.7 µm on a grid of 0.001 µm
             are 700, not the 699.99… of their binary approximations
    """
    return Fraction(str(side_halo_um)) / Fraction(str(dbu))


def edge_search_distance(halo_grid: Fraction) -> int:
    """
    :param halo_grid: the side halo in database units (see side_halo_grid)
    :return: the distance of the edge neighborhood search of the sidewall and fringe extraction

    The search also reports a neighbor at its distance, clipping the neighbors one database unit beyond it
    (see edge_search_reach). With the halo rounded down, it finds every neighbor within the halo and none beyond,
    and its fringe reaches the halo even when the halo ends between grid points (#929).
    """
    return math.floor(halo_grid)


def edge_search_reach(halo_grid: Fraction) -> int:
    """
    :param halo_grid: the side halo in database units (see side_halo_grid)
    :return: how far beyond an edge its neighborhood search reaches (in database units)
    """
    return edge_search_distance(halo_grid) + 1


def substrate_margin(halo_grid: Fraction) -> int:
    """
    :param halo_grid: the side halo in database units (see side_halo_grid)
    :return: how far the substrate extends beyond the layout (in database units): the whole fringe interval
             of an edge at its boundary, also when the halo ends between grid points
    """
    return math.ceil(halo_grid)


def largest_edge_search_reach(layout_bounds: GridBox) -> int:
    """
    :param layout_bounds: of the shapes to extract (in database units)
    :return: how far beyond the layout bounds the edge search may reach (in database units, see edge_search_reach),
             with the coordinates in KLayout's supported range (see is_supported_native_coordinate) and the width
             and height of the regions within the extent of its boolean operations (see NATIVE_EXTENT_MAX)
    """
    left, bottom, right, top = layout_bounds
    return min(left - NATIVE_COORDINATE_MIN - 1, bottom - NATIVE_COORDINATE_MIN - 1,
               NATIVE_COORDINATE_MAX - 1 - right, NATIVE_COORDINATE_MAX - 1 - top,
               (NATIVE_EXTENT_MAX - (right - left)) // 2, (NATIVE_EXTENT_MAX - (top - bottom)) // 2)


def check_side_halo(side_halo_um: float, dbu: float, layout_bounds: GridBox):
    """
    :param side_halo_um: the side halo (in µm)
    :param dbu: the database unit (in µm)
    :param layout_bounds: of the shapes to extract (in database units)
    :raise ValueError: unless the side halo is finite and > 0, and the geometry operations of the 2.5D engine
                       around the layout stay within KLayout's supported coordinates, which the message states
                       as the range of the halo (#959)
    """
    if not (math.isfinite(side_halo_um) and side_halo_um > 0):
        raise ValueError(f"Side halo must be finite and > 0 µm, got {side_halo_um}")
    largest_reach = largest_edge_search_reach(layout_bounds)
    if largest_reach < 1:
        raise ValueError(f"The layout bounds {layout_bounds} leave no room for a side halo "
                         f"within KLayout's coordinate range")
    # NOTE: the substrate margin and the lateral shields stay within the reach of the edge search,
    #       which is floor(halo) + 1 <= largest_reach, so that halo < largest_reach (in database units)
    if side_halo_grid(side_halo_um, dbu) >= largest_reach:
        # NOTE: fits in a float, as the halo, a float, reaches it
        limit_um = float(largest_reach * Fraction(str(dbu)))
        raise ValueError(f"Side halo must be > 0 and < {limit_um:.15g} µm, "
                         f"so that the extraction stays within KLayout's coordinate range around the layout bounds "
                         f"{layout_bounds} at a database unit of {dbu:g} µm, got {side_halo_um} µm")
