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
