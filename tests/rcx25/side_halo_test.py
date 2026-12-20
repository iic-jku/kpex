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
The range of the side halo, in which the geometry operations of the 2.5D engine around the layout
stay within KLayout's coordinates (#959)
"""

from copy import deepcopy
import math
from pathlib import Path
import re
from typing import Tuple

import allure
import klayout.db as kdb
import pytest

from kpex.klayout.native_coordinates import NATIVE_COORDINATE_MAX, NATIVE_COORDINATE_MIN
from kpex.pdk_config import PDK
from kpex.rcx25.extraction_results import NetCoupleKey
from kpex.rcx25.side_halo import GridBox, check_side_halo, largest_edge_search_reach
from kpex.tech_info import TechInfo
from tests.common.numeric_assertions import approx
from tests.common.plate_displacement import extract_two_plates

pytestmark = [allure.parent_suite('Unit Tests'), allure.tag('RCX25', 'Halo')]

DBU = 0.001  # µm
SQUARE = (0, 0, 1000, 1000)
# The regions of KLayout's boolean operations may be 2**31 - 1 DBU wide, which leaves (2**31 - 1 - 1000) // 2
# beyond each side of the square, and the edge search reaches one DBU beyond the halo (see edge_search_reach)
SQUARE_REACH = 1073741323


def test_the_reach_around_a_small_layout_is_half_the_extent_limit():
    assert largest_edge_search_reach(SQUARE) == SQUARE_REACH


def accepted(side_halo_um: float, bounds: GridBox = SQUARE, dbu: float = DBU) -> bool:
    try:
        check_side_halo(side_halo_um, dbu, bounds)
    except ValueError:
        return False
    return True


@pytest.mark.parametrize('side_halo_um, expected', [
    (8.0, True),
    (1073741.322, True),     # its search reaches the largest supported extent
    (1073741.3229, True),    # between two grid points, the same search
    (1073741.323, False),    # one DBU farther
    (2147483.0, False),      # Box.enlarged wrapped around and the extraction lost all capacitances
    (1e300, False),          # beyond Python's conversion to KLayout's coordinates
    (0.0, False),
    (-1.0, False),
    (math.inf, False),
    (math.nan, False),
])
def test_halo_up_to_the_extent_limit_around_the_layout(side_halo_um: float, expected: bool):
    assert accepted(side_halo_um) == expected


@pytest.mark.parametrize('bounds', [
    (NATIVE_COORDINATE_MAX - 2000, 0, NATIVE_COORDINATE_MAX - 1000, 1000),
    (0, NATIVE_COORDINATE_MAX - 2000, 1000, NATIVE_COORDINATE_MAX - 1000),
    (NATIVE_COORDINATE_MIN + 1000, 0, NATIVE_COORDINATE_MIN + 2000, 1000),
    (0, NATIVE_COORDINATE_MIN + 1000, 1000, NATIVE_COORDINATE_MIN + 2000),
], ids=['right', 'top', 'left', 'bottom'])
def test_halo_up_to_the_coordinate_range_beside_the_layout(bounds: GridBox):
    # 1000 DBU from the end of the range, whose endpoint KLayout doesn't support (see is_supported_native_coordinate),
    # the search can reach 999 DBU, one beyond a halo of 998 DBU
    assert (accepted(0.998, bounds), accepted(0.9985, bounds), accepted(0.999, bounds)) == (True, True, False)


def test_halo_range_scales_with_the_database_unit():
    assert (accepted(5368706.61, dbu=0.005), accepted(5368706.615, dbu=0.005)) == (True, False)


def test_rejection_states_the_range():
    with pytest.raises(ValueError, match=re.escape('Side halo must be finite, > 0 and < 1073741.323 µm')):
        check_side_halo(1e300, DBU, SQUARE)


def test_a_layout_at_the_end_of_the_coordinate_range_leaves_no_room_for_a_halo():
    with pytest.raises(ValueError, match='leave no room for a side halo'):
        check_side_halo(8.0, DBU, (0, 0, 1000, NATIVE_COORDINATE_MAX - 1))


@pytest.fixture(scope='module')
def nominal_technology() -> TechInfo:
    return TechInfo.from_catalog(PDK.SKY130A.config.tech_catalog_path, None, scenario_id='nominal')


def plates_af(technology: TechInfo, side_halo_um: float, report_path: Path) -> Tuple[float, float, float]:
    """
    Plates A on met1 and B on met2 side by side, 100 DBU apart, which couple by their fringes within 1.1 µm
    :return: the capacitances A–B, A–substrate and B–substrate (in aF)
    """
    tech = deepcopy(technology.tech)
    tech.process_parasitics.side_halo = side_halo_um
    a, b = kdb.Box(0, 0, 1000, 1000), kdb.Box(1100, 0, 2100, 1000)
    capacitances, substrate = extract_two_plates(TechInfo(tech, dielectric_filter=None),
                                                 (kdb.Polygon(a), kdb.Polygon(b)), (a.center(), b.center()),
                                                 report_path, scale_ratio_to_fit_halo=False)
    return tuple(1000 * capacitances[NetCoupleKey(*nets).normed()]
                 for nets in (('A', 'B'), ('A', substrate), ('B', substrate)))


@allure.tag('RCX25', 'Halo', 'Capacitance')
def test_extraction_at_the_largest_halo(nominal_technology: TechInfo, tmp_path: Path):
    # The plates span 2100 DBU, the substrate and the edge search reach (2**31 - 1 - 2100) // 2 DBU beyond them,
    # the largest extent of KLayout's boolean operations. Unscaled, the fringes of the plates to each other
    # stay the same, and their fringes to the substrate grow with the halo.
    largest = 1073740.7725
    bounds = (0, 0, 2100, 1000)
    assert (accepted(largest, bounds), accepted(1073740.773, bounds)) == (True, False)
    coupling, a_substrate, b_substrate = plates_af(nominal_technology, largest, tmp_path / 'largest.rdb')
    nominal = plates_af(nominal_technology, 8.0, tmp_path / 'nominal.rdb')
    assert coupling == approx(nominal[0])
    assert a_substrate > nominal[1] and b_substrate > nominal[2]
