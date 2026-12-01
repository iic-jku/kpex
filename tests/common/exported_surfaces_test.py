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
from __future__ import annotations

"""Independent square reference for the portable surface comparison."""

import pytest
from tests.common.exported_surfaces import exported_surface_summary


@pytest.mark.parametrize('triangles', [
    'T 1 0 0 2 1 0 2 1 1 2\nT 1 0 0 2 1 1 2 0 1 2\n',
    'T 1 0 0 2 1 0 2 0 1 2\nT 1 1 0 2 1 1 2 0 1 2\n',
])
def test_square_summary_does_not_depend_on_diagonal(triangles: str):
    # Unit area at z=2 has oriented integral z*area/3=2/3.
    result = exported_surface_summary({'square.geo': triangles})
    assert result['square.geo'] == pytest.approx((0, 0, 2, 1, 1, 2, 1, 2/3), abs=0)
    assert result['square.geo@z=2,normal=1'] == (1,)


def test_square_stl_and_geo_describe_the_same_surface():
    geo = 'T 1 0 0 2 1 0 2 1 1 2\nT 1 0 0 2 1 1 2 0 1 2\n'
    stl = '\n'.join('vertex ' + ' '.join(line.split()[i:i+3])
                    for line in geo.splitlines() for i in (2, 5, 8))
    result = exported_surface_summary({'square.geo': geo, 'square.stl': stl})
    assert result['square.geo'] == result['square.stl']
    assert result['square.geo@z=2,normal=1'] == result['square.stl@z=2,normal=1']


def test_missing_or_reversed_facet_changes_the_summary():
    full = 'T 1 0 0 2 1 0 2 1 1 2\nT 1 0 0 2 1 1 2 0 1 2\n'
    missing = full.splitlines()[0]
    reversed_face = 'T 1 0 1 2 1 1 2 0 0 2\n'
    reference = exported_surface_summary({'square.geo': full})
    assert exported_surface_summary({'square.geo': missing}) != reference
    assert exported_surface_summary({'square.geo': missing+'\n'+reversed_face}) != reference
