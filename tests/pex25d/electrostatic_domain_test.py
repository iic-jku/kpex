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

"""Exact electrostatic extents are shared by all numerical exporters."""

import math
import subprocess
import sys

import pytest

from kpex.plugin_api.v1 import ExportError
from kpex.plugin_api.v1.electrostatic_domain import domain_geometry, padding_grid_units, validate_domain_geometry
from kpex_protobuf.kpex.pex25d.pex25d_units_pb2 import Units


@pytest.mark.parametrize('unit,numerator,denominator', [
    (Units.LENGTH_UNIT_UM, 1, 1000), (Units.LENGTH_UNIT_NM, 1, 1), (Units.LENGTH_UNIT_M, 1, 10**9),
])
@pytest.mark.parametrize('padding,expected', [(0, 0), (.0005, 1), (.001, 1), (.001000001, 2), (.5, 500)])
def test_domain_expands_all_faces_without_changing_physical_extent(unit: int, numerator: int, denominator: int,
                                                                 padding: float, expected: int):
    units = Units(length=unit, grid_numerator=numerator, grid_denominator=denominator)
    physical = domain_geometry(units, (-2000, -2000, -400), (5000, 4000, 3400), 0, 2.94)
    padded = domain_geometry(units, (-2000, -2000, -400), (5000, 4000, 3400), padding, 2.94)
    assert padded.physical_stack_extent == physical.physical_stack_extent
    assert padded.exterior_padding_grid == expected
    assert padded.background_relative_permittivity == 2.94
    lower, upper = padded.numerical_extent.lower_left, padded.numerical_extent.upper_right
    assert (lower.x, lower.y, lower.z) == (-2000-expected, -2000-expected, -400-expected)
    assert (upper.x, upper.y, upper.z) == (5000+expected, 4000+expected, 3400+expected)
    validate_domain_geometry(padded, padding)


def test_padding_rounds_decimal_input_up_at_grid_boundary():
    units = Units(length=Units.LENGTH_UNIT_UM, grid_numerator=1, grid_denominator=1000)
    assert padding_grid_units(.1, units) == 100
    assert padding_grid_units(math.nextafter(.1, math.inf), units) == 101


@pytest.mark.parametrize('bad', [-1, float('nan'), float('inf'), -float('inf'), True, '1', 10**400])
def test_padding_rejects_nonphysical_or_unrepresentable_values(bad: object):
    units = Units(length=Units.LENGTH_UNIT_UM, grid_numerator=1, grid_denominator=1000)
    with pytest.raises(ExportError, match='padding'):
        padding_grid_units(bad, units)


def test_domain_rejects_changed_receipt_and_signed_grid_overflow():
    units = Units(length=Units.LENGTH_UNIT_UM, grid_numerator=1, grid_denominator=1000)
    domain = domain_geometry(units, (-2000, -2000, -400), (5000, 4000, 3400), .5, 2.94)
    domain.numerical_extent.upper_right.x += 1
    with pytest.raises(ExportError, match='Numerical extent'):
        validate_domain_geometry(domain, .5)
    with pytest.raises(ExportError, match='64-bit'):
        domain_geometry(units, (0, 0, 0), (2**63-1, 1, 1), .001, 2.94)
    with pytest.raises(ExportError, match='64-bit'):
        padding_grid_units(1e100, units)


def test_domain_contract_import_requires_no_native_backend():
    result = subprocess.run([sys.executable, '-c',
        'import sys; import kpex.plugin_api.v1.electrostatic_domain; '
        'assert not any(n.startswith(("klayout.", "gmsh", "klayout_pex_plugins.")) for n in sys.modules)'],
        capture_output=True, text=True, encoding='utf-8', timeout=20)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize('bad', [0, -1, float('nan'), float('inf'), True, '1', 10**400])
def test_domain_rejects_nonphysical_background_permittivity(bad: object):
    units = Units(length=Units.LENGTH_UNIT_UM, grid_numerator=1, grid_denominator=1000)
    with pytest.raises(ExportError, match='permittivity'):
        domain_geometry(units, (0, 0, 0), (1, 1, 1), 0, bad)
