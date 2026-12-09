#
# --------------------------------------------------------------------------------
# SPDX-FileCopyrightText: 2026 Martin Jan Köhler and Harald Pretl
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

"""Exact domain receipts, independent of KLayout, Gmsh and solver execution."""

from __future__ import annotations

from fractions import Fraction
import math
from typing import TYPE_CHECKING, Tuple

from .pex25d_scene_exporter import ExportError

if TYPE_CHECKING:
    from kpex_protobuf.kpex.pex25d.pex25d_units_pb2 import Units
    from kpex_protobuf.kpex.result.electrostatic_domain_pb2 import ElectrostaticDomain


def grid_um(units: Units) -> Fraction:
    """The length of one grid unit in µm."""
    if units.grid_numerator <= 0 or units.grid_denominator <= 0:
        raise ExportError(f"The scene's grid {units.grid_numerator}/{units.grid_denominator} "
                          f"is not positive")
    length_unit_um = {
        units.LENGTH_UNIT_UM: Fraction(1),
        units.LENGTH_UNIT_NM: Fraction(1, 1000),
        units.LENGTH_UNIT_M: Fraction(1_000_000),
    }
    if units.length not in length_unit_um:
        names = type(units).LengthUnit
        name = names.Name(units.length) if units.length in names.values() else units.length
        raise ExportError(f"The scene's length unit {name} is none of um, nm and m")
    return Fraction(units.grid_numerator, units.grid_denominator) * length_unit_um[units.length]


def padding_grid_units(padding_um: float, units: Units) -> int:
    try:
        valid = not isinstance(padding_um, bool) and isinstance(padding_um, (int, float)) \
                and math.isfinite(padding_um) and padding_um >= 0
    except OverflowError:
        valid = False
    if not valid:
        raise ExportError("Exterior padding must be finite and nonnegative")
    # Decimal intent avoids rounding 0.1/0.001 up to 101 because of binary floats.
    padding = math.ceil(Fraction(str(padding_um)) / grid_um(units))
    if padding > 2**63 - 1:
        raise ExportError("Exterior padding exceeds the signed 64-bit grid range")
    return padding


def domain_geometry(units: Units, lower: Tuple[int, int, int], upper: Tuple[int, int, int],
                    padding_um: float, background_relative_permittivity: float) -> ElectrostaticDomain:
    from kpex_protobuf.kpex.result.electrostatic_domain_pb2 import ElectrostaticDomain
    padding = padding_grid_units(padding_um, units)
    if any(type(value) is not int or not -(2**63) <= value - padding <= value + padding < 2**63
           for value in (*lower, *upper)):
        raise ExportError("Padded domain coordinates exceed the signed 64-bit grid range")
    if len(lower) != 3 or len(upper) != 3 or any(a >= b for a, b in zip(lower, upper)):
        raise ExportError("Physical stack extent needs strictly ordered bounds on all three axes")
    try:
        valid_permittivity = (not isinstance(background_relative_permittivity, bool)
                              and isinstance(background_relative_permittivity, (int, float))
                              and math.isfinite(background_relative_permittivity)
                              and background_relative_permittivity > 0)
    except OverflowError:
        valid_permittivity = False
    if not valid_permittivity:
        raise ExportError("Exterior background permittivity must be finite and positive")
    result = ElectrostaticDomain(units=units, exterior_padding_grid=padding,
                                 background_relative_permittivity=background_relative_permittivity)
    for box, offset in ((result.physical_stack_extent, 0), (result.numerical_extent, padding)):
        box.lower_left.x, box.lower_left.y, box.lower_left.z = (v - offset for v in lower)
        box.upper_right.x, box.upper_right.y, box.upper_right.z = (v + offset for v in upper)
    return result


def validate_domain_geometry(domain: ElectrostaticDomain, padding_um: float):
    """Reject inconsistent typed evidence without importing a native mesher."""
    if not domain.HasField('physical_stack_extent') or not domain.HasField('numerical_extent'):
        raise ExportError("Domain receipt needs physical stack and numerical extents")
    box = domain.physical_stack_extent
    expected = domain_geometry(domain.units, (box.lower_left.x, box.lower_left.y, box.lower_left.z),
                               (box.upper_right.x, box.upper_right.y, box.upper_right.z), padding_um,
                               domain.background_relative_permittivity)
    if domain != expected:
        raise ExportError("Numerical extent differs from physical stack extent plus exterior padding")
