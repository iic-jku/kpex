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

"""Independently specified passive network for evaluation-contract tests."""

from kpex_protobuf.kpex.result.capacitance_matrix_pb2 import (
    MaxwellCapacitanceMatrix as Matrix, CapacitanceDerivation as Derivation,
    CapacitanceEvaluation, ElectrostaticBoundaryConditions as Boundary,
)


def evaluation(derivation: int = Derivation.SURFACE_CHARGE,
               boundary: int = Boundary.OPEN_DOMAIN) -> CapacitanceEvaluation:
    result = CapacitanceEvaluation(derivation=derivation)
    native = result.native_matrix
    native.conductor_ids.extend(['A', 'B', 'substrate'])
    native.unit = Matrix.FARAD
    native.index_convention = Matrix.CHARGE_ROWS
    native.conductor_selection = Matrix.ALL_CONDUCTORS
    native.boundary_conditions.outer_boundary = boundary
    # 2 fF A/B, 1 fF A/substrate and 3 fF B/substrate. In open space
    # add 1 fF from each conductor to the exterior reference.
    exterior = 0 if boundary == Boundary.ZERO_NORMAL_FLUX else 1
    for row in ([3 + exterior, -2, -1], [-2, 5 + exterior, -3], [-1, -3, 4 + exterior]):
        native.rows.add(values=[value * 1e-15 for value in row])
    measured = result.measured_matrix
    measured.CopyFrom(native)
    measured.conductor_selection = Matrix.GROUNDED_PRINCIPAL_SUBMATRIX
    measured.conductor_ids[:] = ['A', 'B']
    measured.grounded_conductor_ids.append('substrate')
    del measured.rows[:]
    for row in native.rows[:2]:
        measured.rows.add(values=row.values[:2])
    return result
