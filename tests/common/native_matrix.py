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

"""Native field-solver capacitance matrices for tests of what derives from them."""

from typing import List

from kpex_protobuf.kpex.result.capacitance_matrix_pb2 import (
    ElectrostaticBoundaryConditions as Boundary, MaxwellCapacitanceMatrix as Matrix,
)


def maxwell_matrix(names: List[str], rows: List[List[float]],
                   index_convention: int = Matrix.EXCITATION_ROWS) -> Matrix:
    """
    :return: a native field-solver matrix of all conductors, in farads
    """
    matrix = Matrix(unit=Matrix.FARAD, conductor_ids=names, conductor_selection=Matrix.ALL_CONDUCTORS,
                    index_convention=index_convention)
    matrix.boundary_conditions.outer_boundary = Boundary.OPEN_DOMAIN
    for row in rows:
        matrix.rows.add(values=row)
    return matrix
