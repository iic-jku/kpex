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

"""Validate portable matrix evaluations without modifying numerical evidence."""

import math
from typing import Final, FrozenSet, Iterable

import numpy as np

from kpex_protobuf.kpex.result.capacitance_matrix_pb2 import (
    CapacitanceDerivation as Derivation, CapacitanceEvaluation,
    ElectrostaticBoundaryConditions as Boundary, MaxwellCapacitanceMatrix as Matrix,
)


SUPPORTED_CAPACITANCE_DERIVATIONS: Final[FrozenSet[int]] = frozenset({
    Derivation.SURFACE_CHARGE, Derivation.FIELD_ENERGY, Derivation.DISCRETE_REACTION,
})


def charge_rows(matrix: Matrix) -> np.ndarray:
    names = matrix.conductor_ids
    # NOTE: checked before conversion, which fails differently for rows of unequal lengths
    if len(matrix.rows) != len(names) or any(len(row.values) != len(names) for row in matrix.rows):
        raise ValueError('Expected a finite square Maxwell matrix in farads')
    values = np.array([list(row.values) for row in matrix.rows], dtype=float)
    if (matrix.unit != Matrix.FARAD or not names or any(not name for name in names)
            or len(set(names)) != len(names) or values.shape != (len(names), len(names))
            or not np.isfinite(values).all()):
        raise ValueError('Expected a finite square Maxwell matrix in farads')
    match matrix.index_convention:
        case Matrix.CHARGE_ROWS:
            return values
        case Matrix.EXCITATION_ROWS:
            return values.T
        case _:
            raise ValueError('Undefined Maxwell matrix index convention')


def validate_matrix_metadata(matrix: Matrix):
    if matrix.conductor_selection not in (Matrix.ALL_CONDUCTORS, Matrix.GROUNDED_PRINCIPAL_SUBMATRIX):
        raise ValueError('Undefined Maxwell matrix conductor selection')
    if matrix.boundary_conditions.outer_boundary not in (
            Boundary.OPEN_DOMAIN, Boundary.GROUND, Boundary.ZERO_NORMAL_FLUX):
        raise ValueError('Undefined electrostatic outer boundary condition')
    if not math.isfinite(matrix.reference_potential_v) or matrix.reference_potential_v != 0:
        raise ValueError('Maxwell matrix reference potential must be zero volts')
    ground = list(matrix.grounded_conductor_ids)
    if (len(set(ground)) != len(ground) or any(not name for name in ground)
            or set(ground) & set(matrix.conductor_ids)):
        raise ValueError('Grounded and retained conductor identities must be distinct')
    if (matrix.conductor_selection == Matrix.ALL_CONDUCTORS and ground
            or matrix.conductor_selection == Matrix.GROUNDED_PRINCIPAL_SUBMATRIX and not ground):
        raise ValueError('Matrix conductor selection disagrees with its grounded conductors')
    if matrix.HasField('source_value_scale_to_farads') and (
            not math.isfinite(matrix.source_value_scale_to_farads) or matrix.source_value_scale_to_farads <= 0):
        raise ValueError('Source capacitance scale must be finite and positive')


def validate_evaluation(evaluation: CapacitanceEvaluation):
    if evaluation.derivation not in SUPPORTED_CAPACITANCE_DERIVATIONS:
        raise ValueError('Unsupported capacitance derivation')
    native, measured = evaluation.native_matrix, evaluation.measured_matrix
    for matrix in (native, measured):
        validate_matrix_metadata(matrix)
    values, selected = charge_rows(native), charge_rows(measured)
    if (native.conductor_selection != Matrix.ALL_CONDUCTORS
            or measured.conductor_selection != Matrix.GROUNDED_PRINCIPAL_SUBMATRIX
            or native.boundary_conditions != measured.boundary_conditions
            or native.reference_potential_v != measured.reference_potential_v
            or set(native.conductor_ids) != set(measured.conductor_ids) | set(measured.grounded_conductor_ids)):
        raise ValueError('Measured matrix is not a grounded selection of the native conductors and boundary')
    indices = [list(native.conductor_ids).index(name) for name in measured.conductor_ids]
    if not np.array_equal(selected, values[np.ix_(indices, indices)]):
        raise ValueError('Measured matrix differs from the native principal submatrix')


def select_evaluation(evaluations: Iterable[CapacitanceEvaluation], derivation: int) -> CapacitanceEvaluation:
    values = list(evaluations)
    methods = [value.derivation for value in values]
    if len(set(methods)) != len(methods):
        raise ValueError('Capacitance derivations must be unique')
    if derivation not in SUPPORTED_CAPACITANCE_DERIVATIONS or derivation not in methods:
        raise ValueError('Primary capacitance derivation is absent or unsupported')
    for value in values:
        validate_evaluation(value)
    return values[methods.index(derivation)]
