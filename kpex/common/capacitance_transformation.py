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
The transformations of a native field-solver capacitance matrix into another, e.g. into the matrix of the nets
of a netlist, as a saved result records them, and the check of a saved transformed matrix against them.
Values are never repaired: a transformed matrix is the exact result of its transformations.
"""

from __future__ import annotations

import math
from typing import Callable, Iterable, Sequence, Set, Tuple, TYPE_CHECKING

from .capacitance_matrix import CapacitanceMatrix, aggregate_capacitance_matrix, charge_row_matrix, symmetrize

if TYPE_CHECKING:
    from kpex_protobuf.kpex.result.capacitance_matrix_pb2 import (
        CapacitanceTransformation, TransformedCapacitanceMatrix, MaxwellCapacitanceMatrix,
    )


def netlist_matrix(native: MaxwellCapacitanceMatrix,
                   aggregation: CapacitanceTransformation) -> TransformedCapacitanceMatrix:
    """
    :param native: of all conductors of a field-solver input
    :param aggregation: of its conductors into the nets of the netlist
    :return: the matrix of the nets of the netlist: the aggregation of the symmetrization of the native matrix
    """
    return transformed_capacitance_matrix(native, [symmetrization(), aggregation])


def capacitance_matrix(transformed: TransformedCapacitanceMatrix) -> CapacitanceMatrix:
    """
    :return: the values of the transformed matrix, in charge rows, by conductor ID
    """
    return CapacitanceMatrix(conductor_names=list(transformed.matrix.conductor_ids),
                             rows=[list(row.values) for row in transformed.matrix.rows])


def symmetrization() -> CapacitanceTransformation:
    from kpex_protobuf.kpex.result.capacitance_matrix_pb2 import CapacitanceTransformation
    return CapacitanceTransformation(kind=CapacitanceTransformation.SYMMETRIZATION)


def aggregation(conductor_ids: Sequence[str],
                group_ids: Sequence[str],
                omits_reference: Callable[[int], bool],
                omits_coupling: Callable[[int, int], bool]) -> CapacitanceTransformation:
    """
    :param conductor_ids: of the source matrix, in its order
    :param group_ids: the group of each conductor
    :param omits_reference: whether the capacitance of conductor i to the reference potential is left out
    :param omits_coupling: whether the coupling between conductors i < j of different groups is left out
    """
    from kpex_protobuf.kpex.result.capacitance_matrix_pb2 import CapacitanceTransformation
    transformation = CapacitanceTransformation(kind=CapacitanceTransformation.AGGREGATION)
    record = transformation.aggregation
    record.group_ids.extend(group_ids)
    for i, conductor_id in enumerate(conductor_ids):
        if omits_reference(i):
            record.omitted_reference_conductor_ids.append(conductor_id)
        group = group_ids[i]
        for j in range(i + 1, len(conductor_ids)):
            if group_ids[j] != group and omits_coupling(i, j):
                record.omitted_couplings.add(conductor_id_a=conductor_id, conductor_id_b=conductor_ids[j])
    return transformation


def aggregated_capacitance_matrix(matrix: CapacitanceMatrix,
                                  transformation: CapacitanceTransformation) -> CapacitanceMatrix:
    """
    :param matrix: symmetric, in charge rows
    :param transformation: an aggregation of its conductors
    :return: the matrix of the groups, in the order of their first conductors
    :raise ValueError: for an aggregation that does not match the matrix
    """
    from kpex_protobuf.kpex.result.capacitance_matrix_pb2 import CapacitanceTransformation
    if transformation.kind != CapacitanceTransformation.AGGREGATION:
        raise ValueError(f'expected an aggregation, not the capacitance transformation {transformation.kind}')
    record = transformation.aggregation
    conductor_ids, group_ids = matrix.conductor_names, list(record.group_ids)
    if len(group_ids) != len(conductor_ids):
        raise ValueError(f'the aggregation needs a group for each of the {len(conductor_ids)} conductors, '
                         f'it has {len(group_ids)}')
    if '' in group_ids:
        raise ValueError(f"the aggregation has no group for the conductor '{conductor_ids[group_ids.index('')]}'")
    rows = matrix.rows
    if any(rows[i][j] != rows[j][i] for i in range(len(rows)) for j in range(i + 1, len(rows))):
        raise ValueError('the aggregation needs a symmetric matrix')
    index = {conductor_id: i for i, conductor_id in enumerate(conductor_ids)}

    def index_of(conductor_id: str) -> int:
        if conductor_id not in index:
            raise ValueError(f"the aggregation leaves out a capacitance of '{conductor_id}', "
                             f"which the matrix lacks")
        return index[conductor_id]

    references = _unique((index_of(conductor_id) for conductor_id in record.omitted_reference_conductor_ids),
                         'the capacitance of a conductor to the reference potential')
    pairs: Set[Tuple[int, int]] = set()
    for pair in record.omitted_couplings:
        i, j = sorted((index_of(pair.conductor_id_a), index_of(pair.conductor_id_b)))
        if group_ids[i] == group_ids[j]:
            raise ValueError(f"the aggregation leaves out a coupling within the group '{group_ids[i]}', "
                             f"between '{conductor_ids[i]}' and '{conductor_ids[j]}'")
        if (i, j) in pairs:
            raise ValueError(f"the aggregation leaves out the coupling between '{conductor_ids[i]}' "
                             f"and '{conductor_ids[j]}' twice")
        pairs.add((i, j))
    return aggregate_capacitance_matrix(matrix, group_ids, lambda i: i in references,
                                        lambda i, j: (i, j) in pairs)


def _unique(indexes: Iterable[int], what: str) -> Set[int]:
    result: Set[int] = set()
    for i in indexes:
        if i in result:
            raise ValueError(f'the aggregation leaves out {what} twice')
        result.add(i)
    return result


def transformed_rows(native: MaxwellCapacitanceMatrix,
                     transformations: Iterable[CapacitanceTransformation]) -> CapacitanceMatrix:
    """
    :param native: of all conductors
    :return: the matrix that the transformations give, in charge rows
    :raise ValueError: for an invalid native matrix or transformation,
                       or a coefficient that they give beyond the range of a double
    """
    from kpex_protobuf.kpex.result.capacitance_matrix_pb2 import CapacitanceTransformation
    matrix = charge_row_matrix(native)
    for transformation in transformations:
        match transformation.kind:
            case CapacitanceTransformation.SYMMETRIZATION:
                if transformation.HasField('aggregation'):
                    raise ValueError('a symmetrization has no aggregation')
                matrix = symmetrize(matrix)
            case CapacitanceTransformation.AGGREGATION:
                matrix = aggregated_capacitance_matrix(matrix, transformation)
            case _:
                supported = ', '.join(name for name, number in CapacitanceTransformation.Kind.items() if number)
                raise ValueError(f'unsupported capacitance transformation {transformation.kind}, '
                                 f'supported: {supported}')
    names = matrix.conductor_names
    for i, row in enumerate(matrix.rows):
        for j, value in enumerate(row):
            if not math.isfinite(value):
                raise ValueError(f"the transformations give the coefficient {value} of '{names[i]}' and "
                                 f"'{names[j]}', beyond the range of a double")
    return matrix


def transformed_capacitance_matrix(
        native: MaxwellCapacitanceMatrix,
        transformations: Sequence[CapacitanceTransformation]) -> TransformedCapacitanceMatrix:
    """
    :param native: of all conductors
    :return: the matrix that the transformations give, with them
    """
    from kpex_protobuf.kpex.result.capacitance_matrix_pb2 import TransformedCapacitanceMatrix, MaxwellCapacitanceMatrix
    matrix = transformed_rows(native, transformations)
    transformed = TransformedCapacitanceMatrix(transformations=transformations)
    result = transformed.matrix
    result.unit = MaxwellCapacitanceMatrix.FARAD
    result.index_convention = MaxwellCapacitanceMatrix.CHARGE_ROWS
    result.conductor_selection = MaxwellCapacitanceMatrix.ALL_CONDUCTORS
    result.reference_potential_v = native.reference_potential_v
    result.boundary_conditions.CopyFrom(native.boundary_conditions)
    result.conductor_ids.extend(matrix.conductor_names)
    for row in matrix.rows:
        result.rows.add(values=row)
    return transformed


def validate_transformed_capacitance_matrix(native: MaxwellCapacitanceMatrix,
                                            transformed: TransformedCapacitanceMatrix):
    """
    :raise ValueError: if the matrix is not exactly what its transformations give from the native one
    """
    expected = transformed_capacitance_matrix(native, transformed.transformations)
    if transformed.matrix != expected.matrix:
        raise ValueError('the matrix differs from what its transformations give from the native matrix')
