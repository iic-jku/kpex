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
The transformations of a native field-solver matrix into the matrix of the nets of a netlist: their values
against independently computed ones, and the records that do not match their matrix.
"""

import math
import sys
from typing import Callable, List, Optional, Sequence

import allure
import numpy as np
import pytest

from kpex.common.capacitance_matrix import CapacitanceMatrix, _netlist_capacitances, symmetrize
from kpex.common.capacitance_transformation import (
    aggregated_capacitance_matrix, aggregation, capacitance_matrix, netlist_matrix, symmetrization,
    transformed_capacitance_matrix, validate_transformed_capacitance_matrix,
)
from kpex_protobuf.kpex.result.capacitance_matrix_pb2 import (
    CapacitanceTransformation as Transformation, ElectrostaticBoundaryConditions as Boundary,
    MaxwellCapacitanceMatrix as Matrix,
)
from tests.common.native_matrix import maxwell_matrix
from tests.common.numeric_assertions import approx

pytestmark = allure.parent_suite('Unit Tests')

# Each unit is exactly representable, so that sums of a few of them are exact in any order
UNIT = 2.0 ** -50

# Symmetric charge rows of conductors a, b, c, d: positive diagonal, negative mutual coefficients,
# diagonally dominant, with a row sum (the capacitance to the reference) of 1, 2, 3 and 4 units
SYMMETRIC = [[8.0, -2.0, -3.0, -2.0],
             [-2.0, 9.0, -1.0, -4.0],
             [-3.0, -1.0, 12.0, -5.0],
             [-2.0, -4.0, -5.0, 15.0]]
IDS = ['a', 'b', 'c', 'd']
MAX = sys.float_info.max


def symmetric(scale: float = UNIT) -> CapacitanceMatrix:
    return CapacitanceMatrix(conductor_names=list(IDS), rows=[[value * scale for value in row] for row in SYMMETRIC])


def grouped(group_ids: Sequence[str],
            omits_reference: Callable[[int], bool] = lambda i: False,
            omits_coupling: Callable[[int, int], bool] = lambda i, j: False) -> Transformation:
    return aggregation(IDS, group_ids, omits_reference, omits_coupling)


def test_symmetrization_averages_each_mutual_coefficient_with_its_reciprocal():
    # FasterCap's matrix has excitation rows and is not symmetric: (C + Cᵀ) / 2, in charge rows
    native = maxwell_matrix(['A', 'B'], [[3 * UNIT, -1 * UNIT], [-2 * UNIT, 4 * UNIT]])
    native.native_labels.extend(['g1_A', 'g1_B'])
    native.boundary_conditions.outer_boundary = Boundary.ZERO_NORMAL_FLUX
    transformed = transformed_capacitance_matrix(native, [symmetrization()])
    assert capacitance_matrix(transformed) == CapacitanceMatrix(['A', 'B'], [[3 * UNIT, -1.5 * UNIT],
                                                                             [-1.5 * UNIT, 4 * UNIT]])
    matrix = transformed.matrix
    assert (matrix.unit, matrix.index_convention, matrix.conductor_selection) == (
        Matrix.FARAD, Matrix.CHARGE_ROWS, Matrix.ALL_CONDUCTORS)
    # A transformed matrix has no native labels, but the boundary conditions of the solver run
    assert not matrix.native_labels
    assert matrix.boundary_conditions.outer_boundary == Boundary.ZERO_NORMAL_FLUX
    assert [transformation.kind for transformation in transformed.transformations] == [Transformation.SYMMETRIZATION]


def test_aggregation_is_the_charge_of_each_group_at_its_potential():
    # With the conductors of group g at its potential V_g, its charge is Q_g = Σ_{i∈g} Σ_h Σ_{j∈h} C_ij V_h,
    # so C'_gh = Σ_{i∈g} Σ_{j∈h} C_ij: Pᵀ C P with the incidence matrix P, computed independently here.
    # Values of femtofarad scale, not exact: the sums differ in their order
    groups = ['n', 'm', 'n', 'g']
    result = aggregated_capacitance_matrix(symmetric(1e-15), grouped(groups))
    # The groups are in the order of their first conductor
    assert result.conductor_names == ['n', 'm', 'g']
    incidence = np.array([[1.0 if group == name else 0.0 for name in result.conductor_names] for group in groups])
    expected = incidence.T @ (np.array(SYMMETRIC) * 1e-15) @ incidence
    for row, expected_row in zip(result.rows, expected.tolist()):
        assert row == approx(expected_row)


@pytest.mark.parametrize('groups,expected', [
    # one conductor, its own group: its capacitance to the reference
    (['x'], [[8.0]]),
    # all conductors in one group: the sum of all coefficients, the capacitance of all to the reference
    (['x', 'x', 'x', 'x'], [[10.0]]),
])
def test_aggregation_of_least_and_most_conductors_per_group(groups: List[str], expected: List[List[float]]):
    count = len(groups)
    matrix = CapacitanceMatrix(conductor_names=IDS[:count],
                               rows=[[value * UNIT for value in row[:count]] for row in SYMMETRIC[:count]])
    record = aggregation(IDS[:count], groups, lambda i: False, lambda i, j: False)
    assert aggregated_capacitance_matrix(matrix, record).rows == [[value * UNIT for value in row] for row in expected]


def test_omitted_reference_capacitance_keeps_the_couplings():
    # The row sum of c (3 units) is its capacitance to the reference: the group n of a and c keeps
    # only that of a (1 unit), and its couplings to b and d are those of a and c
    result = aggregated_capacitance_matrix(symmetric(), grouped(['n', 'b', 'n', 'd'], lambda i: i == 2))
    assert result.conductor_names == ['n', 'b', 'd']
    assert result.rows == [[value * UNIT for value in row] for row in [[11.0, -3.0, -7.0],
                                                                       [-3.0, 9.0, -4.0],
                                                                       [-7.0, -4.0, 15.0]]]


def test_omitted_coupling_goes_nowhere():
    # The coupling of b and d (4 units) vanishes from both, and is not added to their capacitances
    # to the reference: their row sums stay 2 and 4 units
    result = aggregated_capacitance_matrix(symmetric(), grouped(IDS, omits_coupling=lambda i, j: (i, j) == (1, 3)))
    assert result.rows == [[value * UNIT for value in row] for row in [[8.0, -2.0, -3.0, -2.0],
                                                                       [-2.0, 5.0, -1.0, 0.0],
                                                                       [-3.0, -1.0, 12.0, -5.0],
                                                                       [-2.0, 0.0, -5.0, 11.0]]]
    assert [sum(row) for row in result.rows] == [1 * UNIT, 2 * UNIT, 3 * UNIT, 4 * UNIT]


def test_aggregation_records_only_couplings_between_groups():
    # A coupling within a group vanishes anyway: recording its omission would mean nothing
    record = grouped(['n', 'n', 'm', 'm'], lambda i: i == 3, lambda i, j: True).aggregation
    assert list(record.group_ids) == ['n', 'n', 'm', 'm']
    assert list(record.omitted_reference_conductor_ids) == ['d']
    assert [(pair.conductor_id_a, pair.conductor_id_b) for pair in record.omitted_couplings] == [
        ('a', 'c'), ('a', 'd'), ('b', 'c'), ('b', 'd')]


def test_netlist_matrix_symmetrizes_then_aggregates():
    native = maxwell_matrix(['A', 'A#x1', 'B'], [[4 * UNIT, -1 * UNIT, -2 * UNIT],
                                                 [-3 * UNIT, 6 * UNIT, -1 * UNIT],
                                                 [-2 * UNIT, -2 * UNIT, 5 * UNIT]])
    transformed = netlist_matrix(native, aggregation(['A', 'A#x1', 'B'], ['A', 'A', 'B'],
                                                     lambda i: False, lambda i, j: False))
    assert [transformation.kind for transformation in transformed.transformations] == [
        Transformation.SYMMETRIZATION, Transformation.AGGREGATION]
    # Symmetric: A–A#x1 -2, A–B -2, A#x1–B -1.5; A joins A#x1, whose coupling vanishes,
    # and the row sums 0 and 2.5 of A and A#x1 are the 2.5 of A to the reference
    assert capacitance_matrix(transformed) == CapacitanceMatrix(['A', 'B'], [[6 * UNIT, -3.5 * UNIT],
                                                                             [-3.5 * UNIT, 5 * UNIT]])
    validate_transformed_capacitance_matrix(native, transformed)


# The sum of two finite coefficients can exceed the largest double while their mean does not: the netlist
# must get the mean, not an infinite capacitance. Below that, the mean stays (a + b) / 2 to the last bit,
# as the netlists were written before.
@pytest.mark.parametrize('a,b,expected', [
    (-1e308, -1e308, -1e308),
    (-MAX, -MAX, -MAX),
    (MAX, -MAX, 0.0),
    (-1e-15, -2.0000000000000004e-15, (-1e-15 + -2.0000000000000004e-15) / 2),
])
def test_symmetric_mean_is_finite_up_to_the_largest_double(a: float, b: float, expected: float):
    matrix = symmetrize(CapacitanceMatrix(['A', 'B'], [[1.0, a], [b, 1.0]]))
    assert matrix.rows == [[1.0, expected], [expected, 1.0]]


def test_netlist_matrix_of_coefficients_whose_sums_overflow():
    native = maxwell_matrix(['A', 'B'], [[1.3e308, -1e308], [-1e308, 1.3e308]])
    rows = capacitance_matrix(netlist_matrix(native, aggregation(['A', 'B'], ['A', 'B'],
                                                                 lambda i: False, lambda i, j: False))).rows
    assert rows == [[approx(1.3e308), -1e308], [-1e308, approx(1.3e308)]]


# Two parts of one net add their capacitances to the reference. Up to the largest double, the sum is
# exact; one unit in the last place more, it would be infinite, which a netlist cannot take.
@pytest.mark.parametrize('first,second,expected', [
    (MAX / 2, MAX / 2, MAX),
    (MAX / 2, math.nextafter(MAX / 2, math.inf), None),
    (1.3e308, 1.3e308, None),
])
def test_aggregation_up_to_the_largest_double(first: float, second: float, expected: Optional[float]):
    native = maxwell_matrix(['A', 'B'], [[first, 0.0], [0.0, second]])
    transformation = aggregation(['A', 'B'], ['N', 'N'], lambda i: False, lambda i, j: False)
    if expected is None:
        with pytest.raises(ValueError, match="the transformations give the coefficient inf of 'N' and 'N', "
                                             "beyond the range of a double"):
            netlist_matrix(native, transformation)
    else:
        assert capacitance_matrix(netlist_matrix(native, transformation)).rows == [[expected]]


def test_worked_example_of_the_documentation():
    # The example of DEVELOPMENT.md (FasterCap results), in fF: an asymmetric native matrix in excitation
    # rows, a net of two conductors, and an omitted coupling between groups, which goes nowhere
    ff = 1e-15
    native = maxwell_matrix(['A', 'A#x1', 'B'], [[5.0 * ff, -1.0 * ff, -2.0 * ff],
                                                 [-1.2 * ff, 4.0 * ff, -1.4 * ff],
                                                 [-2.2 * ff, -1.6 * ff, 6.0 * ff]])
    transformed = netlist_matrix(native, aggregation(['A', 'A#x1', 'B'], ['A', 'A', 'B'],
                                                     lambda i: False, lambda i, j: (i, j) == (1, 2)))
    matrix = capacitance_matrix(transformed)
    assert matrix.conductor_names == ['A', 'B']
    assert matrix.rows == [[approx(5.3 * ff), approx(-2.1 * ff)],
                           [approx(-2.1 * ff), approx(4.5 * ff)]]
    # With B as substrate, A's 3.2 fF to the reference connects to B as well; B's own is omitted
    assert [(i, other, value) for i, _, other, value in _netlist_capacitances(matrix, 1)] == [
        (0, 1, approx(2.1 * ff)), (0, 1, approx(3.2 * ff))]


def _change(change: Callable[[Transformation], None]) -> Transformation:
    transformation = grouped(['n', 'm', 'n', 'g'])
    change(transformation.aggregation)
    return transformation


def _symmetrization_with_groups() -> Transformation:
    transformation = symmetrization()
    transformation.aggregation.group_ids.extend(IDS)
    return transformation


# Each record that does not describe its matrix: a consumer would compute other values than those saved
@pytest.mark.parametrize('transformations,message', [
    ([Transformation()], r'unsupported capacitance transformation 0, supported: SYMMETRIZATION, AGGREGATION'),
    ([Transformation(kind=99)], 'unsupported capacitance transformation 99'),
    ([_symmetrization_with_groups()], 'a symmetrization has no aggregation'),
    ([symmetrization(), _change(lambda record: record.group_ids.pop())],
     'needs a group for each of the 4 conductors, it has 3'),
    ([symmetrization(), _change(lambda record: record.group_ids.append('n'))],
     'needs a group for each of the 4 conductors, it has 5'),
    ([symmetrization(), _change(lambda record: record.group_ids.__setitem__(1, ''))],
     "no group for the conductor 'b'"),
    ([symmetrization(), _change(lambda record: record.omitted_reference_conductor_ids.append('e'))],
     "a capacitance of 'e', which the matrix lacks"),
    ([symmetrization(), _change(lambda record: record.omitted_reference_conductor_ids.extend(['b', 'b']))],
     'to the reference potential twice'),
    ([symmetrization(), _change(lambda record: record.omitted_couplings.add(conductor_id_a='a', conductor_id_b='c'))],
     "a coupling within the group 'n', between 'a' and 'c'"),
    # A conductor with itself is the boundary of a coupling within a group
    ([symmetrization(), _change(lambda record: record.omitted_couplings.add(conductor_id_a='b', conductor_id_b='b'))],
     "a coupling within the group 'm', between 'b' and 'b'"),
    # A pair has no direction
    ([symmetrization(), _change(lambda record: (record.omitted_couplings.add(conductor_id_a='a', conductor_id_b='b'),
                                                record.omitted_couplings.add(conductor_id_a='b', conductor_id_b='a')))],
     "the coupling between 'a' and 'b' twice"),
])
def test_transformations_that_do_not_match_their_matrix_are_rejected(transformations: List[Transformation],
                                                                      message: str):
    native = maxwell_matrix(list(IDS), [[value * UNIT for value in row] for row in SYMMETRIC])
    with pytest.raises(ValueError, match=message):
        transformed_capacitance_matrix(native, transformations)


def test_aggregation_needs_a_symmetric_matrix():
    # It sums each coupling once per pair: of an asymmetric matrix, it would drop one direction
    native = maxwell_matrix(['A', 'B'], [[3 * UNIT, -1 * UNIT], [-2 * UNIT, 4 * UNIT]])
    with pytest.raises(ValueError, match='needs a symmetric matrix'):
        transformed_capacitance_matrix(native, [aggregation(['A', 'B'], ['A', 'B'],
                                                            lambda i: False, lambda i, j: False)])


def test_aggregation_rejects_another_transformation():
    with pytest.raises(ValueError, match='expected an aggregation, not the capacitance transformation 1'):
        aggregated_capacitance_matrix(symmetric(), symmetrization())


def test_saved_matrix_must_be_exactly_what_its_transformations_give():
    native = maxwell_matrix(list(IDS), [[value * 1e-15 for value in row] for row in SYMMETRIC])
    transformed = netlist_matrix(native, grouped(['n', 'm', 'n', 'g']))
    validate_transformed_capacitance_matrix(native, transformed)
    # One unit in the last place is a value that the transformations do not give
    row = transformed.matrix.rows[0]
    row.values[1] = math.nextafter(row.values[1], 0.0)
    with pytest.raises(ValueError, match='differs from what its transformations give'):
        validate_transformed_capacitance_matrix(native, transformed)
