#
# --------------------------------------------------------------------------------
# SPDX-FileCopyrightText: 2024-2025 Martin Jan Köhler and Harald Pretl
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

import allure
import math
import os
from pathlib import Path
import tempfile
from typing import *
import unittest

from kpex.common.capacitance_matrix import CapacitanceMatrix, _netlist_capacitances, symmetrized_capacitance_matrix
from tests.common.cli_runner import run_python_script
from tests.common.native_matrix import maxwell_matrix
from kpex_protobuf.kpex.result.capacitance_matrix_pb2 import MaxwellCapacitanceMatrix as Matrix


@allure.parent_suite("Unit Tests")
@allure.tag("Capacitance", "FasterCap")
class Test(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.output_path = Path(directory.name) / 'matrix.csv'

    @property
    def klayout_testdata_dir(self) -> str:
        return os.path.realpath(os.path.join(__file__, '..', '..', '..',
                                             'testdata', 'fastercap'))
    
    def test_parse_csv(self):
        csv_path = os.path.join(self.klayout_testdata_dir, 'nmos_diode2_FasterCap_Result_Matrix.csv')
        parsed_matrix = CapacitanceMatrix.parse_csv(path=csv_path, separator=';')
        self.assertEqual(3, len(parsed_matrix.rows))
        self.assertEqual(3, len(parsed_matrix.rows[0]))
        self.assertEqual(3, len(parsed_matrix.rows[1]))
        self.assertEqual(3, len(parsed_matrix.rows[2]))
        self.assertEqual(
            ['g1_VSUBS', 'g1_VDD', 'g1_VSS'],
            parsed_matrix.conductor_names
        )

    def test_write_csv(self):
        csv_path = os.path.join(self.klayout_testdata_dir, 'nmos_diode2_FasterCap_Result_Matrix.csv')
        parsed_matrix = CapacitanceMatrix.parse_csv(path=csv_path, separator=';')
        out_path = str(self.output_path)
        parsed_matrix.write_csv(output_path=out_path, separator=';')
        parsed_matrix2 = CapacitanceMatrix.parse_csv(path=out_path, separator=';')
        self.assertEqual(parsed_matrix, parsed_matrix2)

    def test_averaged_off_diagonals(self):
        matrix = CapacitanceMatrix(
            conductor_names=['A', 'B', 'C'],
            rows=[[10.0, -2.0, -4.0], [-6.0, 20.0, -8.0], [-10.0, -12.0, 30.0]])

        averaged = matrix.averaged_off_diagonals()

        self.assertEqual(['A', 'B', 'C'], averaged.conductor_names)
        self.assertEqual([[10.0, -4.0, -7.0], [-4.0, 20.0, -10.0], [-7.0, -10.0, 30.0]],
                         averaged.rows)
        self.assertEqual([[10.0, -2.0, -4.0], [-6.0, 20.0, -8.0], [-10.0, -12.0, 30.0]],
                         matrix.rows)
        self.assertEqual(averaged, averaged.averaged_off_diagonals())

    def test_averaging_returns_independent_data(self):
        matrix = CapacitanceMatrix(['A', 'B'], [[2.0, -1.0], [-1.0, 3.0]])
        averaged = matrix.averaged_off_diagonals()
        averaged[0][0] = 99.0
        averaged[1] = [0.0, 0.0]
        averaged.conductor_names[0] = 'changed'
        self.assertEqual(CapacitanceMatrix(['A', 'B'], [[2.0, -1.0], [-1.0, 3.0]]), matrix)

    def test_averaging_empty_and_single_conductor_matrices(self):
        for matrix in (CapacitanceMatrix([], []), CapacitanceMatrix(['A'], [[1.25e-15]])):
            with self.subTest(matrix=matrix):
                self.assertEqual(matrix, matrix.averaged_off_diagonals())
                self.assertEqual(len(matrix.rows), matrix.dimension)

    def test_parse_csv_reads_values_with_whitespace_and_exponents(self):
        for separator in (';', ',', '\t'):
            with self.subTest(separator=separator):
                self.output_path.write_text(
                    f' A {separator} B \n 1.5e-15 {separator} -2E-16 \n'
                    f' -3e-16 {separator} 4.0e-15 \n', encoding='utf-8')
                matrix = CapacitanceMatrix.parse_csv(str(self.output_path), separator=separator)
                self.assertEqual(CapacitanceMatrix(['A', 'B'],
                                                 [[1.5e-15, -2e-16], [-3e-16, 4e-15]]), matrix)

    def test_parse_csv_requires_a_header_and_data(self):
        for contents in ('', 'A;B\n'):
            with self.subTest(contents=contents):
                self.output_path.write_text(contents, encoding='utf-8')
                with self.assertRaisesRegex(Exception, 'must at least have 2 lines'):
                    CapacitanceMatrix.parse_csv(str(self.output_path))

    def test_parse_csv_rejects_non_numeric_cells(self):
        self.output_path.write_text('A;B\n1.0;invalid\n', encoding='utf-8')
        with self.assertRaises(ValueError):
            CapacitanceMatrix.parse_csv(str(self.output_path))

    def test_write_csv_uses_the_requested_separator_and_precision(self):
        matrix = CapacitanceMatrix(['A', 'B'], [[1.23456789012345, -2e-16], [-3e-16, 4e-15]])
        matrix.write_csv(str(self.output_path), separator=',')
        self.assertEqual('A,B\n1.23456789012,-2e-16\n-3e-16,4e-15\n',
                         self.output_path.read_text(encoding='utf-8'))


@allure.parent_suite("Unit Tests")
@allure.tag("Capacitance", "FasterCap")
class SymmetrizedTest(unittest.TestCase):
    ROWS = [[10.0, -2.0, -4.0], [-6.0, 20.0, -8.0], [-10.0, -12.0, 30.0]]

    def test_mutual_coefficients_are_the_mean_of_both_directions(self):
        symmetric = symmetrized_capacitance_matrix(maxwell_matrix(['A', 'B', 'C'], self.ROWS))
        self.assertEqual(CapacitanceMatrix(['A', 'B', 'C'],
                                           [[10.0, -4.0, -7.0], [-4.0, 20.0, -10.0], [-7.0, -10.0, 30.0]]),
                         symmetric)

    def test_index_convention_does_not_change_the_netlist_capacitances(self):
        # (C + Cᵀ) / 2 is invariant under transposition, so either convention of the same rows gives one netlist
        self.assertEqual(symmetrized_capacitance_matrix(maxwell_matrix(['A', 'B', 'C'], self.ROWS,
                                                                       Matrix.CHARGE_ROWS)),
                         symmetrized_capacitance_matrix(maxwell_matrix(['A', 'B', 'C'], self.ROWS,
                                                                       Matrix.EXCITATION_ROWS)))

    def test_values_equal_the_averaged_csv_of_the_native_rows(self):
        # The averaged CSV of an extraction has these values, which must not change in their last bit
        rows = [[1.2345678901234567e-15, -1.1e-16, -3.3333333333333333e-16],
                [-1.3e-16, 7.1e-16, -2e-17],
                [-2.9e-16, -7e-17, math.nextafter(9e-16, 1.0)]]
        symmetric = symmetrized_capacitance_matrix(maxwell_matrix(['A', 'B', 'C'], rows))
        self.assertEqual(CapacitanceMatrix(['A', 'B', 'C'], rows).averaged_off_diagonals().rows, symmetric.rows)

    def test_single_conductor_and_conductor_order_are_kept(self):
        self.assertEqual(CapacitanceMatrix(['Z'], [[1.25e-15]]),
                         symmetrized_capacitance_matrix(maxwell_matrix(['Z'], [[1.25e-15]])))
        self.assertEqual(['C', 'A', 'B'],
                         symmetrized_capacitance_matrix(maxwell_matrix(['C', 'A', 'B'], self.ROWS)).conductor_names)

    def test_invalid_or_selected_matrix_is_rejected(self):
        cases = {
            'nonfinite': maxwell_matrix(['A', 'B'], [[1.0, math.nan], [-1.0, 1.0]]),
            'nonsquare': maxwell_matrix(['A', 'B'], [[1.0, -1.0], [-1.0]]),
            'unit': maxwell_matrix(['A'], [[1.0]]),
            'convention': maxwell_matrix(['A'], [[1.0]], Matrix.INDEX_CONVENTION_UNSPECIFIED),
            'selection': maxwell_matrix(['A'], [[1.0]]),
        }
        cases['unit'].unit = Matrix.UNIT_UNSPECIFIED
        # A grounded principal submatrix lacks the coupling to the grounded conductors
        cases['selection'].conductor_selection = Matrix.GROUNDED_PRINCIPAL_SUBMATRIX
        cases['selection'].grounded_conductor_ids.append('G')
        for name, matrix in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                symmetrized_capacitance_matrix(matrix)

    def test_netlist_branches_follow_conductor_identity_and_reference(self):
        # Each unit is exactly representable. Independent branches AB=2, AG=3, BG=1
        # and remainders A=4, B=5, G=6 determine the diagonal and the expected totals.
        unit = 2.0 ** -50
        rows = [[9, -2, -3], [-2, 8, -1], [-3, -1, 10]]
        for order, names in [([0, 1, 2], ['A', 'B', 'G']), ([2, 0, 1], ['ref', 'a', 'b'])]:
            native = maxwell_matrix(names, [[rows[i][j] * unit for j in order] for i in order])
            original = native.SerializeToString()
            matrix = symmetrized_capacitance_matrix(native)
            for reference, expected in [(2, {(0, 1): 2, (0, 2): 7, (1, 2): 6}),
                                        (0, {(0, 1): 7, (0, 2): 9, (1, 2): 1})]:
                totals = {}
                for i, _, other, value in _netlist_capacitances(matrix, order.index(reference)):
                    pair = tuple(sorted((order[i], order[other])))
                    totals[pair] = totals.get(pair, 0.0) + value
                self.assertEqual({pair: n * unit for pair, n in expected.items()}, totals)
            self.assertEqual(original, native.SerializeToString())

    def test_netlist_cells_preserve_signed_remainders_and_order(self):
        # Keep distinct cell indices when a mutual and a remainder share endpoints.
        matrix = CapacitanceMatrix(['A', 'G', 'B'], [[2, -3, 0], [-3, 6, 1], [0, 1, 1]])
        self.assertEqual([(0, 1, 1, 3), (0, 0, 1, -1), (1, 2, 2, -1), (2, 2, 1, 2)],
                         list(_netlist_capacitances(matrix, 1)))
        for empty in (CapacitanceMatrix([], []), CapacitanceMatrix(['G'], [[4]]),
                      CapacitanceMatrix(['G', 'A'], [[1, -0.0], [-0.0, 0.0]])):
            self.assertEqual([], list(_netlist_capacitances(empty, 0)))

    def test_reference_remainder_keeps_subtraction_order(self):
        # The smaller mutual term would vanish if added to the larger one first.
        large, small = 2.0 ** -50, 2.0 ** -104
        matrix = CapacitanceMatrix(['A', 'B', 'G'], [[large + 4 * small, -large, -small],
                                                     [-large, large, 0.0], [-small, 0.0, small]])
        self.assertEqual([(0, 1, 1, large), (0, 2, 2, small), (0, 0, 2, 3 * small)],
                         list(_netlist_capacitances(matrix, 2)))

    def test_netlist_capacitances_without_klayout(self):
        check = run_python_script("""
import sys
sys.modules['klayout'] = None
from kpex.common.capacitance_matrix import CapacitanceMatrix, _netlist_capacitances
matrix = CapacitanceMatrix(['A', 'G'], [[5, -2], [-2, 3]])
assert list(_netlist_capacitances(matrix, 1)) == [(0, 1, 1, 2), (0, 0, 1, 3)]
""")
        self.assertEqual(0, check.returncode, check.stderr)
