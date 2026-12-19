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

import copy
from dataclasses import dataclass
import math
from typing import *

if TYPE_CHECKING:
    from kpex_protobuf.kpex.result.capacitance_matrix_pb2 import MaxwellCapacitanceMatrix


@dataclass
class CapacitanceMatrix:
    conductor_names: List[str]  # NOTE FasterCap generates [g_1, g_2, ...]
    rows: List[List[float]]     # NOTE: in µm

    def __getitem__(self, key):
        return self.rows.__getitem__(key)

    def __setitem__(self, key, value):
        self.rows.__setitem__(key, value)

    @property
    def dimension(self):
        return len(self.conductor_names)

    @classmethod
    def parse_csv(cls, path: str, separator: str = ';'):
        with open(path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            if len(lines) < 2:
                raise Exception(f"Capacitance Matrix CSV must at least have 2 lines: "
                                f"{path}")
            conductor_names = [cell.strip() for cell in lines[0].split(sep=separator)]
            rows = []
            for line in lines[1:]:
                row = [float(cell.strip()) for cell in line.split(sep=separator)]
                rows.append(row)
            return CapacitanceMatrix(conductor_names=conductor_names,
                                     rows=rows)

    def write_csv(self, output_path: str, separator: str = ';'):
        with open(output_path, 'w', encoding='utf-8') as f:
            header_line = separator.join(self.conductor_names)
            f.write(header_line)
            f.write('\n')

            for row in self.rows:
                cells = ['%.12g' % cell for cell in row]
                row_line = separator.join(cells)
                f.write(row_line)
                f.write('\n')

    def averaged_off_diagonals(self) -> CapacitanceMatrix:
        c = copy.deepcopy(self)
        for i in range(len(self.rows)):
            for j in range(len(self.conductor_names)):
                if j <= i:
                    continue
                v1 = self[i][j]
                v2 = self[j][i]
                avg = (v1 + v2) / 2
                # print(f"i={i} j={j}, avg({v1}, {v2}) == {avg}")
                c[i][j] = avg
                c[j][i] = avg
        return c


def symmetrized_capacitance_matrix(matrix: MaxwellCapacitanceMatrix) -> CapacitanceMatrix:
    """
    The capacitances of the netlist of a field-solver matrix of all conductors: (C + Cᵀ) / 2,
    the mean of each mutual coefficient and its reciprocal, by conductor ID.
    A derivation of the netlist, not a solver result: the matrix keeps the directed values.
    """
    return symmetrize(charge_row_matrix(matrix))


def charge_row_matrix(matrix: MaxwellCapacitanceMatrix) -> CapacitanceMatrix:
    """
    :return: the field-solver matrix of all conductors in charge rows (Q = C V), by conductor ID
    """
    from .capacitance_evaluation import charge_rows, validate_matrix_metadata
    validate_matrix_metadata(matrix)
    if matrix.conductor_selection != matrix.ALL_CONDUCTORS:
        raise ValueError('A netlist needs the matrix of all conductors, not a grounded selection')
    return CapacitanceMatrix(conductor_names=list(matrix.conductor_ids), rows=charge_rows(matrix).tolist())


def symmetrize(matrix: CapacitanceMatrix) -> CapacitanceMatrix:
    """
    (C + Cᵀ) / 2, in place, each pair once, as a large matrix fills much of the memory

    :return: the matrix
    """
    rows = matrix.rows
    for i, row in enumerate(rows):
        for j in range(i + 1, len(rows)):
            row[j] = rows[j][i] = _mean(row[j], rows[j][i])
    return matrix


def _mean(a: float, b: float) -> float:
    """
    :return: (a + b) / 2, also where the sum of finite a and b exceeds the range of a double
    """
    mean = (a + b) / 2
    # NOTE: halving first would round subnormal values differently
    return mean if math.isfinite(mean) else a / 2 + b / 2


def _netlist_capacitances(matrix: CapacitanceMatrix, reference_index: int) -> Iterator[Tuple[int, int, int, float]]:
    """Yield the matrix cell (i, j), second terminal index and nonzero capacitance in farads.

    The first terminal is conductor i. Keep the cell for device names and diagnostics,
    including the diagonal contribution to the reference. Pass signed values through
    so the netlist writer can report negative terms without altering the solver data.
    """
    # https://www.fastfieldsolvers.com/Papers/The_Maxwell_Capacitance_Matrix_WP110301_R03.pdf
    axes = range(matrix.dimension)
    for i in axes:
        row = matrix[i]
        # The diagonal includes all mutual terms. Preserve the subtraction order
        # even when the small remainder to infinity nearly cancels.
        remainder = row[i]
        for j in axes:
            coefficient = row[j]
            if i == j or coefficient == 0.0:
                continue
            mutual = -coefficient
            remainder -= mutual
            if j > i:
                yield i, j, j, mutual
        if i != reference_index and remainder != 0.0:
            yield i, i, reference_index, remainder


def aggregate_capacitance_matrix(matrix: CapacitanceMatrix,
                                 nets_of_parts: List[str],
                                 omit_reference: Callable[[int], bool],
                                 omit_pair: Callable[[int, int], bool]) -> CapacitanceMatrix:
    """Sum charge groups and filter mutual/reference terms before netlist output."""
    count = len(nets_of_parts)
    if len(matrix.rows) != count or any(len(row) != count for row in matrix.rows):
        raise ValueError('Capacitance matrix dimensions do not match its charge groups')
    names = list(dict.fromkeys(nets_of_parts))
    indexes = {name: index for index, name in enumerate(names)}
    rows = [[0.0] * len(names) for _ in names]
    for i, name in enumerate(nets_of_parts):
        net_i = indexes[name]
        if not omit_reference(i):
            rows[net_i][net_i] += sum(matrix[i])
        for j in range(i + 1, count):
            net_j = indexes[nets_of_parts[j]]
            if net_i != net_j and not omit_pair(i, j):
                value = matrix[i][j]
                rows[net_i][net_j] += value
                rows[net_j][net_i] += value
                rows[net_i][net_i] -= value
                rows[net_j][net_j] -= value
    return CapacitanceMatrix(conductor_names=names, rows=rows)
