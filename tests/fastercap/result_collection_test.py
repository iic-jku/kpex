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

"""The FasterCap matrix of extraction and calibration: label mapping, metadata and sources."""

import json
import math
from pathlib import Path
from typing import List

import allure
import pytest

from kpex.common.capacitance_evaluation import grounded_principal_submatrix, validate_matrix_metadata
from kpex.common.capacitance_matrix import CapacitanceMatrix
from kpex.fastercap.fastercap_error import FasterCapError
from kpex.fastercap.result_collection import (
    collect_native_fastercap_matrix, native_fastercap_matrix,
)
from kpex_protobuf.kpex.result.capacitance_matrix_pb2 import (
    ElectrostaticBoundaryConditions as Boundary, MaxwellCapacitanceMatrix as Matrix,
)
from tests.common.fastercap_report import numerical_report

pytestmark = allure.parent_suite('Unit Tests')

LOG = 'Capacitance matrix is:\nDimension 2 x 2\ng1_A 9e-9 -2e-9\ng2_B -3e-9 8e-9\n'


def write_log(tmp_path: Path, text: str = LOG) -> Path:
    path = tmp_path / 'solver.log'
    path.write_text(text, encoding='utf-8')
    return path


def write_report(tmp_path: Path, names: List[str], rows: List[List[float]]) -> Path:
    path = tmp_path / 'report.json'
    path.write_text(json.dumps(numerical_report(names, rows)), encoding='utf-8')
    return path


def test_native_matrix_keeps_values_signs_and_order_with_explicit_metadata():
    # Asymmetric coefficients and a signed zero are evidence: the netlist derives from them, collection doesn't
    rows = [[2e-15, -0.25e-15], [-0.5e-15, -0.0]]
    matrix = native_fastercap_matrix(CapacitanceMatrix(['g2_B', 'g1_A#x0_met1'], rows), {'A#x0_met1', 'B'})
    assert list(matrix.conductor_ids) == ['B', 'A#x0_met1']
    assert list(matrix.native_labels) == ['g2_B', 'g1_A#x0_met1']
    assert [list(row.values) for row in matrix.rows] == rows
    assert math.copysign(1.0, matrix.rows[1].values[1]) == -1.0
    assert matrix.unit == Matrix.FARAD
    assert matrix.source_value_scale_to_farads == 1e-6
    assert matrix.conductor_selection == Matrix.ALL_CONDUCTORS
    assert not matrix.grounded_conductor_ids
    assert matrix.index_convention == Matrix.EXCITATION_ROWS
    assert matrix.boundary_conditions.outer_boundary == Boundary.OPEN_DOMAIN
    assert matrix.reference_potential_v == 0.0
    validate_matrix_metadata(matrix)


@pytest.mark.parametrize('label,conductor_id', [
    ('g1_A', 'A'),
    # Conductor names of SceneCapacitanceMap contain '_' and '#', and may look like a label themselves
    ('g12_net_a#x0_met1', 'net_a#x0_met1'),
    ('g1_g2_B', 'g2_B'),
])
def test_label_names_the_conductor_after_its_group(label: str, conductor_id: str):
    matrix = native_fastercap_matrix(CapacitanceMatrix([label], [[1e-15]]), {conductor_id})
    assert list(matrix.conductor_ids) == [conductor_id]


@pytest.mark.parametrize('label', ['A', 'gx_A', 'g1A', 'g1_', 'G1_A', '_A', 'g_A'])
def test_label_without_group_prefix_or_name_is_rejected(label: str):
    with pytest.raises(FasterCapError, match='Cannot map native conductor label'):
        native_fastercap_matrix(CapacitanceMatrix([label], [[1e-15]]), {'A', ''})


def test_two_labels_of_one_conductor_are_rejected():
    # Two groups of one name would merge their charges silently in the netlist
    with pytest.raises(FasterCapError, match='repeats a conductor'):
        native_fastercap_matrix(CapacitanceMatrix(['g1_A', 'g2_A'], [[2e-15, -1e-15], [-1e-15, 2e-15]]), {'A'})


def test_conductor_outside_the_solver_input_is_rejected():
    with pytest.raises(FasterCapError, match=r"\['Z'\]"):
        native_fastercap_matrix(CapacitanceMatrix(['g1_A', 'g2_Z'], [[2e-15, -1e-15], [-1e-15, 2e-15]]), {'A'})


def test_native_collection_rejects_repeated_input_conductor(tmp_path: Path):
    # A two-axis matrix cannot represent a requested third axis, even one with the same name.
    with pytest.raises(FasterCapError, match='repeats a conductor'):
        collect_native_fastercap_matrix(write_log(tmp_path, LOG), ['B', 'A', 'B'])


def test_report_and_console_give_the_same_native_matrix(tmp_path: Path):
    log = write_log(tmp_path)
    report = write_report(tmp_path, ['g1_A', 'g2_B'], [[9e-9, -2e-9], [-3e-9, 8e-9]])
    from_log = collect_native_fastercap_matrix(log, {'A', 'B'})
    from_report = collect_native_fastercap_matrix(log, {'A', 'B'}, numerical_report=report,
                                                  expected_input='geometry.lst', expected_version='6.3.0')
    assert from_log == from_report
    assert [list(row.values) for row in from_report.rows] == [[9e-15, -2e-15], [-3e-15, 8e-15]]


def test_requested_report_is_not_replaced_by_the_console_matrix(tmp_path: Path):
    log = write_log(tmp_path)
    with pytest.raises(FasterCapError, match='numerical report'):
        collect_native_fastercap_matrix(log, {'A', 'B'}, numerical_report=tmp_path / 'missing.json')


@pytest.mark.parametrize('source', ['console', 'report'])
def test_conductor_of_the_solver_input_missing_from_the_matrix_is_rejected(source: str, tmp_path: Path):
    # The netlist would have no capacitance of the missing conductor B, without any error
    log = write_log(tmp_path, 'Capacitance matrix is:\nDimension 2 x 2\ng1_REF 3e-9 -1e-9\ng2_A -1e-9 2e-9\n')
    report = write_report(tmp_path, ['g1_REF', 'g2_A'], [[3e-9, -1e-9], [-1e-9, 2e-9]]) \
        if source == 'report' else None
    with pytest.raises(FasterCapError, match=r"lacks conductors of the solver input: \['B'\]"):
        collect_native_fastercap_matrix(log, ['REF', 'A', 'B'], numerical_report=report,
                                        expected_input='geometry.lst', expected_version='6.3.0')


def test_calibration_collects_its_measured_signals_of_exactly_the_prepared_conductors(tmp_path: Path):
    log = write_log(tmp_path, 'Capacitance matrix is:\nDimension 2 x 2\ng1_A 9e-9 -2e-9\ng2_G -3e-9 8e-9\n')
    with pytest.raises(FasterCapError, match=r"lacks conductors of the solver input: \['B'\]"):
        collect_native_fastercap_matrix(log, ['A', 'B', 'G'])
    native = collect_native_fastercap_matrix(log, ['A', 'G'])
    measured = grounded_principal_submatrix(native, ['A'], ['G'])
    assert list(native.conductor_ids) == ['A', 'G']
    assert [list(row.values) for row in measured.rows] == [[9e-15]]


@pytest.mark.parametrize('signals,ground', [([], 'B'), (['A'], ''), (['A'], 'A'), (['A', 'A'], 'B')])
def test_measurement_requires_distinct_signals_and_ground(tmp_path: Path, signals: List[str], ground: str):
    native = collect_native_fastercap_matrix(write_log(tmp_path), ['A', 'B'])
    with pytest.raises(ValueError, match='distinct nonempty identities'):
        grounded_principal_submatrix(native, signals, [ground])
