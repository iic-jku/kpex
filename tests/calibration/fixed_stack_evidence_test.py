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

"""Verify retained matched-domain evidence without any native solve."""

import json
from pathlib import Path
from typing import Dict, List

import pytest

from kpex.calibration.artifacts import read_message, sha256_file
from kpex_protobuf.kpex.calibration.solving_pb2 import CalibrationCaseResult
from kpex_protobuf.kpex.result.capacitance_matrix_pb2 import CapacitanceDerivation as Derivation
from tests.common.numeric_assertions import approx

ROOT = Path(__file__).resolve().parents[2] / 'examples/calibration/sky130-overlap'
EVIDENCE = ROOT / 'evidence/fixed-stack-comparison'


def test_matched_comparison_checksums_cover_all_retained_evidence():
    listed = set()
    for line in (EVIDENCE / 'SHA256SUMS').read_text(encoding='utf-8').splitlines():
        digest, relative = line.split('  ', 1)
        assert relative not in listed
        listed.add(relative)
        assert sha256_file(EVIDENCE / relative) == digest, relative
    assert listed == {p.relative_to(EVIDENCE).as_posix() for p in EVIDENCE.rglob('*')
                      if p.is_file() and p.name != 'SHA256SUMS'}
    assert 'Number of panels after refinement: 129190' in (
        EVIDENCE / 'fastercap-refined/solver.log').read_text(encoding='utf-8')
    assert not (EVIDENCE / 'fastercap-refined/numerical-report.json').read_bytes()


def test_matched_comparison_table_and_remaining_solver_sensitivity():
    pytest.importorskip('klayout_pex_plugins.palace.options')
    rows = {}
    for line in (ROOT / 'fixed-stack-comparison.md').read_text(encoding='utf-8').splitlines():
        if line.startswith(('| palace-', '| fastercap-')):
            cells = [part.strip() for part in line.strip('|').split('|')]
            rows[cells[0]] = cells[1:]
    matrices: Dict[str, List[List[float]]] = {}
    pairs = ((1, 2), (2, 1), (1, 0), (0, 1), (2, 0), (0, 2))
    for stage in ('coarse', 'medium', 'fine'):
        result = read_message(EVIDENCE / f'palace-{stage}/result.pb.json', CalibrationCaseResult())
        for evaluation in result.evaluations:
            method = {Derivation.FIELD_ENERGY: 'energy', Derivation.SURFACE_CHARGE: 'charge'}[evaluation.derivation]
            matrix = evaluation.native_matrix
            assert list(matrix.conductor_ids) == ['subs', 'A', 'B']
            name = f'palace-{stage} {method}'
            matrices[name] = [list(row.values) for row in matrix.rows]
            # The report deliberately prints six decimal aF, not extra numerical precision.
            assert rows[name] == [f'{-matrices[name][i][j] / 1e-18:.6f}' for i, j in pairs]
    for stage, panels in [('coarse', 18341), ('fine', 18606), ('intermediate', 32847), ('final', 59727)]:
        # Third-party FasterCap JSON uses geometry coordinates in micrometres;
        # the numerical matrix must be scaled to SI by 1e-6 for this input deck.
        data = json.loads((EVIDENCE / f'fastercap-{stage}/numerical-report.json').read_text(encoding='utf-8'))
        iteration = data['iterations'][-1]
        assert iteration['panels'] == panels and iteration['solve_status']['exit_code'] == 0
        assert iteration['matrix']['row_conductors'] == ['g1_subs', 'g2_A', 'g3_B', 'g4_enclosure']
        matrix = [[value * 1e-6 for value in row] for row in iteration['matrix']['real']]
        matrices[f'fastercap-{stage}'] = matrix
        assert rows[f'fastercap-{stage} ({panels} panels)'] == [f'{-matrix[i][j] / 1e-18:.6f}' for i, j in pairs]
    energy, charge = (matrices[f'palace-fine {method}'] for method in ('energy', 'charge'))
    difference = max(abs(energy[i][j] - charge[i][j]) for i in range(3) for j in range(3))
    assert f'{difference / 1e-18:.6f}' == '63.419821'
    previous, final = matrices['fastercap-intermediate'], matrices['fastercap-final']
    assert [f'{abs(final[i][j] - previous[i][j]) / 1e-18:.6f}' for i, j in pairs[:2]] == [
        '43.397727', '50.250790']
    # The enclosure is grounded by selecting the principal block, never by
    # forcing reciprocity or adjusting the nonzero row-sum residuals.
    assert [f'{sum(row) / 1e-18:.6f}' for row in final[:3]] == ['101.236445', '7.150659', '-10.900508']
    assert energy[1][2] == approx(energy[2][1])
    assert charge[1][2] != charge[2][1]
