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

"""Installed KQCircuits backend: real serial execution and independent circuit checks."""

import json
import math
from pathlib import Path
import shutil
from typing import Any, Callable, Dict

import numpy as np
import pytest

from kpex.common.artifacts import read_message
from kpex.calibration.collect import collect_calibration
from kpex.calibration.patterns import read_patterns
from kpex.calibration.prepare import prepare_calibration
from kpex.calibration.solve import solve_calibration
from kpex.common.capacitance_evaluation import charge_rows, grounded_principal_submatrix
from kpex.tech_info import TechInfo
from kpex_protobuf.kpex.calibration.solving_pb2 import CalibrationCollection
from kpex_protobuf.kpex.result.capacitance_matrix_pb2 import CapacitanceDerivation as Derivation, ElectrostaticBoundaryConditions as Boundary
from tests.common.ngspice import ngspice_port_admittance, requires_ngspice
from tests.common.xyce import xyce_port_admittance, requires_xyce
from tests.common.vacask import vacask_port_admittance, requires_vacask


@pytest.mark.slow
@pytest.mark.skipif(shutil.which('ElmerSolver') is None, reason='KQCircuits is not installed')
def test_kqcircuits_executes_and_recollects(tmp_path: Path, tech_info: TechInfo, pattern_data: Dict[str, Any]):
    pytest.importorskip('klayout_pex_plugins.kqcircuits.field_solver',
                        reason='KQCircuits field-solver plugin is not installed')
    # One physical solve exercises actual mesh/deck/runner/collector integration.
    # Malformed evidence and parameter combinations belong in inexpensive unit tests.
    pattern_data['patterns'] = pattern_data['patterns'][:1]
    path = tmp_path / 'patterns.pb.json'
    path.write_text(json.dumps(pattern_data), encoding='utf-8')
    prepared = prepare_calibration(tech_info, read_patterns(path), tmp_path / 'patterns')
    result = solve_calibration(prepared.manifest_path, tmp_path / 'kqcircuits run', solver_name='kqcircuits')
    data = read_message(result.collection_path, CalibrationCollection())
    assert result.successful_cases == 1, data
    record = data.cases[0]
    assert record.primary_derivation == Derivation.DISCRETE_REACTION
    assert {item.derivation for item in record.evaluations} == {Derivation.DISCRETE_REACTION}
    for evaluation in record.evaluations:
        assert evaluation.native_matrix.boundary_conditions.outer_boundary == Boundary.ZERO_NORMAL_FLUX
        values = charge_rows(evaluation.measured_matrix)
        assert np.isfinite(values).all() and np.all(np.diag(values) > 0)
        assert values[0, 1] < 0 and values[1, 0] < 0
    assert "cannot qualify" in record.diagnostics[0]
    again = collect_calibration(result.manifest_path, tmp_path / 'offline collection')
    assert read_message(again.manifest_path, CalibrationCollection()) == data


@pytest.mark.slow
@pytest.mark.parametrize('simulator', [pytest.param(ngspice_port_admittance, marks=requires_ngspice, id='ngspice'),
                                     pytest.param(xyce_port_admittance, marks=requires_xyce, id='Xyce'),
                                     pytest.param(vacask_port_admittance, marks=requires_vacask, id='VACASK')])
def test_kqcircuits_units_and_grounding_match_independent_circuit(tmp_path: Path, simulator: Callable):
    module = pytest.importorskip('klayout_pex_plugins.kqcircuits.results', reason='KQCircuits result reader is not installed')
    # Independently specified circuit: C_AB=2 fF, C_A,ground=1 fF,
    # C_B,ground=3 fF. Conversion must sum the lumped pair coefficients on the diagonal.
    path = tmp_path / 'capacitance.dat'
    path.write_text('0 2e-15 1e-15\n2e-15 0 3e-15\n1e-15 3e-15 0\n', encoding='utf-8')
    native = module.read_matrix(path, {1: 'A', 2: 'B', 3: 'subs'}, ['A', 'B', 'subs'])
    measured = grounded_principal_submatrix(native, ['A', 'B'], ['subs'])
    netlist = tmp_path / 'reference.spice'
    netlist.write_text('.subckt dut A B\nCab A B 2f\nCas A 0 1f\nCbs B 0 3f\n.ends\n', encoding='utf-8')
    frequencies, actual = simulator(str(netlist), 'dut', ['A', 'B'], (3, 10), str(tmp_path))
    expected = (1j * math.tau * frequencies)[:, None, None] * charge_rows(measured)
    # Absolute budget covers only simulator output precision, far below the
    # smallest response. Default absolute tolerances would hide wrong fF values.
    np.testing.assert_allclose(actual, expected, rtol=5e-6, atol=1e-20)


@pytest.mark.slow
@pytest.mark.skipif(shutil.which('ElmerSolver') is None, reason='ElmerSolver is not installed')
def test_kqcircuits_refinement_study_retains_all_axes(tmp_path: Path, tech_info: TechInfo, pattern_data: Dict[str, Any]):
    options_module = pytest.importorskip('klayout_pex_plugins.kqcircuits.options')
    from tests.common.fem_calibration import fem_refinement_study
    from kpex_protobuf.kpex.calibration.qualification_pb2 import CalibrationQualificationStatus as Status
    report = fem_refinement_study(tmp_path, tech_info, pattern_data, 'kqcircuits',
                                  options_module.KQCircuitsSolveOptions(mesh_scale=0.5))
    actual = report.cases[0]
    assert actual.primary_derivation == Derivation.DISCRETE_REACTION
    assert actual.status != Status.STABILIZED
    assert any('independent surface-charge' in item for item in actual.diagnostics), actual
    assert len(actual.refinements) == 3
    for refinement in actual.refinements:
        assert len(refinement.levels) == 3
        assert len(refinement.changes) == 2, refinement
        assert not any('changed' in item or 'controls' in item for item in refinement.diagnostics), refinement
