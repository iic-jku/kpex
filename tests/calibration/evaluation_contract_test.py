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

"""Physical boundaries and independent derivations remain explicit evidence."""

import math
from types import SimpleNamespace
import pytest

from kpex.common.capacitance_evaluation import select_evaluation, validate_evaluation
from kpex.calibration.qualification import _diagnose, _physical
from kpex.calibration.fit_evidence import recent_couplings
from kpex_protobuf.kpex.result.capacitance_matrix_pb2 import (
    MaxwellCapacitanceMatrix as Matrix, CapacitanceDerivation as Derivation,
    ElectrostaticBoundaryConditions as Boundary,
)
from kpex_protobuf.kpex.result.solver_run_pb2 import SolverRunCaseResult
from kpex_protobuf.kpex.calibration.qualification_pb2 import (
    CalibrationMatrixDiagnostics as Diagnostics, CalibrationQualificationTolerance as Tolerance,
    CalibrationRefinementResult, CalibrationRefinementAxis as Axis,
)
from kpex_protobuf.kpex.pex25d.pex25d_units_pb2 import Units
from tests.common.capacitance_evaluation import evaluation


@pytest.mark.parametrize('boundary', [Boundary.OPEN_DOMAIN, Boundary.GROUND, Boundary.ZERO_NORMAL_FLUX])
@pytest.mark.parametrize('method', [Derivation.SURFACE_CHARGE, Derivation.FIELD_ENERGY, Derivation.DISCRETE_REACTION])
def test_boundaries_and_derivations_are_separate_from_grounded_selection(boundary: int, method: int):
    result = evaluation(method, boundary)
    validate_evaluation(result)
    for matrix in (result.native_matrix, result.measured_matrix):
        report = _diagnose(matrix, Tolerance(absolute_floor_f=1e-20), method)
        assert not report.violations
        assert report.boundary_conditions.outer_boundary == boundary
        assert report.HasField('maximum_reciprocity_error_f') == (method != Derivation.FIELD_ENERGY)
        expected = Diagnostics.SYMMETRIC_BY_CONSTRUCTION if method == Derivation.FIELD_ENERGY else Diagnostics.DIRECTED_ENTRIES
        assert report.reciprocity_assessment == expected


@pytest.mark.parametrize('method', [0, 999])
def test_unknown_derivation_is_not_silently_selected(method: int):
    with pytest.raises(ValueError, match='absent or unsupported'):
        select_evaluation([evaluation()], method)


def test_primary_selection_and_duplicate_derivations():
    charge, energy = evaluation(), evaluation(Derivation.FIELD_ENERGY)
    assert select_evaluation([charge, energy], Derivation.FIELD_ENERGY) is energy
    with pytest.raises(ValueError, match='unique'):
        select_evaluation([charge, charge], Derivation.SURFACE_CHARGE)
    with pytest.raises(ValueError, match='absent'):
        select_evaluation([charge], Derivation.FIELD_ENERGY)


@pytest.mark.parametrize('mutation', ['selection', 'boundary', 'ground', 'matrix', 'nan', 'units'])
def test_invalid_matrix_relationship_is_rejected(mutation: str):
    result = evaluation()
    if mutation == 'selection':
        result.native_matrix.conductor_selection = Matrix.CONDUCTOR_SELECTION_UNSPECIFIED
    elif mutation == 'boundary':
        result.measured_matrix.boundary_conditions.outer_boundary = Boundary.GROUND
    elif mutation == 'ground':
        result.measured_matrix.grounded_conductor_ids[:] = ['another']
    elif mutation == 'matrix':
        result.measured_matrix.rows[0].values[0] = math.nextafter(result.measured_matrix.rows[0].values[0], math.inf)
    elif mutation == 'nan':
        result.native_matrix.rows[0].values[0] = math.nan
    elif mutation == 'units':
        result.native_matrix.unit = 0
    with pytest.raises(ValueError):
        validate_evaluation(result)


def test_zero_flux_checks_full_row_sums_not_grounded_diagonal():
    result = evaluation(boundary=Boundary.ZERO_NORMAL_FLUX)
    # Removing a conductor held at zero leaves positive row sums in the selected
    # matrix. Only the complete isolated system must have zero row sums.
    assert not _diagnose(result.measured_matrix, Tolerance(absolute_floor_f=1e-20), result.derivation).violations
    result.native_matrix.rows[0].values[0] += 1e-15
    report = _diagnose(result.native_matrix, Tolerance(absolute_floor_f=1e-20), result.derivation)
    assert any('Nonzero charge-row sum' in error for error in report.violations)


@pytest.mark.parametrize('kind', ['agree', 'energy-only', 'disagree', 'charge-asymmetry', 'different-boundary'])
@pytest.mark.parametrize('method', [Derivation.FIELD_ENERGY, Derivation.DISCRETE_REACTION])
def test_energy_symmetry_does_not_replace_independent_charge_evidence(kind: str, method: int):
    charge, energy = evaluation(), evaluation(method)
    if kind == 'disagree':
        energy.native_matrix.rows[0].values[0] += 2e-18
        energy.measured_matrix.rows[0].values[0] += 2e-18
    elif kind == 'charge-asymmetry':
        charge.native_matrix.rows[0].values[1] += 2e-18
        charge.measured_matrix.rows[0].values[1] += 2e-18
    elif kind == 'different-boundary':
        energy.native_matrix.boundary_conditions.outer_boundary = Boundary.GROUND
        energy.measured_matrix.boundary_conditions.outer_boundary = Boundary.GROUND
    record = SolverRunCaseResult(status=SolverRunCaseResult.COLLECTED, primary_derivation=method,
                                   evaluations=[energy] if kind == 'energy-only' else [energy, charge])
    diagnostics, errors = _physical(SimpleNamespace(record=record), Tolerance(absolute_floor_f=1e-18))
    assert bool(errors) == (kind != 'agree')
    if kind == 'energy-only':
        assert any('independent surface-charge' in error for error in errors)
    elif kind == 'disagree':
        assert any('disagree beyond' in error for error in errors)
    elif kind == 'charge-asymmetry':
        assert any('Reciprocity defect' in error for error in errors)


def test_reactions_and_energy_are_not_independent_charge_evidence():
    # Both arise from the same discrete operator. Exact agreement and symmetry
    # cannot replace an independent integration of the surface electric field.
    reaction, energy = evaluation(Derivation.DISCRETE_REACTION), evaluation(Derivation.FIELD_ENERGY)
    record = SolverRunCaseResult(status=SolverRunCaseResult.COLLECTED,
                                   primary_derivation=Derivation.DISCRETE_REACTION,
                                   evaluations=[reaction, energy])
    diagnostics, errors = _physical(SimpleNamespace(record=record), Tolerance(absolute_floor_f=1e-18))
    assert select_evaluation(record.evaluations, Derivation.DISCRETE_REACTION) == reaction
    assert len(diagnostics) == 4
    assert len(errors) == 2
    assert all('requires independent surface-charge evidence' in error for error in errors)


def test_refinement_refit_selects_primary_derivation_not_first_matching_pair():
    refinement = CalibrationRefinementResult(axis=Axis.LINEAR_SOLVER_TOLERANCE)
    for value in (1e-4, 1e-6, 1e-8):
        refinement.levels.add(parameter_value=value)
    for _ in range(2):
        change = refinement.changes.add()
        for method, delta in ((Derivation.SURFACE_CHARGE, 5e-18), (Derivation.FIELD_ENERGY, 1e-18)):
            entry = change.entries.add(signed_delta_f=delta).entry
            entry.derivation, entry.charge_conductor_id, entry.excitation_conductor_id = method, 'A', 'B'
    values = recent_couplings(refinement, 1e-15, Units(), ('A', 'B'), Derivation.FIELD_ENERGY)
    assert sorted(values.values()) == [1e-15 + 1e-18, 1e-15 + 1e-18 + 1e-18]


@pytest.mark.parametrize('axis', [Axis.LINEAR_SOLVER_TOLERANCE, Axis.EXTERIOR_PADDING])
@pytest.mark.parametrize('change', ['none', 'boundary', 'primary', 'methods', 'physical-extent'])
def test_refinement_rejects_changed_physical_boundary_or_derivation(
        monkeypatch: pytest.MonkeyPatch, change: str, axis: int):
    from pathlib import Path
    from google.protobuf.any_pb2 import Any
    from kpex.plugin_api.v1.calibration import RefinementControls
    from kpex.calibration.qualification import _refinement
    from kpex.calibration.qualification_evidence import QualificationMeasurement, QualificationRun
    from kpex_protobuf.kpex.calibration.preparation_pb2 import CalibrationManifest, CalibrationCase
    from kpex_protobuf.kpex.calibration.solving_pb2 import CalibrationCollection, CalibrationRunManifest
    from kpex_protobuf.kpex.result.solver_run_pb2 import SolverRunOptions
    from kpex_protobuf.kpex.calibration.qualification_pb2 import CalibrationRefinementStudy, CalibrationQualificationStatus as Status
    from kpex_protobuf.kpex.pex25d.pex25d_scene_pb2 import PEX25DScene
    from kpex_protobuf.kpex.tech.tech_pb2 import Technology

    levels = {}
    for index, name in enumerate(('coarse', 'medium', 'reference')):
        record = SolverRunCaseResult(status=SolverRunCaseResult.COLLECTED,
                                       primary_derivation=Derivation.FIELD_ENERGY,
                                       evaluations=[evaluation(), evaluation(Derivation.FIELD_ENERGY)])
        run = QualificationRun(Path('.'), str(index), CalibrationCollection(), CalibrationRunManifest(),
                               CalibrationManifest(), Technology(), {})
        levels[name] = QualificationMeasurement(run, CalibrationCase(id='pattern'), record, PEX25DScene(), ())
    changed = levels['coarse'].record
    if change == 'boundary':
        for item in changed.evaluations:
            item.native_matrix.boundary_conditions.outer_boundary = Boundary.GROUND
            item.measured_matrix.boundary_conditions.outer_boundary = Boundary.GROUND
    elif change == 'primary':
        changed.primary_derivation = Derivation.SURFACE_CHARGE
    elif change == 'methods':
        del changed.evaluations[1]
        changed.primary_derivation = Derivation.SURFACE_CHARGE
    elif change == 'physical-extent':
        levels['coarse'].scene.domain.box.lower_left.x -= 1
    # Isolate shared refinement semantics from solver-specific control parsing.
    backend = SimpleNamespace(
        refinement_controls=lambda item, axis: RefinementControls(
            10.0 ** (-int(item.run.run_sha256)), SolverRunOptions(), item.scene, True),
        refinement_statistics=lambda record: Any(), refinement_inputs=lambda measurement, axis: (),
        refinement_diagnostics=lambda axis, levels: [])
    monkeypatch.setattr('kpex.calibration.qualification.qualification_backend', lambda name: backend)
    result = _refinement(CalibrationRefinementStudy(axis=axis,
                                                  collection_ids=list(levels)),
                         levels['reference'], levels, Tolerance(absolute_floor_f=1e-20), [])
    if change == 'none':
        assert result.status == Status.STABILIZED
        assert {entry.entry.derivation for entry in result.changes[0].entries} == {
            Derivation.SURFACE_CHARGE, Derivation.FIELD_ENERGY}
    else:
        assert result.status == Status.INCOMPLETE
        expected = {'boundary': 'boundary conditions changed', 'physical-extent': 'physical geometry'}.get(
            change, 'derivation selection changed')
        assert any(expected in diagnostic for diagnostic in result.diagnostics)
        assert not result.changes


@pytest.mark.parametrize('change', ['none', 'missing', 'duplicate', 'foreign', 'hash', 'conductor'])
def test_evaluation_sources_belong_to_the_same_execution(change: str):
    from kpex.calibration.run_artifacts import validate_evaluation_sources
    from kpex.calibration.validation import CalibrationError
    from kpex_protobuf.kpex.calibration.preparation_pb2 import CalibrationCase
    from kpex_protobuf.kpex.result.solver_run_pb2 import SolverRunCheckpoint
    checkpoint = SolverRunCheckpoint()
    checkpoint.log.path = 'cases/pattern/solver.log'
    checkpoint.log.sha256 = 'a' * 64
    pattern = CalibrationCase(id='pattern')
    pattern.measurement.conductor_order.extend(['A', 'B'])
    pattern.measurement.reference.profile = 'substrate'
    record = SolverRunCaseResult(primary_derivation=Derivation.SURFACE_CHARGE, evaluations=[evaluation()])
    value = record.evaluations[0]
    value.source_artifacts.append(checkpoint.log)
    if change == 'missing':
        del value.source_artifacts[:]
    elif change == 'duplicate':
        value.source_artifacts.append(checkpoint.log)
    elif change == 'foreign':
        value.source_artifacts[0].path = 'cases/another/solver.log'
    elif change == 'hash':
        value.source_artifacts[0].sha256 = 'b' * 64
    elif change == 'conductor':
        pattern.measurement.conductor_order[:] = ['B', 'A']
    if change == 'none':
        validate_evaluation_sources(record, checkpoint, pattern)
    else:
        with pytest.raises(CalibrationError):
            validate_evaluation_sources(record, checkpoint, pattern)


def test_exterior_padding_fit_settings_are_micrometers_not_scene_grid():
    from fractions import Fraction
    from kpex.calibration.fit_evidence import _setting
    from kpex_protobuf.kpex.calibration.qualification_pb2 import CalibrationRefinementLevel
    units = Units(length=Units.LENGTH_UNIT_NM, grid_numerator=1, grid_denominator=1)
    level = CalibrationRefinementLevel(parameter_value=.5)
    assert _setting(Axis.EXTERIOR_PADDING, level, units) == Fraction(1, 2)
