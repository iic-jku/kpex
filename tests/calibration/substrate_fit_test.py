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

"""Fit explicit substrate coupling without exterior or finite-pattern contamination."""

from pathlib import Path
from typing import Callable, Tuple

from google.protobuf.json_format import MessageToDict
import pytest

from kpex.calibration.artifacts import read_message, write_message
from kpex.calibration.fit_evidence import qualified_substrate_couplings
from kpex.calibration.validation import CalibrationError
from kpex.tech_info import TechInfo
from kpex_protobuf.kpex.calibration.patterns_pb2 import TRAINING
from kpex_protobuf.kpex.calibration.coefficients_pb2 import SubstrateTarget
from kpex_protobuf.kpex.calibration.substrate_fit_pb2 import CalibrationSubstrateFitReport, CalibrationSubstrateFitResult
from kpex_protobuf.kpex.calibration.qualification_pb2 import CalibrationQualificationStudy, CalibrationRefinementAxis as Axis
from kpex_protobuf.kpex.result.capacitance_matrix_pb2 import MaxwellCapacitanceMatrix as Matrix
from tests.common.calibration_study import make_study, mock_solver, fit_study, substrate_patterns_and_coupling, assert_circuit_coupling
from tests.common.ngspice import ngspice_port_admittance, requires_ngspice
from tests.common.xyce import xyce_port_admittance, requires_xyce
from tests.common.vacask import vacask_port_admittance, requires_vacask


@pytest.fixture
def substrate_fit_study(tmp_path: Path, targeted_technology: TechInfo, monkeypatch: pytest.MonkeyPatch,
                        request: pytest.FixtureRequest) -> Tuple[CalibrationQualificationStudy, Path]:
    controls = dict(getattr(request, 'param', {}))
    reference_profile = controls.pop('reference_profile', 'substrate')
    parameters = controls.pop('parameters', None)
    holdout = controls.pop('holdout', True)
    targeted_technology.tech.process_stack.layers[0].name = reference_profile
    targeted_technology = TechInfo(targeted_technology.tech, dielectric_filter=None)
    patterns, matrices = substrate_patterns_and_coupling(**controls)
    if parameters is not None:
        patterns.targets[0].substrate.parameters[:] = parameters
    if not holdout:
        patterns.patterns[-1].role = TRAINING
    mock_solver(monkeypatch, matrices, conductor_labels=(f'g1_{reference_profile}', 'g2_A'))
    study, path = make_study(tmp_path, targeted_technology,
                             MessageToDict(patterns, preserving_proto_field_name=True),
                             fake=True, case_count=len(patterns.patterns))
    for case in study.cases:
        case.coupling_pairs.add(first_conductor_id='A', second_conductor_id=reference_profile)
    write_message(path, study, replace=True)
    return study, path


@pytest.mark.parametrize('substrate_fit_study', [{}, {'exterior_f': 12e-15}, {'reference_profile': 'bulk'}], indirect=True)
def test_cli_fits_native_substrate_coupling_and_preserves_sensitivity(
        substrate_fit_study: Tuple[CalibrationQualificationStudy, Path], tmp_path: Path):
    study, _ = substrate_fit_study
    code, output, report, evidence = fit_study(study, tmp_path, 'substrate', 'fitted')
    assert code == 0, output
    assert report.fit.status == CalibrationSubstrateFitResult.ACCEPTED
    assert report.fit.area_capacitance_f_per_um2 == pytest.approx(1e-16, abs=1e-28)
    assert report.fit.perimeter_capacitance_f_per_um == pytest.approx(2e-17, abs=1e-28)
    assert report.fit.constant_offset_f == pytest.approx(-4e-17, abs=1e-28)
    sample, = report.fit.validation_samples
    assert sample.solver_coupling_ab_f == pytest.approx(2.12e-15, abs=1e-28)
    assert sample.solver_coupling_ba_f == pytest.approx(2.12e-15 - 1e-19, abs=1e-28)
    assert abs(sample.residual_f) < 1e-28
    assert dict(report.case_technologies) == {case.case_id: case.technology for case in evidence.cases}
    mesh = next(axis for axis in report.refinement_sensitivity if axis.axis == Axis.INITIAL_MESH_MAX_AREA)
    medium = next(level for level in mesh.levels if level.parameter_value == 0.75)
    held_out, = medium.validation_samples
    # The diagonals never changed. Only the explicit pair can recover this shift.
    assert held_out.solver_coupling_ab_f - sample.solver_coupling_ab_f == pytest.approx(1.5e-18, abs=1e-28)
    assert held_out.residual_change_f == pytest.approx(-1e-18, abs=1e-28)
    assert medium.perimeter_capacitance_f_per_um == pytest.approx(2e-17, abs=1e-28)
    assert abs(medium.area_capacitance_change_f_per_um2) < 1e-28
    assert read_message(tmp_path / 'fitted-fit/fit-substrate.pb.json', CalibrationSubstrateFitReport()) == report


def test_diagonal_only_study_cannot_fit_substrate_coefficients(
        substrate_fit_study: Tuple[CalibrationQualificationStudy, Path], tmp_path: Path):
    study, _ = substrate_fit_study
    for case in study.cases:
        del case.coupling_pairs[:]
    code, output, report, evidence = fit_study(study, tmp_path, 'substrate', 'diagonal-only')
    assert code == 1, output
    assert 'explicitly qualified native A/substrate' in output
    assert report.fit.status == report.fit.REJECTED
    assert not report.fit.HasField('area_capacitance_f_per_um2')
    assert not report.fit.HasField('perimeter_capacitance_f_per_um')
    assert not report.fit.validation_samples
    assert dict(report.case_technologies) == {case.case_id: case.technology for case in evidence.cases}


@pytest.mark.parametrize('substrate_fit_study', [{'holdout_offset_f': 2e-17}, {'perimeter_f_per_um': -2e-18}], indirect=True)
def test_rejected_candidate_keeps_coefficients_samples_and_provenance(
        substrate_fit_study: Tuple[CalibrationQualificationStudy, Path], tmp_path: Path):
    study, _ = substrate_fit_study
    code, output, report, evidence = fit_study(study, tmp_path, 'substrate', 'rejected')
    assert code == 1, output
    assert report.fit.status == report.fit.REJECTED
    assert report.fit.HasField('area_capacitance_f_per_um2')
    assert report.fit.HasField('perimeter_capacitance_f_per_um')
    assert len(report.fit.training_samples) == 4
    assert len(report.fit.validation_samples) == 1
    assert dict(report.case_technologies) == {case.case_id: case.technology for case in evidence.cases}
    assert any('residual budget' in text or 'perimeter coefficient is negative' in text for text in report.fit.diagnostics)


@pytest.mark.parametrize('convention', [Matrix.CHARGE_ROWS, Matrix.EXCITATION_ROWS])
@pytest.mark.parametrize('reverse_order', [False, True])
def test_native_pair_selection_respects_index_convention_and_order(
        substrate_fit_study: Tuple[CalibrationQualificationStudy, Path], tmp_path: Path,
        convention: int, reverse_order: bool):
    study, _ = substrate_fit_study
    _, _, _, evidence = fit_study(study, tmp_path, 'substrate', 'ordering')
    case = evidence.cases[0]
    matrix = case.reference_native_matrix
    # Deliberately unequal entries detect accidental transposition or averaging.
    matrix.index_convention = convention
    matrix.conductor_ids[:] = ['A', 'substrate'] if reverse_order else ['substrate', 'A']
    values = [[6e-15, -3.001e-15], [-3e-15, 7e-15]]
    if reverse_order:
        values = [row[::-1] for row in values[::-1]]
    if convention == Matrix.EXCITATION_ROWS:
        values = list(zip(*values))
    del matrix.rows[:]
    for row in values:
        matrix.rows.add(values=row)
    assert qualified_substrate_couplings(case) == (3e-15, 3.001e-15)


@pytest.mark.parametrize('reverse', [False, True])
def test_either_unresolved_native_direction_rejects_fit_measurement(
        substrate_fit_study: Tuple[CalibrationQualificationStudy, Path], tmp_path: Path, reverse: bool):
    study, _ = substrate_fit_study
    _, _, _, evidence = fit_study(study, tmp_path, 'substrate', 'resolved')
    case = evidence.cases[0]
    first, second = ('substrate', 'A') if reverse else ('A', 'substrate')
    case.unresolved_entries.add(charge_conductor_id=first, excitation_conductor_id=second)
    with pytest.raises(CalibrationError, match='below qualification resolution'):
        qualified_substrate_couplings(case)


@pytest.mark.slow
@pytest.mark.parametrize('simulator', [pytest.param(ngspice_port_admittance, marks=requires_ngspice, id='ngspice'),
                                     pytest.param(xyce_port_admittance, marks=requires_xyce, id='Xyce'),
                                     pytest.param(vacask_port_admittance, marks=requires_vacask, id='VACASK')])
def test_substrate_holdout_matches_independent_circuit(
        substrate_fit_study: Tuple[CalibrationQualificationStudy, Path], tmp_path: Path, simulator: Callable):
    study, _ = substrate_fit_study
    code, output, report, _ = fit_study(study, tmp_path, 'substrate', 'circuit')
    assert code == 0, output
    # Circuit port B represents the explicit substrate. Separate capacitors to
    # exterior ground make its off-diagonal coupling differ from total load.
    prediction, = report.fit.validation_samples
    assert_circuit_coupling(tmp_path, simulator, 2.12e-15, prediction.predicted_coupling_f)


@pytest.mark.parametrize('substrate_fit_study,accepted', [
    ({'perimeter_f_per_um': 4e-18}, False),
    ({'perimeter_f_per_um': 6e-18}, True),
], indirect=['substrate_fit_study'])
def test_small_table_coefficient_must_be_resolved_at_declared_budget(
        substrate_fit_study: Tuple[CalibrationQualificationStudy, Path], tmp_path: Path, accepted: bool):
    study, _ = substrate_fit_study
    code, output, report, _ = fit_study(study, tmp_path, 'substrate', 'resolution')
    assert code == (0 if accepted else 1), output
    assert report.fit.perimeter_capacitance_response_f_per_um == pytest.approx(5e-18, abs=1e-29)
    assert report.fit.area_capacitance_response_f_per_um2 == pytest.approx(2.5e-18, abs=1e-29)
    assert report.fit.HasField('constant_offset_response_f')
    assert any('perimeter coefficient is unresolved' in text for text in report.fit.diagnostics) == (not accepted)


@pytest.mark.parametrize('substrate_fit_study,diagnostic', [
    ({'parameters': [SubstrateTarget.AREA]}, 'both AREA and PERIMETER'),
    ({'parameters': [SubstrateTarget.PERIMETER]}, 'both AREA and PERIMETER'),
    ({'holdout': False}, 'one held-out rectangle'),
], indirect=['substrate_fit_study'])
def test_substrate_fit_requires_both_parameters_and_independent_holdout(
        substrate_fit_study: Tuple[CalibrationQualificationStudy, Path], tmp_path: Path, diagnostic: str):
    study, _ = substrate_fit_study
    code, output, report, evidence = fit_study(study, tmp_path, 'substrate', 'incomplete-design')
    assert code == 1 and diagnostic in output, output
    assert report.fit.status == report.fit.REJECTED
    assert not report.fit.HasField('area_capacitance_f_per_um2')
    assert not report.fit.HasField('perimeter_capacitance_f_per_um')
    assert dict(report.case_technologies) == {case.case_id: case.technology for case in evidence.cases}


def test_extreme_finite_budget_retains_rejected_fit_evidence(
        substrate_fit_study: Tuple[CalibrationQualificationStudy, Path], tmp_path: Path):
    # A finite CLI value can overflow the propagated coefficient response. The
    # calculable candidate must still be written, without nonfinite report fields.
    study, _ = substrate_fit_study
    code, output, report, _ = fit_study(study, tmp_path, 'substrate', 'extreme-budget',
                                       ('--residual-budget-f', '1e308'))
    assert code == 1, output
    assert report.fit.HasField('area_capacitance_f_per_um2')
    assert report.fit.HasField('perimeter_capacitance_f_per_um')
    assert len(report.fit.training_samples) == 4 and len(report.fit.validation_samples) == 1
    assert any('finite numeric range' in text for text in report.fit.diagnostics)
    for refinement in report.refinement_sensitivity:
        for level in refinement.levels:
            assert level.HasField('area_capacitance_f_per_um2')
            assert len(level.validation_samples) == 1
            assert 'finite numeric range' in level.diagnostic
