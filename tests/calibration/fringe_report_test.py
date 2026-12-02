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

"""Verified evidence, CLI boundaries and circuit checks for directional fringe fitting."""

from copy import deepcopy
from pathlib import Path
import shutil
from typing import Callable, List, Optional, Tuple

from google.protobuf.json_format import MessageToDict
import pytest
import numpy as np

from kpex.calibration.artifacts import read_message, write_message
from kpex.calibration.fit_evidence import validation_coordinates, read_verified_qualification
from kpex.calibration.fringe_report import fit_qualified_fringe, _observations
from kpex.calibration.qualification import qualify_study
from kpex.calibration.validation import CalibrationError
from kpex.kpex_cli import KpexCLI
from kpex.tech_info import TechInfo
from kpex_protobuf.kpex.calibration.fringe_fit_pb2 import CalibrationFringeFitReport
from kpex_protobuf.kpex.calibration.qualification_pb2 import CalibrationQualificationStudy, CalibrationRefinementAxis as Axis, CalibrationQualificationStatus as Status
from kpex_protobuf.kpex.calibration.patterns_pb2 import VALIDATION
from kpex_protobuf.kpex.result.capacitance_matrix_pb2 import MaxwellCapacitanceMatrix as Matrix
from tests.common.numeric_assertions import approx
from tests.common.calibration_fringe import fringe_patterns, reference_coupling
from tests.common.calibration_study import make_study, mock_solver, fit_study, assert_circuit_coupling
from tests.common.cli_runner import run_cli
from tests.common.ngspice import ngspice_port_admittance, requires_ngspice
from tests.common.xyce import xyce_port_admittance, requires_xyce
from tests.common.vacask import vacask_port_admittance, requires_vacask


def study(root: Path, tech: TechInfo, monkeypatch: pytest.MonkeyPatch, *, symmetric: bool = False,
          variant_error: Optional[str] = None, negative_joint_prediction: bool = False,
          ba_slope_offset_f_per_um: float = 0
          ) -> Tuple[CalibrationQualificationStudy, Path]:
    specification = fringe_patterns(symmetric=symmetric)
    if negative_joint_prediction:
        for pattern in specification.patterns:
            if pattern.directional_fringe.lateral_offset_um == '0.8' and pattern.role == VALIDATION:
                pattern.length_um = '0.1'
    geometries = {item.id: (float(item.width_um), float(item.directional_fringe.receiver_width_um),
                           float(item.directional_fringe.lateral_offset_um), float(item.length_um))
                  for item in specification.patterns}

    def matrix(case_id: str, variant: str) -> List[List[float]]:
        width, receiver, offset, length = geometries[case_id]
        coupling = reference_coupling(width, receiver, offset, length)
        if negative_joint_prediction and offset == 0.8:
            slope = (coupling - (width + receiver) * 1e-18) / length
            coupling = 3 * slope * length - 0.2 * slope
        if variant == variant_error and offset == 0.8:
            coupling += 1e-19 * length
        coupling /= 1e-6
        ba_offset = (1e-20 + ba_slope_offset_f_per_um * length) / 1e-6
        return [[9e-9, -2e-9, -coupling], [-2e-9, 8e-9, -2e-9], [-coupling - ba_offset, -2e-9, 9e-9]]

    mock_solver(monkeypatch, matrix)
    return make_study(root, tech, MessageToDict(specification, preserving_proto_field_name=True),
                      fake=True, case_count=len(specification.patterns))


def test_verified_fringe_cli_and_refinements(tmp_path: Path, targeted_technology: TechInfo, monkeypatch: pytest.MonkeyPatch):
    evidence, _ = study(tmp_path, targeted_technology, monkeypatch)
    code, output, report, _ = fit_study(evidence, tmp_path, 'fringe', 'fringe', ('--validation-offsets-um', '0.800'))
    assert code == 0, output
    assert report.fit.status == report.fit.ACCEPTED
    for sample in (*report.fit.training_samples, *report.fit.validation_samples):
        assert abs(sample.solver_coupling_ab_f - sample.solver_coupling_ba_f) == pytest.approx(1e-20, rel=1e-9, abs=1e-30)
    assert report.validation_offsets_um == ['0.8']
    assert len(report.case_technologies) == 16
    assert (report.edge_to_receiver_target.id, report.receiver_to_edge_target.id, report.fixed_overlap_input.id) == ('up', 'down', 'overlap')
    assert report.overlap_coefficient_f_per_um2 == approx(3e-18, rel=1e-6)
    assert report.fit.edge_to_receiver_coefficient_f_per_um == approx(40e-18, rel=1e-12)
    assert report.fit.receiver_to_edge_coefficient_f_per_um == approx(70e-18, rel=1e-12)
    assert len(report.fit.training_samples) == 9 and len(report.fit.validation_samples) == 7
    assert len(report.fit.cross_sections) == 4
    assert len(report.refinement_sensitivity) == 4
    for sensitivity in report.refinement_sensitivity:
        for level in sensitivity.levels:
            assert level.edge_to_receiver_coefficient_f_per_um == approx(40e-18, rel=1e-12)
            assert level.receiver_to_edge_coefficient_f_per_um == approx(70e-18, rel=1e-12)
    assert read_message(tmp_path / 'fringe-fit/fit-fringe.pb.json', CalibrationFringeFitReport()) == report


def test_symmetric_evidence_produces_rejected_report(tmp_path: Path, targeted_technology: TechInfo, monkeypatch: pytest.MonkeyPatch):
    evidence, _ = study(tmp_path, targeted_technology, monkeypatch, symmetric=True)
    code, output, report, _ = fit_study(evidence, tmp_path, 'fringe', 'rejected', ('--validation-offsets-um', '0.8'))
    assert code == 1, output
    assert any('not identifiable' in item for item in report.fit.diagnostics)
    assert not report.fit.HasField('edge_to_receiver_coefficient_f_per_um')
    assert not report.fit.HasField('receiver_to_edge_coefficient_f_per_um')
    assert len(report.case_technologies) == 16


@pytest.mark.parametrize('values', [[], ['nan'], ['inf'], ['1/2'], ['0.8', '0.800'], ['1e-9999'], ['1e309']])
def test_invalid_offsets(values: List[str]):
    with pytest.raises(CalibrationError, match='finite decimals'):
        validation_coordinates(values, 'Validation offsets')


def test_signed_zero_and_negative_offsets_are_exact():
    assert list(map(str, validation_coordinates(['-0.500', '-0', '0.125'], 'Validation offsets'))) == ['-1/2', '0', '1/8']


def test_invalid_offset_is_rejected_before_study_io(tmp_path: Path):
    code, output = run_cli(KpexCLI().main, ['kpex', 'calibrate', 'fit-fringe', '--study', 'absent',
        '--qualification', 'absent', '--residual-budget-f', '1e-17', '--out-dir', str(tmp_path / 'out'),
        '--validation-offsets-um', 'nan'])
    assert code == 2 and 'finite decimals' in output
    assert not (tmp_path / 'out').exists()


def test_tampered_qualification_is_usage_error(tmp_path: Path, targeted_technology: TechInfo, monkeypatch: pytest.MonkeyPatch):
    _, path = study(tmp_path, targeted_technology, monkeypatch)
    result = qualify_study(path, tmp_path / 'qualified')
    result.report.cases[0].reference_matrix.rows[0].values[0] *= 2
    write_message(result.report_path, result.report, replace=True)
    with pytest.raises(CalibrationError):
        fit_qualified_fringe(path, result.report_path, tmp_path / 'bad', 1e-17, ['0.8'])
    assert not (tmp_path / 'bad').exists()


def test_refinement_refit_checks_cross_section_budget(tmp_path: Path, targeted_technology: TechInfo, monkeypatch: pytest.MonkeyPatch):
    _, path = study(tmp_path, targeted_technology, monkeypatch, variant_error='mesh-medium')
    result = qualify_study(path, tmp_path / 'qualified')
    _, report = fit_qualified_fringe(path, result.report_path, tmp_path / 'fit', 1e-20, ['0.8'])
    assert report.fit.status == report.fit.REJECTED
    assert report.fit.HasField('edge_to_receiver_coefficient_f_per_um')
    sensitivity = next(item for item in report.refinement_sensitivity if item.axis == Axis.INITIAL_MESH_MAX_AREA)
    assert any('budget' in level.diagnostic for level in sensitivity.levels)


@pytest.mark.slow
@pytest.mark.parametrize('simulator', [
    pytest.param(ngspice_port_admittance, marks=requires_ngspice, id='ngspice'),
    pytest.param(xyce_port_admittance, marks=requires_xyce, id='Xyce'),
    pytest.param(vacask_port_admittance, marks=requires_vacask, id='VACASK'),
])
def test_held_out_offset_matches_independent_circuit(tmp_path: Path, targeted_technology: TechInfo,
                                                    monkeypatch: pytest.MonkeyPatch, simulator: Callable):
    evidence, _ = study(tmp_path, targeted_technology, monkeypatch)
    code, output, report, _ = fit_study(evidence, tmp_path, 'fringe', 'circuit', ('--validation-offsets-um', '0.8'))
    assert code == 0, output
    sample = next(item for item in report.fit.validation_samples
                  if item.cross_section_role == VALIDATION and item.length_um == 6)
    assert_circuit_coupling(tmp_path, simulator, reference_coupling(1.5, 2.5, 0.8, 6), sample.predicted_coupling_f)


def test_reference_identity_and_target_order(tmp_path: Path, targeted_technology: TechInfo, monkeypatch: pytest.MonkeyPatch):
    _, path = study(tmp_path, targeted_technology, monkeypatch)
    qualification = qualify_study(path, tmp_path / 'qualified')
    _, verified = read_verified_qualification(path, qualification.report_path)
    for change in ('missing-target', 'reversed-pattern', 'halo', 'scale', 'physical-stack'):
        evaluation = deepcopy(verified)
        case = evaluation.report.cases[-1]
        reference = deepcopy(evaluation.references[case.case_id])
        evaluation.references[case.case_id] = reference
        if change == 'missing-target':
            del reference.pattern.target_ids[-1]
        elif change == 'reversed-pattern':
            reference.pattern.layers.reverse()
        elif change == 'halo':
            reference.run.preparation.technology_side_halo_um += 1
        elif change == 'scale':
            reference.run.preparation.fringe_scale_mode = 2
        elif change == 'physical-stack':
            case.technology.physical_stack_sha256 = 'f' * 64
        with pytest.raises(CalibrationError):
            _observations(CalibrationFringeFitReport(), evaluation)
    evaluation = deepcopy(verified)
    for reference in evaluation.references.values():
        reference.pattern.target_ids.reverse()
    assert len(_observations(CalibrationFringeFitReport(), evaluation)[0]) == 16


@pytest.mark.slow
@pytest.mark.fastercap
@pytest.mark.skipif(shutil.which('FasterCap') is None, reason='FasterCap is not installed')
def test_directional_fringe_evidence_with_fastercap(tmp_path: Path, targeted_technology: TechInfo):
    # One physical pattern tests the real scene/solver/qualification path. This
    # is not a fitted PDK coefficient: three training sections and a held-out
    # offset would require a separately qualified multi-pattern study.
    specification = fringe_patterns()
    study, path = make_study(tmp_path, targeted_technology, MessageToDict(specification, preserving_proto_field_name=True))
    for conductor in ('A', 'B'):
        study.cases[0].coupling_pairs.add(first_conductor_id=conductor, second_conductor_id='substrate')
    write_message(path, study, replace=True)
    qualification = qualify_study(path, tmp_path / 'qualified')
    case, = qualification.report.cases
    assert list(case.reference_matrix.conductor_ids) == ['A', 'B']
    assert case.reference_matrix.rows[0].values[1] < 0
    assert case.reference_matrix.rows[1].values[0] < 0
    for refinement in case.refinements:
        assert len(refinement.levels) == 3
        assert not any('geometry' in text or 'controls changed' in text for text in refinement.diagnostics)
    _, report = fit_qualified_fringe(path, qualification.report_path, tmp_path / 'fit', 1e-17, ['0.2'])
    assert report.fit.status == report.fit.REJECTED
    if case.status == Status.STABILIZED:
        assert list(report.fit.diagnostics) == [
            'Fringe fitting needs at least three training cross sections and one held-out offset']
    else:
        assert list(report.fit.diagnostics) == [
            f"Case '{case.case_id}' is {Status.Name(case.status)}. "
            'Fit requires all cases to be numerically stabilized']
    # Substrate reciprocity is checked explicitly, independently of whether
    # this platform's single-pattern solve stabilizes at the pilot settings.
    native = case.reference_native_matrix
    values = np.array([row.values for row in native.rows])
    if native.index_convention == Matrix.EXCITATION_ROWS:
        values = values.T
    names = list(native.conductor_ids)
    substrate = names.index('substrate')
    diagnostic = case.reference_diagnostics[0]
    assert diagnostic.maximum_reciprocity_error_f == approx(float(np.max(np.abs(values - values.T))), rel=1e-12)
    for conductor in ('A', 'B'):
        index = names.index(conductor)
        error = abs(values[index, substrate] - values[substrate, index])
        budget = max(study.tolerance.absolute_floor_f, study.tolerance.relative_tolerance *
                     max(abs(values[index, substrate]), abs(values[substrate, index])))
        identified = any('Reciprocity defect' in text and conductor in text and 'substrate' in text
                         for text in diagnostic.violations)
        assert identified == (error > budget)
    assert not report.fit.HasField('edge_to_receiver_coefficient_f_per_um')


def test_nearly_parallel_weight_columns_are_rejected_by_cli_with_fitted_evidence(
    tmp_path: Path, targeted_technology: TechInfo, monkeypatch: pytest.MonkeyPatch
):
    specification = fringe_patterns()
    offsets = (0.2, 0.5, 1.0, 0.8)
    for index, pattern in enumerate(specification.patterns):
        pattern.width_um = '2'
        pattern.directional_fringe.receiver_width_um = '2.2'
        pattern.directional_fringe.lateral_offset_um = str(offsets[index // 4])
    geometries = {item.id: (float(item.directional_fringe.lateral_offset_um), float(item.length_um))
                  for item in specification.patterns}

    def matrix(case_id: str, variant: str) -> List[List[float]]:
        offset, length = geometries[case_id]
        coupling = reference_coupling(2, 2.2, offset, length) / 1e-6
        return [[9e-9, -2e-9, -coupling], [-2e-9, 8e-9, -2e-9], [-coupling, -2e-9, 9e-9]]

    mock_solver(monkeypatch, matrix)
    evidence, _ = make_study(tmp_path, targeted_technology,
        MessageToDict(specification, preserving_proto_field_name=True), fake=True,
        case_count=len(specification.patterns))
    code, output, report, _ = fit_study(evidence, tmp_path, 'fringe', 'ambiguous',
                                       ('--validation-offsets-um', '0.8'))
    assert code == 1, output
    assert report.fit.status == report.fit.REJECTED
    assert report.fit.edge_to_receiver_coefficient_f_per_um == pytest.approx(40e-18, rel=1e-8, abs=0.0)
    assert report.fit.receiver_to_edge_coefficient_f_per_um == pytest.approx(70e-18, rel=1e-8, abs=0.0)
    assert any('parameter response' in text for text in report.fit.diagnostics)
    assert len(report.fit.training_samples) == 9 and len(report.fit.validation_samples) == 7


def test_negative_prediction_keeps_both_coefficients_and_report_samples(
    tmp_path: Path, targeted_technology: TechInfo, monkeypatch: pytest.MonkeyPatch
):
    evidence, _ = study(tmp_path, targeted_technology, monkeypatch, negative_joint_prediction=True)
    code, output, report, _ = fit_study(evidence, tmp_path, 'fringe', 'negative',
                                       ('--validation-offsets-um', '0.8'))
    assert code == 1, output
    assert report.fit.status == report.fit.REJECTED
    assert report.fit.HasField('edge_to_receiver_coefficient_f_per_um')
    assert report.fit.HasField('receiver_to_edge_coefficient_f_per_um')
    assert report.fit.edge_to_receiver_coefficient_f_per_um == pytest.approx(40e-18, rel=1e-8, abs=0.0)
    assert len(report.fit.cross_sections) == 4
    assert len(report.fit.training_samples) == 9 and len(report.fit.validation_samples) == 7
    assert any(item.predicted_coupling_f < 0 for item in report.fit.validation_samples)
    assert any('negative predicted capacitance' in text for text in report.fit.diagnostics)


def test_reciprocal_matrix_difference_does_not_change_fitted_table_directions(
        tmp_path: Path, targeted_technology: TechInfo, monkeypatch: pytest.MonkeyPatch):
    # The B/A perturbation grows with length, so averaging it into A/B would
    # change the distributed fit rather than only its finite-pattern intercept.
    # It stays below the study's 2 aF reciprocity tolerance at every length.
    delta = 0.1e-18
    evidence, _ = study(tmp_path, targeted_technology, monkeypatch, ba_slope_offset_f_per_um=delta)
    code, output, report, _ = fit_study(evidence, tmp_path, 'fringe', 'reciprocal', ('--validation-offsets-um', '0.8'))
    assert code == 0, output
    assert report.fit.edge_to_receiver_coefficient_f_per_um == approx(40e-18, rel=1e-12)
    assert report.fit.receiver_to_edge_coefficient_f_per_um == approx(70e-18, rel=1e-12)
    for sample in (*report.fit.training_samples, *report.fit.validation_samples):
        assert sample.solver_coupling_ba_f - sample.solver_coupling_ab_f == approx(
            1e-20 + delta * sample.length_um, rel=1e-10)
