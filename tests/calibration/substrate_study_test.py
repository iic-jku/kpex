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

"""Recompute published substrate fits from native evidence without solver execution."""

from pathlib import Path

import pytest

from kpex.calibration.artifacts import read_message, sha256_file
from kpex_protobuf.kpex.calibration.coefficients_pb2 import SubstrateTarget
from kpex_protobuf.kpex.calibration.patterns_pb2 import TRAINING, VALIDATION
from kpex_protobuf.kpex.calibration.qualification_pb2 import (
    CalibrationQualificationReport, CalibrationQualificationStatus, CalibrationQualificationStudy,
    CalibrationRefinementAxis,
)
from kpex_protobuf.kpex.calibration.substrate_fit_pb2 import CalibrationSubstrateFitReport
from kpex_protobuf.kpex.calibration.workflow_pb2 import CalibrationWorkflowSpecification
from tests.common.calibration_palace_evidence import PalaceRectangleEvidence
from tests.common.numeric_assertions import approx


def test_eight_rectangle_substrate_evidence_matches_published_fit():
    pytest.importorskip('klayout_pex_plugins.palace.options')
    root = (Path(__file__).resolve().parents[2]
            / 'examples/calibration/sky130-substrate/evidence/palace-eight-rectangles')
    for line in (root / 'SHA256SUMS').read_text(encoding='utf-8').splitlines():
        digest, relative = line.split('  ', 1)
        assert sha256_file(root / relative) == digest, relative
    workflow = read_message(root / 'workflow.pb.json', CalibrationWorkflowSpecification())
    study = read_message(root / 'study.pb.json', CalibrationQualificationStudy())
    qualification = read_message(root / 'qualification.pb.json', CalibrationQualificationReport())
    report = read_message(root / 'fit-substrate.pb.json', CalibrationSubstrateFitReport())
    assert qualification.study == study
    assert qualification.study_sha256 == report.study_sha256 == sha256_file(root / 'study.pb.json')
    assert report.qualification_sha256 == sha256_file(root / 'qualification.pb.json')
    assert study.tolerance.absolute_floor_f == approx(2e-18)
    assert study.tolerance.relative_tolerance == approx(0.02)
    assert report.residual_budget_f == approx(1e-17)
    # Numerically stable fields do not make an inadequate coefficient fit pass.
    # Preserve the rejection rather than widening its budget to the observed error.
    assert report.fit.status == report.fit.REJECTED
    assert any("Case 'plate_5x6' exceeds" in message for message in report.fit.diagnostics)
    assert len(study.collections) == 64
    assert len(qualification.cases) == 8
    assert all(case.status == CalibrationQualificationStatus.STABILIZED for case in qualification.cases)
    assert report.target.substrate.layer.canonical_layer == 'met1'
    assert set(report.target.substrate.parameters) == {SubstrateTarget.AREA, SubstrateTarget.PERIMETER}
    assert len(report.fit.training_samples) == 6
    assert {s.case_id for s in report.fit.validation_samples} == {'plate_3x9', 'plate_5x6'}
    assert set(report.case_technologies) == {case.case_id for case in qualification.cases}

    native = PalaceRectangleEvidence.read(root, workflow, pair=('A', 'subs'), reference_conductor='subs')
    couplings = native.couplings

    def displayed(value: float) -> str:
        # Six-decimal aF report precision avoids BLAS last-bit differences.
        # Raw couplings below retain the default tight Farad comparison.
        return f'{value / 1e-18:.6f}'

    # Preserve the measured direction and substrate identity, not only the
    # unordered set of diagnostic fit errors, which would hide a transpose.
    assert displayed(couplings['plate_6x8', 'reference', 'charge-forward']) == '2766.925960'
    assert displayed(couplings['plate_6x8', 'reference', 'charge-reverse']) == '2765.544468'

    reference = native.fit('reference')
    assert displayed(reference.area_coupling_f_per_um2) == displayed(report.fit.area_capacitance_f_per_um2)
    assert displayed(reference.perimeter_coupling_f_per_um) == displayed(report.fit.perimeter_capacitance_f_per_um)
    assert displayed(reference.constant_offset_f) == displayed(report.fit.constant_offset_f)
    for sample in (*report.fit.training_samples, *report.fit.validation_samples):
        assert couplings[sample.case_id, 'reference', 'energy'] == approx(sample.solver_coupling_ab_f)
        assert displayed(reference.predictions_f[sample.case_id]) == displayed(sample.predicted_coupling_f)

    sensitivity_errors = []
    for refinement in report.refinement_sensitivity:
        for level in refinement.levels:
            native_level = next(item for case_refinement in qualification.cases[0].refinements
                                if case_refinement.axis == refinement.axis for item in case_refinement.levels
                                if item.parameter_value * (float(workflow.patterns.grid_um)
                                    if refinement.axis == CalibrationRefinementAxis.DOMAIN_MARGIN else 1)
                                == level.parameter_value)
            stage = native_level.collection_id.split('--', 1)[1]
            fit = native.fit(stage)
            assert displayed(fit.area_coupling_f_per_um2) == displayed(level.area_capacitance_f_per_um2)
            assert displayed(fit.perimeter_coupling_f_per_um) == displayed(level.perimeter_capacitance_f_per_um)
            residuals = {p.id: fit.predictions_f[p.id] - couplings[p.id, stage, 'energy'] for p in native.patterns}
            assert displayed(max(abs(residuals[p.id]) for p in native.patterns if p.role == TRAINING)) == displayed(
                level.max_abs_training_residual_f)
            for sample in level.validation_samples:
                assert displayed(residuals[sample.case_id]) == displayed(sample.residual_f)
                sensitivity_errors.append(abs(sample.residual_f))

    diagnostic_errors = []
    for stage in ('reference', 'surface-nearer', 'surface-farther'):
        for measurement in ('energy', 'charge-forward', 'charge-reverse'):
            fit = native.fit(stage, measurement)
            diagnostic_errors.extend(abs(fit.predictions_f[p.id] - couplings[p.id, stage, measurement])
                                     for p in native.patterns if p.role == VALIDATION)
    assert displayed(report.fit.area_capacitance_f_per_um2) == '30.149892'
    assert displayed(report.fit.perimeter_capacitance_f_per_um) == '42.103087'
    assert displayed(report.fit.constant_offset_f) == '129.456303'
    assert displayed(max(abs(s.residual_f) for s in report.fit.training_samples)) == '11.061444'
    assert [displayed(s.residual_f) for s in report.fit.validation_samples] == ['-7.324868', '-15.709381']
    assert displayed(max(sensitivity_errors)) == '16.625118'
    assert displayed(max(diagnostic_errors)) == '16.551549'
