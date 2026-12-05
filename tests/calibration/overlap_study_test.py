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

"""Check published native study evidence without meshing or invoking a solver."""

from pathlib import Path
from typing import Dict, Tuple

import pytest

from kpex.calibration.artifacts import read_message, sha256_file
from kpex.calibration.qualification import charge_rows
from kpex.calibration.rectangle_fit import RectangleFit, RectangleObservation, fit_rectangles
from kpex_protobuf.kpex.calibration.overlap_fit_pb2 import CalibrationOverlapFitReport
from kpex_protobuf.kpex.calibration.patterns_pb2 import TRAINING, VALIDATION
from kpex_protobuf.kpex.calibration.qualification_pb2 import (
    CalibrationQualificationReport, CalibrationQualificationStatus, CalibrationQualificationStudy,
    CalibrationRefinementAxis,
)
from kpex_protobuf.kpex.calibration.workflow_pb2 import CalibrationWorkflowSpecification
from tests.common.numeric_assertions import approx


def test_eight_rectangle_evidence_matches_published_fit():
    # Native postprocessing and typed metadata need the plugin, but never its
    # native executable. This also runs in the Palace plugin CI job.
    metadata_types = pytest.importorskip('klayout_pex_plugins.palace.protobuf.calibration_pb2')
    from klayout_pex_plugins.palace.results import read_matrix

    root = Path(__file__).resolve().parents[2] / 'examples/calibration/sky130-overlap/evidence/palace-eight-rectangles'
    for line in (root / 'SHA256SUMS').read_text(encoding='utf-8').splitlines():
        digest, relative = line.split('  ', 1)
        assert sha256_file(root / relative) == digest, relative
    workflow = read_message(root / 'workflow.pb.json', CalibrationWorkflowSpecification())
    study = read_message(root / 'study.pb.json', CalibrationQualificationStudy())
    qualification = read_message(root / 'qualification.pb.json', CalibrationQualificationReport())
    report = read_message(root / 'fit-overlap.pb.json', CalibrationOverlapFitReport())
    assert qualification.study == study
    assert qualification.study_sha256 == report.study_sha256 == sha256_file(root / 'study.pb.json')
    assert report.qualification_sha256 == sha256_file(root / 'qualification.pb.json')
    assert study.tolerance.absolute_floor_f == approx(2e-18)
    assert study.tolerance.relative_tolerance == approx(0.02)
    assert report.residual_budget_f == approx(1e-17)
    assert report.fit.status == report.fit.ACCEPTED
    assert len(study.collections) == 64
    assert len(qualification.cases) == 8
    assert all(case.status == CalibrationQualificationStatus.STABILIZED for case in qualification.cases)
    assert len(report.fit.training_samples) == 6
    assert {sample.case_id for sample in report.fit.validation_samples} == {'plate_3x9', 'plate_5x6'}

    patterns = {pattern.id: pattern for pattern in workflow.patterns.patterns}
    stages = [run.id for run in workflow.runs] + ['surface-nearer', 'surface-farther']
    couplings: Dict[Tuple[str, str, str], float] = {}
    for case_id in patterns:
        for stage in stages:
            path = root / 'cases' / case_id / stage
            metadata = read_message(path / 'calibration-input.pb.json', metadata_types.CalibrationInput())
            terminals = {terminal.index: terminal.conductor_id for terminal in metadata.terminals}
            energy, _ = read_matrix(path / 'terminal-C.csv', terminals, ['A', 'B'], 'subs', metadata.outer_boundary)
            charge, _ = read_matrix(
                path / 'surface-F.csv', terminals, ['A', 'B'], 'subs', metadata.outer_boundary,
                excitation_path=path / 'terminal-V.csv',
                flux_indices={surface.terminal_index: surface.index for surface in metadata.flux_surfaces},
                declared_flux_indices={surface.index for surface in
                                       (*metadata.flux_surfaces, *metadata.direct_flux_surfaces)},
            )
            i, j = list(energy.conductor_ids).index('A'), list(energy.conductor_ids).index('B')
            energy_values, charge_values = charge_rows(energy), charge_rows(charge)
            couplings[case_id, stage, 'energy'] = -energy_values[i, j]
            couplings[case_id, stage, 'charge-ab'] = -charge_values[i, j]
            couplings[case_id, stage, 'charge-ba'] = -charge_values[j, i]

    def fitted(stage: str, measurement: str = 'energy') -> RectangleFit:
        return fit_rectangles([
            RectangleObservation(p.id, p.role, float(p.width_um), float(p.length_um),
                                 couplings[p.id, stage, measurement]) for p in patterns.values()
        ])

    def displayed(value: float) -> str:
        # Compare recomputed fits at the six-decimal aF precision published in
        # the report. Least-squares last bits can differ between BLAS builds.
        return f'{value / 1e-18:.6f}'

    reference = fitted('reference')
    assert displayed(reference.area_coupling_f_per_um2) == displayed(report.fit.area_coupling_f_per_um2)
    assert displayed(reference.perimeter_coupling_f_per_um) == displayed(report.fit.edge_coupling_f_per_um)
    assert displayed(reference.constant_offset_f) == displayed(report.fit.constant_offset_f)
    for sample in (*report.fit.training_samples, *report.fit.validation_samples):
        assert couplings[sample.case_id, 'reference', 'energy'] == approx(sample.solver_coupling_ab_f)
        assert displayed(reference.predictions_f[sample.case_id]) == displayed(sample.predicted_coupling_f)
    assert [displayed(sample.residual_f) for sample in report.fit.validation_samples] == ['-0.517873', '0.095719']

    # Refit every reported numerical setting from its native energy matrix.
    # Domain evidence uses grid units; the fit report expresses the setting in um.
    sensitivity_errors = []
    for refinement in report.refinement_sensitivity:
        for level in refinement.levels:
            native_level = next(item for case_refinement in qualification.cases[0].refinements
                                if case_refinement.axis == refinement.axis for item in case_refinement.levels
                                if item.parameter_value * (float(workflow.patterns.grid_um)
                                    if refinement.axis == CalibrationRefinementAxis.DOMAIN_MARGIN else 1)
                                == level.parameter_value)
            stage = native_level.collection_id.split('--', 1)[1]
            fit = fitted(stage)
            assert displayed(fit.area_coupling_f_per_um2) == displayed(level.area_coupling_f_per_um2)
            residuals = {p.id: fit.predictions_f[p.id] - couplings[p.id, stage, 'energy'] for p in patterns.values()}
            assert displayed(max(abs(residuals[p.id]) for p in patterns.values() if p.role == TRAINING)) == displayed(
                level.max_abs_training_residual_f)
            for sample in level.validation_samples:
                assert displayed(residuals[sample.case_id]) == displayed(sample.residual_f)
                sensitivity_errors.append(abs(sample.residual_f))
    assert displayed(max(sensitivity_errors)) == '1.600957'

    # Surface placement and directed charge fits are diagnostics, distinct from
    # the formal numerical-refinement acceptance result above.
    diagnostic_errors = []
    for stage in ('reference', 'surface-nearer', 'surface-farther'):
        for measurement in ('energy', 'charge-ab', 'charge-ba'):
            fit = fitted(stage, measurement)
            diagnostic_errors.extend(abs(fit.predictions_f[p.id] - couplings[p.id, stage, measurement])
                                     for p in patterns.values() if p.role == VALIDATION)
    assert displayed(max(diagnostic_errors)) == '3.469785'
