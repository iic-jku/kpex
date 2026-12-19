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
"""Fit usage errors distinguish input choices from rejected numerical evidence."""

from copy import deepcopy
from pathlib import Path
from typing import Tuple

from google.protobuf.json_format import MessageToDict
import pytest

from kpex.calibration.fit_evidence import read_verified_qualification
from kpex.calibration.fringe_report import _observations as fringe_observations
from kpex.calibration.sidewall_report import _observations as sidewall_observations
from kpex.calibration.qualification import QualificationEvaluation, qualify_study
from kpex.calibration.validation import CalibrationError
from kpex.fastercap.field_solver_backend import controls_message
from kpex.kpex_cli import KpexCLI
from kpex.tech_info import TechInfo
from kpex_protobuf.kpex.calibration.patterns_pb2 import PatternSetSpecification, TRAINING
from kpex_protobuf.kpex.calibration.fringe_fit_pb2 import CalibrationFringeFitReport
from kpex_protobuf.kpex.calibration.sidewall_fit_pb2 import CalibrationSidewallFitReport
from tests.common.calibration_fringe import fringe_patterns
from tests.common.calibration_study import make_study, mock_solver
from tests.common.cli_runner import run_cli


@pytest.fixture(params=['sidewall', 'fringe'])
def fit_evidence(request: pytest.FixtureRequest, tmp_path: Path, targeted_technology: TechInfo,
                 monkeypatch: pytest.MonkeyPatch) -> Tuple[str, Path, Path, QualificationEvaluation]:
    kind = request.param
    if kind == 'sidewall':
        specification = PatternSetSpecification(schema_version=1, grid_um='0.001', fringe_scale_mode='HALO_NORMALIZED')
        target = specification.targets.add(id='sidewall').sidewall
        target.layer.canonical_layer, target.layer.process_profile = 'routing2', 'M2'
        target.parameters.extend(['COEFFICIENT', 'OFFSET'])
        for index, gap in enumerate(('0.2', '0.4', '1.2')):
            pattern = specification.patterns.add(id=f'case{index}', role=TRAINING, width_um='0.4', length_um='2',
                                                 target_ids=['sidewall'])
            pattern.parallel_wires.layer, pattern.parallel_wires.gap_um = 'M2', gap
    else:
        specification = fringe_patterns()
        original = deepcopy(specification.patterns[0])
        del specification.patterns[:]
        for index, offset in enumerate(('-0.5', '0', '0.8')):
            pattern = specification.patterns.add()
            pattern.CopyFrom(original)
            pattern.id, pattern.directional_fringe.lateral_offset_um = f'case{index}', offset
    mock_solver(monkeypatch, lambda case, variant: [[9e-9, -2e-9, -1e-9],
                                                  [-2e-9, 8e-9, -2e-9], [-1e-9, -2e-9, 9e-9]])
    _, path = make_study(tmp_path, targeted_technology,
                         MessageToDict(specification, preserving_proto_field_name=True), fake=True, case_count=3)
    qualified = qualify_study(path, tmp_path / 'qualified')
    _, evaluation = read_verified_qualification(path, qualified.report_path)
    return kind, path, qualified.report_path, evaluation


@pytest.mark.parametrize('which', ['below', 'above', 'mixed'])
def test_unknown_holdout_is_usage_error_with_available_values(
        fit_evidence: Tuple[str, Path, Path, QualificationEvaluation], tmp_path: Path, which: str):
    kind, path, qualified, _ = fit_evidence
    # Exact decimals one grid step on either side cannot silently select a neighbor.
    if kind == 'sidewall':
        label, known, choices = 'gaps', '0.4', '0.2, 0.4, 1.2'
        unknown = '0.399' if which == 'below' else '0.401'
    else:
        label, known, choices = 'offsets', '0', '-0.5, 0.0, 0.8'
        unknown = '-0.001' if which == 'below' else '0.001'
    values = [known, unknown] if which == 'mixed' else [unknown]
    directory = tmp_path / 'fit'
    code, output = run_cli(KpexCLI().main, [
        'kpex', 'calibrate', f'fit-{kind}', '--study', str(path), '--qualification', str(qualified),
        '--out-dir', str(directory), '--residual-budget-f', '1e-17', f'--validation-{label}-um', *values,
    ])
    assert code == 2, output
    assert f'Unknown validation {label} in micrometers: {unknown}' in output, output
    assert f'valid {label}: {choices}' in output, output
    assert not directory.exists()


@pytest.mark.parametrize('setting', [
    'target', 'physical_stack_sha256', 'measurement', 'solver', 'threads_per_job',
    'solver_controls.gmres_tolerance', 'domain_margin_um', 'technology_side_halo_um', 'fringe_scale_mode',
])
def test_mismatched_cases_name_the_exact_setting(
        fit_evidence: Tuple[str, Path, Path, QualificationEvaluation], setting: str):
    kind, _, _, original = fit_evidence
    evaluation = deepcopy(original)
    case = evaluation.report.cases[-1]
    # Collections share preparation objects; detach the last case to model two independently prepared runs.
    reference = deepcopy(evaluation.references[case.case_id])
    evaluation.references[case.case_id] = reference
    run = reference.run
    expected = setting
    if setting == 'target':
        selected = reference.pattern.target_ids[0]
        target = next(item for item in run.preparation.targets if item.id == selected)
        target.id = 'different_target'
        reference.pattern.target_ids[0] = target.id
        expected = 'target.id' if kind == 'sidewall' else 'edge_to_receiver_target.id'
    elif setting == 'physical_stack_sha256':
        case.technology.physical_stack_sha256 = 'f' * 64
    elif setting == 'measurement':
        reference.pattern.measurement.reference.profile = 'different_substrate'
        expected = 'measurement.reference.profile'
    elif setting == 'solver':
        run.manifest.solver.version = 'different_version'
        expected = 'solver.version'
    elif setting == 'threads_per_job':
        run.manifest.options.threads_per_job += 1
    elif setting == 'solver_controls.gmres_tolerance':
        controls = controls_message(run.manifest.options.solver_controls)
        controls.gmres_tolerance *= 2
        run.manifest.options.solver_controls.Pack(controls)
    elif setting == 'domain_margin_um':
        run.preparation.domain_margin_grid += 1
    elif setting == 'technology_side_halo_um':
        run.preparation.technology_side_halo_um += 1
    elif setting == 'fringe_scale_mode':
        run.preparation.fringe_scale_mode = 2
    else:
        raise AssertionError(setting)
    observe, report = ((sidewall_observations, CalibrationSidewallFitReport()) if kind == 'sidewall'
                       else (fringe_observations, CalibrationFringeFitReport()))
    with pytest.raises(CalibrationError) as error:
        observe(report, evaluation)
    message = str(error.value)
    assert "Cases 'case0' and 'case2'" in message, message
    assert f'differ in {expected}:' in message and ' != ' in message, message


@pytest.mark.parametrize('kind', ['sidewall', 'fringe'])
def test_length_sample_counts_in_help_are_minima(kind: str):
    code, output = run_cli(KpexCLI().main, ['kpex', 'calibrate', f'fit-{kind}', '--help'])
    assert code == 0, output
    assert 'at least three training lengths' in ' '.join(output.split()), output
