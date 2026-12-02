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

"""Report publication and CLI evidence handling shared by all five fitters."""

import errno
import importlib
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, Tuple

import pytest
from google.protobuf.message import Message

from kpex.calibration import artifacts
from kpex.calibration.fit_evidence import RefinementSettings, add_refinement_sensitivity
from kpex.calibration.fit_report import sensitivity_sample
from kpex.calibration.qualification import qualify_study
from kpex.calibration.validation import CalibrationError
from kpex.kpex_cli import KpexCLI
from kpex.tech_info import TechInfo
from kpex_protobuf.kpex.calibration.fit_pb2 import CalibrationFitRefinementCoverage as Coverage
from kpex_protobuf.kpex.calibration.fringe_fit_pb2 import CalibrationFringeFitReport
from kpex_protobuf.kpex.calibration.length_fit_pb2 import CalibrationLengthFitReport
from kpex_protobuf.kpex.calibration.overlap_fit_pb2 import CalibrationOverlapFitReport
from kpex_protobuf.kpex.calibration.sidewall_fit_pb2 import CalibrationSidewallFitReport
from kpex_protobuf.kpex.calibration.substrate_fit_pb2 import CalibrationSubstrateFitReport
from kpex_protobuf.kpex.calibration.qualification_pb2 import CalibrationRefinementAxis as Axis
from tests.common.calibration_study import make_study, mock_solver
from tests.common.cli_runner import run_cli
from tests.common.numeric_assertions import approx


FITTERS = [
    ('length', 'length_report', 'fit_qualified_lengths', CalibrationLengthFitReport, ()),
    ('overlap', 'overlap_report', 'fit_qualified_overlap', CalibrationOverlapFitReport, ()),
    ('substrate', 'substrate_report', 'fit_qualified_substrate', CalibrationSubstrateFitReport, ()),
    ('sidewall', 'sidewall_report', 'fit_qualified_sidewall', CalibrationSidewallFitReport,
     ('--validation-gaps-um', '0.2')),
    ('fringe', 'fringe_report', 'fit_qualified_fringe', CalibrationFringeFitReport,
     ('--validation-offsets-um', '0')),
]


@pytest.fixture(params=FITTERS, ids=[item[0] for item in FITTERS])
def fitter(request: pytest.FixtureRequest) -> Tuple:
    return request.param


def _cli(kind: str, study: Path, qualification: Path, output: Path, extra: Tuple[str, ...]
         ) -> Tuple[int, str]:
    return run_cli(KpexCLI().main, [
        'kpex', 'calibrate', f'fit-{kind}', '--study', str(study), '--qualification', str(qualification),
        '--residual-budget-f', '1e-17', '--out-dir', str(output), *extra,
    ])


def test_fit_publication_checks_evidence_and_preserves_failed_write_artifacts(
        fitter: Tuple, tmp_path: Path, tech_info: TechInfo, pattern_data: Dict[str, Any],
        monkeypatch: pytest.MonkeyPatch):
    kind, module_name, _, schema, extra = fitter
    # One verified case deliberately cannot support any fit. Publication must
    # preserve rejection evidence and check hashes just as for accepted reports.
    # Numerical solving is unrelated to these write failures; retain real I/O,
    # collection and qualification, replacing only the expensive solver/export.
    data = dict(pattern_data, patterns=[pattern_data['patterns'][1]])
    mock_solver(monkeypatch, lambda case, variant: [[9e-9, -2e-9, -1e-9],
                                                  [-2e-9, 8e-9, -2e-9], [-1e-9, -2e-9, 9e-9]])
    _, study = make_study(tmp_path, tech_info, data, fake=True)
    qualification = qualify_study(study, tmp_path / 'qualified').report_path
    output = tmp_path / 'baseline'
    code, text = _cli(kind, study, qualification, output, extra)
    assert code == 1, text
    report = artifacts.read_message(output / f'fit-{kind}.pb.json', schema())
    fit = report.fits[0] if kind == 'length' else report.fit
    assert fit.status == fit.REJECTED and fit.diagnostics

    # Catch a byte change after verification, including semantically harmless
    # whitespace: the published provenance must name exactly the checked bytes.
    module = importlib.import_module('kpex.calibration.' +
                                     ('rectangle_report' if kind in ('overlap', 'substrate') else module_name))
    read_verified = module.read_verified_qualification
    original = qualification.read_bytes()

    def changed_evidence(study_path: Path, qualification_path: Path) -> Tuple:
        result = read_verified(study_path, qualification_path)
        qualification_path.write_bytes(original + b'\n')
        return result

    with monkeypatch.context() as patch:
        patch.setattr(module, 'read_verified_qualification', changed_evidence)
        output = tmp_path / 'changed'
        code, text = _cli(kind, study, qualification, output, extra)
        assert code == 2 and 'changed during fitting' in text, text
        assert not output.exists()
    qualification.write_bytes(original)

    # A failed publication removes an empty output directory, but never removes
    # evidence created concurrently. Neither path may replace the original error.
    for keep_evidence in (False, True):
        output = tmp_path / f'write-failed-{keep_evidence}'
        with monkeypatch.context() as patch:
            def failed_link(source: Path, target: Path):
                assert target == output / f'fit-{kind}.pb.json'
                if keep_evidence:
                    (output / 'concurrent-evidence.txt').write_text('preserve', encoding='utf-8')
                raise OSError(errno.ENOSPC, 'disk full during report publication')

            patch.setattr(artifacts.os, 'link', failed_link)
            code, text = _cli(kind, study, qualification, output, extra)
            assert code == 2 and 'disk full during report publication' in text, text
            if keep_evidence:
                assert [p.name for p in output.iterdir()] == ['concurrent-evidence.txt']
                assert (output / 'concurrent-evidence.txt').read_text(encoding='utf-8') == 'preserve'
            else:
                assert not output.exists()


@pytest.mark.parametrize('accepted', [True, False])
def test_cli_keeps_series_and_axis_context_for_incomplete_coverage(
        fitter: Tuple, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, accepted: bool):
    kind, module_name, function_name, schema, extra = fitter
    report = schema()
    fit = report.fits.add(case_ids=['training', 'holdout']) if kind == 'length' else report.fit
    fit.status = fit.ACCEPTED if accepted else fit.REJECTED
    if not accepted:
        fit.diagnostics.append('refit rejected')
    sensitivities = fit.refinement_sensitivity if kind == 'length' else report.refinement_sensitivity
    sensitivities.add(axis=Axis.ADAPTIVE_MESH_REFINEMENT, coverage=Coverage.NOT_PROVIDED,
                      diagnostic='missing optional evidence')
    sensitivities.add(axis=Axis.INITIAL_MESH_MAX_AREA, coverage=Coverage.PARTIAL,
                      diagnostic='incomplete example')
    sensitivities.add(axis=Axis.DOMAIN_MARGIN, coverage=Coverage.COMPLETE,
                      diagnostic='complete evidence must not be reported as missing')

    def fitted(*args: Any, **kwargs: Any) -> Tuple[Path, Message]:
        return tmp_path / f'fit-{kind}.pb.json', report

    monkeypatch.setattr(importlib.import_module('kpex.calibration.' + module_name), function_name, fitted)
    code, text = _cli(kind, tmp_path / 'study', tmp_path / 'qualification', tmp_path / 'fit', extra)
    assert code == (0 if accepted else 1), text
    prefix = 'Length series training, holdout, ' if kind == 'length' else ''
    assert prefix + 'ADAPTIVE_MESH_REFINEMENT: missing optional evidence' in text
    assert prefix + 'INITIAL_MESH_MAX_AREA: incomplete example' in text
    assert 'complete evidence must not be reported' not in text
    assert ('refit rejected' in text) == (not accepted)


@pytest.mark.parametrize('sign', [-1, 0, 1])
def test_sensitivity_sample_preserves_signed_residual_change(sign: int):
    sample = sensitivity_sample('holdout', 2e-15, 2e-15 + sign * 3e-18, -1e-18)
    assert sample.case_id == 'holdout'
    assert sample.solver_coupling_ab_f == 2e-15
    # The allowance is only floating-point subtraction noise, far below 1 aF.
    assert sample.residual_f == pytest.approx(sign * 3e-18, abs=1e-30)
    assert sample.residual_change_f == pytest.approx(sign * 3e-18 + 1e-18, abs=1e-30)


def test_refinement_failure_retains_samples_and_continues_other_settings(
        fitter: Tuple, monkeypatch: pytest.MonkeyPatch):
    kind, _, _, schema, _ = fitter
    report = schema()
    fit = report.fits.add() if kind == 'length' else report.fit
    sensitivities = fit.refinement_sensitivity if kind == 'length' else report.refinement_sensitivity
    settings = RefinementSettings(Axis.INITIAL_MESH_MAX_AREA, Coverage.COMPLETE, (), True,
                                 Fraction(1, 4), (Fraction(2), Fraction(3, 4)),
                                 {'holdout': {Fraction(2): 1e-15, Fraction(3, 4): 2e-15}})
    monkeypatch.setattr('kpex.calibration.fit_evidence.refinement_settings', lambda *args: iter([settings]))

    def refit(couplings: Dict[str, float], level: Message):
        value = couplings['holdout']
        level.validation_samples.append(sensitivity_sample('holdout', value, value + 1e-18, 0))
        if value == 1e-15:
            raise CalibrationError('model-specific rejection after recording evidence')
        level.max_abs_training_residual_f = 0

    add_refinement_sensitivity(sensitivities, fit.diagnostics, [], {}, 'fastercap', 1e-17, refit)
    coarse, fine = sensitivities[0].levels
    assert coarse.parameter_value == 2 and fine.parameter_value == 0.75
    assert coarse.validation_samples[0].solver_coupling_ab_f == 1e-15
    assert fine.validation_samples[0].solver_coupling_ab_f == 2e-15
    assert coarse.validation_samples[0].residual_f == approx(1e-18, rel=1e-12)
    assert 'model-specific rejection' in coarse.diagnostic
    assert not fine.diagnostic
    assert list(fit.diagnostics) == [
        'INITIAL_MESH_MAX_AREA at 2: model-specific rejection after recording evidence',
    ]
