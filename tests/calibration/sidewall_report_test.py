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

"""Sidewall reports preserve evidence, gap holdouts and the full-pair capacitance convention."""

from copy import deepcopy
from pathlib import Path
from typing import Callable, Optional, Tuple, List

from google.protobuf.json_format import MessageToDict
import pytest

from kpex.calibration.artifacts import read_message, write_message
from kpex.calibration.qualification import qualify_study
from kpex.calibration.fit_evidence import read_verified_qualification
from kpex.calibration.sidewall_report import _observations, fit_qualified_sidewall, validation_gaps
from kpex.calibration.validation import CalibrationError
from kpex.kpex_cli import KpexCLI
from kpex.tech_info import TechInfo
from kpex_protobuf.kpex.calibration.patterns_pb2 import PatternSetSpecification, TRAINING, VALIDATION
from kpex_protobuf.kpex.calibration.qualification_pb2 import (
    CalibrationRefinementAxis as Axis,
    CalibrationQualificationStatus as Status,
    CalibrationQualificationStudy,
)
from kpex_protobuf.kpex.calibration.sidewall_fit_pb2 import CalibrationSidewallFitReport
from tests.common.numeric_assertions import approx
from tests.common.calibration_study import make_study, mock_solver, fit_study, assert_circuit_coupling
from tests.common.cli_runner import run_cli
from tests.common.ngspice import ngspice_port_admittance, requires_ngspice
from tests.common.xyce import xyce_port_admittance, requires_xyce
from tests.common.vacask import vacask_port_admittance, requires_vacask


def study(
    root: Path,
    tech: TechInfo,
    monkeypatch: pytest.MonkeyPatch,
    *,
    gaps: Tuple[str, ...] = ('0.2', '0.4', '0.8', '1.2'),
    variant_error: Optional[str] = None,
    missing_target: bool = False,
    offset: float = 0.1,
    largest_gap_relative_error: float = 0.0,
    held_out_length_error_f: float = 0.0,
) -> Tuple[CalibrationQualificationStudy, Path]:
    specification = PatternSetSpecification(schema_version=1, grid_um='0.001', fringe_scale_mode='HALO_NORMALIZED')
    target = specification.targets.add(id='sidewall').sidewall
    target.layer.canonical_layer = 'routing2'
    target.layer.process_profile = 'M2'
    target.parameters.extend(['COEFFICIENT', 'OFFSET'])
    geometries = {}
    for index, gap in enumerate(gaps):
        for length in (2, 4, 6, 8):
            name = f'gap{index}_length{length}'
            geometries[name] = (float(gap), length)
            pattern = specification.patterns.add(
                id=name,
                width_um='0.4',
                length_um=str(length),
                role=VALIDATION if length == 6 else TRAINING,
                target_ids=[] if missing_target else ['sidewall'],
            )
            pattern.parallel_wires.layer = 'M2'
            pattern.parallel_wires.gap_um = gap

    def matrix(case_id: str, variant: str) -> List[List[float]]:
        gap, length = geometries[case_id]
        # Independent passive network. The production integration helpers are not used.
        effective = gap + offset if offset > -gap / 2 else gap / 2
        factor = 1 + largest_gap_relative_error if gap == max(map(float, gaps)) else 1
        coupling = factor * 3e-17 * length / effective + (1 + gap) * 1e-18
        if gap == 0.4 and length == 6:
            coupling += held_out_length_error_f
        if variant == variant_error and gap == 1.2:
            coupling += 1e-19 * length
        coupling /= 1e-6  # FasterCap's historical output scale, decoded by the real collector.
        return [[9e-9, -2e-9, -coupling], [-2e-9, 8e-9, -2e-9], [-coupling, -2e-9, 9e-9]]

    if missing_target:
        del specification.targets[:]
    mock_solver(monkeypatch, matrix)
    return make_study(
        root,
        tech,
        MessageToDict(specification, preserving_proto_field_name=True),
        fake=True,
        case_count=len(specification.patterns),
    )


def test_verified_sidewall_cli_and_refinements(
    tmp_path: Path, targeted_technology: TechInfo, monkeypatch: pytest.MonkeyPatch
):
    evidence, _ = study(tmp_path, targeted_technology, monkeypatch)
    code, output, report, qualification = fit_study(
        evidence, tmp_path, 'sidewall', 'sidewall', ('--validation-gaps-um', '1.200')
    )
    assert code == 0, output
    assert report.fit.status == report.fit.ACCEPTED
    assert report.validation_gaps_um == ['1.2']
    assert len(report.case_technologies) == 16
    assert report.width_um == '0.4' and report.target.id == 'sidewall'
    assert report.fit.coefficient_f == approx(3e-17, rel=1e-6)
    assert report.fit.separation_offset_um == pytest.approx(0.1, abs=1e-7)
    assert len(report.fit.training_samples) == 9 and len(report.fit.validation_samples) == 7
    assert len([item for item in report.fit.validation_samples if item.gap_role == VALIDATION]) == 4
    assert len(report.refinement_sensitivity) == 4
    domain = next(item for item in report.refinement_sensitivity if item.axis == Axis.DOMAIN_MARGIN)
    assert domain.reference_parameter_value == 8
    assert [level.parameter_value for level in domain.levels] == [2, 4]
    for sensitivity in report.refinement_sensitivity:
        for level in sensitivity.levels:
            assert level.coefficient_f == approx(3e-17, rel=1e-6)
            assert level.separation_offset_um == pytest.approx(0.1, abs=1e-7)
    assert read_message(tmp_path / 'sidewall-fit/fit-sidewall.pb.json', CalibrationSidewallFitReport()) == report


@pytest.mark.parametrize('kind', ['missing-target', 'missing-gap', 'few-gaps', 'ambiguous-offset'])
def test_unusable_verified_evidence_writes_rejected_report(
    tmp_path: Path, targeted_technology: TechInfo, monkeypatch: pytest.MonkeyPatch, kind: str
):
    gaps = ('0.2', '0.4', '1.2') if kind == 'few-gaps' else ('0.2', '0.4', '0.8', '1.2')
    evidence, _ = study(
        tmp_path,
        targeted_technology,
        monkeypatch,
        gaps=gaps,
        missing_target=kind == 'missing-target',
        offset=0 if kind == 'ambiguous-offset' else 0.1,
    )
    validation = '1.3' if kind == 'missing-gap' else '1.2'
    code, output, report, _ = fit_study(
        evidence, tmp_path, 'sidewall', 'rejected', ('--validation-gaps-um', validation)
    )
    assert code == 1, output
    assert report.fit.status == report.fit.REJECTED
    assert report.fit.diagnostics and len(report.case_technologies) == 4 * len(gaps)
    assert not report.fit.HasField('coefficient_f')
    assert not report.fit.HasField('separation_offset_um')


@pytest.mark.parametrize('values', [[], ['0'], ['-1'], ['nan'], ['inf'], ['1/2'], ['1.2', '1.200'], ['1e-9999']])
def test_invalid_gap_declarations(values: List[str]):
    with pytest.raises(CalibrationError, match='finite positive decimals'):
        validation_gaps(values)


def test_cli_invalid_gap_fails_before_reading_study(tmp_path: Path):
    code, output = run_cli(
        KpexCLI().main,
        [
            'kpex',
            'calibrate',
            'fit-sidewall',
            '--study',
            'absent',
            '--qualification',
            'absent',
            '--residual-budget-f',
            '1e-17',
            '--out-dir',
            str(tmp_path / 'out'),
            '--validation-gaps-um',
            'nan',
        ],
    )
    assert code == 2 and 'finite positive decimals' in output
    assert not (tmp_path / 'out').exists()


def test_changed_qualification_is_usage_error(
    tmp_path: Path, targeted_technology: TechInfo, monkeypatch: pytest.MonkeyPatch
):
    evidence, path = study(tmp_path, targeted_technology, monkeypatch)
    result = qualify_study(path, tmp_path / 'qualified')
    result.report.cases[0].reference_matrix.rows[0].values[0] *= 2
    write_message(result.report_path, result.report, replace=True)
    with pytest.raises(CalibrationError):
        fit_qualified_sidewall(path, result.report_path, tmp_path / 'bad', 1e-17, ['1.2'])
    assert not (tmp_path / 'bad').exists()


@pytest.mark.slow
@pytest.mark.parametrize(
    'simulator',
    [
        pytest.param(ngspice_port_admittance, marks=requires_ngspice, id='ngspice'),
        pytest.param(xyce_port_admittance, marks=requires_xyce, id='Xyce'),
        pytest.param(vacask_port_admittance, marks=requires_vacask, id='VACASK'),
    ],
)
def test_held_out_gap_matches_independent_circuit(
    tmp_path: Path, targeted_technology: TechInfo, monkeypatch: pytest.MonkeyPatch, simulator: Callable
):
    evidence, _ = study(tmp_path, targeted_technology, monkeypatch)
    code, output, report, _ = fit_study(evidence, tmp_path, 'sidewall', 'circuit', ('--validation-gaps-um', '1.2'))
    assert code == 0, output
    held = next(item for item in report.fit.validation_samples if item.gap_role == VALIDATION and item.length_um == 6)
    expected = 3e-17 * 6 / 1.3 + 2.2e-18
    assert_circuit_coupling(tmp_path, simulator, expected, held.predicted_coupling_f)


def test_refinement_refit_checks_gap_budget(
    tmp_path: Path, targeted_technology: TechInfo, monkeypatch: pytest.MonkeyPatch
):
    evidence, path = study(tmp_path, targeted_technology, monkeypatch, variant_error='mesh-medium')
    qualification = qualify_study(path, tmp_path / 'qualified')
    assert all(case.status == Status.STABILIZED for case in qualification.report.cases)
    _, report = fit_qualified_sidewall(path, qualification.report_path, tmp_path / 'fit', 1e-20, ['1.2'])
    assert report.fit.status == report.fit.REJECTED
    assert report.fit.HasField('coefficient_f')
    sensitivity = next(item for item in report.refinement_sensitivity if item.axis == Axis.INITIAL_MESH_MAX_AREA)
    assert any('budget' in level.diagnostic for level in sensitivity.levels)


def test_sidewall_identity_and_halo_boundaries(
    tmp_path: Path, targeted_technology: TechInfo, monkeypatch: pytest.MonkeyPatch
):
    _, path = study(tmp_path, targeted_technology, monkeypatch)
    qualification = qualify_study(path, tmp_path / 'qualified')
    _, verified = read_verified_qualification(path, qualification.report_path)

    # The halo includes its endpoint. Geometry beyond it has no corresponding
    # analytical sidewall interaction and cannot constrain that table row.
    for halo, accepted in ((1.199, False), (1.2, True), (1.201, True)):
        evaluation = deepcopy(verified)
        for reference in evaluation.references.values():
            reference.run.preparation.technology_side_halo_um = halo
        if accepted:
            assert len(_observations(CalibrationSidewallFitReport(), evaluation)[0]) == 16
        else:
            with pytest.raises(CalibrationError, match='side halo'):
                _observations(CalibrationSidewallFitReport(), evaluation)

    # Physically different widths must not silently become extra gap samples.
    evaluation = deepcopy(verified)
    reference = next(iter(evaluation.references.values()))
    reference.pattern.dimensions_grid.width += 1
    with pytest.raises(CalibrationError, match='width'):
        _observations(CalibrationSidewallFitReport(), evaluation)

    # The same declared parameters in a different order mean the same target.
    # Detach one case's run: preparation objects are shared by other cases.
    evaluation = deepcopy(verified)
    name = next(iter(evaluation.references))
    reference = deepcopy(evaluation.references[name])
    evaluation.references[name] = reference
    parameters = reference.run.preparation.targets[0].sidewall.parameters
    original = list(parameters)
    del parameters[:]
    parameters.extend(reversed(original))
    assert len(_observations(CalibrationSidewallFitReport(), evaluation)[0]) == 16


def test_near_clamp_ambiguity_is_rejected_by_cli_with_fitted_evidence(
    tmp_path: Path, targeted_technology: TechInfo, monkeypatch: pytest.MonkeyPatch
):
    evidence, _ = study(tmp_path, targeted_technology, monkeypatch, gaps=('0.2', '0.4', '0.6', '0.8'),
                        offset=0.0, largest_gap_relative_error=-0.001)
    code, output, report, _ = fit_study(evidence, tmp_path, 'sidewall', 'ambiguous',
        ('--validation-gaps-um', '0.6', '--residual-budget-f', '1e-18'))
    assert code == 1, output
    assert report.fit.status == report.fit.REJECTED
    assert report.fit.coefficient_f == pytest.approx(1.5e-17, rel=1e-6, abs=0.0)
    assert any('fully clamped' in text and 'budget' in text for text in report.fit.diagnostics)
    assert len(report.fit.training_samples) == 9 and len(report.fit.validation_samples) == 7


def test_rejected_length_validation_keeps_report_evidence(
    tmp_path: Path, targeted_technology: TechInfo, monkeypatch: pytest.MonkeyPatch
):
    evidence, _ = study(tmp_path, targeted_technology, monkeypatch, held_out_length_error_f=2e-17)
    code, output, report, _ = fit_study(evidence, tmp_path, 'sidewall', 'rejected-length',
                                       ('--validation-gaps-um', '1.2'))
    assert code == 1, output
    assert report.fit.status == report.fit.REJECTED
    assert report.fit.HasField('coefficient_f') and report.fit.HasField('separation_offset_um')
    assert report.fit.coefficient_f == pytest.approx(3e-17, rel=1e-6, abs=0.0)
    assert len(report.fit.gaps) == 4
    assert len(report.fit.training_samples) == 9 and len(report.fit.validation_samples) == 7
    bad = next(item for item in report.fit.validation_samples if item.case_id == 'gap1_length6')
    assert bad.residual_f == pytest.approx(-2e-17, rel=1e-6, abs=0.0)
    assert any('held_out_residual' in text for text in report.fit.diagnostics)
