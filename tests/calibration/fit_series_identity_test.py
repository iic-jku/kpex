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
"""Fit identity follows physical geometry, independently of grid and target bindings."""

from pathlib import Path
from typing import Callable, List

import pytest
from google.protobuf.json_format import MessageToDict, ParseDict

from kpex.tech_info import TechInfo
from kpex_protobuf.kpex.calibration.patterns_pb2 import PatternSetSpecification
from kpex_protobuf.kpex.calibration.qualification_pb2 import (
    CalibrationQualificationStudy, CalibrationQualificationStatus as Status, CalibrationRefinementAxis as Axis,
)
from kpex_protobuf.kpex.calibration.coefficients_pb2 import HALO_NORMALIZED, SidewallTarget
from tests.common.calibration_study import (
    append_study, assert_circuit_coupling, fit_study, make_study, mock_solver,
    overlap_patterns_and_coupling, wire_patterns_and_coupling,
)
from tests.common.ngspice import ngspice_port_admittance, requires_ngspice
from tests.common.xyce import xyce_port_admittance, requires_xyce
from tests.common.vacask import vacask_port_admittance, requires_vacask


def _mixed_study(root: Path, technology: TechInfo, monkeypatch: pytest.MonkeyPatch, kind: str,
                  *, second_width_um: str = '0.4', second_margin_um: str = '8',
                  bindings: str = 'same') -> CalibrationQualificationStudy:
    if kind == 'length':
        patterns, coupling = wire_patterns_and_coupling()
        original = PatternSetSpecification(schema_version=1, grid_um='0.001', fringe_scale_mode=HALO_NORMALIZED)
        for data in patterns:
            pattern = original.patterns.add()
            ParseDict(data, pattern)
            pattern.parallel_wires.layer = 'M2'
    else:
        original, coupling = overlap_patterns_and_coupling()
    mock_solver(monkeypatch, coupling)
    combined = CalibrationQualificationStudy(schema_version=1)
    for index, grid in enumerate(('0.001', '0.0005')):
        spec = PatternSetSpecification()
        spec.CopyFrom(original)
        spec.grid_um = grid
        selected = original.patterns[:2] if index == 0 else original.patterns[2:]
        del spec.patterns[:]
        spec.patterns.extend(selected)
        if kind == 'length':
            target = spec.targets.add(id='sidewall')
            target.sidewall.layer.canonical_layer = 'routing2'
            target.sidewall.layer.process_profile = 'M2'
            target.sidewall.parameters.append(SidewallTarget.COEFFICIENT)
            if index and bindings in ('different', 'conflict'):
                target.sidewall.parameters[:] = [SidewallTarget.OFFSET]
                if bindings == 'different':
                    target.id = 'offset'
            for pattern in spec.patterns:
                if index:
                    pattern.width_um = second_width_um
                if not (index and bindings == 'partial'):
                    pattern.target_ids[:] = [target.id]
            if index and bindings == 'partial':
                del spec.targets[:]
        group = f'group_{index}'
        directory = root / group
        directory.mkdir()
        study, _ = make_study(directory, technology, MessageToDict(spec, preserving_proto_field_name=True),
                              fake=True, case_count=len(spec.patterns),
                              domain_margins_um=('2', '4', second_margin_um if index else '8'))
        append_study(combined, study, group)
    return combined


@pytest.mark.parametrize('kind', ['length', 'overlap'])
def test_equal_physical_geometry_fits_across_grids(tmp_path: Path, targeted_technology: TechInfo,
                                                   monkeypatch: pytest.MonkeyPatch, kind: str):
    study = _mixed_study(tmp_path, targeted_technology, monkeypatch, kind)
    code, output, report, evidence = fit_study(study, tmp_path, kind, 'mixed-grid')
    assert all(case.status == Status.STABILIZED for case in evidence.cases)
    assert code == 0, output
    fit = report.fits[0] if kind == 'length' else report.fit
    assert fit.status == fit.ACCEPTED
    sensitivity = fit.refinement_sensitivity if kind == 'length' else report.refinement_sensitivity
    domain, = [item for item in sensitivity if item.axis == Axis.DOMAIN_MARGIN]
    assert domain.reference_parameter_value == 8
    assert [level.parameter_value for level in domain.levels] == [2, 4]
    if kind == 'length':
        assert len(report.fits) == 1
        assert fit.series.width_um == '0.4' and fit.series.gap_um == '0.2'
        assert fit.distributed_coupling_f_per_um == pytest.approx(2e-16, abs=1e-29)
        assert fit.end_correction_f == pytest.approx(1e-16, abs=1e-29)
    else:
        assert fit.area_coupling_f_per_um2 == pytest.approx(1e-16, abs=1e-29)
        assert fit.edge_coupling_f_per_um == pytest.approx(2e-17, abs=1e-29)
        assert fit.constant_offset_f == pytest.approx(-4e-17, abs=1e-29)


@pytest.mark.parametrize('width_um', ['0.3995', '0.4005'])
def test_one_grid_step_width_difference_stays_separate(tmp_path: Path, targeted_technology: TechInfo,
                                                       monkeypatch: pytest.MonkeyPatch, width_um: str):
    # Just below/above the common width: exact equality must not become fuzzy matching.
    study = _mixed_study(tmp_path, targeted_technology, monkeypatch, 'length', second_width_um=width_um)
    code, output, report, evidence = fit_study(study, tmp_path, 'length', 'different-width')
    assert all(case.status == Status.STABILIZED for case in evidence.cases)
    assert code == 1, output
    assert len(report.fits) == 2
    assert {fit.series.width_um for fit in report.fits} == {'0.4', width_um}
    assert all(fit.status == fit.REJECTED for fit in report.fits)


@pytest.mark.parametrize('kind', ['length', 'overlap'])
@pytest.mark.parametrize('margin_um', ['7.9995', '8.0005'])
def test_distinct_physical_reference_margins_reject_fit(tmp_path: Path, targeted_technology: TechInfo,
                                                        monkeypatch: pytest.MonkeyPatch, kind: str,
                                                        margin_um: str):
    # One fine-grid step below/above the common margin must remain a real difference.
    study = _mixed_study(tmp_path, targeted_technology, monkeypatch, kind, second_margin_um=margin_um)
    code, output, report, evidence = fit_study(study, tmp_path, kind, 'different-reference-margin')
    assert all(case.status == Status.STABILIZED for case in evidence.cases)
    assert code == 1, output
    fit = report.fits[0] if kind == 'length' else report.fit
    assert fit.status == fit.REJECTED
    assert 'reference' in output
    coefficient = 'distributed_coupling_f_per_um' if kind == 'length' else 'area_coupling_f_per_um2'
    assert not fit.HasField(coefficient)


@pytest.mark.parametrize('bindings,expected_ids', [('partial', ['sidewall']),
                                                   ('different', ['offset', 'sidewall'])])
def test_target_bindings_do_not_split_length_series(tmp_path: Path, targeted_technology: TechInfo,
                                                     monkeypatch: pytest.MonkeyPatch, bindings: str,
                                                     expected_ids: List[str]):
    study = _mixed_study(tmp_path, targeted_technology, monkeypatch, 'length', bindings=bindings)
    code, output, report, _ = fit_study(study, tmp_path, 'length', 'bindings')
    assert code == 0, output
    fit, = report.fits
    assert fit.status == fit.ACCEPTED
    assert [target.id for target in fit.series.targets] == expected_ids
    assert set(fit.case_ids) == {'wire_4', 'wire_8', 'wire_12', 'wire_16'}


def test_conflicting_target_ids_reject_one_complete_series(tmp_path: Path, targeted_technology: TechInfo,
                                                           monkeypatch: pytest.MonkeyPatch):
    study = _mixed_study(tmp_path, targeted_technology, monkeypatch, 'length', bindings='conflict')
    code, output, report, _ = fit_study(study, tmp_path, 'length', 'conflicting-bindings')
    assert code == 1 and 'different targets with the same ID: sidewall' in output, output
    fit, = report.fits
    assert fit.status == fit.REJECTED
    assert len(fit.case_ids) == 4 and len(fit.case_technologies) == 4
    assert len(fit.series.targets) == 2
    assert not fit.HasField('distributed_coupling_f_per_um')


@pytest.mark.slow
@pytest.mark.parametrize('kind', ['length', 'overlap'])
@pytest.mark.parametrize('simulator', [pytest.param(ngspice_port_admittance, marks=requires_ngspice, id='ngspice'),
                                     pytest.param(xyce_port_admittance, marks=requires_xyce, id='Xyce'),
                                     pytest.param(vacask_port_admittance, marks=requires_vacask, id='VACASK')])
def test_mixed_grid_fit_predicts_independent_circuit(tmp_path: Path, targeted_technology: TechInfo,
                                                     monkeypatch: pytest.MonkeyPatch, kind: str,
                                                     simulator: Callable):
    study = _mixed_study(tmp_path, targeted_technology, monkeypatch, kind)
    code, output, report, _ = fit_study(study, tmp_path, kind, 'mixed-grid-circuit')
    assert code == 0, output
    fit = report.fits[0] if kind == 'length' else report.fit
    held, = fit.validation_samples
    coupling_f = 2e-16 * 12 + 1e-16 if kind == 'length' else 1e-16 * 3 * 6 + 2e-17 * 2 * (3 + 6) - 4e-17
    assert_circuit_coupling(tmp_path, simulator, coupling_f, held.predicted_coupling_f)
