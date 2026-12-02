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
"""Qualification boundaries preserve strict input and numerical evidence contracts."""

from dataclasses import replace
import math
from pathlib import Path
from typing import Any, Dict, Tuple
from unittest import mock

import pytest

from kpex.calibration import qualification
from kpex.calibration.artifacts import write_message
from kpex.calibration.fit_evidence import qualified_couplings
from kpex.calibration.qualification import _refinement, _validated_study
from kpex.calibration.qualification_evidence import QualificationMeasurement, read_collection, read_measurement
from kpex.calibration.validation import CalibrationError
from kpex.fastercap.calibration_backend import controls_message
from kpex.kpex_cli import KpexCLI
from kpex.tech_info import TechInfo
from kpex_protobuf.kpex.calibration.qualification_pb2 import (
    CalibrationQualificationStudy, CalibrationQualificationTolerance, CalibrationQualificationCaseResult,
    CalibrationQualificationStatus as Status, CalibrationRefinementAxis as Axis,
)
from kpex_protobuf.kpex.result.capacitance_matrix_pb2 import MaxwellCapacitanceMatrix as Matrix
from tests.common.calibration_study import make_study, mock_solver
from tests.common.cli_runner import run_cli


@pytest.mark.parametrize('kind,value', [
    ('schema', 0), ('schema', 2),
    *[('floor', value) for value in (0, -1e-18, math.nan, math.inf, -math.inf)],
    *[('relative', value) for value in (-math.ulp(0.0), 1, math.nextafter(1, math.inf), math.nan, math.inf)],
    ('duplicate-collection', None), ('duplicate-case', None), ('unknown-reference', None),
    ('unknown-level', None), ('duplicate-level', None), ('reference-not-last', None), ('duplicate-axis', None),
])
def test_invalid_study_stops_before_collection_io(tmp_path: Path, kind: str, value: Any):
    study = CalibrationQualificationStudy(schema_version=1,
        tolerance=CalibrationQualificationTolerance(absolute_floor_f=1e-18, relative_tolerance=0))
    for name in ('coarse', 'medium', 'reference'):
        item = study.collections.add(id=name).collection
        item.path, item.sha256 = f'{name}.pb.json', '0' * 64
    case = study.cases.add(case_id='plate', reference_collection_id='reference')
    series = case.refinements.add(axis=Axis.LINEAR_SOLVER_TOLERANCE,
                                 collection_ids=['coarse', 'medium', 'reference'])
    if kind == 'schema':
        study.schema_version = value
    elif kind == 'floor':
        study.tolerance.absolute_floor_f = value
    elif kind == 'relative':
        study.tolerance.relative_tolerance = value
    elif kind == 'duplicate-collection':
        study.collections.add().CopyFrom(study.collections[0])
    elif kind == 'duplicate-case':
        study.cases.add().CopyFrom(case)
    elif kind == 'unknown-reference':
        case.reference_collection_id = 'missing'
    elif kind == 'unknown-level':
        series.collection_ids[0] = 'missing'
    elif kind == 'duplicate-level':
        series.collection_ids[0] = 'medium'
    elif kind == 'reference-not-last':
        series.collection_ids[:] = ['reference', 'coarse', 'medium']
    elif kind == 'duplicate-axis':
        case.refinements.add().CopyFrom(series)
    else:
        raise AssertionError(kind)
    path = write_message(tmp_path / 'invalid.pb.json', study)
    with mock.patch.object(qualification, 'verify_artifacts') as verify:
        code, output = run_cli(KpexCLI().main, [
            'kpex', 'calibrate', 'qualify', '--study', str(path), '--out-dir', str(tmp_path / 'out'),
        ])
    assert code == 2, output
    assert verify.call_count == 0
    assert not (tmp_path / 'out').exists()


@pytest.fixture
def evidence(tmp_path: Path, tech_info: TechInfo, pattern_data: Dict[str, Any],
             monkeypatch: pytest.MonkeyPatch) -> Tuple[CalibrationQualificationStudy, Dict[str, QualificationMeasurement]]:
    mock_solver(monkeypatch, lambda case, variant: [[5e-9, -2e-9, -1e-9],
                                                  [-2e-9, 6e-9, -3e-9], [-1e-9, -3e-9, 7e-9]])
    study, path = make_study(tmp_path, tech_info, pattern_data, fake=True, adaptive=True)
    measurements = {item.id: read_measurement(read_collection(path.parent / item.collection.path,
                                                           item.collection.sha256), 'plates')
                    for item in study.collections}
    return study, measurements


@pytest.mark.parametrize('where,status', [('below', Status.STABILIZED), ('at', Status.STABILIZED),
                                         ('above', Status.INCOMPLETE)])
def test_active_relative_budget_is_inclusive(
        evidence: Tuple[CalibrationQualificationStudy, Dict[str, QualificationMeasurement]], where: str, status: int):
    study, measurements = evidence
    # Powers of two make reference, relative budget and subtraction exact. The
    # adjacent representable coarse value crosses the comparison by one ULP.
    reference = 2.0**-40
    relative = 0.125
    boundary = reference * (1 + relative)
    coarse = {'below': math.nextafter(boundary, 0), 'at': boundary,
              'above': math.nextafter(boundary, math.inf)}[where]
    for name, measurement in measurements.items():
        # Changing a positive diagonal cannot manufacture a reciprocity defect.
        evaluation = measurement.record.evaluations[0]
        value = coarse if name == 'solver-coarse' else reference
        evaluation.measured_matrix.rows[0].values[0] = value
        index = list(evaluation.native_matrix.conductor_ids).index(evaluation.measured_matrix.conductor_ids[0])
        evaluation.native_matrix.rows[index].values[index] = value
    tolerance = CalibrationQualificationTolerance(absolute_floor_f=2.0**-60, relative_tolerance=relative)
    result = _refinement(study.cases[0].refinements[0], measurements['reference'], measurements, tolerance, [])
    assert result.status == status
    assert result.changes[0].within_budget == (status == Status.STABILIZED)
    assert result.changes[1].within_budget
    assert result.changes[0].entries[0].allowed_change_f == reference * relative


@pytest.mark.parametrize('axis', [Axis.LINEAR_SOLVER_TOLERANCE, Axis.INITIAL_MESH_MAX_AREA,
                                 Axis.ADAPTIVE_MESH_REFINEMENT, Axis.DOMAIN_MARGIN])
@pytest.mark.parametrize('neighbor', [0, 1])
def test_equal_neighboring_refinement_settings_are_incomplete(
        evidence: Tuple[CalibrationQualificationStudy, Dict[str, QualificationMeasurement]], axis: int, neighbor: int):
    study, measurements = evidence
    series = next(item for item in study.cases[0].refinements if item.axis == axis)
    left, right = (measurements[name] for name in series.collection_ids[neighbor:neighbor + 2])
    if axis == Axis.DOMAIN_MARGIN:
        left.run.preparation.domain_margin_grid = right.run.preparation.domain_margin_grid
    else:
        control = {Axis.LINEAR_SOLVER_TOLERANCE: 'gmres_tolerance',
                   Axis.INITIAL_MESH_MAX_AREA: 'mesh_max_area_um2',
                   Axis.ADAPTIVE_MESH_REFINEMENT: 'mesh_refinement'}[axis]
        options = controls_message(left.run.manifest.options.solver_controls)
        setattr(options, control, getattr(controls_message(right.run.manifest.options.solver_controls), control))
        left.run.manifest.options.solver_controls.Pack(options)
    result = _refinement(series, measurements['reference'], measurements, study.tolerance, [])
    assert result.status == Status.INCOMPLETE
    assert any('strictly ordered' in text for text in result.diagnostics), result


def test_repeated_run_hash_is_not_independent_evidence(
        evidence: Tuple[CalibrationQualificationStudy, Dict[str, QualificationMeasurement]]):
    study, measurements = evidence
    coarse, medium = measurements['solver-coarse'], measurements['solver-medium']
    measurements['solver-coarse'] = replace(coarse, run=replace(coarse.run, run_sha256=medium.run.run_sha256))
    result = _refinement(study.cases[0].refinements[0], measurements['reference'], measurements, study.tolerance, [])
    assert result.status == Status.INCOMPLETE
    assert 'Repeated solver run is not independent refinement evidence' in result.diagnostics


@pytest.mark.parametrize('count', [1, 2])
def test_insufficient_levels_do_not_create_refinement_changes(
        evidence: Tuple[CalibrationQualificationStudy, Dict[str, QualificationMeasurement]], count: int):
    study, measurements = evidence
    series = study.cases[0].refinements[0]
    series.collection_ids[:] = series.collection_ids[-count:]
    result = _refinement(series, measurements['reference'], measurements, study.tolerance, [])
    assert result.status == Status.INCOMPLETE and not result.changes
    assert 'At least three refinement levels are required' in result.diagnostics


@pytest.mark.parametrize('pair', [('A', 'B'), ('B', 'A')])
def test_fit_rejects_either_unresolved_coupling_direction(pair: Tuple[str, str]):
    case = CalibrationQualificationCaseResult(case_id='plate', status=Status.STABILIZED)
    case.reference_matrix.CopyFrom(Matrix(unit=Matrix.FARAD, index_convention=Matrix.CHARGE_ROWS,
        conductor_selection=Matrix.GROUNDED_PRINCIPAL_SUBMATRIX, conductor_ids=['A', 'B']))
    case.reference_matrix.rows.add(values=[5e-15, -1e-18])
    case.reference_matrix.rows.add(values=[-1e-18, 5e-15])
    case.unresolved_entries.add(charge_conductor_id=pair[0], excitation_conductor_id=pair[1])
    with pytest.raises(CalibrationError, match='below qualification resolution'):
        qualified_couplings(case)


@pytest.mark.parametrize('floor', [math.ulp(0.0), 1e-18, float.fromhex('0x1.fffffffffffffp+1023')])
@pytest.mark.parametrize('relative', [0.0, math.nextafter(1.0, 0.0)])
def test_finite_positive_floor_and_relative_bounds_are_valid(floor: float, relative: float):
    study = CalibrationQualificationStudy(schema_version=1,
        tolerance=CalibrationQualificationTolerance(absolute_floor_f=floor, relative_tolerance=relative))
    study.collections.add(id='reference')
    study.cases.add(case_id='plate', reference_collection_id='reference')
    _validated_study(study)
