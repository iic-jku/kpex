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

"""Selection errors precede measurement parsing; unavailable evidence stays per case."""

from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, Tuple
from unittest import mock

import pytest

from kpex.calibration import qualification
from kpex.calibration.artifacts import read_message, write_message
from kpex.calibration.qualification_evidence import QualificationMeasurement, QualificationRun
from kpex.kpex_cli import KpexCLI
from kpex.tech_info import TechInfo
from kpex_protobuf.kpex.calibration.qualification_pb2 import (
    CalibrationQualificationReport, CalibrationQualificationStatus as Status, CalibrationQualificationStudy,
)
from tests.common.calibration_study import make_study, mock_solver
from tests.common.cli_runner import run_cli


@pytest.fixture
def pair_study(tmp_path: Path, tech_info: TechInfo, pattern_data: Dict[str, Any],
               monkeypatch: pytest.MonkeyPatch) -> Tuple[CalibrationQualificationStudy, Path]:
    mock_solver(monkeypatch, lambda case, variant: [[5e-9, -2e-9, -1e-9],
                                                  [-2e-9, 6e-9, -3e-9], [-1e-9, -3e-9, 7e-9]])
    study, _ = make_study(tmp_path, tech_info, pattern_data, fake=True, case_count=2)
    for case in study.cases:
        case.coupling_pairs.add(first_conductor_id='A', second_conductor_id='substrate')
    return study, write_message(tmp_path / 'pairs.pb.json', study)


@pytest.mark.parametrize('unknown', ['unknown', 'a', '0'])
def test_invalid_pair_in_later_case_precedes_all_measurement_reads(
        pair_study: Tuple[CalibrationQualificationStudy, Path], tmp_path: Path, unknown: str):
    study, _ = pair_study
    # A late invalid selection must not spend time parsing earlier measurements.
    study.cases[1].coupling_pairs[0].first_conductor_id = unknown
    path = write_message(tmp_path / 'invalid-selection.pb.json', study)
    with mock.patch.object(qualification, 'read_measurement', wraps=qualification.read_measurement) as read:
        code, output = run_cli(KpexCLI().main, [
            'kpex', 'calibrate', 'qualify', '--study', str(path), '--out-dir', str(tmp_path / 'rejected'),
        ])
    assert code == 2, output
    assert "Case 'wires'" in output and f"conductor '{unknown}'" in output, output
    assert 'valid IDs: A, B, substrate' in output, output
    assert read.call_count == 0
    assert not (tmp_path / 'rejected').exists()


@pytest.mark.parametrize('collection_id', ['reference', 'domain-small'])
def test_pair_is_checked_against_every_referenced_preparation(
        pair_study: Tuple[CalibrationQualificationStudy, Path], tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch, collection_id: str):
    study, path = pair_study
    selected_path = path.parent / next(item.collection.path for item in study.collections
                                     if item.id == collection_id)
    original = qualification.read_collection

    def different_reference(path: Path, expected_hash: str) -> QualificationRun:
        run = original(path, expected_hash)
        if path != selected_path:
            return run
        preparation = type(run.preparation)()
        preparation.CopyFrom(run.preparation)
        # Isolate selection validation at the verified-preparation boundary.
        # The requested ID exists in the other collections, but not this one.
        preparation.cases[1].measurement.reference.profile = 'other_substrate'
        return replace(run, preparation=preparation)

    monkeypatch.setattr(qualification, 'read_collection', different_reference)
    with mock.patch.object(qualification, 'read_measurement', wraps=qualification.read_measurement) as read:
        code, output = run_cli(KpexCLI().main, [
            'kpex', 'calibrate', 'qualify', '--study', str(path), '--out-dir', str(tmp_path / 'rejected'),
        ])
    assert code == 2, output
    assert f"Case 'wires', collection '{collection_id}'" in output, output
    assert 'valid IDs: A, B, other_substrate' in output, output
    assert read.call_count == 0
    assert not (tmp_path / 'rejected').exists()


def test_unknown_case_lists_available_cases_before_reading_measurements(
        pair_study: Tuple[CalibrationQualificationStudy, Path], tmp_path: Path):
    study, _ = pair_study
    study.cases[1].case_id = 'missing'
    path = write_message(tmp_path / 'unknown-case.pb.json', study)
    with mock.patch.object(qualification, 'read_measurement', wraps=qualification.read_measurement) as read:
        code, output = run_cli(KpexCLI().main, [
            'kpex', 'calibrate', 'qualify', '--study', str(path), '--out-dir', str(tmp_path / 'rejected'),
        ])
    assert code == 2, output
    assert "Collection 'reference' does not contain case 'missing'" in output, output
    assert 'valid case IDs: plates, wires' in output, output
    assert read.call_count == 0


@pytest.mark.parametrize('collection_id, empty', [
    ('reference', False), ('solver-medium', False), ('reference', True), ('solver-medium', True),
])
def test_missing_native_coupling_writes_rejection_without_losing_other_cases(
        pair_study: Tuple[CalibrationQualificationStudy, Path], tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch, collection_id: str, empty: bool):
    study, path = pair_study
    selected_root = (path.parent / next(item.collection.path for item in study.collections
                                      if item.id == collection_id)).parent
    original = qualification.read_measurement

    def omitted_native_reference(run: QualificationRun, case_id: str) -> QualificationMeasurement:
        measurement = original(run, case_id)
        if run.root != selected_root or case_id != 'plates':
            return measurement
        # FasterCap supplies every native conductor. Another backend may not;
        # the generic qualifier must keep this failure inside the affected case.
        record = type(measurement.record)()
        record.CopyFrom(measurement.record)
        native = record.evaluations[0].native_matrix
        keep = [] if empty else [i for i, name in enumerate(native.conductor_ids) if name != 'substrate']
        names = [native.conductor_ids[i] for i in keep]
        values = [[native.rows[i].values[j] for j in keep] for i in keep]
        native.conductor_ids[:] = names
        del native.rows[:]
        for row in values:
            native.rows.add(values=row)
        return replace(measurement, record=record)

    monkeypatch.setattr(qualification, 'read_measurement', omitted_native_reference)
    code, output = run_cli(KpexCLI().main, [
        'kpex', 'calibrate', 'qualify', '--study', str(path), '--out-dir', str(tmp_path / 'qualified'),
    ])
    assert code == 1, output
    report = read_message(tmp_path / 'qualified/qualification.pb.json', CalibrationQualificationReport())
    rejected, unaffected = report.cases
    assert rejected.case_id == 'plates' and rejected.status == Status.REJECTED
    assert unaffected.case_id == 'wires' and unaffected.status == Status.STABILIZED
    messages = [*rejected.diagnostics, *(message for axis in rejected.refinements for message in axis.diagnostics)]
    available = '(none)' if empty else 'A, B'
    assert any("Case 'plates': native matrix lacks requested coupling A / substrate" in message
               and f'valid IDs: {available}' in message for message in messages), messages
    assert not rejected.refinements[0].changes
    assert rejected.HasField('reference_native_matrix')
