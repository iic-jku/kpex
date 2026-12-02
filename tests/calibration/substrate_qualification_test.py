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

"""Explicit substrate coupling must not be confused with total grounded capacitance."""

from dataclasses import replace
import math
from pathlib import Path
import shutil
from typing import Any, Callable, Dict, List, Set, Tuple

import numpy as np
import pytest

from kpex.calibration import qualification
from kpex.calibration.artifacts import read_message, sha256_file, write_message
from kpex.calibration.fit_evidence import read_verified_qualification
from kpex.calibration.qualification import _tracked_entries, evaluate_qualification, qualify_study
from kpex.calibration.qualification_evidence import QualificationMeasurement, QualificationRun
from kpex.calibration.validation import CalibrationError
from kpex.kpex_cli import KpexCLI
from kpex.tech_info import TechInfo
from kpex_protobuf.kpex.calibration.qualification_pb2 import (
    CalibrationQualificationReport, CalibrationQualificationStatus as Status, CalibrationQualificationStudy,
)
from kpex_protobuf.kpex.calibration.solving_pb2 import CalibrationCollection
from kpex_protobuf.kpex.result.capacitance_matrix_pb2 import MaxwellCapacitanceMatrix as Matrix, CapacitanceDerivation as Derivation
from tests.common.calibration_study import make_study, mock_solver
from tests.common.cli_runner import run_cli
from tests.common.ngspice import ngspice_port_admittance, requires_ngspice
from tests.common.xyce import xyce_port_admittance, requires_xyce
from tests.common.vacask import vacask_port_admittance, requires_vacask


@pytest.fixture
def substrate_patterns(pattern_data: Dict[str, Any]) -> Dict[str, Any]:
    return dict(pattern_data, patterns=[
        {'id': 'plate', 'substrate': {'layer': 'M1'}, 'width_um': '2', 'length_um': '4', 'role': 'TRAINING'},
    ])


def _select_substrate(study: CalibrationQualificationStudy):
    study.cases[0].coupling_pairs.add(first_conductor_id='A', second_conductor_id='substrate')


@pytest.fixture
def substrate_study(tmp_path: Path, tech_info: TechInfo, substrate_patterns: Dict[str, Any],
                    monkeypatch: pytest.MonkeyPatch) -> Tuple[CalibrationQualificationStudy, Path]:
    def matrix_for_case(case_id: str, variant: str) -> List[List[float]]:
        # A passive two-body network. Exterior capacitors compensate the pair
        # change, keeping both diagonals fixed. Units of the raw fixture are µF.
        drift = {'solver-coarse': 6e-12, 'solver-medium': 3e-12}.get(variant, 0)
        coupling = 3e-9 + drift
        return [[6e-9, -coupling], [-coupling, 7e-9]]

    mock_solver(monkeypatch, matrix_for_case, conductor_labels=('g1_substrate', 'g2_A'))
    return make_study(tmp_path, tech_info, substrate_patterns, fake=True)


def test_constant_diagonal_cannot_hide_substrate_drift(
        substrate_study: Tuple[CalibrationQualificationStudy, Path], tmp_path: Path):
    study, path = substrate_study
    original = qualify_study(path, tmp_path / 'grounded').report.cases[0]
    assert original.status == Status.STABILIZED
    assert not original.HasField('reference_native_matrix')
    assert list(original.reference_matrix.conductor_ids) == ['A']
    assert original.reference_matrix.rows[0].values[0] == pytest.approx(7e-15, abs=1e-29)

    _select_substrate(study)
    path = write_message(tmp_path / 'with-substrate.pb.json', study)
    code, output = run_cli(KpexCLI().main, [
        'kpex', 'calibrate', 'qualify', '--study', str(path), '--out-dir', str(tmp_path / 'explicit'),
    ])
    assert code == 1, output
    report = read_message(tmp_path / 'explicit/qualification.pb.json', CalibrationQualificationReport())
    case, = report.cases
    assert case.status == Status.INCOMPLETE
    assert case.reference_matrix == original.reference_matrix
    native = case.reference_native_matrix
    assert list(native.conductor_ids) == ['substrate', 'A']
    assert native.index_convention == Matrix.EXCITATION_ROWS
    assert native.rows[0].values[1] == pytest.approx(-3e-15, abs=1e-29)
    solver, mesh, domain = case.refinements
    assert [axis.status for axis in (solver, mesh, domain)] == [Status.INCOMPLETE, Status.STABILIZED, Status.STABILIZED]
    for change in solver.changes:
        entries = {(entry.entry.charge_conductor_id, entry.entry.excitation_conductor_id): entry
                   for entry in change.entries}
        assert set(entries) == {('A', 'A'), ('A', 'substrate'), ('substrate', 'A')}
        assert entries['A', 'A'].signed_delta_f == 0
        for pair in [('A', 'substrate'), ('substrate', 'A')]:
            assert entries[pair].signed_delta_f == pytest.approx(3e-18, abs=1e-29)
            assert entries[pair].allowed_change_f == 2e-18
        assert not change.within_budget

    # Equality passes; the adjacent representable smaller budget fails.
    delta = max(abs(entry.signed_delta_f) for step in solver.changes for entry in step.entries)
    for index, (budget, status) in enumerate([
        (math.nextafter(delta, 0), Status.INCOMPLETE), (delta, Status.STABILIZED),
        (math.nextafter(delta, math.inf), Status.STABILIZED),
    ]):
        study.tolerance.absolute_floor_f = budget
        changed = write_message(tmp_path / f'budget-{index}.pb.json', study)
        qualified = qualify_study(changed, tmp_path / f'budget-{index}')
        assert qualified.report.cases[0].status == status


def test_requested_native_evidence_is_reverified(
        substrate_study: Tuple[CalibrationQualificationStudy, Path], tmp_path: Path):
    study, _ = substrate_study
    _select_substrate(study)
    study.tolerance.relative_tolerance = 0.002
    path = write_message(tmp_path / 'selected.pb.json', study)
    qualified = qualify_study(path, tmp_path / 'qualified')
    assert qualified.report.cases[0].status == Status.STABILIZED
    read_verified_qualification(path, qualified.report_path)
    qualified.report.cases[0].reference_native_matrix.rows[0].values[1] *= 2
    write_message(qualified.report_path, qualified.report, replace=True)
    with pytest.raises(CalibrationError, match='qualification|Qualification'):
        read_verified_qualification(path, qualified.report_path)


@pytest.mark.parametrize('pairs, message', [
    ([('', 'substrate')], 'distinct nonempty'),
    ([('A', 'A')], 'distinct nonempty'),
    ([('A', 'substrate'), ('A', 'substrate')], 'unique'),
    ([('A', 'substrate'), ('substrate', 'A')], 'unique'),
    ([('A', '0')], 'valid IDs: A, substrate'),
    ([('a', 'substrate')], 'valid IDs: A, substrate'),
])
def test_invalid_coupling_selection_is_usage_error(
        substrate_study: Tuple[CalibrationQualificationStudy, Path], tmp_path: Path,
        pairs: List[Tuple[str, str]], message: str):
    study, _ = substrate_study
    for first, second in pairs:
        study.cases[0].coupling_pairs.add(first_conductor_id=first, second_conductor_id=second)
    path = write_message(tmp_path / 'invalid.pb.json', study)
    code, output = run_cli(KpexCLI().main, [
        'kpex', 'calibrate', 'qualify', '--study', str(path), '--out-dir', str(tmp_path / 'invalid'),
    ])
    assert code == 2 and message in output, output
    assert not (tmp_path / 'invalid').exists()


@pytest.mark.parametrize('reverse_order', [False, True])
@pytest.mark.parametrize('convention', [Matrix.CHARGE_ROWS, Matrix.EXCITATION_ROWS])
def test_pair_selection_preserves_direction_and_named_order(
        substrate_study: Tuple[CalibrationQualificationStudy, Path], reverse_order: bool, convention: int):
    study, path = substrate_study
    _select_substrate(study)
    reference = evaluate_qualification(path).references['plate']
    record = type(reference.record)()
    record.CopyFrom(reference.record)
    native = record.evaluations[0].native_matrix
    names = ['substrate', 'A']
    # Deliberately asymmetric to catch transposition and accidental averaging.
    values = np.array([[6e-15, -3.001e-15], [-3e-15, 7e-15]])
    if reverse_order:
        names.reverse()
        values = values[::-1, ::-1]
    native.conductor_ids[:] = names
    native.index_convention = convention
    del native.rows[:]
    for row in values if convention == Matrix.CHARGE_ROWS else values.T:
        native.rows.add(values=row)
    entries = _tracked_entries(replace(reference, record=record), study.cases[0].coupling_pairs)
    assert entries[Derivation.SURFACE_CHARGE, 'A', 'substrate'] == -3e-15
    assert entries[Derivation.SURFACE_CHARGE, 'substrate', 'A'] == -3.001e-15
    assert entries[Derivation.SURFACE_CHARGE, 'A', 'A'] == pytest.approx(7e-15, abs=1e-29)


@pytest.mark.parametrize('forward,reverse,unresolved', [
    (0.0, 0.0, {('A', 'substrate'), ('substrate', 'A')}),
    (math.nextafter(2e-18, 0), math.nextafter(2e-18, 0), {('A', 'substrate'), ('substrate', 'A')}),
    (2e-18, 2e-18, {('A', 'substrate'), ('substrate', 'A')}),
    (math.nextafter(2e-18, math.inf), math.nextafter(2e-18, math.inf), set()),
    (2e-18, math.nextafter(2e-18, math.inf), {('A', 'substrate')}),
    (math.nextafter(2e-18, math.inf), 2e-18, {('substrate', 'A')}),
])
def test_substrate_resolution_is_reported_in_both_directions(
        substrate_study: Tuple[CalibrationQualificationStudy, Path], tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch, forward: float, reverse: float, unresolved: Set[Tuple[str, str]]):
    study, _ = substrate_study
    _select_substrate(study)
    original = qualification.read_measurement

    def exact_si_measurement(run: QualificationRun, case_id: str) -> QualificationMeasurement:
        measurement = original(run, case_id)
        # Exercise the qualifier with exact SI inputs. A divide/multiply by the
        # solver's output scale can round an adjacent float onto the boundary.
        native = measurement.record.evaluations[0].native_matrix
        native.index_convention = Matrix.CHARGE_ROWS
        native.rows[0].values[1] = -reverse  # substrate charge, A excitation
        native.rows[1].values[0] = -forward
        return measurement

    monkeypatch.setattr(qualification, 'read_measurement', exact_si_measurement)
    path = write_message(tmp_path / 'resolution.pb.json', study)
    case = qualify_study(path, tmp_path / 'qualified').report.cases[0]
    assert case.status == Status.STABILIZED  # Stable is distinct from resolved.
    assert {(entry.charge_conductor_id, entry.excitation_conductor_id)
            for entry in case.unresolved_entries} == unresolved


def test_reverse_direction_also_needs_stable_refinement(
        tmp_path: Path, tech_info: TechInfo, substrate_patterns: Dict[str, Any], monkeypatch: pytest.MonkeyPatch):
    def matrix_for_case(case_id: str, variant: str) -> List[List[float]]:
        # Reciprocity at each level is within 2 aF, yet the reverse direction
        # changes by 3 aF between two levels. Checking only A -> substrate misses it.
        drift = {'solver-coarse': 1.5e-12, 'solver-medium': -1.5e-12}.get(variant, 0)
        return [[6e-9, -3e-9], [-3e-9 + drift, 7e-9]]

    mock_solver(monkeypatch, matrix_for_case, conductor_labels=('g1_substrate', 'g2_A'))
    study, _ = make_study(tmp_path, tech_info, substrate_patterns, fake=True)
    _select_substrate(study)
    path = write_message(tmp_path / 'reverse.pb.json', study)
    case = qualify_study(path, tmp_path / 'qualified').report.cases[0]
    assert case.status == Status.INCOMPLETE
    assert all(not diagnostic.violations for diagnostic in case.reference_diagnostics)
    solver = case.refinements[0]
    assert not solver.changes[0].within_budget
    assert solver.changes[1].within_budget
    assert all(not diagnostic.violations for level in solver.levels for diagnostic in level.matrix_diagnostics)


@pytest.mark.slow
@pytest.mark.parametrize('simulator', [pytest.param(ngspice_port_admittance, marks=requires_ngspice, id='ngspice'),
                                     pytest.param(xyce_port_admittance, marks=requires_xyce, id='Xyce'),
                                     pytest.param(vacask_port_admittance, marks=requires_vacask, id='VACASK')])
def test_substrate_qualification_matches_independent_circuit(
        substrate_study: Tuple[CalibrationQualificationStudy, Path], tmp_path: Path, simulator: Callable):
    study, _ = substrate_study
    _select_substrate(study)
    path = write_message(tmp_path / 'selected.pb.json', study)
    case = qualify_study(path, tmp_path / 'qualified').report.cases[0]
    # Separate explicit substrate from exterior reference in the circuit too.
    circuit = tmp_path / 'substrate.spice'
    circuit.write_text('.subckt dut A substrate\nCas A substrate 3f\n'
                       'Ca_exterior A 0 4f\nCs_exterior substrate 0 3f\n.ends\n', encoding='utf-8')
    frequencies, admittance = simulator(str(circuit), 'dut', ['A', 'substrate'], (3, 9), str(tmp_path))
    capacitance = admittance / (1j * math.tau * frequencies[:, None, None])
    native = case.reference_native_matrix
    # Backend excitation-major rows: substrate first, then A.
    np.testing.assert_allclose(capacitance[:, 0, 1], native.rows[0].values[1], rtol=5e-6, atol=1e-24)
    np.testing.assert_allclose(capacitance[:, 1, 0], native.rows[1].values[0], rtol=5e-6, atol=1e-24)
    np.testing.assert_allclose(capacitance[:, 0, 0], case.reference_matrix.rows[0].values[0], rtol=5e-6, atol=1e-24)
    assert not np.isclose(-capacitance[0, 0, 1], capacitance[0, 0, 0], rtol=0.1, atol=1e-24)


@pytest.mark.slow
@pytest.mark.fastercap
@pytest.mark.skipif(shutil.which('FasterCap') is None, reason='FasterCap is not installed')
def test_substrate_refinements_with_field_solver(
        tmp_path: Path, tech_info: TechInfo, substrate_patterns: Dict[str, Any]):
    # Serial solves with the same guarded pilot controls used by other qualification tests.
    study, _ = make_study(tmp_path, tech_info, substrate_patterns)
    _select_substrate(study)
    path = write_message(tmp_path / 'selected.pb.json', study)
    case = qualify_study(path, tmp_path / 'qualified').report.cases[0]
    assert case.reference_native_matrix.conductor_selection == Matrix.ALL_CONDUCTORS
    for refinement in case.refinements:
        assert len(refinement.levels) == 3
        assert len(refinement.changes) == 2, list(refinement.diagnostics)
        for change in refinement.changes:
            pairs = {(entry.entry.charge_conductor_id, entry.entry.excitation_conductor_id) for entry in change.entries}
            assert pairs == {('A', 'A'), ('A', 'substrate'), ('substrate', 'A')}
            assert change.within_budget == all(abs(entry.signed_delta_f) <= entry.allowed_change_f
                                               for entry in change.entries)
        # This pilot verifies measurement semantics, not an asserted golden coefficient.
        assert (refinement.status == Status.STABILIZED) == (
            all(change.within_budget for change in refinement.changes)
            and all(not diagnostic.violations for level in refinement.levels for diagnostic in level.matrix_diagnostics))


def test_pairs_also_support_signal_conductors_without_duplicate_entries(
        tmp_path: Path, tech_info: TechInfo, pattern_data: Dict[str, Any], monkeypatch: pytest.MonkeyPatch):
    mock_solver(monkeypatch, lambda case, variant: [[5e-9, -2e-9, -1e-9],
                                                  [-2e-9, 6e-9, -3e-9], [-1e-9, -3e-9, 7e-9]])
    study, _ = make_study(tmp_path, tech_info, pattern_data, fake=True)
    for first, second in [('B', 'A'), ('A', 'substrate'), ('substrate', 'B')]:
        study.cases[0].coupling_pairs.add(first_conductor_id=first, second_conductor_id=second)
    path = write_message(tmp_path / 'all-pairs.pb.json', study)
    case = qualify_study(path, tmp_path / 'qualified').report.cases[0]
    assert case.status == Status.STABILIZED
    for refinement in case.refinements:
        for change in refinement.changes:
            entries = [(entry.entry.charge_conductor_id, entry.entry.excitation_conductor_id)
                       for entry in change.entries]
            # All native entries except substrate's diagonal. A/B were already
            # tracked by the grounded matrix and must not appear twice.
            assert len(entries) == len(set(entries)) == 8
            assert ('substrate', 'substrate') not in entries


@pytest.mark.parametrize('collection_id', ['solver-medium', 'reference'])
@pytest.mark.parametrize('failed', [False, True])
def test_missing_or_failed_native_evidence_cannot_qualify(
        substrate_study: Tuple[CalibrationQualificationStudy, Path], tmp_path: Path,
        collection_id: str, failed: bool):
    study, _ = substrate_study
    _select_substrate(study)
    artifact = next(item.collection for item in study.collections if item.id == collection_id)
    path = tmp_path / artifact.path
    collection = read_message(path, CalibrationCollection())
    record = collection.cases[0]
    record.status = record.EXECUTION_FAILED if failed else record.INCOMPLETE
    record.ClearField('evaluations')
    record.ClearField('primary_derivation')
    write_message(path, collection, replace=True)
    artifact.sha256 = sha256_file(path)
    path = write_message(tmp_path / 'missing.pb.json', study)
    case = qualify_study(path, tmp_path / 'qualified').report.cases[0]
    assert case.status == (Status.REJECTED if failed else Status.INCOMPLETE)
    if collection_id == 'reference':
        assert not case.HasField('reference_native_matrix')
    assert not case.refinements[0].changes
