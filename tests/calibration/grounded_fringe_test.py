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

"""Grounded fringe qualification and coefficient-independent error bound."""

from pathlib import Path
import tarfile
from typing import Dict, List, Tuple

import numpy as np
import pytest

from kpex.calibration.fringe_fit import FringeGeometry, FringeModel, FringeObservation, fit_fringe_series
from kpex.calibration.qualification import _diagnose, charge_rows
from kpex.common.artifacts import read_message, sha256_file
from kpex_protobuf.kpex.calibration.coefficients_pb2 import HALO_NORMALIZED
from kpex_protobuf.kpex.calibration.fringe_fit_pb2 import CalibrationFringeFitReport
from kpex_protobuf.kpex.calibration.patterns_pb2 import PatternSetSpecification, TRAINING
from kpex_protobuf.kpex.calibration.qualification_pb2 import (
    CalibrationQualificationReport, CalibrationQualificationStatus as Status,
    CalibrationQualificationStudy, CalibrationRefinementAxis as Axis,
)
from kpex_protobuf.kpex.result.solver_run_pb2 import SolverRunCheckpoint
from kpex_protobuf.kpex.calibration.workflow_pb2 import CalibrationWorkflowSpecification
from kpex_protobuf.kpex.result.capacitance_matrix_pb2 import CapacitanceDerivation as Derivation
from kpex_protobuf.kpex.result.solver_execution_pb2 import SolverExecution
from tests.common.calibration_fringe_evidence import FRINGE_EXAMPLE
from tests.common.calibration_palace_evidence import check_batch_measurement
from tests.common.numeric_assertions import approx


# The core-only bound uses the study and these published decisions. The
# plugin check below verifies the exclusions against the qualification report.
REJECTED = 'w138_r046_oN023_l016'
INCOMPLETE = {'w046_r138_o115_l012': ('B', 'A', 9.95207, 8.19980),
              'w069_r138_oN046_l016': ('A', 'B', 59.85763, 49.89170)}


def _unpack_fringe(tmp_path_factory: pytest.TempPathFactory, name: str) -> Path:
    evidence = FRINGE_EXAMPLE / 'evidence' / name
    root = tmp_path_factory.mktemp(name)
    path = evidence / 'native.tar.xz'
    assert (evidence / 'SHA256SUMS').read_text(encoding='ascii') == f'{sha256_file(path)}  {path.name}\n'
    with tarfile.open(path, 'r:xz') as archive:
        archive.extractall(root, filter='data')
    return root / 'fringe'


@pytest.fixture(scope='module')
def fringe(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _unpack_fringe(tmp_path_factory, 'palace-grounded-fringe')


@pytest.fixture(scope='module')
def refinement(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _unpack_fringe(tmp_path_factory, 'palace-mesh-refinement')


@pytest.fixture(scope='module')
def common(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _unpack_fringe(tmp_path_factory, 'palace-common-reference')


FAILED_LAYOUT = 'w069_r138_oN046_l012'


def test_missing_padding_measurement(common: Path):
    for attempt in ('initial', 'retry'):
        directory = common / 'failures' / attempt
        checkpoint = read_message(directory / 'checkpoint.pb.json', SolverRunCheckpoint())
        assert checkpoint.case_id == FAILED_LAYOUT
        assert checkpoint.execution.status == SolverExecution.FAILED
        assert checkpoint.execution.duration_seconds == 0
        assert 'prepare_case: Could not recover boundary mesh: error 2' in checkpoint.execution.diagnostic
        receipt = (directory / 'resources.txt').read_text(encoding='utf-8').splitlines()
        assert {'Worker exit 1', 'Guard worker exit 1', 'OOM kills before 0, last 0'} <= set(receipt)
    assert not (common / 'cases' / FAILED_LAYOUT / 'exterior-10').exists()


@pytest.mark.parametrize('count', [160, 159, 144])
def test_grounded_fringe_qualification(fringe: Path, common: Path, refinement: Path, count: int):
    pytest.importorskip('klayout_pex_plugins.palace.options')
    original = count == 160
    root = fringe if original else common
    workflow = read_message(root / 'workflow.pb.json', CalibrationWorkflowSpecification())
    path = root / ('study.pb.json' if original else f'study-{count}.pb.json')
    study = read_message(path, CalibrationQualificationStudy())
    folder = {160: root, 159: root / 'qualification-159', 144: root / 'qualification'}[count]
    report = read_message(folder / 'qualification.pb.json', CalibrationQualificationReport())
    assert report.study == study and report.study_sha256 == sha256_file(path)
    assert study.tolerance == workflow.tolerance
    assert (study.tolerance.absolute_floor_f, study.tolerance.relative_tolerance) == approx((2e-18, 0.02))
    assert workflow.fit.residual_budget_f == approx(1e-17)
    assert list(workflow.fit.validation_offsets_um) == ['-0.92']
    hashes = {item.id: item.collection.sha256 for item in study.collections}
    assert len(hashes) == len(study.collections) == count
    assert len(report.cases) == 16
    runs = {run.id: run for run in workflow.runs}
    imports = 0
    padding = [0.0, 0.0]
    for case, spec, design in zip(report.cases, study.cases, workflow.cases, strict=True):
        name = case.case_id
        assert name == spec.case_id == design.case_id
        assert case.status == (Status.REJECTED if original and name == REJECTED else
                               Status.INCOMPLETE if original and name in INCOMPLETE else Status.STABILIZED)
        # The diagnostic keeps all 15 available intermediate points. The fit
        # uses the same two preceding refinement levels for every geometry.
        omit = count == 144 or (count == 159 and name == FAILED_LAYOUT)
        stages = {}
        for axis, source in zip(spec.refinements, design.refinements, strict=True):
            assert axis.axis == source.axis
            requested = [s for s in source.collection_ids if not (omit and s == 'exterior-10')]
            for key, stage in zip(axis.collection_ids, requested, strict=True):
                assert stages.setdefault(key, stage) == stage
        assert set(stages.values()) == runs.keys() - ({'exterior-10'} if omit else set())
        assert len(stages) == (9 if omit else 10)
        assert stages[spec.reference_collection_id] == 'reference'
        matrices = {}
        for key, stage in stages.items():
            directory = root / 'cases' / name / stage
            digest = hashes.pop(key)
            assert sha256_file(directory / 'collection.pb.json') == digest
            if not original and (directory / 'original.sha256').exists():
                prior, level = {'mesh-coarse': (fringe, 'mesh-medium'), 'mesh-medium': (fringe, 'reference'),
                                'reference': (refinement, 'mesh-540')}[stage]
                assert sha256_file(prior / 'cases' / name / level / 'collection.pb.json') == digest
                assert (directory / 'original.sha256').read_text(encoding='ascii').split()[0] == digest
                imports += 1
            energy, charge = check_batch_measurement(directory, runs[stage], check_stamp=not original)
            assert list(energy.conductor_ids) == list(charge.conductor_ids) == ['subs', 'A', 'B']
            matrices[key] = {Derivation.FIELD_ENERGY: charge_rows(energy),
                             Derivation.SURFACE_CHARGE: charge_rows(charge)}
            if stage == 'reference':
                assert energy == case.reference_native_matrix
            if original and name == REJECTED and stage == 'mesh-coarse':
                values = -charge_rows(charge) * 1e18
                assert sorted([values[1, 2], values[2, 1]]) == approx([2011.204, 2056.374], rel=3e-7)
                assert abs(values[1, 2] - values[2, 1]) > 0.02 * max(values[1, 2], values[2, 1])
        failures = []
        order = ['subs', 'A', 'B']
        assert len(case.refinements) == 4
        for axis in case.refinements:
            assert axis.status == (case.status if axis.axis == Axis.INITIAL_MESH_SIZE else Status.STABILIZED)
            series, = (r.collection_ids for r in spec.refinements if r.axis == axis.axis)
            assert [level.collection_id for level in axis.levels] == list(series)
            assert len(axis.changes) == len(series) - 1
            assert axis.changes[-1].within_budget
            for step, change in enumerate(axis.changes):
                # The reference sets each directed allowance.
                assert [change.previous_collection_id, change.next_collection_id] == series[step:step + 2]
                if not original:
                    assert change.within_budget
                assert {(v.entry.derivation, v.entry.charge_conductor_id, v.entry.excitation_conductor_id)
                        for v in change.entries} == {
                    (d, a, b) for d in (Derivation.FIELD_ENERGY, Derivation.SURFACE_CHARGE)
                    for a in order for b in order if (a, b) != ('subs', 'subs')
                }
                for item in change.entries:
                    entry = item.entry
                    a, b = entry.charge_conductor_id, entry.excitation_conductor_id
                    i, j = order.index(a), order.index(b)
                    keys = (change.previous_collection_id, change.next_collection_id, spec.reference_collection_id)
                    previous, current, reference = (matrices[key][entry.derivation][i, j] for key in keys)
                    limit = max(2e-18, 0.02 * abs(reference))
                    assert item.signed_delta_f == approx(current - previous)
                    assert item.allowed_change_f == approx(limit)
                    if count == 144 and axis.axis == Axis.EXTERIOR_PADDING:
                        padding[step] = max(padding[step], abs(current - previous) / limit)
                    if abs(current - previous) > limit:
                        assert (axis.axis, step, entry.derivation) == (Axis.INITIAL_MESH_SIZE, 0, Derivation.SURFACE_CHARGE)
                        failures.append((a, b, round(abs(current - previous) * 1e18, 5), round(limit * 1e18, 5)))
        assert failures == ([INCOMPLETE[name]] if original and name in INCOMPLETE else [])
    assert not hashes
    if not original:
        assert imports == 35
    if count == 144:
        assert [round(fraction * 100, 2) for fraction in padding] == [76.16, 18.99]


@pytest.mark.parametrize('name, percentages, defect, allowance, delta', [
    (REJECTED, (44.6, 44.7), 13.740, 40.071, -20.471),
    ('w046_r138_o115_l012', (14.1, 14.8), 4.682, 8.276, -1.848),
    ('w069_r138_oN046_l016', (22.4, 19.9), 20.489, 50.135, -6.829),
])
def test_fringe_mesh_refinement(fringe: Path, refinement: Path, name: str, percentages: Tuple[float, float],
                                defect: float, allowance: float, delta: float):
    pytest.importorskip('klayout_pex_plugins.palace.options')
    workflow = read_message(refinement / 'workflow.pb.json', CalibrationWorkflowSpecification())
    original = read_message(fringe / 'workflow.pb.json', CalibrationWorkflowSpecification())
    assert workflow.runs[:10] == original.runs[:] and workflow.tolerance == original.tolerance
    runs = {run.id: run for run in workflow.runs}
    matrices = []
    for root, stage in [(fringe, 'mesh-medium'), (fringe, 'reference'),
                        (refinement, 'mesh-540'), (refinement, 'mesh-510')]:
        directory = root / 'cases' / name / stage
        energy, charge = check_batch_measurement(directory, runs[stage], check_stamp=root == refinement)
        assert list(energy.conductor_ids) == list(charge.conductor_ids) == ['subs', 'A', 'B']
        for matrix, source in [(energy, Derivation.FIELD_ENERGY), (charge, Derivation.SURFACE_CHARGE)]:
            assert not _diagnose(matrix, workflow.tolerance, source).violations
        matrices.append(np.stack((charge_rows(energy), charge_rows(charge))) * 1e18)
    values = np.stack(matrices)
    for start, expected in enumerate(percentages):
        # Track the active matrix and both directions to subs, excluding only subs/subs.
        window = values[start:start + 3].reshape(3, 2, 9)[:, :, 1:]
        ratios = np.abs(np.diff(window, axis=0)) / np.maximum(2, 0.02 * np.abs(window[-1]))
        assert round(100 * ratios.max(), 1) == expected
    ab, ba = -values[-1, 1, 1, 2], -values[-1, 1, 2, 1]
    assert round(abs(ab - ba), 3) == defect
    assert round(max(2, 0.02 * max(ab, ba)), 3) == allowance
    assert round(values[1, 0, 1, 2] - values[-1, 0, 1, 2], 3) == delta


def test_common_fringe_reference(fringe: Path, refinement: Path, common: Path):
    plugin = pytest.importorskip('klayout_pex_plugins.palace.options')
    from kpex.calibration.batch_workflow import plan

    original = read_message(fringe / 'workflow.pb.json', CalibrationWorkflowSpecification())
    diagnostics = read_message(refinement / 'workflow.pb.json', CalibrationWorkflowSpecification())
    workflow = read_message(common / 'workflow.pb.json', CalibrationWorkflowSpecification())
    study, tasks = plan(workflow)
    assert len(study.cases) == 16 and len(tasks) == 160
    assert workflow.cases == original.cases and workflow.patterns == original.patterns
    assert workflow.fit == original.fit and workflow.tolerance == original.tolerance
    assert workflow.memory_limit_bytes == 8 * 2**30
    prior = {run.id: run for run in diagnostics.runs}
    # Both follow-up runs must change just the mesh in the original reference controls.
    for stage, scale in [('mesh-540', 1.8), ('mesh-510', 1.7)]:
        expected = plugin.controls_message(prior['reference'].options.solver_controls)
        expected.mesh_scale = scale
        assert plugin.controls_message(prior[stage].options.solver_controls) == expected
        assert prior[stage].domain_margin_um == prior['reference'].domain_margin_um
    for run, stage in zip(workflow.runs[:3], ('mesh-medium', 'reference', 'mesh-540'), strict=True):
        assert run.options == prior[stage].options and run.domain_margin_um == prior[stage].domain_margin_um
    for run, previous in zip(workflow.runs, original.runs, strict=True):
        assert run.id == previous.id and run.domain_margin_um == previous.domain_margin_um
        controls = plugin.controls_message(run.options.solver_controls)
        scale = {'mesh-coarse': 2.01, 'mesh-medium': 1.9}.get(run.id, 1.8)
        assert controls.mesh_scale == approx(scale)
        expected = plugin.controls_message(previous.options.solver_controls)
        expected.mesh_scale = scale
        assert controls == expected

    # A fresh Makefile renumbers runs. The scientific inputs must match
    # the recorded plan exactly apart from the shared omitted level.
    assert workflow.runs[6].id == 'exterior-10'
    del workflow.runs[6]
    for case in workflow.cases:
        exterior, = (r for r in case.refinements if r.axis == Axis.EXTERIOR_PADDING)
        exterior.collection_ids.remove('exterior-10')
        assert list(exterior.collection_ids) == ['exterior-6', 'exterior-13', 'reference']
    fresh = read_message(FRINGE_EXAMPLE / 'workflow-palace.pb.json', CalibrationWorkflowSpecification())
    assert fresh == workflow and len(plan(fresh)[1]) == 144


def _observation(root: Path, name: str, stage: str) -> FringeObservation:
    path = root / 'cases' / name / stage
    pattern, = read_message(path / 'patterns.json', PatternSetSpecification()).patterns
    assert pattern.id == name
    geometry = pattern.directional_fringe
    section = FringeGeometry(float(pattern.width_um), float(geometry.receiver_width_um),
                             float(geometry.lateral_offset_um))
    values = np.loadtxt(path / 'terminal-C.csv', delimiter=',', skiprows=1, encoding='utf-8')
    assert values.shape == (3, 4) and values[1, 3] == values[2, 2] < 0
    return FringeObservation(name, pattern.role, section, float(pattern.length_um), -values[1, 3])


def _training(item: FringeObservation) -> bool:
    # Fit length and offset holdouts separately. The missing padding job is
    # a length holdout, so even that level has all nine training observations.
    return item.role == TRAINING and item.geometry.lateral_offset_um != -0.92


def _minimum_error(items: List[FringeObservation], model: FringeModel) -> float:
    groups: Dict[FringeGeometry, Dict[float, float]] = {}
    for item in items:
        assert _training(item) and item.length_um != 12
        groups.setdefault(item.geometry, {})[item.length_um] = item.coupling_f * 1e18
    assert len(groups) == 3
    rows, observed, start, end = [], [], [], []
    for index, (section, samples) in enumerate(groups.items()):
        start.append(len(rows))
        first, second, width = model.basis(section)
        for length, coupling in sorted(samples.items()):
            rows.append([first * length, second * length, *np.eye(3)[index]])
            observed.append(coupling - model.overlap_f_per_um2 * 1e18 * width * length)
        end.append(len(rows) - 1)
    design, y = np.array(rows), np.array(observed)
    # Differences remove the three intercepts. A left null vector removes
    # both directional coefficients, including for unrestricted signed fits.
    differences = (design[end] - design[start])[:, :2]
    weights = np.cross(differences[:, 0], differences[:, 1])
    weights /= np.abs(weights).sum()
    if len(items) == 7:
        assert [sorted(samples) for samples in groups.values()] == [[4, 8], [4, 8, 16], [4, 8]]
        assert tuple(y[end] - y[start]) == approx((361.309797, 421.430311, 344.994176), rel=2e-9)
    else:
        assert len(items) == 9
        assert all(sorted(samples) == [4, 8, 16] for samples in groups.values())
    bound = abs(weights @ (y[end] - y[start])) / 2

    # Six signed endpoint errors determine five model parameters and E.
    # Check every interior length too before calling the bound attainable.
    signs = np.sign(weights)
    endpoints = start + end
    system = np.column_stack((design[endpoints], np.r_[-signs, signs]))
    solution = np.linalg.solve(system, y[endpoints])
    assert abs(solution[-1]) == approx(bound)
    assert np.max(np.abs(design @ solution[:-1] - y)) == approx(bound)
    return float(bound)


def test_grounded_fringe_lower_bound(fringe: Path):
    # Recompute the certificate from energy CSVs even on a core-only checkout.
    study = read_message(fringe / 'study.pb.json', CalibrationQualificationStudy())
    observations = [_observation(fringe, case.case_id, 'reference') for case in study.cases
                    if case.case_id != REJECTED and case.case_id not in INCOMPLETE]
    training = [item for item in observations if _training(item)]
    assert len(training) == 7
    assert _minimum_error(training, FringeModel(147.57e-18, 8.0, True)) == approx(104.321242, rel=5e-9)


@pytest.mark.parametrize('label, area, worst, minima', [
    ('nominal', 147.57, (377.3961, 281.9861),
     (127.191114, 127.218817, 127.631190, 127.191113, 127.191114, 127.221932, 127.395170,
      127.121081, 127.147385, 127.162815)),
    ('refitted', 147.29985462348066, (376.6980, 281.4626),
     (126.928002, 126.954958, 127.367456, 126.928001, 126.928002, 126.958719, 127.132015,
      126.858000, 126.884291, 126.899708)),
])
def test_common_fringe_fits(common: Path, label: str, area: float, worst: Tuple[float, float],
                            minima: Tuple[float, ...]):
    path = common / 'study-144.pb.json'
    study = read_message(path, CalibrationQualificationStudy())
    report = read_message(common / label / 'fit-fringe.pb.json', CalibrationFringeFitReport())
    assert report.study_sha256 == sha256_file(path)
    assert report.qualification_sha256 == sha256_file(common / 'qualification/qualification.pb.json')
    assert report.fringe_scale_mode == HALO_NORMALIZED and report.technology_side_halo_um == 8
    assert report.overlap_coefficient_f_per_um2 == approx(area * 1e-18)
    assert report.HasField('overlap_dependency') == (label == 'refitted')
    assert report.residual_budget_f == approx(1e-17)
    assert list(report.validation_offsets_um) == ['-0.92']
    model = FringeModel(report.overlap_coefficient_f_per_um2, 8.0, True)
    observations = [_observation(common, case.case_id, 'reference') for case in study.cases]
    fit = fit_fringe_series(observations, [-0.92], model, report.residual_budget_f)
    saved = report.fit
    assert saved.status == saved.REJECTED and fit.diagnostics
    assert saved.edge_to_receiver_coefficient_f_per_um == approx(fit.edge_to_receiver_coefficient_f_per_um)
    assert saved.receiver_to_edge_coefficient_f_per_um == approx(fit.receiver_to_edge_coefficient_f_per_um)
    assert len(saved.training_samples) == 9 and len(saved.validation_samples) == 7
    for samples, training, maximum in [(saved.training_samples, True, worst[0]),
                                       (saved.validation_samples, False, worst[1])]:
        group = {item.case_id: item for item in observations if _training(item) == training}
        assert len(samples) == len(group)
        for sample in samples:
            item = group.pop(sample.case_id)
            assert sample.solver_coupling_ab_f == approx(item.coupling_f)
            prediction = fit.predictions_f[item.case_id]
            assert sample.predicted_coupling_f == approx(prediction)
            assert sample.residual_f == approx(prediction - item.coupling_f, rel=1e-10)
        assert round(max(abs(s.residual_f) for s in samples) * 1e18, 4) == maximum

    # Every numerical variant gets its own optimum. Keeping the same
    # coefficients across settings could only increase the worst error.
    stages = ('reference', 'mesh-coarse', 'mesh-medium', 'solver-coarse', 'solver-medium',
              'domain-21', 'domain-25', 'exterior-6', 'exterior-10', 'exterior-13')
    for stage, minimum in zip(stages, minima, strict=True):
        points = [_observation(common, item.case_id, stage) for item in observations if _training(item)]
        assert round(_minimum_error(points, model), 6) == minimum
