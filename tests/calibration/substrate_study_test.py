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

import tarfile
from functools import cache
from pathlib import Path
from shutil import copyfile
from typing import TYPE_CHECKING, Callable, Dict, Sequence, Tuple

import numpy as np
import pytest

from kpex.calibration.qualification import charge_rows
from kpex.calibration.rectangle_fit import RectangleObservation, fit_rectangles
from kpex.common.artifacts import read_message, sha256_file
from kpex_protobuf.kpex.calibration.candidate_pb2 import CalibrationCandidateFit, CalibrationCandidateSpecification
from kpex_protobuf.kpex.calibration.coefficients_pb2 import SubstrateTarget
from kpex_protobuf.kpex.calibration.patterns_pb2 import PatternSetSpecification, TRAINING, VALIDATION
from kpex_protobuf.kpex.calibration.qualification_pb2 import (
    CalibrationQualificationCaseResult, CalibrationQualificationReport, CalibrationQualificationStatus,
    CalibrationQualificationStudy, CalibrationRefinementAxis, CalibrationRefinementResult,
)
from kpex_protobuf.kpex.calibration.solving_pb2 import CalibrationCollection
from kpex_protobuf.kpex.calibration.substrate_fit_pb2 import CalibrationSubstrateFitReport
from kpex_protobuf.kpex.calibration.workflow_pb2 import CalibrationWorkflowSpecification
from kpex_protobuf.kpex.result.capacitance_matrix_pb2 import CapacitanceDerivation
from tests.common.calibration_palace_evidence import PalaceRectangleEvidence, check_batch_measurement, read_palace_matrices
from tests.common.calibration_study_evidence import STUDY_ROOT, replay_study, unpack_study_archive
from tests.common.numeric_assertions import approx

if TYPE_CHECKING:
    from klayout_pex_plugins.palace.protobuf.calibration_pb2 import CalibrationInput


ROOT = STUDY_ROOT / 'substrate'

# Saved mesh scale, energy coupling, then subs <- A and A <- subs charge couplings in aF.
# The follow-up studies reuse solver runs from both original pilots.
MESH_LEVELS: Dict[str, Tuple[float, float, float, float]] = {
    'plate_6x8--edge-750': (2.5, 2665.183363658, 2665.1396015581035, 2676.1576695771387),
    'plate_6x8--mesh-coarse': (2, 2662.617959946, 2662.5985356074607, 2668.2804709235743),
    'plate_6x8--midstep': (1.75, 2661.047280724, 2661.107268658552, 2667.5595749923664),
    'plate_6x8--mesh-medium': (1.5, 2660.60430427, 2660.738914378545, 2665.892006374265),
    'plate_6x12--edge-750': (2.5, 3671.164384416, 3671.2151957098254, 3681.1639837572166),
    'plate_6x12--mesh-coarse': (2, 3667.64209927, 3667.65002548506, 3670.4353599231076),
    'plate_6x12--midstep': (1.75, 3665.908129942, 3665.87382183836, 3675.54280541318),
    'plate_16x16--edge-750': (2.5, 9886.902359324, 9879.121283988161, 9826.931712068807),
    'p2-mesh-coarse': (2, 9867.702054998, 9864.936370024465, 9790.684846792017),
    'p2-mesh-medium': (1.5, 9858.765537374, 9854.969132968672, 9803.448265768091),
    'p2-size-1p25': (1.25, 9854.358980255, 9849.829545550365, 9800.414141739522),
    'plate_36x36--edge-750': (2.5, 40626.28924074, 40618.630969104976, 40492.40751479398),
    'plate_36x36--mesh-coarse': (2, 40594.09819456, 40582.56503001045, 40441.31395506308),
    'plate_36x36--mesh-medium': (1.5, 40571.44640153, 40560.74006676973, 40431.92120952837),
}


def _check_evidence_digests(root: Path):
    for line in (root / 'SHA256SUMS').read_text(encoding='utf-8').splitlines():
        digest, relative = line.split('  ', 1)
        assert sha256_file(root / relative) == digest, relative


def test_wide_pilot_replays_both_directions_at_order_two():
    root = ROOT / 'evidence/palace-wide-pilot'
    _check_evidence_digests(root)

    metadata = pytest.importorskip('klayout_pex_plugins.palace.protobuf.calibration_pb2')
    requested = read_message(ROOT / 'workflow-wide-palace.pb.json', CalibrationWorkflowSpecification())
    coarse, = (run for run in requested.runs if run.id == 'mesh-coarse')
    stopped = read_message(root / 'calibration-input.pb.json', metadata.CalibrationInput())
    probe = read_message(root / 'order-2/calibration-input.pb.json', metadata.CalibrationInput())
    expected = metadata.CalibrationControls()
    assert coarse.options.solver_controls.Unpack(expected)
    assert stopped.controls == expected
    assert stopped.controls.polynomial_order == 3
    # The separate diagnostic must not silently change the electrostatic problem.
    stopped.controls.polynomial_order = 2
    assert stopped == probe

    energy, charge = read_palace_matrices(root / 'order-2')
    assert list(energy.conductor_ids) == list(charge.conductor_ids) == ['subs', 'A']
    # The energy result alone is symmetric. Both enclosing-charge directions
    # are needed to detect swapping the excitation and charge indices.
    for i, j, expected_af in [(0, 1, 9864.936370024465), (1, 0, 9790.684846792017)]:
        assert -charge_rows(energy)[i, j] == approx(9867.702054998e-18)
        assert -charge_rows(charge)[i, j] == approx(expected_af * 1e-18)


@pytest.fixture(scope='module')
def unpack_pilot(tmp_path_factory: pytest.TempPathFactory) -> Callable[[Path], Path]:
    # Study paths share the collected/ tree. Unpack each archive once, on demand.
    directory = tmp_path_factory.mktemp('substrate-pilots')

    @cache
    def unpack(root: Path) -> Path:
        unpack_study_archive(root / 'collections.tar.xz', directory)
        return directory

    return unpack


def _replay_pilot(refinement: Path, directory: Path, prefix: str = '') -> CalibrationQualificationReport:
    name = f'{prefix}study.pb.json'
    study = copyfile(refinement / name, directory / f'{refinement.name}-{name}')
    verified = replay_study(study, refinement / f'{prefix}qualification.pb.json')
    report = verified.report
    assert report.study.tolerance.absolute_floor_f == approx(2e-18)
    assert report.study.tolerance.relative_tolerance == approx(0.02)
    # Each plate has its own eleven runs. Placement probes stay outside the study.
    assert len(report.study.collections) == 11 * len(report.cases)
    assert {item.id for item in report.study.collections} == {
        level.collection_id for case in report.cases for axis in case.refinements for level in axis.levels}
    return report


def _check_refinements(case: CalibrationQualificationCaseResult, reference: str, *,
                       first_margin_passes: bool) -> CalibrationRefinementResult:
    assert case.status == CalibrationQualificationStatus.STABILIZED
    series = {axis.axis: axis for axis in case.refinements}
    assert set(series) == {
        CalibrationRefinementAxis.INITIAL_MESH_SIZE, CalibrationRefinementAxis.DOMAIN_MARGIN,
        CalibrationRefinementAxis.EXTERIOR_PADDING, CalibrationRefinementAxis.LINEAR_SOLVER_TOLERANCE,
    }
    # Each step checks the plate diagonal and both substrate directions for both derivations.
    tracked = {(method, charge, excitation)
               for method in (CapacitanceDerivation.FIELD_ENERGY, CapacitanceDerivation.SURFACE_CHARGE)
               for charge, excitation in (('A', 'A'), ('subs', 'A'), ('A', 'subs'))}
    for axis in series.values():
        assert axis.status == CalibrationQualificationStatus.STABILIZED
        assert axis.levels[-1].collection_id == reference
        assert len(axis.changes) == len(axis.levels) - 1
        for step in axis.changes:
            assert len(step.entries) == len(tracked)
            assert {(item.entry.derivation, item.entry.charge_conductor_id, item.entry.excitation_conductor_id)
                    for item in step.entries} == tracked
        if axis.axis != CalibrationRefinementAxis.DOMAIN_MARGIN:
            assert all(step.within_budget for step in axis.changes)
    linear = series[CalibrationRefinementAxis.LINEAR_SOLVER_TOLERANCE]
    padding = series[CalibrationRefinementAxis.EXTERIOR_PADDING]
    margin = series[CalibrationRefinementAxis.DOMAIN_MARGIN]
    assert [level.parameter_value for level in linear.levels] == [1e-6, 1e-8, 1e-10]
    assert [level.parameter_value for level in padding.levels] == [4, 8, 12, 16]
    assert [level.parameter_value for level in margin.levels] == [80000, 120000, 160000, 240000]
    assert [step.within_budget for step in margin.changes] == [first_margin_passes, True, True]
    if not first_margin_passes:
        # Both directed couplings fail in both derivations. The plate diagonal passes.
        for item in margin.changes[0].entries:
            coupling = item.entry.charge_conductor_id != item.entry.excitation_conductor_id
            assert (abs(item.signed_delta_f) > item.allowed_change_f) == coupling
    return margin


def _substrate_couplings(directory: Path) -> Tuple[float, float, float]:
    record, = read_message(directory / 'collection.pb.json', CalibrationCollection()).cases
    matrices = {item.derivation: item.native_matrix for item in record.evaluations}
    energy, charge = matrices[CapacitanceDerivation.FIELD_ENERGY], matrices[CapacitanceDerivation.SURFACE_CHARGE]
    assert list(energy.conductor_ids) == list(charge.conductor_ids) == ['subs', 'A']
    directed = charge_rows(charge)
    return -charge_rows(energy)[0, 1], -directed[0, 1], -directed[1, 0]


def _check_mesh_series(tmp_path: Path, case: CalibrationQualificationCaseResult, original: 'CalibrationInput',
                       stages: Sequence[str]):
    mesh, = (r for r in case.refinements if r.axis == CalibrationRefinementAxis.INITIAL_MESH_SIZE)
    for level, stage in zip(mesh.levels, stages, strict=True):
        assert level.collection_id == stage
        scale, energy_af, subs_af, plate_af = MESH_LEVELS[stage]
        directory = tmp_path / 'collected' / level.collection_id
        inputs = directory / 'runs/cases' / case.case_id / 'inputs'
        receipt = read_message(inputs / 'calibration-input.pb.json', type(original)())
        assert receipt.controls.mesh_scale == scale
        receipt.controls.mesh_scale = original.controls.mesh_scale
        assert receipt.controls == original.controls
        assert receipt.domain == original.domain
        assert _substrate_couplings(directory) == approx(
            (energy_af * 1e-18, subs_af * 1e-18, plate_af * 1e-18))


def test_grounded_pilot_order_three_qualification(unpack_pilot: Callable[[Path], Path]):
    root = ROOT / 'evidence/palace-grounded-pilot'
    _check_evidence_digests(root)
    metadata = pytest.importorskip('klayout_pex_plugins.palace.protobuf.calibration_pb2')
    tmp_path = unpack_pilot(root)
    report = _replay_pilot(root, tmp_path)
    case, = report.cases
    assert case.case_id == 'plate_6x8'
    margin = _check_refinements(case, 'plate_6x8--mesh-medium', first_margin_passes=False)
    largest = max(abs(item.signed_delta_f) for item in margin.changes[-1].entries)
    assert largest == approx(39.50834e-18, rel=2e-7)

    # Keep the requested geometry and controls. Only the mesh scales change.
    requested = read_message(ROOT / 'workflow-palace.pb.json', CalibrationWorkflowSpecification())
    pattern, = (p for p in requested.patterns.patterns if p.id == case.case_id)
    del requested.patterns.patterns[:]
    requested.patterns.patterns.append(pattern)
    run = tmp_path / 'collected/plate_6x8--mesh-coarse/runs'
    assert read_message(run / 'preparation/patterns.json', PatternSetSpecification()) == requested.patterns
    coarse, = (stage for stage in requested.runs if stage.id == 'mesh-coarse')
    inputs = run / 'cases' / case.case_id / 'inputs'
    original = read_message(inputs / 'calibration-input.pb.json', metadata.CalibrationInput())
    controls = metadata.CalibrationControls()
    assert coarse.options.solver_controls.Unpack(controls)
    assert original.controls == controls
    assert controls.polynomial_order == 3
    _check_mesh_series(tmp_path, case, original,
                       ('plate_6x8--mesh-coarse', 'plate_6x8--midstep', 'plate_6x8--mesh-medium'))

    # The original pilot attempted only the endpoints for the other rectangles.
    # The larger plate reached the RSS guard on its second mesh.
    diagnostics = {
        'plate_6x8--med-surface-nearer': ('2661.160', '2661.259', '2666.792'),
        'plate_6x8--med-surface-farther': ('2660.736', '2660.842', '2660.967'),
        'plate_2x4--mesh-coarse': ('830.736', '830.768', '833.363'),
        'plate_2x4--mesh-medium': ('830.406', '830.370', '830.502'),
        'plate_6x12--mesh-coarse': ('3667.642', '3667.650', '3670.435'),
    }
    for stage, expected in diagnostics.items():
        values = _substrate_couplings(tmp_path / 'collected' / stage)
        assert tuple(f'{value * 1e18:.3f}' for value in values) == expected
    assert not (tmp_path / 'collected/plate_6x12--mesh-medium').exists()


def test_wide_pilot_order_two_qualification(unpack_pilot: Callable[[Path], Path]):
    metadata = pytest.importorskip('klayout_pex_plugins.palace.protobuf.calibration_pb2')
    root = ROOT / 'evidence/palace-wide-pilot'
    refinement = root / 'refinement'
    tmp_path = unpack_pilot(refinement)
    report = _replay_pilot(refinement, tmp_path)
    case, = report.cases
    assert case.case_id == 'plate_16x16'
    margin = _check_refinements(case, 'p2-size-1p25', first_margin_passes=True)
    # Even a passing numerical step can exceed the separate 10 aF residual budget.
    largest = max(abs(item.signed_delta_f) for item in margin.changes[-1].entries)
    assert largest == approx(111.59105e-18, rel=1e-7)

    original = read_message(root / 'order-2/calibration-input.pb.json', metadata.CalibrationInput())
    _check_mesh_series(tmp_path, case, original, ('p2-mesh-coarse', 'p2-mesh-medium', 'p2-size-1p25'))

    for stage, expected_af in [('plate_36x36--mesh-coarse', 40594.09819),
                               ('plate_36x36--mesh-medium', 40571.44640),
                               ('p2-125-surface-nearer-repeat', 9855.33951),
                               ('p2-125-surface-farther', 9854.60684)]:
        energy, _, _ = _substrate_couplings(tmp_path / 'collected' / stage)
        assert energy == approx(expected_af * 1e-18, rel=1e-9)


def test_substrate_mesh_endpoints(unpack_pilot: Callable[[Path], Path]):
    root = ROOT / 'evidence/palace-mesh-endpoints'
    _check_evidence_digests(root)
    metadata = pytest.importorskip('klayout_pex_plugins.palace.protobuf.calibration_pb2')
    unpack_pilot(ROOT / 'evidence/palace-grounded-pilot')
    unpack_pilot(ROOT / 'evidence/palace-wide-pilot/refinement')
    directory = unpack_pilot(root)
    for name, order, stages in [
        ('narrow', 3, {'plate_6x8': ('plate_6x8--mesh-coarse', 'plate_6x8--midstep'),
                       'plate_6x12': ('plate_6x12--mesh-coarse', 'plate_6x12--midstep')}),
        ('wide', 2, {'plate_16x16': ('p2-mesh-coarse', 'p2-mesh-medium'),
                     'plate_36x36': ('plate_36x36--mesh-coarse', 'plate_36x36--mesh-medium')}),
    ]:
        report = _replay_pilot(root, directory, f'{name}-')
        assert {case.case_id for case in report.cases} == set(stages)
        assert {c.case_id: c.reference_collection_id for c in report.study.cases} == {
            plate: reference for plate, (_, reference) in stages.items()}
        for case in report.cases:
            coarse, reference = stages[case.case_id]
            _check_refinements(case, reference, first_margin_passes=(name == 'wide'))
            inputs = directory / 'collected' / coarse / 'runs/cases' / case.case_id / 'inputs'
            original = read_message(inputs / 'calibration-input.pb.json', metadata.CalibrationInput())
            assert original.controls.polynomial_order == order
            assert original.controls.mesh_size_edge_um == 0.3
            assert original.controls.mesh_size_max_um == 3
            _check_mesh_series(directory, case, original, (f'{case.case_id}--edge-750', coarse, reference))


def _unpack_plates(tmp_path_factory: pytest.TempPathFactory, name: str, completed: int, excluded: int) -> Path:
    evidence = ROOT / 'evidence' / name
    _check_evidence_digests(evidence)
    root = tmp_path_factory.mktemp(name)
    with tarfile.open(evidence / 'native.tar.xz', 'r:xz') as archive:
        archive.extractall(root, filter='data')
    assert len(list(root.glob('*/cases/*/*/terminal-C.csv'))) == completed
    stopped = list(root.glob('*/excluded/*.txt'))
    assert len(stopped) == excluded
    assert all('left the verified cgroup' in p.read_text(encoding='utf-8') for p in stopped)
    return root


@pytest.fixture(scope='module')
def surface_probes(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _unpack_plates(tmp_path_factory, 'palace-surface-probes', 32, 8)


@pytest.fixture(scope='module')
def grounded_plates(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _unpack_plates(tmp_path_factory, 'palace-grounded-rectangles', 176, 23)


def _check_native_plate(directory: Path) -> Tuple[float, float, float]:
    energy, charge = read_palace_matrices(directory)
    assert list(energy.conductor_ids) == list(charge.conductor_ids) == ['subs', 'A']
    directed = -charge_rows(charge)
    values = -charge_rows(energy)[0, 1], directed[0, 1], directed[1, 0]
    assert values == approx(_substrate_couplings(directory))
    return values


def _plate_fit_and_bound(root: Path, size: str, stage: str) -> Tuple[Tuple[float, ...], float]:
    # The only off-diagonal pair is A/subs. Read it directly so the proof
    # runs in core-only installations, independently of the solver plugin.
    samples = {}
    for case in sorted((root / size / 'cases').iterdir()):
        directory = case / stage
        pattern, = read_message(directory / 'patterns.json', PatternSetSpecification()).patterns
        assert pattern.id == case.name
        receipt = (directory / 'resources.txt').read_text(encoding='utf-8')
        assert 'Worker exit 0' in receipt and 'Guard none' in receipt
        values = np.loadtxt(directory / 'terminal-C.csv', delimiter=',', skiprows=1, encoding='utf-8')
        assert values.shape == (2, 3) and list(values[:, 0]) == [1, 2]
        assert values[0, 2] == values[1, 1] < 0
        key = int(pattern.width_um), int(pattern.length_um)
        samples[key] = RectangleObservation(pattern.id, pattern.role, *key, -values[0, 2])

    training = {key for key, sample in samples.items() if sample.role == TRAINING}
    holdouts = sorted(key for key, sample in samples.items() if sample.role == VALIDATION)
    assert len(training) == 6
    assert holdouts == ([(3, 9), (5, 6)] if size == 'narrow' else [(20, 28), (28, 32)])
    fit = fit_rectangles(list(samples.values()))
    residuals = {k: (fit.predictions_f[s.case_id] - s.coupling_f) * 1e18 for k, s in samples.items()}
    actual = (fit.area_coupling_f_per_um2 * 1e18, fit.perimeter_coupling_f_per_um * 1e18,
              fit.constant_offset_f * 1e18, max(abs(residuals[k]) for k in training),
              *(residuals[k] for k in holdouts))

    # These four rows cancel area, perimeter and offset for every model.
    # Only the narrow bound needs a holdout, after the training fit above.
    if size == 'narrow':
        left, right, weights = (5, 6), [(2, 4), (2, 10), (6, 12)], [14, 7, 9]
        assert left in holdouts
    else:
        left, right, weights = (24, 24), [(16, 16), (16, 48), (36, 36)], [27, 15, 8]
        assert left in training
    assert set(right) <= training
    order = [*right, left, *sorted(samples.keys() - {left, *right})]
    design = np.array([[w * length, 2 * (w + length), 1] for w, length in order])
    measured = np.array([samples[k].coupling_f * 1e18 for k in order])
    assert np.array_equal(weights @ design[:3], sum(weights) * design[3])
    gap = measured[3] - weights @ measured[:3] / sum(weights)
    bound = gap / 2
    assert bound > 0

    # A shifted plane through the three right-hand measurements attains
    # the bound on all eight plates. No optimization algorithm is needed.
    coefficients = np.linalg.solve(design[:3], measured[:3])
    coefficients[2] += bound
    errors = design @ coefficients - measured
    assert tuple(errors[:4]) == approx((bound, bound, bound, -bound), rel=1e-11)
    assert max(abs(errors[4:])) < bound
    return actual, bound


@pytest.mark.parametrize('size, stage, expected_fit, expected_bound', [
    ('narrow', 'surface-nearer', (29.16871, 40.47211, 120.254, 9.5659, -7.4904, -14.1318), 11.298257),
    ('narrow', 'surface-farther', (29.17302, 40.36761, 121.713, 9.6917, -6.9503, -13.8806), 11.262187),
    ('wide', 'surface-nearer', (25.67112, 50.14451, 88.618, 15.7135, -12.8855, -16.6533), 11.268571),
    ('wide', 'surface-farther', (25.67309, 50.07370, 91.442, 15.7214, -12.7585, -16.2474), 11.223594),
])
def test_surface_probes_fit_and_minimum_worst_error(surface_probes: Path, size: str, stage: str,
                                                    expected_fit: Tuple[float, ...], expected_bound: float):
    actual, bound = _plate_fit_and_bound(surface_probes, size, stage)
    assert tuple(round(value, places) for value, places in zip(actual, (5, 5, 3, 4, 4, 4), strict=True)) == expected_fit
    assert round(bound, 6) == expected_bound > 10


@pytest.mark.parametrize('size, order, scale, changes_af', [
    ('narrow', 3, 1.75, (2.119, 2.154, 12.815)),
    ('wide', 2, 1.5, (5.042, 8.011, 47.591)),
])
def test_surface_probes_replay_both_charge_directions(surface_probes: Path, grounded_plates: Path,
                                                      size: str, order: int, scale: float,
                                                      changes_af: Tuple[float, ...]):
    metadata = pytest.importorskip('klayout_pex_plugins.palace.protobuf.calibration_pb2')
    workflow = read_message(surface_probes / size / 'workflow.pb.json', CalibrationWorkflowSpecification())
    reference = read_message(grounded_plates / size / 'workflow.pb.json', CalibrationWorkflowSpecification())
    assert workflow.patterns == reference.patterns
    assert workflow.runs[:len(reference.runs)] == reference.runs[:]
    assert workflow.fit.residual_budget_f == approx(1e-17)
    # Compare energy, then charge on subs under A excitation and vice versa.
    measurements = []
    for stage in ('surface-nearer', 'reference', 'surface-farther'):
        root = (grounded_plates if stage == 'reference' else surface_probes) / size
        if stage == 'reference':
            controls = read_message(ROOT / 'surface-nearer.pb.json', metadata.CalibrationControls())
            plate, = (s for s in controls.enclosing_surfaces if s.conductor_id == 'A')
            plate.lateral_clearance_um = plate.above_clearance_um = plate.below_clearance_um = 0.5
        else:
            controls = read_message(ROOT / f'{stage}.pb.json', metadata.CalibrationControls())
        controls.polynomial_order, controls.mesh_scale = order, scale
        run, = (r for r in workflow.runs if r.id == stage)
        requested = metadata.CalibrationControls()
        assert run.domain_margin_um == '24' and run.options.solver_controls.Unpack(requested)
        assert requested == controls
        rows = []
        for pattern in workflow.patterns.patterns:
            directory = root / 'cases' / pattern.id / stage
            assert read_message(directory / 'patterns.json', PatternSetSpecification()).patterns[0] == pattern
            receipt = read_message(directory / 'calibration-input.pb.json', metadata.CalibrationInput())
            assert receipt.controls == controls
            rows.append(_check_native_plate(directory))
        measurements.append(np.array(rows))
    # The 16 x 48 reference lies below both probes. The endpoint
    # difference alone would understate the maximum energy span.
    changes = np.max(np.ptp(measurements, axis=0), axis=0)
    assert tuple(round(value * 1e18, 3) for value in changes) == changes_af


# The first margin and padding settings are outside the formal sensitivity
# report. Replay them too, since the minimum can cross 10 aF as the box grows.
@pytest.mark.parametrize('stage, narrow, wide', [
    # Each pair gives the largest absolute least-squares residual and the
    # smallest possible worst error on all eight native couplings, in aF.
    ('reference',     (13.7039, 11.1847), (16.0158, 11.3966)),
    ('mesh-coarse',   (14.1722, 11.4453), (14.1861, 10.1428)),
    ('mesh-medium',   (14.4566, 11.5855), (18.0656, 12.5831)),
    ('solver-coarse', (13.7039, 11.1847), (16.0158, 11.3966)),
    ('solver-medium', (13.7039, 11.1847), (16.0158, 11.3966)),
    ('domain-small',  (10.3387,  8.5179), ( 8.2884,  5.7620)),
    ('domain-medium', (11.9698,  9.8210), (11.0940,  7.6974)),
    ('domain-16',     (12.7651, 10.4825), (13.2265,  9.2852)),
    ('exterior-4',    (13.3264, 10.8832), (12.8640,  9.1301)),
    ('exterior-8',    (13.5204, 11.0370), (14.3892, 10.2223)),
    ('exterior-12',   (13.6313, 11.1265), (15.3872, 10.9432)),
])
def test_grounded_substrate_bounds(grounded_plates: Path, stage: str,
                                   narrow: Tuple[float, float], wide: Tuple[float, float]):
    for size, expected in (('narrow', narrow), ('wide', wide)):
        fit, bound = _plate_fit_and_bound(grounded_plates, size, stage)
        assert (round(max(map(abs, fit[3:])), 4), round(bound, 4)) == expected
        if stage == 'reference':
            report = read_message(grounded_plates / size / 'fit-substrate.pb.json', CalibrationSubstrateFitReport())
            assert report.fit.status == report.fit.REJECTED
            assert report.residual_budget_f == approx(1e-17)
            saved = (report.fit.area_capacitance_f_per_um2, report.fit.perimeter_capacitance_f_per_um,
                     report.fit.constant_offset_f, max(abs(p.residual_f) for p in report.fit.training_samples),
                     *(p.residual_f for p in report.fit.validation_samples))
            # Compare at the displayed precision across BLAS implementations.
            assert tuple(round(v * 1e18, 6) for v in saved) == tuple(round(v, 6) for v in fit)


@pytest.fixture(scope='module')
def stack_margins(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _unpack_plates(tmp_path_factory, 'palace-stack-margins', 82, 0)


@pytest.mark.parametrize('size, bounds, worst', [
    ('narrow', (11.57448, 11.69847, 11.82268, 11.91501, 11.93756), 14.68217),
    ('wide', (12.95277, 13.83902, 14.51094, 15.01192, 15.30108), 23.14398),
])
def test_stack_margin_bounds(stack_margins: Path, size: str, bounds: Tuple[float, ...], worst: float):
    for margin, expected in zip(range(32, 65, 8), bounds, strict=True):
        fit, bound = _plate_fit_and_bound(stack_margins, size, f'margin-{margin}')
        assert round(bound, 5) == expected
        if margin == 64:
            assert round(max(map(abs, fit[3:])), 5) == worst


@pytest.fixture(scope='module')
def wide_margins(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _unpack_plates(tmp_path_factory, 'palace-wide-margins', 27, 0)


def test_wide_stack_margin_extension(stack_margins: Path, wide_margins: Path):
    # The final step spans twice as many micrometres as the previous one.
    # Predict it from the earlier samples before using it in the trend fit.
    margins = np.array([48, 56, 64, 80, 96, 128])
    bounds = []
    worst = []
    for margin in margins:
        root = stack_margins if margin <= 64 else wide_margins
        fit, bound = _plate_fit_and_bound(root, 'wide', f'margin-{margin}')
        bounds.append(bound)
        worst.append(max(map(abs, fit[3:])))
    assert np.round(bounds[-3:], 5).tolist() == [15.92180, 16.21359, 16.62411]
    assert np.round(worst[-3:], 5).tolist() == [23.30065, 23.50629, 24.52518]
    assert round(bounds[-1] - bounds[2], 6) == 1.323024
    for term, limit, error in [(1 / margins, 17.917, 0.029), (1 / (margins + 16), 18.388, 0.135),
                               (1 / margins**2, 16.836, -0.229)]:
        design = np.column_stack((np.ones(len(margins)), term))
        coefficients = np.linalg.lstsq(design, bounds, rcond=None)[0]
        assert round(coefficients[0], 3) == limit
        prediction = design[-1] @ np.linalg.lstsq(design[:-1], bounds[:-1], rcond=None)[0]
        assert round(prediction - bounds[-1], 3) == error


@pytest.mark.parametrize('size, pilot', [('narrow', 'plate_6x12'), ('wide', 'plate_36x36')])
def test_stack_margin_measurements(stack_margins: Path, wide_margins: Path, grounded_plates: Path,
                                   size: str, pilot: str):
    pytest.importorskip('klayout_pex_plugins.palace.options')
    baseline = read_message(grounded_plates / size / 'workflow.pb.json', CalibrationWorkflowSpecification())
    reference, = (run for run in baseline.runs if run.id == 'reference')
    sweeps = [(stack_margins, (32, 40, 48, 56, 64), (32,))]
    if size == 'wide':
        sweeps.append((wide_margins, (80, 96, 128), (80, 96, 128)))
    for root, margins, pilots in sweeps:
        workflow = read_message(root / size / 'workflow.pb.json', CalibrationWorkflowSpecification())
        assert workflow.patterns == baseline.patterns
        runs = {run.id: run for run in workflow.runs}
        for pattern in workflow.patterns.patterns:
            stages = [f'margin-{margin}' for margin in margins]
            if pattern.id == pilot:
                stages.extend(f'pilot-{margin}' for margin in pilots)
            for stage in stages:
                directory = root / size / 'cases' / pattern.id / stage
                run = runs[stage]
                assert run.domain_margin_um == stage.split('-')[1]
                # The largest plate also has a coarser pilot at the same margin.
                assert (run.options.solver_controls == reference.options.solver_controls) == stage.startswith('margin-')
                check_batch_measurement(directory, run, check_stamp=root == wide_margins)


@pytest.mark.parametrize('size', ['narrow', 'wide'])
def test_grounded_substrate_qualification_and_retained_row(grounded_plates: Path, size: str):
    pytest.importorskip('klayout_pex_plugins.palace.options')
    root = grounded_plates / size
    workflow = read_message(root / 'workflow.pb.json', CalibrationWorkflowSpecification())
    qualification = read_message(root / 'qualification.pb.json', CalibrationQualificationReport())
    report = read_message(root / 'fit-substrate.pb.json', CalibrationSubstrateFitReport())
    study = read_message(root / 'study.pb.json', CalibrationQualificationStudy())
    assert qualification.study == study
    assert qualification.study_sha256 == report.study_sha256 == sha256_file(root / 'study.pb.json')
    assert report.qualification_sha256 == sha256_file(root / 'qualification.pb.json')
    assert len(qualification.cases) == len(workflow.cases) == 8
    digests = {item.id: item.collection.sha256 for item in study.collections}
    assert len(digests) == 88
    for case, spec, requested in zip(qualification.cases, study.cases, workflow.cases, strict=True):
        assert case.case_id == spec.case_id == requested.case_id
        _check_refinements(case, spec.reference_collection_id, first_margin_passes=size == 'wide')
        # Four axes share a single reference. Check every native matrix once.
        stages = {}
        for axis, source in zip(spec.refinements, requested.refinements, strict=True):
            assert axis.axis == source.axis
            for key, stage in zip(axis.collection_ids, source.collection_ids, strict=True):
                assert stages.setdefault(key, stage) == stage
        assert stages[spec.reference_collection_id] == 'reference'
        assert len(stages) == len(workflow.runs) == 11
        for key, stage in stages.items():
            directory = root / 'cases' / case.case_id / stage
            assert sha256_file(directory / 'collection.pb.json') == digests[key]
            _check_native_plate(directory)

    decision = read_message(root / 'candidate-fit.pb.json', CalibrationCandidateFit())
    specification = read_message(root / 'return-specification.pb.json', CalibrationCandidateSpecification())
    entry, = specification.fits
    assert decision.input == entry
    assert decision.study_sha256 == report.study_sha256
    assert decision.qualification_sha256 == report.qualification_sha256
    assert decision.fit_sha256 == sha256_file(root / 'fit-substrate.pb.json')
    assert decision.decision == decision.RETAIN_BASE_COEFFICIENTS
    row, = decision.rows
    assert row.base_coefficients == row.candidate_coefficients
    samples = {s.case_id: s for s in report.fit.validation_samples}
    assert {c.case.id for c in decision.holdout_comparisons} == set(samples)
    assert len(samples) == len(decision.holdout_comparisons) == 2
    for comparison in decision.holdout_comparisons:
        sample = samples[comparison.case.id]
        # Independent calculation using only the two shipped terms. The
        # finite-pattern intercept must not leak into production extraction.
        w, length = sample.width_um, sample.length_um
        expected = (26.009 * w * length + 36.253 * 2 * (w + length)) * 1e-18
        assert len(comparison.couplings) == 2
        assert {(c.entry.charge_conductor_id, c.entry.excitation_conductor_id)
                for c in comparison.couplings} == {('A', 'subs'), ('subs', 'A')}
        for c in comparison.couplings:
            assert c.solver_coupling_f == approx(sample.solver_coupling_ab_f)
            assert c.base_coupling_f == c.candidate_coupling_f == approx(expected)
            assert c.base_residual_f == c.candidate_residual_f == approx(expected - c.solver_coupling_f)
            assert -c.base_residual_f > c.maximum_refinement_change_f > 0


def test_eight_rectangle_substrate_evidence_matches_published_fit():
    pytest.importorskip('klayout_pex_plugins.palace.options')
    root = ROOT / 'evidence/palace-eight-rectangles'
    _check_evidence_digests(root)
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
    assert displayed(couplings['plate_6x8', 'reference', 'charge-ab']) == '2766.925960'
    assert displayed(couplings['plate_6x8', 'reference', 'charge-ba']) == '2765.544468'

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
        for measurement in ('energy', 'charge-ab', 'charge-ba'):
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


def test_fitted_substrate_area_exceeds_nominal_parallel_plate_bound():
    # Independent series-capacitor physics checks the interpretation of a fitted
    # coefficient. It needs only retained schemas, not meshing or a solver plugin.
    from kpex_protobuf.kpex.pex25d.pex25d_scene_pb2 import PEX25DScene
    from kpex_protobuf.kpex.pex25d.pex25d_units_pb2 import Units

    root = ROOT / 'evidence/palace-eight-rectangles'
    scene = PEX25DScene.FromString((root / 'reference-scene.pex25d.scene.pb').read_bytes())
    assert scene.units.length == Units.LENGTH_UNIT_UM
    grid = scene.units.grid_numerator / scene.units.grid_denominator
    layers = {layer.name: layer for layer in scene.layers}
    dielectrics = {dielectric.name: dielectric for dielectric in scene.dielectrics}
    assert {region.layer for conductor in scene.conductors for region in conductor.regions} == {'met1'}
    height = (layers['met1'].zlow - scene.ground_plane.zhigh) * grid
    lint = dielectrics['lint'].thickness_on_field * grid
    thicknesses = (
        (layers['poly'].zlow - scene.ground_plane.zhigh) * grid,
        (layers['li1'].zlow - layers['poly'].zlow) * grid,
        lint,
        (layers['met1'].zlow - layers['li1'].zlow) * grid - lint,
    )
    epsilon_0_af_per_um = 8.8541878128
    permittivities = [dielectrics[name].permittivity for name in ('fox', 'psg', 'lint', 'nild2')]
    nominal = epsilon_0_af_per_um / sum(t / k for t, k in zip(thicknesses, permittivities))
    upper_k = max(permittivities[0], permittivities[1], permittivities[3])
    upper = epsilon_0_af_per_um / ((height - lint) / upper_k + lint / permittivities[2])
    assert sum(thicknesses) == approx(height)
    assert height == approx(1.4761)
    assert f'{nominal:.6f}' == '25.385140'
    assert f'{upper:.6f}' == '28.310146'
    report = read_message(root / 'fit-substrate.pb.json', CalibrationSubstrateFitReport())
    assert report.fit.area_capacitance_f_per_um2 / 1e-18 > upper > nominal
    assert report.fit.status == report.fit.REJECTED
    # The fit report retains the rectangle dimensions without solver-specific
    # controls, so this physical bound must also run in core-only installations.
    ratios = [s.width_um / height for s in report.fit.training_samples]
    fractions = [report.fit.area_capacitance_f_per_um2 * s.width_um * s.length_um / s.solver_coupling_ab_f
                 for s in report.fit.training_samples]
    assert f'{min(ratios):.2f}' == '1.35'
    assert f'{max(ratios):.2f}' == '4.06'
    assert f'{min(fractions):.0%}' == '28%'
    assert f'{max(fractions):.0%}' == '57%'
