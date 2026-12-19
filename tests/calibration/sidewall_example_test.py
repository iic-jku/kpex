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

"""The nominal met1 sidewall study uses separate length and gap holdouts."""

from itertools import takewhile
from pathlib import Path
import shutil
from typing import Dict, Iterable, Set, Tuple

import pytest

from kpex.calibration.makefile import generate_makefile
from kpex.calibration.sidewall_report import build_sidewall_fit, fit_qualified_sidewall, validation_gaps
from kpex.common.artifacts import read_message, sha256_file
from kpex.fastercap.field_solver_backend import controls_message
from kpex_protobuf.kpex.calibration.coefficients_pb2 import SidewallTarget
from kpex_protobuf.kpex.calibration.patterns_pb2 import PatternSetSpecification, TRAINING, VALIDATION
from kpex_protobuf.kpex.calibration.qualification_pb2 import (
    CalibrationQualificationReport, CalibrationQualificationStatus, CalibrationRefinementAxis,
)
from kpex_protobuf.kpex.calibration.sidewall_fit_pb2 import CalibrationSidewallFitReport, CalibrationSidewallFitResult
from kpex_protobuf.kpex.calibration.workflow_pb2 import CalibrationWorkflowFit, CalibrationWorkflowSpecification
from tests.common.calibration_study_evidence import STUDY_ROOT, FULL_ARCHIVES, replay_study, unpack_study_archive
from tests.common.numeric_assertions import approx

SPECIFICATION = STUDY_ROOT / 'sidewall/workflow-fastercap.pb.json'


def test_sidewall_example_separates_length_and_gap_holdouts(tmp_path: Path):
    specification = read_message(SPECIFICATION, CalibrationWorkflowSpecification())
    output = tmp_path / 'workflow'
    generate_makefile(SPECIFICATION, output)

    assert specification.pdk == 'sky130A'
    assert specification.solver == 'fastercap'
    assert specification.fit.method == CalibrationWorkflowFit.SIDEWALL
    assert list(specification.fit.validation_gaps_um) == ['0.56']
    target, = specification.patterns.targets
    assert target.sidewall.layer.canonical_layer == target.sidewall.layer.process_profile == 'met1'
    assert set(target.sidewall.parameters) == {SidewallTarget.COEFFICIENT, SidewallTarget.OFFSET}

    patterns = specification.patterns.patterns
    gaps = ('0.28', '0.56', '0.84', '1.68')
    assert {pattern.parallel_wires.gap_um for pattern in patterns} == set(gaps)
    assert len(patterns) == 16
    for pattern in patterns:
        assert pattern.HasField('parallel_wires')
        assert pattern.parallel_wires.layer == target.sidewall.layer.process_profile
        assert pattern.width_um == '1'
        assert list(pattern.target_ids) == [target.id]
        assert not pattern.fixed_input_ids
    # All gaps, including the whole-gap holdout, need independent length fits.
    # Otherwise a length change can be mistaken for a gap-dependent change.
    for gap in gaps:
        at_gap = [p for p in patterns if p.parallel_wires.gap_um == gap]
        assert {p.length_um for p in at_gap if p.role == TRAINING} == {'4', '8', '16'}
        assert {p.length_um for p in at_gap if p.role == VALIDATION} == {'12'}
    pilot = read_message(SPECIFICATION.with_name('pilot-patterns.pb.json'), PatternSetSpecification())
    specimen, = pilot.patterns
    smallest_close_pair, = (p for p in patterns if p.parallel_wires.gap_um == '0.28' and p.length_um == '4')
    assert specimen == smallest_close_pair
    assert pilot.targets == specification.patterns.targets
    assert pilot.grid_um == specification.patterns.grid_um
    assert pilot.fringe_scale_mode == specification.patterns.fringe_scale_mode
    assert pilot.domain_margin_um == specification.patterns.domain_margin_um == '32'
    historical = read_message(SPECIFICATION.with_name('pilot-patterns-16um.pb.json'), PatternSetSpecification())
    assert historical.domain_margin_um == '16'
    historical.domain_margin_um = pilot.domain_margin_um
    assert historical == pilot

    assert {case.case_id for case in specification.cases} == {pattern.id for pattern in patterns}
    for case in specification.cases:
        assert [(pair.first_conductor_id, pair.second_conductor_id) for pair in case.coupling_pairs] == [
            ('A', 'B'), ('A', 'subs'), ('B', 'subs'),
        ]
        assert case.reference_collection_id == 'reference'
        assert {refinement.axis: list(refinement.collection_ids) for refinement in case.refinements} == {
            MESH: ['mesh-coarse', 'mesh-medium', 'reference'],
            GMRES: ['solver-coarse', 'solver-medium', 'reference'],
            DOMAIN: ['domain-small', 'domain-medium', 'reference'],
        }
    expected_variants = {
        'mesh-coarse': ('32', 16.0, 1e-8), 'mesh-medium': ('32', 8.0, 1e-8),
        'solver-coarse': ('32', 4.0, 1e-4), 'solver-medium': ('32', 4.0, 1e-6),
        'domain-small': ('24', 4.0, 1e-8), 'domain-medium': ('28', 4.0, 1e-8),
        'reference': ('32', 4.0, 1e-8),
    }
    assert len(specification.runs) == len(expected_variants)
    assert {run.id for run in specification.runs} == expected_variants.keys()
    for run in specification.runs:
        controls = controls_message(run.options.solver_controls)
        assert (run.domain_margin_um, controls.mesh_max_area_um2, controls.gmres_tolerance) == expected_variants[run.id]
        assert controls.mesh_min_angle_deg == 30
        assert controls.mesh_refinement == 0.0001953125
        assert controls.interaction_ratio == 0.5
        assert not controls.HasField('automatic_tolerance')
    assert specification.tolerance.absolute_floor_f == 2e-18
    assert specification.tolerance.relative_tolerance == 0.02
    assert specification.memory_limit_bytes == 5 * 1024 ** 3
    assert all(run.options.jobs == run.options.threads_per_job == 1 for run in specification.runs)
    assert all(run.options.solver_timeout_seconds == 900 for run in specification.runs)

    commands = (output / 'Makefile').read_text(encoding='utf-8').splitlines()
    fit, = (line.split() for line in commands if 'calibrate fit-sidewall ' in line)
    gap_option = fit.index('--validation-gaps-um')
    assert list(takewhile(lambda token: not token.startswith('--'), fit[gap_option + 1:])) == ['0.56']


MESH = CalibrationRefinementAxis.INITIAL_MESH_MAX_AREA
GMRES = CalibrationRefinementAxis.LINEAR_SOLVER_TOLERANCE
DOMAIN = CalibrationRefinementAxis.DOMAIN_MARGIN
MESH_AT_16 = (('mesh-16', 16.0), ('mesh-8', 8.0), ('mesh-4', 4.0))
MESH_ARCHIVE = ('fastercap-initial-mesh', 'collections.tar.gz')
PRIOR_DOMAIN_ARCHIVE = ('fastercap-enlarged-margin', 'additional-collections.tar.gz')
MUTUAL = {('A', 'B'), ('B', 'A')}
WIRE_SUBSTRATE = {('A', 'subs'), ('subs', 'A'), ('B', 'subs'), ('subs', 'B')}
GROUNDED_DIAGONALS = {('A', 'A'), ('B', 'B')}


def _restore_study(root: Path, bundles: Iterable[Path], tmp_path: Path) -> Path:
    for bundle in bundles:
        unpack_study_archive(bundle, tmp_path)
    return Path(shutil.copyfile(root / 'study.pb.json', tmp_path / 'study.pb.json'))


@pytest.mark.parametrize('archives, expected_status, levels_by_axis, over_budget_by_step', [
    pytest.param(
        (MESH_ARCHIVE,), CalibrationQualificationStatus.INCOMPLETE, {MESH: MESH_AT_16}, {},
        id='mesh-only',
    ),
    pytest.param(
        (MESH_ARCHIVE, ('fastercap-pilot-qualification', 'additional-collections.tar.gz')),
        CalibrationQualificationStatus.INCOMPLETE,
        {
            MESH: MESH_AT_16,
            GMRES: (('solver-coarse', 1e-4), ('solver-medium', 1e-6), ('mesh-4', 1e-8)),
            DOMAIN: (('domain-small', 80000), ('domain-medium', 120000), ('mesh-4', 160000)),
        },
        {(DOMAIN, 0): MUTUAL | WIRE_SUBSTRATE, (DOMAIN, 1): MUTUAL | GROUNDED_DIAGONALS},
        id='all-three-axes-at-16um',
    ),
    pytest.param(
        (MESH_ARCHIVE, PRIOR_DOMAIN_ARCHIVE), CalibrationQualificationStatus.INCOMPLETE,
        {DOMAIN: (('mesh-4', 160000), ('domain-20', 200000), ('domain-24', 240000))},
        {(DOMAIN, 1): MUTUAL}, id='enlarged-margin',
    ),
    pytest.param(
        (PRIOR_DOMAIN_ARCHIVE, ('fastercap-reference-32um', 'additional-collections.tar.gz')),
        CalibrationQualificationStatus.STABILIZED,
        {
            DOMAIN: (('domain-24', 240000), ('domain-28', 280000), ('domain-32', 320000)),
            MESH: (('mesh-coarse', 16.0), ('mesh-medium', 8.0), ('domain-32', 4.0)),
            GMRES: (('solver-coarse', 1e-4), ('solver-medium', 1e-6), ('domain-32', 1e-8)),
        },
        {}, id='all-three-axes-at-32um',
    ),
])
def test_sidewall_pilot_evidence_replays_offline(
        tmp_path: Path, archives: Tuple[Tuple[str, str], ...], expected_status: int,
        levels_by_axis: Dict[int, Tuple[Tuple[str, float], ...]],
        over_budget_by_step: Dict[Tuple[int, int], Set[Tuple[str, str]]]):
    evidence = SPECIFICATION.parent / 'evidence'
    root = evidence / archives[-1][0]
    study = _restore_study(root, (evidence / folder / filename for folder, filename in archives), tmp_path)
    replayed = replay_study(study, root / 'qualification.pb.json').report
    archived = read_message(root / 'qualification.pb.json', CalibrationQualificationReport())

    assert replayed.study_sha256 == archived.study_sha256
    current, = replayed.cases
    saved, = archived.cases
    assert current.case_id == saved.case_id == 'met1_g280nm_l4um'
    assert current.reference_native_matrix == saved.reference_native_matrix
    assert current.status == saved.status == expected_status
    assert current.diagnostics == saved.diagnostics
    assert {axis.axis for axis in current.refinements} == levels_by_axis.keys()
    reference = replayed.study.cases[0].reference_collection_id
    assert all(levels[-1][0] == reference for levels in levels_by_axis.values())
    for refinement, saved_refinement in zip(current.refinements, saved.refinements, strict=True):
        assert refinement.axis == saved_refinement.axis
        expected_levels = levels_by_axis[refinement.axis]
        assert [(level.collection_id, level.parameter_value) for level in refinement.levels] == list(expected_levels)
        expected_axis_status = (CalibrationQualificationStatus.INCOMPLETE
                                if any(axis == refinement.axis for axis, _ in over_budget_by_step)
                                else CalibrationQualificationStatus.STABILIZED)
        assert refinement.status == saved_refinement.status == expected_axis_status
        assert len(refinement.changes) == len(saved_refinement.changes) == 2
        assert all(not diagnostic.violations for level in refinement.levels
                   for diagnostic in level.matrix_diagnostics)
        for step, (change, saved_change) in enumerate(zip(refinement.changes, saved_refinement.changes,
                                                           strict=True)):
            assert change == saved_change
            over_budget = {
                (item.entry.charge_conductor_id, item.entry.excitation_conductor_id)
                for item in change.entries if abs(item.signed_delta_f) > item.allowed_change_f
            }
            expected = over_budget_by_step.get((refinement.axis, step), set())
            assert over_budget == expected
            assert change.within_budget == (not expected)
            # The grounded two-wire block alone would discard both wire–substrate couplings.
            assert {(item.entry.charge_conductor_id, item.entry.excitation_conductor_id)
                    for item in change.entries} == MUTUAL | WIRE_SUBSTRATE | GROUNDED_DIAGONALS


@pytest.mark.slow
def test_full_sidewall_study_qualifies_but_rejects_gap_prediction(tmp_path: Path):
    # Replaying all 112 native results distinguishes failure of the model fit
    # from a missing solve or an unresolved wire–substrate coupling.
    root = SPECIFICATION.parent / 'evidence' / 'fastercap-full-study'
    study = _restore_study(root, (root / f'{name}.tar.xz' for name in ('mesh', 'solver', 'domain')), tmp_path)
    qualification = root / 'qualification/qualification.pb.json'
    workflow = read_message(SPECIFICATION, CalibrationWorkflowSpecification())
    budget = workflow.fit.residual_budget_f
    assert budget == 1e-17
    gaps = tuple(workflow.fit.validation_gaps_um)
    if FULL_ARCHIVES:
        _, replay = fit_qualified_sidewall(study, qualification, tmp_path / 'fit', budget, gaps)
    else:
        replay = build_sidewall_fit(replay_study(study, qualification), sha256_file(qualification),
                                    budget, validation_gaps(gaps))
    verified = read_message(qualification, CalibrationQualificationReport())
    assert verified.study.cases == workflow.cases
    assert verified.study.tolerance == workflow.tolerance
    assert len(verified.cases) == 16
    for case in verified.cases:
        assert case.status == CalibrationQualificationStatus.STABILIZED
        assert not case.unresolved_entries and not case.diagnostics
        assert {refinement.axis for refinement in case.refinements} == {MESH, GMRES, DOMAIN}
        for refinement in case.refinements:
            assert len(refinement.changes) == 2
            for change in refinement.changes:
                assert change.within_budget
                assert len(change.entries) == 8
                assert {(item.entry.charge_conductor_id, item.entry.excitation_conductor_id)
                        for item in change.entries} == MUTUAL | WIRE_SUBSTRATE | GROUNDED_DIAGONALS

    saved = read_message(root / 'fit/fit-sidewall.pb.json', CalibrationSidewallFitReport())
    assert replay.study_sha256 == saved.study_sha256 == verified.study_sha256
    assert replay.qualification_sha256 == saved.qualification_sha256
    assert replay.fit.status == saved.fit.status == CalibrationSidewallFitResult.REJECTED
    assert replay.fit.coefficient_f == approx(saved.fit.coefficient_f, rel=1e-12)
    assert replay.fit.separation_offset_um == approx(saved.fit.separation_offset_um, rel=1e-12)
    # The 12 µm length crosses the withheld gap. Count that case once.
    holdouts = {p.id for p in workflow.patterns.patterns if p.role == VALIDATION or p.parallel_wires.gap_um == '0.56'}
    for fit in (replay.fit, saved.fit):
        assert len(fit.training_samples) == 9
        assert max(abs(item.residual_f) for item in fit.training_samples) < budget
        assert len(fit.validation_samples) == len(holdouts) == 7
        assert {item.case_id for item in fit.validation_samples} == holdouts
        failed, = (item for item in fit.validation_samples if abs(item.residual_f) > budget)
        assert failed.case_id == 'met1_g560nm_l16um'
        assert failed.residual_f == approx(12.34082e-18, rel=1e-6)
        gap, = (item for item in fit.gaps if abs(item.distributed_coupling_error_f) > budget)
        assert gap.gap_um == '0.56'
        assert gap.distributed_coupling_error_f == approx(12.32158e-18, rel=1e-6)
