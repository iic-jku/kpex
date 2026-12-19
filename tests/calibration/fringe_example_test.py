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

"""The nominal met1-to-met2 fringe workflow separates both directions and full offsets."""

from decimal import Decimal
from pathlib import Path
import shutil
from typing import Set, Tuple

import numpy as np
import pytest

from kpex.calibration.fringe_fit import FringeGeometry, FringeModel
from kpex.calibration.qualification import QualificationEvaluation, charge_rows
from kpex.calibration.validation import CalibrationError
from kpex.common.artifacts import read_message, sha256_file
from kpex.fastercap.field_solver_backend import controls_message, statistics_message
from kpex.kpex_cli import KpexCLI
from kpex_protobuf.kpex.calibration.coefficients_pb2 import HALO_NORMALIZED
from kpex_protobuf.kpex.calibration.patterns_pb2 import PatternSetSpecification, TRAINING, VALIDATION
from kpex_protobuf.kpex.calibration.qualification_pb2 import (
    CalibrationQualificationStatus as Status, CalibrationRefinementAxis as Axis,
    CalibrationRefinementChange,
)
from kpex_protobuf.kpex.calibration.preparation_pb2 import CalibrationManifest
from kpex_protobuf.kpex.calibration.workflow_pb2 import CalibrationWorkflowFit, CalibrationWorkflowSpecification
from kpex_protobuf.kpex.fastercap.calibration_pb2 import CalibrationControls
from kpex_protobuf.kpex.tech.tech_pb2 import Technology
from tests.common.calibration_fringe_evidence import FRINGE_EXAMPLE, unpack_fringe_pilot
from tests.common.cli_runner import run_cli
from tests.common.calibration_study_evidence import archived_collection, archived_measurement, replay_study
from tests.common.numeric_assertions import approx

SPECIFICATION = FRINGE_EXAMPLE / 'workflow-fastercap.pb.json'
PILOT = FRINGE_EXAMPLE / 'pilot-patterns.pb.json'


def test_nominal_fringe_workflow_generates_and_prepares_an_identifiable_plan(tmp_path: Path):
    specification = read_message(SPECIFICATION, CalibrationWorkflowSpecification())
    output = tmp_path / 'workflow'
    code, message = run_cli(KpexCLI().main, [
        'kpex', 'calibrate', 'makefile', '--specification', str(SPECIFICATION), '--out-dir', str(output),
    ])
    assert code == 0, message
    assert 'No preparation or solves have run' in message
    makefile = (output / 'Makefile').read_text(encoding='utf-8')
    assert 'calibrate fit-fringe' in makefile
    assert '--validation-offsets-um -0.92' in makefile
    assert len(specification.patterns.patterns) == 16
    assert len(specification.runs) == 7
    assert len(specification.runs) * len(specification.patterns.patterns) == 112
    assert {case.case_id for case in specification.cases} == {
        pattern.id for pattern in specification.patterns.patterns
    }

    patterns = specification.patterns.patterns
    sections = {}
    for pattern in patterns:
        geometry = pattern.directional_fringe
        key = (float(pattern.width_um), float(geometry.receiver_width_um),
               float(geometry.lateral_offset_um))
        sections.setdefault(key, []).append(pattern)
        assert geometry.edge_layer == 'met1'
        assert geometry.receiver_layer == 'met2'
        assert key[0] != key[1]
        assert set(pattern.target_ids) == {'met1_to_met2', 'met2_to_met1'}
        assert list(pattern.fixed_input_ids) == ['met2_met1_overlap']
    assert len(sections) == 4
    assert {key[2] for key in sections} == {-0.92, -0.46, -0.23, 1.15}
    overlaps, gaps = [], []
    for key, members in sections.items():
        assert {pattern.length_um for pattern in members if pattern.role == TRAINING} == {'4', '8', '16'}
        assert {pattern.length_um for pattern in members if pattern.role == VALIDATION} == {'12'}
        width = Decimal(members[0].width_um)
        receiver_width = Decimal(members[0].directional_fringe.receiver_width_um)
        offset = Decimal(members[0].directional_fringe.lateral_offset_um)
        a_edges = (Decimal(0), width)
        b_edges = (width + offset, width + offset + receiver_width)
        assert set(a_edges).isdisjoint(b_edges)
        max_separation = max(abs(a - b) for a in a_edges for b in b_edges)
        assert max_separation < Decimal('8')
        intersection = max(Decimal(0), min(a_edges[1], b_edges[1]) - max(a_edges[0], b_edges[0]))
        if intersection > 0:
            overlaps.append(intersection)
            assert intersection < min(width, receiver_width)
        else:
            gap = max(b_edges[0] - a_edges[1], a_edges[0] - b_edges[1])
            assert gap > 0
            gaps.append(gap)
    assert len(overlaps) == 3
    assert len(gaps) == 1
    held_out = [pattern for pattern in patterns
                if float(pattern.directional_fringe.lateral_offset_um) == -0.92]
    assert len(held_out) == 4
    assert {pattern.role for pattern in held_out} == {TRAINING, VALIDATION}
    assert list(specification.fit.validation_offsets_um) == ['-0.92']
    assert specification.fit.method == CalibrationWorkflowFit.FRINGE
    assert specification.fit.residual_budget_f == 1e-17

    # The actual production integral supplies both directional columns. Normalize
    # each column as the fitter does; a low condition number makes their joint
    # coefficients distinguishable after independent finite-length fits.
    pilot_manifest_dir = tmp_path / 'prepared-pilot'
    code, message = run_cli(KpexCLI().main, [
        'kpex', 'calibrate', 'prepare', '--pdk', 'sky130A', '--patterns', str(PILOT),
        '--out-dir', str(pilot_manifest_dir),
    ])
    assert code == 0, message
    manifest = read_message(pilot_manifest_dir / 'manifest.json', CalibrationManifest())
    technology = read_message(pilot_manifest_dir / 'technology.pb.json', Technology())
    assert manifest.technology.name == 'sky130A'
    assert manifest.technology_side_halo_um == 8
    layers = {layer.name: layer for layer in technology.process_stack.layers}
    assert layers['met1'].metal_layer.z + layers['met1'].metal_layer.thickness < layers['met2'].metal_layer.z
    assert manifest.fringe_scale_mode == HALO_NORMALIZED
    overlap, = [row for row in technology.process_parasitics.capacitance.overlaps
                if (row.top_layer_name, row.bottom_layer_name) == ('met2', 'met1')]
    assert overlap.capacitance == pytest.approx(147.570)
    model = FringeModel(overlap.capacitance * 1e-18, manifest.technology_side_halo_um, True)
    held_out_offsets = {float(value) for value in specification.fit.validation_offsets_um}
    training_sections = [key for key in sections if key[2] not in held_out_offsets]
    design = np.array([model.basis(FringeGeometry(*key))[:2] for key in training_sections])
    normalized = design / np.linalg.norm(design, axis=0)
    assert np.linalg.matrix_rank(normalized) == 2
    assert np.linalg.cond(normalized) < 5
    assert np.all(np.linalg.norm(design, axis=0) > 0)

    # The nominal fixed overlap row and both sideoverlap directions survive the
    # real preparation path as typed table bindings without running a solver.
    assert manifest.fixed_inputs[0].id == 'met2_met1_overlap'
    assert manifest.fixed_inputs[0].overlap.top.canonical_layer == 'met2'
    assert manifest.fixed_inputs[0].overlap.bottom.canonical_layer == 'met1'
    targets = {target.id: target for target in manifest.targets}
    assert (targets['met1_to_met2'].sideoverlap.edge.process_profile,
            targets['met1_to_met2'].sideoverlap.receiver.process_profile) == ('met1', 'met2')
    assert (targets['met2_to_met1'].sideoverlap.edge.process_profile,
            targets['met2_to_met1'].sideoverlap.receiver.process_profile) == ('met2', 'met1')

    expected_pairs = {('A', 'B'), ('A', 'subs'), ('B', 'subs')}
    for case in specification.cases:
        assert {(pair.first_conductor_id, pair.second_conductor_id) for pair in case.coupling_pairs} == expected_pairs
        assert case.reference_collection_id == 'reference'
        assert {refinement.axis for refinement in case.refinements} == {
            Axis.LINEAR_SOLVER_TOLERANCE, Axis.INITIAL_MESH_MAX_AREA, Axis.DOMAIN_MARGIN,
        }
    assert specification.memory_limit_bytes == 5 * 1024**3
    assert specification.solver == 'fastercap'
    assert all(run.options.jobs == run.options.threads_per_job == 1 for run in specification.runs)
    assert all(run.options.solver_timeout_seconds == 900 for run in specification.runs)
    runs = {run.id: run for run in specification.runs}
    expected_controls = {
        'mesh-coarse': ('16', 1e-8, 16.0),
        'mesh-medium': ('16', 1e-8, 8.0),
        'reference': ('16', 1e-8, 4.0),
        'solver-coarse': ('16', 1e-4, 4.0),
        'solver-medium': ('16', 1e-6, 4.0),
        'domain-small': ('8', 1e-8, 4.0),
        'domain-medium': ('12', 1e-8, 4.0),
    }
    for run_id, (margin, tolerance, area) in expected_controls.items():
        run = runs[run_id]
        assert run.domain_margin_um == margin
        controls = CalibrationControls()
        assert run.options.solver_controls.Unpack(controls)
        assert controls.gmres_tolerance == tolerance
        assert controls.mesh_max_area_um2 == area
        assert controls.interaction_ratio == 0.5
        assert controls.mesh_min_angle_deg == 30
        assert controls.mesh_refinement == 0.0001953125


def _replay_pilot(tmp_path: Path, name: str) -> QualificationEvaluation:
    root = FRINGE_EXAMPLE / 'evidence/fastercap-pilot'
    study_root = root if name == 'initial' else root / name
    # The panel sweep reuses the 24 µm result from the margin comparison.
    bundles = {
        'initial': ('collections.tar.xz',),
        'margin-24um': ('collections.tar.xz', 'additional-collections.tar.xz'),
        'mesh-24um': ('additional-collections.tar.xz',),
        'panels-24um': ('additional-collections.tar.xz', 'panels-24um/collections.tar.xz'),
        'requalification-24um': ('panels-24um/collections.tar.xz', 'requalification-24um/collections.tar.xz'),
        'margin-28um': ('panels-24um/collections.tar.xz', 'requalification-24um/collections.tar.xz',
                        'margin-28um/collections.tar.xz'),
    }[name]
    unpack_fringe_pilot(tmp_path, bundles)
    study = tmp_path / 'study.pb.json'
    shutil.copyfile(study_root / study.name, study)
    verified = replay_study(study, study_root / 'qualification/qualification.pb.json')
    return verified


def _over_budget(change: CalibrationRefinementChange) -> Set[Tuple[str, str]]:
    observed = {(item.entry.charge_conductor_id, item.entry.excitation_conductor_id)
                for item in change.entries if abs(item.signed_delta_f) > item.allowed_change_f}
    assert change.within_budget == (not observed)
    return observed


def test_fringe_pilot_replays_all_directed_couplings(tmp_path: Path):
    report = _replay_pilot(tmp_path, 'initial').report
    workflow = read_message(SPECIFICATION, CalibrationWorkflowSpecification())
    pilot, = read_message(PILOT, PatternSetSpecification()).patterns
    plan, = report.study.cases
    assert plan == next(case for case in workflow.cases if case.case_id == pilot.id)
    assert report.study.tolerance == workflow.tolerance
    case, = report.cases
    assert case.status == Status.INCOMPLETE
    assert not case.unresolved_entries
    assert {axis.axis for axis in case.refinements} == {
        Axis.INITIAL_MESH_MAX_AREA, Axis.LINEAR_SOLVER_TOLERANCE, Axis.DOMAIN_MARGIN,
    }
    # The two native directions can cross a threshold separately. Check the
    # actual offending entries on each step, including both substrate pairs.
    both_steps = {('A', 'B'), ('B', 'A'), ('B', 'B')}
    expected = {
        (Axis.DOMAIN_MARGIN, 0): both_steps | {('B', 'subs'), ('subs', 'B')},
        (Axis.DOMAIN_MARGIN, 1): both_steps,
    }
    pairs = {(pair.first_conductor_id, pair.second_conductor_id) for pair in plan.coupling_pairs}
    entries = pairs | {(b, a) for a, b in pairs} | {('A', 'A'), ('B', 'B')}
    for axis in case.refinements:
        assert len(axis.changes) == 2
        assert all(not diagnostic.violations for level in axis.levels for diagnostic in level.matrix_diagnostics)
        for step, change in enumerate(axis.changes):
            assert _over_budget(change) == expected.get((axis.axis, step), set())
            assert {(item.entry.charge_conductor_id, item.entry.excitation_conductor_id)
                    for item in change.entries} == entries


@pytest.mark.parametrize('study, control, expected_levels, first_bad_level', [
    ('margin-24um', Axis.DOMAIN_MARGIN, (160000, 200000, 240000), 2),
    ('mesh-24um', Axis.INITIAL_MESH_MAX_AREA, (8, 4, 2), 1),
])
def test_enlarged_fringe_pilot_rejects_nonreciprocal_substrate_coupling(
        tmp_path: Path, study: str, control: int, expected_levels: Tuple[float, ...], first_bad_level: int):
    report = _replay_pilot(tmp_path, study).report
    case, = report.cases
    axis, = case.refinements
    assert axis.axis == control
    assert tuple(level.parameter_value for level in axis.levels) == expected_levels
    assert case.status == axis.status == Status.REJECTED
    for index, level in enumerate(axis.levels):
        violations = [error for diagnostic in level.matrix_diagnostics for error in diagnostic.violations]
        assert violations == (['Reciprocity defect for subs / B'] if index >= first_bad_level else [])

    first, second = axis.changes
    if control == Axis.DOMAIN_MARGIN:
        # Averaging the two native mutual entries would erase the second-step failure.
        assert not _over_budget(first)
        assert _over_budget(second) == {('A', 'B')}
    else:
        # A check of the grounded block alone would pass both mesh changes.
        assert _over_budget(first) == _over_budget(second) == {('subs', 'B')}


def test_fringe_panel_refinement_at_fixed_initial_mesh(tmp_path: Path):
    replay = _replay_pilot(tmp_path, 'panels-24um')
    case, = replay.report.cases
    axis, = case.refinements
    assert axis.axis == Axis.ADAPTIVE_MESH_REFINEMENT
    assert replay.report.study.tolerance == read_message(SPECIFICATION, CalibrationWorkflowSpecification()).tolerance
    reference = replay.references[case.case_id].run
    assert reference.preparation.domain_margin_grid == 240000
    controls = controls_message(reference.manifest.options.solver_controls)
    assert controls.mesh_max_area_um2 == 4
    assert controls.gmres_tolerance == 1e-8
    assert controls.interaction_ratio == 0.5
    assert not controls.HasField('automatic_tolerance')
    assert [level.parameter_value for level in axis.levels] == [
        0.000390625, 0.00029296875, 0.000244140625, 0.0001953125, 0.00017578125, 0.00015625,
        0.00013671875, 0.000126953125, 0.0001171875,
    ]
    stats = [statistics_message(level.solver_statistics) for level in axis.levels]
    assert {item.input_panels for item in stats} == {21917}
    assert [item.refined_panels for item in stats] == [
        28257, 33524, 38876, 46893, 51022, 56500, 65065, 69976, 75152,
    ]

    # Small changes between adjacent meshes can coexist with a nonreciprocal
    # native pair. Keep the four failed levels, including the original reference.
    assert case.status == axis.status == Status.REJECTED
    failed = []
    for level in axis.levels:
        errors = [error for diagnostic in level.matrix_diagnostics for error in diagnostic.violations]
        if errors:
            assert errors == ['Reciprocity defect for subs / B']
            failed.append(level.collection_id)
    assert failed == ['panel-125', 'domain-24', 'panel-90', 'panel-80']
    assert len(axis.changes) == len(stats) - 1
    for change in axis.changes:
        assert len(change.entries) == 8
        assert not _over_budget(change)

    # Reuse the same three finest collections to check both successive
    # changes independently of the failures at coarser settings.
    root = FRINGE_EXAMPLE / 'evidence/fastercap-pilot/panels-24um'
    study = tmp_path / 'fine-study.pb.json'
    shutil.copyfile(root / study.name, study)
    fine = replay_study(study, root / 'fine-qualification/qualification.pb.json')
    assert list(fine.report.study.collections) == replay.report.study.collections[-3:]
    assert fine.report.study.tolerance == replay.report.study.tolerance
    fine_case, = fine.report.cases
    fine_axis, = fine_case.refinements
    assert fine_axis.axis == Axis.ADAPTIVE_MESH_REFINEMENT
    assert fine_axis.status == Status.STABILIZED
    assert list(fine_axis.changes) == axis.changes[-2:]
    assert fine_case.status == Status.INCOMPLETE
    assert fine_case.reference_native_matrix == case.reference_native_matrix
    native = fine_case.reference_native_matrix
    rows = charge_rows(native)
    b, subs = (list(native.conductor_ids).index(name) for name in ('B', 'subs'))
    assert -rows[b, subs] == approx(229.77148e-18, rel=1e-7)
    assert -rows[subs, b] == approx(227.55826e-18, rel=1e-7)


def test_fringe_mesh_change_exceeds_budget_despite_reciprocity(tmp_path: Path):
    replay = _replay_pilot(tmp_path, 'requalification-24um')
    case, = replay.report.cases
    assert replay.report.study.tolerance == read_message(SPECIFICATION, CalibrationWorkflowSpecification()).tolerance
    assert case.status == Status.INCOMPLETE
    axes = {axis.axis: axis for axis in case.refinements}
    assert set(axes) == {Axis.INITIAL_MESH_MAX_AREA, Axis.LINEAR_SOLVER_TOLERANCE,
                         Axis.DOMAIN_MARGIN, Axis.ADAPTIVE_MESH_REFINEMENT}
    assert axes[Axis.LINEAR_SOLVER_TOLERANCE].status == Status.STABILIZED
    assert axes[Axis.ADAPTIVE_MESH_REFINEMENT].status == Status.STABILIZED
    mesh = axes[Axis.INITIAL_MESH_MAX_AREA]
    assert mesh.status == Status.INCOMPLETE
    assert [level.parameter_value for level in mesh.levels] == [16, 8, 4]
    assert all(not diag.violations for level in mesh.levels for diag in level.matrix_diagnostics)
    first, second = mesh.changes
    assert not _over_budget(first)
    # A reciprocal result at each level can still move too far between meshes.
    assert _over_budget(second) == {('subs', 'B')}
    entry, = (item for item in second.entries if item.entry.charge_conductor_id == 'subs'
              and item.entry.excitation_conductor_id == 'B')
    assert entry.signed_delta_f == approx(5.23701e-18, rel=1e-6)
    assert entry.allowed_change_f == approx(0.02 * 227.55826e-18, rel=1e-7)

    margin = axes[Axis.DOMAIN_MARGIN]
    assert margin.status == Status.INCOMPLETE
    assert [level.parameter_value for level in margin.levels] == [160000, 200000, 240000]
    first, second = margin.changes
    assert _over_budget(first) == {('A', 'B'), ('B', 'A')}
    assert not _over_budget(second)

    # Further initial refinement brings back a reciprocity failure, even
    # though both entries of the mutual pair still pass their change tests.
    root = FRINGE_EXAMPLE / 'evidence/fastercap-pilot/requalification-24um'
    study = tmp_path / 'finer-mesh-study.pb.json'
    shutil.copyfile(root / study.name, study)
    finer = replay_study(study, root / 'finer-mesh-qualification.pb.json')
    fine_case, = finer.report.cases
    fine_mesh, = fine_case.refinements
    assert fine_case.status == fine_mesh.status == Status.REJECTED
    assert [level.parameter_value for level in fine_mesh.levels] == [16, 8, 4, 2]
    assert _over_budget(fine_mesh.changes[-1]) == {('subs', 'B')}
    errors = [error for diagnostic in fine_mesh.levels[-1].matrix_diagnostics for error in diagnostic.violations]
    assert errors == ['Reciprocity defect for subs / B']


def test_fringe_margin_steps_pass_but_reference_is_nonreciprocal(tmp_path: Path):
    replay = _replay_pilot(tmp_path, 'margin-28um')
    case, = replay.report.cases
    margin, = case.refinements
    assert case.status == margin.status == Status.REJECTED
    assert margin.axis == Axis.DOMAIN_MARGIN
    assert [level.parameter_value for level in margin.levels] == [160000, 200000, 240000, 280000]
    assert all(len(change.entries) == 8 for change in margin.changes)
    assert [_over_budget(change) for change in margin.changes] == [{('A', 'B'), ('B', 'A')}, set(), set()]

    # The two entries move apart. Neither exceeds its margin budget,
    # but their difference at the final level exceeds the reciprocity budget.
    assert all(not diag.violations for level in margin.levels[:-1] for diag in level.matrix_diagnostics)
    failed = [error for diag in margin.levels[-1].matrix_diagnostics for error in diag.violations]
    assert failed == ['Reciprocity defect for subs / B']
    native = case.reference_native_matrix
    b, subs = (list(native.conductor_ids).index(name) for name in ('B', 'subs'))
    rows = charge_rows(native)
    assert -rows[b, subs] == approx(231.77988e-18, rel=1e-7)
    assert -rows[subs, b] == approx(225.90924e-18, rel=1e-7)
    reference = replay.references[case.case_id].run
    assert reference.preparation.domain_margin_grid == 280000
    controls = controls_message(reference.manifest.options.solver_controls)
    assert controls.mesh_max_area_um2 == 4
    assert controls.mesh_refinement == 0.0001171875
    assert controls.interaction_ratio == 0.5
    assert controls.gmres_tolerance == 1e-8


def test_archived_measurement_checks_recorded_solver_controls(tmp_path: Path):
    # The compact archive omits panel files but retains the command, report
    # and typed controls. A different interaction ratio must still be detected.
    unpack_fringe_pilot(tmp_path, ('panels-24um/collections.tar.xz',))
    path = tmp_path / 'collected' / 'panel-60' / 'collection.pb.json'
    run = archived_collection(path, sha256_file(path))
    case = run.manifest.cases[0]
    measurement = archived_measurement(run, case.case_id)
    assert measurement.evaluation.native_matrix.rows

    controls = controls_message(run.manifest.options.solver_controls)
    controls.interaction_ratio *= 2
    run.manifest.options.solver_controls.Pack(controls)
    with pytest.raises(CalibrationError, match='command'):
        archived_measurement(run, case.case_id)


def test_fringe_interaction_ratio_preserves_panels_but_misses_reciprocity(tmp_path: Path):
    unpack_fringe_pilot(tmp_path, ('additional-collections.tar.xz', 'requalification-24um/collections.tar.xz',
                             'margin-28um/collections.tar.xz'))
    # The first two runs isolate the interaction ratio. The last two have
    # equal products of -m and -d but different panel hierarchies.
    reference = None
    for stage, mesh, ratio, panels, links, upper_af, subs_af in [
        ('mesh-fine-24', 0.0001953125, 0.5, 50874, 113141354, 230.12534, 219.24730),
        ('ratio-3', 0.0001953125, 0.3, 50874, 116557550, 229.69968, 218.78848),
        ('mesh-2', 0.0001171875, 0.5, 77176, 188322120, 229.61721, 218.35365),
    ]:
        path = tmp_path / 'collected' / stage / 'collection.pb.json'
        run = archived_collection(path, sha256_file(path))
        measurement = archived_measurement(run, 'w138_r046_oN023_l004')
        assert run.preparation.domain_margin_grid == 240000
        assert len(measurement.solver_inputs) == 34
        settings = controls_message(run.manifest.options.solver_controls)
        assert settings.mesh_max_area_um2 == 2 and settings.gmres_tolerance == 1e-8
        assert (settings.mesh_refinement, settings.interaction_ratio) == (mesh, ratio)
        settings.ClearField('mesh_refinement')
        settings.ClearField('interaction_ratio')
        comparable = (run.manifest.solver, run.manifest.preparation, measurement.solver_inputs, settings)
        if reference is None:
            reference = comparable
        assert comparable == reference

        stats = statistics_message(measurement.record.solver_statistics)
        assert (stats.input_panels, stats.refined_panels, stats.links) == (32933, panels, links)
        matrix = measurement.evaluation.native_matrix
        b, subs = (list(matrix.conductor_ids).index(name) for name in ('B', 'subs'))
        rows = charge_rows(matrix)
        upper, substrate = -rows[b, subs], -rows[subs, b]
        assert (upper, substrate) == approx((upper_af * 1e-18, subs_af * 1e-18), rel=1e-7)
        assert abs(upper - substrate) > max(2e-18, 0.02 * max(upper, substrate))
