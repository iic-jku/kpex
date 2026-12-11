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

"""Reproducible substrate study with algebraically independent fit terms and serial solves."""

from pathlib import Path
import re

import numpy as np
import pytest

from kpex.common.artifacts import read_message
from kpex.calibration.makefile import generate_makefile
from kpex_protobuf.kpex.calibration.coefficients_pb2 import SubstrateTarget
from kpex_protobuf.kpex.calibration.patterns_pb2 import TRAINING, VALIDATION
from kpex_protobuf.kpex.calibration.qualification_pb2 import CalibrationRefinementAxis as Axis
from kpex_protobuf.kpex.calibration.workflow_pb2 import CalibrationWorkflowFit, CalibrationWorkflowSpecification
from kpex_protobuf.kpex.result.capacitance_matrix_pb2 import ElectrostaticBoundaryConditions as Boundary
from tests.common.numeric_assertions import approx

ROOT = Path(__file__).resolve().parents[2] / 'examples/calibration/sky130-substrate'


def test_substrate_workflow_selects_explicit_pair_and_independent_rectangle_terms(tmp_path: Path):
    controls_type = pytest.importorskip('klayout_pex_plugins.palace.options').CalibrationControls
    specification = read_message(ROOT / 'workflow-palace.pb.json', CalibrationWorkflowSpecification())
    generate_makefile(ROOT / 'workflow-palace.pb.json', tmp_path / 'workflow')
    assert specification.pdk == 'sky130A'
    assert specification.solver == 'palace'
    assert specification.fit.method == CalibrationWorkflowFit.SUBSTRATE
    assert specification.fit.residual_budget_f == approx(1e-17)
    assert specification.tolerance.absolute_floor_f == approx(2e-18)
    assert specification.tolerance.relative_tolerance == approx(0.02)
    target, = specification.patterns.targets
    assert target.substrate.layer.canonical_layer == target.substrate.layer.process_profile == 'met1'
    assert set(target.substrate.parameters) == {SubstrateTarget.AREA, SubstrateTarget.PERIMETER}
    training = [p for p in specification.patterns.patterns if p.role == TRAINING]
    holdouts = [p for p in specification.patterns.patterns if p.role == VALIDATION]
    assert {(p.width_um, p.length_um) for p in training} == {
        ('2', '4'), ('2', '10'), ('4', '4'), ('4', '10'), ('6', '8'), ('6', '12')}
    assert {(p.width_um, p.length_um) for p in holdouts} == {('3', '9'), ('5', '6')}
    for pattern in specification.patterns.patterns:
        assert pattern.substrate.layer == 'met1'
        assert list(pattern.target_ids) == [target.id]
        assert not pattern.fixed_input_ids
    # Varying both dimensions distinguishes the algebraic columns, not necessarily
    # the physical area and fringe contributions of finite plates.
    # Holdouts must not enter this design or the coefficient fit.
    design = np.array([[float(p.width_um) * float(p.length_um),
                        2 * (float(p.width_um) + float(p.length_um)), 1] for p in training])
    normalized = design / np.linalg.norm(design, axis=0)
    assert np.linalg.matrix_rank(normalized) == 3
    assert np.linalg.cond(normalized) < 30
    assert {c.case_id for c in specification.cases} == {p.id for p in specification.patterns.patterns}
    for case in specification.cases:
        pair, = case.coupling_pairs
        # A diagonal includes exterior coupling; fit-substrate needs the native pair.
        assert (pair.first_conductor_id, pair.second_conductor_id) == ('A', 'subs')
        assert case.refinements == specification.cases[0].refinements
    assert specification.memory_limit_bytes == 5 * 1024 ** 3
    assert all(r.options.jobs == r.options.threads_per_job == 1 for r in specification.runs)
    assert all(r.options.solver_timeout_seconds == 900 for r in specification.runs)
    runs = {run.id: run for run in specification.runs}
    # Check the formal workflow statements, excluding the archived results and
    # the separate surface-placement probes from the count.
    readme = ' '.join((ROOT / 'README.md').read_text(encoding='utf-8').replace('**', '').split())
    solve_counts = re.findall(r'The formal workflow\b[^.]*?\b(\d+) (?:solves|solver invocations)\b', readme)
    assert len(solve_counts) == 1, 'README must state the formal workflow solve count'
    solve_count = len(specification.cases) * len(runs)
    assert int(solve_counts[0]) == solve_count
    boundaries = re.findall(r'The outer boundary (?:is|has) (grounded|zero normal flux)\.', readme)
    assert len(boundaries) == 1, 'README must state the current outer boundary condition'
    boundary_conditions = {'grounded': Boundary.GROUND, 'zero normal flux': Boundary.ZERO_NORMAL_FLUX}
    expected_boundary = boundary_conditions[boundaries[0]]
    for run in runs.values():
        controls = controls_type()
        assert run.options.solver_controls.Unpack(controls)
        assert controls.outer_boundary == expected_boundary, run.id
    for refinement in specification.cases[0].refinements:
        margins = [runs[name].domain_margin_um for name in refinement.collection_ids]
        assert margins == (['8', '12', '16', '24'] if refinement.axis == Axis.DOMAIN_MARGIN
                           else ['24'] * len(margins))
        fixed_controls = []
        for name in refinement.collection_ids:
            controls = controls_type()
            assert runs[name].options.solver_controls.Unpack(controls)
            assert controls.error_estimator_tolerance == 0.01
            assert controls.mesh_size_edge_um == 0.3
            assert controls.mesh_size_max_um == 3
            assert controls.polynomial_order == 3
            surface = next(s for s in controls.enclosing_surfaces if s.conductor_id == 'A')
            assert surface.conductor_id == 'A'
            assert surface.lateral_clearance_um == surface.below_clearance_um == surface.above_clearance_um == 0.5
            if refinement.axis == Axis.INITIAL_MESH_SIZE:
                controls.ClearField('mesh_scale')
            elif refinement.axis == Axis.LINEAR_SOLVER_TOLERANCE:
                controls.ClearField('linear_solver_tolerance')
            elif refinement.axis == Axis.EXTERIOR_PADDING:
                controls.ClearField('exterior_padding_um')
            else:
                assert refinement.axis == Axis.DOMAIN_MARGIN
            fixed_controls.append(controls)
        assert all(c == fixed_controls[-1] for c in fixed_controls)
    reference = controls_type()
    assert runs['reference'].options.solver_controls.Unpack(reference)
    for name, factor in [('surface-nearer', 0.75), ('surface-farther', 1.25)]:
        probe = read_message(ROOT / f'{name}.pb.json', controls_type())
        expected = controls_type()
        expected.CopyFrom(reference)
        surface = next(s for s in expected.enclosing_surfaces if s.conductor_id == 'A')
        surface.lateral_clearance_um *= factor
        surface.below_clearance_um *= factor
        surface.above_clearance_um *= factor
        assert probe == expected
