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

"""Identifiable overlap geometry and shared inputs for independent solvers."""

from pathlib import Path
import re
from typing import Dict, Iterable, Set, Tuple

import numpy as np
import pytest

from kpex.calibration.artifacts import read_message
from kpex.calibration.makefile import generate_makefile
from kpex_protobuf.kpex.calibration.patterns_pb2 import (
    PatternSetSpecification, PatternSpecification, TRAINING, VALIDATION)
from kpex_protobuf.kpex.calibration.workflow_pb2 import CalibrationWorkflowSpecification
from kpex_protobuf.kpex.calibration.qualification_pb2 import CalibrationRefinementAxis as Axis
from kpex_protobuf.kpex.result.capacitance_matrix_pb2 import ElectrostaticBoundaryConditions as Boundary

ROOT = Path(__file__).resolve().parents[2] / 'examples/calibration/sky130-overlap'


def rectangle_sizes(patterns: Iterable[PatternSpecification]) -> Set[Tuple[float, float]]:
    return {(float(pattern.width_um), float(pattern.length_um)) for pattern in patterns}


def documented_solves() -> Dict[str, int]:
    """The solve counts that the README gives for planning the eight-shape workflows."""
    text = ' '.join((ROOT / 'README.md').read_text(encoding='utf-8').split())
    counts = re.search(r'The eight-shape Palace workflow has (\d+) solves\. '
                       r'The FasterCap and KQCircuits workflows have (\d+) each\.', text)
    assert counts, 'README no longer states the solve counts of the workflows'
    return {'palace': int(counts[1]), 'fastercap': int(counts[2]), 'kqcircuits': int(counts[2])}


def test_overlap_example_separates_holdouts_and_identifies_three_fit_terms(tmp_path: Path):
    specification = read_message(ROOT / 'workflow-fastercap.pb.json', CalibrationWorkflowSpecification())
    generate_makefile(ROOT / 'workflow-fastercap.pb.json', tmp_path / 'workflow')
    training = [p for p in specification.patterns.patterns if p.role == TRAINING]
    holdouts = [p for p in specification.patterns.patterns if p.role == VALIDATION]
    assert rectangle_sizes(training) == {(2, 4), (2, 10), (4, 4), (4, 10), (6, 8), (6, 12)}
    assert rectangle_sizes(holdouts) == {(3, 9), (5, 6)}
    assert rectangle_sizes(training).isdisjoint(rectangle_sizes(holdouts))
    # A range of areas alone is insufficient: equal-width rectangles leave the
    # area, perimeter and intercept columns dependent. Check the actual design.
    design = np.array([[w * length, 2 * (w + length), 1]
                       for w, length in sorted(rectangle_sizes(training))])
    normalized = design / np.linalg.norm(design, axis=0)
    assert np.linalg.matrix_rank(normalized) == 3
    assert np.linalg.cond(normalized) < 30
    for case in specification.cases:
        assert {(p.first_conductor_id, p.second_conductor_id) for p in case.coupling_pairs} == {
            ('A', 'B'), ('A', 'subs'), ('B', 'subs')}
    pilot = read_message(ROOT / 'pilot-patterns.pb.json', PatternSetSpecification())
    assert len(pilot.patterns) == 1
    assert pilot.patterns[0] == next(p for p in training if p.id == 'plate_6x8')
    assert pilot.targets == specification.patterns.targets
    assert pilot.domain_margin_um == '16'
    assert {case.case_id for case in specification.cases} == {p.id for p in specification.patterns.patterns}
    assert documented_solves()['fastercap'] == len(specification.runs) * len(specification.cases)


@pytest.mark.parametrize("solver, reference_margin, domain_margins", [
    ("palace", "16", ("8", "12", "16")),
    ("kqcircuits", "16", ("8", "12", "16")),
])
def test_fem_comparison_uses_identical_physical_patterns(
        tmp_path: Path, solver: str, reference_margin: str, domain_margins: Tuple[str, ...]):
    backend_options = pytest.importorskip(f'klayout_pex_plugins.{solver}.options')
    fastercap = read_message(ROOT / 'workflow-fastercap.pb.json', CalibrationWorkflowSpecification())
    fem = read_message(ROOT / f'workflow-{solver}.pb.json', CalibrationWorkflowSpecification())
    generate_makefile(ROOT / f'workflow-{solver}.pb.json', tmp_path / solver)
    # Plate patterns stay identical. Palace varies the numerical exterior while
    # keeping the physical stack window equal to FasterCap's reference scene.
    plate_patterns = PatternSetSpecification()
    plate_patterns.CopyFrom(fem.patterns)
    plate_patterns.ClearField('domain_margin_um')
    expected_patterns = PatternSetSpecification()
    expected_patterns.CopyFrom(fastercap.patterns)
    expected_patterns.ClearField('domain_margin_um')
    assert plate_patterns == expected_patterns
    assert fem.patterns.domain_margin_um == reference_margin
    assert fem.tolerance == fastercap.tolerance
    assert fem.fit == fastercap.fit
    expected_margins = {name: reference_margin for name in (
        'mesh-coarse', 'mesh-medium', 'reference', 'solver-coarse', 'solver-medium')}
    if solver == 'palace':
        expected_margins.update({name: '16' for name in ('exterior-4', 'exterior-8', 'exterior-12')})
        expected_margins.update({'domain-8': '8', 'domain-12': '12'})
    else:
        expected_margins.update({'domain-small': '8', 'domain-medium': '12'})
    assert {run.id: run.domain_margin_um for run in fem.runs} == expected_margins
    # Users size their runtime and resource budget by this count: adding a
    # refinement series must update it (#727).
    assert documented_solves()[solver] == len(fem.runs) * len(fem.cases)
    # These are executable examples: preserve containment and serial execution
    # when adding patterns or editing a numerical refinement series.
    for specification in (fastercap, fem):
        assert specification.memory_limit_bytes == 5 * 1024 ** 3
        assert all(run.options.jobs == run.options.threads_per_job == 1 for run in specification.runs)
        assert all(run.options.solver_timeout_seconds == 900 for run in specification.runs)

    # Refinement must vary the declared control alone. Changing base lengths,
    # even at a constant ratio, changes the fixed controls of these backends.
    runs = {run.id: run for run in fem.runs}
    assert all(case.refinements == fem.cases[0].refinements for case in fem.cases)
    for refinement in fem.cases[0].refinements:
        margins = tuple(runs[name].domain_margin_um for name in refinement.collection_ids)
        if refinement.axis == Axis.DOMAIN_MARGIN:
            assert margins == domain_margins
        else:
            # Mesh and tolerance evidence from the old reference domain cannot
            # qualify a new larger-domain reference, even if its own values pass.
            assert all(margin == reference_margin for margin in margins)
        fixed_controls = []
        padding_values = []
        for collection_id in refinement.collection_ids:
            controls = backend_options.CalibrationControls()
            assert runs[collection_id].options.solver_controls.Unpack(controls)
            if solver == 'palace':
                # Omission delegates to Palace's slower native default. Keep the
                # tested fixed-mesh estimator explicit in every generated run.
                assert controls.HasField('error_estimator_tolerance')
                assert controls.error_estimator_tolerance == 1e-2
                assert controls.outer_boundary == Boundary.GROUND
                padding_values.append(controls.exterior_padding_um)
            if refinement.axis == Axis.INITIAL_MESH_SIZE:
                controls.ClearField('mesh_scale')
            elif refinement.axis == Axis.LINEAR_SOLVER_TOLERANCE:
                controls.ClearField('linear_solver_tolerance')
            elif refinement.axis == Axis.EXTERIOR_PADDING:
                controls.ClearField('exterior_padding_um')
            else:
                assert refinement.axis == Axis.DOMAIN_MARGIN
            fixed_controls.append(controls)
        assert all(controls == fixed_controls[-1] for controls in fixed_controls)
        if solver == 'palace':
            assert padding_values == ([4, 8, 12, 16] if refinement.axis == Axis.EXTERIOR_PADDING else [16]*len(padding_values))
