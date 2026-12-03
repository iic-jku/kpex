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
from typing import Iterable, Set, Tuple

import numpy as np
import pytest

from kpex.calibration.artifacts import read_message
from kpex.calibration.makefile import generate_makefile
from kpex_protobuf.kpex.calibration.patterns_pb2 import PatternSetSpecification, PatternSpecification, TRAINING, VALIDATION
from kpex_protobuf.kpex.calibration.workflow_pb2 import CalibrationWorkflowSpecification

ROOT = Path(__file__).resolve().parents[2] / 'examples/calibration/sky130-overlap'


def rectangle_sizes(patterns: Iterable[PatternSpecification]) -> Set[Tuple[float, float]]:
    return {(float(pattern.width_um), float(pattern.length_um)) for pattern in patterns}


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


def test_palace_comparison_uses_identical_physical_patterns(tmp_path: Path):
    pytest.importorskip('klayout_pex_plugins.palace.options')
    fastercap = read_message(ROOT / 'workflow-fastercap.pb.json', CalibrationWorkflowSpecification())
    palace = read_message(ROOT / 'workflow-palace.pb.json', CalibrationWorkflowSpecification())
    generate_makefile(ROOT / 'workflow-palace.pb.json', tmp_path / 'palace')
    assert palace.patterns == fastercap.patterns
    assert palace.tolerance == fastercap.tolerance
    assert palace.fit == fastercap.fit
    assert {r.id: r.domain_margin_um for r in palace.runs} == {
        r.id: r.domain_margin_um for r in fastercap.runs}
    # These are executable examples: preserve containment and serial execution
    # when adding patterns or editing a numerical refinement series.
    for specification in (fastercap, palace):
        assert specification.memory_limit_bytes == 5 * 1024 ** 3
        assert len(specification.runs) == 7
        assert all(run.options.jobs == run.options.threads_per_job == 1 for run in specification.runs)
        assert all(run.options.solver_timeout_seconds == 900 for run in specification.runs)
