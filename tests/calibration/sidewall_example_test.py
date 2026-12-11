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
import tarfile

from kpex.calibration.makefile import generate_makefile
from kpex.calibration.qualification import evaluate_qualification
from kpex.common.artifacts import read_message
from kpex_protobuf.kpex.calibration.coefficients_pb2 import SidewallTarget
from kpex_protobuf.kpex.calibration.patterns_pb2 import PatternSetSpecification, TRAINING, VALIDATION
from kpex_protobuf.kpex.calibration.qualification_pb2 import (
    CalibrationQualificationReport, CalibrationQualificationStatus, CalibrationRefinementAxis,
)
from kpex_protobuf.kpex.calibration.workflow_pb2 import CalibrationWorkflowFit, CalibrationWorkflowSpecification

SPECIFICATION = (Path(__file__).resolve().parents[2]
                 / 'examples/calibration/sky130-sidewall/workflow-fastercap.pb.json')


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
    coarse, = (run for run in specification.runs if run.id == 'mesh-coarse')
    assert pilot.domain_margin_um == coarse.domain_margin_um

    assert {case.case_id for case in specification.cases} == {pattern.id for pattern in patterns}
    for case in specification.cases:
        pair, = case.coupling_pairs
        assert (pair.first_conductor_id, pair.second_conductor_id) == ('A', 'B')
    assert len(specification.runs) == 7
    assert specification.memory_limit_bytes == 5 * 1024 ** 3
    assert all(run.options.jobs == run.options.threads_per_job == 1 for run in specification.runs)
    assert all(run.options.solver_timeout_seconds == 900 for run in specification.runs)

    commands = (output / 'Makefile').read_text(encoding='utf-8').splitlines()
    fit, = (line.split() for line in commands if 'calibrate fit-sidewall ' in line)
    gap_option = fit.index('--validation-gaps-um')
    assert list(takewhile(lambda token: not token.startswith('--'), fit[gap_option + 1:])) == ['0.56']


def test_sidewall_pilot_mesh_evidence_replays_offline(tmp_path: Path):
    root = SPECIFICATION.parent / 'evidence/fastercap-initial-mesh'
    with tarfile.open(root / 'collections.tar.gz', 'r:gz') as archive:
        archive.extractall(tmp_path, filter='data')
    study = tmp_path / 'study.pb.json'
    shutil.copyfile(root / study.name, study)
    replayed = evaluate_qualification(study).report
    archived = read_message(root / 'qualification.pb.json', CalibrationQualificationReport())

    assert replayed.study_sha256 == archived.study_sha256
    current, = replayed.cases
    saved, = archived.cases
    assert current.case_id == saved.case_id == 'met1_g280nm_l4um'
    assert current.reference_native_matrix == saved.reference_native_matrix
    # This pilot exercises the initial mesh only. The domain and GMRES series are independent.
    assert current.status == saved.status == CalibrationQualificationStatus.INCOMPLETE
    mesh, = current.refinements
    saved_mesh, = saved.refinements
    assert mesh.axis == saved_mesh.axis == CalibrationRefinementAxis.INITIAL_MESH_MAX_AREA
    assert mesh.status == saved_mesh.status == CalibrationQualificationStatus.STABILIZED
    assert [level.parameter_value for level in mesh.levels] == [16.0, 8.0, 4.0]
    assert len(mesh.changes) == len(saved_mesh.changes) == 2
    for change, saved_change in zip(mesh.changes, saved_mesh.changes):
        assert change == saved_change
        # The grounded two-wire block alone would discard both wire–substrate couplings.
        assert {(item.entry.charge_conductor_id, item.entry.excitation_conductor_id)
                for item in change.entries} == {
            ('A', 'A'), ('A', 'B'), ('B', 'A'), ('B', 'B'),
            ('A', 'subs'), ('subs', 'A'), ('B', 'subs'), ('subs', 'B'),
        }
