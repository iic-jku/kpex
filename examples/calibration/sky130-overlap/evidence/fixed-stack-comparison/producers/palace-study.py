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

"""Matched physical-stack comparison using the public Palace preparation path."""
import argparse
import hashlib
from pathlib import Path
import subprocess

from kpex.plugin_api.v1.calibration_artifacts import artifact_reference, read_message, write_message
from kpex_protobuf.kpex.pex25d.pex25d_scene_pb2 import PEX25DScene
from kpex_protobuf.kpex.calibration.preparation_pb2 import CalibrationCase
from kpex_protobuf.kpex.calibration.solving_pb2 import (
    CalibrationSolveOptions, CalibrationRunCase, CalibrationRunCheckpoint, CalibrationCaseResult)
from kpex_protobuf.kpex.result.capacitance_matrix_pb2 import ElectrostaticBoundaryConditions as Boundary
from klayout_pex_plugins.palace.options import options_from_message
from klayout_pex_plugins.palace.protobuf.calibration_pb2 import CalibrationControls, CalibrationInput
from klayout_pex_plugins.palace.execution import prepare_case
from klayout_pex_plugins.palace.calibration import PalaceCalibrationBackend

p = argparse.ArgumentParser()
p.add_argument('--name', required=True)
p.add_argument('--mesh-scale', type=float, required=True)
args = p.parse_args()
source = Path('/tmp/kpex-palace-0.4.1-pilot-20261205')
scene_bytes = (source / 'cases/plate_6x8/prepared-16/case_plate_6x8.pex25d.scene.pb').read_bytes()
assert hashlib.sha256(scene_bytes).hexdigest() == '2f13cda252c25ca87d68b67b75fc7d74524dba812cdda29488d62daccdd41db8'
scene = PEX25DScene.FromString(scene_bytes)
controls = read_message(source / 'options/domain-16.pb.json', CalibrationControls())
controls.outer_boundary = Boundary.GROUND
controls.exterior_padding_um = 16
controls.mesh_scale = args.mesh_scale
controls.enclosing_surfaces.add(conductor_id='subs', lateral_clearance_um=.2,
                               below_clearance_um=.2, above_clearance_um=.2)
typed = CalibrationSolveOptions(jobs=1, threads_per_job=1, solver_timeout_seconds=900)
typed.solver_controls.Pack(controls)
options = options_from_message(typed)
root = Path('/tmp/kpex-exterior-domain-20261206') / args.name
inputs = root / 'cases/plate_6x8/inputs'
inputs.mkdir(parents=True)
case = CalibrationRunCase(case_id='plate_6x8', log_path='cases/plate_6x8/solver.log')
paths, primary = prepare_case(scene, inputs, options, case)
assert scene.SerializeToString(deterministic=True) == PEX25DScene.FromString(scene_bytes).SerializeToString(deterministic=True)
(inputs / 'original-scene.pb').write_bytes(scene_bytes)
case.primary_input_path = primary.relative_to(root).as_posix()
case.inputs.extend(artifact_reference(path, root) for path in [*paths, inputs / 'original-scene.pb'])
backend = PalaceCalibrationBackend()
solver = backend.solver_identity('palace')
write_message(root / 'solver-identity.pb.json', solver)
write_message(root / 'run-case.pb.json', case)
write_message(root / 'options.pb.json', typed)
log = root / case.log_path
with log.open('x', encoding='utf-8') as stream:
    result = subprocess.run(backend.execution_arguments(case, solver, root, options), cwd=inputs,
        stdout=stream, stderr=subprocess.STDOUT, timeout=900)
assert result.returncode == 0, log.read_text(encoding='utf-8')[-6000:]
checkpoint = CalibrationRunCheckpoint(case_id=case.case_id, log=artifact_reference(log, root))
for output in case.outputs:
    path = root / output.path
    if path.is_file():
        checkpoint.outputs.add(artifact=artifact_reference(path, root), role=output.role)
pattern = CalibrationCase(id=case.case_id)
pattern.measurement.conductor_order.extend(['A', 'B'])
pattern.measurement.reference.profile = 'subs'
record = CalibrationCaseResult(case_id=case.case_id)
backend.collect_result(case, checkpoint, pattern, root, solver.version, record)
assert record.status == CalibrationCaseResult.COLLECTED, record.diagnostics
backend.verify_result(case, checkpoint, pattern, root, record, solver.version)
write_message(root / 'checkpoint.pb.json', checkpoint)
write_message(root / 'result.pb.json', record)
receipt = read_message(primary.with_name('calibration-input.pb.json'), CalibrationInput())
print(receipt.domain, flush=True)
for evaluation in record.evaluations:
    matrix = evaluation.native_matrix
    print(evaluation.derivation, list(matrix.conductor_ids), [[x * 1e18 for x in row.values] for row in matrix.rows], flush=True)
