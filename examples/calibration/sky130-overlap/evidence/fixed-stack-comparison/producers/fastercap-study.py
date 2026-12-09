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

"""Diagnostic grounded enclosure, matched to the saved Palace numerical box."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from fractions import Fraction

from kpex.plugin_api.v1.calibration_artifacts import read_message
from klayout_pex_plugins.palace.protobuf.calibration_pb2 import CalibrationInput
from klayout_pex_plugins.gmsh.domain import grid_um, validate_domain_geometry

p = argparse.ArgumentParser()
p.add_argument('--name', required=True)
p.add_argument('--refinement', required=True)
args = p.parse_args()
root = Path('/tmp/kpex-exterior-domain-20261206')
receipt = read_message(root / 'palace-coarse/cases/plate_6x8/inputs/calibration-input.pb.json', CalibrationInput())
validate_domain_geometry(receipt.domain, 16)
box = receipt.domain.numerical_extent
grid = grid_um(receipt.domain.units)
lo = tuple(float(v * grid) for v in (box.lower_left.x, box.lower_left.y, box.lower_left.z))
hi = tuple(float(v * grid) for v in (box.upper_right.x, box.upper_right.y, box.upper_right.z))
# Eight vertices and six outward-oriented quads. Conductor panels share a single
# name. Each edge occurs exactly twice, so there is no hole in the enclosure.
vertices = [(x, y, z) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
faces = [(0,1,3,2), (4,6,7,5), (0,4,5,1), (2,3,7,6), (0,2,6,4), (1,5,7,3)]
edges = Counter(tuple(sorted((face[i], face[(i+1)%4]))) for face in faces for i in range(4))
assert len(edges) == 12 and set(edges.values()) == {2}
old = Path('/tmp/kpex-684/fastercap-reference/cases/plate_6x8/inputs')
run = root / args.name
run.mkdir()
inputs = run / 'inputs'
shutil.copytree(old, inputs)
for path in old.iterdir():
    assert path.read_bytes() == (inputs / path.name).read_bytes()
enclosure = '0 Closed grounded comparison enclosure\n'
for face in faces:
    enclosure += 'Q enclosure ' + ' '.join(format(v, '.12g') for i in face for v in vertices[i]) + '\n'
(inputs / 'enclosure.geo').write_text(enclosure, encoding='utf-8')
deck = inputs / 'geometry.lst'
with deck.open('a', encoding='utf-8') as stream:
    stream.write(f'C enclosure.geo {receipt.domain.background_relative_permittivity:.12g} 0 0 0\n')
assert deck.read_bytes().startswith((old / 'geometry.lst').read_bytes())
binary = Path('/tmp/kpex-boundary-comparison-20261206/build/FasterCap')
assert hashlib.sha256(binary.read_bytes()).hexdigest() == 'd2998d5b00eda13f18d8794ef2085be6a143cea85dc8c19bd6c38513b32a3ed0'
report = run / 'numerical-report.json'
command = [str(binary), '-b', '-i', '-v', '-m'+args.refinement, '-t1e-08', '-d0.5', '-f0', '-ap',
           '--report='+str(report), str(deck)]
description = (f'Grounded enclosure bounds {lo} to {hi} um, eps_r={receipt.domain.background_relative_permittivity}\n'
    'Physical material panels are unchanged. Extra conductor enclosure is held at 0 V when selecting the original 3x3 block.\n'
    'Native four-conductor diagnostic, not a standard KPEX calibration collection.\n')
(run / 'experiment.txt').write_text(description, encoding='utf-8')
print(description, flush=True)
with (run / 'solver.log').open('x', encoding='utf-8') as stream:
    result = subprocess.run(command, cwd=run, stdout=stream, stderr=subprocess.STDOUT, timeout=900)
assert result.returncode == 0, (run / 'solver.log').read_text(encoding='utf-8')[-6000:]
data = json.loads(report.read_text(encoding='utf-8'))
assert data['build']['source_dirty'] == {'FasterCap': False, 'LinAlgebra': False, 'Geometry': False}
print('ITERATION', data['iterations'][-1], flush=True)
