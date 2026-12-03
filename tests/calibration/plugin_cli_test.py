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

"""Shared options-file CLI validation without preparing geometry or running solvers."""

import argparse
from pathlib import Path
from types import SimpleNamespace
from typing import List

import pytest
from google.protobuf.json_format import MessageToJson

from kpex.calibration.solve_cli import add_execution_subparsers, run_execution_command
from kpex.fastercap.calibration_execution import FasterCapSolveOptions, options_message
from kpex_protobuf.kpex.fastercap.calibration_pb2 import CalibrationControls


def arguments(tmp_path: Path, extra: List[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest='calibration_command')
    add_execution_subparsers(commands)
    return parser.parse_args(['solve', '--manifest', str(tmp_path / 'unused.json'), '--out-dir', str(tmp_path / 'run'), *extra])


def test_manual_typed_controls_do_not_inherit_automatic_default(tmp_path: Path, monkeypatch):
    expected = FasterCapSolveOptions(mesh_refinement=0.1, gmres_tolerance=1e-8, jobs=2)
    packed = options_message(expected)
    controls = CalibrationControls()
    packed.solver_controls.Unpack(controls)
    path = tmp_path / 'controls.pb.json'
    path.write_text(MessageToJson(controls), encoding='utf-8')
    captured = {}
    def solve(*args, **kwargs):
        captured.update(kwargs)
        return SimpleNamespace(manifest_path='manifest', collection_path='collection', successful_cases=1, failed_cases=0)
    monkeypatch.setattr('kpex.calibration.solve.solve_calibration', solve)
    run_execution_command(arguments(tmp_path, ['--solver-options', str(path), '--jobs', '2', '--solver-exe', 'chosen']))
    assert captured['options'] == expected
    assert captured['executable'] == 'chosen'


@pytest.mark.parametrize('extra', [
    ['--solver-options', 'unused', '--fastercap-mesh-refinement', '0.1'],
    ['--solver-exe', 'one', '--fastercap-exe', 'two'],
    ['--solver-options', 'unused', '--mesh-max-area-um2', '0'],
])
def test_conflicting_controls_rejected_before_io(tmp_path: Path, extra: List[str], monkeypatch):
    monkeypatch.setattr('kpex.calibration.solve.solve_calibration', lambda *a, **k: pytest.fail('must not start'))
    with pytest.raises(SystemExit) as exc:
        run_execution_command(arguments(tmp_path, extra))
    assert exc.value.code != 0



def test_palace_typed_file_preserves_controls_and_common_execution_settings(tmp_path: Path, monkeypatch):
    module = pytest.importorskip('klayout_pex_plugins.palace.options')
    from klayout_pex_plugins.palace.protobuf.calibration_pb2 import CalibrationControls as PalaceControls
    expected = module.PalaceSolveOptions(polynomial_order=2, mesh_scale=0.25, threads_per_job=3)
    controls = PalaceControls()
    module.options_message(expected).solver_controls.Unpack(controls)
    path = tmp_path / 'palace.pb.json'
    path.write_text(MessageToJson(controls), encoding='utf-8')
    captured = {}
    def solve(*args, **kwargs):
        captured.update(kwargs)
        return SimpleNamespace(manifest_path='manifest', collection_path='collection', successful_cases=1, failed_cases=0)
    monkeypatch.setattr('kpex.calibration.solve.solve_calibration', solve)
    run_execution_command(arguments(tmp_path, ['--solver', 'palace', '--solver-options', str(path),
                                              '--threads-per-job', '3', '--solver-exe', 'native-palace']))
    assert captured['options'] == expected
    assert captured['executable'] == 'native-palace'
    assert captured['solver_name'] == 'palace'


@pytest.mark.parametrize('extra', [['--fastercap-exe', 'unused'], ['--mesh-max-area-um2', '1']])
def test_palace_rejects_fastercap_controls_before_solving(tmp_path: Path, monkeypatch, extra: List[str]):
    pytest.importorskip('klayout_pex_plugins.palace.options')
    monkeypatch.setattr('kpex.calibration.solve.solve_calibration', lambda *args, **kwargs: pytest.fail('must not solve'))
    with pytest.raises(SystemExit) as exc:
        run_execution_command(arguments(tmp_path, ['--solver', 'palace', *extra]))
    assert exc.value.code != 0
