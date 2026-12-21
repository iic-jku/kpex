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
"""kpex extract --field-solver: an installed backend prepares, KPEX runs, the backend collects."""

from __future__ import annotations

from importlib import metadata
import json
import logging
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from unittest import mock

import allure
import pytest
from google.protobuf.empty_pb2 import Empty

import klayout.db as kdb

from kpex import pex25d
from kpex.common.artifacts import sha256_file
from kpex.common.field_solver import FieldSolverError, SolveOptions
from kpex.common.pex_result import read_pex_result, write_pex_result
from kpex.field_solver_extraction import saved_layout_run
from kpex.kpex_cli import CLI_LOG_NAMES, KpexCLI
from kpex.pex25d.accounting import SceneCapacitanceMap
from kpex.pex25d.diagnostics import ExitCode
from kpex.plugin_api.v1.field_solver import FIELD_SOLVER_ENTRY_POINT_GROUP
from kpex.run_result import FileKind
from kpex_protobuf.kpex.result.capacitance_matrix_pb2 import (
    CapacitanceDerivation as Derivation, CapacitanceTransformation as Transformation,
    ElectrostaticBoundaryConditions as Boundary, MaxwellCapacitanceMatrix,
)
from kpex_protobuf.kpex.result.pex_result_pb2 import PEXResult
from kpex_protobuf.kpex.result.solver_conductor_pb2 import ElectricalBody
from kpex_protobuf.kpex.result.solver_execution_pb2 import SolverArtifactRole as Role, SolverIdentity
from kpex_protobuf.kpex.result.solver_run_pb2 import (
    SolverRunCase, SolverRunCaseResult, SolverRunCheckpoint, SolverRunOptions,
)
from tests.common.cli_runner import run_cli, run_result
from tests.common.csv_comparison import assert_csv_matches_expected
from tests.common.lvsdb_fixtures import klayout_exe_path, lvsdb_fixture_path
from tests.common.numeric_assertions import approx
from tests.common.pdk_test_config import PDKName, PDKTestConfig
from tests.common.plugin_entry_points import EntryPoint
from tests.pex25d.pex25d_fixtures import (GROUND_CUTOUT_UNDER_BURIED_PART, WITHOUT_DOMAIN_OF_BURIED_PART,
                                          buried_accounting_part_scene, buried_interior,
                                          interior_on_ground_plane_of_its_net, sloped_middle)


sky130a = PDKTestConfig(PDKName.SKY130A)
PLATE_GDS = sky130a.gds_path('test_patterns', 'single_plate_100um_x_100um_li1_over_substrate.gds.gz')
CELL = 'single_plate_100um_x_100um_li1_over_substrate'

# Independently specified Maxwell matrices in fF, by conductor: 300 fF between the plate
# and the substrate net sky130_gnd, 10 fF from the plate and 20 fF from the substrate to
# the exterior. The secondary derivation differs, so that the netlist shows which one it took.
PRIMARY = {('PLATE', 'PLATE'): 310., ('sky130_gnd', 'sky130_gnd'): 320., 'coupling': -300.}
SECONDARY = {('PLATE', 'PLATE'): 620., ('sky130_gnd', 'sky130_gnd'): 640., 'coupling': -600.}

SOLVER = """\
import json, pathlib, sys
matrices = json.loads(pathlib.Path('matrices.json').read_text(encoding='utf-8'))
if matrices['fail']:
    sys.exit(3)
pathlib.Path('../report.json').write_text(json.dumps(matrices), encoding='utf-8')
print('solved', len(matrices['conductors']), 'conductors')
"""


def rows(conductors: Sequence[str], specification: Dict[Any, float]) -> List[List[float]]:
    return [[specification.get((a, b), specification['coupling']) * 1e-15 for b in conductors] for a in conductors]


class LayoutBackend:
    """Its solver, the Python interpreter, writes the specified matrices of the scene's conductors.

    Mode collect-only: as installed where only its saved results are collected again, which fails
    when anything identifies its executable, prepares or runs a case.
    """

    def __init__(self, mode: str):
        self.mode = mode

    @classmethod
    def solver_name(cls) -> str:
        return 'layout-fixture'

    def default_executable(self) -> str:
        return sys.executable

    def default_options(self) -> SolveOptions:
        return SolveOptions()

    def options_message(self, options: SolveOptions) -> SolverRunOptions:
        message = SolverRunOptions(jobs=options.jobs, threads_per_job=options.threads_per_job,
                                   solver_timeout_seconds=options.solver_timeout_seconds)
        message.solver_controls.Pack(Empty())
        return message

    def options_from_message(self, options: SolverRunOptions) -> SolveOptions:
        assert options.solver_controls.Is(Empty.DESCRIPTOR)
        return SolveOptions(jobs=options.jobs, threads_per_job=options.threads_per_job,
                            solver_timeout_seconds=options.solver_timeout_seconds)

    def solver_identity(self, executable: str) -> SolverIdentity:
        assert self.mode != 'collect-only', 'must not identify the executable'
        path = Path(executable).resolve()
        if self.mode == 'launcher':
            # A launcher, a disposable file, of the interpreter that it identifies, as a wrapper script would,
            # or a command, which only names it
            if os.path.dirname(executable):
                path.read_bytes()
            path = Path(sys.executable).resolve()
        elif self.mode == 'wrapper':
            # A disposable launcher that names its solver, which the backend identifies: a disposable file too,
            # which the run rejects before it starts it, or the interpreter
            path = Path(path.read_text(encoding='utf-8')).resolve()
        return SolverIdentity(name=self.solver_name(), version='1', executable_path=str(path),
                              executable_sha256=sha256_file(path), operating_system='test', architecture='test')

    def prepare_case(self, scene: Any, directory: Path, options: SolveOptions,
                     solver: SolverIdentity, case: SolverRunCase) -> Tuple[List[Path], Path]:
        assert self.mode != 'collect-only', 'must not prepare a case'
        directory.mkdir()
        # In the order of the solver, which need not be that of the scene
        conductors = sorted(SceneCapacitanceMap(scene).parts, reverse=True)
        if self.mode == 'omitted-conductor':
            conductors.remove('sky130_gnd')
        matrices = dict(conductors=conductors, fail=self.mode == 'solver-fails',
                        energy=rows(conductors, PRIMARY), charge=rows(conductors, SECONDARY))
        (directory / 'matrices.json').write_text(json.dumps(matrices), encoding='utf-8')
        (directory / 'solve.py').write_text(SOLVER, encoding='utf-8')
        case.outputs.add(path=f'cases/{case.case_id}/report.json', role=Role.NUMERICAL_REPORT, required=True)
        if self.mode == 'missing-output':
            # Declared, but never written by the solver
            case.outputs.add(path=f'cases/{case.case_id}/missing.json', role=Role.NUMERICAL_REPORT, required=True)
        case.conductor_ids.extend(conductors + (['GHOST'] if self.mode == 'unknown-conductor' else []))
        return [directory / 'matrices.json', directory / 'solve.py'], directory / 'solve.py'

    def execution_arguments(self, case: SolverRunCase, solver: SolverIdentity, root: Path,
                            options: SolveOptions) -> Tuple[str, ...]:
        assert self.mode != 'collect-only', 'must not run the solver'
        return solver.executable_path, str(root / case.primary_input_path)

    def collect_result(self, case: SolverRunCase, checkpoint: SolverRunCheckpoint, root: Path,
                       solver: SolverIdentity, options: SolveOptions, conductor_ids: Sequence[str],
                       record: SolverRunCaseResult):
        report, = [item.artifact for item in checkpoint.outputs if item.role == Role.NUMERICAL_REPORT]
        matrices = json.loads((root / report.path).read_text(encoding='utf-8'))
        for derivation, name in ((Derivation.SURFACE_CHARGE, 'charge'), (Derivation.FIELD_ENERGY, 'energy')):
            evaluation = record.evaluations.add(derivation=derivation)
            native = evaluation.native_matrix
            native.unit = MaxwellCapacitanceMatrix.FARAD
            native.index_convention = MaxwellCapacitanceMatrix.CHARGE_ROWS
            native.conductor_selection = MaxwellCapacitanceMatrix.ALL_CONDUCTORS
            native.boundary_conditions.outer_boundary = Boundary.OPEN_DOMAIN
            native.conductor_ids.extend(matrices['conductors'])
            native.native_labels.extend(matrices['conductors'])
            for values in matrices[name]:
                native.rows.add(values=values)
            if self.mode != 'no-sources':
                evaluation.source_artifacts.append(report)
            if self.mode == 'no-labels':
                native.ClearField('native_labels')
        if self.mode == 'changed-report':
            # After collection, so that the evidence no longer matches the matrix
            with open(root / report.path, 'a', encoding='utf-8') as file:
                file.write('\n')
        # A collection that has changed since the result was saved, e.g. of a newer version of the backend
        record.primary_derivation = Derivation.SURFACE_CHARGE if self.mode == 'other-collection' \
            else Derivation.FIELD_ENERGY
        record.status = SolverRunCaseResult.COLLECTED


@pytest.fixture
def install(monkeypatch: pytest.MonkeyPatch) -> Callable[[str], None]:
    """Install the backend in the mode, as a plugin of another distribution."""
    discover = metadata.entry_points

    def installed(mode: str):
        entry = EntryPoint('layout-fixture', factory=lambda: LayoutBackend(mode))
        monkeypatch.setattr('kpex.plugin.registry.metadata.entry_points',
                            lambda **kw: [entry] if kw.get('group') == FIELD_SOLVER_ENTRY_POINT_GROUP
                            else discover(**kw))
    return installed


def extract_arguments(out_dir: Path, *options: str) -> List[str]:
    return ['extract', '--pdk', sky130a.name, '--lvsdb', lvsdb_fixture_path(sky130a.name, PLATE_GDS),
            '--out-dir', str(out_dir), '--diel', 'none', '--threads', '2', *options]


def extract(out_dir: Path, *options: str) -> Tuple[int, str, KpexCLI]:
    cli = KpexCLI()
    code, output = run_cli(cli.main, ['kpex', *extract_arguments(out_dir, *options)])
    return code, output, cli


def files_below(directory: Path) -> Dict[str, bytes]:
    return {path.relative_to(directory).as_posix(): path.read_bytes()
            for path in sorted(directory.rglob('*')) if path.is_file()}


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Field Solver")
def test_installed_backend_extracts_layout_into_saved_result_and_netlist(install: Callable[[str], None],
                                                                        tmp_path: Path):
    install('success')
    code, output, cli = extract(tmp_path, '--field-solver', 'layout-fixture')
    assert code == 0, output
    run_dir = Path(cli.run_result.run_dir)
    saved, = [Path(item.path) for item in cli.run_result.files if item.kind == FileKind.PEX_RESULT]
    assert saved.name.startswith(f'{CELL}_FieldSolver_Result')
    unchecked = read_pex_result(saved).top_cell_extraction_result.c_result.field_solver_result
    scene = pex25d.read(str(run_dir / unchecked.scene.path))
    conductors = list(SceneCapacitanceMap(scene).parts)
    assert sorted(conductors) == ['PLATE', 'sky130_gnd']
    field = read_pex_result(saved, conductor_ids=conductors).top_cell_extraction_result.c_result.field_solver_result
    # The matrix of the primary derivation, in the solver's order, as collected
    assert field.derivation == Derivation.FIELD_ENERGY
    assert list(field.native_matrix.conductor_ids) == ['sky130_gnd', 'PLATE']
    assert [list(row.values) for row in field.native_matrix.rows] == rows(['sky130_gnd', 'PLATE'], PRIMARY)
    assert field.solver.name.endswith('layout-fixture')
    # Without the scene, the saved result says which body each axis of the native matrix is, in its order,
    # and its netlist matrix joins them into the nets of the netlist. The scene has no accounting regions,
    # so each net is one conductor, and the netlist matrix is the symmetrized native one, in its order.
    assert {c.conductor_id: (c.body.kind, c.body.name, list(c.accounting_regions), c.layer, c.ground_plane)
            for c in field.conductors} == {'PLATE': (ElectricalBody.NET, 'PLATE', [], '', False),
                                           'sky130_gnd': (ElectricalBody.NET, 'sky130_gnd', [], '', False)}
    assert [c.conductor_id for c in field.conductors] == ['sky130_gnd', 'PLATE']
    netlist = field.netlist_matrix
    assert [item.kind for item in netlist.transformations] == [Transformation.SYMMETRIZATION,
                                                               Transformation.AGGREGATION]
    assert list(netlist.transformations[1].aggregation.group_ids) == ['sky130_gnd', 'PLATE']
    assert list(netlist.matrix.conductor_ids) == ['sky130_gnd', 'PLATE']
    assert [list(row.values) for row in netlist.matrix.rows] == [
        approx(row) for row in rows(['sky130_gnd', 'PLATE'], PRIMARY)]
    # The controls of the backend, with which a collection reads the outputs again
    assert field.options.solver_controls.Is(Empty.DESCRIPTOR)
    assert (field.options.jobs, field.options.threads_per_job) == (1, 2)
    assert field.inputs[0].path == 'FieldSolver_Run/cases/layout/inputs/solve.py'
    assert field.log.path == 'FieldSolver_Run/cases/layout/solver.log'
    assert [item.path for item in field.source_artifacts] == ['FieldSolver_Run/cases/layout/report.json']
    assert unchecked.scene.path == 'FieldSolver_Run/layout.pex25d.scene.pb'
    assert not (run_dir / 'FasterCap_Input_Files').exists()
    # The LVS database and technology that the scene derives from, fingerprinted before they were read
    lvsdb = lvsdb_fixture_path(sky130a.name, PLATE_GDS)
    inputs = read_pex_result(saved, conductor_ids=conductors).inputs
    assert (inputs.lvs_database_input.path, inputs.lvs_database_input.sha256) == (lvsdb, sha256_file(Path(lvsdb)))
    assert not inputs.HasField('lvs_database_artifact') and not inputs.HasField('layout')
    assert inputs.technology.technology_id == sky130a.name

    csv_path, = [item.path for item in cli.run_result.files if item.kind == FileKind.NETLIST_CSV]
    assert_csv_matches_expected(csv_path, """Device;Net1;Net2;Capacitance [fF]
Cext_0_1;sky130_gnd;PLATE;300.0
Cext_1_1;PLATE;sky130_gnd;10.0""")
    result = run_result(run_dir)
    assert (result['stage'], result['exit_code'], result['engines']) == ('done', 0, ['KPEX/FieldSolver'])
    engines = {(item['kind'], item['engine']) for item in result['files'] if item.get('engine')}
    assert {(kind, 'KPEX/FieldSolver') for kind in ('log', 'pex_result', 'netlist')} <= engines


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Field Solver", "Result File")
def test_input_that_changed_while_the_solver_ran_publishes_no_result(install: Callable[[str], None],
                                                                     tmp_path: Path):
    # The result would name the fingerprint of the input as it was read, not as it is now
    from kpex.common import field_solver_run

    install('success')
    lvsdb = tmp_path / Path(lvsdb_fixture_path(sky130a.name, PLATE_GDS)).name
    shutil.copyfile(lvsdb_fixture_path(sky130a.name, PLATE_GDS), lvsdb)
    execute = field_solver_run.execute_run_case

    def executed(*arguments: Any) -> Any:
        checkpoint = execute(*arguments)
        lvsdb.write_bytes(b'another LVS database')
        return checkpoint

    with mock.patch.object(field_solver_run, 'execute_run_case', side_effect=executed):
        code, output, cli = extract(tmp_path / 'out', '--field-solver', 'layout-fixture', '--lvsdb', str(lvsdb))
    assert code == ExitCode.DIAGNOSTIC_ERRORS, output
    assert f"Extraction input '{lvsdb}' changed during the run (SHA256 mismatch)" in ' '.join(output.split()), output
    assert not [item for item in cli.run_result.files if item.kind in (FileKind.PEX_RESULT, FileKind.NETLIST)]
    assert not list(Path(cli.run_result.run_dir).glob(f'{CELL}_FieldSolver_Result*'))


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Field Solver")
def test_rerun_replaces_earlier_run_and_failure_leaves_no_result(install: Callable[[str], None], tmp_path: Path):
    # Sequence: a successful run, a failing rerun, a successful rerun. The run directory of
    # the backend is replaced each time, so neither stale inputs nor a stale result survive.
    install('success')
    code, output, cli = extract(tmp_path, '--field-solver', 'layout-fixture')
    assert code == 0, output
    run_dir = Path(cli.run_result.run_dir)
    saved = [run_dir / name for name in (f'{CELL}_FieldSolver_Result.pb', f'{CELL}_FieldSolver_Result.pb.json')]
    assert any(path.exists() for path in saved)
    stale = run_dir / 'FieldSolver_Run' / 'cases' / 'layout' / 'inputs' / 'stale.txt'
    stale.write_text('from an earlier run', encoding='utf-8')

    install('solver-fails')
    code, output, cli = extract(tmp_path, '--field-solver', 'layout-fixture')
    assert code == ExitCode.DIAGNOSTIC_ERRORS, output
    assert 'Traceback' not in output
    assert not any(path.exists() for path in saved)
    assert not stale.exists()
    log = run_dir / 'FieldSolver_Run' / 'cases' / 'layout' / 'solver.log'
    assert log.is_file()
    result = run_result(run_dir)
    assert (result['stage'], result['exit_code']) == ('field-solver', ExitCode.DIAGNOSTIC_ERRORS)
    assert str(log) in [item['path'] for item in result['files'] if item['kind'] == 'log']

    install('success')
    code, output, _ = extract(tmp_path, '--field-solver', 'layout-fixture')
    assert code == 0, output
    assert any(path.exists() for path in saved)


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Field Solver")
def test_field_solver_run_keeps_the_scene_of_an_earlier_fastercap_result(install: Callable[[str], None],
                                                                        tmp_path: Path):
    # The saved result of --fastercap refers to its scene by hash: a later --field-solver run in the
    # same output directory, e.g. with other options, must not replace it
    install('success')
    code, output, cli = extract(tmp_path, '--field-solver', 'layout-fixture')
    assert code == 0, output
    fastercap_scene = Path(cli.run_result.run_dir) / 'FasterCap_Run' / 'layout.pex25d.scene.pb'
    fastercap_scene.parent.mkdir()
    fastercap_scene.write_bytes(b'scene of the FasterCap result')
    code, output, _ = extract(tmp_path, '--field-solver', 'layout-fixture')
    assert code == 0, output
    assert fastercap_scene.read_bytes() == b'scene of the FasterCap result'
@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Field Solver")
# The netlist maps exactly the conductors of the scene to nets: an extra conductor would have no net,
# and an omitted one, here the substrate, would lose its capacitances, even with a consistent matrix.
@pytest.mark.parametrize('mode, message', [
    ('unknown-conductor', "prepared conductors that are not in the scene: ['GHOST']"),
    ('omitted-conductor', "did not prepare the conductors of the scene ['sky130_gnd']"),
])
def test_conductors_other_than_the_scene_fail_before_the_solver_runs(install: Callable[[str], None],
                                                                    tmp_path: Path, mode: str, message: str):
    install(mode)
    code, output, cli = extract(tmp_path, '--field-solver', 'layout-fixture')
    assert code == ExitCode.DIAGNOSTIC_ERRORS, output
    assert message in ' '.join(output.split())
    assert not (Path(cli.run_result.run_dir) / 'FieldSolver_Run' / 'cases' / 'layout' / 'solver.log').exists()
    assert not [item for item in cli.run_result.files if item.kind == FileKind.PEX_RESULT]


@allure.parent_suite("Unit Tests")
@allure.tag("Field Solver")
# The netlist would lose the capacitances of a part that the backend left out by mistake, here the exposed
# A or A#x1 beside the buried A#x0: the host requires every part that the backend doesn't declare without
# surface. It cannot check a declaration without the backend's model, as for A and A#x1 beside a prepared
# A#x0, but it rejects one of what has surface in any geometry: the reference, which spans the field, also
# where it belongs to the net of a body that has other parts, and every part of a body.
@pytest.mark.parametrize('replacements, prepared, without_surface, message', [
    ((), ['A', 'A#x0', 'A#x1', 'REF#substrate'], [], None),
    ((), ['A', 'A#x1', 'REF#substrate'], ['A#x0'], None),
    ((), ['A#x0', 'REF#substrate'], ['A', 'A#x1'], None),
    ((), ['A', 'A#x1', 'REF#substrate'], [], "did not prepare the conductors of the scene ['A#x0']"),
    ((), ['A#x0', 'A#x1', 'REF#substrate'], [], "did not prepare the conductors of the scene ['A']"),
    ((), ['A', 'A#x0', 'REF#substrate'], [], "did not prepare the conductors of the scene ['A#x1']"),
    ((), ['A', 'A#x0', 'REF#substrate'], ['GHOST'],
     "declared conductors without surface that are not in the scene: ['GHOST']"),
    ((), ['A', 'A#x0', 'A#x1'], ['REF#substrate'],
     "declared conductors without surface that always have surface: ['REF#substrate']"),
    ((), ['REF#substrate'], ['A', 'A#x0', 'A#x1'],
     "declared conductors without surface that always have surface: ['A', 'A#x0', 'A#x1']"),
    (interior_on_ground_plane_of_its_net(), ['A', 'A#x1', 'B'], ['A#x0', 'A#substrate'],
     "declared conductors without surface that always have surface: ['A#substrate']"),
    (interior_on_ground_plane_of_its_net(), ['A', 'A#x1', 'A#substrate'], ['A#x0', 'B'],
     "declared conductors without surface that always have surface: ['B']"),
], ids=['all-prepared', 'buried-declared', 'exposed-declared', 'buried-dropped', 'exposed-dropped',
        'other-exposed-dropped', 'unknown-declared', 'reference-declared', 'body-declared',
        'reference-of-net-declared', 'other-body-declared'])
def test_layout_case_requires_the_parts_not_declared_without_surface(
        tmp_path: Path, caplog: pytest.LogCaptureFixture, replacements: Tuple[Tuple[str, str], ...],
        prepared: List[str], without_surface: List[str], message: Optional[str]):
    from kpex.common.field_solver import FieldSolverError
    from kpex.field_solver_extraction import prepare_layout_case
    from tests.common.saved_fastercap_result import fastercap_selection, small_deck_export
    scene = buried_accounting_part_scene(*replacements)
    accounting = SceneCapacitanceMap(scene)
    with small_deck_export(prepared, without_surface), caplog.at_level(logging.INFO):
        if message:
            with pytest.raises(FieldSolverError, match=re.escape(message)):
                prepare_layout_case(fastercap_selection(), scene, tmp_path, accounting)
        else:
            case = prepare_layout_case(fastercap_selection(), scene, tmp_path, accounting)
            assert (list(case.conductor_ids), list(case.conductor_ids_without_surface)) == (prepared, without_surface)
    logged = f'declared the conductors {sorted(without_surface)} without surface'
    assert (logged in caplog.text) == bool(without_surface and not message)


@allure.parent_suite("Unit Tests")
@allure.tag("Field Solver")
# The host accepts FasterCap's deck, which declares A#x0 without surface where its model has none:
# touching the boundary of its body at a corner only, on the sloping side of the body, beside a ground
# cutout under the whole geometry, or on the ground plane of its net, with or without a domain.
# FasterCap prepares A#x0 where an edge of it lies on the slope.
@pytest.mark.parametrize('replacements, without_surface', [
    ((sloped_middle('0 0 4 0 2 2 0 2'), buried_interior('1 0.5 2.5 0.5 2.5 1.5 1 1.5')), ['A#x0']),
    ((sloped_middle('0 0 4 0 2 2 0 2'), buried_interior('1 0.5 3.5 0.5 2.5 1.5 1 1.5')), []),
    (GROUND_CUTOUT_UNDER_BURIED_PART, ['A#x0']),
    (GROUND_CUTOUT_UNDER_BURIED_PART + WITHOUT_DOMAIN_OF_BURIED_PART, ['A#x0']),
    (interior_on_ground_plane_of_its_net(), ['A#x0']),
    (interior_on_ground_plane_of_its_net() + WITHOUT_DOMAIN_OF_BURIED_PART, ['A#x0']),
], ids=['corner-on-slope', 'edge-on-slope', 'ground-cutout', 'ground-cutout-without-domain',
        'on-ground-plane-of-its-net', 'on-ground-plane-of-its-net-without-domain'])
def test_fastercap_layout_case_declares_the_parts_without_surface(tmp_path: Path,
                                                                  replacements: Tuple[Tuple[str, str], ...],
                                                                  without_surface: List[str]):
    from kpex.field_solver_extraction import prepare_layout_case
    from tests.common.saved_fastercap_result import fastercap_selection
    scene = buried_accounting_part_scene(*replacements)
    accounting = SceneCapacitanceMap(scene)
    case = prepare_layout_case(fastercap_selection(), scene, tmp_path, accounting)
    assert list(case.conductor_ids_without_surface) == without_surface
    assert set(accounting.parts) - set(case.conductor_ids) == set(without_surface)


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Field Solver")
# A collection that a reader of the saved result would reject must publish neither the result nor
# its netlists: a declared output that the solver did not write, a matrix without its sources or
# its native labels, and evidence that changed after collection. Each one alone, as the successful
# run of test_installed_backend_extracts_layout_into_saved_result_and_netlist differs from all of them.
@pytest.mark.parametrize('mode, message', [
    ('missing-output', 'Required solver outputs missing: cases/layout/missing.json'),
    ('no-sources', 'the sources of the native matrix are missing'),
    ('no-labels', 'the native matrix needs one native label per conductor'),
    ('changed-report', "Artifact 'FieldSolver_Run/cases/layout/report.json' has changed (SHA256 mismatch)"),
])
def test_collection_without_its_evidence_publishes_nothing(install: Callable[[str], None], tmp_path: Path,
                                                          mode: str, message: str):
    install(mode)
    code, output, cli = extract(tmp_path, '--field-solver', 'layout-fixture')
    assert code == ExitCode.DIAGNOSTIC_ERRORS, output
    assert message in ' '.join(output.split()), output
    assert 'Traceback' not in output
    assert not [item for item in cli.run_result.files if item.kind in (FileKind.PEX_RESULT, FileKind.NETLIST,
                                                                         FileKind.NETLIST_CSV)]
    run_dir = Path(cli.run_result.run_dir)
    assert not list(run_dir.glob(f'{CELL}_FieldSolver_Result*'))
    assert not list(run_dir.glob('*.spice'))


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Field Solver")
# Each run removes the run directory of the backend before preparing its case, and the saved result refers
# to its files by hash: an input there would be lost, an output there would replace the evidence. Also by
# another name, a link to the directory. The parser rejects an output that is an input (ExitCode.USAGE),
# argument validation the others (1), before the solver runs. Messages name the paths as the platform spells them.
@pytest.mark.parametrize('case, code, message', [
    ('options-in-run', 1, '--field-solver-options {options} lies in the field-solver run directory {run}, '
                          'which the run removes first'),
    ('options-through-link', 1, '--field-solver-options {options} lies in the field-solver run directory {run}, '
                                'which the run removes first'),
    ('options-as-netlist', ExitCode.USAGE, '--out-netlist {options} would overwrite --field-solver-options {options}'),
    ('executable-in-run', 1, '--field-solver-exe {executable} lies in the field-solver run directory {run}, '
                             'which the run removes first'),
    ('executable-linking-into-run', 1, '--field-solver-exe {executable} lies in the field-solver run directory '
                                       '{run}, which the run removes first'),
    ('executable-as-netlist', ExitCode.USAGE,
     '--out-netlist {executable} would overwrite --field-solver-exe {executable}'),
    ('netlist-in-run', 1, '--out-netlist {report} lies in the field-solver run directory {run}, '
                          'which only the backend writes'),
    ('result-in-run', 1, '--out-result {result} lies in the field-solver run directory {run}, '
                         'which only the backend writes'),
])
def test_inputs_and_outputs_in_the_run_directory_of_the_backend_fail(install: Callable[[str], None],
                                                                    tmp_path: Path, case: str, code: int,
                                                                    message: str):
    # The launcher runs the interpreter: without these checks, each run would succeed and lose the file
    install('launcher')
    code_of_first_run, output, cli = extract(tmp_path / 'out', '--field-solver', 'layout-fixture')
    assert code_of_first_run == 0, output
    run = Path(cli.run_result.run_dir) / 'FieldSolver_Run'
    report = run / 'cases' / 'layout' / 'report.json'
    evidence = report.read_bytes()
    link = tmp_path / 'link'
    if case == 'options-through-link':
        link.symlink_to(run, True)
    # Disposable inputs. Each case puts one in the run directory or also names it as an output.
    options = {'options-in-run': run / 'controls.pb.json', 'options-through-link': link / 'controls.pb.json'
               }.get(case, tmp_path / 'controls.pb.json')
    executable = {'executable-in-run': run / 'launcher', 'executable-linking-into-run': tmp_path / 'launcher-link'
                  }.get(case, tmp_path / 'launcher')
    launcher = run / 'launcher' if case == 'executable-linking-into-run' else executable
    kept = {options: b'{}', launcher: b'launcher'}
    for path, content in kept.items():
        path.write_bytes(content)
    if case == 'executable-linking-into-run':
        executable.symlink_to(launcher)
    result = run / 'result.pb.json'
    arguments = {'options-as-netlist': ('--out-netlist', str(options)),
                 'executable-as-netlist': ('--out-netlist', str(executable)),
                 'netlist-in-run': ('--out-netlist', str(report)),
                 'result-in-run': ('--out-result', str(result))}.get(case, ())
    exit_code, output, _ = extract(tmp_path / 'out', '--field-solver', 'layout-fixture',
                                   '--field-solver-options', str(options), '--field-solver-exe', str(executable),
                                   *arguments)
    assert exit_code == code, output
    expected = message.format(options=options, executable=executable, run=run, report=report, result=result)
    assert expected in ' '.join(output.split()), output
    assert {path: path.read_bytes() if path.exists() else None for path in kept} == kept
    assert report.read_bytes() == evidence
    # Also not the run result of the failed run
    assert not result.exists()


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Field Solver")
def test_options_and_executable_elsewhere_are_read_and_kept(install: Callable[[str], None], tmp_path: Path,
                                                            monkeypatch: pytest.MonkeyPatch):
    # The control of test_inputs_and_outputs_in_the_run_directory_of_the_backend_fail: distinct files outside
    # the run directory, also after an earlier run
    install('launcher')
    options, launcher, netlist = tmp_path / 'controls.pb.json', tmp_path / 'launcher', tmp_path / 'netlist.spice'
    options.write_bytes(b'{}')
    launcher.write_bytes(b'launcher')
    metadata = tmp_path / 'run.json'
    # Fresh, then a retry, whose earlier run defers --out-result to argument validation
    for _ in range(2):
        code, output, _ = extract(tmp_path / 'out', '--field-solver', 'layout-fixture',
                                  '--field-solver-options', str(options), '--field-solver-exe', str(launcher),
                                  '--out-netlist', str(netlist), '--out-result', str(metadata))
        assert code == 0, output
        assert json.loads(metadata.read_text(encoding='utf-8'))['exit_code'] == 0
        metadata.unlink()
    assert (options.read_bytes(), launcher.read_bytes()) == (b'{}', b'launcher')
    assert netlist.read_text(encoding='utf-8').startswith('*')
    # A command, without a directory, is no file: a file of its name is the netlist, not the executable
    monkeypatch.chdir(tmp_path)
    code, output, _ = extract(tmp_path / 'out', '--field-solver', 'layout-fixture',
                              '--field-solver-exe', 'launcher', '--out-netlist', 'launcher')
    assert code == 0, output
    assert launcher.read_text(encoding='utf-8').startswith('*')


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Field Solver", "Result File")
# The run result is written also for a run that fails. The parser knows the file that --field-solver-exe names
# (ExitCode.USAGE), argument validation the one that the backend identifies (1). Fresh --out-dir: before
# argument validation, if not deferred. Retry: an earlier run in --out-dir defers it to argument validation.
@pytest.mark.parametrize('executable', ['named', 'identified'])
@pytest.mark.parametrize('out_dir', ['fresh', 'retry'])
def test_run_result_never_overwrites_the_executable(install: Callable[[str], None], tmp_path: Path,
                                                    executable: str, out_dir: str):
    install('wrapper')
    launcher, solver = tmp_path / 'launcher', tmp_path / 'solver'
    kept = {launcher: str(solver).encode('utf-8'), solver: b'solver'}
    for path, content in kept.items():
        path.write_bytes(content)
    out = tmp_path / 'out'
    if out_dir == 'retry':
        (out / f'earlier__{CELL}').mkdir(parents=True)
    target, code, description = (launcher, ExitCode.USAGE, f'--field-solver-exe {launcher}') \
        if executable == 'named' else \
        (solver, 1, f'the executable {solver.resolve()} of --field-solver layout-fixture')
    exit_code, output, _ = extract(out, '--field-solver', 'layout-fixture', '--field-solver-exe', str(launcher),
                                   '--out-result', str(target))
    assert exit_code == code, output
    assert f'--out-result {target} would overwrite {description}' in ' '.join(output.split()), output
    assert {path: path.read_bytes() for path in kept} == kept


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Field Solver")
# The logs start in --out-dir, before argument validation: they would append to an input of their name, then move
# it into the run directory. There they rename a file of their name, also when argument validation fails. The run
# checks the logs in --out-dir before it opens them (ExitCode.USAGE), argument validation those in the run directory
# (1), which it names. For each input: of every extraction (#978), and of the backend: the file that
# --field-solver-exe names and the executable that the backend identifies, which a launcher names
@pytest.mark.parametrize('name', CLI_LOG_NAMES)
@pytest.mark.parametrize('option', ['--lvsdb', '--field-solver-exe', 'identified'])
@pytest.mark.parametrize('directory', ['out-dir', 'run-dir'])
def test_logs_never_replace_an_input_of_their_name(install: Callable[[str], None], tmp_path: Path, directory: str,
                                                   option: str, name: str):
    install('wrapper' if option == 'identified' else 'launcher')
    out = tmp_path / 'out'
    lvsdb = Path(lvsdb_fixture_path(sky130a.name, PLATE_GDS))
    # <input>__<cell>, of the LVS database, also when it is the input
    stem = (Path(name) if option == '--lvsdb' else lvsdb).name.split('.')[0]
    file = out / name if directory == 'out-dir' else out / f'{stem}__{CELL}' / name
    file.parent.mkdir(parents=True)
    # A valid LVS database, which argument validation reads before it knows the run directory
    file.write_bytes(lvsdb.read_bytes())
    if option == 'identified':
        launcher = tmp_path / 'launcher'
        launcher.write_text(str(file), encoding='utf-8')
        arguments, description = ('--field-solver-exe', str(launcher)), \
            f'the executable {file.resolve()} of --field-solver layout-fixture'
    else:
        arguments, description = (option, str(file)), f'{option} {file}'
    code, output, _ = extract(out, '--field-solver', 'layout-fixture', *arguments)
    assert code == (ExitCode.USAGE if directory == 'out-dir' else 1), output
    assert f'log {file} would overwrite {description}' in ' '.join(output.split()), output
    assert file.read_bytes() == lvsdb.read_bytes()


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Field Solver")
def test_identified_executable_elsewhere_runs(install: Callable[[str], None], tmp_path: Path):
    # The control of the identified executable in test_logs_never_replace_an_input_of_their_name and
    # test_run_result_never_overwrites_the_executable: the launcher names the interpreter, outside --out-dir
    install('wrapper')
    launcher, metadata = tmp_path / 'launcher', tmp_path / 'run.json'
    launcher.write_text(sys.executable, encoding='utf-8')
    code, output, cli = extract(tmp_path / 'out', '--field-solver', 'layout-fixture',
                                '--field-solver-exe', str(launcher), '--out-result', str(metadata))
    assert code == 0, output
    assert launcher.read_text(encoding='utf-8') == sys.executable
    assert json.loads(metadata.read_text(encoding='utf-8'))['exit_code'] == 0
    assert set(CLI_LOG_NAMES) <= {Path(item.path).name for item in cli.run_result.files if item.kind == FileKind.LOG}


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Field Solver")
# Unlike an LVS database, which a run can read from the directory of an earlier one, the backend's inputs are none
# of the files that the run writes, which argument validation knows (1). One of each kind: of the engine, its
# netlists and its matrices, and of the preparation of the LVS database
@pytest.mark.parametrize('kind', ['netlist', 'matrix', 'layout'])
@pytest.mark.parametrize('option', ['--field-solver-exe', '--field-solver-options'])
def test_files_of_the_run_never_overwrite_the_backend_inputs(install: Callable[[str], None], tmp_path: Path,
                                                             option: str, kind: str):
    install('launcher')
    code, output, cli = extract(tmp_path / 'out', '--field-solver', 'layout-fixture')
    assert code == 0, output
    file = Path(cli.run_result.run_dir) / {'netlist': f'{CELL}_FieldSolver_Expanded_Netlist.cir',
                                          'matrix': f'{CELL}_FieldSolver_Result_Matrix_Raw.csv',
                                          'layout': f'{CELL}_l2n_extracted.oas'}[kind]
    content = b'{}' if option == '--field-solver-options' else b'launcher'
    file.write_bytes(content)
    code, output, _ = extract(tmp_path / 'out', '--field-solver', 'layout-fixture', option, str(file))
    assert code == 1, output
    assert f'the file {file} would overwrite {option} {file}' in ' '.join(output.split()), output
    assert file.read_bytes() == content


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Field Solver")
@pytest.mark.parametrize('option', ['--field-solver-exe', '--field-solver-options'])
def test_lvs_cache_never_overwrites_the_backend_inputs(install: Callable[[str], None], tmp_path: Path, option: str):
    # A miss of the LVS cache replaces its entry. Without the KLayout executable (CI), LVS copies the database
    install('launcher')
    klayout = tmp_path / 'tools' / 'klayout'
    klayout.parent.mkdir()
    klayout.touch()
    cache = tmp_path / 'cache'

    def run_lvs(*, lvsdb_path: str, **kwargs: Any):
        shutil.copyfile(lvsdb_fixture_path(sky130a.name, PLATE_GDS), lvsdb_path)

    def run(*options: str) -> Tuple[int, str]:
        with mock.patch.dict(os.environ, KPEX_KLAYOUT_EXE=str(klayout)), \
                mock.patch('kpex.kpex_cli.check_tool_versions', return_value=True), \
                mock.patch('kpex.kpex_cli.LVSRunner.run_klayout_lvs', side_effect=run_lvs):
            return run_cli(KpexCLI().main, ['kpex', 'extract', '--pdk', sky130a.name, '--layout', str(PLATE_GDS),
                                            '--cache-lvs', 'y', '--cache-dir', str(cache),
                                            '--out-dir', str(tmp_path / 'out'), '--diel', 'none',
                                            '--field-solver', 'layout-fixture', *options])

    code, output = run()
    assert code == 0, output
    entry, = cache.rglob('*.lvsdb.gz')
    content = b'{}' if option == '--field-solver-options' else b'launcher'
    entry.write_bytes(content)
    code, output = run(option, str(entry))
    assert code == 1, output
    assert f'the file {entry} would overwrite {option} {entry}' in ' '.join(output.split()), output
    assert entry.read_bytes() == content


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Field Solver")
@pytest.mark.parametrize('option', ['--field-solver-options', '--field-solver-exe'])
def test_input_that_moved_into_the_run_directory_since_validation_is_kept(install: Callable[[str], None],
                                                                         tmp_path: Path, option: str):
    # Sequence: arguments pass validation, then, e.g. during LVS, the directory of the input becomes a link
    # into the run directory of the backend. The run checks again before it removes that directory.
    install('launcher')
    code, output, cli = extract(tmp_path / 'out', '--field-solver', 'layout-fixture')
    assert code == 0, output
    run = Path(cli.run_result.run_dir) / 'FieldSolver_Run'
    directory = tmp_path / 'inputs'
    directory.mkdir()
    file, content = (directory / 'controls.pb.json', b'{}') if option == '--field-solver-options' else \
        (directory / 'launcher', b'launcher')
    file.write_bytes(content)
    build = KpexCLI.build_physical_scene

    def moved(*arguments: Any) -> Any:
        file.replace(run / file.name)
        directory.rmdir()
        directory.symlink_to(run, True)
        return build(*arguments)

    with mock.patch.object(KpexCLI, 'build_physical_scene', side_effect=moved):
        code, output, cli = extract(tmp_path / 'out', '--field-solver', 'layout-fixture', option, str(file))
    assert code == ExitCode.DIAGNOSTIC_ERRORS, output
    assert f'{option} {file} lies in the field-solver run directory {run}' in ' '.join(output.split()), output
    assert file.read_bytes() == content


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Field Solver")
# Argument validation exits with 1, the parser with ExitCode.USAGE
@pytest.mark.parametrize('options, code, message', [
    (('--field-solver', 'absent'), 1, 'Available field-solver backends: example-plugin:layout-fixture, kpex:fastercap'),
    (('--field-solver', 'layout-fixture', '--field-solver-exe', '/nonexistent/solver'), 1, '/nonexistent/solver'),
    (('--field-solver', 'layout-fixture', '--field-solver-options', 'OPTIONS'), 1, 'unknown_control'),
    (('--field-solver', 'layout-fixture', '--2.5D', '--from-result', 'RESULT'), ExitCode.USAGE,
     '--from-result writes the netlists of one saved result'),
    # The result records the executable and the controls of its collection
    (('--field-solver', 'layout-fixture', '--from-result', 'RESULT', '--field-solver-exe', '/nonexistent/solver'),
     ExitCode.USAGE, 'that the result records, not with --field-solver-exe'),
    (('--field-solver', 'layout-fixture', '--from-result', 'RESULT', '--field-solver-options', 'OPTIONS'),
     ExitCode.USAGE, 'that the result records, not with --field-solver-options'),
    (('--field-solver', 'layout-fixture', '--from-result', 'RESULT'), 1, 'unsupported schema version 0'),
    # Without a backend, its executable and its controls would be ignored, even if invalid
    (('--2.5D', '--mode', 'CC', '--field-solver-exe', '/nonexistent/solver'), ExitCode.USAGE,
     '--field-solver-exe configures the backend of --field-solver, which is not given'),
    (('--2.5D', '--mode', 'CC', '--field-solver-options', 'OPTIONS'), ExitCode.USAGE,
     '--field-solver-options configures the backend of --field-solver, which is not given'),
])
def test_field_solver_arguments_fail_before_reading_the_lvs_database(install: Callable[[str], None],
                                                                   tmp_path: Path, options: Tuple[str, ...],
                                                                   code: int, message: str):
    # An unknown backend, a missing executable, controls that are no message of the backend,
    # and a saved result to replay are each rejected before the long-running steps start.
    install('success')
    controls = tmp_path / 'controls.json'
    controls.write_text('{"unknown_control": 1}', encoding='utf-8')
    result = tmp_path / 'result.pb.json'
    result.write_text('{}', encoding='utf-8')
    options = tuple(str(controls) if item == 'OPTIONS' else str(result) if item == 'RESULT' else item
                    for item in options)
    with mock.patch.object(kdb.LayoutVsSchematic, 'read', side_effect=AssertionError('must not load LVSDB')):
        exit_code, output, _ = extract(tmp_path / 'run', *options)
    assert exit_code == code, output
    assert message in ' '.join(output.split()), output
    assert 'Traceback' not in output


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Field Solver", "Result File")
def test_collection_of_a_saved_result_needs_its_lvs_database(install: Callable[[str], None], tmp_path: Path):
    # With --layout, the run would run LVS, and build the scene from another LVS database than that of the result
    install('success')
    result = tmp_path / 'result.pb.json'
    result.write_text('{}', encoding='utf-8')
    code, output = run_cli(KpexCLI().main, ['kpex', 'extract', '--pdk', sky130a.name, '--layout', str(PLATE_GDS),
                                            '--out-dir', str(tmp_path / 'out'), '--field-solver', 'layout-fixture',
                                            '--from-result', str(result)])
    assert code == ExitCode.USAGE, output
    assert '--from-result with --field-solver needs --lvsdb' in ' '.join(output.split()), output
    assert not (tmp_path / 'out').exists()


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Field Solver")
def test_analytical_run_without_backend_options_extracts(tmp_path: Path):
    # The control of the cases without --field-solver of
    # test_field_solver_arguments_fail_before_reading_the_lvs_database
    code, output, cli = extract(tmp_path, '--2.5D', '--mode', 'CC')
    assert code == 0, output
    assert run_result(Path(cli.run_result.run_dir))['engines'] == ['KPEX/2.5D']


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Field Solver", "2.5D", "Result File")
@pytest.mark.parametrize('result_format', ['pb', 'json'])
@pytest.mark.parametrize('engine', [('--fastercap',), ('--field-solver', 'fastercap')], ids=['fastercap', 'backend'])
def test_field_solver_beside_2_5d_engine_refers_to_inputs_of_its_own(tmp_path: Path, engine: Tuple[str, ...],
                                                                       result_format: str):
    # NOTE: a binary result's 2.5D engine saves its connectivity snapshot and geometry with the export, before the
    #       field solvers run, a JSON result's after them; neither belongs to the field solver's result, which its
    #       reader rejects with them. Both results share the sources of the run. FasterCap is simulated
    from kpex.common.artifacts import verify_artifacts
    from tests.common.saved_fastercap_result import simulated_fastercap, small_deck_export
    cli = KpexCLI()
    arguments = extract_arguments(tmp_path, *engine, '--2.5D', '--mode', 'CC', '--pex-result-format', result_format)
    with mock.patch.dict(os.environ, KPEX_FASTERCAP_EXE=sys.executable), \
            mock.patch('kpex.kpex_cli.check_tool_versions', return_value=True), \
            small_deck_export(['PLATE', 'sky130_gnd']), simulated_fastercap() as launch:
        code, output = run_cli(cli.main, ['kpex', *arguments])
    assert code == 0, output
    assert launch.called, output
    paths = [Path(item.path) for item in cli.run_result.files if item.kind == FileKind.PEX_RESULT]
    results = {read_pex_result(path).top_cell_extraction_result.HasField('rcx25_extraction'): path
               for path in paths}
    assert len(paths) == 2 and sorted(results) == [False, True], output
    field_solver = read_pex_result(results[False])
    analytical_path = results[True]
    analytical = read_pex_result(analytical_path)
    assert not field_solver.inputs.HasField('connectivity_snapshot')
    assert not field_solver.inputs.HasField('extraction_geometry')
    verify_artifacts(analytical_path.parent, [analytical.inputs.connectivity_snapshot,
                                              analytical.inputs.extraction_geometry])
    sources = type(analytical.inputs)()
    sources.CopyFrom(analytical.inputs)
    sources.ClearField('connectivity_snapshot')
    sources.ClearField('extraction_geometry')
    assert sources == field_solver.inputs


# -------------------------------------------------------------------------------------------------------------------
# --from-result: the saved result is collected again from the evidence that it records, without the solver


def saved_layout_result(install: Callable[[str], None], out_dir: Path) -> Tuple[Path, Path]:
    """
    :return: the saved result of a run of the backend, and the netlist CSV file of that run
    """
    install('success')
    code, output, cli = extract(out_dir, '--field-solver', 'layout-fixture')
    assert code == 0, output
    saved, = [Path(item.path) for item in cli.run_result.files if item.kind == FileKind.PEX_RESULT]
    csv_path, = [Path(item.path) for item in cli.run_result.files if item.kind == FileKind.NETLIST_CSV]
    return saved, csv_path


def extract_in_new_process(directory: Path, paths: Sequence[Path], out_dir: Path, *options: str,
                           **environment: str) -> subprocess.CompletedProcess:
    """
    :param directory: the working directory of the process
    :param paths: of the modules and distributions that it finds, before kpex and these tests
    :param environment: variables that it has in addition
    """
    root = Path(__file__).resolve().parents[1]
    environment = {**os.environ, **environment, 'PYTHONPATH': os.pathsep.join(
        [*(str(path) for path in paths), str(root), *filter(None, [os.environ.get('PYTHONPATH')])])}
    return subprocess.run([sys.executable, '-m', 'kpex', *extract_arguments(out_dir, *options)],
                          env=environment, cwd=directory, capture_output=True, encoding='utf-8', errors='replace')


def moved_with_its_run(saved: Path, directory: Path) -> Path:
    """
    :return: the result, moved with its run directory into the directory, which is created
    """
    directory.mkdir()
    shutil.move(saved.parent / 'FieldSolver_Run', directory / 'FieldSolver_Run')
    return Path(shutil.move(saved, directory / saved.name))


def evidence_of(saved: Path) -> Dict[str, bytes]:
    """The result and every file of its run, which a collection must neither remove nor write"""
    return {saved.name: saved.read_bytes(),
            **{f'FieldSolver_Run/{name}': content
               for name, content in files_below(saved.parent / 'FieldSolver_Run').items()}}


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Field Solver", "Result File")
@pytest.mark.parametrize('location', ['run-directory', 'moved'])
def test_saved_result_is_collected_again_without_running_the_solver(install: Callable[[str], None],
                                                                     tmp_path: Path, location: str):
    # The backend collects the native matrix again from the saved outputs, and the run writes the netlists
    # from it, without identifying, preparing or running anything. In its run directory, where the netlists
    # of the result are, and moved, with its run, to another directory, into another --out-dir.
    saved, csv_path = saved_layout_result(install, tmp_path / 'out')
    expected = csv_path.read_text(encoding='utf-8')
    out = tmp_path / 'out'
    if location == 'moved':
        saved = moved_with_its_run(saved, tmp_path / 'elsewhere')
        out = tmp_path / 'other'
    else:
        csv_path.unlink()
    evidence = evidence_of(saved)

    install('collect-only')
    code, output, cli = extract(out, '--field-solver', 'layout-fixture', '--from-result', str(saved))
    assert code == 0, output
    assert evidence_of(saved) == evidence
    written, = [Path(item.path) for item in cli.run_result.files if item.kind == FileKind.NETLIST_CSV]
    assert written.read_text(encoding='utf-8') == expected
    assert not [item for item in cli.run_result.files if item.kind == FileKind.PEX_RESULT]
    assert cli.run_result.inputs['pex_result'] == str(saved)
    result = run_result(Path(cli.run_result.run_dir))
    assert (result['stage'], result['exit_code'], result['engines']) == ('done', 0, ['KPEX/FieldSolver'])


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Field Solver", "Result File", "LVS")
def test_saved_result_of_a_layout_is_collected_again_from_its_lvs_database(install: Callable[[str], None],
                                                                            tmp_path: Path):
    # The run of the result ran LVS, and its LVS database next to the result is the one to give with --lvsdb
    if klayout_exe_path() is None:
        pytest.skip('LVS needs the KLayout executable')
    install('success')
    cli = KpexCLI()
    code, output = run_cli(cli.main, ['kpex', 'extract', '--pdk', sky130a.name, '--layout', str(PLATE_GDS),
                                      '--out-dir', str(tmp_path / 'out'), '--diel', 'none', '--threads', '2',
                                      '--field-solver', 'layout-fixture'])
    assert code == 0, output
    saved, = [Path(item.path) for item in cli.run_result.files if item.kind == FileKind.PEX_RESULT]
    csv_path, = [Path(item.path) for item in cli.run_result.files if item.kind == FileKind.NETLIST_CSV]
    expected = csv_path.read_text(encoding='utf-8')
    database = saved.parent / read_pex_result(saved).inputs.lvs_database_artifact.path
    evidence = {**evidence_of(saved), database.name: database.read_bytes()}
    install('collect-only')
    cli = KpexCLI()
    code, output = run_cli(cli.main, ['kpex', 'extract', '--pdk', sky130a.name, '--lvsdb', str(database),
                                      '--out-dir', str(tmp_path / 'other'), '--diel', 'none', '--threads', '2',
                                      '--field-solver', 'layout-fixture', '--from-result', str(saved)])
    assert code == 0, output
    assert {**evidence_of(saved), database.name: database.read_bytes()} == evidence
    written, = [Path(item.path) for item in cli.run_result.files if item.kind == FileKind.NETLIST_CSV]
    assert written.read_text(encoding='utf-8') == expected


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Field Solver", "Plugin")
def test_saved_result_is_collected_in_a_new_process_through_the_entry_point(install: Callable[[str], None],
                                                                           tmp_path: Path):
    # The new process has only the saved files, and the backend that a distribution registers by its metadata,
    # under the name that the result records. That backend fails if anything but its collection runs.
    saved, csv_path = saved_layout_result(install, tmp_path / 'out')
    evidence = evidence_of(saved)
    plugin = tmp_path / 'plugin'
    distribution = plugin / 'example_plugin-1.dist-info'
    distribution.mkdir(parents=True)
    (distribution / 'METADATA').write_text('Metadata-Version: 2.1\nName: example-plugin\nVersion: 1\n',
                                           encoding='utf-8')
    (distribution / 'entry_points.txt').write_text(
        f'[{FIELD_SOLVER_ENTRY_POINT_GROUP}]\nlayout-fixture = kpex_collect_only_fixture:create_backend\n',
        encoding='utf-8')
    (plugin / 'kpex_collect_only_fixture.py').write_text(
        'from tests.field_solver_extraction_test import LayoutBackend\n\n\n'
        'def create_backend():\n    return LayoutBackend("collect-only")\n', encoding='utf-8')
    process = extract_in_new_process(tmp_path, [plugin], tmp_path / 'new', '--field-solver', 'layout-fixture',
                                     '--from-result', str(saved))
    assert process.returncode == 0, process.stdout + process.stderr
    assert evidence_of(saved) == evidence
    written, = (tmp_path / 'new').glob(f'*/{csv_path.name}')
    assert written.read_text(encoding='utf-8') == csv_path.read_text(encoding='utf-8')


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Field Solver", "Result File")
@pytest.mark.parametrize('artifact', ['FieldSolver_Run/cases/layout/report.json',
                                      'FieldSolver_Run/cases/layout/solver.log',
                                      'FieldSolver_Run/cases/layout/inputs/matrices.json',
                                      'FieldSolver_Run/layout.pex25d.scene.pb'])
def test_saved_result_with_changed_evidence_is_rejected(install: Callable[[str], None], tmp_path: Path,
                                                        artifact: str):
    # One byte more in the solver output, its log, its input or the scene that it was prepared from:
    # the native matrix would no longer derive from the evidence that the result records
    saved, _ = saved_layout_result(install, tmp_path / 'out')
    with open(saved.parent / artifact, 'ab') as file:
        file.write(b'\n')
    evidence = evidence_of(saved)
    install('collect-only')
    code, output, _ = extract(tmp_path / 'again', '--field-solver', 'layout-fixture', '--from-result', str(saved))
    assert code == ExitCode.DIAGNOSTIC_ERRORS, output
    assert f"Artifact '{artifact}' has changed (SHA256 mismatch)" in ' '.join(output.split()), output
    assert evidence_of(saved) == evidence
    assert not list((tmp_path / 'again').rglob('*.csv'))


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Field Solver", "Result File")
@pytest.mark.parametrize('change, message', [
    # Of the evidence: what the backend collects from it now
    ('other-collection', 'example-plugin:layout-fixture collects another result from the evidence of the saved '
                         'one, which differs in derivation, native_matrix, netlist_matrix'),
    # Of the run: the scene, from which the run maps the conductors to the nets of its netlist, and its inputs
    ('other-scene', 'The physical scene of this run differs from that of the result'),
    ('other-lvs-database', 'the result was extracted from another LVS database'),
    ('other-technology', 'the result was extracted with the technology'),
    # Of the result: another backend, one without controls, the 2.5D engine
    ('other-backend', 'the result is of the backend example-plugin:layout-fixture, not of kpex:fastercap'),
    ('without-controls', 'the result of example-plugin:layout-fixture records no controls of a field-solver backend'),
    ('analytical-engine', 'the result is of the 2.5D engine, not of a field solver'),
    ('as-analytical', 'the result is of a field solver, not of the 2.5D engine, '
                      'collect it with --field-solver example-plugin:layout-fixture'),
])
def test_saved_result_that_this_run_would_not_collect_is_rejected(install: Callable[[str], None],
                                                                   tmp_path: Path, change: str, message: str):
    saved, _ = saved_layout_result(install, tmp_path / 'out')
    options = ['--field-solver', 'layout-fixture']
    if change == 'other-collection':
        install('other-collection')
    else:
        install('collect-only')
    if change == 'other-scene':
        # The same nets, with dielectrics
        options += ['--diel', 'all']
    elif change == 'other-lvs-database':
        lvsdb = tmp_path / 'copy' / Path(lvsdb_fixture_path(sky130a.name, PLATE_GDS)).name
        lvsdb.parent.mkdir()
        lvsdb.write_bytes(Path(lvsdb_fixture_path(sky130a.name, PLATE_GDS)).read_bytes() + b'\n')
        options += ['--lvsdb', str(lvsdb)]
    elif change in ('other-technology', 'without-controls'):
        result = read_pex_result(saved)
        if change == 'other-technology':
            result.inputs.technology.resolved_technology_sha256 = '0' * 64
        else:
            result.top_cell_extraction_result.c_result.field_solver_result.ClearField('options')
        write_pex_result(saved, result)
    elif change == 'other-backend':
        options = ['--field-solver', 'fastercap']
    elif change == 'analytical-engine':
        code, output, cli = extract(tmp_path / 'analytical', '--2.5D', '--mode', 'CC')
        assert code == 0, output
        saved, = [Path(item.path) for item in cli.run_result.files if item.kind == FileKind.PEX_RESULT]
    elif change == 'as-analytical':
        options = ['--2.5D', '--mode', 'CC']
    evidence = evidence_of(saved) if change != 'analytical-engine' else saved.read_bytes()
    code, output, _ = extract(tmp_path / 'again', *options, '--from-result', str(saved))
    assert code == ExitCode.DIAGNOSTIC_ERRORS, output
    assert message in ' '.join(output.split()), output
    assert (evidence_of(saved) if change != 'analytical-engine' else saved.read_bytes()) == evidence
    assert not list((tmp_path / 'again').rglob('*.csv'))


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Field Solver", "Result File", "Netlist")
@pytest.mark.parametrize('netlist_format', ['spice', 'vacask', 'dspf'])
def test_collection_writes_spice_netlists(install: Callable[[str], None], tmp_path: Path, netlist_format: str):
    # The netlist options of a collection may differ from those of the extraction, but the engine writes SPICE only
    saved, _ = saved_layout_result(install, tmp_path / 'out')
    netlist = tmp_path / 'copy.cir'
    install('collect-only')
    code, output, _ = extract(tmp_path / 'other', '--field-solver', 'layout-fixture', '--from-result', str(saved),
                              '--netlist-format', netlist_format, '--out-netlist', str(netlist))
    if netlist_format == 'spice':
        assert code == 0, output
        text = netlist.read_text(encoding='utf-8')
        assert '.SUBCKT' in text and '.ENDS' in text, text
    else:
        assert code == ExitCode.DIAGNOSTIC_ERRORS, output
        assert f'Only the 2.5D engine writes {netlist_format} netlists' in ' '.join(output.split()), output
        assert not netlist.exists()


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Field Solver", "Result File")
@pytest.mark.parametrize('location', ['run-directory', 'moved'])
@pytest.mark.parametrize('target, code', [
    # Controls: an output outside the saved run, and one onto an artifact that the result refers to
    ('outside', ExitCode.OK),
    ('report', ExitCode.DIAGNOSTIC_ERRORS),
    # A file of the saved run that the result does not refer to: its checkpoint, which the run metadata
    # would overwrite before the arguments are validated, and a new file in the saved run
    ('checkpoint-netlist', ExitCode.DIAGNOSTIC_ERRORS),
    ('checkpoint-out-result', ExitCode.USAGE),
    ('new-netlist', ExitCode.DIAGNOSTIC_ERRORS),
    # The logs, the run metadata, the run directory and the netlists, before --out-dir is created
    ('out-dir', ExitCode.USAGE),
    ('new-out-dir', ExitCode.USAGE),
])
def test_collection_leaves_the_saved_run_unchanged(install: Callable[[str], None], tmp_path: Path,
                                                   location: str, target: str, code: int):
    # The run reads the solver outputs of the result, wherever they are, as it collects them. Its files are evidence,
    # also those that the result does not refer to, and the collection writes none of them, nor new ones among them
    saved, _ = saved_layout_result(install, tmp_path / 'out')
    out = tmp_path / 'out'
    if location == 'moved':
        saved = moved_with_its_run(saved, tmp_path / 'elsewhere')
        out = tmp_path / 'other'
    run = saved.parent / 'FieldSolver_Run'
    checkpoint = run / 'cases' / 'layout' / 'checkpoint.pb.json'
    assert checkpoint.is_file()
    evidence, entries = evidence_of(saved), sorted(run.rglob('*'))
    options = {'outside': ['--out-netlist', str(tmp_path / 'copy.cir')],
               'report': ['--out-netlist', str(run / 'cases' / 'layout' / 'report.json')],
               'checkpoint-netlist': ['--out-netlist', str(checkpoint)],
               'checkpoint-out-result': ['--out-result', str(checkpoint)],
               'new-netlist': ['--out-netlist', str(run / 'new.cir')],
               'out-dir': [],
               'new-out-dir': []}[target]
    out = {'out-dir': run, 'new-out-dir': run / 'new'}.get(target, out)
    install('collect-only')
    exit_code, output, _ = extract(out, '--field-solver', 'layout-fixture', '--from-result', str(saved), *options)
    assert exit_code == code, output
    assert evidence_of(saved) == evidence
    assert sorted(run.rglob('*')) == entries
    message = ' '.join(output.split())
    if code != ExitCode.OK:
        assert f'lies in the run directory {run} of --from-result {saved}' in message, output
    if target == 'report':
        assert (f'would overwrite the artifact FieldSolver_Run/cases/layout/report.json '
                f'of --from-result {saved}') in message, output


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Field Solver", "Result File")
@pytest.mark.parametrize('location', ['run-directory', 'moved'])
@pytest.mark.parametrize('link, code', [
    # Control: a run directory that links to another directory, which the run writes into
    ('unrelated', ExitCode.OK),
    # The run directory, which the run derives from --out-dir, links to the saved run or into it
    ('saved-run', ExitCode.DIAGNOSTIC_ERRORS),
    ('saved-case', ExitCode.DIAGNOSTIC_ERRORS),
    # --out-dir links to the saved run, in which the run would create its run directory
    ('out-dir', ExitCode.USAGE),
])
def test_run_directory_never_lies_in_the_saved_run(install: Callable[[str], None], tmp_path: Path,
                                                    location: str, link: str, code: int):
    # The run directory is only known once the run has read the LVS database, after it created --out-dir and
    # opened its logs, which it moves into the run directory, also when it fails
    saved, _ = saved_layout_result(install, tmp_path / 'out')
    run_id = saved.parent.name
    if location == 'moved':
        saved = moved_with_its_run(saved, tmp_path / 'elsewhere')
    run = saved.parent / 'FieldSolver_Run'
    unrelated = tmp_path / 'unrelated'
    unrelated.mkdir()
    out = tmp_path / 'linked'
    if link == 'out-dir':
        out.symlink_to(run, target_is_directory=True)
    else:
        out.mkdir()
        target = {'unrelated': unrelated, 'saved-run': run, 'saved-case': run / 'cases' / 'layout'}[link]
        (out / run_id).symlink_to(target, target_is_directory=True)
    evidence, entries = evidence_of(saved), sorted(run.rglob('*'))
    install('collect-only')
    exit_code, output, cli = extract(out, '--field-solver', 'layout-fixture', '--from-result', str(saved))
    assert exit_code == code, output
    assert evidence_of(saved) == evidence
    assert sorted(run.rglob('*')) == entries
    if code == ExitCode.OK:
        written, = [Path(item.path) for item in cli.run_result.files if item.kind == FileKind.NETLIST_CSV]
        assert written.resolve().parent == unrelated.resolve()
    else:
        assert f'lies in the run directory {run} of --from-result {saved}' in ' '.join(output.split()), output


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Field Solver", "Result File")
@pytest.mark.parametrize('entry', ['file', 'dangling-link', 'link-loop'])
def test_run_directory_that_is_no_directory_fails_the_collection(install: Callable[[str], None], tmp_path: Path,
                                                                 entry: str):
    # The run checks whether the run directory lies in the saved run before it creates it, also a link in a loop,
    # which Path.resolve can't resolve up to Python 3.12 (#982). A file and a link to nothing are the controls
    saved, _ = saved_layout_result(install, tmp_path / 'out')
    run = saved.parent / 'FieldSolver_Run'
    out = tmp_path / 'other'
    out.mkdir()
    directory = out / saved.parent.name
    if entry == 'file':
        directory.touch()
    elif entry == 'dangling-link':
        directory.symlink_to(tmp_path / 'missing', target_is_directory=True)
    else:
        directory.symlink_to(directory.name, target_is_directory=True)
    evidence, entries = evidence_of(saved), sorted(run.rglob('*'))
    install('collect-only')
    code, output, _ = extract(out, '--field-solver', 'layout-fixture', '--from-result', str(saved))
    assert code == ExitCode.DIAGNOSTIC_ERRORS, output
    assert f"Can't create the run directory {Path(os.path.realpath(out)) / directory.name}" in ' '.join(
        output.split()), output
    assert evidence_of(saved) == evidence
    assert sorted(run.rglob('*')) == entries


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Field Solver", "Result File")
@pytest.mark.parametrize('location', ['run-directory', 'moved'])
@pytest.mark.parametrize('existing', [False, True], ids=['new', 'existing'])
def test_out_dir_creates_no_directory_in_the_saved_run_on_its_way(install: Callable[[str], None], tmp_path: Path,
                                                                    location: str, existing: bool):
    # --out-dir leaves the saved run again with '..': on its way, POSIX creates a missing directory there, unlike
    # Windows, which drops its name, and neither creates one that exists (#811)
    saved, _ = saved_layout_result(install, tmp_path / 'out')
    if location == 'moved':
        saved = moved_with_its_run(saved, tmp_path / 'elsewhere')
    run = saved.parent / 'FieldSolver_Run'
    if existing:
        (run / 'access').mkdir()
    evidence, entries = evidence_of(saved), sorted(run.rglob('*'))
    # NOTE: the spelling below a copy of the existing directories, as Windows also creates a name before '..' where
    #       its parent is missing
    probe = tmp_path / 'probe' / 'FieldSolver_Run'
    probe.mkdir(parents=True)
    os.makedirs(probe / 'access' / '..' / '..' / 'independent')
    created_on_the_way = (probe / 'access').is_dir()
    out = run / 'access' / '..' / '..' / 'independent'
    install('collect-only')
    exit_code, output, _ = extract(out, '--field-solver', 'layout-fixture', '--from-result', str(saved))
    assert evidence_of(saved) == evidence
    assert sorted(run.rglob('*')) == entries
    if existing or not created_on_the_way:
        assert exit_code == 0, output
        assert (saved.parent / 'independent').is_dir()
    else:
        assert exit_code == ExitCode.USAGE, output
        assert (f'{os.path.realpath(run / "access")}, which --out-dir {out} creates on the way, lies in the run '
                f'directory {run} of --from-result {saved}') in ' '.join(output.split()), output
        assert not (saved.parent / 'independent').exists()


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Field Solver", "Result File")
@pytest.mark.parametrize('local_limit', [2.0, 1.0, 0.5])
def test_saved_result_is_collected_where_the_longest_wait_differs(install: Callable[[str], None], tmp_path: Path,
                                                                    monkeypatch: pytest.MonkeyPatch,
                                                                    local_limit: float):
    # A layout extraction waits for its solver without deadline, and its result records the longest wait of
    # its platform, e.g. 9223372036 s on Linux, where Windows waits at most 4294967 s. The collection waits for none,
    # where the platform can wait longer, as long, or shorter
    saved, csv_path = saved_layout_result(install, tmp_path / 'out')
    timeout = read_pex_result(saved).top_cell_extraction_result.c_result.field_solver_result.options \
        .solver_timeout_seconds
    assert timeout == threading.TIMEOUT_MAX
    install('collect-only')
    monkeypatch.setattr(threading, 'TIMEOUT_MAX', timeout * local_limit)
    code, output, cli = extract(tmp_path / 'other', '--field-solver', 'layout-fixture', '--from-result', str(saved))
    assert code == 0, output
    written, = [Path(item.path) for item in cli.run_result.files if item.kind == FileKind.NETLIST_CSV]
    assert written.read_text(encoding='utf-8') == csv_path.read_text(encoding='utf-8')


@allure.parent_suite("Unit Tests")
@allure.tag("Field Solver")
@pytest.mark.parametrize('timeout, recorded, new_run', [
    # Up to the longest wait of this platform, a run may wait for its solver
    (500.0, True, True),
    (1000.0, True, True),
    # Beyond it, the timeout of a run on another platform is still a valid record of it
    (math.nextafter(1000.0, math.inf), True, False),
    (1e12, True, False),
    # A timeout that no run has
    (0.0, False, False),
    (-1.0, False, False),
    (math.inf, False, False),
    (math.nan, False, False),
])
def test_solver_timeout_is_limited_by_the_longest_wait_only_for_a_new_run(monkeypatch: pytest.MonkeyPatch,
                                                                         timeout: float, recorded: bool,
                                                                         new_run: bool):
    monkeypatch.setattr(threading, 'TIMEOUT_MAX', 1000.0)
    if not recorded:
        with pytest.raises(FieldSolverError, match='solver_timeout_seconds must be finite, greater than 0'):
            SolveOptions(solver_timeout_seconds=timeout)
        return
    options = SolveOptions(solver_timeout_seconds=timeout)
    if new_run:
        options.check_local_wait()
    else:
        with pytest.raises(FieldSolverError, match='solver_timeout_seconds must be at most 1000 on this platform'):
            options.check_local_wait()


@allure.parent_suite("Unit Tests")
@allure.tag("Field Solver", "Result File")
@pytest.mark.parametrize('log, inputs, message', [
    ('run/cases/layout/solver.log', ['run/cases/layout/inputs/solve.py', 'run/cases/layout/inputs/a.json'], None),
    # A run directory below another one
    ('a/b/cases/layout/solver.log', ['a/b/cases/layout/inputs/solve.py'], None),
    # Without a run directory, or a log of its own
    ('cases/layout/solver.log', ['cases/layout/inputs/solve.py'], 'is not that of the case of a layout extraction'),
    ('run/cases/layout/solver.log.1', ['run/cases/layout/inputs/solve.py'],
     'is not that of the case of a layout extraction'),
    ('run/cases/other/solver.log', ['run/cases/other/inputs/solve.py'],
     'is not that of the case of a layout extraction'),
    # An input of another run directory, or of one whose name begins like that of the log's
    ('run/cases/layout/solver.log', ['other/cases/layout/inputs/solve.py'], 'is not in its run directory run'),
    ('run/cases/layout/solver.log', ['run2/cases/layout/inputs/solve.py'], 'is not in its run directory run'),
])
def test_case_of_a_saved_result_is_that_of_its_run(tmp_path: Path, log: str, inputs: List[str], message: str):
    # As the backend collected it: its paths relative to the run directory, the primary input first,
    # each captured output declared as required, and the conductors declared without surface
    saved = PEXResult()
    capacitance = saved.top_cell_extraction_result.c_result.field_solver_result
    capacitance.log.path, capacitance.log.sha256 = log, '1' * 64
    for path in inputs:
        capacitance.inputs.add(path=path, sha256='2' * 64)
    prefix = log.rsplit('/cases/', 1)[0]
    capacitance.outputs.add(artifact=dict(path=f'{prefix}/cases/layout/report.json', sha256='3' * 64),
                            role=Role.NUMERICAL_REPORT)
    capacitance.execution.return_code = 0
    capacitance.native_matrix.conductor_ids.extend(['sky130_gnd', 'PLATE'])
    capacitance.conductor_ids_without_surface.append('PLATE#x0')
    if message is not None:
        with pytest.raises(FieldSolverError, match=message):
            saved_layout_run(saved, tmp_path)
        return
    case, checkpoint, root = saved_layout_run(saved, tmp_path)
    assert root == tmp_path / prefix
    assert (case.case_id, case.log_path, case.checkpoint_path) == ('layout', 'cases/layout/solver.log',
                                                                  'cases/layout/checkpoint.pb.json')
    stripped = [path.removeprefix(f'{prefix}/') for path in inputs]
    assert [item.path for item in case.inputs] == stripped and case.primary_input_path == stripped[0]
    assert [(item.path, item.role, item.required) for item in case.outputs] == [
        ('cases/layout/report.json', Role.NUMERICAL_REPORT, True)]
    assert list(case.conductor_ids) == ['sky130_gnd', 'PLATE']
    assert list(case.conductor_ids_without_surface) == ['PLATE#x0']
    assert (checkpoint.case_id, checkpoint.log.path, checkpoint.execution) == (
        'layout', 'cases/layout/solver.log', capacitance.execution)
    assert [(item.artifact.path, item.artifact.sha256) for item in checkpoint.outputs] == [
        ('cases/layout/report.json', '3' * 64)]


@allure.parent_suite("Unit Tests")
@allure.tag("Field Solver", "FasterCap", "Result File")
# A run collected again checks the conductors of the saved run against the scene of this run, as the run did:
# a saved declaration that was lost or changed would drop the capacitances of the buried A#x0 from the netlist,
# or name a part that is not in the scene. A reference declared without surface, which also has an axis of the
# matrix, is rejected by the reader. The saved run is otherwise intact, so the declaration alone decides.
@pytest.mark.parametrize('change, message', [
    ('kept', None),
    ('lost', "fastercap did not prepare the conductors of the scene ['A#x0']"),
    ('renamed', "fastercap declared conductors without surface that are not in the scene: ['A#x9']"),
    ('reference', "the conductors without surface ['REF#substrate'] are conductors of the native matrix"),
])
def test_saved_run_is_collected_again_with_its_parts_declared_without_surface(tmp_path: Path, change: str,
                                                                              message: Optional[str]):
    from kpex.common.artifacts import ArtifactError
    from kpex.fastercap.pex25d_exporter import FasterCapSceneExporter
    from kpex.field_solver_extraction import collect_saved_layout_result
    from tests.common.saved_fastercap_result import (
        fastercap_console, fastercap_extraction_inputs, fastercap_layout_result, fastercap_report,
        fastercap_selection, run_fastercap_layout,
    )
    scene = buried_accounting_part_scene()
    accounting = SceneCapacitanceMap(scene)
    deck = FasterCapSceneExporter().export_deck(scene, output_dir_path=str(tmp_path / 'deck'))
    labels = [f'g{index + 1}_{name}' for index, name in enumerate(deck.conductor_ids)]
    rows = [[3e-9 if i == j else -1e-9 for j in range(len(labels))] for i in range(len(labels))]
    directory = tmp_path / 'result'
    run = run_fastercap_layout(directory, scene, accounting, fastercap_console(labels, rows),
                               fastercap_report(labels, rows))
    result = fastercap_layout_result(run, directory, accounting, scene)
    declared = result.top_cell_extraction_result.c_result.field_solver_result.conductor_ids_without_surface
    assert list(declared) == ['A#x0']
    if change == 'lost':
        del declared[:]
    elif change == 'renamed':
        declared[0] = 'A#x9'
    elif change == 'reference':
        declared.append('REF#substrate')
    path = directory / 'cell_FasterCap_Result.pb'
    write_pex_result(path, result)
    if change == 'reference':
        with pytest.raises(ArtifactError, match=re.escape(message)):
            read_pex_result(path)
        return
    saved = read_pex_result(path)

    def collect() -> PEXResult:
        return collect_saved_layout_result(fastercap_selection(), saved, directory, scene, accounting, None,
                                           fastercap_extraction_inputs(directory))

    if message is not None:
        with pytest.raises(FieldSolverError, match=re.escape(message)):
            collect()
        return
    collected = collect().top_cell_extraction_result.c_result.field_solver_result
    assert collected == saved.top_cell_extraction_result.c_result.field_solver_result
    assert list(collected.conductor_ids_without_surface) == ['A#x0']


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Field Solver", "FasterCap")
def test_fastercap_backend_selects_the_executable_of_the_fastercap_engine(monkeypatch: pytest.MonkeyPatch,
                                                                         tmp_path: Path):
    # Without --field-solver-exe, --field-solver fastercap must not run another FasterCap than --fastercap
    selected = tmp_path / 'selected' / 'FasterCap'
    monkeypatch.setenv('KPEX_FASTERCAP_EXE', str(selected))
    with mock.patch.object(kdb.LayoutVsSchematic, 'read', side_effect=AssertionError('must not load LVSDB')):
        code, output, _ = extract(tmp_path / 'run', '--field-solver', 'fastercap')
    assert code == 1, output
    assert str(selected) in ' '.join(output.split()), output


def coarse_fastercap_controls(directory: Path) -> Path:
    """
    :return: a file of the controls of the FasterCap backend: those of
             --fastercap --ooc 0 --tolerance 0.2 --delaunay-amax 400, where --delaunay-b 0.5 is 2·sin(minimum angle)
    """
    from kpex.util.number_range import DELAUNAY_B_DEFAULT
    controls = directory / 'controls.json'
    controls.write_text(json.dumps({'automaticTolerance': 0.2, 'interactionRatio': 0.5, 'meshMaxAreaUm2': 400,
                                    'meshMinAngleDeg': math.degrees(math.asin(DELAUNAY_B_DEFAULT / 2))}),
                        encoding='utf-8')
    return controls


@allure.parent_suite("kpex/FasterCap Extraction Tests")
@allure.tag("CLI", "Field Solver", "FasterCap")
@pytest.mark.slow
@pytest.mark.fastercap
@pytest.mark.parametrize('engine', ['field-solver', 'fastercap'])
def test_fastercap_backend_result_is_collected_again_in_a_new_process(tmp_path: Path, engine: str):
    # A real solve, whose result a new process collects again from the numerical report or log of FasterCap,
    # where no FasterCap executable is found, with the same netlist. --fastercap runs the same backend,
    # so --field-solver fastercap collects its result too.
    options = ['--field-solver', 'fastercap', '--field-solver-options', str(coarse_fastercap_controls(tmp_path))] \
        if engine == 'field-solver' else ['--fastercap', '--ooc', '0', '--tolerance', '0.2', '--delaunay-amax', '400']
    code, output, cli = extract(tmp_path / 'out', *options)
    assert code == 0, output
    saved, = [Path(item.path) for item in cli.run_result.files if item.kind == FileKind.PEX_RESULT]
    csv_path, = [Path(item.path) for item in cli.run_result.files if item.kind == FileKind.NETLIST_CSV]
    evidence = evidence_of(saved)
    process = extract_in_new_process(tmp_path, [], tmp_path / 'new', '--field-solver', 'fastercap',
                                     '--from-result', str(saved),
                                     KPEX_FASTERCAP_EXE=str(tmp_path / 'absent' / 'FasterCap'))
    assert process.returncode == 0, process.stdout + process.stderr
    assert evidence_of(saved) == evidence
    written, = (tmp_path / 'new').glob('*/*_FieldSolver_Expanded_Netlist.csv')
    assert written.read_text(encoding='utf-8') == csv_path.read_text(encoding='utf-8')


@allure.parent_suite("kpex/FasterCap Extraction Tests")
@allure.tag("CLI", "Field Solver", "FasterCap")
@pytest.mark.slow
@pytest.mark.fastercap
def test_fastercap_engine_runs_its_backend_with_its_arguments_as_controls(tmp_path: Path):
    # --fastercap runs the FasterCap backend with the controls of its arguments: the same solver on the
    # same deck with the same controls as --field-solver fastercap gives the same native matrix bit for bit.
    # FasterCap results depend on the platform, so this compares two runs on this one instead of a stored
    # matrix. Both use the same coarse controls, as accuracy is not compared.
    controls = coarse_fastercap_controls(tmp_path)
    results = []
    for name, options in (('engine', ('--fastercap', '--ooc', '0', '--tolerance', '0.2',
                                       '--delaunay-amax', '400')),
                          ('backend', ('--field-solver', 'fastercap', '--field-solver-options', str(controls)))):
        code, output, cli = extract(tmp_path / name, *options)
        assert code == 0, output
        saved, = [Path(item.path) for item in cli.run_result.files if item.kind == FileKind.PEX_RESULT]
        field = read_pex_result(saved).top_cell_extraction_result.c_result.field_solver_result
        assert field.derivation == Derivation.SURFACE_CHARGE
        native = field.native_matrix
        results.append((field.options.solver_controls, list(native.conductor_ids),
                        [list(row.values) for row in native.rows]))
    engine, backend = results
    assert backend == engine


@allure.parent_suite("kpex/Field Solver Extraction Tests")
@allure.tag("CLI", "Field Solver", "Palace")
@pytest.mark.slow
def test_palace_backend_extracts_layout_with_its_meshing_and_collection(tmp_path: Path):
    # One real solve of an external backend, installed by its entry point: preparation including
    # its meshing, execution and collection of its own outputs, with the netlist from the matrix
    field_solver = pytest.importorskip('klayout_pex_plugins.palace.field_solver',
                                       reason='Palace backend is not installed')
    if shutil.which(field_solver.create_backend().default_executable()) is None:
        pytest.skip('Palace is not installed')
    code, output, cli = extract(tmp_path, '--field-solver', 'palace')
    assert code == 0, output
    run_dir = Path(cli.run_result.run_dir)
    saved, = [Path(item.path) for item in cli.run_result.files if item.kind == FileKind.PEX_RESULT]
    unchecked = read_pex_result(saved).top_cell_extraction_result.c_result.field_solver_result
    conductors = list(SceneCapacitanceMap(pex25d.read(str(run_dir / unchecked.scene.path))).parts)
    field = read_pex_result(saved, conductor_ids=conductors).top_cell_extraction_result.c_result.field_solver_result
    assert field.solver.name == 'kpex-plugin-palace:palace'
    native = field.native_matrix
    assert sorted(native.conductor_ids) == ['PLATE', 'sky130_gnd']
    plate, ground = (list(native.conductor_ids).index(name) for name in ('PLATE', 'sky130_gnd'))
    coupling_ff = -(native.rows[plate].values[ground] + native.rows[ground].values[plate]) / 2 * 1e15
    assert coupling_ff > 0
    csv_path, = [item.path for item in cli.run_result.files if item.kind == FileKind.NETLIST_CSV]
    assert_csv_matches_expected(csv_path, f"""Device;Net1;Net2;Capacitance [fF]
Cext_0_1;sky130_gnd;PLATE;{round(coupling_ff, 2)}""")

    # A new process collects the result again from the outputs of Palace, with the controls that the result
    # records, where neither Palace nor its mesh generator are on PATH
    evidence = evidence_of(saved)
    process = extract_in_new_process(tmp_path, [], tmp_path / 'new', '--field-solver', 'palace',
                                     '--from-result', str(saved), PATH=os.path.dirname(sys.executable))
    assert process.returncode == 0, process.stdout + process.stderr
    assert evidence_of(saved) == evidence
    written, = (tmp_path / 'new').glob(f'*/{Path(csv_path).name}')
    assert written.read_text(encoding='utf-8') == Path(csv_path).read_text(encoding='utf-8')
