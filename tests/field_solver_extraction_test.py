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
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from unittest import mock

import allure
import pytest
from google.protobuf.empty_pb2 import Empty

import klayout.db as kdb

from kpex import pex25d
from kpex.common.artifacts import sha256_file
from kpex.common.field_solver import SolveOptions
from kpex.common.pex_result import read_pex_result
from kpex.kpex_cli import CLI_LOG_NAMES, KpexCLI
from kpex.pex25d.accounting import SceneCapacitanceMap
from kpex.pex25d.diagnostics import ExitCode
from kpex.plugin_api.v1.field_solver import FIELD_SOLVER_ENTRY_POINT_GROUP
from kpex.run_result import FileKind
from kpex_protobuf.kpex.result.capacitance_matrix_pb2 import (
    CapacitanceDerivation as Derivation, CapacitanceTransformation as Transformation,
    ElectrostaticBoundaryConditions as Boundary, MaxwellCapacitanceMatrix,
)
from kpex_protobuf.kpex.result.solver_conductor_pb2 import ElectricalBody
from kpex_protobuf.kpex.result.solver_execution_pb2 import SolverArtifactRole as Role, SolverIdentity
from kpex_protobuf.kpex.result.solver_run_pb2 import (
    SolverRunCase, SolverRunCaseResult, SolverRunCheckpoint, SolverRunOptions,
)
from tests.common.cli_runner import run_cli, run_result
from tests.common.csv_comparison import assert_csv_matches_expected
from tests.common.lvsdb_fixtures import lvsdb_fixture_path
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
    """Its solver, the Python interpreter, writes the specified matrices of the scene's conductors."""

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
        record.primary_derivation = Derivation.FIELD_ENERGY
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


def extract(out_dir: Path, *options: str) -> Tuple[int, str, KpexCLI]:
    cli = KpexCLI()
    code, output = run_cli(cli.main, ['kpex', 'extract', '--pdk', sky130a.name,
                                      '--lvsdb', lvsdb_fixture_path(sky130a.name, PLATE_GDS),
                                      '--out-dir', str(out_dir), '--diel', 'none', '--threads', '2', *options])
    return code, output, cli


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
     'not with --field-solver'),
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
@allure.tag("CLI", "Field Solver")
def test_analytical_run_without_backend_options_extracts(tmp_path: Path):
    # The control of the cases without --field-solver of
    # test_field_solver_arguments_fail_before_reading_the_lvs_database
    code, output, cli = extract(tmp_path, '--2.5D', '--mode', 'CC')
    assert code == 0, output
    assert run_result(Path(cli.run_result.run_dir))['engines'] == ['KPEX/2.5D']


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


@allure.parent_suite("kpex/FasterCap Extraction Tests")
@allure.tag("CLI", "Field Solver", "FasterCap")
@pytest.mark.slow
@pytest.mark.fastercap
def test_fastercap_engine_runs_its_backend_with_its_arguments_as_controls(tmp_path: Path):
    # --fastercap runs the FasterCap backend with the controls of its arguments: the same solver on the
    # same deck with the same controls as --field-solver fastercap gives the same native matrix bit for bit.
    # FasterCap results depend on the platform, so this compares two runs on this one instead of a stored
    # matrix. Both use the same coarse controls, as accuracy is not compared: --delaunay-b 0.5 is
    # 2·sin(minimum angle), and the default of --ooc writes the panel interactions out of core.
    from kpex.util.number_range import DELAUNAY_B_DEFAULT
    controls = tmp_path / 'controls.json'
    controls.write_text(json.dumps({'automaticTolerance': 0.2, 'interactionRatio': 0.5, 'meshMaxAreaUm2': 400,
                                    'meshMinAngleDeg': math.degrees(math.asin(DELAUNAY_B_DEFAULT / 2)),
                                    'outOfCoreMemoryRatio': 2}),
                        encoding='utf-8')
    results = []
    for name, options in (('engine', ('--fastercap', '--tolerance', '0.2', '--delaunay-amax', '400')),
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
