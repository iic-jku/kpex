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
import math
from pathlib import Path
import shutil
import sys
from typing import Any, Callable, Dict, List, Sequence, Tuple
from unittest import mock

import allure
import pytest
from google.protobuf.empty_pb2 import Empty

import klayout.db as kdb

from kpex import pex25d
from kpex.common.artifacts import sha256_file
from kpex.common.field_solver import SolveOptions
from kpex.common.pex_result import read_pex_result
from kpex.kpex_cli import KpexCLI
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

    csv_path, = [item.path for item in cli.run_result.files if item.kind == FileKind.NETLIST_CSV]
    assert_csv_matches_expected(csv_path, """Device;Net1;Net2;Capacitance [fF]
Cext_0_1;sky130_gnd;PLATE;300.0
Cext_1_1;PLATE;sky130_gnd;10.0""")
    result = run_result(run_dir)
    assert (result['stage'], result['exit_code'], result['engines']) == ('done', 0, ['KPEX/FieldSolver'])
    engines = {(item['kind'], item['engine']) for item in result['files'] if item.get('engine')}
    assert {(kind, 'KPEX/FieldSolver') for kind in ('log', 'pex_result', 'netlist')} <= engines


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
    fastercap_scene = Path(cli.run_result.run_dir) / 'FasterCap_Input_Files' / 'FasterCap_Input.pex25d.scene.pb'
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
    ('netlist-in-run', 1, '--out-netlist {report} lies in the field-solver run directory {run}, '
                          'which only the backend writes'),
    ('result-in-run', 1, '--out-result {result} lies in the field-solver run directory {run}, '
                         'which only the backend writes'),
])
def test_inputs_and_outputs_in_the_run_directory_of_the_backend_fail(install: Callable[[str], None],
                                                                    tmp_path: Path, case: str, code: int,
                                                                    message: str):
    install('success')
    code_of_first_run, output, cli = extract(tmp_path / 'out', '--field-solver', 'layout-fixture')
    assert code_of_first_run == 0, output
    run = Path(cli.run_result.run_dir) / 'FieldSolver_Run'
    report = run / 'cases' / 'layout' / 'report.json'
    evidence = report.read_bytes()
    link = tmp_path / 'link'
    options = {'options-in-run': run / 'controls.pb.json', 'options-through-link': link / 'controls.pb.json'
               }.get(case, tmp_path / 'controls.pb.json')
    options.parent.mkdir(exist_ok=True) if case != 'options-through-link' else link.symlink_to(run, True)
    options.write_text('{}', encoding='utf-8')
    result = run / 'result.pb.json'
    arguments = {'options-as-netlist': ('--out-netlist', str(options)),
                 'netlist-in-run': ('--out-netlist', str(report)),
                 'result-in-run': ('--out-result', str(result))}.get(case, ())
    exit_code, output, _ = extract(tmp_path / 'out', '--field-solver', 'layout-fixture',
                                   '--field-solver-options', str(options), *arguments)
    assert exit_code == code, output
    expected = message.format(options=options, run=run, report=report, result=result)
    assert expected in ' '.join(output.split()), output
    assert options.read_text(encoding='utf-8') == '{}'
    assert report.read_bytes() == evidence


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Field Solver")
def test_options_elsewhere_are_read_and_kept(install: Callable[[str], None], tmp_path: Path):
    # The control of test_inputs_and_outputs_in_the_run_directory_of_the_backend_fail: distinct files outside
    # the run directory, also after an earlier run
    install('success')
    options, netlist = tmp_path / 'controls.pb.json', tmp_path / 'netlist.spice'
    options.write_text('{}', encoding='utf-8')
    for _ in range(2):
        code, output, _ = extract(tmp_path / 'out', '--field-solver', 'layout-fixture',
                                  '--field-solver-options', str(options), '--out-netlist', str(netlist))
        assert code == 0, output
    assert options.read_text(encoding='utf-8') == '{}'
    assert netlist.read_text(encoding='utf-8').startswith('*')


@allure.parent_suite("Unit Tests")
@allure.tag("CLI", "Field Solver")
def test_input_that_moved_into_the_run_directory_since_validation_is_kept(install: Callable[[str], None],
                                                                         tmp_path: Path):
    # Sequence: arguments pass validation, then, e.g. during LVS, the directory of the options becomes a link
    # into the run directory of the backend. The run checks again before it removes that directory.
    install('success')
    code, output, cli = extract(tmp_path / 'out', '--field-solver', 'layout-fixture')
    assert code == 0, output
    run = Path(cli.run_result.run_dir) / 'FieldSolver_Run'
    directory = tmp_path / 'options'
    directory.mkdir()
    options = directory / 'controls.pb.json'
    options.write_text('{}', encoding='utf-8')
    build = KpexCLI.build_physical_scene

    def moved(*arguments: Any) -> Any:
        options.replace(run / options.name)
        directory.rmdir()
        directory.symlink_to(run, True)
        return build(*arguments)

    with mock.patch.object(KpexCLI, 'build_physical_scene', side_effect=moved):
        code, output, cli = extract(tmp_path / 'out', '--field-solver', 'layout-fixture',
                                    '--field-solver-options', str(options))
    assert code == ExitCode.DIAGNOSTIC_ERRORS, output
    assert f'--field-solver-options {options} lies in the field-solver run directory {run}' in \
           ' '.join(output.split()), output
    assert options.read_text(encoding='utf-8') == '{}'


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
def test_fastercap_backend_reproduces_the_fastercap_engine(tmp_path: Path):
    # The same solver on the same deck with the same arguments: preparation, execution and
    # collection through the backend contract must give the native matrix of --fastercap
    # bit for bit. FasterCap results depend on the platform, so this compares two runs on
    # this one instead of a stored matrix. Both use the same coarse controls, as accuracy is not
    # compared: --delaunay-b 0.5 is 2·sin(minimum angle).
    from kpex.util.number_range import DELAUNAY_B_DEFAULT
    controls = tmp_path / 'controls.json'
    controls.write_text(json.dumps({'automaticTolerance': 0.2, 'interactionRatio': 0.5, 'meshMaxAreaUm2': 400,
                                    'meshMinAngleDeg': math.degrees(math.asin(DELAUNAY_B_DEFAULT / 2))}),
                        encoding='utf-8')
    matrices = []
    for name, options in (('engine', ('--fastercap', '--ooc', '0', '--tolerance', '0.2',
                                       '--delaunay-amax', '400')),
                          ('backend', ('--field-solver', 'fastercap', '--field-solver-options', str(controls)))):
        code, output, cli = extract(tmp_path / name, *options)
        assert code == 0, output
        saved, = [Path(item.path) for item in cli.run_result.files if item.kind == FileKind.PEX_RESULT]
        field = read_pex_result(saved).top_cell_extraction_result.c_result.field_solver_result
        assert field.derivation == Derivation.SURFACE_CHARGE
        native = field.native_matrix
        matrices.append((list(native.conductor_ids), [list(row.values) for row in native.rows]))
    engine, backend = matrices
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
