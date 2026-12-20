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

"""kpex extract --fastercap: the built-in FasterCap backend, with the FasterCap options as its controls."""

from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace
from typing import List, Optional, Sequence, Tuple
from unittest import mock

import allure
import pytest

from kpex.common.field_solver import FieldSolverError
from kpex.common.pex_result import read_pex_result
from kpex.env import Env
from kpex.extraction_engine import ExtractionEngine
from kpex.fastercap.field_solver_backend import controls_message, statistics_message
from kpex.kpex_cli import KpexCLI
from kpex.pex25d.diagnostics import ExitCode
from kpex.run_result import FileKind
from kpex.tool_version_constraints import Tool
from kpex_protobuf.kpex.fastercap.calibration_pb2 import CalibrationControls
from tests.common.cli_runner import run_cli, run_result
from tests.common.lvsdb_fixtures import lvsdb_fixture_path
from tests.common.numeric_assertions import approx
from tests.common.pdk_test_config import PDKName, PDKTestConfig
from tests.common.saved_fastercap_result import (
    conductor_accounting, fastercap_console, fastercap_selection, net_conductors, run_fastercap_layout,
    simulated_fastercap, small_deck_export,
)

pytestmark = allure.parent_suite('Unit Tests')

sky130a = PDKTestConfig(PDKName.SKY130A)
PLATE_GDS = sky130a.gds_path('test_patterns', 'single_plate_100um_x_100um_li1_over_substrate.gds.gz')
CELL = 'single_plate_100um_x_100um_li1_over_substrate'


@pytest.fixture
def lvsdb() -> str:
    """The LVS database of the plate, which the tests resolve before they substitute processes"""
    return lvsdb_fixture_path(sky130a.name, PLATE_GDS)


def extract(out_dir: Path, lvsdb: str, *options: str) -> Tuple[int, str, KpexCLI]:
    cli = KpexCLI()
    with mock.patch('kpex.kpex_cli.check_tool_versions', return_value=True):
        code, output = run_cli(cli.main, ['kpex', 'extract', '--pdk', sky130a.name, '--fastercap', '--lvsdb', lvsdb,
                                          '--out-dir', str(out_dir), '--diel', 'none', *options])
    return code, output, cli


def fastercap_arguments(directory: Path, *options: str) -> List[str]:
    """The FasterCap command of these options of kpex extract --fastercap, between its executable and its input,
    of a FasterCap without numerical reports"""
    args = KpexCLI.parse_args(['extract', '--pdk', sky130a.name, '--fastercap', *options], Env.from_os_environ())
    with small_deck_export(['A']):
        run = run_fastercap_layout(directory, mock.Mock(),
                                   conductor_accounting(net_conductors(['A'])),
                                   fastercap_console(['g1_A'], [[1e-9]]), None,
                                   selection=fastercap_selection('6.2.1', KpexCLI.fastercap_controls(args)))
    arguments = run.launch.call_args.args[0]
    return list(arguments[1:-1])


@allure.tag("CLI", "FasterCap")
def test_fastercap_extracts_with_its_backend_in_its_run_directory(tmp_path: Path, lvsdb: str):
    # One lifecycle and one result producer for --fastercap and --field-solver: the run directory of the
    # backend has the scene, the solver input, its log and its outputs; the result directory the saved result,
    # its matrices and netlists. Neither the files of FastCap2 nor those of the former FasterCap engine
    with simulated_fastercap() as launch:
        code, output, cli = extract(tmp_path, lvsdb)
    assert code == 0, output
    run = Path(cli.run_result.run_dir)
    case = run / 'FasterCap_Run' / 'cases' / 'layout'
    assert (run / 'FasterCap_Run' / 'layout.pex25d.scene.pb').is_file()
    assert (case / 'solver.log').is_file() and (case / 'numerical-report.json').is_file()
    assert (case / 'inputs' / 'geometry.lst').is_file()
    assert not (run / 'FasterCap_Input_Files').exists() and not (run / 'Geometries').exists()
    assert not list(run.glob('*_FasterCap_Output.txt')) and not list(run.glob('*_FasterCap_Report.json'))
    for suffix in ('Result_Matrix_Raw.csv', 'Result_Matrix_Avg.csv', 'Expanded_Netlist.csv',
                   'Expanded_Netlist.cir', 'Reduced_Netlist.cir'):
        assert (run / f'{CELL}_FasterCap_{suffix}').is_file(), suffix

    # The defaults of --tolerance, --d-coeff, --ooc and --auto-precond, and no other control
    arguments = launch.call_args.args[0]
    assert arguments[1:-2] == ['-b', '-i', '-v', '-a0.05', '-d0.5', '-f2', '-ap']
    assert arguments[-2] == f"--report={case / 'numerical-report.json'}"
    assert arguments[-1] == str(case / 'inputs' / 'geometry.lst')

    result = run / f'{CELL}_FasterCap_Result.pb'
    files = run_result(run)['files']
    assert {'kind': FileKind.PEX_RESULT.value, 'path': str(result), 'engine': ExtractionEngine.FASTERCAP.value} \
        in [{key: item[key] for key in ('kind', 'path', 'engine') if key in item} for item in files]
    field = read_pex_result(result).top_cell_extraction_result.c_result.field_solver_result
    assert field.solver.name == 'fastercap'
    assert [item.path for item in field.source_artifacts] == ['FasterCap_Run/cases/layout/solver.log',
                                                              'FasterCap_Run/cases/layout/numerical-report.json']
    # The controls with which the result can be collected again, and the statistics of the solve
    controls = controls_message(field.options.solver_controls)
    assert (controls.automatic_tolerance, controls.interaction_ratio, controls.out_of_core_memory_ratio,
            controls.preconditioner, controls.discretization_scheme) == \
        (0.05, 0.5, 2, CalibrationControls.AUTOMATIC, CalibrationControls.COLLOCATION)
    assert statistics_message(field.solver_statistics).refined_panels == 123
    assert sorted(field.native_matrix.conductor_ids) == ['PLATE', 'sky130_gnd']
    assert [list(row.values) for row in field.native_matrix.rows] == [[3e-15, -1e-15], [-1e-15, 3e-15]]


@allure.tag("CLI", "FasterCap")
# Each FasterCap option is a control of the backend, which renders the command: a decision table of the
# options that interact, -ap and -pj, and the boundaries of -f, whose 0 keeps the solve in core
@pytest.mark.parametrize('options, expected', [
    ((), ['-a0.05', '-d0.5', '-f2', '-ap']),
    (('--tolerance', '0.01', '--d-coeff', '0.25'), ['-a0.01', '-d0.25', '-f2', '-ap']),
    (('--ooc', '0'), ['-a0.05', '-d0.5', '-f0', '-ap']),
    (('--ooc', '1.5'), ['-a0.05', '-d0.5', '-f1.5', '-ap']),
    (('--auto-precond', 'false'), ['-a0.05', '-d0.5', '-f2']),
    (('--galerkin',), ['-a0.05', '-d0.5', '-f2', '-ap', '-g']),
    # FasterCap's preconditioner is Jacobi unless -ap selects one: -pj never changes it
    (('--jacobi',), ['-a0.05', '-d0.5', '-f2', '-ap']),
    (('--auto-precond', 'false', '--jacobi'), ['-a0.05', '-d0.5', '-f2']),
])
def test_fastercap_options_are_the_controls_of_the_command(tmp_path: Path, options: Sequence[str],
                                                           expected: List[str]):
    assert fastercap_arguments(tmp_path, *options) == ['-b', '-i', '-v', *expected]


@allure.tag("CLI", "FasterCap")
# The mesher gets b again from the minimum angle of the controls: exactly for the default, and for the
# largest b, whose angle rounds up. Within a few units in the last place otherwise.
@pytest.mark.parametrize('delaunay_b, exact', [(None, True), ('1.1', True), ('0.3', False)])
@pytest.mark.parametrize('delaunay_amax', [None, '0', '12.5'])
def test_fastercap_mesh_options_reach_the_exporter(tmp_path: Path, delaunay_b: Optional[str], exact: bool,
                                                   delaunay_amax: Optional[str]):
    from kpex.fastercap.pex25d_exporter import FasterCapSceneExporter
    options = [*(('--delaunay-b', delaunay_b) if delaunay_b else ()),
               *(('--delaunay-amax', delaunay_amax) if delaunay_amax else ())]
    args = KpexCLI.parse_args(['extract', '--pdk', sky130a.name, '--fastercap', *options], Env.from_os_environ())

    class Exported(Exception):
        pass

    with mock.patch.object(FasterCapSceneExporter, 'export_deck', side_effect=Exported) as export:
        selection = fastercap_selection(controls=KpexCLI.fastercap_controls(args))
        # The backend's errors are those of the field solver, from the backend's
        with pytest.raises(FieldSolverError) as failure:
            run_fastercap_layout(tmp_path, SimpleNamespace(ground_plane=SimpleNamespace(name='GND')),
                                 conductor_accounting(net_conductors(['A'])), '', None, selection=selection)
    assert isinstance(failure.value.__cause__, Exported)
    exported = export.call_args.kwargs['options']
    assert exported['delaunay_amax'] == args.delaunay_amax
    assert exported['delaunay_b'] == (args.delaunay_b if exact else approx(args.delaunay_b, rel=1e-15))
    assert exported['geometry_check'] is False


@allure.tag("CLI", "FasterCap")
def test_jacobi_is_deprecated_as_it_has_no_effect(tmp_path: Path):
    advice = "it has no effect, as FasterCap's preconditioner is Jacobi unless --auto-precond selects one"
    code, output = run_cli(KpexCLI().main, ['kpex', 'extract', '--help'])
    assert code == 0, output
    assert f"FasterCap -pj Use Jacobi preconditioner, deprecated: {advice}" in ' '.join(output.split()), output

    code, output = run_cli(KpexCLI().main, ['kpex', 'extract', '--pdk', 'sky130A', '--2.5D', '--mode', 'CC',
                                            '--jacobi', '--lvsdb', lvsdb_fixture_path(sky130a.name, PLATE_GDS),
                                            '--out-dir', str(tmp_path)])
    assert code == 0, output
    assert f"--jacobi is deprecated, {advice}" in output.splitlines(), output


@allure.tag("CLI", "FasterCap")
# The backend requires FasterCap 6.4.0 (FASTERCAP_FIELD_SOLVER_BACKEND), also for --fastercap: just below and
# at the boundary, and a version that the executable does not report. Before the run reads the
# LVS database or writes any file of the run
@pytest.mark.parametrize('version, accepted', [(None, False), ('6.3.99', False), ('6.4.0', True)])
def test_fastercap_requires_the_version_of_its_backend(tmp_path: Path, lvsdb: str, version: Optional[str],
                                                       accepted: bool):
    from packaging.version import Version
    from kpex.tool_version_constraints import effective_version_range

    class Extracts(Exception):
        pass

    with mock.patch.dict('os.environ', KPEX_FASTERCAP_EXE=sys.executable), \
            mock.patch.object(Tool, 'detect_version', return_value=Version(version) if version else None), \
            mock.patch.object(KpexCLI, 'run_extraction', side_effect=Extracts):
        if accepted:
            with pytest.raises(Extracts):
                extract(tmp_path, lvsdb)
            return
        code, output, _ = extract(tmp_path, lvsdb)
    assert code == 1, output
    assert (f"--fastercap: The FasterCap backend requires FasterCap {effective_version_range(Tool.FASTERCAP)}; "
            f"'{Path(sys.executable).resolve()}' reported {version or 'unknown'}") in ' '.join(output.split()), output
    assert not (tmp_path / f'{CELL}__{CELL}').exists()


@allure.tag("CLI", "FasterCap", "Result File")
# Each run replaces the run directory and the result of an earlier one, also one in the other encoding:
# a result that outlived a rerun would describe outputs that the rerun replaced. A failed rerun leaves neither
@pytest.mark.parametrize('rerun_format, fails', [('pb', False), ('json', False), ('json', True)])
def test_rerun_replaces_the_run_and_result_of_an_earlier_one(tmp_path: Path, lvsdb: str, rerun_format: str,
                                                             fails: bool):
    with simulated_fastercap():
        code, output, cli = extract(tmp_path, lvsdb)
    assert code == 0, output
    run = Path(cli.run_result.run_dir)
    stale = run / 'FasterCap_Run' / 'cases' / 'layout' / 'stale.txt'
    stale.write_text('of the earlier run', encoding='utf-8')
    with simulated_fastercap() as launch:
        if fails:
            launch.side_effect = OSError('cannot start FasterCap')
        code, output, _ = extract(tmp_path, lvsdb, '--pex-result-format', rerun_format)
    assert code == (ExitCode.DIAGNOSTIC_ERRORS if fails else 0), output
    assert not stale.exists()
    results = sorted(path.name for path in run.glob(f'{CELL}_FasterCap_Result.pb*'))
    assert results == ([] if fails else [f'{CELL}_FasterCap_Result.pb' + ('.json' if rerun_format == 'json' else '')])
