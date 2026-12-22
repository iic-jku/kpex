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

"""Repeatability and failure boundaries without repeating expensive field solves."""

import argparse
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from types import ModuleType, SimpleNamespace
from typing import List
from unittest import mock

import pytest

from kpex.common.artifacts import ArtifactError, read_message, write_message, sha256_file
from kpex.common.memory_limits import ResourceLimitError
from kpex.calibration.patterns import read_patterns
from kpex.calibration.makefile import generate_makefile, render_makefile
from kpex.calibration.solve_cli import add_execution_subparsers, run_execution_command
from kpex.fastercap.calibration_execution import validate_options_message
from kpex.fastercap.field_solver_backend import controls_message
from kpex_protobuf.kpex.calibration.workflow_pb2 import CalibrationWorkflowSpecification, CalibrationWorkflowFit
from kpex.calibration.validation import CalibrationError
from kpex_protobuf.kpex.calibration.qualification_pb2 import CalibrationQualificationStudy
from kpex_protobuf.kpex.calibration.solving_pb2 import CalibrationCollection
from tests.common.calibration_study_evidence import STUDY_ROOT

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / 'examples/calibration/length'


@pytest.fixture
def workflow() -> ModuleType:
    from kpex.calibration import make_workflow
    return make_workflow


@pytest.mark.parametrize('change', ['source', 'setting', 'evidence', 'missing', 'incomplete'])
def test_repeated_workflow_rejects_changed_inputs_or_saved_evidence(tmp_path: Path, workflow: ModuleType, change: str):
    source = tmp_path / 'input'
    source.write_text('original', encoding='utf-8')
    output = tmp_path / 'output'
    workflow.check_inputs(output, [source], ['tolerance=0.01'])
    evidence = output / 'result.pb.json'
    write_message(evidence, CalibrationCollection(schema_version=1))
    workflow.mark_success(output, evidence, output / 'stamps/result.sha256')
    workflow.check_inputs(output, [source], ['tolerance=0.01'])
    settings = ['tolerance=0.01']
    if change == 'source':
        source.write_text('changed', encoding='utf-8')
    elif change == 'setting':
        settings = ['tolerance=0.02']
    elif change == 'evidence':
        evidence.write_bytes(b'changed')
    elif change == 'missing':
        evidence.unlink()
    else:
        (output / 'inputs.sha256').unlink()
    with pytest.raises(ArtifactError if change == 'missing' else CalibrationError):
        workflow.check_inputs(output, [source], settings)
    assert output.exists()  # A failed check must never delete the experiment.


def test_example_inputs_use_current_protobuf_schemas(tmp_path: Path, workflow: ModuleType):
    paths = generate_makefile(EXAMPLE / 'workflow.pb.json', tmp_path / 'generated')
    root = tmp_path / 'generated'
    assert set(paths) == {path for path in root.rglob('*') if path.is_file()}
    original = read_patterns(root / 'patterns.pb.json')
    changed = read_patterns(root / 'patterns/domain-medium.pb.json')
    assert changed.patterns == original.patterns
    assert changed.domain_margin != original.domain_margin
    study = read_message(root / 'study.pb.json', CalibrationQualificationStudy())
    assert {case.case_id for case in study.cases} == {case.case_id for case in original.patterns}
    for item in study.collections:
        path = tmp_path / item.collection.path
        path.parent.mkdir(parents=True)
        write_message(path, CalibrationCollection(schema_version=1))
    workflow.write_study(root / 'study.pb.json', tmp_path / 'study.pb.json')
    actual = read_message(tmp_path / 'study.pb.json', CalibrationQualificationStudy())
    for item in actual.collections:
        assert item.collection.sha256 == sha256_file(tmp_path / item.collection.path)
    assert all(not item.collection.sha256 for item in study.collections)
    invalid = tmp_path / 'invalid.pb.json'
    invalid.write_text('{"unknown_field": 1}', encoding='utf-8')
    with pytest.raises(ArtifactError):
        generate_makefile(invalid, tmp_path / 'invalid-output')
    assert not (tmp_path / 'invalid-output').exists()


@pytest.fixture
def make_example(tmp_path: Path) -> Path:
    if shutil.which('make') is None or os.name == 'nt':
        pytest.skip('GNU Make with a POSIX shell is needed for this example')
    work = tmp_path / 'example'
    generate_makefile(EXAMPLE / 'workflow.pb.json', work)
    # Replace only the expensive command boundary. The actual Makefile and
    # protobuf helpers still decide dependencies, hashes and success stamps.
    source = Path(__file__).read_text(encoding='utf-8').split('"""')[0]
    source += """
import os
from pathlib import Path
import sys
from kpex.common.artifacts import write_message
from kpex_protobuf.kpex.calibration.preparation_pb2 import CalibrationManifest
from kpex_protobuf.kpex.calibration.solving_pb2 import CalibrationRunManifest, CalibrationCollection
from kpex_protobuf.kpex.calibration.qualification_pb2 import CalibrationQualificationReport
from kpex_protobuf.kpex.calibration.length_fit_pb2 import CalibrationLengthFitReport
args = sys.argv[1:]
command = args[1]
output = Path(args[args.index('--out-dir') + 1])
with Path('calls.txt').open('a', encoding='utf-8') as stream:
    stream.write(command + ' ' + output.as_posix() + '\\n')
if '--manifest' in args and not Path(args[args.index('--manifest') + 1]).is_file():
    raise SystemExit('Missing saved run; solver must not be launched by collect')
output.mkdir()
if command == 'prepare':
    write_message(output / 'manifest.json', CalibrationManifest(schema_version=1))
elif command == 'solve':
    write_message(output / 'manifest.json', CalibrationRunManifest(schema_version=1))
    (output / 'collection').mkdir()
    write_message(output / 'collection/collection.pb.json', CalibrationCollection(schema_version=1))
elif command == 'collect':
    write_message(output / 'collection.pb.json', CalibrationCollection(schema_version=1))
elif command == 'qualify':
    write_message(output / 'qualification.pb.json', CalibrationQualificationReport(schema_version=1))
elif command == 'fit-length':
    write_message(output / 'fit-length.pb.json', CalibrationLengthFitReport(schema_version=1))
else:
    raise NotImplementedError(command)
if command == os.environ.get('MAKE_TEST_FAIL_COMMAND'):
    raise SystemExit(3)
"""
    (work / 'command.py').write_text(source, encoding='utf-8')
    return work


def run_make(work: Path, targets: List[str], *, failure: str = '',
             memory_check: str = ':') -> subprocess.CompletedProcess:
    environment = os.environ.copy()
    environment['PYTHONPATH'] = str(ROOT) + os.pathsep + environment.get('PYTHONPATH', '')
    environment['MAKE_TEST_FAIL_COMMAND'] = failure
    # -j verifies that the recipe retains serial execution even if requested.
    return subprocess.run(['make', '-j4', *targets, f'MEMORY_CHECK={memory_check}', f'PYTHON={sys.executable}',
                           'KPEX=' + shlex.join([sys.executable, str(work / 'command.py')])],
                          cwd=work, env=environment, text=True, encoding='utf-8',
                          errors='replace', capture_output=True, timeout=90)


def calls(work: Path) -> List[str]:
    return (work / 'calls.txt').read_text(encoding='utf-8').splitlines()


def test_makefile_orders_all_stages_and_reuses_only_successful_results(make_example: Path):
    result = run_make(make_example, ['all'])
    assert result.returncode == 0, result.stdout + result.stderr
    recorded = calls(make_example)
    stages = [line.split()[0] for line in recorded]
    assert stages.count('prepare') == 3
    assert stages.count('solve') == 7
    assert stages.count('collect') == 7
    assert stages[-2:] == ['qualify', 'fit-length']
    assert max(i for i, stage in enumerate(stages) if stage == 'solve') < stages.index('collect')
    repeated = run_make(make_example, ['all'])
    assert repeated.returncode == 0, repeated.stdout + repeated.stderr
    assert calls(make_example) == recorded
    # A specific unfinished stage can be repeated from saved runs without solving.
    output = make_example / 'output/baseline/analysis/baseline'
    (output / 'stamps/collect-reference.sha256').unlink()
    shutil.rmtree(output / 'collected/reference')
    repeated = run_make(make_example, ['collect-reference'])
    assert repeated.returncode == 0, repeated.stdout + repeated.stderr
    assert calls(make_example)[len(recorded):] == ['collect output/baseline/analysis/baseline/collected/reference']


def test_makefile_failure_retains_report_and_never_runs_fit(make_example: Path):
    result = run_make(make_example, ['all'], failure='qualify')
    assert result.returncode != 0, result.stdout + result.stderr
    assert (make_example / 'output/baseline/analysis/baseline/qualification/qualification.pb.json').is_file()
    assert not (make_example / 'output/baseline/analysis/baseline/stamps/qualify.sha256').exists()
    assert not any(line.startswith('fit-') for line in calls(make_example))
    saved = calls(make_example)
    result = run_make(make_example, ['qualify'])
    assert result.returncode != 0, result.stdout + result.stderr
    assert calls(make_example)[len(saved):] == ['qualify output/baseline/analysis/baseline/qualification']


def test_collect_alone_never_launches_missing_solver_work(make_example: Path):
    result = run_make(make_example, ['collect-reference'])
    assert result.returncode != 0, result.stdout + result.stderr
    assert calls(make_example) == ['collect output/baseline/analysis/baseline/collected/reference']


def test_setting_change_requires_new_evidence_directory(make_example: Path):
    result = run_make(make_example, ['prepare'])
    assert result.returncode == 0, result.stdout + result.stderr
    saved = calls(make_example)
    result = run_make(make_example, ['prepare', 'KPEX_FASTERCAP_EXE=another-solver'])
    assert result.returncode != 0, result.stdout + result.stderr
    assert 'choose a new OUT directory' in result.stderr
    assert calls(make_example) == saved
    result = run_make(make_example, ['prepare', 'KPEX_FASTERCAP_EXE=another-solver', 'OUT=output/second'])
    assert result.returncode == 0, result.stdout + result.stderr
    assert (make_example / 'output/baseline/prepared/reference/manifest.json').is_file()
    assert (make_example / 'output/second/prepared/reference/manifest.json').is_file()


@pytest.mark.parametrize('limit,swap,accepted', [('5368709120', '0', True), ('1073741824', '0', True),
                                              ('5368709121', '0', False), ('5368709120', '1', False),
                                              ('max', '0', False), ('0', '0', False), ('1024', 'max', False)])
def test_memory_preflight_checks_hard_limit_and_swap(tmp_path: Path, workflow: ModuleType,
                                                     limit: str, swap: str, accepted: bool):
    (tmp_path / 'memory.max').write_text(limit, encoding='ascii')
    (tmp_path / 'memory.swap.max').write_text(swap, encoding='ascii')
    if accepted:
        workflow.check_memory_limit(tmp_path)
    else:
        with pytest.raises(ResourceLimitError):
            workflow.check_memory_limit(tmp_path)


def test_bad_study_is_rejected_before_preparation(make_example: Path):
    (make_example / 'study.pb.json').write_text('{"unknown_field": 1}', encoding='utf-8')
    result = run_make(make_example, ['all'])
    assert result.returncode != 0, result.stdout + result.stderr
    assert not (make_example / 'calls.txt').exists()


def test_new_report_reuses_solves_when_only_fit_budget_changes(make_example: Path):
    first = run_make(make_example, ['all'])
    assert first.returncode == 0, first.stdout + first.stderr
    before = len(calls(make_example))
    changed = run_make(make_example, ['fit', 'REPORT=budget-20af', 'RESIDUAL_BUDGET_F=2e-17'])
    assert changed.returncode == 0, changed.stdout + changed.stderr
    stages = [line.split()[0] for line in calls(make_example)[before:]]
    assert stages == ['collect'] * 7 + ['qualify', 'fit-length']
    assert (make_example / 'output/baseline/analysis/baseline/fit/fit-length.pb.json').is_file()
    assert (make_example / 'output/baseline/analysis/budget-20af/fit/fit-length.pb.json').is_file()


@pytest.mark.slow
@pytest.mark.fastercap
@pytest.mark.skipif(shutil.which('FasterCap') is None, reason='FasterCap is not installed')
def test_makefile_real_prepare_solve_and_offline_collection(tmp_path: Path, workflow: ModuleType):
    if shutil.which('make') is None:
        pytest.skip('GNU Make is not installed')
    try:
        workflow.check_memory_limit()
    except ResourceLimitError:
        pytest.skip('Run the real solver example in the guarded Linux container')
    work = tmp_path / 'real-example'
    specification = read_message(EXAMPLE / 'workflow.pb.json', CalibrationWorkflowSpecification())
    del specification.patterns.patterns[1:]
    del specification.cases[1:]
    from kpex_protobuf.kpex.fastercap.calibration_pb2 import CalibrationControls
    for run in specification.runs:
        controls = CalibrationControls()
        run.options.solver_controls.Unpack(controls)
        controls.mesh_refinement = 0.1
        controls.mesh_max_area_um2 *= 2
        run.options.solver_controls.Pack(controls)
        run.options.solver_timeout_seconds = 60
    source = write_message(tmp_path / 'workflow.pb.json', specification)
    generate_makefile(source, work)
    environment = os.environ.copy()
    environment['PYTHONPATH'] = str(ROOT) + os.pathsep + environment.get('PYTHONPATH', '')
    result = subprocess.run(['make', '-j4', 'solve-reference', 'collect-reference',
                             f'PYTHON={sys.executable}'],
                            cwd=work, env=environment, capture_output=True, text=True,
                            encoding='utf-8', errors='replace', timeout=180)
    assert result.returncode == 0, result.stdout + result.stderr
    original = read_message(work / 'output/baseline/runs/reference/collection/collection.pb.json',
                            CalibrationCollection())
    reconstructed = read_message(work / 'output/baseline/analysis/baseline/collected/reference/collection.pb.json',
                                 CalibrationCollection())
    assert original == reconstructed
    assert len(original.cases) == 1
    from kpex_protobuf.kpex.result.solver_run_pb2 import SolverRunCaseResult
    assert original.cases[0].status == SolverRunCaseResult.COLLECTED


@pytest.mark.parametrize('change', ['version', 'pdk', 'solver', 'empty', 'duplicate', 'path', 'jobs', 'threads',
                                  'timeout', 'memory', 'margin', 'grid', 'case', 'axis', 'levels', 'tolerance',
                                  'fit', 'budget', 'gaps', 'offsets', 'controls'])
def test_invalid_workflow_is_rejected_before_output(tmp_path: Path, change: str):
    specification = read_message(EXAMPLE / 'workflow.pb.json', CalibrationWorkflowSpecification())
    if change == 'version':
        specification.schema_version = 0
    elif change == 'pdk':
        specification.pdk = 'unknown'
    elif change == 'solver':
        specification.solver = 'unknown'
    elif change == 'empty':
        del specification.runs[:]
    elif change == 'duplicate':
        specification.runs[1].id = specification.runs[0].id.upper()
    elif change == 'path':
        specification.runs[0].id = '../escape'
    elif change == 'jobs':
        specification.runs[0].options.jobs = 2
    elif change == 'threads':
        specification.runs[0].options.threads_per_job = 0
    elif change == 'timeout':
        specification.runs[0].options.solver_timeout_seconds = float('inf')
    elif change == 'memory':
        specification.memory_limit_bytes = 0
    elif change == 'margin':
        specification.runs[0].domain_margin_um = '-1'
    elif change == 'grid':
        specification.runs[0].domain_margin_um = '0.00001'
    elif change == 'case':
        specification.cases[0].case_id = 'missing'
    elif change == 'axis':
        del specification.cases[0].refinements[0]
    elif change == 'levels':
        del specification.cases[0].refinements[0].collection_ids[0]
    elif change == 'tolerance':
        specification.tolerance.relative_tolerance = 1
    elif change == 'fit':
        specification.fit.method = 999
    elif change == 'budget':
        specification.fit.residual_budget_f = float('nan')
    elif change == 'gaps':
        specification.fit.validation_gaps_um.append('0.28')
    elif change == 'offsets':
        specification.fit.validation_offsets_um.append('0')
    elif change == 'controls':
        specification.runs[0].options.ClearField('solver_controls')
    source = write_message(tmp_path / 'invalid.pb.json', specification)
    with pytest.raises(CalibrationError):
        generate_makefile(source, tmp_path / 'generated')
    assert not (tmp_path / 'generated').exists()


def test_generation_is_deterministic_offline_and_never_overwrites(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('Generation must not execute a process')
    monkeypatch.setattr(subprocess, 'Popen', forbidden)
    first = tmp_path / 'first'
    second = tmp_path / 'second'
    paths = generate_makefile(EXAMPLE / 'workflow.pb.json', first)
    other = generate_makefile(EXAMPLE / 'workflow.pb.json', second)
    assert {path.relative_to(first): path.read_bytes() for path in paths} == {
        path.relative_to(second): path.read_bytes() for path in other}
    saved = (first / 'Makefile').read_bytes()
    with pytest.raises(ArtifactError):
        generate_makefile(EXAMPLE / 'workflow.pb.json', first)
    assert (first / 'Makefile').read_bytes() == saved


def test_success_stamp_detects_changed_nested_evidence(tmp_path: Path, workflow: ModuleType):
    root = tmp_path / 'output'
    root.mkdir()
    (root / 'stamps').mkdir()
    log = root / 'solver.log'
    log.write_text('raw evidence', encoding='utf-8')
    collection = CalibrationCollection(schema_version=1)
    collection.artifacts.add(path='solver.log', sha256=sha256_file(log))
    artifact = write_message(root / 'collection.pb.json', collection)
    source = tmp_path / 'input'
    source.write_text('input', encoding='utf-8')
    # Initialize the fingerprint separately, then stamp every declared byte.
    workflow.check_inputs(tmp_path / 'checked', [source], [])
    output = tmp_path / 'checked'
    shutil.copyfile(log, output / log.name)
    write_message(output / artifact.name, collection)
    workflow.mark_success(output, output / artifact.name, output / 'stamps/collect.sha256')
    (output / log.name).write_text('changed', encoding='utf-8')
    with pytest.raises(CalibrationError, match='Saved evidence changed'):
        workflow.check_inputs(output, [source], [])


@pytest.mark.parametrize('method,command,extra', [
    (CalibrationWorkflowFit.LENGTH, 'fit-length', ''),
    (CalibrationWorkflowFit.OVERLAP, 'fit-overlap', ''),
    (CalibrationWorkflowFit.SUBSTRATE, 'fit-substrate', ''),
    (CalibrationWorkflowFit.SIDEWALL, 'fit-sidewall', '--validation-gaps-um 0.28'),
    (CalibrationWorkflowFit.FRINGE, 'fit-fringe', '--validation-offsets-um -0.5'),
])
def test_generated_fit_target_uses_typed_method(method: int, command: str, extra: str):
    specification = read_message(EXAMPLE / 'workflow.pb.json', CalibrationWorkflowSpecification())
    specification.fit.method = method
    if method == CalibrationWorkflowFit.SIDEWALL:
        specification.fit.validation_gaps_um.append('0.2800')
    elif method == CalibrationWorkflowFit.FRINGE:
        specification.fit.validation_offsets_um.append('-0.5000')
    text = render_makefile(specification)
    assert f'calibrate {command} --study' in text
    assert f'/fit/{command}.pb.json' in text
    assert extra in text


def test_cli_generates_without_solver_and_rejects_unknown_fields(tmp_path: Path):
    environment = os.environ.copy()
    environment['KPEX_FASTERCAP_EXE'] = '/nonexistent'
    command = [sys.executable, '-m', 'kpex', 'calibrate', 'makefile', '--specification',
               str(EXAMPLE / 'workflow.pb.json'), '--out-dir', str(tmp_path / 'generated')]
    result = subprocess.run(command, cwd=ROOT, env=environment, capture_output=True, text=True,
                            encoding='utf-8', errors='replace', timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'No preparation or solves have run' in result.stdout
    assert (tmp_path / 'generated/Makefile').is_file()
    invalid = tmp_path / 'invalid.pb.json'
    invalid.write_text('{"invented": 1}', encoding='utf-8')
    command[command.index('--specification') + 1] = str(invalid)
    command[-1] = str(tmp_path / 'bad')
    result = subprocess.run(command, cwd=ROOT, env=environment, capture_output=True, text=True,
                            encoding='utf-8', errors='replace', timeout=30)
    assert result.returncode != 0, result.stdout + result.stderr
    assert not (tmp_path / 'bad').exists()


@pytest.mark.parametrize('option', ['OUT=output/with space', 'REPORT=', 'REPORT=two names'])
def test_make_rejects_ambiguous_output_paths_before_work(make_example: Path, option: str):
    result = run_make(make_example, ['all', option])
    assert result.returncode != 0, result.stdout + result.stderr
    assert 'without whitespace' in result.stderr
    assert not (make_example / 'calls.txt').exists()


def test_input_snapshot_preserves_equal_basenames(tmp_path: Path, workflow: ModuleType):
    # A run named workflow produces patterns/workflow.pb.json alongside the
    # root workflow.pb.json. Both distinct sources must survive in the snapshot.
    first = tmp_path / 'workflow.pb.json'
    second = tmp_path / 'patterns/workflow.pb.json'
    second.parent.mkdir()
    first.write_bytes(b'workflow specification')
    second.write_bytes(b'pattern specification')
    output = tmp_path / 'output'
    workflow.check_inputs(output, [first, second], [])
    snapshots = sorted((output / 'inputs').rglob('workflow.pb.json'))
    assert [path.read_bytes() for path in snapshots] == [first.read_bytes(), second.read_bytes()]
    workflow.check_inputs(output, [first, second], [])


def test_failed_memory_preflight_prevents_preparation_and_solving(make_example: Path):
    result = run_make(make_example, ['solve-reference'], memory_check='false')
    assert result.returncode != 0, result.stdout + result.stderr
    assert not (make_example / 'calls.txt').exists()


@pytest.mark.parametrize('method', [CalibrationWorkflowFit.OVERLAP, CalibrationWorkflowFit.SUBSTRATE,
                                    CalibrationWorkflowFit.FRINGE])
def test_incompatible_fit_is_rejected_before_solving(tmp_path: Path, method: int):
    # Reject an incompatible fitter before spending time solving valid wire patterns.
    specification = read_message(EXAMPLE / 'workflow.pb.json', CalibrationWorkflowSpecification())
    specification.fit.method = method
    source = write_message(tmp_path / 'workflow.pb.json', specification)
    with pytest.raises(CalibrationError, match='Pattern families do not support'):
        generate_makefile(source, tmp_path / 'generated')
    assert not (tmp_path / 'generated').exists()


def test_plugin_workflow_writes_typed_options_without_running_solver(tmp_path: Path):
    plugin = pytest.importorskip('klayout_pex_plugins.palace.options', reason='Palace backend is not installed')
    from klayout_pex_plugins.palace.protobuf.calibration_pb2 import CalibrationControls
    # Use the complete plugin workflow: physical extent and exterior padding
    # are independent required studies, alongside mesh and solver tolerance.
    source = read_message(STUDY_ROOT / 'overlap/workflow-palace.pb.json',
                          CalibrationWorkflowSpecification())
    path = write_message(tmp_path / 'workflow.pb.json', source)
    files = generate_makefile(path, tmp_path / 'generated')
    content = (tmp_path / 'generated/Makefile').read_text(encoding='utf-8')
    assert '--fastercap-' not in content
    for run in source.runs:
        controls_path = tmp_path / 'generated/options' / f'{run.id}.pb.json'
        assert controls_path in files
        controls = read_message(controls_path, CalibrationControls())
        assert controls == plugin.controls_message(run.options.solver_controls)
        assert f'--solver-options options/{run.id}.pb.json' in content
        assert f'--input options/{run.id}.pb.json' in content


def _fastercap_controls(controls, change: str):
    if change == 'automatic-refinement':
        controls.ClearField('mesh_refinement')
        controls.ClearField('gmres_tolerance')
        controls.automatic_tolerance = 0.05
    elif change == 'galerkin':
        controls.discretization_scheme = controls.GALERKIN
    elif change == 'jacobi':
        controls.preconditioner = controls.JACOBI
    elif change == 'out-of-core':
        controls.out_of_core_memory_ratio = 2
    elif change == 'geometry-check':
        controls.geometry_check = True
    elif change != 'example':
        raise NotImplementedError(f'FasterCap control change {change!r}')


@pytest.mark.parametrize('selector', ['fastercap', 'kpex:fastercap'])
# The example refines manually. The four controls without a flag of calibrate
# solve were lost when the Makefile rendered FasterCap's numerical flags.
@pytest.mark.parametrize('change', ['example', 'automatic-refinement', 'galerkin', 'jacobi', 'out-of-core',
                                    'geometry-check'])
def test_fastercap_workflow_solves_with_its_complete_controls(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                              selector: str, change: str):
    specification = read_message(EXAMPLE / 'workflow.pb.json', CalibrationWorkflowSpecification())
    specification.solver = selector
    for run in specification.runs:
        controls = controls_message(run.options.solver_controls)
        _fastercap_controls(controls, change)
        run.options.solver_controls.Pack(controls)
    path = write_message(tmp_path / 'workflow.pb.json', specification)
    output = tmp_path / 'generated'
    files = generate_makefile(path, output)
    assert output / 'Makefile' in files
    content = (output / 'Makefile').read_text(encoding='utf-8')
    solves = [line.strip() for line in content.splitlines() if '$(KPEX) calibrate solve ' in line]
    assert len(solves) == len(specification.runs)
    parser = argparse.ArgumentParser()
    add_execution_subparsers(parser.add_subparsers(dest='calibration_command'))
    monkeypatch.chdir(output)
    for run, line in zip(specification.runs, solves):
        arguments = shlex.split(line)
        assert arguments[arguments.index('--solver') + 1] == selector
        arguments.remove('$(SOLVER_EXECUTABLE_ARGUMENT)')
        # Parse the recipe as make would run it, but stop before the solve.
        collection = SimpleNamespace(manifest_path='manifest', collection_path='collection',
                                     successful_cases=1, failed_cases=0)
        with mock.patch('kpex.calibration.solve.solve_calibration', return_value=collection) as solve:
            run_execution_command(parser.parse_args(arguments[2:]))
        assert solve.call_args.kwargs['options'] == validate_options_message(run.options)
        # make reruns the solve when its controls change
        assert output / 'options' / f'{run.id}.pb.json' in files
        assert f'--input options/{run.id}.pb.json' in content
