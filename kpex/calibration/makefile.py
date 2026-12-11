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

"""Generate repeatable calibration Makefiles from a typed experiment specification."""

from pathlib import Path
from typing import Dict, Tuple

from ..common.artifacts import read_message, serialize_message, validate_output_directory, write_message
from .backend import calibration_backend
from .fit_settings import require_available_coordinates
from .patterns import validate_patterns, _decimal_quantity
from .qualification import _validated_study
from .validation import CalibrationError, validate_identifier, validate_number
from ..pdk_config import PDK
from ..plugin.calibration_registry import FASTERCAP_BACKEND_SELECTORS
from ..pex25d.writer import format_exact
from kpex_protobuf.kpex.calibration.workflow_pb2 import CalibrationWorkflowRun
from kpex_protobuf.kpex.calibration.patterns_pb2 import (PatternSetSpecification, PARALLEL_PLATES,
    PARALLEL_WIRES, SUBSTRATE, DIRECTIONAL_FRINGE)
from kpex_protobuf.kpex.calibration.qualification_pb2 import CalibrationQualificationStudy
from kpex_protobuf.kpex.calibration.solving_pb2 import CalibrationRunManifest
from kpex_protobuf.kpex.calibration.workflow_pb2 import CalibrationWorkflowSpecification, CalibrationWorkflowFit


def study_template(specification: CalibrationWorkflowSpecification) -> CalibrationQualificationStudy:
    study = CalibrationQualificationStudy(schema_version=1, tolerance=specification.tolerance,
                                          cases=specification.cases)
    for run in specification.runs:
        item = study.collections.add(id=run.id)
        item.collection.path = f'collected/{run.id}/collection.pb.json'
    return study


def fit_command(fit: CalibrationWorkflowFit) -> str:
    match fit.method:
        case CalibrationWorkflowFit.LENGTH:
            return 'fit-length'
        case CalibrationWorkflowFit.OVERLAP:
            return 'fit-overlap'
        case CalibrationWorkflowFit.SUBSTRATE:
            return 'fit-substrate'
        case CalibrationWorkflowFit.SIDEWALL:
            return 'fit-sidewall'
        case CalibrationWorkflowFit.FRINGE:
            return 'fit-fringe'
        case _:
            raise CalibrationError('Fit method must be LENGTH, OVERLAP, SUBSTRATE, SIDEWALL or FRINGE')


def validate_workflow(specification: CalibrationWorkflowSpecification):
    if specification.schema_version != 1:
        raise CalibrationError('Workflow schema_version must be 1')
    try:
        PDK.from_string(specification.pdk)
    except ValueError as exc:
        raise CalibrationError(f'Unknown PDK; valid values: {", ".join(str(pdk) for pdk in PDK)}') from exc
    backend = calibration_backend(specification.solver)
    if not 1 <= len(specification.runs) <= 64:
        raise CalibrationError('Workflow runs must contain 1–64 named runs')
    if specification.memory_limit_bytes == 0:
        raise CalibrationError('Workflow memory_limit_bytes must be positive')
    seen = set()
    for run in specification.runs:
        validate_identifier(run.id, 'Run ID')
        if run.id.casefold() in seen:
            raise CalibrationError('Run IDs must be unique ignoring case')
        seen.add(run.id.casefold())
        if run.options.jobs != 1 or run.options.threads_per_job != 1:
            raise CalibrationError('Generated workflows require jobs=1 and threads_per_job=1')
        manifest = CalibrationRunManifest(options=run.options)
        manifest.solver.name = backend.solver_name()
        backend.validate_run(manifest, qualification=False)
        patterns = PatternSetSpecification()
        patterns.CopyFrom(specification.patterns)
        patterns.domain_margin_um = run.domain_margin_um
        validate_patterns(patterns, serialize_message(patterns))
    # The base pattern document is also a complete, validated input.
    parsed = validate_patterns(specification.patterns, serialize_message(specification.patterns))
    study = study_template(specification)
    _validated_study(study)
    if {case.case_id for case in study.cases} != {pattern.case_id for pattern in parsed.patterns}:
        raise CalibrationError('Workflow study cases must match the pattern specification')
    for case in study.cases:
        if not set(backend.required_refinement_axes()) <= {item.axis for item in case.refinements}:
            raise CalibrationError('Each workflow case needs every required solver refinement axis')
        for refinement in case.refinements:
            if refinement.axis not in backend.supported_refinement_axes() or len(refinement.collection_ids) < 3:
                raise CalibrationError('Each workflow refinement needs a supported axis and at least three runs')
    fit = specification.fit
    fit_command(fit)
    match fit.method:
        case CalibrationWorkflowFit.LENGTH:
            families = (PARALLEL_PLATES, PARALLEL_WIRES)
        case CalibrationWorkflowFit.OVERLAP:
            families = (PARALLEL_PLATES,)
        case CalibrationWorkflowFit.SUBSTRATE:
            families = (SUBSTRATE,)
        case CalibrationWorkflowFit.SIDEWALL:
            families = (PARALLEL_WIRES,)
        case CalibrationWorkflowFit.FRINGE:
            families = (DIRECTIONAL_FRINGE,)
        case _:
            raise NotImplementedError(f'Workflow pattern families for fit method {fit.method}')
    if any(pattern.family not in families for pattern in parsed.patterns):
        raise CalibrationError(f'Pattern families do not support {fit_command(fit)}')
    validate_number(fit.residual_budget_f, 'residual_budget_f', 0)
    if fit.method == CalibrationWorkflowFit.SIDEWALL:
        coordinates = fit.validation_gaps_um
        available = [pattern.gap * parsed.grid for pattern in parsed.patterns]
        label, positive = 'gaps', True
        if fit.validation_offsets_um:
            raise CalibrationError('Only FRINGE accepts validation_offsets_um')
    elif fit.method == CalibrationWorkflowFit.FRINGE:
        coordinates = fit.validation_offsets_um
        available = [pattern.lateral_offset * parsed.grid for pattern in parsed.patterns]
        label, positive = 'offsets', False
        if fit.validation_gaps_um:
            raise CalibrationError('Only SIDEWALL accepts validation_gaps_um')
    else:
        if fit.validation_gaps_um or fit.validation_offsets_um:
            raise CalibrationError('Validation gaps/offsets require SIDEWALL/FRINGE respectively')
        return
    if not coordinates:
        raise CalibrationError(f'Fit requires validation {label}')
    requested = [_decimal_quantity(value, f'validation {label}', positive) for value in coordinates]
    if len(set(requested)) != len(requested):
        raise CalibrationError(f'Validation {label} must be unique')
    require_available_coordinates(requested, available, label)


def preparations(specification: CalibrationWorkflowSpecification) -> Tuple[Dict[str, PatternSetSpecification], Dict[str, str]]:
    by_margin, patterns, selected = {}, {}, {}
    for run in specification.runs:
        margin = _decimal_quantity(run.domain_margin_um, 'domain margin', True)
        if margin not in by_margin:
            by_margin[margin] = run.id
            patterns[run.id] = PatternSetSpecification()
            patterns[run.id].CopyFrom(specification.patterns)
            patterns[run.id].domain_margin_um = run.domain_margin_um
        selected[run.id] = by_margin[margin]
    return patterns, selected


def _solve_arguments(specification: CalibrationWorkflowSpecification, run: CalibrationWorkflowRun) -> str:
    if specification.solver in FASTERCAP_BACKEND_SELECTORS:
        from ..fastercap.calibration_makefile import solve_arguments
        return ' '.join(solve_arguments(run.options)) + ' $(SOLVER_EXECUTABLE_ARGUMENT)'
    return (f'--solver-options options/{run.id}.pb.json --jobs {run.options.jobs} '
            f'--threads-per-job {run.options.threads_per_job} '
            f'--solver-timeout-seconds {run.options.solver_timeout_seconds:.17g} $(SOLVER_EXECUTABLE_ARGUMENT)')


def render_makefile(specification: CalibrationWorkflowSpecification) -> str:
    patterns, selected = preparations(specification)
    names = [run.id for run in specification.runs]
    input_files = ' '.join(f'--input patterns/{name}.pb.json' for name in patterns)
    plugin_options = specification.solver not in FASTERCAP_BACKEND_SELECTORS
    if plugin_options:
        input_files += ' ' + ' '.join(f'--input options/{name}.pb.json' for name in names)
    command = fit_command(specification.fit)
    coordinates = ''
    if specification.fit.method == CalibrationWorkflowFit.SIDEWALL:
        coordinates = ' --validation-gaps-um ' + ' '.join(format_exact(_decimal_quantity(value, 'validation gap', True)) for value in specification.fit.validation_gaps_um)
    elif specification.fit.method == CalibrationWorkflowFit.FRINGE:
        coordinates = ' --validation-offsets-um ' + ' '.join(format_exact(_decimal_quantity(value, 'validation offset', False)) for value in specification.fit.validation_offsets_um)
    content = f'''# Generated calibration workflow. Edit the specification and regenerate for a new experiment.
# GNU Make 3.81 or later with a POSIX shell. Every field solve is serial.
.DEFAULT_GOAL := all
.NOTPARALLEL:
.DELETE_ON_ERROR:
PYTHON ?= python3
KPEX ?= $(PYTHON) -m kpex
SOLVER_EXE ?=
SOLVER_EXECUTABLE_ARGUMENT = $(if $(SOLVER_EXE),--solver-exe "$(SOLVER_EXE)",)
OUT ?= output/baseline
REPORT ?= baseline
ifneq ($(words $(OUT) $(REPORT)),2)
$(error OUT and REPORT must each be one path without whitespace)
endif
RESIDUAL_BUDGET_F ?= {specification.fit.residual_budget_f:.17g}
ANALYSIS = $(OUT)/analysis/$(REPORT)
HELPER = $(PYTHON) -m kpex.calibration.make_workflow
MEMORY_CHECK ?= $(HELPER) limits --maximum-bytes {specification.memory_limit_bytes}
export OMP_THREAD_LIMIT = 1
RUNS = {' '.join(names)}
PREPARATIONS = {' '.join(patterns)}
.PHONY: all prepare solve collect study qualify fit check check-analysis limits help $(addprefix solve-,$(RUNS)) $(addprefix collect-,$(RUNS))
all: limits solve fit
prepare: $(addprefix $(OUT)/stamps/prepare-,$(addsuffix .sha256,$(PREPARATIONS)))
solve: limits $(addprefix solve-,$(RUNS))
collect: $(addprefix collect-,$(RUNS))
study: $(ANALYSIS)/stamps/study.sha256
qualify: $(ANALYSIS)/stamps/qualify.sha256
fit: $(ANALYSIS)/stamps/fit.sha256
check:
\t$(HELPER) check --out-dir "$(OUT)" --pdk {specification.pdk} --input Makefile --input workflow.pb.json --input patterns.pb.json {input_files} --setting 'KPEX=$(KPEX)' --setting 'PYTHON=$(PYTHON)' --setting 'KPEX_FASTERCAP_EXE=$(KPEX_FASTERCAP_EXE)' --setting 'SOLVER_EXE=$(SOLVER_EXE)'
check-analysis: check
\t$(HELPER) check --out-dir "$(ANALYSIS)" --pdk {specification.pdk} --input Makefile --input study.pb.json --input "$(OUT)/inputs.sha256" --residual-budget-f "$(RESIDUAL_BUDGET_F)" --setting 'KPEX=$(KPEX)'
limits:
\t$(MEMORY_CHECK)
'''
    for name in patterns:
        content += f'''
$(OUT)/stamps/prepare-{name}.sha256: | check
\t$(KPEX) calibrate prepare --pdk {specification.pdk} --patterns patterns/{name}.pb.json --out-dir "$(OUT)/prepared/{name}"
\t$(HELPER) mark --out-dir "$(OUT)" --artifact "$(OUT)/prepared/{name}/manifest.json" --stamp "$@"
'''
    for run in specification.runs:
        name, preparation = run.id, selected[run.id]
        content += f'''
solve-{name}: limits $(OUT)/stamps/solve-{name}.sha256
$(OUT)/stamps/solve-{name}.sha256: $(OUT)/stamps/prepare-{preparation}.sha256 | check
\t$(KPEX) calibrate solve --manifest "$(OUT)/prepared/{preparation}/manifest.json" --solver {specification.solver} {_solve_arguments(specification, run)} --out-dir "$(OUT)/runs/{name}"
\t$(HELPER) mark --out-dir "$(OUT)" --artifact "$(OUT)/runs/{name}/collection/collection.pb.json" --stamp "$@"
collect-{name}: $(ANALYSIS)/stamps/collect-{name}.sha256
# Offline collection deliberately has no solve prerequisite.
$(ANALYSIS)/stamps/collect-{name}.sha256: | check-analysis
\t$(KPEX) calibrate collect --manifest "$(OUT)/runs/{name}/manifest.json" --out-dir "$(ANALYSIS)/collected/{name}"
\t$(HELPER) mark --out-dir "$(ANALYSIS)" --artifact "$(ANALYSIS)/collected/{name}/collection.pb.json" --stamp "$@"
'''
    content += f'''
$(ANALYSIS)/stamps/study.sha256: $(addprefix $(ANALYSIS)/stamps/collect-,$(addsuffix .sha256,$(RUNS))) | check-analysis
\t$(HELPER) study --source study.pb.json --destination "$(ANALYSIS)/study.pb.json"
\t$(HELPER) mark --out-dir "$(ANALYSIS)" --artifact "$(ANALYSIS)/study.pb.json" --stamp "$@"
$(ANALYSIS)/stamps/qualify.sha256: $(ANALYSIS)/stamps/study.sha256 | check-analysis
\t$(KPEX) calibrate qualify --study "$(ANALYSIS)/study.pb.json" --out-dir "$(ANALYSIS)/qualification"
\t$(HELPER) mark --out-dir "$(ANALYSIS)" --artifact "$(ANALYSIS)/qualification/qualification.pb.json" --stamp "$@"
$(ANALYSIS)/stamps/fit.sha256: $(ANALYSIS)/stamps/qualify.sha256 | check-analysis
\t$(KPEX) calibrate {command} --study "$(ANALYSIS)/study.pb.json" --qualification "$(ANALYSIS)/qualification/qualification.pb.json" --residual-budget-f $(RESIDUAL_BUDGET_F){coordinates} --out-dir "$(ANALYSIS)/fit"
\t$(HELPER) mark --out-dir "$(ANALYSIS)" --artifact "$(ANALYSIS)/fit/{command}.pb.json" --stamp "$@"
help:
\t@echo 'make all / prepare / solve / collect / study / qualify / fit'
\t@echo 'make solve-RUN / collect-RUN: select a named run'
\t@echo 'make OUT=output/experiment-2 all: retain previous evidence'
\t@echo 'make REPORT=budget-20af RESIDUAL_BUDGET_F=2e-17 fit: refit saved evidence'
'''
    return content


def generate_makefile(specification_path: Path, output: Path) -> Tuple[Path, ...]:
    specification = read_message(specification_path, CalibrationWorkflowSpecification())
    validate_workflow(specification)
    validate_output_directory(output)
    # Build and validate every text before creating the destination. Never resolve
    # an executable, mesh geometry or launch a solver during generation.
    content = render_makefile(specification)
    patterns, _ = preparations(specification)
    output.mkdir()
    (output / 'patterns').mkdir()
    paths = [write_message(output / 'workflow.pb.json', specification),
             write_message(output / 'patterns.pb.json', specification.patterns),
             write_message(output / 'study.pb.json', study_template(specification))]
    paths.extend(write_message(output / 'patterns' / f'{name}.pb.json', pattern)
                 for name, pattern in patterns.items())
    if specification.solver not in FASTERCAP_BACKEND_SELECTORS:
        from google.protobuf.descriptor_pool import Default
        from google.protobuf.message_factory import GetMessageClass
        (output / 'options').mkdir()
        for run in specification.runs:
            payload = run.options.solver_controls
            controls = GetMessageClass(Default().FindMessageTypeByName(payload.TypeName()))()
            if not payload.Unpack(controls):
                raise CalibrationError('Cannot unpack validated solver controls')
            paths.append(write_message(output / 'options' / f'{run.id}.pb.json', controls))
    makefile = output / 'Makefile'
    makefile.write_text(content, encoding='utf-8')
    paths.append(makefile)
    return tuple(paths)
