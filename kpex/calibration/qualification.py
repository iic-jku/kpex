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
"""Qualify observed numerical stabilization of collected calibration matrices."""

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from ..common.artifacts import read_message, sha256_file, validate_output_directory, verify_artifacts, write_message
from .qualification_evidence import QualificationMeasurement, QualificationRun, read_collection, read_measurement
from .validation import CalibrationError, validate_identifier
from .backend import calibration_backend
from ..version import __version__
from ..common.capacitance_evaluation import (charge_rows as matrix_charge_rows,
                                            validate_matrix_metadata, select_evaluation)
from kpex_protobuf.kpex.result.capacitance_matrix_pb2 import (
    CapacitanceDerivation as Derivation, ElectrostaticBoundaryConditions as Boundary,
)

from kpex_protobuf.kpex.calibration.qualification_pb2 import (
    CalibrationCouplingPair, CalibrationMatrixDiagnostics, CalibrationQualificationCaseResult,
    CalibrationQualificationCaseStudy,
    CalibrationQualificationReport, CalibrationQualificationStatus as Status,
    CalibrationQualificationStudy, CalibrationQualificationTolerance, CalibrationRefinementAxis as Axis,
    CalibrationRefinementResult, CalibrationRefinementStudy,
)
from kpex_protobuf.kpex.calibration.solving_pb2 import CalibrationCaseResult
from kpex_protobuf.kpex.result.capacitance_matrix_pb2 import MaxwellCapacitanceMatrix as Matrix

METHOD_VERSION = 1


@dataclass(frozen=True)
class QualificationOutput:
    report_path: Path
    report: CalibrationQualificationReport


@dataclass(frozen=True)
class QualificationEvaluation:
    report: CalibrationQualificationReport
    references: Dict[str, QualificationMeasurement]


def charge_rows(matrix: Matrix) -> np.ndarray:
    try:
        return matrix_charge_rows(matrix)
    except ValueError as exc:
        raise CalibrationError(str(exc)) from exc


def _diagnose(matrix: Matrix, tolerance: CalibrationQualificationTolerance,
              derivation: int) -> CalibrationMatrixDiagnostics:
    validate_matrix_metadata(matrix)
    values = charge_rows(matrix)
    names = matrix.conductor_ids
    bounds = np.maximum(tolerance.absolute_floor_f, tolerance.relative_tolerance * np.abs(values))
    scale = float(np.max(np.abs(values)))
    normalized = values / scale if scale else values
    try:
        with np.errstate(over='raise', invalid='raise'):
            rows = values.sum(axis=1)
            row_budgets = bounds.sum(axis=1)
            energy_budget = float(np.maximum(bounds, bounds.T).sum(axis=1).max())
            # Use the symmetric part for the quadratic energy form only. Report the
            # original matrix and check reciprocity separately.
            eigenvalue = float(np.linalg.eigvalsh((normalized + normalized.T) / 2)[0]) * scale
            asymmetry = np.abs(values - values.T)
    except (ArithmeticError, np.linalg.LinAlgError) as exc:
        raise CalibrationError(f'Cannot evaluate Maxwell diagnostics in farads: {exc}') from exc
    if not math.isfinite(eigenvalue):
        raise CalibrationError('Maxwell energy diagnostic exceeds the finite range')
    result = CalibrationMatrixDiagnostics(
        conductor_selection=matrix.conductor_selection, derivation=derivation,
        minimum_energy_eigenvalue_f=eigenvalue, charge_row_sums_f=rows,
        boundary_conditions=matrix.boundary_conditions,
    )
    match derivation:
        case Derivation.SURFACE_CHARGE | Derivation.DISCRETE_REACTION:
            # Unsymmetrized reactions retain directed values. Their reciprocity
            # primarily checks the discrete equations and linear solve; independent
            # surface-charge evidence is required separately below.
            result.reciprocity_assessment = CalibrationMatrixDiagnostics.DIRECTED_ENTRIES
            result.maximum_reciprocity_error_f = float(asymmetry.max())
        case Derivation.FIELD_ENERGY:
            result.reciprocity_assessment = CalibrationMatrixDiagnostics.SYMMETRIC_BY_CONSTRUCTION
        case _:
            raise CalibrationError(f'Unsupported capacitance derivation {derivation}')
    for i, name in enumerate(names):
        if values[i, i] < -bounds[i, i]:
            result.violations.append(f'Negative diagonal for {name}')
        if (matrix.conductor_selection == Matrix.ALL_CONDUCTORS
                and matrix.boundary_conditions.outer_boundary == Boundary.ZERO_NORMAL_FLUX):
            if abs(rows[i]) > row_budgets[i]:
                result.violations.append(f'Nonzero charge-row sum at a zero-flux boundary for {name}')
        elif rows[i] < -row_budgets[i]:
            result.violations.append(f'Negative charge-row sum for {name}')
        for j, other in enumerate(names):
            if i != j and values[i, j] > bounds[i, j]:
                result.violations.append(f'Positive off-diagonal for {name} / {other}')
            if j > i and asymmetry[i, j] > max(bounds[i, j], bounds[j, i]):
                label = ('Asymmetric field-energy matrix' if derivation == Derivation.FIELD_ENERGY
                         else 'Reciprocity defect')
                result.violations.append(f'{label} for {name} / {other}')
    if eigenvalue < -energy_budget:
        result.violations.append('Negative energy beyond the entry-wise perturbation budget')
    return result


def _physical(measurement: QualificationMeasurement, tolerance: CalibrationQualificationTolerance
              ) -> Tuple[List[CalibrationMatrixDiagnostics], List[str]]:
    record = measurement.record
    if record.status != CalibrationCaseResult.COLLECTED:
        return [], [f'Raw collection status: {CalibrationCaseResult.CollectionStatus.Name(record.status)}']
    try:
        primary = select_evaluation(record.evaluations, record.primary_derivation)
        diagnostics = []
        for evaluation in record.evaluations:
            if (set(evaluation.native_matrix.conductor_ids) != set(primary.native_matrix.conductor_ids)
                    or evaluation.native_matrix.boundary_conditions != primary.native_matrix.boundary_conditions
                    or set(evaluation.measured_matrix.conductor_ids) != set(primary.measured_matrix.conductor_ids)):
                raise CalibrationError('Capacitance evaluations disagree on conductors or physical boundary conditions')
            diagnostics.extend(_diagnose(matrix, tolerance, evaluation.derivation)
                               for matrix in (evaluation.native_matrix, evaluation.measured_matrix))
        errors = [violation for report in diagnostics for violation in report.violations]
        methods = {value.derivation: value for value in record.evaluations}
        for derivation, name in ((Derivation.FIELD_ENERGY, 'Field-energy'),
                                 (Derivation.DISCRETE_REACTION, 'Discrete-reaction')):
            if derivation not in methods:
                continue
            if Derivation.SURFACE_CHARGE not in methods:
                errors.append(f'{name} qualification requires independent surface-charge evidence')
            else:
                derived = methods[derivation].native_matrix
                charge = methods[Derivation.SURFACE_CHARGE].native_matrix
                indices = [list(charge.conductor_ids).index(conductor) for conductor in derived.conductor_ids]
                charge_values = charge_rows(charge)[np.ix_(indices, indices)]
                derived_values = charge_rows(derived)
                budgets = np.maximum(tolerance.absolute_floor_f, tolerance.relative_tolerance * np.abs(derived_values))
                with np.errstate(over='ignore', invalid='ignore'):
                    difference = np.abs(charge_values - derived_values)
                if not np.isfinite(difference).all() or np.any(difference > budgets):
                    errors.append(f'{name} and surface-charge capacitances disagree beyond the declared budget')
    except (CalibrationError, ValueError) as exc:
        return [], [str(exc)]
    errors.extend(item for item in record.diagnostics if item.casefold().startswith('error:'))
    return diagnostics, errors


def _tracked_entries(measurement: QualificationMeasurement, pairs: Sequence[CalibrationCouplingPair]
                     ) -> Dict[Tuple[int, str, str], float]:
    """Track each derivation independently, including requested native directions."""
    for evaluation in measurement.record.evaluations:
        names = set(evaluation.native_matrix.conductor_ids)
        for pair in pairs:
            first, second = pair.first_conductor_id, pair.second_conductor_id
            if first not in names or second not in names:
                available = ', '.join(sorted(names)) or '(none)'
                raise CalibrationError(f"Case '{measurement.pattern.id}': native matrix lacks requested coupling "
                                       f"{first} / {second}; valid IDs: {available}")
    measurement.evaluation  # Validate all evaluations after reporting missing selected identities.
    entries = {}
    for evaluation in measurement.record.evaluations:
        matrix = evaluation.measured_matrix
        values = charge_rows(matrix)
        entries.update({(evaluation.derivation, charge, excitation): float(values[i, j])
                        for i, charge in enumerate(matrix.conductor_ids)
                        for j, excitation in enumerate(matrix.conductor_ids)})
        if pairs:
            native = evaluation.native_matrix
            positions = {name: index for index, name in enumerate(native.conductor_ids)}
            for pair in pairs:
                first, second = pair.first_conductor_id, pair.second_conductor_id
                if first not in positions or second not in positions:
                    available = ', '.join(sorted(positions)) or '(none)'
                    raise CalibrationError(f"Case '{measurement.pattern.id}': native matrix lacks requested coupling "
                                           f"{first} / {second}; valid IDs: {available}")
            native_values = charge_rows(native)
            for pair in pairs:
                first, second = pair.first_conductor_id, pair.second_conductor_id
                for charge, excitation in ((first, second), (second, first)):
                    entries[evaluation.derivation, charge, excitation] = float(native_values[positions[charge], positions[excitation]])
    return entries


def _refinement(spec: CalibrationRefinementStudy, target: QualificationMeasurement,
                measurements: Dict[str, QualificationMeasurement], tolerance: CalibrationQualificationTolerance,
                pairs: Sequence[CalibrationCouplingPair]
                ) -> CalibrationRefinementResult:
    result = CalibrationRefinementResult(axis=spec.axis, status=Status.INCOMPLETE)
    levels = [measurements[name] for name in spec.collection_ids]
    if len(levels) < 3:
        result.diagnostics.append('At least three refinement levels are required')
        return result
    if len({level.run.run_sha256 for level in levels}) != len(levels):
        result.diagnostics.append('Repeated solver run is not independent refinement evidence')
    backend = calibration_backend(target.run.manifest.solver.name)
    target_controls = backend.refinement_controls(target, spec.axis)
    rejected = False
    missing_matrix = False
    physical_messages = []
    entries = []
    for name, measurement in zip(spec.collection_ids, levels):
        controls = backend.refinement_controls(measurement, spec.axis)
        level = result.levels.add(collection_id=name, parameter_value=controls.parameter_value)
        record = measurement.record
        statistics = backend.refinement_statistics(record)
        if statistics.type_url:
            level.solver_statistics.CopyFrom(statistics)
        pattern, target_pattern = measurement.pattern, target.pattern
        technology, target_tech = measurement.run.preparation.technology, target.run.preparation.technology
        if (controls.scene != target_controls.scene or pattern.family != target_pattern.family
                or pattern.layers != target_pattern.layers or pattern.dimensions_grid != target_pattern.dimensions_grid
                or pattern.measurement != target_pattern.measurement
                or technology.physical_stack_sha256 != target_tech.physical_stack_sha256
                or measurement.run.manifest.solver != target.run.manifest.solver):
            result.diagnostics.append(f'{name}: physical geometry, measurement or solver identity changed')
        if backend.refinement_inputs(measurement, spec.axis) != backend.refinement_inputs(target, spec.axis):
            result.diagnostics.append(f'{name}: solver input files changed in the {Axis.Name(spec.axis)} study')
        if (record.primary_derivation != target.record.primary_derivation
                or {item.derivation for item in record.evaluations} != {item.derivation for item in target.record.evaluations}):
            result.diagnostics.append(f'{name}: capacitance derivation selection changed')
        target_evaluations = {item.derivation: item for item in target.record.evaluations}
        for item in record.evaluations:
            reference = target_evaluations.get(item.derivation)
            if reference is not None and (
                    item.native_matrix.boundary_conditions != reference.native_matrix.boundary_conditions
                    or item.native_matrix.reference_potential_v != reference.native_matrix.reference_potential_v):
                result.diagnostics.append(f'{name}: electrostatic boundary conditions changed')
        if controls.fixed != target_controls.fixed or not controls.independently_controlled:
            result.diagnostics.append(f'{name}: fixed numerical controls changed or automatic refinement is active')
        diagnostics, errors = _physical(measurement, tolerance)
        level.matrix_diagnostics.extend(diagnostics)
        if record.status == CalibrationCaseResult.COLLECTED:
            try:
                entries.append(_tracked_entries(measurement, pairs))
            except CalibrationError as exc:
                missing_matrix = True
                if str(exc) not in errors:
                    errors.append(str(exc))
        if errors:
            rejected |= record.status != CalibrationCaseResult.INCOMPLETE
            missing_matrix |= not diagnostics
            physical_messages.extend(f'{name}: {error}' for error in errors)

    result.diagnostics.extend(backend.refinement_diagnostics(spec.axis, result.levels))
    incompatible = bool(result.diagnostics)
    result.diagnostics.extend(physical_messages)
    if rejected:
        result.status = Status.REJECTED
    if incompatible or missing_matrix:
        return result

    # Name-based alignment also handles different native orders and row conventions.
    # Study validation requires the reference to be the final level.
    order = list(entries[-1])
    matrices = [np.array([values[key] for key in order]) for values in entries]
    budgets = np.maximum(tolerance.absolute_floor_f, tolerance.relative_tolerance * np.abs(matrices[-1]))
    for index, (previous, current) in enumerate(zip(matrices, matrices[1:])):
        with np.errstate(over='ignore', invalid='ignore'):
            delta = current - previous
        if not np.isfinite(delta).all():
            result.status = Status.REJECTED
            result.diagnostics.append('Refinement change exceeds the finite range in farads')
            return result
        transition = result.changes.add(previous_collection_id=spec.collection_ids[index],
                                       next_collection_id=spec.collection_ids[index + 1],
                                       within_budget=bool(np.all(np.abs(delta) <= budgets)))
        for (derivation, charge, excitation), difference, budget in zip(order, delta, budgets):
            entry = transition.entries.add(signed_delta_f=difference, allowed_change_f=budget)
            entry.entry.derivation = derivation
            entry.entry.charge_conductor_id = charge
            entry.entry.excitation_conductor_id = excitation
    if not all(change.within_budget for change in result.changes[-2:]):
        result.diagnostics.append('Both most recent entry-wise changes must meet the declared budget')
    elif not rejected:
        result.status = Status.STABILIZED
    return result


def _validated_study(study: CalibrationQualificationStudy):
    tolerance = study.tolerance
    if (study.schema_version != 1 or not study.collections or not study.cases
            or not math.isfinite(tolerance.absolute_floor_f) or tolerance.absolute_floor_f <= 0
            or not 0 <= tolerance.relative_tolerance < 1):
        raise CalibrationError('Study needs schema version 1, collections, cases, a positive finite absolute floor '
                               'in farads and a relative tolerance in [0, 1)')
    for collection in study.collections:
        validate_identifier(collection.id, 'Collection ID')
    names = {item.id for item in study.collections}
    if len(names) != len(study.collections):
        raise CalibrationError('Collection IDs must be unique')
    cases = set()
    for case in study.cases:
        validate_identifier(case.case_id, 'Case ID')
        if case.case_id in cases or case.reference_collection_id not in names:
            raise CalibrationError('Case IDs must be unique and reference a declared collection')
        cases.add(case.case_id)
        pairs = set()
        for pair in case.coupling_pairs:
            first, second = pair.first_conductor_id, pair.second_conductor_id
            if not first or not second or first == second:
                raise CalibrationError('Coupling pairs need two distinct nonempty conductor IDs')
            key = frozenset((first, second))
            if key in pairs:
                raise CalibrationError('Coupling pairs must be unique, including reversed pairs')
            pairs.add(key)
        axes = set()
        for refinement in case.refinements:
            levels = refinement.collection_ids
            if (refinement.axis not in Axis.values() or refinement.axis == Axis.REFINEMENT_AXIS_UNSPECIFIED
                    or refinement.axis in axes or not levels
                    or any(level not in names for level in levels) or len(set(levels)) != len(levels)
                    or levels[-1] != case.reference_collection_id):
                raise CalibrationError('Each refinement needs a unique supported axis and distinct declared '
                                       'collections ending at the reference')
            axes.add(refinement.axis)


def _case_collection_ids(spec: CalibrationQualificationCaseStudy) -> List[str]:
    return list(dict.fromkeys([spec.reference_collection_id,
                               *(name for group in spec.refinements for name in group.collection_ids)]))


def _validate_case_selections(study: CalibrationQualificationStudy, runs: Dict[str, QualificationRun]):
    patterns = {name: {case.id: case for case in run.preparation.cases} for name, run in runs.items()}
    for case in study.cases:
        for name in _case_collection_ids(case):
            pattern = patterns[name].get(case.case_id)
            if pattern is None:
                raise CalibrationError(f"Collection '{name}' does not contain case '{case.case_id}'; "
                                       f"valid case IDs: {', '.join(sorted(patterns[name]))}")
            available = {*pattern.measurement.conductor_order, pattern.measurement.reference.profile}
            for pair in case.coupling_pairs:
                for conductor in (pair.first_conductor_id, pair.second_conductor_id):
                    if conductor not in available:
                        raise CalibrationError(f"Case '{case.case_id}', collection '{name}': unknown coupling "
                                               f"conductor '{conductor}'; valid IDs: {', '.join(sorted(available))}")


def _qualify_case(spec: CalibrationQualificationCaseStudy, measurements: Dict[str, QualificationMeasurement],
                  tolerance: CalibrationQualificationTolerance) -> CalibrationQualificationCaseResult:
    reference = measurements[spec.reference_collection_id]
    result = CalibrationQualificationCaseResult(case_id=spec.case_id, pattern=reference.pattern,
                                                technology=reference.run.preparation.technology,
                                                units=reference.run.preparation.units)
    diagnostics, errors = _physical(reference, tolerance)
    result.reference_diagnostics.extend(diagnostics)
    if reference.record.status == CalibrationCaseResult.COLLECTED:
        # Preserve the selected raw matrix even when semantic checks reject this case.
        primary = next((item for item in reference.record.evaluations
                        if item.derivation == reference.record.primary_derivation), None)
        matrix = primary.measured_matrix if primary is not None else Matrix()
        result.primary_derivation = reference.record.primary_derivation
        result.reference_matrix.CopyFrom(matrix)
        if spec.coupling_pairs:
            result.reference_native_matrix.CopyFrom(primary.native_matrix if primary is not None else Matrix())
        try:
            entries = _tracked_entries(reference, spec.coupling_pairs)
        except CalibrationError as exc:
            if str(exc) not in errors:
                errors.append(str(exc))
        else:
            for (derivation, charge, excitation), value in entries.items():
                if abs(value) <= tolerance.absolute_floor_f:
                    result.unresolved_entries.add(charge_conductor_id=charge, excitation_conductor_id=excitation, derivation=derivation)
    result.diagnostics.extend(errors)
    for study in spec.refinements:
        result.refinements.append(_refinement(study, reference, measurements, tolerance, spec.coupling_pairs))
    required_axes = calibration_backend(reference.run.manifest.solver.name).required_refinement_axes()
    missing = [Axis.Name(axis) for axis in required_axes
               if all(item.axis != axis for item in result.refinements)]
    if missing:
        result.diagnostics.append('Missing refinement evidence: ' + ', '.join(missing))
    if (errors and reference.record.status != CalibrationCaseResult.INCOMPLETE
            or any(item.status == Status.REJECTED for item in result.refinements)):
        result.status = Status.REJECTED
    elif errors or missing or any(item.status != Status.STABILIZED for item in result.refinements):
        result.status = Status.INCOMPLETE
    else:
        result.status = Status.STABILIZED
    return result


def evaluate_qualification(path: Path) -> QualificationEvaluation:
    """Recompute qualification and expose the verified reference measurements."""
    path = path.absolute()
    study_hash = sha256_file(path)
    study = read_message(path, CalibrationQualificationStudy())
    _validated_study(study)
    paths = verify_artifacts(path.parent, [item.collection for item in study.collections])
    runs = {item.id: read_collection(collection_path, item.collection.sha256)
            for item, collection_path in zip(study.collections, paths)}
    # Validate every selection before parsing any case's measurement evidence.
    _validate_case_selections(study, runs)
    report = CalibrationQualificationReport(schema_version=1, qualification_method_version=METHOD_VERSION,
                                            kpex_version=__version__, study_sha256=study_hash, study=study)
    references = {}
    for case in study.cases:
        names = _case_collection_ids(case)
        measurements = {name: read_measurement(runs[name], case.case_id) for name in names}
        report.cases.append(_qualify_case(case, measurements, study.tolerance))
        references[case.case_id] = measurements[case.reference_collection_id]
    if sha256_file(path) != study_hash or any(sha256_file(file) != item.collection.sha256
                                              for item, file in zip(study.collections, paths)):
        raise CalibrationError('Study or collection changed during qualification')
    return QualificationEvaluation(report, references)


def qualify_study(path: Path, output_dir: Path) -> QualificationOutput:
    validate_output_directory(output_dir)
    report = evaluate_qualification(path).report
    created = False
    try:
        output_dir.mkdir()
        created = True
        report_path = write_message(output_dir / 'qualification.pb.json', report)
    except (OSError, CalibrationError) as exc:
        if created:
            try:
                output_dir.rmdir()
            except OSError:
                pass
        if isinstance(exc, CalibrationError):
            raise
        raise CalibrationError(f"Cannot write qualification into '{output_dir}': {exc}") from exc
    return QualificationOutput(report_path, report)
