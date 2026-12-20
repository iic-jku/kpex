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
"""Shared calibration studies and deterministic solver evidence for tests."""

from dataclasses import replace
import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from google.protobuf.json_format import MessageToDict
import pytest
from tests.common.calibration_solver import install_calibration_solver
import numpy as np

from kpex.common.artifacts import read_message, sha256_file, write_message
from kpex.calibration.patterns import read_patterns
from kpex.calibration.prepare import prepare_calibration
from kpex.calibration.qualification import qualify_study
from kpex.calibration.solve import solve_calibration
from kpex.fastercap.calibration_execution import FasterCapSolveOptions
from kpex.fastercap.fastercap_runner import FasterCapRunResult
from kpex.kpex_cli import KpexCLI
from kpex.pdk_config import PDK
from kpex.tech_info import TechInfo
from kpex_protobuf.kpex.calibration.substrate_fit_pb2 import CalibrationSubstrateFitReport
from kpex_protobuf.kpex.calibration.length_fit_pb2 import CalibrationLengthFitReport
from kpex_protobuf.kpex.calibration.sidewall_fit_pb2 import CalibrationSidewallFitReport
from kpex_protobuf.kpex.calibration.fringe_fit_pb2 import CalibrationFringeFitReport
from kpex_protobuf.kpex.calibration.overlap_fit_pb2 import CalibrationOverlapFitReport, CalibrationOverlapFitResult
from kpex_protobuf.kpex.calibration.qualification_pb2 import (
    CalibrationQualificationReport, CalibrationQualificationStudy, CalibrationRefinementAxis as Axis,
)
from kpex_protobuf.kpex.calibration.patterns_pb2 import PatternSetSpecification, TRAINING, VALIDATION
from kpex_protobuf.kpex.calibration.solving_pb2 import CalibrationCollection
from tests.common.cli_runner import run_cli
from tests.common.fastercap_report import numerical_report
from tests.common.saved_fastercap_result import fastercap_identity


def make_study(root: Path, tech_info: TechInfo, pattern_data: Dict[str, Any],
           *, fake: bool = False, case_count: int = 1, adaptive: bool = False,
           domain_margins_um: Tuple[str, str, str] = ('2', '4', '8')
           ) -> Tuple[CalibrationQualificationStudy, Path]:
    """``domain_margins_um`` are the small, medium and reference domain margins, as decimal strings in µm."""
    prepared = {}
    patterns = pattern_data['patterns'][:case_count]
    for margin in domain_margins_um:
        specification = root / f'patterns-{margin}.pb.json'
        data = dict(pattern_data, domain_margin_um=margin, patterns=patterns)
        specification.write_text(json.dumps(data), encoding='utf-8')
        prepared[margin] = prepare_calibration(
            tech_info, read_patterns(specification), root / f'prepared-{margin}').manifest_path
    small, medium, reference_margin = domain_margins_um
    reference = FasterCapSolveOptions(mesh_refinement=0.06, gmres_tolerance=1e-8, mesh_max_area_um2=0.25,
                             solver_timeout_seconds=120)
    variants = {
        'reference': (reference_margin, reference),
        'solver-coarse': (reference_margin, replace(reference, gmres_tolerance=1e-4)),
        'solver-medium': (reference_margin, replace(reference, gmres_tolerance=1e-6)),
        'mesh-coarse': (reference_margin, replace(reference, mesh_max_area_um2=2.0)),
        'mesh-medium': (reference_margin, replace(reference, mesh_max_area_um2=0.75)),
        'domain-small': (small, reference),
        'domain-medium': (medium, reference),
    }
    if adaptive:
        variants['adaptive-coarse'] = (reference_margin, replace(reference, mesh_refinement=0.18))
        variants['adaptive-medium'] = (reference_margin, replace(reference, mesh_refinement=0.12))
    study = CalibrationQualificationStudy(schema_version=1)
    # Use an explicit 2% budget for the real pilot. The solver test verifies
    # the reported comparisons, allowing platform-dependent convergence.
    study.tolerance.absolute_floor_f = 2e-18
    study.tolerance.relative_tolerance = 0 if fake else 0.02
    for name, (margin, options) in variants.items():
        result = solve_calibration(prepared[margin], root / name, options=options)
        assert result.successful_cases == case_count, [
            (case.case_id, list(case.diagnostics))
            for case in read_message(result.collection_path, CalibrationCollection()).cases
            if case.status != case.COLLECTED
        ]
        entry = study.collections.add(id=name).collection
        entry.path = result.collection_path.relative_to(root).as_posix()
        entry.sha256 = sha256_file(result.collection_path)
    for pattern in patterns:
        case = study.cases.add(case_id=pattern['id'], reference_collection_id='reference')
        case.refinements.add(axis=Axis.LINEAR_SOLVER_TOLERANCE, collection_ids=['solver-coarse', 'solver-medium', 'reference'])
        case.refinements.add(axis=Axis.INITIAL_MESH_MAX_AREA, collection_ids=['mesh-coarse', 'mesh-medium', 'reference'])
        case.refinements.add(axis=Axis.DOMAIN_MARGIN, collection_ids=['domain-small', 'domain-medium', 'reference'])
        if adaptive:
            case.refinements.add(axis=Axis.ADAPTIVE_MESH_REFINEMENT,
                                 collection_ids=['adaptive-coarse', 'adaptive-medium', 'reference'])
    return study, write_message(root / 'study.pb.json', study)


def append_study(combined: CalibrationQualificationStudy, study: CalibrationQualificationStudy, group: str):
    """Add a study made in the subdirectory ``group`` of the combined study's directory."""
    combined.tolerance.CopyFrom(study.tolerance)
    for item in study.collections:
        collection = combined.collections.add(id=f'{group}_{item.id}').collection
        collection.CopyFrom(item.collection)
        collection.path = f'{group}/{collection.path}'
    for item in study.cases:
        case = combined.cases.add()
        case.CopyFrom(item)
        case.reference_collection_id = f'{group}_{item.reference_collection_id}'
        for refinement in case.refinements:
            refinement.collection_ids[:] = [f'{group}_{name}' for name in refinement.collection_ids]


def fit_study(study: CalibrationQualificationStudy, root: Path, kind: str, name: str,
              extra_args: Tuple[str, ...] = ()
              ) -> Tuple[int, str, Optional[Union[CalibrationLengthFitReport, CalibrationOverlapFitReport, CalibrationSidewallFitReport, CalibrationFringeFitReport, CalibrationSubstrateFitReport]],
                         CalibrationQualificationReport]:
    """Write and qualify a study with collections relative to ``root``, then run the requested coefficient-fit command.

    Returns the exit code, the output, the fit report if written and the qualification report.
    """
    path = write_message(root / f'{name}.pb.json', study)
    qualification = qualify_study(path, root / f'{name}-qualified')
    output_dir = root / f'{name}-fit'
    code, output = run_cli(KpexCLI().main, [
        'kpex', 'calibrate', f'fit-{kind}', '--study', str(path),
        '--qualification', str(qualification.report_path), '--residual-budget-f', '1e-17',
        '--out-dir', str(output_dir), *extra_args,
    ])
    report_path = output_dir / f'fit-{kind}.pb.json'
    schema = {'length': CalibrationLengthFitReport, 'overlap': CalibrationOverlapFitReport,
              'sidewall': CalibrationSidewallFitReport, 'fringe': CalibrationFringeFitReport, 'substrate': CalibrationSubstrateFitReport}[kind]
    report = read_message(report_path, schema()) if report_path.exists() else None
    return code, output, report, qualification.report


def mock_solver(monkeypatch: pytest.MonkeyPatch, matrix_for_case: Callable[[str, str], List[List[float]]],
                 adaptive_middle_panels: int = 60,
                 conductor_labels: Tuple[str, ...] = ('g1_B', 'g2_substrate', 'g3_A'),
                 *, export_geometry: bool = False):
    """Supply independent numerical evidence without repeating geometry export.

    Preparation, scene validation, checkpoints, hashing and collection remain real.
    Use ``export_geometry=True`` when checking the exporter integration itself;
    real field-solver tests do not install this helper.
    """
    identity = fastercap_identity('6.4.0')
    monkeypatch.setattr('kpex.fastercap.calibration_execution.solver_identity', lambda _: identity)

    def run(exe: str, deck: str, log: str, *args: Any, report_path: str, **kwargs: Any) -> FasterCapRunResult:
        variant = Path(log).parents[2].name
        input_panels = {'mesh-coarse': 20, 'mesh-medium': 30}.get(variant, 40)
        # Fixed -m can adapt a coarser input to a larger final mesh.
        panels = {'mesh-coarse': 90, 'mesh-medium': 60, 'adaptive-coarse': 50,
                  'adaptive-medium': adaptive_middle_panels}.get(variant, 80)
        names = list(conductor_labels)
        matrix = matrix_for_case(Path(log).parent.name, variant)
        external = numerical_report(names, matrix, deck)
        external['build']['version'] = 'FasterCap version 6.4.0'
        Path(report_path).write_text(json.dumps(external), encoding='utf-8')
        Path(log).write_text('Capacitance matrix is:\nSolve statistics:\n'
                             f'Number of input panels to solver engine: {input_panels}\n'
                             f'Number of panels after refinement: {panels}\n', encoding='utf-8')
        return FasterCapRunResult((exe, deck), 0, 0.1)

    install_calibration_solver(monkeypatch, run)

    if not export_geometry:
        from kpex.fastercap.pex25d_exporter import FasterCapDeck, FasterCapSceneExporter

        def export_deck(self: Any, scene: Any, *, output_dir_path: str, prefix: str = '',
                        options: Any = None) -> FasterCapDeck:
            # Only the numerical runner above consumes this synthetic deck. Two
            # files retain the normal manifest and artifact-integrity checks.
            directory = Path(output_dir_path)
            directory.mkdir(parents=True, exist_ok=True)
            stem = prefix or 'geometry'
            panels = directory / (stem + '.geo')
            panels.write_text('0 Synthetic panel for mocked calibration evidence\n'
                              'Q conductor 0 0 0 1 0 0 1 1 0 0 1 0\n', encoding='utf-8')
            deck = directory / (stem + '.lst')
            deck.write_text('* Synthetic input; solver results are supplied by the test\n'
                            f'C {panels.name} 1.0 0 0 0\n', encoding='utf-8')
            return FasterCapDeck(paths=[str(deck), str(panels)],
                                 conductor_ids=[label.split('_', 1)[1] for label in conductor_labels],
                                 conductor_ids_without_panels=[])

        monkeypatch.setattr(FasterCapSceneExporter, 'export_deck', export_deck)


def wire_patterns_and_coupling(*, holdout_offset_f: float = 0, mesh_training_offset_f: float = 0,
                               mesh_holdout_offset_f: float = 0, reverse_coupling_offset_f: float = 0
                               ) -> Tuple[List[Dict[str, Any]], Callable[[str, str], List[List[float]]]]:
    lengths = {f'wire_{length}': length for length in (4, 8, 12, 16)}
    patterns = [
        {'id': name, 'role': 'VALIDATION' if length == 12 else 'TRAINING',
         'length_um': str(length), 'width_um': '0.4', 'parallel_wires': {'layer': 'M1', 'gap_um': '0.2'}}
        for name, length in lengths.items()
    ]

    def matrix_for_case(case_id: str, variant: str) -> List[List[float]]:
        length = lengths.get(case_id, 4)
        coupling_f = 2e-16 * length + 1e-16 + (holdout_offset_f if length == 12 else 0)
        if variant == 'mesh-medium':
            coupling_f += mesh_holdout_offset_f if length == 12 else mesh_training_offset_f
        coupling = coupling_f / 1e-6  # The fixture's native matrix encodes microfarads.
        # Perturb only C[B,A] to distinguish directed selection from averaging.
        # The tests' 0.1 aF asymmetry stays within qualification tolerance but
        # still exposes an incorrectly averaged fitting measurement.
        return [[9e-9, -2e-9, -coupling],
                [-2e-9, 8e-9, -2e-9], [-coupling + reverse_coupling_offset_f / 1e-6, -2e-9, 9e-9]]

    return patterns, matrix_for_case


def overlap_patterns_and_coupling(holdout_offset_f: float = 0,
                                 rectangles: Optional[Dict[str, Tuple[int, int]]] = None
                                 ) -> Tuple[PatternSetSpecification, Callable[[str, str], List[List[float]]]]:
    specification = PatternSetSpecification(schema_version=1, grid_um='0.001', fringe_scale_mode='HALO_NORMALIZED')
    overlap = specification.targets.add(id='overlap').overlap
    overlap.top.canonical_layer, overlap.top.process_profile = 'routing2', 'M2'
    overlap.bottom.canonical_layer, overlap.bottom.process_profile = 'routing1', 'M1'
    if rectangles is None:
        rectangles = dict(training_1=(2, 4), training_2=(2, 8), training_3=(4, 4), training_4=(4, 8), held_out=(3, 6))
    for case_id, (width, length) in rectangles.items():
        pattern = specification.patterns.add(id=case_id, width_um=str(width), length_um=str(length),
                                             role=VALIDATION if case_id == 'held_out' else TRAINING,
                                             target_ids=['overlap'])
        pattern.parallel_plates.lower_layer = 'M1'
        pattern.parallel_plates.upper_layer = 'M2'

    def matrix_for_case(case_id: str, variant: str) -> List[List[float]]:
        width, length = rectangles[case_id]
        coupling = 1e-16 * width * length + 2e-17 * 2 * (width + length) - 4e-17
        if case_id == 'held_out':
            coupling += holdout_offset_f
        if variant == 'mesh-medium':
            coupling += 1.5e-18 if case_id == 'held_out' else 0.5e-18
        coupling /= 1e-6  # The native solver report fixture is in microfarads.
        return [[9e-9, -2e-9, -coupling],
                [-2e-9, 8e-9, -2e-9], [-coupling + 1e-13, -2e-9, 9e-9]]

    return specification, matrix_for_case


def assert_overlap_rejected_before_fitting(report: CalibrationOverlapFitReport, message: str,
                                           evidence: CalibrationQualificationReport):
    """Verified evidence that cannot support the fit leaves a diagnostic, but no fitted values."""
    fit = report.fit
    assert fit.status == CalibrationOverlapFitResult.REJECTED
    diagnostic, = fit.diagnostics
    assert message in diagnostic
    assert not any(fit.HasField(name) for name in (
        'area_coupling_f_per_um2', 'edge_coupling_f_per_um', 'constant_offset_f', 'condition_number'))
    assert not fit.training_samples and not fit.validation_samples
    assert not report.refinement_sensitivity
    assert dict(report.case_technologies) == {case.case_id: case.technology for case in evidence.cases}


def assert_circuit_coupling(root: Path, simulator: Callable, coupling_f: float, prediction_f: float):
    """Compare a fit with an independently specified passive capacitor network."""
    circuit = root / 'holdout.spice'
    circuit.write_text(f'.subckt dut A B\nCa A 0 3f\nCb B 0 2f\nCab A B {coupling_f:.17g}\n.ends\n',
                       encoding='utf-8')
    frequencies, actual = simulator(str(circuit), 'dut', ['A', 'B'], (3, 9), str(root))
    predicted_y = -1j * math.tau * frequencies * prediction_f
    np.testing.assert_allclose(actual[:, 0, 1], predicted_y, rtol=5e-6, atol=1e-20)
    np.testing.assert_allclose(actual[:, 1, 0], predicted_y, rtol=5e-6, atol=1e-20)


def substrate_patterns_and_coupling(holdout_offset_f: float = 0, perimeter_f_per_um: float = 2e-17,
                                    exterior_f: float = 4e-15
                                    ) -> Tuple[PatternSetSpecification, Callable[[str, str], List[List[float]]]]:
    """Independent passive network with fixed diagonals and an explicit substrate pair."""
    specification, _ = overlap_patterns_and_coupling()
    del specification.targets[:]
    target = specification.targets.add(id='substrate').substrate
    target.layer.canonical_layer, target.layer.process_profile = 'routing1', 'M1'
    target.parameters[:] = [target.AREA, target.PERIMETER]
    dimensions = {}
    for pattern in specification.patterns:
        pattern.substrate.layer = 'M1'
        pattern.target_ids[:] = ['substrate']
        dimensions[pattern.id] = (float(pattern.width_um), float(pattern.length_um))

    def matrix_for_case(case_id: str, variant: str) -> List[List[float]]:
        width, length = dimensions[case_id]
        coupling = 1e-16 * width * length + perimeter_f_per_um * 2 * (width + length) - 4e-17
        if case_id == 'held_out':
            coupling += holdout_offset_f
        if variant == 'mesh-medium':
            coupling += 1.5e-18 if case_id == 'held_out' else 0.5e-18
        # All rows are in native excitation-major order: substrate, A.
        # The +0.1 aF reverse mismatch catches averaging/transposition while
        # remaining within qualification's 2 aF absolute resolution.
        return [[(6e-15 + exterior_f) / 1e-6, -coupling / 1e-6],
                [(-coupling + 1e-19) / 1e-6, (5e-15 + exterior_f) / 1e-6]]

    return specification, matrix_for_case


def sidewall_study(
    root: Path,
    tech: TechInfo,
    monkeypatch: pytest.MonkeyPatch,
    *,
    gaps: Tuple[str, ...] = ('0.2', '0.4', '0.8', '1.2'),
    variant_error: Optional[str] = None,
    missing_target: bool = False,
    offset: float = 0.1,
    width_um: str = '0.4',
    layer: Tuple[str, str] = ('routing2', 'M2'),
    grid_um: str = '0.001',
    substrate: str = 'substrate',
    largest_gap_relative_error: float = 0.0,
    held_out_length_error_f: float = 0.0,
) -> Tuple[CalibrationQualificationStudy, Path]:
    specification = PatternSetSpecification(schema_version=1, grid_um=grid_um, fringe_scale_mode='HALO_NORMALIZED')
    target = specification.targets.add(id='sidewall').sidewall
    target.layer.canonical_layer, target.layer.process_profile = layer
    target.parameters.extend(['COEFFICIENT', 'OFFSET'])
    geometries = {}
    for index, gap in enumerate(gaps):
        for length in (2, 4, 6, 8):
            name = f'gap{index}_length{length}'
            geometries[name] = (float(gap), length)
            pattern = specification.patterns.add(
                id=name,
                width_um=width_um,
                length_um=str(length),
                role=VALIDATION if length == 6 else TRAINING,
                target_ids=[] if missing_target else ['sidewall'],
            )
            pattern.parallel_wires.layer = layer[1]
            pattern.parallel_wires.gap_um = gap

    def matrix(case_id: str, variant: str) -> List[List[float]]:
        gap, length = geometries[case_id]
        # Independent passive network. The production integration helpers are not used.
        effective = gap + offset if offset > -gap / 2 else gap / 2
        factor = 1 + largest_gap_relative_error if gap == max(map(float, gaps)) else 1
        coupling = factor * 3e-17 * length / effective + (1 + gap) * 1e-18
        if gap == 0.4 and length == 6:
            coupling += held_out_length_error_f
        if variant == variant_error and gap == 1.2:
            coupling += 1e-19 * length
        coupling /= 1e-6  # FasterCap's historical output scale, decoded by the real collector.
        return [[9e-9, -2e-9, -coupling], [-2e-9, 8e-9, -2e-9], [-coupling, -2e-9, 9e-9]]

    if missing_target:
        del specification.targets[:]
    mock_solver(monkeypatch, matrix, conductor_labels=('g1_B', f'g2_{substrate}', 'g3_A'))
    return make_study(
        root,
        tech,
        MessageToDict(specification, preserving_proto_field_name=True),
        fake=True,
        case_count=len(specification.patterns),
    )


def qualify_two_wire_study(root: Path, study: CalibrationQualificationStudy, path: Path,
                           substrate: str) -> Tuple[Path, Path]:
    """Track the signal and substrate couplings, including both native directions."""
    for case in study.cases:
        for first, second in (('A', 'B'), ('A', substrate), ('B', substrate)):
            case.coupling_pairs.add(first_conductor_id=first, second_conductor_id=second)
    write_message(path, study, replace=True)
    return path, qualify_study(path, root / 'qualified').report_path


def nominal_sidewall_evidence(root: Path, *, held_out_length_error_f: float = 0.0) -> Tuple[Path, Path]:
    """Prepare and qualify nominal met1 sidewall evidence with an independent synthetic matrix."""
    tech = TechInfo.from_catalog(PDK.SKY130A.config.tech_catalog_path, None, scenario_id='nominal')
    with pytest.MonkeyPatch.context() as monkeypatch:
        study, path = sidewall_study(root, tech, monkeypatch, width_um='1', layer=('met1', 'met1'),
                                    grid_um='0.0001', substrate='subs', offset=-0.05,
                                    held_out_length_error_f=held_out_length_error_f)
    return qualify_two_wire_study(root, study, path, 'subs')
