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

"""Synthetic nominal rectangle studies and candidate review commands."""

from dataclasses import dataclass
from os.path import relpath
from pathlib import Path
from typing import Optional, Tuple

from google.protobuf.json_format import MessageToDict
import pytest

from kpex.calibration.candidate import review_base_catalog_sha256
from kpex.calibration.rectangle_report import RectangleFitFamily, fit_qualified_rectangles
from kpex.calibration.qualification import qualify_study
from kpex.common.artifacts import read_message, write_message
from kpex.kpex_cli import KpexCLI
from kpex.tech_info import TechInfo
from kpex_protobuf.kpex.calibration.candidate_pb2 import CalibrationCandidateReport, CalibrationCandidateSpecification
from kpex_protobuf.kpex.calibration.coefficients_pb2 import UNSCALED
from kpex_protobuf.kpex.calibration.fit_pb2 import CalibrationFitInput
from kpex_protobuf.kpex.tech.tech_catalog_pb2 import TechnologyCatalog
from kpex_protobuf.kpex.tech.tech_selection_pb2 import TechnologySelectionRecord
from tests.common.calibration_study import (
    make_study, mock_solver, overlap_patterns_and_coupling, substrate_patterns_and_coupling,
)
from tests.common.cli_runner import run_cli


@dataclass(frozen=True)
class RectangleEvidence:
    source: Path
    fit: Path
    study: Path
    qualification: Path
    family: RectangleFitFamily

    def entry(self, directory: Path, fit: Optional[Path] = None) -> CalibrationFitInput:
        entry = CalibrationFitInput(study_path=relpath(self.study, directory),
                                   qualification_path=relpath(self.qualification, directory))
        setattr(entry, f'{self.family.name.lower()}_fit_path', relpath(fit or self.fit, directory))
        return entry

    def export(self, output: Path, fit: Optional[Path] = None, base: Optional[Path] = None) -> Tuple[int, str]:
        specification = write_candidate_specification(output, self.entry(output.parent, fit))
        return export_candidate(specification, base or self.source, output)


def write_candidate_specification(output: Path, *entries: CalibrationFitInput) -> Path:
    return write_message(output.with_suffix('.pb.json'),
                         CalibrationCandidateSpecification(schema_version=1, fits=entries), replace=True)


def export_candidate(specification: Path, base: Path, output: Path) -> Tuple[int, str]:
    return run_cli(KpexCLI().main, [
        'kpex', 'calibrate', 'export-candidate', '--base-catalog', str(base),
        '--specification', str(specification), '--out-dir', str(output),
    ])


def review_technologies(bundle: Path) -> Tuple[CalibrationCandidateReport, TechInfo, TechInfo]:
    """
    The report of a review bundle of export-candidate, with its base and candidate technologies, which must be those
    the report records: whatever the shipped technology is now, the bundle keeps the identity of its export (#1069)
    """
    report = read_message(bundle / 'candidate.pb.json', CalibrationCandidateReport())
    if not report.candidate.scenario_id or report.candidate.scenario_id == report.base.scenario_id:
        raise ValueError('Expected a separate review scenario')
    catalog = bundle / 'catalog.pb.json'
    # NOTE: the catalog is the base catalog with the candidate scenario added, with the base's data,
    #       but not its digest, which the base catalog without the candidate has
    if review_base_catalog_sha256(read_message(catalog, TechnologyCatalog())) != report.base.catalog_sha256:
        raise ValueError('The review catalog does not reproduce the recorded base catalog')
    base = TechInfo.from_catalog(str(catalog), None, scenario_id=report.base.scenario_id)
    candidate = TechInfo.from_catalog(str(catalog), None, scenario_id=report.candidate.scenario_id)
    for field, tech in (('base', base), ('candidate', candidate)):
        if not tech.selection.physical_stack_matches:
            raise ValueError(f'The {field} scenario of the review has no matching physical stack')
        recorded = TechnologySelectionRecord()
        recorded.CopyFrom(getattr(report, field))
        # NOTE: a standalone bundle may have moved since its export
        recorded.catalog_path = tech.selection.catalog_path
        if field == 'base':
            recorded.catalog_sha256 = tech.selection.catalog_sha256
        if tech.selection.to_proto() != recorded:
            raise ValueError(f'The review catalog does not match the recorded {field} selection')
    return report, base, candidate


def make_rectangle_evidence(root: Path, family: RectangleFitFamily, catalog_path: Path, *,
                             holdout_offset_f: float = 0, track_substrate: bool = True) -> RectangleEvidence:
    nominal = TechInfo.from_catalog(str(catalog_path), None)
    if family == RectangleFitFamily.OVERLAP:
        specification, matrices = overlap_patterns_and_coupling(holdout_offset_f)
        target = specification.targets[0].overlap
        target.top.canonical_layer = target.top.process_profile = 'met2'
        target.bottom.canonical_layer = target.bottom.process_profile = 'met1'
        for pattern in specification.patterns:
            pattern.parallel_plates.lower_layer = 'met1'
            pattern.parallel_plates.upper_layer = 'met2'
        conductor_labels = ('g1_B', 'g2_subs', 'g3_A')
        pairs = (('A', 'B'), ('A', 'subs'), ('B', 'subs')) if track_substrate else (('A', 'B'),)
    else:
        specification, matrices = substrate_patterns_and_coupling(holdout_offset_f)
        target = specification.targets[0].substrate
        target.layer.canonical_layer = target.layer.process_profile = 'met1'
        for pattern in specification.patterns:
            pattern.substrate.layer = 'met1'
        conductor_labels = ('g1_subs', 'g2_A')
        pairs = (('A', 'subs'),)
    if holdout_offset_f:
        specification.fringe_scale_mode = UNSCALED
    specification.grid_um = '0.0001'
    with pytest.MonkeyPatch.context() as monkeypatch:
        mock_solver(monkeypatch, matrices, conductor_labels=conductor_labels)
        study, study_path = make_study(root, nominal, MessageToDict(specification, preserving_proto_field_name=True),
                                      fake=True, case_count=len(specification.patterns))
    for case in study.cases:
        for first, second in pairs:
            case.coupling_pairs.add(first_conductor_id=first, second_conductor_id=second)
    write_message(study_path, study, replace=True)
    qualification = qualify_study(study_path, root / 'qualified').report_path
    fit_path, fit = fit_qualified_rectangles(study_path, qualification, root / 'fit', 1e-17, family)
    expected = fit.fit.REJECTED if holdout_offset_f else fit.fit.ACCEPTED
    assert fit.fit.status == expected, list(fit.fit.diagnostics)
    return RectangleEvidence(catalog_path, fit_path, study_path, qualification, family)
