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

"""Export one replayed overlap coefficient for review in a standalone catalog."""

from hashlib import sha256
from math import isclose, isfinite
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from typing import Tuple, cast

from google.protobuf.message import Message

from ..common.artifacts import artifact_path, read_message, sha256_file, validate_output_directory, write_message
from ..tech_catalog import load_technology_catalog, read_catalog_component
from ..tech_info import TechInfo
from .coefficient_bindings import read_targets, validate_coefficient_rows
from .fit_evidence import read_verified_qualification
from .rectangle_report import build_rectangle_fit, RectangleFitFamily
from .validation import CalibrationError, validate_number
from kpex_protobuf.kpex.calibration.candidate_pb2 import CalibrationOverlapCandidateReport
from kpex_protobuf.kpex.calibration.overlap_fit_pb2 import CalibrationOverlapFitReport
from kpex_protobuf.kpex.tech.tech_catalog_pb2 import TechnologyCatalog, TechnologyDataset, TechnologyDatasetFile
from kpex_protobuf.kpex.tech.tech_selection_pb2 import TechnologySelectionRecord

_CANDIDATE_ID: str = 'calibration-overlap-candidate'
_ATTOFARAD_IN_FARADS: float = 1e-18
_FIT_ROUNDOFF_RELATIVE_TOLERANCE: float = 1e-12


def export_overlap_candidate(base_catalog_path: Path, fit_path: Path, study_path: Path,
                             qualification_path: Path, output_dir: Path) -> Tuple[Path, Path]:
    """Publish a new, opt-in catalog and its review report after replaying saved evidence."""
    validate_output_directory(output_dir)
    output_dir = output_dir.parent.resolve() / output_dir.name
    fit_digest = sha256_file(fit_path)
    saved = read_message(fit_path, CalibrationOverlapFitReport())
    if saved.schema_version != 1 or not saved.kpex_version or not saved.target.HasField('overlap'):
        raise CalibrationError('Expected a schema version 1 overlap fit report with a directed target')
    if saved.fit.status != saved.fit.ACCEPTED or saved.fit.diagnostics:
        raise CalibrationError('Candidate export requires an accepted overlap fit without violations')
    validate_number(saved.residual_budget_f, 'residual_budget_f', 0)
    if saved.qualification_sha256 != sha256_file(qualification_path) or saved.study_sha256 != sha256_file(study_path):
        raise CalibrationError('Fit does not reference the supplied qualification and study digests')

    base_catalog_path = base_catalog_path.resolve()
    base = load_technology_catalog(base_catalog_path, scenario_id='nominal')
    base_selection = base.selection.to_proto()
    if not saved.case_technologies:
        raise CalibrationError('Fit has no case technology selections')
    for case_id, technology in saved.case_technologies.items():
        recorded = TechnologySelectionRecord()
        recorded.CopyFrom(technology.selection)
        # The stored catalog path is audit-only. All data identities must match.
        recorded.catalog_path = base_selection.catalog_path
        if (recorded != base_selection or technology.name != base.selection.technology_id
                or technology.resolved_technology_sha256 != base.selection.resolved_technology_sha256
                or technology.physical_stack_sha256 != base.selection.process_stack.sha256
                or saved.physical_stack_sha256 != technology.physical_stack_sha256):
            raise CalibrationError(f"Case '{case_id}' does not match the base nominal technology selection")
    bindings = read_targets([saved.target])
    row, = validate_coefficient_rows(TechInfo(base.tech, None, base.selection), bindings)
    row_index = tuple(base.tech.process_parasitics.capacitance.overlaps).index(row)

    qualification_digest, evidence = read_verified_qualification(study_path, qualification_path)
    replayed = cast(CalibrationOverlapFitReport,
                    build_rectangle_fit(evidence, qualification_digest, saved.residual_budget_f, RectangleFitFamily.OVERLAP))
    if replayed.fit.status != replayed.fit.ACCEPTED:
        raise CalibrationError('Overlap fit fails on replay: ' + '; '.join(replayed.fit.diagnostics))
    if not _matches_replayed_fit(saved, replayed):
        raise CalibrationError('Overlap fit report differs from the replayed fit')
    candidate_value = replayed.fit.area_coupling_f_per_um2 / _ATTOFARAD_IN_FARADS
    if not isfinite(candidate_value):
        raise CalibrationError('Fitted overlap area coefficient exceeds the finite technology table range')

    report = CalibrationOverlapCandidateReport(
        schema_version=1, target=replayed.target, base=base_selection,
        candidate_capacitance_af_per_um2=candidate_value, fit_sha256=fit_digest,
        study_sha256=replayed.study_sha256, qualification_sha256=qualification_digest,
        stabilized_case_ids=[case.case_id for case in evidence.report.cases],
        residual_budget_f=replayed.residual_budget_f, condition_number=replayed.fit.condition_number,
        replay_kpex_version=replayed.kpex_version,
    )
    bundle = output_dir / 'review'
    catalog_name = 'catalog.pb.json'
    report_name = 'overlap-change.pb.json'
    with TemporaryDirectory(prefix='.kpex-candidate-', dir=output_dir.parent) as temp:
        staging = Path(temp) / bundle.name
        staging.mkdir()
        catalog_path = staging / catalog_name
        _stage_catalog(base_catalog_path, report, catalog_path, row_index)
        candidate = load_technology_catalog(catalog_path, scenario_id=_CANDIDATE_ID)
        report.candidate.CopyFrom(candidate.selection.to_proto())
        report.candidate.catalog_path = str(bundle / catalog_name)
        write_message(staging / report_name, report)
        # The replay verifier owns solver evidence reads. Check the named inputs
        # again so their published digests still refer to the evidence used here.
        for path, digest in ((fit_path, fit_digest), (study_path, report.study_sha256),
                             (qualification_path, qualification_digest)):
            if sha256_file(path) != digest:
                raise CalibrationError(f"Evidence '{path}' changed during candidate export")
        output_dir.mkdir()
        try:
            staging.rename(bundle)
        except OSError:
            try:
                output_dir.rmdir()
            except OSError:
                pass
            raise
    return bundle / catalog_name, bundle / report_name


def _accept_roundoff(replayed: Message, saved: Message, fields: Tuple[str, ...], *, scale: float = 0):
    """Align the replay copy within numerical roundoff while preserving field presence."""
    tolerance = _FIT_ROUNDOFF_RELATIVE_TOLERANCE
    for field in fields:
        if replayed.DESCRIPTOR.fields_by_name[field].has_presence and (
                not replayed.HasField(field) or not saved.HasField(field)):
            continue
        replayed_value, saved_value = getattr(replayed, field), getattr(saved, field)
        if (isfinite(saved_value) and isfinite(replayed_value)
                and isclose(replayed_value, saved_value, rel_tol=tolerance, abs_tol=scale * tolerance)):
            setattr(replayed, field, saved_value)


def _matches_replayed_fit(saved: CalibrationOverlapFitReport, fit: CalibrationOverlapFitReport) -> bool:
    # Only arithmetic outputs vary across BLAS builds. Inputs, case/role identity,
    # diagnostics, coverage and presence of every optional result still compare exactly.
    replayed = CalibrationOverlapFitReport()
    replayed.CopyFrom(fit)
    replayed.kpex_version = saved.kpex_version
    replayed_fit = replayed.fit
    cap_scale_f = max(sample.solver_coupling_ab_f for sample in replayed_fit.training_samples)
    edge_scale = max(sample.solver_coupling_ab_f / (2 * (sample.width_um + sample.length_um))
                     for sample in replayed_fit.training_samples)
    _accept_roundoff(replayed_fit, saved.fit, ('area_coupling_f_per_um2', 'condition_number'))
    _accept_roundoff(replayed_fit, saved.fit, ('edge_coupling_f_per_um',), scale=edge_scale)
    _accept_roundoff(replayed_fit, saved.fit, ('constant_offset_f',), scale=cap_scale_f)
    for ours, theirs in ((replayed_fit.training_samples, saved.fit.training_samples),
                         (replayed_fit.validation_samples, saved.fit.validation_samples)):
        for observed, supplied in zip(ours, theirs):
            _accept_roundoff(observed, supplied, ('predicted_coupling_f', 'residual_f'),
                             scale=observed.solver_coupling_ab_f)
    for observed, supplied in zip(replayed.refinement_sensitivity, saved.refinement_sensitivity):
        for level, saved_level in zip(observed.levels, supplied.levels):
            _accept_roundoff(level, saved_level, ('area_coupling_f_per_um2',))
            _accept_roundoff(level, saved_level, ('area_coupling_change_f_per_um2',),
                             scale=fit.fit.area_coupling_f_per_um2)
            _accept_roundoff(level, saved_level, ('max_abs_training_residual_f',), scale=cap_scale_f)
            for sample, saved_sample in zip(level.validation_samples, saved_level.validation_samples):
                _accept_roundoff(sample, saved_sample, ('predicted_coupling_f', 'residual_f', 'residual_change_f'),
                                 scale=sample.solver_coupling_ab_f)
    return replayed == saved


def _stage_catalog(base_path: Path, report: CalibrationOverlapCandidateReport, candidate_path: Path, row_index: int):
    # Check raw bytes against the already resolved source identity before using
    # their references. Resolve the copy below to verify referenced byte hashes.
    raw = base_path.read_bytes()
    if sha256(raw).hexdigest() != report.base.catalog_sha256:
        raise CalibrationError('Base catalog changed during candidate export')
    candidate_path.write_bytes(raw)
    catalog = read_message(candidate_path, TechnologyCatalog())
    if any(item.id == _CANDIDATE_ID for item in catalog.scenarios) or any(
            item.id == _CANDIDATE_ID and item.kind == TechnologyDatasetFile.CAPACITANCE
            for item in catalog.datasets):
        raise CalibrationError(f"Base catalog already defines candidate ID '{_CANDIDATE_ID}'")
    references = (catalog.shared, *(item.file for item in catalog.datasets))
    for reference in references:
        data = read_catalog_component(base_path.parent, reference)
        # Catalog paths always use POSIX separators, including on Windows.
        relative = PurePosixPath(reference.path).as_posix()
        destination = artifact_path(candidate_path.parent, relative, required=False)
        if destination == candidate_path:
            raise CalibrationError('A base catalog component conflicts with the exported catalog path')
        destination.parent.mkdir(exist_ok=True, parents=True)
        if destination.exists():
            if not destination.is_file() or sha256_file(destination) != reference.sha256:
                raise CalibrationError(f"Base component path '{relative}' conflicts in the review catalog")
        else:
            destination.write_bytes(data)
        reference.path = relative

    nominal, = (scenario for scenario in catalog.scenarios if scenario.id == 'nominal')
    source, = (item for item in catalog.datasets if item.kind == TechnologyDatasetFile.CAPACITANCE
               and item.id == nominal.capacitance)
    dataset = read_message(artifact_path(candidate_path.parent, source.file.path), TechnologyDataset())
    dataset.id = _CANDIDATE_ID
    dataset.description = 'Review candidate derived from the nominal capacitance dataset and a replayed overlap fit'
    row = dataset.capacitance.capacitance.overlaps[row_index]
    report.base_capacitance_af_per_um2 = row.capacitance
    row.capacitance = report.candidate_capacitance_af_per_um2
    provenance = dataset.provenance
    fit_source_id = f'overlap-fit-{report.fit_sha256}'
    provenance.sources.add(id=fit_source_id, description='Replayed overlap fit report',
                           uri=f'urn:sha256:{report.fit_sha256}', sha256=report.fit_sha256)
    provenance.assumptions.add(
        id=fit_source_id, description=f'Review value for {row.top_layer_name} over {row.bottom_layer_name}',
        reason='The other rows retain the authored base data revision; this replacement does not establish process qualification',
        source_ids=[fit_source_id],
    )

    relative = f'capacitance/{_CANDIDATE_ID}.pb.json'
    result = candidate_path.parent / relative
    result.parent.mkdir(exist_ok=True)
    write_message(result, dataset)
    reference = catalog.datasets.add(id=dataset.id, kind=TechnologyDatasetFile.CAPACITANCE).file
    reference.path = relative
    reference.sha256 = sha256_file(result)
    scenario = catalog.scenarios.add()
    scenario.CopyFrom(nominal)
    scenario.id = _CANDIDATE_ID
    scenario.capacitance = dataset.id
    scenario.description = 'Review candidate with one overlap area coefficient changed from nominal'
    write_message(candidate_path, catalog, replace=True)
