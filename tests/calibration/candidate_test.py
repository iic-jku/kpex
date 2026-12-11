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

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple
from unittest.mock import patch

from google.protobuf.json_format import MessageToDict
import pytest

from kpex.calibration.overlap_report import fit_qualified_overlap
from kpex.calibration.qualification import qualify_study
from kpex.common.artifacts import read_message, sha256_file, write_message
from kpex.kpex_cli import KpexCLI
from kpex.netlist.spice_rc_netlist import SpiceRCNetlist
from kpex.pdk_config import PDK
from kpex.tech_catalog import load_technology_catalog
from kpex.tech_info import TechInfo
from kpex_protobuf.kpex.calibration.candidate_pb2 import CalibrationOverlapCandidateReport
from kpex_protobuf.kpex.calibration.coefficients_pb2 import LayerProfileBinding
from kpex_protobuf.kpex.calibration.overlap_fit_pb2 import CalibrationOverlapFitReport
from tests.common.calibration_study import make_study, mock_solver, overlap_patterns_and_coupling
from tests.common.cli_runner import run_cli
from tests.common.lvsdb_fixtures import lvsdb_fixture_path
from tests.common.numeric_assertions import approx
from tests.common.pdk_test_config import PDKName, PDKTestConfig
from tests.common.tech_catalog import write_test_catalog


@dataclass(frozen=True)
class OverlapEvidence:
    source: Path
    fit: Path
    study: Path
    qualification: Path

    def export(self, output: Path, fit: Optional[Path] = None) -> Tuple[int, str]:
        return run_cli(KpexCLI().main, [
            'kpex', 'calibrate', 'export-candidate', '--base-catalog', str(self.source),
            '--overlap-fit', str(fit or self.fit), '--study', str(self.study),
            '--qualification', str(self.qualification), '--out-dir', str(output),
        ])


@pytest.fixture(scope='module')
def overlap_evidence(tmp_path_factory: pytest.TempPathFactory) -> OverlapEvidence:
    root = tmp_path_factory.mktemp('overlap_evidence')
    # Use the real layer mapping of the committed extraction layout, with fringe
    # disabled so 16 µm² of overlap gives an independent area-only prediction.
    baseline = TechInfo.from_catalog(PDK.SKY130A.config.tech_catalog_path, None, scenario_id='nominal')
    tables = baseline.tech.process_parasitics.capacitance
    for row in tables.substrates:
        row.perimeter_capacitance = 0
    for rows in (tables.sideoverlaps, tables.sidewalls):
        for row in rows:
            row.capacitance = 0
    catalog_path = root / 'technology/catalog.pb.json'
    write_test_catalog(baseline.tech, catalog_path)
    nominal = TechInfo.from_catalog(str(catalog_path), None)
    specification, matrices = overlap_patterns_and_coupling()
    specification.grid_um = '0.0001'
    target = specification.targets[0].overlap
    target.top.canonical_layer = target.top.process_profile = 'met2'
    target.bottom.canonical_layer = target.bottom.process_profile = 'met1'
    for pattern in specification.patterns:
        pattern.parallel_plates.lower_layer = 'met1'
        pattern.parallel_plates.upper_layer = 'met2'
    with pytest.MonkeyPatch.context() as monkeypatch:
        mock_solver(monkeypatch, matrices, conductor_labels=('g1_B', 'g2_subs', 'g3_A'))
        _, study = make_study(root, nominal, MessageToDict(specification, preserving_proto_field_name=True),
                              fake=True, case_count=len(specification.patterns))
    qualification = qualify_study(study, root / 'qualified').report_path
    fit_path, fit = fit_qualified_overlap(study, qualification, root / 'fit', 1e-17)
    assert fit.fit.status == fit.fit.ACCEPTED, list(fit.fit.diagnostics)
    return OverlapEvidence(catalog_path, fit_path, study, qualification)


@pytest.fixture
def review_bundle(overlap_evidence: OverlapEvidence, tmp_path: Path) -> Path:
    export_root = tmp_path / 'export'
    code, output = overlap_evidence.export(export_root)
    assert code == 0, output
    return export_root / 'review'


def test_overlap_export_proves_the_single_changed_row_and_preserves_nominal(
        overlap_evidence: OverlapEvidence, review_bundle: Path):
    catalog = review_bundle / 'catalog.pb.json'
    report = read_message(review_bundle / 'overlap-change.pb.json', CalibrationOverlapCandidateReport())
    fit = read_message(overlap_evidence.fit, CalibrationOverlapFitReport())
    source = load_technology_catalog(overlap_evidence.source)

    assert report.target == fit.target
    assert report.base_capacitance_af_per_um2 == 147.57
    assert report.candidate_capacitance_af_per_um2 == pytest.approx(100.0)
    assert report.base == source.selection.to_proto()
    assert report.fit_sha256 == sha256_file(overlap_evidence.fit)
    assert report.study_sha256 == sha256_file(overlap_evidence.study)
    assert report.qualification_sha256 == sha256_file(overlap_evidence.qualification)
    assert set(report.stabilized_case_ids) == {'training_1', 'training_2', 'training_3', 'training_4', 'held_out'}
    assert load_technology_catalog(catalog).tech == source.tech
    assert load_technology_catalog(catalog, 'nominal').tech == source.tech
    resolved = load_technology_catalog(catalog, report.candidate.scenario_id)
    assert resolved.selection.to_proto() == report.candidate
    row, = (row for row in resolved.tech.process_parasitics.capacitance.overlaps
            if (row.top_layer_name, row.bottom_layer_name) == ('met2', 'met1'))
    assert row.capacitance == pytest.approx(100.0)
    row.capacitance = 147.57
    assert resolved.tech == source.tech


def test_export_accepts_last_bit_residual_roundoff(overlap_evidence: OverlapEvidence, tmp_path: Path):
    fit = read_message(overlap_evidence.fit, CalibrationOverlapFitReport())
    fit.fit.validation_samples[0].residual_f += 1e-30
    edited = write_message(tmp_path / 'roundoff.pb.json', fit)
    destination = tmp_path / 'export'
    code, output = overlap_evidence.export(destination, edited)
    assert code == 0, output
    report_path = destination / 'review/overlap-change.pb.json'
    assert read_message(report_path, CalibrationOverlapCandidateReport()).fit_sha256 == sha256_file(edited)


def test_replayed_overlap_candidate_reaches_extraction(review_bundle: Path, tmp_path: Path):
    catalog = review_bundle / 'catalog.pb.json'
    report = read_message(review_bundle / 'overlap-change.pb.json', CalibrationOverlapCandidateReport())
    layout = PDKTestConfig(PDKName.SKY130A).gds_path('test_patterns', 'nwell_met1_met2_plates.gds.gz')
    for scenario_id, expected_f in [('nominal', 2.36112e-15), (report.candidate.scenario_id, 1.6e-15)]:
        spice = tmp_path / f'{scenario_id}.spice'
        cli = KpexCLI()
        code, output = run_cli(cli.main, [
            'kpex', 'extract', '--pdk', 'sky130A', '--2.5D', '--mode', 'CC', '--tech-catalog', str(catalog),
            '--corner', scenario_id, '--lvsdb', lvsdb_fixture_path('sky130A', layout),
            '--out-netlist', str(spice), '--out-dir', str(tmp_path / scenario_id),
        ])
        assert code == 0, output
        selection = cli.run_result.to_json()['technology_selection']
        assert selection['scenario_id'] == scenario_id
        scope, = (scope for scope in SpiceRCNetlist.read(str(spice)).scopes if scope.network.nodes())
        vdd = scope.network.find_node('VDD')
        upper = scope.network.find_node('X')
        assert vdd is not None and upper is not None
        coupling = scope.network.branch(vdd, upper)
        assert coupling is not None and coupling.capacitance == approx(expected_f)



def test_export_retry_preserves_existing_bundle(overlap_evidence: OverlapEvidence, review_bundle: Path):
    report_path = review_bundle / 'overlap-change.pb.json'
    digest = sha256_file(report_path)
    code, output = overlap_evidence.export(review_bundle.parent)
    assert code != 0 and 'already exists' in output
    assert sha256_file(report_path) == digest


def test_publication_failure_leaves_no_bundle(overlap_evidence: OverlapEvidence, tmp_path: Path):
    failed_root = tmp_path / 'failed'
    with patch('kpex.calibration.candidate.Path.rename', side_effect=OSError('injected publish error')):
        code, output = overlap_evidence.export(failed_root)
    assert code != 0 and 'injected publish error' in output
    assert not failed_root.exists()


def test_export_reserves_new_path_without_clobbering_a_racing_writer(
        overlap_evidence: OverlapEvidence, tmp_path: Path):
    raced = tmp_path / 'raced'
    mkdir = Path.mkdir

    def reserve_first(path: Path, mode: int = 0o777, parents: bool = False, exist_ok: bool = False):
        if path == raced:
            mkdir(path)
            (path / 'other-export').touch()
        mkdir(path, mode, parents, exist_ok)

    with patch('kpex.calibration.candidate.Path.mkdir', reserve_first):
        code, output = overlap_evidence.export(raced)
    assert code != 0, output
    assert sorted(item.name for item in raced.iterdir()) == ['other-export']


@pytest.mark.parametrize('change', ['coefficient', 'holdout', 'refinement', 'conditioning', 'role'])
def test_report_must_match_the_recomputed_fit(overlap_evidence: OverlapEvidence, tmp_path: Path, change: str):
    fit = read_message(overlap_evidence.fit, CalibrationOverlapFitReport())
    match change:
        case 'coefficient':
            fit.fit.area_coupling_f_per_um2 *= 2
        case 'holdout':
            # Detect editing even below the acceptance budget and without
            # changing the fit's declared status or its fitted coefficient.
            fit.fit.validation_samples[0].residual_f += 1e-20
        case 'refinement':
            fit.refinement_sensitivity[0].levels[0].diagnostic = 'Edited refinement decision'
        case 'conditioning':
            fit.fit.condition_number -= 1
        case 'role':
            fit.fit.training_samples[0].CopyFrom(fit.fit.validation_samples[0])
    edited = write_message(tmp_path / 'edited.pb.json', fit)
    destination = tmp_path / 'unused'
    code, output = overlap_evidence.export(destination, edited)
    assert code != 0 and 'differs from the replayed fit' in output
    assert not destination.exists()


@pytest.mark.parametrize('change,message', [
    ('base', "Case 'held_out' does not match"),
    ('binding', 'top strictly above bottom'),
    ('qualification', 'does not reference the supplied qualification and study digests'),
])
def test_export_checks_source_identity_and_directed_binding(
        overlap_evidence: OverlapEvidence, tmp_path: Path, change: str, message: str):
    fit = read_message(overlap_evidence.fit, CalibrationOverlapFitReport())
    match change:
        case 'base':
            fit.case_technologies['held_out'].selection.datasets.capacitance.sha256 = 'f' * 64
        case 'binding':
            target = fit.target.overlap
            original_top = LayerProfileBinding()
            original_top.CopyFrom(target.top)
            target.top.CopyFrom(target.bottom)
            target.bottom.CopyFrom(original_top)
        case 'qualification':
            fit.qualification_sha256 = 'f' * 64
    edited = write_message(tmp_path / 'edited.pb.json', fit)
    destination = tmp_path / 'unused'
    code, output = overlap_evidence.export(destination, edited)
    assert code != 0 and message in output
    assert not destination.exists()


@pytest.mark.parametrize('kind,diagnostic', [
    ('substrate', 'has no field named "area_capacitance_f_per_um2"'),
    ('overlap', 'requires an accepted overlap fit'),
])
def test_export_rejects_unsupported_or_rejected_fits_before_writing(tmp_path: Path, kind: str, diagnostic: str):
    archives = Path(__file__).resolve().parents[2] / 'examples/calibration'
    fit_path = archives / f'sky130-{kind}/evidence/palace-eight-rectangles/fit-{kind}.pb.json'
    if kind == 'overlap':
        fit = read_message(fit_path, CalibrationOverlapFitReport())
        fit.fit.status = fit.fit.REJECTED
        fit_path = write_message(tmp_path / 'rejected.pb.json', fit)
    output_dir = tmp_path / 'export'
    code, output = run_cli(KpexCLI().main, [
        'kpex', 'calibrate', 'export-candidate', '--base-catalog', str(tmp_path / 'unused-catalog.pb.json'),
        '--overlap-fit', str(fit_path), '--study', str(tmp_path / 'unused-study.pb.json'),
        '--qualification', str(tmp_path / 'unused-qualification.pb.json'), '--out-dir', str(output_dir),
    ])
    assert code != 0 and diagnostic in output
    assert not output_dir.exists()
