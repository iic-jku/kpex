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

import builtins
from copy import deepcopy
import io
import math
from pathlib import Path
from shutil import copytree
from typing import Callable, Dict, List, Optional, Set, Tuple
from unittest.mock import patch

import pytest

from kpex.calibration.candidate import review_base_catalog_sha256
from kpex.calibration.fit_evidence import micrometers, read_verified_qualification
from kpex.calibration.prepared_input import fitted_technology
from kpex.calibration.fringe_report import fit_qualified_fringe
from kpex.calibration.sidewall_report import fit_qualified_sidewall
from kpex.calibration.production_comparison import compare_production
from kpex.calibration.rectangle_report import RectangleFitFamily, fit_qualified_rectangles
from kpex.calibration.qualification import QualificationEvaluation, qualify_study
from kpex.common.artifacts import read_message, sha256_file, write_message
from kpex.kpex_cli import KpexCLI
from kpex.netlist.spice_rc_netlist import SpiceRCNetlist
from kpex.pdk_config import PDK
from kpex.tech_catalog import catalog_file_data, load_technology_catalog
from kpex.tech_diff import compare_catalogs, path_text
from kpex.tech_info import TechInfo
from kpex_protobuf.kpex.calibration.candidate_pb2 import CalibrationCandidateReport
from kpex_protobuf.kpex.calibration.coefficients_pb2 import HALO_NORMALIZED, UNSCALED, LayerProfileBinding
from kpex_protobuf.kpex.calibration.fit_pb2 import CalibrationFitInput
from kpex_protobuf.kpex.calibration.fringe_fit_pb2 import CalibrationFringeFitReport
from kpex_protobuf.kpex.calibration.sidewall_fit_pb2 import CalibrationSidewallFitReport
from kpex_protobuf.kpex.calibration.overlap_fit_pb2 import CalibrationOverlapFitReport
from kpex_protobuf.kpex.calibration.qualification_pb2 import CalibrationQualificationStudy
from kpex_protobuf.kpex.calibration.production_comparison_pb2 import (
    CalibrationProductionComparison, GAP_HOLDOUT, GEOMETRY_HOLDOUT, LENGTH_HOLDOUT, OFFSET_HOLDOUT,
)
from kpex_protobuf.kpex.calibration.solving_pb2 import CalibrationCollection
from kpex_protobuf.kpex.calibration.substrate_fit_pb2 import CalibrationSubstrateFitReport
from kpex_protobuf.kpex.result.capacitance_matrix_pb2 import ElectrostaticBoundaryConditions as Boundary
from kpex_protobuf.kpex.tech.process_parasitics_pb2 import CapacitanceInfo
from kpex_protobuf.kpex.tech.tech_catalog_pb2 import TechnologyCatalog
from kpex_protobuf.kpex.tech.tech_diff_pb2 import TechnologyChange
from kpex_protobuf.kpex.tech.tech_pb2 import ComputedLayerInfo, Technology
from scripts.gen_tech_pb.corner_data import write_bundled_corner_catalog
from tests.common.calibration_fringe import nominal_fringe_evidence, reference_weights
from tests.common.calibration_candidate import (
    RectangleEvidence, export_candidate, make_rectangle_evidence, review_technologies, write_candidate_specification,
)
from tests.common.calibration_study import nominal_sidewall_evidence
from tests.common.cli_runner import run_cli
from tests.common.lvsdb_fixtures import lvsdb_fixture_path
from tests.common.numeric_assertions import approx
from tests.common.pdk_test_config import PDKName, PDKTestConfig
from tests.common.tech_catalog import edit_dataset, read_catalog, write_test_catalog
from tests.rcx25.plate_displacement_review import displacement_review


@pytest.fixture(scope='module')
def overlap_evidence(tmp_path_factory: pytest.TempPathFactory) -> RectangleEvidence:
    return make_rectangle_evidence(tmp_path_factory.mktemp('overlap_evidence'), RectangleFitFamily.OVERLAP,
                                    Path(PDK.SKY130A.config.tech_catalog_path))


@pytest.fixture(scope='module')
def substrate_evidence(tmp_path_factory: pytest.TempPathFactory) -> RectangleEvidence:
    return make_rectangle_evidence(tmp_path_factory.mktemp('substrate_evidence'), RectangleFitFamily.SUBSTRATE,
                                    Path(PDK.SKY130A.config.tech_catalog_path))


@pytest.fixture(scope='module')
def rejected_substrate_evidence(tmp_path_factory: pytest.TempPathFactory) -> RectangleEvidence:
    return make_rectangle_evidence(tmp_path_factory.mktemp('rejected_substrate_evidence'), RectangleFitFamily.SUBSTRATE,
                                    Path(PDK.SKY130A.config.tech_catalog_path), holdout_offset_f=2e-17)


@pytest.fixture(scope='module')
def area_only_overlap_evidence(tmp_path_factory: pytest.TempPathFactory) -> RectangleEvidence:
    root = tmp_path_factory.mktemp('area_only_overlap_evidence')
    # The committed extraction layout has 16 µm² of overlap. Zero the fringe
    # weights only for this check, so the circuit result isolates the area term.
    baseline = TechInfo.from_catalog(PDK.SKY130A.config.tech_catalog_path, None, scenario_id='nominal')
    tables = baseline.tech.process_parasitics.capacitance
    for row in tables.substrates:
        row.perimeter_capacitance = 0
    for rows in (tables.sideoverlaps, tables.sidewalls):
        for row in rows:
            row.capacitance = 0
    catalog_path = root / 'technology/catalog.pb.json'
    write_test_catalog(baseline.tech, catalog_path)
    return make_rectangle_evidence(root, RectangleFitFamily.OVERLAP, catalog_path, track_substrate=False)


@pytest.fixture
def review_bundle(overlap_evidence: RectangleEvidence, tmp_path: Path) -> Path:
    export_root = tmp_path / 'export'
    code, output = overlap_evidence.export(export_root)
    assert code == 0, output
    return export_root / 'review'


def test_overlap_export_proves_the_single_changed_row_and_preserves_nominal(
        overlap_evidence: RectangleEvidence, review_bundle: Path):
    catalog = review_bundle / 'catalog.pb.json'
    report = read_message(review_bundle / 'candidate.pb.json', CalibrationCandidateReport())
    fit = read_message(overlap_evidence.fit, CalibrationOverlapFitReport())
    source = load_technology_catalog(overlap_evidence.source)

    fit_result, = report.fits
    reviewed_row, = fit_result.rows
    assert report.specification_sha256 == sha256_file(review_bundle.parent.with_suffix('.pb.json'))
    assert reviewed_row.target == fit.target
    assert fit_result.decision == fit_result.APPLY_FITTED_COEFFICIENTS
    assert not fit_result.retention_reasons
    assert reviewed_row.base_coefficients.overlap.area_capacitance_af_per_um2 == 147.57
    assert reviewed_row.candidate_coefficients.overlap.area_capacitance_af_per_um2 == pytest.approx(100.0)
    assert report.base == source.selection.to_proto()
    assert fit_result.fit_sha256 == sha256_file(overlap_evidence.fit)
    assert fit_result.study_sha256 == sha256_file(overlap_evidence.study)
    assert fit_result.qualification_sha256 == sha256_file(overlap_evidence.qualification)
    assert set(fit_result.stabilized_case_ids) == {'training_1', 'training_2', 'training_3', 'training_4', 'held_out'}
    assert load_technology_catalog(catalog).tech == source.tech
    assert load_technology_catalog(catalog, 'nominal').tech == source.tech
    resolved = load_technology_catalog(catalog, report.candidate.scenario_id)
    assert resolved.selection.to_proto() == report.candidate
    row, = (row for row in resolved.tech.process_parasitics.capacitance.overlaps
            if (row.top_layer_name, row.bottom_layer_name) == ('met2', 'met1'))
    assert row.capacitance == pytest.approx(100.0)
    row.capacitance = 147.57
    assert resolved.tech == source.tech

    # A reviewer sees the same single data change, and the fit report as its new evidence.
    diff = compare_catalogs(catalog, catalog, 'nominal', report.candidate.scenario_id)
    data = [change for change in diff.changes if change.aspect == TechnologyChange.DATA]
    change, = data
    assert path_text(change.path) == ("datasets[kind='CAPACITANCE'].capacitance.capacitance"
                                      ".overlaps[top_layer_name='met2', bottom_layer_name='met1'].capacitance")
    assert change.before.number_value == 147.57
    assert change.after.number_value == pytest.approx(100.0)
    evidence = f'calibration-fit-{fit_result.fit_sha256}'
    assert {path_text(change.path) for change in diff.changes if change.aspect == TechnologyChange.PROVENANCE} == {
        f"datasets[kind='CAPACITANCE'].provenance.sources[id='{evidence}']",
        f"datasets[kind='CAPACITANCE'].provenance.assumptions[id='{evidence}']",
    }


def test_rectangle_report_preserves_explicit_zero_coefficients(tmp_path: Path):
    report = CalibrationCandidateReport()
    row = report.fits.add().rows.add()
    row.base_coefficients.substrate.area_capacitance_af_per_um2 = 0
    row.base_coefficients.substrate.perimeter_capacitance_af_per_um = 0
    row.candidate_coefficients.CopyFrom(row.base_coefficients)
    row.candidate_coefficients.substrate.ClearField('area_capacitance_af_per_um2')
    path = write_message(tmp_path / 'candidate.pb.json', report)
    restored = read_message(path, CalibrationCandidateReport())
    restored_row = restored.fits[0].rows[0]
    assert restored_row.base_coefficients.substrate.HasField('area_capacitance_af_per_um2')
    assert restored_row.candidate_coefficients.substrate.HasField('perimeter_capacitance_af_per_um')
    assert not restored_row.candidate_coefficients.substrate.HasField('area_capacitance_af_per_um2')


def test_overlap_holdout_compares_all_directed_pairs_in_production(review_bundle: Path):
    report = read_message(review_bundle / 'candidate.pb.json', CalibrationCandidateReport())
    holdout, = report.fits[0].holdout_comparisons
    assert holdout.case.id == 'held_out'
    assert list(holdout.validation_dimensions) == [GEOMETRY_HOLDOUT]
    assert micrometers(holdout.case.dimensions_grid.width, holdout.units) == 3
    assert micrometers(holdout.case.dimensions_grid.length, holdout.units) == 6
    assert holdout.boundary_conditions.outer_boundary == Boundary.OPEN_DOMAIN
    assert micrometers(holdout.domain_margin_grid, holdout.units) == 8
    assert holdout.technology_side_halo_um == 8
    assert holdout.fringe_scale_mode == HALO_NORMALIZED
    assert len(holdout.couplings) == 6

    # The aligned top plate is shielded over its area. Each plate still has
    # substrate fringe along its four edges. Both production scenarios use
    # the nominal perimeter rows, independent of the fitted overlap term.
    pairs = {(item.entry.charge_conductor_id, item.entry.excitation_conductor_id): item
             for item in holdout.couplings}
    for wire, predicted_af in [('A', 26.009 * 18 + 36.253 * 18), ('B', 32.926 * 18)]:
        for direction in [(wire, 'subs'), ('subs', wire)]:
            item = pairs[direction]
            assert item.solver_coupling_f == approx(2e-15)
            assert item.base_coupling_f == approx(predicted_af * 1e-18)
            assert item.candidate_coupling_f == item.base_coupling_f
            assert item.HasField('maximum_refinement_change_f') and item.maximum_refinement_change_f == 0
            assert item.numerical_allowance_f == approx(2e-18)

    # The synthetic reference has a small directed mismatch and a finite
    # perimeter and constant. The accepted area fit maps neither into CC.
    for direction, solver_af in [(('A', 'B'), 2120.0), (('B', 'A'), 2119.9)]:
        item = pairs[direction]
        assert item.solver_coupling_f == approx(solver_af * 1e-18)
        assert item.base_coupling_f == approx(147.57 * 18e-18)
        assert item.candidate_coupling_f == approx(100 * 18e-18)
        assert item.base_residual_f == approx((147.57 * 18 - solver_af) * 1e-18)
        assert item.candidate_residual_f == approx((100 * 18 - solver_af) * 1e-18)
        assert abs(item.candidate_residual_f) > report.fits[0].residual_budget_f
        # Subtracting two ~2 fF references loses about three decimal digits.
        assert item.maximum_refinement_change_f == approx(1.5e-18, rel=1e-12)
        assert item.numerical_allowance_f == approx(2e-18)
        assert not item.below_resolution


def test_comparison_uses_reference_boundary_and_physical_margin(overlap_evidence: RectangleEvidence):
    _, evidence = read_verified_qualification(overlap_evidence.study, overlap_evidence.qualification)
    reference = evidence.references['held_out']
    # At the comparison boundary, give the same solver options a finite exterior
    # and a physical margin distinct from the 8 µm extraction halo.
    evaluation = reference.evaluation
    for matrix in (evaluation.native_matrix, evaluation.measured_matrix):
        matrix.boundary_conditions.outer_boundary = Boundary.GROUND
    reference.run.preparation.domain_margin_grid = 72500
    nominal = TechInfo.from_catalog(str(overlap_evidence.source), None)
    holdout, = compare_production(evidence, nominal, nominal, set())
    assert holdout.boundary_conditions.outer_boundary == Boundary.GROUND
    assert micrometers(holdout.domain_margin_grid, holdout.units) == 7.25
    assert holdout.technology_side_halo_um == 8


def test_review_against_independent_plate_references(review_bundle: Path, tmp_path: Path):
    # The bundle may have moved. Each solver and each catalog must supply its
    # own aligned reference, including when a fit worsens the absolute value.
    moved = review_bundle.rename(tmp_path / 'moved')
    review = displacement_review(moved)
    assert review.count(' | total | ') == 3 * 4 * 3
    assert review.count(' | change | ') == 3 * 3 * 3
    middle = review.split('## Width 3000 nm, displacement 200 nm')[1].split('## Width 6000 nm')[0]
    assert ('| aligned | `A`–`B` | total | 4598.045 | 4595.663 | 3984.390 | -613.655 / -611.273 | miss | '
            '2700.000 | -1898.045 / -1895.663 | miss |') in middle
    assert ('| translated | `A`–`B` | change | -65.203 | -67.031 | 62.568 | +127.771 / +129.599 | miss | '
            '57.309 | +122.513 / +124.340 | miss |') in middle
    # A zero response misses the direction even inside the absolute budget.
    assert '| translated | `A`–`subs` | change | 3.058 | 3.142 | 0.000 | -3.058 / -3.142 | miss |' in middle
    assert '| translated | `B`–`subs` | change | 5.938 | 5.914 | 15.643 | +9.705 / +9.729 | pass |' in middle


def _edit_review_catalog(bundle: Path, report: CalibrationCandidateReport, edit: Callable[[Path], None]):
    # NOTE: a bundle consistent in itself: its report records the selections of the edited catalog
    catalog = bundle / 'catalog.pb.json'
    edit(catalog)
    for selection in (report.base, report.candidate):
        selection.CopyFrom(TechInfo.from_catalog(str(catalog), None, scenario_id=selection.scenario_id)
                           .selection.to_proto())
    report.base.catalog_sha256 = review_base_catalog_sha256(read_message(catalog, TechnologyCatalog()))


@pytest.mark.parametrize('change', ['base', 'candidate', 'catalog of the base', 'capacitances of the base',
                                    'physical stack'])
def test_displacement_review_rejects_a_bundle_of_other_technology(review_bundle: Path, change: str):
    report_path = review_bundle / 'candidate.pb.json'
    report = read_message(report_path, CalibrationCandidateReport())
    if change == 'capacitances of the base':
        # NOTE: of other capacitances than the shipped technology
        _edit_review_catalog(review_bundle, report, lambda catalog: edit_dataset(
            catalog, 'capacitance', lambda dataset: _raise_fitted_overlap(dataset.capacitance.capacitance)))
        message = 'shipped nominal'
    elif change == 'physical stack':
        # NOTE: as an export from a base without it would be
        _edit_review_catalog(review_bundle, report, _without_physical_stack)
        message = 'base scenario of the review has no matching physical stack'
    elif change == 'catalog of the base':
        # NOTE: a stale digest of the base catalog, whose resolved technology the review still has (#1069)
        report.base.catalog_sha256 = '0' * 64
        message = 'recorded base catalog'
    else:
        getattr(report, change).resolved_technology_sha256 = 'f' * 64
        message = f'recorded {change} selection'
    write_message(report_path, report, replace=True)
    with pytest.raises(ValueError, match=message):
        displacement_review(review_bundle)


def test_export_accepts_last_bit_residual_roundoff(overlap_evidence: RectangleEvidence, tmp_path: Path):
    fit = read_message(overlap_evidence.fit, CalibrationOverlapFitReport())
    fit.fit.validation_samples[0].residual_f += 1e-30
    edited = write_message(tmp_path / 'roundoff.pb.json', fit)
    destination = tmp_path / 'export'
    code, output = overlap_evidence.export(destination, edited)
    assert code == 0, output
    report_path = destination / 'review/candidate.pb.json'
    assert read_message(report_path, CalibrationCandidateReport()).fits[0].fit_sha256 == sha256_file(edited)


def test_replayed_overlap_candidate_reaches_extraction(area_only_overlap_evidence: RectangleEvidence, tmp_path: Path):
    destination = tmp_path / 'export'
    code, output = area_only_overlap_evidence.export(destination)
    assert code == 0, output
    review_bundle = destination / 'review'
    catalog = review_bundle / 'catalog.pb.json'
    report = read_message(review_bundle / 'candidate.pb.json', CalibrationCandidateReport())
    # The top plate is fully shielded with zero perimeter coefficient.
    holdout, = report.fits[0].holdout_comparisons
    upper_substrate, = (item for item in holdout.couplings
                        if (item.entry.charge_conductor_id, item.entry.excitation_conductor_id) == ('B', 'subs'))
    assert upper_substrate.HasField('candidate_coupling_f') and upper_substrate.candidate_coupling_f == 0
    # Its solver value is available even though neither substrate direction
    # was tracked during this overlap-only qualification.
    assert upper_substrate.solver_coupling_f == approx(2e-15)
    assert not upper_substrate.HasField('maximum_refinement_change_f')
    assert not upper_substrate.HasField('numerical_allowance_f')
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



def test_export_retry_preserves_existing_bundle(overlap_evidence: RectangleEvidence, review_bundle: Path):
    report_path = review_bundle / 'candidate.pb.json'
    digest = sha256_file(report_path)
    code, output = overlap_evidence.export(review_bundle.parent)
    assert code != 0 and 'already exists' in output
    assert sha256_file(report_path) == digest


def test_extraction_failure_leaves_no_partial_comparison(overlap_evidence: RectangleEvidence, tmp_path: Path):
    destination = tmp_path / 'export'
    with patch('kpex.calibration.production_comparison.RCX25Extractor.extract',
               side_effect=RuntimeError('extraction failed')):
        code, output = overlap_evidence.export(destination)
    assert code != 0 and 'held_out' in output and 'extraction failed' in output
    assert not destination.exists()


def test_publication_failure_leaves_no_bundle(overlap_evidence: RectangleEvidence, tmp_path: Path):
    failed_root = tmp_path / 'failed'
    with patch('kpex.calibration.candidate.Path.rename', side_effect=OSError('injected publish error')):
        code, output = overlap_evidence.export(failed_root)
    assert code != 0 and 'injected publish error' in output
    assert not failed_root.exists()


def test_export_reserves_new_path_without_clobbering_a_racing_writer(
        overlap_evidence: RectangleEvidence, tmp_path: Path):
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
def test_report_must_match_the_recomputed_fit(overlap_evidence: RectangleEvidence, tmp_path: Path, change: str):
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
    ('base', 'differs from the replayed fit'),
    ('binding', 'differs from the replayed fit'),
    ('qualification', 'does not reference the supplied qualification and study digests'),
])
def test_export_checks_source_identity_and_directed_binding(
        overlap_evidence: RectangleEvidence, tmp_path: Path, change: str, message: str):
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


def _raise_fitted_overlap(capacitance: CapacitanceInfo):
    row, = (r for r in capacitance.overlaps if (r.top_layer_name, r.bottom_layer_name) == ('met2', 'met1'))
    row.capacitance += 1


def _fitted_overlap_coefficient(tech: Technology):
    _raise_fitted_overlap(tech.process_parasitics.capacitance)


def _metal_thickness(tech: Technology):
    next(layer for layer in tech.process_stack.layers if layer.name == 'met1').metal_layer.thickness += 0.001


def _permittivity(tech: Technology):
    next(layer for layer in tech.process_stack.layers
         if layer.HasField('simple_dielectric_layer')).simple_dielectric_layer.dielectric_k += 0.1


def _layer_mapping(tech: Technology):
    # met2 drawn on another datatype, as are the LVS computed layers on its GDS pair, which name it
    drawn = next(layer for layer in tech.layers if layer.name == 'met2').drw_gds_pair
    pair = drawn.layer, drawn.datatype
    for info in (*tech.layers, *(computed.layer_info for computed in tech.lvs_computed_layers)):
        if (info.drw_gds_pair.layer, info.drw_gds_pair.datatype) == pair:
            info.drw_gds_pair.datatype = 99


def _plate_layer_mapping(tech: Technology):
    # met2_con on a GDS pair of its own, without a layer of the process stack: like the pin layers of the PDKs,
    # but a plate, which the fitted technology keeps (#1074)
    plate = next(layer for layer in tech.lvs_computed_layers if layer.layer_info.name == 'met2_con')
    plate.layer_info.drw_gds_pair.datatype = 99
    plate.process_layer_name = ''


def _mapped_pin_layer(tech: Technology):
    # a pin layer with a layer of the process stack, which the coefficient bindings read, unlike the pin layers
    # of the PDKs (#1074)
    pin = deepcopy(next(layer for layer in tech.lvs_computed_layers if layer.kind == ComputedLayerInfo.Kind.KIND_PIN))
    pin.layer_info.name = 'met1_mapped_pin'
    pin.layer_info.drw_gds_pair.CopyFrom(next(layer for layer in tech.layers if layer.name == 'met1').drw_gds_pair)
    pin.process_layer_name = 'met1'
    tech.lvs_computed_layers.append(pin)


def _side_halo(tech: Technology):
    tech.process_parasitics.side_halo += 1


def _device_model(tech: Technology):
    # e.g. the schematic models of a device class, or as here, its VACASK netlists
    mapping = tech.device_models.device_model_mappings[0]
    mapping.vacask_declares_m = not mapping.vacask_declares_m


def _resistance(tech: Technology):
    tech.process_parasitics.resistance.layers[0].resistance += 1


def _substrate_pin_layer(tech: Technology):
    # a pin layer among the substrate's LVS layers, as a deck has that makes ports of the pins of the p-wells (#1074)
    pin = deepcopy(next(layer for layer in tech.lvs_computed_layers if layer.kind == ComputedLayerInfo.Kind.KIND_PIN))
    pin.layer_info.name = 'substrate_pin_con'
    pin.layer_info.drw_gds_pair.layer = 1000  # NOTE: no layer of the PDK has it
    tech.lvs_computed_layers.append(pin)
    tech.substrate.lvs_layer_names.append(pin.layer_info.name)


def _without_physical_stack(catalog_path: Path):
    # NOTE: a scenario may name the nominal process stack for the identities of its layers alone,
    #       which the preparation of calibration cases rejects
    catalog = read_catalog(catalog_path)
    for scenario in catalog.scenarios:
        scenario.physical_stack_matches = False
    catalog_path.write_bytes(catalog_file_data(catalog))


def _export_from_changed_base(evidence: RectangleEvidence, change: Callable[[Technology], None],
                              tmp_path: Path) -> Tuple[int, str, Path, Path]:
    tech = load_technology_catalog(evidence.source).tech
    change(tech)
    catalog = tmp_path / 'technology/catalog.pb.json'
    write_test_catalog(tech, catalog)
    destination = tmp_path / 'export'
    code, output = evidence.export(destination, base=catalog)
    return code, output, catalog, destination


@pytest.mark.parametrize('change', [_fitted_overlap_coefficient, _metal_thickness, _permittivity, _layer_mapping,
                                    _plate_layer_mapping, _side_halo],
                         ids=['fitted coefficient', 'thickness', 'permittivity', 'layer mapping', 'plate layer mapping',
                              'side halo'])
def test_export_rejects_a_base_of_other_data_than_the_fit(overlap_evidence: RectangleEvidence, tmp_path: Path,
                                                          change: Callable[[Technology], None]):
    code, output, _, destination = _export_from_changed_base(overlap_evidence, change, tmp_path)
    assert code != 0 and 'does not match the base nominal technology' in output
    assert not destination.exists()


def test_fitted_technology_leaves_out_only_pin_and_label_layers_without_a_process_layer():
    # NOTE: the coefficient bindings read every LVS computed layer with a layer of the process stack, so a pin layer
    #       with one stays, as does a regular layer without one (#1074)
    tech = load_technology_catalog(Path(PDK.SKY130A.config.tech_catalog_path)).tech
    _mapped_pin_layer(tech)
    _substrate_pin_layer(tech)
    fitted = fitted_technology(tech)
    kept = {layer.layer_info.name for layer in fitted.lvs_computed_layers}
    left_out = {layer.layer_info.name: (layer.kind, bool(layer.process_layer_name))
                for layer in tech.lvs_computed_layers if layer.layer_info.name not in kept}
    assert set(left_out.values()) == {(ComputedLayerInfo.Kind.KIND_PIN, False),
                                      (ComputedLayerInfo.Kind.KIND_LABEL, False)}
    assert 'met1_mapped_pin' in kept
    assert any(layer.kind == ComputedLayerInfo.Kind.KIND_REGULAR and not layer.process_layer_name
               for layer in fitted.lvs_computed_layers)
    assert 'substrate_pin_con' in left_out
    assert list(fitted.substrate.lvs_layer_names) == [name for name in tech.substrate.lvs_layer_names
                                                      if name not in left_out]
    assert fitted.substrate.lvs_layer_names


def test_export_rejects_a_base_without_matching_physical_stack(overlap_evidence: RectangleEvidence, tmp_path: Path):
    code, output, catalog, _ = _export_from_changed_base(overlap_evidence, lambda tech: None, tmp_path)
    assert code == 0, output
    _without_physical_stack(catalog)
    destination = tmp_path / 'without-stack'
    code, output = overlap_evidence.export(destination, base=catalog)
    assert code != 0 and "Base scenario 'nominal' has no matching physical stack" in output
    assert not destination.exists()


def test_export_rejects_a_base_catalog_its_review_cannot_reproduce(overlap_evidence: RectangleEvidence,
                                                                   tmp_path: Path):
    # NOTE: the same catalog with Windows line ends, as an editor may save it: its review catalog, written anew,
    #       couldn't reproduce the digest of the base catalog, whose identity the review keeps (#1069)
    catalog = tmp_path / 'technology/catalog.pb.json'
    write_test_catalog(load_technology_catalog(overlap_evidence.source).tech, catalog)
    catalog.write_bytes(catalog.read_bytes().replace(b'\n', b'\r\n'))
    destination = tmp_path / 'export'
    code, output = overlap_evidence.export(destination, base=catalog)
    assert code != 0 and 'not in the JSON that kpex writes technology catalogs in' in output
    assert not destination.exists()


def _windows_text_writes(real_open: Callable) -> Callable:
    def open_with_windows_newlines(file, mode: str = 'r', buffering: int = -1, encoding: Optional[str] = None,
                                   errors: Optional[str] = None, newline: Optional[str] = None, closefd: bool = True,
                                   opener: Optional[Callable] = None):
        # NOTE: without a newline argument, text written on Windows has os.linesep, '\r\n', for each '\n'
        if 'b' not in mode and newline is None and set(mode) & set('wax+'):
            newline = '\r\n'
        return real_open(file, mode, buffering, encoding, errors, newline, closefd, opener)
    return open_with_windows_newlines


def _written_files(directory: Path) -> Dict[str, bytes]:
    return {path.relative_to(directory).as_posix(): path.read_bytes()
            for path in sorted(directory.rglob('*')) if path.is_file()}


@pytest.mark.parametrize('pdk', list(PDK))
def test_bundled_catalog_is_a_base_on_every_platform(pdk: PDK, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # NOTE: a catalog written as text has '\r\n' line ends on Windows: CI's Windows unit jobs generated such
    #       bundled catalogs, which the export rejected as base, as their review catalogs can't reproduce their
    #       digests (#1069). Text writes of Windows are emulated, so that this fails on every platform
    technology = TechInfo.parse_tech_def(pdk.config.tech_pb_json_path)
    write_bundled_corner_catalog(technology, tmp_path / 'native/catalog.pb.json')
    windows_open = _windows_text_writes(io.open)
    monkeypatch.setattr(io, 'open', windows_open)
    monkeypatch.setattr(builtins, 'open', windows_open)
    write_bundled_corner_catalog(technology, tmp_path / 'windows/catalog.pb.json')
    monkeypatch.undo()
    files = _written_files(tmp_path / 'windows')
    assert files == _written_files(tmp_path / 'native')
    catalog = tmp_path / 'windows/catalog.pb.json'
    assert review_base_catalog_sha256(read_catalog(catalog)) == sha256_file(catalog)


@pytest.mark.parametrize('change', [_device_model, _resistance, _substrate_pin_layer],
                         ids=['device model', 'resistance', 'substrate pin layer'])
def test_export_accepts_a_base_changed_in_data_no_fit_depends_on(overlap_evidence: RectangleEvidence, tmp_path: Path,
                                                                 change: Callable[[Technology], None]):
    # NOTE: the fits recorded another technology selection, but no calibration pattern has devices, resistances
    #       or pins. The review is one of this base, whose identity also its displacement comparison keeps (#1069).
    code, output, catalog, destination = _export_from_changed_base(overlap_evidence, change, tmp_path)
    assert code == 0, output
    report, base, _ = review_technologies(destination / 'review')
    selection = load_technology_catalog(catalog).selection
    assert report.base.catalog_sha256 == selection.catalog_sha256
    assert base.selection.resolved_technology_sha256 == selection.resolved_technology_sha256
    if change is _device_model:
        assert f'Nominal technology `{selection.resolved_technology_sha256}`' in displacement_review(
            destination / 'review')


@pytest.mark.parametrize('fixture,applied', [('substrate_evidence', True), ('rejected_substrate_evidence', False)])
def test_substrate_export_records_and_applies_only_the_replayed_decision(
        request: pytest.FixtureRequest, tmp_path: Path, fixture: str, applied: bool):
    evidence = request.getfixturevalue(fixture)
    destination = tmp_path / 'export'
    code, output = evidence.export(destination)
    assert code == 0, output
    bundle = destination / 'review'
    report = read_message(bundle / 'candidate.pb.json', CalibrationCandidateReport())
    fit = read_message(evidence.fit, CalibrationSubstrateFitReport())
    source = load_technology_catalog(evidence.source)
    candidate = load_technology_catalog(bundle / 'catalog.pb.json', report.candidate.scenario_id)
    row, = (row for row in candidate.tech.process_parasitics.capacitance.substrates if row.layer_name == 'met1')
    fit_result, = report.fits
    reviewed_row, = fit_result.rows
    values = reviewed_row.candidate_coefficients.substrate

    holdout, = report.fits[0].holdout_comparisons
    assert holdout.case.id == 'held_out'
    assert len(holdout.couplings) == 2
    assert holdout.fringe_scale_mode == (HALO_NORMALIZED if applied else UNSCALED)
    # The unscaled study integrates the substrate fringe only out to the 8 µm halo.
    fraction = 1.0 if applied else 2 / math.pi * math.atan(0.02 * 26.009 * 8)
    for item in holdout.couplings:
        assert {item.entry.charge_conductor_id, item.entry.excitation_conductor_id} == {'A', 'subs'}
        assert item.base_coupling_f == approx((26.009 * 18 + 36.253 * 18 * fraction) * 1e-18)
        expected = (100 * 18 + 20 * 18) * 1e-18 if applied else item.base_coupling_f
        assert item.candidate_coupling_f == approx(expected)
        # Subtracting two ~2 fF references loses about three decimal digits.
        assert item.maximum_refinement_change_f == approx(1.5e-18, rel=1e-12)
        # Native excitation rows contain explicit substrate coupling. The
        # wire diagonal includes exterior charge and would give 9 fF.
        reference_af = 2120.0 if applied else 2140.0
        if item.entry.charge_conductor_id == 'subs':
            reference_af -= 0.1
        assert item.solver_coupling_f == approx(reference_af * 1e-18)
        assert item.candidate_residual_f == item.candidate_coupling_f - item.solver_coupling_f

    assert reviewed_row.target == fit.target
    assert report.candidate == candidate.selection.to_proto()
    assert report.base == source.selection.to_proto()
    assert fit_result.fit_sha256 == sha256_file(evidence.fit)
    assert reviewed_row.base_coefficients.substrate.area_capacitance_af_per_um2 == 26.009
    assert reviewed_row.base_coefficients.substrate.perimeter_capacitance_af_per_um == 36.253
    assert values.area_capacitance_af_per_um2 == row.area_capacitance
    assert values.perimeter_capacitance_af_per_um == row.perimeter_capacitance
    if applied:
        assert fit_result.decision == fit_result.APPLY_FITTED_COEFFICIENTS
        assert not fit_result.retention_reasons
        assert row.area_capacitance == pytest.approx(100.0)
        assert row.perimeter_capacitance == pytest.approx(20.0)
        row.area_capacitance = 26.009
        row.perimeter_capacitance = 36.253
    else:
        assert fit_result.decision == fit_result.RETAIN_BASE_COEFFICIENTS
        assert fit_result.retention_reasons == fit.fit.diagnostics
        assert any('residual budget' in reason for reason in fit_result.retention_reasons)
        assert reviewed_row.base_coefficients == reviewed_row.candidate_coefficients
        assert candidate.selection.capacitance == source.selection.capacitance
    assert candidate.tech == source.tech
    assert load_technology_catalog(bundle / 'catalog.pb.json').tech == source.tech


def test_overlap_export_retains_nominal_after_a_replayed_fit_rejection(
        overlap_evidence: RectangleEvidence, tmp_path: Path):
    # This budget still passes the reference fit. The mesh-medium refit
    # introduces a holdout error that exceeds the tighter budget.
    fit_path, fit = fit_qualified_rectangles(overlap_evidence.study, overlap_evidence.qualification,
                                             tmp_path / 'rejected-fit', 5e-19, RectangleFitFamily.OVERLAP)
    assert fit.fit.status == fit.fit.REJECTED
    destination = tmp_path / 'export'
    code, output = overlap_evidence.export(destination, fit=fit_path)
    assert code == 0, output
    report = read_message(destination / 'review/candidate.pb.json', CalibrationCandidateReport())
    fit_result, = report.fits
    reviewed_row, = fit_result.rows
    assert fit_result.decision == fit_result.RETAIN_BASE_COEFFICIENTS
    assert fit_result.retention_reasons == fit.fit.diagnostics
    assert reviewed_row.candidate_coefficients == reviewed_row.base_coefficients
    assert report.candidate.datasets.capacitance == report.base.datasets.capacitance


@pytest.mark.parametrize('edit', ['decision', 'diagnostic', 'constant', 'response', 'refinement'])
def test_forged_substrate_rejection_cannot_publish(rejected_substrate_evidence: RectangleEvidence,
                                                   tmp_path: Path, edit: str):
    fit = read_message(rejected_substrate_evidence.fit, CalibrationSubstrateFitReport())
    match edit:
        case 'decision':
            fit.fit.status = fit.fit.ACCEPTED
        case 'diagnostic':
            fit.fit.diagnostics[0] = 'Forged reason'
        case 'constant':
            fit.fit.constant_offset_f *= -1
        case 'response':
            fit.fit.perimeter_capacitance_response_f_per_um *= 2
        case 'refinement':
            fit.refinement_sensitivity[0].levels[0].perimeter_capacitance_change_f_per_um += 2e-17
    edited = write_message(tmp_path / 'edited.pb.json', fit)
    destination = tmp_path / 'export'
    code, output = rejected_substrate_evidence.export(destination, fit=edited)
    assert code != 0 and "Substrate fit report for target 'substrate' differs from the replayed fit" in output
    assert not destination.exists()


def test_export_cannot_publish_a_fit_without_stabilized_cases(
        substrate_evidence: RectangleEvidence, tmp_path: Path):
    # Reuse the solver artifacts while isolating the modified study from the
    # module fixture. Requalifying it proves that the missing axis is genuine.
    copied = copytree(substrate_evidence.study.parent, tmp_path / 'evidence')
    altered_study = copied / substrate_evidence.study.name
    study = read_message(altered_study, CalibrationQualificationStudy())
    for case in study.cases:
        del case.refinements[-1]
    write_message(altered_study, study, replace=True)
    qualification = qualify_study(altered_study, tmp_path / 'qualified').report_path
    fit = read_message(substrate_evidence.fit, CalibrationSubstrateFitReport())
    fit.study_sha256 = sha256_file(altered_study)
    fit.qualification_sha256 = sha256_file(qualification)
    edited_fit = write_message(tmp_path / 'edited.pb.json', fit)
    evidence = RectangleEvidence(substrate_evidence.source, edited_fit, altered_study, qualification,
                                 RectangleFitFamily.SUBSTRATE)
    destination = tmp_path / 'export'
    code, output = evidence.export(destination)
    assert code != 0 and 'requires stabilized qualification' in output
    assert not destination.exists()


@pytest.mark.parametrize('fits, message', [
    ((), 'at least one fit input'),
    ((CalibrationFitInput(),), 'requires one overlap, substrate, sidewall or fringe'),
    ((CalibrationFitInput(overlap_fit_path='fit.pb.json'),), 'requires fit, study and qualification paths'),
    ((CalibrationFitInput(overlap_fit_path='fit.pb.json', study_path='study.pb.json',
                                   qualification_path='invalid\x00name'),), 'without NULs'),
])
def test_export_requires_complete_specification(tmp_path: Path, fits: Tuple[CalibrationFitInput, ...],
                                                message: str):
    output_dir = tmp_path / 'export'
    specification = write_candidate_specification(output_dir, *fits)
    code, output = export_candidate(specification, tmp_path / 'unused-catalog.pb.json', output_dir)
    assert code != 0 and message in output
    if fits:
        assert 'Candidate fit input 1' in output
    assert not output_dir.exists()


def test_missing_report_identifies_the_input_before_targets_are_known(
        overlap_evidence: RectangleEvidence, tmp_path: Path):
    destination = tmp_path / 'export'
    missing = overlap_evidence.entry(tmp_path, tmp_path / 'missing.pb.json')
    specification = write_candidate_specification(destination, overlap_evidence.entry(tmp_path), missing)
    code, output = export_candidate(specification, overlap_evidence.source, destination)
    assert code != 0 and 'Cannot hash artifact' in output
    assert "Candidate fit input 2 ('missing.pb.json')" in output
    assert not destination.exists()


@pytest.mark.parametrize('fixture', ['substrate_evidence', 'rejected_substrate_evidence'])
def test_combined_export_compares_holdouts_against_the_assembled_catalog(
        request: pytest.FixtureRequest, overlap_evidence: RectangleEvidence, tmp_path: Path, fixture: str):
    substrate = request.getfixturevalue(fixture)
    destination = tmp_path / 'export'
    # The overlap holdout contains both kinds of coupling. Its plate-to-
    # substrate prediction must see a substrate decision listed after it.
    entries = [evidence.entry(tmp_path) for evidence in (overlap_evidence, substrate)]
    specification = write_candidate_specification(destination, *entries)
    code, output = export_candidate(specification, overlap_evidence.source, destination)
    assert code == 0, output
    bundle = destination / 'review'
    report = read_message(bundle / 'candidate.pb.json', CalibrationCandidateReport())
    overlap_result, substrate_result = report.fits
    assert [item.input for item in report.fits] == entries
    assert [item.fit_sha256 for item in report.fits] == [sha256_file(e.fit) for e in (overlap_evidence, substrate)]
    assert overlap_result.decision == overlap_result.APPLY_FITTED_COEFFICIENTS
    accepted = fixture == 'substrate_evidence'
    assert substrate_result.decision == (substrate_result.APPLY_FITTED_COEFFICIENTS if accepted
                                         else substrate_result.RETAIN_BASE_COEFFICIENTS)
    assert bool(substrate_result.retention_reasons) == (not accepted)
    substrate_row, = substrate_result.rows
    holdout, = overlap_result.holdout_comparisons
    pairs = {(item.entry.charge_conductor_id, item.entry.excitation_conductor_id): item
             for item in holdout.couplings}
    assert pairs['A', 'B'].base_coupling_f == approx(147.57 * 18e-18)
    assert pairs['A', 'B'].candidate_coupling_f == approx(100 * 18e-18)
    nominal_substrate_f = (26.009 + 36.253) * 18e-18
    final_substrate_f = (100 + 20) * 18e-18 if accepted else nominal_substrate_f
    assert pairs['A', 'subs'].base_coupling_f == approx(nominal_substrate_f)
    assert pairs['A', 'subs'].candidate_coupling_f == approx(final_substrate_f)

    catalog = bundle / 'catalog.pb.json'
    nominal = load_technology_catalog(overlap_evidence.source)
    assert load_technology_catalog(catalog).tech == nominal.tech
    resolved = load_technology_catalog(catalog, 'calibration-candidate')
    assert resolved.selection.to_proto() == report.candidate
    provenance_sources = report.candidate.datasets.capacitance.provenance.sources
    fit_sources = [source.sha256 for source in provenance_sources if source.id.startswith('calibration-fit-')]
    assert fit_sources == [overlap_result.fit_sha256, substrate_result.fit_sha256][:2 if accepted else 1]
    tables = resolved.tech.process_parasitics.capacitance
    overlap, = (r for r in tables.overlaps if (r.top_layer_name, r.bottom_layer_name) == ('met2', 'met1'))
    wire, = (r for r in tables.substrates if r.layer_name == 'met1')
    assert overlap.capacitance == pytest.approx(100)
    assert wire.area_capacitance == pytest.approx(100 if accepted else 26.009)
    assert wire.perimeter_capacitance == pytest.approx(20 if accepted else 36.253)
    if not accepted:
        assert substrate_row.base_coefficients == substrate_row.candidate_coefficients
    overlap.capacitance = 147.57
    wire.area_capacitance, wire.perimeter_capacitance = 26.009, 36.253
    assert resolved.tech == nominal.tech


def test_retention_and_assignment_cannot_claim_the_same_canonical_row(
        overlap_evidence: RectangleEvidence, tmp_path: Path):
    retained, fit = fit_qualified_rectangles(overlap_evidence.study, overlap_evidence.qualification,
                                             tmp_path / 'rejected-fit', 5e-19, RectangleFitFamily.OVERLAP)
    assert fit.fit.status == fit.fit.REJECTED
    destination = tmp_path / 'export'
    specification = write_candidate_specification(destination, overlap_evidence.entry(tmp_path),
                                         overlap_evidence.entry(tmp_path, retained))
    code, output = export_candidate(specification, overlap_evidence.source, destination)
    assert code != 0 and 'assign the same canonical capacitance row' in output
    assert not destination.exists()


def test_a_mismatched_second_fit_aborts_the_whole_export(
        overlap_evidence: RectangleEvidence, area_only_overlap_evidence: RectangleEvidence, tmp_path: Path):
    destination = tmp_path / 'export'
    specification = write_candidate_specification(destination, overlap_evidence.entry(tmp_path),
                                         area_only_overlap_evidence.entry(tmp_path))
    code, output = export_candidate(specification, overlap_evidence.source, destination)
    assert code != 0 and 'does not match the base nominal' in output
    assert 'Candidate fit input 2' in output
    assert not destination.exists()


@pytest.mark.parametrize('edited', ['specification', 'collection artifact', 'fit report'])
def test_export_rechecks_specification_and_evidence_after_extraction(
        overlap_evidence: RectangleEvidence, tmp_path: Path, edited: str):
    evidence = overlap_evidence
    if edited != 'specification':
        source = evidence.study.parent
        copied = copytree(source, tmp_path / 'evidence')
        evidence = RectangleEvidence(evidence.source, copied / evidence.fit.relative_to(source),
                                     copied / evidence.study.relative_to(source),
                                     copied / evidence.qualification.relative_to(source), evidence.family)
    destination = tmp_path / 'export'
    specification = write_candidate_specification(destination, evidence.entry(tmp_path))
    # The candidate rechecks transitive artifacts before the final pass
    # over each fit's own digests. Both failures should name the input.
    changed = evidence.fit if edited == 'fit report' else specification
    if edited == 'collection artifact':
        study = read_message(evidence.study, CalibrationQualificationStudy())
        collection = evidence.study.parent / study.collections[0].collection.path
        saved = read_message(collection, CalibrationCollection())
        changed = collection.parent / saved.run_manifest.path

    def change_after_extraction(evaluation: QualificationEvaluation, base: TechInfo, candidate: TechInfo,
                                additional_validation_case_ids: Set[str]
                                ) -> List[CalibrationProductionComparison]:
        comparisons = compare_production(evaluation, base, candidate, additional_validation_case_ids)
        with changed.open('ab') as stream:
            stream.write(b'\n')
        return comparisons

    with patch('kpex.calibration.candidate.compare_production', side_effect=change_after_extraction):
        code, output = export_candidate(specification, evidence.source, destination)
    assert code != 0 and 'changed' in output
    assert str(changed.name) in output or edited == 'specification'
    if edited != 'specification':
        assert 'Candidate fit input 1' in output and "target 'overlap'" in output
    else:
        assert 'Candidate fit input' not in output
    assert not destination.exists()


LengthStudies = Tuple[Tuple[Path, Path], Tuple[Path, Path]]
LengthEntries = Tuple[CalibrationFitInput, CalibrationFitInput]


@pytest.fixture(scope='module')
def length_studies(tmp_path_factory: pytest.TempPathFactory) -> LengthStudies:
    # One independent 5 aF length error per family. Reuse the qualified
    # matrices on either side of the residual budget without preparing twice.
    sidewall = nominal_sidewall_evidence(tmp_path_factory.mktemp('wire-evidence'), held_out_length_error_f=5e-18)
    fringe = nominal_fringe_evidence(tmp_path_factory.mktemp('fringe-evidence'), held_out_length_error_f=5e-18)
    return sidewall, fringe


def _length_entries(studies: LengthStudies, root: Path,
                    budget_f: float = 1e-17) -> LengthEntries:
    sidewall, fringe = studies
    wire_path, _ = fit_qualified_sidewall(*sidewall, root / 'wires', budget_f, ('1.2',))
    fringe_path, _ = fit_qualified_fringe(*fringe, root / 'fringe', budget_f, ('0.8',))
    return (CalibrationFitInput(study_path=str(sidewall[0]), qualification_path=str(sidewall[1]),
                                         sidewall_fit_path=str(wire_path)),
            CalibrationFitInput(study_path=str(fringe[0]), qualification_path=str(fringe[1]),
                                         fringe_fit_path=str(fringe_path)))


@pytest.fixture(scope='module')
def accepted_length_entries(length_studies: LengthStudies, tmp_path_factory: pytest.TempPathFactory) -> LengthEntries:
    return _length_entries(length_studies, tmp_path_factory.mktemp('length-fits'))


@pytest.fixture(scope='module')
def rejected_length_entries(length_studies: LengthStudies, tmp_path_factory: pytest.TempPathFactory) -> LengthEntries:
    return _length_entries(length_studies, tmp_path_factory.mktemp('rejected-length-fits'), 1e-18)


def test_export_preserves_recorded_substrate_sidewall_and_fringe_coefficients(
        substrate_evidence: RectangleEvidence, accepted_length_entries: LengthEntries, tmp_path: Path):
    # A few ULPs survive the table conversion. Check the exact values used
    # for the rows, including the signed offset and the two ordered directions.
    wire, fringe = deepcopy(accepted_length_entries)
    substrate = read_message(substrate_evidence.fit, CalibrationSubstrateFitReport())
    sidewall = read_message(Path(wire.sidewall_fit_path), CalibrationSidewallFitReport())
    directional = read_message(Path(fringe.fringe_fit_path), CalibrationFringeFitReport())

    def recorded(value: float) -> float:
        return math.nextafter(value, math.inf, steps=4)

    substrate.fit.area_capacitance_f_per_um2 = recorded(substrate.fit.area_capacitance_f_per_um2)
    substrate.fit.perimeter_capacitance_f_per_um = recorded(substrate.fit.perimeter_capacitance_f_per_um)
    sidewall.fit.coefficient_f = recorded(sidewall.fit.coefficient_f)
    sidewall.fit.separation_offset_um = recorded(sidewall.fit.separation_offset_um)
    fit = directional.fit
    fit.edge_to_receiver_coefficient_f_per_um = recorded(fit.edge_to_receiver_coefficient_f_per_um)
    fit.receiver_to_edge_coefficient_f_per_um = recorded(fit.receiver_to_edge_coefficient_f_per_um)
    fit.condition_number = recorded(fit.condition_number)
    plate = substrate_evidence.entry(tmp_path, write_message(tmp_path / 'plate.pb.json', substrate))
    wire.sidewall_fit_path = str(write_message(tmp_path / 'wire.pb.json', sidewall))
    fringe.fringe_fit_path = str(write_message(tmp_path / 'fringe.pb.json', directional))
    output = tmp_path / 'export'
    specification = write_candidate_specification(output, plate, wire, fringe)
    code, message = export_candidate(specification, substrate_evidence.source, output)
    assert code == 0, message
    report = read_message(output / 'review/candidate.pb.json', CalibrationCandidateReport())
    plate_review, wire_review, fringe_review = report.fits
    plate_row = plate_review.rows[0].candidate_coefficients.substrate
    assert plate_row.area_capacitance_af_per_um2 == substrate.fit.area_capacitance_f_per_um2 / 1e-18
    assert plate_row.perimeter_capacitance_af_per_um == substrate.fit.perimeter_capacitance_f_per_um / 1e-18
    wire_row = wire_review.rows[0].candidate_coefficients.sidewall
    assert wire_row.coefficient_af == sidewall.fit.coefficient_f / 1e-18
    assert wire_row.separation_offset_um == sidewall.fit.separation_offset_um
    assert fringe_review.condition_number == fit.condition_number
    assert [row.candidate_coefficients.sideoverlap.capacitance_af_per_um for row in fringe_review.rows] == [
        fit.edge_to_receiver_coefficient_f_per_um / 1e-18, fit.receiver_to_edge_coefficient_f_per_um / 1e-18,
    ]


@pytest.mark.parametrize('applying', [True, False])
def test_export_preserves_signed_sidewall_and_both_ordered_fringe_rows(
        accepted_length_entries: LengthEntries, rejected_length_entries: LengthEntries, tmp_path: Path, applying: bool):
    output = tmp_path / 'export'
    entries = accepted_length_entries if applying else rejected_length_entries
    source = Path(PDK.SKY130A.config.tech_catalog_path)
    code, message = export_candidate(write_candidate_specification(output, *entries), source, output)
    assert code == 0, message
    report = read_message(output / 'review/candidate.pb.json', CalibrationCandidateReport())
    wire, fringe = report.fits
    assert wire.sidewall.width_um == '1.0'
    assert list(wire.sidewall.validation_gaps_um) == ['1.2']
    assert list(fringe.fringe.validation_offsets_um) == ['0.8']
    assert fringe.fringe.fixed_overlap_input.id == 'overlap'
    assert fringe.fringe.overlap_coefficient_f_per_um2 == approx(147.57e-18)
    for result, prefix in ((wire, 'gap'), (fringe, 'section')):
        assert result.decision == (result.APPLY_FITTED_COEFFICIENTS if applying else result.RETAIN_BASE_COEFFICIENTS)
        assert bool(result.retention_reasons) == (not applying)
        # 4 length holdouts plus 4 cross-section holdouts share one layout.
        expected = ({f'{prefix}{i}_length6' for i in range(4)}
                    | {f'{prefix}3_length{length}' for length in (2, 4, 6, 8)})
        assert len(result.holdout_comparisons) == len(expected)
        assert {item.case.id for item in result.holdout_comparisons} == expected
        for case in result.holdout_comparisons:
            section, length = case.case.id.split('_')
            roles = {LENGTH_HOLDOUT} if length == 'length6' else set()
            if section == f'{prefix}3':
                roles.add(GAP_HOLDOUT if prefix == 'gap' else OFFSET_HOLDOUT)
            assert set(case.validation_dimensions) == roles
            assert len(case.couplings) == 6
            assert {(pair.entry.charge_conductor_id, pair.entry.excitation_conductor_id) for pair in case.couplings} == {
                ('A', 'B'), ('B', 'A'), ('A', 'subs'), ('subs', 'A'), ('B', 'subs'), ('subs', 'B'),
            }
            if not applying:
                assert all(pair.candidate_coupling_f == pair.base_coupling_f for pair in case.couplings)
    catalog = output / 'review/catalog.pb.json'
    nominal = load_technology_catalog(source, scenario_id='nominal')
    candidate = load_technology_catalog(catalog, scenario_id=report.candidate.scenario_id)
    expected_tech = deepcopy(nominal.tech)
    sidewall, = wire.rows
    upward, downward = fringe.rows
    assert [(row.target.sideoverlap.edge.canonical_layer, row.target.sideoverlap.receiver.canonical_layer)
            for row in fringe.rows] == [('met1', 'met2'), ('met2', 'met1')]
    if applying:
        tables = expected_tech.process_parasitics.capacitance
        met1, = (row for row in tables.sidewalls if row.layer_name == 'met1')
        values = sidewall.candidate_coefficients.sidewall
        # Use the numerical recovery accuracy of the sidewall fit. Verify
        # exact application of those recovered parameters in the table below.
        assert values.coefficient_af == approx(30, rel=1e-6)
        assert values.separation_offset_um == approx(-0.05, rel=1e-6)
        met1.capacitance = values.coefficient_af
        met1.offset = values.separation_offset_um
        for source_layer, receiver, row, expected_af in (('met1', 'met2', upward, 40), ('met2', 'met1', downward, 70)):
            value = row.candidate_coefficients.sideoverlap.capacitance_af_per_um
            assert value == approx(expected_af)
            table_row, = (item for item in tables.sideoverlaps
                          if (item.in_layer_name, item.out_layer_name) == (source_layer, receiver))
            table_row.capacitance = value
        # Both facing edges together contribute the full numerator exactly once.
        longest = next(item for item in wire.holdout_comparisons if item.case.id == 'gap3_length8')
        mutual, = (pair for pair in longest.couplings
                   if (pair.entry.charge_conductor_id, pair.entry.excitation_conductor_id) == ('A', 'B'))
        expected_f = 8 * values.coefficient_af * 1e-18 / (1.2 + values.separation_offset_um)
        assert mutual.candidate_coupling_f == approx(expected_f)
        assert mutual.base_coupling_f != approx(mutual.candidate_coupling_f)
        # Partial overlap exercises the sign of the displacement and both
        # directed edge weights. The synthetic fit intercept is absent here.
        partial = next(item for item in fringe.holdout_comparisons if item.case.id == 'section2_length6')
        ab, = (pair for pair in partial.couplings
               if (pair.entry.charge_conductor_id, pair.entry.excitation_conductor_id) == ('A', 'B'))
        forward, reverse, width = reference_weights(2, 1, -0.5, overlap_af=147.57)
        assert ab.candidate_coupling_f == approx(6e-18 * (40 * forward + 70 * reverse + 147.57 * width))
    else:
        assert all(row.base_coefficients == row.candidate_coefficients for row in (sidewall, upward, downward))
    assert candidate.tech == expected_tech


def test_retained_sidewall_holdouts_include_fitted_substrate(
        rejected_length_entries: LengthEntries, substrate_evidence: RectangleEvidence, tmp_path: Path):
    output = tmp_path / 'export'
    sidewall, _ = rejected_length_entries
    specification = write_candidate_specification(output, sidewall, substrate_evidence.entry(tmp_path))
    code, message = export_candidate(specification, substrate_evidence.source, output)
    assert code == 0, message
    report = read_message(output / 'review/candidate.pb.json', CalibrationCandidateReport())
    wire, substrate = report.fits
    assert wire.decision == wire.RETAIN_BASE_COEFFICIENTS
    assert substrate.decision == substrate.APPLY_FITTED_COEFFICIENTS
    row, = wire.rows
    assert row.base_coefficients == row.candidate_coefficients

    # The later substrate fit affects both wires on the rejected fit's holdouts.
    assert len(wire.holdout_comparisons) == 7
    for case in wire.holdout_comparisons:
        pairs = {(pair.entry.charge_conductor_id, pair.entry.excitation_conductor_id): pair
                 for pair in case.couplings}
        # Each 1 µm wire sees the full halo on three edges and only the gap on the fourth.
        length = float(micrometers(case.case.dimensions_grid.length, case.units))
        gap = float(micrometers(case.case.dimensions_grid.gap, case.units))
        fraction = math.atan(0.02 * 100 * gap) / math.atan(0.02 * 100 * 8)
        expected_f = (100 * length + 20 * (2 + length * (1 + fraction))) * 1e-18
        for first, second in (('A', 'B'), ('B', 'A')):
            mutual = pairs[first, second]
            assert mutual.candidate_coupling_f == mutual.base_coupling_f > 0
            for direction in ((first, 'subs'), ('subs', first)):
                pair = pairs[direction]
                assert pair.candidate_coupling_f == approx(expected_f)
                assert pair.base_coupling_f != approx(expected_f)


def test_candidate_rejects_fringe_fitted_with_a_different_overlap(
        accepted_length_entries: LengthEntries, overlap_evidence: RectangleEvidence, tmp_path: Path):
    # The conflicting overlap occurs later in the specification.
    _, fringe = accepted_length_entries
    output = tmp_path / 'export'
    specification = write_candidate_specification(output, fringe, overlap_evidence.entry(tmp_path))
    code, message = export_candidate(specification, overlap_evidence.source, output)
    assert code != 0 and 'Repeat the fringe fit' in message and 'up' in message and 'down' in message
    assert 'Candidate fit input 1' in message
    assert not output.exists()


@pytest.mark.parametrize('change', ['offset sign', 'gap role', 'reversed coefficients', 'fixed overlap'])
def test_length_candidate_rejects_modified_fit_evidence(
        accepted_length_entries: LengthEntries, tmp_path: Path, change: str):
    wire, fringe = deepcopy(accepted_length_entries)
    if change in ('offset sign', 'gap role'):
        entry = wire
        path = Path(entry.sidewall_fit_path)
        report = read_message(path, CalibrationSidewallFitReport())
        path = tmp_path / 'edited-sidewall.pb.json'
        entry.sidewall_fit_path = str(path)
        if change == 'offset sign':
            report.fit.separation_offset_um *= -1
        else:
            report.fit.validation_samples[0].ClearField('gap_role')
    else:
        entry = fringe
        path = Path(entry.fringe_fit_path)
        report = read_message(path, CalibrationFringeFitReport())
        path = tmp_path / 'edited-fringe.pb.json'
        entry.fringe_fit_path = str(path)
        if change == 'fixed overlap':
            report.overlap_coefficient_f_per_um2 *= 2
        else:
            fit = report.fit
            fit.edge_to_receiver_coefficient_f_per_um, fit.receiver_to_edge_coefficient_f_per_um = (
                fit.receiver_to_edge_coefficient_f_per_um, fit.edge_to_receiver_coefficient_f_per_um)
    write_message(path, report, replace=True)
    output = tmp_path / 'export'
    code, message = export_candidate(write_candidate_specification(output, entry), Path(PDK.SKY130A.config.tech_catalog_path), output)
    assert code != 0 and 'differs from the replayed fit' in message
    assert not output.exists()
