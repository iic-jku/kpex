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
"""Replay the assembled technologies against the production extractor without solver inputs."""

from copy import deepcopy
from itertools import permutations
import os
from pathlib import Path
import tarfile

import pytest

from kpex.calibration.coefficient_bindings import to_attofarads
from kpex.calibration.prepared_input import fitted_technology
from kpex.calibration.production_comparison import _predict
from kpex.calibration.qualification import charge_rows
from kpex.common.artifacts import read_message, sha256_file
from kpex.pdk_config import PDK
from kpex.tech_catalog import load_technology_catalog
from kpex.tech_info import TechInfo
from kpex_protobuf.kpex.calibration.candidate_pb2 import CalibrationCandidateFit, CalibrationCandidateSpecification
from kpex_protobuf.kpex.calibration.coefficients_pb2 import HALO_NORMALIZED
from kpex_protobuf.kpex.calibration.overlap_fit_pb2 import CalibrationOverlapFitReport
from kpex_protobuf.kpex.calibration.production_comparison_pb2 import (
    CalibrationProductionComparison, GAP_HOLDOUT, GEOMETRY_HOLDOUT, LENGTH_HOLDOUT, OFFSET_HOLDOUT,
)
from kpex_protobuf.kpex.calibration.qualification_pb2 import (
    CalibrationQualificationCaseResult, CalibrationQualificationReport, CalibrationQualificationStatus,
)
from kpex_protobuf.kpex.result.capacitance_matrix_pb2 import FIELD_ENERGY, SURFACE_CHARGE
from tests.common.calibration_candidate import review_technologies
from tests.common.calibration_study_evidence import STUDY_ROOT
from tests.common.numeric_assertions import approx
from tests.common.tech_catalog import read_catalog
from tests.rcx25.plate_displacement_review import displacement_review


ROOT = STUDY_ROOT / 'combined-review'
OVERLAP = STUDY_ROOT / 'overlap/evidence/palace-grounded-rectangles'
SIDEWALL = STUDY_ROOT / 'sidewall/evidence/fastercap-full-study'
SUBSTRATE = STUDY_ROOT / 'substrate/evidence/palace-grounded-rectangles'
FRINGE = STUDY_ROOT / 'fringe/evidence/palace-common-reference'


@pytest.fixture(scope='module')
def reviews(tmp_path_factory: pytest.TempPathFactory) -> Path:
    # The same assertions apply to fresh output from replay.sh and to both
    # portable bundles. An explicit but incomplete replay must fail.
    if 'KPEX_COMBINED_REVIEW' in os.environ:
        return Path(os.environ['KPEX_COMBINED_REVIEW']).resolve()
    root = tmp_path_factory.mktemp('combined')
    path = ROOT / 'reviews.tar.xz'
    assert (ROOT / 'SHA256SUMS').read_text(encoding='ascii') == f'{sha256_file(path)}  {path.name}\n'
    with tarfile.open(path, 'r:xz') as archive:
        archive.extractall(root, filter='data')
    return root


@pytest.fixture(scope='module')
def fitted_overlap() -> float:
    fit = read_message(OVERLAP / 'fit-overlap.pb.json', CalibrationOverlapFitReport())
    value = to_attofarads(fit.fit.area_coupling_f_per_um2)
    assert value == approx(147.299855, rel=1e-8)
    return value


def test_only_overlap_changes(reviews: Path, fitted_overlap: float):
    # This check needs no solver plugin, so it reads no report (see test_combined_holdouts for the selections
    # it records). Each review catalog adds the candidate scenario and its dataset to its base, and the candidate
    # changes only the fitted overlap row. The shipped nominal technology may differ from that base only in data
    # that no capacitance depends on (#1069).
    shipped = load_technology_catalog(Path(PDK.SKY130A.config.tech_catalog_path))
    for size in ('narrow', 'wide'):
        path = reviews / size / 'export/review/catalog.pb.json'
        catalog = read_catalog(path)
        assert catalog.scenarios[-1].id == catalog.datasets[-1].id == 'calibration-candidate'
        base = load_technology_catalog(path)
        expected = deepcopy(base.tech)
        row, = (r for r in expected.process_parasitics.capacitance.overlaps
                if (r.top_layer_name, r.bottom_layer_name) == ('met2', 'met1'))
        row.capacitance = fitted_overlap
        assert load_technology_catalog(path, 'calibration-candidate').tech == expected
        assert fitted_technology(base.tech) == fitted_technology(shipped.tech)


def _check_prediction(holdout: CalibrationProductionComparison, case: CalibrationQualificationCaseResult,
                      base: TechInfo, candidate: TechInfo, tmp_path: Path, *, changed_mutual: bool):
    assert holdout.fringe_scale_mode == HALO_NORMALIZED and holdout.technology_side_halo_um == 8
    assert case.status == CalibrationQualificationStatus.STABILIZED
    assert case.pattern == holdout.case and case.units == holdout.units
    native = case.reference_native_matrix
    matrix = charge_rows(native)
    positions = {name: i for i, name in enumerate(native.conductor_ids)}
    assert native.boundary_conditions == holdout.boundary_conditions
    bindings = {'A': holdout.conductor_a}
    if holdout.HasField('conductor_b'):
        bindings['B'] = holdout.conductor_b
    before = _predict(base, bindings, case, True, tmp_path / 'base.rdb')
    after = _predict(candidate, bindings, case, True, tmp_path / 'candidate.rdb')
    # A missing direction or a second copy of the reverse must not pass.
    remaining = set(permutations([*bindings, 'subs'], 2))
    for value in holdout.couplings:
        pair = value.entry.charge_conductor_id, value.entry.excitation_conductor_id
        remaining.remove(pair)
        # The wire reference is directed surface charge. Check against the
        # corresponding native entry before comparing either extraction.
        i, j = (positions[name] for name in pair)
        assert value.entry.derivation == case.primary_derivation
        assert value.solver_coupling_f == approx(-matrix[i, j])
        assert value.base_coupling_f == approx(before[pair])
        assert value.candidate_coupling_f == approx(after[pair])
        assert value.base_residual_f == approx(value.base_coupling_f - value.solver_coupling_f)
        assert value.candidate_residual_f == approx(value.candidate_coupling_f - value.solver_coupling_f)
        assert value.numerical_allowance_f == approx(max(2e-18, 0.02 * abs(matrix[i, j])))
        changes = [abs(delta.signed_delta_f) for axis in case.refinements for step in axis.changes[-2:]
                   for delta in step.entries if delta.entry == value.entry]
        assert value.maximum_refinement_change_f == approx(max(changes))
        if changed_mutual and 'subs' not in pair and holdout.case.dimensions_grid.lateral_offset > 0:
            # Across a gap, overlap changes the fringe integration weights alone.
            assert value.base_residual_f < value.candidate_residual_f < 0
        elif changed_mutual and 'subs' not in pair:
            assert value.candidate_residual_f < value.base_residual_f < 0
        else:
            assert value.base_coupling_f == value.candidate_coupling_f
    assert not remaining


def _check_rows(overlap: CalibrationCandidateFit, wire: CalibrationCandidateFit,
                plate: CalibrationCandidateFit, fringe: CalibrationCandidateFit, fitted_overlap: float):
    # A correct catalog must also have an accurate semantic diff, including
    # the signed offset and the two distinct substrate units on retained rows.
    applied, = overlap.rows
    assert overlap.decision == CalibrationCandidateFit.APPLY_FITTED_COEFFICIENTS
    assert not overlap.retention_reasons
    assert applied.base_coefficients.overlap.area_capacitance_af_per_um2 == 147.57
    assert applied.candidate_coefficients.overlap.area_capacitance_af_per_um2 == fitted_overlap
    for decision in (wire, plate):
        row, = decision.rows
        assert decision.decision == CalibrationCandidateFit.RETAIN_BASE_COEFFICIENTS
        assert decision.retention_reasons and row.base_coefficients == row.candidate_coefficients
    sidewall = wire.rows[0].base_coefficients.sidewall
    assert (sidewall.coefficient_af, sidewall.separation_offset_um) == (45.56, 0.268)
    substrate = plate.rows[0].base_coefficients.substrate
    assert (substrate.area_capacitance_af_per_um2, substrate.perimeter_capacitance_af_per_um) == (26.009, 36.253)
    assert fringe.decision == CalibrationCandidateFit.RETAIN_BASE_COEFFICIENTS
    assert fringe.retention_reasons and len(fringe.rows) == 2
    assert {row.target.id: row.base_coefficients.sideoverlap.capacitance_af_per_um for row in fringe.rows} == {
        'met1_to_met2': 47.24, 'met2_to_met1': 57.285,
    }
    assert all(row.base_coefficients == row.candidate_coefficients for row in fringe.rows)
    assert to_attofarads(fringe.fringe.overlap_coefficient_f_per_um2) == fitted_overlap
    dependency = fringe.fringe.overlap_dependency
    assert dependency.study_sha256 == overlap.study_sha256
    assert dependency.qualification_sha256 == overlap.qualification_sha256
    assert dependency.fit_sha256 == overlap.fit_sha256


def test_combined_holdouts(reviews: Path, fitted_overlap: float, tmp_path: Path):
    pytest.importorskip('klayout_pex_plugins.palace.options')
    with tarfile.open(SUBSTRATE / 'native.tar.xz', 'r:xz') as archive:
        for size in ('narrow', 'wide'):
            for name in ('study', 'qualification', 'fit-substrate'):
                archive.extract(f'{size}/{name}.pb.json', tmp_path, filter='data')
    with tarfile.open(FRINGE / 'native.tar.xz', 'r:xz') as archive:
        for path in ('study-144.pb.json', 'qualification/qualification.pb.json', 'refitted/fit-fringe.pb.json'):
            archive.extract(f'fringe/{path}', tmp_path, filter='data')
    spec_path = ROOT / 'candidate-specification.pb.json'
    spec = read_message(spec_path, CalibrationCandidateSpecification())
    common = None
    for size in ('narrow', 'wide'):
        # The predictions of the base are those of the review's own, which
        # test_only_overlap_changes compares with the shipped technology
        bundle = reviews / size / 'export/review'
        report, base, candidate = review_technologies(bundle)
        assert report.specification_sha256 == sha256_file(spec_path)
        assert [f.input for f in report.fits] == list(spec.fits)
        overlap, wire, plate, fringe = report.fits
        _check_rows(overlap, wire, plate, fringe, fitted_overlap)
        sources = report.candidate.datasets.capacitance.provenance.sources
        assert [s.sha256 for s in sources if s.id.startswith('calibration-fit-')] == [overlap.fit_sha256]
        # Holdout IDs are local to the fit. Narrow plates deliberately share
        # both IDs with the overlap study, but have no upper conductor.
        rectangles = {'plate_3x9', 'plate_5x6'}
        wires = {f'met1_g{gap}nm_l12um' for gap in (280, 560, 840, 1680)}
        wires.update(f'met1_g560nm_l{length}um' for length in (4, 8, 16))
        plates = rectangles if size == 'narrow' else {'plate_20x28', 'plate_28x32'}
        edges = {'w138_r046_oN023_l012', 'w046_r138_o115_l012', 'w069_r138_oN046_l012'}
        edges.update(f'w046_r069_oN092_l{length:03d}' for length in (4, 8, 12, 16))
        entries = [c for fit in report.fits for h in fit.holdout_comparisons for c in h.couplings]
        assert len(entries) == 100
        assert sum(c.base_coupling_f != c.candidate_coupling_f for c in entries) == 18
        for decision, directory, ids, fit_path, qualification in [
            (overlap, OVERLAP, rectangles, 'fit-overlap.pb.json', 'qualification.pb.json'),
            (wire, SIDEWALL, wires, 'fit/fit-sidewall.pb.json', 'qualification/qualification.pb.json'),
            (plate, tmp_path / size, plates, 'fit-substrate.pb.json', 'qualification.pb.json'),
            (fringe, tmp_path / 'fringe', edges, 'refitted/fit-fringe.pb.json', 'qualification/qualification.pb.json'),
        ]:
            study = 'study-144.pb.json' if decision is fringe else 'study.pb.json'
            assert decision.study_sha256 == sha256_file(directory / study)
            assert decision.fit_sha256 == sha256_file(directory / fit_path)
            assert decision.qualification_sha256 == sha256_file(directory / qualification)
            assert decision.residual_budget_f == approx(1e-17)
            # Equal fit records and technologies give identical predictions in
            # the second export. Only the substrate evidence changes.
            if decision is not plate and common is not None:
                continue
            qualified = read_message(directory / qualification, CalibrationQualificationReport())
            cases = {case.case_id: case for case in qualified.cases}
            assert cases.keys() == set(decision.stabilized_case_ids)
            assert len(decision.holdout_comparisons) == len(ids)
            assert {h.case.id for h in decision.holdout_comparisons} == ids
            for holdout in decision.holdout_comparisons:
                dimensions = {GEOMETRY_HOLDOUT}
                if decision is fringe:
                    dimensions = set()
                    if holdout.case.id.endswith('_l012'):
                        dimensions.add(LENGTH_HOLDOUT)
                    if holdout.case.id.startswith('w046_r069_oN092_'):
                        dimensions.add(OFFSET_HOLDOUT)
                elif decision is wire:
                    dimensions = set()
                    if holdout.case.id.endswith('_l12um'):
                        dimensions.add(LENGTH_HOLDOUT)
                    if holdout.case.id.startswith('met1_g560nm_'):
                        dimensions.add(GAP_HOLDOUT)
                assert set(holdout.validation_dimensions) == dimensions
                assert holdout.HasField('conductor_b') == (decision is not plate)
                case = cases[holdout.case.id]
                assert case.primary_derivation == (SURFACE_CHARGE if decision is wire else FIELD_ENERGY)
                _check_prediction(holdout, case, base, candidate, tmp_path,
                                  changed_mutual=decision is overlap or decision is fringe)
        if common is None:
            common = overlap, wire, fringe, report.candidate.resolved_technology_sha256
            assert displacement_review(bundle) == (ROOT / 'displacement.md').read_text(encoding='utf-8')
        else:
            assert common == (overlap, wire, fringe, report.candidate.resolved_technology_sha256)
