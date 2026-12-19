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

"""Identifiability, holdout independence and extractor agreement for edge-to-receiver and receiver-to-edge rows."""

from dataclasses import replace
import math
from typing import List

import klayout.db as kdb
import pytest

from kpex.calibration.fringe_fit import FringeGeometry, FringeModel, FringeObservation, fit_fringe_series
from kpex.calibration.validation import CalibrationError
from kpex.rcx25.c._diagnostics import CapacitanceDiagnostics
from kpex.rcx25.c.device_capacitor_plates import DeviceCapacitorPlates
from kpex.rcx25.c.sidewall_and_fringe_extractor import SidewallAndFringeExtractor
from kpex.rcx25.extraction_results import CellExtractionResults
from kpex.tech_info import TechInfo
from kpex_protobuf.kpex.tech.tech_pb2 import Technology
from kpex_protobuf.kpex.calibration.patterns_pb2 import TRAINING, VALIDATION
from tests.common.numeric_assertions import approx
from tests.common.calibration_fringe import fringe_patterns, reference_coupling, reference_weights


def observations(*, symmetric: bool = False, scaled: bool = True) -> List[FringeObservation]:
    return [FringeObservation(item.id, item.role,
            FringeGeometry(float(item.width_um), float(item.directional_fringe.receiver_width_um),
                           float(item.directional_fringe.lateral_offset_um)), float(item.length_um),
            reference_coupling(float(item.width_um), float(item.directional_fringe.receiver_width_um),
                               float(item.directional_fringe.lateral_offset_um), float(item.length_um), scaled=scaled))
            for item in fringe_patterns(symmetric=symmetric, scaled=scaled).patterns]


@pytest.mark.parametrize('scaled', [False, True])
def test_joint_fit_recovers_both_table_directions_and_independent_end_terms(scaled: bool):
    fit = fit_fringe_series(observations(scaled=scaled), [0.8], FringeModel(3e-18, 8, scaled), 1e-20)
    assert not fit.diagnostics
    assert fit.edge_to_receiver_coefficient_f_per_um == approx(40e-18, rel=1e-12)
    assert fit.receiver_to_edge_coefficient_f_per_um == approx(70e-18, rel=1e-12)
    for section in fit.sections:
        assert section.end_correction_f == approx(
            (section.geometry.width_um + section.geometry.receiver_width_um) * 1e-18, rel=1e-10)


@pytest.mark.parametrize('offset', [-4.001, -4, -3.999, -3, -2.001, -2, -1.999, -0.001, 0, 0.001, 7.999, 8, 8.001])
@pytest.mark.parametrize('scaled', [False, True])
def test_geometry_at_overlap_flush_containment_and_halo_boundaries(offset: float, scaled: bool):
    model = FringeModel(3e-18, 8, scaled)
    assert model.basis(FringeGeometry(2, 1, offset)) == pytest.approx(reference_weights(2, 1, offset, scaled=scaled), abs=1e-15)


@pytest.mark.parametrize('scaled', [False, True])
@pytest.mark.parametrize('offset', [-4, -2.5, -1, 0, 0.2, 8.01])
def test_basis_matches_actual_extractor_with_rotation(scaled: bool, offset: float):
    tech = Technology()
    tech.process_parasitics.side_halo = 8
    table = tech.process_parasitics.capacitance
    for layer in ('M1', 'M2'):
        table.substrates.add(layer_name=layer, area_capacitance=1, perimeter_capacitance=1)
    table.overlaps.add(top_layer_name='M2', bottom_layer_name='M1', capacitance=3)
    table.sideoverlaps.add(in_layer_name='M1', out_layer_name='M2', capacitance=40)
    table.sideoverlaps.add(in_layer_name='M2', out_layer_name='M1', capacitance=70)
    model = FringeModel(3e-18, 8, scaled)
    weights = model.basis(FringeGeometry(2, 1, offset))
    for rotation in (0, 1):
        regions = {}
        for layer, name, x0, width in [('M1', 'A', 0, 2), ('M2', 'B', 2 + offset, 1)]:
            region = kdb.Region()
            region.enable_properties()
            box = kdb.Box(round(x0 * 1000), 0, round((x0 + width) * 1000), 20000)
            region.insert(kdb.PolygonWithProperties(kdb.Polygon(box.transformed(kdb.Trans(rotation, False, 0, 0))), {'net': name}))
            regions[layer] = region
        results = CellExtractionResults(cell_name='TOP')
        extractor = SidewallAndFringeExtractor(['M1', 'M2'], regions, 0.001, scaled, TechInfo(tech, None),
            DeviceCapacitorPlates(), kdb.Region(), results,
            CapacitanceDiagnostics(contributions=False, edge_neighborhoods=False))
        extractor.extract()
        for layer, weight, coefficient in zip(('M1', 'M2'), weights[:2], (40, 70)):
            actual = sum(cap.cap_value for caps in results.sideoverlap_table.values() for cap in caps
                         if cap.key.layer_inside == layer) * 1e-15
            expected = weight * coefficient * 1e-18 * 20
            # Extraction drops individual contributions <=0.1 aF. The selected
            # boundary samples either vanish or exceed that threshold.
            assert actual == pytest.approx(expected, rel=1e-12, abs=1e-30)


def test_symmetric_geometry_cannot_identify_both_table_coefficients():
    with pytest.raises(CalibrationError, match='not identifiable'):
        fit_fringe_series(observations(symmetric=True), [0.8], FringeModel(3e-18, 8, True), 1e-20)


def test_length_and_offset_holdouts_do_not_select_coefficients():
    data = observations()
    baseline = fit_fringe_series(data, [0.8], FringeModel(3e-18, 8, True), 1e-17)
    for changed in ([replace(item, coupling_f=item.coupling_f + 1e-19) if item.role == VALIDATION else item for item in data],
                    [replace(item, coupling_f=item.coupling_f + 1e-16 * item.length_um)
                     if item.geometry.lateral_offset_um == 0.8 else item for item in data]):
        fit = fit_fringe_series(changed, [0.8], FringeModel(3e-18, 8, True), 1e-17)
        assert fit.edge_to_receiver_coefficient_f_per_um == baseline.edge_to_receiver_coefficient_f_per_um
        assert fit.receiver_to_edge_coefficient_f_per_um == baseline.receiver_to_edge_coefficient_f_per_um
    assert any('Cross section' in message for message in fit.diagnostics)


@pytest.mark.parametrize('offsets', [[], [math.nan], [math.inf], [0.8, 0.8], [0.81]])
def test_invalid_or_absent_holdouts(offsets: List[float]):
    with pytest.raises(CalibrationError):
        fit_fringe_series(observations(), offsets, FringeModel(3e-18, 8, True), 1e-17)


@pytest.mark.parametrize('overlap,halo', [(0, 8), (-1e-18, 8), (math.inf, 8), (3e-18, 0), (3e-18, math.nan)])
def test_invalid_fixed_model(overlap: float, halo: float):
    with pytest.raises(CalibrationError):
        fit_fringe_series(observations(), [0.8], FringeModel(overlap, halo, True), 1e-17)


def test_requires_overdetermined_sections_and_lengths():
    data = observations()
    with pytest.raises(CalibrationError, match='three training cross sections'):
        fit_fringe_series([item for item in data if item.geometry.lateral_offset_um != 0.5], [0.8], FringeModel(3e-18, 8, True), 1e-17)
    with pytest.raises(CalibrationError, match='3 independent training lengths'):
        fit_fringe_series([item for item in data if item.length_um != 8], [0.8], FringeModel(3e-18, 8, True), 1e-17)


def test_zero_signal_and_large_budget_cannot_certify_coefficients():
    fit = fit_fringe_series(observations(), [0.8], FringeModel(3e-18, 8, True), 1e-13)
    assert any('unresolved' in text for text in fit.diagnostics)


@pytest.mark.parametrize('width,receiver', [(1.0, 2.0), (2.0, 1.0)])
@pytest.mark.parametrize('side', ['right', 'left'])
@pytest.mark.parametrize('where', ['inside', 'at', 'outside'])
def test_fitting_halo_boundary_in_both_width_orders(width: float, receiver: float, side: str, where: str):
    # Both source edges must see their entire receiving strips. For a right-hand
    # receiver the limiting offset is halo-max(widths); on the left it is
    # -halo-min(widths). One grid step inside must remain usable for fitting.
    boundary = 8 - max(width, receiver) if side == 'right' else -8 - min(width, receiver)
    step = {'inside': -0.001, 'at': 0.0, 'outside': 0.001}[where]
    offset = boundary + (step if side == 'right' else -step)
    geometry = FringeGeometry(width, receiver, offset)
    data = [replace(item, geometry=geometry,
                    coupling_f=reference_coupling(width, receiver, offset, item.length_um))
            if item.case_id.startswith('section0_') else item for item in observations()]
    if where == 'inside':
        fit = fit_fringe_series(data, [0.8], FringeModel(3e-18, 8, True), 1e-20)
        assert not fit.diagnostics
        assert fit.edge_to_receiver_coefficient_f_per_um == approx(40e-18, rel=1e-10)
        assert fit.receiver_to_edge_coefficient_f_per_um == approx(70e-18, rel=1e-10)
    else:
        with pytest.raises(CalibrationError, match='strictly inside the side halo'):
            fit_fringe_series(data, [0.8], FringeModel(3e-18, 8, True), 1e-20)


@pytest.mark.parametrize('budget', [0, -1, math.nan, math.inf])
def test_invalid_fit_budget(budget: float):
    with pytest.raises(CalibrationError):
        fit_fringe_series(observations(), [0.8], FringeModel(3e-18, 8, True), budget)


def test_duplicate_ids_and_nonfinite_lengths():
    data = observations()
    with pytest.raises(CalibrationError, match='unique'):
        fit_fringe_series(data + [data[0]], [0.8], FringeModel(3e-18, 8, True), 1e-17)
    data[0] = replace(data[0], length_um=math.inf)
    with pytest.raises(CalibrationError):
        fit_fringe_series(data, [0.8], FringeModel(3e-18, 8, True), 1e-17)


def test_negative_candidate_coefficient_is_not_accepted():
    data = observations()
    changed = [replace(item, coupling_f=item.coupling_f - 45e-18 *
                       reference_weights(item.geometry.width_um, item.geometry.receiver_width_um,
                                         item.geometry.lateral_offset_um)[0] * item.length_um) for item in data]
    fit = fit_fringe_series(changed, [0.8], FringeModel(3e-18, 8, True), 1e-20)
    assert fit.edge_to_receiver_coefficient_f_per_um == approx(-5e-18, rel=1e-10)
    assert any('positive' in text for text in fit.diagnostics)


@pytest.mark.parametrize('edge_to_receiver_coefficient,receiver_to_edge_coefficient', [(40e-18, 70e-18), (80e-18, 26.06e-18)])
def test_joint_parameter_response_rejects_nearly_parallel_weight_columns(edge_to_receiver_coefficient: float, receiver_to_edge_coefficient: float):
    data = []
    for index, offset in enumerate((0.2, 0.5, 1.0, 0.8)):
        edge_to_receiver_weight, receiver_to_edge_weight, overlap = reference_weights(2, 2.2, offset)
        for length in (2, 4, 6, 8):
            coupling = (edge_to_receiver_coefficient * edge_to_receiver_weight + receiver_to_edge_coefficient * receiver_to_edge_weight + 3e-18 * overlap) * length + 4.2e-18
            data.append(FringeObservation(f's{index}_l{length}', VALIDATION if length == 6 else TRAINING,
                                         FringeGeometry(2, 2.2, offset), length, coupling))
    fit = fit_fringe_series(data, [0.8], FringeModel(3e-18, 8, True), 1e-17)
    # Each edge_to_receiver_weight alone has a strong signal; their nearly cancelling combination is unresolved.
    assert fit.edge_to_receiver_coefficient_f_per_um == pytest.approx(edge_to_receiver_coefficient, rel=1e-9, abs=0.0)
    assert fit.receiver_to_edge_coefficient_f_per_um == pytest.approx(receiver_to_edge_coefficient, rel=1e-9, abs=0.0)
    assert any('parameter response' in text and 'unresolved' in text for text in fit.diagnostics)
    assert len(fit.predictions_f) == len(data)
    resolved = fit_fringe_series(data, [0.8], FringeModel(3e-18, 8, True), 1e-23)
    assert not resolved.diagnostics
    assert resolved.edge_to_receiver_coefficient_f_per_um == fit.edge_to_receiver_coefficient_f_per_um


def test_negative_joint_prediction_retains_fringe_coefficients_and_samples():
    data = observations()
    changed = []
    for item in data:
        if item.geometry.lateral_offset_um == 0.8:
            end = (item.geometry.width_um + item.geometry.receiver_width_um) * 1e-18
            slope = (item.coupling_f - end) / item.length_um
            length = 0.1 if item.role == VALIDATION else item.length_um
            # The held-out section itself has positive predictions everywhere.
            # Its independently fitted intercept makes the joint model negative
            # at the short validation length; that rejection must remain inspectable.
            item = replace(item, length_um=length, coupling_f=3 * slope * length - 0.2 * slope)
        changed.append(item)
    result = fit_fringe_series(changed, [0.8], FringeModel(3e-18, 8, True), 1e-17)
    assert result.edge_to_receiver_coefficient_f_per_um == pytest.approx(40e-18, rel=1e-10, abs=0.0)
    assert result.receiver_to_edge_coefficient_f_per_um == pytest.approx(70e-18, rel=1e-10, abs=0.0)
    assert len(result.sections) == 4 and len(result.predictions_f) == len(data)
    assert min(result.predictions_f.values()) < 0
    assert any('negative predicted capacitance' in text for text in result.diagnostics)
    assert not any(text.startswith('Length fit') for text in result.diagnostics)
