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

"""Fit edge-to-receiver and receiver-to-edge fringe coefficients after separating finite-length effects."""

from dataclasses import dataclass
import math
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .fit_sensitivity import parameter_response
from .length_fit import LengthFitPolicy, LengthObservation, fit_length_series
from .validation import CalibrationError
from ..rcx25.c.capacitance_integrals import fringe_alpha, fringe_capacitance, fringe_normalization
from kpex_protobuf.kpex.calibration.patterns_pb2 import TRAINING, VALIDATION


@dataclass(frozen=True, order=True)
class FringeGeometry:
    width_um: float
    receiver_width_um: float
    lateral_offset_um: float


@dataclass(frozen=True)
class FringeModel:
    overlap_f_per_um2: float
    halo_um: float
    scale_to_halo: bool

    def basis(self, geometry: FringeGeometry) -> Tuple[float, float, float]:
        """Two dimensionless edge weights and overlap width, using the extractor integral.

        The prepared rectangles share their y interval. Their end edges therefore
        see no receiver beyond the edge. Only the two x edges can contribute.
        The continuous model precedes the extractor's 0.1 aF per-piece cutoff.
        """
        w, r, offset = geometry.width_um, geometry.receiver_width_um, geometry.lateral_offset_um
        if (not all(math.isfinite(value) for value in (w, r, offset, self.overlap_f_per_um2, self.halo_um))
                or min(w, r, self.overlap_f_per_um2, self.halo_um) <= 0):
            raise CalibrationError('Fringe widths, overlap coefficient and halo must be positive finite values')
        a, b = (0.0, w), (w + offset, w + offset + r)
        if not all(map(math.isfinite, b)) or b[1] <= b[0]:
            raise CalibrationError('Fringe geometry exceeds the distinct finite fitting range')
        alpha = fringe_alpha(self.overlap_f_per_um2 / 1e-18)
        normalization = fringe_normalization(alpha, self.halo_um, self.scale_to_halo)
        if not math.isfinite(alpha) or alpha <= 0 or not math.isfinite(normalization) or normalization <= 0:
            raise CalibrationError('Fringe integration exceeds the positive finite fitting range')

        def weight(source: Tuple[float, float], receiver: Tuple[float, float]) -> float:
            total = 0.0
            # Distances measured outward from the left and right source edges.
            for near, far in ((source[0] - receiver[1], source[0] - receiver[0]),
                              (receiver[0] - source[1], receiver[1] - source[1])):
                near, far = max(0.0, near), min(self.halo_um, far)
                if far > near:
                    # coefficient=1000 aF/um and length=1 um cancel the fF conversion.
                    total += fringe_capacitance(1.0, near, near, far, far, alpha, 1000.0, normalization)
            return total

        return weight(a, b), weight(b, a), max(0.0, min(a[1], b[1]) - max(a[0], b[0]))


@dataclass(frozen=True)
class FringeObservation:
    case_id: str
    role: int  # Length role. Entire offsets are held out separately.
    geometry: FringeGeometry
    length_um: float
    coupling_f: float


@dataclass(frozen=True)
class FringeSectionFit:
    geometry: FringeGeometry
    role: int
    distributed_coupling_f_per_um: float
    end_correction_f: float
    condition_number: float
    evaluation_length_um: float
    weighting_length_um: float
    slope_response_f_per_um: float
    edge_to_receiver_weight: float
    receiver_to_edge_weight: float
    overlap_width_um: float


@dataclass(frozen=True)
class FringeFit:
    edge_to_receiver_coefficient_f_per_um: float
    receiver_to_edge_coefficient_f_per_um: float
    condition_number: float
    sections: Tuple[FringeSectionFit, ...]
    predictions_f: Dict[str, float]
    diagnostics: Tuple[str, ...]


def predicted_slope(fit: FringeFit, section: FringeSectionFit, model: FringeModel) -> float:
    return (fit.edge_to_receiver_coefficient_f_per_um * section.edge_to_receiver_weight
            + fit.receiver_to_edge_coefficient_f_per_um * section.receiver_to_edge_weight
            + model.overlap_f_per_um2 * section.overlap_width_um)


def _coefficients(training: Sequence[FringeSectionFit], model: FringeModel) -> Tuple[float, float, float, Tuple[str, ...]]:
    length_scale = max(item.weighting_length_um for item in training)
    weights = np.array([item.weighting_length_um / length_scale for item in training])
    if np.any(weights == 0):
        raise CalibrationError('Fringe lengths underflow normalized fitting coordinates')
    design = np.array([(item.edge_to_receiver_weight, item.receiver_to_edge_weight) for item in training]) * weights[:, None]
    target = np.array([item.distributed_coupling_f_per_um - model.overlap_f_per_um2 * item.overlap_width_um
                       for item in training]) * weights
    scale = float(np.max(np.abs(target)))
    norms = np.linalg.norm(design, axis=0)
    if scale == 0 or np.any(norms == 0):
        raise CalibrationError('Both edge-to-receiver and receiver-to-edge fringe coefficients must be identifiable after subtracting overlap')
    solution, _, rank, singular = np.linalg.lstsq(design / norms, target / scale, rcond=None)
    condition = float(singular[0] / singular[-1]) if singular[-1] > 0 else math.inf
    if rank != 2 or not math.isfinite(condition) or condition > 1e8:
        raise CalibrationError(f'Edge-to-receiver and receiver-to-edge fringe coefficients are not identifiable (condition {condition:g})')
    coefficients = solution * scale / norms
    if not np.isfinite(coefficients).all():
        raise CalibrationError('Fringe coefficients exceed the finite fitting range')
    # Propagate the length fits' bounded slope changes through the joint solve.
    # Testing the two columns separately misses nearly cancelling directions.
    bounds = np.array([item.slope_response_f_per_um for item in training]) * weights
    response = parameter_response(design, bounds)
    diagnostics = tuple(
        f'{name} fringe coefficient is unresolved at the declared fit budget: '
        f'parameter response {change:.6g} F/um reaches its magnitude {abs(value):.6g} F/um'
        for name, value, change in zip(('Edge-to-receiver', 'Receiver-to-edge'), coefficients, response)
        if change >= abs(value)
    )
    return float(coefficients[0]), float(coefficients[1]), condition, diagnostics


def fit_fringe_series(observations: Sequence[FringeObservation], validation_offsets_um: Sequence[float],
                      model: FringeModel, budget_f: float) -> FringeFit:
    """Fit edge-to-receiver and receiver-to-edge rows; the overlap coefficient is fixed, not inferred here.

    At every (width, receiver width, offset), independently fit C(L)=slope*L+end
    on training lengths and check held-out lengths. Then fit the two edge weights
    to slopes, excluding all sections at validation offsets. Their end intercepts
    are independently fitted, not predictions from training cross sections.
    """
    policy = LengthFitPolicy(budget_f)
    if (not validation_offsets_um or not all(map(math.isfinite, validation_offsets_um))
            or len(set(validation_offsets_um)) != len(validation_offsets_um)):
        raise CalibrationError('Held-out lateral offsets must be distinct finite values')
    grouped: Dict[FringeGeometry, List[FringeObservation]] = {}
    identifiers = set()
    for item in observations:
        if item.case_id.casefold() in identifiers:
            raise CalibrationError('Fringe case IDs must be unique ignoring case')
        identifiers.add(item.case_id.casefold())
        model.basis(item.geometry)
        geometry = item.geometry
        # Keep the whole receiver strip inside the halo. The production edge
        # neighborhood expands its integer-grid search boundary; clipped strips
        # would make this physical-coordinate fit depend on that search padding.
        if max(abs(geometry.width_um + geometry.lateral_offset_um),
               abs(geometry.receiver_width_um + geometry.lateral_offset_um)) >= model.halo_um:
            raise CalibrationError('Fringe fitting requires untruncated receiver strips strictly inside the side halo')
        grouped.setdefault(item.geometry, []).append(item)
    if not set(validation_offsets_um).issubset({geometry.lateral_offset_um for geometry in grouped}):
        raise CalibrationError('A held-out lateral offset is absent from the study')
    if sum(geometry.lateral_offset_um not in validation_offsets_um for geometry in grouped) < 3:
        raise CalibrationError('Fringe fitting needs at least three training cross sections and one held-out offset')
    sections = []
    diagnostics = []
    for geometry, members in sorted(grouped.items()):
        fit = fit_length_series(
            [LengthObservation(item.case_id, item.role, item.length_um, item.coupling_f) for item in members], policy
        )
        diagnostics.extend(f'Length fit for {geometry} is rejected: {reason}'
                           for reason in fit.diagnostics)
        sections.append(FringeSectionFit(
            geometry, VALIDATION if geometry.lateral_offset_um in validation_offsets_um else TRAINING,
            fit.distributed_coupling_f_per_um, fit.end_correction_f,
            fit.condition_number, max(item.length_um for item in members),
            max(item.length_um for item in members if item.role == TRAINING),
            fit.slope_response_f_per_um, *model.basis(geometry),
        ))
    training = [item for item in sections if item.role == TRAINING]
    try:
        with np.errstate(over='raise', divide='raise', invalid='raise'):
            edge_to_receiver, receiver_to_edge, condition, sensitivity_diagnostics = _coefficients(training, model)
    except (ArithmeticError, np.linalg.LinAlgError, ValueError) as exc:
        raise CalibrationError(f'Fringe fit exceeds the stable numeric range: {exc}') from exc
    diagnostics.extend(sensitivity_diagnostics)
    if min(edge_to_receiver, receiver_to_edge) <= 0:
        diagnostics.append('Both edge-to-receiver and receiver-to-edge fringe coefficients must be positive')
    # A finite numerical rank alone does not establish signal resolution.
    for name, coefficient, attribute in (('Edge-to-receiver', edge_to_receiver, 'edge_to_receiver_weight'),
                                         ('Receiver-to-edge', receiver_to_edge, 'receiver_to_edge_weight')):
        if max(abs(coefficient) * getattr(item, attribute) * item.weighting_length_um for item in training) <= budget_f:
            diagnostics.append(f'{name} fringe contribution is unresolved at the declared fit budget')
    predictions: Dict[str, float] = {}
    result = FringeFit(edge_to_receiver, receiver_to_edge, condition, tuple(sections), predictions, ())
    for section in sections:
        slope = predicted_slope(result, section, model)
        error = (slope - section.distributed_coupling_f_per_um) * section.evaluation_length_um
        if not math.isfinite(error):
            raise CalibrationError('Fringe cross-section residual exceeds the finite fitting range')
        if abs(error) > budget_f:
            diagnostics.append(f'Cross section {section.geometry} distributed-coupling error exceeds the declared budget')
        for item in grouped[section.geometry]:
            prediction = slope * item.length_um + section.end_correction_f
            if not math.isfinite(prediction):
                raise CalibrationError('Fringe prediction is outside the finite range')
            if prediction < 0:
                diagnostics.append(f"Case '{item.case_id}' has a negative predicted capacitance")
            predictions[item.case_id] = prediction
            if abs(prediction - item.coupling_f) > budget_f:
                diagnostics.append(f"Case '{item.case_id}' residual exceeds the declared budget")
    return FringeFit(edge_to_receiver, receiver_to_edge, condition, tuple(sections), predictions, tuple(diagnostics))
