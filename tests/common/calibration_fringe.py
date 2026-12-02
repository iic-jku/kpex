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

"""Independent rectangular fringe references and a shared test-pattern specification."""

import math
from typing import Tuple

from kpex_protobuf.kpex.calibration.patterns_pb2 import PatternSetSpecification, TRAINING, VALIDATION


def reference_weights(width: float, receiver_width: float, offset: float,
                      *, halo: float = 8.0, overlap_af: float = 3.0, scaled: bool = True) -> Tuple[float, float, float]:
    # Closed form of the documented atan model, independent of production geometry/integration code.
    left, right = width + offset, width + offset + receiver_width
    alpha = overlap_af / 50
    denominator = math.atan(alpha * halo) if scaled else math.pi / 2

    def edge(first: float, last: float) -> float:
        first, last = max(0.0, first), min(halo, last)
        return (math.atan(alpha * last) - math.atan(alpha * first)) / denominator if last > first else 0.0

    return (edge(-right, -left) + edge(left - width, right - width),
            edge(left - width, left) + edge(-right, width - right),
            max(0.0, min(width, right) - max(0.0, left)))


def reference_coupling(width: float, receiver_width: float, offset: float, length: float,
                        *, scaled: bool = True) -> float:
    edge_to_receiver, receiver_to_edge, overlap = reference_weights(width, receiver_width, offset, scaled=scaled)
    return (40e-18 * edge_to_receiver + 70e-18 * receiver_to_edge + 3e-18 * overlap) * length + (width + receiver_width) * 1e-18


def fringe_patterns(*, symmetric: bool = False, scaled: bool = True) -> PatternSetSpecification:
    specification = PatternSetSpecification(schema_version=1, grid_um='0.001',
        fringe_scale_mode='HALO_NORMALIZED' if scaled else 'UNSCALED')
    for name, first, second in (('up', 1, 2), ('down', 2, 1)):
        target = specification.targets.add(id=name).sideoverlap
        target.edge.canonical_layer, target.edge.process_profile = f'routing{first}', f'M{first}'
        target.receiver.canonical_layer, target.receiver.process_profile = f'routing{second}', f'M{second}'
    overlap = specification.fixed_inputs.add(id='overlap').overlap
    overlap.top.canonical_layer, overlap.top.process_profile = 'routing2', 'M2'
    overlap.bottom.canonical_layer, overlap.bottom.process_profile = 'routing1', 'M1'
    cross_sections = [(1, 2, 0.2), (3, 1, 0.5), (2, 1, -0.5), (1.5, 2.5, 0.8)]
    if symmetric:
        cross_sections = [(1, 1, offset) for offset in (0.2, 0.5, -0.5, 0.8)]
    for index, (width, receiver_width, offset) in enumerate(cross_sections):
        for length in (2, 4, 6, 8):
            pattern = specification.patterns.add(id=f'section{index}_length{length}', width_um=str(width),
                length_um=str(length), role=VALIDATION if length == 6 else TRAINING,
                target_ids=['up', 'down'], fixed_input_ids=['overlap'])
            pattern.directional_fringe.edge_layer, pattern.directional_fringe.receiver_layer = 'M1', 'M2'
            pattern.directional_fringe.receiver_width_um = str(receiver_width)
            pattern.directional_fringe.lateral_offset_um = str(offset)
    return specification
