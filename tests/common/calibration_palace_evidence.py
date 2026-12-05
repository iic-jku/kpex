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

"""Read retained native Palace evidence without meshing or running its executable."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import pytest

from kpex.calibration.artifacts import read_message
from kpex.calibration.qualification import charge_rows
from kpex.calibration.rectangle_fit import RectangleFit, RectangleObservation, fit_rectangles
from kpex_protobuf.kpex.calibration.patterns_pb2 import PatternSpecification
from kpex_protobuf.kpex.calibration.workflow_pb2 import CalibrationWorkflowSpecification
from kpex_protobuf.kpex.result.capacitance_matrix_pb2 import MaxwellCapacitanceMatrix


def read_palace_matrices(directory: Path, reference_conductor: str
                         ) -> Tuple[MaxwellCapacitanceMatrix, MaxwellCapacitanceMatrix]:
    metadata_types = pytest.importorskip('klayout_pex_plugins.palace.protobuf.calibration_pb2')
    from klayout_pex_plugins.palace.results import read_matrix

    metadata = read_message(directory / 'calibration-input.pb.json', metadata_types.CalibrationInput())
    terminals = {terminal.index: terminal.conductor_id for terminal in metadata.terminals}
    active = [name for name in terminals.values() if name != reference_conductor]
    energy, _ = read_matrix(directory / 'terminal-C.csv', terminals, active,
                            reference_conductor, metadata.outer_boundary)
    charge, _ = read_matrix(
        directory / 'surface-F.csv', terminals, active, reference_conductor, metadata.outer_boundary,
        excitation_path=directory / 'terminal-V.csv',
        flux_indices={surface.terminal_index: surface.index for surface in metadata.flux_surfaces},
        declared_flux_indices={surface.index for surface in
                               (*metadata.flux_surfaces, *metadata.direct_flux_surfaces)},
    )
    return energy, charge


@dataclass(frozen=True)
class PalaceRectangleEvidence:
    patterns: List[PatternSpecification]
    couplings: Dict[Tuple[str, str, str], float]

    @classmethod
    def read(cls, directory: Path, workflow: CalibrationWorkflowSpecification,
             pair: Tuple[str, str], reference_conductor: str) -> 'PalaceRectangleEvidence':
        patterns = list(workflow.patterns.patterns)
        stages = [run.id for run in workflow.runs] + ['surface-nearer', 'surface-farther']
        couplings = {}
        for pattern in patterns:
            for stage in stages:
                energy, charge = read_palace_matrices(directory / 'cases' / pattern.id / stage,
                                                      reference_conductor)
                assert list(energy.conductor_ids) == list(charge.conductor_ids)
                assert set(energy.conductor_ids) == {*pair, reference_conductor}
                i, j = (list(energy.conductor_ids).index(name) for name in pair)
                energy_values, charge_values = charge_rows(energy), charge_rows(charge)
                couplings[pattern.id, stage, 'energy'] = -energy_values[i, j]
                couplings[pattern.id, stage, 'charge-forward'] = -charge_values[i, j]
                couplings[pattern.id, stage, 'charge-reverse'] = -charge_values[j, i]
        return cls(patterns, couplings)

    def fit(self, stage: str, measurement: str = 'energy') -> RectangleFit:
        return fit_rectangles([
            RectangleObservation(p.id, p.role, float(p.width_um), float(p.length_um),
                                 self.couplings[p.id, stage, measurement]) for p in self.patterns
        ])
