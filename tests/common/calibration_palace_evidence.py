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

from kpex.common.artifacts import read_message, sha256_file
from kpex.calibration.qualification import charge_rows
from kpex.calibration.rectangle_fit import RectangleFit, RectangleObservation, fit_rectangles
from kpex_protobuf.kpex.calibration.patterns_pb2 import PatternSetSpecification, PatternSpecification
from kpex_protobuf.kpex.calibration.solving_pb2 import CalibrationCollection, CalibrationRunManifest
from kpex_protobuf.kpex.calibration.workflow_pb2 import CalibrationWorkflowRun, CalibrationWorkflowSpecification
from kpex_protobuf.kpex.result.capacitance_matrix_pb2 import MaxwellCapacitanceMatrix


def read_palace_matrices(directory: Path) -> Tuple[MaxwellCapacitanceMatrix, MaxwellCapacitanceMatrix]:
    """The native field-energy and surface-charge matrices of all conductors."""
    metadata_types = pytest.importorskip('klayout_pex_plugins.palace.protobuf.calibration_pb2')
    from klayout_pex_plugins.palace.results import read_matrix

    metadata = read_message(directory / 'calibration-input.pb.json', metadata_types.CalibrationInput())
    terminals = {terminal.index: terminal.conductor_id for terminal in metadata.terminals}
    conductors = list(terminals.values())
    energy = read_matrix(directory / 'terminal-C.csv', terminals, conductors, metadata.outer_boundary)
    charge = read_matrix(
        directory / 'surface-F.csv', terminals, conductors, metadata.outer_boundary,
        excitation_path=directory / 'terminal-V.csv',
        flux_indices={surface.terminal_index: surface.index for surface in metadata.flux_surfaces},
        declared_flux_indices={surface.index for surface in
                               (*metadata.flux_surfaces, *metadata.direct_flux_surfaces)},
    )
    return energy, charge


def check_batch_measurement(directory: Path, run: CalibrationWorkflowRun, *, check_stamp: bool = False
                            ) -> Tuple[MaxwellCapacitanceMatrix, MaxwellCapacitanceMatrix]:
    """Bind the saved native CSVs to one requested case, run and collection."""
    receipt = (directory / 'resources.txt').read_text(encoding='utf-8').splitlines()
    assert {'Worker exit 0', 'Guard none', 'OOM kills before 0, last 0'} <= set(receipt)
    energy, charge = read_palace_matrices(directory)
    if check_stamp:
        stamp = (directory / 'success.sha256').read_text(encoding='ascii')
        assert stamp.split()[0] == sha256_file(directory / 'collection.pb.json')
    collection = read_message(directory / 'collection.pb.json', CalibrationCollection())
    record, = collection.cases
    assert record.case_id == directory.parent.name
    assert [evaluation.native_matrix for evaluation in record.evaluations] == [energy, charge]
    manifest = read_message(directory / 'manifest.json', CalibrationRunManifest())
    assert manifest.options == run.options
    patterns = read_message(directory / 'patterns.json', PatternSetSpecification())
    assert patterns.domain_margin_um == run.domain_margin_um
    pattern, = patterns.patterns
    assert pattern.id == record.case_id
    case = f'runs/cases/{pattern.id}'
    hashes = {a.path: a.sha256 for a in collection.artifacts}
    for path in ('runs/manifest.json', 'runs/preparation/patterns.json', f'{case}/inputs/calibration-input.pb.json',
                 f'{case}/postpro/terminal-C.csv', f'{case}/postpro/terminal-V.csv', f'{case}/postpro/surface-F.csv'):
        assert sha256_file(directory / Path(path).name) == hashes[path]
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
                energy, charge = read_palace_matrices(directory / 'cases' / pattern.id / stage)
                assert list(energy.conductor_ids) == list(charge.conductor_ids)
                assert set(energy.conductor_ids) == {*pair, reference_conductor}
                i, j = (list(energy.conductor_ids).index(name) for name in pair)
                energy_values, charge_values = charge_rows(energy), charge_rows(charge)
                couplings[pattern.id, stage, 'energy'] = -energy_values[i, j]
                couplings[pattern.id, stage, 'charge-ab'] = -charge_values[i, j]
                couplings[pattern.id, stage, 'charge-ba'] = -charge_values[j, i]
        return cls(patterns, couplings)

    def fit(self, stage: str, measurement: str = 'energy') -> RectangleFit:
        return fit_rectangles([
            RectangleObservation(p.id, p.role, float(p.width_um), float(p.length_um),
                                 self.couplings[p.id, stage, measurement]) for p in self.patterns
        ])
