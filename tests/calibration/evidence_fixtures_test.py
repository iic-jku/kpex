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

"""Synthetic evidence retains real artifact checks and matches the exported-geometry path."""

from pathlib import Path
from typing import List
from unittest import mock

import pytest
from google.protobuf.json_format import MessageToDict

from kpex.calibration.artifacts import artifact_path, read_message
from kpex.calibration.qualification import qualify_study
from kpex.calibration.validation import CalibrationError
from kpex.fastercap.pex25d_exporter import FasterCapSceneExporter
from kpex.tech_info import TechInfo
from kpex_protobuf.kpex.calibration.patterns_pb2 import (
    PatternSetSpecification, PARALLEL_PLATES, PARALLEL_WIRES, SUBSTRATE, DIRECTIONAL_FRINGE, TRAINING,
)
from kpex_protobuf.kpex.calibration.qualification_pb2 import CalibrationQualificationStatus as Status
from kpex_protobuf.kpex.calibration.solving_pb2 import CalibrationCollection
from tests.common.calibration_study import make_study, mock_solver


@pytest.mark.parametrize('family', [PARALLEL_PLATES, PARALLEL_WIRES, SUBSTRATE, DIRECTIONAL_FRINGE])
@pytest.mark.parametrize('unstable', [False, True])
def test_synthetic_inputs_preserve_qualification_and_artifact_integrity(
        tmp_path: Path, tech_info: TechInfo, monkeypatch: pytest.MonkeyPatch, family: int, unstable: bool):
    # Cover every geometry family and both accepted and insufficiently stable
    # evidence, so optimizing preparation cannot silently change qualification.
    specification = PatternSetSpecification(schema_version=1, grid_um='0.001', domain_margin_um='2')
    pattern = specification.patterns.add(id='sample', role=TRAINING, width_um='2', length_um='4')
    if family == PARALLEL_PLATES:
        pattern.parallel_plates.lower_layer, pattern.parallel_plates.upper_layer = 'M1', 'M2'
    elif family == PARALLEL_WIRES:
        pattern.parallel_wires.layer, pattern.parallel_wires.gap_um = 'M1', '0.2'
    elif family == SUBSTRATE:
        pattern.substrate.layer = 'M1'
    elif family == DIRECTIONAL_FRINGE:
        pattern.directional_fringe.edge_layer, pattern.directional_fringe.receiver_layer = 'M1', 'M2'
        pattern.directional_fringe.receiver_width_um, pattern.directional_fringe.lateral_offset_um = '3', '0.2'
    else:
        raise AssertionError(family)
    labels = ('g1_substrate', 'g2_A') if family == SUBSTRATE else ('g1_B', 'g2_substrate', 'g3_A')

    def matrix(case_id: str, variant: str) -> List[List[float]]:
        rows = ([[5e-9, -1e-9], [-1e-9, 7e-9]] if family == SUBSTRATE else
                [[5e-9, -2e-9, -1e-9], [-2e-9, 6e-9, -3e-9], [-1e-9, -3e-9, 7e-9]])
        if unstable and variant == 'solver-coarse':
            rows[-1][-1] += 1e-9
        return rows

    results = []
    original_export = FasterCapSceneExporter.export
    with mock.patch.object(FasterCapSceneExporter, 'export', autospec=True, side_effect=original_export) as exports:
        for export_geometry in (True, False):
            root = tmp_path / ('exported' if export_geometry else 'synthetic')
            root.mkdir()
            with monkeypatch.context() as patch:
                mock_solver(patch, matrix, conductor_labels=labels, export_geometry=export_geometry)
                study, path = make_study(root, tech_info,
                                        MessageToDict(specification, preserving_proto_field_name=True),
                                        fake=True, adaptive=True)
                results.append(qualify_study(path, root / 'qualified').report.cases[0])
            if export_geometry:
                real_exports = exports.call_count
                assert real_exports > 0
            else:
                # The synthetic path never invokes the real mesher or reuses
                # mutable artifacts from another test.
                assert exports.call_count == real_exports
    assert results[0] == results[1]
    assert results[1].status == (Status.INCOMPLETE if unstable else Status.STABILIZED)

    # Synthetic inputs are still part of the verified saved evidence. Changing
    # either the primary deck or a referenced panel must invalidate the study.
    collection_path = root / study.collections[0].collection.path
    collection = read_message(collection_path, CalibrationCollection())
    for suffix in ('.lst', '.geo'):
        reference = next(item for item in collection.artifacts if item.path.endswith(suffix))
        source = artifact_path(collection_path.parent, reference.path)
        original = source.read_bytes()
        source.write_bytes(original + b'\n* changed\n')
        try:
            with pytest.raises(CalibrationError, match='SHA256 mismatch'):
                qualify_study(path, root / ('tampered-' + suffix[1:]))
        finally:
            source.write_bytes(original)
