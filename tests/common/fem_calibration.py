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

"""One shared real FEM refinement study for calibration backend integration tests."""

from dataclasses import replace
import json
from pathlib import Path
from typing import Any, Dict

from kpex.calibration.artifacts import read_message, write_message, sha256_file
from kpex.calibration.patterns import read_patterns
from kpex.calibration.prepare import prepare_calibration
from kpex.calibration.solve import solve_calibration
from kpex.plugin_api.v1.calibration import SolveOptions
from kpex.tech_info import TechInfo
from kpex_protobuf.kpex.calibration.solving_pb2 import CalibrationCollection
from kpex_protobuf.kpex.calibration.qualification_pb2 import (
    CalibrationQualificationReport, CalibrationRefinementAxis as Axis,
)


def fem_refinement_study(tmp_path: Path, tech_info: TechInfo, pattern_data: Dict[str, Any],
                         solver_name: str, defaults: SolveOptions, *,
                         size_axis: int = Axis.DOMAIN_MARGIN) -> CalibrationQualificationReport:
    from kpex.calibration.qualification import qualify_study
    from kpex_protobuf.kpex.calibration.qualification_pb2 import CalibrationQualificationStudy
    # Tiny serial solves share the final reference across the required axes.
    # This proves the real qualification path, not physical accuracy of a coarse mesh.
    # Invalid settings and artifact permutations remain cheap unit tests.
    study = CalibrationQualificationStudy(schema_version=1)
    study.tolerance.absolute_floor_f = 1e-17
    study.tolerance.relative_tolerance = 0.03
    pattern_data['patterns'] = pattern_data['patterns'][:1]
    match size_axis:
        case Axis.DOMAIN_MARGIN:
            size_runs = [('size-small', '1', defaults), ('size-medium', '1.5', defaults)]
        case Axis.EXTERIOR_PADDING:
            defaults = replace(defaults, exterior_padding_um=2)
            # Padding runs keep the physical stack fixed. Separate domain runs
            # vary its extent while keeping the numerical padding fixed.
            size_runs = [('size-small', '2', replace(defaults, exterior_padding_um=.5)),
                         ('size-medium', '2', replace(defaults, exterior_padding_um=1)),
                         ('domain-small', '1', defaults), ('domain-medium', '1.5', defaults)]
        case _:
            raise NotImplementedError(f'Native FEM study size axis {size_axis}')
    runs = [('reference', '2', defaults),
            ('linear-coarse', '2', replace(defaults, linear_solver_tolerance=1e-4)),
            ('linear-medium', '2', replace(defaults, linear_solver_tolerance=1e-6)),
            ('mesh-coarse', '2', replace(defaults, mesh_scale=1.5)),
            ('mesh-medium', '2', replace(defaults, mesh_scale=1.0)),
            *size_runs]
    preparations = {}
    for name, margin, options in runs:
        if margin not in preparations:
            pattern_data['domain_margin_um'] = margin
            path = tmp_path / f'patterns-{margin}.pb.json'
            path.write_text(json.dumps(pattern_data), encoding='utf-8')
            preparations[margin] = prepare_calibration(tech_info, read_patterns(path), tmp_path / f'prepared-{margin}')
        result = solve_calibration(preparations[margin].manifest_path, tmp_path / name,
                                   solver_name=solver_name, options=options)
        assert result.successful_cases == 1, read_message(result.collection_path, CalibrationCollection())
        item = study.collections.add(id=name)
        item.collection.path = result.collection_path.relative_to(tmp_path).as_posix()
        item.collection.sha256 = sha256_file(result.collection_path)
    case = study.cases.add(case_id='plates', reference_collection_id='reference')
    for axis, prefix in ((Axis.LINEAR_SOLVER_TOLERANCE, 'linear'), (Axis.INITIAL_MESH_SIZE, 'mesh')):
        case.refinements.add(axis=axis, collection_ids=[f'{prefix}-coarse', f'{prefix}-medium', 'reference'])
    case.refinements.add(axis=size_axis, collection_ids=['size-small', 'size-medium', 'reference'])
    if size_axis == Axis.EXTERIOR_PADDING:
        case.refinements.add(axis=Axis.DOMAIN_MARGIN,
                             collection_ids=['domain-small', 'domain-medium', 'reference'])
    result = qualify_study(write_message(tmp_path / 'study.pb.json', study), tmp_path / 'qualified')
    report = read_message(result.report_path, CalibrationQualificationReport())
    return report
