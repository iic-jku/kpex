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
"""Shared fit-report publication, coverage messages and sensitivity samples."""

from pathlib import Path
from typing import Iterable, Iterator, Tuple, TypeVar, Union, TYPE_CHECKING

from google.protobuf.message import Message

from ..common.artifacts import ArtifactError, sha256_file, write_message
from .validation import CalibrationError
from kpex_protobuf.kpex.calibration.fit_pb2 import (
    CalibrationFitRefinementCoverage as Coverage, CalibrationFitSensitivitySample,
)
from kpex_protobuf.kpex.calibration.qualification_pb2 import CalibrationRefinementAxis as Axis

if TYPE_CHECKING:
    from kpex_protobuf.kpex.calibration.length_fit_pb2 import CalibrationLengthRefinementSensitivity
    from kpex_protobuf.kpex.calibration.overlap_fit_pb2 import CalibrationOverlapRefinementSensitivity
    from kpex_protobuf.kpex.calibration.substrate_fit_pb2 import CalibrationSubstrateRefinementSensitivity
    from kpex_protobuf.kpex.calibration.sidewall_fit_pb2 import CalibrationSidewallRefinementSensitivity
    from kpex_protobuf.kpex.calibration.fringe_fit_pb2 import CalibrationFringeRefinementSensitivity

    RefinementSensitivity = Union[
        CalibrationLengthRefinementSensitivity, CalibrationOverlapRefinementSensitivity,
        CalibrationSubstrateRefinementSensitivity, CalibrationSidewallRefinementSensitivity,
        CalibrationFringeRefinementSensitivity,
    ]

ReportType = TypeVar('ReportType', bound=Message)


def write_fit_report(path: Path, report: ReportType, qualification_path: Path,
                     qualification_sha256: str) -> Tuple[Path, ReportType]:
    """Publish a fit only while its verified qualification bytes remain unchanged.

    The caller validates the new output directory before fitting. Remove it after
    a failed write only if empty: partial output or concurrently created evidence
    must remain available for inspection.
    """
    if sha256_file(qualification_path) != qualification_sha256:
        raise CalibrationError('Qualification report changed during fitting')
    path.parent.mkdir()
    try:
        return write_message(path, report), report
    except ArtifactError:
        try:
            path.parent.rmdir()
        except OSError:
            pass
        raise


def incomplete_refinement_diagnostics(sensitivities: Iterable['RefinementSensitivity'], *, context: str = ''
                                      ) -> Iterator[str]:
    """Describe missing optional evidence with the fitter's series and axis context."""
    prefix = f'{context}, ' if context else ''
    for sensitivity in sensitivities:
        if sensitivity.coverage in (Coverage.NOT_PROVIDED, Coverage.PARTIAL):
            yield f'{prefix}{Axis.Name(sensitivity.axis)}: {sensitivity.diagnostic}'


def sensitivity_sample(case_id: str, solver_coupling_f: float, predicted_coupling_f: float,
                       reference_residual_f: float) -> CalibrationFitSensitivitySample:
    """Record prediction minus measurement and its change from the reference fit."""
    residual_f = predicted_coupling_f - solver_coupling_f
    return CalibrationFitSensitivitySample(
        case_id=case_id, solver_coupling_ab_f=solver_coupling_f,
        predicted_coupling_f=predicted_coupling_f, residual_f=residual_f,
        residual_change_f=residual_f - reference_residual_f,
    )
