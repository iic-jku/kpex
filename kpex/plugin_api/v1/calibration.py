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

"""Provisional calibration API of field-solver backends: refinement qualification.

A backend implements these methods besides FieldSolverBackend (see field_solver)
to qualify calibration measurements by refinement. Raise CalibrationError for a
run or measurement that cannot be qualified.
"""

from dataclasses import dataclass
from typing import List, Protocol, Sequence, Tuple, TYPE_CHECKING

from ...calibration.validation import CalibrationError

if TYPE_CHECKING:
    from google.protobuf.any_pb2 import Any
    from kpex_protobuf.kpex.calibration.qualification_pb2 import CalibrationRefinementLevel
    from kpex_protobuf.kpex.pex25d.pex25d_scene_pb2 import PEX25DScene
    from kpex_protobuf.kpex.result.solver_execution_pb2 import SolverIdentity
    from kpex_protobuf.kpex.result.solver_run_pb2 import SolverRunCase, SolverRunCaseResult, SolverRunOptions
    from ...calibration.qualification_evidence import QualificationMeasurement


@dataclass(frozen=True)
class RefinementControls:
    parameter_value: float
    fixed: 'SolverRunOptions'
    scene: 'PEX25DScene'
    independently_controlled: bool


class CalibrationQualification(Protocol):
    """Solver-owned refinement semantics; the host compares the refined measurements."""

    def validate_qualification(self, solver: 'SolverIdentity', cases: Sequence['SolverRunCase']):
        """Reject a run that cannot qualify a measurement, e.g. of an unsupported solver version."""
        ...

    def supported_refinement_axes(self) -> Tuple[int, ...]: ...
    def required_refinement_axes(self) -> Tuple[int, ...]: ...
    def refinement_controls(self, measurement: 'QualificationMeasurement', axis: int) -> RefinementControls: ...
    def refinement_statistics(self, record: 'SolverRunCaseResult') -> 'Any': ...
    def refinement_inputs(self, measurement: 'QualificationMeasurement', axis: int) -> Tuple[Tuple[str, str], ...]:
        """Return stable names and digests for evidence invariant on this axis.

        Use exact file hashes when the whole input must remain unchanged. For a
        typed receipt containing the changing control, hash its deterministic
        serialization after removing only the field checked by refinement_controls.
        Return an empty tuple when this axis legitimately changes all inputs.
        """
        ...
    def refinement_diagnostics(self, axis: int, levels: Sequence['CalibrationRefinementLevel']) -> List[str]: ...


__all__ = ['CalibrationError', 'CalibrationQualification', 'RefinementControls']
