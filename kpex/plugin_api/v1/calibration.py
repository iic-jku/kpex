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

"""Provisional calibration backend API: core runs processes and retains evidence.

Factories are registered in kpex.calibration_backends.v1. Loading a factory must
not require the solver executable or its mesher: saved results remain readable
on machines without either. Native collection must preserve directed values,
units, conductor identity, boundary conditions and how each matrix was derived.
"""

from dataclasses import dataclass
from typing import List, Protocol, Sequence, Tuple, TYPE_CHECKING

from ...calibration.validation import CalibrationError
from ...calibration.execution_options import SolveOptions

if TYPE_CHECKING:
    from kpex_protobuf.kpex.result.solver_execution_pb2 import SolverIdentity
    from pathlib import Path
    from google.protobuf.any_pb2 import Any
    from kpex_protobuf.kpex.calibration.preparation_pb2 import CalibrationCase
    from kpex_protobuf.kpex.calibration.qualification_pb2 import CalibrationRefinementLevel
    from kpex_protobuf.kpex.calibration.solving_pb2 import (
        CalibrationCaseResult, CalibrationRunCase, CalibrationRunCheckpoint,
        CalibrationRunManifest, CalibrationSolveOptions,
    )
    from kpex_protobuf.kpex.pex25d.pex25d_scene_pb2 import PEX25DScene
    from ...calibration.qualification_evidence import QualificationMeasurement


@dataclass(frozen=True)
class RefinementControls:
    parameter_value: float
    fixed: 'CalibrationSolveOptions'
    scene: 'PEX25DScene'
    independently_controlled: bool


class CalibrationBackend(Protocol):
    """Solver-owned preparation and interpretation; core owns process execution.

    Preparation and collection are serial. Argument construction can run
    concurrently for distinct cases; do not mutate the process environment or
    shared runtime state. Return artifacts explicitly instead of scanning output
    directories, and keep offline collection independent of native libraries.
    """

    @classmethod
    def solver_name(cls) -> str: ...

    def default_executable(self) -> str: ...
    def default_options(self) -> 'SolveOptions': ...
    def options_message(self, options: 'SolveOptions') -> 'CalibrationSolveOptions': ...
    def options_from_message(self, options: 'CalibrationSolveOptions') -> 'SolveOptions': ...
    def solver_identity(self, executable: str) -> 'SolverIdentity': ...
    def prepare_case(self, scene: 'PEX25DScene', directory: 'Path', options: 'SolveOptions',
                     solver: 'SolverIdentity', case: 'CalibrationRunCase') -> Tuple[List['Path'], 'Path']: ...
    def execution_arguments(self, case: 'CalibrationRunCase', solver: 'SolverIdentity', root: 'Path',
                            options: 'SolveOptions') -> Tuple[str, ...]: ...
    def supported_refinement_axes(self) -> Tuple[int, ...]: ...
    def required_refinement_axes(self) -> Tuple[int, ...]: ...
    def validate_run(self, manifest: 'CalibrationRunManifest', *, qualification: bool): ...
    def collect_result(self, case: 'CalibrationRunCase', checkpoint: 'CalibrationRunCheckpoint',
                       pattern: 'CalibrationCase', root: 'Path', version: str,
                       record: 'CalibrationCaseResult'): ...
    def verify_result(self, case: 'CalibrationRunCase', checkpoint: 'CalibrationRunCheckpoint',
                      pattern: 'CalibrationCase', root: 'Path', record: 'CalibrationCaseResult', version: str): ...
    def refinement_controls(self, measurement: 'QualificationMeasurement', axis: int) -> RefinementControls: ...
    def refinement_statistics(self, record: 'CalibrationCaseResult') -> 'Any': ...
    def refinement_inputs(self, measurement: 'QualificationMeasurement', axis: int) -> Tuple[Tuple[str, str], ...]:
        """Return stable names and digests for evidence invariant on this axis.

        Use exact file hashes when the whole input must remain unchanged. For a
        typed receipt containing the changing control, hash its deterministic
        serialization after removing only the field checked by refinement_controls.
        Return an empty tuple when this axis legitimately changes all inputs.
        """
        ...
    def refinement_diagnostics(self, axis: int, levels: Sequence['CalibrationRefinementLevel']) -> List[str]: ...
