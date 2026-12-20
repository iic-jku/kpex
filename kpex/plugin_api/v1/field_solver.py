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

"""Provisional field-solver backend API: the host runs processes and retains evidence.

Factories are registered in kpex.field_solvers.v1. Loading a factory must not
require the solver executable or its mesher: saved results remain readable on
machines without either. Native collection must preserve directed values,
units, conductor identity, boundary conditions and how each matrix was derived.
Calibration additionally needs the refinement methods of
kpex.plugin_api.v1.calibration.CalibrationQualification.
"""

from typing import Final, List, Protocol, Sequence, Tuple, TYPE_CHECKING

from ...common.field_solver import FieldSolverError, SolveOptions

if TYPE_CHECKING:
    from pathlib import Path
    from kpex_protobuf.kpex.pex25d.pex25d_scene_pb2 import PEX25DScene
    from kpex_protobuf.kpex.result.solver_execution_pb2 import SolverIdentity
    from kpex_protobuf.kpex.result.solver_run_pb2 import (
        SolverRunCase, SolverRunCaseResult, SolverRunCheckpoint, SolverRunOptions,
    )


FIELD_SOLVER_ENTRY_POINT_GROUP: Final[str] = 'kpex.field_solvers.v1'


class FieldSolverBackend(Protocol):
    """Solver-owned preparation and interpretation; the host owns process execution.

    Preparation and collection are serial. Argument construction can run
    concurrently for distinct cases; do not mutate the process environment or
    shared runtime state. Return artifacts explicitly instead of scanning output
    directories, and keep offline collection independent of native libraries.
    Raise FieldSolverError for invalid controls, unsupported input or invalid
    native evidence, and NotImplementedError for what is not implemented yet.
    """

    @classmethod
    def solver_name(cls) -> str: ...

    def default_executable(self) -> str: ...
    def default_options(self) -> SolveOptions: ...
    def options_message(self, options: SolveOptions) -> 'SolverRunOptions': ...
    def options_from_message(self, options: 'SolverRunOptions') -> SolveOptions: ...
    def solver_identity(self, executable: str) -> 'SolverIdentity': ...

    def prepare_case(self, scene: 'PEX25DScene', directory: 'Path', options: SolveOptions,
                     solver: 'SolverIdentity', case: 'SolverRunCase') -> Tuple[List['Path'], 'Path']:
        """Write the solver input of one case below directory and record it in case.

        Declare the outputs in case.outputs and the conductors of the native matrix in
        case.conductor_ids. Return every written input and the primary one, which is among them.

        The conductors of a physical scene are its parts. Declare a part that the solver's model
        has without surface, e.g. a charge-accounting part inside its body, in
        case.conductor_ids_without_surface instead: it carries no charge. The host rejects any
        other part missing from case.conductor_ids, and the reference or every part of an
        electrical body declared without surface, as these always have surface.
        """
        ...

    def execution_arguments(self, case: 'SolverRunCase', solver: 'SolverIdentity', root: 'Path',
                            options: SolveOptions) -> Tuple[str, ...]:
        """The command of the case, starting with the verified solver.executable_path."""
        ...

    def collect_result(self, case: 'SolverRunCase', checkpoint: 'SolverRunCheckpoint', root: 'Path',
                       solver: 'SolverIdentity', options: SolveOptions, conductor_ids: Sequence[str],
                       record: 'SolverRunCaseResult'):
        """Collect the native evaluations of one successful execution into record.

        Each evaluation has the native matrix of exactly the conductors in conductor_ids,
        all conductors of the case, in the solver's order, and the declared bytes it is
        read from. Leave measured matrices to the host. Mark evidence that is missing or
        inconsistent as INVALID_RESULT with diagnostics, never as a repaired or inferred result.

        Read only case, checkpoint and the files they name, as collection can run in another
        process. Collecting a saved layout result again, the case has the inputs, primary first,
        and declares the outputs that the execution captured, each as required.
        """
        ...


__all__ = ['FIELD_SOLVER_ENTRY_POINT_GROUP', 'FieldSolverBackend', 'FieldSolverError', 'SolveOptions']
