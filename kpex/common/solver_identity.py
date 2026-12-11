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

"""The identity of a solver executable on this host, for saved results."""

from __future__ import annotations

from pathlib import Path
import platform
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from kpex_protobuf.kpex.result.solver_execution_pb2 import SolverIdentity


def host_solver_identity(name: str, version: str, executable: Path, executable_sha256: str) -> SolverIdentity:
    """
    :param version: as the solver reports it, empty if unknown
    :param executable: resolved, as run
    :param executable_sha256: of its bytes, hashed by the caller around its version detection or run
    """
    from kpex_protobuf.kpex.result.solver_execution_pb2 import SolverIdentity
    return SolverIdentity(name=name, version=version, executable_path=str(executable),
                          executable_sha256=executable_sha256, operating_system=platform.system(),
                          architecture=platform.machine(), operating_system_release=platform.release())
