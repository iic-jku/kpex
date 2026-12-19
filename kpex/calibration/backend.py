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

"""Select installed field-solver backends for calibration without loading unrelated plugins."""

from typing import TYPE_CHECKING

from .validation import CalibrationError

if TYPE_CHECKING:
    from ..plugin_api.v1.calibration import CalibrationQualification
    from ..plugin_api.v1.field_solver import FieldSolverBackend


def calibration_backend(name: str) -> 'FieldSolverBackend':
    """The backend of a solve or collection, whose failures are CalibrationErrors."""
    from ..plugin.field_solver_registry import FieldSolverRegistry
    return FieldSolverRegistry().load_for(name, CalibrationError)


def qualification_backend(name: str) -> 'CalibrationQualification':
    """A backend that can also qualify its measurements by refinement."""
    from ..plugin.field_solver_registry import missing_methods
    from ..plugin_api.v1.calibration import CalibrationQualification
    backend = calibration_backend(name)
    missing = missing_methods(backend, CalibrationQualification)
    if missing:
        raise CalibrationError(f"Field-solver backend '{name}' cannot qualify calibration measurements, "
                               f"it lacks methods: {', '.join(missing)}")
    return backend
