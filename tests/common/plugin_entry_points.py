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
"""Entry points of installed plugins, without installing a distribution."""

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Callable, Optional

from kpex.plugin_api.v1.calibration import CalibrationQualification
from kpex.plugin_api.v1.field_solver import FieldSolverBackend


@dataclass
class EntryPoint:
    name: str
    broken: bool = False
    # A factory of the plugin, else one of a backend that implements every method doing nothing
    factory: Optional[Callable[[], Any]] = None
    value: str = 'example:create_backend'
    dist = SimpleNamespace(name='example-plugin', metadata={'Version': '1'})

    def load(self) -> Callable[[], Any]:
        if self.broken:
            raise ImportError('optional native library absent')
        if self.factory is not None:
            return self.factory
        # Supply every method, for tests of discovery rather than numerical work.
        backend = SimpleNamespace(**{
            name: lambda *a, **k: None
            for protocol in (FieldSolverBackend, CalibrationQualification)
            for name, value in vars(protocol).items()
            if not name.startswith('_') and (callable(value) or isinstance(value, classmethod))})
        return lambda: backend
