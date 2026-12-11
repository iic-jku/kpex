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

"""Lazy registration of calibration backends, including built-in FasterCap."""

from functools import wraps
from typing import Any, Final, Tuple, TYPE_CHECKING

from ..calibration.validation import CalibrationError
from .registry import PluginRegistry

if TYPE_CHECKING:
    from ..plugin_api.v1.calibration import CalibrationBackend
    from kpex_protobuf.kpex.result.solver_execution_pb2 import SolverIdentity


CALIBRATION_BACKEND_ENTRY_POINT_GROUP = 'kpex.calibration_backends.v1'
FASTERCAP_BACKEND_NAME: Final[str] = 'fastercap'
FASTERCAP_BACKEND_SELECTORS: Final[Tuple[str, ...]] = (
    FASTERCAP_BACKEND_NAME, f'kpex:{FASTERCAP_BACKEND_NAME}',
)


def _fastercap() -> 'CalibrationBackend':
    """FasterCap boundary-element electrostatic calibration."""
    from ..fastercap.calibration_backend import FasterCapCalibrationBackend
    return FasterCapCalibrationBackend()


class CalibrationBackendRegistry(PluginRegistry):
    kind = 'calibration backend'
    group = CALIBRATION_BACKEND_ENTRY_POINT_GROUP
    method = 'collect_result'
    error = CalibrationError
    unavailable = CalibrationError

    def __init__(self):
        super().__init__(builtins={FASTERCAP_BACKEND_NAME: _fastercap})

    def load(self, selector: str) -> 'CalibrationBackend':
        plugin = super().load(selector)
        # Fail before preparation or execution when an installed implementation
        # does not satisfy this provisional protocol. Never probe an executable.
        from ..plugin_api.v1.calibration import CalibrationBackend
        missing = [name for name, value in vars(CalibrationBackend).items()
                   if not name.startswith('_') and (callable(value) or isinstance(value, classmethod))
                   and not callable(getattr(plugin, name, None))]
        if missing:
            raise CalibrationError(f"Calibration backend '{selector}' lacks methods: {', '.join(missing)}")
        info = self.get_info(selector)
        return _CheckedBackend(plugin, info.qualified_name, info.name if info.distribution == 'kpex' else info.qualified_name)


class _CheckedBackend:
    """Keep plugin failures inside the calibration domain at every call boundary."""

    def __init__(self, backend: 'CalibrationBackend', selector: str, recorded_selector: str):
        self._backend = backend
        self._selector = selector
        self._recorded_selector = recorded_selector

    def __getattr__(self, name: str) -> Any:
        method = getattr(self._backend, name)
        if not callable(method):
            return method
        @wraps(method)
        def invoke(*args: Any, **kwargs: Any) -> Any:
            # NOTE: imported here, as discovery doesn't need protobuf
            from ..common.artifacts import ArtifactError
            try:
                return method(*args, **kwargs)
            except (CalibrationError, ArtifactError, NotImplementedError):
                raise
            except Exception as exc:
                raise CalibrationError(f"Calibration backend '{self._selector}' failed in {name}: {exc}") from exc
        return invoke

    def solver_identity(self, executable: str) -> 'SolverIdentity':
        identity = self.__getattr__('solver_identity')(executable)
        identity.name = self._recorded_selector
        return identity
