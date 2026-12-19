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

"""Lazy registration of field-solver backends, including built-in FasterCap."""

from functools import wraps
from typing import Any, Final, Tuple, Type, TYPE_CHECKING

from ..common.field_solver import FieldSolverError
from ..plugin_api.v1.field_solver import FIELD_SOLVER_ENTRY_POINT_GROUP
from .registry import PluginRegistry

if TYPE_CHECKING:
    from ..plugin_api.v1.field_solver import FieldSolverBackend
    from kpex_protobuf.kpex.result.solver_execution_pb2 import SolverIdentity


FASTERCAP_BACKEND_NAME: Final[str] = 'fastercap'
FASTERCAP_BACKEND_SELECTORS: Final[Tuple[str, ...]] = (
    FASTERCAP_BACKEND_NAME, f'kpex:{FASTERCAP_BACKEND_NAME}',
)


def _fastercap() -> 'FieldSolverBackend':
    """FasterCap boundary-element electrostatic solver."""
    from ..fastercap.field_solver_backend import FasterCapBackend
    return FasterCapBackend()


class FieldSolverRegistry(PluginRegistry):
    kind = 'field-solver backend'
    group = FIELD_SOLVER_ENTRY_POINT_GROUP
    method = 'collect_result'
    error = FieldSolverError
    unavailable = FieldSolverError

    def __init__(self):
        super().__init__(builtins={FASTERCAP_BACKEND_NAME: _fastercap})

    def load(self, selector: str) -> 'FieldSolverBackend':
        return self.load_for(selector, FieldSolverError)

    def load_for(self, selector: str, error: Type[Exception]) -> 'FieldSolverBackend':
        """Load a backend whose failures surface as the host's domain error.

        The backend's own FieldSolverError keeps its message; other exceptions
        name the backend and the method that raised them.
        """
        try:
            plugin = super().load(selector)
        except FieldSolverError as exc:
            if error is FieldSolverError:
                raise
            raise error(str(exc)) from exc
        # Fail before preparation or execution when an installed implementation
        # does not satisfy this provisional protocol. Never probe an executable.
        from ..plugin_api.v1.field_solver import FieldSolverBackend
        missing = missing_methods(plugin, FieldSolverBackend)
        if missing:
            raise error(f"Field-solver backend '{selector}' lacks methods: {', '.join(missing)}")
        info = self.get_info(selector)
        return _CheckedBackend(plugin, info.qualified_name,
                               info.name if info.distribution == 'kpex' else info.qualified_name, error)


def missing_methods(plugin: Any, protocol: type) -> Tuple[str, ...]:
    """The public methods of a protocol that the plugin does not implement."""
    return tuple(name for name, value in vars(protocol).items()
                 if not name.startswith('_') and (callable(value) or isinstance(value, classmethod))
                 and not callable(getattr(plugin, name, None)))


class _CheckedBackend:
    """Keep plugin failures inside the host's domain at every call boundary."""

    def __init__(self, backend: 'FieldSolverBackend', selector: str, recorded_selector: str,
                 error: Type[Exception]):
        self._backend = backend
        self._selector = selector
        self._recorded_selector = recorded_selector
        self._error = error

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
            except (self._error, ArtifactError, NotImplementedError):
                raise
            except FieldSolverError as exc:
                raise self._error(str(exc)) from exc
            except Exception as exc:
                raise self._error(f"Field-solver backend '{self._selector}' failed in {name}: {exc}") from exc
        return invoke

    def solver_identity(self, executable: str) -> 'SolverIdentity':
        identity = self.__getattr__('solver_identity')(executable)
        identity.name = self._recorded_selector
        return identity
