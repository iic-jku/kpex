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

"""The domain error and scheduling controls shared by all field-solver backends.

Numerical controls belong to each backend. Scheduling controls apply to every
solver process, in calibration and in layout extraction.
"""

from dataclasses import dataclass
import threading
from typing import Any, Optional

from .numbers import number_violation

MAX_JOBS = 32
MAX_THREADS_PER_JOB = 256
THREAD_ENVIRONMENT_KEYS = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                           'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS')


class FieldSolverError(Exception):
    """A field-solver backend cannot prepare, run or collect a case.

    For example invalid or unsupported controls, an unsupported scene, or native
    evidence that is missing, malformed or inconsistent with the prepared input.
    """


def validate_control(value: Any, name: str, minimum: float, maximum: Optional[float] = None,
                     minimum_inclusive: bool = False):
    """Require a finite number above the lower bound and at most the optional upper bound."""
    violation = number_violation(value, name, minimum, maximum, minimum_inclusive)
    if violation is not None:
        raise FieldSolverError(violation)


@dataclass(frozen=True)
class SolveOptions:
    jobs: int = 1
    solver_timeout_seconds: float = 600.0
    threads_per_job: int = 1

    def __post_init__(self):
        for name, maximum in (('jobs', MAX_JOBS), ('threads_per_job', MAX_THREADS_PER_JOB)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= maximum:
                raise FieldSolverError(f'{name} must be an integer from 1 to {maximum}')
        # NOTE: also a recorded control, which a run on another platform may have waited longer for than this one
        #       can, e.g. a saved result that is collected again (see check_local_wait)
        validate_control(self.solver_timeout_seconds, 'solver_timeout_seconds', 0)

    def check_local_wait(self):
        """
        Before a run that waits for its solver on this platform

        :raise FieldSolverError: if the timeout is longer than this platform can wait for
        """
        if self.solver_timeout_seconds > threading.TIMEOUT_MAX:
            raise FieldSolverError(f'solver_timeout_seconds must be at most {threading.TIMEOUT_MAX:g} on this platform')
