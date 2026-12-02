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

"""FasterCap numerical flags for generated calibration workflows."""

from typing import List
from .calibration_backend import controls_message
from kpex_protobuf.kpex.calibration.solving_pb2 import CalibrationSolveOptions


def solve_arguments(options: CalibrationSolveOptions) -> List[str]:
    controls = controls_message(options.solver_controls)
    arguments = ['--jobs', str(options.jobs), '--threads-per-job', str(options.threads_per_job),
                 '--solver-timeout-seconds', repr(options.solver_timeout_seconds),
                 '--fastercap-interaction-ratio', repr(controls.interaction_ratio),
                 '--mesh-max-area-um2', repr(controls.mesh_max_area_um2),
                 '--mesh-min-angle-deg', repr(controls.mesh_min_angle_deg)]
    if controls.HasField('automatic_tolerance'):
        arguments.extend(['--fastercap-auto-tolerance', repr(controls.automatic_tolerance)])
    else:
        arguments.extend(['--fastercap-mesh-refinement', repr(controls.mesh_refinement),
                          '--fastercap-gmres-tolerance', repr(controls.gmres_tolerance)])
    return arguments
