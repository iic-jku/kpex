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

"""Deterministic parameter sensitivity to bounded input changes, not confidence intervals."""

import numpy as np

from .validation import CalibrationError


def parameter_response(design: np.ndarray, value_bounds: np.ndarray) -> np.ndarray:
    """Worst change of each least-squares parameter for independently bounded data.

    For p = A^+ y and |delta y_i| <= b_i, each coordinate obeys
    |delta p_j| <= sum_i |(A^+)_{ji}| b_i. Column scaling preserves units
    and avoids using a condition number as a substitute for signal resolution.
    These are deterministic responses to a declared budget, not statistical
    uncertainties. For a Jacobian they describe only local sensitivity.
    """
    columns = np.linalg.norm(design, axis=0)
    bound_scale = float(np.max(value_bounds))
    if np.any(columns == 0) or not np.isfinite(columns).all() or bound_scale <= 0:
        raise CalibrationError('Parameter sensitivity needs finite nonzero columns and positive input bounds')
    inverse = np.linalg.pinv(design / columns, rcond=np.finfo(float).eps * max(design.shape))
    response = (np.abs(inverse) @ (value_bounds / bound_scale)) * bound_scale / columns
    if not np.isfinite(response).all():
        raise CalibrationError('Parameter sensitivity exceeds the finite numeric range')
    return response
