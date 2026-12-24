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

"""
MAGIC in tests, which are skipped where no version that KPEX supports is installed, or no MAGIC files of the PDK
"""

from __future__ import annotations

import os

import pytest

from kpex.env import Env, EnvVar
from kpex.pdk_config import PDK
from kpex.tool_version_constraints import Severity, Tool, effective_version_range


def skip_without_magic(pdk: PDK):
    """
    Skips the test unless kpex extract --magic can run for the PDK
    """
    env = Env.from_os_environ()
    magicrc_path = env.magicrc_path(pdk)
    if magicrc_path is None or not os.path.isfile(magicrc_path):
        pytest.skip(f"PDK_ROOT has no MAGIC files of {pdk}")
    version = Tool.MAGIC.detect_version(env[EnvVar.MAGIC_EXE])
    supported = effective_version_range(Tool.MAGIC, pdk, Severity.ERROR)
    if version is None or version not in supported:
        pytest.skip(f"MAGIC {supported} is not installed (found {version})")
