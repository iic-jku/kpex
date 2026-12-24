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
MAGIC in tests, which are skipped where no version that KPEX supports is installed, or no MAGIC files of the PDK,
or fail there in CI's unit tests on Linux
"""

from __future__ import annotations

import contextlib
import os
from pathlib import Path
import sys
from typing import *
from unittest import mock

import pytest

from kpex.env import Env, EnvVar
from kpex.pdk_config import PDK
from kpex.tool_version_constraints import Severity, Tool, effective_version_range


def missing_magic(pdk: PDK) -> Optional[str]:
    """
    :return: why kpex extract --magic can't run for the PDK, None if it can
    """
    env = Env.from_os_environ()
    magicrc_path = env.magicrc_path(pdk)
    if magicrc_path is None or not os.path.isfile(magicrc_path):
        return f"PDK_ROOT has no MAGIC files of {pdk}"
    version = Tool.MAGIC.detect_version(env[EnvVar.MAGIC_EXE])
    supported = effective_version_range(Tool.MAGIC, pdk, Severity.ERROR)
    if version is None or version not in supported:
        return f"MAGIC {supported} is not installed (found {version})"
    return None


def skip_without_magic(pdk: PDK):
    """
    Skips the test unless kpex extract --magic can run for the PDK.

    With KPEX_TESTS_REQUIRE_MAGIC=true, the test fails instead: CI installs MAGIC on Linux, and skipped tests
    would hide that this broke
    """
    reason = missing_magic(pdk)
    if reason is None:
        return
    match os.environ.get('KPEX_TESTS_REQUIRE_MAGIC', 'false'):
        case 'true': pytest.fail(reason)
        case 'false': pytest.skip(reason)
        case value: raise ValueError(f"KPEX_TESTS_REQUIRE_MAGIC is {value!r} instead of 'true' or 'false'")


@contextlib.contextmanager
def replaced_magic(pdk: PDK, cell: str, ext: str, netlist: str, pdk_root: Path) -> Iterator[None]:
    r"""
    kpex extract --magic runs without MAGIC, with these files as its results

    :param cell: the extracted cell
    :param ext: the extraction file, with a byte that isn't UTF-8 as surrogate, e.g. \udcb5 for the byte B5
    :param netlist: what ext2spice makes of it
    :param pdk_root: a new directory, for an installation of the PDK that passes the checks
    """
    magicrc = pdk_root / pdk / 'libs.tech' / 'magic' / f'{pdk}.magicrc'
    magicrc.parent.mkdir(parents=True)
    magicrc.touch()

    def write_results(script_path: str, **_: Any):
        directory = Path(script_path).parent
        for name, text in ((f'{cell}.ext', ext), (f'{cell}.pex.spice', netlist)):
            (directory / name).write_bytes(text.encode('utf-8', errors='surrogateescape'))

    with mock.patch.dict(os.environ, PDK_ROOT=str(pdk_root), KPEX_MAGIC_EXE=sys.executable), \
            mock.patch('kpex.kpex_cli.check_tool_versions', return_value=True), \
            mock.patch('kpex.kpex_cli.run_magic', side_effect=write_results):
        yield
