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
Tests that need MAGIC are skipped without it, or fail where it is required
"""

from pathlib import Path
from typing import *
from unittest import mock

import allure
from packaging.version import Version
import pytest

from kpex.pdk_config import PDK
from kpex.tool_version_constraints import Tool
from tests.common.magic import skip_without_magic

pytestmark = [allure.parent_suite('Unit Tests'), allure.tag('MAGIC')]

SUPPORTED = '99.0.0'


def run_with(monkeypatch: pytest.MonkeyPatch, pdk_root: Path, version: Optional[str], required: Optional[str]):
    """
    :param version: the version of the installed MAGIC, None without one
    :param required: the value of KPEX_TESTS_REQUIRE_MAGIC, None if it isn't set
    """
    monkeypatch.setenv('PDK_ROOT', str(pdk_root))
    monkeypatch.delenv('KPEX_TESTS_REQUIRE_MAGIC', raising=False)
    if required is not None:
        monkeypatch.setenv('KPEX_TESTS_REQUIRE_MAGIC', required)
    with mock.patch.object(Tool, 'detect_version', return_value=None if version is None else Version(version)):
        skip_without_magic(PDK.SKY130A)


@pytest.fixture
def pdk_root(tmp_path: Path) -> Path:
    """
    An installation with the MAGIC files of sky130A only
    """
    magicrc = tmp_path / 'sky130A' / 'libs.tech' / 'magic' / 'sky130A.magicrc'
    magicrc.parent.mkdir(parents=True)
    magicrc.touch()
    return tmp_path


@pytest.mark.parametrize('required, outcome', [(None, pytest.skip.Exception), ('false', pytest.skip.Exception),
                                               ('true', pytest.fail.Exception)])
@pytest.mark.parametrize('version, has_pdk, reason', [
    (None, True, r'MAGIC .* is not installed \(found None\)'),
    ('8.3.1', True, r'MAGIC .* is not installed \(found 8\.3\.1\)'),
    (SUPPORTED, False, 'PDK_ROOT has no MAGIC files of sky130A'),
])
def test_missing_magic(monkeypatch: pytest.MonkeyPatch, pdk_root: Path, version: Optional[str], has_pdk: bool,
                       reason: str, required: Optional[str], outcome: Type[BaseException]):
    with pytest.raises(outcome, match=reason):
        run_with(monkeypatch, pdk_root if has_pdk else pdk_root / 'other', version, required)


@pytest.mark.parametrize('required', [None, 'false', 'true'])
def test_installed_magic(monkeypatch: pytest.MonkeyPatch, pdk_root: Path, required: Optional[str]):
    run_with(monkeypatch, pdk_root, SUPPORTED, required)


@pytest.mark.parametrize('required', ['', '1', 'True'])
def test_unknown_value_is_no_silent_skip(monkeypatch: pytest.MonkeyPatch, pdk_root: Path, required: str):
    with pytest.raises(ValueError, match="instead of 'true' or 'false'"):
        run_with(monkeypatch, pdk_root, None, required)
