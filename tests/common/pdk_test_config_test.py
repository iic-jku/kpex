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
Which simulations run is decided by the installed PDK, here made up: as a checkout of the PDK, whose
Verilog-A models aren't compiled, or as an installation
"""

from pathlib import Path
import shutil
from typing import *

import allure
import pytest

from tests.common.pdk_test_config import PDKName, PDKTestConfig

pytestmark = [allure.parent_suite('Unit Tests'), allure.tag('Simulation')]

CONFIG = PDKTestConfig(PDKName.IHP_SG13G2)
MODELS = ('psp103', 'cap_cmomf')


@pytest.fixture
def libs_tech(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """
    A checkout of the PDK, with the lines of its files that load compiled models
    """
    monkeypatch.setenv('PDK_ROOT', str(tmp_path))
    path = tmp_path / CONFIG.name / 'libs.tech'
    for name in (*MODELS, 'juncap200'):  # NOTE: the last one is only included by another one, nothing loads it
        source = path / 'verilog-a' / name / f'{name}.va'
        source.parent.mkdir(parents=True)
        source.touch()
    for simulator in ('ngspice', 'vacask'):
        (path / simulator / 'models').mkdir(parents=True)
    (path / 'ngspice' / '.spiceinit').write_text(
        '* add OSDI\n' + ''.join(f"osdi  '$PDK_ROOT/$PDK/libs.tech/ngspice/osdi/{name}.osdi'\n" for name in MODELS),
        encoding='utf-8')
    # The last two come with VACASK, so the PDK never has them
    (path / 'vacask' / 'models' / 'common.lib').write_text(
        ''.join(f'load "{name}.osdi"\n' for name in (*MODELS, 'spice/resistor', 'vbic_1p3_5t')), encoding='utf-8')
    return path


def compile_models(libs_tech: Path, simulator: str, *names: str):
    osdi = libs_tech / simulator / 'osdi'
    osdi.mkdir()
    for name in names:
        (osdi / f'{name}.osdi').touch()


def skip_reason(*simulators: str) -> Optional[str]:
    """
    :return: why a test of these simulators is skipped, None if it runs
    """
    mark = CONFIG.requires_simulator_models(*simulators).mark
    return mark.kwargs['reason'] if any(mark.args) else None


@pytest.mark.parametrize('simulator', ['ngspice', 'vacask'])
def test_simulations_need_the_compiled_models(libs_tech: Path, simulator: str):
    reason = skip_reason(simulator)
    assert reason is not None
    assert f'{simulator}/osdi/psp103.osdi' in reason and f'{simulator}/osdi/cap_cmomf.osdi' in reason
    assert 'juncap200' not in reason and 'resistor' not in reason and 'vbic' not in reason


@pytest.mark.parametrize('simulator', ['ngspice', 'vacask'])
def test_simulations_run_with_the_compiled_models(libs_tech: Path, simulator: str):
    compile_models(libs_tech, simulator, *MODELS)
    assert skip_reason(simulator) is None


@pytest.mark.parametrize('simulator', ['ngspice', 'vacask'])
def test_simulations_need_the_compiled_models_without_their_sources(libs_tech: Path, simulator: str):
    # An installation can leave out the sources. By its .spiceinit, the PDK still has the models itself
    shutil.rmtree(libs_tech / 'verilog-a')
    compile_models(libs_tech, simulator, 'psp103')
    reason = skip_reason(simulator)
    assert reason is not None and f'{simulator}/osdi/cap_cmomf.osdi' in reason
    assert 'psp103' not in reason and 'vbic' not in reason
    (libs_tech / simulator / 'osdi' / 'cap_cmomf.osdi').touch()
    assert skip_reason(simulator) is None


def test_reason_names_only_what_is_missing(libs_tech: Path):
    compile_models(libs_tech, 'ngspice', *MODELS)
    compile_models(libs_tech, 'vacask', 'psp103')
    reason = skip_reason('vacask', 'ngspice')
    assert reason is not None and 'vacask/osdi/cap_cmomf.osdi' in reason
    assert 'psp103' not in reason and 'ngspice' not in reason


def test_simulations_need_the_models_of_the_simulator(libs_tech: Path, monkeypatch: pytest.MonkeyPatch):
    compile_models(libs_tech, 'ngspice', *MODELS)
    (libs_tech / 'vacask').rename(libs_tech / 'other')
    reason = skip_reason('ngspice', 'vacask')
    assert reason is not None and 'vacask' in reason and 'ngspice' not in reason
    monkeypatch.delenv('PDK_ROOT')
    reason = skip_reason('ngspice', 'vacask')
    assert reason is not None and 'vacask' in reason and 'ngspice' in reason


def test_simulations_run_with_models_that_need_no_compilation(libs_tech: Path):
    # As sky130A and gf180mcuD: neither a .spiceinit nor Verilog-A sources
    (libs_tech / 'ngspice' / '.spiceinit').unlink()
    (libs_tech / 'verilog-a').rename(libs_tech / 'other')
    assert skip_reason('ngspice') is None
