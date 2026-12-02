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

"""A simple dielectric band cannot define conformal top, side and field growth."""

from pathlib import Path
from typing import Tuple

import allure
import pytest

from kpex.pex25d import read_text, resolve, validate
from kpex.pex25d.diagnostics import DiagnosticsReport
from kpex.pex25d.pex25d_cli import Pex25DCLI
from kpex.pex25d.resolver import ResolveError
from tests.common.cli_runner import run_cli
from tests.pex25d.pex25d_fixtures import MINIMAL

pytestmark = allure.parent_suite('Unit Tests')


def film_on_band(thicknesses: Tuple[float, float, float] = (0.2, 0.1, 0.1)) -> str:
    over, beside, field = thicknesses
    return (MINIMAL + f'DIELECTRIC_CONFORMAL top WRAPS ild PERMITTIVITY 7 '
            f'THICKNESS_OVER_WRAPPED {over} THICKNESS_BESIDE_WRAPPED {beside} '
            f'THICKNESS_ON_FIELD {field}\n')


@pytest.mark.parametrize('strict', [False, True])
@pytest.mark.parametrize('thicknesses', [(0, 0, 0), (0.2, 0, 0), (0, 0.1, 0), (0, 0, 0.1), (0.2, 0.1, 0.1)])
def test_band_wrap_is_invalid_independently_of_positive_thicknesses(strict: bool,
                                                                  thicknesses: Tuple[float, float, float]):
    # Zero thickness does not make an undefined supporting surface meaningful.
    message = read_text(film_on_band(thicknesses).encode('utf-8'), with_source_refs=True)
    report = DiagnosticsReport()
    validate(message, report=report, strict=strict)
    matches = [item for item in report.diagnostics if item.code == 'PEX25D-E0218']
    assert len(matches) == 1
    assert "'top'" in matches[0].message and "'ild'" in matches[0].message
    assert matches[0].source is not None


def test_resolution_does_not_produce_an_ambiguous_scene():
    report = DiagnosticsReport()
    with pytest.raises(ResolveError):
        resolve(read_text(film_on_band().encode('utf-8')), report=report)
    assert [item.code for item in report.diagnostics] == ['PEX25D-E0218']


def test_programmatic_scene_receives_the_same_semantic_diagnostic():
    scene = resolve(read_text(film_on_band().replace('top WRAPS ild', 'top WRAPS met2').encode('utf-8')))
    top = next(item for item in scene.dielectrics if item.name == 'top')
    top.wraps, top.root, top.wrap_depth = 'ild', 'met1', 3
    ordered = sorted(scene.dielectrics, key=lambda item: item.wrap_depth)
    del scene.dielectrics[:]
    scene.dielectrics.extend(ordered)
    report = DiagnosticsReport()
    validate(scene, report=report)
    assert [item.code for item in report.diagnostics] == ['PEX25D-E0218']


@pytest.mark.parametrize('strict', [False, True])
def test_validate_cli_rejects_band_wrap_before_export(tmp_path: Path, strict: bool):
    path = tmp_path / 'band.pex25d'
    path.write_text(film_on_band(), encoding='utf-8')
    code, output = run_cli(Pex25DCLI().main, ['pex25d', 'validate', str(path), *(['--strict'] if strict else [])])
    assert code == 1, output
    assert 'PEX25D-E0218' in output


@pytest.mark.parametrize('operation', ['resolve', 'validate'])
def test_unsupported_wrap_preserves_independent_thickness_diagnostic(operation: str):
    # Both faults must be visible in one attempt; unsupported growth geometry
    # must not conceal a separately invalid negative thickness.
    message = read_text(film_on_band((-0.2, 0.1, 0.1)).encode('utf-8'))
    report = DiagnosticsReport()
    if operation == 'resolve':
        with pytest.raises(ResolveError):
            resolve(message, report=report)
    else:
        validate(message, report=report)
    assert {item.code for item in report.diagnostics} == {'PEX25D-E0216', 'PEX25D-E0218'}


def test_indirect_chain_reports_the_unsupported_parent_relation():
    text = film_on_band() + ('DIELECTRIC_CONFORMAL outer WRAPS top PERMITTIVITY 7 '
                            'THICKNESS_OVER_WRAPPED 0.1 THICKNESS_BESIDE_WRAPPED 0.1 '
                            'THICKNESS_ON_FIELD 0\n')
    report = validate(read_text(text.encode('utf-8')))
    assert [item.code for item in report.diagnostics] == ['PEX25D-E0218']
    assert "'top'" in report.diagnostics[0].message and "'ild'" in report.diagnostics[0].message
