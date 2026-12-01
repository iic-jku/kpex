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
from __future__ import annotations

from pathlib import Path
from typing import *
from unittest import mock

import allure
import pytest

import klayout.db as kdb

from kpex import pex25d
from kpex.fastercap.fastercap_model_generator import FasterCapModelBuilder, FasterCapModelGenerator
from kpex.fastercap.pex25d_exporter import FasterCapModelOptions
from kpex.fastercap.pex25d_model_builder import PEX25DFasterCapModelBuilder


def dielectric_prisms(text: str) -> Dict[str, List[Tuple[kdb.Region, int, int]]]:
    """The dielectric prisms of the FasterCap model of a PEX25D file, z in grid units"""
    scene = pex25d.resolve(pex25d.read_text(text.encode('utf-8')))
    with mock.patch.object(FasterCapModelBuilder, 'generate', autospec=True) as generate:
        PEX25DFasterCapModelBuilder(scene, FasterCapModelOptions()).build()
    return generate.call_args.args[0].dlayers


@allure.parent_suite("Unit Tests")
@allure.tag("Capacitance", "FasterCap")
def test_films_on_ground_plane_cover_the_field():
    prisms = dielectric_prisms('''PEX25D 1.0-rc1
UNITS LENGTH um GRID 0.001
GROUND_PLANE gp Z_OFFSETS -0.1 0.0
METAL M1 Z_OFFSETS 0.65 0.90
DIELECTRIC_BACKGROUND air PERMITTIVITY 1.0
DIELECTRIC_CONFORMAL ox WRAPS gp PERMITTIVITY 4.1 THICKNESS_OVER_WRAPPED 0.25 \\
    THICKNESS_BESIDE_WRAPPED 0.05 THICKNESS_ON_FIELD 0
DIELECTRIC_CONFORMAL nit WRAPS ox PERMITTIVITY 7.0 THICKNESS_OVER_WRAPPED 0.05 \\
    THICKNESS_BESIDE_WRAPPED 0 THICKNESS_ON_FIELD 0
CONDUCTOR w1 net0
BOX CONDUCTOR w1 LAYER M1 LL 0.0 0.0 UR 0.14 1.4
DOMAIN_BOX LL -1.0 -1.0 0.0 UR 1.14 2.4 1.9
''')

    # grown up from the ground plane's bottom face, but not sideways past the field
    field = kdb.Region(kdb.Box(-1000, -1000, 1140, 2400))
    for name, zhigh in (('ox', 250), ('nit', 300)):
        assert [(zlow, ztop) for _, zlow, ztop in prisms.get(name, [])] == [(-100, zhigh)], name
        (region, _, _), = prisms[name]
        assert (region ^ field).is_empty(), name


def exported_files(text: str, target: str, directory: Path) -> Dict[str, str]:
    scene = pex25d.resolve(pex25d.read_text(text.encode('utf-8')))
    paths = pex25d.export(scene, target, str(directory))
    return {Path(path).name: Path(path).read_text(encoding='utf-8') for path in paths}


@allure.parent_suite("Unit Tests")
@allure.tag("Capacitance", "FasterCap")
@pytest.mark.parametrize('target', ['fastercap', 'stl'])
def test_length_unit_does_not_scale_the_exported_geometry(target: str, tmp_path: Path):
    # #658: nm coordinates were written as µm, and the 8 µm field margin became 8 nm
    scenes = {
        'um': ('um GRID 0.001', '-0.4 0', '1 1.4', '1 1'),
        'nm': ('nm GRID 1', '-400 0', '1000 1400', '1000 1000'),
        'm': ('m GRID 1e-9', '-0.0000004 0', '0.000001 0.0000014', '0.000001 0.000001'),
    }
    exported: Dict[str, Dict[str, str]] = {}
    for unit, (units, ground, metal, upper_right) in scenes.items():
        text = f'''PEX25D 1.0-rc1
UNITS LENGTH {units}
GROUND_PLANE subs Z_OFFSETS {ground}
METAL met1 Z_OFFSETS {metal}
DIELECTRIC_BACKGROUND ox PERMITTIVITY 3.9
CONDUCTOR A a
BOX CONDUCTOR A LAYER met1 LL 0 0 UR {upper_right}
'''
        exported[unit] = exported_files(text, target, tmp_path / unit)
    assert exported['nm'] == exported['um']
    assert exported['m'] == exported['um']
    if target == 'stl':
        vertices = [tuple(float(v) for v in line.split()[1:])
                    for line in exported['um']['cond_subs.stl'].splitlines()
                    if line.strip().startswith('vertex')]
        assert (min(v[0] for v in vertices), max(v[0] for v in vertices)) == (-8.0, 9.0)
        assert (min(v[2] for v in vertices), max(v[2] for v in vertices)) == (-0.4, 0.0)


@allure.parent_suite("Unit Tests")
@pytest.mark.parametrize('outer_film', [False, True])
def test_legalized_fastercap_material_has_no_notch_beside_planarizing_film(outer_film: bool):
    text = """PEX25D 1.0-rc1
UNITS LENGTH um GRID 0.001
GROUND_PLANE subs Z_OFFSETS -0.4 0
METAL met1 Z_OFFSETS 1.0 1.4
DIELECTRIC_BACKGROUND air PERMITTIVITY 1.0
DIELECTRIC_CONFORMAL inner WRAPS met1 PERMITTIVITY 4.0 THICKNESS_OVER_WRAPPED 0.1 THICKNESS_BESIDE_WRAPPED 0.2 THICKNESS_ON_FIELD 0.8
CONDUCTOR A a
BOX CONDUCTOR A LAYER met1 LL 0 0 UR 1 1
"""
    if outer_film:
        text += ('DIELECTRIC_CONFORMAL outer WRAPS inner PERMITTIVITY 6.0 '
                 'THICKNESS_OVER_WRAPPED 0.1 THICKNESS_BESIDE_WRAPPED 0.1 THICKNESS_ON_FIELD 1.0\n')
    scene = pex25d.resolve(pex25d.read_text(text.encode('utf-8')))
    sections: Dict[float, Dict[str, kdb.Region]] = {}
    original = FasterCapModelGenerator.finish_z

    def record(model: FasterCapModelGenerator):
        original(model)
        # Observe the actual legalized model, not an occupancy rule copied into
        # this test. Each state owns the slab from this z to the next event.
        sections[model.z] = {name: region.dup() for name, region in model.state.items()}

    with mock.patch.object(FasterCapModelGenerator, 'finish_z', record):
        model = PEX25DFasterCapModelBuilder(scene, FasterCapModelOptions()).build()
    point = kdb.DPoint(1.1, 0.5).to_itype(model.dbu)
    # Immediately below/at/above the over-metal top and the higher field top.
    # The outer film must not steal the overlapping inner film's material.
    for z in (1.499, 1.5, 1.501, 1.799, 1.8, 1.801, 1.999, 2.0):
        current = sections[max(level for level in sections if level <= z)]
        owners = [name for name, region in current.items()
                  if any(poly.inside(point) for poly in region.each_merged())]
        expected = ['-inner'] if z < 1.8 else ['-outer'] if outer_film and z < 2 else []
        assert owners == expected, (outer_film, z, owners)


@allure.parent_suite("Unit Tests")
def test_fastercap_scene_without_background_is_rejected():
    from kpex.plugin_api.v1 import ExportError
    from tests.pex25d.pex25d_fixtures import MINIMAL
    scene = pex25d.resolve(pex25d.read_text(MINIMAL.encode('utf-8')))
    scene.ClearField('background')
    with pytest.raises(ExportError, match='declares no background dielectric'):
        PEX25DFasterCapModelBuilder(scene, FasterCapModelOptions()).build()


@allure.parent_suite("Unit Tests")
def test_fastercap_empty_scene_is_rejected():
    from kpex.plugin_api.v1 import ExportError
    # An explicit domain bounds unbounded materials but is not itself geometry.
    from tests.pex25d.pex25d_fixtures import MINIMAL
    scene = pex25d.resolve(pex25d.read_text(MINIMAL.encode('utf-8')))
    for field in ('conductors', 'ground_plane', 'dielectrics'):
        scene.ClearField(field)
    with pytest.raises(ExportError, match='produced no geometry'):
        PEX25DFasterCapModelBuilder(scene, FasterCapModelOptions()).build()
