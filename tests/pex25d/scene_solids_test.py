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
The grown solids of plugin API v1, checked against the PEX25D geometry rules.

Most cases ask which material the occupancy rule leaves at a grid cell, with
the rule evaluated here as the specification states it, so that they do not
depend on how the solids are split into prisms.
"""

from __future__ import annotations

from decimal import Decimal
from fractions import Fraction
import math
from typing import *

import allure
import klayout.db as kdb
import pytest

from kpex import pex25d
from kpex.pex25d.electrical import BodyKind, ElectricalBody
from kpex.plugin_api.v1 import ExportError, SceneSolids, SolidKind, scene_solids

STACK = '''PEX25D 1.0-rc1
UNITS LENGTH um GRID 0.001
GROUND_PLANE subs Z_OFFSETS -0.4 0.0
METAL met1 Z_OFFSETS 1.0 1.4
DIELECTRIC_BACKGROUND air PERMITTIVITY 1.0
DIELECTRIC_SIMPLE fox WRAPS subs PERMITTIVITY 3.9 BETWEEN subs met1
CONDUCTOR A a
BOX CONDUCTOR A LAYER met1 LL 0.0 0.0 UR 1.0 1.0
'''


def resolve(text: str) -> Any:
    return pex25d.resolve(pex25d.read_text(text.encode('utf-8')))


def solids_of(text: str, field_margin_um: float = 8.0) -> SceneSolids:
    return scene_solids(resolve(text), field_margin_um=field_margin_um)


def film(name: str, wraps: str, over: float, beside: float, on_field: float) -> str:
    return (f'DIELECTRIC_CONFORMAL {name} WRAPS {wraps} PERMITTIVITY 5.0 '
            f'THICKNESS_OVER_WRAPPED {over} THICKNESS_BESIDE_WRAPPED {beside} '
            f'THICKNESS_ON_FIELD {on_field}\n')


def material_at(solids: SceneSolids, x: int, y: int, z: int) -> Optional[str]:
    """The occupancy rule: the first solid claiming the grid cell at (x, y, z) occupies it."""
    cell = kdb.Region(kdb.Box(x, y, x + 1, y + 1))
    for solid in solids.solids:
        for prism in solid.prisms:
            if prism.zlow <= z < prism.zhigh and (cell - prism.region).is_empty():
                return solid.name
    return None


def column(solids: SceneSolids, x: int, y: int, zs: Iterable[int]) -> List[Optional[str]]:
    return [material_at(solids, x, y, z) for z in zs]


@allure.parent_suite("Unit Tests")
@allure.tag("PEX25D", "Plugin API")
@pytest.mark.parametrize('unit, grid, scale', [('um', '0.001', '1'), ('nm', '1', '1000'),
                                               ('m', '1e-9', '0.000001')])
def test_length_unit_and_grid_give_the_grid_in_um(unit: str, grid: str, scale: str):
    # One scene written in each length unit: the same grid, field and solids (#658).
    def length(um: str) -> str:
        return format(Decimal(um) * Decimal(scale), 'f')

    text = (f'PEX25D 1.0-rc1\nUNITS LENGTH {unit} GRID {grid}\n'
            f'GROUND_PLANE subs Z_OFFSETS {length("-0.4")} 0\n'
            f'METAL met1 Z_OFFSETS {length("1.0")} {length("1.4")}\n'
            f'DIELECTRIC_BACKGROUND air PERMITTIVITY 1.0\nCONDUCTOR A a\n'
            f'BOX CONDUCTOR A LAYER met1 LL 0 0 UR {length("1.0")} {length("1.0")}\n')
    solids = solids_of(text)
    assert solids.grid_um == Fraction(1, 1000)
    assert solids.field == kdb.Box(-8000, -8000, 9000, 9000)
    assert [(p.region.bbox(), p.zlow, p.zhigh) for s in solids.solids for p in s.prisms] == [
        (kdb.Box(-8000, -8000, 9000, 9000), -400, 0),
        (kdb.Box(0, 0, 1000, 1000), 1000, 1400),
    ]


@allure.parent_suite("Unit Tests")
@allure.tag("PEX25D", "Plugin API")
@pytest.mark.parametrize('length, numerator, denominator, message', [
    ('LENGTH_UNIT_UNSPECIFIED', 1, 1000, 'none of um, nm and m'),
    ('LENGTH_UNIT_UM', 0, 1000, 'not positive'),
    ('LENGTH_UNIT_UM', 1, 0, 'not positive'),
    ('LENGTH_UNIT_UM', -1, 1000, 'not positive'),
])
def test_scene_without_a_usable_grid_is_rejected(length: str, numerator: int, denominator: int,
                                                 message: str):
    scene = resolve(STACK)
    scene.units.length = getattr(scene.units, length)
    scene.units.grid_numerator, scene.units.grid_denominator = numerator, denominator
    with pytest.raises(ExportError, match=message):
        scene_solids(scene, field_margin_um=8.0)


@allure.parent_suite("Unit Tests")
@allure.tag("PEX25D", "Plugin API")
@pytest.mark.parametrize('margin_um, margin', [
    (0, 0),           # the finite geometry itself
    (0.0019, 2),      # just below a grid multiple: rounded up, never short of the margin
    (0.002, 2),       # on the grid
    (0.0021, 3),      # just above: rounded up
    (0.0025, 3),      # a tie: round() would give the even 2
    (0.1, 100),       # the binary approximation of 0.1 is above 0.1, and would give 101
    (8, 8000),
])
def test_field_of_a_scene_without_domain_is_its_finite_geometry_grown_by_the_margin(
        margin_um: float, margin: int):
    solids = solids_of(STACK, field_margin_um=margin_um)
    assert solids.field == kdb.Box(0, 0, 1000, 1000).enlarged(margin)


@allure.parent_suite("Unit Tests")
@allure.tag("PEX25D", "Plugin API")
@pytest.mark.parametrize('domain, field', [
    ('DOMAIN_BOX LL -2 -3 0 UR 4 5 3', kdb.Box(-2000, -3000, 4000, 5000)),
    ('DOMAIN_MARGIN X 2 Y 3 Z 1', kdb.Box(-2000, -3000, 3000, 4000)),
])
def test_field_of_a_scene_with_domain_ignores_the_margin(domain: str, field: kdb.Box):
    for margin_um in (0.0, 100.0):
        assert solids_of(STACK + domain + '\n', field_margin_um=margin_um).field == field


@allure.parent_suite("Unit Tests")
@allure.tag("PEX25D", "Plugin API")
@pytest.mark.parametrize('margin_um', [-0.001, math.nan, math.inf, True, '8'])
def test_invalid_field_margin_is_rejected(margin_um: Any):
    with pytest.raises(ExportError, match="'field_margin_um' must be a finite number >= 0"):
        solids_of(STACK, field_margin_um=margin_um)


@allure.parent_suite("Unit Tests")
@allure.tag("PEX25D", "Plugin API")
def test_scene_with_neither_domain_nor_finite_geometry_is_rejected():
    text = STACK.replace('BOX CONDUCTOR A LAYER met1 LL 0.0 0.0 UR 1.0 1.0\n', '')
    with pytest.raises(ExportError, match='neither a domain nor finite geometry'):
        solids_of(text)


@allure.parent_suite("Unit Tests")
@allure.tag("PEX25D", "Plugin API")
def test_solids_are_listed_by_precedence_with_their_identity():
    text = (STACK.replace('CONDUCTOR A a\n', 'CONDUCTOR A a\nCONDUCTOR B FLOATING\n')
            + 'METAL met2 Z_OFFSETS 2.0 2.4\n'
            + 'BOX CONDUCTOR A LAYER met2 LL 0.0 0.0 UR 1.0 1.0\n'
            + 'BOX CONDUCTOR B LAYER met1 LL 2.0 0.0 UR 3.0 1.0\n'
            # in the file before what it wraps; the scene lists it by wrap depth
            + film('cap', 'lint', 0.1, 0.1, 0.3) + film('lint', 'met1', 0.1, 0.1, 0.05))
    scene = resolve(text)
    before = scene.SerializeToString(deterministic=True)
    solids = scene_solids(scene, field_margin_um=8.0)
    assert [(s.kind, s.name) for s in solids.solids] == [
        (SolidKind.GROUND_PLANE, 'subs'),
        (SolidKind.CONDUCTOR, 'A'),
        (SolidKind.CONDUCTOR, 'A'),
        (SolidKind.CONDUCTOR, 'B'),
        (SolidKind.DIELECTRIC, 'fox'),
        (SolidKind.DIELECTRIC, 'lint'),
        (SolidKind.DIELECTRIC, 'cap'),
    ]
    ground, a1, a2, b, *dielectrics = solids.solids
    assert ground.body == ElectricalBody(BodyKind.NET, 'subs')
    assert [(s.body, s.conductor.name, s.conductor_region.layer) for s in (a1, a2, b)] == [
        (ElectricalBody(BodyKind.NET, 'a'), 'A', 'met1'),
        (ElectricalBody(BodyKind.NET, 'a'), 'A', 'met2'),
        (ElectricalBody(BodyKind.FLOATING_BODY, 'B'), 'B', 'met1'),
    ]
    assert [s.dielectric.name for s in dielectrics] == ['fox', 'lint', 'cap']
    assert scene.SerializeToString(deterministic=True) == before


@allure.parent_suite("Unit Tests")
@allure.tag("PEX25D", "Plugin API")
@pytest.mark.parametrize('cap_on_field, top', [
    (0.3, 1300),
    (0.1, 1100),
    (0.05, 1050),  # equal to the inner film's: nothing of cap left on the field
])
def test_field_extent_of_a_film_on_a_field_covering_film_is_cumulative(cap_on_field: float, top: int):
    # kpex-plugin-gmsh#5 grew the inner film's field slab by THICKNESS_OVER_WRAPPED instead
    solids = solids_of(STACK + film('lint', 'met1', 0.1, 0.1, 0.05)
                       + film('cap', 'lint', 0.1, 0.1, cap_on_field))
    field = column(solids, -3000, 500, (999, 1000, 1049, 1050, top - 1, top))
    assert field == ['fox', 'lint', 'lint', 'cap' if top > 1050 else None, 'cap' if top > 1050 else 'lint', None]
    # Over and beside the metal, the films add up along the chain
    assert column(solids, 500, 500, (1399, 1400, 1499, 1500, 1599, 1600)) == \
           ['A', 'lint', 'lint', 'cap', 'cap', None]
    assert column(solids, 1050, 500, (1000, 1499, 1500, 1599, 1600)) == \
           ['lint', 'lint', 'cap', 'cap', None]
    assert column(solids, 1199, 500, (1599, 1600)) == ['cap', None]
    assert column(solids, 1200, 500, (1600,)) == [None]


@allure.parent_suite("Unit Tests")
@allure.tag("PEX25D", "Plugin API")
@pytest.mark.parametrize('on_field, field_top', [
    (0, 1000),     # a sidewall film: nothing on the field
    (0.3, 1300),   # below the film's top over the metal
    (0.5, 1500),   # at it
    (0.8, 1800),   # above it: the film beside the metal reaches the field top too
])
def test_film_beside_its_root_reaches_the_higher_of_its_tops(on_field: float, field_top: int):
    solids = solids_of(STACK + film('pl', 'met1', 0.1, 0.2, on_field))
    over_top = 1500
    top = max(over_top, field_top)
    for x in (1000, 1199):  # beside the metal, within the lateral growth
        assert column(solids, x, 500, (1000, top - 1, top)) == ['pl', 'pl', None], x
    assert column(solids, 500, 500, (1400, over_top - 1, over_top)) == ['pl', 'pl', None]
    assert column(solids, -3000, 500, (field_top - 1, field_top)) == \
           ['fox' if field_top == 1000 else 'pl', None]


@allure.parent_suite("Unit Tests")
@allure.tag("PEX25D", "Plugin API")
def test_film_on_a_layer_without_shapes_covers_the_field():
    text = STACK + 'METAL met2 Z_OFFSETS 2.0 2.4\n' + film('ox', 'met2', 0.1, 0.1, 0.2)
    solids = solids_of(text)
    assert column(solids, 500, 500, (1999, 2000, 2199, 2200)) == [None, 'ox', 'ox', None]
    ox = solids.solids[-1]
    assert [(p.region.bbox(), p.zlow, p.zhigh) for p in ox.prisms] == [(solids.field, 2000, 2200)]


@allure.parent_suite("Unit Tests")
@allure.tag("PEX25D", "Plugin API")
def test_film_on_the_ground_plane_grows_into_its_openings():
    text = (STACK.replace('DIELECTRIC_SIMPLE fox WRAPS subs PERMITTIVITY 3.9 BETWEEN subs met1\n', '')
            .replace('GROUND_PLANE subs Z_OFFSETS', 'GROUND_PLANE subs NET gnd Z_OFFSETS')
            + 'GROUND_CUTOUT subs OUTER -2 -2 3 -2 3 3 -2 3\n'
            + film('gox', 'subs', 0.3, 0.5, 0.2) + 'DOMAIN_BOX LL -4 -4 0 UR 5 5 3\n')
    solids = solids_of(text)
    assert column(solids, -3500, 500, (-400, -1, 0, 299, 300)) == ['subs', 'subs', 'gox', 'gox', None]
    # within 0.5 µm of the opening's edge, then the field film in the opening
    assert column(solids, -1501, 500, (-400, 299, 300)) == ['gox', 'gox', None]
    assert column(solids, -1500, 500, (-400, -201, -200)) == ['gox', 'gox', None]


@allure.parent_suite("Unit Tests")
@allure.tag("PEX25D", "Plugin API")
def test_lateral_growth_along_a_chain_is_the_summed_offset_from_the_root():
    # PEX25D defines the edge offsets only. At an acute corner, growing by each
    # film in turn differs from growing once by the sum, which the format
    # documentation and the resolver's geometry bounds use.
    text = (STACK.replace('BOX CONDUCTOR A LAYER met1 LL 0.0 0.0 UR 1.0 1.0',
                          'POLYGON CONDUCTOR A LAYER met1 OUTER 0 0 1 0 0 1')
            + film('f1', 'met1', 0.01, 0.03, 0) + film('f2', 'f1', 0.01, 0.043, 0))
    solids = solids_of(text)
    root = kdb.Region(kdb.Polygon([kdb.Point(0, 0), kdb.Point(1000, 0), kdb.Point(0, 1000)]))
    (f2,) = solids.solids[-1].prisms
    assert (f2.region ^ root.sized(73)).is_empty()
    assert not (f2.region ^ root.sized(30).sized(43)).is_empty()
    assert (f2.zlow, f2.zhigh) == (1000, 1420)


@allure.parent_suite("Unit Tests")
@allure.tag("PEX25D", "Plugin API")
def test_conformal_film_on_a_simple_band_is_rejected():
    # A band has neither sides nor a field, so PEX25D defines no growth on it
    text = (STACK + 'METAL met2 Z_OFFSETS 3.0 3.4\n'
            'DIELECTRIC_SIMPLE imd WRAPS met1 PERMITTIVITY 4.1 BETWEEN met1 met2\n'
            + film('top', 'met2', 0.2, 0.1, 0.1))
    # The resolver now rejects this relation. A directly supplied scene must
    # still be rejected by the exporter without relying on prior validation.
    scene = resolve(text)
    top = next(item for item in scene.dielectrics if item.name == 'top')
    top.wraps = 'imd'
    with pytest.raises(ExportError, match="'top' wraps the simple dielectric 'imd'"):
        scene_solids(scene, field_margin_um=8.0)


@allure.parent_suite("Unit Tests")
@allure.tag("PEX25D", "Plugin API")
def test_film_rooted_on_an_undeclared_profile_is_rejected():
    scene = resolve(STACK + film('lint', 'met1', 0.1, 0.1, 0.05))
    scene.dielectrics[-1].wraps = 'met9'
    with pytest.raises(ExportError, match="'lint' is rooted on 'met9'"):
        scene_solids(scene, field_margin_um=8.0)


@allure.parent_suite("Unit Tests")
@allure.tag("PEX25D", "Plugin API")
def test_band_without_height_has_no_prisms():
    scene = resolve(STACK)
    fox = scene.dielectrics[0]
    fox.zhigh = fox.zlow
    assert scene_solids(scene, field_margin_um=8.0).solids[-1].prisms == ()


@allure.parent_suite("Unit Tests")
@allure.tag("PEX25D", "Plugin API")
@pytest.mark.parametrize('films', [
    film('lint', 'met1', 0.1, 0.1, 0.05) + film('cap', 'lint', 0.1, 0.1, 0.3),
    film('pl', 'met1', 0.1, 0.2, 0.8),
    film('gox', 'subs', 0.3, 0.5, 0.2),
])
def test_prisms_of_a_solid_have_volume_and_do_not_overlap(films: str):
    solids = solids_of(STACK + films)
    for solid in solids.solids:
        for prism in solid.prisms:
            assert prism.zhigh > prism.zlow and not prism.region.is_empty(), solid.name
            assert (prism.region - kdb.Region(solids.field)).is_empty(), solid.name
        for i, first in enumerate(solid.prisms):
            for second in solid.prisms[i + 1:]:
                if first.zlow < second.zhigh and second.zlow < first.zhigh:
                    assert (first.region & second.region).is_empty(), solid.name


@allure.parent_suite("Unit Tests")
def test_field_with_zero_width_and_zero_margin_is_rejected():
    scene = resolve(STACK)
    scene.domain.geometry_bounds.upper_right.x = scene.domain.geometry_bounds.lower_left.x
    with pytest.raises(ExportError, match='export field .* has no area'):
        scene_solids(scene, field_margin_um=0)


@allure.parent_suite("Unit Tests")
def test_conductor_on_undeclared_layer_is_rejected():
    scene = resolve(STACK)
    scene.conductors[0].regions[0].layer = 'missing'
    with pytest.raises(ExportError, match="Conductor 'A'.*'missing'.*does not declare"):
        scene_solids(scene, field_margin_um=0)


@allure.parent_suite("Unit Tests")
def test_unknown_domain_origin_is_rejected():
    scene = resolve(STACK)
    scene.domain.origin = 123456
    with pytest.raises(ExportError, match='unknown origin 123456'):
        scene_solids(scene, field_margin_um=0)


@allure.parent_suite("Unit Tests")
@pytest.mark.parametrize('wrapped', [False, True])
def test_unknown_dielectric_kind_is_rejected_directly_and_through_wraps(wrapped: bool):
    scene = resolve(STACK + film('inner', 'met1', 0.1, 0.1, 0.1)
                    + film('outer', 'inner', 0.1, 0.1, 0.2))
    inner = next(item for item in scene.dielectrics if item.name == 'inner')
    inner.kind = 123456
    if wrapped:
        # A caller can pass a mutated resolved protobuf. Put the referencing
        # film first to exercise lookup of an invalid wrapped material.
        ordered = sorted(scene.dielectrics, key=lambda item: item.name != 'outer')
        del scene.dielectrics[:]
        scene.dielectrics.extend(ordered)
    with pytest.raises(ExportError, match=r"Dielectric 'inner' has no supported kind \(123456\)"):
        scene_solids(scene, field_margin_um=0)


@allure.parent_suite("Unit Tests")
def test_mutated_resolved_scene_with_cyclic_wraps_is_rejected():
    # Parsing rejects a cycle before export; this helper also accepts resolved
    # messages directly, so its defensive check must reject a later mutation.
    scene = resolve(STACK + film('inner', 'met1', 0.1, 0.1, 0.1)
                    + film('outer', 'inner', 0.1, 0.1, 0.2))
    next(item for item in scene.dielectrics if item.name == 'inner').wraps = 'outer'
    with pytest.raises(ExportError, match="WRAPS chain through 'inner' is cyclic"):
        scene_solids(scene, field_margin_um=0)
