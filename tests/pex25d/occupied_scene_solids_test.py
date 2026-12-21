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
The occupied solids of plugin API v1: the grown solids after the occupancy rule.

The reference is the rule as PEX25D states it, evaluated on the grown solids of
``scene_solids``: the first solid claiming a grid cell occupies it, and the
background fills what none claims.
"""

from __future__ import annotations

import itertools
from typing import *

import allure
import klayout.db as kdb
import pytest

from kpex import pex25d
from kpex.klayout.planar_geometry import region_covered
from kpex.plugin_api.v1 import (
    ExportError, OccupiedPrism, OccupiedSceneSolids, SolidKind, occupied_scene_solids, scene_solids,
)

from .pex25d_fixtures import MINIMAL, film, first_claiming_solid

STACK = '''PEX25D 1.0-rc1
UNITS LENGTH um GRID 0.001
GROUND_PLANE subs Z_OFFSETS -0.4 0.0
METAL met1 Z_OFFSETS 1.0 1.4
DIELECTRIC_BACKGROUND air PERMITTIVITY 1.0
DIELECTRIC_SIMPLE fox WRAPS subs PERMITTIVITY 3.9 BETWEEN subs met1
CONDUCTOR A a
BOX CONDUCTOR A LAYER met1 LL 0.0 0.0 UR 1.0 1.0
'''

# Conductor X on two touching layers inside the fox band: the band's cross-section is
# the same over both, and only changes above and below them
STACKED = (STACK + 'METAL m0a Z_OFFSETS 0.5 0.6\nMETAL m0b Z_OFFSETS 0.6 0.7\nCONDUCTOR X x\n'
           'BOX CONDUCTOR X LAYER m0a LL 2.0 0.0 UR 3.0 1.0\nBOX CONDUCTOR X LAYER m0b LL 2.0 0.0 UR 3.0 1.0\n')

GROUND_FILM = (STACK.replace('DIELECTRIC_SIMPLE fox WRAPS subs PERMITTIVITY 3.9 BETWEEN subs met1\n', '')
               .replace('GROUND_PLANE subs Z_OFFSETS', 'GROUND_PLANE subs NET gnd Z_OFFSETS')
               + 'GROUND_CUTOUT subs OUTER -2 -2 3 -2 3 3 -2 3\n'
               + film('gox', 'subs', 0.3, 0.5, 0.2) + 'DOMAIN_BOX LL -4 -4 0 UR 5 5 3\n')

# A triangular trace in a laminate whose footprint ends across the trace's sloped
# edge: the edges cross at x = 1 µm, y = 0.4666… µm, between grid points
SLOPED_TRACE_IN_SLAB = '''PEX25D 1.0 REQUIRES CAPABILITIES FINITE_REFERENCE,DIELECTRIC_SLABS,DIELECTRIC_SLAB_FOOTPRINTS
UNITS LENGTH um GRID 0.1
ELECTRICAL_REFERENCE EXTERIOR OPEN
DIELECTRIC_BACKGROUND air PERMITTIVITY 1
METAL copper Z_OFFSETS 2 3
CONDUCTOR A SIG
POLYGON CONDUCTOR A LAYER copper OUTER 0 0 3 0 0 0.7
DIELECTRIC_SLAB core PERMITTIVITY 4.5 Z_OFFSETS 2 3 OUTER 0 0 1 0 1 1 0 1
DOMAIN_MARGIN X 1 Y 1 Z 1
'''


def resolve(text: str) -> Any:
    return pex25d.resolve(pex25d.read_text(text.encode('utf-8')))


def hulls(polygons: Iterable[kdb.Polygon]) -> List[Tuple[Tuple[int, int], ...]]:
    """The hulls of the polygons as drawn, in order"""
    return sorted(tuple((point.x, point.y) for point in polygon.each_point_hull()) for polygon in polygons)


def occupied_at(occupied: OccupiedSceneSolids, x: int, y: int, z: int) -> List[str]:
    """The solids occupying the grid cell at (x, y, z)."""
    cell = kdb.Region(kdb.Box(x, y, x + 1, y + 1))
    return [solid.solid.name for solid in occupied.solids for prism in solid.prisms
            if prism.zlow <= z < prism.zhigh and (cell - prism.region).is_empty()]


def all_prisms(occupied: OccupiedSceneSolids) -> List[OccupiedPrism]:
    return [prism for solid in occupied.solids for prism in solid.prisms]


@allure.parent_suite("Unit Tests")
@allure.tag("PEX25D", "Plugin API")
@pytest.mark.parametrize('text', [
    STACK,
    STACK + film('lint', 'met1', 0.1, 0.1, 0.05) + film('cap', 'lint', 0.1, 0.1, 0.3),
    STACK + film('pl', 'met1', 0.1, 0.2, 0.8),
    STACKED,
    GROUND_FILM,
    MINIMAL,
], ids=['band', 'film-chain', 'film-above-field', 'stacked-layers', 'ground-cutout-film', 'two-nets-domain'])
def test_axis_parallel_scene_is_partitioned_by_the_occupancy_rule(text: str):
    scene = resolve(text)
    before = scene.SerializeToString(deterministic=True)
    grown = scene_solids(scene, field_margin_um=8.0)
    occupied = occupied_scene_solids(scene, field_margin_um=8.0)
    assert scene.SerializeToString(deterministic=True) == before
    assert occupied.grid_um == grown.grid_um and occupied.field == grown.field
    assert [(s.solid.kind, s.solid.name, s.solid.body) for s in occupied.solids] == \
        [(s.kind, s.name, s.body) for s in grown.solids] + [(SolidKind.BACKGROUND, scene.background.name, None)]

    field = kdb.Region(occupied.field)
    prisms = all_prisms(occupied)
    for prism in prisms:
        assert occupied.zlow <= prism.zlow < prism.zhigh <= occupied.zhigh
        assert not prism.region.is_empty() and (prism.region - field).is_empty()
        # Without edges off the grid axes, every cross-section is exact
        assert prism.preceding == () and (prism.footprint ^ prism.region).is_empty()
    for first, second in itertools.combinations(prisms, 2):
        if first.zlow < second.zhigh and second.zlow < first.zhigh:
            assert (first.region & second.region).is_empty()
    volume = sum(prism.region.area() * (prism.zhigh - prism.zlow) for prism in prisms)
    assert volume == occupied.field.area() * (occupied.zhigh - occupied.zlow)

    # Probe every cell where the claims change: the grid lines through each prism's
    # bounding box, just inside it, at the bottom and top slab of each prism
    xs = {x for prism in prisms for x in (prism.region.bbox().left, prism.region.bbox().right - 1)}
    ys = {y for prism in prisms for y in (prism.region.bbox().bottom, prism.region.bbox().top - 1)}
    zs = {z for prism in prisms for z in (prism.zlow, prism.zhigh - 1)}
    background = scene.background.name
    for x, y, z in itertools.product(sorted(xs), sorted(ys), sorted(zs)):
        expected = first_claiming_solid(grown, x, y, z) or background
        assert occupied_at(occupied, x, y, z) == [expected], (x, y, z)


@allure.parent_suite("Unit Tests")
@allure.tag("PEX25D", "Plugin API")
def test_background_is_the_last_solid_and_fills_what_no_solid_claims():
    occupied = occupied_scene_solids(resolve(STACK), field_margin_um=8.0)
    *_, background = occupied.solids
    assert background.solid.kind is SolidKind.BACKGROUND
    assert background.solid.name == 'air' and background.solid.background.permittivity == 1.0
    assert background.solid.dielectric is None and background.solid.body is None
    field = kdb.Region(occupied.field)
    assert [(p.zlow, p.zhigh, (p.region ^ (field - kdb.Region(kdb.Box(0, 0, 1000, 1000)))).is_empty())
            for p in background.prisms[:1]] == [(1000, 1400, True)]
    assert [(p.zlow, p.zhigh, (p.region ^ field).is_empty()) for p in background.prisms[1:]] == [
        (1400, 9400, True)]


@allure.parent_suite("Unit Tests")
@allure.tag("PEX25D", "Plugin API")
def test_scene_without_background_is_rejected():
    scene = resolve(STACK)
    scene.ClearField('background')
    with pytest.raises(ExportError, match='no background'):
        occupied_scene_solids(scene, field_margin_um=8.0)


@allure.parent_suite("Unit Tests")
@allure.tag("PEX25D", "Plugin API")
@pytest.mark.parametrize('extra, margin_um, heights', [
    # Without a domain, the field margin above the highest solid, rounded up to the grid
    ('', 8.0, (-400, 9400)),
    ('', 0.0, (-400, 1400)),
    ('', 0.0005, (-400, 1401)),
    # DOMAIN_MARGIN starts at the ground plane's top: the stack still holds the ground plane
    ('DOMAIN_MARGIN X 1 Y 1 Z 1\n', 8.0, (-400, 2400)),
    # A domain box keeps its own faces where they lie outside the solids ...
    ('DOMAIN_BOX LL -2 -2 -1 UR 3 3 5\n', 8.0, (-1000, 5000)),
    ('DOMAIN_BOX LL -2 -2 0 UR 3 3 1.4\n', 8.0, (-400, 1400)),
    # ... and never cuts a solid: the band from the bottom of met1 to that of met2 reaches above the box
    ('METAL met2 Z_OFFSETS 2.0 2.4\nDIELECTRIC_SIMPLE ild WRAPS met1 PERMITTIVITY 4.1 BETWEEN met1 met2\n'
     'DOMAIN_BOX LL -2 -2 -1 UR 3 3 1.5\n', 8.0, (-1000, 2000)),
])
def test_stack_encloses_every_solid_and_the_domain_box(extra: str, margin_um: float, heights: Tuple[int, int]):
    scene = resolve(STACK + extra)
    occupied = occupied_scene_solids(scene, field_margin_um=margin_um)
    assert (occupied.zlow, occupied.zhigh) == heights
    highest = max(p.zhigh for s in scene_solids(scene, field_margin_um=margin_um).solids for p in s.prisms)
    assert highest <= occupied.zhigh


@allure.parent_suite("Unit Tests")
@allure.tag("PEX25D", "Plugin API")
def test_consecutive_slabs_with_the_same_cross_section_form_one_prism():
    occupied = occupied_scene_solids(resolve(STACKED), field_margin_um=8.0)
    fox, = [s for s in occupied.solids if s.solid.name == 'fox']
    x = kdb.Region(kdb.Box(2000, 0, 3000, 1000))
    field = kdb.Region(occupied.field)
    assert [(p.zlow, p.zhigh) for p in fox.prisms] == [(0, 500), (500, 700), (700, 1000)]
    assert [(p.region ^ expected).is_empty() for p, expected in zip(fox.prisms, (field, field - x, field))] \
        == [True] * 3


@allure.parent_suite("Unit Tests")
@allure.tag("PEX25D", "Plugin API")
@pytest.mark.parametrize('right, inside', [(3000, True), (3001, False)])
def test_solids_must_lie_within_the_field(right: int, inside: bool):
    # Only a scene changed after resolving can reach beyond its domain box (x -2000..3000): the
    # background would not enclose it. Ending on the box face is still inside.
    scene = resolve(STACK + 'DOMAIN_BOX LL -2 -2 -1 UR 3 3 5\n')
    scene.conductors[0].regions[0].boxes[0].upper_right.x = right
    if inside:
        occupied_scene_solids(scene, field_margin_um=8.0)
    else:
        with pytest.raises(ExportError, match="The conductor 'A' on 'met1' extends beyond the export field"):
            occupied_scene_solids(scene, field_margin_um=8.0)


@allure.parent_suite("Unit Tests")
@allure.tag("PEX25D", "Plugin API")
def test_overlapping_conductors_of_different_bodies_are_rejected():
    scene = resolve(STACK + 'CONDUCTOR B b\nBOX CONDUCTOR B LAYER met1 LL 2.0 0.0 UR 3.0 1.0\n')
    box = scene.conductors[1].regions[0].boxes[0]
    box.lower_left.x, box.upper_right.x = 999, 1999   # one grid unit into A
    with pytest.raises(ExportError, match="Conductors 'a' and 'b' overlap from z 1000 to 1400"):
        occupied_scene_solids(scene, field_margin_um=8.0)


# Without an electrical reference, nothing else rejects conductors that touch: only an overlap
# with area shorts them. The sloped edge of SIG falls from y = 0.7 µm at x = 0 to its tip at
# x = 294 µm, through the grid point y = 0.6 µm at x = 42 µm. A pad of SIG along the edge's
# upper end crosses it between grid points unless it ends at x = 42 or 252 µm: rounding their
# union there would turn the whole edge about the rounded crossing.
SLOPED_NETS = '''PEX25D 1.0-rc1
UNITS LENGTH um GRID 0.1
GROUND_PLANE subs Z_OFFSETS -1 0
METAL copper Z_OFFSETS 2 3
DIELECTRIC_BACKGROUND air PERMITTIVITY 1
CONDUCTOR A SIG
POLYGON CONDUCTOR A LAYER copper OUTER 0 0 294 0 0 0.7
CONDUCTOR B REF
'''


def sloped_nets(ref: str, pad: str = '') -> str:
    return SLOPED_NETS + ref + '\n' + (f'BOX CONDUCTOR A LAYER copper LL 0 0 UR {pad} 0.7\n' if pad else '')


@allure.parent_suite("Unit Tests")
@allure.tag("PEX25D", "Plugin API")
@pytest.mark.parametrize('pad, ref, overlap', [
    ('', 'BOX CONDUCTOR B LAYER copper LL 270 0 UR 320 0.7', True),   # 0.57 grid units high: rounds up
    ('', 'BOX CONDUCTOR B LAYER copper LL 280 0 UR 320 0.7', True),   # 0.33 grid units: rounds away
    ('', 'BOX CONDUCTOR B LAYER copper LL 294 0 UR 320 0.7', False),  # the tip only
    ('', 'BOX CONDUCTOR B LAYER copper LL 294.1 0 UR 320 0.7', False),
    ('', 'POLYGON CONDUCTOR B LAYER copper OUTER 0 0.7 294 0 294 0.7', False),  # along the sloped edge
    ('252', 'BOX CONDUCTOR B LAYER copper LL 280 0 UR 320 0.7', True),
    ('279', 'BOX CONDUCTOR B LAYER copper LL 280 0 UR 320 0.7', True),   # the rounded union has no tip
    *[(pad, f'BOX CONDUCTOR B LAYER copper LL {left} 0.6 UR 62 0.7', False)
      for pad in ('', '20', '42') for left in ('42', '42.1', '59.2')],  # a corner on the edge, or a gap
])
def test_conductors_of_different_bodies_overlap_by_area_of_their_shapes_as_drawn(pad: str, ref: str,
                                                                                 overlap: bool):
    scene = resolve(sloped_nets(ref, pad))
    if overlap:
        with pytest.raises(ExportError, match="Conductors 'SIG' and 'REF' overlap from z 20 to 30"):
            occupied_scene_solids(scene, field_margin_um=1.0)
    else:
        sig, ref_solid = [s for s in occupied_scene_solids(scene, field_margin_um=1.0).solids
                          if s.solid.kind is SolidKind.CONDUCTOR]
        assert len(sig.prisms) == len(ref_solid.prisms) == 1


@allure.parent_suite("Unit Tests")
@allure.tag("PEX25D", "Plugin API")
@pytest.mark.parametrize('pad, ref, contact', [
    ('', 'BOX CONDUCTOR B LAYER copper LL 280 0 UR 320 0.7', True),
    ('20', 'BOX CONDUCTOR B LAYER copper LL 42 0.6 UR 62 0.7', True),     # a corner on the edge
    ('20', 'BOX CONDUCTOR B LAYER copper LL 42.1 0.6 UR 62 0.7', False),
    ('42', 'BOX CONDUCTOR B LAYER copper LL 42.1 0.6 UR 62 0.7', False),
])
def test_finite_conductors_touch_by_their_shapes_as_drawn(pad: str, ref: str, contact: bool):
    # Finite conductors short where they only touch, before any occupancy
    text = sloped_nets(ref, pad).replace(
        'PEX25D 1.0-rc1\n', 'PEX25D 1.0 REQUIRES CAPABILITIES FINITE_REFERENCE\n').replace(
        'GROUND_PLANE subs Z_OFFSETS -1 0\n', 'ELECTRICAL_REFERENCE EXTERIOR OPEN\n')
    scene = resolve(text)
    if contact:
        with pytest.raises(ExportError, match="Conductors 'SIG' and 'REF' touch or overlap"):
            scene_solids(scene, field_margin_um=1.0)
    else:
        scene_solids(scene, field_margin_um=1.0)


@allure.parent_suite("Unit Tests")
@allure.tag("PEX25D", "Plugin API")
@pytest.mark.parametrize('left', [1000, 999])
def test_conductors_of_one_body_may_touch_or_overlap(left: int):
    # Touching A at x = 1000, or overlapping it by one grid unit: A claims the overlap
    scene = resolve(STACK + 'CONDUCTOR C a\nBOX CONDUCTOR C LAYER met1 LL 2.0 0.0 UR 3.0 1.0\n')
    box = scene.conductors[1].regions[0].boxes[0]
    box.lower_left.x, box.upper_right.x = left, 2000
    occupied = occupied_scene_solids(scene, field_margin_um=8.0)
    a, c = [s for s in occupied.solids if s.solid.kind is SolidKind.CONDUCTOR]
    assert [p.region.bbox() for p in a.prisms + c.prisms] == [kdb.Box(0, 0, 1000, 1000),
                                                              kdb.Box(1000, 0, 2000, 1000)]


@allure.parent_suite("Unit Tests")
@allure.tag("PEX25D", "Plugin API")
def test_interface_between_grid_points_keeps_its_exact_operands():
    occupied = occupied_scene_solids(resolve(SLOPED_TRACE_IN_SLAB), field_margin_um=0)
    trace, core, background = occupied.solids
    triangle = kdb.Region(kdb.Polygon([kdb.Point(0, 0), kdb.Point(30, 0), kdb.Point(0, 7)]))
    (trace_prism,) = trace.prisms
    assert (trace_prism.footprint ^ triangle).is_empty() and trace_prism.preceding == ()
    (core_prism,) = core.prisms
    assert (core_prism.zlow, core_prism.zhigh) == (20, 30)
    # The exact slab is its footprint minus the trace, which the grid cannot hold
    assert (core_prism.footprint ^ kdb.Region(kdb.Box(0, 0, 10, 10))).is_empty()
    assert core_prism.preceding == (trace_prism,)
    assert (core_prism.region & trace_prism.region).is_empty()
    # The background touches both, so it keeps them as operands as well
    (beside,) = [p for p in background.prisms if (p.zlow, p.zhigh) == (20, 30)]
    assert set(map(id, beside.preceding)) == {id(trace_prism), id(core_prism)}
    assert (beside.footprint ^ kdb.Region(occupied.field)).is_empty()


def sloped_trace_in_slab(width: str, height: str) -> str:
    """The trace stretched to 300 µm, its sloped edge falling 7/3000 from y = 0.7 µm, in a slab of this size"""
    return (SLOPED_TRACE_IN_SLAB.replace('OUTER 0 0 3 0 0 0.7', 'OUTER 0 0 300 0 0 0.7')
            .replace('OUTER 0 0 1 0 1 1 0 1', f'OUTER 0 0 {width} 0 {width} {height} 0 {height}'))


@allure.parent_suite("Unit Tests")
@allure.tag("PEX25D", "Plugin API")
@pytest.mark.parametrize('width, height, wedge, on_grid', [
    ('20', '0.7', True, False),     # 0.47 µm² above the trace, up to 0.47 grid units high
    ('30', '0.7', True, True),      # 1.05 µm², up to 0.7 grid units high
    ('20', '0.6', False, False),    # the trace covers the slab
    ('42.8', '0.6', False, False),  # the sloped edge passes 0.0013 grid units above the corner
    ('42.9', '0.6', True, False),   # and 0.001 grid units below it
])
def test_slab_occupies_what_the_trace_leaves_even_below_the_grid(width: str, height: str, wedge: bool,
                                                                  on_grid: bool):
    # The slab's footprint ends across the trace's sloped edge. Rounding the rest
    # of the slab to the grid can lose a wedge, which then must not go to the background.
    scene = resolve(sloped_trace_in_slab(width, height))
    trace, core, background = occupied_scene_solids(scene, field_margin_um=0).solids
    if not wedge:
        assert core.prisms == ()
        return
    (prism,) = core.prisms
    assert (prism.zlow, prism.zhigh) == (20, 30)
    slab = kdb.Box(0, 0, round(float(width) * 10), round(float(height) * 10))
    assert (prism.footprint ^ kdb.Region(slab)).is_empty()
    assert prism.preceding == trace.prisms
    assert prism.region.is_empty() != on_grid
    assert any(prism in beside.preceding for beside in background.prisms)


@allure.parent_suite("Unit Tests")
@allure.tag("PEX25D", "Plugin API")
@pytest.mark.parametrize('pad', ['', '20'])
def test_slab_beside_a_pad_occupies_the_same_wedge(pad: str):
    # The slab begins where the pad ends, at x = 20 µm. Between the edges of slab and trace, both
    # from y = 0.7 µm to the tip at x = 294 µm, lies the same 6.52 µm² wedge with and without the
    # pad: the slab's footprint minus the trace and pad as drawn, which share no area with it.
    box = f'BOX CONDUCTOR A LAYER copper LL 0 0 UR {pad} 0.7\n' if pad else ''
    text = (SLOPED_TRACE_IN_SLAB.replace('OUTER 0 0 3 0 0 0.7', 'OUTER 0 0 294 0 0 0.7')
            .replace('DIELECTRIC_SLAB core', box + 'DIELECTRIC_SLAB core')
            .replace('OUTER 0 0 1 0 1 1 0 1', 'OUTER 20 0 294 0 20 0.7'))
    trace, core, background = occupied_scene_solids(resolve(text), field_margin_um=0).solids
    drawn = [kdb.Polygon([kdb.Point(0, 0), kdb.Point(2940, 0), kdb.Point(0, 7)])]
    if pad:
        drawn.append(kdb.Polygon(kdb.Box(0, 0, 200, 7)))
    (trace_prism,) = trace.prisms
    assert hulls(trace_prism.footprint.each()) == hulls(drawn)
    (prism,) = core.prisms
    slab = kdb.Polygon([kdb.Point(200, 0), kdb.Point(2940, 0), kdb.Point(200, 7)])
    assert (prism.footprint ^ kdb.Region(slab)).is_empty()
    assert prism.preceding == (trace_prism,)


def slab_and_copper(slab: str, copper: Sequence[str]) -> str:
    """The sloped trace's scene with a 294 µm slab and the given copper, each as a list of OUTER rings"""
    return (SLOPED_TRACE_IN_SLAB
            .replace('POLYGON CONDUCTOR A LAYER copper OUTER 0 0 3 0 0 0.7\n',
                     ''.join(f'POLYGON CONDUCTOR A LAYER copper OUTER {ring}\n' for ring in copper))
            .replace('OUTER 0 0 1 0 1 1 0 1', slab))


@allure.parent_suite("Unit Tests")
@allure.tag("PEX25D", "Plugin API")
@pytest.mark.parametrize('pad', ['', '20', '42', '279'])
def test_slab_drawn_like_the_copper_occupies_nothing(pad: str):
    # Copper and slab share the triangle and pad, so the copper covers all of the slab. The pad
    # crosses the sloped edge between grid points unless it ends at x = 42 µm: rounding the
    # slab's union there would turn its edge above the copper's and leave a wedge (20).
    rings = ['0 0 294 0 0 0.7'] + ([f'0 0 {pad} 0 {pad} 0.7 0 0.7'] if pad else [])
    text = slab_and_copper(' '.join(f'OUTER {ring}' for ring in rings), rings)
    trace, core, background = occupied_scene_solids(resolve(text), field_margin_um=0).solids
    assert len(trace.prisms) == 1
    assert core.prisms == ()


@allure.parent_suite("Unit Tests")
@allure.tag("PEX25D", "Plugin API")
@pytest.mark.parametrize('covered, pad', [
    (279, ''), (279, '252'), (279, '279'),  # 15 µm of the tip beyond the copper box
    (294, ''), (294, '252'), (294, '279'),  # all covered
])
def test_slab_keeps_its_tip_beyond_copper_whatever_its_pad(covered: int, pad: str):
    # The slab's triangle ends 15 µm beyond the copper box at 279 µm: 0.7 × 15² / (2 × 294) µm².
    # Its pad crosses the sloped edge at a grid point (252) or between grid points (279), where
    # rounding the slab's union would turn the edge onto the box's corner and lose the tip.
    slab = 'OUTER 0 0 294 0 0 0.7' + (f' OUTER 0 0 {pad} 0 {pad} 0.7 0 0.7' if pad else '')
    text = slab_and_copper(slab, [f'0 0 {covered} 0 {covered} 0.7 0 0.7'])
    trace, core, background = occupied_scene_solids(resolve(text), field_margin_um=0).solids
    if covered == 294:
        assert core.prisms == ()
        return
    (prism,) = core.prisms
    drawn = kdb.Region(kdb.Polygon([kdb.Point(0, 0), kdb.Point(2940, 0), kdb.Point(0, 7)]))
    if pad:
        drawn.insert(kdb.Box(0, 0, int(pad) * 10, 7))
    assert region_covered(prism.footprint, drawn) and region_covered(drawn, prism.footprint)
    assert prism.preceding == trace.prisms
    assert any(prism in beside.preceding for beside in background.prisms)
