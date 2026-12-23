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
Cutouts of the ground plane whose edges cross between grid points (#1018).

The opening is a triangle from (0, 0) to (294, 0) and (0, 0.7) µm, united with
a pad at its left end. On a grid of 0.1 µm, the point where the slope meets the
pad's right edge rounds up or down, depending on the width of the pad:

    pad ends at    slope there    rounded    ground plane on the grid
    x = 20         0.652…         0.7        lacks a wedge above the slope
    x = 25.2       0.64           0.6        has a wedge below the slope

The slope as drawn passes (84, 0.5) either way.
"""

from __future__ import annotations

from fractions import Fraction
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest.mock import patch

import pytest

from kpex import pex25d
from kpex.klayout.pex25d_solids import GroundRounding, ground_rounding
from kpex.pex25d.exporters import validate_export_scene
from kpex.plugin_api.v1 import SolidKind, occupied_scene_solids, scene_solids

SLOPE = 'OUTER 0 0 294 0 0 0.7'
SLOPE_ACROSS_FIELD = 'OUTER 0 0 310 0 0 0.7'  # leaves the field at (300, 0.0225…)
LACKS_GROUND = 20.0
HAS_TOO_MUCH_GROUND = 25.2

# Lower left corners of the conductor. The ground was once rounded within the bounds of each conductor, so the same
# upper right corner gave different results
WIDE = '10 0.1'
NARROW = '81 0.4'


def pad(right: float) -> str:
    return f'OUTER 0 0 {right} 0 {right} 0.7 0 0.7'


def ground_scene(cutouts: List[str], grid: float = 0.1, conductor_right: Optional[float] = None,
                 conductor_corner: str = WIDE) -> Any:
    """A conductor from the lower left corner up to y = 0.5 at the ground's heights, or one far above it."""
    zlow, box = ('1', 'LL 100 1 UR 101 2') if conductor_right is None else \
        ('-0.5', f'LL {conductor_corner} UR {conductor_right} 0.5')
    openings = '\n'.join(f'GROUND_CUTOUT subs {cutout}' for cutout in cutouts)
    return pex25d.resolve(pex25d.read_text(f"""PEX25D 1.0-rc1
UNITS LENGTH um GRID {grid}
GROUND_PLANE subs NET gnd Z_OFFSETS -1 0
{openings}
METAL m1 Z_OFFSETS {zlow} 2
DIELECTRIC_BACKGROUND air PERMITTIVITY 1
CONDUCTOR A SIG
BOX CONDUCTOR A LAYER m1 {box}
DOMAIN_BOX LL -1 -1 -2 UR 300 2 3
""".encode('utf-8')), strict=True)


def codes(scene: Any) -> List[str]:
    return sorted(d.code for d in pex25d.validate(scene, strict=True).diagnostics)


@pytest.mark.parametrize('pad_right', [LACKS_GROUND, HAS_TOO_MUCH_GROUND])
@pytest.mark.parametrize('conductor_corner', [WIDE, NARROW])
@pytest.mark.parametrize('conductor_right,contact', [
    (82.0, False),  # was reported as a contact for the narrow conductor
    (83.9, False),
    (84.0, True),   # the corner lies on the slope
    (84.1, True),   # was missed for the wide conductor, as was the next one
    (90.0, True),
    (100.0, True),
])
def test_ground_contact_is_decided_on_the_cutouts_as_drawn(pad_right: float, conductor_corner: str,
                                                           conductor_right: float, contact: bool):
    scene = ground_scene([SLOPE, pad(pad_right)], conductor_right=conductor_right, conductor_corner=conductor_corner)
    assert ('PEX25D-E0310' in codes(scene)) == contact
    if contact:
        with pytest.raises(pex25d.InvalidSceneError):
            validate_export_scene(scene)
    else:
        validate_export_scene(scene)


def test_conductor_in_ground_that_the_grid_removes_is_a_short():
    # NOTE: for callers of the plugin API without the validation of an export. The cross-section of the ground on the
    #       grid doesn't overlap the conductor
    scene = ground_scene([SLOPE, pad(LACKS_GROUND)], conductor_right=90.0)
    with pytest.raises(pex25d.ExportError, match=r"'gnd' and 'SIG' overlap from z -5 to 0 "):
        occupied_scene_solids(scene, field_margin_um=0)


def test_conductor_in_ground_that_only_the_grid_adds_needs_a_finer_grid():
    # The scene is valid, but its solids would overlap. On a grid of 0.01 µm, the edges cross at a grid point
    coarse = ground_scene([SLOPE, pad(HAS_TOO_MUCH_GROUND)], conductor_right=80.0)
    report = pex25d.validate(coarse, strict=True)
    assert not report.num_errors
    assert [d.code for d in report.diagnostics] == ['PEX25D-W0312', 'PEX25D-W0313']
    assert "'subs'" in report.diagnostics[1].message and ' A.' in report.diagnostics[1].message
    for solids_of in (scene_solids, occupied_scene_solids):
        with pytest.raises(pex25d.ExportError, match="'subs' onto conductors .*: A. Use a finer GRID"):
            solids_of(coarse, field_margin_um=0)

    fine = ground_scene([SLOPE, pad(HAS_TOO_MUCH_GROUND)], grid=0.01, conductor_right=80.0)
    assert codes(fine) == []
    assert occupied_scene_solids(fine, field_margin_um=0).solids


@pytest.mark.parametrize('cutouts,changed_um2', [
    # A slope alone ends at grid points
    ([SLOPE], Fraction(0)),
    ([SLOPE, pad(LACKS_GROUND)], Fraction(1, 2) * 274 * (Fraction(7, 10) - Fraction(7, 10) * Fraction(274, 294))),
    ([SLOPE, pad(HAS_TOO_MUCH_GROUND)], Fraction(1, 2) * Fraction(2688, 10) * Fraction(4, 100)),
    # Between both slopes from (0, 0.7) to y = 0, at x = 300 or 310, up to the end of the field at x = 300
    ([SLOPE_ACROSS_FIELD], Fraction(1, 2) * 300 * Fraction(7, 10) * Fraction(10, 310)),
    # Nested and repeated cutouts change nothing
    ([SLOPE, SLOPE, 'OUTER 1 0.1 2 0.1 2 0.2 1 0.2'], Fraction(0)),
], ids=['slope', 'rounded-up', 'rounded-down', 'across-field', 'nested'])
def test_grid_changes_the_ground_area_where_cutouts_cross_between_grid_points(cutouts: List[str],
                                                                             changed_um2: Fraction):
    scene = ground_scene(cutouts)
    ground, = [solid for solid in scene_solids(scene, field_margin_um=0).solids if solid.kind is SolidKind.GROUND_PLANE]
    area_um2 = Fraction(sum(polygon.area2() for polygon in ground.prisms[0].region.each()), 200)
    assert ground_rounding(scene) == GroundRounding(changed_share=changed_um2 / area_um2)
    assert codes(scene) == (['PEX25D-W0312'] if changed_um2 else [])

    # Below 0.1 % of the area on the usual grid of 1 nm
    assert codes(ground_scene(cutouts, grid=0.001)) == []


def coarse_scene(cutout: str, domain: str) -> Any:
    """On a grid of 1 µm, so that the ground can have half a grid unit² more or less."""
    return pex25d.resolve(pex25d.read_text(f"""PEX25D 1.0-rc1
UNITS LENGTH um GRID 1
GROUND_PLANE subs NET gnd Z_OFFSETS -1 0
GROUND_CUTOUT subs {cutout}
METAL m1 Z_OFFSETS 1 2
DIELECTRIC_BACKGROUND air PERMITTIVITY 1
CONDUCTOR A SIG
BOX CONDUCTOR A LAYER m1 LL 4 4 UR 5 5
{domain}
""".encode('utf-8')), strict=True)


# Leaves the field below at (13, 2.45), which rounds to (13, 2). The ground on the grid has 230.5 of its 289 µm², and
# the wedge between both slopes has 13 · 0.45 / 2 µm²
SLOPE_TO_20 = 'OUTER 0 0 20 0 0 7'
FIELD_WITH_MARGIN_OF_8 = 'DOMAIN_BOX LL -4 -4 -2 UR 13 13 3'


@pytest.mark.parametrize('cutout,domain,changed_share', [
    # What is left is half a grid unit² in the upper right corner, cut off at grid points
    ('OUTER 0 0 11 0 11 8 9 10 0 10', 'DOMAIN_BOX LL 0 0 -2 UR 10 10 3', Fraction(0)),
    (SLOPE_TO_20, FIELD_WITH_MARGIN_OF_8, Fraction(2925, 230500)),
])
def test_half_grid_units_of_the_ground_area_count(cutout: str, domain: str, changed_share: Fraction):
    scene = coarse_scene(cutout, domain)
    assert ground_rounding(scene) == GroundRounding(changed_share)
    assert codes(scene) == (['PEX25D-W0312'] if changed_share else [])
    validate_export_scene(scene)


@pytest.mark.parametrize('domain,options,changed', [
    (FIELD_WITH_MARGIN_OF_8, {}, '1.27%'),
    ('', {}, '1.27%'),  # the default margin is 8 µm
    ('', {'field_margin_um': 4.0}, '2.14%'),  # 9 · 0.15 / 2 of 31.5 µm², up to the crossing at (9, 3.85)
    ('', {'field_margin_um': 15.0}, None),  # up to the end of the slope at (20, 0)
], ids=['domain', 'default-margin', 'narrow-margin', 'wide-margin'])
def test_exports_warn_of_the_ground_area_in_their_own_field(domain: str, options: Dict[str, float],
                                                            changed: Optional[str], tmp_path: Path,
                                                            caplog: pytest.LogCaptureFixture):
    # The bounds of the geometry lie in the cutout, so without a domain only the exporter knows of any ground
    caplog.set_level(logging.WARNING, logger='__kpex__')
    pex25d.export(coarse_scene(SLOPE_TO_20, domain), 'fastercap', str(tmp_path), options=options)
    warnings = [record.getMessage() for record in caplog.records if 'ground plane' in record.getMessage()]
    assert [message.split(' of the area')[0] for message in warnings] == \
        ([f'The grid changes {changed}'] if changed else [])


@pytest.mark.parametrize('right', [2 ** 31 - 1001, 2 ** 31 - 1000, 2 ** 31 - 2])
def test_validates_contacts_in_fields_beyond_the_extent_of_native_booleans(right: int):
    # The field starts at x = -1000 grid units. KLayout's booleans fail beyond an extent of 2³¹ - 1, so the ground on
    # the grid is unknown there. Contacts are still decided
    for conductor_right, contact in ((80.0, False), (90.0, True)):
        scene = ground_scene([SLOPE, pad(LACKS_GROUND)], conductor_right=conductor_right)
        scene.domain.box.lower_left.x = -1000
        scene.domain.box.upper_right.x = right
        assert codes(scene) == (['PEX25D-E0310'] if contact else [])


@pytest.mark.parametrize('changed_share,warns', [
    (Fraction(999, 10 ** 6), False), (Fraction(1, 1000), False), (Fraction(1001, 10 ** 6), True),
])
def test_warns_of_changes_above_a_thousandth_of_the_ground_area(changed_share: Fraction, warns: bool):
    scene = ground_scene([SLOPE])
    with patch('kpex.klayout.pex25d_solids.ground_rounding', return_value=GroundRounding(changed_share)):
        assert codes(scene) == (['PEX25D-W0312'] if warns else [])
