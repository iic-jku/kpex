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
A small but complete PEX25D file, and the helpers the tests read it with.

The fixture is deliberately hand-written rather than generated from a PDK: it
has to stay readable, and a test that fails should point at a record somebody
can see, not at the output of the builder it is meant to be independent of.
"""

from __future__ import annotations

from typing import *

from kpex.pex25d.diagnostics import DiagnosticsReport
from kpex.pex25d.reader import ReadError, read_pex25d_text

HEADER = """\
PEX25D 1.0-rc1
UNITS LENGTH um GRID 0.0001
META technology testpdk
META source_cell tiny
"""

STACK = """\
GROUND_PLANE subs Z_OFFSETS -0.4 -0.1

METAL met1 Z_OFFSETS 1.0 1.4
METAL met2 Z_OFFSETS 2.0 2.4
VIA via1 CONNECTS met1 met2

DIELECTRIC_BACKGROUND air PERMITTIVITY 1.0
DIELECTRIC_SIMPLE fox WRAPS subs PERMITTIVITY 3.9 BETWEEN subs met1
DIELECTRIC_CONFORMAL lint WRAPS met1 PERMITTIVITY 7.3 THICKNESS_OVER_WRAPPED 0.1 \\
    THICKNESS_BESIDE_WRAPPED 0.08 THICKNESS_ON_FIELD 0.0
DIELECTRIC_SIMPLE ild WRAPS lint PERMITTIVITY 4.1 BETWEEN met1 met2
"""

RESISTANCE = """\
RESISTANCE TEMPERATURE 25.0
RESISTANCE METAL met1 SHEET 0.125
RESISTANCE METAL met2 SHEET 0.125
RESISTANCE VIA via1 PER_CUT 4.5
"""

SHAPES = """\
CONDUCTOR A neta
CONDUCTOR B netb
BOX CONDUCTOR A LAYER met1 LL 0.0 0.0 UR 1.0 0.5
BOX CONDUCTOR A LAYER via1 LL 0.2 0.1 UR 0.4 0.3
BOX CONDUCTOR A LAYER met2 LL 0.0 0.0 UR 1.0 0.5
POLYGON CONDUCTOR B LAYER met1 OUTER 2.0 0.0 3.0 0.0 3.0 1.0 2.0 1.0
TERMINAL t1 CONDUCTOR A LAYER met1 KIND PIN LL 0.0 0.0 UR 0.2 0.5
DOMAIN_MARGIN X 4.0 Y 4.0 Z 2.0
"""

MINIMAL = f"{HEADER}\n{STACK}\n{RESISTANCE}\n{SHAPES}"

# A conductor of three layers, whose middle charge-accounting part A surrounds on all six faces:
# a part without panels in a solver input, and thus without an axis in its matrix
_BURIED_ACCOUNTING_PART = """\
PEX25D 1.0-rc2 REQUIRES CAPABILITIES CAPACITANCE_ACCOUNTING
UNITS LENGTH um GRID 0.001
GROUND_PLANE REF Z_OFFSETS -0.2 0
METAL bottom Z_OFFSETS 1 1.2
METAL middle Z_OFFSETS 1.2 1.4
METAL top Z_OFFSETS 1.4 1.6
DIELECTRIC_BACKGROUND oxide PERMITTIVITY 3.9
CONDUCTOR A A
BOX CONDUCTOR A LAYER bottom LL 0 0 UR 4 2
BOX CONDUCTOR A LAYER middle LL 0 0 UR 4 2
BOX CONDUCTOR A LAYER top LL 0 0 UR 4 2
DOMAIN_BOX LL -2 -2 -0.2 UR 6 4 2
CAP_REGION interior LAYER middle OUTER 1 0.5 3 0.5 3 1.5 1 1.5
CAP_REGION exterior LAYER top OUTER 0 0 2 0 2 2 0 2
"""


def buried_accounting_part_scene(*replacements: Tuple[str, str]) -> Any:
    """The resolved scene of a charge-accounting part without panels (see _BURIED_ACCOUNTING_PART).

    :param replacements: of lines of the scene, as replacing substitutes them
    """
    from kpex import pex25d
    text = _BURIED_ACCOUNTING_PART
    for old, new in replacements:
        text = replacing(old, new, text)
    return pex25d.resolve(pex25d.read_text(text.encode('utf-8')))


# Replacements of lines of _BURIED_ACCOUNTING_PART for buried_accounting_part_scene
BURIED_MIDDLE = 'BOX CONDUCTOR A LAYER middle LL 0 0 UR 4 2'


def buried_interior(outline: str) -> Tuple[str, str]:
    """The interior charge-accounting region with this outline instead"""
    return 'CAP_REGION interior LAYER middle OUTER 1 0.5 3 0.5 3 1.5 1 1.5', \
        f'CAP_REGION interior LAYER middle OUTER {outline}'


def sloped_middle(outline: str) -> Tuple[str, str]:
    """The middle part of A with this outline instead"""
    return BURIED_MIDDLE, f'POLYGON CONDUCTOR A LAYER middle OUTER {outline}'


# The ground below the whole geometry is cut out: only a field larger than the geometry has a reference
GROUND_CUTOUT_UNDER_BURIED_PART = (('GROUND_PLANE REF Z_OFFSETS -0.2 0',
                                    'GROUND_PLANE REF NET VSS Z_OFFSETS -0.2 0\n'
                                    'GROUND_CUTOUT REF OUTER -1 -1 5 -1 5 3 -1 3'),)
WITHOUT_DOMAIN_OF_BURIED_PART = (('DOMAIN_BOX LL -2 -2 -0.2 UR 6 4 2\n', ''),)


def interior_on_ground_plane_of_its_net(bottom_zlow_um: str = '0',
                                        cutout: Optional[str] = None) -> Tuple[Tuple[str, str], ...]:
    """
    The interior part on the bottom layer of A, at this elevation above a ground plane of the net of A,
    beside a second body B

    :param cutout: the outline of a ground cutout
    """
    plane = 'GROUND_PLANE REF NET A Z_OFFSETS -0.2 0'
    if cutout is not None:
        plane += f'\nGROUND_CUTOUT REF OUTER {cutout}'
    return (('GROUND_PLANE REF Z_OFFSETS -0.2 0', plane),
            ('CONDUCTOR A A', 'CONDUCTOR A A\nCONDUCTOR B B\nBOX CONDUCTOR B LAYER top LL 4.5 0 UR 5.5 1'),
            ('METAL bottom Z_OFFSETS 1 1.2', f'METAL bottom Z_OFFSETS {bottom_zlow_um} 1.2'),
            ('CAP_REGION interior LAYER middle', 'CAP_REGION interior LAYER bottom'))

# Everything except the conductors, for tests that supply their own geometry.
STACK_ONLY = f"{HEADER}\n{STACK}\n"


def read(text: str,
         report: Optional[DiagnosticsReport] = None,
         **kwargs: Any) -> Any:
    """Read PEX25D text, raising ``ReadError`` on a syntax error as usual."""
    return read_pex25d_text(text.encode(), '<fixture>', report=report, **kwargs)


def read_codes(text: str) -> List[str]:
    """The diagnostic codes reading ``text`` produces, error or not."""
    report = DiagnosticsReport()
    try:
        read(text, report=report)
    except ReadError:
        pass
    return codes(report)


def codes(report: DiagnosticsReport) -> List[str]:
    return [d.code for d in report.diagnostics]


def replacing(old: str, new: str, text: str = MINIMAL) -> str:
    """The fixture with one line or clause substituted. Fails loudly on a typo."""
    assert text.count(old) == 1, f"{old!r} appears {text.count(old)} times"
    return text.replace(old, new)


def without(line: str, text: str = MINIMAL) -> str:
    return replacing(f"{line}\n", '', text)


def film(name: str, wraps: str, over: float, beside: float, on_field: float) -> str:
    return (f'DIELECTRIC_CONFORMAL {name} WRAPS {wraps} PERMITTIVITY 5.0 '
            f'THICKNESS_OVER_WRAPPED {over} THICKNESS_BESIDE_WRAPPED {beside} '
            f'THICKNESS_ON_FIELD {on_field}\n')


def first_claiming_solid(solids: Any, x: int, y: int, z: int) -> Optional[str]:
    """
    The occupancy rule as PEX25D states it, for the grown solids of ``scene_solids``:
    the first solid claiming the grid cell at (x, y, z) occupies it. None if no solid does.
    """
    import klayout.db as kdb
    cell = kdb.Region(kdb.Box(x, y, x + 1, y + 1))
    for solid in solids.solids:
        for prism in solid.prisms:
            if prism.zlow <= z < prism.zhigh and (cell - prism.region).is_empty():
                return solid.name
    return None
