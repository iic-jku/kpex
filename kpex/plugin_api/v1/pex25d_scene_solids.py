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
"""The grown solids of a resolved PEX25D scene, shared by scene exporters."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
from typing import TYPE_CHECKING, Optional, Tuple

from ...pex25d.electrical import ElectricalBody
from .pex25d_scene_exporter import ExporterUnavailable

if TYPE_CHECKING:
    import klayout.db as kdb

    from kpex_protobuf.kpex.pex25d.pex25d_scene_pb2 import (
        ConductorLayerRegion, PEX25DScene, ResolvedConductor, ResolvedDielectric,
    )


class SolidKind(Enum):
    GROUND_PLANE = 'ground-plane'
    CONDUCTOR = 'conductor'
    DIELECTRIC = 'dielectric'


@dataclass(frozen=True)
class ScenePrism:
    """``region`` extruded from ``zlow`` to ``zhigh``, all in scene grid units."""

    region: kdb.Region
    zlow: int
    zhigh: int


@dataclass(frozen=True)
class SceneSolid:
    """
    The solid of the ground plane, of one conductor on one layer, or of one dielectric.

    The prisms of one solid do not overlap. Regions belong to the result: copy
    one before changing it.
    """

    kind: SolidKind
    name: str
    """The ground plane's profile name, the conductor's shortname or the dielectric's name."""

    prisms: Tuple[ScenePrism, ...]

    body: Optional[ElectricalBody] = None
    """The electrical body of the ground plane or conductor."""

    conductor: Optional[ResolvedConductor] = None
    conductor_region: Optional[ConductorLayerRegion] = None
    """The conductor and its geometry on one layer, which carries its accounting part."""

    dielectric: Optional[ResolvedDielectric] = None


@dataclass(frozen=True)
class SceneSolids:
    """
    The grown solids of a scene, before the occupancy rule.

    Solids of different profiles overlap where several claim a point. They are
    listed by precedence: the ground plane, the conductors in scene order, then
    the dielectrics in scene order, which is ascending wrap depth. The first
    solid claiming a point occupies it; the background fills what none claims.
    Every prism has volume, so a solid that claims none has no prisms.
    """

    grid_um: Fraction
    """The length of one grid unit in µm, from the scene's grid and length unit."""

    field: kdb.Box
    """
    The lateral extent of the laterally unbounded materials, in grid units:
    the ground plane, the simple bands and the films on the field.
    """

    solids: Tuple[SceneSolid, ...]


def scene_solids(scene: PEX25DScene, *, field_margin_um: float) -> SceneSolids:
    """
    Grow the solids of a resolved scene, in its grid units.

    The field is the domain box when the scene has a domain. Otherwise it is
    the finite geometry grown by ``field_margin_um`` on each side, rounded up to
    whole grid units so that it never falls short of the margin. Regions are
    bounded by the field; z extents are not. This field fixes physical material
    truncation. Numerical exterior padding must add background separately,
    without changing these solids or this field. Raises ExportError for a scene or
    margin the solids cannot be built from, and ExporterUnavailable without
    KLayout, which loads only when this is called.
    """
    try:
        from ...klayout import pex25d_solids
    except ImportError as exc:
        raise ExporterUnavailable(f"Scene solids require KLayout: {exc}") from exc
    return pex25d_solids.scene_solids(scene, field_margin_um=field_margin_um)
