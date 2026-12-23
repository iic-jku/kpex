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
"""The grown solids of a resolved PEX25D scene, and what they occupy, shared by scene exporters."""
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
        ConductorLayerRegion, PEX25DScene, ResolvedBackground, ResolvedConductor, ResolvedDielectric,
    )


class SolidKind(Enum):
    GROUND_PLANE = 'ground-plane'
    CONDUCTOR = 'conductor'
    DIELECTRIC = 'dielectric'
    BACKGROUND = 'background'
    """Only in :func:`occupied_scene_solids`: what no other solid claims."""


@dataclass(frozen=True)
class ScenePrism:
    """``region`` extruded from ``zlow`` to ``zhigh``, all in scene grid units."""

    region: kdb.Region
    zlow: int
    zhigh: int


@dataclass(frozen=True)
class SceneSolid:
    """
    The solid of the ground plane, of one conductor on one layer, of one dielectric or of the background.

    The prisms of one solid do not overlap. Regions belong to the result: copy
    one before changing it.
    """

    kind: SolidKind
    name: str
    """The ground plane's profile name, the conductor's shortname, or the dielectric's or background's name."""

    prisms: Tuple[ScenePrism, ...]

    body: Optional[ElectricalBody] = None
    """The electrical body of the ground plane or conductor."""

    conductor: Optional[ResolvedConductor] = None
    conductor_region: Optional[ConductorLayerRegion] = None
    """The conductor and its geometry on one layer, which carries its accounting part."""

    dielectric: Optional[ResolvedDielectric] = None

    background: Optional[ResolvedBackground] = None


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
    margin the solids cannot be built from, or if the grid rounds the ground plane
    onto a conductor that does not touch it as drawn. Logs a warning if the grid
    changes the area of the ground plane notably. Raises ExporterUnavailable
    without KLayout, which loads only when this is called.
    """
    try:
        from ...klayout import pex25d_solids
    except ImportError as exc:
        raise ExporterUnavailable(f"Scene solids require KLayout: {exc}") from exc
    return pex25d_solids.scene_solids(scene, field_margin_um=field_margin_um)


@dataclass(frozen=True, eq=False)
class OccupiedPrism:
    """
    What one solid occupies of the slab from ``zlow`` to ``zhigh`` after the occupancy rule.

    ``region`` is the occupied cross-section on the scene grid. Where its
    boundary would cross an edge of an earlier solid between grid points, the
    grid rounds it, possibly to nothing for a sliver narrower than a grid unit.
    The occupied volume is then exactly ``footprint`` extruded from ``zlow`` to
    ``zhigh``, minus the occupied volumes of ``preceding``: the prisms of
    earlier solids that claim part of it. The exact cross-section can then vary
    with z by less than a grid unit. Everywhere else, ``footprint`` is
    ``region`` and ``preceding`` is empty.

    Prisms compare by identity, so that ``preceding`` can refer to them.
    """

    region: kdb.Region
    zlow: int
    zhigh: int
    footprint: kdb.Region
    """
    The solid's own claim, the same over the whole height of the prism: its
    shapes as drawn, which can overlap one another where they are inexact.
    """

    preceding: Tuple[OccupiedPrism, ...] = ()


@dataclass(frozen=True)
class OccupiedSolid:
    """What one solid occupies: disjoint from every prism of every other solid."""

    solid: SceneSolid
    """The solid as grown, before the occupancy rule."""

    prisms: Tuple[OccupiedPrism, ...]
    """Ordered by height. Empty if earlier solids occupy all of it."""


@dataclass(frozen=True)
class OccupiedSceneSolids:
    """
    A scene's physical stack after the occupancy rule: the field from ``zlow``
    to ``zhigh``, every point occupied by exactly one solid.

    The stack encloses every solid and the scene's domain box. Without a domain,
    it reaches the field margin above the highest solid. It is the physical
    stack extent of the electrostatic domain. Exterior padding adds background
    outside it without changing any prism.
    """

    grid_um: Fraction
    """The length of one grid unit in µm, from the scene's grid and length unit."""

    field: kdb.Box
    """The lateral extent of the stack, as :attr:`SceneSolids.field`."""

    zlow: int
    zhigh: int

    solids: Tuple[OccupiedSolid, ...]
    """
    Every solid of :func:`scene_solids` in the same order, which is
    precedence, then the background.
    """


def occupied_scene_solids(scene: PEX25DScene, *, field_margin_um: float) -> OccupiedSceneSolids:
    """
    Apply the occupancy rule to the grown solids of a scene, in its grid units.

    The first solid claiming a point occupies it, and the background fills the
    rest of the stack. ``field_margin_um`` bounds the field as in
    :func:`scene_solids`, and the stack above the highest solid of a scene
    without a domain. Consecutive slabs of one solid with the same
    cross-section and footprint form one prism.

    Raises ExportError for a scene without background, for a solid beyond
    the field, for overlapping conductors of different electrical bodies, and
    where :func:`scene_solids` does. Raises ExporterUnavailable without
    KLayout, which loads only when this is called.
    """
    try:
        from ...klayout import pex25d_solids
    except ImportError as exc:
        raise ExporterUnavailable(f"Scene solids require KLayout: {exc}") from exc
    return pex25d_solids.occupied_scene_solids(scene, field_margin_um=field_margin_um)
