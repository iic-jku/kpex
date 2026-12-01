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
Grow the solids of a resolved PEX25D scene, for :func:`kpex.plugin_api.v1.scene_solids`.

A conformal film is measured from the root of its WRAPS chain. Over and beside
the root it reaches the summed THICKNESS_OVER_WRAPPED and
THICKNESS_BESIDE_WRAPPED of the chain. Where the root is absent, it reaches
its own THICKNESS_ON_FIELD above the root's bottom face, which already
includes the films it wraps. Its solid is the union of both; the occupancy
rule leaves the inner films visible where they overlap.
"""

from __future__ import annotations

from fractions import Fraction
from functools import cached_property
import math
from typing import Any, Dict, List, Set, Tuple

import klayout.db as kdb

from ..log import warning
from ..pex25d.electrical import conductor_body, ground_body
from ..pex25d.protobuf import pex25d_dielectric_pb2
from ..plugin_api.v1.pex25d_scene_exporter import ExportError
from ..plugin_api.v1.pex25d_scene_solids import ScenePrism, SceneSolid, SceneSolids, SolidKind
from ..plugin_api.v1.pex25d_scene_tools import GroundGeometryError
from .pex25d_ground import check_native_ground_coordinate, region_of, retained_ground_region


def scene_solids(scene: Any, *, field_margin_um: float) -> SceneSolids:
    builder = _SceneSolidsBuilder(scene, field_margin_um)
    try:
        return builder.build()
    except GroundGeometryError as exc:
        raise ExportError(f"Native export geometry cannot be represented: {exc}") from exc


def grid_um(units: Any) -> Fraction:
    """The length of one grid unit in µm."""
    if units.grid_numerator <= 0 or units.grid_denominator <= 0:
        raise ExportError(f"The scene's grid {units.grid_numerator}/{units.grid_denominator} "
                          f"is not positive")
    length_unit_um = {
        units.LENGTH_UNIT_UM: Fraction(1),
        units.LENGTH_UNIT_NM: Fraction(1, 1000),
        units.LENGTH_UNIT_M: Fraction(1_000_000),
    }
    if units.length not in length_unit_um:
        names = type(units).LengthUnit
        name = names.Name(units.length) if units.length in names.values() else units.length
        raise ExportError(f"The scene's length unit {name} is none of um, nm and m")
    return Fraction(units.grid_numerator, units.grid_denominator) * length_unit_um[units.length]


def margin_grid_units(field_margin_um: float, grid_length_um: Fraction) -> int:
    """The margin in whole grid units, rounded up so that the field never falls short of it."""
    if isinstance(field_margin_um, bool) or not isinstance(field_margin_um, (int, float)) \
            or not math.isfinite(field_margin_um) or field_margin_um < 0:
        raise ExportError(f"'field_margin_um' must be a finite number >= 0 (in µm), "
                          f"got {field_margin_um!r}")
    # The decimal the caller wrote, not its binary approximation, which would
    # round 0.1 µm on a 0.001 µm grid up to 101 grid units.
    return math.ceil(Fraction(str(field_margin_um)) / grid_length_um)


class _SceneSolidsBuilder:
    def __init__(self, scene: Any, field_margin_um: float):
        self.scene = scene
        self.grid_um = grid_um(scene.units)
        self.field_margin = margin_grid_units(field_margin_um, self.grid_um)
        self.layers = {layer.name: layer for layer in scene.layers}
        self.dielectrics = {dielectric.name: dielectric for dielectric in scene.dielectrics}
        self.layer_footprints: Dict[str, kdb.Region] = {}

    def build(self) -> SceneSolids:
        solids: List[SceneSolid] = []
        if self.scene.HasField('ground_plane'):
            solids.append(self.ground_plane_solid())
        for conductor in self.scene.conductors:
            for conductor_region in conductor.regions:
                solids.append(self.conductor_solid(conductor, conductor_region))
        for dielectric in self.scene.dielectrics:
            solids.append(self.dielectric_solid(dielectric))
        return SceneSolids(grid_um=self.grid_um, field=self.field, solids=tuple(solids))

    # ---------------------------------------------------------------- field

    @cached_property
    def field(self) -> kdb.Box:
        domain = self.scene.domain
        if domain.origin in (domain.ORIGIN_DOMAIN_BOX, domain.ORIGIN_DOMAIN_MARGIN):
            box, margin = domain.box, 0
        elif domain.origin == domain.ORIGIN_UNSPECIFIED:
            if not domain.HasField('geometry_bounds'):
                raise ExportError("The scene has neither a domain nor finite geometry, so "
                                  "there is nothing to bound the unbounded materials with")
            box, margin = domain.geometry_bounds, self.field_margin
        else:
            raise ExportError(f"The scene's domain has the unknown origin {domain.origin}")

        left, bottom = box.lower_left.x - margin, box.lower_left.y - margin
        right, top = box.upper_right.x + margin, box.upper_right.y + margin
        # Check before constructing a native box: oversized protobuf coordinates
        # would wrap, and the upper endpoint hangs native subtraction.
        try:
            for coordinate in (left, bottom, right, top):
                check_native_ground_coordinate(coordinate)
        except GroundGeometryError as exc:
            raise ExportError(f"Export field cannot be represented: {exc}") from exc
        if right <= left or top <= bottom:
            raise ExportError(f"The export field from ({left}, {bottom}) to ({right}, {top}) "
                              f"grid units has no area")
        return kdb.Box(left, bottom, right, top)

    @cached_property
    def field_region(self) -> kdb.Region:
        return kdb.Region(self.field)

    # -------------------------------------------------------------- bodies

    @cached_property
    def ground_region(self) -> kdb.Region:
        retained = retained_ground_region(self.scene.ground_plane, self.field_region)
        if retained.is_empty():
            raise ExportError("Ground cutouts remove the complete reference body inside the export field")
        return retained

    def ground_plane_solid(self) -> SceneSolid:
        ground = self.scene.ground_plane
        return SceneSolid(kind=SolidKind.GROUND_PLANE,
                          name=ground.name,
                          prisms=prisms((self.ground_region, ground.zlow, ground.zhigh)),
                          body=ground_body(self.scene))

    def conductor_solid(self, conductor: Any, conductor_region: Any) -> SceneSolid:
        layer = self.layers.get(conductor_region.layer)
        if layer is None:
            raise ExportError(f"Conductor '{conductor.name}' has geometry on "
                              f"'{conductor_region.layer}', which the scene does not declare")
        return SceneSolid(kind=SolidKind.CONDUCTOR,
                          name=conductor.name,
                          prisms=prisms((region_of(conductor_region), layer.zlow, layer.zhigh)),
                          body=conductor_body(conductor),
                          conductor=conductor,
                          conductor_region=conductor_region)

    # ---------------------------------------------------------- dielectrics

    def dielectric_solid(self, dielectric: Any) -> SceneSolid:
        kinds = pex25d_dielectric_pb2()
        if dielectric.kind == kinds.DIELECTRIC_KIND_SIMPLE:
            claims = self.simple_claims(dielectric)
        elif dielectric.kind == kinds.DIELECTRIC_KIND_CONFORMAL:
            claims = self.conformal_claims(dielectric)
        else:
            raise ExportError(f"Dielectric '{dielectric.name}' has no supported kind "
                              f"({dielectric.kind})")
        return SceneSolid(kind=SolidKind.DIELECTRIC,
                          name=dielectric.name,
                          prisms=prisms(*claims),
                          dielectric=dielectric)

    def simple_claims(self, dielectric: Any) -> List[Tuple[kdb.Region, int, int]]:
        """A band spans the whole field; the films it encloses win by depth."""
        if dielectric.zhigh <= dielectric.zlow:
            warning(f"Simple dielectric '{dielectric.name}' has no height; skipping")
            return []
        return [(self.field_region.dup(), dielectric.zlow, dielectric.zhigh)]

    def conformal_claims(self, dielectric: Any) -> List[Tuple[kdb.Region, int, int]]:
        root, beside, over = self.wraps_chain(dielectric)
        footprint, root_zlow, root_zhigh = self.root_profile(dielectric, root)
        grown = (footprint.sized(beside) if beside else footprint) & self.field_region
        over_top = root_zhigh + over
        claims = [(grown, root_zlow, over_top)]
        if dielectric.thickness_on_field > 0:
            field_top = root_zlow + dielectric.thickness_on_field
            claims.append((self.field_region - grown, root_zlow, field_top))
            if field_top > over_top:
                # Beside the root, the film reaches the field top as well.
                claims.append((grown - footprint, over_top, field_top))
        return claims

    def wraps_chain(self, dielectric: Any) -> Tuple[str, int, int]:
        """
        The root of a conformal film's WRAPS chain, and the film's offsets from
        it: THICKNESS_BESIDE_WRAPPED and THICKNESS_OVER_WRAPPED summed along the chain.
        """
        kinds = pex25d_dielectric_pb2()
        beside = over = 0
        film = dielectric
        seen: Set[str] = set()
        while True:
            if film.name in seen:
                raise ExportError(f"WRAPS chain through '{film.name}' is cyclic")
            seen.add(film.name)
            beside += film.thickness_beside_wrapped
            over += film.thickness_over_wrapped
            wrapped = self.dielectrics.get(film.wraps)
            if wrapped is None:
                return film.wraps, beside, over
            if wrapped.kind == kinds.DIELECTRIC_KIND_SIMPLE:
                # A band has neither sides nor a field, so PEX25D 1.0 defines no
                # growth on it: https://github.com/iic-jku/kpex/issues/659
                raise ExportError(f"Conformal dielectric '{film.name}' wraps the simple "
                                  f"dielectric '{wrapped.name}', on which PEX25D defines "
                                  f"no conformal growth")
            if wrapped.kind != kinds.DIELECTRIC_KIND_CONFORMAL:
                raise ExportError(f"Dielectric '{wrapped.name}' has no supported kind "
                                  f"({wrapped.kind})")
            film = wrapped

    def root_profile(self, dielectric: Any, root: str) -> Tuple[kdb.Region, int, int]:
        """
        The footprint and z extent of the conductor layer or ground plane at the
        root of a film's WRAPS chain. Ground openings also apply to its films.
        """
        layer = self.layers.get(root)
        if layer is not None:
            return self.layer_footprint(root), layer.zlow, layer.zhigh
        ground = self.scene.ground_plane
        if self.scene.HasField('ground_plane') and root == ground.name:
            return self.ground_region, ground.zlow, ground.zhigh
        raise ExportError(f"Dielectric '{dielectric.name}' is rooted on '{root}', "
                          f"which is not a profile of the scene")

    def layer_footprint(self, layer_name: str) -> kdb.Region:
        """Every conductor's geometry on one layer, unioned across nets."""
        if layer_name not in self.layer_footprints:
            region = kdb.Region()
            for conductor in self.scene.conductors:
                for conductor_region in conductor.regions:
                    if conductor_region.layer == layer_name:
                        region += region_of(conductor_region)
            self.layer_footprints[layer_name] = region.merged()
        return self.layer_footprints[layer_name]


def prisms(*claims: Tuple[kdb.Region, int, int]) -> Tuple[ScenePrism, ...]:
    """The prisms of the claims that have volume."""
    return tuple(ScenePrism(region, zlow, zhigh) for region, zlow, zhigh in claims
                 if zhigh > zlow and not region.is_empty())
