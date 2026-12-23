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
Grow the solids of a resolved PEX25D scene, for :func:`kpex.plugin_api.v1.scene_solids`,
and apply the occupancy rule to them, for :func:`kpex.plugin_api.v1.occupied_scene_solids`.

A conformal film is measured from the root of its WRAPS chain. Over and beside
the root it reaches the summed THICKNESS_OVER_WRAPPED and
THICKNESS_BESIDE_WRAPPED of the chain. Where the root is absent, it reaches
its own THICKNESS_ON_FIELD above the root's bottom face, which already
includes the films it wraps. Its solid is the union of both; the occupancy
rule leaves the inner films visible where they overlap.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property
import math
from typing import Any, Dict, Iterable, Iterator, List, Optional, Set, Tuple

import klayout.db as kdb

from ..log import warning
from ..plugin_api.v1.electrostatic_domain import grid_um
from ..pex25d.electrical import ElectricalBody, conductor_body, ground_body, solver_body_names
from ..pex25d.protobuf import pex25d_dielectric_pb2
from ..pex25d.resolver import conformal_wrap_problem
from ..plugin_api.v1.pex25d_scene_exporter import ExportError
from ..plugin_api.v1.pex25d_scene_solids import (
    OccupiedPrism, OccupiedSceneSolids, OccupiedSolid, ScenePrism, SceneSolid, SceneSolids, SolidKind,
)
from ..plugin_api.v1.pex25d_scene_tools import GroundGeometryError
from .native_coordinates import NATIVE_EXTENT_MAX
from .pex25d_ground import (
    check_native_ground_coordinate, ground_openings, insert_polygons, region_of, retained_ground_region,
)
from .planar_geometry import (
    grid_area, grid_polygon, region_covered, region_difference_area, region_enclosed, regions_meet, regions_overlap,
)


def scene_solids(scene: Any, *, field_margin_um: float) -> SceneSolids:
    builder = _SceneSolidsBuilder(scene, field_margin_um)
    try:
        return builder.build()
    except GroundGeometryError as exc:
        raise ExportError(f"Native export geometry cannot be represented: {exc}") from exc


def occupied_scene_solids(scene: Any, *, field_margin_um: float) -> OccupiedSceneSolids:
    if not scene.HasField('background'):
        raise ExportError("The scene declares no background dielectric")
    builder = _SceneSolidsBuilder(scene, field_margin_um)
    try:
        solids = builder.build()
    except GroundGeometryError as exc:
        raise ExportError(f"Native export geometry cannot be represented: {exc}") from exc
    check_within_field(solids.solids, solids.field)
    builder.check_ground_shorts(solids.solids)
    zlow, zhigh = builder.stack_heights(solids.solids)
    background = SceneSolid(kind=SolidKind.BACKGROUND, name=scene.background.name,
                            prisms=prisms((kdb.Region(solids.field), zlow, zhigh)),
                            background=scene.background)
    occupancy = _Occupancy(scene, (*solids.solids, background), zlow, zhigh)
    return OccupiedSceneSolids(grid_um=solids.grid_um, field=solids.field, zlow=zlow, zhigh=zhigh,
                               solids=occupancy.occupied())


def check_within_field(solids: Tuple[SceneSolid, ...], field: kdb.Box):
    """Reject solids the background cannot enclose: only a resolved scene can still have them."""
    field_region = kdb.Region(field)
    for solid in solids:
        for prism in solid.prisms:
            if not (prism.region - field_region).is_empty():
                where = f" on '{solid.conductor_region.layer}'" if solid.kind is SolidKind.CONDUCTOR else ''
                raise ExportError(f"The {solid.kind.value} '{solid.name}'{where} extends beyond the export field")


def check_finite_contacts(scene: Any):
    """Check conductive geometry without constructing export fields or dielectrics."""
    builder = _SceneSolidsBuilder(scene, 0)
    builder.check_finite_conductors(builder.conductor_solids())


# Share of its area by which the grid may change a ground plane without a warning. The capacitance to the plane grows
# about in proportion to its area, so this is a fiftieth of the relative error that FasterCap stops at by default (5 %,
# see `--tolerance`). Common grids stay below: an edge of 300 µm changes 0.02 % of 800 µm² at most on a grid of 1 nm.
MAX_GROUND_AREA_CHANGE = Fraction(1, 1000)


@dataclass(frozen=True)
class GroundRounding:
    """What the grid changes of the ground plane, where edges of its cutouts cross between grid points."""
    changed_share: Fraction = Fraction(0)  # area it adds or removes, relative to the area of the ground on the grid
    touched_conductors: Tuple[str, ...] = ()  # by the ground on the grid only

    def area_warning(self, ground_name: str) -> Optional[str]:
        if self.changed_share <= MAX_GROUND_AREA_CHANGE:
            return None
        return (f"The grid changes {float(self.changed_share):.2%} of the area of ground plane '{ground_name}', "
                f"as edges of its cutouts cross between grid points. Use a finer GRID")


def ground_rounding(scene: Any) -> GroundRounding:
    """
    Compare the ground plane of the scene solids with the one drawn, inside of the domain. The field of a scene without
    one depends on the margin of the exporter, so only the bounds of the finite geometry count here.
    Raises ExportError and GroundGeometryError for a scene without solids.
    """
    builder = _SceneSolidsBuilder(scene, 0)
    return builder.ground_rounding(builder.conductor_solids())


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
        conductors = self.conductor_solids()
        if self.scene.HasField('ground_plane'):
            solids.append(self.ground_plane_solid())
            self.check_ground_rounding(conductors)
        solids.extend(conductors)
        for dielectric in self.scene.dielectrics:
            solids.append(self.dielectric_solid(dielectric))
        if self.scene.HasField('electrical_reference'):
            self.check_finite_conductors(solids)
        return SceneSolids(grid_um=self.grid_um, field=self.field, solids=tuple(solids))

    def conductor_solids(self) -> List[SceneSolid]:
        return [self.conductor_solid(conductor, region) for conductor in self.scene.conductors
                for region in conductor.regions]

    def check_finite_conductors(self, solids: List[SceneSolid]):
        """Reject missing matrix axes and shorts before applying material precedence."""
        reference = self.scene.electrical_reference
        ll, ur = reference.box.lower_left, reference.box.upper_right
        names = solver_body_names(self.scene)
        present = set()
        bodies = [(solid.body, prism) for solid in solids if solid.kind == SolidKind.CONDUCTOR
                  for prism in solid.prisms]
        # Include coincident boundaries. Copper plates can short along a single
        # edge or through adjacent foils even when they share no volume.
        bodies.sort(key=lambda item: item[1].region.bbox().left)
        active: List[Tuple[ElectricalBody, ScenePrism]] = []
        for body, prism in bodies:
            present.add(body)
            box = prism.region.bbox()
            if reference.exterior == reference.GROUNDED and (
                    box.left <= ll.x or box.right >= ur.x or box.bottom <= ll.y or box.top >= ur.y
                    or prism.zlow <= ll.z or prism.zhigh >= ur.z):
                raise ExportError(f"Conductor '{names[body]}' touches the grounded enclosure")
            active = [(net, other) for net, other in active if other.region.bbox().right >= box.left]
            for net, other in active:
                if net == body or other.zhigh < prism.zlow or prism.zhigh < other.zlow:
                    continue
                if box.touches(other.region.bbox()) and regions_meet(prism.region, other.region):
                    raise ExportError(f"Conductors '{names[net]}' and '{names[body]}' touch or overlap")
            active.append((body, prism))
        for body, label in names.items():
            if body not in present:
                raise ExportError(f"Conductor '{label}' has no finite geometry for a matrix axis")

    def stack_heights(self, solids: Tuple[SceneSolid, ...]) -> Tuple[int, int]:
        """
        The heights of the physical stack: every solid and the domain box, or
        the field margin above the highest solid of a scene without a domain.
        """
        heights = [z for solid in solids for prism in solid.prisms for z in (prism.zlow, prism.zhigh)]
        if not heights:
            raise ExportError("The scene has no solids")
        zlow, zhigh = min(heights), max(heights)
        domain = self.scene.domain
        if domain.origin in (domain.ORIGIN_DOMAIN_BOX, domain.ORIGIN_DOMAIN_MARGIN):
            zlow, zhigh = min(zlow, domain.box.lower_left.z), max(zhigh, domain.box.upper_right.z)
        else:  # the field rejects any other origin
            zhigh += self.field_margin
        return zlow, zhigh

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

    @cached_property
    def ground_openings(self) -> kdb.Region:
        return ground_openings(self.scene.ground_plane)

    @cached_property
    def ground_is_exact(self) -> bool:
        """
        Whether the ground on the grid is the one drawn. Edges along the axes only cross at grid points. With others,
        cutouts that cross nothing leave a hole of their own shape.
        """
        if all(polygon.is_rectilinear() for polygon in self.ground_openings.each()):
            return True
        if max(self.field.width(), self.field.height()) > NATIVE_EXTENT_MAX:
            raise GroundGeometryError(f"The export field is wider or taller than {NATIVE_EXTENT_MAX} grid units")
        return Counter(grid_area(self.ground_openings)) == Counter(grid_area(self.removed_ground))

    @cached_property
    def removed_ground(self) -> kdb.Region:
        """What the ground on the grid lacks of the field."""
        return self.field_region - self.ground_region

    def conductors_beside_ground(self, solids: Iterable[SceneSolid]) -> Iterator[Tuple[SceneSolid, ScenePrism]]:
        """The prisms of other electrical bodies than the ground at its heights, touching ones included."""
        ground = self.scene.ground_plane
        reference = ground_body(self.scene)
        for solid in solids:
            if solid.kind is SolidKind.CONDUCTOR and solid.body != reference:
                for prism in solid.prisms:
                    if prism.zlow <= ground.zhigh and ground.zlow <= prism.zhigh:
                        yield solid, prism

    def ground_rounding(self, conductors: Iterable[SceneSolid]) -> GroundRounding:
        """Compare the ground on the grid with the one drawn, inside of the field."""
        if self.ground_is_exact:
            return GroundRounding()
        changed_area = region_difference_area(self.ground_openings, self.removed_ground,
                                              grid_polygon(kdb.Polygon(self.field)))
        # NOTE: Region.area() drops the half grid unit² that a polygon with sloped edges can have
        ground_area = Fraction(sum(polygon.area2() for polygon in self.ground_region.each()), 2)
        touched = dict.fromkeys(solid.name for solid, prism in self.conductors_beside_ground(conductors)
                                if regions_meet(self.ground_region, prism.region)
                                and region_enclosed(prism.region, self.ground_openings))
        return GroundRounding(changed_share=changed_area / ground_area, touched_conductors=tuple(touched))

    def check_ground_rounding(self, conductors: Iterable[SceneSolid]):
        """Reject a ground on the grid that touches other conductors than the one drawn, and warn of its area."""
        rounding = self.ground_rounding(conductors)
        name = self.scene.ground_plane.name
        if rounding.touched_conductors:
            raise ExportError(f"The grid rounds the ground plane '{name}' onto conductors that do not touch it as "
                              f"drawn: {', '.join(rounding.touched_conductors)}. Use a finer GRID")
        # NOTE: here rather than when validating the scene to export, as only the exporter knows the margin of the field
        area_warning = rounding.area_warning(name)
        if area_warning:
            warning(area_warning)

    def check_ground_shorts(self, solids: Iterable[SceneSolid]):
        """Reject conductors in a part of the ground that its cross-section on the grid lacks (see _Occupancy)."""
        if not self.scene.HasField('ground_plane') or self.ground_is_exact:
            return
        ground = self.scene.ground_plane
        names = solver_body_names(self.scene)
        for solid, prism in self.conductors_beside_ground(solids):
            zlow, zhigh = max(prism.zlow, ground.zlow), min(prism.zhigh, ground.zhigh)
            if zlow < zhigh and not region_covered(prism.region, self.ground_openings):
                raise overlap_error(names[ground_body(self.scene)], names[solid.body], zlow, zhigh)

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
        if dielectric.HasField('footprint') and dielectric.kind != kinds.DIELECTRIC_KIND_SLAB:
            raise ExportError(f"Dielectric '{dielectric.name}' has a footprint but is not a slab")
        if dielectric.kind in (kinds.DIELECTRIC_KIND_SIMPLE, kinds.DIELECTRIC_KIND_SLAB):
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
        """A finite slab uses its footprint. Other bands fill the lateral window."""
        if dielectric.zhigh <= dielectric.zlow:
            warning(f"Simple dielectric '{dielectric.name}' has no height; skipping")
            return []
        if dielectric.HasField('footprint'):
            # As drawn: merging would round where the polygons cross between grid points
            occupied = kdb.Region()
            insert_polygons(occupied, dielectric.footprint.polygons)
            if occupied.is_empty() or not (occupied - self.field_region).is_empty():
                raise ExportError(f"Slab '{dielectric.name}' has an empty footprint or extends outside the physical window")
            return [(occupied, dielectric.zlow, dielectric.zhigh)]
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
            problem = conformal_wrap_problem(film.name, wrapped)
            if problem is not None:
                raise ExportError(problem)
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


def overlap_error(first: str, second: str, zlow: int, zhigh: int) -> ExportError:
    return ExportError(f"Conductors '{first}' and '{second}' overlap from z {zlow} to {zhigh} (grid units)")


class _Run:
    """The occupied prism of one solid while the slabs above may still extend it."""

    def __init__(self, region: kdb.Region, footprint: kdb.Region, zlow: int, zhigh: int, exact: bool):
        self.region = region
        self.footprint = footprint
        self.zlow = zlow
        self.zhigh = zhigh
        self.exact = exact
        self.preceding: Dict[int, _Run] = {}

    def extends(self, region: kdb.Region, footprint: kdb.Region, zlow: int, exact: bool) -> bool:
        return (self.zhigh == zlow and self.exact == exact and (self.region ^ region).is_empty()
                and (exact or Counter(grid_area(self.footprint)) == Counter(grid_area(footprint))))


class _Occupancy:
    """
    The occupancy rule, slab by slab between consecutive solid heights.

    A claim is the solid's shapes as drawn: merging them would round their
    union where their edges cross between grid points. A cross-section is exact
    where neither the claim nor any earlier shape it touches has an edge off the
    grid axes: the boolean then only creates grid points. Elsewhere, the prism
    keeps its claim and the earlier prisms touching it, so that a mesher can
    form the interface exactly. All decisions, which solid occupies anything and
    whether conductors overlap or touch it included, are made on the shapes as
    drawn; the rounded boolean only gives the cross-section on the grid.
    """

    def __init__(self, scene: Any, solids: Tuple[SceneSolid, ...], zlow: int, zhigh: int):
        self.solids = solids
        self.names = solver_body_names(scene)
        heights = {zlow, zhigh} | {z for solid in solids for prism in solid.prisms
                                   for z in (prism.zlow, prism.zhigh) if zlow < z < zhigh}
        self.slabs = list(zip(sorted(heights), sorted(heights)[1:]))
        self.runs: List[List[_Run]] = [[] for _ in solids]
        for z0, z1 in self.slabs:
            self.occupy_slab(z0, z1)

    def occupy_slab(self, z0: int, z1: int):
        claimed = kdb.Region()
        claimed_on_axes = kdb.Region()
        claimed_off_axes = kdb.Region()
        conductors: Dict[ElectricalBody, kdb.Region] = {}
        slab_runs: List[_Run] = []
        for index, solid in enumerate(self.solids):
            claim = kdb.Region()
            for prism in solid.prisms:
                if prism.zlow <= z0 and z1 <= prism.zhigh:
                    claim += prism.region
            if claim.is_empty():
                continue
            if solid.kind in (SolidKind.GROUND_PLANE, SolidKind.CONDUCTOR):
                self.check_short(solid.body, claim, conductors, z0, z1)
            on_axes, off_axes = kdb.Region(), kdb.Region()
            for polygon in claim.each():
                (on_axes if polygon.is_rectilinear() else off_axes).insert(polygon)
            exact = off_axes.is_empty() and not regions_meet(claimed_off_axes, claim)
            if exact:
                region = claim - claimed_on_axes
                occupies = not region.is_empty()
            else:
                region = claim - claimed
                occupies = not region_covered(claim, claimed)
            claimed += claim
            claimed_on_axes += on_axes
            claimed_off_axes += off_axes
            if not occupies:
                continue
            runs = self.runs[index]
            run = runs[-1] if runs else None
            if run is None or not run.extends(region, claim, z0, exact):
                run = _Run(region, region if exact else claim, z0, z1, exact)
                runs.append(run)
            run.zhigh = z1
            if not exact:
                for other in slab_runs:
                    if regions_meet(other.footprint, claim):
                        run.preceding.setdefault(id(other), other)
            slab_runs.append(run)

    def check_short(self, body: ElectricalBody, claim: kdb.Region, conductors: Dict[ElectricalBody, kdb.Region],
                    z0: int, z1: int):
        for other, region in conductors.items():
            if other != body and regions_overlap(region, claim):
                raise overlap_error(self.names[other], self.names[body], z0, z1)
        conductors.setdefault(body, kdb.Region()).insert(claim)

    def occupied(self) -> Tuple[OccupiedSolid, ...]:
        frozen: Dict[int, OccupiedPrism] = {}
        result = []
        for solid, runs in zip(self.solids, self.runs):
            prisms_of_solid = []
            for run in runs:
                prism = OccupiedPrism(region=run.region, zlow=run.zlow, zhigh=run.zhigh, footprint=run.footprint,
                                      preceding=tuple(frozen[key] for key in run.preceding))
                frozen[id(run)] = prism
                prisms_of_solid.append(prism)
            result.append(OccupiedSolid(solid=solid, prisms=tuple(prisms_of_solid)))
        return tuple(result)


def prisms(*claims: Tuple[kdb.Region, int, int]) -> Tuple[ScenePrism, ...]:
    """The prisms of the claims that have volume."""
    return tuple(ScenePrism(region, zlow, zhigh) for region, zlow, zhigh in claims
                 if zhigh > zlow and not region.is_empty())
