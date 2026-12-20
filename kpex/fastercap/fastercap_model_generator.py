#
# --------------------------------------------------------------------------------
# SPDX-FileCopyrightText: 2024-2025 Martin Jan Köhler and Harald Pretl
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

# A class providing a service for building FastCap2 or FasterCap models
#
# This class is used the following way:
#
# 1) Create a FasterCapModelBuilder object
#    Specify the default k value which is the k assumed for "empty space".
#    You can also specify a maximum area and the "b" parameter for the
#    triangulation. The b parameter corresponds to the minimum angle
#    and should be <=1 (b=sin(min_angle)*2).
#    I.e. b=1 -> min_angle=30 deg, b=0.5 -> min_angle~14.5 deg.
#
# 2) Add material definitions for the dielectrics
#    Each material definition consists of a k value and
#    a material name.
#
# 3) Add layers in the 2.5d view fashion
#    Each layer is a sheet in 3d space that is extruded in vertical
#    direction with the given start and stop z (or height)
#    The layer must be a DRC::Layer or RBA::Region object.
#
#    Layers can be added in two ways:
#
#    * As conductors: specify the net name
#
#    * As dielectric layer: specify the material name
#
#    The layers can intersect. The package resolves intersections
#    based on priority: conductors first, dielectrics according to
#    their position in the "materials" definition (first entries have
#    higher prio)
#
# 4) Generate a 3d model using "generate"
#    This method returns an object you can use to generate STL files
#    or FastCap files.


from __future__ import annotations

import base64
import bisect
from collections import defaultdict
import hashlib
import os
from pathlib import Path
from typing import *
from dataclasses import dataclass
import math

import klayout.db as kdb

from .deck_paths import DeckPaths
from ..log import (
    debug,
    info,
    warning,
    error,
    subproc
)


@dataclass
class FasterCapModelBuilder:
    dbu: float
    """Database unit"""

    k_void: float
    """Default dielectric of 'empty space'"""

    delaunay_amax: float
    """Maximum area parameter for the Delaunay triangulation"""

    delaunay_b: float
    """
    The delaunay_b parameter for the Delaunay triangulation 
    corresponds to the minimum angle
    and should be <=1 (b=sin(min_angle)*2).
    I.e. b=1 -> min_angle=30 deg, b=0.5 -> min_angle~14.5 deg.
    """

    def __init__(self,
                 dbu: float,
                 k_void: float,
                 delaunay_amax: float = 0.0,
                 delaunay_b: float = 1.0,
                 ):
        self.dbu = dbu
        self.k_void = k_void
        self.delaunay_amax = delaunay_amax
        self.delaunay_b = delaunay_b

        self.materials: Dict[str, float] = {}
        self.net_names: List[str] = []
        self.group_by_conductor: Dict[str, str] = {}

        #                           layer,            zstart, zstop
        self.clayers: Dict[str, List[Tuple[kdb.Region, float, float]]] = {}
        self.dlayers: Dict[str, List[Tuple[kdb.Region, float, float]]] = {}

        info(f"DBU: {'%.12g' % self.dbu}")
        info(f"Delaunay b: {'%.12g' % self.delaunay_b}")
        info(f"Delaunay area_max: {'%.12g' % self.delaunay_amax}")

    def add_material(self, name: str, k: float):
        self.materials[name] = k

    def add_dielectric(self,
                       material_name: str,
                       layer: kdb.Region,
                       z: float,
                       height: float):
        if hasattr(layer, 'data'):
            layer = layer.data
        self._add_layer(name=material_name, layer=layer, is_dielectric=True, z=z, height=height)

    def add_conductor(self,
                      net_name: str,
                      layer: kdb.Region,
                      z: float,
                      height: float,
                      group_name: Optional[str] = None):
        """
        :param net_name: the name of the conductor
        :param group_name: of the conductors that touch, as they are parts of one net, which have no surfaces
                           between them (see FasterCapModelGenerator), by default the conductor is on its own
        """
        if hasattr(layer, 'data'):
            layer = layer.data
        self.group_by_conductor[net_name] = group_name or net_name
        self._add_layer(name=net_name, layer=layer, is_dielectric=False, z=z, height=height)

    def _norm2z(self, z: float) -> float:
        return z * self.dbu

    def _z2norm(self, z: float) -> float:
        return math.floor(z / self.dbu + 1e-6)

    def _add_layer(self,
                   name: str,
                   layer: kdb.Region,
                   z: float,
                   height: float,
                   is_dielectric: bool):
        if is_dielectric and name not in self.materials:
            raise ValueError(f"Unknown material {name} - did you use 'add_material'?")

        zstart: float = z
        zstop: float = zstart + height

        if is_dielectric:
            if name not in self.dlayers:
                self.dlayers[name] = []
            self.dlayers[name].append((layer, self._z2norm(zstart), self._z2norm(zstop)))
        else:
            if name not in self.clayers:
                self.clayers[name] = []
            self.clayers[name].append((layer, self._z2norm(zstart), self._z2norm(zstop)))

    def generate(self) -> Optional[FasterCapModelGenerator]:
        z: List[float] = []
        for ll in (self.dlayers, self.clayers):
            for k, v in ll.items():
                for l in v:
                    z.extend((l[1], l[2]))
        z = sorted([*{*z}])  # sort & uniq
        if len(z) == 0:
            return None

        gen = FasterCapModelGenerator(dbu=self.dbu,
                                      k_void=self.k_void,
                                      delaunay_amax=self.delaunay_amax,
                                      delaunay_b=self.delaunay_b,
                                      materials=self.materials,
                                      net_names=list(self.clayers.keys()),
                                      group_by_conductor=self.group_by_conductor)
        for zcurr in z:
            gen.next_z(self._norm2z(zcurr))

            for nn, v in self.clayers.items():
                for l in v:
                    if l[1] <= zcurr < l[2]:
                        gen.add_in(name=f"+{nn}", layer=l[0])
                    if l[1] < zcurr <= l[2]:
                        gen.add_out(name=f"+{nn}", layer=l[0])
            for mn, v in self.dlayers.items():
                for l in v:
                    if l[1] <= zcurr < l[2]:
                        gen.add_in(name=f"-{mn}", layer=l[0])
                    if l[1] < zcurr <= l[2]:
                        gen.add_out(name=f"-{mn}", layer=l[0])

            gen.finish_z()

        gen.finalize()
        return gen


@dataclass(frozen=True)
class HDielKey:
    outside: Optional[str]
    inside: Optional[str]

    def __str__(self) -> str:
        return f"{self.outside or 'void'} <-> {self.inside or 'void'}"

    @property
    def topic(self) -> str:
        return 'dielectric'

    def reversed(self) -> HDielKey:
        return HDielKey(self.inside, self.outside)


@dataclass(frozen=True)
class HCondKey:
    net_name: str
    outside: Optional[str]

    def __str__(self) -> str:
        return f"{self.outside or 'void'} <-> {self.net_name}"

    @property
    def topic(self) -> str:
        return 'conductor'


@dataclass(frozen=True)
class VKey:
    kk: HDielKey | HCondKey
    p0: kdb.DPoint
    de: kdb.DVector


@dataclass(frozen=True)
class Point:
    x: float
    y: float
    z: float

    def __sub__(self, other: Point) -> Point:
        return Point(self.x - other.x, self.y - other.y, self.z - other.z)

    @staticmethod
    def _coordinate(value: float) -> str:
        # Keep simple grid decimals when the only difference is the last
        # bit of the DBU conversion. A translated subdivision can need
        # more digits to remain on the segment shared by adjacent panels.
        compact = '%.12g' % value
        return compact if abs(float(compact) - value) <= math.ulp(value) else str(value)

    def to_fastcap(self) -> str:
        return ' '.join(map(self._coordinate, (self.x, self.y, self.z)))


@dataclass(frozen=True)
class Triangle:
    p0: Point
    p1: Point
    p2: Point

    def reversed(self) -> Triangle:
        return Triangle(self.p2, self.p1, self.p0)

    def outside_reference_point(self) -> Point:
        v1 = self.p1 - self.p0
        v2 = self.p2 - self.p0
        vp = Point(v1.y  * v2.z - v1.z * v2.y,
                   -v1.x * v2.z + v1.z * v2.x,
                   v1.x  * v2.y - v1.y * v2.x)
        vp_abs = math.sqrt(vp.x ** 2 + vp.y ** 2 + vp.z ** 2)
        rp = Point(self.p0.x + vp.x / vp_abs,
                   self.p0.y + vp.y / vp_abs,
                   self.p0.z + vp.z / vp_abs)
        return rp

    def to_fastcap(self) -> str:
        return ' '.join([p.to_fastcap() for p in (self.p0, self.p1, self.p2)])

    def __len__(self):
        return 3

    def __getitem__(self, i) -> Point:
        match i:
            case 0: return self.p0
            case 1: return self.p1
            case 2: return self.p2
            case _: raise IndexError("list index out of range")


@dataclass(frozen=True)
class Edge:
    p0: Point
    p1: Point

    def reversed(self) -> Edge:
        return Edge(self.p1, self.p0)


@dataclass
class FasterCapModelGenerator:
    dbu: float
    """Database unit"""

    k_void: float
    """Default dielectric of 'empty space'"""

    delaunay_amax: float
    """Maximum area parameter for the Delaunay triangulation"""

    delaunay_b: float
    """
    The delaunay_b parameter for the Delaunay triangulation 
    corresponds to the minimum angle
    and should be <=1 (b=sin(min_angle)*2).
    I.e. b=1 -> min_angle=30 deg, b=0.5 -> min_angle~14.5 deg.
    """

    materials: Dict[str, float]
    """Maps material name to dielectric k"""

    net_names: List[str]

    group_by_conductor: Dict[str, str]
    """The conductors that are parts of a net by the name of the net, the others are on their own"""

    def __init__(self,
                 dbu: float,
                 k_void: float,
                 delaunay_amax: float,
                 delaunay_b: float,
                 materials: Dict[str, float],
                 net_names: List[str],
                 group_by_conductor: Optional[Dict[str, str]] = None):
        self.k_void = k_void
        self.delaunay_amax = delaunay_amax
        self.delaunay_b = delaunay_b
        self.dbu = dbu
        self.materials = materials
        self.net_names = net_names
        self.group_by_conductor = group_by_conductor or {}
        self.check_output: Optional[Callable[[Path], None]] = None

        # NOTE: without surfaces between the conductors of a group, whose coincident panels would be singular.
        #       The charge they'd have is the one between the parts of a net, which no netlist has
        conductors_by_group: Dict[str, List[str]] = defaultdict(list)
        for conductor_name, group_name in self.group_by_conductor.items():
            conductors_by_group[group_name].append(conductor_name)
        self.conductors_by_group = conductors_by_group

        self.z: Optional[float] = None
        self.zz: Optional[float] = None
        self.layers_in: Dict[str, kdb.Region] = {}
        self.layers_out: Dict[str, kdb.Region] = {}
        self.state: Dict[str, kdb.Region] = {}
        self.current: Dict[str, List[kdb.Region]] = {}
        self.diel_data: Dict[HDielKey, List[Triangle]] = {}
        self.diel_vdata: Dict[VKey, kdb.Region] = {}
        self.cond_data: Dict[HCondKey, List[Triangle]] = {}
        self.cond_vdata: Dict[VKey, kdb.Region] = {}
        # Index slanted walls by their dominant Cartesian coordinate. Both
        # endpoints are already representable on the input integer grid.
        self._wall_vertices: Dict[VKey, Dict[int, kdb.Point]] = {}

    def reset(self):
        self.layers_in = {}
        self.layers_out = {}

    def other_conductors_of_group(self, conductor_name: str) -> List[str]:
        group_name = self.group_by_conductor.get(conductor_name, conductor_name)
        return [name for name in self.conductors_by_group.get(group_name, ()) if name != conductor_name]

    def add_in(self, name: str, layer: kdb.Region):
        debug(f"add_in: {name} -> {layer}")
        if name not in self.layers_in:
            # NOTE: Calling kdb.Region([]) with the empty list enforces, that a flat layer is created.
            #       The following "+=" packs the polynomials into this flat layer and
            #       does not copy the hierarchical layer from the LayoutToNetlist database.
            self.layers_in[name] = kdb.Region([])
        self.layers_in[name] += layer

    def add_out(self, name: str, layer: kdb.Region):
        debug(f"add_out: {name} -> {layer}")
        if name not in self.layers_out:
            # NOTE: Calling kdb.Region([]) with the empty list enforces, that a flat layer is created.
            #       The following "+=" packs the polynomials into this flat layer and
            #       does not copy the hierarchical layer from the LayoutToNetlist database.
            self.layers_out[name] = kdb.Region([])
        self.layers_out[name] += layer

    def finish_z(self):
        debug(f"Finishing layer z={self.z}")

        din: Dict[str, kdb.Region] = {}
        dout: Dict[str, kdb.Region] = {}
        all_in = kdb.Region()
        all_out = kdb.Region()
        occupied = kdb.Region()
        all_cin: Optional[kdb.Region] = None
        all_cout: Optional[kdb.Region] = None

        for names, prefix in ((self.net_names, '+'), (self.materials.keys(), '-')):
            for nn in names:
                mk = prefix + nn

                # compute merged events
                if mk not in self.current:
                    self.current[mk] = []
                lin, lout, current = self._merge_events(pyra=self.current[mk],
                                                        lin=self.layers_in.get(mk, None),
                                                        lout=self.layers_out.get(mk, None))
                debug(f"Merged events & status for {mk}:")
                debug(f"  in = {lin}")
                debug(f"  out = {lout}")
                debug(f"  state = {current}")

                if mk not in self.state:
                    self.state[mk] = kdb.Region()

                # Visibility follows conductor/material priority at this plane.
                # Deriving transitions from visible states also handles several
                # overlapping films revealed by the end of an inner film: only
                # the first surviving material owns the newly exposed region.
                visible = current - occupied
                lin = visible - self.state[mk]
                lout = self.state[mk] - visible
                self.state[mk] = visible

                din[mk] = lin
                dout[mk] = lout

                debug(f"Legalized events & status for '{mk}':")
                debug(f"  in = {din[mk]}")
                debug(f"  out = {dout[mk]}")
                debug(f"  state = {self.state[mk]}")

                all_in += lin
                all_out += lout
                occupied += visible

            if prefix == '+':
                all_cin = all_in.dup()
                all_cout = all_out.dup()

        debug(f"All conductor region in: {all_cin}")
        debug(f"All conductor region out: {all_cout}")

        # Check for overlaps on the independent aggregate. Reducing the
        # regions without an initial value aliases the only body, so in-place
        # subtraction would erase its state before the next z plane.
        for k, s in self.state.items():
            r: kdb.Region = s - occupied
            if not r.is_empty():
                error(f"State region of {k} ({s}) is not contained entirely "
                      f"in remaining all state region ({occupied}) - this means there is an overlap")
            occupied -= s

        # Now we have legalized the in and out events
        for mni in self.materials.keys():
            lin = din.get(f"-{mni}", None)
            if lin:
                lin = lin.dup()
                lin -= all_cout  # handled with the conductor
                for mno in self.materials.keys():
                    lout = dout.get(f"-{mno}", None)
                    if lout:
                        d: kdb.Region = lout & lin
                        if not d.is_empty():
                            self.generate_hdiel(below=mno, above=mni, layer=d)
                        lin -= lout
                if not lin.is_empty():
                    self.generate_hdiel(below=None, above=mni, layer=lin)

        for mno in self.materials.keys():
            lout = dout.get(f"-{mno}", None)
            if lout:
                lout = lout.dup()
                lout -= all_cin  # handled with the conductor
                for mni in self.materials.keys():
                    lin = din.get(f"-{mni}", None)
                    if lin:
                        lout -= lin
                if not lout.is_empty():
                    self.generate_hdiel(below=mno, above=None, layer=lout)

        for nn in self.net_names:
            lin = din.get(f"+{nn}", None)
            if lin:
                lin = lin.dup()
                for other in self.other_conductors_of_group(nn):
                    lout = dout.get(f"+{other}", None)
                    if lout:
                        lin -= lout
                for mno in self.materials.keys():
                    lout = dout.get(f"-{mno}", None)
                    if lout:
                        d = lout & lin
                        if not d.is_empty():
                            self.generate_hcond_in(net_name=nn, below=mno, layer=d)
                        lin -= lout
                if not lin.is_empty():
                    self.generate_hcond_in(net_name=nn, below=None, layer=lin)

        for nn in self.net_names:
            lout = dout.get(f"+{nn}", None)
            if lout:
                lout = lout.dup()
                lout -= all_cin  # handled with the conductor
                for mni in self.materials.keys():
                    lin = din.get(f"-{mni}", None)
                    if lin:
                        d = lout & lin
                        if not d.is_empty():
                            self.generate_hcond_out(net_name=nn, above=mni, layer=d)
                        lout -= lin
                if not lout.is_empty():
                    self.generate_hcond_out(net_name=nn, above=None, layer=lout)

    def next_z(self, z: float):
        debug(f"Next layer {z}")

        self.reset()

        if self.z is None:
            self.z = z
            return

        self.zz = z

        names = [f"+{nn}" for nn in self.net_names] + [f"-{mn}" for mn in self.materials]
        pieces = self._boundary_pieces({mk: self.state[mk] for mk in names if mk in self.state})

        for i, mni in enumerate(self.materials):
            # NOTE: the walls along a conductor are handled with the conductor,
            #       those between two materials with the first of them
            across = pieces.get(f"-{mni}", {})
            for mno in list(self.materials)[i + 1:]:
                for e in across.get(f"-{mno}", ()):
                    self.generate_vdiel(outside=mno, inside=mni, edge=e)
            for e in across.get(None, ()):
                self.generate_vdiel(outside=None, inside=mni, edge=e)

        for nn in self.net_names:
            across = pieces.get(f"+{nn}", {})
            for mno in self.materials:
                for e in across.get(f"-{mno}", ()):
                    self.generate_vcond(net_name=nn, outside=mno, edge=e)
            group = {f"+{other}" for other in self.other_conductors_of_group(nn)}
            for other, edges in across.items():
                # NOTE: a conductor of another group is outside, as void
                if other is None or (other.startswith('+') and other not in group):
                    for e in edges:
                        self.generate_vcond(net_name=nn, outside=None, edge=e)

        self.z = z

    @staticmethod
    def _boundary_pieces(regions: Dict[str, kdb.Region]) -> Dict[str, Dict[Optional[str], List[kdb.Edge]]]:
        """
        Splits the edges of the regions, which don't overlap, where an edge of another region on the same
        line begins or ends, in integer arithmetic. The walls then keep every vertex of the regions, as their
        faces do. KLayout's Booleans of Edges join connected edges less than about half a dbu off one line,
        e.g. at a vertex close to the line through its neighbours, along a finely divided arc, or where a
        polygon touches itself, and round their pieces onto that line.

        Edges that run along each other only within a dbu, e.g. from a crossing that a Boolean rounded
        to the grid, are no interface: each region has a wall of its own there.

        :return: by region, the pieces of its edges by the region whose edge runs along them in reverse,
                 None for none, in the order of the regions and their edges
        """
        # NOTE: a line by its primitive direction, with x > 0 or x = 0 < y, and the cross product of
        #       this direction with its points. The scalar product with it orders the points of the line
        def line_of(edge: kdb.Edge) -> Tuple[Tuple[int, int, int], int, int]:
            dx, dy = edge.p2.x - edge.p1.x, edge.p2.y - edge.p1.y
            g = math.gcd(dx, dy)
            ux, uy = (dx // g, dy // g) if dx > 0 or (dx == 0 and dy > 0) else (-dx // g, -dy // g)
            return (ux, uy, ux * edge.p1.y - uy * edge.p1.x), ux * edge.p1.x + uy * edge.p1.y, \
                ux * edge.p2.x + uy * edge.p2.y

        edges = {name: [(edge, *line_of(edge)) for edge in region.edges() if not edge.is_degenerate()]
                 for name, region in regions.items()}
        points: DefaultDict[Tuple[int, int, int], Dict[int, kdb.Point]] = defaultdict(dict)
        for name, region_edges in edges.items():
            for edge, line, t1, t2 in region_edges:
                points[line][t1], points[line][t2] = edge.p1, edge.p2
        positions = {line: sorted(line_points) for line, line_points in points.items()}

        def spans(line: Tuple[int, int, int], t1: int, t2: int) -> Iterator[Tuple[int, int]]:
            """the intervals between the consecutive points of the line from t1 to t2, in this direction"""
            ts = positions[line]
            lo, hi = bisect.bisect_left(ts, min(t1, t2)), bisect.bisect_left(ts, max(t1, t2))
            intervals = zip(ts[lo:hi], ts[lo + 1:hi + 1])
            return intervals if t1 < t2 else ((b, a) for a, b in reversed(list(intervals)))

        # NOTE: by interval of a line, in the direction of the edges along it, their regions in order
        runs: DefaultDict[Tuple[Tuple[int, int, int], int, int], List[str]] = defaultdict(list)
        for name, region_edges in edges.items():
            for edge, line, t1, t2 in region_edges:
                for a, b in spans(line, t1, t2):
                    runs[(line, a, b)].append(name)

        def edge_pieces(name: str, line: Tuple[int, int, int], t1: int, t2: int) \
                -> Iterator[Tuple[int, int, Optional[str]]]:
            """the consecutive intervals of an edge with the same region across, each as one piece"""
            piece: Optional[Tuple[int, int, Optional[str]]] = None
            for a, b in spans(line, t1, t2):
                across = next((r for r in runs.get((line, b, a), ()) if r != name), None)
                if piece is not None and piece[2] == across:
                    piece = (piece[0], b, across)
                    continue
                if piece is not None:
                    yield piece
                piece = (a, b, across)
            if piece is not None:
                yield piece

        pieces: Dict[str, Dict[Optional[str], List[kdb.Edge]]] = {}
        for name, region_edges in edges.items():
            by_across = pieces[name] = {}
            for edge, line, t1, t2 in region_edges:
                for start, end, across in edge_pieces(name, line, t1, t2):
                    by_across.setdefault(across, []).append(kdb.Edge(points[line][start], points[line][end]))
        return pieces

    @staticmethod
    def _append_triangles(data: List[Triangle], triangles: Iterable[Triangle]):
        for triangle in triangles:
            data.append(triangle)
            debug(f"  {triangle}")

    def _attainable_delaunay_b(self, polygon: kdb.Polygon) -> float:
        # A constrained mesh cannot widen an input corner. Asking for a
        # larger minimum angle can make refinement split it indefinitely.
        # KLayout winds the hull clockwise and holes counterclockwise, so a
        # positive cross product of the rays marks a convex interior angle.
        bound = self.delaunay_b
        if not bound:
            return bound
        for ring in range(-1, polygon.holes()):
            points = list(polygon.each_point_hull() if ring < 0 else polygon.each_point_hole(ring))
            for i, p in enumerate(points):
                previous, following = points[i - 1], points[(i + 1) % len(points)]
                ux, uy = previous.x - p.x, previous.y - p.y
                vx, vy = following.x - p.x, following.y - p.y
                cross = ux * vy - uy * vx
                if cross > 0 and ux * vx + uy * vy > 0:
                    # b = 2 sin(min_angle). Round toward the feasible side.
                    limit = 2 * cross / (math.hypot(ux, uy) * math.hypot(vx, vy))
                    bound = min(bound, math.nextafter(limit, 0.0))
        return bound

    def _horizontal_triangles(self, layer: kdb.Region) -> Iterator[Triangle]:
        # Region.delaunay rounds newly inserted midpoints to the nearest
        # database unit, moving them off sloping edges. DPolygon preserves
        # these subdivisions on the original line, including hole rims.
        for polygon in layer.each_merged():
            if polygon.is_rectilinear():
                surface, bound = kdb.Region(polygon), self.delaunay_b
            else:
                surface, bound = polygon.to_dtype(1.0), self._attainable_delaunay_b(polygon)
            for t in surface.delaunay(self.delaunay_amax / self.dbu ** 2, bound):
                yield Triangle(*(Point(p.x * self.dbu, p.y * self.dbu, self.z) for p in t.each_point_hull()))

    def generate_hdiel(self,
                       below: Optional[str],
                       above: Optional[str],
                       layer: kdb.Region):
        k = HDielKey(below, above)
        debug(f"Generating horizontal dielectric surface {k} as {layer}")
        if k not in self.diel_data:
            self.diel_data[k] = []
        data = self.diel_data[k]

        self._append_triangles(data, self._horizontal_triangles(layer))

    def generate_v_surface(self,
                           kk: HDielKey | HCondKey,
                           edge: kdb.Edge) -> Tuple[VKey, kdb.Box]:
        debug(f"Generating vertical {kk.topic} surface {kk}  with edge {edge}")

        # The difference of two valid grid coordinates can overflow
        # Edge.d() and reverse the panel normal. Subtract as Python ints.
        dx, dy = edge.p2.x - edge.p1.x, edge.p2.y - edge.p1.y
        length = math.hypot(dx, dy)
        de = kdb.DVector(dx / length, dy / length)
        ne = kdb.DVector(de.y, -de.x)
        p0 = ne * ne.sprod(kdb.DPoint(edge.p1) - kdb.DPoint()) + kdb.DPoint()
        key = VKey(kk, p0, de)

        if de.x and de.y:
            # Even a short edge can be more than INT32_MAX away along
            # this plane from a disconnected piece of the same net.
            if abs(de.x) >= abs(de.y):
                x1, x2 = edge.p1.x, edge.p2.x
            else:
                x1, x2 = edge.p1.y, edge.p2.y
            vertices = self._wall_vertices.setdefault(key, {})
            vertices[x1], vertices[x2] = edge.p1, edge.p2
        else:
            x1 = round((kdb.DPoint(edge.p1) - p0).sprod(de))
            x2 = round((kdb.DPoint(edge.p2) - p0).sprod(de))
        surface = kdb.Box(x1,
                          math.floor(self.z / self.dbu + 0.5),
                          x2,
                          math.floor(self.zz / self.dbu + 0.5))
        return key, surface

    def generate_vdiel(self,
                       outside: Optional[str],
                       inside: Optional[str],
                       edge: kdb.Edge):
        if edge.is_degenerate():
            return

        key, surface = self.generate_v_surface(HDielKey(outside, inside), edge)
        if key not in self.diel_vdata:
            self.diel_vdata[key] = kdb.Region()

        self.diel_vdata[key].insert(surface)

    def generate_hcond_in(self,
                          net_name: str,
                          below: Optional[str],
                          layer: kdb.Region):
        k = HCondKey(net_name, below)
        debug(f"Generating horizontal bottom conductor surface {k} as {layer}")

        if k not in self.cond_data:
            self.cond_data[k] = []
        data = self.cond_data[k]

        self._append_triangles(data, self._horizontal_triangles(layer))

    def generate_hcond_out(self,
                           net_name: str,
                           above: Optional[str],
                           layer: kdb.Region):
        k = HCondKey(net_name, above)
        debug(f"Generating horizontal top conductor surface {k} as {layer}")

        if k not in self.cond_data:
            self.cond_data[k] = []
        data = self.cond_data[k]

        # Reverse the downward-facing triangles on top of a conductor.
        self._append_triangles(data, (t.reversed() for t in self._horizontal_triangles(layer)))

    def generate_vcond(self,
                       net_name: str,
                       outside: Optional[str],
                       edge: kdb.Edge):
        if edge.is_degenerate():
            return

        key, surface = self.generate_v_surface(HCondKey(net_name, outside), edge)
        if key not in self.cond_vdata:
            self.cond_vdata[key] = kdb.Region()

        self.cond_vdata[key].insert(surface)

    def _oblique_triangles(self, key: VKey, region: kdb.Region) -> Iterator[Triangle]:
        vertices = self._wall_vertices[key]
        component = key.de.x if abs(key.de.x) >= abs(key.de.y) else key.de.y
        # Recover true signed distance along the wall in double precision
        # before meshing, so the area and angle bounds use physical lengths.
        scale = 1.0 / component
        stretch = kdb.Matrix2d(scale, 1.0)
        for polygon in region.each_merged():
            start = polygon.bbox().left
            origin = kdb.DPoint(vertices[start])
            surface = stretch * polygon.to_dtype(1.0).moved(-start, 0)
            for t in surface.delaunay(self.delaunay_amax / self.dbu ** 2, self.delaunay_b):
                corners = []
                for p in t.each_point_hull():
                    index = start + round(p.x * component)
                    if index in vertices and p.x == (index - start) * scale:
                        xy = vertices[index]
                    else:
                        xy = origin + key.de * p.x
                    corners.append(Point(xy.x * self.dbu, xy.y * self.dbu, p.y * self.dbu))
                yield Triangle(*corners)

    def triangulate(self, key: VKey, region: kdb.Region, data: List[Triangle]):
        if key in self._wall_vertices:
            self._append_triangles(data, self._oblique_triangles(key, region))
            return

        def convert_point(pt: kdb.Point) -> Point:
            pxy = (key.p0 + key.de * pt.x) * self.dbu
            return Point(pxy.x, pxy.y, pt.y * self.dbu)

        mesh = region.delaunay(self.delaunay_amax / self.dbu ** 2, self.delaunay_b)
        self._append_triangles(data, (Triangle(*map(convert_point, t.each_point_hull())) for t in mesh))

    def finalize(self):
        for k, r in self.diel_vdata.items():
            debug(f"Finishing vertical dielectric plane {k.kk} at {k.p0}/{k.de}")

            if k.kk not in self.diel_data:
                self.diel_data[k.kk] = []
            data = self.diel_data[k.kk]

            self.triangulate(key=k, region=r, data=data)

        for k, r in self.cond_vdata.items():
            debug(f"Finishing vertical conductor plane {k.kk} at {k.p0} / {k.de}")

            if k.kk not in self.cond_data:
                self.cond_data[k.kk] = []
            data = self.cond_data[k.kk]

            self.triangulate(key=k, region=r, data=data)

        dk: Dict[HDielKey, List[Triangle]] = {}

        for k in self.diel_data.keys():
            kk = k.reversed()
            if kk not in dk:
                dk[k] = []
            else:
                debug(f"Combining dielectric surfaces {kk} with reverse")

        for k, v in self.diel_data.items():
            kk = k.reversed()
            if kk in dk:
                dk[kk] += list(map(lambda t: t.reversed(), v))
            else:
                dk[k] += v

        self.diel_data = dk

    def _conductor_panels(self) -> Dict[str, List[Tuple[Optional[str], List[Triangle]]]]:
        """
        :return: by conductor name, in the order of the solver input, the panels of each conductor
                 with the material outside them; a conductor without panels is not in the input
        """
        grouped: Dict[str, List[Tuple[Optional[str], List[Triangle]]]] = defaultdict(list)
        for k, data in self.cond_data.items():
            if len(data) == 0:
                continue
            grouped[k.net_name].append((k.outside, data))
        return grouped

    def conductor_names(self) -> List[str]:
        """
        :return: the conductors of the solver input that write_fastcap writes, in its order,
                 by the names that FasterCap labels them with
        """
        return list(self._conductor_panels())

    def conductor_names_without_panels(self) -> List[str]:
        """
        :return: the modeled conductors that the solver input lacks, as all their faces border
                 conductors of their group, e.g. a part inside its net
        """
        panels = self._conductor_panels()
        return [name for name in self.net_names if name not in panels]

    def write_fastcap(self, output_dir_path: str, prefix: str, *, comments: Sequence[str] = ()) -> List[str]:
        """Return the paths written, with the primary list file first."""
        max_filename_length: Optional[int] = None
        try:
            max_filename_length = os.pathconf(output_dir_path, 'PC_NAME_MAX')
        except AttributeError:
            pass  # NOTE: windows does not support the os.pathconf attribute

        lst_fn = str(DeckPaths.of(Path(output_dir_path), prefix).list_file)
        written: List[str] = []
        file_num = 0
        lst_file: List[str] = [f"* k_void={'%.12g' % self.k_void}"]
        lst_file.extend(f'* {line}' for line in comments)

        for k, data in self.diel_data.items():
            if len(data) == 0:
                continue

            file_num += 1

            k_outside = self.materials[k.outside] if k.outside else self.k_void
            k_inside = self.materials[k.inside] if k.inside else self.k_void

            # lst_file.append(f"* Dielectric interface: outside={outside}, inside={inside}")

            fn = f"{prefix}{file_num}_outside={k.outside or '(void)'}_inside={k.inside or '(void)'}.geo"
            output_path = os.path.join(output_dir_path, fn)
            self._write_fastercap_geo(output_path=output_path,
                                      data=data,
                                      cond_name=None,
                                      cond_number=file_num,
                                      rename_conductor=False)
            written.append(output_path)

            # NOTE: for now, we compute the reference points for each triangle
            #       This is a FasterCap feature, reference point in the *.geo file (end of each T line)
            rp_s = "0 0 0"
            lst_file.append(f"D {fn} {'%.12g' % k_outside} {'%.12g' % k_inside} 0 0 0 {rp_s}")

        #
        # Feedback from FastFieldSolvers:
        #
        # - using the '+' trailing statements (conductor collation),
        #   only the same conductor should be collated
        #
        # - renaming different conductor numbers ('N' rule line) is not allowed (currently a bug)
        #   - Example: 1->VDD (1.geo) and 2->VDD (2.geo) is not possible
        #   - Both conductor *.geo files should have the same number
        #   - only the last conductor *.geo file should contain the 'N' rule
        #
        # - reference points
        #
        cond_num = file_num

        for nn, cond_list in self._conductor_panels().items():
            cond_num += 1
            last_cond_index = len(cond_list) - 1
            for idx, (outside, data) in enumerate(cond_list):
                file_num += 1
                k_outside = self.materials[outside] if outside else self.k_void

                outside = outside or '(void)'
                # lst_file.append(f"* Conductor interface: outside={outside}, net={nn}")
                fn = f"{prefix}{file_num}_outside={outside}_net={nn}.geo"
                if max_filename_length is not None and len(fn) > max_filename_length:
                    warning(f"Unusual long net name detected: {nn}")
                    d = hashlib.md5(nn.encode('utf-8')).digest()
                    h = base64.urlsafe_b64encode(d).decode('utf-8').rstrip('=')
                    remaining_len = len(f"{prefix}_{file_num}_outside={outside}_net=.geo")
                    short_nn = nn[0: (max_filename_length - remaining_len - len(h) - 1)] + f"_{h}"
                    fn = f"{prefix}{file_num}_outside={outside}_net={short_nn}.geo"
                output_path = os.path.join(output_dir_path, fn)
                self._write_fastercap_geo(output_path=output_path,
                                          data=data,
                                          cond_number=cond_num,
                                          cond_name=nn,
                                          rename_conductor=(idx == last_cond_index))
                written.append(output_path)
                collation_operator = '' if idx == last_cond_index else ' +'
                lst_file.append(f"C {fn}  {'%.12g' % k_outside}  0 0 0{collation_operator}")

        subproc(lst_fn)
        with self._open_output(lst_fn) as f:
            f.write('\n'.join(lst_file))
            f.write('\n')

        return [lst_fn, *written]

    def _open_output(self, path: str) -> TextIO:
        if self.check_output is not None:
            self.check_output(Path(path))
        return open(path, 'w', encoding='utf-8')

    def _write_fastercap_geo(self, output_path: str,
                             data: List[Triangle],
                             cond_number: int,
                             cond_name: Optional[str],
                             rename_conductor: bool):
        subproc(output_path)
        with self._open_output(output_path) as f:
            f.write(f"0 GEO File\n")
            for t in data:
                f.write(f"T {cond_number}")
                f.write(' ' + t.to_fastcap())

                # compute a reference point "outside"
                rp = t.outside_reference_point()
                rp_s = rp.to_fastcap()

                f.write(f" {rp_s}\n")
            if cond_name and rename_conductor:
                f.write(f"N {cond_number} {cond_name}\n")

    def check(self):
        info("Checking …")
        errors = 0

        for mn in self.materials.keys():
            tris = self._collect_diel_tris(mn)
            info(f"Material {mn} -> {len(tris)} triangles")
            errors += self._check_tris(f"Material '{mn}'", tris)

        # NOTE: the surface of a net is closed, not the ones of its parts
        for group_name in dict.fromkeys(self.group_by_conductor.get(nn, nn) for nn in self.net_names):
            tris = [t for nn in self.net_names if self.group_by_conductor.get(nn, nn) == group_name
                    for t in self._collect_cond_tris(nn)]
            info(f"Net '{group_name}' -> {len(tris)} triangles")
            errors += self._check_tris(f"Net '{group_name}'", tris)

        if errors == 0:
            info("  No errors found")
        else:
            info(f"  {errors} error{'s' if errors >= 2 else ''} found")

    def _check_tris(self, msg: str, triangles: List[Triangle]) -> int:
        unmatched = self._unmatched_edges(self._normed_edges(triangles), fractional_rims=bool(self._wall_vertices))
        for e, surplus in unmatched.items():
            if surplus == 1:
                error(f"{msg}: edge {self._edge2s(e)} not connected with reverse edge (open surface)")
            else:
                error(f"{msg}: edge {self._edge2s(e)} occurs {surplus} times more often than its reverse edge "
                      f"(open surface)")
        return len(unmatched)

    def _check_dbu(self) -> float:
        # The wall and horizontal meshes subdivide the same rim at
        # arbitrary fractions. Preserve those coordinates when matching
        # T-junctions. With 32-bit input, 16 fractional bits leave five
        # guard bits for the floating-point coordinate conversion.
        return self.dbu / (1 << 16) if self._wall_vertices else self.dbu

    def _normed_edges(self, triangles: List[Triangle]) -> List[Edge]:
        edges = []
        check_dbu = self._check_dbu()

        def normed_dbu(p: Point) -> Point:
            return Point(*tuple(map(lambda c: math.floor(c / check_dbu + 0.5),
                                    (p.x, p.y, p.z))))

        for t in triangles:
            for i in range(0, 3):
                p1 = normed_dbu(t[i])
                p2 = normed_dbu(t[(i + 1) % 3])
                edges.append(Edge(p1, p2))

        return edges

    def _point2s(self, p: Point) -> str:
        check_dbu = self._check_dbu()
        return f"(%.12g, %.12g, %.12g)" % (p.x * check_dbu, p.y * check_dbu, p.z * check_dbu)

    def _edge2s(self, e: Edge) -> str:
        return f"{self._point2s(e.p0)}-{self._point2s(e.p1)}"

    @staticmethod
    def _unmatched_edges(edges: Iterable[Edge], *, fractional_rims: bool) -> Dict[Edge, int]:
        """
        A closed surface has each edge as often as its reverse, also an edge where the surface touches
        itself, which occurs more than once in each direction.

        :return: by edge, how many times more often it occurs than its reverse, after splitting the
                 unmatched edges at the end of a shorter, opposing edge
        """
        def interior(a: Point, b: Point, p: Point) -> bool:
            if p == a or p == b:
                return False
            if not (min(a.x, b.x) <= p.x <= max(a.x, b.x)
                    and min(a.y, b.y) <= p.y <= max(a.y, b.y)
                    and min(a.z, b.z) <= p.z <= max(a.z, b.z)):
                return False
            d, q = b - a, p - a
            cross = d.x * q.y - d.y * q.x
            if fractional_rims and not d.z and d.x and d.y:
                # A point on an oblique rim and the interpolated position
                # between rounded endpoints each shift by at most half a
                # check-grid step per axis. Bound their cross product in
                # integer grid units, only on the fine horizontal grid.
                return abs(cross) <= abs(d.x) + abs(d.y)
            return cross == 0 and d.x * q.z == d.z * q.x and d.y * q.z == d.z * q.y

        # Exact pairs need no subdivision. Index by endpoint because
        # independently rounded subsegments can have different slopes.
        starting_at: DefaultDict[Point, Set[Edge]] = defaultdict(set)
        ending_at: DefaultDict[Point, Set[Edge]] = defaultdict(set)
        # NOTE: never holds both an edge and its reverse
        surplus: Dict[Edge, int] = {}

        def add(edge: Edge, count: int) -> bool:
            """:return: whether the edge remains unmatched after matching its reverse"""
            reverse = edge.reversed()
            matched = min(count, surplus.get(reverse, 0))
            if matched:
                remove(reverse, matched)
            count -= matched
            if not count:
                return False
            if edge not in surplus:
                surplus[edge] = 0
                starting_at[edge.p0].add(edge)
                ending_at[edge.p1].add(edge)
            surplus[edge] += count
            return True

        def remove(edge: Edge, count: int):
            surplus[edge] -= count
            if not surplus[edge]:
                del surplus[edge]
                starting_at[edge.p0].remove(edge)
                ending_at[edge.p1].remove(edge)

        def split_point(edge: Edge) -> Optional[Point]:
            for other in ending_at[edge.p0]:
                if interior(edge.p0, edge.p1, other.p0):
                    return other.p0
            for other in starting_at[edge.p1]:
                if interior(edge.p0, edge.p1, other.p1):
                    return other.p1
            return None

        counts: DefaultDict[Edge, int] = defaultdict(int)
        for edge in edges:
            counts[edge] += 1
        for edge, count in counts.items():
            reverse_count = counts.get(edge.reversed(), 0)
            if count > reverse_count:
                add(edge, count - reverse_count)
        pending = list(surplus)
        while pending:
            edge = pending.pop()
            count = surplus.get(edge, 0)
            if not count:
                continue
            point = split_point(edge)
            if point is None:
                continue
            remove(edge, count)
            for piece in (Edge(edge.p0, point), Edge(point, edge.p1)):
                if add(piece, count):
                    pending.append(piece)
                    pending.extend(starting_at[piece.p1])
                    pending.extend(ending_at[piece.p0])
        return surplus

    def dump_stl(self, output_dir_path: str, prefix: str) -> List[str]:
        """Return STL paths written; empty solids produce no file."""
        written: List[str] = []
        for mn in self.materials.keys():
            tris = self._collect_diel_tris(mn)
            output_path = os.path.join(output_dir_path, f"{prefix}diel_{mn}.stl")
            if self._write_as_stl(output_path, tris):
                written.append(output_path)

        for nn in self.net_names:
            tris = self._collect_cond_tris(nn)
            output_path = os.path.join(output_dir_path, f"{prefix}cond_{nn}.stl")
            if self._write_as_stl(output_path, tris):
                written.append(output_path)

        return written

    def _write_as_stl(self, file_name: str,
                      tris: List[Triangle]) -> bool:
        if len(tris) == 0:
            return False

        subproc(file_name)
        with self._open_output(file_name) as f:
            f.write("solid stl\n")
            for t in tris:
                f.write("  facet normal 0 0 0\n")
                f.write("    outer loop\n")
                t = t.reversed()
                for p in (t.p0, t.p1, t.p2):
                    f.write(f"   vertex {p.to_fastcap()}\n")
                f.write("  endloop\n")
                f.write(" endfacet\n")
            f.write("endsolid stl\n")
        return True

    @staticmethod
    def _merge_events(pyra: List[Optional[kdb.Region]],
                      lin: Optional[kdb.Region],
                      lout: Optional[kdb.Region]) -> Tuple[kdb.Region, kdb.Region, kdb.Region]:
        lin = lin.dup() if lin else kdb.Region()
        lout = lout.dup() if lout else kdb.Region()
        past = pyra[0].dup() if len(pyra) >= 1 else kdb.Region()

        for i in range(0, len(pyra)):
            ii = len(pyra) - i
            added: kdb.Region = lin & pyra[ii - 1]
            if not added.is_empty():
                if ii >= len(pyra):
                    pyra.append(kdb.Region())
                    assert len(pyra) == ii + 1
                pyra[ii] += added
                lin -= added

        if len(pyra) == 0:
            pyra.append(kdb.Region())
        pyra[0] += lin

        for i in range(0, len(pyra)):
            ii = len(pyra) - i
            removed: kdb.Region = lout & pyra[ii - 1]
            if not removed.is_empty():
                pyra[ii - 1] -= removed
                lout -= removed

        # compute merged events
        lin = pyra[0] - past
        lout = past - pyra[0]
        return lin, lout, pyra[0]

    def _collect_diel_tris(self, material_name: str) -> List[Triangle]:
        tris = []

        for k, v in self.diel_data.items():
            if material_name == k.outside:
                tris += v
            elif material_name == k.inside:
                tris += [t.reversed() for t in v]

        for k, v in self.cond_data.items():
            if material_name == k.outside:
                tris += v

        return tris

    def _collect_cond_tris(self, net_name: str) -> List[Triangle]:
        tris = []
        for k, v in self.cond_data.items():
            if k.net_name == net_name:
                tris += [t.reversed() for t in v]
        return tris
