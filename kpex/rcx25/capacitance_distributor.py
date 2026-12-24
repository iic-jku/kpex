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
Distribution of the capacitances onto the nodes of the resistor networks (#211 §8)

NOTE: each part of the geometry of a capacitance (its area, or its edge) goes to the node
      of the resistor network nearest to it, on each of the two nets (on the layer of the capacitance),
      so that the RC netlist is a distributed RC, e.g. a wire between 2 nodes has half of its
      capacitance on each of them (π model). A net without a resistor network keeps its capacitances.
"""

from __future__ import annotations

from array import array
from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass
from heapq import heappop, heappush
import math
from typing import *

from .c.capacitance_integrals import EdgeCapacitanceProfile
from ..common.planar_geometry import GridArea, GridPoint, GridSegment
from ..types import LayerName, NetName

import kpex_protobuf.kpex.layout.location_pb2 as location_pb2
import kpex_protobuf.kpex.r.r_network_pb2 as r_network_pb2


Point = Tuple[float, float]  # in DBU
Contour = List[Point]

# NOTE: a box around geometry: left, bottom, right, top (in DBU)
Bounds = Tuple[float, float, float, float]

# the nodes of a capacitance, of its first and second net
NodePair = Tuple[NetName, NetName]


class NodeSite(NamedTuple):
    """
    The location of a node of a resistor network (in DBU), by the name of its node in the netlist
    """
    x: float
    y: float
    node_name: NetName

    @classmethod
    def from_node(cls, node: r_network_pb2.RNode, node_name: NetName) -> Optional[NodeSite]:
        """
        :return: the site of a pin, or the center of the box of another node, None without location
        """
        K = location_pb2.Location.Kind
        match node.location.kind:
            case K.LOCATION_KIND_POINT:
                return cls(node.location.point.x, node.location.point.y, node_name)
            case K.LOCATION_KIND_BOX:
                box = node.location.box
                return cls((box.lower_left.x + box.upper_right.x) / 2.0,
                           (box.lower_left.y + box.upper_right.y) / 2.0,
                           node_name)
            case _:
                return None


# NOTE: fewer sites would take less memory than the band itself
MIN_SITES_PER_BAND: Final[int] = 16


class NodeSites:
    """
    The sites of the nodes of a net (on a layer), at least one, in the order of x, y and the name

    NOTE: they are looked up by x within bands of y, as a power net has hundreds of thousands of them,
          and hundreds at nearly the same x all over the layout (#1112). A band has at least one site,
          so there are never more bands than sites, however large or empty the layout is
    NOTE: in arrays rather than objects, which took half a gigabyte for a large layout, in each process (#1112)
    """
    __slots__ = ('_xs', '_ys', '_node_names', '_ranks', '_starts', '_bottoms', '_tops')

    def __init__(self, sites: Iterable[NodeSite]):
        # NOTE: one site per location, as nodes at the same location would share the same part of the geometry
        by_location: Dict[Point, NodeSite] = {}
        for site in sorted(sites, key=lambda s: (s.node_name, s.x, s.y)):
            by_location.setdefault((site.x, site.y), site)
        in_order = sorted(by_location.values())

        # NOTE: of the sites, by band from the bottom to the top, and ascending by x within each
        self._ranks = array('I')  # in the order of the sites
        # NOTE: of the bands
        self._starts = array('I', [0])  # of their sites, and the end of the last ones
        self._bottoms, self._tops = array('d'), array('d')
        for band in self._bands(in_order):
            self._ranks.extend(band)
            self._starts.append(len(self._ranks))
            ys = [in_order[rank].y for rank in band]
            self._bottoms.append(min(ys))
            self._tops.append(max(ys))
        self._xs = array('d', (in_order[rank].x for rank in self._ranks))
        self._ys = array('d', (in_order[rank].y for rank in self._ranks))
        self._node_names: List[NetName] = [in_order[rank].node_name for rank in self._ranks]

    @staticmethod
    def _bands(sites: Sequence[NodeSite]) -> Iterator[List[int]]:
        """
        :param sites: ascending by x
        :return: the indexes of the sites of each band, ascending. The bands are from the bottom to the top, without
                 common y, each about as high as the sites are apart if they are spread evenly
        """
        ys = [site.y for site in sites]
        width, height = sites[-1].x - sites[0].x, max(ys) - min(ys)
        count = len(sites)
        band_size = max(MIN_SITES_PER_BAND, round(math.sqrt(count * width / height))) if height > 0 else count
        by_y = sorted(range(count), key=ys.__getitem__)
        start = 0
        while start < count:
            stop = min(start + band_size, count)
            while stop < count and ys[by_y[stop]] == ys[by_y[stop - 1]]:
                stop += 1
            yield sorted(by_y[start:stop])
            start = stop

    def __len__(self) -> int:
        return len(self._ranks)

    def __iter__(self) -> Iterator[NodeSite]:
        return iter(self._sites_at(range(len(self))))

    def _sites_at(self, positions: Sequence[int]) -> List[NodeSite]:
        """
        :param positions: in the arrays
        :return: in the order of the sites
        """
        xs, ys, node_names = self._xs, self._ys, self._node_names
        if len(positions) > 1:  # NOTE: most lookups find one site
            positions = sorted(positions, key=self._ranks.__getitem__)
        # NOTE: integers on the grid, as their squares are exact, however far the site is
        return [NodeSite(int(x) if (x := xs[position]).is_integer() else x,
                         int(y) if (y := ys[position]).is_integer() else y,
                         node_names[position]) for position in positions]

    def first(self) -> NodeSite:
        return self._sites_at([self._ranks.index(0)])[0]

    def nearest(self, x: float, y: float) -> NodeSite:
        """
        :return: the site nearest to the point, of equally near ones the first
        """
        return self._sites_at([self._nearest_position(x, y)])[0]

    def _nearest_position(self, x: float, y: float) -> int:
        xs, ys, ranks, starts, bottoms, tops = \
            self._xs, self._ys, self._ranks, self._starts, self._bottoms, self._tops
        nearest, least_distance = -1, math.inf
        above = bisect_left(tops, y)
        # NOTE: outwards from y, and from x within a band, as long as the sites can be nearer
        for bands in (range(above, len(tops)), range(above - 1, -1, -1)):
            for band in bands:
                if bottoms[band] - y > least_distance or y - tops[band] > least_distance:
                    break
                start, stop = starts[band], starts[band + 1]
                right = bisect_left(xs, x, start, stop)
                for positions in (range(right, stop), range(right - 1, start - 1, -1)):
                    for position in positions:
                        dx = xs[position] - x
                        if abs(dx) > least_distance:
                            break
                        distance = math.hypot(dx, ys[position] - y)
                        if distance < least_distance or \
                                (distance == least_distance and ranks[position] < ranks[nearest]):
                            nearest, least_distance = position, distance
        return nearest

    def candidates(self, bounds: Bounds, center: Point) -> List[NodeSite]:
        """
        The sites that can be the nearest to a point of the box

        :param bounds: of the box
        :param center: a point of the box, e.g. its center, where the search starts
        :return: in the order of the sites
        """
        xs, ys, starts, bottoms, tops = self._xs, self._ys, self._starts, self._bottoms, self._tops
        if len(xs) == 1:
            return self._sites_at((0,))

        # NOTE: each point of the box has a site within the distance of the farthest corner
        #       from the site nearest to the center, so a site farther from the box is never the nearest
        left, bottom, right, top = bounds
        nearest = self._nearest_position(*center)
        x, y = xs[nearest], ys[nearest]
        radius = math.hypot(max(abs(x - left), abs(x - right)), max(abs(y - bottom), abs(y - top)))
        candidates: List[int] = []
        for band in range(bisect_left(tops, bottom - radius), len(tops)):
            if bottoms[band] > top + radius:
                break
            start, stop = starts[band], starts[band + 1]
            for position in range(bisect_left(xs, left - radius, start, stop),
                                  bisect_right(xs, right + radius, start, stop)):
                x, y = xs[position], ys[position]
                if math.hypot(max(left - x, 0.0, x - right), max(bottom - y, 0.0, y - top)) <= radius:
                    candidates.append(position)
        return self._sites_at(candidates)

    def edge_parts(self, edge: GridSegment) -> List[Tuple[float, float, NetName]]:
        """
        :return: the parts of the edge by the site nearest to them (see edge_parts)
        """
        x1, y1, x2, y2 = edge
        left, bottom, right, top = min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)
        # NOTE: the center of the box rounded down to the grid
        return edge_parts((x1, y1), (x2, y2),
                          self.candidates((left, bottom, right, top), ((left + right) // 2, (bottom + top) // 2)))


def others_nearest_first(sites: Sequence[NodeSite],
                         positions: Sequence[float],
                         index: int) -> Iterator[Tuple[float, NodeSite]]:
    """
    The other sites by their distance to the site of the index, equally distant ones in their order.
    Looks only at the sites as near along the axis of the positions as the last one it returns, not at all of them

    :param positions: the x or the y of each site, ascending
    :return: (squared distance, site)
    """
    site, position = sites[index], positions[index]
    before, after = index - 1, index + 1  # NOTE: the next sites to look at
    seen: List[Tuple[float, int]] = []  # NOTE: a heap
    while True:
        gap_before = position - positions[before] if before >= 0 else math.inf
        gap_after = positions[after] - position if after < len(sites) else math.inf
        gap = min(gap_before, gap_after)
        # NOTE: a site not looked at yet is at least as far as the gap to it along the axis
        while seen and seen[0][0] < gap * gap:
            distance_squared, i = heappop(seen)
            yield distance_squared, sites[i]
        if gap == math.inf:
            return
        if gap_before <= gap_after:
            i, before = before, before - 1
        else:
            i, after = after, after + 1
        heappush(seen, ((sites[i].x - site.x) ** 2 + (sites[i].y - site.y) ** 2, i))


def edge_parts(p: Tuple[int, int], q: Tuple[int, int],
               sites: Sequence[NodeSite]) -> List[Tuple[float, float, NetName]]:
    """
    The parts of the segment from p to q, by the site nearest to them

    :param sites: on the grid or halfway between its points (see NodeSite.from_node)
    :return: (t0, t1, node name) for the points p + t·(q - p), t0 ≤ t ≤ t1, from t = 0 to t = 1
    """
    # NOTE: the squared distance of p + t·(q - p) to a site is |q - p|²·t² + a·t + b,
    #       so the nearest site is the one of the lowest line a·t + b.
    #       In units of half the grid, a and b are integers, so their differences are exact, however far the site is
    x, y = 2 * p[0], 2 * p[1]
    dx, dy = 2 * q[0] - x, 2 * q[1] - y
    lines: List[Tuple[int, int, NetName]] = []
    for site_x, site_y, node_name in sites:
        to_x, to_y = x - int(2 * site_x), y - int(2 * site_y)
        lines.append((2 * (dx * to_x + dy * to_y), to_x * to_x + to_y * to_y, node_name))
    lines.sort(key=lambda line: (line[1], line[0]))

    parts: List[Tuple[float, float, NetName]] = []
    t = 0.0
    a, b, node_name = lines[0]
    while True:
        # NOTE: the next line below the current one has a lower slope, and crosses it first
        next_t, next_line = 1.0, None
        for line in lines:
            if line[0] >= a:
                continue
            crossing = max(t, (line[1] - b) / (a - line[0]))
            if crossing < next_t or (crossing == next_t and next_line is not None and line[0] < next_line[0]):
                next_t, next_line = crossing, line
        if next_t > t:
            if parts and parts[-1][2] == node_name:
                parts[-1] = (parts[-1][0], next_t, node_name)
            else:
                parts.append((t, next_t, node_name))
        if next_line is None:
            return parts
        t = next_t
        a, b, node_name = next_line


# NOTE: in DBU. Most intervals of edges are much shorter, and a longer stretch has more nodes to compare
STRETCH_LENGTH: Final[int] = 1000

# NOTE: 7 MB in each process. A part of a layout has some thousands
MAX_STRETCHES: Final[int] = 16384


class NodesAlongLines:
    """
    Finds the node nearest to all of an edge from the nodes along a longer stretch of its line, which it keeps.
    A large layout has 40 capacitances per edge, whose intervals are on a few lines along it and beside it (#1112)
    """

    def __init__(self):
        # NOTE: the parts of each stretch, by its sites, whether it is along x, its line and its position along that
        self._parts_by_stretch: Dict[Tuple[NodeSites, bool, int, int], List[Tuple[float, float, NetName]]] = {}

    def __len__(self) -> int:
        return len(self._parts_by_stretch)

    def only_node(self, sites: NodeSites, edge: GridSegment) -> Optional[NetName]:
        """
        :return: the node that sites.edge_parts has for all of the edge, None if there are several, or if this
                 can't tell: for an edge that isn't parallel to an axis, or on more than one stretch
        """
        x1, y1, x2, y2 = edge
        along_x = y1 == y2
        if along_x == (x1 == x2):
            return None
        line, start, stop = (y1, x1, x2) if along_x else (x1, y1, y2)
        if start > stop:
            start, stop = stop, start
        position = start // STRETCH_LENGTH
        key = sites, along_x, line, position
        parts = self._parts_by_stretch.get(key)
        if parts is None:
            if len(self._parts_by_stretch) >= MAX_STRETCHES:
                self._parts_by_stretch.clear()
            parts = self._parts_by_stretch[key] = self._parts(sites, along_x, line, position * STRETCH_LENGTH)
        for part_start, part_stop, node_name in parts:
            if stop <= part_stop:
                return node_name if start >= part_start else None
        return None

    @staticmethod
    def _parts(sites: NodeSites, along_x: bool, line: int, start: int) -> List[Tuple[float, float, NetName]]:
        """
        :return: where each part of the stretch starts and stops along the line, and its node
        """
        stop = start + STRETCH_LENGTH
        parts = sites.edge_parts(GridSegment(start, line, stop, line) if along_x else
                                 GridSegment(line, start, line, stop))
        # NOTE: without the borders between the parts, which are rounded, by far less than this. Within a part, no
        #       other node is as near to an edge, so that the edge by itself would have only this part as well
        margin = 0.01
        return [(start + t0 * STRETCH_LENGTH + (margin if t0 > 0.0 else 0.0),
                 start + t1 * STRETCH_LENGTH - (margin if t1 < 1.0 else 0.0), node_name) for t0, t1, node_name in parts]


def clip(contour: Contour, nx: float, ny: float, c: float) -> Contour:
    """
    The part of the contour where nx·x + ny·y ≤ c (Sutherland–Hodgman)

    NOTE: the clipped contour of a concave polygon may have edges back and forth on the line,
          but its area is the one of the part
    """
    clipped: Contour = []
    for i in range(len(contour)):
        p, q = contour[i - 1], contour[i]
        dp = nx * p[0] + ny * p[1] - c
        dq = nx * q[0] + ny * q[1] - c
        if (dp > 0.0) != (dq > 0.0):
            s = dp / (dp - dq)
            clipped.append((p[0] + s * (q[0] - p[0]), p[1] + s * (q[1] - p[1])))
        if dq <= 0.0:
            clipped.append(q)
    return clipped


def signed_area(contour: Contour) -> float:
    return 0.5 * sum(contour[i - 1][0] * contour[i][1] - contour[i][0] * contour[i - 1][1]
                     for i in range(len(contour)))


@dataclass
class Area:
    """
    An area, as contours with their sign (+1 for a hull, -1 for a hole), relative to an origin
    """
    contours: List[Tuple[Contour, float]]

    @classmethod
    def from_grid_area(cls, area: GridArea, origin: GridPoint) -> Area:
        ox, oy = origin
        contours: List[Tuple[Contour, float]] = []
        for polygon in area:
            hull = [(x - ox, y - oy) for x, y in polygon.outer]
            contours.append((hull, math.copysign(1.0, signed_area(hull))))
            for ring in polygon.holes:
                hole = [(x - ox, y - oy) for x, y in ring]
                contours.append((hole, -math.copysign(1.0, signed_area(hole))))
        return cls(contours)

    def area(self) -> float:
        return sum(sign * signed_area(contour) for contour, sign in self.contours)

    def bounds(self, origin: GridPoint) -> Bounds:
        xs = [p[0] for contour, _ in self.contours for p in contour]
        ys = [p[1] for contour, _ in self.contours for p in contour]
        return min(xs) + origin[0], min(ys) + origin[1], max(xs) + origin[0], max(ys) + origin[1]

    def parts(self,
              sites: Optional[NodeSites],
              net_name: NetName,
              origin: GridPoint) -> Iterator[Tuple[NetName, Area]]:
        """
        The parts of the area by the node of the site nearest to them (the whole area for a net without sites)
        """
        if sites is None:
            yield net_name, self
            return
        left, bottom, right, top = bounds = self.bounds(origin)
        candidates = sites.candidates(bounds, ((left + right) / 2, (bottom + top) / 2))
        if len(candidates) == 1:
            yield candidates[0].node_name, self
            return
        # NOTE: along the longer side, where a cell has fewer other sites beside it
        if right - left >= top - bottom:
            positions = [site.x for site in candidates]
        else:
            candidates = sorted(candidates, key=lambda site: (site.y, site.x, site.node_name))
            positions = [site.y for site in candidates]
        for i, site in enumerate(candidates):
            part = self.clipped_to_cell(candidates, positions, i, origin)
            if part.contours:
                yield site.node_name, part

    def clipped_to_cell(self,
                        sites: Sequence[NodeSite],
                        positions: Sequence[float],
                        index: int,
                        origin: GridPoint) -> Area:
        """
        The part of the area nearer to the site of the index than to the other sites (its Voronoi cell)

        :param positions: the x or the y of each site, ascending
        """
        site = sites[index]
        sx, sy = site.x - origin[0], site.y - origin[1]
        contours = self.contours
        left = bottom = right = top = 0.0
        reach_squared: Optional[float] = None
        # NOTE: nearest first, as few near sites cut the cell to its size, and the others are beyond its reach:
        #       in another order, nearly every site along a wire makes a cut (#1032)
        for distance_squared, other in others_nearest_first(sites, positions, index):
            if reach_squared is None:
                xs, ys = zip(*(point for contour, _ in contours for point in contour))
                left, bottom, right, top = min(xs), min(ys), max(xs), max(ys)
                # NOTE: to the farthest corner of the box
                reach_squared = max(sx - left, right - sx) ** 2 + max(sy - bottom, top - sy) ** 2
            # NOTE: each point of the cell is nearer to the site than to one at twice its reach or beyond
            if distance_squared >= 4.0 * reach_squared:
                break
            ox, oy = other.x - origin[0], other.y - origin[1]
            # NOTE: |x - s|² ≤ |x - o|²  ⇔  (o - s)·x ≤ (|o|² - |s|²) / 2
            nx, ny, c = ox - sx, oy - sy, (ox * ox + oy * oy - sx * sx - sy * sy) / 2.0
            # NOTE: a linear form reaches its maximum over a box at a corner. If even that corner is
            #       inside the half-plane, clip would return every vertex unchanged
            if nx * (right if nx >= 0 else left) + ny * (top if ny >= 0 else bottom) <= c:
                continue
            contours = [(clipped, sign) for contour, sign in contours
                        if len(clipped := clip(contour, nx, ny, c)) >= 3]
            if not contours:
                break
            reach_squared = None
        return Area(contours)


class CapacitanceDistributor:
    """
    The nodes of the resistor networks, which the capacitances go to, by their geometry
    """
    def __init__(self,
                 sites_by_net_and_layer: Dict[Tuple[NetName, LayerName], NodeSites],
                 sites_by_net: Dict[NetName, NodeSites],
                 substrate_layer_name: Optional[LayerName] = None,
                 piece_names: Collection[str] = ()):
        """
        :param piece_names: of the pieces of nets (see NetPiece), which are no nodes of the netlist, unlike nets
        """
        self.sites_by_net_and_layer = sites_by_net_and_layer
        self.sites_by_net = sites_by_net
        self.substrate_layer_name = substrate_layer_name
        self.piece_names = piece_names
        self.nodes_along_lines = NodesAlongLines()

    @classmethod
    def from_networks(cls,
                      networks: Iterable[Tuple[r_network_pb2.RNetwork, Dict[int, NetName]]],
                      substrate_layer_name: Optional[LayerName] = None,
                      substrate_net_name: Optional[NetName] = None,
                      substrate_well_layer_names: Collection[LayerName] = ()) -> CapacitanceDistributor:
        """
        :param networks: each resistor network, with the netlist node names by node ID
        :param substrate_layer_name: the layer of the substrate, which has no nodes of its own
        :param substrate_net_name: the net of the rest of the substrate, outside its wells, which is ideal,
                                   so that its capacitances go to the node of the net, also those of a well on it
        :param substrate_well_layer_names: the wells the substrate is split into, whose nodes are the ones
                                           of the substrate (see sites)
        """
        sites_by_net_and_layer: Dict[Tuple[NetName, LayerName], List[NodeSite]] = defaultdict(list)
        sites_by_net: Dict[NetName, List[NodeSite]] = defaultdict(list)
        piece_names: Set[str] = set()
        for network, node_names in networks:
            for node in network.nodes:
                site = NodeSite.from_node(node, node_names[node.node_id])
                if site is None:
                    continue
                sites_by_net_and_layer[(network.net_name, node.layer_name)].append(site)
                if substrate_layer_name is not None and node.layer_name in substrate_well_layer_names \
                        and network.net_name != substrate_net_name:
                    sites_by_net_and_layer[(network.net_name, substrate_layer_name)].append(site)
                sites_by_net[network.net_name].append(site)
                # NOTE: the capacitances of a piece of a net go to its own nodes, not to a nearer one of another piece
                for piece_name in node.piece_names:
                    piece_names.add(piece_name)
                    sites_by_net_and_layer[(piece_name, node.layer_name)].append(site)
                    if substrate_layer_name is not None and node.layer_name in substrate_well_layer_names:
                        sites_by_net_and_layer[(piece_name, substrate_layer_name)].append(site)
                    sites_by_net[piece_name].append(site)
        return cls(sites_by_net_and_layer={key: NodeSites(sites) for key, sites in sites_by_net_and_layer.items()},
                   sites_by_net={net_name: NodeSites(sites) for net_name, sites in sites_by_net.items()},
                   substrate_layer_name=substrate_layer_name,
                   piece_names=piece_names)

    def has_nodes(self, net_name: NetName) -> bool:
        return net_name in self.sites_by_net

    def whole_capacitance(self, net_a: NetName, net_b: NetName) -> Dict[NodePair, float]:
        """
        :return: the fractions of a capacitance without geometry to go by: all of it between the nets,
                 for a piece of a net on one of its nodes
        """
        def node_of(net_name: NetName) -> NetName:
            return self.sites_by_net[net_name].first().node_name if net_name in self.piece_names else net_name
        return {(node_of(net_a), node_of(net_b)): 1.0}

    def sites(self, net_name: NetName, layer_name: LayerName) -> Optional[NodeSites]:
        """
        The sites of the nodes of the net on the layer,
        otherwise on any layer (e.g. a layer the resistance extraction doesn't model),
        but on the substrate the ones of its wells, otherwise none (the node of the net),
        as the rest of the substrate is ideal, and not the metal above (#288).
        A piece of a net always has sites, as it's no node of the netlist (e.g. a well without nodes within a block)
        """
        sites = self.sites_by_net_and_layer.get((net_name, layer_name), None)
        if sites or (layer_name == self.substrate_layer_name and net_name not in self.piece_names):
            return sites
        return self.sites_by_net.get(net_name, None)

    def area_fractions(self,
                       net_a: NetName, layer_a: LayerName,
                       net_b: NetName, layer_b: LayerName,
                       area: Optional[GridArea]) -> Dict[NodePair, float]:
        """
        The fractions of a capacitance across an area (e.g. an overlap) by the nodes nearest to its parts

        :return: the fraction by node pair, which sum up to 1
        """
        if not area:
            return self.whole_capacitance(net_a, net_b)

        sites_a = self.sites(net_a, layer_a)
        sites_b = self.sites(net_b, layer_b)

        fractions: Dict[NodePair, float] = defaultdict(float)
        # NOTE: each polygon by itself, as only the nodes near it matter: a power grid can have
        #       thousands of polygons and of nodes
        for polygon in area:
            # NOTE: relative to the center of its box, rounded down to the grid, to keep the coordinates small
            xs = [x for x, _ in polygon.outer]
            ys = [y for _, y in polygon.outer]
            origin = (min(xs) + max(xs)) // 2, (min(ys) + max(ys)) // 2
            for node_a, part_a in Area.from_grid_area((polygon,), origin).parts(sites_a, net_a, origin):
                for node_b, part in part_a.parts(sites_b, net_b, origin):
                    fractions[(node_a, node_b)] += part.area()
        return self._normalized(fractions, net_a, net_b)

    def edge_fractions(self,
                       net_a: NetName, layer_a: LayerName, edge_a: Optional[GridSegment],
                       net_b: NetName, layer_b: LayerName, edge_b: Optional[GridSegment],
                       profile: Optional[EdgeCapacitanceProfile] = None) -> Dict[NodePair, float]:
        """
        The fractions of a capacitance between two edges (e.g. a sidewall) by the nodes nearest to their parts

        :param edge_a: the edge of net A
        :param edge_b: the edge of net B, its points face the ones of edge A (same direction)
        :param profile: the nonuniform capacitance along the edges, otherwise uniform
        :return: the fraction by node pair, which sum up to 1
        """
        if edge_a is None or edge_b is None:
            return self.whole_capacitance(net_a, net_b)

        parts_a = self._edge_parts(net_a, layer_a, edge_a)
        parts_b = self._edge_parts(net_b, layer_b, edge_b)

        # NOTE: the parts of both edges facing each other
        fractions: Dict[NodePair, float] = defaultdict(float)
        i, j, t = 0, 0, 0.0
        while i < len(parts_a) and j < len(parts_b):
            t1 = min(parts_a[i][1], parts_b[j][1])
            fractions[(parts_a[i][2], parts_b[j][2])] += profile.between(t, t1) if profile is not None else t1 - t
            t = t1
            if parts_a[i][1] <= t1:
                i += 1
            if parts_b[j][1] <= t1:
                j += 1
        return self._normalized(fractions, net_a, net_b)

    def _edge_parts(self,
                    net_name: NetName,
                    layer_name: LayerName,
                    edge: GridSegment) -> List[Tuple[float, float, NetName]]:
        sites = self.sites(net_name, layer_name)
        if sites is None:
            return [(0.0, 1.0, net_name)]
        node_name = self.nodes_along_lines.only_node(sites, edge)
        return sites.edge_parts(edge) if node_name is None else [(0.0, 1.0, node_name)]

    def _normalized(self, fractions: Dict[NodePair, float], net_a: NetName, net_b: NetName) -> Dict[NodePair, float]:
        total = sum(fractions.values())
        if total <= 0.0:
            return self.whole_capacitance(net_a, net_b)
        # NOTE: in order, so that the sums are the same from run to run
        return {pair: fraction / total for pair, fraction in sorted(fractions.items()) if fraction > 0.0}
