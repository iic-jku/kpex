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
Tessellation of sheets of metal on a mesh that is finer near contacts and sharp inner corners of narrow parts (#1059)

KLayout's tessellation (``pexTriangulationRExtractor.cc``) takes one limit of the triangle area. On a sheet with narrow
and wide parts, a limit for the narrow ones needs too many triangles in the wide ones, and one for the average width
leaves so few in the narrow ones that two contacts have less resistance than the wire between them.

Here, the outline of the sheet gets additional points where the current is not uniform and the limit is too coarse for
the local width of the metal: around contacts, and around inner corners, where it crowds. KLayout triangulates the sheet
from there, so its triangles grow with the distance. The points include the ends of the shortest cross-section through a
contact. Triangles with an edge along the cross-sections of two contacts on a straight wire can represent the potential
between ideal contacts across the wire, so the contacts have at least their resistance.

The network of the triangles is that of KLayout, by linear finite elements. It is reduced to the contacts with a sparse
factorization, as KLayout's elimination of one node after another can take a time that grows with the third power of the
number of contacts on such a mesh.
"""

from dataclasses import dataclass
from itertools import combinations
from math import inf, pi, radians
from operator import itemgetter
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import klayout.db as kdb
import numpy as np
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree


# The points on the outline, in relation to the local width of the metal at a contact or an inner corner
_SPACING = 1 / 4
_RADIUS = 9 / 8  # reaches half a width along the outline from the far end of the cross-section
_WIDTH_SQUARED_PER_TRIANGLE_AREA = 10  # a coarser area limit doesn't resolve the current across the width

_SHARP_TURN = radians(20)  # the vertices of a curve turn less, and are dense enough

# Of the cross-sections. Along the axes and diagonals, as most edges run, they would pass through vertices
_DIRECTIONS = np.pi * np.arange(16) / 16 + 0.01

_ROUNDING = 1e-12  # of a conductance, relative to those of its contacts to all others


@dataclass(frozen=True)
class FinerSheet:
    """The resistances between the contacts of a sheet of metal, on a finer mesh than that of the area limit"""
    points: List[kdb.Point]
    plates: List[int]
    squares: List[Tuple[int, int, float]]  # between two contacts, by their positions in the points and then the plates


def finer_sheet(sheet: kdb.Polygon, points: Sequence[kdb.Point], plates: Mapping[int, kdb.Polygon],
                area_limit: float, min_b: float, dbu: float) -> Optional[FinerSheet]:
    """
    :param points: the contacts of the sheet at a point, each of them once
    :param plates: its contacts across their area, by any index. Those that touch each other are joined
    :param area_limit: the maximum area of a triangle, in µm²
    :param min_b: the minimum ratio of the shortest edge of a triangle to its circumradius
    :param dbu: in µm
    :return: None if KLayout's extraction with the area limit is good enough for the sheet
    :raise RuntimeError: if KLayout fails to triangulate the sheet (#1022)
    """
    squares = _squares_between(sheet, points, list(plates.values()), area_limit, min_b, dbu)
    return None if squares is None else FinerSheet(list(points), list(plates), squares)


def _squares_between(sheet: kdb.Polygon, points: Sequence[kdb.Point], plates: Sequence[kdb.Polygon],
                     area_limit: float, min_b: float, dbu: float) -> Optional[List[Tuple[int, int, float]]]:
    """See finer_sheet, for the squares of a FinerSheet"""
    origin = sheet.bbox().center()

    def micrometers(vertices: Iterable[kdb.Point]) -> np.ndarray:
        return np.array([(p.x - origin.x, p.y - origin.y) for p in vertices], dtype=float).reshape(-1, 2) * dbu

    # The metal below a plate carries no current
    pieces = list((kdb.Region(sheet) - kdb.Region(list(plates))).merged(True, 0).each()) if plates else [sheet]
    joined = [(len(points) + first, len(points) + second, 0.0)
              for (first, plate), (second, other) in combinations(enumerate(plates), 2) if plate.touches(other)]
    contacts = list(joined)
    beside: List[int] = []
    for index, point in enumerate(points):
        plate = next((k for k, polygon in enumerate(plates) if polygon.inside(point)), None)
        if plate is None:
            beside.append(index)
        else:
            contacts.append((index, len(points) + plate, 0.0))
    outlines = []
    for piece in pieces:
        contours = _contours(piece, micrometers)
        on_piece = [index for index in beside if piece.inside(points[index])]
        outlines.append((contours, on_piece, _outline_points(contours, micrometers(points[index] for index in on_piece),
                                                             area_limit, dbu)))
    # KLayout's extraction has only one node for plates that touch each other, which leaves the others open (#1070)
    if not joined and not any(added for _, _, added in outlines):
        return None

    vertices, triangles = np.empty((0, 2)), np.empty((0, 3), dtype=int)
    beside_plates: Dict[int, int] = {}  # the contacts at a point, by vertex
    for contours, on_piece, added in outlines:
        located = micrometers(points[index] for index in on_piece)
        piece_vertices, piece_triangles = _triangulated(contours, added, located, area_limit, min_b)
        offset = len(vertices)
        vertices = np.concatenate([vertices, piece_vertices])
        triangles = np.concatenate([triangles, piece_triangles + offset])
        if on_piece:
            distances, nearest = cKDTree(piece_vertices).query(located)
            if distances.max() > dbu / 4:
                raise RuntimeError(f"No vertex at a contact of the sheet at {sheet.bbox()}")
            beside_plates.update((int(vertex) + offset, index) for vertex, index in zip(nearest, on_piece))
    contact_of: Dict[int, int] = {}  # by vertex
    for number, plate in enumerate(plates):
        for contour in _contours(plate, micrometers):
            # Cutting the plate out of the sheet can have moved its outline to the grid
            for vertex in np.flatnonzero(_distance_to_outline(vertices, contour) < dbu):
                contact_of[int(vertex)] = len(points) + number
    contact_of.update(beside_plates)
    conductances = _reduced_conductances(vertices, triangles, contact_of, len(points) + len(plates))
    scale = np.sqrt(np.maximum(np.diag(conductances), 0))  # rounding can leave less than 0 where a contact has no other
    for first, second in zip(*np.nonzero(np.triu(np.abs(conductances) > _ROUNDING * np.outer(scale, scale), 1))):
        contacts.append((int(first), int(second), -1 / float(conductances[first, second])))
    return contacts


def _contours(polygon: kdb.Polygon, micrometers: Callable[[Iterable[kdb.Point]], np.ndarray]) -> List[np.ndarray]:
    """The hull and the holes, which have the metal on their right"""
    return [micrometers(polygon.each_point_hull())] + [micrometers(polygon.each_point_hole(hole))
                                                       for hole in range(polygon.holes())]


def _distance_to_outline(positions: np.ndarray, contour: np.ndarray) -> np.ndarray:
    distance = np.full(len(positions), inf)
    for start, end in zip(contour, np.roll(contour, -1, axis=0)):
        edge = end - start
        along = np.clip((positions - start) @ edge / (edge @ edge), 0, 1)
        distance = np.minimum(distance, np.hypot(*(positions - start - along[:, None] * edge).T))
    return distance


def _cross(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    return first[..., 0] * second[..., 1] - first[..., 1] * second[..., 0]


def _inside(rays: np.ndarray, position: np.ndarray, starts: np.ndarray, edges: np.ndarray,
            tolerance: float) -> np.ndarray:
    """Whether each ray from a position leads into the metal, on the right of the edges of its outline"""
    ends = starts + edges
    along = np.clip(((position - starts) * edges).sum(axis=1) / (edges ** 2).sum(axis=1), 0, 1)
    touching = np.hypot(*(position - starts - along[:, None] * edges).T) <= tolerance
    if not touching.any():
        return np.full(len(rays), True)
    # At a vertex, one edge ends and the next one starts
    incoming = edges[touching][np.hypot(*(starts[touching] - position).T).argmax()]
    outgoing = edges[touching][np.hypot(*(ends[touching] - position).T).argmax()]
    beside_incoming, beside_outgoing = _cross(rays, incoming) > 0, _cross(rays, outgoing) > 0
    if _cross(incoming, outgoing) > 0:
        return beside_incoming | beside_outgoing
    return beside_incoming & beside_outgoing


def _local_width(position: np.ndarray, starts: np.ndarray, edges: np.ndarray, tolerance: float) -> float:
    """
    The length of the shortest cross-section of the metal through a position on it or on its outline

    :param starts: of the edges of the outline, which have the metal on their right
    :param tolerance: a position closer than that to an edge is on the outline
    :return: infinite if no cross-section ends on these edges
    """
    to_start = starts - position
    lengths = np.zeros(len(_DIRECTIONS))
    for angles in (_DIRECTIONS, _DIRECTIONS + pi):
        rays = np.stack([np.cos(angles), np.sin(angles)], axis=1)
        turn = _cross(rays[:, None], edges[None])
        with np.errstate(divide='ignore', invalid='ignore'):
            along_ray = _cross(to_start, edges)[None] / turn
            along_edge = _cross(to_start[None], rays[:, None]) / turn
        crossed = (turn != 0) & (along_edge >= 0) & (along_edge <= 1) & (along_ray > tolerance)
        lengths += np.where(_inside(rays, position, starts, edges, tolerance),
                            np.where(crossed, along_ray, inf).min(axis=1, initial=inf), 0)
    return float(lengths[lengths > 0].min(initial=inf))


def _outline_points(contours: Sequence[np.ndarray], contacts: np.ndarray, area_limit: float,
                    dbu: float) -> Dict[int, List[np.ndarray]]:
    """
    :param contours: in µm, with the metal on their right
    :return: the points to add to the edges of the contours, numbered through, in the direction of the edge. Empty if
             KLayout's extraction needs none
    """
    starts = np.concatenate(contours)
    ends = np.concatenate([np.roll(contour, -1, axis=0) for contour in contours])
    incoming = starts - np.concatenate([np.roll(contour, 1, axis=0) for contour in contours])
    edges = ends - starts
    lengths = np.hypot(*edges.T)
    turns = np.arctan2(_cross(incoming, edges), (incoming * edges).sum(axis=1))
    # Up to this width, the limit is too coarse
    widest = (_WIDTH_SQUARED_PER_TRIANGLE_AREA * area_limit) ** 0.5
    lower, upper = np.minimum(starts, ends) - _RADIUS * widest, np.maximum(starts, ends) + _RADIUS * widest
    added: Dict[int, List[Tuple[float, float]]] = {}
    for position in np.unique(np.concatenate([contacts, starts[turns > _SHARP_TURN]]), axis=0):
        near = np.flatnonzero(((lower <= position) & (position <= upper)).all(axis=1))
        width = _local_width(position, starts[near], edges[near], 1.5 * dbu)
        if width >= widest:
            continue
        spacing = _SPACING * width
        directions = edges[near] / lengths[near, None]
        from_start = position - starts[near]
        foot = (from_start * directions).sum(axis=1)
        reach = np.sqrt(np.maximum((_RADIUS * width) ** 2 - _cross(directions, from_start) ** 2, 0))
        for index, middle, half in zip(near.tolist(), foot.tolist(), reach.tolist()):
            count = int(half / spacing)
            added.setdefault(index, []).extend(
                (middle + step * spacing, spacing) for step in range(-count, count + 1)
                if half > 0 and 0 < middle + step * spacing < lengths[index])
    on_edges = _contacts_on_edges(contacts, starts, edges, lengths, dbu / 4)
    # KLayout fails to triangulate next to a contact beside a sloping edge, up to 0.07 DBU from it (#1071). With one on
    # the edge, it can refine the mesh without end (#1075)
    if not any(added.values()) and not any(edges[index].all() for index in on_edges):
        return {}
    result: Dict[int, List[np.ndarray]] = {}
    for index in sorted({*added, *on_edges}):
        points = list(on_edges.get(index, ()))
        fixed = np.array([0, lengths[index], *(distance for distance, _ in points)])
        last, last_spacing = -inf, inf
        for distance, spacing in sorted(added.get(index, ())):
            # Contacts close to each other share the points
            if distance - last < min(spacing, last_spacing) / 2 or np.abs(distance - fixed).min() < spacing / 2:
                continue
            points.append((distance, starts[index] + distance * edges[index] / lengths[index]))
            last, last_spacing = distance, spacing
        if points:
            result[index] = [point for _, point in sorted(points, key=itemgetter(0))]
    return result


def _contacts_on_edges(contacts: np.ndarray, starts: np.ndarray, edges: np.ndarray, lengths: np.ndarray,
                       tolerance: float) -> Dict[int, List[Tuple[float, np.ndarray]]]:
    """
    :return: the contacts between the ends of each edge, with their distances from its start
    """
    result: Dict[int, List[Tuple[float, np.ndarray]]] = {}
    directions = edges / lengths[:, None]
    for contact in contacts:
        from_start = contact - starts
        along = (from_start * directions).sum(axis=1)
        between_ends = (along > tolerance) & (along < lengths - tolerance)
        for index in np.flatnonzero(between_ends & (np.abs(_cross(directions, from_start)) < tolerance)).tolist():
            result.setdefault(index, []).append((float(along[index]), contact))
    return result


def _triangulated(contours: Sequence[np.ndarray], added: Mapping[int, Sequence[np.ndarray]], contacts: np.ndarray,
                  area_limit: float, min_b: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    :return: the positions of the vertices, and the triangles, by the indexes of their vertices
    :raise RuntimeError: if KLayout fails to triangulate the polygon
    """
    rings: List[List[kdb.DPoint]] = []
    index = 0
    for contour in contours:
        ring = []
        for start in contour:
            ring += [kdb.DPoint(*point) for point in (start, *added.get(index, ()))]
            index += 1
        rings.append(ring)
    # A raw polygon keeps the points on straight edges
    outline = kdb.DPolygon(rings[0], True)
    for ring in rings[1:]:
        outline.insert_hole(ring, True)
    corners = [[(p.x, p.y) for p in triangle.each_point_hull()]
               for triangle in outline.delaunay([kdb.DPoint(*contact) for contact in contacts], area_limit, min_b)]
    vertices, triangles = np.unique(np.array([c for c in corners if len(c) == 3]).reshape(-1, 2), axis=0,
                                    return_inverse=True)
    return vertices, triangles.reshape(-1, 3)


def _reduced_conductances(vertices: np.ndarray, triangles: np.ndarray, contact_of: Mapping[int, int],
                          contact_count: int) -> np.ndarray:
    """
    The conductances between the contacts of a sheet of 1 Ω per square, as a Laplacian matrix

    :param contact_of: the contacts at vertices, of which one can have several
    """
    # The contacts come first, then the other vertices
    node = np.full(len(vertices), -1)
    node[list(contact_of)] = list(contact_of.values())
    others = np.flatnonzero(node < 0)
    node[others] = contact_count + np.arange(len(others))
    corners = vertices[triangles]
    opposite = np.roll(corners, 1, axis=1) - np.roll(corners, -1, axis=1)  # the edge opposite to each corner
    doubled_area = np.abs(_cross(opposite[:, 0], opposite[:, 1]))
    solid = doubled_area > 0
    opposite, doubled_area, nodes = opposite[solid], doubled_area[solid], node[triangles[solid]]
    # The stiffness matrix of linear finite elements
    entries = np.einsum('tix,tjx->tij', opposite, opposite) / (2 * doubled_area[:, None, None])
    rows, columns = np.repeat(nodes, 3, axis=1).ravel(), np.tile(nodes, (1, 3)).ravel()
    size = contact_count + len(others)
    matrix = csc_matrix((entries.ravel(), (rows, columns)), shape=(size, size))
    result = matrix[:contact_count, :contact_count].toarray()
    coupling = matrix[contact_count:, :contact_count]
    if len(others):
        factorized = splu(matrix[contact_count:, contact_count:], permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0.0,
                          options={'SymmetricMode': True})
        block = 256  # contacts at a time, for memory
        for first in range(0, contact_count, block):
            result[:, first:first + block] -= coupling.T @ factorized.solve(
                coupling[:, first:first + block].toarray())
    return (result + result.T) / 2
