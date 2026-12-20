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
import allure
import math
import os
from pathlib import Path
import pytest
import time
from typing import *
from unittest import mock

import klayout.db as kdb
from kpex.fastercap.fastercap_model_generator import FasterCapModelBuilder, FasterCapModelGenerator, HCondKey, \
    Point, Triangle
from tests.common.exported_surfaces import exported_surface_summary


@allure.parent_suite("Unit Tests")
@allure.tag("Capacitance", "FasterCap")
def test_fastercap_model_generator(tmp_path):
    ly = kdb.Layout()
    net1 = ly.create_cell("Net1")
    net2 = ly.create_cell("Net2")
    net_cells = [net1, net2]

    top = ly.create_cell("TOP")
    for cell in net_cells:
        top.insert(kdb.CellInstArray(cell.cell_index(), kdb.Trans()))

    m1 = ly.layer(1, 0)  # metal1
    v1 = ly.layer(2, 0)  # via1
    m2 = ly.layer(3, 0)  # metal3

    net1.shapes(m1).insert(kdb.Box(0, 0, 2000, 500))
    net1.shapes(v1).insert(kdb.Box(1600, 100, 1900, 400))
    net1.shapes(m2).insert(kdb.Box(1500, 0, 3000, 500))

    net2.shapes(m1).insert(kdb.Box(-1000, 0, -600, 400))
    net2.shapes(v1).insert(kdb.Box(-900, 100, -700, 300))
    net2.shapes(m2).insert(kdb.Box(-1000, 0, -600, 400))

    fcm = FasterCapModelBuilder(dbu=ly.dbu,
                                k_void=3.5,
                                delaunay_amax=0.5,
                                delaunay_b=0.5)

    fcm.add_material(name='nit', k=4.5)
    fcm.add_material(name='nit2', k=7)

    z = 0.0
    h = 0.5
    hnit = 0.1

    layer = m1
    for cell in net_cells:
        nn = cell.name
        r = kdb.Region(cell.begin_shapes_rec(layer))
        fcm.add_conductor(net_name=nn, layer=r, z=z, height=h)
        rnit = r.sized(100)
        fcm.add_dielectric(material_name='nit', layer=rnit, z=z, height=h + hnit)
        rnit2 = r.sized(200)
        fcm.add_dielectric(material_name='nit2', layer=rnit2, z=z, height=h + hnit)

    z += h

    layer = v1
    for cell in net_cells:
        nn = cell.name
        r = kdb.Region(cell.begin_shapes_rec(layer))
        fcm.add_conductor(net_name=nn, layer=r, z=z, height=h)

    z += h

    layer = m2
    for cell in net_cells:
        nn = cell.name
        r = kdb.Region(cell.begin_shapes_rec(layer))
        fcm.add_conductor(net_name=nn, layer=r, z=z, height=h)
        rnit = r.sized(100)
        fcm.add_dielectric(material_name='nit', layer=rnit, z=z, height=h + hnit)

    gen = fcm.generate()

    # self-check
    gen.check()

    output_dir_path_fc = os.path.join(tmp_path, 'FasterCap')
    output_dir_path_stl = os.path.join(tmp_path, 'STL')
    os.makedirs(output_dir_path_fc)
    os.makedirs(output_dir_path_stl)
    gen.write_fastcap(prefix='test', output_dir_path=output_dir_path_fc)
    gen.dump_stl(prefix='test', output_dir_path=output_dir_path_stl)


@pytest.mark.parametrize('dielectric', [False, True])
def test_single_body_panels_form_a_closed_box(dielectric: bool):
    # A model with just one name must retain its visible region until the
    # next z plane. Losing it here leaves only the bottom of the box.
    builder = FasterCapModelBuilder(dbu=0.001, k_void=1.0, delaunay_b=0.0)
    region = kdb.Region(kdb.Box(1000, 2000, 5000, 8000))
    if dielectric:
        builder.add_material('core', 4.5)
        builder.add_dielectric('core', region, z=2, height=3)
    else:
        builder.add_conductor('pad', region, z=2, height=3)
    generator = builder.generate()
    panels, = (generator.diel_data if dielectric else generator.cond_data).values()
    assert {(p.x, p.y, p.z) for panel in panels for p in panel} == {
        (x, y, z) for x in (1, 5) for y in (2, 8) for z in (2, 5)
    }
    with mock.patch('kpex.fastercap.fastercap_model_generator.error') as error_mock:
        generator.check()
    assert [c.args[0] for c in error_mock.call_args_list] == []


def touching_conductors(group_name_of_b: str) -> FasterCapModelGenerator:
    """
    :return: the conductors A and B, which touch at x = 1000: side by side, and from z = 1 µm on with a via of B on A
    """
    fcm = FasterCapModelBuilder(dbu=0.001, k_void=3.5, delaunay_amax=0.5, delaunay_b=0.5)
    fcm.add_conductor(net_name='A', layer=kdb.Region(kdb.Box(0, 0, 1000, 500)), z=0.0, height=1.0, group_name='N')
    fcm.add_conductor(net_name='B', layer=kdb.Region(kdb.Box(1000, 0, 2000, 500)), z=0.0, height=1.0,
                      group_name=group_name_of_b)
    fcm.add_conductor(net_name='B', layer=kdb.Region(kdb.Box(100, 100, 400, 400)), z=1.0, height=1.0,
                      group_name=group_name_of_b)
    return fcm.generate()


def has_triangle_at(generator: FasterCapModelGenerator, net_name: str, is_at: Callable[[Any], bool]) -> bool:
    return any(all(is_at(point) for point in triangle)
               for key, triangles in generator.cond_data.items() if key.net_name == net_name
               for triangle in triangles)


@allure.parent_suite("Unit Tests")
@allure.tag("Capacitance", "FasterCap")
def test_conductors_of_a_group_have_no_surfaces_between_them():
    def is_at_the_side_of_contact(point: Any) -> bool:
        return abs(point.x - 1.0) < 1e-6

    def is_at_the_via_of_contact(point: Any) -> bool:
        return abs(point.z - 1.0) < 1e-6 and 0.1 - 1e-6 <= point.x <= 0.4 + 1e-6 and 0.1 - 1e-6 <= point.y <= 0.4 + 1e-6

    apart = touching_conductors('other')
    assert has_triangle_at(apart, 'A', is_at_the_side_of_contact)
    assert has_triangle_at(apart, 'B', is_at_the_side_of_contact)
    assert has_triangle_at(apart, 'B', is_at_the_via_of_contact)

    together = touching_conductors('N')
    assert not has_triangle_at(together, 'A', is_at_the_side_of_contact)
    assert not has_triangle_at(together, 'B', is_at_the_side_of_contact)
    assert not has_triangle_at(together, 'B', is_at_the_via_of_contact)
    assert not has_triangle_at(together, 'A', is_at_the_via_of_contact)


@allure.parent_suite("Unit Tests")
@allure.tag("Capacitance", "FasterCap")
def test_geometry_check_takes_the_conductors_of_a_group_as_one_surface():
    assert_closed_panels(touching_conductors('N'))


@pytest.mark.parametrize('start', [0.0, 1.0])
@pytest.mark.parametrize('middle_width', [0, 500, 1000])
def test_ending_inner_dielectric_reveals_only_first_surviving_material(start: float, middle_width: int):
    # Full, partial and absent middle coverage exercise a hidden outer film
    # becoming visible. The inner film either exists from the first plane or
    # starts inside the other two, covering both entry and exit transitions.
    builder = FasterCapModelBuilder(dbu=0.001, k_void=1, delaunay_b=0.5)
    for name, permittivity in (('inner', 4), ('middle', 7), ('outer', 2)):
        builder.add_material(name, permittivity)
    field = kdb.Region(kdb.Box(0, 0, 1000, 1000))
    builder.add_dielectric('inner', field, start, 1.0)
    if middle_width:
        builder.add_dielectric('middle', kdb.Region(kdb.Box(0, 0, middle_width, 1000)), 0, 3.0)
    builder.add_dielectric('outer', field, 0, 4.0)
    generator = builder.generate()
    top_areas = {'middle': 0.0, 'outer': 0.0}
    for key, triangles in generator.diel_data.items():
        for triangle in triangles:
            if not all(point.z == start + 1.0 for point in triangle):
                continue
            if 'inner' not in (key.inside, key.outside):
                continue
            adjacent = key.inside if key.outside == 'inner' else key.outside
            assert adjacent in top_areas
            a, b, c = triangle
            top_areas[adjacent] += abs((b.x-a.x)*(c.y-a.y) - (b.y-a.y)*(c.x-a.x))/2
    assert top_areas == pytest.approx({'middle': middle_width/1000, 'outer': 1-middle_width/1000})
    assert_closed_panels(generator)


def conductor_of_triangles(triangles: List[Triangle]) -> FasterCapModelGenerator:
    generator = FasterCapModelGenerator(dbu=0.001, k_void=1.0, delaunay_amax=0.0, delaunay_b=0.5,
                                        materials={}, net_names=['N'])
    generator.cond_data[HCondKey(net_name='N', outside=None)] = triangles
    return generator


def pillow(n: int, missing: Sequence[int] = (), end_x: Optional[float] = None) -> List[Triangle]:
    """
    :return: a flat closed surface: the triangle A B C on top, below it n triangles of a fan from C along A B,
             whose n - 1 inner points on A B are T-junctions on the edge A B of the top.
             Without the triangles of the fan at the indexes `missing`, and with the fan ending at `end_x`
    """
    length = n * 0.01
    a, b, c = Point(0.0, 0.0, 0.0), Point(length, 0.0, 0.0), Point(0.0, 1.0, 0.0)
    fan = [Point(i * 0.01, 0.0, 0.0) for i in range(n)] + [Point(length if end_x is None else end_x, 0.0, 0.0)]
    return [Triangle(a, b, c)] + [Triangle(c, fan[i + 1], fan[i]) for i in range(n) if i not in missing]


def panel_errors(generator: FasterCapModelGenerator) -> List[str]:
    with mock.patch('kpex.fastercap.fastercap_model_generator.error') as error_mock:
        generator.check()
    return sorted(c.args[0] for c in error_mock.call_args_list)


def assert_closed_panels(generator: FasterCapModelGenerator):
    assert panel_errors(generator) == []


def geometry_check_errors(triangles: List[Triangle]) -> List[str]:
    return panel_errors(conductor_of_triangles(triangles))


@allure.parent_suite("Unit Tests")
@allure.tag("Capacitance", "FasterCap")
@pytest.mark.parametrize('n', [1, 2, 3, 8])
def test_geometry_check_matches_an_edge_with_the_edges_of_triangles_along_it(n: int):
    # NOTE: 1 is the exact reverse edge, no T-junction; 2 splits from either end of the edge;
    #       from 3 on, the inner pieces are only reached by splitting the pieces again
    assert geometry_check_errors(pillow(n)) == []


@allure.parent_suite("Unit Tests")
@allure.tag("Capacitance", "FasterCap")
def test_geometry_check_reports_the_piece_of_an_edge_along_a_missing_triangle():
    # NOTE: the middle triangle of the fan, whose piece of the edge A B lies between two T-junctions.
    #       The conductor's surface is reversed, its edges to C and the piece of B A remain open
    assert geometry_check_errors(pillow(3, missing=[1])) == [
        "Net 'N': edge (0, 1, 0)-(0.02, 0, 0) not connected with reverse edge (open surface)",
        "Net 'N': edge (0.01, 0, 0)-(0, 1, 0) not connected with reverse edge (open surface)",
        "Net 'N': edge (0.02, 0, 0)-(0.01, 0, 0) not connected with reverse edge (open surface)",
    ]


@allure.parent_suite("Unit Tests")
@allure.tag("Capacitance", "FasterCap")
def test_geometry_check_reports_a_gap_of_one_database_unit():
    # NOTE: the fan ends one database unit before B, its last edge along A B is just shorter than that piece
    assert geometry_check_errors(pillow(2, end_x=0.019)) == [
        "Net 'N': edge (0, 1, 0)-(0.02, 0, 0) not connected with reverse edge (open surface)",
        "Net 'N': edge (0.019, 0, 0)-(0, 1, 0) not connected with reverse edge (open surface)",
        "Net 'N': edge (0.02, 0, 0)-(0.019, 0, 0) not connected with reverse edge (open surface)",
    ]


@allure.parent_suite("Unit Tests")
@allure.tag("Capacitance", "FasterCap")
def test_geometry_check_accepts_a_triangle_with_an_edge_of_length_zero():
    # NOTE: two corners on the same grid point: an edge without a direction, which neither splits nor is split
    p, q = Point(1.0, 0.0, 0.0), Point(1.0001, 0.0, 0.0)
    assert geometry_check_errors(pillow(2) + [Triangle(p, q, Point(1.0, 1.0, 0.0))]) == []


@allure.parent_suite("Unit Tests")
@allure.tag("Capacitance", "FasterCap")
def test_geometry_check_resolves_many_t_junctions_on_an_edge_quickly():
    # NOTE: the check used to compare all edges again for each T-junction from either end of the edge,
    #       each with all edges at its end points, which C joins: 200 T-junctions took 48 s, now 6 ms
    triangles = pillow(200)
    start = time.perf_counter()
    assert geometry_check_errors(triangles) == []
    assert time.perf_counter() - start < 1.0


def leaves(n_reversed: int) -> List[Triangle]:
    """
    :return: the triangles A B C and A B D, which touch along A B, with n_reversed of their reverses:
             a flat closed surface of two leaves for 2, from which the reverses of D, then of C are missing
    """
    a, b, c, d = Point(0.0, 0.0, 0.0), Point(1.0, 0.0, 0.0), Point(0.0, 1.0, 0.0), Point(0.0, -1.0, 0.0)
    return [Triangle(a, b, c), Triangle(a, b, d)] + [Triangle(c, b, a), Triangle(d, b, a)][:n_reversed]


@allure.parent_suite("Unit Tests")
@allure.tag("Capacitance", "FasterCap")
@pytest.mark.parametrize('n_reversed,expected', [
    (2, []),
    (1, ["Net 'N': edge (0, -1, 0)-(1, 0, 0) not connected with reverse edge (open surface)",
         "Net 'N': edge (0, 0, 0)-(0, -1, 0) not connected with reverse edge (open surface)",
         "Net 'N': edge (1, 0, 0)-(0, 0, 0) not connected with reverse edge (open surface)"]),
    (0, ["Net 'N': edge (0, -1, 0)-(1, 0, 0) not connected with reverse edge (open surface)",
         "Net 'N': edge (0, 0, 0)-(0, -1, 0) not connected with reverse edge (open surface)",
         "Net 'N': edge (0, 0, 0)-(0, 1, 0) not connected with reverse edge (open surface)",
         "Net 'N': edge (0, 1, 0)-(1, 0, 0) not connected with reverse edge (open surface)",
         "Net 'N': edge (1, 0, 0)-(0, 0, 0) occurs 2 times more often than its reverse edge (open surface)"]),
], ids=['as-often-as-reverse', 'once-more-than-reverse', 'twice-more-than-reverse'])
def test_geometry_check_matches_an_edge_where_a_surface_touches_itself(n_reversed: int, expected: List[str]):
    # NOTE: A B occurs twice. Two reverses close it, one leaves it once unmatched,
    #       none twice, which the check must not count as one edge. The conductor's surface is reversed
    assert geometry_check_errors(leaves(n_reversed)) == expected


# NOTE: the shapes and z of the parts of one body, each 1 µm high, which touch:
#       - side by side at a corner: along a vertical edge, Manhattan, oblique, and with T-junctions on that edge
#       - stacked: along a horizontal edge, or at a single point, where no edge is shared
SELF_TOUCHING_BODIES: Dict[str, List[Tuple[kdb.Polygon, int]]] = {
    'corner': [(kdb.Polygon(kdb.Box(0, 0, 1000, 1000)), 0), (kdb.Polygon(kdb.Box(1000, 1000, 2000, 2000)), 0)],
    'oblique-corner': [(kdb.Polygon([kdb.Point(0, 0), kdb.Point(1000, 1000), kdb.Point(0, 1500)]), 0),
                       (kdb.Polygon([kdb.Point(1000, 1000), kdb.Point(2000, 500), kdb.Point(2000, 2000)]), 0)],
    'refined-corner': [(kdb.Polygon(kdb.Box(0, 0, 1000, 1000)), 0), (kdb.Polygon(kdb.Box(1000, 1000, 3000, 1500)), 0)],
    'stacked-edge': [(kdb.Polygon(kdb.Box(0, 0, 1000, 1000)), 0), (kdb.Polygon(kdb.Box(1000, 0, 2000, 1000)), 1)],
    'stacked-point': [(kdb.Polygon(kdb.Box(0, 0, 1000, 1000)), 0), (kdb.Polygon(kdb.Box(1000, 1000, 2000, 2000)), 1)],
}


def self_touching_body(case: str, dielectric: bool) -> FasterCapModelGenerator:
    refined = case.startswith('refined')
    # NOTE: refined, three walls split the shared edge at half height, the short wall of the upper box doesn't
    builder = FasterCapModelBuilder(dbu=0.001, k_void=1.0, delaunay_amax=0.2 if refined else 0.0,
                                    delaunay_b=0.5 if refined else 1.0)
    builder.add_material('core', 4.5)
    for shape, z in SELF_TOUCHING_BODIES[case]:
        if dielectric:
            builder.add_dielectric('core', kdb.Region(shape), z=z, height=1)
        else:
            builder.add_conductor('pad', kdb.Region(shape), z=z, height=1)
    return builder.generate()


@allure.parent_suite("Unit Tests")
@allure.tag("Capacitance", "FasterCap")
@pytest.mark.parametrize('dielectric', [False, True])
@pytest.mark.parametrize('case', SELF_TOUCHING_BODIES)
def test_geometry_check_accepts_a_body_touching_itself(case: str, dielectric: bool):
    assert_closed_panels(self_touching_body(case, dielectric))


@allure.parent_suite("Unit Tests")
@allure.tag("Capacitance", "FasterCap")
@pytest.mark.parametrize('dielectric', [False, True])
def test_geometry_check_reports_a_missing_wall_where_a_body_touches_itself(dielectric: bool):
    # NOTE: without the wall of the lower box at x = 1 µm, the rim of its gap remains, also its edge at y = 1 µm,
    #       which the walls of both boxes share: there it occurs twice in one direction and once in the other
    generator = self_touching_body('corner', dielectric)
    for triangles in (generator.diel_data if dielectric else generator.cond_data).values():
        triangles[:] = [t for t in triangles if not all(p.x == 1.0 and p.y <= 1.0 for p in t)]
    name = "Material 'core'" if dielectric else "Net 'pad'"
    assert panel_errors(generator) == [
        f"{name}: edge {edge} not connected with reverse edge (open surface)"
        for edge in ('(1, 0, 0)-(1, 1, 0)', '(1, 0, 1)-(1, 0, 0)', '(1, 1, 0)-(1, 1, 1)', '(1, 1, 1)-(1, 0, 1)')]


def extruded_prism(builder: FasterCapModelBuilder, shape: kdb.Polygon, reference: kdb.Box,
                   dielectric: bool, z: float, height: float) -> FasterCapModelGenerator:
    builder.add_conductor('reference', kdb.Region(reference), z=z, height=height)
    if dielectric:
        builder.add_material('core', 4.5)
        builder.add_dielectric('core', kdb.Region(shape), z=z, height=height)
    else:
        builder.add_conductor('pad', kdb.Region(shape), z=z, height=height)
    return builder.generate()


def prism_deck(generator: FasterCapModelGenerator, tmp_path: Path) -> str:
    paths = generator.write_fastcap(str(tmp_path), 'oblique')
    panel, = [Path(p) for p in paths if p.endswith('.geo') and '_net=reference' not in p]
    return panel.read_text(encoding='utf-8')


Vertex = Tuple[float, float, float]
Segment = Tuple[Vertex, Vertex]


def panel_boundaries(text: str) -> Tuple[Set[Vertex], Set[Segment], Set[Segment]]:
    walls = set()
    horizontal, vertical = set(), set()
    for line in text.splitlines():
        if line.startswith('T '):
            coords = list(map(float, line.split()[2:11]))
            points = list(zip(coords[::3], coords[1::3], coords[2::3]))
            is_wall = len(set(coords[2::3])) > 1
            if is_wall:
                walls.update(points)
            edges = vertical if is_wall else horizontal
            for a, b in zip(points, points[1:] + points[:1]):
                if (b, a) in edges:
                    edges.remove((b, a))
                else:
                    edges.add((a, b))
    return walls, horizontal, vertical


@pytest.mark.parametrize('offset,refine', [((0, 0), False), ((600000, 600000), False),
                                            ((-810000, 1200000), False), ((600000, 600000), True)])
@pytest.mark.parametrize('dielectric', [False, True])
def test_exported_oblique_prism_preserves_its_outline_and_volume(
        tmp_path: Path, offset: Tuple[int, int], refine: bool, dielectric: bool):
    # A translated, faceted bore has the same volume at every location.
    # Non-integral chord lengths exercise the return from the integer mesh.
    x, y = offset
    bore = [(round(200000 * math.cos(i * math.pi / 16)), round(200000 * math.sin(i * math.pi / 16)))
            for i in range(32)]
    shape = kdb.Polygon(kdb.Box(x - 330000, y - 330000, x + 330000, y + 330000))
    shape.insert_hole([kdb.Point(x + dx, y + dy) for dx, dy in bore])
    builder = FasterCapModelBuilder(dbu=0.001, k_void=1.0, delaunay_b=0.5 if refine else 0.0,
                                    delaunay_amax=300 if refine else 0.0)
    reference = kdb.Box(x + 400000, y - 50000, x + 450000, y + 50000)
    generator = extruded_prism(builder, shape, reference, dielectric, z=-40, height=160)
    text = prism_deck(generator, tmp_path)
    summary = exported_surface_summary({'prism.geo': text})['prism.geo']
    adjacent = list(zip(bore, bore[1:] + bore[:1]))
    area = 660**2 - sum(ax * by - ay * bx for (ax, ay), (bx, by) in adjacent) / 2e6
    perimeter = 4 * 660 + sum(math.dist(a, b) for a, b in adjacent) / 1000
    assert abs(summary[7]) == pytest.approx(area * 160, rel=1e-11)
    assert summary[6] == pytest.approx(2 * area + perimeter * 160, rel=1e-11)
    # Verify both rims directly in the solver deck. No volume agreement can
    # compensate for a gap where a sidewall should meet a horizontal face.
    walls, horizontal, vertical = panel_boundaries(text)
    for dx, dy in bore:
        for z in (-40, 120):
            assert ((x + dx) / 1000, (y + dy) / 1000, z) in walls
    if refine:
        # Internal edges cancel. All remaining oblique edges are on the
        # bore, including any extra vertices introduced by refinement.
        chords = [((x + dx) / 1000, (y + dy) / 1000) for dx, dy in bore]
        for edges in (horizontal, vertical):
            rim = [(a, b) for a, b in edges if a[0] != b[0] and a[1] != b[1]]
            if edges is horizontal:
                assert len(rim) > 2 * len(bore)
            assert math.fsum(math.dist(a, b) for a, b in rim) == pytest.approx(2 * (perimeter - 4 * 660), rel=1e-11)
            for a, b in rim:
                # At 3-digit coordinates the deck has 9 decimal places.
                assert any(all(abs((p[0] - u) * (t - v) - (p[1] - v) * (s - u)) <= 1e-9 * math.hypot(s - u, t - v)
                               for p in (a, b))
                           for (u, v), (s, t) in zip(chords, chords[1:] + chords[:1]))
    assert_closed_panels(generator)


@pytest.mark.parametrize('dielectric', [False, True])
@pytest.mark.parametrize('shift', [2, 65536, None], ids=['two-check-steps', 'one-dbu', 'rounded-to-dbu'])
def test_check_oblique_rim_with_independent_subdivisions(
        tmp_path: Path, dielectric: bool, shift: Optional[int]):
    # The wall divides the longest edge in quarters. The horizontal mesh
    # also inserts non-dyadic points, off the integer line after rounding.
    shape = kdb.Polygon([kdb.Point(7685, 5538), kdb.Point(6426, 8316),
                         kdb.Point(3866, 10631), kdb.Point(17108, 5712)])
    builder = FasterCapModelBuilder(dbu=0.001, k_void=1.0, delaunay_amax=50, delaunay_b=0.5)
    generator = extruded_prism(builder, shape, kdb.Box(20000, 0, 21000, 1000), dielectric, z=0, height=1)
    text = prism_deck(generator, tmp_path)
    # Shoelace area in µm² times a 1 µm extrusion.
    volume = exported_surface_summary({'prism.geo': text})['prism.geo'][7]
    assert abs(volume) == pytest.approx(22.229375, rel=1e-11)
    assert_closed_panels(generator)
    assert prism_deck(generator, tmp_path) == text

    # Only move interior subdivisions of the bottom rim. Two fine-grid
    # steps exceed the rounding bound on this slope. Snapping to whole
    # DBUs reproduces the gap from integer triangulation before #855.
    def displace(p: Point) -> Point:
        if 3.866 < p.x < 17.108 and abs((p.x - 3.866) * 4.919 + (p.y - 10.631) * 13.242) < 1e-10:
            if shift is None:
                return Point(round(p.x / builder.dbu) * builder.dbu,
                             round(p.y / builder.dbu) * builder.dbu, p.z)
            return Point(p.x, p.y + shift * builder.dbu / 65536, p.z)
        return p

    panels = generator.diel_data if dielectric else generator.cond_data
    for triangles in panels.values():
        for i, t in enumerate(triangles):
            if all(p.z == 0 for p in t):
                triangles[i] = Triangle(*(displace(p) for p in t))
    assert any('open surface' in msg for msg in panel_errors(generator))


def test_refined_oblique_wall_follows_clipped_conductor_at_every_height():
    # Clipping the tall triangular prism leaves a shorter segment on the same
    # (4,3) plane. Refined vertices must translate with the input geometry.
    def vertices(x: int, y: int) -> Set[Tuple[float, float, float]]:
        builder = FasterCapModelBuilder(dbu=0.001, k_void=1.0, delaunay_amax=0.6, delaunay_b=0.5)
        ref = kdb.Box(x + 5000, y, x + 6000, y + 3000)
        builder.add_conductor('reference', kdb.Region(ref), z=0, height=6)
        for z, width, height in ((0, 4000, 3000), (3, 2000, 1500)):
            triangle = kdb.Polygon([kdb.Point(x, y), kdb.Point(x + width, y), kdb.Point(x + width, y + height)])
            builder.add_conductor('sloped', kdb.Region(triangle), z=z, height=3)
        generator = builder.generate()
        faces = [t for triangles in generator.cond_data.values() for t in triangles
                 if len({p.z for p in t}) > 1 and len({p.x for p in t}) > 1 and len({p.y for p in t}) > 1]
        assert len(faces) > 4
        areas = []
        for a, b, c in faces:
            # The (4,3) slope scales the projection onto x-z by 5/4.
            u, v = b - a, c - a
            area = abs(u.x * v.z - v.x * u.z) * 5 / 8
            areas.append(area)
            lengths = sorted(math.hypot(d.x, d.y, d.z) for d in (u, v, c - b))
            # The smallest angle lies between the two longest sides.
            assert 2 * area / (lengths[1] * lengths[2]) >= builder.delaunay_b / 2
        assert max(areas) <= builder.delaunay_amax
        assert math.fsum(areas) == pytest.approx((5 + 2.5) * 3, rel=1e-10)
        assert_closed_panels(generator)
        return {(p.x - x / 1000, p.y - y / 1000, p.z) for face in faces for p in face}

    wall = vertices(10000, 20000)
    assert {(4, 3, 3), (2, 1.5, 6)} <= wall
    for x, y, z in wall:
        assert 4 * y == pytest.approx(3 * x, abs=1e-10)
        assert 0 <= x <= (4 if z <= 3 else 2)
    # Both absolute coordinates fit the integer grid, but their projection
    # onto a unit tangent measured from (0,0) would exceed INT32_MAX.
    # Removing that offset can lose a few floating-point digits. Quantize
    # only the translation comparison, after checking the actual slope.
    translated = vertices(1600000001, 1600000000)
    assert {(round(x, 8), round(y, 8), z) for x, y, z in translated} == {
        (round(x, 8), round(y, 8), z) for x, y, z in wall
    }


@pytest.mark.parametrize('scale', [429496728, 429496730])
@pytest.mark.parametrize('dielectric', [False, True])
def test_long_oblique_wall_spans_both_sides_of_origin(scale: int, dielectric: bool):
    # The diagonal spans 5 * scale DBU, just below or above INT32_MAX.
    # All original corners and both Cartesian extents fit the integer grid.
    corners = [(-2 * scale, -3 * scale // 2), (2 * scale, 3 * scale // 2), (2 * scale, -3 * scale // 2)]
    builder = FasterCapModelBuilder(dbu=0.0001, k_void=1.0, delaunay_b=0.0)
    shape = kdb.Polygon([kdb.Point(x, y) for x, y in corners])
    generator = extruded_prism(builder, shape, kdb.Box(-6000, 10000, -5000, 13500), dielectric, 0, 1)
    panels = generator.diel_data if dielectric else generator.cond_data
    vertices = {p for k, triangles in panels.items() if dielectric or k.net_name == 'pad'
                for tri in triangles for p in tri}
    assert vertices == {Point(x * builder.dbu, y * builder.dbu, z) for x, y in corners for z in (0, 1)}
    assert_closed_panels(generator)


@pytest.mark.parametrize('offset', [700000000, 800000000])
def test_distant_collinear_walls_retain_two_disjoint_segments(offset: int):
    # Even short edges can overflow a shared grid along their common line.
    builder = FasterCapModelBuilder(dbu=0.0001, k_void=1.0, delaunay_b=0.0)
    builder.add_conductor('ref', kdb.Region(kdb.Box(5000, 10000, 6000, 12000)), 0, 1)
    expected = set()
    for d in (-offset, offset):
        corners = [(d, d), (d + 1000, d + 1000), (d + 1000, d)]
        shape = kdb.Polygon([kdb.Point(x, y) for x, y in corners])
        builder.add_conductor('wire', kdb.Region(shape), 0, 1)
        expected.update(Point(x * builder.dbu, y * builder.dbu, z) for x, y in corners for z in (0, 1))
    generator = builder.generate()
    triangles = generator.cond_data[HCondKey('wire', None)]
    assert {p for tri in triangles for p in tri} == expected
    assert all(max(p.x for p in tri) - min(p.x for p in tri) < 1 for tri in triangles)
    assert_closed_panels(generator)


@pytest.mark.parametrize('width,rise,area,dielectric', [
    (4001, 301, 0.0, False), (4001, 301, 0.0, True), (4001, 301, 0.1, False),
    # These consecutive heights straddle sin(min_angle) = 0.5 / 2.
    (4000, 1032, 0.0, False), (4000, 1033, 0.0, False)
])
def test_acute_prism_preserves_unavoidable_corner(
        tmp_path: Path, width: int, rise: int, area: float, dielectric: bool):
    builder = FasterCapModelBuilder(dbu=0.001, k_void=1.0, delaunay_b=0.5, delaunay_amax=area)
    shape = kdb.Polygon([kdb.Point(0, 0), kdb.Point(width, rise), kdb.Point(width, 0)])
    generator = extruded_prism(builder, shape, kdb.Box(5000, 0, 6000, 3000), dielectric, 0, 3)
    text = prism_deck(generator, tmp_path)
    summary = exported_surface_summary({'prism.geo': text})['prism.geo']
    assert abs(summary[7]) == pytest.approx(width * rise * 3 / 2e6, rel=1e-11)
    assert_closed_panels(generator)
    if area:
        # The corner cannot meet the angle request. The area limit still applies.
        for a, b, c in generator.cond_data[HCondKey('pad', None)]:
            if a.z == b.z == c.z:
                assert abs((b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)) / 2 <= area


@pytest.mark.parametrize('scale', [1073741820, 1073741830])
@pytest.mark.parametrize('dielectric', [False, True])
def test_oblique_wall_winding_across_signed_coordinate_limit(scale: int, dielectric: bool):
    # The long wall crosses the origin. Its volume integral vanishes even
    # with a reversed normal, so check the directed edges of the surface.
    builder = FasterCapModelBuilder(dbu=0.0001, k_void=1.0, delaunay_b=0.0)
    shape = kdb.Polygon([kdb.Point(-scale, -10000000), kdb.Point(scale, 10000000), kdb.Point(0, -110000000)])
    generator = extruded_prism(builder, shape, kdb.Box(0, 20000000, 1000, 20100000), dielectric, 0, 1)
    assert_closed_panels(generator)


@pytest.mark.parametrize('offset', [(0, 0), (1600000001, 1600000000)])
def test_serialized_oblique_subdivisions_match_after_translation(tmp_path: Path, offset: Tuple[int, int]):
    # With unequal refinement, a horizontal rim vertex lies inside a wall
    # segment. A fixed number of significant digits can displace the split.
    x, y = offset
    builder = FasterCapModelBuilder(dbu=0.001, k_void=1.0, delaunay_b=0.5, delaunay_amax=0.1)
    shape = kdb.Polygon([kdb.Point(x, y), kdb.Point(x + 4003, y + 3000), kdb.Point(x + 4003, y)])
    reference = kdb.Box(x + 5000, y, x + 6000, y + 3000)
    generator = extruded_prism(builder, shape, reference, False, 0, 3)
    _, horizontal, vertical = panel_boundaries(prism_deck(generator, tmp_path))
    for z in (0, 3):
        rims = [[(a, b) for a, b in edges if a[2] == b[2] == z and a[0] != b[0] and a[1] != b[1]]
                for edges in (horizontal, vertical)]
        assert all(len(rim) > 1 for rim in rims)
        # Interpolation after subtracting large offsets incurs a few ulps.
        tolerance = 4 * math.ulp((x + 4003) * builder.dbu)
        for rim, other in (rims, rims[::-1]):
            for px, py, _ in {p for edge in rim for p in edge}:
                assert any(min(a[1], b[1]) <= py <= max(a[1], b[1]) and
                           abs(px - (a[0] + (b[0] - a[0]) * (py - a[1]) / (b[1] - a[1]))) <= tolerance
                           for a, b in other)


# NOTE: the other shapes of the layer: away from the polygon, beside a part of its left edge,
#       or around it, where the walls of the polygon are interfaces
NEIGHBOURS = ['alone', 'dielectric-by-conductor', 'dielectric-by-material', 'dielectric-beside-conductor',
              'dielectric-in-material', 'conductor-by-dielectric', 'conductor-in-dielectric']


def body_with_neighbour(outline: List[Tuple[int, int]], neighbour: str) -> Tuple[FasterCapModelGenerator, List[Triangle]]:
    """
    :return: the generator, and the panels of the body extruded from the outline
    """
    builder = FasterCapModelBuilder(dbu=0.001, k_void=1.0, delaunay_b=0.0)
    for name, permittivity in (('ox', 3.9), ('nit', 7.0)):
        builder.add_material(name, permittivity)
    body = kdb.Region(kdb.Polygon([kdb.Point(x, y) for x, y in outline]))
    far = kdb.Region(kdb.Box(-800, 200, -100, 1300))
    is_conductor = neighbour.startswith('conductor')
    if is_conductor:
        builder.add_conductor('pad', body, z=0, height=1)
    else:
        builder.add_dielectric('ox', body, z=0, height=1)
    match neighbour:
        case 'dielectric-by-conductor':
            builder.add_conductor('far', far, z=0, height=1)
        case 'dielectric-by-material':
            builder.add_dielectric('nit', far, z=0, height=1)
        case 'dielectric-beside-conductor':
            builder.add_conductor('beside', kdb.Region(kdb.Box(-500, 1000, 0, 2000)), z=0, height=1)
        case 'dielectric-in-material':
            builder.add_dielectric('nit', kdb.Region(body.bbox().enlarged(500)), z=0, height=1)
        case 'conductor-by-dielectric':
            builder.add_dielectric('ox', far, z=0, height=1)
        case 'conductor-in-dielectric':
            builder.add_dielectric('ox', kdb.Region(body.bbox().enlarged(500)), z=0, height=1)
    generator = builder.generate()
    return generator, generator._collect_cond_tris('pad') if is_conductor else generator._collect_diel_tris('ox')


def wall_corners(generator: FasterCapModelGenerator, triangles: List[Triangle]) -> Set[Tuple[int, int]]:
    """
    :return: the corners of the walls among the triangles, in database units
    """
    return {(round(p.x / generator.dbu), round(p.y / generator.dbu))
            for t in triangles if len({p.z for p in t}) > 1 for p in t}


def is_on_outline(point: Tuple[int, int], outline: List[Tuple[int, int]]) -> bool:
    (x, y) = point
    for (ax, ay), (bx, by) in zip(outline, outline[1:] + outline[:1]):
        if (bx - ax) * (y - ay) == (by - ay) * (x - ax) and min(ax, bx) <= x <= max(ax, bx) \
                and min(ay, by) <= y <= max(ay, by):
            return True
    return False


@allure.parent_suite("Unit Tests")
@allure.tag("Capacitance", "FasterCap")
@pytest.mark.parametrize('neighbour', NEIGHBOURS)
@pytest.mark.parametrize('shift', [(0, 0), (5, -2), (-5, 2), (-6, 3), (6, -3), (-1, 1), (1, -1), (5, -1), (-5, 1)],
                         ids=['0', '0.08-out', '0.08-in', '0.46-out', '0.46-in', '0.54-out', '0.54-in', '1-out', '1-in'])
def test_walls_keep_a_vertex_close_to_the_line_through_its_neighbours(shift: Tuple[int, int], neighbour: str):
    # NOTE: shifting the midpoint of the line from (0, 5000) to (12000, 0) by (dx, dy) moves it |12 dy + 5 dx| / 13 dbu
    #       off the line, outwards for a positive sum. On the line, it's no vertex. KLayout's Edges Booleans merge the
    #       edges at a vertex up to about half a dbu off the line, which no point of the grid is exactly
    dx, dy = shift
    outline = [(0, 0), (0, 5000), (6000 + dx, 2500 + dy), (12000, 0)]
    generator, triangles = body_with_neighbour(outline, neighbour)
    corners = wall_corners(generator, triangles)
    vertices = {(p.x, p.y) for p in next(kdb.Region(kdb.Polygon([kdb.Point(*v) for v in outline]))
                                        .each_merged()).each_point_hull()}
    assert len(vertices) == (3 if shift == (0, 0) else 4)
    assert vertices <= corners
    assert all(is_on_outline(c, outline) for c in corners)
    assert_closed_panels(generator)


@allure.parent_suite("Unit Tests")
@allure.tag("Capacitance", "FasterCap")
@pytest.mark.parametrize('neighbour', NEIGHBOURS)
def test_walls_keep_the_vertex_where_a_polygon_touches_itself(neighbour: str):
    # NOTE: the polygon touches itself at (759, 742), where KLayout's Edges Booleans end two of its edges at (758, 742)
    outline = [(528, 66), (58, 1103), (759, 742), (978, 1384), (1746, 233), (759, 742)]
    generator, triangles = body_with_neighbour(outline, neighbour)
    corners = wall_corners(generator, triangles)
    assert set(outline) <= corners
    assert all(is_on_outline(c, outline) for c in corners)


@allure.parent_suite("Unit Tests")
@allure.tag("Capacitance", "FasterCap")
@pytest.mark.parametrize('neighbour', NEIGHBOURS)
def test_walls_follow_a_finely_divided_arc(neighbour: str):
    # NOTE: rounded to the grid, 8 vertices of the circle are less than half a dbu off the line through
    #       their neighbours, where KLayout's Edges Booleans merge the edges
    outline = [(6000 + round(5000 * math.cos(2 * math.pi * i / 256)), 6000 + round(5000 * math.sin(2 * math.pi * i / 256)))
               for i in range(256)]
    generator, triangles = body_with_neighbour(outline, neighbour)
    corners = wall_corners(generator, triangles)
    assert set(outline) <= corners
    assert all(is_on_outline(c, outline) for c in corners)
    assert_closed_panels(generator)


@allure.parent_suite("Unit Tests")
@allure.tag("Capacitance", "FasterCap")
@pytest.mark.parametrize('cutter', ['conductor', 'material'])
@pytest.mark.parametrize('left', [6000, 5001, 6001], ids=['on-the-edge', '0.23-dbu-gap', '0.38-dbu-overlap'])
def test_walls_close_a_box_cut_by_an_oblique_edge(left: int, cutter: str):
    # NOTE: the left edge of the box crosses the oblique edge of the triangle, which takes priority, at
    #       (left, 5 left / 12), which only for 6000 is a point of the grid. Elsewhere, the box ends at the
    #       rounded crossing, in the triangle or off it. From there, the cut of the box runs along the triangle
    #       less than half a dbu off its edge, to (12000, 5000), where both end: KLayout's Edges Booleans merged them
    builder = FasterCapModelBuilder(dbu=0.001, k_void=1.0, delaunay_b=0.0)
    for name, permittivity in (('nit', 7.0), ('ox', 3.9)):
        builder.add_material(name, permittivity)
    triangle = kdb.Region(kdb.Polygon([kdb.Point(0, 0), kdb.Point(12000, 5000), kdb.Point(12000, 0)]))
    if cutter == 'conductor':
        builder.add_conductor('c', triangle, z=0, height=1)
    else:
        builder.add_dielectric('nit', triangle, z=0, height=1)
    builder.add_dielectric('ox', kdb.Region(kdb.Box(left, 1000, 14000, 8000)), z=0, height=1)
    assert_closed_panels(builder.generate())
