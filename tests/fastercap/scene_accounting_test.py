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

from pathlib import Path
from typing import Any, Collection, Dict, Optional, Set, Tuple
from unittest.mock import patch

import pytest

from kpex import pex25d
from kpex.common.capacitance_transformation import aggregated_capacitance_matrix
from kpex.common.capacitance_matrix import CapacitanceMatrix
from kpex.pex25d.accounting import SceneCapacitanceMap
from kpex.pex25d.electrical import BodyKind
from kpex.fastercap.pex25d_exporter import FasterCapSceneExporter, FasterCapModelOptions
from kpex.fastercap.pex25d_model_builder import PEX25DFasterCapModelBuilder
from kpex.fastercap.fastercap_model_generator import FasterCapModelBuilder
from kpex.plugin_api.v1 import ExportError, require_scene_capabilities
from tests.pex25d.pex25d_fixtures import (BURIED_MIDDLE, GROUND_CUTOUT_UNDER_BURIED_PART, MINIMAL,
                                          WITHOUT_DOMAIN_OF_BURIED_PART, buried_accounting_part_scene,
                                          buried_interior, interior_on_ground_plane_of_its_net, sloped_middle)


def accounting_scene() -> Any:
    text = MINIMAL.replace('PEX25D 1.0-rc1',
                           'PEX25D 1.0-rc2 REQUIRES CAPABILITIES CAPACITANCE_ACCOUNTING')
    text += '''
CAP_REGION window LAYER met1 OUTER -0.1 -0.1 2.6 -0.1 2.6 1.1 -0.1 1.1
CAP_REGION window LAYER met2 OUTER -0.1 -0.1 2.6 -0.1 2.6 1.1 -0.1 1.1
CAP_EXCLUDE modeled WITHIN window LAYER_PAIR met1 met2
CAP_EXCLUDE_SUBSTRATE neta
'''
    return pex25d.resolve(pex25d.read_text(text.encode('utf-8')))


def graph_matrix(names: Collection[str], couplings: Dict[Tuple[str, str], float]) -> CapacitanceMatrix:
    indexes = {name: i for i, name in enumerate(names)}
    rows = [[0.0] * len(names) for _ in names]
    for (a, b), value in couplings.items():
        i, j = indexes[a], indexes[b]
        rows[i][i] += value
        rows[j][j] += value
        rows[i][j] -= value
        rows[j][i] -= value
    return CapacitanceMatrix(list(names), rows)


def mutual(matrix: CapacitanceMatrix, first: str, second: str) -> float:
    return -matrix[matrix.conductor_names.index(first)][matrix.conductor_names.index(second)]


def test_result_policy_filters_only_selected_parts_and_layer_pairs():
    scene = accounting_scene()
    mapping = SceneCapacitanceMap(scene)
    def label(body: str, layer: Optional[str] = None, selected: bool = False, reference: bool = False) -> str:
        return next(name for name, part in mapping.parts.items()
                    if (part.body.name, part.layer, bool(part.regions), part.is_reference) ==
                       (body, layer, selected, reference))
    a1, a2 = label('neta', 'met1', True), label('neta', 'met2', True)
    bi, bo = label('netb', 'met1', True), label('netb')
    ground = label('subs', reference=True)
    matrix = graph_matrix(mapping.parts, {(a2, bi): 3, (a2, bo): 2, (a1, bi): 7,
                                          (a2, ground): 11, (bi, ground): 13})
    result = aggregated_capacitance_matrix(matrix, mapping.netlist_aggregation(matrix.conductor_names))
    # Same-terminal-pair coupling outside the region and same-layer coupling
    # survive. Suppressing an entire net pair would erase both.
    assert mutual(result, 'neta', 'netb') == 9
    assert mutual(result, 'neta', 'subs') == 0
    assert mutual(result, 'netb', 'subs') == 13
    assert all(sum(row) == pytest.approx(0, abs=1e-14) for row in result.rows)


def test_empty_policy_aggregation_preserves_unfiltered_common_potential():
    scene = accounting_scene()
    scene.capacitance_accounting.ClearField('exclusions')
    scene.capacitance_accounting.ClearField('excluded_substrate_nets')
    mapping = SceneCapacitanceMap(scene)
    names = list(mapping.parts)
    couplings = {(first, second): float(i+j+1) for i, first in enumerate(names)
                 for j, second in enumerate(names) if j > i}
    matrix = graph_matrix(names, couplings)
    result = aggregated_capacitance_matrix(matrix, mapping.netlist_aggregation(names))
    # Independent reference: P^T C P, grouping by electrical body.
    for i, first in enumerate(result.conductor_names):
        for j, second in enumerate(result.conductor_names):
            expected = sum(matrix[a][b] for a, na in enumerate(names) for b, nb in enumerate(names)
                           if mapping.body_names[mapping.parts[na].body] == first
                           and mapping.body_names[mapping.parts[nb].body] == second)
            assert result[i][j] == pytest.approx(expected, abs=1e-14)


def test_float_name_collision_does_not_inherit_connected_net_exclusion():
    scene = accounting_scene()
    floating = scene.conductors.add(name='neta', net='FLOATING', floating=True)
    region = floating.regions.add(layer='met1', accounting_part_id='floating-part')
    box = region.boxes.add()
    box.lower_left.x, box.lower_left.y = 40000, 0
    box.upper_right.x, box.upper_right.y = 50000, 10000
    mapping = SceneCapacitanceMap(scene)
    name, part = next((n, p) for n, p in mapping.parts.items() if p.body.kind == BodyKind.FLOATING_BODY)
    assert name != 'neta'
    assert not mapping.leaves_out_reference(part)


def test_saved_conductors_name_each_part_and_keep_floating_body_apart_from_net_of_its_name():
    # A floating body named like a net is another body. Parts of one net differ by region, layer
    # or being the ground plane, as the capacitance exclusions between them need it.
    from kpex_protobuf.kpex.result.solver_conductor_pb2 import ElectricalBody
    scene = accounting_scene()
    floating = scene.conductors.add(name='neta', net='FLOATING', floating=True)
    region = floating.regions.add(layer='met1', accounting_part_id='floating-part')
    box = region.boxes.add()
    box.lower_left.x, box.lower_left.y = 40000, 0
    box.upper_right.x, box.upper_right.y = 50000, 10000
    mapping = SceneCapacitanceMap(scene)
    conductors = mapping.solver_conductors(sorted(mapping.parts))
    assert [conductor.conductor_id for conductor in conductors] == sorted(mapping.parts)
    net, floating_body = ElectricalBody.NET, ElectricalBody.FLOATING_BODY
    assert sorted((c.body.kind, c.body.name, tuple(c.accounting_regions), c.layer, c.ground_plane)
                  for c in conductors) == sorted([
        (net, 'neta', (), '', False), (net, 'neta', ('window',), 'met1', False),
        (net, 'neta', ('window',), 'met2', False), (net, 'netb', (), '', False),
        (net, 'netb', ('window',), 'met1', False), (net, 'subs', (), '', True),
        (floating_body, 'neta', (), '', False),
    ])


def test_saved_conductors_reject_conductor_outside_scene():
    mapping = SceneCapacitanceMap(accounting_scene())
    with pytest.raises(ValueError, match="unknown scene conductor 'neta#x9'"):
        mapping.solver_conductors(['neta', 'neta#x9'])


def test_policy_export_uses_shared_geometry_and_writes_explicit_map(tmp_path: Path):
    scene = accounting_scene()
    before = scene.SerializeToString(deterministic=True)
    with patch.object(FasterCapModelBuilder, 'generate', autospec=True, side_effect=lambda model: model):
        builder = PEX25DFasterCapModelBuilder(scene, FasterCapModelOptions()).build()
    mapping = SceneCapacitanceMap(scene)
    assert set(builder.clayers) == set(mapping.parts)
    # Charge groups retain a common physical surface for each electrical body.
    assert {builder.group_by_conductor[name] for name, part in mapping.parts.items()
            if part.body.name == 'netb'} == {'netb'}
    assert scene.SerializeToString(deterministic=True) == before
    from types import SimpleNamespace
    generator = SimpleNamespace(write_fastcap=lambda **kwargs: [str(tmp_path/'input.lst')],
                                conductor_names=lambda: list(mapping.parts), conductor_names_without_panels=list)
    with patch('kpex.fastercap.pex25d_exporter.build_fastercap_model', return_value=generator):
        paths = FasterCapSceneExporter().export(scene, output_dir_path=str(tmp_path), prefix='case')
    import json
    artifact = json.loads((tmp_path/'caseaccounting.json').read_text(encoding='utf-8'))
    assert str(tmp_path/'caseaccounting.json') in paths
    assert {row['solver_name'] for row in artifact['parts']} == set(mapping.parts)


def test_exporter_without_policy_capability_refuses_before_geometry():
    from types import SimpleNamespace
    scene = accounting_scene()
    with pytest.raises(ExportError, match='capacitance-accounting'):
        require_scene_capabilities(SimpleNamespace(), scene, 'old exporter')


@pytest.mark.parametrize('duplicate', [False, True])
def test_result_labels_cannot_silently_alias_unknown_charge_groups(duplicate: bool):
    mapping = SceneCapacitanceMap(accounting_scene())
    labels = list(mapping.parts)
    labels[-1] = labels[0] if duplicate else 'not-in-scene'
    with pytest.raises(ValueError, match='repeats|unknown'):
        mapping.netlist_aggregation(labels)


def test_direct_cli_persists_exact_replay_scene_and_keeps_geometry_location(tmp_path: Path):
    from types import SimpleNamespace
    from kpex.kpex_cli import KpexCLI
    from kpex.fastercap.fastercap_error import FasterCapError
    scene = accounting_scene()
    args = SimpleNamespace(output_dir_path=str(tmp_path), k_void=3.5, delaunay_amax=1.,
                           delaunay_b=.5, geometry_check=False)
    cli = KpexCLI()
    check_output = cli.solver_output_check(FasterCapError)
    deck = cli.build_fastcap_input(args, scene, check_output)
    scene_path, accounting = cli.write_physical_scene(scene, cli.fastcap_scene_path(args), check_output)
    assert Path(deck.list_file).is_file()
    assert all(Path(path).is_file() for path in deck.paths)
    directory = tmp_path/'FasterCap_Input_Files'
    assert Path(scene_path) == directory/'FasterCap_Input.pex25d.scene.pb'
    replay = pex25d.read(scene_path)
    assert replay == scene
    assert accounting.parts == SceneCapacitanceMap(replay).parts
    assert list((tmp_path/'Geometries').glob('*.stl'))
    assert not list((tmp_path/'Geometries').glob('FasterCap_Input_*'))
    assert not list(directory.glob('*.stl'))
    assert (directory/'FasterCap_Input_accounting.json').is_file()


def test_direct_cli_reports_export_failure_as_field_solver_error(tmp_path: Path):
    from types import SimpleNamespace
    from kpex.kpex_cli import KpexCLI
    from kpex.fastercap.fastercap_error import FasterCapError
    args = SimpleNamespace(output_dir_path=str(tmp_path), k_void=3.5, delaunay_amax=1.,
                           delaunay_b=.5, geometry_check=False)
    failure = ExportError('invalid physical scene')
    cli = KpexCLI()
    with patch.object(FasterCapSceneExporter, 'export_deck', side_effect=failure):
        with pytest.raises(FasterCapError, match='invalid physical scene') as caught:
            cli.build_fastcap_input(args, accounting_scene(), cli.solver_output_check(FasterCapError))
    assert caught.value.__cause__ is failure


def test_substrate_exclusion_keeps_coupling_to_routing_on_reference_net():
    scene = accounting_scene()
    scene.ground_plane.net = 'netb'
    mapping = SceneCapacitanceMap(scene)
    a = next(name for name, part in mapping.parts.items()
             if part.body.name == 'neta' and part.layer == 'met2')
    routing = next(name for name, part in mapping.parts.items()
                   if part.body.name == 'netb' and not part.is_reference and not part.regions)
    reference = mapping.reference_name
    # The reference slab and routing are at the same potential, but only the
    # slab contribution is excluded. A net-pair filter would wrongly drop both.
    matrix = graph_matrix(mapping.parts, {(a, routing): 5., (a, reference): 11.})
    result = aggregated_capacitance_matrix(matrix, mapping.netlist_aggregation(matrix.conductor_names))
    assert mutual(result, 'neta', 'netb') == 5.
    assert all(sum(row) == pytest.approx(0, abs=1e-14) for row in result.rows)



def test_deck_has_the_conductors_with_panels_as_its_files_name_them(tmp_path: Path):
    # Extraction collects the matrix against these: a conductor of the deck that the matrix lacks
    # would lose all its capacitances in the netlist, and a part without panels must not be required
    scene = buried_accounting_part_scene()
    mapping = SceneCapacitanceMap(scene)
    deck = FasterCapSceneExporter().export_deck(scene, output_dir_path=str(tmp_path), prefix='case')
    assert deck.list_file == str(tmp_path/'case.lst')
    # Independently of the generator: FasterCap labels a conductor by the N record of its files
    named = [line.split(maxsplit=2)[2] for path in deck.paths if path.endswith('.geo')
             for line in Path(path).read_text(encoding='utf-8').splitlines() if line.startswith('N ')]
    assert deck.conductor_ids == named
    buried = next(name for name, part in mapping.parts.items() if part.regions == {'interior'})
    assert set(deck.conductor_ids) == set(mapping.parts) - {buried}
    assert FasterCapSceneExporter().export(scene, output_dir_path=str(tmp_path/'again'), prefix='case') == \
        [path.replace(str(tmp_path), str(tmp_path/'again')) for path in deck.paths]


# The deck leaves out a part exactly where it has no surface, and declares it: a solver input of a part
# without panels would fail, and one without the panels of an exposed part would lose its capacitances.
# The middle part is buried on all six faces. Each variant exposes one face of it, or touches the
# boundary of the body at a corner or a vertex only, which is no face: beside a notch, or on a side
# sloping at 45°, flatter or steeper. An edge on that slope is a face. A ground plane of its own net
# covers it from below, unless a gap or a cutout under it opens a face. The ground plane, cut out
# under the whole geometry, needs the field beyond it.
@pytest.mark.parametrize('replacements, buried', [
    ((), {'A#x0'}),
    ((buried_interior('1 0.5 4 0.5 4 1.5 1 1.5'),), set()),
    ((('BOX CONDUCTOR A LAYER top LL 0 0 UR 4 2', 'BOX CONDUCTOR A LAYER top LL 0 0 UR 2.5 2'),), set()),
    ((('BOX CONDUCTOR A LAYER bottom LL 0 0 UR 4 2', 'BOX CONDUCTOR A LAYER bottom LL 0 0 UR 2.5 2'),), set()),
    (((BURIED_MIDDLE, 'BOX CONDUCTOR A LAYER middle LL 0 0 UR 4 1.5\nBOX CONDUCTOR A LAYER middle LL 0 0 UR 3 2'),),
     {'A#x0'}),
    ((buried_interior('1 0.5 4 0.5 2.5 1.5'),), {'A#x0'}),
    ((sloped_middle('0 0 4 0 2 2 0 2'), buried_interior('1 0.5 2.5 0.5 2.5 1.5 1 1.5')), {'A#x0'}),
    ((sloped_middle('0 0 4 0 4 1 0 2'), buried_interior('1 0.5 3 0.5 3 1.25 1 1.25')), {'A#x0'}),
    ((sloped_middle('0 0 4 0 3 2 0 2'), buried_interior('1 0.5 3.25 0.5 3.25 1.5 1 1.5')), {'A#x0'}),
    ((sloped_middle('0 0 4 0 2 2 0 2'), buried_interior('1 0.5 3.5 0.5 2.5 1.5 1 1.5')), set()),
    (interior_on_ground_plane_of_its_net(), {'A#x0'}),
    (interior_on_ground_plane_of_its_net() + WITHOUT_DOMAIN_OF_BURIED_PART, {'A#x0'}),
    (interior_on_ground_plane_of_its_net(cutout='4.5 0 5 0 5 1 4.5 1'), {'A#x0'}),
    (interior_on_ground_plane_of_its_net('0.001'), set()),
    (interior_on_ground_plane_of_its_net(cutout='1.5 0.8 2.5 0.8 2.5 1.2 1.5 1.2'), set()),
    (GROUND_CUTOUT_UNDER_BURIED_PART + WITHOUT_DOMAIN_OF_BURIED_PART, {'A#x0'}),
], ids=['buried', 'side', 'top', 'bottom', 'corner-at-notch', 'vertex-on-side', 'corner-on-slope',
        'corner-on-flat-slope', 'corner-on-steep-slope', 'edge-on-slope', 'on-ground-plane-of-its-net',
        'on-ground-plane-of-its-net-without-domain', 'on-ground-plane-of-its-net-cut-out-elsewhere',
        'above-ground-plane-of-its-net', 'on-ground-plane-of-its-net-cut-out-below',
        'ground-cutout-without-domain'])
def test_deck_declares_exactly_the_parts_without_surface(tmp_path: Path,
                                                         replacements: Tuple[Tuple[str, str], ...],
                                                         buried: Set[str]):
    scene = buried_accounting_part_scene(*replacements)
    mapping = SceneCapacitanceMap(scene)
    deck = FasterCapSceneExporter().export_deck(scene, output_dir_path=str(tmp_path), prefix='case')
    assert set(mapping.parts) - set(deck.conductor_ids) == buried
    assert set(deck.conductor_ids) <= set(mapping.parts)
    assert deck.conductor_ids_without_panels == sorted(buried)


def test_result_aggregation_accepts_fully_buried_accounting_part_without_panels():
    scene = buried_accounting_part_scene()
    mapping = SceneCapacitanceMap(scene)
    generator = PEX25DFasterCapModelBuilder(scene, FasterCapModelOptions()).build()
    exported = sorted({key.net_name for key, triangles in generator.cond_data.items() if triangles})
    buried = next(name for name, part in mapping.parts.items() if part.regions == {'interior'})
    exterior = next(name for name, part in mapping.parts.items() if part.regions == {'exterior'})
    # The middle patch is surrounded by A on all six faces. Its charge group
    # legitimately has no external panels and therefore no solver matrix axis.
    assert set(exported) == set(mapping.parts) - {buried}
    reference = mapping.reference_name
    matrix = graph_matrix(exported, {('A', exterior): 3., ('A', reference): 5.,
                                     (exterior, reference): 7.})
    for name, infinity in (('A', 1.5), (exterior, .5), (reference, 2.5)):
        index = exported.index(name)
        matrix[index][index] += infinity
    result = aggregated_capacitance_matrix(matrix, mapping.netlist_aggregation(exported))
    assert result.conductor_names == ['A', 'REF']
    assert mutual(result, 'A', 'REF') == 12.
    assert [sum(row) for row in result.rows] == pytest.approx([2., 2.5], abs=1e-14)
