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

from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re
from typing import Callable, Optional, Tuple, Union

from google.protobuf.json_format import MessageToJson
import pytest

from kpex.pcb_stackup import (StackConflictPolicy, available_board_stackups, bare_board_file, board_grid_coordinate,
                              load_board_stackup, with_board_job)
from kpex.pex25d.reader import read_pex25d_text
from kpex.pex25d.resolver import resolve
from kpex.pex25d.writer import write_pex25d_text
from kpex.tech_info import TechDefError, TechInfo
from kpex.util.protobuf_json import parse_protobuf_json
from kpex_protobuf.kpex.gerber.coupon_import_pb2 import GerberCouponSettings
from kpex_protobuf.kpex.pex25d.pex25d_domain_pb2 import DomainBox
from kpex_protobuf.kpex.pex25d.pex25d_file_pb2 import ShapeRecord
from kpex_protobuf.kpex.pex25d.pex25d_ground_pb2 import ElectricalReference
from kpex_protobuf.kpex.pex25d.pex25d_units_pb2 import Units
from kpex_protobuf.kpex.tech.process_stack_pb2 import BoardStackup
from kpex_protobuf.kpex.tech.tech_catalog_pb2 import BoardJobStackup
from kpex_protobuf.kpex.tech.tech_pb2 import Technology


TWO_LAYER = 'jlcpcb-2layer-1.6mm'
FOUR_LAYER = 'JLC04161H-7628'


def test_packaged_presets_retain_distinct_sources_and_both_coating_faces():
    assert {TWO_LAYER, FOUR_LAYER} <= set(available_board_stackups())
    design = load_board_stackup(TWO_LAYER, 'd887')
    stack = design.process_stack.board_stackup
    assert [(l.name, l.z_um.value, l.thickness_um.value) for l in stack.layers] == [
        ('B.Cu', 0, 35), ('Core', 35, 1510), ('F.Cu', 1545, 35)]
    for preset in (TWO_LAYER, FOUR_LAYER):
        model = load_board_stackup(preset, 'd887').process_stack.board_stackup.material_scenarios[0]
        assert {k.value for k in model.relative_permittivity.values()} == {4.5}
        for mask in (model.top_mask, model.bottom_mask):
            assert (mask.over_copper_um.value, mask.over_laminate_um.value, mask.relative_permittivity.value) == (
                10, 10, 3.8)
            assert list(mask.relative_permittivity.source_ids) == ['d887-design']
    fab = load_board_stackup(FOUR_LAYER, 'fabrication')
    model = fab.process_stack.board_stackup.material_scenarios[0]
    for mask in (model.bottom_mask, model.top_mask):
        assert (mask.over_copper_um.value, mask.over_laminate_um.value, mask.relative_permittivity.value) == (
            15.24, 30.48, 3.8)
        assert list(mask.relative_permittivity.source_ids) == ['jlc-impedance']
    with pytest.raises(TechDefError, match='available: d887'):
        load_board_stackup(TWO_LAYER, 'fabrication')


@pytest.mark.parametrize('no_scenario', [None, ''])
def test_material_scenario_defaults_to_the_only_one_of_the_stack(no_scenario: Optional[str]):
    # One scenario is the default, of two there is none: either would change the permittivities
    assert load_board_stackup(TWO_LAYER, no_scenario) == load_board_stackup(TWO_LAYER, 'd887')
    with pytest.raises(TechDefError, match=f'Board stack {FOUR_LAYER} has several material scenarios, '
                                           f'select one: d887, fabrication'):
        load_board_stackup(FOUR_LAYER, no_scenario)


def test_conflicting_job_needs_a_decision_and_moves_layers_above_the_changed_ply(tmp_path: Path):
    _, job = conflicting_permittivity(tmp_path)
    with pytest.raises(TechDefError, match=r'TopPrepreg relative_permittivity: job 4.2, preset 4.4'):
        load_board_stackup(FOUR_LAYER, 'fabrication', job=job)
    for policy, top_z, prepreg, source in (
            (StackConflictPolicy.PREFER_JOB, 1556.2, 4.2, 'order'),
            (StackConflictPolicy.PREFER_PRESET, 1551.2, 4.4, 'jlc-impedance')):
        selected = load_board_stackup(FOUR_LAYER, 'fabrication', job=job, conflicts=policy)
        stack = selected.process_stack.board_stackup
        assert stack.layers[-1].z_um.value == top_z
        assert source in stack.layers[-1].z_um.source_ids
        value = stack.material_scenarios[0].relative_permittivity['TopPrepreg']
        assert value.value == prepreg and list(value.source_ids) == [source]
        decisions = [a for a in selected.provenance.assumptions if a.id.startswith('job-')]
        assert len(decisions) == 2 and all(policy.value in a.reason for a in decisions)
        assert all(list(a.source_ids) == ['jlc-impedance', 'order'] for a in decisions)
    job.layers[0].thickness_um = float('nan')
    with pytest.raises(TechDefError, match='Invalid job value'):
        load_board_stackup(FOUR_LAYER, 'fabrication', job=job, conflicts=StackConflictPolicy.PREFER_PRESET)


def registered_job() -> BoardJobStackup:
    job = BoardJobStackup()
    job.source.id, job.source.uri = 'order', 'urn:example:order:1'
    job.source.revision, job.source.description = '1', 'Test order'
    return job


def conflicting_permittivity(tmp_path: Path) -> Tuple[str, BoardJobStackup]:
    job = registered_job()
    job.layers.add(name='TopPrepreg', thickness_um=215.4, relative_permittivity=4.2)
    return FOUR_LAYER, job


def conflicting_finished_thickness(tmp_path: Path) -> Tuple[str, Path]:
    path = tmp_path / 'order.gbrjob'
    path.write_text(json.dumps({'GeneralSpecs': {'BoardThickness': 0.8}}), encoding='utf-8')
    return TWO_LAYER, path


# NOTE: the message of either conflict asked for prefer-job or prefer-preset, which the settings of pex25d import
#       reject: they take the names of the protobuf enum, as the Python API the members of StackConflictPolicy
@pytest.mark.parametrize('conflict', [conflicting_permittivity, conflicting_finished_thickness])
def test_conflict_asks_for_the_policies_by_the_names_of_the_settings(
        tmp_path: Path, conflict: Callable[[Path], Tuple[str, Union[Path, BoardJobStackup]]]):
    preset, job = conflict(tmp_path)
    scenario = 'fabrication' if preset == FOUR_LAYER else 'd887'
    with pytest.raises(TechDefError) as error:
        load_board_stackup(preset, scenario, job=job)
    names = re.search(r'select (?:the stack conflict policy )?(\S+) or (\S+) explicitly', str(error.value)).groups()
    for name in names:
        settings = parse_protobuf_json(json.dumps({'stack_conflicts': name}), GerberCouponSettings())
        assert settings.stack_conflicts == GerberCouponSettings.ConflictPolicy.Value(name)
    assert names == (StackConflictPolicy.PREFER_JOB.name, StackConflictPolicy.PREFER_PRESET.name)


def test_external_stack_rejects_duplicate_material_thickness_aliases(tmp_path: Path):
    # Two spellings would otherwise make the nominal thickness depend on
    # the order the fields appear in the external file.
    dataset = load_board_stackup(TWO_LAYER, 'd887')
    source = json.loads(MessageToJson(dataset))
    stack = source['processStack']['boardStackup']
    stack['nominal_finished_thickness_um'] = dict(stack['nominalFinishedThicknessUm'], value=1400)
    path = tmp_path / 'duplicate.pb.json'
    path.write_text(json.dumps(source), encoding='utf-8')
    with pytest.raises(TechDefError, match='Cannot read board stack'):
        load_board_stackup(path, 'd887')


def test_external_stack_rejects_anonymous_material_values_bad_elevations_and_ic_selection(tmp_path: Path):
    dataset = load_board_stackup(TWO_LAYER, 'd887')
    path = tmp_path / 'custom-stack.pb.json'
    path.write_text(MessageToJson(dataset), encoding='utf-8')
    assert load_board_stackup(path, 'd887') == dataset
    stack = dataset.process_stack.board_stackup
    stack.layers[1].z_um.value = 34.99
    path.write_text(MessageToJson(dataset), encoding='utf-8')
    with pytest.raises(TechDefError, match='preceding layer'):
        load_board_stackup(path, 'd887')
    stack.layers[1].z_um.value = 35
    stack.material_scenarios[0].relative_permittivity['Core'].source_ids[:] = ['unknown']
    path.write_text(MessageToJson(dataset), encoding='utf-8')
    with pytest.raises(TechDefError, match='source IDs'):
        load_board_stackup(path, 'd887')
    with pytest.raises(TechDefError, match='standalone'):
        TechInfo.validate_tech_def(Technology(process_stack=dataset.process_stack), 'board')


@pytest.mark.parametrize('missing, message', [
    ('process_stack', 'standalone board process-stack dataset'),
    ('description', 'Board stack needs a description'),
])
def test_job_reconciliation_revalidates_the_selected_dataset(missing: str, message: str):
    selection = load_board_stackup(TWO_LAYER, 'd887')
    selection.ClearField(missing)
    with pytest.raises(TechDefError, match=message):
        with_board_job(selection, registered_job())


@pytest.mark.parametrize('change, message', [
    (lambda s: s.ClearField('material_scenarios'), 'physical layers and material scenarios'),
    (lambda s: setattr(s.layers[-1], 'name', 'B.Cu'), "duplicate layer name 'B.Cu'"),
    (lambda s: setattr(s.layers[0].z_um, 'value', float('nan')), 'B.Cu z_um needs a finite value'),
    (lambda s: setattr(s.layers[-1].thickness_um, 'value', 0), 'Invalid F.Cu thickness_um'),
    (lambda s: s.layers[1].material_source_ids.append('jlc-impedance'), 'BottomPrepreg material needs distinct'),
    (lambda s: setattr(s.layers[1], 'dielectric_material', ' '), 'BottomPrepreg needs a copper or dielectric'),
    (lambda s: s.layers.pop(), 'outer copper on both faces'),
    # Only inner foils get a clearance slab, whose name must stay distinct from physical layers.
    (lambda s: setattr(s.layers[0].copper, 'clearance_dielectric_layer', 'Core'), 'B.Cu needs air outside'),
    (lambda s: s.layers[2].copper.ClearField('clearance_dielectric_layer'), 'named inner clearance dielectric'),
    (lambda s: setattr(s.layers[-1], 'name', 'In2.Cu.clearance'), 'In2.Cu.clearance is already a layer name'),
    (lambda s: s.material_scenarios[0].relative_permittivity.pop('Core'), 'permittivity for each dielectric'),
    (lambda s: setattr(s.material_scenarios[0].relative_permittivity['Core'], 'value', 0.999),
     'Invalid Core relative_permittivity'),
])
def test_external_stack_rejects_invalid_plies_and_materials(
        tmp_path: Path, change: Callable[[BoardStackup], object], message: str):
    dataset = load_board_stackup(FOUR_LAYER, 'fabrication')
    change(dataset.process_stack.board_stackup)
    path = tmp_path / 'stack.pb.json'
    path.write_text(MessageToJson(dataset), encoding='utf-8')
    with pytest.raises(TechDefError, match=re.escape(message)):
        load_board_stackup(path, 'fabrication')


def test_job_and_coupon_require_one_selected_material_scenario():
    dataset = load_board_stackup(FOUR_LAYER, 'fabrication')
    stack = dataset.process_stack.board_stackup
    other = load_board_stackup(FOUR_LAYER, 'd887')
    stack.material_scenarios.add().CopyFrom(other.process_stack.board_stackup.material_scenarios[0])
    with pytest.raises(TechDefError, match='Choose one material scenario before applying a board job'):
        with_board_job(dataset, registered_job())
    with pytest.raises(TechDefError, match='Choose one material scenario before building a coupon'):
        bare_board_file(dataset, Units(), DomainBox(), ElectricalReference())


def test_board_grid_coordinates_fit_signed_64_bits_exactly():
    grid = Fraction(1, 10)
    for boundary in (-2**63, 2**63 - 1):
        assert board_grid_coordinate(boundary * grid, grid) == boundary
    for outside in (-2**63 - 1, 2**63):
        with pytest.raises(TechDefError, match='cannot be represented'):
            board_grid_coordinate(outside * grid, grid)
    for invalid in (Fraction(0), -grid):
        with pytest.raises(TechDefError, match='grid must be positive'):
            board_grid_coordinate(Fraction(1), invalid)


def test_four_layer_preset_to_resolved_maskless_coupon():
    dataset = load_board_stackup(FOUR_LAYER, 'fabrication')
    # 100 nm grid keeps the .2/.4 µm faces exact and exercises length conversion.
    units = Units(length=Units.LENGTH_UNIT_NM, grid_numerator=100, grid_denominator=1)
    domain = DomainBox()
    domain.box.lower_left.z = -2000
    domain.box.upper_right.x, domain.box.upper_right.y, domain.box.upper_right.z = 10000, 20000, 20000
    ref = ElectricalReference(net='GND', exterior=ElectricalReference.OPEN)
    file = bare_board_file(dataset, units, domain, ref)
    for body, net, layer, left, right in [('trace', 'SIG', 'F.Cu', 4500, 5500),
                                          ('return', 'GND', 'In1.Cu', 1500, 8500)]:
        file.conductors.add(name=body, net=net)
        shape = file.shapes.add(kind=ShapeRecord.SHAPE_KIND_BOX, conductor=body, layer=layer)
        shape.box.lower_left.x, shape.box.lower_left.y = left, 1000
        shape.box.upper_right.x, shape.box.upper_right.y = right, 19000
        file.terminals.add(name=net, layer=layer, conductor=body, region=shape.box)
    scene = resolve(read_pex25d_text(write_pex25d_text(file)), strict=True)
    assert scene.units == units and scene.electrical_reference == ref
    assert not scene.HasField('ground_plane') and scene.background.permittivity == 1
    assert {c.name: (c.net, c.terminals[0].name) for c in scene.conductors} == {
        'return': ('GND', 'GND'), 'trace': ('SIG', 'SIG')}
    assert {l.name: (l.zlow, l.zhigh) for l in scene.layers} == {
        'B.Cu': (0, 350), 'In2.Cu': (2454, 2606), 'In1.Cu': (13256, 13408), 'F.Cu': (15512, 15862)}
    assert {d.name: (d.zlow, d.zhigh, d.permittivity) for d in scene.dielectrics} == {
        'BottomPrepreg': (350, 2454, 4.4), 'In2.Cu.clearance': (2454, 2606, 4.4),
        'Core': (2606, 13256, 4.6), 'In1.Cu.clearance': (13256, 13408, 4.4),
        'TopPrepreg': (13408, 15512, 4.4)}
    assert ('solder_mask', 'intentionally omitted on both faces') in [(m.key, m.value) for m in scene.metadata]
    # The physical material window may end exactly at either outer foil.
    domain.box.lower_left.z, domain.box.upper_right.z = 0, 15862
    assert bare_board_file(dataset, units, domain, ref).domain_box == domain
    for low, high, clipped_foil in [(1, 15862, 'B.Cu'), (0, 15861, 'F.Cu')]:
        domain.box.lower_left.z, domain.box.upper_right.z = low, high
        with pytest.raises(TechDefError, match=clipped_foil):
            bare_board_file(dataset, units, domain, ref)
    domain.box.lower_left.z, domain.box.upper_right.z = -1, 20000
    units.grid_numerator = 1000
    with pytest.raises(TechDefError, match='cannot be represented'):
        bare_board_file(dataset, units, domain, ref)
    units.grid_denominator = 0
    with pytest.raises(TechDefError, match='grid 1000/0 is not positive'):
        bare_board_file(dataset, units, domain, ref)


def test_gerber_job_maps_physical_order_and_retains_source_even_with_missing_dk(tmp_path: Path):
    # KiCad permits local copper names. One generic mask thickness says nothing
    # about the separate field and over-trace thicknesses.
    path = tmp_path / 'coupon-job.gbrjob'
    rows = [
        {'Type': 'SolderMask', 'Thickness': 0.012},
        {'Type': 'Copper', 'Name': 'Composant', 'Thickness': 0.035},
        {'Type': 'Dielectric', 'Material': 'fr4', 'Thickness': 0.2},
        {'Type': 'Copper', 'Name': 'Inner2', 'Thickness': 0.0152},
        {'Type': 'Dielectric', 'Thickness': 1.065, 'DielectricConstant': 4.6},
        {'Type': 'Copper', 'Name': 'Inner3', 'Thickness': 0.0152},
        {'Type': 'Dielectric', 'Thickness': 0.2104},
        {'Type': 'Copper', 'Name': 'Cuivre', 'Thickness': 0.035},
        {'Type': 'SolderMask', 'DielectricConstant': 3.8},
    ]
    doc = {'GeneralSpecs': {'LayerNumber': 4}, 'MaterialStackup': rows}
    path.write_text(json.dumps(doc), encoding='utf-8')
    with pytest.raises(TechDefError, match='TopPrepreg thickness_um: job 200, preset 210.4'):
        load_board_stackup(FOUR_LAYER, 'fabrication', job=path)
    selected = load_board_stackup(FOUR_LAYER, 'fabrication', job=path, conflicts=StackConflictPolicy.PREFER_JOB)
    source = selected.provenance.sources[-1]
    assert (source.uri, source.sha256) == (path.as_uri(), hashlib.sha256(path.read_bytes()).hexdigest())
    stack = selected.process_stack.board_stackup
    assert stack.layers[-1].z_um.value == 1540.8
    # The job confirms the material despite the different capitalization. Its permittivity is still unspecified.
    assert stack.layers[-2].dielectric_material == 'FR4'
    assert list(stack.layers[-2].material_source_ids) == ['jlc-impedance', 'gerber-job']
    model = stack.material_scenarios[0]
    assert model.top_mask.base_thickness_um.value == 12
    assert model.top_mask.over_copper_um.value == 15.24
    assert list(model.relative_permittivity['TopPrepreg'].source_ids) == ['jlc-impedance']
    assert list(model.relative_permittivity['Core'].source_ids) == ['jlc-impedance', 'gerber-job']
    assert any('base foil' in a.description for a in selected.provenance.assumptions)

    rows[2]['Material'] = 'PTFE'
    path.write_text(json.dumps(doc), encoding='utf-8')
    with pytest.raises(TechDefError, match='supply the permittivity'):
        load_board_stackup(FOUR_LAYER, 'fabrication', job=path, conflicts=StackConflictPolicy.PREFER_JOB)
    rows.pop(2)
    path.write_text(json.dumps(doc), encoding='utf-8')
    with pytest.raises(TechDefError, match='conflicts with dielectric TopPrepreg'):
        load_board_stackup(FOUR_LAYER, 'fabrication', job=path)


def test_gerber_job_material_conflict_keeps_material_and_permittivity_together():
    selection = load_board_stackup(TWO_LAYER, 'd887')
    job = (b'{"MaterialStackup":[{"Type":"Copper"},{"Type":"Dielectric","Material":"PTFE",'
           b'"DielectricConstant":2.1},{"Type":"Copper"}]}')
    uri = 'urn:test:material'
    difference = 'Core material: job PTFE, preset FR4'
    with pytest.raises(TechDefError, match=difference):
        with_board_job(selection, job, job_uri=uri)
    for policy, material, value, source in (
            (StackConflictPolicy.PREFER_PRESET, 'FR4', 4.5, 'd887-design'),
            (StackConflictPolicy.PREFER_JOB, 'PTFE', 2.1, 'gerber-job')):
        selected = with_board_job(selection, job, job_uri=uri, conflicts=policy)
        stack = selected.process_stack.board_stackup
        core = stack.layers[1]
        permittivity = stack.material_scenarios[0].relative_permittivity['Core']
        assert (core.dielectric_material, permittivity.value) == (material, value)
        assert list(core.material_source_ids) == list(permittivity.source_ids) == [source]
        decisions = [a for a in selected.provenance.assumptions if 'gerber-job' in a.source_ids]
        assert {a.description for a in decisions} == {difference, 'Core relative_permittivity: job 2.1, preset 4.5'}
        assert all(policy.value in a.reason and list(a.source_ids) == ['d887-design', 'gerber-job']
                   for a in decisions)


@pytest.mark.parametrize('change, message', [
    (lambda j: setattr(j.source, 'id', 'd887-design'), 'collides with preset provenance'),
    (lambda j: setattr(j, 'finished_thickness_um', 0), 'Invalid job finished board thickness'),
    (lambda j: j.layers.add(name='In1.Cu', thickness_um=18), "Job layer 'In1.Cu' is absent"),
    (lambda j: j.layers.add(name='F.Cu', dielectric_material='FR4'), 'Invalid job dielectric material for F.Cu'),
    (lambda j: j.layers.add(name='F.Cu', relative_permittivity=4), 'dielectric constant for copper F.Cu'),
    (lambda j: j.layers.add(name='F.Cu', thickness_um=35, base_foil_thickness_um=18),
     'ambiguous base foil thickness for F.Cu'),
])
def test_prefer_preset_still_rejects_invalid_registered_measurements(
        change: Callable[[BoardJobStackup], object], message: str):
    # Registered jobs bypass the Gerber Job parser. Conflict preferences apply only to valid measurements.
    job = registered_job()
    change(job)
    with pytest.raises(TechDefError, match=re.escape(message)):
        load_board_stackup(TWO_LAYER, 'd887', job=job, conflicts=StackConflictPolicy.PREFER_PRESET)


def test_base_foil_thickness_requires_a_decision_about_plating():
    job = registered_job()
    job.layers.add(name='F.Cu', base_foil_thickness_um=18)
    with pytest.raises(TechDefError, match='F.Cu thickness_um: job 18, preset 35'):
        load_board_stackup(TWO_LAYER, 'd887', job=job)
    chosen = load_board_stackup(TWO_LAYER, 'd887', job=job, conflicts=StackConflictPolicy.PREFER_JOB)
    foil = chosen.process_stack.board_stackup.layers[-1].thickness_um
    assert foil.value == 18 and list(foil.source_ids) == ['order']
    assert any('excluding any added plating' in item.reason for item in chosen.provenance.assumptions)


def test_mask_measurement_needs_a_coating_model():
    selection = load_board_stackup(TWO_LAYER, 'd887')
    selection.process_stack.board_stackup.material_scenarios[0].ClearField('top_mask')
    job = registered_job()
    job.top_mask.SetInParent()
    bare = with_board_job(selection, job)
    assert not bare.process_stack.board_stackup.material_scenarios[0].HasField('top_mask')
    job.top_mask.thickness_um = 12
    with pytest.raises(TechDefError, match='Supply coating data for top_mask'):
        with_board_job(selection, job, conflicts=StackConflictPolicy.PREFER_JOB)


def test_finished_thickness_alone_cannot_rescale_nominal_plies(tmp_path: Path):
    path = tmp_path / 'order.gbrjob'
    for mm in (0.8, 1.6002):
        path.write_text(json.dumps({'GeneralSpecs': {'BoardThickness': mm}}), encoding='utf-8')
        with pytest.raises(TechDefError, match='Finished thickness'):
            load_board_stackup(TWO_LAYER, 'd887', job=path)
        with pytest.raises(TechDefError, match='PREFER_JOB requires a matching stack with every ply thickness'):
            load_board_stackup(TWO_LAYER, 'd887', job=path, conflicts=StackConflictPolicy.PREFER_JOB)
        selected = load_board_stackup(TWO_LAYER, 'd887', job=path, conflicts=StackConflictPolicy.PREFER_PRESET)
        stack = selected.process_stack.board_stackup
        assert stack.nominal_finished_thickness_um.value == 1600
        assert stack.job_finished_thickness_um.value == mm * 1000
        assert stack.layers[1].thickness_um.value == 1510 and stack.layers[2].z_um.value == 1545
        assert selected.provenance.assumptions[-1].id == 'job-finished-thickness'
    # A complete order supplies its own thicknesses, without synthesizing plies
    # to force their sum to the separately specified finished-board thickness.
    doc = {'GeneralSpecs': {'BoardThickness': 0.8}, 'MaterialStackup': [
        {'Type': 'Copper', 'Thickness': 0.035}, {'Type': 'Dielectric', 'Thickness': 0.715},
        {'Type': 'Copper', 'Thickness': 0.035}]}
    path.write_text(json.dumps(doc), encoding='utf-8')
    complete = load_board_stackup(TWO_LAYER, 'd887', job=path, conflicts=StackConflictPolicy.PREFER_JOB)
    assert complete.process_stack.board_stackup.layers[2].z_um.value == 750
    path.write_text('{"GeneralSpecs":{"BoardThickness":1.6}}', encoding='utf-8')
    matched = load_board_stackup(TWO_LAYER, 'd887', job=path).process_stack.board_stackup
    assert matched.job_finished_thickness_um.value == matched.nominal_finished_thickness_um.value == 1600
    assert list(matched.job_finished_thickness_um.source_ids) == ['gerber-job']
    path.write_text('{"GeneralSpecs":{"LayerNumber":2}}', encoding='utf-8')
    missing = load_board_stackup(TWO_LAYER, 'd887', job=path).process_stack.board_stackup
    assert not missing.HasField('job_finished_thickness_um')


def test_job_mask_measurement_does_not_override_a_conflicting_base_or_the_profile(tmp_path: Path):
    # A Gerber Job thickness has no over-copper or over-laminate qualification.
    # Compare like quantities and keep the model dimensions independent.
    dataset = load_board_stackup(FOUR_LAYER, 'fabrication')
    top = dataset.process_stack.board_stackup.material_scenarios[0].top_mask
    top.base_thickness_um.value = 20
    top.base_thickness_um.source_ids.append('jlc-impedance')
    path = tmp_path / 'physical.pb.json'
    path.write_text(MessageToJson(dataset), encoding='utf-8')
    job = registered_job()
    job.top_mask.thickness_um = 12
    with pytest.raises(TechDefError, match='top_mask base_thickness_um: job 12, preset 20'):
        load_board_stackup(path, 'fabrication', job=job)
    for policy, value, source in ((StackConflictPolicy.PREFER_PRESET, 20, 'jlc-impedance'),
                                  (StackConflictPolicy.PREFER_JOB, 12, 'order')):
        selection = load_board_stackup(path, 'fabrication', job=job, conflicts=policy)
        mask = selection.process_stack.board_stackup.material_scenarios[0].top_mask
        assert mask.base_thickness_um.value == value
        assert list(mask.base_thickness_um.source_ids) == [source]
        assert (mask.over_copper_um.value, mask.over_laminate_um.value) == (15.24, 30.48)
        assert any(policy.value in a.reason and 'top_mask base_thickness_um' in a.description
                   for a in selection.provenance.assumptions)


def test_only_job_bytes_need_a_separate_source_uri(tmp_path: Path):
    selection = load_board_stackup(TWO_LAYER, 'd887')
    uri = 'urn:example:order:1'
    with pytest.raises(TechDefError, match='Gerber job bytes need a source URI'):
        with_board_job(selection, b'{}')
    with pytest.raises(TechDefError, match='A separate job URI applies only to Gerber job bytes'):
        load_board_stackup(TWO_LAYER, 'd887', job_uri=uri)
    with pytest.raises(TechDefError, match='A separate job URI applies only to Gerber job bytes'):
        with_board_job(selection, registered_job(), job_uri=uri)
    with pytest.raises(TechDefError, match='Cannot read Gerber job .*missing.gbrjob') as raised:
        with_board_job(selection, tmp_path / 'missing.gbrjob')
    assert isinstance(raised.value.__cause__, FileNotFoundError)


def test_reusing_selected_stack_after_failed_and_successful_jobs():
    selection = load_board_stackup(TWO_LAYER, 'd887')
    first = selection.SerializeToString(deterministic=True)
    conflicting = b'{"GeneralSpecs":{"BoardThickness":0.8}}'
    with pytest.raises(TechDefError, match='Finished thickness'):
        with_board_job(selection, conflicting, job_uri='urn:example:order:1')
    matching = b'{"GeneralSpecs":{"BoardThickness":1.6}}'
    merged = with_board_job(selection, matching, job_uri='urn:example:order:2')
    assert merged.provenance.sources[-1].uri == 'urn:example:order:2'
    assert merged.process_stack.board_stackup.job_finished_thickness_um.value == 1600
    assert selection.SerializeToString(deterministic=True) == first


def test_internal_foil_requires_dielectric_separation_from_both_neighbours(tmp_path: Path):
    # Stacked copper plies with no insulating gap would touch over their entire
    # common area. The Gerber importer connects different foils only at plating.
    dataset = load_board_stackup(FOUR_LAYER, 'fabrication')
    stack = dataset.process_stack.board_stackup
    del stack.layers[1]
    del stack.material_scenarios[0].relative_permittivity['BottomPrepreg']
    stack.layers[1].copper.clearance_dielectric_layer = 'Core'
    for layer, bottom in zip(stack.layers, (0, 35, 50.2, 1115.2, 1130.4, 1340.8), strict=True):
        layer.z_um.value = bottom
    path = tmp_path / 'touching.pb.json'
    path.write_text(MessageToJson(dataset), encoding='utf-8')
    with pytest.raises(TechDefError, match='B.Cu and In2.Cu'):
        load_board_stackup(path, 'fabrication')

    # Successive dielectric plies are legitimate. Split the core without
    # changing either conductor height to verify that distinction.
    dataset = load_board_stackup(TWO_LAYER, 'd887')
    stack = dataset.process_stack.board_stackup
    stack.layers[1].thickness_um.value = 755
    stack.layers.insert(2, stack.layers[1])
    stack.layers[2].name, stack.layers[2].z_um.value = 'Bond', 790
    epsilon = stack.material_scenarios[0].relative_permittivity
    epsilon['Bond'].CopyFrom(epsilon['Core'])
    path.write_text(MessageToJson(dataset), encoding='utf-8')
    assert load_board_stackup(path, 'd887') == dataset


def test_external_permittivity_distinguishes_boolean_from_unity(tmp_path: Path):
    doc = json.loads(MessageToJson(load_board_stackup(TWO_LAYER, 'd887')))
    core = doc['processStack']['boardStackup']['materialScenarios'][0]['relativePermittivity']['Core']
    path = tmp_path / 'board.pb.json'
    core['value'] = 1
    path.write_text(json.dumps(doc), encoding='utf-8')
    stack = load_board_stackup(path, 'd887').process_stack.board_stackup
    assert stack.material_scenarios[0].relative_permittivity['Core'].value == 1
    core['value'] = True
    path.write_text(json.dumps(doc), encoding='utf-8')
    with pytest.raises(TechDefError, match='Cannot read board stack'):
        load_board_stackup(path, 'd887')


def test_elevation_sources_change_only_when_face_moves():
    selection = load_board_stackup(TWO_LAYER, 'd887')
    selection.provenance.sources.add(id='metrology', revision='1', uri='urn:test:metrology',
                                     description='Measured top copper elevation')
    top = selection.process_stack.board_stackup.layers[-1]
    top.z_um.source_ids[:] = ['metrology']
    unchanged = with_board_job(selection, b'{"GeneralSpecs":{"LayerNumber":2}}', job_uri='urn:test:count')
    assert unchanged.process_stack.board_stackup.layers[-1].z_um == top.z_um
    job = BoardJobStackup()
    job.source.id, job.source.uri = 'order', 'urn:test:order'
    job.source.revision, job.source.description = '1', 'Measured ply'
    job.layers.add(name='Core', thickness_um=1511)
    moved = with_board_job(selection, job, conflicts=StackConflictPolicy.PREFER_JOB)
    face = moved.process_stack.board_stackup.layers[-1].z_um
    assert face.value == 1546 and set(face.source_ids) == {'d887-design', 'order'}


def test_small_job_difference_visible_in_rejection_and_decisions():
    job = (b'{"MaterialStackup":[{"Type":"Copper"},{"Type":"Dielectric","Thickness":1.510001},'
           b'{"Type":"Copper"}]}')
    selection = load_board_stackup(TWO_LAYER, 'd887')
    expected = 'Core thickness_um: job 1510.001, preset 1510'
    with pytest.raises(TechDefError) as err:
        with_board_job(selection, job, job_uri='urn:test:thickness')
    assert expected in str(err.value)
    for policy in (StackConflictPolicy.PREFER_PRESET, StackConflictPolicy.PREFER_JOB):
        dataset = with_board_job(selection, job, job_uri='urn:test:thickness', conflicts=policy)
        assert dataset.provenance.assumptions[-1].description == expected


def test_free_text_ply_names_do_not_change_physical_registration():
    # Core is a valid local label even for the outer prepreg rows. Only the
    # physical position and Type pair the row with the selected ply.
    rows = [{'Type': 'Copper'} if i % 2 == 0 else {'Type': 'Dielectric', 'Name': 'Core'}
            for i in range(7)]
    selected = load_board_stackup(FOUR_LAYER, 'fabrication')
    result = with_board_job(selected, json.dumps({'MaterialStackup': rows}).encode('utf-8'),
                            job_uri='urn:test:labels')
    assert result.process_stack.board_stackup == selected.process_stack.board_stackup
