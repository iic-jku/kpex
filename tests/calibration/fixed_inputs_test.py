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

"""Known input coefficients are distinct from coefficients constrained by a pattern."""

from copy import deepcopy
from pathlib import Path
from typing import Dict, Any

from google.protobuf.json_format import MessageToDict
import pytest

from kpex.calibration.artifacts import read_message, write_message
from kpex.calibration.prepare import prepare_calibration
from kpex.calibration.prepared_input import read_preparation
from kpex.calibration.validation import CalibrationError
from kpex.tech_info import TechInfo
from kpex_protobuf.kpex.calibration.preparation_pb2 import CalibrationManifest
from tests.common.calibration import read_pattern_data
from tests.common.calibration_fringe import fringe_patterns


@pytest.fixture
def fixed_data() -> Dict[str, Any]:
    data = MessageToDict(fringe_patterns(), preserving_proto_field_name=True)
    data['domain_margin_um'] = '2'
    data['patterns'] = [data['patterns'][0]]
    return data


@pytest.mark.parametrize('width,receiver', [('2', '4'), ('4', '2')])
@pytest.mark.parametrize('offset,accepted', [
    ('-6.001', False), ('-6', False), ('-5.999', True), ('-3', True),
    ('-0.001', True), ('0', False), ('0.001', False),
])
def test_fitted_overlap_requires_positive_geometric_overlap(
        tmp_path: Path, fixed_data: Dict[str, Any], targeted_technology: TechInfo,
        width: str, receiver: str, offset: str, accepted: bool):
    data = fixed_data
    # Convert the known row into a fitted target for this independent experiment.
    data['targets'] = data.pop('fixed_inputs')
    pattern = data['patterns'][0]
    pattern['target_ids'] = pattern.pop('fixed_input_ids')
    pattern['width_um'] = width
    pattern['directional_fringe'].update(receiver_width_um=receiver, lateral_offset_um=offset)
    if accepted:
        prepared = prepare_calibration(targeted_technology, read_pattern_data(tmp_path, data), tmp_path / 'prepared')
        assert prepared.manifest_path.exists()
    else:
        with pytest.raises(CalibrationError) as error:
            read_pattern_data(tmp_path, data)
        assert pattern['id'] in str(error.value) and "overlap target 'overlap'" in str(error.value)
        assert 'positive overlap width' in str(error.value)


@pytest.mark.parametrize('offset', ['-4.001', '-4', '-3.999', '-0.001', '0', '0.001', '0.2'])
def test_fixed_overlap_is_valid_with_or_without_plate_overlap(
        tmp_path: Path, fixed_data: Dict[str, Any], targeted_technology: TechInfo, offset: str):
    fixed_data['patterns'][0]['directional_fringe']['lateral_offset_um'] = offset
    prepared = prepare_calibration(targeted_technology, read_pattern_data(tmp_path, fixed_data), tmp_path / 'prepared')
    validated = read_preparation(prepared.manifest_path)
    manifest = validated.manifest
    assert [item.id for item in manifest.targets] == ['up', 'down']
    assert [item.id for item in manifest.fixed_inputs] == ['overlap']
    assert list(manifest.cases[0].target_ids) == ['up', 'down']
    assert list(manifest.cases[0].fixed_input_ids) == ['overlap']


@pytest.mark.parametrize('kind,message', [
    ('missing-id', "unknown fixed input 'missing'; valid fixed inputs: overlap"),
    ('target-id', "unknown fixed input 'up'; valid fixed inputs: overlap"),
    ('duplicate-reference', 'repeats a fixed input ID'),
    ('unused', 'Fixed inputs have no referring pattern: overlap'),
    ('duplicate-declaration', "repeats 'overlap' ignoring case"),
    ('wrong-quantity', 'no field named'),
    ('unknown-profile', 'does not match fixed input'),
])
def test_fixed_inputs_are_schema_checked_and_resolve_explicit_bindings(
        tmp_path: Path, fixed_data: Dict[str, Any], targeted_technology: TechInfo, kind: str, message: str):
    pattern = fixed_data['patterns'][0]
    if kind == 'missing-id':
        pattern['fixed_input_ids'] = ['missing']
    elif kind == 'target-id':
        pattern['fixed_input_ids'] = ['up']  # A target is not a fixed input with the same spelling.
    elif kind == 'duplicate-reference':
        pattern['fixed_input_ids'] *= 2
    elif kind == 'unused':
        pattern['fixed_input_ids'] = []
    elif kind == 'duplicate-declaration':
        fixed_data['fixed_inputs'].append(deepcopy(fixed_data['fixed_inputs'][0]))
    elif kind == 'wrong-quantity':
        fixed_data['fixed_inputs'][0] = deepcopy(fixed_data['targets'][0])
    elif kind == 'unknown-profile':
        fixed_data['fixed_inputs'][0]['overlap']['top']['process_profile'] = 'missing'
    else:
        raise AssertionError(kind)
    with pytest.raises(CalibrationError, match=message):
        prepare_calibration(targeted_technology, read_pattern_data(tmp_path, fixed_data), tmp_path / 'bad')
    assert not (tmp_path / 'bad').exists()


def test_fixed_input_manifest_must_match_hashed_specification(
        tmp_path: Path, fixed_data: Dict[str, Any], targeted_technology: TechInfo):
    prepared = prepare_calibration(targeted_technology, read_pattern_data(tmp_path, fixed_data), tmp_path / 'prepared')
    manifest = read_message(prepared.manifest_path, CalibrationManifest())
    manifest.fixed_inputs[0].overlap.top.canonical_layer = 'different_layer'
    write_message(prepared.manifest_path, manifest, replace=True)
    with pytest.raises(CalibrationError, match='coefficient bindings'):
        read_preparation(prepared.manifest_path)


def test_target_versus_fixed_role_does_not_change_physical_geometry(
        tmp_path: Path, fixed_data: Dict[str, Any], targeted_technology: TechInfo):
    fixed_data['patterns'][0]['directional_fringe']['lateral_offset_um'] = '-0.1'
    fixed = prepare_calibration(targeted_technology, read_pattern_data(tmp_path, fixed_data), tmp_path / 'fixed')
    data = deepcopy(fixed_data)
    data['targets'].extend(data.pop('fixed_inputs'))
    pattern = data['patterns'][0]
    pattern['target_ids'].extend(pattern.pop('fixed_input_ids'))
    fitted = prepare_calibration(targeted_technology, read_pattern_data(tmp_path, data), tmp_path / 'fitted')
    name = 'case_' + pattern['id'] + '.pex25d.scene.pb'
    assert (fixed.manifest_path.parent / name).read_bytes() == (fitted.manifest_path.parent / name).read_bytes()


@pytest.mark.parametrize('same_id', ['up', 'UP'])
def test_fitted_and_fixed_declarations_have_disjoint_identifiers(
        tmp_path: Path, fixed_data: Dict[str, Any], same_id: str):
    # Case folding keeps declaration identity unambiguous on every platform.
    fixed_data['fixed_inputs'][0]['id'] = same_id
    fixed_data['patterns'][0]['fixed_input_ids'] = [same_id]
    with pytest.raises(CalibrationError, match='both targets and fixed_inputs'):
        read_pattern_data(tmp_path, fixed_data)


def test_coefficient_row_cannot_be_fitted_and_fixed(
        tmp_path: Path, fixed_data: Dict[str, Any]):
    # Positive overlap makes both declarations independently valid. Different IDs
    # must not hide that they refer to the same physical table coefficient.
    fixed_data['patterns'][0]['directional_fringe']['lateral_offset_um'] = '-0.1'
    target = deepcopy(fixed_data['fixed_inputs'][0])
    target['id'] = 'area'
    fixed_data['targets'].append(target)
    fixed_data['patterns'][0]['target_ids'].append('area')
    with pytest.raises(CalibrationError, match='both fitted and fixed'):
        read_pattern_data(tmp_path, fixed_data)


@pytest.mark.parametrize('defect', ['missing', 'duplicate', 'negative', 'nonfinite'])
def test_preparation_validates_fixed_input_technology_rows(
        tmp_path: Path, fixed_data: Dict[str, Any], targeted_technology: TechInfo, defect: str):
    # The fringe targets remain valid: only the fixed overlap row is corrupted.
    rows = targeted_technology.tech.process_parasitics.capacitance.overlaps
    if defect == 'missing':
        del rows[:]
    elif defect == 'duplicate':
        rows.add().CopyFrom(rows[0])
    elif defect == 'negative':
        rows[0].capacitance = -1
    elif defect == 'nonfinite':
        rows[0].capacitance = float('nan')
    else:
        raise AssertionError(defect)
    output = tmp_path / 'invalid-preparation'
    with pytest.raises(CalibrationError, match="Fixed input 'overlap'.*(table row|invalid capacitance)"):
        prepare_calibration(targeted_technology, read_pattern_data(tmp_path, fixed_data), output)
    assert not output.exists()


@pytest.mark.parametrize('reverse_declarations', [False, True])
def test_fringe_pattern_binds_both_table_directions_independently_of_declaration_order(
        tmp_path: Path, fixed_data: Dict[str, Any], targeted_technology: TechInfo, reverse_declarations: bool):
    if reverse_declarations:
        fixed_data['targets'].reverse()
    prepared = prepare_calibration(targeted_technology, read_pattern_data(tmp_path, fixed_data), tmp_path / 'directions')
    manifest = read_preparation(prepared.manifest_path).manifest
    directions = {target.id: (target.sideoverlap.edge.process_profile,
                              target.sideoverlap.receiver.process_profile) for target in manifest.targets}
    assert directions == {'up': ('M1', 'M2'), 'down': ('M2', 'M1')}
    assert set(manifest.cases[0].target_ids) == set(directions)


def test_fixed_overlap_requires_directional_fringe_geometry(
        tmp_path: Path, fixed_data: Dict[str, Any]):
    # Matching layers and a valid overlap row must not let a plate pattern use
    # the fixed-input contract reserved for directional fringe fitting.
    del fixed_data['targets']
    pattern = fixed_data['patterns'][0]
    del pattern['target_ids']
    del pattern['directional_fringe']
    pattern['parallel_plates'] = {'lower_layer': 'M1', 'upper_layer': 'M2'}
    with pytest.raises(CalibrationError, match="fixed input 'overlap' requires directional fringe"):
        read_pattern_data(tmp_path, fixed_data)


def test_fixed_only_specification_requires_explicit_fringe_scale_mode(
        tmp_path: Path, fixed_data: Dict[str, Any]):
    # No fitted targets are present to trigger their equivalent scale check.
    # Fixed overlap inputs still depend on the technology's fringe convention.
    del fixed_data['targets']
    del fixed_data['patterns'][0]['target_ids']
    del fixed_data['fringe_scale_mode']
    with pytest.raises(CalibrationError, match='Coefficient declarations require explicit fringe_scale_mode'):
        read_pattern_data(tmp_path, fixed_data)


def test_fixed_input_must_select_overlap_coefficient(
        tmp_path: Path, fixed_data: Dict[str, Any]):
    # An ID alone is valid protobuf syntax but does not identify a table row.
    del fixed_data['fixed_inputs'][0]['overlap']
    with pytest.raises(CalibrationError, match=r'fixed_inputs\[0\] must select overlap'):
        read_pattern_data(tmp_path, fixed_data)


def test_fixed_only_preparation_keeps_explicit_coefficient_role(
        tmp_path: Path, fixed_data: Dict[str, Any], targeted_technology: TechInfo):
    # Preparation may describe geometry before targets are chosen. A fitter
    # separately requires its own targets; fixed inputs never become targets.
    del fixed_data['targets']
    del fixed_data['patterns'][0]['target_ids']
    prepared = prepare_calibration(targeted_technology, read_pattern_data(tmp_path, fixed_data), tmp_path / 'fixed-only')
    manifest = read_preparation(prepared.manifest_path).manifest
    assert not manifest.targets and not manifest.cases[0].target_ids
    assert [item.id for item in manifest.fixed_inputs] == ['overlap']
    assert list(manifest.cases[0].fixed_input_ids) == ['overlap']
