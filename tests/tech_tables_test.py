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

"""Each technology coefficient is checked against the unit and value domain its schema field declares."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import allure
import pytest
from google.protobuf.descriptor import Descriptor, FieldDescriptor
from google.protobuf.message import Message

from kpex.tech_catalog import load_technology_catalog
from kpex.tech_info import TechDefError, TechInfo
from kpex.tech_tables import declared_quantity, quantity_problems, row_key_fields, row_key_problems
from kpex_protobuf.kpex.tech.process_parasitics_pb2 import CapacitanceInfo, ProcessParasiticsInfo, ResistanceInfo
from kpex_protobuf.kpex.tech.table_schema_pb2 import Quantity
from kpex_protobuf.kpex.tech.tech_catalog_pb2 import CapacitanceDataset
from kpex_protobuf.kpex.tech.tech_pb2 import Technology
from tests.common.tech_catalog import small_technology, write_test_catalog


pytestmark = allure.parent_suite('Unit Tests')

FINITE, NONNEGATIVE, POSITIVE = Quantity.DOMAIN_FINITE, Quantity.DOMAIN_NONNEGATIVE, Quantity.DOMAIN_POSITIVE

# The contracts restated independently of the schema, so that changing one is a reviewed decision:
# - a negative R or C has no physical meaning, while zero is an explicit value (e.g. a MIM perimeter)
# - the fitted sidewall offset is signed; extraction bounds the effective separation
# - a halo of zero divides by zero in the fringe model, a negative one finds no neighbors
EXPECTED_CONTRACTS: Dict[Tuple[Descriptor, str], Tuple[str, int]] = {
    (ProcessParasiticsInfo.DESCRIPTOR, 'side_halo'): ('um', POSITIVE),
    (CapacitanceDataset.DESCRIPTOR, 'side_halo'): ('um', POSITIVE),
    (ResistanceInfo.LayerResistance.DESCRIPTOR, 'resistance'): ('mOhm/sq', NONNEGATIVE),
    (ResistanceInfo.ContactResistance.DESCRIPTOR, 'resistance'): ('mOhm', NONNEGATIVE),
    (ResistanceInfo.ViaResistance.DESCRIPTOR, 'resistance'): ('mOhm', NONNEGATIVE),
    (CapacitanceInfo.SubstrateCapacitance.DESCRIPTOR, 'area_capacitance'): ('aF/um2', NONNEGATIVE),
    (CapacitanceInfo.SubstrateCapacitance.DESCRIPTOR, 'perimeter_capacitance'): ('aF/um', NONNEGATIVE),
    (CapacitanceInfo.OverlapCapacitance.DESCRIPTOR, 'capacitance'): ('aF/um2', NONNEGATIVE),
    (CapacitanceInfo.SidewallCapacitance.DESCRIPTOR, 'capacitance'): ('aF', NONNEGATIVE),
    (CapacitanceInfo.SidewallCapacitance.DESCRIPTOR, 'offset'): ('um', FINITE),
    (CapacitanceInfo.SideOverlapCapacitance.DESCRIPTOR, 'capacitance'): ('aF/um', NONNEGATIVE),
}

# Directed roles: the order states which layer is on top, or which edge couples to which receiver.
EXPECTED_ROW_KEYS: Dict[Descriptor, Tuple[str, ...]] = {
    ResistanceInfo.LayerResistance.DESCRIPTOR: ('layer_name',),
    ResistanceInfo.ContactResistance.DESCRIPTOR: ('contact_name', 'device_layer_name', 'layer_above'),
    ResistanceInfo.ViaResistance.DESCRIPTOR: ('via_name',),
    CapacitanceInfo.SubstrateCapacitance.DESCRIPTOR: ('layer_name',),
    CapacitanceInfo.OverlapCapacitance.DESCRIPTOR: ('top_layer_name', 'bottom_layer_name'),
    CapacitanceInfo.SidewallCapacitance.DESCRIPTOR: ('layer_name',),
    CapacitanceInfo.SideOverlapCapacitance.DESCRIPTOR: ('in_layer_name', 'out_layer_name'),
}


def _message_types(root: Descriptor) -> List[Descriptor]:
    found: List[Descriptor] = []

    def visit(descriptor: Descriptor):
        if descriptor not in found:
            found.append(descriptor)
            for field in descriptor.fields:
                if field.message_type is not None:
                    visit(field.message_type)

    visit(root)
    return found


def test_every_parasitic_table_field_declares_its_contract():
    # A new coefficient must not bypass validation by lacking a declaration.
    declared = {}
    for descriptor in _message_types(ProcessParasiticsInfo.DESCRIPTOR) + [CapacitanceDataset.DESCRIPTOR]:
        for field in descriptor.fields:
            quantity = declared_quantity(field)
            if field.cpp_type in (FieldDescriptor.CPPTYPE_DOUBLE, FieldDescriptor.CPPTYPE_FLOAT):
                assert quantity is not None, f'{field.full_name} declares no quantity'
                declared[descriptor, field.name] = (quantity.unit, quantity.domain)
            else:
                assert quantity is None, f'{field.full_name} is not floating point'
            if field.is_repeated and field.message_type is not None:
                keys = row_key_fields(field.message_type)
                assert keys == EXPECTED_ROW_KEYS[field.message_type], field.full_name
                assert all(field.message_type.fields_by_name[key].type == FieldDescriptor.TYPE_STRING
                           for key in keys)
    assert declared == EXPECTED_CONTRACTS


def _row(tech: Technology, descriptor: Descriptor) -> Message:
    parasitics = tech.process_parasitics
    tables = {
        ProcessParasiticsInfo.DESCRIPTOR: lambda: parasitics,
        ResistanceInfo.LayerResistance.DESCRIPTOR: lambda: parasitics.resistance.layers[0],
        ResistanceInfo.ContactResistance.DESCRIPTOR: lambda: parasitics.resistance.contacts.add(
            contact_name='cont', device_layer_name='diff', layer_above='met1', resistance=1.0),
        ResistanceInfo.ViaResistance.DESCRIPTOR: lambda: parasitics.resistance.vias[0],
        CapacitanceInfo.SubstrateCapacitance.DESCRIPTOR: lambda: parasitics.capacitance.substrates[0],
        CapacitanceInfo.OverlapCapacitance.DESCRIPTOR: lambda: parasitics.capacitance.overlaps[0],
        CapacitanceInfo.SidewallCapacitance.DESCRIPTOR: lambda: parasitics.capacitance.sidewalls[0],
        CapacitanceInfo.SideOverlapCapacitance.DESCRIPTOR: lambda: parasitics.capacitance.sideoverlaps[0],
    }
    return tables[descriptor]()


TINY = math.ulp(0.0)  # The smallest subnormal: the first value above or below zero.
HUGE = sys.float_info.max
# Just below, at and just above each domain boundary, and the nonfinite values.
BOUNDARY_VALUES = (-math.inf, -HUGE, -1.0, -TINY, -0.0, 0.0, TINY, 1.0, HUGE, math.inf, math.nan)


def _accepted(value: float, domain: int) -> bool:
    if math.isnan(value) or math.isinf(value):
        return False
    if domain == FINITE:
        return True
    return value > 0.0 or (domain == NONNEGATIVE and value == 0.0)  # -0.0 equals zero


@pytest.mark.parametrize('field', [key for key in EXPECTED_CONTRACTS if key[0] is not CapacitanceDataset.DESCRIPTOR],
                         ids=lambda key: f'{key[0].name}.{key[1]}')
@pytest.mark.parametrize('value', BOUNDARY_VALUES, ids=repr)
def test_each_coefficient_meets_its_own_domain(field: Tuple[Descriptor, str], value: float):
    tech = small_technology()
    descriptor, name = field
    setattr(_row(tech, descriptor), name, value)
    unit, domain = EXPECTED_CONTRACTS[field]
    if _accepted(value, domain):
        TechInfo.validate_tech_def(tech, 'test')
    else:
        with pytest.raises(TechDefError) as refusal:
            TechInfo.validate_tech_def(tech, 'test')
        lines = str(refusal.value).splitlines()
        assert len(lines) == 2, 'exactly the edited value is reported'
        assert lines[1].endswith(f'.{name} is {value!r} {unit}; expected a finite value'
                                 + {FINITE: '', NONNEGATIVE: ' >= 0', POSITIVE: ' > 0'}[domain])


def test_problems_name_rows_by_their_directed_roles():
    tech = small_technology()
    capacitance = tech.process_parasitics.capacitance
    # The reversed pair is a distinct, valid row: only its own coefficient is reported.
    capacitance.overlaps.add(top_layer_name='met1', bottom_layer_name='met2', capacitance=-1.0)
    capacitance.sideoverlaps.add(in_layer_name='met2', out_layer_name='met1', capacitance=math.nan)
    assert quantity_problems(capacitance, 'capacitance') == [
        "capacitance.overlaps[top_layer_name='met1', bottom_layer_name='met2'].capacitance is -1.0 aF/um2; "
        "expected a finite value >= 0",
        "capacitance.sideoverlaps[in_layer_name='met2', out_layer_name='met1'].capacitance is nan aF/um; "
        "expected a finite value >= 0",
    ]
    assert row_key_problems(capacitance) == []


def test_row_keys_must_be_unique_and_nonempty():
    tech = small_technology()
    capacitance = tech.process_parasitics.capacitance
    capacitance.overlaps.add(top_layer_name='met2', bottom_layer_name='met1', capacitance=1.0)
    capacitance.sidewalls.add(layer_name='', capacitance=1.0)
    assert row_key_problems(tech.process_parasitics) == [
        "The capacitance.overlaps table has duplicate row keys: top_layer_name='met2', bottom_layer_name='met1'",
        'The capacitance.sidewalls table has an empty row key',
    ]


@pytest.mark.parametrize('edit', [
    lambda c: setattr(c.overlaps[0], 'capacitance', -0.0),
    lambda c: setattr(c.overlaps[0], 'capacitance', TINY),
    lambda c: setattr(c.overlaps[0], 'capacitance', HUGE),
    lambda c: setattr(c.sidewalls[0], 'offset', -HUGE),
    lambda c: setattr(c.sidewalls[0], 'offset', -TINY),
], ids=['negative zero', 'smallest subnormal', 'largest finite', 'most negative offset', 'tiny negative offset'])
def test_extreme_valid_coefficients_survive_catalog_writing_and_resolution(edit: Callable[[CapacitanceInfo], None],
                                                                           tmp_path: Path):
    # JSON encoding must neither round nor drop a valid value at the edge of the double range.
    tech = small_technology()
    edit(tech.process_parasitics.capacitance)
    path = tmp_path / 'catalog.pb.json'
    write_test_catalog(tech, path)
    # Exact float equality; -0.0 equals 0.0, which has the same physical meaning.
    assert load_technology_catalog(path).tech.process_parasitics.capacitance == tech.process_parasitics.capacitance
