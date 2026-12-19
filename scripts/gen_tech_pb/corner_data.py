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
"""Build complete corner components from reviewed, source-pinned coefficient tables."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Tuple, Type

from google.protobuf.json_format import MessageToJson, Parse, ParseDict
from google.protobuf.message import Message

from kpex.tech_catalog import write_nominal_catalog
from kpex.tech_tables import (
    declared_quantity, keyed_tables, quantity_problems, row_key, row_key_fields, row_key_problems,
)
from kpex_protobuf.kpex.tech.tech_catalog_pb2 import (
    TechnologyCatalog, TechnologyDataset, TechnologyDatasetFile, TechnologyProvenance,
    TechnologyRevision, TechnologyScenario, TechnologySource,
)
from scripts.gen_tech_pb.provenance import nominal_provenance
from scripts.gen_tech_pb.device_reference_corners import load_corner_device_references
from scripts.gen_tech_pb.physical_corners import load_corner_process_stacks, physical_corner_scenarios
from scripts.gen_tech_pb.resistance_corners import load_corner_resistances
from scripts.gen_tech_pb.tech_builder import (
    CapacitanceInfo, Technology, add_mim_cap, add_overlap_cap, add_sidewall_cap,
    add_sidewall_overlap_cap, add_substrate_cap, split_layer_capacitances,
)


TABLE_DIRECTORY = Path(__file__).with_name('corners')


def _unit(row: Type[Message], field: str) -> str:
    return declared_quantity(row.DESCRIPTOR.fields_by_name[field]).unit


# Units of the direct extraction-table rows in CapacitanceInfo. Keep the
# sidewall numerator distinct from edge capacitance per unit length (#520).
_AREA_UNIT = _unit(CapacitanceInfo.OverlapCapacitance, 'capacitance')
_EDGE_UNIT = _unit(CapacitanceInfo.SideOverlapCapacitance, 'capacitance')
_NUMERATOR_UNIT = _unit(CapacitanceInfo.SidewallCapacitance, 'capacitance')
_LENGTH_UNIT = _unit(CapacitanceInfo.SidewallCapacitance, 'offset')


class _Table(NamedTuple):
    name: str
    keys: Tuple[str, ...]
    coefficients: Tuple[Tuple[str, str], ...]


_CapacitanceIndex = Dict[_Table, Dict[Tuple[str, ...], Tuple[float, ...]]]


def _capacitance_index(capacitance: CapacitanceInfo) -> _CapacitanceIndex:
    problems = quantity_problems(capacitance, 'capacitance') + row_key_problems(capacitance)
    if problems:
        raise ValueError('Invalid corner capacitance rows:\n' + '\n'.join(problems))
    result = {}
    for name, rows in keyed_tables(capacitance).items():
        row_type = capacitance.DESCRIPTOR.fields_by_name[name].message_type
        coefficients = tuple((field.name, declared_quantity(field).unit) for field in row_type.fields
                             if declared_quantity(field) is not None)
        table = _Table(name, row_key_fields(row_type), coefficients)
        result[table] = {row_key(row): tuple(getattr(row, field) for field, _ in coefficients) for row in rows}
    return result


def _capacitance_changes(nominal: _CapacitanceIndex, imported: _CapacitanceIndex, *,
                         compare_values: bool) -> List[str]:
    """Compare by layer roles, never by row position or unordered pair."""
    changes = []
    for table, expected in nominal.items():
        actual = imported[table]
        keys = expected.keys() | actual.keys() if compare_values else expected.keys() ^ actual.keys()
        for key in sorted(keys):
            old, new = expected.get(key), actual.get(key)
            if old == new:
                continue
            roles = ', '.join(f'{name}={layer!r}' for name, layer in zip(table.keys, key, strict=True))
            label = f'{table.name}[{roles}]'
            if old is None or new is None:
                action, values = ('added', actual[key]) if old is None else ('removed', expected[key])
                details = ', '.join(f'{field}={value} {unit}'
                                    for (field, unit), value in zip(table.coefficients, values, strict=True))
                changes.append(f'{action} {label} {details}')
            else:
                for (field, unit), before, after in zip(table.coefficients, old, new, strict=True):
                    if before != after:
                        changes.append(f'changed {label}.{field} from {before} to {after} {unit}')
    return changes


def _extraction_source(provenance: TechnologyProvenance) -> TechnologySource:
    sources = [source for source in provenance.sources if source.id == 'extraction-table']
    if len(sources) != 1:
        raise ValueError(f'Corner capacitance needs exactly one extraction-table source, got {len(sources)}')
    source = sources[0]
    # This importer copies the table coefficients without scaling. Source
    # options on independent MIM model inputs describe other quantities.
    for option, expected in (('area_unit', _AREA_UNIT), ('edge_unit', _EDGE_UNIT),
                             ('sidewall_numerator_unit', _NUMERATOR_UNIT), ('sidewall_offset_unit', _LENGTH_UNIT)):
        supplied = source.options.get(option)
        if supplied is not None:
            unit = supplied.replace('µ', 'u').replace('μ', 'u').replace('^2', '2').replace('²', '2')
            if unit != expected:
                raise ValueError(f'{source.id} {option} expected {expected!r}, got {supplied!r}')
    return source


def _validate_row(row: List[Any], names: int, values: int):
    if not isinstance(row, list) or len(row) != names + values or any(not isinstance(name, str) or not name for name in row[:names]):
        raise ValueError(f'Invalid corner coefficient row: {row}')
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in row[names:]):
        raise ValueError(f'Corner coefficients must be numbers, not booleans or strings: {row}')


def _build_capacitance(tables: Dict[str, Any]) -> CapacitanceInfo:
    capacitance = CapacitanceInfo()
    builders = {
        'substrates': add_substrate_cap,
        'overlaps': add_overlap_cap,
        'sidewalls': add_sidewall_cap,
        'sideoverlaps': add_sidewall_overlap_cap,
    }
    if set(tables['base']) != set(builders):
        raise ValueError('Corner capacitance needs complete substrate, overlap, sidewall and fringe tables')
    for table_name, builder in builders.items():
        for row in tables['base'][table_name]:
            names = 2 if table_name in ('overlaps', 'sideoverlaps') else 1
            _validate_row(row, names, 3 - names)
            builder(capacitance, *row)
    _capacitance_index(capacitance)
    split_layer_capacitances(capacitance, *tables['diffusion_projection'])
    for row in tables['mim']:
        _validate_row(row, 2, 2)
        add_mim_cap(capacitance, *row)
    return capacitance


def load_corner_capacitances(technology: Technology, table_path: Path) -> List[TechnologyDataset]:
    """Reject incomplete imports and changes to the established nominal coefficient interpretation."""
    # A repeated parent key can hide a conflicting unit just as a repeated
    # option can. Reject both before json.loads collapses either declaration.
    def unique_fields(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
        fields = {}
        for key, value in pairs:
            if key in fields:
                raise ValueError(f'Duplicate JSON key {key!r} in {table_path}')
            fields[key] = value
        return fields

    document = json.loads(table_path.read_text(encoding='utf-8'), object_pairs_hook=unique_fields)
    if type(document['schema_version']) is not int or document['schema_version'] != 1 \
            or document['technology_id'] != technology.name:
        raise ValueError(f'Unexpected technology corner table in {table_path}')
    if set(document['capacitance']) != {'nominal', 'low', 'high'}:
        raise ValueError('Corner capacitance table needs nominal, low and high data')
    provenance = ParseDict(document['provenance'], TechnologyProvenance())
    extraction_source = _extraction_source(provenance)
    context = f'{technology.name} (data revision {provenance.data_revision})'
    nominal = _capacitance_index(technology.process_parasitics.capacitance)
    imported_nominal = _capacitance_index(_build_capacitance(document['capacitance']['nominal']))
    changes = _capacitance_changes(nominal, imported_nominal, compare_values=True)
    halo = technology.process_parasitics.side_halo
    if document['side_halo'] != halo:
        changes.append(f"changed side_halo from {halo} to {document['side_halo']} {_LENGTH_UNIT}")
    if changes:
        raise ValueError(f'Imported nominal capacitance differs from existing technology {context}\n' +
                         '\n'.join(changes))
    datasets = []
    for corner in ('low', 'high'):
        capacitance = _build_capacitance(document['capacitance'][corner])
        changes = _capacitance_changes(nominal, _capacitance_index(capacitance), compare_values=False)
        if changes:
            raise ValueError(f'Incomplete {corner} capacitance rows relative to nominal for {context}\n' +
                             '\n'.join(changes))
        extraction_source.options['variants'] = ','.join(document['source_variants'][corner])
        dataset = TechnologyDataset(
            id=corner, description=f'{corner.capitalize()} empirical capacitance coefficients',
            provenance=provenance)
        dataset.capacitance.side_halo = document['side_halo']
        dataset.capacitance.capacitance.CopyFrom(capacitance)
        datasets.append(dataset)
    return datasets


def write_bundled_corner_catalog(technology: Technology, catalog_path: Path) -> List[Path]:
    """Write source-backed components and only the explicitly authored scenarios."""
    table_path = TABLE_DIRECTORY / f'{technology.name}.json'
    datasets = load_corner_capacitances(technology, table_path)
    resistance_path = TABLE_DIRECTORY / f'{technology.name}-resistance.json'
    resistance_datasets = load_corner_resistances(technology, resistance_path) if resistance_path.is_file() else []
    resistance_document = json.loads(resistance_path.read_text(encoding='utf-8')) if resistance_datasets else None
    device_datasets = load_corner_device_references(technology)
    physical_datasets = load_corner_process_stacks(technology)
    catalog_provenance, components = nominal_provenance(technology.name)
    for source in datasets[0].provenance.sources:
        copied = catalog_provenance.sources.add()
        copied.CopyFrom(source)
        if copied.id == 'extraction-table':
            copied.options['variants'] = ','.join(
                next(item.options['variants'] for item in dataset.provenance.sources
                     if item.id == 'extraction-table') for dataset in datasets)
    catalog_provenance.history.add(
        revision='2', date='2026-11-13', summary='Add low/high capacitance components',
        reason='Expose reviewed empirical C tables while retaining nominal as the only bundled scenario',
        source_ids=[source.id for source in catalog_provenance.sources],
        references=['https://github.com/iic-jku/klayout-pex/issues/518'])
    if resistance_document:
        for source in resistance_document['sources']:
            catalog_provenance.sources.add().CopyFrom(ParseDict(source, TechnologySource()))
        for record in resistance_document['catalog_revisions']:
            revision = ParseDict(record, TechnologyRevision())
            catalog_provenance.history.add().CopyFrom(revision)
    if device_datasets:
        catalog_provenance.history.add(
            revision='device-mim-1', date='2026-11-13', summary='Add independent MIM corner references',
            reason='Keep compact-device capacitance models distinct from empirical interconnect coefficients',
            references=['https://github.com/iic-jku/klayout-pex/issues/551'])
    if physical_datasets:
        catalog_provenance.history.add(
            revision='physical-capiche-1', date='2026-11-13', summary='Add source-specific process stacks',
            reason='Keep physical interconnect inputs independent of empirical coefficients and resistance parameters',
            references=['https://github.com/iic-jku/klayout-pex/issues/550'])
        catalog_provenance.history.add(
            revision='physical-capiche-2', date='2026-11-13', summary='Declare source physical C-only scenarios',
            reason='Expose process stacks with reviewed source applicability and explicit layout restrictions while holding resistance nominal',
            references=['https://github.com/iic-jku/klayout-pex/issues/550'])
        catalog_provenance.sources.add(
            id='capiche-magic-mapping', description='Explicit process and R/C-style mapping for physical-stack results',
            uri='https://github.com/RTimothyEdwards/capiche/blob/85905e8810982bd89966cbf8b7e9d3fd1e922d42/src/capiche/merge_extract.py',
            revision='85905e8810982bd89966cbf8b7e9d3fd1e922d42',
            sha256='6f40e806634dcdd7c820a3de8f9d083e4ef4f75c89e9ba210dce87e221889a76')
        catalog_provenance.assumptions.add(
            id='physical-c-pairing', description='The source maps the selected process stack directories to MAGIC '
            'hrlc/lrlc low-C and hrhc/lrhc high-C blocks. The authored physical scenarios retain nominal R, '
            'omit device references and retain layout-dependent MIM restrictions',
            reason='physical_stack_matches declares the process-stack correspondence, not identical fitted numbers, '
            'correlated resistance parameters or validation against silicon measurements', source_ids=['capiche-magic-mapping', 'extraction-table'])
        catalog_provenance.assumptions.add(
            id='physical-coefficient-revisions', description='Process stacks are pinned to Capiche 85905e8. '
            'IHP coefficient revision 14b1ab8 includes the corrected coatings committed four minutes earlier. '
            'SKY130/GF180 coefficient files last changed at open_pdks bb8c82e after Capiche bf6bee7 introduced '
            'the selected physical profiles; later pinned Capiche changes do not alter their geometry/materials',
            reason='Keep process-stack and empirical-table revision identities explicit rather than infer a match from names',
            source_ids=['capiche-magic-mapping', 'extraction-table'])

    # Independent component updates can have later dates than other groups.
    # Keep authored ordering within a day, then identify the final revision.
    catalog_provenance.history.sort(key=lambda entry: entry.date)
    catalog_provenance.data_revision = catalog_provenance.history[-1].revision

    written = write_nominal_catalog(
        technology, catalog_path, catalog_provenance,
        f'Explicit extraction scenarios and capacitance components for {technology.name}', components)
    catalog = Parse(catalog_path.read_text(encoding='utf-8'), TechnologyCatalog())
    components_to_write = [(TechnologyDatasetFile.CAPACITANCE, 'capacitance', dataset) for dataset in datasets]
    components_to_write.extend((TechnologyDatasetFile.RESISTANCE, 'resistance', dataset) for dataset in resistance_datasets)
    components_to_write.extend((TechnologyDatasetFile.DEVICE_REFERENCES, 'device_references', dataset)
                               for dataset in device_datasets)
    components_to_write.extend((TechnologyDatasetFile.PROCESS_STACK, 'process_stack', dataset)
                               for dataset in physical_datasets)
    for kind, directory, dataset in components_to_write:
        relative = f'{directory}/{dataset.id}.pb.json'
        path = catalog_path.parent / relative
        data = (MessageToJson(dataset, preserving_proto_field_name=True, ensure_ascii=False, sort_keys=True) + '\n').encode('utf-8')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        written.append(path)
        record = catalog.datasets.add(id=dataset.id, kind=kind)
        record.file.path = relative
        record.file.sha256 = hashlib.sha256(data).hexdigest()
    if resistance_document:
        for scenario in resistance_document['scenarios']:
            catalog.scenarios.add().CopyFrom(ParseDict(scenario, TechnologyScenario()))
    if physical_datasets:
        catalog.scenarios.extend(physical_corner_scenarios(technology))
    catalog_path.write_text(MessageToJson(catalog, preserving_proto_field_name=True, ensure_ascii=False, sort_keys=True) + '\n',
                            encoding='utf-8')
    return written
