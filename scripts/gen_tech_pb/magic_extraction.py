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
Import the default capacitance rows of a `MAGIC` extraction style into a candidate technology catalog.

`MAGIC` states each coefficient for a list of layout types on a plane. The rules of a technology map
these type lists to KPEX layers and name the statements that are deliberately not imported. The
candidate is a copy of a validated catalog with re-imported nominal, low and high capacitance
datasets: review it with `kpex technology diff`. The source catalog stays unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
import enum
import hashlib
import math
from pathlib import Path, PurePosixPath
import re
import tempfile
from types import MappingProxyType
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple

from kpex.common.artifacts import serialize_message, validate_output_directory
from kpex.tech_catalog import read_catalog_component, read_technology_catalog
from kpex.tech_diff import compare_messages
from kpex_protobuf.kpex.tech.tech_catalog_pb2 import (
    TechnologyCatalog, TechnologyDataset, TechnologyDatasetFile, TechnologyProvenance,
)
from scripts.gen_tech_pb.corner_data import build_corner_capacitance, extraction_table_source, table_units


class MagicExtractionError(ValueError):
    """A statement, rule or table row that cannot be exchanged faithfully."""


@dataclass(frozen=True)
class MagicTypes:
    """A type list of a statement on its plane, as the technology file writes them, e.g. allm1 on metal1."""
    types: str
    plane: str


@dataclass(frozen=True)
class MagicOmission:
    """A statement that is deliberately not imported: its keyword and type/plane fields, without values."""
    statement: Tuple[str, ...]
    reason: str


@dataclass(frozen=True)
class MagicExtractionRules:
    """How the rows of one extraction style become KPEX table rows."""
    style: str
    # The KPEX layers of each type list. Several layers receive the same coefficient.
    layers: Tuple[Tuple[MagicTypes, Tuple[str, ...]], ...]
    omissions: Tuple[MagicOmission, ...]


@dataclass(frozen=True)
class SourceIdentity:
    """The upstream file, of which the imported file is the preprocessed build selection."""
    uri: str
    revision: str
    sha256: str


class _Keyword(enum.Enum):
    AREA = 'defaultareacap'
    PERIMETER = 'defaultperimeter'
    OVERLAP = 'defaultoverlap'
    SIDEOVERLAP = 'defaultsideoverlap'
    SIDEWALL = 'defaultsidewall'

    @property
    def field_counts(self) -> FrozenSet[int]:
        """Fields after the keyword. Area and perimeter rows may name shielding types and a subplane."""
        match self:
            case _Keyword.AREA | _Keyword.PERIMETER:
                return frozenset({3, 4, 5})
            case _Keyword.OVERLAP | _Keyword.SIDEOVERLAP:
                return frozenset({5})
            case _Keyword.SIDEWALL:
                return frozenset({3, 4})
            case _:
                raise NotImplementedError(f'Field counts of {self} are not implemented')

    def identity_length(self, field_count: int) -> int:
        """The type and plane fields that identify a statement, before its values."""
        return 2 if self is _Keyword.SIDEWALL else field_count - 1


# Statements of the extraction section that don't set R/C table coefficients.
_IGNORED_KEYWORDS: FrozenSet[str] = frozenset({
    'antenna', 'contact', 'cscale', 'device', 'devresist', 'fet', 'fetresist', 'fringeshieldhalo', 'height',
    'lambda', 'model', 'noplaneordering', 'planeorder', 'resist', 'rscale', 'step', 'substrate', 'tiedown',
})
# Coefficients for explicit shielding types, which the KPEX tables cannot represent.
_UNSUPPORTED_KEYWORDS: FrozenSet[str] = frozenset({'areacap', 'overlap', 'perimc', 'sidewall', 'sideoverlap'})
# With `units microns`, lengths are in µm and areas in µm² (MAGIC technology file manual).
_MICRON_UNITS: Mapping[str, str] = MappingProxyType(
    {'area': 'aF/um2', 'edge': 'aF/um', 'numerator': 'aF', 'length': 'um'})
_NOMINAL_VARIANT: str = ''  # The style's `()` variant.


@dataclass(frozen=True)
class _Statement:
    line: int
    keyword: str
    fields: Tuple[str, ...]
    variants: Optional[FrozenSet[str]]  # None for all variants

    def text(self) -> str:
        return ' '.join((self.keyword, *self.fields))


def _logical_lines(text: str) -> List[Tuple[int, List[str]]]:
    """Lines joined at a trailing backslash, by the number of their first line, without comment lines."""
    lines: List[Tuple[int, List[str]]] = []
    pending: List[str] = []
    start = 0
    for number, line in enumerate(text.splitlines(), 1):
        if not pending:
            start = number
        stripped = line.rstrip()
        if stripped.endswith('\\'):
            pending.append(stripped[:-1])
            continue
        tokens = ' '.join((*pending, line)).split()
        pending = []
        if tokens and not tokens[0].startswith('#'):
            lines.append((start, tokens))
    if pending:
        raise MagicExtractionError(f'Line {start} continues past the end of the file')
    return lines


def _variant_names(tokens: Sequence[str], line: int) -> Optional[FrozenSet[str]]:
    text = ''.join(tokens)
    if text == '*':
        return None
    names = []
    for item in text.split(','):
        match = re.fullmatch(r'\(([^()]*)\)', item)
        if match is None:
            raise MagicExtractionError(f"Unsupported variant list {text!r} (line {line}): expected (name),... or *")
        names.append(match.group(1))
    return frozenset(names)


def _style_statements(path: Path, text: str, style: str) -> Tuple[FrozenSet[str], List[_Statement]]:
    in_section = False
    styles: List[str] = []
    declared: Optional[FrozenSet[str]] = None
    statements: List[_Statement] = []
    selected = False
    gate: Optional[FrozenSet[str]] = None
    for line, tokens in _logical_lines(text):
        keyword = tokens[0]
        if not in_section:
            in_section = tokens == ['extract']
            continue
        if tokens == ['end']:
            break
        if keyword == 'style':
            if len(tokens) < 2 or (len(tokens) > 2 and tokens[2] != 'variants') or len(tokens) == 3:
                raise MagicExtractionError(f'Unsupported style statement (line {line}): {" ".join(tokens)}')
            styles.append(tokens[1])
            selected = tokens[1] == style
            gate = None
            if selected:
                if declared is not None:
                    raise MagicExtractionError(f"Style '{style}' is defined twice in {path}")
                declared = _variant_names(tokens[3:], line) if len(tokens) > 2 else frozenset({_NOMINAL_VARIANT})
                if declared is None:
                    raise MagicExtractionError(f"Style '{style}' must name its variants (line {line})")
            continue
        if not selected:
            continue
        if keyword == 'variants':
            gate = _variant_names(tokens[1:], line)
            unknown = sorted((gate or frozenset()) - declared)
            if unknown:
                raise MagicExtractionError(f"Variants {unknown} (line {line}) are not declared by style '{style}'")
            continue
        statements.append(_Statement(line, keyword, tuple(tokens[1:]), gate))
    if not in_section:
        raise MagicExtractionError(f'{path} has no extract section')
    if declared is None:
        raise MagicExtractionError(f"{path} has no extraction style '{style}'; "
                                   f"its styles: {', '.join(styles) or 'none'}")
    return declared, statements


def _number(text: str, statement: _Statement) -> float:
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not math.isfinite(value):
        raise MagicExtractionError(f'Unsupported value {text!r} (line {statement.line}): expected a finite number, '
                                   f'in: {statement.text()}')
    return value


class _Tables:
    """The base tables of one variant, in the vocabulary of the corner tables."""

    def __init__(self, rules: MagicExtractionRules):
        self.layers: Dict[MagicTypes, Tuple[str, ...]] = dict(rules.layers)
        self.omissions: Dict[Tuple[str, ...], MagicOmission] = {item.statement: item for item in rules.omissions}
        self.omitted: List[Tuple[str, ...]] = []
        self.unmapped: Dict[MagicTypes, int] = {}
        self.rows: Dict[str, Dict[Tuple[str, ...], Tuple[List[Any], int]]] = {
            name: {} for name in ('substrates', 'overlaps', 'sidewalls', 'sideoverlaps')}
        self.areas: Dict[str, Tuple[float, int]] = {}
        self.perimeters: Dict[str, Tuple[float, int]] = {}

    def names(self, types: str, plane: str, line: int) -> Tuple[str, ...]:
        key = MagicTypes(types, plane)
        if key not in self.layers:
            self.unmapped.setdefault(key, line)
            return ()
        return self.layers[key]

    def add(self, table: str, key: Tuple[str, ...], row: List[Any], line: int):
        rows = self.rows[table]
        if key in rows:
            raise MagicExtractionError(f'Lines {rows[key][1]} and {line} both define {table} row {key}')
        rows[key] = (row, line)

    def coefficient(self, values: Dict[str, Tuple[float, int]], layer: str, value: float, line: int, what: str):
        if layer in values:
            raise MagicExtractionError(f'Lines {values[layer][1]} and {line} both define the {what} of {layer}')
        values[layer] = (value, line)

    def statement(self, statement: _Statement):
        keyword = _Keyword(statement.keyword)
        fields = statement.fields
        if len(fields) not in keyword.field_counts:
            counts = ' or '.join(map(str, sorted(keyword.field_counts)))
            raise MagicExtractionError(f'Unexpected fields (line {statement.line}): {keyword.value} takes '
                                       f'{counts} fields, got {len(fields)} in: {statement.text()}')
        identity = (keyword.value, *fields[:keyword.identity_length(len(fields))])
        if identity in self.omissions:
            self.omitted.append(identity)
            return
        values = [_number(text, statement) for text in fields[keyword.identity_length(len(fields)):]]
        match keyword:
            case _Keyword.AREA | _Keyword.PERIMETER:
                if len(fields) != 3:
                    raise MagicExtractionError(f'Unsupported shielded {keyword.value} (line {statement.line}): '
                                               f'KPEX substrate rows have no shielding types, in: {statement.text()}')
                target, what = ((self.areas, 'area capacitance') if keyword is _Keyword.AREA
                                else (self.perimeters, 'perimeter capacitance'))
                for layer in self.names(fields[0], fields[1], statement.line):
                    self.coefficient(target, layer, values[0], statement.line, what)
            case _Keyword.OVERLAP | _Keyword.SIDEOVERLAP:
                # The first type list is the upper plate of an overlap, and the edge of a fringe row.
                table = 'overlaps' if keyword is _Keyword.OVERLAP else 'sideoverlaps'
                for first in self.names(fields[0], fields[1], statement.line):
                    for second in self.names(fields[2], fields[3], statement.line):
                        self.add(table, (first, second), [first, second, values[0]], statement.line)
            case _Keyword.SIDEWALL:
                offset = values[1] if len(values) > 1 else 0.0
                for layer in self.names(fields[0], fields[1], statement.line):
                    self.add('sidewalls', (layer,), [layer, values[0], offset], statement.line)
            case _:
                raise NotImplementedError(f'Importing {keyword} is not implemented')

    def result(self) -> Dict[str, List[List[Any]]]:
        if self.unmapped:
            raise MagicExtractionError('No KPEX layers for these type lists: ' + ', '.join(
                f'{key.types} on {key.plane} (line {line})' for key, line in self.unmapped.items()))
        for layer, (_, line) in self.perimeters.items():
            if layer not in self.areas:
                raise MagicExtractionError(f'Line {line} gives the perimeter capacitance of {layer} '
                                           'without its area capacitance')
        for layer, (area, line) in self.areas.items():
            if layer not in self.perimeters:
                raise MagicExtractionError(f'Line {line} gives the area capacitance of {layer} '
                                           'without its perimeter capacitance')
            self.add('substrates', (layer,), [layer, area, self.perimeters[layer][0]], line)
        return {table: [row for row, _ in sorted(rows.values(), key=lambda item: item[1])]
                for table, rows in self.rows.items()}


def import_variant(path: Path, text: str, rules: MagicExtractionRules,
                   variant: str) -> Tuple[float, Dict[str, List[List[Any]]], List[Tuple[str, ...]]]:
    """The side halo, base tables and omitted statements of one variant of the rules' style."""
    declared, statements = _style_statements(path, text, rules.style)
    if variant not in declared:
        raise MagicExtractionError(f"Style '{rules.style}' has no variant ({variant}); its variants: "
                                   + ', '.join(f'({name})' for name in sorted(declared)))
    tables = _Tables(rules)
    units: Optional[str] = None
    side_halo: Optional[float] = None
    for statement in statements:
        if statement.variants is not None and variant not in statement.variants:
            continue
        if statement.keyword == 'units':
            units = ' '.join(statement.fields)
        elif statement.keyword == 'sidehalo':
            if len(statement.fields) != 1:
                raise MagicExtractionError(f'Unexpected fields (line {statement.line}): {statement.text()}')
            side_halo = _number(statement.fields[0], statement)
        elif statement.keyword in _UNSUPPORTED_KEYWORDS:
            raise MagicExtractionError(f'Unsupported statement (line {statement.line}): KPEX tables have no '
                                       f'coefficients for explicit shielding types, in: {statement.text()}')
        elif statement.keyword in (keyword.value for keyword in _Keyword):
            tables.statement(statement)
        elif statement.keyword not in _IGNORED_KEYWORDS:
            raise MagicExtractionError(f"Unknown statement '{statement.keyword}' (line {statement.line})")
    if units != 'microns':
        # Lambda-based values scale with the database unit, which the extraction section doesn't state.
        raise MagicExtractionError(f"Variant ({variant}) of style '{rules.style}' needs `units microns`, got "
                                   f"{units if units is not None else 'lambda-based units'}")
    if side_halo is None:
        raise MagicExtractionError(f"Variant ({variant}) of style '{rules.style}' has no sidehalo")
    return side_halo, tables.result(), tables.omitted


def import_corner_tables(path: Path, document: Dict[str, Any],
                         rules: MagicExtractionRules) -> Dict[str, Tuple[float, Dict[str, List[List[Any]]]]]:
    """
    The side halo and base tables of nominal, low and high: the nominal variant `()` and the source
    variants of the corner tables, which must agree for each corner. Every omission must apply.
    """
    expected = table_units()
    if expected != dict(_MICRON_UNITS):
        raise NotImplementedError(f'Converting {_MICRON_UNITS} to the table units {expected} is not implemented')
    text = path.read_text(encoding='utf-8')
    corners = {'nominal': [_NOMINAL_VARIANT], **{corner: list(document['source_variants'][corner])
                                                 for corner in ('low', 'high')}}
    result: Dict[str, Tuple[float, Dict[str, List[List[Any]]]]] = {}
    omitted = set()
    for corner, variants in corners.items():
        if not variants:
            raise MagicExtractionError(f'The corner tables name no source variants of {corner}')
        imported = []
        for variant in variants:
            side_halo, tables, omissions = import_variant(path, text, rules, variant)
            imported.append((variant, (side_halo, tables)))
            omitted.update(omissions)
        first_variant, first = imported[0]
        for variant, other in imported[1:]:
            if other != first:
                raise MagicExtractionError(f'Variants ({first_variant}) and ({variant}) of {corner} differ')
        result[corner] = first
    unused = [item.statement for item in rules.omissions if item.statement not in omitted]
    if unused:
        raise MagicExtractionError(f'Omission rules match no statement: {unused}')
    return result


def _candidate_dataset(dataset: TechnologyDataset, side_halo: float, tables: Dict[str, Any],
                       source_id: str, digest: str, identity: Optional[SourceIdentity]) -> TechnologyDataset:
    candidate = TechnologyDataset()
    candidate.CopyFrom(dataset)
    candidate.capacitance.side_halo = side_halo
    candidate.capacitance.capacitance.CopyFrom(build_corner_capacitance(tables))
    if identity is not None:
        _record_source(candidate.provenance, source_id, digest, identity)
    return candidate


def _record_source(provenance: TechnologyProvenance, source_id: str, digest: str, identity: SourceIdentity):
    for source in provenance.sources:
        if source.id == source_id:
            source.uri, source.revision, source.sha256 = identity.uri, identity.revision, identity.sha256
            source.options['preprocessed_sha256'] = digest


def write_candidate_catalog(base_catalog: Path, extract_path: Path, document: Dict[str, Any],
                            rules: MagicExtractionRules, out_dir: Path,
                            identity: Optional[SourceIdentity] = None) -> Path:
    """
    Write a copy of the base catalog to the new out_dir with the imported nominal, low and high
    capacitance datasets. Unchanged files keep their bytes. Returns the candidate catalog path.
    """
    validate_output_directory(out_dir)
    digest = hashlib.sha256(extract_path.read_bytes()).hexdigest()
    source = extraction_table_source(document)
    recorded = source.options.get('preprocessed_sha256')
    if identity is None and digest != recorded:
        raise MagicExtractionError(f'{extract_path} is not the recorded preprocessed source (SHA256 {recorded}): '
                                   'give the URI, revision and SHA256 of its upstream file')
    imported = import_corner_tables(extract_path, document, rules)
    contents = read_technology_catalog(base_catalog)
    if contents.catalog.technology_id != document['technology_id']:
        raise MagicExtractionError(f"{base_catalog} is a catalog of '{contents.catalog.technology_id}', "
                                   f"not of '{document['technology_id']}'")
    catalog = TechnologyCatalog()
    catalog.CopyFrom(contents.catalog)
    if identity is not None:
        _record_source(catalog.provenance, source.id, digest, identity)
    with tempfile.TemporaryDirectory(prefix='.kpex-magic-import-', dir=out_dir.parent) as temp:
        staging = Path(temp) / out_dir.name
        staging.mkdir()
        missing = sorted(set(imported) - {item.id for item in catalog.datasets
                                          if item.kind == TechnologyDatasetFile.CAPACITANCE})
        if missing:
            raise MagicExtractionError(f'{base_catalog} has no capacitance datasets {missing}')
        references = [catalog.shared, *(item.file for item in catalog.datasets)]
        for item in catalog.datasets:
            if item.kind != TechnologyDatasetFile.CAPACITANCE or item.id not in imported:
                continue
            side_halo, base = imported[item.id]
            tables = {**document['capacitance'][item.id], 'base': base}
            dataset = contents.datasets[(item.kind, item.id)]
            candidate = _candidate_dataset(dataset, side_halo, tables, source.id, digest, identity)
            # Rows of unordered tables may come in another order: keep the file of unchanged data.
            if compare_messages(dataset, candidate):
                data = serialize_message(candidate)
                _write(staging, item.file.path, data)
                item.file.sha256 = hashlib.sha256(data).hexdigest()
        for reference in references:
            target = staging.joinpath(*PurePosixPath(reference.path).parts)
            if not target.exists():
                _write(staging, reference.path, read_catalog_component(contents.path.parent, reference))
        catalog_path = staging / contents.path.name
        if catalog == contents.catalog:
            catalog_path.write_bytes(contents.path.read_bytes())
        else:
            catalog_path.write_bytes(serialize_message(catalog))
        read_technology_catalog(catalog_path)
        staging.rename(out_dir)
    return out_dir / contents.path.name


def _write(directory: Path, relative: str, data: bytes):
    path = directory.joinpath(*PurePosixPath(relative).parts)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as stream:
        stream.write(data)
