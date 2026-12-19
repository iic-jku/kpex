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
Exchange the default capacitance rows of a `MAGIC` extraction style with technology catalogs.

`MAGIC` states each coefficient for a list of layout types on a plane. The rules of a technology map
these type lists to KPEX layers and name the statements that are deliberately not exchanged.

The import writes a candidate: a copy of a validated catalog with re-imported nominal, low and high
capacitance datasets. Review it with `kpex technology diff`. The source catalog stays unchanged.
The export writes a copy of the extraction section with a new style, a variant of the rules' style
with the capacitance rows of a catalog scenario.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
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
from kpex.tech_diff import change_text, compare_messages
from kpex.tech_tables import row_key
from kpex_protobuf.kpex.tech.process_parasitics_pb2 import CapacitanceInfo
from kpex_protobuf.kpex.tech.tech_catalog_pb2 import (
    CapacitanceDataset, TechnologyCatalog, TechnologyDataset, TechnologyDatasetFile, TechnologyProvenance,
    TechnologySource,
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

    @property
    def table(self) -> Tuple[str, Tuple[str, ...]]:
        """The KPEX table of the statement's rows, and their value fields in the statement's order."""
        match self:
            case _Keyword.AREA:
                return 'substrates', ('area_capacitance',)
            case _Keyword.PERIMETER:
                return 'substrates', ('perimeter_capacitance',)
            case _Keyword.OVERLAP:
                return 'overlaps', ('capacitance',)
            case _Keyword.SIDEOVERLAP:
                return 'sideoverlaps', ('capacitance',)
            case _Keyword.SIDEWALL:
                return 'sidewalls', ('capacitance', 'offset')
            case _:
                raise NotImplementedError(f'The table of {self} is not implemented')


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
_STYLE_NAME: re.Pattern = re.compile(r'[A-Za-z][A-Za-z0-9_]*')


@dataclass(frozen=True)
class _Statement:
    line: int
    keyword: str
    fields: Tuple[str, ...]
    variants: Optional[FrozenSet[str]]  # None for all variants
    source: str  # The physical lines, with their continuation characters

    def text(self) -> str:
        return ' '.join((self.keyword, *self.fields))


@dataclass(frozen=True)
class _Section:
    """One style of the extraction section, and where the section ends."""
    styles: Tuple[str, ...]
    variants: FrozenSet[str]
    statements: Tuple[_Statement, ...]
    end_line: int


@dataclass(frozen=True)
class _LogicalLine:
    line: int
    tokens: Tuple[str, ...]
    source: str


def _logical_lines(text: str) -> List[_LogicalLine]:
    """Lines joined at a trailing backslash, by the number of their first line, without comment lines."""
    lines: List[_LogicalLine] = []
    pending: List[str] = []
    start = 0
    for number, line in enumerate(text.splitlines(), 1):
        if not pending:
            start = number
        pending.append(line)
        if line.rstrip().endswith('\\'):
            continue
        tokens = ' '.join(item.rstrip().removesuffix('\\') for item in pending).split()
        if tokens and not tokens[0].startswith('#'):
            lines.append(_LogicalLine(start, tuple(tokens), '\n'.join(pending)))
        pending = []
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


def _style_section(path: Path, text: str, style: str) -> _Section:
    in_section = False
    styles: List[str] = []
    declared: Optional[FrozenSet[str]] = None
    statements: List[_Statement] = []
    selected = False
    gate: Optional[FrozenSet[str]] = None
    end_line: Optional[int] = None
    for logical in _logical_lines(text):
        line, tokens = logical.line, list(logical.tokens)
        keyword = tokens[0]
        if not in_section:
            in_section = tokens == ['extract']
            continue
        if tokens == ['end']:
            end_line = line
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
        statements.append(_Statement(line, keyword, tuple(tokens[1:]), gate, logical.source))
    if not in_section:
        raise MagicExtractionError(f'{path} has no extract section')
    if declared is None:
        raise MagicExtractionError(f"{path} has no extraction style '{style}'; "
                                   f"its styles: {', '.join(styles) or 'none'}")
    if end_line is None:
        raise MagicExtractionError(f'The extract section of {path} has no end')
    return _Section(tuple(styles), declared, tuple(statements), end_line)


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

    def identity(self, statement: _Statement) -> Tuple[_Keyword, Tuple[str, ...]]:
        """The keyword of a statement, and its keyword with the type and plane fields, after checking its form."""
        keyword = _Keyword(statement.keyword)
        fields = statement.fields
        if len(fields) not in keyword.field_counts:
            counts = ' or '.join(map(str, sorted(keyword.field_counts)))
            raise MagicExtractionError(f'Unexpected fields (line {statement.line}): {keyword.value} takes '
                                       f'{counts} fields, got {len(fields)} in: {statement.text()}')
        identity = (keyword.value, *fields[:keyword.identity_length(len(fields))])
        if identity not in self.omissions and keyword in (_Keyword.AREA, _Keyword.PERIMETER) and len(fields) != 3:
            raise MagicExtractionError(f'Unsupported shielded {keyword.value} (line {statement.line}): '
                                       f'KPEX substrate rows have no shielding types, in: {statement.text()}')
        return keyword, identity

    def statement(self, statement: _Statement):
        keyword, identity = self.identity(statement)
        if identity in self.omissions:
            self.omitted.append(identity)
            return
        fields = statement.fields
        values = [_number(text, statement) for text in fields[len(identity) - 1:]]
        match keyword:
            case _Keyword.AREA | _Keyword.PERIMETER:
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

    def check_mapped(self):
        if self.unmapped:
            raise MagicExtractionError('No KPEX layers for these type lists: ' + ', '.join(
                f'{key.types} on {key.plane} (line {line})' for key, line in self.unmapped.items()))

    def result(self) -> Dict[str, List[List[Any]]]:
        self.check_mapped()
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


def _variant_statements(section: _Section, style: str, variant: str) -> List[_Statement]:
    if variant not in section.variants:
        raise MagicExtractionError(f"Style '{style}' has no variant ({variant}); its variants: "
                                   + ', '.join(f'({name})' for name in sorted(section.variants)))
    return [statement for statement in section.statements
            if statement.variants is None or variant in statement.variants]


def import_variant(path: Path, text: str, rules: MagicExtractionRules,
                   variant: str) -> Tuple[float, Dict[str, List[List[Any]]], List[Tuple[str, ...]]]:
    """The side halo, base tables and omitted statements of one variant of the rules' style."""
    tables = _Tables(rules)
    units: Optional[str] = None
    side_halo: Optional[float] = None
    for statement in _variant_statements(_style_section(path, text, rules.style), rules.style, variant):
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


def import_corner_tables(path: Path, text: str, document: Dict[str, Any],
                         rules: MagicExtractionRules) -> Dict[str, Tuple[float, Dict[str, List[List[Any]]]]]:
    """
    The side halo and base tables of nominal, low and high from the text of path: the nominal variant
    `()` and the source variants of the corner tables, which must agree for each corner. Every
    omission must apply.
    """
    expected = table_units()
    if expected != dict(_MICRON_UNITS):
        raise NotImplementedError(f'Converting {_MICRON_UNITS} to the table units {expected} is not implemented')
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


def check_style_name(name: str):
    if _STYLE_NAME.fullmatch(name) is None:
        raise MagicExtractionError(f'Invalid style name {name!r}: expected a letter, then letters, digits or _')


def _number_text(value: float) -> str:
    return repr(float(value))


def _variant_corner(document: Dict[str, Any], variant: str) -> str:
    """The corner whose tables a variant gives: nominal for `()`, else the corner that names it a source variant."""
    if variant == _NOMINAL_VARIANT:
        return 'nominal'
    corners = [corner for corner, variants in document['source_variants'].items() if variant in variants]
    if len(corners) != 1:
        sources = sorted({name for variants in document['source_variants'].values() for name in variants})
        raise MagicExtractionError(f'Variant ({variant}) is the source of no corner table; the nominal variant () '
                                   f'and the source variants: {", ".join(f"({name})" for name in sources)}')
    return corners[0]


class _StyleExport:
    """
    The statements of a new style with the values of a capacitance table. A statement sets all its rows
    together, also the rows of the layers that the diffusion projection of the corner tables puts in
    place of the projected layer.
    """

    def __init__(self, rules: MagicExtractionRules, capacitance: CapacitanceInfo, projection: Sequence[Any]):
        self.names = _Tables(rules)
        self.projected, self.extracted = projection[0], tuple(projection[1])
        self.rows = {table: {row_key(row): row for row in getattr(capacitance, table)}
                     for table in ('substrates', 'overlaps', 'sidewalls', 'sideoverlaps')}
        self.missing: List[str] = []

    def layers(self, types: str, plane: str, line: int) -> List[str]:
        return [name for layer in self.names.names(types, plane, line)
                for name in (self.extracted if layer == self.projected else (layer,))]

    def statement(self, statement: _Statement) -> List[str]:
        keyword, identity = self.names.identity(statement)
        omission = self.names.omissions.get(identity)
        if omission is not None:
            return [f'# Copied, not in the KPEX tables: {omission.reason}', statement.source]
        fields = statement.fields
        first = self.layers(fields[0], fields[1], statement.line)
        if keyword in (_Keyword.OVERLAP, _Keyword.SIDEOVERLAP):
            second = self.layers(fields[2], fields[3], statement.line)
            keys = [(upper, lower) for upper in first for lower in second]
        else:
            keys = [(layer,) for layer in first]
        table, value_fields = keyword.table
        values = {}
        for key in keys:
            row = self.rows[table].get(key)
            if row is None:
                self.missing.append(f'{table} row {key} (line {statement.line}: {statement.text()})')
            else:
                values[key] = tuple(getattr(row, name) for name in value_fields)
        if len(set(values.values())) > 1:
            raise MagicExtractionError(f'Line {statement.line} sets the {table} rows {list(values)} together, '
                                       f'but the table has different values: {list(values.values())}')
        if not values:
            return []
        value = next(iter(values.values()))
        if keyword is _Keyword.SIDEWALL and len(fields) == 3 and value[1] == 0:
            value = value[:1]  # Keep the form of a statement without an offset.
        return [' ' + ' '.join((*identity, *map(_number_text, value)))]


def export_style(path: Path, text: str, rules: MagicExtractionRules, document: Dict[str, Any], variant: str,
                 capacitance: CapacitanceDataset, style_name: str, comments: Sequence[str]) -> str:
    """
    The extraction section with a new style before its end: the statements of one variant of the rules'
    style, with the side halo and the default capacitance rows of the dataset. Importing the new style
    with the projections of the variant's corner must give the dataset's table: rows that the style
    cannot express are rejected.
    """
    section = _style_section(path, text, rules.style)
    check_style_name(style_name)
    if style_name in section.styles:
        raise MagicExtractionError(f"{path} already has a style '{style_name}'")
    corner = _variant_corner(document, variant)
    export = _StyleExport(rules, capacitance.capacitance, document['capacitance'][corner]['diffusion_projection'])
    lines = [*(f'# {comment}' for comment in comments), f' style {style_name}']
    for statement in _variant_statements(section, rules.style, variant):
        if statement.keyword == 'sidehalo':
            lines.append(f' sidehalo {_number_text(capacitance.side_halo)}')
        elif statement.keyword in _UNSUPPORTED_KEYWORDS:
            raise MagicExtractionError(f'Unsupported statement (line {statement.line}): KPEX tables have no '
                                       f'coefficients for explicit shielding types, in: {statement.text()}')
        elif statement.keyword in (keyword.value for keyword in _Keyword):
            lines.extend(export.statement(statement))
        elif statement.keyword == 'units' or statement.keyword in _IGNORED_KEYWORDS:
            lines.append(statement.source)
        else:
            raise MagicExtractionError(f"Unknown statement '{statement.keyword}' (line {statement.line})")
    export.names.check_mapped()
    if export.missing:
        raise MagicExtractionError('The table has no ' + '; no '.join(export.missing))
    source_lines = text.splitlines()
    position = section.end_line - 1
    result = '\n'.join((*source_lines[:position], *lines, *source_lines[position:])) + '\n'
    side_halo, base, _ = import_variant(path, result, replace(rules, style=style_name), _NOMINAL_VARIANT)
    expressed = build_corner_capacitance({**document['capacitance'][corner], 'base': base})
    differences = compare_messages(capacitance.capacitance, expressed)
    if differences:
        raise MagicExtractionError(
            f'Style {style_name} cannot express the table: importing it with the projections of the {corner} '
            'corner tables would change it:\n'
            + '\n'.join(change_text(change, CapacitanceInfo.DESCRIPTOR) for change in differences))
    if side_halo != capacitance.side_halo:
        raise NotImplementedError(f'Exporting side halo {capacitance.side_halo} gave {side_halo}')
    return result


def write_extraction_style(extract_path: Path, catalog_path: Path, scenario_id: str, document: Dict[str, Any],
                           rules: MagicExtractionRules, variant: str, style_name: str, output: Path) -> Path:
    """
    Write a copy of the extraction section with a new style, the rules' style and variant with the
    capacitance rows of a scenario. Returns the written path.
    """
    if output.exists():
        raise MagicExtractionError(f'{output} already exists')
    contents = read_technology_catalog(catalog_path)
    if contents.catalog.technology_id != document['technology_id']:
        raise MagicExtractionError(f"{catalog_path} is a catalog of '{contents.catalog.technology_id}', "
                                   f"not of '{document['technology_id']}'")
    scenario = contents.scenario(scenario_id)
    if not scenario.capacitance:
        raise MagicExtractionError(f"Scenario '{scenario_id}' of {catalog_path} has no capacitance dataset")
    dataset = contents.datasets[(TechnologyDatasetFile.CAPACITANCE, scenario.capacitance)]
    source = extract_path.read_bytes()
    comments = (
        f'Variant ({variant}) of style {rules.style} with the capacitance rows of scenario {scenario_id}',
        f'of {contents.path.name}, SHA256 {contents.sha256}, written by scripts.gen_tech_pb.export_magic_extraction',
    )
    text = export_style(extract_path, source.decode('utf-8'), rules, document, variant, dataset.capacitance,
                        style_name, comments)
    with output.open('x', encoding='utf-8', newline='\n') as stream:
        stream.write(text)
    return output


def _source_entries(provenance: TechnologyProvenance, source_id: str, where: str,
                    required: bool) -> List[TechnologySource]:
    """The provenance's entry for the source, if any; an imported dataset must cite it exactly once."""
    entries = [source for source in provenance.sources if source.id == source_id]
    if len(entries) > 1 or (required and not entries):
        raise MagicExtractionError(f"{where} needs exactly one '{source_id}' source, got {len(entries)}")
    return entries


def _check_recorded_source(entry: TechnologySource, recorded: TechnologySource, digest: str, where: str,
                           extract_path: Path):
    # Without a new identity, the base must already cite the recorded source: it would otherwise keep
    # attributing the imported rows to another file.
    cited = entry.options.get('preprocessed_sha256')
    if (entry.uri, entry.revision, entry.sha256) != (recorded.uri, recorded.revision, recorded.sha256) \
            or cited not in (None, digest):
        raise MagicExtractionError(
            f"{where} cites {entry.uri} (revision {entry.revision}, SHA256 {entry.sha256 or 'unknown'}, preprocessed "
            f"SHA256 {cited or 'unknown'}) for '{entry.id}', not the recorded source: give the URI, revision and "
            f"SHA256 of the upstream file of {extract_path}")


def _record_source(entry: TechnologySource, digest: str, identity: SourceIdentity):
    entry.uri, entry.revision, entry.sha256 = identity.uri, identity.revision, identity.sha256
    entry.options['preprocessed_sha256'] = digest


def write_candidate_catalog(base_catalog: Path, extract_path: Path, document: Dict[str, Any],
                            rules: MagicExtractionRules, out_dir: Path,
                            identity: Optional[SourceIdentity] = None) -> Path:
    """
    Write a copy of the base catalog to the new out_dir with the imported nominal, low and high
    capacitance datasets. Unchanged files keep their bytes. Returns the candidate catalog path.
    """
    validate_output_directory(out_dir)
    # The digest and the rows come from the same bytes, read once: a file that changes meanwhile
    # can't give rows that the recorded digest doesn't identify.
    source_bytes = extract_path.read_bytes()
    digest = hashlib.sha256(source_bytes).hexdigest()
    source = extraction_table_source(document)
    recorded = source.options.get('preprocessed_sha256')
    if identity is None and digest != recorded:
        raise MagicExtractionError(f'{extract_path} is not the recorded preprocessed source (SHA256 {recorded}): '
                                   'give the URI, revision and SHA256 of its upstream file')
    imported = import_corner_tables(extract_path, source_bytes.decode('utf-8'), document, rules)
    contents = read_technology_catalog(base_catalog)
    if contents.catalog.technology_id != document['technology_id']:
        raise MagicExtractionError(f"{base_catalog} is a catalog of '{contents.catalog.technology_id}', "
                                   f"not of '{document['technology_id']}'")
    catalog = TechnologyCatalog()
    catalog.CopyFrom(contents.catalog)
    missing = sorted(set(imported) - {item.id for item in catalog.datasets
                                      if item.kind == TechnologyDatasetFile.CAPACITANCE})
    if missing:
        raise MagicExtractionError(f'{base_catalog} has no capacitance datasets {missing}')
    # The catalog's own provenance may list the source as well, the imported datasets must.
    where = f'The provenance of {base_catalog}'
    entries = [(entry, where) for entry in _source_entries(catalog.provenance, source.id, where, False)]
    candidates: Dict[str, TechnologyDataset] = {}
    for dataset_id in imported:
        candidate = TechnologyDataset()
        candidate.CopyFrom(contents.datasets[(TechnologyDatasetFile.CAPACITANCE, dataset_id)])
        where = f"Capacitance dataset '{dataset_id}' of {base_catalog}"
        entries.extend((entry, where) for entry in _source_entries(candidate.provenance, source.id, where, True))
        candidates[dataset_id] = candidate
    for entry, where in entries:
        if identity is None:
            _check_recorded_source(entry, source, digest, where, extract_path)
        else:
            _record_source(entry, digest, identity)
    with tempfile.TemporaryDirectory(prefix='.kpex-magic-import-', dir=out_dir.parent) as temp:
        staging = Path(temp) / out_dir.name
        staging.mkdir()
        references = [catalog.shared, *(item.file for item in catalog.datasets)]
        for item in catalog.datasets:
            if item.kind != TechnologyDatasetFile.CAPACITANCE or item.id not in imported:
                continue
            side_halo, base = imported[item.id]
            dataset, candidate = contents.datasets[(item.kind, item.id)], candidates[item.id]
            candidate.capacitance.side_halo = side_halo
            candidate.capacitance.capacitance.CopyFrom(
                build_corner_capacitance({**document['capacitance'][item.id], 'base': base}))
            # Rows of unordered tables may come in another order: keep the file of unchanged data.
            if compare_messages(dataset, candidate):
                serialized = serialize_message(candidate)
                _write(staging, item.file.path, serialized)
                item.file.sha256 = hashlib.sha256(serialized).hexdigest()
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
