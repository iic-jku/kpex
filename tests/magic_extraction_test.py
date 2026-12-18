#! /usr/bin/env python3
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
Import of `MAGIC` extraction rows: a re-import of the recorded source changes nothing, and every
statement the KPEX tables cannot represent faithfully is rejected or deliberately omitted by a rule.
The decks are synthetic and small, written for these tests.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict, List

import allure
import pytest
from google.protobuf.json_format import MessageToDict

from kpex.common.artifacts import ArtifactError
from kpex.tech_diff import compare_catalogs, path_text
from kpex_protobuf.kpex.tech.tech_catalog_pb2 import TechnologyDataset
from kpex_protobuf.kpex.tech.tech_diff_pb2 import TechnologyChange
from scripts.gen_tech_pb import import_magic_extraction
from scripts.gen_tech_pb.corner_data import TABLE_DIRECTORY, read_corner_document
from scripts.gen_tech_pb.magic_extraction import (
    MagicExtractionRules, MagicExtractionError, MagicOmission, MagicTypes, SourceIdentity, import_corner_tables,
    import_variant, write_candidate_catalog,
)
from scripts.gen_tech_pb.magic_rules import magic_extraction_rules
from tests.common.tech_catalog import edit_dataset, small_catalog

RULES = MagicExtractionRules(
    style='ngspice',
    layers=((MagicTypes('m1', 'metal1'), ('met1',)), (MagicTypes('m2', 'metal2'), ('met2',))),
    omissions=(MagicOmission(('defaultareacap', 'm1', 'metal1', 'sub', 'well'), 'synthetic shielded row'),),
)

# Coefficients of the small test technology (tests/common/tech_catalog.py) for each variant.
SCALES = {'': 1.0, 'lc': 0.5, 'hc': 2.0}


def statements(scale: float) -> str:
    return f'''
 defaultsidewall    m1 metal1 {30 * scale} -0.01
 defaultareacap     m1 metal1 {10 * scale}
 defaultperimeter   m1 metal1 {20 * scale}
 defaultsidewall    m2 metal2 {30 * scale} -0.01
 defaultareacap     m2 metal2 {10 * scale}
 defaultperimeter   m2 metal2 {20 * scale}
 defaultoverlap     m2 metal2 m1 metal1 {50 * scale}
 defaultsideoverlap m1 metal1 m2 metal2 {60 * scale}
 defaultareacap     m1 metal1 sub well 7
'''


def deck(body: str = None, header: str = ' units microns\n sidehalo 8\n') -> str:
    if body is None:
        body = ''.join(f'variants ({name})\n{statements(scale)}' for name, scale in SCALES.items())
    return f'''# Synthetic extraction section
extract
 style other
 defaultareacap m9 metal9 1
 style ngspice variants (),(lc),(hc)
 cscale 1
 planeorder metal1 0
{header}{body}variants *
 resist m1/metal1 125
end
'''


def write_deck(directory: Path, text: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / 'test-extract.tech'
    path.write_text(text, encoding='utf-8')
    return path


def corner_document(deck_path: Path) -> Dict[str, Any]:
    digest = hashlib.sha256(deck_path.read_bytes()).hexdigest()

    def corner(scale: float) -> Dict[str, Any]:
        return {'base': {'substrates': [['met1', 10 * scale, 20 * scale], ['met2', 10 * scale, 20 * scale]],
                         'overlaps': [['met2', 'met1', 50 * scale]],
                         'sidewalls': [['met1', 30 * scale, -0.01], ['met2', 30 * scale, -0.01]],
                         'sideoverlaps': [['met1', 'met2', 60 * scale]]},
                'diffusion_projection': ['diff', ['diff']], 'mim': []}

    return {
        'schema_version': 1, 'technology_id': 'test-µm', 'side_halo': 8.0,
        'source_variants': {'low': ['lc'], 'high': ['hc']},
        'provenance': {'data_revision': 'test-1', 'sources': [
            {'id': 'extraction-table', 'description': 'Synthetic extraction section', 'uri': 'urn:kpex:test:deck',
             'revision': 'test-1', 'options': {'preprocessed_sha256': digest, 'area_unit': 'aF/um2'}}],
            'history': [{'revision': 'test-1', 'date': '2026-12-19', 'summary': 'Synthetic tables',
                         'reason': 'Test the import', 'source_ids': ['extraction-table']}]},
        'capacitance': {'nominal': corner(SCALES['']), 'low': corner(SCALES['lc']), 'high': corner(SCALES['hc'])},
    }


def deck_catalog(tmp_path: Path) -> Path:
    """The small test catalog with nominal, low and high capacitance datasets sourced from the deck."""
    path = small_catalog(tmp_path / 'base')

    def sourced(scale: float):
        def edit(dataset: TechnologyDataset):
            if all(source.id != 'extraction-table' for source in dataset.provenance.sources):
                dataset.provenance.sources.add(id='extraction-table', description='Synthetic extraction section',
                                               uri='urn:kpex:test:deck', revision='test-1')
            for row in dataset.capacitance.capacitance.substrates:
                row.area_capacitance, row.perimeter_capacitance = 10 * scale, 20 * scale
            for row in dataset.capacitance.capacitance.sidewalls:
                row.capacitance = 30 * scale
            dataset.capacitance.capacitance.overlaps[0].capacitance = 50 * scale
            dataset.capacitance.capacitance.sideoverlaps[0].capacitance = 60 * scale
        return edit

    for name, scale in (('nominal', SCALES['']), ('low', SCALES['lc']), ('high', SCALES['hc'])):
        edit_dataset(path, 'capacitance', sourced(scale), new_id=name)
    return path


def tree(directory: Path) -> Dict[str, bytes]:
    return {str(path.relative_to(directory)): path.read_bytes() for path in sorted(directory.rglob('*'))
            if path.is_file()}


@allure.feature('MAGIC import')
def test_reimporting_the_recorded_source_changes_no_file(tmp_path: Path):
    deck_path = write_deck(tmp_path, deck())
    base = deck_catalog(tmp_path)
    before = tree(base.parent)
    candidate = write_candidate_catalog(base, deck_path, corner_document(deck_path), RULES, tmp_path / 'candidate')
    assert tree(candidate.parent) == before
    assert tree(base.parent) == before
    assert list(compare_catalogs(base, candidate).changes) == []


@allure.feature('MAGIC import')
def test_a_changed_source_is_a_reviewable_candidate_with_its_new_identity(tmp_path: Path):
    deck_path = write_deck(tmp_path, deck())
    document = corner_document(deck_path)
    base = deck_catalog(tmp_path)
    changed = write_deck(tmp_path / 'new', deck().replace(' defaultoverlap     m2 metal2 m1 metal1 100.0',
                                                          ' defaultoverlap     m2 metal2 m1 metal1 99.0'))
    identity = SourceIdentity('urn:kpex:test:deck-2', 'test-2', 'ab' * 32)
    candidate = write_candidate_catalog(base, changed, document, RULES, tmp_path / 'candidate', identity)
    diff = compare_catalogs(base, candidate)
    data = [(path_text(change.path), change.before.number_value, change.after.number_value)
            for change in diff.changes if change.aspect == TechnologyChange.DATA]
    # Only the high corner, whose variant changed, has a different coefficient.
    assert data == [("datasets[kind='CAPACITANCE', id='high'].capacitance.capacitance"
                     ".overlaps[top_layer_name='met2', bottom_layer_name='met1'].capacitance", 100.0, 99.0)]
    digest = hashlib.sha256(changed.read_bytes()).hexdigest()
    for dataset_id in ('nominal', 'low', 'high'):
        source = f"datasets[kind='CAPACITANCE', id='{dataset_id}'].provenance.sources[id='extraction-table']"
        changes = {path_text(change.path): MessageToDict(change.after) for change in diff.changes
                   if path_text(change.path).startswith(source)}
        assert changes == {f'{source}.uri': 'urn:kpex:test:deck-2', f'{source}.revision': 'test-2',
                           f'{source}.sha256': 'ab' * 32, f"{source}.options[key='preprocessed_sha256']": digest}


@allure.feature('MAGIC import')
def test_another_source_or_technology_or_existing_directory_is_rejected(tmp_path: Path):
    deck_path = write_deck(tmp_path, deck())
    document = corner_document(deck_path)
    base = deck_catalog(tmp_path)
    changed = write_deck(tmp_path / 'new', deck() + '\n')
    with pytest.raises(MagicExtractionError, match='not the recorded preprocessed source'):
        write_candidate_catalog(base, changed, document, RULES, tmp_path / 'candidate')
    assert not (tmp_path / 'candidate').exists()
    other = corner_document(deck_path)
    other['technology_id'] = 'other'
    with pytest.raises(MagicExtractionError, match=r"is a catalog of 'test-µm', not of 'other'"):
        write_candidate_catalog(base, deck_path, other, RULES, tmp_path / 'candidate')
    assert not (tmp_path / 'candidate').exists()
    (tmp_path / 'existing').mkdir()
    with pytest.raises(ArtifactError, match='already exists'):
        write_candidate_catalog(base, deck_path, document, RULES, tmp_path / 'existing')
    assert list((tmp_path / 'existing').iterdir()) == []


@allure.feature('MAGIC import')
def test_rows_keep_directed_roles_zero_values_signed_offsets_and_projections(tmp_path: Path):
    rules = MagicExtractionRules('ngspice', (*RULES.layers, (MagicTypes('w1,w2', 'well'), ('nwell', 'pwell'))), ())
    body = '''variants (),(lc),(hc)
 defaultsideoverlap m1 metal1 m2 metal2 60
 defaultsideoverlap m2 metal2 m1 metal1 45
 defaultoverlap     m1 metal1 w1,w2 well 0
 defaultsidewall    m1 metal1 30 -0.5
 defaultsidewall    m2 metal2 3e1
'''
    side_halo, tables, omitted = import_variant(tmp_path, deck(body), rules, '')
    assert side_halo == 8.0
    assert omitted == []
    assert tables == {
        'substrates': [],
        # The first type list is the edge of a fringe row, and the upper plate of an overlap.
        'sideoverlaps': [['met1', 'met2', 60.0], ['met2', 'met1', 45.0]],
        'overlaps': [['met1', 'nwell', 0.0], ['met1', 'pwell', 0.0]],
        'sidewalls': [['met1', 30.0, -0.5], ['met2', 30.0, 0.0]],
    }


@allure.feature('MAGIC import')
def test_continuations_comments_and_variant_gates(tmp_path: Path):
    # Statements before the first gate and under `*` apply to every variant; a continued
    # line counts from its first line, and comment lines are no statements.
    body = ''' defaultareacap m1 metal1 \\
     10
variants (lc)
# defaultareacap m2 metal2 999
 defaultperimeter m1 metal1 5
variants (),(hc)
 defaultperimeter m1 metal1 20
'''
    for variant, perimeter in (('', 20.0), ('lc', 5.0), ('hc', 20.0)):
        _, tables, _ = import_variant(tmp_path, deck(body), RULES, variant)
        assert tables['substrates'] == [['met1', 10.0, perimeter]]


def rejection(body: str, header: str = ' units microns\n sidehalo 8\n') -> str:
    return deck(body, header)


@allure.feature('MAGIC import')
@pytest.mark.parametrize(('text', 'variant', 'message'), [
    # Lambda-based values scale with the database unit, which the section doesn't state.
    (rejection('', header=' sidehalo 8\n'), '', 'needs `units microns`, got lambda-based units'),
    (rejection('', header=' units lambda\n sidehalo 8\n'), '', 'needs `units microns`, got lambda'),
    (rejection('', header=' units microns\n'), '', 'has no sidehalo'),
    (rejection(' defaultareacap m1 metal1 {2*x}\n'), '', r"Unsupported value '\{2\*x\}' \(line 10\)"),
    (rejection(' defaultareacap m1 metal1 nan\n'), '', r"Unsupported value 'nan'"),
    (rejection(' defaultsidewall m1 metal1 inf\n'), '', r"Unsupported value 'inf'"),
    (rejection(' defaultoverlap m2 metal2 m1 metal1 50 2\n'), '', r'defaultoverlap takes 5 fields, got 6'),
    (rejection(' defaultsidewall m1 metal1\n'), '', r'defaultsidewall takes 3 or 4 fields, got 2'),
    (rejection(' areacap m1 metal1 5\n'), '', 'Unsupported statement .*explicit shielding'),
    (rejection(' defaultareacap m2 metal2 sub well 5\n'), '', 'Unsupported shielded defaultareacap'),
    (rejection(' fancycap m1 metal1 5\n'), '', r"Unknown statement 'fancycap' \(line 10\)"),
    (rejection(' defaultoverlap m3 metal3 m1 metal1 5\n defaultsidewall m3 metal3 1\n'), '',
     r'No KPEX layers for these type lists: m3 on metal3 \(line 10\)'),
    (rejection(' defaultareacap m1 metal1 1\n defaultareacap m1 metal1 1\n defaultperimeter m1 metal1 1\n'), '',
     'Lines 10 and 11 both define the area capacitance of met1'),
    (rejection(' defaultareacap m1 metal1 1\n'), '',
     'Line 10 gives the area capacitance of met1 without its perimeter'),
    (rejection(' defaultperimeter m1 metal1 1\n'), '', 'Line 10 gives the perimeter capacitance of met1 without'),
    (rejection('variants (typo)\n'), '', r"Variants \['typo'\] \(line 10\) are not declared by style 'ngspice'"),
    (rejection(''), 'si', r"Style 'ngspice' has no variant \(si\); its variants: \(\), \(hc\), \(lc\)"),
    ('extract\n style ngspice\n defaultareacap m1 metal1 \\', '', 'Line 3 continues past the end of the file'),
    ('extract\n style other\nend\n', '', "has no extraction style 'ngspice'; its styles: other"),
    ('tech\n test\nend\n', '', 'has no extract section'),
], ids=['no-units', 'lambda-units', 'no-halo', 'expression', 'nan', 'inf', 'extra-field', 'missing-field',
        'shield-types', 'shielded-default', 'unknown-keyword', 'unmapped-layer', 'duplicate', 'no-perimeter',
        'no-area', 'undeclared-variant', 'unknown-variant', 'open-continuation', 'unknown-style', 'no-section'])
def test_statements_the_tables_cannot_represent_are_rejected(text: str, variant: str, message: str,
                                                             tmp_path: Path):
    with pytest.raises(MagicExtractionError, match=message):
        import_variant(write_deck(tmp_path, text), text, RULES, variant)


@allure.feature('MAGIC import')
def test_two_type_lists_cannot_define_one_row(tmp_path: Path):
    rules = MagicExtractionRules('ngspice', (*RULES.layers, (MagicTypes('m1nonres', 'metal1'), ('met1',))), ())
    body = ' defaultoverlap m2 metal2 m1 metal1 50\n defaultoverlap m2 metal2 m1nonres metal1 51\n'
    with pytest.raises(MagicExtractionError, match=r"Lines 10 and 11 both define overlaps row \('met2', 'met1'\)"):
        import_variant(tmp_path, deck(body), rules, '')


@allure.feature('MAGIC import')
def test_corners_need_agreeing_variants_and_applicable_omissions(tmp_path: Path):
    deck_path = write_deck(tmp_path, deck())
    document = corner_document(deck_path)
    document['source_variants']['low'] = ['lc', 'hc']
    with pytest.raises(MagicExtractionError, match=r'Variants \(lc\) and \(hc\) of low differ'):
        import_corner_tables(deck_path, document, RULES)

    unused = MagicOmission(('defaultareacap', 'm2', 'metal2', 'x', 'well'), 'stale')
    stale = MagicExtractionRules(RULES.style, RULES.layers, (*RULES.omissions, unused))
    with pytest.raises(MagicExtractionError, match=r"Omission rules match no statement: \[\('defaultareacap', 'm2'"):
        import_corner_tables(deck_path, corner_document(deck_path), stale)


@allure.feature('MAGIC import')
def test_negative_coefficients_are_rejected_before_writing(tmp_path: Path):
    text = deck().replace(' defaultperimeter   m2 metal2 10.0', ' defaultperimeter   m2 metal2 -10.0')
    deck_path = write_deck(tmp_path, text)
    with pytest.raises(ValueError, match=r"substrates\[layer_name='met2'\]\.perimeter_capacitance is -10.0 aF/um"):
        write_candidate_catalog(deck_catalog(tmp_path), deck_path, corner_document(deck_path), RULES,
                                tmp_path / 'candidate')
    assert not (tmp_path / 'candidate').exists()


@allure.feature('MAGIC import')
def test_sky130a_rules_produce_exactly_the_layers_of_its_tables():
    # Without the upstream file, check the rules against the vocabulary of the committed tables:
    # a typo in a layer name or a missing type list would otherwise surface only at the next import.
    document = read_corner_document(TABLE_DIRECTORY / 'sky130A.json', 'sky130A')
    rules = magic_extraction_rules('sky130A')
    produced = {layer for _, layers in rules.layers for layer in layers}
    used = {name for corner in document['capacitance'].values() for rows in corner['base'].values()
            for row in rows for name in row if isinstance(name, str)}
    assert produced == used


@allure.feature('MAGIC import')
@pytest.mark.parametrize(('options', 'message'), [
    (['--source-uri', 'urn:x'], '--source-uri, --source-revision and --source-sha256 must be given together'),
    (['--source-uri', 'urn:x', '--source-revision', 'r', '--source-sha256', 'AB' * 32],
     '--source-sha256 must be 64 lowercase hexadecimal digits'),
], ids=['partial-identity', 'digest-format'])
def test_cli_checks_options_before_reading(options: List[str], message: str, tmp_path: Path,
                                           capsys: pytest.CaptureFixture):
    with pytest.raises(SystemExit) as exit:
        import_magic_extraction.main(['sky130A', str(tmp_path / 'missing.tech'), '--base-catalog',
                                      str(tmp_path / 'missing.pb.json'), '--out-dir', str(tmp_path / 'out'), *options])
    assert exit.value.code == 2
    assert message in capsys.readouterr().err


@allure.feature('MAGIC import')
def test_cli_lists_technologies_with_rules(tmp_path: Path, capsys: pytest.CaptureFixture):
    with pytest.raises(SystemExit) as exit:
        import_magic_extraction.main(['gf180mcuD', 'x.tech', '--base-catalog', 'c', '--out-dir', str(tmp_path / 'o')])
    assert exit.value.code == 2
    error = capsys.readouterr().err
    assert "invalid choice: 'gf180mcuD'" in error
    assert 'sky130A' in error


@allure.feature('MAGIC import')
def test_cli_rejects_an_existing_directory_before_reading(tmp_path: Path, capsys: pytest.CaptureFixture):
    code = import_magic_extraction.main(['sky130A', str(tmp_path / 'missing.tech'), '--base-catalog',
                                         str(tmp_path / 'missing.pb.json'), '--out-dir', str(tmp_path)])
    assert code == 2
    error = capsys.readouterr().err
    assert 'already exists' in error
    assert 'missing.tech' not in error
