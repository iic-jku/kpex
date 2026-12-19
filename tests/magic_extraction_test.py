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

from dataclasses import replace
import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional

import allure
import pytest
from google.protobuf.json_format import MessageToDict

from kpex.common.artifacts import ArtifactError
from kpex.tech_catalog import read_technology_catalog
from kpex.tech_diff import compare_catalogs, path_text
from kpex_protobuf.kpex.tech.process_parasitics_pb2 import CapacitanceInfo
from kpex_protobuf.kpex.tech.tech_catalog_pb2 import CapacitanceDataset, TechnologyDataset, TechnologyDatasetFile
from kpex_protobuf.kpex.tech.tech_diff_pb2 import TechnologyChange
from scripts.gen_tech_pb import export_magic_extraction, import_magic_extraction
from scripts.gen_tech_pb.corner_data import TABLE_DIRECTORY, build_corner_capacitance, read_corner_document
from scripts.gen_tech_pb.magic_extraction import (
    MagicExtractionRules, MagicExtractionError, MagicOmission, MagicTypes, SourceIdentity, check_style_name,
    export_style, import_corner_tables, import_variant, write_candidate_catalog, write_extraction_style,
)
from scripts.gen_tech_pb.magic_rules import magic_extraction_rules
from tests.common.tech_catalog import add_scenario, edit_dataset, small_catalog

RULES = MagicExtractionRules(
    style='ngspice',
    layers=((MagicTypes('m1', 'metal1'), ('met1',)), (MagicTypes('m2', 'metal2'), ('met2',))),
    omissions=(MagicOmission(('defaultareacap', 'm1', 'metal1', 'sub', 'well'), 'synthetic shielded row'),),
)

# Coefficients of the small test technology (tests/common/tech_catalog.py) for each variant.
SCALES = {'': 1.0, 'lc': 0.5, 'hc': 2.0}
# The upstream file of the synthetic deck, as the corner tables and the deck catalog record it.
SOURCE_URI, SOURCE_REVISION, SOURCE_SHA256 = 'urn:kpex:test:deck', 'test-1', 'cd' * 32
# The overlap coefficient of the high corner in a deck that changes it.
CHANGED_OVERLAP = (' defaultoverlap     m2 metal2 m1 metal1 100.0', ' defaultoverlap     m2 metal2 m1 metal1 99.0')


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
            {'id': 'extraction-table', 'description': 'Synthetic extraction section', 'uri': SOURCE_URI,
             'revision': SOURCE_REVISION, 'sha256': SOURCE_SHA256,
             'options': {'preprocessed_sha256': digest, 'area_unit': 'aF/um2'}}],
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
                                               uri=SOURCE_URI, revision=SOURCE_REVISION, sha256=SOURCE_SHA256)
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
    changed = write_deck(tmp_path / 'new', deck().replace(*CHANGED_OVERLAP))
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
def test_the_rows_come_from_the_bytes_that_the_recorded_digest_identifies(tmp_path: Path,
                                                                          monkeypatch: pytest.MonkeyPatch):
    # A deck that changes between hashing and parsing would give rows of a file that the candidate
    # doesn't cite. Changing it right after its bytes are read simulates that.
    deck_path = write_deck(tmp_path, deck())
    document = corner_document(deck_path)
    base = deck_catalog(tmp_path)
    read_bytes = Path.read_bytes

    def read_then_change(path: Path) -> bytes:
        data = read_bytes(path)
        if path == deck_path:
            path.write_text(deck().replace(*CHANGED_OVERLAP), encoding='utf-8')
        return data

    monkeypatch.setattr(Path, 'read_bytes', read_then_change)
    candidate = write_candidate_catalog(base, deck_path, document, RULES, tmp_path / 'candidate')
    monkeypatch.undo()
    assert CHANGED_OVERLAP[1] in deck_path.read_text(encoding='utf-8')
    assert list(compare_catalogs(base, candidate).changes) == []


@allure.feature('MAGIC import')
def test_reimporting_the_recorded_source_after_another_needs_its_identity(tmp_path: Path):
    # A candidate of another deck cites that deck. Re-importing the recorded deck into it must not keep
    # citing the other one: without an identity it is rejected, with one the provenance names it.
    deck_path = write_deck(tmp_path, deck())
    document = corner_document(deck_path)
    base = deck_catalog(tmp_path)
    changed = write_deck(tmp_path / 'new', deck().replace(*CHANGED_OVERLAP))
    other = write_candidate_catalog(base, changed, document, RULES, tmp_path / 'other',
                                    SourceIdentity('urn:kpex:test:deck-2', 'test-2', 'ab' * 32))
    with pytest.raises(MagicExtractionError, match=r"Capacitance dataset 'nominal' of .* cites urn:kpex:test:deck-2 "
                                                   r"\(revision test-2, SHA256 abab.*\) for 'extraction-table', "
                                                   r"not the recorded source"):
        write_candidate_catalog(other, deck_path, document, RULES, tmp_path / 'restored')
    assert not (tmp_path / 'restored').exists()

    restored = write_candidate_catalog(other, deck_path, document, RULES, tmp_path / 'restored',
                                       SourceIdentity(SOURCE_URI, SOURCE_REVISION, SOURCE_SHA256))
    assert [change for change in compare_catalogs(base, restored).changes
            if change.aspect == TechnologyChange.DATA] == []
    digest = hashlib.sha256(deck_path.read_bytes()).hexdigest()
    for dataset_id in ('nominal', 'low', 'high'):
        sources = read_technology_catalog(restored).datasets[(TechnologyDatasetFile.CAPACITANCE, dataset_id)] \
            .provenance.sources
        source = next(source for source in sources if source.id == 'extraction-table')
        assert (source.uri, source.revision, source.sha256, source.options['preprocessed_sha256']) == \
            (SOURCE_URI, SOURCE_REVISION, SOURCE_SHA256, digest)


@allure.feature('MAGIC import')
@pytest.mark.parametrize('identity', [None, SourceIdentity('urn:kpex:test:deck-2', 'test-2', 'ab' * 32)],
                         ids=['recorded', 'new'])
def test_imported_datasets_must_cite_the_source(identity: Optional[SourceIdentity], tmp_path: Path):
    # Rows from the deck in a dataset whose provenance doesn't name it would have no source.
    deck_path = write_deck(tmp_path, deck())
    base = deck_catalog(tmp_path)
    edit_dataset(base, 'capacitance', lambda d: d.provenance.sources.pop())
    deck_file = deck_path if identity is None else write_deck(tmp_path / 'new', deck().replace(*CHANGED_OVERLAP))
    with pytest.raises(MagicExtractionError, match=r"Capacitance dataset 'nominal' of .* needs exactly one "
                                                   r"'extraction-table' source, got 0"):
        write_candidate_catalog(base, deck_file, corner_document(deck_path), RULES, tmp_path / 'candidate', identity)
    assert not (tmp_path / 'candidate').exists()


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
        import_corner_tables(deck_path, deck_path.read_text(encoding='utf-8'), document, RULES)

    unused = MagicOmission(('defaultareacap', 'm2', 'metal2', 'x', 'well'), 'stale')
    stale = MagicExtractionRules(RULES.style, RULES.layers, (*RULES.omissions, unused))
    with pytest.raises(MagicExtractionError, match=r"Omission rules match no statement: \[\('defaultareacap', 'm2'"):
        import_corner_tables(deck_path, deck_path.read_text(encoding='utf-8'), corner_document(deck_path), stale)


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


def corner_dataset(document: Dict[str, Any], corner: str) -> CapacitanceDataset:
    """The capacitance dataset that the generator builds from the corner tables."""
    return CapacitanceDataset(side_halo=document['side_halo'],
                              capacitance=build_corner_capacitance(document['capacitance'][corner]))


def new_style(original: str, exported: str) -> List[str]:
    """The lines that the export inserted before the end of the extraction section."""
    before = original.rsplit('end\n', 1)[0]
    assert exported.startswith(before) and exported.endswith('\nend\n')
    return exported[len(before):-len('end\n')].splitlines()


@allure.feature('MAGIC export')
def test_exporting_a_scenario_adds_a_style_that_imports_as_its_table(tmp_path: Path):
    original = deck()
    deck_path = write_deck(tmp_path, original)
    base = deck_catalog(tmp_path)
    output = write_extraction_style(deck_path, base, 'nominal', corner_document(deck_path), RULES, '', 'kpex_test',
                                    tmp_path / 'out.tech')
    assert output == tmp_path / 'out.tech'
    exported = output.read_text(encoding='utf-8')
    assert deck_path.read_text(encoding='utf-8') == original
    assert import_variant(output, exported, replace(RULES, style='kpex_test'), '') \
        == import_variant(deck_path, original, RULES, '')
    digest = hashlib.sha256(base.read_bytes()).hexdigest()
    # The style copies the statements of the variant without its gates. The default rows get the
    # scenario's values, in the statement's form; an omitted statement keeps its upstream value.
    assert new_style(original, exported) == [
        '# Variant () of style ngspice with the capacitance rows of scenario nominal',
        f'# of catalog.pb.json, SHA256 {digest}, written by scripts.gen_tech_pb.export_magic_extraction',
        ' style kpex_test',
        ' cscale 1',
        ' planeorder metal1 0',
        ' units microns',
        ' sidehalo 8.0',
        ' defaultsidewall m1 metal1 30.0 -0.01',
        ' defaultareacap m1 metal1 10.0',
        ' defaultperimeter m1 metal1 20.0',
        ' defaultsidewall m2 metal2 30.0 -0.01',
        ' defaultareacap m2 metal2 10.0',
        ' defaultperimeter m2 metal2 20.0',
        ' defaultoverlap m2 metal2 m1 metal1 50.0',
        ' defaultsideoverlap m1 metal1 m2 metal2 60.0',
        '# Copied, not in the KPEX tables: synthetic shielded row',
        ' defaultareacap     m1 metal1 sub well 7',
        ' resist m1/metal1 125',
    ]


@allure.feature('MAGIC export')
def test_a_variant_exports_its_statements_with_the_values_of_the_scenario(tmp_path: Path):
    original = deck()
    deck_path = write_deck(tmp_path, original)
    base = deck_catalog(tmp_path)
    add_scenario(base, 'low-c', capacitance='low')
    output = write_extraction_style(deck_path, base, 'low-c', corner_document(deck_path), RULES, 'lc', 'kpex_lc',
                                    tmp_path / 'out.tech')
    exported = output.read_text(encoding='utf-8')
    assert import_variant(output, exported, replace(RULES, style='kpex_lc'), '') \
        == import_variant(deck_path, original, RULES, 'lc')
    lines = new_style(original, exported)
    assert ' defaultoverlap m2 metal2 m1 metal1 25.0' in lines
    assert not any(line.split()[0] == 'variants' for line in lines[2:])
    assert len([line for line in lines if line.startswith(' defaultsideoverlap')]) == 1


@allure.feature('MAGIC export')
def test_changed_values_zero_coefficients_and_offsets_keep_the_statement_form(tmp_path: Path):
    # A statement without an offset keeps its form for a zero offset and gains the offset otherwise,
    # so that the style reads back the table, also with a zero coefficient.
    body = 'variants (),(lc),(hc)\n defaultsidewall m1 metal1 30\n defaultsidewall m2 metal2 30\n'
    original = deck(body)
    document = corner_document(write_deck(tmp_path, original))
    table = CapacitanceInfo()
    table.sidewalls.add(layer_name='met1', capacitance=0.0, offset=0.0)
    table.sidewalls.add(layer_name='met2', capacitance=31.5, offset=0.5)
    dataset = CapacitanceDataset(side_halo=9.5, capacitance=table)
    exported = export_style(tmp_path, original, RULES, document, '', dataset, 'kpex_test', ())
    assert new_style(original, exported)[1:] == [
        ' cscale 1', ' planeorder metal1 0', ' units microns', ' sidehalo 9.5',
        ' defaultsidewall m1 metal1 0.0', ' defaultsidewall m2 metal2 31.5 0.5', ' resist m1/metal1 125']


@allure.feature('MAGIC export')
def test_rows_that_one_statement_sets_must_agree(tmp_path: Path):
    # The projection puts two layers in place of met2: the statements of met2 set both rows.
    original = deck()
    document = corner_document(write_deck(tmp_path, original))
    document['capacitance']['nominal']['diffusion_projection'] = ['met2', ['m2a', 'm2b']]
    dataset = corner_dataset(document, 'nominal')
    exported = export_style(tmp_path, original, RULES, document, '', dataset, 'kpex_test', ())
    assert ' defaultoverlap m2 metal2 m1 metal1 50.0' in new_style(original, exported)
    for row in dataset.capacitance.overlaps:
        if row.top_layer_name == 'm2a':
            row.capacitance = 49.0
    with pytest.raises(MagicExtractionError, match=r"Line 18 sets the overlaps rows \[\('m2a', 'met1'\), \('m2b', "
                                                   r"'met1'\)\] together, but the table has different values: "
                                                   r"\[\(49.0,\), \(50.0,\)\]"):
        export_style(tmp_path, original, RULES, document, '', dataset, 'kpex_test', ())


@allure.feature('MAGIC export')
def test_rows_that_the_style_cannot_express_are_rejected(tmp_path: Path):
    original = deck()
    document = corner_document(write_deck(tmp_path, original))
    missing = corner_dataset(document, 'nominal')
    del missing.capacitance.sideoverlaps[:]
    with pytest.raises(MagicExtractionError, match=r"The table has no sideoverlaps row \('met1', 'met2'\) "
                                                   r"\(line 19: defaultsideoverlap m1 metal1 m2 metal2 60.0\)"):
        export_style(tmp_path, original, RULES, document, '', missing, 'kpex_test', ())
    # A reversed pair is a row of its own, which no statement of the style sets.
    extra = corner_dataset(document, 'nominal')
    extra.capacitance.overlaps.add(top_layer_name='met1', bottom_layer_name='met2', capacitance=5.0)
    removed = r"removed overlaps\[top_layer_name='met1', bottom_layer_name='met2'\]"
    with pytest.raises(MagicExtractionError, match=r"(?s)cannot express the table.*would change it:\n" + removed):
        export_style(tmp_path, original, RULES, document, '', extra, 'kpex_test', ())


@allure.feature('MAGIC export')
@pytest.mark.parametrize('name', ['', '1x', 'a b', 'x-y', 'x(y)'])
def test_style_names_are_identifiers(name: str):
    with pytest.raises(MagicExtractionError, match='Invalid style name'):
        check_style_name(name)
    check_style_name('kpex_1')


@allure.feature('MAGIC export')
def test_export_rejects_existing_styles_unknown_corners_outputs_and_technologies(tmp_path: Path):
    original = deck()
    deck_path = write_deck(tmp_path, original)
    document = corner_document(deck_path)
    dataset = corner_dataset(document, 'nominal')
    for name in ('other', 'ngspice'):
        with pytest.raises(MagicExtractionError, match=f"already has a style '{name}'"):
            export_style(deck_path, original, RULES, document, '', dataset, name, ())
    document['source_variants']['high'] = ['lc']
    with pytest.raises(MagicExtractionError, match=r'Variant \(hc\) is the source of no corner table'):
        export_style(deck_path, original, RULES, document, 'hc', dataset, 'kpex_test', ())
    with pytest.raises(MagicExtractionError, match='has no end'):
        export_style(deck_path, original.replace('\nend\n', '\n'), RULES, document, '', dataset, 'kpex_test', ())
    base = deck_catalog(tmp_path)
    (tmp_path / 'out.tech').write_text('kept', encoding='utf-8')
    with pytest.raises(MagicExtractionError, match='already exists'):
        write_extraction_style(deck_path, base, 'nominal', document, RULES, '', 'kpex_test', tmp_path / 'out.tech')
    assert (tmp_path / 'out.tech').read_text(encoding='utf-8') == 'kept'
    document['technology_id'] = 'other'
    with pytest.raises(MagicExtractionError, match=r"is a catalog of 'test-µm', not of 'other'"):
        write_extraction_style(deck_path, base, 'nominal', document, RULES, '', 'kpex_test', tmp_path / 'new.tech')
    assert not (tmp_path / 'new.tech').exists()


@allure.feature('MAGIC export')
@pytest.mark.parametrize(('style_name', 'existing', 'message'), [
    ('kpex_test', True, 'already exists'),
    ('1x', False, "--style-name: Invalid style name '1x'"),
], ids=['existing-output', 'invalid-style'])
def test_export_cli_checks_options_before_reading(style_name: str, existing: bool, message: str, tmp_path: Path,
                                                  capsys: pytest.CaptureFixture):
    output = tmp_path / 'out.tech'
    if existing:
        output.write_text('kept', encoding='utf-8')
    with pytest.raises(SystemExit) as exit:
        export_magic_extraction.main(['sky130A', str(tmp_path / 'missing.tech'), '--catalog',
                                      str(tmp_path / 'c.pb.json'), '--scenario', 'nominal',
                                      '--style-name', style_name, '--output', str(output)])
    assert exit.value.code == 2
    error = capsys.readouterr().err
    assert message in error
    assert 'missing.tech' not in error
