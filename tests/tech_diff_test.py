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
Semantic technology diffs: a reviewer sees the rows, values and provenance that differ, matched by
their declared keys, and nothing for a reformatted or reordered file of unchanged data.
"""

from __future__ import annotations

import math
from pathlib import Path
import shutil
from typing import Callable, List, Tuple

import allure
import pytest

from kpex.common.artifacts import ProtobufEncoding, read_message
from kpex.kpex_cli import KpexCLI
from kpex.pdk_config import PDK
from kpex.tech_diff import change_text, compare_catalogs, compare_messages, path_text
from kpex.tech_info import TechDefError
from kpex_protobuf.kpex.tech.process_parasitics_pb2 import CapacitanceInfo
from kpex_protobuf.kpex.tech.process_stack_pb2 import ProcessStackInfo
from kpex_protobuf.kpex.tech.tech_catalog_pb2 import TechnologyCatalog, TechnologyDataset
from kpex_protobuf.kpex.tech.tech_diff_pb2 import TechnologyChange, TechnologyDiff
from tests.common.cli_runner import run_cli
from tests.common.tech_catalog import add_scenario, edit_dataset, read_catalog, small_catalog, write_message

DATASET = "datasets[kind='CAPACITANCE', id='nominal']"
CAPACITANCE = f'{DATASET}.capacitance'
OVERLAP = f"{CAPACITANCE}.capacitance.overlaps[top_layer_name='met2', bottom_layer_name='met1']"


def lines(diff: TechnologyDiff) -> List[str]:
    return [change_text(change, TechnologyCatalog.DESCRIPTOR) for change in diff.changes]


def catalog_pair(tmp_path: Path) -> Tuple[Path, Path]:
    """Two copies of one small catalog, each in its own directory, the second to edit."""
    base = small_catalog(tmp_path)
    candidate = tmp_path / 'candidate' / base.name
    shutil.copytree(base.parent, candidate.parent, ignore=shutil.ignore_patterns('candidate'))
    return base, candidate


def run_diff(*argv: str) -> Tuple[int, str]:
    return run_cli(KpexCLI().main, ['kpex', 'technology', 'diff', *argv])


@allure.feature('Technology diff')
@pytest.mark.parametrize('pdk', list(PDK), ids=str)
def test_a_bundled_catalog_has_no_differences_from_itself(pdk: PDK):
    path = Path(pdk.config.tech_catalog_path)
    diff = compare_catalogs(path, path)
    assert list(diff.changes) == []
    assert diff.base == diff.candidate
    assert diff.base.catalog_sha256


@allure.feature('Technology diff')
def test_reformatted_files_with_reordered_rows_are_semantically_equal(tmp_path: Path):
    # The file digests differ, the data doesn't: unordered tables match rows by their keys.
    base, candidate = catalog_pair(tmp_path)

    def reverse_rows(dataset: TechnologyDataset):
        capacitance = dataset.capacitance.capacitance
        for table in (capacitance.substrates, capacitance.overlaps, capacitance.sidewalls, capacitance.sideoverlaps):
            rows = list(table)[::-1]
            del table[:]
            table.extend(rows)

    edit_dataset(candidate, 'capacitance', reverse_rows)
    diff = compare_catalogs(base, candidate)
    assert lines(diff) == []
    assert diff.base.catalog_sha256 != diff.candidate.catalog_sha256


@allure.feature('Technology diff')
@pytest.mark.parametrize(('component', 'edit', 'expected'), [
    ('capacitance', lambda d: setattr(d.capacitance.capacitance.overlaps[0], 'capacitance', 51.0),
     f'changed {OVERLAP}.capacitance: 50.0 -> 51.0 aF/um2'),
    # An explicit zero is a value, not a missing row.
    ('capacitance', lambda d: setattr(d.capacitance.capacitance.sidewalls[0], 'capacitance', 0.0),
     f"changed {CAPACITANCE}.capacitance.sidewalls[layer_name='met1'].capacitance: 30.0 -> 0.0 aF"),
    # Sidewall offsets are signed: a sign change is a change of value.
    ('capacitance', lambda d: setattr(d.capacitance.capacitance.sidewalls[1], 'offset', 0.01),
     f"changed {CAPACITANCE}.capacitance.sidewalls[layer_name='met2'].offset: -0.01 -> 0.01 um"),
    ('capacitance', lambda d: setattr(d.capacitance, 'side_halo', 7.0),
     f'changed {CAPACITANCE}.side_halo: 8.0 -> 7.0 um'),
    ('resistance', lambda d: setattr(d.resistance.layers[1], 'resistance', 0.0),
     "changed datasets[kind='RESISTANCE', id='nominal'].resistance.layers[layer_name='met2'].resistance: "
     "100.0 -> 0.0 mOhm/sq"),
], ids=['coefficient', 'zero', 'offset-sign', 'side-halo', 'sheet-resistance'])
def test_a_changed_value_is_one_change_with_its_declared_unit(component: str, edit: Callable[[TechnologyDataset], None],
                                                              expected: str, tmp_path: Path):
    base, candidate = catalog_pair(tmp_path)
    edit_dataset(candidate, component, edit)
    diff = compare_catalogs(base, candidate)
    assert lines(diff) == [expected]
    assert [(change.kind, change.aspect) for change in diff.changes] == [(TechnologyChange.CHANGED,
                                                                          TechnologyChange.DATA)]


@allure.feature('Technology diff')
def test_a_reversed_layer_pair_is_a_different_row_and_zero_rows_are_listed(tmp_path: Path):
    # Key roles are directed: overlap of met1 over met2 is not that of met2 over met1, even with
    # the same coefficient. An added row with a zero coefficient still lists its zero.
    base, candidate = catalog_pair(tmp_path)

    def edit(dataset: TechnologyDataset):
        capacitance = dataset.capacitance.capacitance
        capacitance.overlaps[0].top_layer_name, capacitance.overlaps[0].bottom_layer_name = 'met1', 'met2'
        capacitance.sideoverlaps.add(in_layer_name='met2', out_layer_name='met1', capacitance=0.0)

    edit_dataset(candidate, 'capacitance', edit)
    diff = compare_catalogs(base, candidate)
    assert lines(diff) == [
        f"added {CAPACITANCE}.capacitance.overlaps[top_layer_name='met1', bottom_layer_name='met2']: "
        "capacitance=50.0 aF/um2",
        f'removed {OVERLAP}: capacitance=50.0 aF/um2',
        f"added {CAPACITANCE}.capacitance.sideoverlaps[in_layer_name='met2', out_layer_name='met1']: "
        "capacitance=0.0 aF/um",
    ]
    assert diff.changes[1].before.struct_value.fields['capacitance'].number_value == 50.0


@allure.feature('Technology diff')
def test_provenance_and_descriptions_are_separate_from_data(tmp_path: Path):
    # Everything within a provenance record is provenance, its descriptions included,
    # so that a reviewer can tell which changes can alter extraction results.
    base, candidate = catalog_pair(tmp_path)

    def edit(dataset: TechnologyDataset):
        dataset.description = 'Revised nominal capacitance data'
        provenance = dataset.provenance
        provenance.assumptions[0].description = 'Coefficients remain synthetic'
        provenance.data_revision = 'test-2'
        provenance.history.add(revision='test-2', date='2026-11-13', summary='Revise the description',
                               reason='Exercise provenance review', source_ids=['recipe'])

    edit_dataset(candidate, 'capacitance', edit)
    catalog = read_catalog(candidate)
    catalog.description = 'Revised synthetic test technology'
    write_message(candidate, catalog)
    diff = compare_catalogs(base, candidate)
    assert [(TechnologyChange.Aspect.Name(change.aspect), path_text(change.path)) for change in diff.changes] == [
        ('DESCRIPTION', 'description'),
        ('DESCRIPTION', f'{DATASET}.description'),
        ('PROVENANCE', f'{DATASET}.provenance.data_revision'),
        ('PROVENANCE', f"{DATASET}.provenance.assumptions[id='synthetic'].description"),
        ('PROVENANCE', f"{DATASET}.provenance.history[revision='test-2']"),
        ('PROVENANCE', f'{DATASET}.provenance.history'),
    ]
    assert lines(diff)[-2].endswith(": date='2026-11-13', summary='Revise the description', "
                                    "reason='Exercise provenance review', source_ids=['recipe'], references=[]")
    assert lines(diff)[-1] == f"changed {DATASET}.provenance.history: ['test-1'] -> ['test-1', 'test-2']"


@allure.feature('Technology diff')
def test_catalogs_compare_datasets_by_id_and_scenarios_by_selection(tmp_path: Path):
    # Catalog mode reports a dataset under a new ID as added. Scenario mode compares the data
    # that the two scenarios select, whatever the IDs, besides the scenarios' own fields.
    base, candidate = catalog_pair(tmp_path)
    edit_dataset(candidate, 'capacitance', lambda d: setattr(d.capacitance, 'side_halo', 7.0), new_id='alt')
    add_scenario(candidate, capacitance='alt', device_references='')

    assert [(change.kind, path_text(change.path)) for change in compare_catalogs(base, candidate).changes] == [
        (TechnologyChange.ADDED, "scenarios[id='alternate']"),
        (TechnologyChange.ADDED, "datasets[kind='CAPACITANCE', id='alt']"),
    ]

    diff = compare_catalogs(base, candidate, 'nominal', 'alternate')
    assert (diff.base.scenario.id, diff.candidate.scenario.id) == ('nominal', 'alternate')
    assert lines(diff)[:3] == [
        "changed scenarios.description: 'Existing nominal technology data' -> "
        "'Synthetic scenario, not PDK process data'",
        'changed scenarios.physical_stack_matches: true -> false',
        "changed datasets[kind='CAPACITANCE'].capacitance.side_halo: 8.0 -> 7.0 um",
    ]
    assert lines(diff)[3].startswith("removed datasets[kind='DEVICE_REFERENCES']: id='nominal', ")
    assert len(diff.changes) == 4

    # The same data under another ID is no difference between scenarios.
    catalog = read_catalog(candidate)
    catalog.scenarios[0].process_stack = 'nominal'
    catalog.scenarios[0].capacitance = 'renamed'
    write_message(candidate, catalog)
    edit_dataset(candidate, 'capacitance', lambda d: None, new_id='renamed')
    assert lines(compare_catalogs(base, candidate, 'nominal', 'nominal')) == []


@allure.feature('Technology diff')
def test_ordered_tables_report_a_reorder_and_unordered_tables_do_not():
    # The IC stack is ordered from the bottom up, so its order is data; overlap rows have no order.
    stack = ProcessStackInfo()
    for name in ('poly', 'met1', 'met2'):
        stack.layers.add(name=name)
    reordered = ProcessStackInfo()
    for name in ('poly', 'met2', 'met1'):
        reordered.layers.add(name=name)
    changes = compare_messages(stack, reordered)
    assert [change_text(change, ProcessStackInfo.DESCRIPTOR) for change in changes] == [
        "changed layers: ['poly', 'met1', 'met2'] -> ['poly', 'met2', 'met1']",
    ]

    capacitance = CapacitanceInfo()
    capacitance.overlaps.add(top_layer_name='met2', bottom_layer_name='met1', capacitance=1.0)
    capacitance.overlaps.add(top_layer_name='met3', bottom_layer_name='met2', capacitance=2.0)
    reversed_rows = CapacitanceInfo(overlaps=list(capacitance.overlaps)[::-1])
    assert compare_messages(capacitance, reversed_rows) == []


@allure.feature('Technology diff')
@pytest.mark.parametrize(('before', 'after'), [
    (('poly', 'met1'), ('insulator', 'poly', 'met1')),
    (('poly', 'met1'), ('poly', 'insulator', 'met1')),
    (('poly', 'met1'), ('poly', 'met1', 'insulator')),
    (('insulator', 'poly', 'met1'), ('poly', 'met1')),
    (('poly', 'met1', 'insulator'), ('poly', 'met1')),
], ids=['add-first', 'add-between', 'add-last', 'remove-first', 'remove-last'])
def test_ordered_tables_report_where_a_row_is_added_or_removed(before: Tuple[str, ...], after: Tuple[str, ...]):
    # The same dielectric below the first or above the last layer is a different stack. The row alone, which
    # is the same in both, can't tell them apart, so the whole sequence is reported. A pure reorder is above.
    def stack(names: Tuple[str, ...]) -> ProcessStackInfo:
        result = ProcessStackInfo()
        for name in names:
            result.layers.add(name=name)
        return result

    kind = 'added' if len(after) > len(before) else 'removed'
    assert [change_text(change, ProcessStackInfo.DESCRIPTOR) for change in compare_messages(stack(before),
                                                                                            stack(after))] == [
        f"{kind} layers[name='insulator']: layer_type='LAYER_TYPE_UNSPECIFIED'",
        f'changed layers: {list(before)} -> {list(after)}',
    ]


@allure.feature('Technology diff')
@pytest.mark.parametrize('encoding', list(ProtobufEncoding), ids=str)
@pytest.mark.parametrize(('before', 'after'), [(0, 1), (1, 0), (0, 0)], ids=['add-only', 'remove-only', 'empty'])
def test_cli_saves_the_key_sequence_of_an_ordered_table_without_rows(before: int, after: int,
                                                                     encoding: ProtobufEncoding, tmp_path: Path):
    # An ordered table without rows has an empty key sequence, which must still be a list in the report and its
    # text. Two rows and more are above; no rows on both sides is no change.
    def stack(count: int) -> Callable[[TechnologyDataset], None]:
        def edit(dataset: TechnologyDataset):
            dataset.process_stack.ClearField('layers')
            for index in range(count):
                layer = dataset.process_stack.layers.add(name=f'insulator{index}',
                                                         layer_type=ProcessStackInfo.LAYER_TYPE_SIMPLE_DIELECTRIC)
                layer.simple_dielectric_layer.dielectric_k = 4.0
        return edit

    base, candidate = catalog_pair(tmp_path)
    edit_dataset(base, 'process_stack', stack(before), new_id='unused')
    edit_dataset(candidate, 'process_stack', stack(after), new_id='unused')
    report = tmp_path / f'diff{encoding.suffix}'
    code, output = run_diff(str(base), str(candidate), '--report', str(report))
    assert code == 0, output
    saved = read_message(report, TechnologyDiff(), encoding=encoding)
    assert saved == compare_catalogs(base, candidate)
    if before == after:
        assert 'No semantic differences' in output
        assert list(saved.changes) == []
        return
    keys = [[f'insulator{index}' for index in range(count)] for count in (before, after)]
    assert (f"changed datasets[kind='PROCESS_STACK', id='unused'].process_stack.layers: {keys[0]} -> {keys[1]}"
            in output.splitlines())
    sequence = saved.changes[-1]
    assert [[item.string_value for item in side.list_value.values] for side in (sequence.before, sequence.after)] \
        == keys
    assert (sequence.before.WhichOneof('kind'), sequence.after.WhichOneof('kind')) == ('list_value', 'list_value')


@allure.feature('Technology diff')
def test_repeated_row_keys_cannot_be_compared():
    capacitance = CapacitanceInfo()
    for value in (1.0, 2.0):
        capacitance.overlaps.add(top_layer_name='met2', bottom_layer_name='met1', capacitance=value)
    with pytest.raises(TechDefError, match=r"Cannot compare overlaps\[top_layer_name='met2', "
                                           r"bottom_layer_name='met1'\]: its key fields repeat"):
        compare_messages(capacitance, CapacitanceInfo())


@allure.feature('Technology diff')
@pytest.mark.parametrize('encoding', list(ProtobufEncoding), ids=str)
def test_cli_lists_the_changes_and_saves_the_complete_diff(encoding: ProtobufEncoding, tmp_path: Path):
    base, candidate = catalog_pair(tmp_path)
    edit_dataset(candidate, 'capacitance', lambda d: setattr(d.capacitance.capacitance.overlaps[0], 'capacitance',
                                                             51.0))
    report = tmp_path / f'diff{encoding.suffix}'
    code, output = run_diff(str(base), str(candidate), '--report', str(report))
    # Differences are the result of a successful comparison, not an error.
    assert code == 0, output
    assert f'changed {OVERLAP}.capacitance: 50.0 -> 51.0 aF/um2' in output.splitlines()
    assert '1 change: 1 data, 0 provenance, 0 description' in output
    assert read_message(report, TechnologyDiff(), encoding=encoding) == compare_catalogs(base, candidate)


@allure.feature('Technology diff')
@pytest.mark.parametrize('value', [0.0, 51.0, -math.ulp(0.0), -1.0, math.inf, math.nan],
                         ids=['zero', 'finite', 'negative-subnormal', 'negative', 'inf', 'nan'])
@pytest.mark.parametrize('in_base', [True, False], ids=['changed', 'added'])
def test_cli_checks_the_values_of_datasets_that_no_scenario_selects(value: float, in_base: bool, tmp_path: Path):
    # Resolving a scenario checks only the datasets it selects; comparing catalogs reads the others too.
    # Infinity and NaN would also have no encoding in a JSON report. Zero is a valid coefficient.
    base, candidate = catalog_pair(tmp_path)
    if in_base:
        edit_dataset(base, 'capacitance', lambda d: None, new_id='unused')
    edit_dataset(candidate, 'capacitance',
                 lambda d: setattr(d.capacitance.capacitance.overlaps[0], 'capacitance', value), new_id='unused')
    report = tmp_path / 'diff.pb.json'
    code, output = run_diff(str(base), str(candidate), '--report', str(report))
    if math.isfinite(value) and value >= 0:
        assert code == 0, output
        assert read_message(report, TechnologyDiff()) == compare_catalogs(base, candidate)
        return
    assert code == 2, output
    assert "capacitance dataset 'unused' in " in output
    assert (f"capacitance.capacitance.overlaps[top_layer_name='met2', bottom_layer_name='met1'].capacitance "
            f"is {value!r} aF/um2; expected a finite value >= 0") in output
    assert not report.exists()


@allure.feature('Technology diff')
def test_cli_reports_identical_catalogs(tmp_path: Path):
    base, candidate = catalog_pair(tmp_path)
    code, output = run_diff(str(base), str(candidate))
    assert code == 0, output
    assert 'No semantic differences' in output


@allure.feature('Technology diff')
@pytest.mark.parametrize(('options', 'message'), [
    (['--base-scenario', 'nominal'], '--base-scenario and --candidate-scenario must be given together'),
    (['--candidate-scenario', 'nominal'], '--base-scenario and --candidate-scenario must be given together'),
    (['--report', 'diff.json'], 'valid are: .pb (pb), .pb.json (json)'),
], ids=['base-scenario-alone', 'candidate-scenario-alone', 'report-suffix'])
def test_cli_rejects_options_before_reading_catalogs(options: List[str], message: str, tmp_path: Path):
    # The catalogs don't exist: their errors would show if they were read first.
    code, output = run_diff(str(tmp_path / 'missing.pb.json'), str(tmp_path / 'missing.pb.json'), *options)
    assert code == 2, output
    assert message in output
    assert 'Cannot read technology data' not in output


@allure.feature('Technology diff')
def test_cli_leaves_an_existing_report_alone(tmp_path: Path):
    base, candidate = catalog_pair(tmp_path)
    report = tmp_path / 'diff.pb.json'
    report.write_text('previous review\n', encoding='utf-8')
    code, output = run_diff(str(base), str(candidate), '--report', str(report))
    assert code == 2, output
    assert 'already exists' in output
    assert report.read_text(encoding='utf-8') == 'previous review\n'


@allure.feature('Technology diff')
def test_cli_names_unknown_scenarios_and_invalid_catalogs(tmp_path: Path):
    base, candidate = catalog_pair(tmp_path)
    code, output = run_diff(str(base), str(candidate), '--base-scenario', 'nominal', '--candidate-scenario', 'typo')
    assert code == 2, output
    assert "Unknown scenario 'typo'" in output
    assert 'valid scenarios: nominal' in output

    missing = tmp_path / 'missing.pb.json'
    code, output = run_diff(str(base), str(missing))
    assert code == 2, output
    assert 'Cannot read technology data' in output
