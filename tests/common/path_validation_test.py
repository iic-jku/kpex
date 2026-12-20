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

import os
from pathlib import Path
from typing import List, Optional, Tuple
import unicodedata
from unittest.mock import patch
from uuid import uuid4

import allure
import pytest

from kpex.common.path_validation import (
    create_directory, create_file_directory, created_directories, lies_in, output_alias_problems, same_file,
    validate_files, write_destination
)
from tests.common.file_system import directory_the_os_creates, file_system_identifies, file_tree


@allure.parent_suite('Unit Tests')
@allure.tag('File Validation')
class TestFileValidation:
    def test_same_destination_before_creation(self, tmp_path: Path):
        destination = tmp_path / 'saved.pb'
        assert same_file(destination, tmp_path / 'future' / '..' / destination.name)
        assert not same_file(destination, tmp_path / 'netlist.spice')

    # NOTE: names in another case, Unicode normalization or with a trailing dot are one file where the file
    #       system doesn't tell them apart (case on macOS and Windows by default, normalization on macOS, the dot
    #       on Windows), else two, as on Linux: also before either exists, in a directory that exists or not yet
    #       (#804)
    @pytest.mark.parametrize('spelling', ['case', 'normalization', 'trailing-dot'])
    @pytest.mark.parametrize('directory', ['existing', 'new'])
    @pytest.mark.parametrize('first_exists', [False, True], ids=['new-file', 'existing-file'])
    def test_names_that_the_file_system_may_not_tell_apart(self, tmp_path: Path, spelling: str, directory: str,
                                                          first_exists: bool):
        other = {'case': str.upper,
                 'normalization': lambda name: unicodedata.normalize('NFD', name),
                 'trailing-dot': lambda name: name + '.'}[spelling]
        names = ('r\u00e9sultat', 'caf\u00e9_k25d_pex_result.pb')
        one_file = file_system_identifies(tmp_path, names[-1], other(names[-1]))
        first = tmp_path.joinpath(*names) if directory == 'new' else tmp_path / names[-1]
        second = tmp_path.joinpath(*map(other, names)) if directory == 'new' else tmp_path / other(names[-1])
        if first_exists:
            first.parent.mkdir(exist_ok=True)
            first.write_bytes(b'result')
        before = sorted(tmp_path.rglob('*'))
        assert same_file(first, second) == same_file(second, first) == one_file
        assert not same_file(first, second.with_name(other('netlist.spice')))
        assert sorted(tmp_path.rglob('*')) == before  # NOTE: also without a file left that asked the file system

    # NOTE: from 63 bytes below the longest names that file systems take (255 bytes on Linux, 255 UTF-16 units on
    #       macOS and Windows) to beyond it, where the run can't write a name, in both orders: a comparison by names
    #       longer by up to that, e.g. under a prefix, takes some of them for two files, and on macOS the netlist
    #       then replaced the result file (#804)
    @pytest.mark.parametrize('names', [('caf\u00e9.txt', 'CAF\u00c9.TXT'), ('caf\u00e9.txt', 'cafe\u0301.txt'),
                                       ('stra\u00dfe.txt', 'strasse.txt'), ('name.txt', 'name.txt.')],
                             ids=['case', 'normalization', 'case-folding', 'trailing-dot'])
    def test_long_names_that_the_file_system_may_not_tell_apart(self, tmp_path: Path, names: Tuple[str, str]):
        longest = max(len(name.encode('utf-8')) for name in names)
        for length in range(192, 258):
            padded = ['a' * (length - longest) + name for name in names]
            for first, second in (padded, padded[::-1]):
                one_file = file_system_identifies(tmp_path, first, second)
                assert same_file(tmp_path / first, tmp_path / second) == (one_file is not False), (length, one_file)
        assert list(tmp_path.iterdir()) == []  # NOTE: also without a directory left that asked the file system

    # NOTE: a sibling that shares the directory's name as a prefix and the parent are not in it; a link to it
    #       and a name with '..' are, also before the file below it exists. Through '..', the lexical parents
    #       of a name are no parents of its file: 'run/../file' is beside the directory, as is 'link/../file'
    #       on POSIX, where '..' follows the link, and on Windows, which drops 'link\..' first. Removing the
    #       directory removes a link in it, and the target of a link to a file in it, but neither a link to the
    #       directory from outside nor the target outside of a link in it. A link in a loop, which Path.resolve
    #       can't resolve up to Python 3.12 (#982), lies where it is
    @pytest.mark.parametrize('name, inside', [
        ('run', True), ('run/file', True), ('run/new/file', True), ('run/../run/file', True),
        ('link/file', True), ('run2/file', False), ('runfile', False), ('.', False), ('other/run', False),
        ('run/../file', False), ('run/new/../../file', False), ('link/../file', False),
        ('into', True), ('run/out', True), ('out', False), ('run/loop', True), ('loop', False),
    ])
    def test_path_lies_in_directory_by_any_name(self, tmp_path: Path, name: str, inside: bool):
        (tmp_path / 'run').mkdir()
        (tmp_path / 'run' / 'file').write_bytes(b'')
        (tmp_path / 'out').write_bytes(b'')
        (tmp_path / 'link').symlink_to(tmp_path / 'run', target_is_directory=True)
        (tmp_path / 'into').symlink_to(tmp_path / 'run' / 'file')
        (tmp_path / 'run' / 'out').symlink_to(tmp_path / 'out')
        for loop in (tmp_path / 'loop', tmp_path / 'run' / 'loop'):
            loop.symlink_to(loop.name)
        assert lies_in(tmp_path / name, tmp_path / 'run') == inside

    # NOTE: a link in a loop, which Path.resolve can't resolve up to Python 3.12 (#982), is the file of its name,
    #       also by another spelling, and no other one
    def test_link_loop_is_compared_by_its_name(self, tmp_path: Path):
        (tmp_path / 'run').mkdir()
        loop = tmp_path / 'run' / 'loop'
        loop.symlink_to(loop.name)
        (tmp_path / 'other').mkdir()
        assert same_file(loop, tmp_path / 'other' / '..' / 'run' / 'loop')
        assert output_alias_problems([('loop', loop)], [('other', tmp_path / 'other' / 'loop')]) == []
        assert output_alias_problems([('loop', loop)], [('input', tmp_path / 'run' / '.' / 'loop')]) == \
            ['loop would overwrite input']

    def test_write_destination_is_where_the_os_writes_through_link_and_parent_reference(self, tmp_path: Path):
        # NOTE: POSIX follows a symbolic link before `..`, which os.path.abspath drops, while Windows drops
        #       `link\..` from the name first; a link itself is replaced (#804)
        (tmp_path / 'dir' / 'child').mkdir(parents=True)
        link = tmp_path / 'link'
        link.symlink_to(tmp_path / 'dir' / 'child', target_is_directory=True)
        path = link / '..' / 'run.json'
        destination = write_destination(path)
        path.write_bytes(b'result')
        assert destination.is_file() and destination.read_bytes() == b'result'
        assert write_destination(link) == link.parent.resolve() / 'link'

    # NOTE: compared with what os.makedirs and the OS do in a copy of the tree: the directory where a file by the
    #       spelling goes, or a failure, and the directories that os.makedirs leaves, also where it fails. The
    #       spellings of #811: a symbolic link followed by '..', which POSIX follows first and Windows drops, an
    #       empty spelling, and '..' after a file or a symbolic link to nothing, also below a missing directory,
    #       which os.makedirs creates first, but which POSIX finds no directory for, unlike os.path.realpath
    @pytest.mark.parametrize('spelling', ['out', 'new/sub', 'new/../out', 'dir', 'dir/..', 'dir/../out',
                                          'link/../out', 'link/sub', '', 'file', 'file/sub', 'file/../out',
                                          'dangling/../out', 'missing/../file/../out'])
    def test_created_directory_is_where_the_os_writes(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                      spelling: str):
        oracle, tested = tmp_path / 'oracle', tmp_path / 'tested'
        for root in (oracle, tested):
            (root / 'dir' / 'child').mkdir(parents=True)
            (root / 'link').symlink_to(Path('dir', 'child'), target_is_directory=True)
            (root / 'dangling').symlink_to(Path('dir', 'removed'), target_is_directory=True)
            (root / 'file').touch()
        expected = directory_the_os_creates(oracle, spelling)
        monkeypatch.chdir(tested)
        if expected is None:
            with pytest.raises(OSError):
                create_directory(spelling)
        else:
            assert create_directory(spelling) == Path(os.path.realpath(tested)) / expected
        assert file_tree(tested) == file_tree(oracle)

    # NOTE: compared with the directories that os.makedirs adds to a copy of the tree, before the directory is
    #       created: the spellings of #811, a missing directory that the spelling leaves again, which POSIX
    #       creates and Windows doesn't, also before the name of one that exists or that it creates before, and '.' or a
    #       separator at the end. Where os.makedirs fails, it may have created some, which are among them
    @pytest.mark.parametrize('spelling', ['out', 'new/sub', 'new/../out', 'dir', 'dir/..', 'dir/../out',
                                          'link/../out', 'link/sub', '', 'file', 'file/sub', 'file/../out',
                                          'dangling/../out', 'missing/../file/../out', 'new/../dir/sub',
                                          'new/sub/../../new/other', 'new/./sub/', 'new/.', 'new/sub/..'])
    def test_created_directories_are_those_that_the_os_creates(self, tmp_path: Path,
                                                              monkeypatch: pytest.MonkeyPatch, spelling: str):
        oracle, tested = tmp_path / 'oracle', tmp_path / 'tested'
        for root in (oracle, tested):
            (root / 'dir' / 'child').mkdir(parents=True)
            (root / 'link').symlink_to(Path('dir', 'child'), target_is_directory=True)
            (root / 'dangling').symlink_to(Path('dir', 'removed'), target_is_directory=True)
            (root / 'file').touch()
        before = file_tree(oracle)
        created = directory_the_os_creates(oracle, spelling) is not None
        expected = [path for path in file_tree(oracle) if path not in before]
        monkeypatch.chdir(tested)
        directories = [path.relative_to(os.path.realpath(tested)) for path in created_directories(spelling)]
        assert len(set(directories)) == len(directories), directories
        if created:
            assert set(directories) == set(expected), spelling
        else:
            assert set(expected) <= set(directories), spelling
        assert file_tree(tested) == before

    # NOTE: compared with the OS, which writes a file by the spelling once create_file_directory created or found its
    #       directory, where write_destination then finds it too. The directories that it creates lie on the way to
    #       the file, none that the spelling leaves again with '..', where POSIX finds no directory, unlike
    #       os.makedirs, and the run may need a file by that name. Where it fails, the OS can't write the file by the
    #       spelling either, and nothing is created. A separator or '.' at the end names a directory, which Path
    #       drops. True and False mark spellings that the OS writes, or not, also on Windows, which drops a name with
    #       the '..' after it, None those that the OS decides (#814)
    @pytest.mark.parametrize('spelling, written', [
        ('run.json', True), ('new/sub/run.json', True), ('dir/../new/run.json', True), ('link/../run.json', True),
        ('missing/../run.json', None), ('file/../run.json', None), ('dangling/../run.json', None),
        ('missing/../new/run.json', None), ('dangling/run.json', False), ('link/', False), ('link/.', False),
        ('dir/..', False), ('', False)])
    def test_file_directory_is_where_the_os_writes_the_file(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                           spelling: str, written: Optional[bool]):
        (tmp_path / 'dir' / 'child').mkdir(parents=True)
        (tmp_path / 'link').symlink_to(Path('dir', 'child'), target_is_directory=True)
        (tmp_path / 'dangling').symlink_to(Path('dir', 'removed'), target_is_directory=True)
        (tmp_path / 'file').touch()
        monkeypatch.chdir(tmp_path)
        tree = file_tree(tmp_path)
        try:
            destination = create_file_directory(spelling)
        except OSError:
            assert written is not True
            assert file_tree(tmp_path) == tree
            with pytest.raises(OSError):
                open(spelling, 'x', encoding='utf-8').close()
            return
        assert written is not False
        created = set(file_tree(tmp_path)) - set(tree)
        assert all(Path(os.path.realpath(tmp_path), directory) in destination.parents for directory in created)
        assert write_destination(spelling) == destination
        with open(spelling, 'x', encoding='utf-8') as f:
            f.write('written')
        assert destination.read_text(encoding='utf-8') == 'written'

    def test_output_on_root_that_is_not_available_is_a_problem(self, tmp_path: Path):
        # NOTE: as a drive that is not available on Windows, which is its own parent: the search for an existing
        #       directory ends at the root, here also after a bounded number of steps, so that a regression fails
        #       rather than hangs
        output = tmp_path / 'results' / 'run.json'
        checked: List[Path] = []

        def exists(path: Path, **kwargs) -> bool:
            checked.append(path)
            if len(checked) > 100:
                raise AssertionError(f'searches beyond the root: {checked[-3:]}')
            return False

        with patch.object(os.path, 'exists', autospec=True, side_effect=exists):
            assert not same_file(output, tmp_path / 'other' / 'run.json')
            problems = output_alias_problems([(f'--out-result {output}', output)], [])
        assert problems == [f'--out-result {output} lies on {Path(output.anchor)}, which is not available']

    def test_new_paths_below_existing_root(self, tmp_path: Path):
        # NOTE: the search for an existing directory ends at the root, which exists
        missing = Path(tmp_path.anchor) / f'kpex-missing-{uuid4().hex}'
        assert same_file(missing / 'run' / 'run.json', missing / 'run' / 'sub' / '..' / 'run.json')
        assert not same_file(missing / 'run' / 'run.json', missing / 'run' / 'netlist.spice')
        assert output_alias_problems([(f'--out-result {missing}', missing / 'run' / 'run.json')], []) == []

    def test_identical_contents_in_distinct_files_are_distinct_destinations(self, tmp_path: Path):
        saved = tmp_path / 'saved.pb'
        copy = tmp_path / 'copy.pb'
        saved.write_bytes(b'capacitance')
        copy.write_bytes(saved.read_bytes())
        assert not same_file(saved, copy)

    # NOTE: a run writes an output under any name of the file, also one that differs from the name of
    #       the protected file, e.g. as a hard link
    @pytest.mark.parametrize('alias', ['same-path', 'other-spelling', 'hard-link'])
    def test_output_that_aliases_a_protected_file_is_a_problem(self, tmp_path: Path, alias: str):
        protected = tmp_path / 'design.lvsdb.gz'
        protected.write_bytes(b'LVS database')
        output = {'same-path': protected,
                  'other-spelling': tmp_path / 'sub' / '..' / protected.name,
                  'hard-link': tmp_path / 'netlist.spice'}[alias]
        if alias == 'hard-link':
            os.link(protected, output)
        assert output_alias_problems([(f'--out-netlist {output}', output)], [(f'--lvsdb {protected}', protected)]) \
               == [f'--out-netlist {output} would overwrite --lvsdb {protected}']

    def test_outputs_that_alias_each_other_are_a_problem(self, tmp_path: Path):
        # Neither exists yet: each would overwrite the other
        first, second = tmp_path / 'run.json', tmp_path / 'sub' / '..' / 'run.json'
        assert output_alias_problems([(f'--out-result {first}', first), (f'--out-netlist {second}', second)], []) \
               == [f'--out-netlist {second} would overwrite --out-result {first}']

    def test_distinct_files_are_no_problem(self, tmp_path: Path):
        # The same contents, of a copy, are another file
        protected, copy = tmp_path / 'design.lvsdb.gz', tmp_path / 'copy.lvsdb.gz'
        protected.write_bytes(b'LVS database')
        copy.write_bytes(protected.read_bytes())
        assert output_alias_problems([('--out-result run.json', tmp_path / 'run.json'),
                                      (f'--out-netlist {copy}', copy)], [(f'--lvsdb {protected}', protected)]) == []

    def test_mixed_paths_report_all_failures_and_keep_working_files(self, tmp_path: Path):
        first = tmp_path / 'first.bin'
        first.write_bytes(b'\x00\xff')
        empty = tmp_path / 'empty.bin'
        empty.touch()
        missing = tmp_path / 'missing.bin'
        result = validate_files([first, str(missing), tmp_path, str(empty)])
        # NOTE: the paths as Path, also those given as str
        assert result.working_files == [first, empty]
        assert [(failure.path, failure.reason) for failure in result.failures] == [
            (missing, 'File does not exist'), (tmp_path, 'Not a regular file')]

    @pytest.mark.parametrize('failure', [PermissionError('access denied'), OSError('read failed')])
    def test_unreadable_files_are_reported(self, tmp_path: Path, failure: OSError):
        path = tmp_path / 'unreadable'
        path.touch()
        # Simulate I/O failure independently of platform and test-user privileges.
        with patch('kpex.common.path_validation.open', side_effect=failure):
            result = validate_files([path])
        assert result.working_files == []
        assert len(result.failures) == 1
        assert result.failures[0].path == path
        assert result.failures[0].reason == f'Unreadable: {failure}'

    def test_empty_input_has_no_failures(self):
        result = validate_files([])
        assert result.working_files == []
        assert result.failures == []
