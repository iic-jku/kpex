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

"""Fast archive fixtures for generated package files and required wheel artifacts."""

from __future__ import annotations

import importlib.util
import io
from pathlib import Path
import stat
import sys
import tarfile
from types import ModuleType
from zipfile import ZipFile, ZipInfo

import pytest

from tests.common.build_scripts import REPO_DIR, kpex_symlinks


@pytest.fixture
def verifier(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.setitem(sys.modules, 'kpex_symlinks', kpex_symlinks())
    path = Path(REPO_DIR) / 'scripts/build/verify_dist.py'
    spec = importlib.util.spec_from_file_location('verify_dist', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def generated_wheel(path: Path):
    with ZipFile(path, 'w') as archive:
        archive.writestr('kpex_protobuf/tech/catalog.pb.json', '{}')
        archive.writestr('kpex_protobuf/kpex/result_pb2.py', '# generated')


@pytest.mark.parametrize('sdist_present', [False, True], ids=['empty', 'sdist-only'])
def test_verifier_requires_wheel_even_when_sdist_exists(
        tmp_path: Path, verifier: ModuleType, capsys: pytest.CaptureFixture[str], sdist_present: bool):
    if sdist_present:
        with tarfile.open(tmp_path / 'kpex-test.tar.gz', 'w:gz') as archive:
            member = tarfile.TarInfo('kpex-test/README.md')
            member.size = 1
            archive.addfile(member, io.BytesIO(b'x'))
    assert verifier.main(['verify_dist.py', str(tmp_path)]) == 1
    assert 'no wheel' in capsys.readouterr().out


@pytest.mark.parametrize('missing_suffix', ['.pb.json', '_pb2.py'])
def test_generated_file_types_are_independently_required(
        tmp_path: Path, verifier: ModuleType, missing_suffix: str):
    path = tmp_path / 'kpex-test.whl'
    present_suffix = '_pb2.py' if missing_suffix == '.pb.json' else '.pb.json'
    with ZipFile(path, 'w') as archive:
        archive.writestr('kpex_protobuf/only' + present_suffix, 'data')
    errors = verifier.verify_wheel(path, [], {})
    assert len(errors) == 1
    assert 'missing regular generated ' + missing_suffix in errors[0]


@pytest.mark.parametrize('package_path', ['kpex_protobuf', 'data/purelib/kpex_protobuf'])
@pytest.mark.parametrize('creator, attributes', [
    pytest.param(0, stat.FILE_ATTRIBUTE_ARCHIVE, id='windows'),
    pytest.param(3, (stat.S_IFREG | 0o644) << 16, id='unix'),
])
def test_regular_generated_members_allow_platform_metadata_and_nested_packages(
        tmp_path: Path, verifier: ModuleType, package_path: str, creator: int, attributes: int):
    path = tmp_path / 'kpex-test.whl'
    with ZipFile(path, 'w') as archive:
        for name in ['tech/catalog.pb.json', 'kpex/result_pb2.py']:
            member = ZipInfo(f'{package_path}/{name}')
            member.create_system = creator
            member.external_attr = attributes
            archive.writestr(member, 'data')
    assert verifier.verify_wheel(path, [], {}) == []


@pytest.mark.parametrize('member_name, creator, attributes', [
    pytest.param('kpex_protobuf_similar/fake_pb2.py', 0, stat.FILE_ATTRIBUTE_ARCHIVE, id='package-suffix'),
    pytest.param('similar_kpex_protobuf/fake_pb2.py', 0, stat.FILE_ATTRIBUTE_ARCHIVE, id='package-prefix'),
    pytest.param('kpex_protobuf.py/fake_pb2.py', 0, stat.FILE_ATTRIBUTE_ARCHIVE, id='package-extension'),
    pytest.param('kpex_protobuf/fake_pb2.py/not_generated.py', 0, stat.FILE_ATTRIBUTE_ARCHIVE, id='suffix-on-directory'),
    pytest.param('kpex_protobuf/fake_pb2.py/', 0, stat.FILE_ATTRIBUTE_ARCHIVE, id='directory-name'),
    pytest.param('kpex_protobuf/fake_pb2.py', 3, (stat.S_IFDIR | 0o755) << 16, id='unix-directory'),
    pytest.param('kpex_protobuf/fake_pb2.py', 0, stat.FILE_ATTRIBUTE_DIRECTORY,
                 id='dos-directory'),
    pytest.param('kpex_protobuf/fake_pb2.py', 3, (stat.S_IFLNK | 0o777) << 16, id='symlink'),
    pytest.param('kpex_protobuf/fake_pb2.py', 3, (stat.S_IFIFO | 0o644) << 16, id='special-file'),
])
def test_invalid_members_cannot_supply_generated_module(
        tmp_path: Path, verifier: ModuleType, member_name: str, creator: int, attributes: int):
    # Names and type metadata are independent: a .py name alone proves neither
    # package membership nor that Python can load a regular generated file.
    path = tmp_path / 'kpex-test.whl'
    with ZipFile(path, 'w') as archive:
        archive.writestr('kpex_protobuf/catalog.pb.json', '{}')
        member = ZipInfo(member_name)
        member.create_system = creator
        member.external_attr = attributes
        archive.writestr(member, 'target')
    errors = verifier.verify_wheel(path, [], {})
    assert len(errors) == 1
    assert 'missing regular generated _pb2.py' in errors[0]


def test_valid_wheel_does_not_hide_second_incomplete_wheel(
        tmp_path: Path, verifier: ModuleType, monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]):
    project = tmp_path / 'project'
    project.mkdir()
    (project / 'pyproject.toml').write_text('[tool.poetry]\npackages = []\n', encoding='utf-8')
    monkeypatch.setattr(verifier, 'PROJECT_ROOT', project)
    generated_wheel(tmp_path / 'valid.whl')
    with ZipFile(tmp_path / 'incomplete.whl', 'w') as archive:
        archive.writestr('README.md', 'No generated files')
    assert verifier.main(['verify_dist.py', str(tmp_path)]) == 1
    assert 'incomplete.whl: missing regular generated' in capsys.readouterr().out
    (tmp_path / 'incomplete.whl').unlink()
    assert verifier.main(['verify_dist.py', str(tmp_path)]) == 0


@pytest.mark.parametrize('file_type', [stat.S_IFDIR, stat.S_IFLNK])
def test_packaged_pdk_target_must_be_regular_despite_matching_bytes(
        tmp_path: Path, verifier: ModuleType, monkeypatch: pytest.MonkeyPatch, file_type: int):
    (tmp_path / 'target.txt').write_bytes(b'target')
    monkeypatch.setattr(verifier, 'PROJECT_ROOT', tmp_path)
    path = tmp_path / 'kpex-test.whl'
    generated_wheel(path)
    with ZipFile(path, 'a') as archive:
        member = ZipInfo('pdk/model.spice')
        member.create_system = 3
        member.external_attr = (file_type | 0o644) << 16
        archive.writestr(member, b'target')
    errors = verifier.verify_wheel(path, [('pdk/model.spice', 'target.txt')], {'pdk': 'pdk'})
    assert errors == ['kpex-test.whl: not a regular file: pdk/model.spice']
