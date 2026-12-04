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

from pathlib import Path
import runpy

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / ".github/actions/setup-apt/configure_apt.py"
configure_apt = runpy.run_path(str(SCRIPT))["configure_apt"]
MIRROR_URI = "mirror+file:/etc/apt/apt-mirrors.txt"
PRIMARY = "https://archive.ubuntu.com/ubuntu/\tpriority:1\n"


@pytest.fixture
def apt_dir(tmp_path: Path) -> Path:
    sources = tmp_path / "sources.list.d"
    sources.mkdir()
    (sources / "ubuntu.sources").write_text(
        f"Types: deb\nURIs: {MIRROR_URI}\nSuites: noble noble-security\n"
        "Components: main universe\nSigned-By: /usr/share/keyrings/ubuntu-archive-keyring.gpg\n",
        encoding="utf-8",
    )
    (tmp_path / "apt-mirrors.txt").write_text(PRIMARY, encoding="utf-8")
    return tmp_path


@pytest.mark.parametrize("trailing_newline", [False, True])
def test_fallback_preserves_sources_keys_and_existing_mirror_order(apt_dir: Path, trailing_newline: bool):
    # The final line boundary must not concatenate a fallback with the old URL.
    mirror_file = apt_dir / "apt-mirrors.txt"
    original = PRIMARY if trailing_newline else PRIMARY.rstrip("\n")
    mirror_file.write_text(original, encoding="utf-8")
    source = apt_dir / "sources.list.d/ubuntu.sources"
    before = source.read_bytes()
    configure_apt(apt_dir)
    assert source.read_bytes() == before
    lines = mirror_file.read_text(encoding="utf-8").splitlines()
    assert lines == [PRIMARY.rstrip("\n"),
                     "https://mirror.math.princeton.edu/pub/ubuntu/\tpriority:0",
                     "https://mirrors.mit.edu/ubuntu/\tpriority:0"]


def test_rerun_does_not_duplicate_mirrors(apt_dir: Path):
    configure_apt(apt_dir)
    before = (apt_dir / "apt-mirrors.txt").read_bytes()
    configure_apt(apt_dir)
    assert (apt_dir / "apt-mirrors.txt").read_bytes() == before


def test_existing_fallback_keeps_its_priority(apt_dir: Path):
    mirror_file = apt_dir / "apt-mirrors.txt"
    original = PRIMARY + "https://mirrors.mit.edu/ubuntu/\tpriority:2\n"
    mirror_file.write_text(original, encoding="utf-8")
    configure_apt(apt_dir)
    actual = mirror_file.read_text(encoding="utf-8")
    assert actual.startswith(original)
    assert actual.count("https://mirrors.mit.edu/ubuntu/") == 1


@pytest.mark.parametrize("source_name", ["sources.list", "sources.list.d/ubuntu.list"])
def test_legacy_sources_are_supported(apt_dir: Path, source_name: str):
    (apt_dir / "sources.list.d/ubuntu.sources").unlink()
    (apt_dir / source_name).write_text(f"deb {MIRROR_URI} noble main\n", encoding="utf-8")
    configure_apt(apt_dir)
    assert "princeton.edu" in (apt_dir / "apt-mirrors.txt").read_text(encoding="utf-8")


@pytest.mark.parametrize("contents", ["", "# URIs: " + MIRROR_URI + "\n"])
def test_unexpected_sources_fail_without_changes(apt_dir: Path, contents: str):
    # A future runner layout must fail visibly instead of claiming failover works.
    (apt_dir / "sources.list.d/ubuntu.sources").write_text(contents, encoding="utf-8")
    with pytest.raises(ValueError, match="No active Ubuntu archive"):
        configure_apt(apt_dir)
    assert (apt_dir / "apt-mirrors.txt").read_text(encoding="utf-8") == PRIMARY
    assert not (apt_dir / "apt.conf.d/zzz-kpex-network").exists()


@pytest.mark.parametrize("contents", ["", "\n # mirrors unavailable\n"])
def test_empty_mirror_list_fails_without_configuration(apt_dir: Path, contents: str):
    (apt_dir / "apt-mirrors.txt").write_text(contents, encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        configure_apt(apt_dir)
    assert not (apt_dir / "apt.conf.d/zzz-kpex-network").exists()


def test_missing_mirror_list_fails_without_configuration(apt_dir: Path):
    (apt_dir / "apt-mirrors.txt").unlink()
    with pytest.raises(FileNotFoundError):
        configure_apt(apt_dir)
    assert not (apt_dir / "apt.conf.d/zzz-kpex-network").exists()


def test_downloads_are_bounded_and_update_errors_fail(apt_dir: Path):
    configure_apt(apt_dir)
    config = (apt_dir / "apt.conf.d/zzz-kpex-network").read_text(encoding="utf-8")
    assert 'Acquire::Retries "2";' in config
    assert 'Acquire::http::Timeout "20";' in config
    assert 'Acquire::https::Timeout "20";' in config
    assert 'APT::Update::Error-Mode "any";' in config
    assert "AllowUnauthenticated" not in config
    assert "AllowInsecureRepositories" not in config


@pytest.mark.parametrize("archive", [
    "http://archive.ubuntu.com/ubuntu",
    "https://security.ubuntu.com/ubuntu/",
    "http://azure.archive.ubuntu.com/ubuntu/",
    "http://us-east-2.ec2.archive.ubuntu.com/ubuntu/",
    "http://us-west-2.ec2.archive.ubuntu.com/ubuntu/",
])
@pytest.mark.parametrize("format", ["deb822", "one-line"])
def test_direct_sources_gain_fallback_without_losing_options(apt_dir: Path, archive: str, format: str):
    source = apt_dir / "sources.list.d/ubuntu.sources"
    if format == "deb822":
        before = (f"Types: deb deb-src\nURIs: {archive}\nSuites: noble noble-updates noble-security\n"
                  "Components: main universe\nArchitectures: amd64\n"
                  "Signed-By: /usr/share/keyrings/ubuntu-archive-keyring.gpg\n")
    else:
        source.unlink()
        source = apt_dir / "sources.list"
        before = ("deb-src [arch=amd64 signed-by=/usr/share/keyrings/ubuntu-archive-keyring.gpg] "
                  f"{archive} noble main universe # keep comment\n")
    source.write_text(before, encoding="utf-8")
    (apt_dir / "apt-mirrors.txt").unlink()
    configure_apt(apt_dir)
    assert source.read_text(encoding="utf-8") == before.replace(archive, MIRROR_URI)
    assert (apt_dir / "apt-mirrors.txt").read_text(encoding="utf-8").splitlines() == [
        "https://mirror.math.princeton.edu/pub/ubuntu/\tpriority:0",
        "https://mirrors.mit.edu/ubuntu/\tpriority:0",
        f"{archive}\tpriority:1",
    ]
    after = {path: path.read_bytes() for path in apt_dir.rglob("*") if path.is_file()}
    configure_apt(apt_dir)
    assert {path: path.read_bytes() for path in after} == after


def test_multiple_uris_continuations_and_mixed_repositories(apt_dir: Path):
    # Only URI fields of enabled stanzas may change, even with embedded keys or
    # an archive URL mentioned in comments or other fields.
    source = apt_dir / "sources.list.d/ubuntu.sources"
    direct = "http://us-west-2.ec2.archive.ubuntu.com/ubuntu/"
    security = "https://security.ubuntu.com/ubuntu/"
    third_party = "https://ppa.launchpadcontent.net/elmer-csc-ubuntu/elmer-csc-ppa/ubuntu/"
    active = (f"Types: deb\nURIs: {direct}\n {security} {third_party}\n"
              f"# URIs: {direct}\nSuites: noble\nComponents: main\n"
              "Signed-By:\n -----BEGIN PGP PUBLIC KEY BLOCK-----\n .\n key-data\n"
              f"X-Documentation: {direct}\n")
    disabled = f"Types: deb\nURIs: {direct}\nEnabled: no\nSuites: noble\nComponents: main\n"
    source.write_text(active + "\n" + disabled, encoding="utf-8")
    configure_apt(apt_dir)
    expected = active.replace(f"URIs: {direct}\n {security}", f"URIs: {MIRROR_URI}\n {MIRROR_URI}")
    assert source.read_text(encoding="utf-8") == expected + "\n" + disabled
    mirrors = (apt_dir / "apt-mirrors.txt").read_text(encoding="utf-8")
    assert f"{direct}\tpriority:1\n" in mirrors
    assert f"{security}\tpriority:1\n" in mirrors
    assert "launchpad" not in mirrors


@pytest.mark.parametrize("uri", [
    "http://ports.ubuntu.com/ubuntu-ports/",
    "https://snapshot.ubuntu.com/ubuntu/20261201T000000Z/",
    "https://archive.ubuntu.com.example.org/ubuntu/",
    "https://notarchive.ubuntu.com/ubuntu/",
    "https://archive.ubuntu.com/ubuntu-other/",
    "https://archive.ubuntu.com/ubuntu/?snapshot=1",
    "https://user@archive.ubuntu.com/ubuntu/",
    "https://ppa.launchpadcontent.net/example/ubuntu/",
])
def test_other_repositories_are_not_redirected(apt_dir: Path, uri: str):
    source = apt_dir / "sources.list.d/other.sources"
    original = f"Types: deb\nURIs: {uri}\nSuites: noble\nComponents: main\n"
    source.write_text(original, encoding="utf-8")
    configure_apt(apt_dir)
    assert source.read_text(encoding="utf-8") == original
    assert uri not in (apt_dir / "apt-mirrors.txt").read_text(encoding="utf-8")


@pytest.mark.parametrize("contents", [
    f"Types: deb\nURIs: {MIRROR_URI}\nEnabled: no\n",
    "Types: deb\nURIs: https://archive.ubuntu.com/ubuntu/\nEnabled: NO\n",
    f"Types: deb\nURIs: https://example.org/ubuntu/\nX-Comment: {MIRROR_URI}\n",
])
def test_disabled_or_unrelated_sources_do_not_claim_active_fallback(apt_dir: Path, contents: str):
    source = apt_dir / "sources.list.d/ubuntu.sources"
    source.write_text(contents, encoding="utf-8")
    before = {path: path.read_bytes() for path in apt_dir.rglob("*") if path.is_file()}
    with pytest.raises(ValueError, match="No active Ubuntu archive"):
        configure_apt(apt_dir)
    assert {path: path.read_bytes() for path in apt_dir.rglob("*") if path.is_file()} == before


def test_broken_existing_mirror_transport_prevents_partial_rewrite(apt_dir: Path):
    # A direct source must not hide a broken, separately enabled mirror source.
    source = apt_dir / "sources.list.d/direct.list"
    before = "deb http://archive.ubuntu.com/ubuntu noble main\n"
    source.write_text(before, encoding="utf-8")
    (apt_dir / "apt-mirrors.txt").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        configure_apt(apt_dir)
    assert source.read_text(encoding="utf-8") == before
    assert not (apt_dir / "apt.conf.d").exists()


def test_direct_sources_populate_empty_runner_mirror_list(apt_dir: Path):
    source = apt_dir / "sources.list.d/ubuntu.sources"
    source.write_text("Types: deb\nURIs: http://archive.ubuntu.com/ubuntu\n"
                      "Suites: noble\nComponents: main\n", encoding="utf-8")
    (apt_dir / "apt-mirrors.txt").write_text("# runner defaults\n", encoding="utf-8")
    configure_apt(apt_dir)
    assert (apt_dir / "apt-mirrors.txt").read_text(encoding="utf-8").startswith("# runner defaults\n")
    assert MIRROR_URI in source.read_text(encoding="utf-8")


def test_network_settings_sort_after_runner_defaults(apt_dir: Path):
    config_dir = apt_dir / "apt.conf.d"
    config_dir.mkdir()
    runner_config = config_dir / "zz-retries"
    runner_config.write_text('Acquire::Retries "99";\n', encoding="utf-8")
    configure_apt(apt_dir)
    assert sorted(config_dir.iterdir())[-1].name == "zzz-kpex-network"
    assert runner_config.read_text(encoding="utf-8") == 'Acquire::Retries "99";\n'


def test_native_apt_accepts_generated_sources_and_effective_limits(apt_dir: Path):
    # Exercise Ubuntu's own parsers without downloads or changes to system APT.
    import os
    import shutil
    import subprocess

    if not shutil.which("apt-get") or not shutil.which("apt-config"):
        pytest.skip("APT is available on Linux runners")
    source = apt_dir / "sources.list.d/ubuntu.sources"
    source.write_text("Types: deb\nURIs: http://us-west-2.ec2.archive.ubuntu.com/ubuntu/\n"
                      "Suites: noble noble-security\nComponents: main\nArchitectures: amd64\n"
                      "Signed-By: /usr/share/keyrings/ubuntu-archive-keyring.gpg\n", encoding="utf-8")
    (apt_dir / "apt-mirrors.txt").unlink()
    config_dir = apt_dir / "apt.conf.d"
    config_dir.mkdir()
    (config_dir / "zz-retries").write_text('Acquire::Retries "99";\n', encoding="utf-8")
    configure_apt(apt_dir)
    source.write_text(source.read_text(encoding="utf-8").replace(MIRROR_URI, f"mirror+file:{apt_dir}/apt-mirrors.txt"),
                      encoding="utf-8")
    bootstrap = apt_dir / "bootstrap.conf"
    bootstrap.write_text(f'Dir::Etc "{apt_dir}";\nDir::State::lists "{apt_dir}/lists";\n'
                         f'Dir::Cache "{apt_dir}/cache";\n', encoding="utf-8")
    env = {**os.environ, "APT_CONFIG": str(bootstrap)}
    configuration = subprocess.run(["apt-config", "dump"], env=env, capture_output=True, text=True, encoding="utf-8")
    assert configuration.returncode == 0, configuration.stderr
    for expected in ['Acquire::Retries "2";', 'Acquire::http::Timeout "20";',
                     'Acquire::https::Timeout "20";', 'APT::Update::Error-Mode "any";']:
        assert expected in configuration.stdout
    result = subprocess.run(["apt-get", "--print-uris", "update"], env=env,
                            capture_output=True, text=True, encoding="utf-8", timeout=20)
    assert result.returncode == 0, result.stderr
    assert "mirror+file:" in result.stdout
    assert "noble/InRelease" in result.stdout
    assert "noble-security/InRelease" in result.stdout
