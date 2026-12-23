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

from functools import partial
import hashlib
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
import re
import runpy
import shutil
import socket
import subprocess
import textwrap
import threading
from typing import Dict

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / ".github/actions/setup-apt/configure_apt.py"
WORKFLOW = SCRIPT.parents[2] / "workflows/ci-cd.yml"
configure_apt = runpy.run_path(str(SCRIPT))["configure_apt"]
MIRROR_URI = "mirror+file:/etc/apt/apt-mirrors.txt"
PRIMARY = "https://archive.ubuntu.com/ubuntu/\tpriority:1\n"
RUNNER_FEED = "https://packages.microsoft.com/ubuntu/24.04/prod"
ELMER_PPA = "https://ppa.launchpadcontent.net/elmer-csc-ubuntu/elmer-csc-ppa/ubuntu/"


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


@pytest.mark.parametrize("source_name", ["sources.list", "sources.list.d/runner.list"])
def test_disable_only_unused_runner_feed_in_legacy_sources(apt_dir: Path, source_name: str):
    source = apt_dir / source_name
    feed = f"deb [arch=amd64 signed-by=/usr/share/keyrings/runner.gpg] {RUNNER_FEED} noble main\n"
    other = (f"# {feed}"
             f'deb [signed-by=/etc/apt/keyrings/elmer.gpg] "{ELMER_PPA}" noble main # {RUNNER_FEED}\n'
             "deb https://packages.microsoft.com/repos/code stable main\n"
             "deb https://packages.microsoft.com.example.org/ubuntu/24.04/prod noble main\n")
    src = '  deb-src "http://packages.microsoft.com/ubuntu/26.04/prod/" resolute main'
    source.write_text(feed + other + src, encoding="utf-8")
    for _ in range(2):
        configure_apt(apt_dir)
        assert source.read_text(encoding="utf-8") == f"# {feed}{other}# {src}"


@pytest.mark.parametrize("enabled", ["", "Enabled: yes\n", "Enabled:\n yes\n"])
def test_disable_only_unused_runner_stanza(apt_dir: Path, enabled: str):
    source = apt_dir / "sources.list.d/runner.sources"
    feed = (f"Types: deb\nURIs: {RUNNER_FEED}\nSuites: noble\nComponents: main\n"
            "Signed-By: /usr/share/keyrings/runner.gpg\n")
    disabled = f"Enabled: no\n{feed}"
    other = (f"Types: deb\nURIs: {ELMER_PPA}\nSuites: noble\nComponents: main\n"
             f"X-Documentation: {RUNNER_FEED}\nSigned-By: /etc/apt/keyrings/elmer.gpg\n")
    # A leading blank line must not separate the added Enabled field from its stanza.
    source.write_text("\n" + enabled + feed + "\n" + other + "\n" + disabled, encoding="utf-8")
    for _ in range(2):
        configure_apt(apt_dir)
        assert source.read_text(encoding="utf-8") == "\n" + disabled + "\n" + other + "\n" + disabled


@pytest.mark.parametrize("value", ["\n no", "\n# comment\n NO", "false", "off", "0", "disable", "without"])
def test_disabled_runner_stanza_is_untouched(apt_dir: Path, value: str):
    source = apt_dir / "sources.list.d/disabled.sources"
    original = (f"Types: deb\nURIs: {RUNNER_FEED}\nSuites: noble\nComponents: main\n"
                f"Enabled: {value}\nSigned-By: /usr/share/keyrings/runner.gpg\n")
    source.write_text(original, encoding="utf-8")
    configure_apt(apt_dir)
    assert source.read_text(encoding="utf-8") == original


def test_remove_unused_uris_without_splitting_deb822_stanza(apt_dir: Path):
    # Leaving a blank continuation line would detach the suites and key from the URIs.
    source = apt_dir / "sources.list.d/mixed.sources"
    archive = "https://security.ubuntu.com/ubuntu/"
    fields = (f"# {RUNNER_FEED}\nSuites: noble\nComponents: main\n"
              "Signed-By:\n -----BEGIN PGP PUBLIC KEY BLOCK-----\n .\n key-data\n")
    source.write_text(f"Types: deb\nURIs: {RUNNER_FEED} {archive}\n {RUNNER_FEED}/\n {ELMER_PPA}\n" + fields,
                      encoding="utf-8")
    configure_apt(apt_dir)
    assert source.read_text(encoding="utf-8") == f"Types: deb\nURIs: {MIRROR_URI}\n {ELMER_PPA}\n" + fields
    mirrors = (apt_dir / "apt-mirrors.txt").read_text(encoding="utf-8")
    assert archive in mirrors
    assert "packages.microsoft.com" not in mirrors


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


def test_gmsh_install_keeps_installed_libraries():
    workflow = WORKFLOW.read_text(encoding="utf-8")
    install, = (line.split() for line in workflow.splitlines()
                if "apt-get install" in line and "libglu1-mesa" in line)
    # Dropping libgomp1 would break a fresh image. Request it without
    # pulling in the GCC upgrade chain on runners where it is present.
    assert "libgomp1" in install
    assert "--no-upgrade" in install


def test_downloads_are_bounded_and_update_errors_fail(apt_dir: Path):
    configure_apt(apt_dir)
    config = (apt_dir / "apt.conf.d/zzz-kpex-network").read_text(encoding="utf-8")
    assert 'Acquire::Retries "0";' in config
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
    active = (f"Types: deb\nURIs: {direct}\n {security} {ELMER_PPA}\n"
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
    before = f"deb http://archive.ubuntu.com/ubuntu noble main\ndeb {RUNNER_FEED} noble main\n"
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


@pytest.fixture
def apt_env(apt_dir: Path) -> Dict[str, str]:
    # Exercise Ubuntu's own parsers without downloads or changes to system APT.
    if not shutil.which("apt-get") or not shutil.which("apt-config"):
        pytest.skip("APT is available on Linux runners")
    bootstrap = apt_dir / "bootstrap.conf"
    bootstrap.write_text(f'Dir::Etc "{apt_dir}";\nDir::State::lists "{apt_dir}/lists";\n'
                         f'Dir::Cache "{apt_dir}/cache";\n', encoding="utf-8")
    return {**os.environ, "APT_CONFIG": str(bootstrap)}


def _update_uris(apt_env: Dict[str, str]) -> str:
    result = subprocess.run(["apt-get", "--print-uris", "update"], env=apt_env,
                            capture_output=True, text=True, encoding="utf-8", timeout=20)
    assert result.returncode == 0, result.stderr
    return result.stdout


@pytest.mark.parametrize("enabled", ["\n no", "\n\tno", "\n\t0", " 0x0", " 0b0", " 0x1",
                                     " no\nEnabled : yes", " yes\nEnabled : no"])
def test_mixed_stanza_enablement_matches_apt(apt_dir: Path, apt_env: Dict[str, str], enabled: str):
    # The only archive shares a stanza with the feed. A wrong decision either
    # drops an active archive or claims that a disabled one provides fallback.
    source = apt_dir / "sources.list.d/ubuntu.sources"
    archive = "https://archive.ubuntu.com/ubuntu/"
    contents = (f"Types: deb\nURIs: {archive} {RUNNER_FEED}\nSuites: noble\n"
                f"Components: main\nEnabled:{enabled}\n")
    source.write_text(contents, encoding="utf-8")
    if archive in _update_uris(apt_env):
        configure_apt(apt_dir)
        requests = _update_uris(apt_env)
        assert MIRROR_URI in requests
        assert RUNNER_FEED not in requests
    else:
        with pytest.raises(ValueError, match="No active Ubuntu archive"):
            configure_apt(apt_dir)
        assert source.read_text(encoding="utf-8") == contents


@pytest.mark.parametrize("separator", ["", " ", "\t", " \t "])
def test_deb822_stanza_boundary_matches_apt(apt_dir: Path, apt_env: Dict[str, str], separator: str):
    # In a single stanza APT uses the last URIs field. Counting the first
    # one as an archive would let us disable the only active source.
    source = apt_dir / "sources.list.d/ubuntu.sources"
    archive = "https://archive.ubuntu.com/ubuntu/"
    contents = (f"Types: deb\nURIs: {archive}\nSuites: noble\nComponents: main\n{separator}\n"
                f"Types: deb\nURIs: {RUNNER_FEED}\nSuites: nova\nComponents: main\n")
    source.write_text(contents, encoding="utf-8")
    requests = _update_uris(apt_env)
    assert RUNNER_FEED in requests
    if archive in requests:
        configure_apt(apt_dir)
        assert MIRROR_URI in _update_uris(apt_env)
        assert RUNNER_FEED not in _update_uris(apt_env)
    else:
        with pytest.raises(ValueError, match="No active Ubuntu archive"):
            configure_apt(apt_dir)
        assert source.read_text(encoding="utf-8") == contents
        assert not (apt_dir / "apt.conf.d").exists()


def test_native_apt_accepts_generated_sources_and_effective_limits(apt_dir: Path, apt_env: Dict[str, str]):
    source = apt_dir / "sources.list.d/ubuntu.sources"
    source.write_text("Types: deb\nURIs: http://us-west-2.ec2.archive.ubuntu.com/ubuntu/\n"
                      "Suites: noble noble-security\nComponents: main\nArchitectures: amd64\n"
                      "Signed-By: /usr/share/keyrings/ubuntu-archive-keyring.gpg\n", encoding="utf-8")
    (apt_dir / "sources.list").write_text(f'deb [arch=amd64] "{RUNNER_FEED}" noble main\n', encoding="utf-8")
    # A leftover continuation after changing Enabled can make APT treat the source as active.
    for enabled in ("yes", "no"):
        (apt_dir / f"sources.list.d/{enabled}.sources").write_text(
            f"Types: deb\nURIs: {RUNNER_FEED}\nSuites: noble\nComponents: main\nEnabled:\n {enabled}\n",
            encoding="utf-8")
    (apt_dir / "sources.list.d/runner.sources").write_text(
        f"Types: deb\nURIs: {RUNNER_FEED}\n {ELMER_PPA}\nSuites: noble\nComponents: main\n"
        "Signed-By: /etc/apt/keyrings/elmer.gpg\n", encoding="utf-8")
    (apt_dir / "apt-mirrors.txt").unlink()
    config_dir = apt_dir / "apt.conf.d"
    config_dir.mkdir()
    (config_dir / "zz-retries").write_text('Acquire::Retries "99";\n', encoding="utf-8")
    configure_apt(apt_dir)
    configure_apt(apt_dir)
    source.write_text(source.read_text(encoding="utf-8").replace(MIRROR_URI, f"mirror+file:{apt_dir}/apt-mirrors.txt"),
                      encoding="utf-8")
    configuration = subprocess.run(["apt-config", "dump"], env=apt_env, capture_output=True, text=True, encoding="utf-8")
    assert configuration.returncode == 0, configuration.stderr
    for expected in ['Acquire::Retries "0";', 'Acquire::http::Timeout "20";',
                     'Acquire::https::Timeout "20";', 'APT::Update::Error-Mode "any";']:
        assert expected in configuration.stdout
    requests = _update_uris(apt_env)
    assert "mirror+file:" in requests
    assert "noble/InRelease" in requests
    assert "noble-security/InRelease" in requests
    assert ELMER_PPA + "dists/noble/InRelease" in requests
    assert "packages.microsoft.com" not in requests


def _elmer_install_step() -> str:
    workflow = WORKFLOW.read_text(encoding="utf-8")
    return workflow.split('name: "Install Elmer FEM"', 1)[1].split("\n    - name:", 1)[0]


@pytest.mark.parametrize("failure,attempts", [("update", 1), ("download", 1), ("download", 99), ("install", 1)])
def test_elmer_download_recovery(tmp_path: Path, failure: str, attempts: int):
    bash = shutil.which("bash")
    if os.name != "posix" or not bash:
        pytest.skip("The plugin job uses Bash on Ubuntu")
    step = _elmer_install_step()
    # Exercise the actual step with no executables on PATH. Simulate an
    # archive error before unpacking and a separate, permanent install error.
    stub = """
    count=0
    sleep() { :; }
    sudo() {
        case "$*" in
            add-apt-repository*) return 0 ;;
            *update*) phase=update ;;
            *--download-only*) phase=download ;;
            *elmerfem-csc*) phase=install ;;
            *) return 2 ;;
        esac
        echo "$phase"
        if [[ "$phase" == "$FAILURE" && $count -lt $ATTEMPTS ]]; then
            count=$((count + 1))
            return 100
        fi
        return 0
    }
    """
    result = subprocess.run([bash, "-e", "-c", stub + textwrap.dedent(step.split("run: |", 1)[1])],
                            env={"PATH": str(tmp_path), "FAILURE": failure, "ATTEMPTS": str(attempts)},
                            capture_output=True, encoding="utf-8", timeout=5)
    phases = result.stdout.splitlines()
    if attempts > 1:
        assert result.returncode == 100 and "install" not in phases, result.stderr
        assert 1 < phases.count("download") <= 3, result.stderr
    elif failure == "install":
        assert result.returncode == 100 and phases.count("install") == 1, result.stderr
    else:
        assert result.returncode == 0, result.stderr
        assert phases.count(failure) == 2 and phases[-1] == "install", result.stderr


def test_elmer_install_limit_outlasts_slow_mirror():
    # On 2026-12-23, mirrors.mit.edu served up to 37 MB of the step's packages and was at times as slow
    # as 48 kB/s (#1110). APT's timeouts end a stalled download instead (see
    # test_downloads_are_bounded_and_update_errors_fail), so the limit only has to outlast a slow one,
    # plus 30 s, about as long as the whole step takes in the fastest runs
    minutes, = re.findall(r"^ +timeout-minutes: (\d+)$", _elmer_install_step(), flags=re.MULTILINE)
    slow_share, slow_rate = 37e6, 48e3  # bytes, bytes per second
    assert int(minutes) * 60 > slow_share / slow_rate + 30


class _QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args):
        pass


def _signed_archive(archive: Path, gnupg: Path) -> Path:
    """
    Writes an archive, which a mirror serves, signed by a new key, as APT requires: two suites with two components,
    each with a package index and its translations, by hash, as the Ubuntu archive has them

    :param gnupg: the home directory of the key, whose agent the caller ends
    :return: the keyring that verifies the archive
    """
    gnupg.mkdir(mode=0o700)
    gpg = ["gpg", "--batch", "--homedir", str(gnupg), "--pinentry-mode", "loopback", "--passphrase", ""]

    def run_gpg(*arguments: str):
        signing = subprocess.run([*gpg, *arguments], capture_output=True, text=True, encoding="utf-8",
                                 errors="replace")
        assert signing.returncode == 0, signing.stderr

    run_gpg("--quick-gen-key", "KPEX test archive", "ed25519", "sign", "never")
    for suite in ("noble", "noble-updates"):
        dists = archive / "dists" / suite
        listed = []
        for component in ("main", "universe"):
            for index, contents in ((f"{component}/binary-amd64/Packages",
                                     f"Package: kpex-{component}\nVersion: 1.0\nArchitecture: amd64\n"
                                     f"Filename: pool/kpex-{component}.deb\nSize: 1\nSHA256: {'0' * 64}\n"
                                     f"Description: test\n"),
                                    (f"{component}/i18n/Translation-en",
                                     f"Package: kpex-{component}\nDescription-en: test\n")):
                data = contents.encode("utf-8")
                digest = hashlib.sha256(data).hexdigest()
                path = dists / index
                (path.parent / "by-hash/SHA256").mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
                (path.parent / "by-hash/SHA256" / digest).write_bytes(data)
                listed.append(f" {digest} {len(data)} {index}\n")
        (dists / "Release").write_text(f"Suite: {suite}\nCodename: noble\nArchitectures: amd64\n"
                                       "Components: main universe\nAcquire-By-Hash: yes\nSHA256:\n" + "".join(listed),
                                       encoding="utf-8")
        run_gpg("--clearsign", "--output", str(dists / "InRelease"), str(dists / "Release"))
    keyring = gnupg.parent / "archive-keyring.gpg"
    run_gpg("--output", str(keyring), "--export")
    return keyring


def _refusing_mirror() -> str:
    """
    :return: a mirror that refuses connections, as one that is down does: on another host than the mirror that
             works, as APT doesn't connect again to a host that refused a connection
    """
    with socket.socket() as probe:
        probe.bind(("127.0.0.2", 0))
        return f"http://127.0.0.2:{probe.getsockname()[1]}/ubuntu/"


def test_update_moves_on_from_a_mirror_that_cannot_be_reached(apt_dir: Path, tmp_path: Path):
    # NOTE: with the network settings that configure_apt writes, a mirror that refuses connections before one that
    #       serves the files: APT's retries kept the mirror transport from moving on, and apt-get waited (#808)
    if not shutil.which("apt-get") or not shutil.which("gpg"):
        pytest.skip("APT and GnuPG are available on Linux runners")
    configure_apt(apt_dir)
    gnupg = tmp_path / "gnupg"
    server = None
    try:
        keyring = _signed_archive(tmp_path / "archive", gnupg)
        server = ThreadingHTTPServer(("127.0.0.1", 0), partial(_QuietHandler, directory=str(tmp_path / "archive")))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        (apt_dir / "apt-mirrors.txt").write_text(
            f"{_refusing_mirror()}\tpriority:0\n"
            f"http://127.0.0.1:{server.server_address[1]}/\tpriority:0\n", encoding="utf-8")
        (apt_dir / "sources.list.d/ubuntu.sources").write_text(
            f"Types: deb\nURIs: mirror+file:{apt_dir}/apt-mirrors.txt\nSuites: noble noble-updates\n"
            f"Components: main universe\nArchitectures: amd64\nSigned-By: {keyring}\n", encoding="utf-8")
        # NOTE: as root, APT downloads as its own user, which can't write to this test's directory
        bootstrap = apt_dir / "bootstrap.conf"
        bootstrap.write_text(f'Dir::Etc "{apt_dir}";\nDir::State "{apt_dir}/state";\n'
                             f'Dir::State::status "/dev/null";\nDir::Cache "{apt_dir}/cache";\n'
                             'Debug::NoLocking "true";\nAcquire::Languages "en";\nAPT::Sandbox::User "root";\n',
                             encoding="utf-8")
        (apt_dir / "state/lists/partial").mkdir(parents=True)
        try:
            result = subprocess.run(["apt-get", "update"], env={**os.environ, "APT_CONFIG": str(bootstrap)},
                                    capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)
        except subprocess.TimeoutExpired as exc:
            output = b"".join(part for part in (exc.stdout, exc.stderr) if isinstance(part, bytes))
            pytest.fail(f"apt-get update did not end within {exc.timeout} s:\n"
                        f"{output.decode('utf-8', errors='replace')}")
    finally:
        if server is not None:
            server.shutdown()
            server.server_close()
        if shutil.which("gpgconf"):
            subprocess.run(["gpgconf", "--homedir", str(gnupg), "--kill", "gpg-agent"], capture_output=True)
    assert result.returncode == 0, result.stdout + result.stderr
    indexes = [path.name for path in (apt_dir / "state/lists").iterdir() if path.name.endswith("_Packages")]
    assert len(indexes) == 4, result.stdout + result.stderr
