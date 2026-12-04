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

"""Keep runner APT authentication while adding independent archive mirrors."""

from pathlib import Path
import re
from typing import Dict, List, Tuple
from urllib.parse import urlsplit

MIRROR_URI = "mirror+file:/etc/apt/apt-mirrors.txt"
# These registered mirrors use independent domains; the Ubuntu archive key still
# verifies their data. Equal priority tries them before the runner defaults (1-3).
# https://launchpad.net/ubuntu/+archivemirrors
INDEPENDENT_MIRRORS = (
    "https://mirror.math.princeton.edu/pub/ubuntu/",
    "https://mirrors.mit.edu/ubuntu/",
)
APT_CONFIG_NAME = "zzz-kpex-network"
APT_CONFIG = """Acquire::Retries "2";
Acquire::http::Timeout "20";
Acquire::https::Timeout "20";
APT::Update::Error-Mode "any";
"""


def is_ubuntu_archive(uri: str) -> bool:
    """Recognize the main Ubuntu archive, including regional cloud mirrors.

    Do not redirect ports, PPAs, snapshots or arbitrary repositories to mirrors
    of the main archive. Match complete hosts and paths, not URL substrings.
    """
    parsed = urlsplit(uri)
    return (parsed.scheme in ("http", "https")
            and re.fullmatch(r"(?:[a-z0-9-]+\.)*archive\.ubuntu\.com|security\.ubuntu\.com",
                             parsed.netloc) is not None
            and parsed.path in ("/ubuntu", "/ubuntu/")
            and not parsed.query and not parsed.fragment)


def rewrite_source(source: Path, text: str) -> Tuple[str, List[str], bool]:
    """Change only active Ubuntu URI fields, preserving keys and source options."""
    archives: List[str] = []
    uses_mirrors = False

    def rewrite_uri(match: re.Match) -> str:
        nonlocal uses_mirrors
        uri = match.group()
        if uri == MIRROR_URI:
            uses_mirrors = True
        if is_ubuntu_archive(uri):
            archives.append(uri)
            return MIRROR_URI
        return uri

    if source.suffix == ".sources":
        # deb822 fields can span lines. Disabled stanzas and comments must not
        # enable a repository or make a missing active Ubuntu source look valid.
        blocks = re.split(r"(\n[ \t]*\n)", text)
        for index, block in enumerate(blocks):
            if re.search(r"^Enabled:[ \t]*no[ \t]*$", block, re.MULTILINE | re.IGNORECASE):
                continue
            uri_field = False
            lines = block.splitlines(keepends=True)
            for line_index, line in enumerate(lines):
                if line.lstrip().startswith("#"):
                    continue
                if line[:1].isspace():
                    if uri_field:
                        lines[line_index] = re.sub(r"\S+", rewrite_uri, line)
                    continue
                field = re.match(r"URIs:[ \t]*", line, re.IGNORECASE)
                uri_field = field is not None
                if field:
                    lines[line_index] = line[:field.end()] + re.sub(r"\S+", rewrite_uri, line[field.end():])
            blocks[index] = "".join(lines)
        return "".join(blocks), archives, uses_mirrors

    def rewrite_deb(match: re.Match) -> str:
        return match[1] + re.sub(r"\S+", rewrite_uri, match[2])

    rewritten = re.sub(r"^([ \t]*deb(?:-src)?[ \t]+(?:\[[^\]\n]*\][ \t]+)?)(\S+)(?=[ \t])",
                       rewrite_deb, text, flags=re.MULTILINE)
    return rewritten, archives, uses_mirrors


def configure_apt(apt_dir: Path):
    """Support both direct archive URLs and the runner's mirror transport.

    Ubuntu runner images vary by cloud and release. Plan and validate all edits
    before writing, and retain every source's suites, components and Signed-By.
    """
    sources = [apt_dir / "sources.list"]
    source_dir = apt_dir / "sources.list.d"
    sources.extend(sorted(source_dir.glob("*.sources")))
    sources.extend(sorted(source_dir.glob("*.list")))
    changes: Dict[Path, str] = {}
    archives: List[str] = []
    uses_mirrors = False
    for source in sources:
        if not source.is_file():
            continue
        original_source = source.read_text(encoding="utf-8")
        rewritten, direct_archives, existing_mirrors = rewrite_source(source, original_source)
        archives.extend(direct_archives)
        uses_mirrors |= existing_mirrors
        if rewritten != original_source:
            changes[source] = rewritten
    if not uses_mirrors and not archives:
        raise ValueError("No active Ubuntu archive or " + MIRROR_URI + " source found in " + str(apt_dir))

    mirror_file = apt_dir / "apt-mirrors.txt"
    original = mirror_file.read_text(encoding="utf-8") if uses_mirrors or mirror_file.exists() else ""
    mirrors = {
        line.split()[0] for line in original.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }
    if uses_mirrors and not mirrors:
        raise ValueError("Runner Ubuntu mirror list is empty")
    additions: List[str] = []
    for url, priority in [(url, 0) for url in INDEPENDENT_MIRRORS] + [(url, 1) for url in archives]:
        if url not in mirrors:
            additions.append(f"{url}\tpriority:{priority}\n")
            mirrors.add(url)
    if additions:
        separator = "" if not original or original.endswith("\n") else "\n"
        mirror_file.write_text(original + separator + "".join(additions), encoding="utf-8")
    for source, rewritten in changes.items():
        source.write_text(rewritten, encoding="utf-8")
        print(f"Configured Ubuntu mirror transport in {source}")
    config_dir = apt_dir / "apt.conf.d"
    config_dir.mkdir(exist_ok=True)
    # The current runner image writes zz-retries; sort after it so these bounds
    # and strict update error handling are the effective settings.
    (config_dir / APT_CONFIG_NAME).write_text(APT_CONFIG, encoding="utf-8")


if __name__ == "__main__":
    configure_apt(Path("/etc/apt"))
