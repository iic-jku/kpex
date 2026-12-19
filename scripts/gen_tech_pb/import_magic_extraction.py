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

"""Command line of the `MAGIC` extraction import: `python -m scripts.gen_tech_pb.import_magic_extraction`."""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys
from typing import List, Optional

from kpex.common.artifacts import ArtifactError, validate_output_directory
from kpex.tech_diff import change_text, compare_catalogs
from kpex.tech_info import TechDefError
from kpex_protobuf.kpex.tech.tech_catalog_pb2 import TechnologyCatalog
from scripts.gen_tech_pb.corner_data import TABLE_DIRECTORY, read_corner_document
from scripts.gen_tech_pb.magic_extraction import SourceIdentity, write_candidate_catalog
from scripts.gen_tech_pb.magic_rules import magic_extraction_rules, technologies_with_magic_rules


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description='Import the default capacitance rows of a preprocessed MAGIC extraction file into a '
                    'candidate copy of a technology catalog, and list its semantic differences.')
    parser.add_argument('technology', choices=technologies_with_magic_rules(), help='Technology of the rules')
    parser.add_argument('extract_file', type=Path, help='Preprocessed MAGIC file with the extract section')
    parser.add_argument('--base-catalog', type=Path, required=True, help='Catalog to copy, e.g. the bundled one')
    parser.add_argument('--out-dir', type=Path, required=True, help='New directory for the candidate catalog')
    parser.add_argument('--source-uri', help='Upstream file, when the imported file is not the recorded one')
    parser.add_argument('--source-revision', help='Immutable revision of the upstream file')
    parser.add_argument('--source-sha256', help='SHA256 of the upstream file before preprocessing')
    args = parser.parse_args(argv)
    given = [args.source_uri, args.source_revision, args.source_sha256]
    if any(value is not None for value in given) and not all(given):
        parser.error('--source-uri, --source-revision and --source-sha256 must be given together')
    if args.source_sha256 is not None and not re.fullmatch(r'[0-9a-f]{64}', args.source_sha256):
        parser.error('--source-sha256 must be 64 lowercase hexadecimal digits')
    identity = SourceIdentity(args.source_uri, args.source_revision, args.source_sha256) if all(given) else None
    try:
        validate_output_directory(args.out_dir)
        document = read_corner_document(TABLE_DIRECTORY / f'{args.technology}.json', args.technology)
        candidate = write_candidate_catalog(args.base_catalog, args.extract_file, document,
                                            magic_extraction_rules(args.technology), args.out_dir, identity)
        diff = compare_catalogs(args.base_catalog, candidate)
    # Data errors of the generator are ValueErrors, as MagicExtractionError.
    except (ArtifactError, OSError, TechDefError, UnicodeError, ValueError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 2
    print(f'Wrote candidate catalog {candidate}')
    for change in diff.changes:
        print(change_text(change, TechnologyCatalog.DESCRIPTOR))
    print(f'{len(diff.changes)} semantic differences' if diff.changes else 'No semantic differences')
    return 0


if __name__ == '__main__':
    sys.exit(main())
