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

"""Command line of the `MAGIC` extraction export: `python -m scripts.gen_tech_pb.export_magic_extraction`."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import List, Optional

from kpex.tech_info import TechDefError
from scripts.gen_tech_pb.corner_data import TABLE_DIRECTORY, read_corner_document
from scripts.gen_tech_pb.magic_extraction import check_style_name, write_extraction_style
from scripts.gen_tech_pb.magic_rules import magic_extraction_rules, technologies_with_magic_rules


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description='Write a copy of a preprocessed MAGIC extraction file with a new style: a variant of the '
                    "technology's style, with the default capacitance rows of a catalog scenario.")
    parser.add_argument('technology', choices=technologies_with_magic_rules(), help='Technology of the rules')
    parser.add_argument('extract_file', type=Path, help='Preprocessed MAGIC file with the extract section')
    parser.add_argument('--catalog', type=Path, required=True, help='Technology catalog, e.g. a calibration candidate')
    parser.add_argument('--scenario', required=True, help='Scenario of the catalog whose capacitance rows to write')
    parser.add_argument('--variant', default='',
                        help='Variant of the style to copy (default: the nominal variant ()), '
                             'e.g. a source variant of the low or high corner tables')
    parser.add_argument('--style-name', required=True, help='Name of the new style, e.g. kpex_candidate')
    parser.add_argument('--output', type=Path, required=True, help='New file for the extraction section')
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f'--output {args.output} already exists')
    try:
        check_style_name(args.style_name)
    except ValueError as exc:
        parser.error(f'--style-name: {exc}')
    try:
        document = read_corner_document(TABLE_DIRECTORY / f'{args.technology}.json', args.technology)
        written = write_extraction_style(args.extract_file, args.catalog, args.scenario, document,
                                         magic_extraction_rules(args.technology), args.variant, args.style_name,
                                         args.output)
    # Data errors of the generator are ValueErrors, as MagicExtractionError.
    except (OSError, TechDefError, UnicodeError, ValueError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 2
    print(f'Wrote style {args.style_name} to {written}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
