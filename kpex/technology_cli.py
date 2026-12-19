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

"""`kpex technology`: compare technology catalogs."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import sys

from rich_argparse import RichHelpFormatter

from .common.artifacts import ArtifactError, ProtobufEncoding, write_message
from .log import error, info, set_log_level
from .util.argparse_helpers import add_log_level_argument
from .pex25d.diagnostics import ExitCode
from .tech_info import TechDefError


def add_technology_subparser(subparsers: argparse._SubParsersAction):
    parser = subparsers.add_parser(
        'technology', help='Compare technology catalogs',
        description='Review technology data: compare catalogs row by row, including their provenance.',
        formatter_class=RichHelpFormatter)
    commands = parser.add_subparsers(dest='technology_command', required=True)
    diff = commands.add_parser(
        'diff', help='List added, removed and changed rows, values and provenance of two catalogs',
        description='Compare two validated technology catalogs. Rows match by their declared key fields, '
                    'which state directed roles: a reversed layer pair is a different row. Without scenarios, '
                    'datasets match by kind and ID. With --base-scenario and --candidate-scenario, the '
                    'datasets that the two scenarios select are compared, whatever their IDs.',
        formatter_class=RichHelpFormatter, allow_abbrev=False)
    diff.add_argument('base', type=Path, metavar='BASE_CATALOG', help='Catalog to compare against')
    diff.add_argument('candidate', type=Path, metavar='CANDIDATE_CATALOG', help='Catalog under review')
    diff.add_argument('--base-scenario', metavar='ID', help='Scenario of BASE_CATALOG')
    diff.add_argument('--candidate-scenario', metavar='ID', help='Scenario of CANDIDATE_CATALOG')
    diff.add_argument('--report', type=Path, metavar='PATH',
                      help='New file for the complete TechnologyDiff, .pb.json (protobuf JSON) or .pb (binary)')
    add_log_level_argument(diff)


def run_technology_command(args: argparse.Namespace):
    set_log_level(args.log_level)
    if args.technology_command != 'diff':
        raise NotImplementedError(f'kpex technology {args.technology_command} is not implemented')
    if (args.base_scenario is None) != (args.candidate_scenario is None):
        error('--base-scenario and --candidate-scenario must be given together')
        sys.exit(ExitCode.USAGE)
    encoding = None
    if args.report is not None:
        try:
            encoding = ProtobufEncoding.of_path(args.report)
        except ArtifactError as exc:
            error(f'--report: {exc}')
            sys.exit(ExitCode.USAGE)
        if args.report.exists() or args.report.is_symlink():
            error(f'--report: {args.report} already exists')
            sys.exit(ExitCode.USAGE)
    from .tech_diff import change_text, compare_catalogs
    from kpex_protobuf.kpex.tech.tech_catalog_pb2 import TechnologyCatalog
    from kpex_protobuf.kpex.tech.tech_diff_pb2 import TechnologyChange
    try:
        diff = compare_catalogs(args.base, args.candidate, args.base_scenario, args.candidate_scenario)
    except TechDefError as exc:
        error(str(exc))
        sys.exit(ExitCode.USAGE)
    for change in diff.changes:
        sys.stdout.write(change_text(change, TechnologyCatalog.DESCRIPTOR) + '\n')
    aspects = Counter(change.aspect for change in diff.changes)
    summary = ', '.join(f'{aspects[aspect]} {TechnologyChange.Aspect.Name(aspect).lower()}'
                        for aspect in (TechnologyChange.DATA, TechnologyChange.PROVENANCE,
                                       TechnologyChange.DESCRIPTION))
    count = len(diff.changes)
    info(f"{count} change{'' if count == 1 else 's'}: {summary}" if count else 'No semantic differences')
    if args.report is not None:
        try:
            write_message(args.report, diff, encoding=encoding)
        except (ArtifactError, OSError) as exc:
            error(f'--report: {exc}')
            sys.exit(ExitCode.USAGE)
        info(f'Wrote {args.report}')
