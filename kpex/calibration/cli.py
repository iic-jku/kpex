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

"""Command-line preparation, solving and collection of calibration patterns."""

import argparse
from pathlib import Path
import sys

from google.protobuf.json_format import ParseError
from rich_argparse import RichHelpFormatter

from .patterns import CalibrationError, read_patterns
from ..common.artifacts import ArtifactError, validate_output_directory
from .prepare import prepare_calibration
from ..klayout.pex25d_stack import BuildError
from ..log import error, info, set_log_level
from ..pdk_config import PDK
from ..pex25d.diagnostics import ExitCode
from ..pex25d.resolver import ResolveError
from ..tech_info import TechDefError, TechInfo
from ..util.argparse_helpers import add_log_level_argument


def add_calibration_subparser(subparsers: argparse._SubParsersAction):
    parser = subparsers.add_parser(
        'calibrate', help='Prepare, solve, collect, qualify, fit and export calibration candidates',
        description='Prepare patterns, run bounded field solves and collect raw matrices. '
                    'Qualify numerical stabilization before coefficient fitting.', formatter_class=RichHelpFormatter)
    commands = parser.add_subparsers(dest='calibration_command', required=True)
    from .solve_cli import add_execution_subparsers
    from .qualification_cli import add_qualification_subparser
    from .fit_cli import add_fit_length_subparser, add_fit_overlap_subparser, add_fit_substrate_subparser, add_fit_sidewall_subparser, add_fit_fringe_subparser
    prepare = commands.add_parser(
        'prepare', help='Write validated PEX25D patterns and a preparation manifest',
        description='Create finite substrate, parallel-plate, parallel-wire and directional-fringe patterns '
                    'from exact dimensions and optional typed table targets and fixed inputs in protobuf JSON. '
                    'The output is ready for inspection or export, not a qualified reference solution.',
        formatter_class=RichHelpFormatter)
    prepare.add_argument('--pdk', required=True, type=PDK.from_string, choices=list(PDK),
                         help='Technology whose complete physical stack supplies the patterns')
    prepare.add_argument('--patterns', required=True, type=Path, metavar='SPEC.json',
                         help='Pattern specification with dimensions in µm, exact grid and domain margin')
    prepare.add_argument('--out-dir', required=True, type=Path, metavar='PATH',
                         help='New output directory under an existing parent; existing paths are refused')
    add_log_level_argument(prepare)
    add_execution_subparsers(commands)
    add_qualification_subparser(commands)
    add_fit_length_subparser(commands)
    add_fit_overlap_subparser(commands)
    add_fit_substrate_subparser(commands)
    add_fit_sidewall_subparser(commands)
    add_fit_fringe_subparser(commands)
    candidate = commands.add_parser(
        'export-candidate', help='Export a replayed calibration candidate for review',
        formatter_class=RichHelpFormatter, allow_abbrev=False)
    candidate.add_argument('--base-catalog', type=Path, required=True, metavar='PATH',
                           help='Technology catalog used to prepare the nominal cases')
    candidate.add_argument('--overlap-fit', type=Path, required=True, metavar='PATH',
                           help='Accepted overlap fit report in protobuf JSON')
    candidate.add_argument('--study', type=Path, required=True, metavar='PATH',
                           help='Original study with its referenced collection artifacts')
    candidate.add_argument('--qualification', type=Path, required=True, metavar='PATH',
                           help='Qualification report linked by the fit')
    candidate.add_argument('--out-dir', type=Path, required=True, metavar='NEW_DIR',
                           help='New directory for the standalone review catalog and change report')
    add_log_level_argument(candidate)
    makefile = commands.add_parser(
        'makefile', help='Generate a repeatable Makefile from a typed workflow specification',
        description='Write a Makefile and protobuf inputs without running any solves. '
                    'Use make all or individual stages from the generated directory.',
        formatter_class=RichHelpFormatter, allow_abbrev=False)
    makefile.add_argument('--specification', required=True, type=Path, metavar='WORKFLOW.pb.json')
    makefile.add_argument('--out-dir', required=True, type=Path, metavar='DIR',
                          help='New directory under an existing parent')
    add_log_level_argument(makefile)


def run_calibration_command(args: argparse.Namespace):
    set_log_level(args.log_level)
    if args.calibration_command == 'makefile':
        from .makefile import generate_makefile
        try:
            paths = generate_makefile(args.specification, args.out_dir)
        except (CalibrationError, ArtifactError, OSError) as exc:
            error(str(exc))
            sys.exit(ExitCode.USAGE)
        info(f'Wrote {len(paths)} workflow files: {args.out_dir / "Makefile"}')
        info('No preparation or solves have run')
        return
    if args.calibration_command in ('solve', 'collect'):
        from .solve_cli import run_execution_command
        return run_execution_command(args)
    if args.calibration_command == 'qualify':
        from .qualification_cli import run_qualification_command
        return run_qualification_command(args)
    if args.calibration_command == 'fit-length':
        from .fit_cli import run_fit_length_command
        return run_fit_length_command(args)
    if args.calibration_command == 'fit-substrate':
        from .fit_cli import run_fit_substrate_command
        return run_fit_substrate_command(args)
    if args.calibration_command == 'export-candidate':
        from .candidate import export_overlap_candidate
        try:
            catalog, report = export_overlap_candidate(args.base_catalog, args.overlap_fit, args.study,
                                                       args.qualification, args.out_dir)
        except (CalibrationError, ArtifactError, OSError, TechDefError) as exc:
            error(str(exc))
            sys.exit(ExitCode.USAGE)
        info(f'Wrote review catalog {catalog} and change report {report}')
        return
    if args.calibration_command == 'fit-overlap':
        from .fit_cli import run_fit_overlap_command
        return run_fit_overlap_command(args)
    if args.calibration_command == 'fit-sidewall':
        from .fit_cli import run_fit_sidewall_command
        return run_fit_sidewall_command(args)
    if args.calibration_command == 'fit-fringe':
        from .fit_cli import run_fit_fringe_command
        return run_fit_fringe_command(args)
    if args.calibration_command != 'prepare':
        raise NotImplementedError(f'Calibration command {args.calibration_command!r}')
    try:
        spec = read_patterns(args.patterns)
        validate_output_directory(args.out_dir)
        tech_info = TechInfo.from_catalog(args.pdk.config.tech_catalog_path, dielectric_filter=None,
                                          scenario_id='nominal', expected_technology=str(args.pdk))
        result = prepare_calibration(tech_info, spec, args.out_dir)
    except (CalibrationError, ArtifactError, OSError, ParseError) as exc:
        error(str(exc))
        sys.exit(ExitCode.USAGE)
    except (TechDefError, BuildError, ResolveError) as exc:
        error(str(exc))
        for note in getattr(exc, '__notes__', ()):
            error(note)
        sys.exit(ExitCode.DIAGNOSTIC_ERRORS)
    info(f'Prepared {len(spec.patterns)} finite 3D cases: {result.manifest_path}')
    info('Reference solving and coefficient fitting have not run')
