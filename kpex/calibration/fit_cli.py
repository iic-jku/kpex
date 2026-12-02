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
"""Command-line finite-length fitting of qualified capacitance measurements."""

import argparse
from pathlib import Path
import sys

from rich_argparse import RichHelpFormatter

from .validation import CalibrationError
from ..log import error, info, set_log_level
from ..pex25d.diagnostics import ExitCode
from ..util.argparse_helpers import add_log_level_argument, positive_number


def add_fit_length_subparser(commands: argparse._SubParsersAction):
    parser = commands.add_parser(
        'fit-length', help='Fit distributed and end capacitance from qualified results',
        description='Fit coupling versus length from three or more training lengths and one or more '
                    'held-out lengths. Recheck the saved solver evidence and write a protobuf JSON report.',
        formatter_class=RichHelpFormatter, allow_abbrev=False,
    )
    _add_fit_arguments(parser)


def add_fit_overlap_subparser(commands: argparse._SubParsersAction):
    parser = commands.add_parser(
        'fit-overlap', help='Fit an overlap area coefficient from qualified parallel plates',
        description='Fit the area, perimeter and signed constant terms for one overlap target using four or more '
                    'training rectangles and one or more held-out rectangles. Write a protobuf JSON report.',
        formatter_class=RichHelpFormatter, allow_abbrev=False,
    )
    _add_fit_arguments(parser)


def add_fit_substrate_subparser(commands: argparse._SubParsersAction):
    parser = commands.add_parser(
        'fit-substrate', help='Fit substrate area and perimeter coefficients from qualified native couplings',
        description='Fit the substrate area, perimeter and signed constant terms using four or more '
                    'training rectangles and one or more held-out rectangles. Write a protobuf JSON report.',
        formatter_class=RichHelpFormatter, allow_abbrev=False,
    )
    _add_fit_arguments(parser)


def add_fit_sidewall_subparser(commands: argparse._SubParsersAction):
    parser = commands.add_parser(
        'fit-sidewall', help='Fit a sidewall coefficient and separation offset across wire gaps',
        description='Separate finite-length effects at each gap, then fit the bounded sidewall model '
                    'from at least three training gaps and one held-out gap. Each gap requires at least three '
                    'training lengths and one held-out length. Write a protobuf JSON report.',
        formatter_class=RichHelpFormatter, allow_abbrev=False,
    )
    _add_fit_arguments(parser)
    parser.add_argument('--validation-gaps-um', nargs='+', required=True, metavar='UM',
                        help='Exact physical gaps held out of coefficient/offset fitting; all other gaps train the model')


def add_fit_fringe_subparser(commands: argparse._SubParsersAction):
    parser = commands.add_parser(
        'fit-fringe', help='Fit edge-to-receiver and receiver-to-edge fringe coefficients from asymmetric cross sections',
        description='Separate finite-length effects, subtract the fixed overlap contribution, then jointly fit '
                    'the edge-to-receiver and receiver-to-edge coefficients. Use at least three training cross sections and '
                    'one held-out offset, each with at least three training lengths and one held-out length.',
        formatter_class=RichHelpFormatter, allow_abbrev=False,
    )
    _add_fit_arguments(parser)
    parser.add_argument('--validation-offsets-um', nargs='+', required=True, metavar='UM',
                        help='Exact lateral offsets held out at all widths; negative offsets allow partial overlap')


def _add_fit_arguments(parser: argparse.ArgumentParser):
    parser.add_argument('--study', type=Path, required=True, metavar='FILE',
                        help='Original CalibrationQualificationStudy and its relative collection paths')
    parser.add_argument('--qualification', type=Path, required=True, metavar='FILE',
                        help='CalibrationQualificationReport written by calibrate qualify')
    parser.add_argument('--residual-budget-f', type=positive_number, required=True, metavar='FARADS',
                        help='Maximum absolute residual in farads across the reference fit and refinement refits')
    parser.add_argument('--out-dir', type=Path, required=True, metavar='DIR',
                        help='New output directory under an existing parent')
    add_log_level_argument(parser)


def run_fit_length_command(args: argparse.Namespace):
    from .length_fit import LengthFitPolicy
    from .length_report import fit_qualified_lengths
    from kpex_protobuf.kpex.calibration.fit_pb2 import CalibrationFitRefinementCoverage as Coverage
    from kpex_protobuf.kpex.calibration.qualification_pb2 import CalibrationRefinementAxis as Axis
    from kpex_protobuf.kpex.calibration.length_fit_pb2 import CalibrationLengthFitResult

    set_log_level(args.log_level)
    try:
        policy = LengthFitPolicy(residual_budget_f=args.residual_budget_f)
        path, report = fit_qualified_lengths(args.study, args.qualification, args.out_dir, policy)
    except (OSError, CalibrationError) as exc:
        error(str(exc))
        for note in getattr(exc, '__notes__', ()):
            error(note)
        sys.exit(ExitCode.USAGE)
    info(f'Length fit report: {path}')
    for result in report.fits:
        for sensitivity in result.refinement_sensitivity:
            if sensitivity.coverage in (Coverage.NOT_PROVIDED, Coverage.PARTIAL):
                info(f"Length series {', '.join(result.case_ids)}, {Axis.Name(sensitivity.axis)}: "
                     f'{sensitivity.diagnostic}')
    if any(result.status != CalibrationLengthFitResult.ACCEPTED for result in report.fits):
        for result in report.fits:
            for diagnostic in result.diagnostics:
                error(f"Length series {', '.join(result.case_ids)}: {diagnostic}")
        sys.exit(ExitCode.DIAGNOSTIC_ERRORS)


def run_fit_overlap_command(args: argparse.Namespace):
    from .overlap_report import fit_qualified_overlap
    from kpex_protobuf.kpex.calibration.fit_pb2 import CalibrationFitRefinementCoverage as Coverage
    from kpex_protobuf.kpex.calibration.qualification_pb2 import CalibrationRefinementAxis as Axis
    from kpex_protobuf.kpex.calibration.overlap_fit_pb2 import CalibrationOverlapFitResult

    try:
        path, report = fit_qualified_overlap(args.study, args.qualification, args.out_dir, args.residual_budget_f)
    except (OSError, CalibrationError) as exc:
        error(str(exc))
        for note in getattr(exc, '__notes__', ()):
            error(note)
        sys.exit(ExitCode.USAGE)
    info(f'Overlap fit report: {path}')
    for sensitivity in report.refinement_sensitivity:
        if sensitivity.coverage in (Coverage.NOT_PROVIDED, Coverage.PARTIAL):
            info(f'{Axis.Name(sensitivity.axis)}: {sensitivity.diagnostic}')
    if report.fit.status != CalibrationOverlapFitResult.ACCEPTED:
        for diagnostic in report.fit.diagnostics:
            error(diagnostic)
        sys.exit(ExitCode.DIAGNOSTIC_ERRORS)


def run_fit_substrate_command(args: argparse.Namespace):
    from .substrate_report import fit_qualified_substrate
    from kpex_protobuf.kpex.calibration.fit_pb2 import CalibrationFitRefinementCoverage as Coverage
    from kpex_protobuf.kpex.calibration.qualification_pb2 import CalibrationRefinementAxis as Axis
    from kpex_protobuf.kpex.calibration.substrate_fit_pb2 import CalibrationSubstrateFitResult

    try:
        path, report = fit_qualified_substrate(args.study, args.qualification, args.out_dir, args.residual_budget_f)
    except (OSError, CalibrationError) as exc:
        error(str(exc))
        for note in getattr(exc, '__notes__', ()):
            error(note)
        sys.exit(ExitCode.USAGE)
    info(f'Substrate fit report: {path}')
    for sensitivity in report.refinement_sensitivity:
        if sensitivity.coverage in (Coverage.NOT_PROVIDED, Coverage.PARTIAL):
            info(f'{Axis.Name(sensitivity.axis)}: {sensitivity.diagnostic}')
    if report.fit.status != CalibrationSubstrateFitResult.ACCEPTED:
        for diagnostic in report.fit.diagnostics:
            error(diagnostic)
        sys.exit(ExitCode.DIAGNOSTIC_ERRORS)


def run_fit_sidewall_command(args: argparse.Namespace):
    from .sidewall_report import fit_qualified_sidewall
    from kpex_protobuf.kpex.calibration.fit_pb2 import CalibrationFitRefinementCoverage as Coverage
    from kpex_protobuf.kpex.calibration.qualification_pb2 import CalibrationRefinementAxis as Axis
    from kpex_protobuf.kpex.calibration.sidewall_fit_pb2 import CalibrationSidewallFitResult

    try:
        path, report = fit_qualified_sidewall(args.study, args.qualification, args.out_dir,
                                              args.residual_budget_f, args.validation_gaps_um)
    except (OSError, CalibrationError) as exc:
        error(str(exc))
        for note in getattr(exc, '__notes__', ()):
            error(note)
        sys.exit(ExitCode.USAGE)
    info(f'Sidewall fit report: {path}')
    for sensitivity in report.refinement_sensitivity:
        if sensitivity.coverage in (Coverage.NOT_PROVIDED, Coverage.PARTIAL):
            info(f'{Axis.Name(sensitivity.axis)}: {sensitivity.diagnostic}')
    if report.fit.status != CalibrationSidewallFitResult.ACCEPTED:
        for diagnostic in report.fit.diagnostics:
            error(diagnostic)
        sys.exit(ExitCode.DIAGNOSTIC_ERRORS)


def run_fit_fringe_command(args: argparse.Namespace):
    from .fringe_report import fit_qualified_fringe
    from kpex_protobuf.kpex.calibration.fit_pb2 import CalibrationFitRefinementCoverage as Coverage
    from kpex_protobuf.kpex.calibration.qualification_pb2 import CalibrationRefinementAxis as Axis
    from kpex_protobuf.kpex.calibration.fringe_fit_pb2 import CalibrationFringeFitResult

    try:
        path, report = fit_qualified_fringe(args.study, args.qualification, args.out_dir,
                                           args.residual_budget_f, args.validation_offsets_um)
    except (OSError, CalibrationError) as exc:
        error(str(exc))
        for note in getattr(exc, '__notes__', ()):
            error(note)
        sys.exit(ExitCode.USAGE)
    info(f'Fringe fit report: {path}')
    for sensitivity in report.refinement_sensitivity:
        if sensitivity.coverage in (Coverage.NOT_PROVIDED, Coverage.PARTIAL):
            info(f'{Axis.Name(sensitivity.axis)}: {sensitivity.diagnostic}')
    if report.fit.status != CalibrationFringeFitResult.ACCEPTED:
        for diagnostic in report.fit.diagnostics:
            error(diagnostic)
        sys.exit(ExitCode.DIAGNOSTIC_ERRORS)
