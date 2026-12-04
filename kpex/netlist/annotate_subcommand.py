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

"""
``netlist annotate``: back-annotate the parasitics of a DSPF netlist onto a schematic netlist (#702),
see :mod:`.dspf_annotation`
"""

from __future__ import annotations

import argparse
import os

import rich.console
import rich.markdown
import rich.text
from rich_argparse import RichHelpFormatter

from ..log import error, info
from ..pex25d.diagnostics import ExitCode
from .dspf_annotation import AnnotationError, annotate_schematic, annotated_netlist_path
from .dspf_reader import DSPFReadError, read_dspf
from .spice_syntax import SpiceSyntaxError


EPILOG = """
The DSPF netlist has the names of the schematic: its subcircuit, nets and instances
(e.g. `kpex extract --schematic … --netlist-format dspf`), regardless of case.
Names that don't match are an error that lists them.

The subcircuit of the schematic keeps its ports, elements and parameters. Each net of the DSPF netlist
becomes its resistor network with its capacitors, and each instance is reconnected to the pins
of its terminals, by their nets, as LVS may exchange symmetric terminals (e.g. `D` and `S` of a MOS).
The schematic's node of a net is its node named after the net, else its first internal node (`*|S`),
else its first instance pin (`*|I`). A ground net the schematic has no node of is ground (`0`).
Other nodes keep their names of the DSPF netlist, e.g. `N0:D`. The other lines stay as written.

The devices keep the parameters of the schematic, without those of the layout (e.g. `AS`, `AD`).

| Exit code | Meaning |
| --------- | ------- |
| 0 | annotated netlist written |
| 1 | the DSPF netlist can't be read, or doesn't match the schematic |
| 2 | invalid options, or file I/O failure |
"""


def add_annotate_subcommand(subparsers: argparse._SubParsersAction) -> argparse.ArgumentParser:
    parser = subparsers.add_parser(
        'annotate', help='Back-annotate the parasitics of a DSPF netlist onto a schematic netlist',
        description='Back-annotate the parasitics of a DSPF netlist onto its subcircuit in a schematic netlist, '
                    'e.g. a testbench, which keeps its node and device names',
        formatter_class=RichHelpFormatter,
        epilog=rich.console.Group(rich.text.Text('Matching and exit codes:', style='argparse.groups'),
                                  rich.markdown.Markdown(EPILOG, style='argparse.text')))
    parser.add_argument('schematic_path', metavar='SCHEMATIC', help='Schematic SPICE netlist')
    parser.add_argument('--dspf', dest='dspf_path', required=True, metavar='DSPF', help='DSPF netlist')
    parser.add_argument('--out-netlist', '-o', dest='output_path', metavar='OUTPUT_NETLIST',
                        help="Output netlist (default: SCHEMATIC with '_annotated' before its extension)")
    return parser


def run_annotate_subcommand(args: argparse.Namespace) -> ExitCode:
    for what, path in (('schematic', args.schematic_path), ('DSPF netlist', args.dspf_path)):
        if not os.path.isfile(path):
            error(f"Can't read the {what} at {path}")
            return ExitCode.USAGE
    output_path: str = args.output_path or annotated_netlist_path(args.schematic_path)
    for path in (args.schematic_path, args.dspf_path):
        if os.path.realpath(output_path) == os.path.realpath(path):
            error(f"The output path is the input path {path}, give another one with --out-netlist")
            return ExitCode.USAGE

    try:
        dspf = read_dspf(args.dspf_path)
        summary = annotate_schematic(args.schematic_path, dspf, output_path,
                                     dspf_label=os.path.basename(args.dspf_path))
    except DSPFReadError as exc:
        error(f"Can't read the DSPF netlist {args.dspf_path}: {exc}")
        return ExitCode.DIAGNOSTIC_ERRORS
    except SpiceSyntaxError as exc:
        error(f"Can't read the schematic {args.schematic_path}: {exc}")
        return ExitCode.DIAGNOSTIC_ERRORS
    except AnnotationError as exc:
        error(str(exc))
        error("The DSPF netlist needs the names of the schematic, e.g. of kpex extract --schematic")
        return ExitCode.DIAGNOSTIC_ERRORS
    except OSError as exc:
        error(str(exc))
        return ExitCode.USAGE
    info(f"{summary.subcircuit_name}: {summary.net_count} nets, {summary.instance_count} instances, "
         f"{summary.resistor_count} resistors, {summary.capacitor_count} capacitors")
    info(f"Wrote annotated netlist to {output_path}")
    return ExitCode.OK
