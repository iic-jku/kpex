#! /usr/bin/env python3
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

from __future__ import annotations

import argparse
import contextlib
from datetime import datetime
from enum import StrEnum
import functools
import gzip
import itertools
import logging
import os
import os.path
from pathlib import Path
import google.protobuf.json_format
import rich.console
import rich.text
from rich_argparse import RichHelpFormatter
import shlex
import shutil
import stat
import sys
from typing import *

if TYPE_CHECKING:
    from kpex_protobuf.kpex.connectivity.connectivity_snapshot_pb2 import ExtractionConnectivity
    from kpex_protobuf.kpex.layout.device_layer_shapes_pb2 import DeviceLayerShapes
    from kpex_protobuf.kpex.pex25d.pex25d_scene_pb2 import PEX25DScene
    from kpex_protobuf.kpex.request.pex_input_pb2 import PEXInput
    from kpex_protobuf.kpex.request.pex_request_pb2 import RExtractionRequest
    from kpex_protobuf.kpex.result.artifact_pb2 import ArtifactReference
    from kpex_protobuf.kpex.result.pex_result_pb2 import (
        ExtractionInputProvenance, FieldSolverCapacitanceResult, PEXResult, RCX25ExtractionSettings,
    )
    from kpex_protobuf.kpex.fastercap.calibration_pb2 import CalibrationControls
    from .fastercap.pex25d_exporter import FasterCapDeck
    from .field_solver_extraction import FieldSolverSelection
    from .pex25d.accounting import SceneCapacitanceMap

import klayout.db as kdb
import klayout.rdb as rdb

from .klayout import capacitance_matrix_interpreter
from .common.artifacts import (
    ArtifactError, ProtobufEncoding, artifact_path, artifact_reference, sha256_file, verify_artifacts,
)
from .common.atomic_output import copy_file_atomically
from .common.connectivity_snapshot import (
    read_connectivity_snapshot, snapshot_labels_by_net_name, snapshot_top_circuit, write_connectivity_snapshot,
)
from .common.extraction_geometry import (
    ExtractionGeometrySource, InMemoryExtractionGeometry, read_extraction_geometry, write_extraction_geometry,
)
from .common.indexed_extraction_geometry import IndexedExtractionGeometryReader
from .common.indexed_file import INDEXED_FILE_SUFFIX
from .common.pex_input import _write_validated_pex_input, connectivity_sha256, prepare_pex_input
from .common.pex_result import (
    extraction_input_provenance, read_pex_result, remove_pex_result, removed_device_problems, result_artifacts,
    stale_result_problems, write_pex_result,
)
from .common.path_validation import (
    FileValidationResult, check_file_spelling, create_directory, create_file_directory, created_directories, lies_in,
    output_alias_problems, resolved_path, same_file, validate_files, write_destination
)
from .env import EnvVar, Env
from ._pex_input_replay import PEXInputReplay, PreparationOption
from .extraction_engine import ExtractionEngine
from .layout_format import LayoutFormat, SUPPORTED_LAYOUT_FORMATS, layout_format
from .fastercap.fastercap_input_builder import FasterCapInputBuilder
from .fastercap.fastercap_error import FasterCapError
from .common.field_solver import FieldSolverError
from .common.processes import ProcessError, usable_core_count
from .fastcap.fastcap_runner import run_fastcap, fastcap_parse_capacitance_matrix
from .fastcap.output_interpreter import FastCapOutputInterpreter
from .klayout.connectivity_snapshot import ConnectivityNetlist, connectivity_netlist, export_connectivity_snapshot
from .klayout.extraction_exclusions import export_extraction_exclusions, restore_exclusions
from .klayout.extraction_geometry import (
    ExtractionGeometryExport, ExtractionGeometryRegions, export_device_layer_shapes,
)
from .klayout.lvs_cache import (
    LVSCacheEntry, LVSInputFingerprint, deck_fingerprint, file_fingerprint, fingerprint_differences,
    lvs_input_fingerprint,
)
from .klayout.lvs_runner import LVSError, LVSRunner
from .klayout.lvsdb_extractor import KLayoutExtractionContext, KLayoutExtractedLayerInfo, LVSDBError, PORT_LABEL_MODES
from .klayout.netlist_expander import NetlistExpander, capacitance_matrix_of_nets, check_field_solver_devices
from .klayout.netlist_csv import NetlistCSVWriter
from .klayout.netlist_printer import NetlistHeader, NetlistPrinter, UnmappedDevicePolicy
from .klayout.netlist_reducer import NetlistReducer
from .klayout.output_files import write_output_file
from .klayout.repair_rdb import repair_rdb
from .klayout.strings import cell_name
from .log import (
    LogLevel,
    set_log_level,
    register_additional_handler,
    deregister_additional_handler,
    # console,
    # debug,
    info,
    warning,
    subproc,
    error,
    rule
)
from .magic.magic_ext_data_structures import MagicPEXRun
from .magic.magic_ext_file_parser import parse_magic_pex_run
from .magic.magic_port_check import MagicJoinedPortsError, check_ports
from .magic.magic_runner import (
    MagicPEXMode,
    MagicShortMode,
    MagicMergeMode,
    MagicUniqueMode,
    run_magic,
    prepare_magic_script,
    validate_prune_fraction,
)
from .magic.magic_log_analyzer import MagicLogAnalyzer
from .netlist.dspf_writer import write_dspf
from .netlist.netlist_convert import convert_to_vacask
from .netlist.netlist_format import NetlistFormat
from .netlist.spice_hierarchy import SpiceEvaluationError
from .netlist.spice_netlist import SpiceNetlist
from .netlist.spice_reader import SpiceReader, SpiceReaderError
from .netlist.spice_syntax import read_subcircuit_ports
from .netlist.vacask_writer import VacaskWriterError, vacask_output_paths
from .pex25d.artifact import (
    CANONICAL_SUFFIX,
    STDIO_PATH,
    ArtifactFormat,
    ArtifactKind,
    ArtifactNamingError,
    infer_artifact_spec,
    named_kind_and_format,
)
from .klayout.pex25d_builder import DEFAULT_GRID_UM
from .pex25d.diagnostics import DiagnosticsReport, ExitCode, diagnostics_stream
from .pex25d.pex25d_cli import Pex25DCLI
from .netlist.netlist_reduction import ReductionMode, reduce_spice_netlist, reduced_netlist_path
from .netlist.reduce_subcommand import add_admittance_check_arguments, admittance_check_options
from .netlist.rc_reduction import ReductionOptions
from .pdk_config import PDK, PDKConfig
from .rcx25.exclusion import (
    BlockKind,
    CutLayers,
    ExclusionError,
    ExclusionMarkerMode,
    Exclusions,
    cells_called_by,
    check_instances_of_cut_cells,
    matches_name,
    parsed_cut_requests,
    selected_marker_layers,
)
from .rcx25._capacitance_inputs import prepare_extraction
from .rcx25._summary import NetworkNodeNames, ParasiticElements, node_names_by_network
from .rcx25.dspf_netlist import DSPFNetlistError, NodeLocations, dspf_netlist
from .rcx25.extraction_reporter import ReportRequest
from .rcx25.extractor import (
    CExtractionTechError,
    ExtractionResults,
    devices_of_cut_cells,
    net_shapes_by_conductor_layer,
    prepare_exclusions,
    prepare_nets_of_exclusions,
    warn_of_ports_without_nodes,
)
from .rcx25.netlist_checks import (
    check_rc_netlist,
    check_schematic_device_classes,
    check_schematic_device_totals,
    check_schematic_pins,
    first_names,
    RCNetlistCheckError,
    undriven_nets,
    undriven_nets_warning,
)
from .rcx25.extraction_result import (
    exclusion_marker_mode_setting, mode_setting, network_net_names,
    port_label_policy_setting, rcx25_extraction_settings, rcx25_pex_result, rcx25_result_summary,
)
from .rcx25.netlist_expander import RCX25NetlistExpander
from .rcx25.pex_mode import PEXMode
from .rcx25.coupling import CouplingPolicy, CouplingPolicyError, apply_coupling_policy
from .rcx25.side_halo import check_side_halo
from .klayout.r_extraction_request import prepare_r_extraction_request, restored_r_extraction_request
from .klayout.rex_core import KLayoutResistanceSolver
from .rcx25.r.r_extractor import RExtractionTechError, RExtractor
from .rcx25.c.device_capacitance_checks import (
    DeviceCapacitanceChecks, describe_device_capacitance_check, device_capacitance_gds_pairs,
)
from .rcx25.c.device_capacitance_references import (
    DeviceCapacitanceCheckError, read_device_capacitance_references, tech_device_capacitance_references,
)
from .run_result import DeviceCounts, FileKind, RESULT_FILE_NAME, RunResult, Stage
from .schematic_devices import schematic_devices
from .schematic_names import SchematicEncodingError, check_schematic_names_are_utf8, use_schematic_device_names
from .device_models import DeviceModelError, DeviceModels
from .tech_info import TechDefError, TechInfo
from .types import NetName
from .tool_version_constraints import (
    MAGIC_EXTRESIST_PRUNE,
    Tool,
    VersionCheckMode,
    check_tool_versions
)
from .util.peak_memory import log_peak_memory
from .util.stdio import is_utf8, printable
from .util.argparse_helpers import (
    HelpMarkdown,
    SectionedHelpFormatter,
    add_argument_with_former_name,
    add_deprecated_argument,
    add_help_subcommand,
    add_log_level_argument,
    add_subcommand_sections,
    delaunay_b,
    handle_help_subcommand,
    multiple_choice_pattern,
    non_negative_micrometers,
    non_negative_number,
    non_negative_square_micrometers,
    number_as_given,
    positive_integer,
    positive_micrometers,
    positive_number,
    positive_spice_seconds,
    relative_error,
    relative_permittivity,
    render_enum_help,
    true_or_false,
    warn_deprecated_options,
    y_or_n,
)
from .util.number_range import DELAUNAY_B_DEFAULT, DELAUNAY_B_MAX
from .version import __version__


# ------------------------------------------------------------------------------------

PROGRAM_NAME = "kpex"
CLI_LOG_NAMES: Final[Tuple[str, str]] = ('kpex_plain.log', 'kpex.log')
_MAGIC_DIRECTORY_PREFIX: Final[str] = 'magic_'
# NOTE: a CSV netlist of more lines is not printed, as a large design has many thousands,
#       which take a minute on the console (#1020)
MAX_PRINTED_NETLIST_CSV_LINES: Final[int] = 100
# of --jobs by default, as more processes need more memory but save little time
MAX_DEFAULT_JOBS: Final[int] = 8
# The input of FastCap2, in the format of FasterCap, and the STL preview of its geometry
_SOLVER_INPUT_DIRECTORY: Final[str] = 'FasterCap_Input_Files'
_GEOMETRY_DIRECTORY: Final[str] = 'Geometries'
# The engines that extract with a field-solver backend, --fastercap with the built-in one, each in a run directory
# of its own, which each run replaces
BACKEND_ENGINES: Final[Tuple[ExtractionEngine, ...]] = (ExtractionEngine.FASTERCAP, ExtractionEngine.FIELD_SOLVER)

# A --board-stack that ends in it names a TechnologyDataset protobuf JSON file, else a packaged board stack
BOARD_STACK_FILE_SUFFIX: Final[str] = '.json'

# The options of 'kpex pex25d' that name the files of its artifacts, '-' for standard output, and their attributes
PEX25D_OUTPUT_OPTIONS: Final[Tuple[Tuple[str, str], ...]] = (('--out-file', 'pex25d_file_path'),
                                                             ('--out-scene', 'pex25d_scene_path'))


class ArgumentValidationError(Exception):
    pass


class InputMode(StrEnum):
    LVSDB = "lvsdb"
    LAYOUT = "layout"  # a layout that KLayout reads, for LVS
    GERBER_JOB = "gerber_job"  # a fabrication job of a PCB, for 'kpex pex25d'
    PEX_INPUT = "pex_input"


class _MagicOutputPaths(NamedTuple):
    log: str
    script: str
    netlist: str
    extraction: str
    resistance: Optional[str]
    report: Optional[str]
    flattened_gds: Optional[str]

    @classmethod
    def of(cls, args: argparse.Namespace) -> _MagicOutputPaths:
        return cls.for_mode(Path(args.output_dir_path), args.effective_cell_name, args.magic_pex_mode,
                            analyze=args.magic_analyze, pre_flatten=args.magic_pre_flatten)

    @classmethod
    def for_mode(cls, run: Path, cell: str, mode: MagicPEXMode, *,
                 analyze: bool, pre_flatten: bool) -> _MagicOutputPaths:
        # The script flattens the selected cell before "extract all".
        directory = run / f'{_MAGIC_DIRECTORY_PREFIX}{mode}'
        prefix = directory / f'{cell}_MAGIC_{mode}'
        return cls(log=f'{prefix}_Output.txt', script=f'{prefix}_Script.tcl',
                   netlist=str(directory / f'{cell}.pex.spice'),
                   extraction=str(directory / f'{cell}.ext'),
                   resistance=str(directory / f'{cell}.res.ext') if mode in (MagicPEXMode.R, MagicPEXMode.RC) else None,
                   report=str(directory / f'{cell}_MAGIC_report.rdb.gz') if analyze else None,
                   flattened_gds=str(directory / f'{cell}.gds') if pre_flatten else None)


def _field_solver_file_name(engine: ExtractionEngine) -> str:
    """
    :return: the name of a field-solver engine in the names of its files
    """
    match engine:
        case ExtractionEngine.FASTERCAP:
            return 'FasterCap'
        case ExtractionEngine.FASTCAP2:
            return 'FastCap2'
        case ExtractionEngine.FIELD_SOLVER:
            return 'FieldSolver'
        case _:
            raise NotImplementedError(f'Field solver output paths for {engine!r}')


class _FieldSolverOutputPaths(NamedTuple):
    log: Optional[str]  # None where the run directory of the backend has it
    raw_csv: str
    average_csv: str
    expanded_netlist: str
    reduced_netlist: str
    expanded_netlist_csv: Optional[str]

    def in_place_files(self) -> Iterator[Path]:
        # KLayout replaces the SPICE netlists
        for path in (self.log, self.raw_csv, self.average_csv, self.expanded_netlist_csv):
            if path is not None:
                yield Path(path)

    @classmethod
    def of(cls, args: argparse.Namespace, engine: ExtractionEngine) -> _FieldSolverOutputPaths:
        prefix = Path(args.output_dir_path) / f'{args.effective_cell_name}_{_field_solver_file_name(engine)}'
        backend = engine in BACKEND_ENGINES
        return cls(log=None if backend else f'{prefix}_Output.txt', raw_csv=f'{prefix}_Result_Matrix_Raw.csv',
                   average_csv=f'{prefix}_Result_Matrix_Avg.csv', expanded_netlist=f'{prefix}_Expanded_Netlist.cir',
                   reduced_netlist=f'{prefix}_Reduced_Netlist.cir',
                   expanded_netlist_csv=f'{prefix}_Expanded_Netlist.csv' if backend else None)


class _LayoutPreparationPaths(NamedTuple):
    exported_gds: str
    dummy_schematic: str

    @classmethod
    def of(cls, args: argparse.Namespace) -> _LayoutPreparationPaths:
        directory = Path(args.output_dir_path)
        cell = args.effective_cell_name
        return cls(exported_gds=str(directory / f'{cell}_exported.gds.gz'),
                   dummy_schematic=str(directory / f'{cell}_dummy_schematic.spice'))


@functools.cache
def side_halo_by_pdk() -> Dict[PDK, float]:
    """
    :return: the side halo (in µm) of the tech info of each PDK, but of those without a readable one,
             which fail their own runs (see validate_args), rather than the help of all
    """
    side_halos: Dict[PDK, float] = {}
    for pdk in PDK:
        try:
            side_halos[pdk] = TechInfo.parse_tech_def(pdk.config.tech_pb_json_path).process_parasitics.side_halo
        except (OSError, TechDefError, google.protobuf.json_format.ParseError):
            continue
    return side_halos


def halo_default_help(halo_by_pdk: Mapping[str, float]) -> str:
    """
    :param halo_by_pdk: the side halo (in µm) of each PDK (see side_halo_by_pdk)
    :return: the default of --halo for its help, the side halo of the tech info,
             e.g. "the tech info's, 8 µm in all PDKs" or "the tech info's, 8 µm in gf180mcuD, 10 µm in sky130A"
    """
    halos = [f"{halo:g} µm in {pdk}" for pdk, halo in sorted(halo_by_pdk.items())]
    if len(set(halo_by_pdk.values())) == 1:
        halos = [f"{next(iter(halo_by_pdk.values())):g} µm in all PDKs"]
    return ', '.join(["the tech info's"] + halos)


def _magic_prune_fraction(text: str) -> float:
    try:
        value = float(text)
        validate_prune_fraction(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    return value


class KpexCLI:
    def __init__(self):
        self.run_result = RunResult()  # NOTE: main starts one per run, this one is for methods called without main

    # ---------------------------------------------------------- argument groups
    #
    # Each group is attached to a *given* parser rather than to one flat parser,
    # so that a subcommand declares exactly the options it can act on. That is
    # the point of the verb layer: `kpex pex25d` cannot be handed --magic-halo,
    # and the validation below no longer has to hand-check which combinations
    # of flags make sense together.

    @staticmethod
    def _add_special_options(parser: argparse.ArgumentParser,
                             include_threads: bool = False) -> None:
        group_special = parser.add_argument_group("Special Options")
        group_special.add_argument("--help", "-h", action='help',
                                   help="show this help message and exit")
        add_log_level_argument(group_special)
        add_argument_with_former_name(group_special, "--tool-version-checks", "--tool_version_checks",
                                      dest='version_check_mode',
                                      default=VersionCheckMode.DEFAULT, type=VersionCheckMode,
                                      choices=list(VersionCheckMode),
                                      help=render_enum_help(topic='tool_version_checks',
                                                            enum_cls=VersionCheckMode))
        if include_threads:
            group_special.add_argument("--threads", dest='num_threads', type=int,
                                       default=os.cpu_count() * 4,
                                       help="number of threads (e.g. for FasterCap, "
                                            "a --field-solver takes at most 256) (default is %(default)s)")

    @staticmethod
    def _add_pex_setup_arguments(parser: argparse.ArgumentParser,
                                 env: Env,
                                 include_spice_output: bool = True) -> None:
        group_pex = parser.add_argument_group("Parasitic Extraction Setup")

        all_pdk_choices = list(PDK) + list(PDK.legacy_aliases().keys())

        default_pdk = env.default_pdk
        pdk_help = render_enum_help(topic='pdk', enum_cls=PDK, print_default=False)
        if default_pdk:
            pdk_help += f" (default is '{default_pdk}')"

        # NOTE: required, but not for a Gerber fabrication job or a saved PEX input (see parse_args)
        group_pex.add_argument("--pdk", dest="pdk", action=PreparationOption,
                               type=PDK.from_string, choices=all_pdk_choices,
                               help=pdk_help, default=default_pdk)

        group_pex.add_argument("--corner", metavar="SCENARIO", action=PreparationOption, default=None,
                               help="Explicit technology scenario for KPEX engines (default: catalog default, "
                                    "nominal for the bundled catalogs). The bundled catalogs also have resistance "
                                    "and capacitance corners, e.g. capiche-low-c and capiche-high-c, and an "
                                    "unknown scenario lists those of the catalog. No transistor-model corner "
                                    "or MAGIC extraction style is inferred")
        group_pex.add_argument("--tech-catalog", dest="tech_catalog_path", metavar="PATH", default=None,
                               help="Technology catalog for --pdk (default: bundled catalog). Selects complete "
                                    "R/C tables, physical stack and device-capacitance references")

        add_argument_with_former_name(group_pex, "--out-dir", "--out_dir",
                                      dest="output_dir_base_path", default="output",
                                      help="Run directory path (default is '%(default)s')")
        group_pex.add_argument("--out-result", dest="out_result_path", default=None, metavar='PATH',
                               help=f"Optional additional path of the result file, which the run directory "
                                    f"has as {RESULT_FILE_NAME}: JSON with the files written (with the ports of "
                                    f"the netlists), the warnings and errors, the exit code and the stage reached, "
                                    f"written at the start of each stage and when the run ends, also if it fails "
                                    f"(see 'Result file' in DEVELOPMENT.md) (default is none)")

        if include_spice_output:
            group_pex.add_argument('--unmapped-devices', choices=list(UnmappedDevicePolicy),
                                   type=UnmappedDevicePolicy, default=UnmappedDevicePolicy.ERROR,
                                   help='Devices without a technology model mapping: error stops netlist export; '
                                        'keep uses KLayout native LVS output with class names and a '
                                        'warning. Supply compatible simulation models yourself. Invalid existing '
                                        'mappings remain errors (default is %(default)s)')
            add_argument_with_former_name(group_pex, "--out-netlist", "--out_netlist", "-o",
                                          dest="output_netlist_path", default=None,
                                          help="Optional additional output path of the netlist, of one engine only, "
                                               "in the --netlist-format. The directory must exist before "
                                               "extraction starts (default is none)")
            # NOTE: deprecated, the name of --out-netlist before --netlist-format
            group_pex.add_argument("--out_spice", dest="output_spice_path", default=None, help=argparse.SUPPRESS)
            add_argument_with_former_name(group_pex, "--netlist-format", "--netlist_format", dest="netlist_format",
                                          default=NetlistFormat.SPICE.value, choices=[f.value for f in NetlistFormat],
                                          help="Format of the netlist the 2.5D engine writes to --out-netlist: "
                                               "'spice', 'vacask' (for the VACASK simulator, converted from the "
                                               "SPICE netlist, as 'netlist convert' does) or 'dspf' (Detailed "
                                               "Standard Parasitic Format 1.5, the SPICE netlist with the nodes of "
                                               "each net). The SPICE netlist "
                                               "and the one of the format are written into the run directory "
                                               "(default is %(default)s)")
            group_pex.add_argument('--out-pex-input', dest='out_pex_input_path', metavar='PATH',
                                   help="Save a self-contained input for a new 2.5D extraction "
                                        "(.pb or .pb.json) and continue the run. The file must be new")
            group_pex.add_argument('--prepare-only', action='store_true',
                                   help="Save the input and stop before extraction. Without --out-pex-input, "
                                        "write <cell>_k25d_pex_input.pb in the run directory")
            group_pex.add_argument('--pex-result-format', dest='pex_result_format',
                                   choices=[encoding.value for encoding in ProtobufEncoding],
                                   default=ProtobufEncoding.BINARY.value,
                                   help="Encoding of the saved extraction result of FasterCap and the 2.5D "
                                        "engine: 'pb' (binary protobuf, compact and fast to read; the 2.5D engine "
                                        "reads its saved geometry a layer at a time) or 'json' "
                                        "(protobuf JSON, readable, for small files kept under version control; "
                                        "the 2.5D engine keeps the whole geometry in memory) "
                                        "(default is %(default)s)")


    @staticmethod
    def _add_pex_input_arguments(parser: argparse.ArgumentParser,
                                 include_schematic: bool = True):
        group_pex_input = parser.add_argument_group("Parasitic Extraction Input",
                                                         description="Either LVS is run, or an existing LVSDB is used")
        add_argument_with_former_name(group_pex_input, "--layout", "--gds", former_short_names=('-g',),
                                      dest="layout_path", default=None, metavar='PATH',
                                      help="Layout, told apart by its content: a file that KLayout reads (GDS2, "
                                           "OASIS, CIF, DXF, LStream; LEF/DEF and MAG by suffix), for LVS, "
                                           "or with 'kpex pex25d' a Gerber fabrication job of a PCB "
                                           "(a ZIP or directory of Gerber X2/RS-274X and Excellon files)")
        if include_schematic:
            group_pex_input.add_argument("--schematic", "-s", dest="schematic_path",
                                         help="Schematic SPICE netlist path. Unambiguously matched nets without "
                                              "a label get their schematic names, except in MAGIC output. "
                                              "2.5D output also follows its top port order and uses the matched "
                                              "device names. Parallel MOS fingers get _0, _1, ... suffixes. "
                                              "--check checks device classes, totals and top pins. "
                                              "Use regular LVS for full verification")
        else:
            # NOTE: a schematic is checked against the extracted netlist, which this command doesn't write
            parser.set_defaults(schematic_path=None)
        # Developer shortcut, not a supported entry point. It exists so that a
        # PEX25D or engine run can be repeated without paying for LVS again while
        # working on the code downstream of it. An LVSDB is tied to the kpex
        # version and PDK that produced it and is not an interchange format —
        # PEX25D is. Anyone who wants to hand a scene to somebody else, or keep
        # one, should be writing PEX25D, not passing LVSDBs around.
        group_pex_input.add_argument("--lvsdb", "-l", dest="lvsdb_path", default=None,
                                     help="KLayout PEX-LVSDB path from a previous run "
                                          "(bypass PEX-LVS, also with --layout, which then gives what the LVSDB "
                                          "lacks, e.g. the shapes of --exclusion-markers). Developer shortcut for "
                                          "re-running without repeating LVS; not an "
                                          "interchange format — use PEX25D for that")
        group_pex_input.add_argument("--cell", "-c", dest="cell_name", action=PreparationOption, default=None,
                                     help="Cell (default is the top cell)")
        group_pex_input.add_argument("--port-labels", choices=PORT_LABEL_MODES, action=PreparationOption, default='auto',
                                     help="Port labels: auto uses top-level labels when the top has a pin label, "
                                          "otherwise labels of the whole hierarchy; top always uses top-level "
                                          "labels. Needs --layout to identify top-level labels; with --lvsdb alone, "
                                          "auto keeps hierarchical labels (default is %(default)s)")

        group_pex_input.add_argument("--cache-lvs", dest="cache_lvs",
                                     type=true_or_false, default=True,
                                     help="Reuse the cached LVSDB while the LVS inputs are unchanged "
                                          "(layout, LVS deck, KLayout version) (default is %(default)s)")
        group_pex_input.add_argument("--cache-dir", dest="cache_dir_path", default=None,
                                     help="Path for cached LVSDB (default is .kpex_cache within --out-dir)")
        group_pex_input.add_argument("--lvs-verbose", dest="klayout_lvs_verbose",
                                     type=true_or_false, default=False,
                                     help="Verbose KLayout LVS output (default is %(default)s)")


    @staticmethod
    def _add_engine_arguments(parser: argparse.ArgumentParser) -> None:
        group_pex_options = parser.add_argument_group("Extraction Engines")
        group_pex_options.add_argument("--fastercap", dest="run_fastercap",
                                      action='store_true', default=False,
                                      help="Run FasterCap engine (default is %(default)s)")
        group_pex_options.add_argument("--fastcap", dest="run_fastcap",
                                      action='store_true', default=False,
                                      help="Run FastCap2 engine (default is %(default)s)")
        group_pex_options.add_argument("--magic", dest="run_magic",
                                      action='store_true', default=False,
                                      help="Run MAGIC engine (default is %(default)s)")
        group_pex_options.add_argument("--2.5D", dest="run_2_5D",
                                      action='store_true', default=False,
                                      help="Run 2.5D analytical engine (default is %(default)s)")
        group_pex_options.add_argument("--field-solver", dest="field_solver", metavar="NAME", default=None,
                                      help="Run an installed field-solver backend, given as name or "
                                           "distribution:name, on the physical scene of FasterCap (default: none)")

    @staticmethod
    def _add_field_solver_arguments(parser: argparse.ArgumentParser):
        group = parser.add_argument_group("Field-Solver Options")
        group.add_argument("--field-solver-exe", dest="field_solver_exe_path", metavar="PATH", default=None,
                           help="Executable of the --field-solver backend (default: the backend's)")
        group.add_argument("--field-solver-options", dest="field_solver_options_path", metavar="FILE",
                           type=Path, default=None,
                           help="Numerical controls of the --field-solver backend, as its complete control "
                                "message in protobuf JSON (default: the backend's)")


    @staticmethod
    def _add_extraction_options(parser: argparse.ArgumentParser) -> None:
        group_pex_options = parser.add_argument_group("Parasitic Extraction Options")
        group_pex_options.add_argument("--blackbox", dest="blackbox_devices",
                                      action=PreparationOption, type=true_or_false,
                                      default=False,  # TODO: in the future this should be True by default
                                      help="Blackbox devices like MIM/MOM caps, as they are handled by SPICE models "
                                           "(default is %(default)s for testing now)")

    @staticmethod
    def _add_tech_arguments(parser: argparse.ArgumentParser) -> None:
        group_tech = parser.add_argument_group("Technology Options")
        group_tech.add_argument("--diel", dest="dielectric_filter",
                                action=PreparationOption, type=multiple_choice_pattern, default="all",
                                help=f"Comma separated list of dielectric filter patterns. "
                                     f"Allowed patterns are: (none, all, -dielname1, +dielname2), "
                                     f"where -dielname1 alone means all,-dielname1 (give it as --diel=-dielname1) "
                                     f"and +dielname2 alone none,+dielname2 (default is %(default)s)")

    @staticmethod
    def _add_fastercap_arguments(parser: argparse.ArgumentParser) -> None:
        group_fastercap = parser.add_argument_group("FasterCap Options")
        add_argument_with_former_name(group_fastercap, "--k-void", "--k_void", "-k", dest="k_void",
                                      type=relative_permittivity, default=3.9,
                                      help="Dielectric constant of void, >= 1 (default is %(default)s)")

        # NOTE: these reach the FasterCap and FastCap2 input only, KPEX/2.5D triangulates with values of its own
        add_argument_with_former_name(group_fastercap, "--delaunay-amax", "--delaunay_amax", "-a", dest="delaunay_amax",
                                      type=non_negative_square_micrometers, default=50,
                                      help="Delaunay triangulation maximum area (default is %(default)s)")
        add_argument_with_former_name(group_fastercap, "--delaunay-b", "--delaunay_b", "-b", dest="delaunay_b",
                                      type=delaunay_b, default=DELAUNAY_B_DEFAULT,
                                      help=f"Delaunay triangulation b = 2·sin(minimum angle), "
                                           f"from 0 to {DELAUNAY_B_MAX:g} (default is %(default)s)")
        add_argument_with_former_name(group_fastercap, "--geo-check", "--geo_check", dest="geometry_check",
                                      type=true_or_false, default=False,
                                      help=f"Validate geometries before passing to FasterCap or FastCap2 "
                                           f"(default is False)")
        group_fastercap.add_argument("--tolerance", dest="fastercap_tolerance",
                                     type=relative_error, default=0.05,
                                     help="FasterCap -aX relative error tolerance, > 0 and < 1 (default is %(default)s)")
        add_argument_with_former_name(group_fastercap, "--d-coeff", "--d_coeff", dest="fastercap_d_coeff",
                                      type=positive_number, default=0.5,
                                      help=f"FasterCap -d direct potential interaction coefficient to mesh refinement "
                                           f"(default is %(default)s)")
        add_deprecated_argument(group_fastercap, "--mesh", dest="fastercap_mesh_refinement_value",
                                type=float, default=None,
                                advice="it has no effect, as FasterCap's automatic refinement (--tolerance) overrides it",
                                help="FasterCap -m mesh relative refinement value")
        group_fastercap.add_argument("--ooc", dest="fastercap_ooc_condition",
                                     type=non_negative_number, default=2,
                                     help="FasterCap -f out-of-core free memory to link memory condition "
                                          "(0 = don't go OOC, default is %(default)s)")
        add_argument_with_former_name(group_fastercap, "--auto-precond", "--auto_precond",
                                      dest="fastercap_auto_preconditioner",
                                      type=true_or_false, default=True,
                                      help=f"FasterCap -ap Automatic preconditioner usage, else Jacobi "
                                           f"(default is %(default)s)")
        group_fastercap.add_argument("--galerkin", dest="fastercap_galerkin_scheme",
                                     action='store_true', default=False,
                                     help=f"FasterCap -g Use Galerkin scheme (default is %(default)s)")
        add_deprecated_argument(group_fastercap, "--jacobi", dest="fastercap_jacobi_preconditioner",
                                nargs=0, const=True, default=False,
                                advice="it has no effect, as FasterCap's preconditioner is Jacobi "
                                       "unless --auto-precond selects one",
                                help="FasterCap -pj Use Jacobi preconditioner")


    @staticmethod
    def _add_magic_arguments(parser: argparse.ArgumentParser):
        group_magic = parser.add_argument_group("MAGIC Options")

        group_magic.add_argument('--magicrc', dest='magicrc_path',
                                 help="MAGIC configuration file (default $PDK_ROOT/<pdk>/libs.tech/magic/"
                                      "<pdk>.magicrc for the selected --pdk)")
        add_argument_with_former_name(group_magic, "--magic-mode", "--magic_mode", dest='magic_pex_mode',
                                      default=MagicPEXMode.DEFAULT, type=MagicPEXMode, choices=list(MagicPEXMode),
                                      help=render_enum_help(topic='magic_mode', enum_cls=MagicPEXMode))
        add_argument_with_former_name(group_magic, "--magic-cthresh", "--magic_cthresh", dest="magic_cthresh",
                                      type=float, default=0.01,
                                      help="Threshold (in fF) for ignored parasitic capacitances "
                                           "(default is %(default)s). (MAGIC command: ext2spice cthresh <value>)")
        add_argument_with_former_name(group_magic, "--magic-rthresh", "--magic_rthresh", dest="magic_rthresh",
                                      type=float, default=100,
                                      help="Threshold (in Ω) for ignored parasitic resistances "
                                           "(default is %(default)s). (MAGIC command: ext2spice rthresh <value>)")
        add_argument_with_former_name(group_magic, "--magic-thresh", "--magic_thresh", dest="magic_thresh",
                                      type=float, default=None,
                                      help="Lumped resistance threshold (in mΩ) to trigger network extraction. "
                                           "If not supplied, MAGIC's default is implicitly used. "
                                           "(MAGIC command: extresist threshold <value>)")
        add_argument_with_former_name(group_magic, "--magic-minres", "--magic_minres", dest="magic_minres",
                                      type=float, default=None,
                                      help="Threshold (in mΩ) for removing individual resistors during network simplification. "
                                           "If not supplied, MAGIC's default is implicitly used. "
                                           "(MAGIC command: extresist minres <value>)")
        add_argument_with_former_name(group_magic, "--magic-mindel", "--magic_mindel", dest="magic_mindel",
                                      type=float, default=None,
                                      help="Minimum delay threshold (in ps) to trigger network extraction. "
                                           "If not supplied, MAGIC's default is implicitly used. "
                                           "(MAGIC command: extresist mindelay <value>)")
        add_argument_with_former_name(group_magic, "--magic-prune", "--magic_prune", dest="magic_prune",
                                      type=_magic_prune_fraction, default=None,
                                      help="Minimum threshold (as a fraction in [0, 1.0)) for pruning negligible resistors "
                                           "after network extraction. Requires MAGIC >= 8.3.698. "
                                           "0 disables this pruning pass, not other network simplification. "
                                           "The fraction must be finite and remain below 1 in single precision. "
                                           "If not supplied, MAGIC's default is implicitly used. "
                                           "(MAGIC command: extresist prune <value>)")
        add_argument_with_former_name(group_magic, "--magic-halo", "--magic_halo", dest="magic_halo",
                                      type=float, default=None,
                                      help="Custom sidewall halo distance (in µm) "
                                           "(MAGIC command: extract halo <value>) (default is no custom halo)")
        add_argument_with_former_name(group_magic, "--magic-short", "--magic_short", dest='magic_short_mode',
                                      default=MagicShortMode.DEFAULT, type=MagicShortMode, choices=list(MagicShortMode),
                                      help=render_enum_help(topic='magic_short', enum_cls=MagicShortMode))
        add_argument_with_former_name(group_magic, "--magic-merge", "--magic_merge", dest='magic_merge_mode',
                                      default=MagicMergeMode.DEFAULT, type=MagicMergeMode, choices=list(MagicMergeMode),
                                      help=render_enum_help(topic='magic_merge', enum_cls=MagicMergeMode))
        add_argument_with_former_name(group_magic, "--magic-pre-flatten", "--magic_pre_flatten",
                                      dest='magic_pre_flatten',
                                      action='store_true', default=False,
                                      help="Flatten the input layout before MAGIC reads it (default is %(default)s).")
        add_argument_with_former_name(group_magic, "--magic-unique", "--magic_unique", dest='magic_unique_mode',
                                      default=MagicUniqueMode.DEFAULT, type=MagicUniqueMode,
                                      choices=list(MagicUniqueMode),
                                      help="Control net uniqueness during extraction "
                                      " ('implicit' omits the command, uses MAGIC's default value). "
                                      + render_enum_help(topic='magic_unique', enum_cls=MagicUniqueMode))
        add_argument_with_former_name(group_magic, "--magic-analyze", "--magic_analyze", dest='magic_analyze',
                                      type=true_or_false, default=False,
                                      help="Analyze MAGIC extraction files (report as KLayout RDB)")

    @staticmethod
    def _add_analytical_25d_arguments(parser: argparse.ArgumentParser, *, show_halo_defaults: bool):
        group_25d = parser.add_argument_group("2.5D Options")
        group_25d.add_argument("--mode", dest='pex_mode',
                               default=PEXMode.DEFAULT, action=PreparationOption, type=PEXMode, choices=list(PEXMode),
                               help='C: capacitance with grounded coupling; CC: coupled capacitance; '
                                    'RC: resistance and coupled capacitance; R: resistance only. '
                                    + render_enum_help(topic='mode', enum_cls=PEXMode))
        group_25d.add_argument('--coupling', dest='coupling_policy', type=CouplingPolicy,
                               choices=list(CouplingPolicy), default=None,
                               help='2.5D capacitance output: coupled retains all pairs. Grounded first eliminates '
                                    'capacitor-only floating conductors exactly, then replaces inter-net pairs '
                                    'with their full value to the substrate at each endpoint. '
                                    'Defaults to grounded for C and coupled for CC/RC. '
                                    'Geometry reports and device-capacitance checks stay coupled')
        group_25d.add_argument("--halo", dest="halo",
                                 action=PreparationOption, type=positive_micrometers, default=None,
                                 help="Custom sidewall halo distance (in µm) to override tech info "
                                      + (f"(default is {halo_default_help(side_halo_by_pdk())})"
                                         if show_halo_defaults else ''))
        group_25d.add_argument("--scale", dest="scale_ratio_to_fit_halo",
                                action=PreparationOption, type=true_or_false, default=True,
                                help=f"Scale fringe ratios, so that halo distance is 100%% (default is %(default)s)")
        group_25d.add_argument('--jobs', dest='job_count', metavar='N', type=positive_integer, default=None,
                               help='Processes that extract the resistances and the capacitances of a large layout '
                                    'at the same time. The results are the same for any number, but each '
                                    'process needs memory: some 130 MB for a design with a million edges, '
                                    'in RC mode 500 MB. By default as many as there are cores '
                                    f'for kpex, at most {MAX_DEFAULT_JOBS}. A single process for the capacitances with '
                                    'exclusion markers, --cut, --exclude-net, --check-device-caps or --report-caps y')
        group_25d.add_argument("--check", dest="check_rc_netlist",
                               type=true_or_false, default=None,
                               help="Fail the run (after writing the netlist), if the extracted netlist is "
                                    "inconsistent with the LVS netlist, e.g. a device terminal off the resistor "
                                    "network of its net, a port that touches nothing, or a lost capacitance, "
                                    "or if the LVS netlist lacks a device class of the schematic (--schematic, "
                                    "or the one of --from-pex-input) or differs in its totals (e.g. Σ W·L of a MOS), "
                                    "or if the ports of the netlist differ from the pins of the top circuit "
                                    "of the schematic, but the substrate, the pins that reach only bulk terminals "
                                    "(unless a port has their name), and the ports for models "
                                    "(default is True for --mode RC, otherwise these are warnings)")
        group_25d.add_argument('--check-device-caps', dest='device_capacitance_reference_path', metavar='JSON',
                               nargs='?', const='',
                               help='Compare marker-internal capacitor-plate coupling with nominal tech-info '
                                    'model references. An optional JSON file replaces the selection with explicit '
                                    'references and ratio bounds. Needs --layout, --2.5D, --blackbox y and --mode C, CC '
                                    'or RC, or a --from-pex-input prepared with --layout and --blackbox y. '
                                    'Reports only referenced device/terminal pairs, without default ratio bounds')
        group_25d.add_argument("--reduce", dest="reduce_mode",
                               default=ReductionMode.DEFAULT.value, choices=[m.value for m in ReductionMode],
                               help="Reduce the netlist of --mode R or RC, with the passes of 'netlist reduce': "
                                    "'floating' merges the floating islands and eliminates the capacitor-only nodes "
                                    "exactly, 'ticer' also eliminates the nodes whose time constant is at most "
                                    "--reduce-tau (the error grows with the frequency, and losses are not kept). "
                                    "Written next to the netlist (*_k25d_pex_netlist_reduced.spice), "
                                    "and to --out-netlist. "
                                    + render_enum_help(topic='reduce', enum_cls=ReductionMode))
        add_argument_with_former_name(group_25d, "--reduce-tau", "--reduce_tau", dest="reduce_tau", metavar="TAU",
                                      type=positive_spice_seconds, default=None,
                                      help=f"TICER's time constant threshold in s for --reduce ticer, a SPICE number "
                                           f"like '0.1p' (default is {ReductionOptions().ticer_tau * 1e12:g}p)")
        add_admittance_check_arguments(group_25d)
        group_25d.add_argument('--from-pex-input', dest='from_pex_input_path', metavar='PATH',
                               help="Extract from a self-contained PEX input (.pb or .pb.json) "
                                    "with its saved settings and technology. With --from-result RESULT, "
                                    "supply the same input to rewrite netlists without extracting.")
        group_25d.add_argument('--from-result', dest='from_result_path', metavar='PATH', default=None,
                               help="Write the netlists again from a saved result of the 2.5D engine "
                                    "(*_k25d_pex_result.pb or .pb.json), without extracting. Give its "
                                    "--from-pex-input PATH or its original layout or LVS database, technology "
                                    "and extraction options. The netlist options, "
                                    "e.g. --netlist-format, --coupling, --reduce, --check and --out-netlist, "
                                    "may differ. A result of the LVS of a run reads the LVS database "
                                    "next to it instead of running LVS. "
                                    "With --field-solver NAME, collect a saved result of that backend "
                                    "(*_FieldSolver_Result.pb or .pb.json) again from the solver outputs "
                                    "that it records, without running the solver, and write its SPICE netlists, "
                                    "e.g. into another --out-netlist. "
                                    "Give its --lvsdb, technology and extraction options")
        group_25d.add_argument("--report-resistances", dest="report_resistances", type=true_or_false, default=False,
                               help="Write each node and resistor of the resistor networks into a report for "
                                    "the marker browser of KLayout (*_k25d_pex_report.rdb.gz), which takes much "
                                    "memory and time on large layouts. Needs --mode R or RC. "
                                    "No report without this option or --report-caps y (default is %(default)s)")
        add_argument_with_former_name(group_25d, "--report-caps", "--report_caps", dest="report_caps",
                                      type=true_or_false, default=False,
                                      help="Write each capacitance contribution with its shapes into the report "
                                           "(*_k25d_pex_report.rdb.gz), which takes much memory and time "
                                           "on large layouts. Needs --mode C, CC or RC. With --log-level debug, "
                                           "also the neighborhood of each edge (default is %(default)s)")


    @staticmethod
    def _add_exclusion_arguments(parser: argparse.ArgumentParser):
        group = parser.add_argument_group("Exclusion Options",
                                          "Leave parts of the layout to models or ideal sources, with the 2.5D engine "
                                          "or the field solvers. The netlists of the field solvers, and of --mode CC, "
                                          "have one node per net, so no ports for models")
        group.add_argument("--exclusion-markers", dest='exclusion_marker_mode',
                           default=ExclusionMarkerMode.DEFAULT, type=ExclusionMarkerMode,
                           choices=list(ExclusionMarkerMode),
                           help="What to do with the exclusion markers of the PDK (e.g. IHP NoRCX.drawing), which "
                                "mark what a model has the parasitics of: 'ignore' extracts what is within them, "
                                "'tie' leaves out the capacitances within them and to the substrate, but not "
                                "the shapes, which still shield the rest of the layout, nor their capacitances "
                                "to it, and has no resistance within them, so that each net stays connected "
                                "across them, 'ports' does the same, but each cut of a net at a marker and each "
                                "device terminal within it is a port of the netlist, for a model to connect, "
                                "named after the pin of the net within the marker nearest to it, otherwise "
                                "<net>__m<marker>_<number>. Needs --layout, which has the markers. "
                                + render_enum_help(topic='exclusion_markers', enum_cls=ExclusionMarkerMode))
        group.add_argument("--exclusion-marker-layer", dest='exclusion_marker_layers', action='append',
                           default=None, metavar='LAYER',
                           help="An exclusion marker of the PDK by its name (e.g. IHP Metal3.noqrc), or any layer "
                                "of the layout, as L/D for all layers of the stack, or as L/D:layer,layer for "
                                "these (e.g. 235/5:met2,met3), which also is how a PDK without exclusion markers "
                                "(sky130A, gf180mcuD) gets them. Repeatable, it replaces the markers "
                                "the PDK has on by default, e.g. NoRCX.drawing")
        group.add_argument("--cut", dest='cut_specifications', action='append', default=None,
                           metavar='CELL[=PREFIX]',
                           help="Leave the instances of the cell (a name, or a glob pattern) to a model, "
                                "like what an exclusion marker marks, but only on the shapes of the cell, so that "
                                "routing over it stays extracted, and leave out its devices. Where a net enters "
                                "it is a port of the netlist: PREFIX__PIN by a label of the cell on the net, "
                                "by the terminal of a removed device, otherwise PREFIX__NET_NUMBER, the prefix "
                                "by default the name of the cell and a number. Needs --layout. Repeatable")
        group.add_argument("--cut-keep-net", dest='cut_kept_net_patterns', action='append', default=None,
                           metavar='NET',
                           help="Extract the shapes of the net (a name, or a glob pattern) within the cells "
                                "of --cut like the rest of the layout, e.g. a guard ring. Repeatable")
        group.add_argument("--exclude-net", dest='excluded_net_patterns', action='append', default=None,
                           metavar='NET',
                           help="Leave the net (a name, or a glob pattern) to a model or an ideal source, "
                                "e.g. the power grid of a block, which the top level extracts: it has no "
                                "resistance, and no capacitance to the substrate, while the capacitances "
                                "between it and other nets stay. Repeatable")

    @staticmethod
    def _add_pex25d_output_arguments(parser: argparse.ArgumentParser) -> None:
        group_out = parser.add_argument_group(
            "PEX25D Output",
            description="At least one of --out-file / --out-scene must be given. "
                        "They are two options rather than one --emit switch because the "
                        "two artifacts are different things with different consumers, and "
                        "a single switch would leave it unclear where each one lands."
        )
        add_argument_with_former_name(group_out, "--out-file", "--output_file", dest='pex25d_file_path',
                                      default=None, metavar='PATH',
                               help="Write the unresolved PEX25DFile here ('-' for stdout). "
                                    "The literal form: one message per PEX25D record, "
                                    "references still plain strings, nothing derived. This is "
                                    "what a reader produces and what a validator checks.")
        add_argument_with_former_name(group_out, "--out-scene", "--output_scene", dest='pex25d_scene_path',
                                      default=None, metavar='PATH',
                               help="Write the resolved PEX25DScene here ('-' for stdout). "
                                    "The adapter-ready form: absolute z extents, CONNECTS / "
                                    "BETWEEN / WRAPS resolved, wrap depth flattened, terminal "
                                    "intersections computed.")
        group_out.add_argument("--format", dest='pex25d_format',
                               default=ArtifactFormat.AUTO, type=ArtifactFormat,
                               choices=list(ArtifactFormat),
                               help="Override the encoding otherwise inferred from the output "
                                    "file names (default is '%(default)s'). Naming convention: "
                                    "NAME.pex25d is text, NAME.pex25d.pb is binary protobuf, "
                                    "NAME.pex25d.textpb is protobuf text format, and a .scene "
                                    "infix marks a resolved scene. A trailing .gz is honoured.")
        group_out.add_argument("--grid", dest='pex25d_grid',
                               default=DEFAULT_GRID_UM, metavar='UM',
                               help="Coordinate grid in µm (default is %(default)s). "
                                    "Every z offset, thickness and coordinate must be "
                                    "an integer multiple of it, and it must divide the "
                                    "layout DBU exactly.")
        add_argument_with_former_name(group_out, "--domain-margin", "--domain_margin", dest='pex25d_domain_margin',
                                      type=non_negative_micrometers, default=None, metavar='UM',
                                      help="Emit DOMAIN_MARGIN with this clearance in µm "
                                           "(default is none, leaving the domain unset for "
                                           "the solver adapter to choose)")
        group_out.add_argument("--validate", dest='pex25d_validate',
                               type=true_or_false, default=True,
                               help="Check the generated artifacts against the reference "
                                    "validator before reporting (default is %(default)s). "
                                    "A defect in the technology data — a profile declared "
                                    "twice, a film anchored on the wrong link — otherwise "
                                    "shows up only when somebody runs 'pex25d validate' on "
                                    "the result. The artifacts are written either way; the "
                                    "diagnostics decide the exit code.")
        group_out.add_argument("--comments", dest='pex25d_comments',
                               type=true_or_false, default=False,
                               help="Include the syntax hints from the specification as "
                                    "comments (default is %(default)s). Text format only — "
                                    "the protobuf encodings have no comments.")
        add_argument_with_former_name(group_out, "--with-source-refs", "--with_source_refs",
                                      dest='pex25d_with_source_refs',
                                      type=true_or_false, default=False,
                                      help="Populate every SourceRef (default is %(default)s). "
                                           "Protobuf output formats only — the text format has no "
                                           "spelling for a source reference. Roughly doubles the size "
                                           "of a layout-scale file, and means little for geometry "
                                           "built in memory rather than parsed from text; useful "
                                           "mainly when diffing generated output against a "
                                           "hand-written file.")

    @staticmethod
    def _add_board_input_arguments(parser: argparse.ArgumentParser):
        group_board = parser.add_argument_group(
            "Board Input",
            description="For a Gerber fabrication job as --layout. Either --board-stack or the stack_preset of "
                        "--gerber-settings selects the board stack, not both")
        group_board.add_argument("--gerber-settings", dest="gerber_settings_path", default=None, metavar='PATH',
                                 help="Settings of the import: GerberCouponSettings protobuf JSON with the "
                                      "electrical reference, the air above and below, plating, net seeds, roles "
                                      "of files and solder masks, and optionally the board stack "
                                      "(stack_preset and material_scenario). Required for a Gerber fabrication job")
        group_board.add_argument("--board-stack", dest="board_stack", default=None, metavar='ID|PATH',
                                 help="Board stack: a packaged one by its ID, e.g. JLC04161H-7628, or a "
                                      "TechnologyDataset protobuf JSON file (a name ending in .json)")
        group_board.add_argument("--board-material-scenario", dest="board_material_scenario", default=None,
                                 metavar='ID',
                                 help="Material scenario of --board-stack (default is its only one)")

    # ------------------------------------------------------------------ parsing

    @staticmethod
    def parse_args(arg_list: List[str],
                   env: Env) -> argparse.Namespace:
        # epilog = f"See '{PROGRAM_NAME} <subcommand> -h' for help on subcommand"
        epilog = EnvVar.help_epilog_table()
        epilog_md = rich.console.Group(
            rich.text.Text('Environmental variables:', style='argparse.groups'),
            HelpMarkdown(epilog)
        )
        main_parser = argparse.ArgumentParser(prog=PROGRAM_NAME,
                                              description=f"{PROGRAM_NAME}: "
                                                          f"KLayout-integrated Parasitic Extraction Tool",
                                              epilog=epilog_md,
                                              add_help=False,
                                              formatter_class=SectionedHelpFormatter)

        group_special = main_parser.add_argument_group("Special Options")
        group_special.add_argument("--help", "-h", action='help',
                                   help="show this help message and exit")
        group_special.add_argument("--version", "-v", action='version',
                                   version=f'{PROGRAM_NAME} {__version__}')

        subparsers = main_parser.add_subparsers(dest="command", metavar='<subcommand>')

        parser_extract = subparsers.add_parser(
            "extract",
            help="Run one or more parasitic extraction engines",
            description="Run PEX end to end: LVS for connectivity, then the selected "
                        "engine(s), then netlist expansion and reduction.",
            add_help=False, formatter_class=RichHelpFormatter, epilog=epilog_md)
        KpexCLI._add_special_options(parser_extract, include_threads=True)
        KpexCLI._add_pex_setup_arguments(parser_extract, env)
        KpexCLI._add_pex_input_arguments(parser_extract)
        KpexCLI._add_engine_arguments(parser_extract)
        KpexCLI._add_extraction_options(parser_extract)
        KpexCLI._add_tech_arguments(parser_extract)
        KpexCLI._add_fastercap_arguments(parser_extract)
        KpexCLI._add_field_solver_arguments(parser_extract)
        KpexCLI._add_magic_arguments(parser_extract)
        if arg_list is None:
            arg_list = sys.argv[1:]
        # Help may list installed PDKs. Extraction from a file must never read their catalogs.
        KpexCLI._add_analytical_25d_arguments(
            parser_extract, show_halo_defaults=arg_list[:1] == ['help'] or bool({'-h', '--help'} & set(arg_list)))
        KpexCLI._add_exclusion_arguments(parser_extract)

        parser_pex25d = subparsers.add_parser(
            "pex25d",
            help="Generate PEX25D solver input from a layout, without running a solver",
            description="Run LVS for connectivity, or import a Gerber fabrication job, and write "
                        "the scene as PEX25D, stopping before any engine is started. This is the cut point in the "
                        "pipeline that lets the geometry be inspected, archived, diffed, "
                        "or handed to somebody else's solver. Format-only work on the "
                        "result — validating, re-encoding, exporting to an engine's "
                        "native input — is the standalone 'pex25d' tool's job.",
            add_help=False, formatter_class=RichHelpFormatter, epilog=epilog_md)
        KpexCLI._add_special_options(parser_pex25d)
        KpexCLI._add_pex_setup_arguments(parser_pex25d, env, include_spice_output=False)
        KpexCLI._add_pex_input_arguments(parser_pex25d, include_schematic=False)
        KpexCLI._add_board_input_arguments(parser_pex25d)
        KpexCLI._add_extraction_options(parser_pex25d)
        KpexCLI._add_tech_arguments(parser_pex25d)
        KpexCLI._add_pex25d_output_arguments(parser_pex25d)
        Pex25DCLI._add_diagnostics_arguments(parser_pex25d)

        parser_calibrate = subparsers.add_parser(
            "calibrate",
            help="Prepare, solve, collect, qualify, fit and export calibration candidates",
            description="Prepare patterns, run bounded field solves and collect raw matrices. "
                        "Qualify numerical stabilization before coefficient fitting.",
            formatter_class=RichHelpFormatter)
        if 'calibrate' in arg_list:  # NOTE: other commands need not wait for the calibration modules
            from .calibration.cli import add_calibration_commands
            add_calibration_commands(parser_calibrate)
        from .technology_cli import add_technology_subparser
        add_technology_subparser(subparsers)

        add_help_subcommand(subparsers)
        add_subcommand_sections(main_parser, subparsers, KpexCLI.SUBCOMMAND_SECTIONS)

        args = main_parser.parse_args(arg_list)
        handle_help_subcommand(main_parser, args)
        if args.command is None:
            main_parser.print_help()
            sys.exit(ExitCode.USAGE)
        if args.command in ('calibrate', 'technology'):
            return args
        args.device_capacitance_references = None
        args.layout_format = KpexCLI._check_layout_input(args, parser_extract if args.command == 'extract'
                                                         else parser_pex25d)
        if args.command == 'extract':
            if args.from_pex_input_path is not None or args.prepare_only or args.out_pex_input_path is not None:
                KpexCLI._check_pex_input_options(args, parser_extract)
            if (args.from_result_path is not None and args.run_2_5D and args.from_pex_input_path is None
                    and args.layout_path is None and args.lvsdb_path is None):
                parser_extract.error('--from-result needs --from-pex-input for a saved PEX input, '
                                     'or the original --layout or --lvsdb for a layout extraction')
            if args.from_pex_input_path is None and args.pdk is None:
                parser_extract.error('the following arguments are required: --pdk')
            if args.run_magic and args.magicrc_path is None:
                args.magicrc_path = env.magicrc_path(args.pdk)
            # NOTE: the other engines extract capacitances, regardless of --mode
            if (args.coupling_policy is not None or '--mode' in getattr(args, 'preparation_options', ())) \
                    and not args.run_2_5D:
                parser_extract.error('--mode and --coupling apply to the analytical engine and need --2.5D')
            if args.coupling_policy is not None or args.pex_mode == PEXMode.C:
                if not args.pex_mode.need_capacitance():
                    parser_extract.error('--coupling needs --mode C, CC or RC; R extracts no capacitance')
                if args.pex_mode == PEXMode.C and args.coupling_policy not in (None, CouplingPolicy.GROUNDED):
                    parser_extract.error('--mode C means grounded coupling; use --mode CC for other coupling policies')
            if args.coupling_policy is None and args.from_pex_input_path is None:
                args.coupling_policy = (CouplingPolicy.GROUNDED if args.pex_mode == PEXMode.C
                                        else CouplingPolicy.COUPLED)
            try:
                args.admittance_check_options = admittance_check_options(args)
            except ValueError as exc:
                parser_extract.error(str(exc))
            if args.from_result_path is not None:
                field_solver = args.field_solver is not None
                if not args.run_2_5D and not field_solver:
                    parser_extract.error('--from-result writes the netlists of a saved result of the 2.5D engine, '
                                         'it needs --2.5D, or of a field-solver backend, '
                                         'it needs --field-solver NAME')
                if args.run_2_5D and field_solver:
                    parser_extract.error('--from-result writes the netlists of one saved result, '
                                         'of the 2.5D engine (--2.5D) or of a field-solver backend (--field-solver)')
                extracting = [option for option, given in (
                    ('--magic', args.run_magic), ('--fastercap', args.run_fastercap), ('--fastcap', args.run_fastcap),
                    ('--check-device-caps', args.device_capacitance_reference_path is not None),
                    *KpexCLI.report_options(args), ('--jobs', args.job_count is not None)) if given]
                if extracting:
                    parser_extract.error(f'--from-result writes netlists without extracting, '
                                         f'not with {", ".join(extracting)}')
                if field_solver:
                    # NOTE: collection reads the saved run, and runs nothing
                    recorded = [option for option, given in (
                        ('--field-solver-exe', args.field_solver_exe_path is not None),
                        ('--field-solver-options', args.field_solver_options_path is not None)) if given]
                    if recorded:
                        parser_extract.error(f'--from-result collects the saved run of a field-solver backend with '
                                             f'the executable and controls that the result records, '
                                             f'not with {", ".join(recorded)}')
                    # NOTE: the run builds the scene from the LVS database of the result, and runs no LVS
                    if args.lvsdb_path is None:
                        parser_extract.error('--from-result with --field-solver needs --lvsdb, '
                                             'the LVS database of the result')
                try:
                    ProtobufEncoding.of_path(Path(args.from_result_path))
                except ArtifactError as exc:
                    parser_extract.error(f'--from-result: {exc}')
            reported = [option for option, given in KpexCLI.report_options(args) if given]
            if reported and not args.run_2_5D:
                parser_extract.error(f'{" and ".join(reported)}: only the 2.5D engine writes a report, '
                                     f'which needs --2.5D')
            if args.from_pex_input_path is None:  # NOTE: a PEX input has the mode (see PEXInputReplay.select)
                if args.report_resistances and not args.pex_mode.need_resistance():
                    parser_extract.error(f'--report-resistances needs --mode R or RC; '
                                         f'{args.pex_mode} extracts no resistance')
                if args.report_caps and not args.pex_mode.need_capacitance():
                    parser_extract.error(f'--report-caps needs --mode C, CC or RC; '
                                         f'{args.pex_mode} extracts no capacitance')
            if args.device_capacitance_reference_path is not None:
                # NOTE: a PEX input has the settings and the device layer shapes instead (see PEXInputReplay.select)
                if args.from_pex_input_path is None and (not args.run_2_5D or not args.blackbox_devices
                                                         or not args.pex_mode.need_capacitance()
                                                         or not args.layout_path):
                    parser_extract.error('--check-device-caps needs --layout, --2.5D, --blackbox y and --mode C, CC '
                                         'or RC, or --from-pex-input')
                try:
                    if args.device_capacitance_reference_path:
                        args.device_capacitance_references = read_device_capacitance_references(
                            args.device_capacitance_reference_path)
                except DeviceCapacitanceCheckError as exc:
                    parser_extract.error(str(exc))
        if args.port_labels == 'top' and args.layout_path is None and getattr(args, 'from_pex_input_path', None) is None:
            parser = parser_extract if args.command == 'extract' else parser_pex25d
            parser.error("--port-labels top needs --layout, also with --lvsdb, "
                         "as the LVS database has flattened its labels")
        # NOTE: they configure only the backend of --field-solver, and a run without one would ignore them
        if args.command == 'extract' and args.field_solver is None:
            for option, attribute in (('--field-solver-exe', 'field_solver_exe_path'),
                                      ('--field-solver-options', 'field_solver_options_path')):
                if getattr(args, attribute) is not None:
                    parser_extract.error(f"{option} configures the backend of --field-solver, which is not given")
        # NOTE: before the first write, to --out-result, also of a run that fails (see main);
        #       the files of the run are checked once validate_args knows them (#804)
        outputs = KpexCLI.other_output_files(args)
        inputs = KpexCLI.input_files(args)
        out_result = KpexCLI.out_result_file(args)
        problems = output_alias_problems(out_result + outputs, inputs)
        if out_result:
            problems.extend(output_alias_problems(out_result, KpexCLI.required_directories(outputs)))
        problems.extend(KpexCLI.out_result_problems(args, (path for _, path in inputs + outputs),
                                                   directories_only=True))
        standard_output = KpexCLI.standard_output_options(args)
        if len(standard_output) > 1:
            problems.append(f"{' and '.join(standard_output)} would both write to standard output")
        if problems:
            parser = parser_extract if args.command == 'extract' else parser_pex25d
            parser.error('\n'.join(problems))
        # None until a decision is possible. False means validation rejected the destination.
        args.out_result_checked = None
        args.default_result_checked = False

        # The engine switches only exist on 'extract'. Defaulting them here keeps
        # the shared validation and logging paths free of subcommand checks.
        for engine_attr in ('run_magic', 'run_fastcap', 'run_fastercap', 'run_2_5D'):
            if not hasattr(args, engine_attr):
                setattr(args, engine_attr, False)
        if not hasattr(args, 'field_solver'):
            args.field_solver = None
        args.run_field_solver = args.field_solver is not None

        # environmental variables and their defaults
        args.fastcap_exe_path = env[EnvVar.FASTCAP_EXE]
        args.fastercap_exe_path = env[EnvVar.FASTERCAP_EXE]
        args.klayout_exe_path = env[EnvVar.KLAYOUT_EXE]
        args.magic_exe_path = env[EnvVar.MAGIC_EXE]

        return args

    @staticmethod
    def _check_layout_input(args: argparse.Namespace, parser: argparse.ArgumentParser) -> Optional[LayoutFormat]:
        """
        Checks the options that depend on the kind of --layout, before the layout or a PDK is read

        :return: the kind of --layout, or None without one, or if it can't be read, which validate_args reports
        """
        found = None
        if args.layout_path is not None:
            try:
                found = layout_format(Path(args.layout_path))
            except OSError:
                return None  # NOTE: validate_args reports it, also without a PDK
        if found != LayoutFormat.GERBER_JOB:
            board_options = [name for name, given in (
                ('--gerber-settings', getattr(args, 'gerber_settings_path', None) is not None),
                ('--board-stack', getattr(args, 'board_stack', None) is not None),
                ('--board-material-scenario', getattr(args, 'board_material_scenario', None) is not None))
                             if given]
            if board_options:
                parser.error(f"{', '.join(board_options)}: only for a Gerber fabrication job as --layout"
                             + (f", not for --layout {args.layout_path}" if args.layout_path else ""))
            if args.command == 'pex25d' and args.pdk is None:
                parser.error('the following arguments are required: --pdk')
            return found
        if args.command != 'pex25d':
            parser.error(f"--layout {args.layout_path} is a Gerber fabrication job, which 'kpex pex25d' reads, "
                         f"'kpex {args.command}' needs a layout for LVS")
        # NOTE: the board stack and the artwork replace what these options select. --pdk only if given,
        #       not by its default of the environment, e.g. in IIC-OSIC-TOOLS
        explicit = getattr(args, 'preparation_options', set())
        ic_options = [name for name, given in (
            ('--pdk', '--pdk' in explicit), ('--corner', args.corner is not None),
            ('--tech-catalog', args.tech_catalog_path is not None), ('--lvsdb', args.lvsdb_path is not None),
            ('--cell', args.cell_name is not None), ('--port-labels', '--port-labels' in explicit),
            ('--cache-lvs', not args.cache_lvs), ('--cache-dir', args.cache_dir_path is not None),
            ('--lvs-verbose', args.klayout_lvs_verbose), ('--blackbox', '--blackbox' in explicit),
            ('--diel', '--diel' in explicit), ('--grid', args.pex25d_grid != DEFAULT_GRID_UM),
            ('--domain-margin', args.pex25d_domain_margin is not None),
            ('--with-source-refs', args.pex25d_with_source_refs)) if given]
        if ic_options:
            parser.error(f"--layout {args.layout_path} is a Gerber fabrication job, not for the options of "
                         f"layouts for LVS: {', '.join(ic_options)}")
        if args.gerber_settings_path is None:
            parser.error(f"--layout {args.layout_path} is a Gerber fabrication job, which needs --gerber-settings")
        if args.board_material_scenario is not None and args.board_stack is None:
            parser.error("--board-material-scenario is a material scenario of --board-stack, which is not given")
        args.pdk = None
        return found

    @staticmethod
    def report_options(args: argparse.Namespace) -> List[Tuple[str, bool]]:
        """
        :return: the options for the report of the 2.5D engine, each with whether it asks for one
        """
        return [('--report-resistances', args.report_resistances), ('--report-caps', args.report_caps)]

    @staticmethod
    def _check_pex_input_options(args: argparse.Namespace, parser: argparse.ArgumentParser):
        replay = args.from_pex_input_path is not None
        option = '--from-pex-input' if replay else '--prepare-only' if args.prepare_only else '--out-pex-input'
        if not args.run_2_5D:
            parser.error(f"{option} needs --2.5D")
        unsupported = [name for name, given in (
            ('--from-result', not replay and args.from_result_path is not None),
            ('--magic', args.run_magic), ('--fastercap', args.run_fastercap), ('--fastcap', args.run_fastcap),
            ('--field-solver', args.field_solver is not None),
        ) if given]
        if replay:
            # NOTE: the input has the exclusions, and its connectivity the schematic's names and port order
            unsupported.extend(name for name, given in (
                ('--exclusion-markers', args.exclusion_marker_mode != ExclusionMarkerMode.IGNORE),
                ('--exclusion-marker-layer', args.exclusion_marker_layers),
                ('--exclude-net', args.excluded_net_patterns),
                ('--cut', args.cut_specifications), ('--cut-keep-net', args.cut_kept_net_patterns),
                ('--layout', args.layout_path is not None), ('--lvsdb', args.lvsdb_path is not None),
                ('--schematic', args.schematic_path is not None),
                ('--tech-catalog', args.tech_catalog_path is not None), ('--prepare-only', args.prepare_only),
                ('--out-pex-input', args.out_pex_input_path is not None),
            ) if given)
            try:
                check_file_spelling(args.from_pex_input_path)
                ProtobufEncoding.of_path(Path(args.from_pex_input_path))
            except (OSError, ArtifactError) as exc:
                parser.error(f"--from-pex-input: {exc}")
            # The output alias checks resolve both source paths before the readers check them.
            # Diagnose link loops here, leaving missing files to the usual read diagnostics.
            for name, source in (('--from-pex-input', args.from_pex_input_path),
                                 ('--from-result', args.from_result_path)):
                if source is not None:
                    try:
                        os.path.realpath(source, strict=True)
                    except FileNotFoundError:
                        pass
                    except OSError as exc:
                        parser.error(f"{name} {source}: {exc}")
        elif args.prepare_only:
            unsupported.extend(name for name, given in (
                ('--out-netlist', args.output_netlist_path is not None or args.output_spice_path is not None),
                *KpexCLI.report_options(args), ('--jobs', args.job_count is not None),
                ('--coupling', args.coupling_policy is not None),
                ('--check', args.check_rc_netlist is not None),
                ('--check-device-caps', args.device_capacitance_reference_path is not None),
                ('--netlist-format', args.netlist_format != NetlistFormat.SPICE),
            ) if given)
        if unsupported:
            parser.error(f"{option} cannot be combined with {', '.join(unsupported)}")
        if args.out_pex_input_path is not None:
            try:
                check_file_spelling(args.out_pex_input_path)
                path = Path(args.out_pex_input_path)
                ProtobufEncoding.of_path(path)
                # The writer can create missing directories, but cannot traverse a file or a
                # dangling link. Check before resolving aliases or retiring a previous result.
                for parent in path.parents:
                    try:
                        entry = parent.stat()
                    except FileNotFoundError:
                        if parent.is_symlink():
                            raise
                        continue
                    if not stat.S_ISDIR(entry.st_mode):
                        parser.error(f"--out-pex-input {path}: {parent} is not a directory")
                    break
                if path.is_symlink() or path.exists():
                    parser.error(f"--out-pex-input {path} already exists, choose a new file")
                logs = [(f'log {name}', Path(args.output_dir_base_path) / name) for name in CLI_LOG_NAMES]
                conflicts = output_alias_problems(KpexCLI.pex_input_output(args), KpexCLI.required_directories(logs))
                if conflicts:
                    parser.error(', '.join(conflicts))
            except (OSError, ArtifactError) as exc:
                parser.error(f"--out-pex-input: {exc}")

    @staticmethod
    def unreadable_layout_message(path: str) -> str:
        """
        :return: the error of a --layout that can't be read, of a kind that is unknown: a layout for LVS or a board
        """
        return f"Can't read layout file at path {path}"

    @staticmethod
    def check_cell_name_is_utf8(name: str, path: str):
        """
        :param name: of the cell to extract, which names files, circuits and the messages of the results
        :raises ArgumentValidationError: if it isn't UTF-8 (see kpex.klayout.strings)
        """
        if not is_utf8(name):
            message = f"The name of the cell '{printable(name)}' in {path} has to be UTF-8"
            error(message)
            raise ArgumentValidationError(message)

    @staticmethod
    def _select_board_stack(args: argparse.Namespace) -> bool:
        """
        Reads --gerber-settings and selects the board stack of the Gerber fabrication job, before its artwork is read

        :return: whether it found errors, which it logged
        """
        from .gerber.pex25d_importer import read_coupon_settings
        from .pcb_stackup import available_board_stackups, load_board_stackup
        from .plugin_api.v1 import ImporterError

        settings_path = args.gerber_settings_path
        try:
            args.gerber_settings, args.gerber_settings_data = read_coupon_settings(Path(settings_path))
        except ImporterError as exc:
            error(f"--gerber-settings {settings_path}: {exc}")
            return True
        settings = args.gerber_settings
        stack: Union[str, Path]
        if args.board_stack is not None:
            selected_by_settings = [name for name in ('stack_preset', 'material_scenario') if getattr(settings, name)]
            if selected_by_settings:
                error(f"--board-stack {args.board_stack} and the {' and '.join(selected_by_settings)} of "
                      f"--gerber-settings {settings_path} both select the board stack, give one of them")
                return True
            source = f"--board-stack {args.board_stack}"
            stack = Path(args.board_stack) if KpexCLI.board_stack_file(args) else args.board_stack
            scenario = args.board_material_scenario
        elif settings.stack_preset:
            source = f"--gerber-settings {settings_path}"
            stack, scenario = settings.stack_preset, settings.material_scenario
        else:
            error(f"Select the board stack with --board-stack, or with the stack_preset of --gerber-settings "
                  f"{settings_path}, packaged: {', '.join(available_board_stackups())}")
            return True
        try:
            args.board_stack_selection = load_board_stackup(stack, scenario)
        except TechDefError as exc:
            error(f"{source}: {exc}")
            return True
        return False

    @staticmethod
    def _validate_live_technology(args: argparse.Namespace) -> bool:
        """Resolve the live catalog and report whether any checks failed."""
        found_errors = False
        pdk_config: PDKConfig = args.pdk.config
        args.tech_pbjson_path = pdk_config.tech_pb_json_path
        explicit_catalog = args.tech_catalog_path is not None
        if args.tech_catalog_path is None:
            args.tech_catalog_path = pdk_config.tech_catalog_path
        args.lvs_script_path = pdk_config.pex_lvs_script_path

        # Resolve cheap scenario names and capabilities before touching the layout or LVS database.
        try:
            if not args.tech_catalog_path:
                raise TechDefError("--tech-catalog requires a nonempty file path")
            if args.run_magic and (explicit_catalog or args.corner is not None):
                raise TechDefError("--corner and --tech-catalog select KPEX data; MAGIC uses its own technology "
                                   "and cannot be combined with these options")
            args.tech_info = TechInfo.from_catalog(args.tech_catalog_path, args.dielectric_filter,
                                                   scenario_id=args.corner, expected_technology=str(args.pdk))
            selection = args.tech_info.selection
            if args.command == 'pex25d' or args.run_fastcap or args.run_fastercap or args.run_field_solver:
                selection.require_physical_stack(args.tech_info.tech.process_stack)
            if getattr(args, 'device_capacitance_reference_path', None) == '':
                selection.require_device_references()
        except TechDefError as exc:
            error(str(exc))
            raise ArgumentValidationError(str(exc)) from exc
        dielectric_names = [lyr.name for lyr in args.tech_info.filterable_dielectric_layers]
        unknown_names = args.dielectric_filter.unknown_choices(dielectric_names)
        if unknown_names:
            error(f"--diel {args.dielectric_filter.pattern}: the tech info of {args.pdk} has no dielectric "
                  f"to filter named {', '.join(unknown_names)}, only: {', '.join(dielectric_names)}")
            found_errors = True

        if not os.path.isfile(args.lvs_script_path):
            error(f"Can't locate LVS script path at {args.lvs_script_path}")
            found_errors = True
        return found_errors

    @staticmethod
    def _is_gds2(path: str) -> bool:
        # KLayout detects the format by content. MAGIC's "gds read"
        # expects a six-byte HEADER record with a two-byte integer.
        with open(path, 'rb') as stream:
            header = stream.read(4)
            if header.startswith(b'\x1f\x8b'):
                stream.seek(0)
                with gzip.GzipFile(fileobj=stream) as compressed:
                    header = compressed.read(4)
        return header == b'\x00\x06\x00\x02'

    @staticmethod
    def validate_args(args: argparse.Namespace):
        found_errors = False
        args.saved_result = None
        args.saved_field_solver_result = None
        args.extraction_inputs = None

        args.pex_input_replay = None
        replay_path = getattr(args, 'from_pex_input_path', None)

        def input_file_stem(path: str):
            # could be *.gds, or *.gds.gz, so remove all extensions
            return os.path.basename(path).split(sep='.')[0]

        def create_run_directory(run_dir_id: str):
            # A dangling link is not a run directory. Don't let --out-result create its target (#819).
            directory = os.path.join(args.output_dir_base_path, run_dir_id)
            # NOTE: also one that a symbolic link names, before the run creates it or moves its logs into it
            problems = KpexCLI.saved_field_solver_run_problems(
                args, KpexCLI.directory_outputs(f'The run directory {directory}', directory))
            for problem in problems:
                error(problem)
            if problems:
                raise ArgumentValidationError(problems[0])
            try:
                os.makedirs(directory, exist_ok=True)
            except OSError as exc:
                error(f"Can't create the run directory {directory}: {exc}")
                raise ArgumentValidationError(str(exc)) from exc
            args.output_dir_path = directory

        gerber_job = getattr(args, 'layout_format', None) == LayoutFormat.GERBER_JOB
        if args.pdk is None and args.layout_path is not None and getattr(args, 'layout_format', None) is None:
            # NOTE: of a layout that can't be read, the kind is unknown, and so whether the run needs a PDK,
            #       without which it has no technology to resolve
            error(KpexCLI.unreadable_layout_message(args.layout_path))
            raise ArgumentValidationError(f"Can't read {args.layout_path}")
        if gerber_job:
            args.tech_info = None  # NOTE: a board has its board stack
        elif replay_path is None:
            found_errors = KpexCLI._validate_live_technology(args)

        rule('Input Layout')

        # Which engines may be combined with which inputs is a question only
        # 'extract' has; a dump run has no engine to disagree with.
        if args.command == 'extract':
            # check engines VS input possiblities
            match (args.run_magic, args.run_fastcap, args.run_fastercap, args.run_2_5D, args.run_field_solver,
                   args.layout_path, args.lvsdb_path):
                case (True, _, _, _, _, None, _):
                    error(f"Running PEX engine MAGIC requires --layout (--lvsdb not possible)")
                    found_errors = True
                case (False, False, False, False, False, _, _): # at least one engine must be activated
                    error("No PEX engines activated")
                    engine_help = """
            | Argument            | Description                            |
            | ------------------- | -------------------------------------- |
            | --2.5D              | Run KPEX/2.5D analytical engine        |
            | --fastcap           | Run KPEX/FastCap2 3D engine            |
            | --fastercap         | Run KPEX/FasterCap 3D engine           |
            | --field-solver NAME | Run an installed field-solver backend  |
            | --magic             | Run MAGIC wrapper engine               |
            """
                    subproc(f"\n\nPlease activate one or more engines using the arguments:")
                    rich.print(HelpMarkdown(engine_help))
                    found_errors = True
                case (_, _, _, _, _, None, None) if replay_path is None:
                    error(f"Neither --layout nor --lvsdb was given")
                    found_errors = True

            args.reduce_mode = ReductionMode(args.reduce_mode)
            if args.reduce_mode != ReductionMode.NONE:
                if not args.run_2_5D:
                    error(f"--reduce {args.reduce_mode} reduces the netlist of the 2.5D engine, it needs --2.5D")
                    found_errors = True
                elif not args.pex_mode.need_resistance() and replay_path is None:  # see PEXInputReplay.select
                    error(f"--reduce {args.reduce_mode} needs --mode R or RC, "
                          f"a {args.pex_mode} netlist has no nodes to reduce")
                    found_errors = True
            if args.reduce_tau is not None and args.reduce_mode != ReductionMode.TICER:
                error(f"--reduce-tau applies to --reduce ticer only, not to --reduce {args.reduce_mode}")
                found_errors = True
            if args.admittance_check_options is not None and args.reduce_mode == ReductionMode.NONE:
                option = '--check-frequency-range' if args.check_frequency_range is not None else '--check-frequency'
                error(f'{option} needs --reduce floating or --reduce ticer')
                found_errors = True

            if args.exclusion_marker_layers and args.exclusion_marker_mode == ExclusionMarkerMode.IGNORE:
                error(f"--exclusion-marker-layer {args.exclusion_marker_layers[0]} needs --exclusion-markers "
                      f"{ExclusionMarkerMode.TIE} or {ExclusionMarkerMode.PORTS}")
                found_errors = True

            if args.cut_kept_net_patterns and not args.cut_specifications:
                error(f"--cut-keep-net {args.cut_kept_net_patterns[0]} needs --cut")
                found_errors = True

            layout_options = [f"--exclusion-markers {args.exclusion_marker_mode}"
                              if args.exclusion_marker_mode != ExclusionMarkerMode.IGNORE else None,
                              f"--cut {args.cut_specifications[0]}" if args.cut_specifications else None]
            net_options = [f"--exclude-net {args.excluded_net_patterns[0]}" if args.excluded_net_patterns else None]
            for exclusion_option in filter(None, layout_options + net_options):
                # NOTE: MAGIC would extract what is left out
                if args.run_magic:
                    error(f"{exclusion_option} applies to the 2.5D engine, FasterCap and FastCap2, not to MAGIC")
                    found_errors = True
            for exclusion_option in filter(None, layout_options):
                # NOTE: the LVS database only has the shapes of nets
                if args.layout_path is None:
                    error(f"{exclusion_option} reads its shapes from the layout, so it needs --layout, also with --lvsdb")
                    found_errors = True

            # NOTE: in the order they run
            engine_names = [name for name, is_run in (('MAGIC', args.run_magic),
                                                      ('FasterCap', args.run_fastercap),
                                                      ('FastCap2', args.run_fastcap),
                                                      (f'field solver {args.field_solver}', args.run_field_solver),
                                                      ('2.5D', args.run_2_5D)) if is_run]

            args.netlist_format = NetlistFormat(args.netlist_format)
            args.pex_result_format = ProtobufEncoding(args.pex_result_format)
            if args.netlist_format != NetlistFormat.SPICE:
                # NOTE: MAGIC writes its SPICE netlist itself, FasterCap and FastCap2 have no other format (yet)
                other_engines = [name for name in engine_names if name != '2.5D']
                if other_engines:
                    error(f"Only the 2.5D engine writes {args.netlist_format} netlists "
                          f"(--netlist-format {args.netlist_format}), not {', '.join(other_engines)}")
                    found_errors = True
            if args.netlist_format == NetlistFormat.DSPF and args.run_2_5D:
                # NOTE: the instance section has the devices as their models, whose terminals name the pins
                if args.unmapped_devices != UnmappedDevicePolicy.ERROR:
                    error(f"--netlist-format dspf needs a device model mapping of every device, "
                          f"use --unmapped-devices error, not --unmapped-devices {args.unmapped_devices}")
                    found_errors = True

            if args.output_spice_path is not None:
                if args.output_netlist_path is not None:
                    error("--out_spice is the deprecated name of --out-netlist, give --out-netlist only")
                    found_errors = True
                elif args.netlist_format != NetlistFormat.SPICE:
                    error(f"--out_spice writes a SPICE netlist, not --netlist-format {args.netlist_format}, "
                          f"use --out-netlist")
                    found_errors = True
                else:
                    warning("--out_spice is deprecated, use --out-netlist")
                    args.output_netlist_path = args.output_spice_path

            # NOTE: each engine writes its netlist to --out-netlist, the last one would overwrite the others (#449)
            if args.output_netlist_path is not None and len(engine_names) > 1:
                error(f"--out-netlist takes the netlist of one engine, not of {', '.join(engine_names)}, "
                      f"which would overwrite each other: run them one at a time, "
                      f"or take their netlists from the run directory")
                found_errors = True

            # NOTE: before the layout or the LVS database is read, which takes long for a large layout,
            #       but after the cheap checks, as it reads the result and hashes the inputs
            if replay_path is not None and not found_errors:
                try:
                    replay = PEXInputReplay.read(Path(replay_path))
                    replay.select(args)
                except (ArtifactError, ValueError) as exc:
                    error(f"--from-pex-input {replay_path}: {exc}")
                    raise ArgumentValidationError(str(exc)) from exc
                args.pex_input_replay = replay
                args.extraction_inputs = replay.provenance()
                args.input_mode = InputMode.PEX_INPUT
            if args.from_result_path is not None and not found_errors:
                problems = KpexCLI.saved_field_solver_result_problems(args) if args.run_field_solver \
                    else KpexCLI.saved_result_problems(args)
                for problem in problems:
                    error(problem)
                if problems:
                    raise ArgumentValidationError(f"--from-result {args.from_result_path}: "
                                                  f"the netlists of this run can't derive from the result")

        # check if we find magicrc
        if args.run_magic:
            if args.magicrc_path is None:
                error("Set PDK_ROOT for the selected --pdk or pass --magicrc")
                found_errors = True
            else:
                result = validate_files([args.magicrc_path])
                for f in result.failures:
                    error(f"Invalid magicrc: {f.reason} at {str(f.path)}")
                    found_errors = True

        args.cut_requests = []
        if args.command == 'extract':
            try:
                args.cut_requests = parsed_cut_requests(args.cut_specifications or [])
            except ExclusionError as e:
                error(str(e))
                found_errors = True

        if args.schematic_path:
            if not os.path.isfile(args.schematic_path):
                error(f"Can't read schematic at path {args.schematic_path}")
                found_errors = True
            else:
                warning("--schematic supplies matched names of nets without a label, and device names and port order "
                        "for 2.5D output. --check checks device classes, totals and top pins. "
                        "Use regular LVS for full verification")

        # input mode: LVS or existing LVSDB?
        export_gds = False
        # NOTE: the database unit and the cell of the input, which bound the halo (see check_side_halo)
        input_frame: Optional[Tuple[float, kdb.Cell]] = None
        # NOTE: the inputs that exist, read after their fingerprints
        read_layout = read_lvsdb = False
        if gerber_job:
            info(f"Gerber fabrication job passed, importing its artwork with the board stack")
            args.input_mode = InputMode.GERBER_JOB
            found_errors = KpexCLI._select_board_stack(args) or found_errors
            create_run_directory(input_file_stem(os.path.abspath(args.layout_path)))
        elif args.layout_path:
            if args.lvsdb_path is None:
                if args.saved_result is not None:
                    info(f"Layout input file passed, with the connectivity snapshot of the saved result")
                else:
                    info(f"Layout input file passed, running in LVS mode")
            args.input_mode = InputMode.LAYOUT
            if not os.path.isfile(args.layout_path):
                error(KpexCLI.unreadable_layout_message(args.layout_path))
                found_errors = True
            else:
                read_layout = True
        if args.lvsdb_path is not None:
            info(f"LVSDB input file passed, bypassing LVS")
            args.input_mode = InputMode.LVSDB
            if not os.path.isfile(args.lvsdb_path):
                error(f"Can't read KLayout LVSDB file at path {args.lvsdb_path}")
                found_errors = True
            else:
                read_lvsdb = True

        # NOTE: of the engines that save a result, which records them: once they are known to exist,
        #       before they are read
        if (args.command == 'extract' and (args.run_2_5D or args.run_fastercap or args.run_field_solver)
                and args.saved_result is None
                and replay_path is None and not found_errors):
            try:
                args.extraction_inputs = extraction_input_provenance(
                    technology=args.tech_info.selection.to_proto(),
                    layout_path=args.layout_path or None,
                    lvs_database_path=args.lvsdb_path or None,
                    schematic_path=args.schematic_path or None)
            except OSError as exc:
                error(f"Cannot fingerprint extraction input: {exc}")
                found_errors = True

        if read_layout:
            args.layout = kdb.Layout()
            try:
                args.layout.read(args.layout_path)
            except RuntimeError as exc:
                # NOTE: KLayout tells the stream formats apart by their content, e.g. not a Gerber file
                if 'unknown format' in str(exc):
                    error(f"--layout {args.layout_path}: unknown layout format. {SUPPORTED_LAYOUT_FORMATS}")
                else:
                    error(f"--layout {args.layout_path}: KLayout can't read it: {exc}")
                raise ArgumentValidationError(str(exc)) from exc

            top_cells = args.layout.top_cells()

            if args.cell_name:  # explicit user-specified cell name
                args.effective_cell_name = args.cell_name
                KpexCLI.check_cell_name_is_utf8(args.effective_cell_name, args.layout_path)

                found_cell: Optional[kdb.Cell] = None
                for cell in args.layout.cells('*'):
                    if cell_name(cell) == args.effective_cell_name:
                        found_cell = cell
                        break
                if not found_cell:
                    error(f"Could not find cell {args.cell_name} in layout {args.layout_path}")
                    found_errors = True

                export_gds = len(top_cells) != 1 or cell_name(top_cells[0]) != args.cell_name
                if not export_gds:
                    info(f"Found cell {args.cell_name} in layout {args.layout_path} (only top cell)")

            else:  # find top cell
                if len(top_cells) == 1:
                    args.effective_cell_name = cell_name(top_cells[0])
                    KpexCLI.check_cell_name_is_utf8(args.effective_cell_name, args.layout_path)
                    info(f"No explicit top cell specified, using top cell '{args.effective_cell_name}'")
                else:
                    args.effective_cell_name = 'TOP'
                    error(f"Could not determine the default top cell in layout {args.layout_path}, "
                          f"there are multiple: {', '.join(printable(cell_name(c)) for c in top_cells)}. "
                          f"Use --cell to specify the cell")
                    found_errors = True

            if args.layout.cell(args.effective_cell_name) is not None:
                input_frame = (args.layout.dbu, args.layout.cell(args.effective_cell_name))

            # MAGIC reads GDS2 only. Export the selected hierarchy just as for --cell.
            # Explicit pre-flattening already writes its own GDS2 copy.
            args.effective_layout_path = args.layout_path
            if args.run_magic and not args.magic_pre_flatten and not export_gds:
                export_gds = not KpexCLI._is_gds2(args.layout_path)
        if read_lvsdb:
            top_cell_name: Optional[str] = None
            # NOTE: a field-solver result is collected again from the scene of the LVS database
            if getattr(args, 'from_result_path', None) is None or args.run_field_solver:
                # NOTE: also for the extraction (see create_lvsdb): KLayout's reader retains memory
                #       with each read (#950)
                args.lvsdb = kdb.LayoutVsSchematic()
                args.lvsdb.read(args.lvsdb_path)
                top_cell_name = cell_name(args.lvsdb.internal_top_cell())
                KpexCLI.check_cell_name_is_utf8(top_cell_name, args.lvsdb_path)
                input_frame = (args.lvsdb.internal_layout().dbu, args.lvsdb.internal_top_cell())
            elif args.saved_result is not None:
                # NOTE: not read, as the connectivity snapshot of the result replaces it,
                #       which was extracted from it, as saved_result_problems compared its SHA256
                #       (the snapshot is compared with the cell of the result, see stale_result_problems)
                top_cell_name = args.saved_result.top_cell_extraction_result.cell_name
            if top_cell_name is not None:
                if args.layout_path and not found_errors and args.effective_cell_name != top_cell_name:
                    error(f"The LVS database {args.lvsdb_path} is of the cell {top_cell_name}, "
                          f"not of the cell {args.effective_cell_name} of the layout {args.layout_path}")
                    found_errors = True
                args.effective_cell_name = top_cell_name

        if args.cut_requests and getattr(args, 'layout', None) is not None and hasattr(args, 'effective_cell_name') \
                and args.layout.cell(args.effective_cell_name) is not None:
            cell_names = cells_called_by(args.layout, args.layout.cell(args.effective_cell_name))
            for cut_request in args.cut_requests:
                if not any(matches_name(name, cut_request.cell_pattern) for name in cell_names):
                    error(f"--cut {cut_request.cell_pattern}: no such cell below {args.effective_cell_name}, "
                          f"which has: {printable(', '.join(cell_names)) or 'none'}")
                    found_errors = True
            if not found_errors:
                try:
                    check_instances_of_cut_cells(args.layout, args.layout.cell(args.effective_cell_name),
                                                 args.cut_requests)
                except ExclusionError as e:
                    error(str(e))
                    found_errors = True

        # NOTE: before LVS and any engine, with the bounds of the whole cell, which contain those of the extraction
        if args.command == 'extract' and args.run_2_5D and replay_path is None and args.tech_info is not None \
                and input_frame is not None and not found_errors:
            dbu, cell = input_frame
            bounds = cell.bbox()
            if not bounds.empty():
                try:
                    check_side_halo(KpexCLI.side_halo_of(args), dbu,
                                    (bounds.left, bounds.bottom, bounds.right, bounds.top))
                except ValueError as exc:
                    source = '--halo' if args.halo is not None else f"The tech info of {args.pdk}"
                    error(f"{source}: {exc}")
                    found_errors = True

        saved = args.saved_result if args.saved_result is not None else args.saved_field_solver_result
        if saved is not None and hasattr(args, 'effective_cell_name') and \
                saved.top_cell_extraction_result.cell_name != args.effective_cell_name:
            error(f"--from-result {args.from_result_path}: the result is of the cell "
                  f"{saved.top_cell_extraction_result.cell_name}, not of {args.effective_cell_name}")
            found_errors = True

        if hasattr(args, 'effective_cell_name'):
            run_dir_id: str
            match args.input_mode:
                case InputMode.LAYOUT:
                    run_dir_id = f"{input_file_stem(args.layout_path)}__{args.effective_cell_name}"
                case InputMode.LVSDB:
                    run_dir_id = f"{input_file_stem(args.lvsdb_path)}__{args.effective_cell_name}"
                case InputMode.PEX_INPUT:
                    run_dir_id = f"{input_file_stem(replay_path)}__{args.effective_cell_name}"
                case _:
                    raise NotImplementedError(f"Unknown input mode {args.input_mode}")

            create_run_directory(run_dir_id)
            if export_gds:
                args.effective_layout_path = _LayoutPreparationPaths.of(args).exported_gds
            if getattr(args, 'prepare_only', False) and args.out_pex_input_path is None:
                args.out_pex_input_path = KpexCLI.kpex_2_5d_output_path(args, 'input.pb')
            if args.input_mode == InputMode.LAYOUT:
                args.effective_schematic_path = _LayoutPreparationPaths.of(args).dummy_schematic

        if args.cache_dir_path is None:
            args.cache_dir_path = os.path.join(args.output_dir_base_path, '.kpex_cache')

        if args.command == 'pex25d':
            if args.pex25d_file_path is None and args.pex25d_scene_path is None:
                error("Nothing to write. Give --out-file (the unresolved PEX25DFile), "
                      "--out-scene (the resolved PEX25DScene), or both.")
                found_errors = True

            # Resolved here rather than at write time so that a mistyped output
            # name fails now, and not after a multi-minute LVS run.
            args.pex25d_file_spec = None
            args.pex25d_scene_spec = None
            try:
                if args.pex25d_file_path is not None:
                    args.pex25d_file_spec = infer_artifact_spec(
                        args.pex25d_file_path,
                        kind=ArtifactKind.FILE,
                        format=args.pex25d_format,
                        default_format=ArtifactFormat.TEXT)
                if args.pex25d_scene_path is not None:
                    args.pex25d_scene_spec = infer_artifact_spec(
                        args.pex25d_scene_path,
                        kind=ArtifactKind.SCENE,
                        format=args.pex25d_format,
                        default_format=ArtifactFormat.PB)
            except ArtifactNamingError as e:
                error(str(e))
                found_errors = True

            # NOTE: the name says the kind too, which the readers go by (binary protobuf doesn't record it)
            for option, path, kind in (('--out-file', args.pex25d_file_path, ArtifactKind.FILE),
                                       ('--out-scene', args.pex25d_scene_path, ArtifactKind.SCENE)):
                named = named_kind_and_format(path) if path is not None else None
                if named is not None and named[0] != kind:
                    suffixes = [suffix for (k, _), suffix in CANONICAL_SUFFIX.items() if k == kind]
                    error(f"{option} {path} is named as a PEX25D {named[0].value} ({CANONICAL_SUFFIX[named]}), "
                          f"which pex25d would read it as; name a {kind.value} with one of: {', '.join(suffixes)}")
                    found_errors = True

        # KLayout runs the LVS script, which the MAGIC wrapper does not need
        # ("no need to run LVS etc if only running magic engine"), which an
        # LVSDB input has already been through, and whose LVS database --from-result reads.
        needs_lvs = getattr(args, 'input_mode', None) == InputMode.LAYOUT and \
                    (args.command != 'extract' or
                     (args.run_fastcap or args.run_fastercap or args.run_field_solver or args.run_2_5D)
                      and args.from_result_path is None)

        # NOTE: unknown with --from-result if the arguments fail before its result is read: then --out-result
        #       stays unwritten, as it could be one of them (#804)
        result_files = KpexCLI.result_files(args, needs_lvs) if hasattr(args, 'output_dir_path') else None
        if result_files is not None:
            if needs_lvs and args.cache_lvs:
                # A hit reads both entries. A miss replaces them atomically, so extra hard links
                # are harmless. Reject special files and symlinks before resolving paths.
                cache = KpexCLI.lvs_cache_entry(args)
                cached_database = Path(cache.lvsdb_path)
                entries = [cached_database, Path(cache.fingerprint_path)]
                # Creating a directory before '..' can expose an existing entry even when
                # only a parent symlink contains '..'. Leave the final links unresolved.
                entries += [write_destination(path) for path in entries]
                problem = next(KpexCLI.unsafe_preparation_files(
                    entries, allow_hardlinks=True, description='preparation file'), None)
                if not problem and same_file(cached_database, Path(KpexCLI.run_lvs_database_path(args))):
                    problem = f"Cached LVS database {cached_database} is also the run's database"
                if problem:
                    error(problem)
                    raise ArgumentValidationError(problem)

            metadata = KpexCLI.run_directory(args) / RESULT_FILE_NAME
            default = (f'the result file {metadata} of the run', metadata)
            inputs = KpexCLI.input_files(args)
            run_files = [(f'the file {path}', path) for path in KpexCLI.other_run_files(args, needs_lvs)]
            protected = result_files + run_files
            run_logs = KpexCLI.run_log_files(args)
            previous_database = None
            if getattr(args, 'prepare_only', False):
                # An earlier result names the exact database bytes. An external --lvsdb skips LVS
                # but can share the run directory, so metadata must still preserve that database.
                database = Path(KpexCLI.run_lvs_database_path(args))
                stems = (KpexCLI.kpex_2_5d_result_stem(args),
                         *(KpexCLI.field_solver_result_stem(args, engine) for engine in BACKEND_ENGINES))
                if database.exists() and any(Path(stem + encoding.suffix).exists()
                                             for stem in stems for encoding in ProtobufEncoding):
                    previous_database = database
                    if not needs_lvs:
                        protected.append((f'the LVS database {database} of an earlier result', database))
            outputs = KpexCLI.other_output_files(args)
            # Metadata from this run must leave room for a different engine or mode on a retry.
            # Keep those names out of the selected engine's checks against its own inputs and outputs.
            active = {path for _, path in protected}
            metadata_files = list(protected)
            for path in KpexCLI.named_engine_files(args):
                try:
                    KpexCLI.checked_output_entry(path)
                except (OSError, RuntimeError) as exc:
                    message = f"Cannot check engine output {path}: {exc}"
                    error(message)
                    raise ArgumentValidationError(message) from exc
                if path not in active:
                    metadata_files.append((f'the file {path}', path))
            directories = KpexCLI.required_directories(protected + outputs)
            if args.run_fastcap:
                geometry_dir = KpexCLI.geometry_directory(args)
                directories.append((f'the directory {geometry_dir}', geometry_dir))
            # A rejected run still records its failure. Enable each copy only if safe to write independently.
            pex_input = KpexCLI.pex_input_output(args)
            metadata_directories = KpexCLI.required_directories(metadata_files + outputs)
            geometry_dir = KpexCLI.geometry_directory(args)
            metadata_directories.append((f'the directory {geometry_dir}', geometry_dir))
            problems = output_alias_problems(KpexCLI.out_result_file(args),
                                             metadata_files + metadata_directories + pex_input)
            paths = [metadata, *(path for _, path in metadata_files + pex_input)]
            problems.extend(KpexCLI.out_result_problems(args, paths, directories_only=True))
            if KpexCLI.backend_engines(args):
                problems.extend(KpexCLI.field_solver_output_problems(args, KpexCLI.out_result_file(args)))
            if not args.out_result_checked and not problems:
                args.out_result_checked = False  # Do not retry if creating the directory fails.
                KpexCLI.prepare_out_result(args, create=True)
            args.out_result_checked = not problems
            default_problems = output_alias_problems([default], inputs + metadata_files + metadata_directories)
            # Only --out-result may name the run's own copy, which is written again after the netlists (#810).
            default_problems.extend(output_alias_problems(outputs, [default]))
            args.default_result_checked = not default_problems
            problems.extend(default_problems)
            # NOTE: as in --out-dir, the move of the logs renames a file of their name, also when validation fails
            #       (see setup_logging)
            problems.extend(output_alias_problems(run_logs, inputs))
            reserved = protected + directories if replay_path is not None else result_files
            problems.extend(output_alias_problems(outputs, reserved))
            if args.run_magic and export_gds:
                export = Path(args.effective_layout_path)
                problems.extend(output_alias_problems([(f'GDS2 export {export}', export)], inputs + outputs))
                problems.extend(KpexCLI.unsafe_preparation_files([export]))
            if pex_input:
                _, path = pex_input[0]
                if path.exists() or path.is_symlink():
                    problems.append(f"PEX input {path} already exists, choose a new file with --out-pex-input")
                problems.extend(output_alias_problems(pex_input, inputs + protected + directories))
                problems.extend(output_alias_problems(KpexCLI.required_directories(pex_input),
                                                      inputs + protected + outputs))
            if args.saved_result is None:
                problems.extend(KpexCLI.unsafe_preparation_files(KpexCLI.layout_preparation_files(args)))
                if needs_lvs:
                    database = Path(KpexCLI.run_lvs_database_path(args))
                    # Check before looking up the cache. On a miss KLayout can write the
                    # database in place, even though a hit now replaces it atomically.
                    problems.extend(KpexCLI.unsafe_preparation_files([database]))
                    if previous_database is not None:
                        problems.append(f"Preparing here could replace the LVS database {previous_database} of an "
                                        "earlier result, choose a different --out-dir")
            if args.command == 'pex25d':
                problems.extend(KpexCLI.unsafe_requested_outputs(outputs))
            if args.run_magic:
                problems.extend(KpexCLI.unsafe_magic_outputs(args))
            if args.run_fastcap:
                solver_paths = _FieldSolverOutputPaths.of(args, ExtractionEngine.FASTCAP2)
                problems.extend(KpexCLI.unsafe_solver_outputs(solver_paths, args.output_netlist_path))
            for engine in KpexCLI.backend_engines(args):
                solver_paths = _FieldSolverOutputPaths.of(args, engine)
                problems.extend(KpexCLI.unsafe_solver_outputs(solver_paths, args.output_netlist_path))
                if getattr(args, 'from_result_path', None) is None:
                    problems.extend(KpexCLI.unsafe_preparation_files([KpexCLI.field_solver_scene_path(args, engine)]))
            if KpexCLI.backend_engines(args):
                if getattr(args, 'from_result_path', None) is None:
                    # NOTE: of --out-result already above, before a failure can write it
                    problems.extend(KpexCLI.field_solver_run_problems(args, outputs))
                else:
                    # NOTE: the run collects the result's run, which it neither removes nor writes
                    problems.extend(KpexCLI.field_solver_output_problems(args, outputs))
                # NOTE: unlike an LVS database, which a run can read from the directory of an earlier one,
                #       the backend's inputs are none of the files that the run writes, the LVS cache included.
                #       The logs are checked above.
                written = [file for file in run_files if file[1] not in {path for _, path in run_logs}]
                problems.extend(output_alias_problems(written, KpexCLI.field_solver_input_files(args)))
            if args.run_2_5D and not args.prepare_only:
                problems.extend(KpexCLI.unsafe_2_5d_outputs(args))
            if replay_path is not None:
                problems.extend(f"--out-netlist: {problem}" for problem in output_alias_problems(
                    KpexCLI.required_directories(outputs), protected))
                # Protect both result encodings and every output against the supplied files.
                problems.extend(output_alias_problems(protected, inputs))
            elif getattr(args, 'from_result_path', None) is None:
                # NOTE: e.g. an input in a run directory, whose name its own gives
                problems.extend(output_alias_problems(result_files, inputs))
            for problem in problems:
                error(problem)
                found_errors = True

        # A copy inside the new run directory is valid. Check once it exists and the
        # options have passed the alias checks, before running LVS or any engine.
        if not found_errors and args.command == 'extract' and args.output_netlist_path is not None:
            destination = args.output_netlist_path
            try:
                check_file_spelling(destination)
                if not Path(destination).parent.is_dir() or os.path.isdir(destination):
                    error(f"--out-netlist {destination}: choose a file in an existing directory")
                    sys.exit(ExitCode.USAGE)
            except OSError as exc:
                error(f"--out-netlist {destination!r}: {exc}")
                sys.exit(ExitCode.USAGE)

        # Validate paths before writing scratch files, even when the executable check below fails.
        if not found_errors and args.saved_result is None:
            if export_gds:
                info(f"Exporting cell {args.effective_cell_name} and its hierarchy to {args.effective_layout_path}")
                try:
                    write_output_file(args.layout.cell(args.effective_cell_name).write, args.effective_layout_path)
                except (OSError, RuntimeError) as exc:
                    message = f"Cannot export {args.layout_path} to GDS2 at {args.effective_layout_path}: {exc}"
                    error(message)
                    raise ArgumentValidationError(message) from exc
            if args.input_mode == InputMode.LAYOUT:
                LVSRunner.write_dummy_schematic(args.effective_schematic_path, args.effective_cell_name)

        exe_path_by_tool: Dict[Tool, str] = {}
        if needs_lvs:
            exe_path_by_tool[Tool.KLAYOUT] = args.klayout_exe_path
        if args.run_magic:
            exe_path_by_tool[Tool.MAGIC] = args.magic_exe_path
        if args.run_fastercap:
            # NOTE: the one that main identified, which the backend runs
            exe_path_by_tool[Tool.FASTERCAP] = args.fastercap_selection.solver.executable_path
        if args.run_fastcap:
            exe_path_by_tool[Tool.FASTCAP] = args.fastcap_exe_path

        # Only the tools this run will actually start have to be there.
        for tool, exe_path in list(exe_path_by_tool.items()):
            if not (os.path.isfile(exe_path) or shutil.which(exe_path)):
                error(f"Can't locate {tool.value} executable at {exe_path} "
                      f"(see {tool.env_var.value})")
                found_errors = True
                del exe_path_by_tool[tool]

        if not check_tool_versions(exe_path_by_tool=exe_path_by_tool,
                                   pdk=args.pdk,
                                   mode=args.version_check_mode,
                                   klayout_python_version=kdb.__version__,
                                   additional_constraints=(MAGIC_EXTRESIST_PRUNE,)
                                   if args.run_magic and args.magic_prune is not None else ()):
            found_errors = True

        if found_errors:
            raise ArgumentValidationError("Argument validation failed")

    def create_netlist_printer(self,
                               args: argparse.Namespace,
                               extraction_engine: ExtractionEngine,
                               tech_info: TechInfo) -> NetlistPrinter:
        header = NetlistHeader(kpex_version=__version__,
                               extraction_engine=str(extraction_engine),
                               tech=args.pdk.name.lower(),
                               date=datetime.now())
        return NetlistPrinter(header=header,
                              device_models=tech_info.device_models,
                              unmapped_devices=args.unmapped_devices)

    def add_netlist(self,
                    kind: FileKind,
                    path: str,
                    engine: ExtractionEngine,
                    cell_name: str,
                    netlist_format: NetlistFormat = NetlistFormat.SPICE,
                    reduced: bool = False):
        """
        Notes a netlist the run wrote in the result file, a SPICE or DSPF netlist with the ports of the cell
        as written (a VACASK netlist has them in VACASK names)
        """
        ports = read_subcircuit_ports(path, cell_name) \
            if netlist_format in (NetlistFormat.SPICE, NetlistFormat.DSPF) else None
        self.run_result.add_file(kind, path, engine=engine, netlist_format=netlist_format, reduced=reduced,
                                 ports=ports)

    @staticmethod
    def build_physical_scene(args: argparse.Namespace,
                             pex_context: KLayoutExtractionContext,
                             tech_info: TechInfo,
                             exclusions: Optional[Exclusions]) -> PEX25DScene:
        """
        :return: the physical scene of the field solvers
        """
        rule('Process stackup')
        builder = FasterCapInputBuilder(pex_context, tech_info, pex_context.substrate_net_name,
                                        args.k_void, args.delaunay_amax, args.delaunay_b, exclusions)
        return builder.build_scene()

    def solver_output_check(self, error_type: Type[Exception]) -> Callable[[Path], None]:
        """
        :return: a check of a solver input before writing it, which raises error_type
        """
        metadata = [Path(path) for path in self.run_result.paths()]
        protected = {path for file in metadata for path in (file, *file.parents)}

        def check_output(path: Path):
            # The exact panel and preview names become known only during export. Check any links that
            # appeared since validation before opening a file through them.
            try:
                if self.checked_output_entry(path) is None:
                    return
                for reserved in protected:
                    if same_file(path, reserved):
                        raise error_type(f'{path} would overwrite {reserved}')
            except (OSError, RuntimeError) as exc:
                raise error_type(f'Cannot check solver output {path}: {exc}') from exc
            self.require_unlinked_outputs([path])
        return check_output

    def write_physical_scene(self,
                             scene: PEX25DScene,
                             path: Path,
                             check_output: Callable[[Path], None]) -> Tuple[str, SceneCapacitanceMap]:
        """
        :param path: of the scene, in the solver input of the engine whose saved result refers to it
        :return: the path of the physical scene, and its capacitance map
        """
        from .pex25d.accounting import SceneCapacitanceMap
        from .pex25d import write

        scene_path = str(path)
        os.makedirs(os.path.dirname(scene_path), exist_ok=True)
        check_output(Path(scene_path))
        write(scene, scene_path)
        self.run_result.add_file(FileKind.PEX25D_SCENE, scene_path)
        return scene_path, SceneCapacitanceMap(scene)

    def build_fastcap_input(self,
                            args: argparse.Namespace,
                            scene: PEX25DScene,
                            check_output: Callable[[Path], None]) -> FasterCapDeck:
        """
        :return: the solver input of FastCap2, in the format of FasterCap, exported from the physical scene
        """
        from dataclasses import replace
        from .fastercap.pex25d_exporter import FasterCapSceneExporter
        from .plugin_api.v1 import ExportError

        directory = os.path.dirname(self.fastcap_scene_path(args))
        rule('FastCap2 Input File Generation')
        try:
            deck = FasterCapSceneExporter().export_deck(
                scene, output_dir_path=directory, check_output=check_output,
                options=dict(delaunay_amax=args.delaunay_amax, delaunay_b=args.delaunay_b,
                             geometry_check=args.geometry_check, write_stl=True))
        except ExportError as exc:
            raise FasterCapError(f'Cannot export physical FasterCap scene: {exc}') from exc
        # Preserve the existing location of the geometry preview artifacts.
        geometry_directory = self.geometry_directory(args)
        os.makedirs(geometry_directory, exist_ok=True)
        paths = []
        for path in deck.paths:
            if path.endswith('.stl'):
                name = os.path.basename(path).removeprefix(FasterCapSceneExporter.default_prefix)
                target = os.path.join(geometry_directory, name)
                check_output(Path(target))
                os.replace(path, target)
                path = target
            paths.append(path)
        return replace(deck, paths=paths)


    @staticmethod
    def fastercap_controls(args: argparse.Namespace) -> CalibrationControls:
        """
        :return: the controls of the FasterCap backend that the options of --fastercap give
        """
        import math
        from kpex_protobuf.kpex.fastercap.calibration_pb2 import CalibrationControls as Controls

        return Controls(automatic_tolerance=args.fastercap_tolerance,
                        interaction_ratio=args.fastercap_d_coeff,
                        mesh_max_area_um2=args.delaunay_amax,
                        # NOTE: b = 2·sin(minimum angle), which the backend gives the mesher again
                        mesh_min_angle_deg=math.degrees(math.asin(args.delaunay_b / 2)),
                        out_of_core_memory_ratio=args.fastercap_ooc_condition,
                        preconditioner=Controls.AUTOMATIC if args.fastercap_auto_preconditioner else Controls.JACOBI,
                        discretization_scheme=Controls.GALERKIN if args.fastercap_galerkin_scheme
                        else Controls.COLLOCATION,
                        geometry_check=args.geometry_check)

    def run_field_solver_extraction(self,
                                    args: argparse.Namespace,
                                    engine: ExtractionEngine,
                                    pex_context: KLayoutExtractionContext,
                                    scene: PEX25DScene,
                                    exclusions: Optional[Exclusions]):
        """
        :param engine: one of the BACKEND_ENGINES
        :param scene: the physical scene that the backend prepares its case from,
                      or with --from-result, that the saved result must have been prepared from
        """
        from kpex_protobuf.kpex.result.pex_result_pb2 import ExtractionInputProvenance

        paths = _FieldSolverOutputPaths.of(args, engine)
        # NOTE: before the 2.5D engine of the same run adds its connectivity snapshot to them
        extraction_inputs = ExtractionInputProvenance()
        extraction_inputs.CopyFrom(args.extraction_inputs)
        net_name = self.netlist_net_name(pex_context, exclusions)
        if args.saved_field_solver_result is None:
            result = self.solve_field_solver_case(args, engine, scene, net_name, extraction_inputs)
        else:
            result = self.collect_saved_field_solver_result(args, scene, net_name, extraction_inputs)
        field = result.top_cell_extraction_result.c_result.field_solver_result
        self.write_field_solver_netlists(args, engine, paths, pex_context, field, exclusions)
        if engine == ExtractionEngine.FASTERCAP:
            self._fastercap_extracted_csv_path = paths.expanded_netlist_csv

    def collect_saved_field_solver_result(self,
                                          args: argparse.Namespace,
                                          scene: PEX25DScene,
                                          net_name: Optional[Callable[[str], str]],
                                          extraction_inputs: ExtractionInputProvenance) -> PEXResult:
        """
        Collect the saved result of --from-result again, without running the solver, and neither remove nor
        write the result or the run that it refers to

        :param scene: of this run, which must be the one of the result
        :return: the collected result, whose field-solver capacitance result is the saved one
        """
        from .field_solver_extraction import collect_saved_layout_result
        from .pex25d.accounting import SceneCapacitanceMap

        selection = args.field_solver_selection
        rule(f'Field-Solver Collection: {selection.solver.name}')
        result = collect_saved_layout_result(selection, args.saved_field_solver_result,
                                             Path(args.from_result_path).parent, scene, SceneCapacitanceMap(scene),
                                             net_name, extraction_inputs)
        info(f"Collected the field-solver result {args.from_result_path} again, "
             f"without running {selection.solver.name}")
        self.verify_live_sources(args, result.inputs, self.run_directory(args))
        self.verify_lvs_deck(result.inputs)
        return result

    def solve_field_solver_case(self,
                                args: argparse.Namespace,
                                engine: ExtractionEngine,
                                scene: PEX25DScene,
                                net_name: Optional[Callable[[str], str]],
                                extraction_inputs: ExtractionInputProvenance) -> PEXResult:
        """
        Prepare and run the case of the scene, and collect and save its result

        :param engine: one of the BACKEND_ENGINES
        :return: the saved result
        """
        import threading
        from .common.field_solver_run import execute_run_case
        from .field_solver_extraction import layout_extraction_result, prepare_layout_case, remove_field_solver_run

        selection = self.backend_selection(args, engine)
        rule(f'Field-Solver Execution: {selection.solver.name}')
        result_stem = self.field_solver_result_stem(args, engine)
        result_path = result_stem + args.pex_result_format.suffix
        root = self.field_solver_run_directory(args, engine)

        # Again, as links can have changed since argument validation, e.g. during LVS
        problems = self.field_solver_run_problems(args, self.out_result_file(args) + self.other_output_files(args))
        if problems:
            raise FieldSolverError('; '.join(problems))
        # A failed rerun leaves neither the result nor the run that it refers to
        remove_pex_result(result_stem)
        remove_field_solver_run(root)
        # The run keeps its own scene: the saved results of other engines refer to theirs
        scene_path, scene_accounting = self.write_physical_scene(
            scene, self.field_solver_scene_path(args, engine), self.solver_output_check(FieldSolverError))
        case = prepare_layout_case(selection, scene, root, scene_accounting)
        info(f"Prepared {len(case.conductor_ids)} conductors in {root}")
        checkpoint = execute_run_case(case, selection.solver, root, selection.options, selection.backend,
                                      threading.Event())
        if checkpoint.HasField('log'):
            self.run_result.add_file(FileKind.LOG, str(root / checkpoint.log.path), engine=engine)
        result = layout_extraction_result(selection, case, checkpoint, root, args.effective_cell_name,
                                          self.run_directory(args), Path(scene_path), scene_accounting,
                                          net_name, extraction_inputs)
        self.verify_live_sources(args, result.inputs, self.run_directory(args))
        self.verify_lvs_deck(result.inputs)
        write_pex_result(Path(result_path), result)
        info(f"Wrote the result of {selection.solver.name} to: {result_path}")
        self.run_result.add_file(FileKind.PEX_RESULT, result_path, engine=engine)
        return result

    @staticmethod
    def netlist_net_name(pex_context: KLayoutExtractionContext,
                         exclusions: Optional[Exclusions]) -> Optional[Callable[[str], str]]:
        """
        :return: the net of the netlist of a body of the physical scene, None if that is its name
        """
        substrate_net_name = pex_context.substrate_net_name
        return (lambda name: exclusions.net_of_capacitance(name, substrate_net_name)) \
            if exclusions is not None else None

    def write_field_solver_netlists(self,
                                    args: argparse.Namespace,
                                    engine: ExtractionEngine,
                                    paths: _FieldSolverOutputPaths,
                                    pex_context: KLayoutExtractionContext,
                                    field: FieldSolverCapacitanceResult,
                                    exclusions: Optional[Exclusions]):
        """
        Write the capacitance matrices and netlists of a saved field-solver result.

        :param field: the saved result: the CSV files have its native matrix, the netlists its netlist matrix
        """
        from .common.capacitance_transformation import capacitance_matrix
        from .common.capacitance_matrix import CapacitanceMatrix, symmetrized_capacitance_matrix

        raw_csv_path, avg_csv_path = paths.raw_csv, paths.average_csv
        expanded_netlist_path, reduced_netlist_path = paths.expanded_netlist, paths.reduced_netlist
        expanded_netlist_csv_path = paths.expanded_netlist_csv
        native_matrix = field.native_matrix

        # The solver can run for hours after argument validation.
        self.require_safe_outputs(self.unsafe_solver_outputs(paths, getattr(args, 'output_netlist_path', None)))
        # NOTE: the CSV files have the native labels, in the native order
        native_labels = list(native_matrix.native_labels)
        CapacitanceMatrix(conductor_names=native_labels,
                          rows=[list(row.values) for row in native_matrix.rows]).write_csv(raw_csv_path)
        # NOTE: the averaged CSV file has the symmetrization of the native matrix, not the one of the nets
        CapacitanceMatrix(conductor_names=native_labels,
                          rows=symmetrized_capacitance_matrix(native_matrix).rows).write_csv(avg_csv_path)
        for csv_path in (raw_csv_path, avg_csv_path):
            self.run_result.add_file(FileKind.CAPACITANCE_MATRIX, csv_path, engine=engine)

        netlist_expander = NetlistExpander()
        expanded_netlist = netlist_expander.expand(
            extracted_netlist=pex_context.lvsdb.netlist(),
            top_cell_name=pex_context.annotated_top_cell.name,
            cap_matrix=capacitance_matrix(field.netlist_matrix),
            blackbox_devices=args.blackbox_devices,
            device_models=pex_context.tech.device_models,
            substrate_net_name=pex_context.substrate_net_name,
            exclusions=exclusions
        )

        # create a nice CSV for reports, useful for spreadsheets
        netlist_csv_writer = NetlistCSVWriter()
        capacitor_count = netlist_csv_writer.write_csv(netlist=expanded_netlist,
                                                       top_cell_name=pex_context.annotated_top_cell.name,
                                                       output_path=expanded_netlist_csv_path)

        rule("Extended netlist (CSV format):")
        self.print_netlist_csv(expanded_netlist_csv_path, capacitor_count, resistor_count=0)
        rule()

        info(f"Wrote expanded netlist CSV to: {expanded_netlist_csv_path}")
        self.run_result.add_file(FileKind.NETLIST_CSV, expanded_netlist_csv_path, engine=engine)

        netlist_printer = self.create_netlist_printer(args, engine, pex_context.tech)
        netlist_printer.write(expanded_netlist, expanded_netlist_path)
        info(f"Wrote expanded netlist to: {expanded_netlist_path}")
        self.add_netlist(FileKind.NETLIST, expanded_netlist_path, engine,
                         pex_context.annotated_top_cell.name)

        # FIXME: should this be already reduced?
        if args.output_netlist_path:
            netlist_printer.write(expanded_netlist, args.output_netlist_path)
            info(f"Copied expanded SPICE netlist to: {args.output_netlist_path}")
            self.add_netlist(FileKind.OUT_NETLIST, args.output_netlist_path, engine,
                             pex_context.annotated_top_cell.name)

        netlist_reducer = NetlistReducer()
        reduced_netlist = netlist_reducer.reduce(netlist=expanded_netlist,
                                                 top_cell_name=pex_context.annotated_top_cell.name)
        netlist_printer.write(reduced_netlist, reduced_netlist_path)
        info(f"Wrote reduced netlist to: {reduced_netlist_path}")
        self.add_netlist(FileKind.NETLIST, reduced_netlist_path, engine,
                         pex_context.annotated_top_cell.name, reduced=True)

    def run_magic_extraction(self,
                             args: argparse.Namespace):
        if args.input_mode != InputMode.LAYOUT:
            error(f"MAGIC engine only works with --layout input"
                  f" (currently {args.input_mode})")
            return

        paths = _MagicOutputPaths.of(args)
        magic_run_dir = os.path.dirname(paths.script)
        output_netlist_path = paths.netlist
        os.makedirs(magic_run_dir, exist_ok=True)
        self.require_safe_outputs(self.unsafe_magic_outputs(args))

        layout = kdb.Layout()
        layout.read(args.effective_layout_path)

        if paths.flattened_gds is not None:
            tops = list(layout.top_cells())
            if not tops:
                raise Exception("No top cells found in the input layout.")
            for top in tops:
                top.flatten(True)
            gds_path = paths.flattened_gds
            layout.write(gds_path)
        else:
            gds_path = args.effective_layout_path

        prepare_magic_script(gds_path=gds_path,
                             cell_name=args.effective_cell_name,
                             run_dir_path=magic_run_dir,
                             script_path=paths.script,
                             output_netlist_path=output_netlist_path,
                             pex_mode=args.magic_pex_mode,
                             c_threshold=args.magic_cthresh,
                             r_threshold=args.magic_rthresh,
                             threshold=args.magic_thresh,
                             min_res=args.magic_minres,
                             min_delay=args.magic_mindel,
                             prune_frac=args.magic_prune,
                             halo=args.magic_halo,
                             short_mode=args.magic_short_mode,
                             merge_mode=args.magic_merge_mode,
                             unique_mode=args.magic_unique_mode)

        run_magic(exe_path=args.magic_exe_path,
                  magicrc_path=args.magicrc_path,
                  script_path=paths.script,
                  log_path=paths.log)
        self.require_safe_outputs(self.unsafe_magic_outputs(args))
        self.run_result.add_file(FileKind.LOG, paths.log, engine=ExtractionEngine.MAGIC)

        # Do not parse unrelated files or directories left by other runs.
        extracted = [Path(paths.extraction)]
        if paths.resistance is not None and os.path.isfile(paths.resistance):
            extracted.append(Path(paths.resistance))
        magic_pex_run = parse_magic_pex_run(Path(magic_run_dir), ext_files=extracted)

        # NOTE: the netlist first, so that a failure of the report doesn't keep it back
        try:
            self.take_magic_netlist(args, magic_pex_run, output_netlist_path)
        except MagicJoinedPortsError:
            if paths.report is not None:  # NOTE: it shows where the ports are, but they are the error of the run
                try:
                    self.write_magic_report(magic_pex_run, paths.report, layout.dbu)
                except Exception as exc:
                    error(f"Can't write the report of MAGIC's extraction: {type(exc).__name__}: {exc}")
            raise
        if paths.report is not None:
            self.write_magic_report(magic_pex_run, paths.report, layout.dbu)

        rule("Paths")
        if paths.report is not None:
            subproc(f"Report DB saved at: {paths.report}")
        subproc(f"SPICE netlist saved at: {output_netlist_path}")

        if os.path.exists(output_netlist_path):
            rule("MAGIC PEX SPICE netlist")
            with open(output_netlist_path, 'r', encoding='utf-8', errors='replace') as f:
                subproc(f.read())
            rule()

    def write_magic_report(self, magic_pex_run: MagicPEXRun, path: str, dbu: float):
        report = rdb.ReportDatabase('')
        MagicLogAnalyzer(magic_pex_run=magic_pex_run, report=report, dbu=dbu).analyze()
        write_output_file(report.save, path)
        self.run_result.add_file(FileKind.REPORT, path, engine=ExtractionEngine.MAGIC)

    def take_magic_netlist(self,
                           args: argparse.Namespace,
                           magic_pex_run: MagicPEXRun,
                           netlist_path: str):
        """
        Checks the netlist of MAGIC, if it wrote any, and copies it to --out-netlist

        :raises MagicJoinedPortsError: if it shorts ports, then the netlist is removed
        """
        written = os.path.exists(netlist_path)
        ports = read_subcircuit_ports(netlist_path, args.effective_cell_name) if written else None
        try:
            for cell_data in magic_pex_run.cells.values():  # NOTE: only the flattened cell
                check_ports(cell_data.ext_data, ports, args.magic_pex_mode)
        except MagicJoinedPortsError:
            if written:
                os.remove(netlist_path)  # NOTE: so that nobody takes it for a result
            raise

        if written:
            self.add_netlist(FileKind.NETLIST, netlist_path, ExtractionEngine.MAGIC, args.effective_cell_name)
            if args.output_netlist_path:
                shutil.copy(netlist_path, args.output_netlist_path)
                info(f"Copied expanded SPICE netlist to: {args.output_netlist_path}")
                self.add_netlist(FileKind.OUT_NETLIST, args.output_netlist_path, ExtractionEngine.MAGIC,
                                 args.effective_cell_name)

    def run_fastcap_extraction(self,
                               args: argparse.Namespace,
                               pex_context: KLayoutExtractionContext,
                               lst_file: str,
                               exclusions: Optional[Exclusions],
                               scene_accounting: Optional[SceneCapacitanceMap] = None):
        rule('FastCap2 Execution')

        paths = _FieldSolverOutputPaths.of(args, ExtractionEngine.FASTCAP2)
        log_path, raw_csv_path, avg_csv_path = paths.log, paths.raw_csv, paths.average_csv
        expanded_netlist_path, reduced_netlist_path = paths.expanded_netlist, paths.reduced_netlist

        self.require_unlinked_outputs([Path(paths.log)])
        run_fastcap(exe_path=args.fastcap_exe_path,
                    lst_file_path=lst_file,
                    log_path=log_path)
        self.run_result.add_file(FileKind.LOG, log_path, engine=ExtractionEngine.FASTCAP2)

        self.require_safe_outputs(self.unsafe_solver_outputs(paths, getattr(args, 'output_netlist_path', None)))
        cap_matrix = fastcap_parse_capacitance_matrix(log_path)
        cap_matrix.write_csv(raw_csv_path)

        cap_matrix = cap_matrix.averaged_off_diagonals()
        cap_matrix.write_csv(avg_csv_path)
        for csv_path in (raw_csv_path, avg_csv_path):
            self.run_result.add_file(FileKind.CAPACITANCE_MATRIX, csv_path, engine=ExtractionEngine.FASTCAP2)

        netlist_expander = NetlistExpander()
        expanded_netlist = netlist_expander.expand(
            extracted_netlist=pex_context.lvsdb.netlist(),
            top_cell_name=pex_context.annotated_top_cell.name,
            cap_matrix=capacitance_matrix_of_nets(FastCapOutputInterpreter().matrix_of_conductors(cap_matrix),
                                                  pex_context.substrate_net_name, exclusions, scene_accounting),
            blackbox_devices=args.blackbox_devices,
            device_models=pex_context.tech.device_models,
            substrate_net_name=pex_context.substrate_net_name,
            exclusions=exclusions
        )

        netlist_printer = self.create_netlist_printer(args, ExtractionEngine.FASTCAP2, pex_context.tech)
        netlist_printer.write(expanded_netlist, expanded_netlist_path)
        info(f"Wrote expanded netlist to: {expanded_netlist_path}")
        self.add_netlist(FileKind.NETLIST, expanded_netlist_path, ExtractionEngine.FASTCAP2,
                         pex_context.annotated_top_cell.name)

        # FIXME: should this be already reduced?
        if args.output_netlist_path:
            netlist_printer.write(expanded_netlist, args.output_netlist_path)
            info(f"Copied expanded SPICE netlist to: {args.output_netlist_path}")
            self.add_netlist(FileKind.OUT_NETLIST, args.output_netlist_path, ExtractionEngine.FASTCAP2,
                             pex_context.annotated_top_cell.name)

        netlist_reducer = NetlistReducer()
        reduced_netlist = netlist_reducer.reduce(netlist=expanded_netlist,
                                                 top_cell_name=pex_context.annotated_top_cell.name)
        netlist_printer.write(reduced_netlist, reduced_netlist_path)

        info(f"Wrote reduced netlist to: {reduced_netlist_path}")
        self.add_netlist(FileKind.NETLIST, reduced_netlist_path, ExtractionEngine.FASTCAP2,
                         pex_context.annotated_top_cell.name, reduced=True)

    @staticmethod
    def schematic_problems(schematic_netlist: bytes,
                           schematic_source: str,
                           lvs_netlist: kdb.Netlist,
                           device_models: DeviceModels,
                           top_cell_name: str,
                           port_names: Sequence[str],
                           left_out_names: Collection[str] = ()) -> List[str]:
        """
        :param schematic_netlist: the bytes of the schematic file (see SpiceReader.read_bytes)
        :param schematic_source: of the schematic, e.g. its path, for the messages
        :param port_names: of the netlist (see check_schematic_pins)
        :param left_out_names: compared neither as pins nor as ports (see check_schematic_pins)
        :return: the problems of check_schematic_pins, check_schematic_device_classes and
                 check_schematic_device_totals, or that the schematic can't be read or evaluated
        """
        try:
            netlist = SpiceReader().read_bytes(schematic_netlist, schematic_source)
        except SpiceReaderError as e:
            return [f"kpex can't read the schematic, so neither pins nor device classes are compared: "
                    f"{printable(str(e))}"]
        problems = check_schematic_pins(schematic=netlist, top_cell_name=top_cell_name, port_names=port_names,
                                        device_models=device_models, lvs_netlist=lvs_netlist,
                                        left_out_names=left_out_names)
        try:
            schematic = schematic_devices(netlist=netlist, device_models=device_models, top_cell_name=top_cell_name)
        except SpiceEvaluationError as e:
            return problems + [f"kpex can't evaluate the schematic, so no device classes are compared: "
                               f"{schematic_source}: {printable(str(e))}"]
        if schematic.device_names_by_unknown_model:
            warning("The device class check leaves out the devices of the schematic of models without device model "
                    "mapping:\n" +
                    '\n'.join(f"  - {printable(model)}: {first_names(names)}"
                               for model, names in sorted(schematic.device_names_by_unknown_model.items())))
        return problems + check_schematic_device_classes(lvs_netlist=lvs_netlist, schematic=schematic) + \
               check_schematic_device_totals(lvs_netlist=lvs_netlist, schematic=schematic, device_models=device_models)

    @staticmethod
    def excludes_anything(args: argparse.Namespace) -> bool:
        """
        :return: whether the options leave anything out of the extraction (see exclusions_of)
        """
        return args.exclusion_marker_mode != ExclusionMarkerMode.IGNORE or bool(args.cut_requests) or \
            bool(args.excluded_net_patterns)

    @staticmethod
    def exclusion_blocks_of(args: argparse.Namespace, geometry: ExtractionGeometryRegions) -> Exclusions:
        """
        :param geometry: of the extraction, with its connectivity snapshot and tech info
        :return: the blocks of the exclusion markers and cut cells of the layout, without what the snapshot and
                 geometry tell (see exclusions_of)
        """
        tech_info = geometry.tech
        marker_mode = args.exclusion_marker_mode
        honors_markers = marker_mode != ExclusionMarkerMode.IGNORE
        substrate_layer_name = tech_info.internal_substrate_layer_name
        if not honors_markers and not args.cut_requests:
            return Exclusions([], substrate_layer_name)
        return Exclusions.from_layout(
            layout=args.layout,
            cell_name=args.effective_cell_name,
            marker_layers=args.selected_marker_layers if honors_markers else [],
            dbu=geometry.dbu,
            ports=marker_mode == ExclusionMarkerMode.PORTS,
            substrate_layer_name=substrate_layer_name,
            cut_requests=args.cut_requests,
            cut_layers=CutLayers.of_tech(tech_info) if args.cut_requests else None
        )

    @staticmethod
    def exclusions_of(args: argparse.Namespace, geometry: ExtractionGeometryRegions) -> Exclusions:
        """
        :param args: that leave something out of the extraction (see excludes_anything)
        :param geometry: of the extraction, with its connectivity snapshot and tech info
        :return: what is left out of the extraction
        """
        exclusions = KpexCLI.exclusion_blocks_of(args, geometry)
        if args.exclusion_marker_mode != ExclusionMarkerMode.IGNORE and \
                not any(block.kind == BlockKind.MARKER for block in exclusions.blocks):
            warning("The layout has no shapes on the exclusion markers, so the extraction leaves nothing out of them")

        exclusions.labels_by_net_name = snapshot_labels_by_net_name(geometry.snapshot)
        for pattern in args.cut_kept_net_patterns or []:
            for net_name in KpexCLI.net_names_matching('--cut-keep-net', pattern, geometry.snapshot):
                exclusions.without_shapes(net_shapes_by_conductor_layer(geometry, net_name))
        for pattern in args.excluded_net_patterns or []:
            exclusions.excluded_net_names.update(KpexCLI.net_names_matching('--exclude-net', pattern,
                                                                            geometry.snapshot))
        prepare_exclusions(exclusions, geometry)
        return exclusions

    @staticmethod
    def net_names_matching(option: str, pattern: str, snapshot: ExtractionConnectivity) -> List[NetName]:
        """
        :param option: of the pattern, for the message of the error
        :return: the names of the nets of the top circuit that the pattern matches
        :raise ExclusionError: if it matches none, listing the nets
        """
        net_names = sorted(net.name for net in snapshot_top_circuit(snapshot).nets)
        matching_names = [name for name in net_names if matches_name(name, pattern)]
        if not matching_names:
            raise ExclusionError(f"{option} {pattern}: no such net, the nets are: {', '.join(net_names)}")
        return matching_names

    @staticmethod
    def saved_exclusions(replay: PEXInput, tech_info: TechInfo) -> Optional[Exclusions]:
        """
        :param replay: the PEX input, validated
        :param tech_info: of the input
        :return: what the extraction leaves out, as prepared from the layout and saved in the input,
                 with what its connectivity snapshot and geometry tell, None if nothing
        """
        if not replay.HasField('exclusions'):
            return None
        geometry = ExtractionGeometryRegions(InMemoryExtractionGeometry(replay.extraction_geometry),
                                             replay.connectivity, tech_info)
        ports_at_markers = replay.settings.exclusion_marker_mode == exclusion_marker_mode_setting(
            ExclusionMarkerMode.PORTS)
        exclusions = restore_exclusions(replay.exclusions, tech_info.internal_substrate_layer_name, ports_at_markers)
        exclusions.labels_by_net_name = snapshot_labels_by_net_name(replay.connectivity)
        for pattern in replay.settings.excluded_net_patterns:
            exclusions.excluded_net_names.update(KpexCLI.net_names_matching('--exclude-net', pattern,
                                                                            replay.connectivity))
        prepare_nets_of_exclusions(exclusions, geometry)
        return exclusions

    @staticmethod
    def device_counts(top_circuit: kdb.Circuit,
                      device_models: DeviceModels,
                      blackbox_devices: bool,
                      excluded_device_ids: Collection[int]) -> DeviceCounts:
        """
        :param excluded_device_ids: of the devices that the netlist leaves out (of cut cells)
        :return: of the devices of the cell, those that the netlists of the 2.5D engine and the field solvers
                 leave to models (black-boxed, excluded) or remove (white-boxed), see RCX25NetlistExpander
        """
        excluded_ids = set(excluded_device_ids)
        metal_capacitor_count = sum(1 for device in top_circuit.each_device()
                                    if device.id() not in excluded_ids and
                                    RCX25NetlistExpander.is_whiteboxed(device.device_class().name, device_models))
        return DeviceCounts(black_boxed=metal_capacitor_count if blackbox_devices else 0,
                            white_boxed=0 if blackbox_devices else metal_capacitor_count,
                            excluded=len(excluded_ids))

    def run_kpex_2_5d_engine(self,
                             args: argparse.Namespace,
                             pex_context: Optional[KLayoutExtractionContext],
                             snapshot: ExtractionConnectivity,
                             geometry: ExtractionGeometrySource,
                             saved_inputs: Optional[ExtractionInputProvenance],
                             tech_info: TechInfo,
                             report_path: str,
                             netlist_csv_path: Optional[str],
                             expanded_netlist_path: Optional[str],
                             exclusions: Optional[Exclusions]):
        """
        Extracts from a live layout or a validated PEX input, saves the result
        and writes its netlists from the same connectivity

        :param saved_inputs: see extract_2_5d_result
        """
        # NOTE: the netlists are made of the result alone. Writing them takes the most memory of the run,
        #       so nothing here refers to the extraction, which is gigabytes for a large layout (#1112)
        result, connectivity, node_names_by_net, device_capacitance_problems = self.extract_2_5d_result(
            args, pex_context, snapshot, geometry, saved_inputs, tech_info, report_path, exclusions)
        self.write_kpex_2_5d_netlists(args=args,
                                      connectivity=connectivity,
                                      tech_info=tech_info,
                                      result=result,
                                      node_names_by_net=node_names_by_net,
                                      netlist_csv_path=netlist_csv_path,
                                      expanded_netlist_path=expanded_netlist_path,
                                      device_capacitance_problems=device_capacitance_problems)

    def extract_2_5d_result(self,
                            args: argparse.Namespace,
                            pex_context: Optional[KLayoutExtractionContext],
                            snapshot: ExtractionConnectivity,
                            geometry: ExtractionGeometrySource,
                            saved_inputs: Optional[ExtractionInputProvenance],
                            tech_info: TechInfo,
                            report_path: str,
                            exclusions: Optional[Exclusions]
                            ) -> Tuple[PEXResult, ConnectivityNetlist, Dict[NetName, NetworkNodeNames], List[str]]:
        """
        Extracts from a live layout or a validated PEX input, and saves the result and the report

        :param pex_context: of the live layout, None for a PEX input
        :param snapshot: of the live layout (see export_2_5d_inputs), or of the PEX input
        :param geometry: of the snapshot, of the live layout as export_2_5d_inputs returns it
        :param saved_inputs: the snapshot and the geometry of the live layout that export_2_5d_inputs saved,
                             None for a PEX input or a JSON result
        :return: the result as saved, the netlist of the snapshot, the names of the nodes of the resistor networks
                 in the netlists (see write_kpex_2_5d_netlists), and the problems of the device capacitances
        """
        if pex_context is None:
            replay = args.pex_input_replay.message
            settings = replay.settings
            r_request = restored_r_extraction_request(replay.r_extraction_request,
                                                      ExtractionGeometryRegions(geometry, snapshot, tech_info)) \
                if replay.HasField('r_extraction_request') else None
            device_layer_shapes = self.device_layer_shapes(args, snapshot, geometry, tech_info)
            snapshot_sha256 = connectivity_sha256(snapshot)
            connectivity = connectivity_netlist(snapshot)
            removed_device_ids = connectivity.netlist_device_ids(exclusions.removed_device_blocks
                                                                 if exclusions is not None else ())
            self.run_result.devices = self.device_counts(connectivity.top_circuit, tech_info.device_models,
                                                         args.blackbox_devices, removed_device_ids)
            self.check_coupling_policy(args, connectivity.top_circuit, tech_info, removed_device_ids)
        else:
            removed_device_ids = set(exclusions.removed_device_blocks) if exclusions is not None else set()
            self.check_coupling_policy(args, pex_context.top_circuit, tech_info, removed_device_ids)
            device_layer_shapes = self.device_layer_shapes(args, snapshot, geometry, tech_info)
            r_request = prepare_r_extraction_request(pex_context) if args.pex_mode.need_resistance() else None
            settings = self.prepare_2_5d_inputs(args, snapshot, geometry, tech_info, device_layer_shapes, exclusions,
                                                r_request)
            # A live result refers to the actual emitted bytes, which may be JSON.
            if saved_inputs is None:
                saved_inputs = self.save_json_2_5d_inputs(args, snapshot, geometry)
            # NOTE: only now, as the results of the field solvers, which run after the export, refer to neither
            args.extraction_inputs.connectivity_snapshot.CopyFrom(saved_inputs.connectivity_snapshot)
            args.extraction_inputs.extraction_geometry.CopyFrom(saved_inputs.extraction_geometry)
            snapshot_sha256 = saved_inputs.connectivity_snapshot.sha256
            connectivity = connectivity_netlist(snapshot)

        if args.pex_mode.need_capacitance():
            halo_source = ('--from-pex-input' if pex_context is None else
                           '--halo' if args.halo is not None else f"tech info of {args.pdk}")
            info(f"Sidewall halo: {settings.side_halo_um:g} µm ({halo_source})")
            self.run_result.halo_um = settings.side_halo_um

        device_capacitance_checks = None
        device_capacitance_problems: List[str] = []
        if args.device_capacitance_reference_path is not None:
            if args.device_capacitance_reference_path:
                self.run_result.inputs['device_capacitance_references'] = os.path.abspath(
                    args.device_capacitance_reference_path)
                references = args.device_capacitance_references
            else:
                references, unchecked = tech_device_capacitance_references(snapshot, tech_info.device_models)
                if unchecked:
                    warning('No tech-info capacitance reference for: ' + ', '.join(unchecked))
            device_capacitance_checks = DeviceCapacitanceChecks.prepare(
                references, ExtractionGeometryRegions(geometry, snapshot, tech_info), device_layer_shapes)

        process_count = args.job_count or min(usable_core_count(), MAX_DEFAULT_JOBS)
        r_extractor = RExtractor(KLayoutResistanceSolver(process_count=process_count), exclusions=exclusions) \
            if args.pex_mode.need_resistance() else None
        report = ReportRequest(path=report_path, resistances=args.report_resistances, capacitances=args.report_caps) \
            if args.report_resistances or args.report_caps else None
        extractor = prepare_extraction(
            snapshot, geometry, tech_info, args.extraction_inputs.technology, settings,
            snapshot_sha256=snapshot_sha256, report=report,
            r_extractor=r_extractor, r_request=r_request, exclusions=exclusions,
            device_capacitance_checks=device_capacitance_checks,
            process_count=process_count)
        extraction_results = extractor.extract()
        if device_capacitance_checks is not None:
            records = device_capacitance_checks.records()
            self.run_result.device_capacitance_checks = records
            rule('Device capacitance comparisons (unlisted terminal pairs are unchecked)')
            for record in records:
                message = describe_device_capacitance_check(record)
                if record['status'] in ('failed', 'unevaluable'):
                    device_capacitance_problems.append(message)
                else:
                    info(message)
            self.run_result.check_problems = device_capacitance_problems
        if report is not None:
            self.run_result.add_file(FileKind.REPORT, report_path, engine=ExtractionEngine.K25D)
            self.repair_unloadable_report(report_path)

        result = self.save_kpex_2_5d_result(args, connectivity, geometry.header.database_unit_um,
                                             extraction_results, exclusions, settings, tech_info.device_models)
        # NOTE: the same names, unless the extraction avoids others too, e.g. those of the pieces of nets at exclusion
        #       markers. The extraction and the connectivity have the port labels of the same snapshot
        cell_results, = extraction_results.cell_extraction_results.values()
        return result, connectivity, cell_results.node_names(connectivity.net_names), device_capacitance_problems

    @staticmethod
    def repair_unloadable_report(report_path: str):
        """
        Repairs the report file if the marker browser can't load it

        NOTE: the loaded report is released on return, as the netlists are written after it (#1035)
        """
        # NOTE: there was a KLayout bug that some of the categories were lost,
        #       so that the marker browser could not load the report file
        try:
            report = rdb.ReportDatabase('')
            report.load(report_path)  # try loading rdb
        except Exception as e:
            rule("Repair broken marker DB")
            warning(f"Detected KLayout bug: RDB can't be loaded due to exception {e}")
            repair_rdb(report_path)

    @staticmethod
    def check_coupling_policy(args: argparse.Namespace,
                              top_circuit: kdb.Circuit,
                              tech_info: TechInfo,
                              removed_device_ids: Collection[int]):
        """
        :param removed_device_ids: of the devices that the netlist leaves out (of cut cells)
        """
        # White-boxing removes intentional capacitor models. Their extracted plate
        # coupling cannot be separated from the remaining parasitics afterward.
        if args.coupling_policy != CouplingPolicy.COUPLED and not args.blackbox_devices:
            whiteboxed = [d.name or d.expanded_name() for d in top_circuit.each_device()
                           if d.id() not in removed_device_ids and
                           RCX25NetlistExpander.is_whiteboxed(d.device_class().name, tech_info.device_models)]
            if whiteboxed:
                raise CouplingPolicyError(
                    f'--coupling {args.coupling_policy} cannot approximate white-boxed capacitor devices '
                    f'({", ".join(whiteboxed)}); use --blackbox y to keep their models and terminal coupling')

    @staticmethod
    def run_directory(args: argparse.Namespace) -> Path:
        """
        :return: the absolute path of the run directory, without '..': the paths of its artifacts and the directory
                 that a saved result references them from derive from it, so that they share its spelling
        """
        return Path(os.path.abspath(args.output_dir_path))

    @classmethod
    def kpex_2_5d_output_path(cls, args: argparse.Namespace, name: str) -> str:
        """
        :param name: e.g. 'netlist.spice'
        :return: the absolute path of an output of the 2.5D engine in the run directory
        """
        return str(cls.run_directory(args) / f"{args.effective_cell_name}_k25d_pex_{name}")

    @classmethod
    def kpex_2_5d_result_stem(cls, args: argparse.Namespace) -> str:
        """
        :return: the path of the saved result of the 2.5D engine, without the suffix of its encoding
        """
        return cls.kpex_2_5d_output_path(args, 'result')

    @classmethod
    def connectivity_snapshot_stem(cls, args: argparse.Namespace) -> str:
        """
        :return: the path of the connectivity snapshot of the 2.5D engine, without the suffix of its encoding
        """
        return cls.kpex_2_5d_output_path(args, 'connectivity')

    @classmethod
    def extraction_geometry_path(cls, args: argparse.Namespace, encoding: ProtobufEncoding) -> Path:
        """
        :param encoding: of the result that refers to the geometry
        :return: the path of the extraction geometry of the 2.5D engine: an indexed extraction geometry
                 for a binary result, which has no size limit, and one message for a JSON result
        """
        stem = cls.kpex_2_5d_output_path(args, 'geometry')
        match encoding:
            case ProtobufEncoding.BINARY:
                return Path(stem + INDEXED_FILE_SUFFIX)
            case ProtobufEncoding.JSON:
                return Path(stem + encoding.suffix)
            case _:
                raise NotImplementedError(f"Extraction geometry of a result in protobuf encoding {encoding!r}")

    @classmethod
    def remove_earlier_2_5d_outputs(cls, args: argparse.Namespace):
        """
        Removes the result, connectivity snapshot, extraction geometry and report of an earlier 2.5D run of the
        layout, before the export of the inputs, the first step that can fail, so that a failed rerun leaves
        none of them, and a run without a report none that looks like its own
        """
        Path(cls.kpex_2_5d_output_path(args, 'report.rdb.gz')).unlink(missing_ok=True)
        for stem in (cls.kpex_2_5d_result_stem(args), cls.connectivity_snapshot_stem(args)):
            remove_pex_result(stem)
        for encoding in ProtobufEncoding:
            cls.extraction_geometry_path(args, encoding).unlink(missing_ok=True)

    def export_2_5d_inputs(self, args: argparse.Namespace, pex_context: KLayoutExtractionContext,
                           resources: Optional[contextlib.ExitStack]
                           ) -> Tuple[ExtractionConnectivity, ExtractionGeometrySource,
                                      Optional[ExtractionInputProvenance]]:
        """
        Prepare the circuit and geometry once, before the exclusions and the parasitics

        :param resources: of a 2.5D run, which saves both for its result, to close the saved geometry at the end of
                          the run; None for a run that saves neither (--prepare-only, exclusions for field solvers)
        :return: the snapshot, its geometry, and the references to the files of both, if saved. A run with a binary
                 result saves both now, the geometry a layer at a time, and reads the saved geometry as it takes its
                 shapes, instead of holding the whole geometry as one message. Others have that message, which
                 a JSON result saves after the PEX input (see run_kpex_2_5d_engine)
        """
        snapshot = export_connectivity_snapshot(netlist=pex_context.lvsdb.netlist(),
                                                top_cell_name=pex_context.annotated_top_cell.name,
                                                substrate_net_name=pex_context.substrate_net_name,
                                                labels_by_net_name=pex_context.labels_by_net_name,
                                                port_labels_by_net_name=pex_context.port_labels_by_net_name(),
                                                schematic_names=pex_context.schematic_names,
                                                kpex_version=__version__)
        # NOTE: takes the shapes before anything is written, as it fails for an inconsistent LVS database
        export = ExtractionGeometryExport(pex_context, snapshot, connectivity_sha256(snapshot), __version__)
        if resources is None or args.pex_result_format != ProtobufEncoding.BINARY:
            return snapshot, InMemoryExtractionGeometry(export.message()), None
        from kpex_protobuf.kpex.result.pex_result_pb2 import ExtractionInputProvenance
        # NOTE: the digest of the bytes written, which the geometry names, as they are binary
        saved = ExtractionInputProvenance(connectivity_snapshot=self.save_connectivity_snapshot(args, snapshot))
        snapshot_sha256 = saved.connectivity_snapshot.sha256
        path = self.extraction_geometry_path(args, ProtobufEncoding.BINARY)
        saved.extraction_geometry.CopyFrom(export.write(path, self.run_directory(args), snapshot, snapshot_sha256))
        self.record_extraction_geometry(args, path)
        # NOTE: the bytes written, which the reader reads from then on, though the file be replaced
        geometry = IndexedExtractionGeometryReader(path, snapshot, snapshot_sha256,
                                                   sha256=saved.extraction_geometry.sha256)
        return snapshot, resources.enter_context(geometry), saved

    @staticmethod
    def device_layer_shapes(args: argparse.Namespace, snapshot: ExtractionConnectivity,
                            geometry: ExtractionGeometrySource, tech_info: TechInfo) -> Optional[DeviceLayerShapes]:
        """
        :param snapshot: of the live layout (see export_2_5d_inputs), or of the PEX input
        :param geometry: of the snapshot
        :return: the shapes for the device capacitance checks (see DeviceCapacitanceChecks.prepare),
                 of the PEX input, or of the layout if the checks or --out-pex-input need them.
                 None if there are none, without --layout or --blackbox y
        """
        if args.pex_input_replay is not None:
            replay = args.pex_input_replay.message
            return replay.device_layer_shapes if replay.HasField('device_layer_shapes') else None
        if not args.layout_path or not args.blackbox_devices or (args.device_capacitance_reference_path is None
                                                                 and args.out_pex_input_path is None):
            return None
        return export_device_layer_shapes(args.layout.cell(args.effective_cell_name),
                                          geometry.header.database_unit_um,
                                          device_capacitance_gds_pairs(snapshot, tech_info))

    def prepare_2_5d_inputs(self, args: argparse.Namespace, snapshot: ExtractionConnectivity,
                            geometry: ExtractionGeometrySource, tech_info: TechInfo,
                            device_layer_shapes: Optional[DeviceLayerShapes],
                            exclusions: Optional[Exclusions],
                            r_request: Optional[RExtractionRequest]) -> RCX25ExtractionSettings:
        """
        :param snapshot: of the live layout (see export_2_5d_inputs)
        :param geometry: of the snapshot
        :param device_layer_shapes: of the layout, for the PEX input (see device_layer_shapes)
        :param exclusions: of the layout (see exclusions_of), if the settings leave anything out
        :param r_request: of the layout, for the modes R and RC (see prepare_r_extraction_request)
        :return: the settings of the extraction, after writing the PEX input of --out-pex-input
        """
        settings = self.rcx25_extraction_settings_of(args)
        if args.out_pex_input_path is not None:
            inputs = args.extraction_inputs
            if tech_info.selection is None or tech_info.selection.to_proto() != inputs.technology:
                raise ArtifactError("Technology selection changed during PEX input preparation")
            if inputs.HasField('lvs_database_artifact'):
                from kpex_protobuf.kpex.klayout.lvs_input_fingerprint_pb2 import FileFingerprint
                database = FileFingerprint(path=self.run_lvs_database_path(args),
                                           sha256=inputs.lvs_database_artifact.sha256)
            else:
                database = inputs.lvs_database_input
            prepared = prepare_pex_input(
                connectivity=snapshot, extraction_geometry=geometry.read(), technology=tech_info.tech,
                technology_selection=inputs.technology, settings=settings, lvs_database=database,
                layout=inputs.layout if inputs.HasField('layout') else None,
                schematic=inputs.schematic if inputs.HasField('schematic') else None,
                schematic_netlist=Path(args.schematic_path).read_bytes() if inputs.HasField('schematic') else None,
                device_layer_shapes=device_layer_shapes,
                exclusions=export_extraction_exclusions(exclusions) if exclusions is not None else None,
                r_extraction_request=r_request,
                lvs_inputs=inputs.lvs_inputs if inputs.HasField('lvs_inputs') else None)
            self.verify_live_sources(args, inputs, self.run_directory(args))
            self.verify_lvs_deck(inputs)
            try:
                path = create_file_directory(args.out_pex_input_path)
            except OSError as exc:
                raise ArtifactError(f"Cannot create PEX input at '{args.out_pex_input_path}': {exc}") from exc
            written = _write_validated_pex_input(path, prepared)
            self.run_result.add_file(FileKind.PEX_INPUT, str(written), engine=ExtractionEngine.K25D)
            info(f"Wrote PEX input to: {written}")
        return settings

    def save_connectivity_snapshot(self, args: argparse.Namespace, snapshot: ExtractionConnectivity
                                   ) -> ArtifactReference:
        """Write the connectivity referred to by the extraction result."""
        path = Path(self.connectivity_snapshot_stem(args) + args.pex_result_format.suffix)
        # NOTE: the digest of the bytes written, as the netlists derive from these: verify_rcx25_inputs rejects
        #       a file replaced after writing
        reference = write_connectivity_snapshot(path, self.run_directory(args), snapshot)
        info(f"Wrote connectivity snapshot to: {path}")
        self.run_result.add_file(FileKind.CONNECTIVITY_SNAPSHOT, str(path), engine=ExtractionEngine.K25D)
        return reference

    def save_json_2_5d_inputs(self, args: argparse.Namespace, snapshot: ExtractionConnectivity,
                              geometry: ExtractionGeometrySource) -> ExtractionInputProvenance:
        """
        Write the snapshot and the geometry of a JSON result, the geometry bound to the exact bytes of the snapshot

        :param geometry: in memory, as export_2_5d_inputs returns it for a JSON result, which then names
                         these bytes
        :return: the references to both files
        """
        from kpex_protobuf.kpex.result.pex_result_pb2 import ExtractionInputProvenance
        if args.pex_result_format != ProtobufEncoding.JSON:
            raise NotImplementedError(f"Inputs of a result in protobuf encoding {args.pex_result_format!r}, "
                                      f"which the export didn't save")
        saved = ExtractionInputProvenance(connectivity_snapshot=self.save_connectivity_snapshot(args, snapshot))
        snapshot_sha256 = saved.connectivity_snapshot.sha256
        path = self.extraction_geometry_path(args, ProtobufEncoding.JSON)
        # NOTE: the message of the geometry in memory, as the extraction checks the digest that it names
        message = geometry.read()
        message.connectivity_snapshot_sha256 = snapshot_sha256
        saved.extraction_geometry.CopyFrom(write_extraction_geometry(path, self.run_directory(args), message, snapshot,
                                                                     snapshot_sha256))
        self.record_extraction_geometry(args, path)
        return saved

    def record_extraction_geometry(self, args: argparse.Namespace, path: Path):
        """List the written geometry among the files of the run."""
        info(f"Wrote extraction geometry to: {path}")
        self.run_result.add_file(FileKind.EXTRACTION_GEOMETRY, str(path), engine=ExtractionEngine.K25D)

    @staticmethod
    def backend_engines(args: argparse.Namespace) -> List[ExtractionEngine]:
        """
        :return: the engines of the run that extract with a field-solver backend
        """
        enabled = ((ExtractionEngine.FASTERCAP, getattr(args, 'run_fastercap', False)),
                   (ExtractionEngine.FIELD_SOLVER, getattr(args, 'run_field_solver', False)))
        return [engine for engine, runs in enabled if runs]

    @staticmethod
    def backend_selection(args: argparse.Namespace, engine: ExtractionEngine) -> FieldSolverSelection:
        """
        :return: the backend of the engine that main selected, with its controls and executable
        """
        match engine:
            case ExtractionEngine.FASTERCAP:
                return args.fastercap_selection
            case ExtractionEngine.FIELD_SOLVER:
                return args.field_solver_selection
            case _:
                raise NotImplementedError(f'Field-solver backend of {engine!r}')

    @staticmethod
    def field_solver_result_stem(args: argparse.Namespace, engine: ExtractionEngine) -> str:
        """
        :return: the path of the saved result of an engine with a field-solver backend,
                 without the suffix of its encoding
        """
        return os.path.join(args.output_dir_path,
                            f"{args.effective_cell_name}_{_field_solver_file_name(engine)}_Result")

    @classmethod
    def field_solver_run_directory(cls, args: argparse.Namespace, engine: ExtractionEngine) -> Path:
        if engine not in BACKEND_ENGINES:
            raise NotImplementedError(f'Field-solver run directory of {engine!r}')
        return cls.run_directory(args) / f'{_field_solver_file_name(engine)}_Run'

    @classmethod
    def field_solver_run_problems(cls, args: argparse.Namespace, outputs: List[Tuple[str, Path]]) -> List[str]:
        """
        :param outputs: those to check, each described, of the files that options name for the run to write
        :return: a problem for each input that an option names in the run directory of a field-solver backend,
                 by any name, as each run removes it before the backend prepares its case,
                 and the field_solver_output_problems of the outputs
        """
        problems = []
        for engine in cls.backend_engines(args):
            root = cls.field_solver_run_directory(args, engine)
            problems.extend(f'{description} lies in the field-solver run directory {root}, which the run removes first'
                            for description, path in cls.input_files(args) if lies_in(path, root))
        return problems + cls.field_solver_output_problems(args, outputs)

    @classmethod
    def field_solver_output_problems(cls, args: argparse.Namespace, outputs: List[Tuple[str, Path]]) -> List[str]:
        """
        :param outputs: each described
        :return: a problem for each output in the run directory of a field-solver backend, by any name, as only
                 the backend writes into it, and the saved result refers to its files by hash, and for each one
                 that would overwrite the executable of a backend
        """
        problems = []
        for engine in cls.backend_engines(args):
            root = cls.field_solver_run_directory(args, engine)
            problems.extend(f'{description} lies in the field-solver run directory {root}, which only the backend '
                            f'writes' for description, path in outputs if lies_in(path, root))
        problems.extend(cls.saved_field_solver_run_problems(args, outputs))
        # NOTE: the other inputs, which the parser knows, are checked as soon as it has read the options
        problems.extend(output_alias_problems(outputs, cls.field_solver_executable_files(args)))
        return problems

    @staticmethod
    def out_result_file(args: argparse.Namespace) -> List[Tuple[str, Path]]:
        """
        :return: the result file that --out-result names, if any, described by the option
        """
        path = args.out_result_path
        return [] if path is None else [(f'--out-result {path}', write_destination(path))]

    @staticmethod
    def pex_input_output(args: argparse.Namespace) -> List[Tuple[str, Path]]:
        path = getattr(args, 'out_pex_input_path', None)
        return [] if path is None else [(f'--out-pex-input {path}', Path(path))]

    @staticmethod
    def other_output_files(args: argparse.Namespace) -> List[Tuple[str, Path]]:
        """
        :return: the PEX input, netlists and PEX25D artifacts named by options, excluding standard output
        """
        files = KpexCLI.pex_input_output(args)
        # NOTE: --out_spice is the former name of --out-netlist, which validate_args sets to it
        #       (and rejects both, before the netlists are written)
        spice_path = getattr(args, 'output_spice_path', None)
        option, netlist_path = ('--out_spice', spice_path) if spice_path else \
            ('--out-netlist', getattr(args, 'output_netlist_path', None))
        if netlist_path:
            files.append((f'{option} {netlist_path}', Path(netlist_path)))
            if getattr(args, 'netlist_format', None) == NetlistFormat.VACASK:
                _, options_path = vacask_output_paths(netlist_path)
                files.append((f'the VACASK options file {options_path} of {option} {netlist_path}',
                              Path(options_path)))
        for option, attribute in PEX25D_OUTPUT_OPTIONS:
            path = getattr(args, attribute, None)
            if path is not None and path != STDIO_PATH:
                files.append((f'{option} {path}', Path(path)))
        return files

    @staticmethod
    def standard_output_options(args: argparse.Namespace) -> List[str]:
        """
        :return: the options that write to standard output, each with its value
        """
        return [f'{option} {STDIO_PATH}' for option, attribute in PEX25D_OUTPUT_OPTIONS
                if getattr(args, attribute, None) == STDIO_PATH]

    @staticmethod
    def input_files(args: argparse.Namespace) -> List[Tuple[str, Path]]:
        """
        :return: the files that options name for the run to read, each described by its option
        """
        inputs = (('--layout', args.layout_path), ('--lvsdb', args.lvsdb_path), ('--schematic', args.schematic_path),
                  ('--tech-catalog', args.tech_catalog_path),
                  ('--check-device-caps', getattr(args, 'device_capacitance_reference_path', None)),
                  ('--magicrc', getattr(args, 'magicrc_path', None)),
                  ('--from-result', getattr(args, 'from_result_path', None)),
                  ('--from-pex-input', getattr(args, 'from_pex_input_path', None)),
                  ('--gerber-settings', getattr(args, 'gerber_settings_path', None)),
                  ('--board-stack', KpexCLI.board_stack_file(args)))
        files = [(f'{option} {path}', Path(path)) for option, path in inputs if path]
        return files + KpexCLI.field_solver_input_files(args)

    @staticmethod
    def field_solver_input_files(args: argparse.Namespace) -> List[Tuple[str, Path]]:
        """
        :return: the files that the field-solver backend reads, each described: its options and its executable
        """
        options = getattr(args, 'field_solver_options_path', None)
        files = [(f'--field-solver-options {options}', Path(options))] if options else []
        return files + KpexCLI.field_solver_executable_files(args)

    @staticmethod
    def field_solver_executable_files(args: argparse.Namespace) -> List[Tuple[str, Path]]:
        """
        :return: the executables of the field-solver backends, each described: the file that --field-solver-exe
                 names, unless a command that the backend looks up (as shutil.which does), and, once main selected
                 the backends, the ones that they identified, if others
        """
        if getattr(args, 'from_result_path', None) is not None:
            # NOTE: the collection of a saved result runs no executable
            return []
        files = []
        given = getattr(args, 'field_solver_exe_path', None)
        if given is not None and os.path.dirname(given):
            files.append((f'--field-solver-exe {given}', Path(given)))
        for selection, option in ((getattr(args, 'field_solver_selection', None),
                                   f'--field-solver {getattr(args, "field_solver", None)}'),
                                  (getattr(args, 'fastercap_selection', None), '--fastercap')):
            if selection is not None:
                identified = Path(selection.solver.executable_path)
                if not any(same_file(identified, path) for _, path in files):
                    files.append((f'the executable {identified} of {option}', identified))
        return files

    @staticmethod
    def board_stack_file(args: argparse.Namespace) -> Optional[str]:
        """
        :return: the path of the board stack that --board-stack names, if it names a file rather than a packaged one
        """
        value = getattr(args, 'board_stack', None)
        return value if value is not None and value.endswith(BOARD_STACK_FILE_SUFFIX) else None

    @staticmethod
    def out_result_problems(args: argparse.Namespace, files: Iterable[Path], *, directories_only: bool = False
                            ) -> List[str]:
        """Check the result and all its parents, or only the parents for files checked by output_alias_problems."""
        if args.out_result_path is None:
            return []
        destination = write_destination(args.out_result_path)
        problems = []
        for file in files:
            if not directories_only and same_file(destination, file):
                problems.append(f'--out-result {args.out_result_path} would overwrite the file {file}')
            elif any(same_file(parent, file) for parent in destination.parents):
                problems.append(f'--out-result {args.out_result_path} would use the file {file} as a directory')
        return problems

    @staticmethod
    def prepare_out_result(args: argparse.Namespace, *, create: bool):
        """Check the original spelling even when creation must wait for the cell name (#814, #819)."""
        if args.out_result_path is None:
            return
        try:
            if create:
                create_file_directory(args.out_result_path)
            else:
                check_file_spelling(args.out_result_path)
        except OSError as exc:
            error(f"--out-result {args.out_result_path!r}: can't write the result file there: {exc}")
            sys.exit(ExitCode.USAGE)

    @staticmethod
    def _earlier_run_entries(out_dir: Path) -> Iterator[Path]:
        """Inspect the output levels of earlier runs, including linked directories.

        Run files are directly in <input>__<cell> or in one engine subdirectory. Do not
        recurse into unrelated project trees, or through cycles of directory links.
        """
        engine_dirs = {_SOLVER_INPUT_DIRECTORY.casefold(), _GEOMETRY_DIRECTORY.casefold()}
        engine_dirs.update(f'{_MAGIC_DIRECTORY_PREFIX}{mode}'.casefold() for mode in MagicPEXMode)
        for run in out_dir.iterdir():
            # A hidden layout may have an empty stem, and stems can themselves contain '__'.
            if '__' not in run.name:
                continue
            yield run
            if run.is_dir():
                for path in run.iterdir():
                    if not path.is_dir():
                        yield path
                    elif path.name.casefold() in engine_dirs:
                        yield path
                        yield from path.iterdir()

    @classmethod
    def out_result_may_alias_run_files(cls, args: argparse.Namespace, *, failed_early: bool = False) -> bool:
        """
        :param args: once --out-dir is created and resolved, so that its run directories can be listed (#811)
        :return: whether --out-result or a parent could name a file known only to validate_args. In an existing
                 run directory even an individual file can link outside --out-dir. Defer both creation and writing
                 until the cell identifies those files. Only inspect earlier runs if validation failed
                 before deciding whether the destination is safe.
        """
        if args.out_result_path is None:
            return False
        # NOTE: also the executable that a field-solver backend identifies, e.g. a command on PATH,
        #       which only validate_args checks it against
        if (getattr(args, 'from_result_path', None) is not None or getattr(args, 'prepare_only', False)
                or getattr(args, 'from_pex_input_path', None) is not None
                or getattr(args, 'field_solver', None) is not None or getattr(args, 'run_fastercap', False)):
            return True
        out_dir = Path(args.output_dir_base_path)
        cache = None
        # NOTE: the LVS cache is one of a PDK, which neither a board nor a layout that can't be read has without --pdk
        if args.cache_lvs and args.layout_path and not args.lvsdb_path and args.pdk is not None:
            if args.cache_dir_path is not None:
                cache = Path(args.cache_dir_path) / args.pdk
            elif failed_early:  # Even a catalog error can precede setup of the default cache.
                cache = out_dir / '.kpex_cache' / args.pdk
        destination = write_destination(args.out_result_path)
        try:
            if any(same_file(parent, out_dir) for parent in destination.parents):
                return True
            if not failed_early:
                return cache is not None or any(entry.is_dir() or entry.is_symlink() for entry in out_dir.iterdir())
            # Validation stopped before it could check all of this run's files.
            if destination.is_symlink() or (destination.exists() and destination.stat().st_nlink > 1):
                return True

            def linked_to_result(path: Path) -> bool:
                # A dangling link can still reserve a name. Resolve strictly first to
                # distinguish it from a cycle, including on Python 3.13 and later.
                with contextlib.suppress(FileNotFoundError):
                    path.resolve(strict=True)
                return (bool(cls.out_result_problems(args, [path]))
                        or any(same_file(destination, parent) for parent in resolved_path(path).parents))

            for path in cls._earlier_run_entries(out_dir):
                if (path.is_symlink() or path.is_junction()) and linked_to_result(path):
                    return True

            if cache is not None:
                # The default and separate caches have the same per-PDK layout. Reserve both the
                # cache tree and all directories needed to reach it, including steps before '..'.
                required = cls.required_directories([('LVS cache', cache)])
                if (cls.out_result_problems(args, [cache])
                        or output_alias_problems(cls.out_result_file(args), required)):
                    return True
                if cache.is_symlink() or cache.is_junction():
                    return True
                if resolved_path(cache).exists() and not cache.is_dir():
                    # Creating a missing component before '..' could expose the entry
                    # that made validation fail. Do not create it via --out-result.
                    return True
                pending = [cache] if cache.is_dir() else []
                while pending:
                    for path in pending.pop().iterdir():
                        if path.is_symlink() or path.is_junction():
                            if path.is_dir() or linked_to_result(path):
                                return True
                        elif path.is_dir():
                            pending.append(path)
            return False
        except (OSError, RuntimeError):
            return True  # A directory can't be listed, or a link can't be resolved.

    @staticmethod
    def unsafe_preparation_files(paths: Iterable[Path], *, allow_hardlinks: bool = False,
                                 description: str = 'output file') -> Iterator[str]:
        """An in-place write through a link could change an unrelated input or result."""
        for path in paths:
            try:
                entry = path.lstat()
            except FileNotFoundError:
                continue
            except OSError as exc:
                yield f"Cannot check {description} {path}: {exc}"
            else:
                if not stat.S_ISREG(entry.st_mode) or (not allow_hardlinks and entry.st_nlink != 1):
                    expected = 'a regular file' if allow_hardlinks else 'an unlinked regular file'
                    yield f"Unsafe {description} {path}, expected {expected}"

    @staticmethod
    def require_safe_outputs(problems: Iterator[str]):
        problem = next(problems, None)
        if problem:
            raise ArtifactError(problem)

    @classmethod
    def require_unlinked_outputs(cls, paths: Iterable[Path]):
        cls.require_safe_outputs(cls.unsafe_preparation_files(paths))

    @classmethod
    def unsafe_solver_outputs(cls, paths: _FieldSolverOutputPaths, requested: Optional[str]) -> Iterator[str]:
        yield from cls.unsafe_preparation_files(paths.in_place_files())
        # KLayout replaces regular netlists but may follow a symbolic link before replacement.
        netlists = (Path(paths.expanded_netlist), Path(paths.reduced_netlist))
        yield from cls.unsafe_preparation_files(netlists, allow_hardlinks=True)
        if requested:
            yield from cls.unsafe_requested_outputs([('--out-netlist', Path(requested))], allow_hardlinks=True)

    @classmethod
    def unsafe_requested_outputs(cls, outputs: Iterable[Tuple[str, Path]], *,
                                 allow_hardlinks: bool = False) -> Iterator[str]:
        for option, path in outputs:
            for problem in cls.unsafe_preparation_files([path], allow_hardlinks=allow_hardlinks):
                yield f'{option}: {problem}'

    @classmethod
    def unsafe_magic_outputs(cls, args: argparse.Namespace) -> Iterator[str]:
        paths = (Path(path) for path in _MagicOutputPaths.of(args) if path is not None)
        yield from cls.unsafe_preparation_files(paths)
        if args.output_netlist_path:
            yield from cls.unsafe_requested_outputs([('--out-netlist', Path(args.output_netlist_path))])

    @classmethod
    def lvs_output_files(cls, args: argparse.Namespace) -> Iterator[Path]:
        """LVS outputs apart from the run's database, which a saved result refers to."""
        yield from cls.lvs_run_files(args)
        if args.cache_lvs:
            cache = cls.lvs_cache_entry(args)
            yield Path(cache.lvsdb_path)
            yield Path(cache.fingerprint_path)

    @classmethod
    def lvs_run_files(cls, args: argparse.Namespace) -> Iterator[Path]:
        directory = cls.run_directory(args)
        yield directory / f'{args.effective_cell_name}_lvs.log'
        yield directory / f'{args.effective_cell_name}_extracted.cir'

    @staticmethod
    def layout_preparation_files(args: argparse.Namespace) -> Iterator[Path]:
        """The temporary layout export and schematic written while preparing a layout."""
        if args.input_mode == InputMode.LAYOUT:
            yield Path(args.effective_schematic_path)
        if args.layout_path and getattr(args, 'effective_layout_path', args.layout_path) != args.layout_path:
            yield Path(args.effective_layout_path)

    @classmethod
    def in_place_2_5d_outputs(cls, args: argparse.Namespace) -> Iterator[Path]:
        """
        Outputs the report and netlist writers open in place, following links,
        and the report also of a run without one, which removes that of an earlier run
        """
        if args.saved_result is None:
            yield Path(cls.kpex_2_5d_output_path(args, 'report.rdb.gz'))
        yield Path(cls.kpex_2_5d_output_path(args, 'netlist.csv'))
        netlist = cls.kpex_2_5d_output_path(args, 'netlist.spice')
        if args.reduce_mode != ReductionMode.NONE:
            netlist = reduced_netlist_path(netlist)
            yield Path(netlist)
        if args.netlist_format != NetlistFormat.SPICE:
            converted = Path(netlist).with_suffix(args.netlist_format.file_extension)
            yield converted
            if args.netlist_format == NetlistFormat.VACASK:
                yield Path(vacask_output_paths(converted)[1])

    @classmethod
    def unsafe_2_5d_outputs(cls, args: argparse.Namespace) -> Iterator[str]:
        yield from cls.unsafe_preparation_files(cls.in_place_2_5d_outputs(args))
        # The default SPICE writer replaces a regular file. An explicit copy opens it in place.
        pex_input = cls.pex_input_output(args)
        # A later output can make a parent before '..' traversable, exposing an existing link.
        # Diagnose that collision before rejecting a missing directory, also for VACASK options.
        yield from cls.unsafe_preparation_files(write_destination(path) for item, path in cls.other_output_files(args)
                                                if (item, path) not in pex_input)

    @classmethod
    def named_engine_files(cls, args: argparse.Namespace) -> Iterator[Path]:
        """Names known from the cell alone, including files a later run can write."""
        if args.input_mode == InputMode.GERBER_JOB:
            return  # NOTE: a board has no cell, and only 'kpex pex25d' writes into its run directory
        yield from (Path(path) for path in _LayoutPreparationPaths.of(args))
        yield Path(cls.run_lvs_database_path(args))
        yield from cls.lvs_run_files(args)
        for mode in MagicPEXMode:
            paths = _MagicOutputPaths.for_mode(cls.run_directory(args), args.effective_cell_name, mode,
                                               analyze=True, pre_flatten=True)
            yield from (Path(path) for path in paths if path is not None)
        for engine in (ExtractionEngine.FASTERCAP, ExtractionEngine.FASTCAP2, ExtractionEngine.FIELD_SOLVER):
            yield from (Path(path) for path in _FieldSolverOutputPaths.of(args, engine) if path is not None)
        yield from cls.solver_deck_files(args)
        for engine in BACKEND_ENGINES:
            yield cls.field_solver_run_directory(args, engine)
        yield from cls.extraction_layout_paths(args)
        for stem in (*(cls.field_solver_result_stem(args, engine) for engine in BACKEND_ENGINES),
                     cls.kpex_2_5d_result_stem(args), cls.connectivity_snapshot_stem(args)):
            for encoding in ProtobufEncoding:
                yield Path(stem + encoding.suffix)
        for encoding in ProtobufEncoding:
            yield cls.extraction_geometry_path(args, encoding)
        for name in ('input.pb', 'report.rdb.gz', 'netlist.csv'):
            yield Path(cls.kpex_2_5d_output_path(args, name))
        spice = cls.kpex_2_5d_output_path(args, 'netlist.spice')
        for netlist in (spice, reduced_netlist_path(spice)):
            for format_name in NetlistFormat:
                converted = Path(netlist).with_suffix(format_name.file_extension)
                yield converted
                if format_name == NetlistFormat.VACASK:
                    yield Path(vacask_output_paths(converted)[1])

    @classmethod
    def solver_deck_files(cls, args: argparse.Namespace) -> Iterator[Path]:
        from .fastercap.deck_paths import DeckPaths
        from .fastercap.pex25d_exporter import FasterCapSceneExporter
        scene = cls.fastcap_scene_path(args)
        yield scene
        yield from DeckPaths.of(scene.parent, FasterCapSceneExporter.default_prefix)

    @classmethod
    def run_log_files(cls, args: argparse.Namespace) -> List[Tuple[str, Path]]:
        """
        :return: the logs in the run directory, each described, which the logs in --out-dir move to
        """
        return [(f'log {path}', path) for path in (cls.run_directory(args) / name for name in CLI_LOG_NAMES)]

    @classmethod
    def other_run_files(cls, args: argparse.Namespace, needs_lvs: bool) -> Iterator[Path]:
        """Files of the run apart from its metadata and saved results."""
        directory = cls.run_directory(args)
        for name in CLI_LOG_NAMES:
            yield directory / name
        if args.saved_result is None:
            yield from cls.layout_preparation_files(args)
        if args.run_magic:
            yield from (Path(path) for path in _MagicOutputPaths.of(args) if path is not None)
        if args.run_fastcap:
            yield from cls.solver_deck_files(args)
            yield from cls.solver_geometry_files(args)
        if getattr(args, 'from_result_path', None) is None:
            for engine in cls.backend_engines(args):
                yield cls.field_solver_scene_path(args, engine)
                yield cls.field_solver_run_directory(args, engine)
        for enabled, engine in ((args.run_fastercap, ExtractionEngine.FASTERCAP),
                                (args.run_fastcap, ExtractionEngine.FASTCAP2),
                                (args.run_field_solver, ExtractionEngine.FIELD_SOLVER)):
            if enabled:
                yield from (Path(path) for path in _FieldSolverOutputPaths.of(args, engine) if path is not None)
        if needs_lvs:
            yield from cls.lvs_output_files(args)
        if (args.saved_result is None and args.input_mode != InputMode.PEX_INPUT
                and (args.run_2_5D or args.run_fastercap or args.run_fastcap or args.run_field_solver)):
            yield from cls.extraction_layout_paths(args)
        if args.run_2_5D:
            yield from cls.in_place_2_5d_outputs(args)
            # KLayout replaces this file. Reduction and conversion write their files in place.
            yield Path(cls.kpex_2_5d_output_path(args, 'netlist.spice'))

    @staticmethod
    def checked_output_entry(path: Path) -> Optional[os.stat_result]:
        """A missing link target can be written later. A link loop cannot be checked for aliases."""
        try:
            entry = path.lstat()
        except FileNotFoundError:
            return None
        if stat.S_ISLNK(entry.st_mode):
            # Strict resolution reports loops even on Python versions that silently stop at them
            # by default. Python 3.12 raises RuntimeError, later versions raise OSError.
            with contextlib.suppress(FileNotFoundError):
                path.resolve(strict=True)
        return entry

    @classmethod
    def solver_geometry_files(cls, args: argparse.Namespace) -> Iterator[Path]:
        """Reserve layout-dependent panel and preview names and their links before meshing."""
        for directory, suffixes in ((cls.fastcap_scene_path(args).parent, ('.geo', '.stl')),
                                    (cls.geometry_directory(args), ('.stl',))):
            if args.out_result_path is not None:
                destination = write_destination(args.out_result_path)
                for path in (destination, *destination.parents):
                    if path.name.rstrip('. ').casefold().endswith(suffixes) and same_file(path.parent, directory):
                        yield path
            # A link in a previous deck can point at either result or a parent outside the deck.
            path = directory
            try:
                for path in directory.iterdir():
                    if path.name.rstrip('. ').casefold().endswith(suffixes):
                        entry = cls.checked_output_entry(path)
                        if entry is not None and (stat.S_ISLNK(entry.st_mode) or entry.st_nlink > 1):
                            yield path
            except FileNotFoundError:
                continue  # First export into this directory.
            except (OSError, RuntimeError) as exc:
                message = f"Cannot check solver output {path}: {exc}"
                error(message)
                raise ArgumentValidationError(message) from exc

    @staticmethod
    def required_directories(files: Sequence[Tuple[str, Path]]) -> List[Tuple[str, Path]]:
        """A metadata file must not take the place of a directory needed by a later writer."""
        directories = {path.parent for _, path in files}
        directories.update(resolved_path(path).parent for _, path in files if path.is_symlink())
        if os.name != 'nt':
            # POSIX must also traverse the directories left again by '..', even when they don't exist
            # yet and makedirs will create them. Windows removes these components before the lookup.
            directories.update(step.parent for _, file in files if os.pardir in file.parts
                               for step in file.parents if step.name == os.pardir)
        # Resolve before walking up so that a link followed by '..' goes where the writer does.
        required: Set[Path] = set()
        for directory in directories:
            resolved = resolved_path(directory)
            required.add(resolved)
            required.update(resolved.parents)
        return [(f'the directory {path}', path) for path in sorted(required)]

    @classmethod
    def geometry_directory(cls, args: argparse.Namespace) -> Path:
        return cls.run_directory(args) / _GEOMETRY_DIRECTORY

    @classmethod
    def fastcap_scene_path(cls, args: argparse.Namespace) -> Path:
        """
        :return: the physical scene of the input of FastCap2
        """
        return cls.run_directory(args) / _SOLVER_INPUT_DIRECTORY / 'FasterCap_Input.pex25d.scene.pb'

    @classmethod
    def field_solver_scene_path(cls, args: argparse.Namespace, engine: ExtractionEngine) -> Path:
        from .field_solver_extraction import LAYOUT_CASE_ID
        return cls.field_solver_run_directory(args, engine) / f'{LAYOUT_CASE_ID}.pex25d.scene.pb'

    @classmethod
    def extraction_layout_paths(cls, args: argparse.Namespace) -> Tuple[Path, Path, Path, Path]:
        directory = cls.run_directory(args)
        cell = args.effective_cell_name
        return (directory / f'{cell}_l2n_extracted.oas', directory / f'{cell}_l2n_internal.oas',
                directory / f'{cell}_unnamed_LVS_layers.gds.gz', directory / f'{cell}_nonempty_LVS_layers.gds.gz')

    @classmethod
    def result_files(cls, args: argparse.Namespace, needs_lvs: bool) -> Optional[List[Tuple[str, Path]]]:
        """
        :param needs_lvs: whether the run writes its LVS database, which its results refer to
        :return: the results of the run and the files they refer to, each described: with --from-result,
                 the artifacts of that result, which the run reads, unknown before it is read; else the results
                 that the run writes
        """
        if getattr(args, 'from_result_path', None) is not None:
            saved = args.saved_result if args.saved_result is not None else args.saved_field_solver_result
            if saved is None:
                return None
            result_dir = Path(args.from_result_path).parent
            return [(f'the artifact {artifact.path} of --from-result {args.from_result_path}',
                     result_dir / artifact.path) for artifact in result_artifacts(saved)]
        # A rerun removes both encodings. A rejected rerun must preserve either one for replay.
        stems = []
        geometries = []
        if args.run_2_5D:
            stems.append(('the 2.5D extraction result', cls.kpex_2_5d_result_stem(args)))
            if args.input_mode != InputMode.PEX_INPUT:
                stems.append(('the connectivity snapshot', cls.connectivity_snapshot_stem(args)))
                geometries = [cls.extraction_geometry_path(args, encoding) for encoding in ProtobufEncoding]
        if args.run_fastercap:
            stems.append(('the FasterCap result', cls.field_solver_result_stem(args, ExtractionEngine.FASTERCAP)))
        if args.run_field_solver:
            stems.append(('the field-solver result', cls.field_solver_result_stem(args, ExtractionEngine.FIELD_SOLVER)))
        files = [(f'{description} {stem + encoding.suffix} of the run', Path(stem + encoding.suffix))
                 for description, stem in stems for encoding in ProtobufEncoding]
        files += [(f'the extraction geometry {path} of the run', path) for path in geometries]
        if needs_lvs:
            path = cls.run_lvs_database_path(args)
            files.append((f'the LVS database {path} of the run', Path(path)))
        return files

    @staticmethod
    def side_halo_of(args: argparse.Namespace) -> float:
        """
        :return: the side halo of the 2.5D engine (in µm), of --halo or the tech info
        """
        return args.halo if args.halo is not None else args.tech_info.tech.process_parasitics.side_halo

    @staticmethod
    def rcx25_extraction_settings_of(args: argparse.Namespace) -> RCX25ExtractionSettings:
        """
        :return: the settings of the 2.5D engine that its result depends on, from the arguments
        """
        return rcx25_extraction_settings(pex_mode=args.pex_mode,
                                         blackbox_devices=args.blackbox_devices,
                                         side_halo_um=KpexCLI.side_halo_of(args),
                                         scale_ratio_to_fit_halo=args.scale_ratio_to_fit_halo,
                                         port_labels=args.port_labels,
                                         dielectric_filter=args.dielectric_filter.pattern,
                                         exclusion_marker_mode=args.exclusion_marker_mode,
                                         exclusion_marker_layers=args.exclusion_marker_layers or [],
                                         cut_specifications=args.cut_specifications or [],
                                         cut_kept_net_patterns=args.cut_kept_net_patterns or [],
                                         excluded_net_patterns=args.excluded_net_patterns or [])

    @staticmethod
    def saved_setting_option(field_name: str) -> Tuple[str, Callable[[Any], str]]:
        """
        :param field_name: of RCX25ExtractionSettings
        :return: the option of the setting, and how it shows a saved value
        """
        def names(values: Sequence[str]) -> str:
            return ' '.join(values) if values else 'none'

        match field_name:
            case 'mode':
                return '--mode', lambda value: {mode_setting(mode): str(mode) for mode in PEXMode}[value]
            case 'blackbox_devices':
                return '--blackbox', y_or_n
            case 'side_halo_um':
                return '--halo', lambda value: f"{number_as_given(value)} µm"
            case 'scale_ratio_to_fit_halo':
                return '--scale', y_or_n
            case 'port_label_policy':
                return '--port-labels', lambda value: {port_label_policy_setting(policy): policy
                                                       for policy in PORT_LABEL_MODES}[value]
            case 'dielectric_filter':
                return '--diel', lambda value: value
            case 'exclusion_marker_mode':
                return '--exclusion-markers', lambda value: {exclusion_marker_mode_setting(mode): str(mode)
                                                             for mode in ExclusionMarkerMode}[value]
            case 'exclusion_marker_layers':
                return '--exclusion-marker-layer', names
            case 'cut_specifications':
                return '--cut', names
            case 'cut_kept_net_patterns':
                return '--cut-keep-net', names
            case 'excluded_net_patterns':
                return '--exclude-net', names
            case _:
                raise NotImplementedError(f"Option of the saved 2.5D setting {field_name!r}")

    @staticmethod
    def saved_result_problems(args: argparse.Namespace) -> List[str]:
        """
        Reads the result of --from-result into args.saved_result, and compares it with the run,
        before the layout or the LVS database is read

        :return: what keeps the netlists of the run from deriving from the result, each saved and given value
        """
        path = args.from_result_path
        try:
            result = read_pex_result(Path(path))
        except ArtifactError as exc:
            return [str(exc)]
        cell = result.top_cell_extraction_result
        if not cell.HasField('rcx25_extraction'):
            return [f"--from-result {path}: the result is of a field solver, not of the 2.5D engine, "
                    f"collect it with --field-solver {cell.c_result.field_solver_result.solver.name}"]

        if args.pex_input_replay is not None:
            try:
                args.pex_input_replay.verify_result(result, args.tech_info.device_models)
            except ArtifactError as exc:
                return [f"--from-result {path}: {exc}"]
            args.saved_result = result
            return []
        if result.inputs.HasField('pex_input'):
            return [f"--from-result {path}: give its PEX input with --from-pex-input"]

        problems = KpexCLI.saved_cell_and_technology_problems(args, result)
        saved_settings = cell.rcx25_extraction.settings
        given_settings = KpexCLI.rcx25_extraction_settings_of(args)
        for field in saved_settings.DESCRIPTOR.fields:
            saved_value, given_value = getattr(saved_settings, field.name), getattr(given_settings, field.name)
            if saved_value != given_value:
                option, shown = KpexCLI.saved_setting_option(field.name)
                problems.append(f"{option}: the result was extracted with {shown(saved_value)}, "
                                f"this run has {shown(given_value)}")

        inputs = result.inputs
        saved_lvs_database = inputs.lvs_database_artifact if inputs.HasField('lvs_database_artifact') \
            else inputs.lvs_database_input

        def sha256_of(option: str, given_path: str) -> Optional[str]:
            return KpexCLI.given_file_sha256(option, given_path, problems)

        if args.lvsdb_path is not None:
            if inputs.HasField('lvs_database_artifact'):
                # NOTE: the LVS database is an artifact of the result, verified next to it
                problems.append(f"--lvsdb {args.lvsdb_path}: the result was extracted without --lvsdb, "
                                f"from the LVS database of its run next to it, {saved_lvs_database.path}")
            elif sha256_of('--lvsdb', args.lvsdb_path) not in (None, saved_lvs_database.sha256):
                problems.append(f"--lvsdb {args.lvsdb_path}: the result was extracted from another LVS database "
                                f"(SHA256 {saved_lvs_database.sha256})")
        elif not inputs.HasField('lvs_database_artifact'):
            problems.append(f"--from-result {path}: the result was extracted from the LVS database "
                            f"{inputs.lvs_database_input.path}, give it with --lvsdb")
        for option, given_path, field in (('--layout', args.layout_path, 'layout'),
                                          ('--schematic', args.schematic_path, 'schematic')):
            saved_file = getattr(inputs, field) if inputs.HasField(field) else None
            if given_path and saved_file is None:
                problems.append(f"{option} {given_path}: the result was extracted without {option}")
            elif not given_path and saved_file is not None:
                problems.append(f"--from-result {path}: the result was extracted with {option} {saved_file.path}, "
                                f"give it")
            elif given_path and sha256_of(option, given_path) not in (None, saved_file.sha256):
                problems.append(f"{option} {given_path}: the result was extracted from another file "
                                f"(SHA256 {saved_file.sha256}), {saved_file.path}")
        if not problems:
            args.saved_result = result
        return problems

    @staticmethod
    def read_saved_field_solver_run(args: argparse.Namespace) -> List[str]:
        """
        Reads the field-solver result of --from-result into args.field_solver_result_to_collect, loads its backend
        into args.field_solver_selection, without its executable, and finds the run directory of the result,
        args.saved_field_solver_run_directory, before the run creates --out-dir or writes any file

        :return: what keeps the run from collecting the result
        """
        from .field_solver_extraction import saved_field_solver_selection, saved_layout_run

        args.field_solver_result_to_collect = args.saved_field_solver_run_directory = None
        path = args.from_result_path
        try:
            result = read_pex_result(Path(path))
        except ArtifactError as exc:
            return [str(exc)]
        if result.top_cell_extraction_result.HasField('rcx25_extraction'):
            return [f"--from-result {path}: the result is of the 2.5D engine, not of a field solver, "
                    f"write its netlists with --2.5D"]
        try:
            selection = saved_field_solver_selection(args.field_solver, result)
        except FieldSolverError as exc:
            return [f"--field-solver {args.field_solver}: {exc}"]
        try:
            _, _, run_directory = saved_layout_run(result, Path(path).parent)
        except FieldSolverError as exc:
            return [f"--from-result {path}: {exc}"]
        args.field_solver_result_to_collect = result
        args.field_solver_selection = selection
        args.saved_field_solver_run_directory = run_directory
        return []

    @classmethod
    def saved_field_solver_run_problems(cls, args: argparse.Namespace, outputs: List[Tuple[str, Path]]) -> List[str]:
        """
        :param outputs: each described, the files that the run writes, or directories that it creates
        :return: a problem for each that lies in the run directory of the field-solver result of --from-result,
                 by any name: its files are the evidence that the collection reads and leaves unchanged,
                 also those that the result does not refer to, e.g. the checkpoint
        """
        root = getattr(args, 'saved_field_solver_run_directory', None)
        if root is None:
            return []
        return [f'{description} lies in the run directory {root} of --from-result {args.from_result_path}, '
                f'which the collection leaves unchanged'
                for description, path in outputs if lies_in(path, root)]

    @staticmethod
    def directory_outputs(description: str, path: str) -> List[Tuple[str, Path]]:
        """
        :return: the directory that the run creates or writes into, described, and each that creating it creates
                 on the way (see created_directories)
        """
        directory = Path(os.path.realpath(path))
        return [(description, Path(path)),
                *((f'{created}, which {description} creates on the way,', created)
                  for created in created_directories(path) if created != directory)]

    @staticmethod
    def saved_field_solver_result_problems(args: argparse.Namespace) -> List[str]:
        """
        Checks the field-solver result of --from-result against this run, before the LVS database is read,
        and keeps it in args.saved_field_solver_result

        :return: what keeps the run from collecting the result again, each saved and given value
        """
        if getattr(args, 'field_solver_result_to_collect', None) is None:
            problems = KpexCLI.read_saved_field_solver_run(args)
            if problems:
                return problems
        result = args.field_solver_result_to_collect

        problems = KpexCLI.saved_cell_and_technology_problems(args, result)
        inputs = result.inputs
        # NOTE: the run reads it from where it is, also one that the run of the result wrote next to it
        saved_lvs_database = inputs.lvs_database_artifact if inputs.HasField('lvs_database_artifact') \
            else inputs.lvs_database_input
        if KpexCLI.given_file_sha256('--lvsdb', args.lvsdb_path, problems) not in (None, saved_lvs_database.sha256):
            problems.append(f"--lvsdb {args.lvsdb_path}: the result was extracted from another LVS database "
                            f"(SHA256 {saved_lvs_database.sha256}), {saved_lvs_database.path}")
        for option, given_path, field in (('--layout', args.layout_path, 'layout'),
                                          ('--schematic', args.schematic_path, 'schematic')):
            saved_file = getattr(inputs, field) if inputs.HasField(field) else None
            if not given_path:
                continue
            if saved_file is None:
                problems.append(f"{option} {given_path}: the result was extracted without {option}")
            elif KpexCLI.given_file_sha256(option, given_path, problems) not in (None, saved_file.sha256):
                problems.append(f"{option} {given_path}: the result was extracted from another file "
                                f"(SHA256 {saved_file.sha256}), {saved_file.path}")
        if not problems:
            args.saved_field_solver_result = result
        return problems

    @staticmethod
    def saved_cell_and_technology_problems(args: argparse.Namespace, result: PEXResult) -> List[str]:
        """
        :return: what keeps the run from deriving from the result of --from-result, a cell or technology of its own
        """
        cell = result.top_cell_extraction_result
        problems: List[str] = []
        if args.cell_name and args.cell_name != cell.cell_name:
            # NOTE: a cell found in the layout is compared once it is read
            problems.append(f"--cell {args.cell_name}: the result is of the cell {cell.cell_name}")
        selection = args.tech_info.selection
        saved_technology = result.inputs.technology
        if not args.tech_info.matches_recorded_technology(saved_technology):
            problems.append(f"--from-result {args.from_result_path}: the result was extracted with the technology "
                            f"{saved_technology.scenario_id} (SHA256 {saved_technology.resolved_technology_sha256}), "
                            f"this run has "
                            + (f"{selection.scenario_id} (SHA256 {selection.resolved_technology_sha256})"
                               if selection is not None else "none"))
        return problems

    @staticmethod
    def given_file_sha256(option: str, given_path: str, problems: List[str]) -> Optional[str]:
        """
        :param problems: to which a file that can't be read adds one
        :return: of the file that the option names, None if it is none, which the run reports when it reads it
        """
        try:
            return file_fingerprint(given_path).sha256 if os.path.isfile(given_path) else None
        except OSError as exc:
            problems.append(f"{option} {given_path}: can't be read: {exc}")
            return None

    @classmethod
    def run_lvs_database_path(cls, args: argparse.Namespace) -> str:
        """
        :return: of the LVS database that the LVS of the run writes (input mode layout)
        """
        return str(cls.run_directory(args) / f"{args.effective_cell_name}.lvsdb.gz")

    @staticmethod
    def verify_live_sources(args: argparse.Namespace, inputs: ExtractionInputProvenance, artifact_dir: Path):
        """Recheck source fingerprints before publishing prepared data or extraction results."""
        for path, fingerprint in ((args.layout_path, inputs.layout), (args.schematic_path, inputs.schematic),
                                  (args.lvsdb_path, inputs.lvs_database_input)):
            if path and sha256_file(Path(path)) != fingerprint.sha256:
                raise ArtifactError(f"Extraction input '{path}' changed during the run (SHA256 mismatch)")
        if inputs.HasField('lvs_database_artifact'):
            verify_artifacts(artifact_dir, [inputs.lvs_database_artifact])

    @staticmethod
    def verify_lvs_deck(inputs: ExtractionInputProvenance):
        """Recheck the LVS deck of a live run before publishing what derives from its LVS database."""
        if inputs.HasField('lvs_inputs') and \
                deck_fingerprint(inputs.lvs_inputs.deck.script_path) != inputs.lvs_inputs.deck:
            raise ArtifactError(f"The LVS deck of '{inputs.lvs_inputs.deck.script_path}' changed during the run")

    @staticmethod
    def verify_rcx25_inputs(args: argparse.Namespace, inputs: ExtractionInputProvenance, artifact_dir: Path):
        """Check the files used in this run again before publishing its result or replayed netlists."""
        KpexCLI.verify_live_sources(args, inputs, artifact_dir)
        verify_artifacts(artifact_dir, [inputs.connectivity_snapshot])
        # NOTE: the replay of netlists reads the geometry only for the cut cells (see verify_removed_devices), but keeps
        #       a result consistent with what it refers to
        if inputs.HasField('extraction_geometry'):
            verify_artifacts(artifact_dir, [inputs.extraction_geometry])

    def save_kpex_2_5d_result(self,
                              args: argparse.Namespace,
                              connectivity: ConnectivityNetlist,
                              database_unit_um: float,
                              extraction_results: ExtractionResults,
                              exclusions: Optional[Exclusions],
                              settings: RCX25ExtractionSettings,
                              device_models: DeviceModels) -> PEXResult:
        """
        Saves the result before any netlist derives from it (see write_kpex_2_5d_netlists)

        :param device_models: of the tech info, which tell the white-boxed devices
        :return: the result as saved
        """
        cell_results, = extraction_results.cell_extraction_results.values()
        removed_device_ids = connectivity.netlist_device_ids(exclusions.removed_device_blocks
                                                             if exclusions is not None else ())
        white_boxed_device_ids = RCX25NetlistExpander.white_boxed_device_ids(
            connectivity.top_circuit, device_models, settings.blackbox_devices, removed_device_ids)
        result = rcx25_pex_result(
            cell_name=connectivity.top_cell_name,
            r_result=cell_results.r_extraction_result,
            capacitances=cell_results.distributed_capacitances() if args.pex_mode.need_capacitance() else None,
            node_names_by_net=cell_results.node_names(cell_results.net_names()),
            substrate_net_name=connectivity.substrate_net_name,
            settings=settings,
            exclusions=exclusions,
            white_boxed_device_ids=connectivity.snapshot_device_ids(white_boxed_device_ids),
            database_unit_um=database_unit_um,
            inputs=args.extraction_inputs)
        if args.pex_input_replay is None:
            self.verify_rcx25_inputs(args, args.extraction_inputs, self.run_directory(args))
            self.verify_lvs_deck(args.extraction_inputs)
        else:
            args.pex_input_replay.verify_result(result, device_models)
            args.pex_input_replay.verify_file()
        result_path = self.kpex_2_5d_result_stem(args) + args.pex_result_format.suffix
        write_pex_result(Path(result_path), result)
        info(f"Wrote 2.5D extraction result to: {result_path}")
        self.run_result.add_file(FileKind.PEX_RESULT, result_path, engine=ExtractionEngine.K25D)
        self._rcx25_result_path = result_path
        return result

    def rewrite_kpex_2_5d_netlists(self,
                                   args: argparse.Namespace,
                                   tech_info: TechInfo):
        """
        Writes the netlists of the saved result of --from-result again, without extracting,
        from its connectivity snapshot, without the LVS database
        """
        result: PEXResult = args.saved_result
        result_dir = Path(args.from_result_path).parent
        if args.pex_input_replay is not None:
            args.pex_input_replay.verify_file()
            snapshot = args.pex_input_replay.message.connectivity
        else:
            self.verify_rcx25_inputs(args, result.inputs, result_dir)
            reference = result.inputs.connectivity_snapshot
            snapshot_path = artifact_path(result_dir, reference.path)
            info(f"Reading the connectivity snapshot of the saved result, without the LVS database: {snapshot_path}")
            # NOTE: verified again as read, as the file can be replaced after the check above
            snapshot = read_connectivity_snapshot(snapshot_path, sha256=reference.sha256)
        rule("kpex/2.5D netlists of a saved result")
        self.run_result.enter(Stage.K25D)
        problems = stale_result_problems(result, snapshot, tech_info.device_models)
        for problem in problems:
            error(problem)
        if problems:
            raise ArtifactError(f"--from-result {args.from_result_path}: the result is inconsistent with "
                                f"its connectivity snapshot ({len(problems)} differences). Extract it again")
        # NOTE: the replay of a PEX input compared the devices that the result removes with those of its cut cells
        #       (see saved_result_problems)
        if args.pex_input_replay is None:
            self.verify_removed_devices(args, result, snapshot, tech_info, result_dir)

        connectivity = connectivity_netlist(snapshot)
        extraction = result.top_cell_extraction_result.rcx25_extraction
        removed_device_ids = connectivity.netlist_device_ids(extraction.exclusion_outcome.removed_device_ids)
        self.run_result.devices = self.device_counts(connectivity.top_circuit, tech_info.device_models,
                                                     args.blackbox_devices, removed_device_ids)
        self.check_coupling_policy(args, connectivity.top_circuit, tech_info, removed_device_ids)
        if args.pex_mode.need_capacitance():
            self.run_result.halo_um = extraction.settings.side_halo_um
        self.write_kpex_2_5d_netlists(
            args=args,
            connectivity=connectivity,
            tech_info=tech_info,
            result=result,
            node_names_by_net=node_names_by_network(result.top_cell_extraction_result.r_result.networks,
                                                    connectivity.net_names, connectivity.port_labels_by_net_name),
            netlist_csv_path=self.kpex_2_5d_output_path(args, 'netlist.csv'),
            expanded_netlist_path=self.kpex_2_5d_output_path(args, 'netlist.spice'),
            device_capacitance_problems=[])

    @staticmethod
    def saved_extraction_geometry(result_dir: Path, inputs: ExtractionInputProvenance,
                                  snapshot: ExtractionConnectivity) -> ContextManager[ExtractionGeometrySource]:
        """
        :param result_dir: of the result of the inputs, which their artifacts are relative to
        :param inputs: of a result of the 2.5D engine, with an extraction geometry
        :param snapshot: of the inputs, as read
        :return: the geometry, verified as read: the indexed geometry of a binary result, which it reads as its
                 shapes are taken, or the message of a JSON result
        :raise ArtifactError: for a geometry that differs from its digest or doesn't fit the snapshot
        """
        reference = inputs.extraction_geometry
        path = artifact_path(result_dir, reference.path)
        snapshot_sha256 = inputs.connectivity_snapshot.sha256
        if path.name.endswith(INDEXED_FILE_SUFFIX):
            return IndexedExtractionGeometryReader(path, snapshot, snapshot_sha256, sha256=reference.sha256)
        return contextlib.nullcontext(InMemoryExtractionGeometry(read_extraction_geometry(
            path, sha256=reference.sha256, snapshot=snapshot, snapshot_sha256=snapshot_sha256)))

    @classmethod
    def verify_removed_devices(cls, args: argparse.Namespace, result: PEXResult, snapshot: ExtractionConnectivity,
                               tech_info: TechInfo, result_dir: Path):
        """
        Compares the devices that the result of --from-result removes with those of its cut cells, which it finds
        again like an extraction: in the layout, at the device terminals of the saved geometry of the result

        :param result: of a layout-based extraction, with the cut cells of this run (see saved_result_problems)
        :param snapshot: of the result, consistent with it (see stale_result_problems)
        :param result_dir: which the artifacts of the result are relative to
        :raise ArtifactError: if they differ, or if the result of cut cells has no geometry to find their devices in,
                              or one of another database unit
        """
        path = args.from_result_path
        extraction = result.top_cell_extraction_result.rcx25_extraction
        cut_device_ids: Collection[int] = ()
        if args.cut_requests:
            if not result.inputs.HasField('extraction_geometry'):
                raise ArtifactError(f"--from-result {path}: the result has no extraction geometry, at whose device "
                                    f"terminals the run finds the devices of its cut cells")
            with cls.saved_extraction_geometry(result_dir, result.inputs, snapshot) as geometry:
                regions = ExtractionGeometryRegions(geometry, snapshot, tech_info)
                # NOTE: the blocks of the cut cells are scaled from the layout to the grid of the geometry, the netlists
                #       take that of the result: one extraction gives both the same
                if regions.dbu != extraction.database_unit_um:
                    raise ArtifactError(f"--from-result {path}: the database unit of its extraction geometry, "
                                        f"{regions.dbu} µm, differs from that of the result, "
                                        f"{extraction.database_unit_um} µm")
                cut_device_ids = set(devices_of_cut_cells(cls.exclusion_blocks_of(args, regions), regions))
        problems = removed_device_problems(extraction.exclusion_outcome.removed_device_ids, cut_device_ids)
        if problems:
            raise ArtifactError(f"--from-result {path}: the devices the result removes differ from those of its "
                                f"cut cells: {'; '.join(problems)}")

    @staticmethod
    def print_netlist_csv(path: str, capacitor_count: int, resistor_count: int):
        """
        Prints a CSV netlist on the console and into the log a line at a time, if it has at most
        MAX_PRINTED_NETLIST_CSV_LINES lines, otherwise the numbers of its capacitors and resistors and its path
        """
        with open(path, 'r', encoding='utf-8') as f:
            lines = list(itertools.islice(f, MAX_PRINTED_NETLIST_CSV_LINES + 1))
        if len(lines) <= MAX_PRINTED_NETLIST_CSV_LINES:
            for line in lines:
                subproc(line.removesuffix('\n'))  # abusing subproc, simply want verbatim
        else:
            subproc(f"Not shown, as it has more than {MAX_PRINTED_NETLIST_CSV_LINES} lines: "
                    f"{capacitor_count} capacitors and {resistor_count} resistors, in {path}")

    def write_kpex_2_5d_netlists(self,
                                 args: argparse.Namespace,
                                 connectivity: ConnectivityNetlist,
                                 tech_info: TechInfo,
                                 result: PEXResult,
                                 node_names_by_net: Mapping[NetName, NetworkNodeNames],
                                 netlist_csv_path: Optional[str],
                                 expanded_netlist_path: Optional[str],
                                 device_capacitance_problems: List[str]):
        """
        Writes the netlists of a result of the 2.5D engine, as saved

        :param connectivity: of the snapshot that the result refers to, as saved, with the schematic's
                             device names and port order
        :param node_names_by_net: node_names_by_network of the resistor networks of the result and of the net names
                                  and port labels of the connectivity
        :param device_capacitance_problems: of the extraction, which fail the run with those of the netlists
        """
        extraction = result.top_cell_extraction_result.rcx25_extraction
        outcome = extraction.exclusion_outcome
        # NOTE: the netlists and their checks refer to the devices by the IDs of the netlist, the result by the
        #       snapshot's
        removed_device_ids = connectivity.netlist_device_ids(outcome.removed_device_ids)
        white_boxed_device_ids = connectivity.netlist_device_ids(extraction.white_boxed_device_ids)
        summary = rcx25_result_summary(result, connectivity.net_names, connectivity.port_labels_by_net_name,
                                       node_names_by_net) \
            .with_device_ids(connectivity.device_ids)
        capacitance_by_undriven_net = undriven_nets(
            lvs_netlist=connectivity.netlist,
            top_cell_name=connectivity.top_cell_name,
            summary=summary,
            network_net_names=set(network_net_names(result)),
            substrate_net_name=connectivity.substrate_net_name,
            removed_device_ids=removed_device_ids,
            floating_net_names=set(outcome.floating_net_names)
        )
        if args.coupling_policy != CouplingPolicy.COUPLED:
            summary = apply_coupling_policy(summary, args.coupling_policy,
                                            reference_net_name=connectivity.substrate_net_name,
                                            floating_net_names=capacitance_by_undriven_net)
            if capacitance_by_undriven_net:
                warning(f'Eliminated {len(capacitance_by_undriven_net)} floating capacitance nets before grounding: '
                        f'{first_names(sorted(capacitance_by_undriven_net))}. '
                        'Check that these nets intentionally have no port or retained device terminal')
            info(f'Capacitance output policy: {args.coupling_policy}, '
                 f'reference: {connectivity.substrate_net_name}')
            warning('Grounded capacitance output removes inter-net transfer admittance after exact '
                    'floating-capacitance elimination. It preserves diagonal capacitance at retained nodes, '
                    'not arbitrary distributed-RC port impedance. Geometry reports and device-capacitance '
                    'checks still describe the coupled extraction')

        elements = ParasiticElements.of_summary(summary)

        # Log rotation and newly created input directories can expose links that were absent
        # during argument validation. Check all destinations together before the first netlist.
        self.require_safe_outputs(self.unsafe_2_5d_outputs(args))
        if netlist_csv_path is not None:
            # TODO: merge this with kpex/klayout/netlist_csv.py

            with open(netlist_csv_path, 'w', encoding='utf-8') as f:
                f.write('Device;Net1;Net2;Capacitance [fF];Resistance [Ω]\n')
                for idx, (key, cap_value) in enumerate(elements.capacitances):
                    f.write(f"C{idx + 1};{key.net1};{key.net2};{round(cap_value, 3)};\n")
                for idx, (key, res_value) in enumerate(elements.resistances):
                    f.write(f"R{idx + 1};{key.net1};{key.net2};;{round(res_value, 3)}\n")
            self.run_result.add_file(FileKind.NETLIST_CSV, netlist_csv_path, engine=ExtractionEngine.K25D)

            rule('kpex/2.5D extracted netlist (CSV format)')
            self.print_netlist_csv(netlist_csv_path, len(summary.capacitances), len(summary.resistances))

            rule('Extracted netlist CSV')
            subproc(f"{netlist_csv_path}")

        if expanded_netlist_path is not None:
            reduction_problems: List[str] = []
            rule('kpex/2.5D extracted netlist (SPICE format)')
            netlist_expander = RCX25NetlistExpander()
            expanded_netlist = netlist_expander.expand(
                extracted_netlist=connectivity.netlist,
                top_cell_name=connectivity.top_cell_name,
                summary=summary,
                substrate_net_name=connectivity.substrate_net_name,
                removed_device_ids=removed_device_ids,
                white_boxed_device_ids=white_boxed_device_ids,
                nets_only_named_by_cut_cells=outcome.nets_only_named_by_cut_cells,
                schematic_port_names=connectivity.schematic_names.port_names,
                elements=elements
            )
            del elements  # NOTE: 400 MB for a large layout, which the check of the netlist needs for its tables

            for message in use_schematic_device_names(lvs_netlist=connectivity.netlist,
                                                      rc_netlist=expanded_netlist,
                                                      names=connectivity.schematic_names,
                                                      device_models=tech_info.device_models,
                                                      top_cell_name=connectivity.top_cell_name):
                warning(message)

            netlist_printer = self.create_netlist_printer(args, ExtractionEngine.K25D, tech_info)
            write_output_file(functools.partial(netlist_printer.write, expanded_netlist), expanded_netlist_path)
            subproc(f"Wrote expanded netlist to: {expanded_netlist_path}")
            self._rcx25_netlist_paths = {NetlistFormat.SPICE: expanded_netlist_path}  # NOTE: store for test case
            self.add_netlist(FileKind.NETLIST, expanded_netlist_path, ExtractionEngine.K25D,
                             connectivity.top_cell_name)

            # NOTE: a defect of the RC netlist simulates to a plausible, but wrong number (#215)
            self._rcx25_netlist_problems = check_rc_netlist(  # NOTE: store for test case
                lvs_netlist=connectivity.netlist,
                rc_netlist=expanded_netlist,
                top_cell_name=connectivity.top_cell_name,
                summary=summary,
                removed_device_ids=removed_device_ids,
                white_boxed_device_ids=white_boxed_device_ids
            )
            # NOTE: an input carries its schematic (#1057)
            schematic = (Path(args.schematic_path).read_bytes(), args.schematic_path) if args.schematic_path else \
                        args.pex_input_replay.schematic() if args.pex_input_replay is not None else None
            if schematic is not None:
                schematic_netlist, schematic_source = schematic
                top_circuit = expanded_netlist.circuit_by_name(connectivity.top_cell_name)
                self._rcx25_netlist_problems += self.schematic_problems(
                    schematic_netlist=schematic_netlist,
                    schematic_source=schematic_source,
                    lvs_netlist=connectivity.netlist,
                    device_models=tech_info.device_models,
                    top_cell_name=connectivity.top_cell_name,
                    port_names=[pin.name() for pin in top_circuit.each_pin()],
                    # NOTE: the substrate, which a schematic may leave global, and the ports for models
                    left_out_names=[connectivity.substrate_net_name,
                                    *(name for names in summary.exclusion_ports.values() for name in names)]
                )
            # NOTE: on by default for RC netlists, as their defects simulate to plausible, but wrong numbers
            check_fails_run = args.check_rc_netlist if args.check_rc_netlist is not None \
                              else args.pex_mode == PEXMode.RC
            self.run_result.check_problems = self._rcx25_netlist_problems + device_capacitance_problems
            if self._rcx25_netlist_problems and not check_fails_run:
                warning("The extracted netlist is inconsistent with the LVS netlist:\n" +
                        '\n'.join(f"  - {problem}" for problem in self._rcx25_netlist_problems))
            log_peak_memory('the netlist')

            # NOTE: a warning, not a problem of --check, as fill has such nets too, but they were also defects
            #       that LVS passed (e.g. a rail under a wrong net name), which have to stay visible,
            #       also where --reduce removes them
            if capacitance_by_undriven_net and args.coupling_policy == CouplingPolicy.COUPLED:
                warning(undriven_nets_warning(capacitance_by_undriven_net,
                                              has_capacitances=args.pex_mode.need_capacitance()))

            # NOTE: the reduction reads the netlist as written, the checks above ran on the full one
            self._rcx25_reduced_netlist_path = None
            reduction_options = args.reduce_mode.options(ticer_tau=args.reduce_tau)
            if reduction_options is not None:
                rule('kpex/2.5D netlist reduction')
                reduction = reduce_spice_netlist(input_path=expanded_netlist_path,
                                                 output_path=reduced_netlist_path(expanded_netlist_path),
                                                 reduction_options=reduction_options,
                                                 check_options=args.admittance_check_options)
                for scope in reduction.scopes:
                    subproc(scope.describe())
                info(f"Wrote reduced netlist to: {reduction.output_path}")
                self._rcx25_reduced_netlist_path = reduction.output_path
                self.add_netlist(FileKind.NETLIST, reduction.output_path, ExtractionEngine.K25D,
                                 connectivity.top_cell_name, reduced=True)
                for check in reduction.admittance_checks:
                    if check.passed:
                        info(check.describe())
                reduction_problems = reduction.check_problems
                self.run_result.check_problems = (self._rcx25_netlist_problems + device_capacitance_problems +
                                                  reduction_problems)
                log_peak_memory('the netlist reduction')

            # NOTE: --out-netlist gets the reduced netlist with --reduce, in the --netlist-format:
            #       VACASK converted from the SPICE netlist (as 'netlist convert' does),
            #       DSPF of the expanded netlist and the locations of the nodes of the resistor networks,
            #       reduced as the SPICE netlist
            netlist_kind = 'reduced' if self._rcx25_reduced_netlist_path is not None else 'expanded'
            netlist_path = self._rcx25_reduced_netlist_path or expanded_netlist_path
            match args.netlist_format:
                case NetlistFormat.SPICE:
                    if args.output_netlist_path:
                        shutil.copyfile(netlist_path, args.output_netlist_path)
                        info(f"Copied {netlist_kind} {args.netlist_format.name} netlist to: "
                             f"{args.output_netlist_path}")
                        self.add_netlist(FileKind.OUT_NETLIST, args.output_netlist_path, ExtractionEngine.K25D,
                                         connectivity.top_cell_name, netlist_format=args.netlist_format,
                                         reduced=self._rcx25_reduced_netlist_path is not None)
                case NetlistFormat.VACASK:
                    destinations = [(FileKind.NETLIST,
                                     os.path.splitext(netlist_path)[0] + NetlistFormat.VACASK.file_extension)]
                    if args.output_netlist_path:
                        destinations.append((FileKind.OUT_NETLIST, args.output_netlist_path))
                    for kind, destination in destinations:
                        circuit_path, options_path = convert_to_vacask(
                            input_path=netlist_path, output_path=destination,
                            subcircuits_with_m=tech_info.device_models.vacask_subcircuits_with_m)
                        info(f"Wrote {netlist_kind} VACASK netlist to: {circuit_path}")
                        info(f"Wrote {options_path}: include inside the testbench's existing control block "
                             f"before analyses")
                        if kind == FileKind.NETLIST:
                            self._rcx25_netlist_paths[NetlistFormat.VACASK] = circuit_path
                        self.add_netlist(kind, circuit_path, ExtractionEngine.K25D,
                                         connectivity.top_cell_name, netlist_format=NetlistFormat.VACASK,
                                         reduced=self._rcx25_reduced_netlist_path is not None)
                        self.run_result.add_file(FileKind.NETLIST_OPTIONS, options_path,
                                                 engine=ExtractionEngine.K25D)
                case NetlistFormat.DSPF:
                    netlist = dspf_netlist(
                        rc_netlist=expanded_netlist,
                        top_cell_name=connectivity.top_cell_name,
                        summary=summary,
                        node_locations=NodeLocations.from_networks(
                            result.top_cell_extraction_result.r_result.networks,
                            result.top_cell_extraction_result.rcx25_extraction.database_unit_um,
                            node_names_by_net,
                        ).with_device_ids(connectivity.device_ids),
                        device_models=tech_info.device_models,
                        ground_net_name=connectivity.substrate_net_name,
                        program='KPEX',
                        program_version=__version__,
                        reduction_options=reduction_options
                    )
                    destinations = [(FileKind.NETLIST,
                                     os.path.splitext(netlist_path)[0] + NetlistFormat.DSPF.file_extension)]
                    if args.output_netlist_path:
                        destinations.append((FileKind.OUT_NETLIST, args.output_netlist_path))
                    for kind, destination in destinations:
                        write_dspf(netlist, destination)
                        info(f"Wrote {netlist_kind} DSPF netlist to: {destination}")
                        if kind == FileKind.NETLIST:
                            self._rcx25_netlist_paths[NetlistFormat.DSPF] = destination
                        self.add_netlist(kind, destination, ExtractionEngine.K25D,
                                         connectivity.top_cell_name, netlist_format=NetlistFormat.DSPF,
                                         reduced=self._rcx25_reduced_netlist_path is not None)
                case _:
                    raise NotImplementedError(f"2.5D netlist output: unsupported netlist format "
                                              f"{args.netlist_format!r}")

        failed_checks: List[str] = []
        if expanded_netlist_path is not None and self._rcx25_netlist_problems and check_fails_run:
            failed_checks.append("The extracted netlist is inconsistent with the LVS netlist "
                                 "(--check n to accept it):\n" +
                                 '\n'.join(f"  - {problem}" for problem in self._rcx25_netlist_problems))
        if device_capacitance_problems:
            failed_checks.append('The requested device capacitance comparison failed:\n' +
                                 '\n'.join(f'  - {problem}' for problem in device_capacitance_problems))
        if expanded_netlist_path is not None and reduction_problems:
            failed_checks.append("The reduced netlist failed its requested admittance check:\n" +
                                 '\n'.join(f"  - {problem}" for problem in reduction_problems))
        if failed_checks:
            raise RCNetlistCheckError('\n'.join(failed_checks))

    def setup_logging(self,
                      args: argparse.Namespace,
                      exit_stack: contextlib.ExitStack):
        """
        :param exit_stack: the one of the run, which closes the log files when the run ends
                           (also on errors, so that a later run in this process doesn't write into them)
        """
        def register_log_file_handler(log_path: str,
                                      formatter: Optional[logging.Formatter]) -> logging.Handler:
            handler = logging.FileHandler(log_path, encoding='utf-8')
            handler.setLevel(LogLevel.SUBPROCESS)
            if formatter:
                handler.setFormatter(formatter)
            register_additional_handler(handler)
            exit_stack.callback(close_log_file_handler, handler)
            return handler

        def close_log_file_handler(handler: logging.Handler):
            deregister_additional_handler(handler)
            handler.close()

        def reregister_log_file_handler(handler: logging.Handler,
                                        log_path: str,
                                        formatter: Optional[logging.Formatter]):
            close_log_file_handler(handler)
            os.makedirs(args.output_dir_path, exist_ok=True)
            new_path = os.path.join(args.output_dir_path, os.path.basename(log_path))
            if os.path.exists(new_path):
                ctime = os.path.getctime(new_path)
                dt = datetime.fromtimestamp(ctime)
                timestamp = dt.strftime('%Y-%m-%d_%H-%M-%S')
                backup_path = f"{new_path[:-4]}_{timestamp}.bak.log"
                shutil.move(new_path, backup_path)
            log_path = shutil.move(log_path, new_path)
            register_log_file_handler(log_path, formatter)
            self.run_result.add_file(FileKind.LOG, log_path)

        # setup preliminary logger
        cli_log_path_plain, cli_log_path_formatted = (os.path.join(args.output_dir_base_path, name)
                                                     for name in CLI_LOG_NAMES)
        formatter = logging.Formatter('[%(asctime)s] [%(levelname)s]    %(message)s')
        file_handler_plain = register_log_file_handler(cli_log_path_plain, None)
        file_handler_formatted = register_log_file_handler(cli_log_path_formatted, formatter)
        try:
            self.validate_args(args)
        except ArgumentValidationError:
            # NOTE: never onto an input, which the move would rename
            if (hasattr(args, 'output_dir_path') and getattr(args, 'from_pex_input_path', None) is None
                    and not output_alias_problems(self.run_log_files(args), self.input_files(args))):
                reregister_log_file_handler(file_handler_plain, cli_log_path_plain, None)
                reregister_log_file_handler(file_handler_formatted, cli_log_path_formatted, formatter)
            sys.exit(1)
        reregister_log_file_handler(file_handler_plain, cli_log_path_plain, None)
        reregister_log_file_handler(file_handler_formatted, cli_log_path_formatted, formatter)

        set_log_level(args.log_level)

    @staticmethod
    def lvs_cache_entry(args: argparse.Namespace) -> LVSCacheEntry:
        return LVSCacheEntry(dir_path=os.path.join(args.cache_dir_path, args.pdk,
                                                   os.path.splitroot(os.path.abspath(args.layout_path))[-1]),
                             cell_name=args.effective_cell_name)

    @staticmethod
    def lvs_input_fingerprint(args: argparse.Namespace) -> LVSInputFingerprint:
        klayout_version = Tool.KLAYOUT.detect_version(args.klayout_exe_path)
        return lvs_input_fingerprint(pdk=str(args.pdk),
                                     klayout_version='' if klayout_version is None else str(klayout_version),
                                     lvs_script_path=args.lvs_script_path,
                                     script_parameters=LVSRunner.result_script_parameters(),
                                     gds_path=args.layout_path,
                                     cell_name=args.effective_cell_name,
                                     schematic_path=args.effective_schematic_path)

    def create_lvsdb(self, args: argparse.Namespace) -> kdb.LayoutVsSchematic:
        lvsdb = kdb.LayoutVsSchematic()

        match args.input_mode:
            case InputMode.LVSDB:
                lvsdb = args.lvsdb  # NOTE: as validate_args read it
            case InputMode.LAYOUT:
                lvs_log_path = os.path.join(args.output_dir_path, f"{args.effective_cell_name}_lvs.log")
                lvsdb_path = self.run_lvs_database_path(args)
                lvs_netlist_path = os.path.join(args.output_dir_path, f"{args.effective_cell_name}_extracted.cir")
                lvs_cache_entry = self.lvs_cache_entry(args)

                lvs_needed = True
                extraction_inputs: Optional[ExtractionInputProvenance] = getattr(args, 'extraction_inputs', None)
                # NOTE: of the inputs before LVS reads them, also for the provenance of the extraction
                lvs_fingerprint = self.lvs_input_fingerprint(args) \
                    if args.cache_lvs or extraction_inputs is not None else None

                if args.cache_lvs:
                    cache_miss_reasons = lvs_cache_entry.cache_miss_reasons(lvs_fingerprint)
                    if cache_miss_reasons:
                        info(f"Cache miss: {'; '.join(cache_miss_reasons)}")
                        subproc(lvs_cache_entry.lvsdb_path)
                    else:
                        warning(f"Cache hit: Reusing cached LVSDB")
                        subproc(lvs_cache_entry.lvsdb_path)
                        copy_file_atomically(lvs_cache_entry.lvsdb_path, lvsdb_path)
                        lvs_needed = False

                if lvs_needed:
                    self.require_unlinked_outputs([Path(lvs_log_path), Path(lvs_netlist_path)])
                    lvs_runner = LVSRunner()
                    try:
                        lvs_runner.run_klayout_lvs(exe_path=args.klayout_exe_path,
                                                   lvs_script=args.lvs_script_path,
                                                   gds_path=args.effective_layout_path,
                                                   schematic_path=args.effective_schematic_path,
                                                   log_path=lvs_log_path,
                                                   lvsdb_path=lvsdb_path,
                                                   netlist_path=lvs_netlist_path,
                                                   verbose=args.klayout_lvs_verbose)
                    except LVSError as e:
                        self.run_result.add_file(FileKind.LOG, lvs_log_path)
                        error(str(e))
                        sys.exit(ExitCode.DIAGNOSTIC_ERRORS)
                    self.run_result.add_file(FileKind.LOG, lvs_log_path)
                    if args.cache_lvs:
                        # NOTE: the cache keeps the database under the inputs as LVS read them, not as they were
                        #       before a change during the run
                        changes = fingerprint_differences(lvs_fingerprint, self.lvs_input_fingerprint(args))
                        if changes:
                            raise ArtifactError(f"The LVS inputs changed during the run: {'; '.join(changes)}")
                        lvs_cache_entry.store(lvsdb_path=lvsdb_path, fingerprint=lvs_fingerprint)

                self.run_result.add_file(FileKind.LVSDB, lvsdb_path)
                if extraction_inputs is not None:
                    extraction_inputs.lvs_database_artifact.CopyFrom(
                        artifact_reference(Path(lvsdb_path), self.run_directory(args)))
                    extraction_inputs.lvs_inputs.CopyFrom(lvs_fingerprint)
                lvsdb.read(lvsdb_path)
        return lvsdb

    SUBCOMMAND_SECTIONS: Dict[str, Tuple[str, ...]] = {
        'Extraction': ('extract',),
        'PEX25D': ('pex25d',),
        'Calibration': ('calibrate',),
        'Technology': ('technology',),
        'Help': ('help',),
    }
    """How ``kpex --help`` groups the subcommands; every subcommand is in exactly one section."""

    SUBCOMMANDS = ('extract', 'pex25d', 'calibrate', 'technology', 'help')
    LEGACY_SUBCOMMAND = 'extract'

    @classmethod
    def normalize_argv(cls, argv: List[str]) -> List[str]:
        """
        Accept the pre-subcommand, flat command line.

        Before the verb layer, kpex was invoked as
        ``kpex --pdk sky130A --gds foo.gds --2.5D``. Every such run still works
        and means ``kpex extract <same options>``; it just warns. The two forms
        cannot be confused, because a subcommand name never begins with '-' and
        every legacy option does — so the fallback needs no heuristics and can
        never mistake one for the other.

        This exists for the scripts, CI jobs and docs that already say
        ``kpex --gds ...``, including the test suite. It is meant to be removed
        once those have moved on.
        """
        tail = argv[1:]
        if not tail:
            return argv
        first = tail[0]
        if first in ('-h', '--help', '-v', '--version'):
            return argv
        if not first.startswith('-'):
            return argv  # a subcommand, or a typo argparse will report better than we can
        if any(arg in cls.SUBCOMMANDS for arg in tail):
            # A subcommand is present, just not first — most likely a top-level
            # option that now belongs to the subcommand. Leave it alone and let
            # argparse say so, rather than silently rewriting it into something
            # that fails somewhere else.
            return argv
        warning(f"Calling {PROGRAM_NAME} without a subcommand is deprecated; "
                f"treating this run as '{PROGRAM_NAME} {cls.LEGACY_SUBCOMMAND} …'. "
                f"See '{PROGRAM_NAME} --help' for the available subcommands.")
        return [argv[0], cls.LEGACY_SUBCOMMAND] + tail

    @staticmethod
    def _writes_artifact_to_stdout(argv: List[str]) -> bool:
        """
        Whether this invocation sends a PEX25D artifact to stdout.

        Answered from the raw argv rather than from parsed arguments, because
        the redirect has to be in place before anything — argument validation
        included — has a chance to print.
        """
        # NOTE: also by the former names of the options
        return any(previous in ('--out-file', '--out-scene', '--output_file', '--output_scene') and current == '-'
                   for previous, current in zip(argv, argv[1:]))

    def identify_run(self,
                     argv: List[str],
                     args: argparse.Namespace):
        """
        Notes what identifies the run in its result file, as far as validate_args got
        """
        result = self.run_result
        result.command = args.command
        result.arguments = argv[1:]
        result.pdk = str(args.pdk) if args.pdk is not None else None
        result.cell = getattr(args, 'effective_cell_name', None)
        result.engines = [engine for engine, is_run in ((ExtractionEngine.MAGIC, args.run_magic),
                                                        (ExtractionEngine.FASTERCAP, args.run_fastercap),
                                                        (ExtractionEngine.FASTCAP2, args.run_fastcap),
                                                        (ExtractionEngine.FIELD_SOLVER, args.run_field_solver),
                                                        (ExtractionEngine.K25D, args.run_2_5D)) if is_run]
        result.mode = str(args.pex_mode) if args.run_2_5D else None
        result.inputs = {name: os.path.abspath(path) if path is not None else None
                         for name, path in (('layout', args.layout_path), ('lvsdb', args.lvsdb_path),
                                            ('schematic', args.schematic_path))}
        if getattr(args, 'layout_format', None) == LayoutFormat.GERBER_JOB:
            result.inputs['gerber_settings'] = os.path.abspath(args.gerber_settings_path)
            board_stack_file = KpexCLI.board_stack_file(args)
            if board_stack_file is not None:
                result.inputs['board_stack'] = os.path.abspath(board_stack_file)
        if getattr(args, 'from_result_path', None) is not None:
            result.inputs['pex_result'] = os.path.abspath(args.from_result_path)
        if getattr(args, 'from_pex_input_path', None) is not None:
            # Preserve '..' after directory links, as in the fingerprint of the file actually read.
            result.inputs['pex_input'] = str(Path(args.from_pex_input_path).absolute())
        tech_info = getattr(args, 'tech_info', None)
        if tech_info is not None and tech_info.selection is not None:
            result.technology_selection = tech_info.selection.to_json()
        run_dir = getattr(args, 'output_dir_path', None)
        result.run_dir = os.path.abspath(run_dir) if run_dir is not None else None
        result.write_default = args.default_result_checked
        # NOTE: not before validate_args checked it, if it could be a file of the run (see parse_args)
        result.out_result_path = args.out_result_path if args.out_result_checked else None

    def main(self, argv: List[str]):
        env = Env.from_os_environ()

        # A PEX25D artifact may be destined for stdout, and in that case stdout
        # belongs to the artifact alone — one stray log line and whatever is on
        # the other end of the pipe is parsing garbage. Redirecting sys.stdout to
        # stderr for the whole run is blunt but total: the rich console resolves
        # sys.stdout at write time, so every rule()/info()/subproc() follows,
        # including ones written by code that never considered being in a
        # pipeline. Artifact I/O uses sys.__stdout__ and is unaffected.
        writes_to_stdout = self._writes_artifact_to_stdout(argv)

        with contextlib.ExitStack() as stack:
            if writes_to_stdout:
                stack.enter_context(contextlib.redirect_stdout(sys.stderr))
            # NOTE: before the log files, so that it writes the result file also of a run that fails in setup_logging
            self.run_result = RunResult()
            stack.enter_context(self.run_result.recording())
            argv = self.normalize_argv(argv)  # NOTE: within, for its warning

            if not ({'-v', '--version', '-h', '--help'} & set(argv)) and argv[1:2] != ['help']:
                rule('Command line arguments')
                subproc(printable(' '.join(map(shlex.quote, argv))))

            args = self.parse_args(arg_list=argv[1:], env=env)
            if args.command == 'calibrate':
                from .calibration.cli import run_calibration_command
                run_calibration_command(args)
                return
            if args.command == 'technology':
                from .technology_cli import run_technology_command
                run_technology_command(args)
                return
            # NOTE: before the run creates --out-dir or writes any file, the logs and --out-result included, none of
            #       which may lie in the run directory of a saved field-solver result, which it collects, nor any
            #       directory that creating --out-dir creates on the way. The run directory is checked once its
            #       name is known
            if args.run_field_solver and getattr(args, 'from_result_path', None) is not None:
                problems = self.read_saved_field_solver_run(args)
                for problem in problems:
                    error(problem)
                if problems:
                    sys.exit(ExitCode.DIAGNOSTIC_ERRORS)
                problems = self.saved_field_solver_run_problems(
                    args, [*self.directory_outputs(f'--out-dir {args.output_dir_base_path}', args.output_dir_base_path),
                           *self.out_result_file(args)])
                for problem in problems:
                    error(problem)
                if problems:
                    sys.exit(ExitCode.USAGE)
            # NOTE: by the spelling of --out-dir, before the run writes or removes any of its files, as only the OS
            #       knows which directory it names, if any. The logs, the run directory and its artifacts derive from
            #       the directory that it created or found (#811)
            try:
                args.output_dir_base_path = str(create_directory(args.output_dir_base_path))
            except OSError as exc:
                # NOTE: without writing --out-result, as for the usage errors of parse_args
                error(f"--out-dir {args.output_dir_base_path!r}: can't create the directory: {exc}")
                sys.exit(ExitCode.USAGE)
            # NOTE: before the run writes any file, its logs included, which must not be the executable that the
            #       backend identifies. Loading a backend never runs its solver.
            if args.run_fastercap:
                from .field_solver_extraction import select_fastercap
                try:
                    args.fastercap_selection = select_fastercap(self.fastercap_controls(args),
                                                                args.fastercap_exe_path, args.num_threads)
                except FieldSolverError as exc:
                    error(f"--fastercap: {exc}")
                    sys.exit(1)
            # NOTE: the backend of a saved result is loaded above, it records its executable
            if args.run_field_solver and getattr(args, 'from_result_path', None) is None:
                from .field_solver_extraction import select_field_solver
                try:
                    args.field_solver_selection = select_field_solver(
                        args.field_solver, args.field_solver_exe_path, args.field_solver_options_path,
                        args.num_threads)
                except (FieldSolverError, ArtifactError) as exc:
                    error(f"--field-solver {args.field_solver}: {exc}")
                    sys.exit(1)
            # The logs start here and move to the run directory once validate_args knows it (#819).
            logs = [Path(args.output_dir_base_path) / name for name in CLI_LOG_NAMES]
            problems = self.out_result_problems(args, logs)
            pex_input = self.pex_input_output(args)
            # NOTE: before the logs open, which append to a file of their name and move it into the run directory
            log_files = [(f'log {log}', log) for log in logs]
            problems.extend(output_alias_problems(log_files, self.input_files(args) + pex_input))
            problems.extend(output_alias_problems(self.required_directories(pex_input), log_files))
            problems.extend(self.unsafe_preparation_files(logs))
            if problems:
                for problem in problems:
                    error(problem)
                sys.exit(ExitCode.USAGE)
            written_early = not self.out_result_may_alias_run_files(args)
            self.prepare_out_result(args, create=written_early)
            if written_early:
                args.out_result_checked = True
            self.identify_run(argv, args)
            if not self.run_result.write(announce=False):
                sys.exit(ExitCode.USAGE)
            try:
                self.setup_logging(args, stack)
            finally:
                if args.out_result_checked is None:
                    args.out_result_checked = not self.out_result_may_alias_run_files(args, failed_early=True)
                    if args.out_result_checked:
                        self.prepare_out_result(args, create=True)
                if args.out_result_path is not None and not args.out_result_checked:
                    error(f"--out-result {args.out_result_path} was not updated. "
                          "An existing file may still hold an earlier result.")
                self.identify_run(argv, args)  # NOTE: with the cell and the run directory, as far as they are known
            if not written_early and not self.run_result.write(announce=False):
                sys.exit(ExitCode.USAGE)
            warn_deprecated_options(args)
            tech_info: Optional[TechInfo] = args.tech_info  # NOTE: loaded by validate_args, None for a board

            try:
                match args.command:
                    case 'pex25d':
                        try:
                            self.run_pex25d_generation(args=args, tech_info=tech_info)
                        except (LVSDBError, ArtifactError) as exc:
                            error(str(exc))
                            sys.exit(ExitCode.DIAGNOSTIC_ERRORS)
                    case _:
                        try:
                            self.run_extraction(args=args, tech_info=tech_info, resources=stack)
                        except CouplingPolicyError as e:
                            error(str(e))
                            error('Use --coupling coupled to retain the coupled network')
                            error('For floating resistive islands, --mode C extracts ideal-conductor capacitance')
                            sys.exit(ExitCode.DIAGNOSTIC_ERRORS)
                        except (LVSDBError, SchematicEncodingError, RExtractionTechError, CExtractionTechError,
                                DeviceModelError, RCNetlistCheckError, SpiceReaderError, VacaskWriterError,
                                DSPFNetlistError, FasterCapError, FieldSolverError, MagicJoinedPortsError,
                                ArtifactError, ExclusionError, DeviceCapacitanceCheckError, ProcessError) as e:
                            error(str(e))
                            sys.exit(ExitCode.DIAGNOSTIC_ERRORS)
            finally:
                # NOTE: also of a failed run, e.g. to size the next one
                log_peak_memory('the run')

    def run_pex25d_generation(self,
                              args: argparse.Namespace,
                              tech_info: Optional[TechInfo]):
        """
        The dump path: LVS for connectivity, or the import of a Gerber fabrication job, then PEX25D out, and stop.

        Deliberately does not touch any engine. Everything downstream of the
        artifacts written here — validating them, re-encoding them, exporting
        them to a solver's native input — is the standalone ``pex25d`` tool's
        job, and needs neither a layout nor KLayout to do it.

        :param tech_info: of the PDK, None for a Gerber fabrication job, which has its board stack
        """
        from .gerber.pex25d_importer import import_coupon
        from .klayout.pex25d_builder import BuildError, BuilderOptions, build_pex25d_file
        from .pex25d.codec import save_artifact
        from .pex25d.resolver import ResolveError, resolve
        from .pex25d.validator import validate
        from .plugin_api.v1 import ImporterError

        report = DiagnosticsReport(warnings_are_errors=args.warnings_are_errors)

        gerber_job = args.input_mode == InputMode.GERBER_JOB
        if not gerber_job:
            rule('Prepare LVSDB')
            self.run_result.enter(Stage.LVS)
            lvsdb = self.create_lvsdb(args)

            pex_context = KLayoutExtractionContext.prepare_extraction(
                top_cell=args.effective_cell_name,
                lvsdb=lvsdb,
                tech=tech_info,
                blackbox_devices=args.blackbox_devices,
                source_top_cell=args.layout.cell(args.effective_cell_name) if args.layout_path else None,
                port_labels=args.port_labels)

            rule('Non-empty layers in LVS database')
            for gds_pair, layer_info in pex_context.extracted_layers.items():
                names = [l.lvs_layer_name for l in layer_info.source_layers]
                info(f"{gds_pair} -> ({' '.join(names)})")

        rule('PEX25D Generation')
        self.run_result.enter(Stage.PEX25D)
        try:
            if gerber_job:
                pex25d_file = import_coupon(Path(args.layout_path), args.gerber_settings, args.gerber_settings_data,
                                            args.board_stack_selection)
            else:
                pex25d_file = build_pex25d_file(
                    pex_context=pex_context,
                    tech_info=tech_info,
                    cell_name=args.effective_cell_name,
                    options=BuilderOptions(
                        grid_um=args.pex25d_grid,
                        process_corner=tech_info.selection.scenario_id if tech_info.selection else None,
                        with_source_refs=args.pex25d_with_source_refs,
                        dielectric_filter=args.dielectric_filter,
                        domain_margin_um=args.pex25d_domain_margin))

            # LVS may have exposed links since validation. Check both destinations before writing either.
            self.require_safe_outputs(self.unsafe_requested_outputs(self.other_output_files(args)))
            if args.pex25d_file_spec is not None:
                save_artifact(pex25d_file, args.pex25d_file_spec,
                              comments=args.pex25d_comments)
                info(f"Wrote {args.pex25d_file_spec}")
                if not args.pex25d_file_spec.is_stdio:
                    self.run_result.add_file(FileKind.PEX25D_FILE, args.pex25d_file_spec.path)

            scene = None
            if args.pex25d_scene_spec is not None:
                # The geometric tier belongs to whichever of the two runs it
                # once: the validator when it is on, the resolver otherwise.
                scene = resolve(pex25d_file, report=report,
                                strict=args.strict and not args.pex25d_validate)
                save_artifact(scene, args.pex25d_scene_spec,
                              comments=args.pex25d_comments)
                info(f"Wrote {args.pex25d_scene_spec}")
                if not args.pex25d_scene_spec.is_stdio:
                    self.run_result.add_file(FileKind.PEX25D_SCENE, args.pex25d_scene_spec.path)

            if args.pex25d_validate:
                validate(pex25d_file, report=report, strict=args.strict,
                         scene=scene)

        except BuildError as e:
            error(f"Could not generate PEX25D: {e}")
            sys.exit(ExitCode.DIAGNOSTIC_ERRORS)
        except ImporterError as e:
            error(f"Could not import the Gerber fabrication job: {e}")
            sys.exit(ExitCode.DIAGNOSTIC_ERRORS)
        except ResolveError as e:
            # The scene is not written: the diagnostics say why, and half a
            # scene is worse than none.
            error(str(e))
            report.render(args.diagnostics_format)
            sys.exit(ExitCode.DIAGNOSTIC_ERRORS)
        except NotImplementedError as e:
            error(f"Not implemented yet: {e}")
            sys.exit(ExitCode.NOT_IMPLEMENTED)

        writes_to_stdout = any(spec is not None and spec.is_stdio
                               for spec in (args.pex25d_file_spec, args.pex25d_scene_spec))
        with diagnostics_stream(writes_to_stdout=writes_to_stdout) as stream:
            report.render(args.diagnostics_format, stream=stream)

        if report.exit_code != ExitCode.OK:
            sys.exit(report.exit_code)

    @staticmethod
    def read_schematic(args: argparse.Namespace) -> Optional[SpiceNetlist]:
        """
        :return: the schematic of --schematic, read, for its net and device names and its port order, if any
        :raises SchematicEncodingError: see check_schematic_names_are_utf8
        """
        if not args.schematic_path:
            return None
        try:
            schematic = SpiceReader().read(args.schematic_path)
        except SpiceReaderError as exc:
            warning(f"Can't read schematic for names and port order: {printable(str(exc))}")
            return None
        check_schematic_names_are_utf8(schematic, args.effective_cell_name)
        return schematic

    def run_extraction(self,
                       args: argparse.Namespace,
                       tech_info: TechInfo,
                       resources: contextlib.ExitStack):
        """
        :param resources: of the run, which closes what the extraction opens for it at its end
        """
        if args.exclusion_marker_mode != ExclusionMarkerMode.IGNORE:
            stack_layer_names = set(tech_info.canonical_layer_name_by_gds_pair.values())
            args.selected_marker_layers = selected_marker_layers(tech_info.tech.exclusion_markers,
                                                                 stack_layer_names,
                                                                 args.exclusion_marker_layers)
            if not args.selected_marker_layers:
                raise ExclusionError(f"--exclusion-markers {args.exclusion_marker_mode}: the tech info of {args.pdk} "
                                     f"has no exclusion markers, give them with --exclusion-marker-layer")

        if args.run_magic:
            rule('MAGIC')
            self.run_result.enter(Stage.MAGIC)
            self.run_magic_extraction(args)
            log_peak_memory('MAGIC')

        # no need to run LVS etc if only running magic engine
        if not (args.run_fastcap or args.run_fastercap or args.run_field_solver or args.run_2_5D):
            return

        # NOTE: the connectivity snapshot of a saved result or input has the schematic's names and port order
        if args.saved_result is not None:
            self.rewrite_kpex_2_5d_netlists(args=args, tech_info=tech_info)
            return

        if args.pex_input_replay is not None:
            replay = args.pex_input_replay.message
            self._run_2_5d(args, tech_info, pex_context=None, snapshot=replay.connectivity,
                           geometry=InMemoryExtractionGeometry(replay.extraction_geometry), saved_inputs=None,
                           exclusions=self.saved_exclusions(replay, tech_info))
            return

        schematic = self.read_schematic(args)

        rule('Prepare LVSDB')
        self.run_result.enter(Stage.LVS)
        lvsdb = self.create_lvsdb(args)

        pex_context = KLayoutExtractionContext.prepare_extraction(top_cell=args.effective_cell_name,
                                                                  lvsdb=lvsdb,
                                                                  tech=tech_info,
                                                                  blackbox_devices=args.blackbox_devices,
                                                                  source_top_cell=args.layout.cell(args.effective_cell_name)
                                                                      if args.layout_path else None,
                                                                  port_labels=args.port_labels,
                                                                  schematic=schematic)
        log_peak_memory('preparing the LVSDB')
        if not pex_context.extracted_layers:
            error("No extracted layers found")
            sys.exit(1)
        if args.prepare_only:
            self.run_result.enter(Stage.K25D)
            snapshot, geometry, _ = self.export_2_5d_inputs(args, pex_context, resources=None)
            exclusions = self.exclusions_of(args, ExtractionGeometryRegions(geometry, snapshot, tech_info)) \
                if self.excludes_anything(args) else None
            self.check_coupling_policy(args, pex_context.top_circuit, tech_info,
                                       set(exclusions.removed_device_blocks) if exclusions is not None else set())
            self.prepare_2_5d_inputs(args, snapshot, geometry, tech_info,
                                     self.device_layer_shapes(args, snapshot, geometry, tech_info), exclusions,
                                     prepare_r_extraction_request(pex_context, for_pex_input=True)
                                     if args.pex_mode.need_resistance() else None)
            return
        rule('Non-empty layers in LVS database')
        for gds_pair, layer_info in pex_context.extracted_layers.items():
            names = [l.lvs_layer_name for l in layer_info.source_layers]
            info(f"{gds_pair} -> ({' '.join(names)})")

        extracted, internal, unnamed, nonempty = self.extraction_layout_paths(args)
        write_output_file(pex_context.annotated_layout.write, str(extracted))
        write_output_file(pex_context.lvsdb.internal_layout().write, str(internal))

        def dump_layers(cell: str,
                        layers: List[KLayoutExtractedLayerInfo],
                        layout_dump_path: str):
            # Only the compressed dumps actually requested by this layout use the gzip writer.
            self.require_unlinked_outputs([Path(layout_dump_path)])
            layout = kdb.Layout()
            layout.dbu = lvsdb.internal_layout().dbu

            top_cell = layout.create_cell(cell)
            for ulyr in layers:
                li = kdb.LayerInfo(*ulyr.gds_pair)
                li.name = ulyr.lvs_layer_name
                layer = layout.insert_layer(li)
                layout.insert(top_cell.cell_index(), layer, ulyr.region.dup())

            write_output_file(layout.write, layout_dump_path)

        if len(pex_context.unnamed_layers) >= 1:
            dump_layers(cell=args.effective_cell_name,
                        layers=pex_context.unnamed_layers,
                        layout_dump_path=str(unnamed))

        nonempty_layers = [layer for layers in pex_context.extracted_layers.values()
                           for layer in layers.source_layers]
        dump_layers(cell=args.effective_cell_name,
                    layers=nonempty_layers,
                    layout_dump_path=str(nonempty))

        snapshot: Optional[ExtractionConnectivity] = None
        geometry: Optional[ExtractionGeometrySource] = None
        saved_inputs: Optional[ExtractionInputProvenance] = None
        exclusions: Optional[Exclusions] = None
        if args.run_2_5D or self.excludes_anything(args):
            if args.run_2_5D:
                self.remove_earlier_2_5d_outputs(args)
            # NOTE: once, for the exclusions and the 2.5D engine
            snapshot, geometry, saved_inputs = self.export_2_5d_inputs(args, pex_context,
                                                                       resources if args.run_2_5D else None)
            if self.excludes_anything(args):
                exclusions = self.exclusions_of(args, ExtractionGeometryRegions(geometry, snapshot, tech_info))
        self.run_result.devices = self.device_counts(pex_context.top_circuit, tech_info.device_models,
                                                     args.blackbox_devices,
                                                     exclusions.removed_device_blocks if exclusions is not None
                                                     else ())

        if args.run_fastcap or args.run_fastercap or args.run_field_solver:
            self.run_result.enter(Stage.FASTERCAP if args.run_fastercap
                                  else Stage.FASTCAP2 if args.run_fastcap else Stage.FIELD_SOLVER)
            check_field_solver_devices(pex_context.top_circuit, tech_info.device_models,
                                       args.blackbox_devices, exclusions)
            if exclusions is not None:
                warn_of_ports_without_nodes(exclusions, "The netlist of a field solver")
            scene = self.build_physical_scene(args, pex_context, tech_info, exclusions)
            if args.run_fastercap:
                self.run_field_solver_extraction(args=args,
                                                 engine=ExtractionEngine.FASTERCAP,
                                                 pex_context=pex_context,
                                                 scene=scene,
                                                 exclusions=exclusions)
                log_peak_memory('FasterCap')
            if args.run_fastcap:
                self.run_result.enter(Stage.FASTCAP2)
                check_output = self.solver_output_check(FasterCapError)
                deck = self.build_fastcap_input(args, scene, check_output)
                scene_path, scene_accounting = self.write_physical_scene(scene, self.fastcap_scene_path(args),
                                                                         check_output)
                log_peak_memory('the FastCap2 input')
                self.run_fastcap_extraction(args=args,
                                            pex_context=pex_context,
                                            lst_file=deck.list_file,
                                            exclusions=exclusions,
                                            scene_accounting=scene_accounting)
                log_peak_memory('FastCap2')
            if args.run_field_solver:
                self.run_result.enter(Stage.FIELD_SOLVER)
                self.run_field_solver_extraction(args=args,
                                                 engine=ExtractionEngine.FIELD_SOLVER,
                                                 pex_context=pex_context,
                                                 scene=scene,
                                                 exclusions=exclusions)
                log_peak_memory('the field solver')

        if args.run_2_5D:
            self._run_2_5d(args, tech_info, pex_context, snapshot, geometry, saved_inputs, exclusions)

    def _run_2_5d(self,
                  args: argparse.Namespace,
                  tech_info: TechInfo,
                  pex_context: Optional[KLayoutExtractionContext],
                  snapshot: ExtractionConnectivity,
                  geometry: ExtractionGeometrySource,
                  saved_inputs: Optional[ExtractionInputProvenance],
                  exclusions: Optional[Exclusions]):
        """
        :param saved_inputs: see run_kpex_2_5d_engine
        """
        rule("kpex/2.5D PEX Engine")
        self.run_result.enter(Stage.K25D)
        report_path = self.kpex_2_5d_output_path(args, 'report.rdb.gz')
        netlist_csv_path = self.kpex_2_5d_output_path(args, 'netlist.csv')
        netlist_spice_path = self.kpex_2_5d_output_path(args, 'netlist.spice')

        if args.pex_input_replay is not None:
            args.pex_input_replay.verify_file()
            remove_pex_result(self.kpex_2_5d_result_stem(args))
            Path(report_path).unlink(missing_ok=True)
        # NOTE: a live run has removed its earlier outputs before exporting its inputs

        self.run_kpex_2_5d_engine(
            args=args,
            pex_context=pex_context,
            snapshot=snapshot,
            geometry=geometry,
            saved_inputs=saved_inputs,
            tech_info=tech_info,
            report_path=report_path,
            netlist_csv_path=netlist_csv_path,
            expanded_netlist_path=netlist_spice_path,
            exclusions=exclusions
        )

        self._rcx25_extracted_csv_path = netlist_csv_path

    @property
    def rcx25_extracted_csv_path(self) -> str:
        if not hasattr(self, '_rcx25_extracted_csv_path'):
            raise Exception('rcx25_extracted_csv_path is not initialized, was run_kpex_2_5d_engine called?')
        return self._rcx25_extracted_csv_path

    @property
    def rcx25_reduced_netlist_path(self) -> Optional[str]:
        """The reduced netlist the 2.5D engine wrote (--reduce), None without reduction"""
        if not hasattr(self, '_rcx25_reduced_netlist_path'):
            raise Exception('rcx25_reduced_netlist_path is not initialized, was run_kpex_2_5d_engine called?')
        return self._rcx25_reduced_netlist_path

    @property
    def rcx25_netlist_paths(self) -> Dict[NetlistFormat, str]:
        """
        The paths of the netlists the 2.5D engine wrote into the run directory, by format:
        the SPICE netlist, and the one converted to the --netlist-format (of the reduced netlist with --reduce)
        """
        if not hasattr(self, '_rcx25_netlist_paths'):
            raise Exception('rcx25_netlist_paths is not initialized, was run_kpex_2_5d_engine called?')
        return self._rcx25_netlist_paths

    @property
    def rcx25_result_path(self) -> str:
        """
        The path of the result of the 2.5D engine, saved before any netlist
        """
        if not hasattr(self, '_rcx25_result_path'):
            raise Exception('rcx25_result_path is not initialized, was run_kpex_2_5d_engine called?')
        return self._rcx25_result_path

    @property
    def rcx25_netlist_problems(self) -> List[str]:
        if not hasattr(self, '_rcx25_netlist_problems'):
            raise Exception('rcx25_netlist_problems is not initialized, was run_kpex_2_5d_engine called?')
        return self._rcx25_netlist_problems

    @property
    def fastercap_extracted_csv_path(self) -> str:
        if not hasattr(self, '_fastercap_extracted_csv_path'):
            raise Exception('fastercap_extracted_csv_path is not initialized, did FasterCap run?')
        return self._fastercap_extracted_csv_path


if __name__ == "__main__":
    cli = KpexCLI()
    cli.main(sys.argv)
