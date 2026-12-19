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

"""Collect FasterCap electrical data without KLayout or solver execution."""

from dataclasses import dataclass
import ntpath
from pathlib import Path, PurePosixPath, PureWindowsPath
import posixpath
import re
from typing import Collection, Final, Optional, Pattern, Tuple, TYPE_CHECKING

from packaging.version import InvalidVersion, Version

from .fastercap_error import FasterCapError
from .fastercap_runner import _supports_numerical_report, fastercap_parse_capacitance_matrix
from ..common.artifacts import verify_artifacts
from ..common.capacitance_matrix import CapacitanceMatrix
from kpex_protobuf.kpex.result.capacitance_matrix_pb2 import (
    CapacitanceDerivation as Derivation, MaxwellCapacitanceMatrix as Matrix,
    ElectrostaticBoundaryConditions as Boundary,
)

if TYPE_CHECKING:
    from kpex_protobuf.kpex.result.artifact_pb2 import ArtifactReference
    from kpex_protobuf.kpex.result.solver_execution_pb2 import SolverExecution, SolverIdentity

# FasterCap labels each conductor of its input g<group>_<name>, the name as the input file gives it
NATIVE_LABEL: Final[Pattern[str]] = re.compile(r'g[0-9]+_(.+)')

# FasterCap computes in the micrometre coordinates of its input
SOURCE_VALUE_SCALE_TO_FARADS: Final[float] = 1e-6

# FasterCap's matrix is the charge on the panels of each conductor per excitation, without symmetrization
CAPACITANCE_DERIVATION: Final[int] = Derivation.SURFACE_CHARGE


@dataclass(frozen=True)
class _FasterCapSources:
    """Evidence from one execution, in the order used by layout and calibration."""

    log: 'ArtifactReference'
    report: Optional['ArtifactReference']

    @property
    def artifacts(self) -> Tuple['ArtifactReference', ...]:
        return (self.log,) if self.report is None else (self.log, self.report)

    @property
    def matrix_sha256(self) -> str:
        return (self.report if self.report is not None else self.log).sha256

    def collect(self, root: Path, execution: 'SolverExecution', solver: 'SolverIdentity',
                primary_input: str, conductor_ids: Collection[str], *, calibration: bool = False) -> Matrix:
        """Collect from one successful execution, without looking up its executable or original directory."""
        from kpex_protobuf.kpex.result.solver_execution_pb2 import SolverExecution

        arguments = execution.arguments
        if (execution.status != SolverExecution.SUCCEEDED or not execution.HasField('return_code')
                or execution.return_code != 0 or len(arguments) < 2):
            raise FasterCapError('Expected a successful FasterCap execution with recorded arguments')
        version = solver.version
        try:
            supports_report = _supports_numerical_report(Version(version) if version else None)
        except InvalidVersion as exc:
            raise FasterCapError(f"Invalid recorded FasterCap version '{version}'") from exc
        requested = [arg.removeprefix('--report=') for arg in arguments[1:-1] if arg.startswith('--report=')]
        if supports_report != (self.report is not None) or len(requested) != int(supports_report):
            raise FasterCapError('Numerical report does not match the recorded FasterCap command and version')
        expected_input = _input_path(arguments[-1])
        _check_recorded_paths(solver.operating_system, expected_input, primary_input,
                              requested[0] if requested else '', self.report, calibration=calibration)

        paths = verify_artifacts(root, self.artifacts)
        native = collect_native_fastercap_matrix(
            paths[0], conductor_ids, numerical_report=paths[1] if self.report is not None else None,
            expected_input=expected_input, expected_version=version, _source_sha256=self.matrix_sha256)
        verify_artifacts(root, self.artifacts)
        return native


def _input_path(argument: str) -> str:
    # FasterCap needs literal quotes within argv for an input containing whitespace.
    return argument[1:-1] if argument.startswith('"') and argument.endswith('"') else argument


def _check_recorded_paths(system: str, argument: str, primary: str, requested: str,
                          report: Optional['ArtifactReference'], *, calibration: bool):
    """Interpret the command on its original platform, without accessing the original filesystem."""
    path_type = PureWindowsPath if system == 'Windows' else PurePosixPath
    source = path_type(argument)
    expected = PurePosixPath(primary).parts
    if not expected:
        raise FasterCapError('Missing primary FasterCap input')
    if source.is_absolute() and '..' in source.parts:
        # Only earlier calibration commands kept .. in the absolute
        # output root. A layout could have traversed a symlink instead.
        if not calibration or source.parts[-len(expected):] != expected:
            raise FasterCapError(f"Ambiguous recorded FasterCap input '{argument}'")
        normalize = ntpath.normpath if system == 'Windows' else posixpath.normpath
        source = path_type(normalize(argument))
    if report is not None:
        # The runner always emits an absolute report path. Normalizing a
        # symlink followed by .., or a trailing slash, could change its meaning.
        target = path_type(requested)
        suffix = PurePosixPath(report.path).parts
        if (not target.is_absolute() or str(target) != requested or '..' in target.parts
                or '"' in requested or '\x00' in requested
                or not suffix or target.parts[-len(suffix):] != suffix):
            raise FasterCapError(f"Recorded FasterCap report '{requested}' does not name '{report.path}'")
        expected = target.parts[:-len(suffix)] + expected

    # For a relative input the original cwd may be inside or above the
    # run. Compare every known component, including any named run directory.
    parts = source.parts
    if source.is_absolute():
        matches = parts == expected if report is not None else parts[-len(expected):] == expected
    else:
        start = 0
        while start < len(parts) and parts[start] == '..':
            start += 1
        parts = parts[start:]
        count = len(parts) if report is not None else min(len(parts), len(expected))
        matches = count > 0 and '..' not in parts and parts[-count:] == expected[-count:]
    if not matches:
        raise FasterCapError('Recorded FasterCap input disagrees with the primary input or numerical report')


def native_fastercap_matrix(parsed: CapacitanceMatrix, conductor_ids: Collection[str]) -> Matrix:
    """
    The matrix of all conductors as FasterCap computed it: values, signs and native order unaltered

    :param parsed: of the numerical report or the log, in farads, with the native labels
    :param conductor_ids: the conductors of the solver input, exactly those that the labels name
    """
    names = []
    for label in parsed.conductor_names:
        match = NATIVE_LABEL.fullmatch(label)
        if match is None:
            raise FasterCapError(f"Cannot map native conductor label '{label}'")
        names.append(match.group(1))
    if len(set(names)) != len(names):
        raise FasterCapError('Native matrix repeats a conductor')
    expected = set(conductor_ids)
    if len(expected) != len(conductor_ids):
        raise FasterCapError('Solver input repeats a conductor')
    unknown = sorted(set(names) - expected)
    if unknown:
        raise FasterCapError(f'Native matrix has conductors that the solver input has not: {unknown}')
    missing = sorted(expected - set(names))
    if missing:
        raise FasterCapError(f'Native matrix lacks conductors of the solver input: {missing}')
    native = Matrix(unit=Matrix.FARAD, conductor_ids=names, native_labels=parsed.conductor_names,
                    conductor_selection=Matrix.ALL_CONDUCTORS,
                    source_value_scale_to_farads=SOURCE_VALUE_SCALE_TO_FARADS,
                    index_convention=Matrix.EXCITATION_ROWS)
    native.boundary_conditions.outer_boundary = Boundary.OPEN_DOMAIN
    for row in parsed.rows:
        native.rows.add(values=row)
    return native


def collect_native_fastercap_matrix(log: Path, conductor_ids: Collection[str], *,
                                    numerical_report: Optional[Path] = None,
                                    expected_input: Optional[str] = None,
                                    expected_version: Optional[str] = None,
                                    _source_sha256: Optional[str] = None) -> Matrix:
    """
    The matrix of all conductors of a completed run (see native_fastercap_matrix),
    of the numerical report if requested, which a run with a log only can't fall back from

    :param conductor_ids: the conductors of the solver input
    :param expected_input: the input file the report must name
    :param expected_version: the FasterCap version the report must name
    """
    if numerical_report is None:
        parsed = fastercap_parse_capacitance_matrix(str(log), _sha256=_source_sha256)
    else:
        from .numerical_report import read_numerical_report
        parsed = read_numerical_report(numerical_report, expected_input=expected_input,
                                       expected_version=expected_version, _sha256=_source_sha256)
    return native_fastercap_matrix(parsed, conductor_ids)
