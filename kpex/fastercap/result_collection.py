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

from pathlib import Path
import re
from typing import Collection, Final, List, Optional, Pattern, Tuple

from .fastercap_error import FasterCapError
from .fastercap_runner import fastercap_parse_capacitance_matrix
from ..common.capacitance_matrix import CapacitanceMatrix
from kpex_protobuf.kpex.result.capacitance_matrix_pb2 import (
    CapacitanceDerivation as Derivation, MaxwellCapacitanceMatrix as Matrix,
    ElectrostaticBoundaryConditions as Boundary,
)

# FasterCap labels each conductor of its input g<group>_<name>, the name as the input file gives it
NATIVE_LABEL: Final[Pattern[str]] = re.compile(r'g[0-9]+_(.+)')

# FasterCap computes in the micrometre coordinates of its input
SOURCE_VALUE_SCALE_TO_FARADS: Final[float] = 1e-6

# FasterCap's matrix is the charge on the panels of each conductor per excitation, without symmetrization
CAPACITANCE_DERIVATION: Final[int] = Derivation.SURFACE_CHARGE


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
    unknown = sorted(set(names) - set(conductor_ids))
    if unknown:
        raise FasterCapError(f'Native matrix has conductors that the solver input has not: {unknown}')
    missing = sorted(set(conductor_ids) - set(names))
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
                                    expected_version: Optional[str] = None) -> Matrix:
    """
    The matrix of all conductors of a completed run (see native_fastercap_matrix),
    of the numerical report if requested, which a run with a log only can't fall back from

    :param conductor_ids: the conductors of the solver input
    :param expected_input: the input file the report must name
    :param expected_version: the FasterCap version the report must name
    """
    if numerical_report is None:
        parsed = fastercap_parse_capacitance_matrix(str(log))
    else:
        from .numerical_report import read_numerical_report
        parsed = read_numerical_report(numerical_report, expected_input=expected_input,
                                       expected_version=expected_version)
    return native_fastercap_matrix(parsed, conductor_ids)


def collect_fastercap_matrix(log: Path, signals: List[str], ground: str, *,
                             numerical_report: Optional[Path] = None,
                             expected_input: Optional[str] = None,
                             expected_version: Optional[str] = None) -> Tuple[Matrix, Matrix]:
    """
    :return: the native matrix of the signals and the finite ground, exactly those,
             and the principal submatrix of the signals with the ground held at zero
    """
    if not signals or len(set(signals)) != len(signals) or ground in signals or not ground:
        raise FasterCapError('Measured conductors and ground must be distinct nonempty identities')
    native = collect_native_fastercap_matrix(log, {*signals, ground}, numerical_report=numerical_report,
                                             expected_input=expected_input, expected_version=expected_version)
    names = list(native.conductor_ids)
    measured = Matrix(unit=Matrix.FARAD, conductor_ids=signals,
                      conductor_selection=Matrix.GROUNDED_PRINCIPAL_SUBMATRIX,
                      grounded_conductor_ids=[ground], index_convention=Matrix.EXCITATION_ROWS)
    measured.boundary_conditions.CopyFrom(native.boundary_conditions)
    positions = [names.index(name) for name in signals]
    for i in positions:
        measured.rows.add(values=[native.rows[i].values[j] for j in positions])
    return native, measured
