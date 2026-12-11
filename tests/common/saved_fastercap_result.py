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

"""Saved FasterCap extraction results of small matrices, from a fake run, without FasterCap or KLayout."""

from __future__ import annotations

from argparse import Namespace
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Callable, List, Optional, Sequence

from kpex.common.artifacts import ProtobufEncoding, read_message, write_message
from kpex.fastercap.pex25d_exporter import FasterCapDeck
from kpex_protobuf.kpex.result.pex_result_pb2 import PEXResult

CELL_NAME = 'cell'
FASTERCAP_VERSION = '6.3.0'  # as tests.common.fastercap_report.numerical_report names it


@dataclass(frozen=True)
class FasterCapDeckFiles:
    scene: Path
    inputs: List[Path]  # the list file first

    def deck(self, conductor_ids: Sequence[str]) -> FasterCapDeck:
        return FasterCapDeck(paths=[str(path) for path in self.inputs], conductor_ids=list(conductor_ids))


@dataclass(frozen=True)
class SavedFasterCapResult:
    path: Path
    encoding: ProtobufEncoding
    conductor_ids: List[str]
    scene: Path
    inputs: List[Path]  # the list file first
    log: Path
    report: Optional[Path]


def fastercap_extraction_args(output_dir: Path,
                              encoding: ProtobufEncoding = ProtobufEncoding.BINARY) -> Namespace:
    """The arguments of run_fastercap_extraction, with an executable that exists, as the result hashes it"""
    return Namespace(num_threads=1, output_dir_path=str(output_dir), effective_cell_name=CELL_NAME,
                     fastercap_exe_path=sys.executable, fastercap_tolerance=0.05, fastercap_d_coeff=0.5,
                     fastercap_ooc_condition=0, fastercap_auto_preconditioner=True,
                     fastercap_galerkin_scheme=False, fastercap_jacobi_preconditioner=False,
                     pex_result_format=encoding)


def write_fastercap_deck(directory: Path) -> FasterCapDeckFiles:
    """A small deck as the exporter names it, and its scene: a saved result hashes their bytes"""
    directory.mkdir(parents=True)
    list_file = directory / 'FasterCap_Input.lst'
    geometry = directory / 'FasterCap_Input_1.txt'
    scene = directory / 'FasterCap_Input.pex25d.scene.pb'
    list_file.write_text(f'C {geometry.name} 1.0 0 0 0\n', encoding='utf-8')
    geometry.write_text('0 conductor panels\n', encoding='utf-8')
    scene.write_bytes(b'\x0a\x04cell')
    return FasterCapDeckFiles(scene=scene, inputs=[list_file, geometry])


def write_fastercap_outputs(log: Path, report: Optional[Path], list_file: str,
                            labels: Sequence[str], rows: Sequence[Sequence[float]]):
    """
    What FasterCap writes for the matrix of rows, in its micrometre scale: the console log,
    and the numerical report if requested
    """
    from tests.common.fastercap_report import numerical_report
    log.write_text(f'Capacitance matrix is:\nDimension {len(labels)} x {len(labels)}\n' +
                   ''.join(f'{label} {" ".join(map(repr, row))}\n' for label, row in zip(labels, rows)),
                   encoding='utf-8')
    if report is not None:
        report.write_text(json.dumps(numerical_report(list(labels), [list(row) for row in rows],
                                                      input_file=list_file)), encoding='utf-8')


def save_fastercap_result(directory: Path, rows: Sequence[Sequence[float]], *,
                          conductor_ids: Sequence[str] = ('A', 'B'),
                          with_report: bool = True,
                          encoding: ProtobufEncoding = ProtobufEncoding.BINARY) -> SavedFasterCapResult:
    """
    :param rows: FasterCap's matrix in its micrometre scale, excitation rows in the order of conductor_ids
    :param with_report: else the matrix is collected from the log, as of a FasterCap without numerical reports
    :param encoding: of the result, which extraction writes as binary protobuf by default
    """
    from packaging.version import Version
    from kpex.fastercap.extraction_result import fastercap_extraction_result, fastercap_solver_identity
    from kpex.fastercap.fastercap_runner import FasterCapRunResult
    from kpex.fastercap.result_collection import collect_native_fastercap_matrix

    files = write_fastercap_deck(directory / 'FasterCap_Input_Files')
    scene, (list_file, geometry) = files.scene, files.inputs
    log = directory / f'{CELL_NAME}_FasterCap_Output.txt'
    report = directory / f'{CELL_NAME}_FasterCap_Report.json' if with_report else None
    labels = [f'g{index + 1}_{name}' for index, name in enumerate(conductor_ids)]
    write_fastercap_outputs(log, report, str(list_file), labels, rows)
    matrix = collect_native_fastercap_matrix(log, conductor_ids, numerical_report=report,
                                             expected_input=str(list_file), expected_version=FASTERCAP_VERSION)
    result = fastercap_extraction_result(
        cell_name=CELL_NAME, root=directory, scene=scene, inputs=[list_file, geometry], log=log, report=report,
        run=FasterCapRunResult(('FasterCap', str(list_file)), 0, 0.25, str(report) if report else None),
        solver=fastercap_solver_identity(sys.executable, Version(FASTERCAP_VERSION)),
        controlled_environment={'OMP_NUM_THREADS': '1'}, native_matrix=matrix)
    path = write_message(directory / f'{CELL_NAME}_FasterCap_Result{encoding.suffix}', result, encoding=encoding)
    return SavedFasterCapResult(path=path, encoding=encoding, conductor_ids=list(conductor_ids), scene=scene,
                                inputs=[list_file, geometry], log=log, report=report)


def rewrite_result(saved: SavedFasterCapResult, change: Callable[[PEXResult], None]):
    """Changes the saved result itself, not the artifacts it references"""
    result = read_message(saved.path, PEXResult(), max_bytes=1 << 30, encoding=saved.encoding)
    change(result)
    write_message(saved.path, result, replace=True, encoding=saved.encoding)
