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
from contextlib import contextmanager
from dataclasses import dataclass
import io
import json
from pathlib import Path
import sys
from typing import Any, Iterable, Iterator, List, Optional, Sequence
from unittest import mock

from kpex.common.artifacts import ProtobufEncoding, artifact_reference, write_message
from kpex.common.capacitance_transformation import aggregation
from kpex.common.pex_result import extraction_input_provenance
from kpex.common.solver_runner import SolverInputs, SolverRunResult
from kpex.fastercap.pex25d_exporter import FasterCapDeck
from kpex_protobuf.kpex.result.capacitance_matrix_pb2 import CapacitanceTransformation
from kpex_protobuf.kpex.result.pex_result_pb2 import ExtractionInputProvenance
from kpex_protobuf.kpex.result.solver_conductor_pb2 import ElectricalBody, SolverConductor
from kpex_protobuf.kpex.tech.tech_selection_pb2 import TechnologySelectionRecord
from tests.common.saved_pex_result import TECHNOLOGY_SHA256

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
    lvs_database: Path  # that the run's LVS wrote


def technology_selection() -> TechnologySelectionRecord:
    return TechnologySelectionRecord(technology_id='tech', resolved_technology_sha256=TECHNOLOGY_SHA256)


def fastercap_extraction_inputs(directory: Path) -> ExtractionInputProvenance:
    """The inputs of an extraction whose LVS wrote the LVS database into the result's directory"""
    lvs_database = directory / f'{CELL_NAME}.lvsdb.gz'
    lvs_database.write_bytes(b'LVS database')
    inputs = ExtractionInputProvenance(technology=technology_selection())
    inputs.lvs_database_artifact.CopyFrom(artifact_reference(lvs_database, directory))
    return inputs


def net_conductors(conductor_ids: Iterable[str]) -> List[SolverConductor]:
    """One conductor per net of these names, as a scene of nets without capacitance accounting has them"""
    return [SolverConductor(conductor_id=name, body=ElectricalBody(kind=ElectricalBody.NET, name=name))
            for name in conductor_ids]


def body_aggregation(conductors: Sequence[SolverConductor]) -> CapacitanceTransformation:
    """The aggregation of the conductors into their bodies, which leaves out no capacitance"""
    return aggregation([conductor.conductor_id for conductor in conductors],
                       [conductor.body.name for conductor in conductors],
                       lambda i: False, lambda i, j: False)


def net_aggregation(conductor_ids: Sequence[str]) -> CapacitanceTransformation:
    """The aggregation of the conductors of a scene of nets alone into their nets, each its own"""
    return body_aggregation(net_conductors(conductor_ids))


def net_scene_accounting() -> mock.Mock:
    """The capacitance map of a scene of nets alone, for tests of the solver run rather than of the netlist"""
    return mock.Mock(solver_conductors=mock.Mock(side_effect=net_conductors),
                     netlist_aggregation=mock.Mock(side_effect=lambda labels, net_name=None: net_aggregation(labels)))


def fastercap_extraction_args(output_dir: Path,
                              encoding: ProtobufEncoding = ProtobufEncoding.BINARY,
                              lvs_script: Optional[Path] = None) -> Namespace:
    """
    The arguments of run_fastercap_extraction, with an executable that exists, as the result hashes it,
    and the inputs of an extraction from a given LVS database (--lvsdb), as validation fingerprints them

    :param lvs_script: for the inputs of an extraction from a layout instead, whose LVS ran with the deck
                       of this script and wrote the LVS database into the output directory. Written here
    """
    from kpex.klayout.lvs_cache import lvs_input_fingerprint

    sources = output_dir / 'given'
    sources.mkdir(parents=True, exist_ok=True)
    if lvs_script is None:
        lvs_database = sources / f'{CELL_NAME}.lvsdb'
        lvs_database.write_bytes(b'LVS database')
        inputs = extraction_input_provenance(technology=technology_selection(), lvs_database_path=str(lvs_database))
        layout_path, schematic_path, lvsdb_path = None, None, str(lvs_database)
    else:
        layout, schematic = sources / f'{CELL_NAME}.gds', sources / f'{CELL_NAME}.spice'
        layout.write_bytes(b'layout')
        schematic.write_text('.subckt cell\n.ends\n', encoding='utf-8')
        lvs_script.parent.mkdir(parents=True, exist_ok=True)
        lvs_script.write_text('# LVS deck\n', encoding='utf-8')
        lvs_database = output_dir / f'{CELL_NAME}.lvsdb.gz'
        lvs_database.write_bytes(b'LVS database')
        inputs = extraction_input_provenance(technology=technology_selection(), layout_path=str(layout),
                                             schematic_path=str(schematic))
        inputs.lvs_database_artifact.CopyFrom(artifact_reference(lvs_database, output_dir.absolute()))
        inputs.lvs_inputs.CopyFrom(lvs_input_fingerprint(pdk='sky130A', klayout_version='0.30.14',
                                                         lvs_script_path=str(lvs_script), script_parameters={},
                                                         gds_path=str(layout), cell_name=CELL_NAME,
                                                         schematic_path=str(schematic)))
        layout_path, schematic_path, lvsdb_path = str(layout), str(schematic), None
    return Namespace(num_threads=1, output_dir_path=str(output_dir), effective_cell_name=CELL_NAME,
                     fastercap_exe_path=sys.executable, fastercap_tolerance=0.05, fastercap_d_coeff=0.5,
                     fastercap_ooc_condition=0, fastercap_auto_preconditioner=True,
                     fastercap_galerkin_scheme=False, fastercap_jacobi_preconditioner=False,
                     pex_result_format=encoding, layout_path=layout_path, schematic_path=schematic_path,
                     lvsdb_path=lvsdb_path, extraction_inputs=inputs)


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


def fastercap_console(labels: Sequence[str], rows: Sequence[Sequence[float]]) -> str:
    return (f'Capacitance matrix is:\nDimension {len(labels)} x {len(labels)}\n' +
            ''.join(f'{label} {" ".join(map(repr, row))}\n' for label, row in zip(labels, rows)))


@contextmanager
def fastercap_process(console: str, report: Optional[str], *, returncode: int = 0,
                      missing_report: bool = False) -> Iterator[mock.Mock]:
    """Only substitute the child. The runner must capture its actual stream and choose the report path."""
    def launch(arguments: List[str], **kwargs: Any) -> mock.Mock:
        paths = [Path(arg.removeprefix('--report=')) for arg in arguments if arg.startswith('--report=')]
        if missing_report:
            assert report is None and len(paths) == 1
        elif report is None:
            assert not paths
        else:
            path, = paths
            with path.open('x', encoding='utf-8') as stream:
                stream.write(report)
        return mock.Mock(returncode=returncode, stdout=io.StringIO(console))

    with mock.patch('kpex.common.solver_runner.subprocess.Popen', side_effect=launch) as start:
        yield start


@contextmanager
def transient_solver_read(path: Path, original: bytes, changed: bytes) -> Iterator[List[Path]]:
    """Only the parser sees the substitution. File digests before and after see the original."""
    real_open = open
    reads = []

    def open_source(file: Any, *args: Any, **kwargs: Any) -> Any:
        stream = real_open(file, *args, **kwargs)
        if str(file) != str(path) or not stream.readable():
            return stream
        read = stream.read

        def transient_read(*sizes: int) -> Any:
            reads.append(path)
            with real_open(path, 'wb') as writer:
                writer.write(changed)
            try:
                return read(*sizes)
            finally:
                with real_open(path, 'wb') as writer:
                    writer.write(original)

        stream.read = transient_read
        return stream

    with mock.patch('builtins.open', open_source), mock.patch('io.open', open_source):
        yield reads


def write_fastercap_outputs(log: Path, report: Optional[Path], list_file: str,
                            labels: Sequence[str], rows: Sequence[Sequence[float]]):
    """
    What FasterCap writes for the matrix of rows, in its micrometre scale: the console log,
    and the numerical report if requested
    """
    from tests.common.fastercap_report import numerical_report
    log.write_text(fastercap_console(labels, rows), encoding='utf-8')
    if report is not None:
        report.write_text(json.dumps(numerical_report(list(labels), [list(row) for row in rows],
                                                      input_file=list_file)), encoding='utf-8')


def save_fastercap_result(directory: Path, rows: Sequence[Sequence[float]], *,
                          conductor_ids: Sequence[str] = ('A', 'B'),
                          conductors: Optional[Sequence[SolverConductor]] = None,
                          with_report: bool = True,
                          encoding: ProtobufEncoding = ProtobufEncoding.BINARY) -> SavedFasterCapResult:
    """
    :param rows: FasterCap's matrix in its micrometre scale, excitation rows in the order of conductor_ids
    :param conductors: what the conductors are, in the order of conductor_ids, by default nets of their names;
                       the netlist joins those of a body
    :param with_report: else the matrix is collected from the log, as of a FasterCap without numerical reports
    :param encoding: of the result, which extraction writes as binary protobuf by default
    """
    from packaging.version import Version
    from kpex.fastercap.extraction_result import fastercap_extraction_result, fastercap_solver_identity
    from kpex.fastercap.result_collection import _FasterCapSources, collect_native_fastercap_matrix

    conductors = net_conductors(conductor_ids) if conductors is None else conductors

    files = write_fastercap_deck(directory / 'FasterCap_Input_Files')
    scene, list_file = files.scene, files.inputs[0]
    log = directory / f'{CELL_NAME}_FasterCap_Output.txt'
    report = directory / f'{CELL_NAME}_FasterCap_Report.json' if with_report else None
    labels = [f'g{index + 1}_{name}' for index, name in enumerate(conductor_ids)]
    write_fastercap_outputs(log, report, str(list_file), labels, rows)
    matrix = collect_native_fastercap_matrix(log, conductor_ids, numerical_report=report,
                                             expected_input=str(list_file), expected_version=FASTERCAP_VERSION)
    invocation, solver = fastercap_solver_identity(sys.executable, Version(FASTERCAP_VERSION) if report else None)
    arguments = ('FasterCap', f'--report={report}', str(list_file)) if report else ('FasterCap', str(list_file))
    result = fastercap_extraction_result(
        cell_name=CELL_NAME, scene=artifact_reference(scene, directory),
        sources=_FasterCapSources(artifact_reference(log, directory),
                                  artifact_reference(report, directory) if report else None),
        inputs=SolverInputs(directory, solver, tuple(artifact_reference(path, directory) for path in files.inputs),
                            invocation),
        run=SolverRunResult(arguments, 0, 0.25),
        controlled_environment={'OMP_NUM_THREADS': '1'}, native_matrix=matrix, conductors=conductors,
        netlist_aggregation=body_aggregation(conductors), extraction_inputs=fastercap_extraction_inputs(directory))
    path = write_message(directory / f'{CELL_NAME}_FasterCap_Result{encoding.suffix}', result, encoding=encoding)
    return SavedFasterCapResult(path=path, encoding=encoding, conductor_ids=list(conductor_ids), scene=scene,
                                inputs=files.inputs, log=log, report=report,
                                lvs_database=directory / f'{CELL_NAME}.lvsdb.gz')
