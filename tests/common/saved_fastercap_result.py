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

"""Saved FasterCap extraction results of small matrices, from a fake FasterCap run, without KLayout.

The runs go through the FasterCap backend as kpex extract --fastercap runs it. Only the solver process
and, for matrices of given conductors, the export of the scene are substituted.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import io
import json
from pathlib import Path
import sys
import threading
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, TYPE_CHECKING, \
    Union
from unittest import mock

from kpex.common.artifacts import ProtobufEncoding, artifact_reference, sha256_file, write_message
from kpex.common.capacitance_transformation import aggregation
from kpex_protobuf.kpex.result.capacitance_matrix_pb2 import CapacitanceTransformation
from kpex_protobuf.kpex.result.pex_result_pb2 import ExtractionInputProvenance
from kpex_protobuf.kpex.result.solver_conductor_pb2 import ElectricalBody, SolverConductor
from kpex_protobuf.kpex.tech.tech_selection_pb2 import TechnologySelectionRecord
from tests.common.saved_pex_result import TECHNOLOGY_SHA256

if TYPE_CHECKING:
    from kpex.field_solver_extraction import FieldSolverSelection
    from kpex_protobuf.kpex.fastercap.calibration_pb2 import CalibrationControls
    from kpex_protobuf.kpex.result.pex_result_pb2 import PEXResult
    from kpex_protobuf.kpex.result.solver_execution_pb2 import SolverIdentity
    from kpex_protobuf.kpex.result.solver_run_pb2 import SolverRunCase, SolverRunCheckpoint

CELL_NAME = 'cell'
# That the FasterCap backend requires, which writes numerical reports
FASTERCAP_VERSION = '6.4.0'
# A FasterCap without numerical reports, whose matrix the backend collects from the console
CONSOLE_FASTERCAP_VERSION = '6.2.1'
# The run directory of kpex extract --fastercap, in the directory of its result
RUN_DIRECTORY = 'FasterCap_Run'
# The physical scene of the run, which the case is prepared from
SCENE_NAME = 'layout.pex25d.scene.pb'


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


@dataclass(frozen=True)
class FasterCapLayoutRun:
    selection: FieldSolverSelection
    root: Path
    case: SolverRunCase
    checkpoint: SolverRunCheckpoint
    launch: mock.Mock  # of the FasterCap process

    @property
    def log(self) -> Path:
        return self.root / self.case.log_path

    @property
    def report(self) -> Path:
        """Where the backend asks FasterCap for its numerical report"""
        return self.root / 'cases' / self.case.case_id / 'numerical-report.json'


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


def conductor_accounting(conductors: Sequence[SolverConductor]) -> mock.Mock:
    """The capacitance map of a scene of these conductors, whose netlist joins those of a body,
    for tests of the solver run rather than of the scene"""
    from kpex.pex25d.accounting import AccountingPart
    from kpex.pex25d.electrical import BodyKind, ElectricalBody as Body
    kinds = {ElectricalBody.NET: BodyKind.NET, ElectricalBody.FLOATING_BODY: BodyKind.FLOATING_BODY}
    by_id = {conductor.conductor_id: conductor for conductor in conductors}
    parts = {conductor.conductor_id: AccountingPart(Body(kinds[conductor.body.kind], conductor.body.name),
                                                    frozenset(conductor.accounting_regions),
                                                    conductor.layer or None, conductor.ground_plane)
             for conductor in conductors}
    return mock.Mock(parts=parts,
                     solver_conductors=mock.Mock(side_effect=lambda ids: [by_id[name] for name in ids]),
                     netlist_aggregation=mock.Mock(
                         side_effect=lambda ids, net_name=None: body_aggregation([by_id[name] for name in ids])))


def fastercap_identity(version: str = FASTERCAP_VERSION) -> SolverIdentity:
    """A FasterCap of this version as the backend identifies it, with this interpreter as an executable
    that exists, as a run verifies it and a saved result hashes it"""
    from kpex.common.solver_identity import host_solver_identity
    executable = Path(sys.executable).resolve()
    return host_solver_identity('fastercap', version, executable, sha256_file(executable))


@contextmanager
def identified_fastercap(version: str = FASTERCAP_VERSION) -> Iterator[SolverIdentity]:
    """The FasterCap backend identifies any executable as a FasterCap of this version, without running it"""
    identity = fastercap_identity(version)
    with mock.patch('kpex.fastercap.calibration_execution.solver_identity', return_value=identity):
        yield identity


def fastercap_selection(version: str = FASTERCAP_VERSION, controls: Optional[CalibrationControls] = None
                        ) -> FieldSolverSelection:
    """
    The FasterCap backend as kpex extract selects it, for a FasterCap of this version

    :param controls: as kpex extract --fastercap gives them, by default those of the backend,
                     as kpex extract --field-solver fastercap without --field-solver-options
    """
    from kpex.field_solver_extraction import select_fastercap, select_field_solver
    from kpex.plugin.field_solver_registry import FASTERCAP_BACKEND_NAME
    with identified_fastercap(version):
        if controls is None:
            return select_field_solver(FASTERCAP_BACKEND_NAME, sys.executable, None, 1)
        return select_fastercap(controls, sys.executable, 1)


def write_small_deck(directory: Path) -> List[Path]:
    """A small deck, as the exporter names its files: a saved result hashes their bytes. The list file first"""
    directory.mkdir(parents=True, exist_ok=True)
    list_file = directory / 'geometry.lst'
    panels = directory / 'geometry_1.geo'
    list_file.write_text(f'C {panels.name} 1.0 0 0 0\n', encoding='utf-8')
    panels.write_text('0 conductor panels\n', encoding='utf-8')
    return [list_file, panels]


@contextmanager
def small_deck_export(conductor_ids: Sequence[str], without_surface: Sequence[str] = ()) -> Iterator[mock.Mock]:
    """The FasterCap backend exports any scene as a small deck of these conductors, declaring those without surface"""
    def export(scene: Any, directory: Path, options: Any) -> Tuple[List[Path], List[str], List[str]]:
        return write_small_deck(directory), list(conductor_ids), list(without_surface)

    with mock.patch('kpex.fastercap.calibration_execution.export_inputs', side_effect=export) as exported:
        yield exported


def fastercap_console(labels: Sequence[str], rows: Sequence[Sequence[float]]) -> str:
    return (f'Capacitance matrix is:\nDimension {len(labels)} x {len(labels)}\n' +
            ''.join(f'{label} {" ".join(map(repr, row))}\n' for label, row in zip(labels, rows)))


def fastercap_report(labels: Sequence[str], rows: Sequence[Sequence[float]], version: str = FASTERCAP_VERSION
                     ) -> Dict[str, Any]:
    """The numerical report of a FasterCap of this version, whose input fastercap_process fills in"""
    from tests.common.fastercap_report import numerical_report
    report = numerical_report(list(labels), [list(row) for row in rows])
    report['build']['version'] = f'FasterCap version {version}'
    return report


def fastercap_child(arguments: Sequence[str], console: str, report: Union[None, str, Dict[str, Any]], *,
                    returncode: int = 0, missing_report: bool = False) -> mock.Mock:
    """
    The FasterCap process of a command: prints the console, writes the report that it requests

    :param report: as is, or the data of a numerical report of the input of the command, as FasterCap names it
    """
    paths = [Path(arg.removeprefix('--report=')) for arg in arguments if arg.startswith('--report=')]
    if missing_report:
        assert report is None and len(paths) == 1
    elif report is None:
        assert not paths
    else:
        path, = paths
        if isinstance(report, dict):
            report = json.dumps({**report, 'input_file': arguments[-1].strip('"')})
        with path.open('x', encoding='utf-8') as stream:
            stream.write(report)
    return mock.Mock(returncode=returncode, stdout=io.StringIO(console))


@contextmanager
def fastercap_process(console: str, report: Union[None, str, Dict[str, Any]], *, returncode: int = 0,
                      missing_report: bool = False) -> Iterator[mock.Mock]:
    """Only substitute the child (see fastercap_child). The runner must capture its actual stream and
    choose the report path."""
    def launch(arguments: List[str], **kwargs: Any) -> mock.Mock:
        return fastercap_child(arguments, console, report, returncode=returncode, missing_report=missing_report)

    with mock.patch('kpex.common.solver_runner.subprocess.Popen', side_effect=launch) as start:
        yield start


@contextmanager
def simulated_fastercap(version: str = FASTERCAP_VERSION) -> Iterator[mock.Mock]:
    """
    The FasterCap backend identifies any executable as a FasterCap of this version, whose process solves the
    deck that the backend exported: a Maxwell matrix of 3 fF on its diagonal and -1 fF elsewhere, in FasterCap's
    micrometre scale, from 123 panels. A real export, for tests of kpex extract --fastercap

    :return: the start of the FasterCap process
    """
    from kpex.fastercap import calibration_execution
    export = calibration_execution.export_inputs
    decks: List[List[str]] = []

    def exported(scene: Any, directory: Path, options: Any) -> Tuple[List[Path], List[str], List[str]]:
        paths, conductor_ids, without_surface = export(scene, directory, options)
        decks.append(conductor_ids)
        return paths, conductor_ids, without_surface

    def launch(arguments: List[str], **kwargs: Any) -> mock.Mock:
        labels = [f'g{index + 1}_{name}' for index, name in enumerate(decks[-1])]
        rows = [[3e-9 if i == j else -1e-9 for j in range(len(labels))] for i in range(len(labels))]
        console = fastercap_console(labels, rows) + 'Solve statistics:\nNumber of panels after refinement: 123\n'
        requested = any(argument.startswith('--report=') for argument in arguments)
        return fastercap_child(arguments, console, fastercap_report(labels, rows, version) if requested else None)

    with identified_fastercap(version), \
            mock.patch('kpex.fastercap.calibration_execution.export_inputs', side_effect=exported), \
            mock.patch('kpex.common.solver_runner.subprocess.Popen', side_effect=launch) as start:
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


def run_fastercap_layout(directory: Path, scene: Any, scene_accounting: Any, console: str,
                         report: Union[None, str, Dict[str, Any]], *, selection: Optional[FieldSolverSelection] = None,
                         returncode: int = 0) -> FasterCapLayoutRun:
    """
    Prepare and run the layout case of the scene in directory/FasterCap_Run, as kpex extract --fastercap does,
    with a FasterCap process that prints the console and writes the report, if the backend requests one

    :param scene_accounting: of the scene, whose parts the case must have
    :param selection: by default the FasterCap backend as kpex extract --fastercap selects it
    """
    from kpex.common.field_solver_run import execute_run_case
    from kpex.field_solver_extraction import prepare_layout_case

    selection = fastercap_selection() if selection is None else selection
    root = directory / RUN_DIRECTORY
    root.mkdir(parents=True)
    case = prepare_layout_case(selection, scene, root, scene_accounting)
    with fastercap_process(console, report, returncode=returncode) as launch:
        checkpoint = execute_run_case(case, selection.solver, root, selection.options, selection.backend,
                                      threading.Event())
    return FasterCapLayoutRun(selection, root, case, checkpoint, launch)


def fastercap_layout_result(run: FasterCapLayoutRun, directory: Path, scene_accounting: Any,
                            scene: Optional[Any] = None) -> PEXResult:
    """
    The saved result of a layout run, as kpex extract --fastercap collects it, of an extraction whose LVS
    wrote the LVS database into directory

    :param scene: that the run saves with its case, a placeholder if None
    """
    from kpex.field_solver_extraction import layout_extraction_result
    path = run.root / SCENE_NAME
    if scene is None:
        path.write_bytes(b'\x0a\x04cell')
    else:
        from kpex import pex25d
        pex25d.write(scene, str(path))
    return layout_extraction_result(run.selection, run.case, run.checkpoint, run.root, CELL_NAME, directory,
                                    path, scene_accounting, None, fastercap_extraction_inputs(directory))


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
    conductors = net_conductors(conductor_ids) if conductors is None else conductors
    labels = [f'g{index + 1}_{name}' for index, name in enumerate(conductor_ids)]
    version = FASTERCAP_VERSION if with_report else CONSOLE_FASTERCAP_VERSION
    accounting = conductor_accounting(conductors)
    with small_deck_export(conductor_ids):
        run = run_fastercap_layout(directory, mock.Mock(), accounting, fastercap_console(labels, rows),
                                   fastercap_report(labels, rows, version) if with_report else None,
                                   selection=fastercap_selection(version))
    result = fastercap_layout_result(run, directory, accounting)
    path = write_message(directory / f'{CELL_NAME}_FasterCap_Result{encoding.suffix}', result, encoding=encoding)
    inputs = [run.root / item.path for item in run.case.inputs]
    return SavedFasterCapResult(path=path, encoding=encoding, conductor_ids=list(conductor_ids),
                                scene=run.root / SCENE_NAME,
                                inputs=sorted(inputs, key=lambda item: item.suffix != '.lst'), log=run.log,
                                report=run.report if with_report else None,
                                lvs_database=directory / f'{CELL_NAME}.lvsdb.gz')
