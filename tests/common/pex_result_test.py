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

"""The saved extraction result: what the reader accepts and rejects, without solver or KLayout."""

import math
from pathlib import Path
import re
import shutil
import struct
import sys
from typing import Callable, List, Optional, Sequence, Tuple
from unittest import mock

import allure
import pytest

from kpex.common.artifacts import ArtifactError, ProtobufEncoding, sha256_file
from kpex.common.capacitance_transformation import aggregation, transformed_capacitance_matrix
from kpex.common.pex_result import read_pex_result, write_pex_result
from kpex_protobuf.kpex.result.capacitance_matrix_pb2 import (
    CapacitanceDerivation as Derivation, CapacitanceTransformation as Transformation,
    ElectrostaticBoundaryConditions as Boundary, MaxwellCapacitanceMatrix as Matrix,
)
from kpex_protobuf.kpex.klayout.lvs_input_fingerprint_pb2 import FileFingerprint
from kpex_protobuf.kpex.result.pex_result_pb2 import FieldSolverCapacitanceResult, PEXResult
from kpex_protobuf.kpex.result.solver_conductor_pb2 import ElectricalBody, SolverConductor
from kpex_protobuf.kpex.result.solver_execution_pb2 import SolverArtifactRole, SolverExecution
from tests.common.lvs_inputs import lvs_inputs
from tests.common.numeric_assertions import approx
from tests.common.protobuf_binary import unknown_varint_field
from tests.common.saved_fastercap_result import SavedFasterCapResult, save_fastercap_result
from tests.common.saved_pex_result import rewrite_result

pytestmark = allure.parent_suite('Unit Tests')

# FasterCap's micrometre scale; asymmetric and negative mutual terms are evidence, never repaired
ROWS = [[3.0e-9, -1.2345678901234567e-9], [-1.25e-9, 2.5e-9]]
MAX = sys.float_info.max


@pytest.fixture
def saved(tmp_path: Path) -> SavedFasterCapResult:
    return save_fastercap_result(tmp_path / 'run', ROWS)


def capacitance(result: PEXResult):
    return result.top_cell_extraction_result.c_result.field_solver_result


def bits(values: List[float]) -> List[bytes]:
    return [struct.pack('<d', value) for value in values]


@pytest.mark.parametrize('encoding', list(ProtobufEncoding))
def test_saved_result_reads_back_unchanged(tmp_path: Path, encoding: ProtobufEncoding):
    saved = save_fastercap_result(tmp_path / 'run', ROWS, encoding=encoding)
    result = read_pex_result(saved.path, conductor_ids=['B', 'A'])
    matrix = capacitance(result).native_matrix
    assert list(matrix.conductor_ids) == ['A', 'B']
    assert [list(row.values) for row in matrix.rows] == [[value / 1e6 for value in row] for row in ROWS]
    assert matrix.rows[0].values[1] != matrix.rows[1].values[0]


@pytest.mark.parametrize('encoding', list(ProtobufEncoding))
def test_extreme_values_round_trip_bit_exactly(tmp_path: Path, encoding: ProtobufEncoding):
    # Neither encoding may round or flush the smallest subnormal, the largest finite
    # double or a negative zero: the result keeps the native evidence exactly.
    # The reader recomputes the netlist matrix from them, and compares it exactly
    saved = save_fastercap_result(tmp_path / 'run', ROWS, encoding=encoding)
    values = [[5e-324, -1.7976931348623157e308], [-0.0, math.nextafter(1e-15, 1.0)]]

    def change(result: PEXResult):
        field = capacitance(result)
        for row, new in zip(field.native_matrix.rows, values):
            row.values[:] = new
        _retransformed(field)
    rewrite_result(saved.path, change)
    matrix = capacitance(read_pex_result(saved.path)).native_matrix
    assert [bits(list(row.values)) for row in matrix.rows] == [bits(row) for row in values]


def test_result_of_console_log_reads_back_with_log_as_only_source(tmp_path: Path):
    saved = save_fastercap_result(tmp_path / 'run', ROWS, with_report=False)
    result = capacitance(read_pex_result(saved.path))
    assert [item.path for item in result.source_artifacts] == [saved.log.relative_to(saved.path.parent).as_posix()]
    assert not result.outputs


@pytest.mark.parametrize('version,accepted', [(0, False), (1, True), (2, False)])
def test_only_schema_version_1_is_read(saved: SavedFasterCapResult, version: int, accepted: bool):
    rewrite_result(saved.path, lambda result: setattr(result, 'schema_version', version))
    if accepted:
        read_pex_result(saved.path)
    else:
        with pytest.raises(ArtifactError, match=f'unsupported schema version {version}, supported: 1'):
            read_pex_result(saved.path)


def test_single_conductor_is_a_matrix(tmp_path: Path):
    saved = save_fastercap_result(tmp_path / 'run', [[4e-9]], conductor_ids=['A'])
    assert list(capacitance(read_pex_result(saved.path, conductor_ids=['A'])).native_matrix.conductor_ids) == ['A']


def _empty(matrix: Matrix):
    del matrix.conductor_ids[:], matrix.native_labels[:], matrix.rows[:]


def _row_length(delta: int) -> Callable[[Matrix], None]:
    def change(matrix: Matrix):
        values = list(matrix.rows[0].values)
        matrix.rows[0].values[:] = values[:delta] if delta < 0 else values + [0.0] * delta
    return change


def _value(value: float) -> Callable[[Matrix], None]:
    def change(matrix: Matrix):
        matrix.rows[1].values[0] = value
    return change


def _grounded(matrix: Matrix):
    matrix.conductor_selection = Matrix.GROUNDED_PRINCIPAL_SUBMATRIX
    matrix.grounded_conductor_ids.append('ground')


@pytest.mark.parametrize('change,message', [
    (_empty, 'finite square'),
    (_row_length(-1), 'finite square'),
    (_row_length(1), 'finite square'),
    (_value(math.nan), 'finite square'),
    (_value(math.inf), 'finite square'),
    (_value(-math.inf), 'finite square'),
    (lambda matrix: setattr(matrix, 'unit', Matrix.UNIT_UNSPECIFIED), 'finite square'),
    (lambda matrix: setattr(matrix, 'index_convention', Matrix.INDEX_CONVENTION_UNSPECIFIED), 'index convention'),
    (lambda matrix: setattr(matrix.boundary_conditions, 'outer_boundary', Boundary.OUTER_BOUNDARY_UNSPECIFIED),
     'outer boundary'),
    (lambda matrix: matrix.conductor_ids.__setitem__(1, 'A'), 'finite square'),
    (lambda matrix: matrix.conductor_ids.__setitem__(1, ''), 'finite square'),
    (_grounded, 'all conductors of the solver input'),
    (lambda matrix: setattr(matrix, 'reference_potential_v', 1.0), 'reference potential'),
    (lambda matrix: matrix.native_labels.pop(), 'one native label per conductor'),
])
def test_invalid_native_matrix_is_rejected(saved: SavedFasterCapResult, change: Callable[[Matrix], None], message: str):
    rewrite_result(saved.path, lambda result: change(capacitance(result).native_matrix))
    with pytest.raises(ArtifactError, match=f"Invalid extraction result '.*': .*{message}"):
        read_pex_result(saved.path)


@pytest.mark.parametrize('expected,message', [
    (['A'], r"missing \[\], unexpected \['B'\]"),
    (['A', 'B', 'C'], r"missing \['C'\], unexpected \[\]"),
])
def test_conductors_must_be_exactly_those_of_the_solver_input(saved: SavedFasterCapResult,
                                                             expected: List[str], message: str):
    with pytest.raises(ArtifactError, match=message):
        read_pex_result(saved.path, conductor_ids=expected)


NET, FLOATING_BODY = ElectricalBody.NET, ElectricalBody.FLOATING_BODY


def _conductor(conductor_id: str, kind: int, name: str, regions: Sequence[str] = (), layer: str = '',
               ground_plane: bool = False) -> SolverConductor:
    return SolverConductor(conductor_id=conductor_id, body=ElectricalBody(kind=kind, name=name),
                           accounting_regions=regions, layer=layer, ground_plane=ground_plane)


def _mapped(*conductors: SolverConductor) -> Callable[[PEXResult], None]:
    def change(result: PEXResult):
        del capacitance(result).conductors[:]
        capacitance(result).conductors.extend(conductors)
    return change


def _retransformed(field: FieldSolverCapacitanceResult):
    """Recomputes the netlist matrix of the field-solver result from its native matrix and transformations"""
    netlist = field.netlist_matrix
    netlist.CopyFrom(transformed_capacitance_matrix(field.native_matrix, netlist.transformations))


def _aggregated(nets: Sequence[str], omitted_reference_conductor_ids: Sequence[str] = (),
                omitted_couplings: Sequence[Tuple[str, str]] = ()) -> Callable[[PEXResult], None]:
    """The aggregation of the conductors of the native matrix into these nets, with its exact values"""
    def change(result: PEXResult):
        field = capacitance(result)
        ids = list(field.native_matrix.conductor_ids)
        field.netlist_matrix.transformations[1].CopyFrom(aggregation(
            ids, nets, lambda i: ids[i] in omitted_reference_conductor_ids,
            lambda i, j: (ids[i], ids[j]) in omitted_couplings))
        _retransformed(field)
    return change


# Each axis of the matrix must be one distinct part of a net or floating body: else a consumer could
# not tell which net a charge is on, or would count one part twice. Display names alone don't identify.
@pytest.mark.parametrize('change,message', [
    (lambda result: capacitance(result).ClearField('conductors'), 'conductor map needs the conductors'),
    (_mapped(_conductor('A', NET, 'A')), 'conductor map needs the conductors'),
    (_mapped(_conductor('A', NET, 'A'), _conductor('B', NET, 'B'), _conductor('C', NET, 'C')),
     'conductor map needs the conductors'),
    (_mapped(_conductor('B', NET, 'B'), _conductor('A', NET, 'A')), 'in its order'),
    (_mapped(_conductor('A', ElectricalBody.KIND_UNSPECIFIED, 'A'), _conductor('B', NET, 'B')),
     "'A' has unsupported body kind 0, supported: NET, FLOATING_BODY"),
    (_mapped(_conductor('A', NET, 'A'), _conductor('B', max(ElectricalBody.Kind.values()) + 1, 'B')),
     "'B' has unsupported body kind 3"),
    (_mapped(_conductor('A', NET, 'A'), _conductor('B', FLOATING_BODY, '')),
     "the FLOATING_BODY of the conductor 'B' has no name"),
    (_mapped(_conductor('A', NET, 'N'), _conductor('B', NET, 'N', ['r', 'r'])), 'repeated accounting region'),
    (_mapped(_conductor('A', NET, 'N'), _conductor('B', NET, 'N', [''])), 'empty or repeated accounting region'),
    (_mapped(_conductor('A', NET, 'N'), _conductor('B', NET, 'N', layer='met1')), 'a layer, but no accounting'),
    (_mapped(_conductor('A', NET, 'N'), _conductor('B', FLOATING_BODY, 'F', ground_plane=True)),
     "ground plane 'B' is a FLOATING_BODY"),
    (_mapped(_conductor('A', NET, 'N'), _conductor('B', NET, 'N', ['r'], ground_plane=True)),
     "ground plane 'B' is in accounting regions"),
    (_mapped(_conductor('A', NET, 'N', ground_plane=True), _conductor('B', NET, 'M', ground_plane=True)),
     r"\['A', 'B'\] are all the ground plane"),
    (_mapped(_conductor('A', NET, 'N'), _conductor('B', NET, 'N')), "'A' and 'B' are the same part of the NET 'N'"),
    # Regions are a set: their order names no other part
    (_mapped(_conductor('A', NET, 'N', ['r', 's']), _conductor('B', NET, 'N', ['s', 'r'])), 'the same part'),
    (_mapped(_conductor('A', FLOATING_BODY, 'F'), _conductor('B', FLOATING_BODY, 'F')), 'the same part'),
])
def test_invalid_conductor_map_is_rejected(saved: SavedFasterCapResult, change: Callable[[PEXResult], None],
                                           message: str):
    rewrite_result(saved.path, change)
    with pytest.raises(ArtifactError, match=f"Invalid extraction result '.*': .*{message}"):
        read_pex_result(saved.path)


# A part declared without surface has no axis of the matrix, which has a charge row of each conductor:
# one in both, or one named twice or not at all, would contradict which parts carry charge.
@pytest.mark.parametrize('without_surface,message', [
    ([], None),
    (['X'], None),
    (['A'], r"the conductors without surface \['A'\] are conductors of the native matrix"),
    ([''], 'a conductor without surface has an empty or repeated name'),
    (['X', 'X'], 'a conductor without surface has an empty or repeated name'),
])
def test_conductors_without_surface_are_none_of_the_matrix(saved: SavedFasterCapResult,
                                                           without_surface: List[str], message: Optional[str]):
    rewrite_result(saved.path, lambda result: capacitance(result).conductor_ids_without_surface.extend(without_surface))
    if message:
        with pytest.raises(ArtifactError, match=f"Invalid extraction result '.*': .*{message}"):
            read_pex_result(saved.path)
    else:
        assert list(capacitance(read_pex_result(saved.path)).conductor_ids_without_surface) == without_surface


@pytest.mark.parametrize('conductors,nets', [
    # a floating body named like a net is a body apart, as a scene names floating metal after its location,
    # in a net of its own or in another, as one in a device that a model accounts for is in the substrate
    ((_conductor('A', NET, 'N'), _conductor('B', FLOATING_BODY, 'N')), ['N', 'FLOATING:N']),
    ((_conductor('A', NET, 'N'), _conductor('B', FLOATING_BODY, 'N')), ['N', 'N']),
    # parts of one net that accounting separates: by region, by layer within it, or the ground plane
    ((_conductor('A', NET, 'N'), _conductor('B', NET, 'N', ['r'])), ['N', 'N']),
    ((_conductor('A', NET, 'N', ['r'], 'met1'), _conductor('B', NET, 'N', ['r'], 'met2')), ['N', 'N']),
    ((_conductor('A', NET, 'N'), _conductor('B', NET, 'N', ground_plane=True)), ['N', 'N']),
])
def test_distinct_parts_of_bodies_are_accepted(saved: SavedFasterCapResult, conductors: Sequence[SolverConductor],
                                               nets: List[str]):
    def change(result: PEXResult):
        _mapped(*conductors)(result)
        _aggregated(nets)(result)
    rewrite_result(saved.path, change)
    result = capacitance(read_pex_result(saved.path))
    assert list(result.conductors) == list(conductors)
    assert list(result.netlist_matrix.matrix.conductor_ids) == list(dict.fromkeys(nets))


def _transformations(*kinds: int) -> Callable[[PEXResult], None]:
    def change(result: PEXResult):
        netlist = capacitance(result).netlist_matrix
        aggregated = Transformation()
        aggregated.CopyFrom(netlist.transformations[1])
        del netlist.transformations[:]
        for kind in kinds:
            netlist.transformations.append(aggregated if kind == Transformation.AGGREGATION
                                           else Transformation(kind=kind))
    return change


def _netlist_matrix(change: Callable[[Matrix], None]) -> Callable[[PEXResult], None]:
    return lambda result: change(capacitance(result).netlist_matrix.matrix)


def _swapped_nets(matrix: Matrix):
    # the same capacitances, in another order than of the first conductors of the nets
    matrix.conductor_ids[:] = list(reversed(matrix.conductor_ids))
    rows = [list(reversed(row.values)) for row in reversed(matrix.rows)]
    for row, values in zip(matrix.rows, rows):
        row.values[:] = values


def _record(change: Callable[[Transformation.Aggregation], None]) -> Callable[[PEXResult], None]:
    return lambda result: change(capacitance(result).netlist_matrix.transformations[1].aggregation)


def _parts_of_one_net(result: PEXResult):
    _mapped(_conductor('A', NET, 'N'), _conductor('B', NET, 'N', ['r']))(result)


SYMMETRIZATION, AGGREGATION = Transformation.SYMMETRIZATION, Transformation.AGGREGATION


# The netlist is written from the saved netlist matrix: a consumer must get exactly the values that the
# transformations give from the native matrix, and could not tell an edited or stale one otherwise
@pytest.mark.parametrize('change,message', [
    (lambda result: capacitance(result).ClearField('netlist_matrix'), 'the netlist matrix is missing'),
    (_transformations(), r"needs the transformations \['SYMMETRIZATION', 'AGGREGATION'\], not \[\]"),
    # the aggregation of a symmetric matrix: in the other order, it would drop one direction of each coupling
    (_transformations(AGGREGATION, SYMMETRIZATION), r"not \['AGGREGATION', 'SYMMETRIZATION'\]"),
    (_transformations(AGGREGATION), r"not \['AGGREGATION'\]"),
    (_transformations(SYMMETRIZATION, AGGREGATION, SYMMETRIZATION), 'needs the transformations'),
    (_transformations(7, AGGREGATION), r"not \['7', 'AGGREGATION'\]"),
    (_record(lambda record: record.group_ids.pop()), 'needs a group for each of the 2 conductors, it has 1'),
    (_record(lambda record: record.omitted_reference_conductor_ids.append('C')),
     "a capacitance of 'C', which the matrix lacks"),
    # recorded, but not in the values: the matrix keeps the capacitance of B to the reference
    (_record(lambda record: record.omitted_reference_conductor_ids.append('B')), 'differs from what its'),
    (_record(lambda record: record.omitted_couplings.add(conductor_id_a='A', conductor_id_b='B')),
     'differs from what its'),
    (_netlist_matrix(lambda matrix: matrix.rows[0].values.__setitem__(
        1, math.nextafter(matrix.rows[0].values[1], 0.0))), 'differs from what its'),
    # symmetric, but not the values of the native matrix
    (_netlist_matrix(lambda matrix: [row.values.__setitem__(index, row.values[index] * 2)
                                     for row, index in zip(matrix.rows, (1, 0))]), 'differs from what its'),
    (_netlist_matrix(_swapped_nets), 'differs from what its'),
    (_netlist_matrix(lambda matrix: matrix.native_labels.extend(['g1_A', 'g1_B'])), 'differs from what its'),
    (_netlist_matrix(lambda matrix: setattr(matrix, 'index_convention', Matrix.EXCITATION_ROWS)),
     'differs from what its'),
    # the parts of a net are at its potential, as the netlist has it
    (_parts_of_one_net, "puts parts of the NET 'N' into the nets 'A' and 'B'"),
])
def test_invalid_netlist_matrix_is_rejected(saved: SavedFasterCapResult, change: Callable[[PEXResult], None],
                                            message: str):
    rewrite_result(saved.path, change)
    with pytest.raises(ArtifactError, match=f"Invalid extraction result '.*': .*{message}"):
        read_pex_result(saved.path)


def test_netlist_matrix_without_what_accounting_leaves_out_is_accepted(saved: SavedFasterCapResult):
    # As exclusions leave out a coupling and a capacitance to the reference that a device model has
    rewrite_result(saved.path, _aggregated(['A', 'B'], ['B'], [('A', 'B')]))
    netlist = capacitance(read_pex_result(saved.path)).netlist_matrix
    record = netlist.transformations[1].aggregation
    assert list(record.omitted_reference_conductor_ids) == ['B']
    assert [(pair.conductor_id_a, pair.conductor_id_b) for pair in record.omitted_couplings] == [('A', 'B')]
    rows = [list(row.values) for row in netlist.matrix.rows]
    assert rows[0][1] == rows[1][0] == 0.0
    assert rows[1][1] == 0.0


def _native_rows(rows: List[List[float]]) -> Callable[[PEXResult], None]:
    def change(result: PEXResult):
        for row, values in zip(capacitance(result).native_matrix.rows, rows):
            row.values[:] = values
    return change


def _beyond_the_largest_double(result: PEXResult):
    """Two parts of the net N whose capacitances to the reference add up beyond the largest double"""
    _native_rows([[1.3e308, 0.0], [0.0, 1.3e308]])(result)
    _parts_of_one_net(result)
    netlist = capacitance(result).netlist_matrix
    netlist.transformations[1].CopyFrom(aggregation(['A', 'B'], ['N', 'N'], lambda i: False, lambda i, j: False))
    netlist.matrix.conductor_ids[:] = ['N']
    del netlist.matrix.rows[:]
    netlist.matrix.rows.add(values=[math.inf])


# A recomputation overflows as the saved values did, so only their finiteness tells that a netlist would
# get an infinite capacitance. The largest double itself, and a mean whose sum overflows, are representable.
@pytest.mark.parametrize('encoding', list(ProtobufEncoding))
def test_netlist_matrix_beyond_the_largest_double_is_rejected(tmp_path: Path, encoding: ProtobufEncoding):
    saved = save_fastercap_result(tmp_path / 'run', ROWS, encoding=encoding)
    rewrite_result(saved.path, _beyond_the_largest_double)
    with pytest.raises(ArtifactError, match="Invalid extraction result '.*': .*the transformations give the "
                                            "coefficient inf of 'N' and 'N', beyond the range of a double"):
        read_pex_result(saved.path)


@pytest.mark.parametrize('encoding', list(ProtobufEncoding))
@pytest.mark.parametrize('rows,parts_of_one_net,expected', [
    # the capacitances of the parts of one net to the reference add up to the largest double
    ([[MAX / 2, 0.0], [0.0, MAX / 2]], True, [[MAX]]),
    # the sum of the mutual coefficients overflows, their mean does not
    ([[1.3e308, -1e308], [-1e308, 1.3e308]], False, [[approx(1.3e308), -1e308], [-1e308, approx(1.3e308)]]),
])
def test_netlist_matrix_up_to_the_largest_double_reads_back(tmp_path: Path, encoding: ProtobufEncoding,
                                                           rows: List[List[float]], parts_of_one_net: bool,
                                                           expected: List[List[float]]):
    saved = save_fastercap_result(tmp_path / 'run', ROWS, encoding=encoding)

    def change(result: PEXResult):
        _native_rows(rows)(result)
        if parts_of_one_net:
            _parts_of_one_net(result)
        _aggregated(['N', 'N'] if parts_of_one_net else ['A', 'B'])(result)
    rewrite_result(saved.path, change)
    netlist = capacitance(read_pex_result(saved.path)).netlist_matrix.matrix
    assert [list(row.values) for row in netlist.rows] == expected


def _source_is_input(result: PEXResult):
    capacitance(result).source_artifacts[0].CopyFrom(capacitance(result).inputs[0])


def _failed(result: PEXResult):
    capacitance(result).execution.status = SolverExecution.FAILED


@pytest.mark.parametrize('change,message', [
    (lambda result: setattr(result.top_cell_extraction_result, 'cell_name', ''), 'cell name is empty'),
    (lambda result: result.top_cell_extraction_result.c_result.ClearField('field_solver_result'),
     'neither a field-solver capacitance result nor a 2.5D extraction'),
    (lambda result: result.inputs.pex_input.SetInParent(), 'a PEX input requires a 2.5D extraction'),
    (lambda result: setattr(capacitance(result).solver, 'name', ''), 'solver has no name'),
    (_failed, 'did not succeed'),
    (lambda result: capacitance(result).execution.ClearField('return_code'), 'did not succeed'),
    (lambda result: setattr(capacitance(result).execution, 'return_code', 1), 'did not succeed'),
    (lambda result: setattr(capacitance(result), 'derivation', Derivation.DERIVATION_UNSPECIFIED),
     'unsupported capacitance derivation 0'),
    (lambda result: capacitance(result).ClearField('scene'), 'physical scene is missing'),
    (lambda result: capacitance(result).ClearField('inputs'), 'solver input is missing'),
    (lambda result: capacitance(result).ClearField('log'), 'solver log is missing'),
    (lambda result: setattr(capacitance(result).outputs[0], 'role', SolverArtifactRole.ARTIFACT_ROLE_UNSPECIFIED),
     'has no defined role'),
    (lambda result: setattr(capacitance(result).outputs[0], 'role', 999), 'has no defined role'),
    (lambda result: capacitance(result).ClearField('source_artifacts'), 'sources of the native matrix are missing'),
    (_source_is_input, 'neither the log nor an output'),
    (lambda result: capacitance(result).source_artifacts.append(capacitance(result).log), 'repeat an artifact'),
])
def test_incomplete_provenance_is_rejected(saved: SavedFasterCapResult, change: Callable[[PEXResult], None],
                                           message: str):
    rewrite_result(saved.path, change)
    with pytest.raises(ArtifactError, match=message):
        read_pex_result(saved.path)


@pytest.mark.parametrize('artifact', ['scene', 'input', 'log', 'report', 'LVS database'])
def test_changed_artifact_byte_is_a_stale_result(saved: SavedFasterCapResult, artifact: str):
    # A rerun or an edit of any file the matrix derives from makes the saved matrix stale
    path = {'scene': saved.scene, 'input': saved.inputs[1], 'log': saved.log, 'report': saved.report,
            'LVS database': saved.lvs_database}[artifact]
    data = bytearray(path.read_bytes())
    data[-2] ^= 1
    path.write_bytes(bytes(data))
    # The message names the result too, as the artifact's path is relative to it
    relative = path.relative_to(saved.path.parent).as_posix()
    with pytest.raises(ArtifactError, match=re.escape(f"Invalid extraction result '{saved.path}': "
                                                      f"Artifact '{relative}' has changed (SHA256 mismatch)")):
        read_pex_result(saved.path)


def _fingerprinted(field: str, sha256: str = 'cd' * 32) -> Callable[[PEXResult], None]:
    return lambda result: getattr(result.inputs, field).CopyFrom(FileFingerprint(path='input', sha256=sha256))


def _given_lvs_database(result: PEXResult):
    result.inputs.ClearField('lvs_database_artifact')
    _fingerprinted('lvs_database_input')(result)


def _lvs_run(result: PEXResult):
    """The layout and the inputs of the LVS that wrote the LVS database of the run"""
    _fingerprinted('layout')(result)
    result.inputs.lvs_inputs.CopyFrom(lvs_inputs(result.inputs.layout))


# The inputs that the solver input derives from, as of a result of the 2.5D engine: without them,
# a consumer could not tell a result of another layout, LVS run or technology
@pytest.mark.parametrize('change,message', [
    (lambda result: result.ClearField('inputs'), 'the inputs it derives from are missing'),
    (lambda result: result.inputs.ClearField('technology'), 'the technology needs the SHA256 digest'),
    # a digest is 64 lowercase hexadecimal digits
    (lambda result: setattr(result.inputs.technology, 'resolved_technology_sha256', 'AB' * 32),
     'the technology needs the SHA256 digest'),
    (lambda result: setattr(result.inputs.technology, 'resolved_technology_sha256', 'ab' * 31 + 'a'),
     'the technology needs the SHA256 digest'),
    (lambda result: result.inputs.ClearField('lvs_database_artifact'), 'the LVS database it derives from is missing'),
    (_fingerprinted('layout', ''), 'the layout needs a lowercase SHA256 digest'),
    (_fingerprinted('schematic', 'x'), 'the schematic needs a lowercase SHA256 digest'),
    (lambda result: (_given_lvs_database(result), _fingerprinted('lvs_database_input', 'CD' * 32)(result)),
     'the LVS database needs a lowercase SHA256 digest'),
    # LVS inputs name the run whose LVS wrote the database: KPEX does not know those of a given database
    (lambda result: (_lvs_run(result), _given_lvs_database(result)),
     'the LVS inputs need the LVS database that their run wrote and its layout'),
    (lambda result: (_lvs_run(result), _fingerprinted('layout', 'ef' * 32)(result)),
     'the LVS inputs have another layout than the extraction'),
    # the 2.5D engine's: the result of a field solver refers to its nets by name, its scene has the geometry
    (lambda result: result.inputs.connectivity_snapshot.CopyFrom(capacitance(result).scene),
     'a field-solver result derives from no PEX input, connectivity snapshot or extraction geometry'),
    (lambda result: result.inputs.extraction_geometry.CopyFrom(capacitance(result).scene),
     'a field-solver result derives from no PEX input, connectivity snapshot or extraction geometry'),
])
def test_invalid_extraction_inputs_are_rejected(saved: SavedFasterCapResult, change: Callable[[PEXResult], None],
                                                message: str):
    rewrite_result(saved.path, change)
    with pytest.raises(ArtifactError, match=f"Invalid extraction result '.*': {message}"):
        read_pex_result(saved.path)


@pytest.mark.parametrize('change', [
    # --lvsdb: a file outside the result's directory, which only its fingerprint names
    _given_lvs_database,
    # --gds and --schematic, besides the LVS database of the run
    lambda result: (_fingerprinted('layout')(result), _fingerprinted('schematic')(result)),
    # --gds, with the inputs of the run's LVS
    _lvs_run,
])
def test_extraction_inputs_of_each_input_mode_are_accepted(saved: SavedFasterCapResult,
                                                           change: Callable[[PEXResult], None]):
    expected = read_pex_result(saved.path)
    change(expected)
    rewrite_result(saved.path, change)
    assert read_pex_result(saved.path).inputs == expected.inputs


def test_missing_report_is_rejected(saved: SavedFasterCapResult):
    saved.report.unlink()
    with pytest.raises(ArtifactError, match='missing or is not a regular file'):
        read_pex_result(saved.path)


@pytest.mark.parametrize('content', [b'', b'{"schema_version": 1, "top_cell', b'{"schema_version": 1, "invented": 2}'])
def test_unreadable_json_result_is_rejected(tmp_path: Path, content: bytes):
    saved = save_fastercap_result(tmp_path / 'run', ROWS, encoding=ProtobufEncoding.JSON)
    saved.path.write_bytes(content)
    with pytest.raises(ArtifactError, match='Cannot read protobuf artifact'):
        read_pex_result(saved.path)


def _truncated(data: bytes) -> bytes:
    return data[:-1]


def _unknown_top_level_field(data: bytes) -> bytes:
    return data + unknown_varint_field(999)


def _unknown_nested_field(data: bytes) -> bytes:
    # A field that a newer schema might add to the matrix must not be dropped silently, at any depth
    result = PEXResult()
    result.ParseFromString(data)
    capacitance(result).native_matrix.MergeFromString(unknown_varint_field(999))
    return result.SerializeToString()


@pytest.mark.parametrize('change,message', [
    (_truncated, 'Cannot read protobuf artifact'),
    (lambda data: b'{"schema_version": 1}', 'Cannot read protobuf artifact'),
    (lambda data: b'', 'unsupported schema version 0'),  # NOTE: the empty message is valid binary protobuf
    (_unknown_top_level_field, 'it has 1 fields unknown to kpex.result.PEXResult'),
    (_unknown_nested_field, 'it has 1 fields unknown to kpex.result.PEXResult'),
])
def test_unreadable_binary_result_is_rejected(saved: SavedFasterCapResult, change: Callable[[bytes], bytes],
                                              message: str):
    saved.path.write_bytes(change(saved.path.read_bytes()))
    with pytest.raises(ArtifactError, match=message):
        read_pex_result(saved.path)


@pytest.mark.parametrize('name', ['cell_FasterCap_Result.json', 'cell_FasterCap_Result.pb.gz',
                                  'cell_FasterCap_Result', 'cell_FasterCap_Result.PB'])
def test_result_name_must_name_its_encoding(saved: SavedFasterCapResult, name: str):
    # The suffix selects the parser and its size limit, before any byte is read
    renamed = saved.path.rename(saved.path.with_name(name))
    with pytest.raises(ArtifactError, match=re.escape('valid are: .pb (pb), .pb.json (json)')):
        read_pex_result(renamed)


def test_json_named_as_binary_is_rejected(tmp_path: Path):
    saved = save_fastercap_result(tmp_path / 'run', ROWS, encoding=ProtobufEncoding.JSON)
    renamed = saved.path.rename(saved.path.with_name(saved.path.name.removesuffix('.json')))
    with pytest.raises(ArtifactError, match='Cannot read protobuf artifact'):
        read_pex_result(renamed)


def test_binary_named_as_json_is_rejected(saved: SavedFasterCapResult):
    renamed = saved.path.rename(saved.path.with_name(saved.path.name.removesuffix('.pb') + '.pb.json'))
    with pytest.raises(ArtifactError, match='Cannot read protobuf artifact'):
        read_pex_result(renamed)


@pytest.mark.parametrize('encoding, limit_name', [
    (ProtobufEncoding.JSON, 'MAX_PEX_RESULT_JSON_BYTES'),
    (ProtobufEncoding.BINARY, 'MAX_PEX_RESULT_BINARY_BYTES'),
])
@pytest.mark.parametrize('limit_offset, accepted', [(0, True), (-1, False)])
def test_each_encoding_has_its_own_size_limit(tmp_path: Path, encoding: ProtobufEncoding, limit_name: str,
                                              limit_offset: int, accepted: bool):
    # The suffix selects the limit: with the limits swapped or left out, the other limit lets the file through
    saved = save_fastercap_result(tmp_path / 'run', ROWS, encoding=encoding)
    limit = saved.path.stat().st_size + limit_offset
    with mock.patch(f'kpex.common.pex_result.{limit_name}', limit):
        if accepted:
            read_pex_result(saved.path)
        else:
            with pytest.raises(ArtifactError, match=f'exceeds {limit} bytes'):
                read_pex_result(saved.path)


@pytest.mark.parametrize('encoding, limit_name', [
    (ProtobufEncoding.JSON, 'MAX_PEX_RESULT_JSON_BYTES'),
    (ProtobufEncoding.BINARY, 'MAX_PEX_RESULT_BINARY_BYTES'),
])
@pytest.mark.parametrize('limit_offset, written', [(0, True), (-1, False)])
def test_result_larger_than_its_reader_accepts_is_not_written(tmp_path: Path, encoding: ProtobufEncoding,
                                                              limit_name: str, limit_offset: int, written: bool):
    # Written, a result must read back: e.g. that of a large layout as JSON, which the reader would refuse
    saved = save_fastercap_result(tmp_path / 'run', ROWS, encoding=encoding)
    result = read_pex_result(saved.path)
    path = saved.path.with_name('again' + encoding.suffix)
    limit = saved.path.stat().st_size + limit_offset
    with mock.patch(f'kpex.common.pex_result.{limit_name}', limit):
        if written:
            assert write_pex_result(path, result) == path
            assert path.read_bytes() == saved.path.read_bytes()
        else:
            before = sorted(path.parent.iterdir())
            with pytest.raises(ArtifactError, match=f'its reader accepts {limit}'):
                write_pex_result(path, result)
            assert sorted(path.parent.iterdir()) == before  # NOTE: nor a temporary file


@pytest.mark.parametrize('path', ['../outside.txt', '/absolute.txt',
                                  'FasterCap_Run\\cases\\layout\\inputs\\geometry_1.geo'])
def test_artifact_path_must_stay_below_the_result(saved: SavedFasterCapResult, path: str):
    rewrite_result(saved.path, lambda result: setattr(capacitance(result).inputs[1], 'path', path))
    with pytest.raises(ArtifactError, match='Invalid relative artifact path'):
        read_pex_result(saved.path)


def test_symlinked_artifact_is_rejected(saved: SavedFasterCapResult, tmp_path: Path):
    target = tmp_path / 'elsewhere.txt'
    shutil.copyfile(saved.inputs[1], target)
    saved.inputs[1].unlink()
    try:
        saved.inputs[1].symlink_to(target)
    except OSError as exc:  # Windows without the symlink privilege
        pytest.skip(f'Cannot create a symlink: {exc}')
    with pytest.raises(ArtifactError, match='must not contain symlinks'):
        read_pex_result(saved.path)


def test_repeated_artifact_is_rejected(saved: SavedFasterCapResult):
    rewrite_result(saved.path, lambda result: capacitance(result).inputs[1].CopyFrom(capacitance(result).inputs[0]))
    with pytest.raises(ArtifactError, match='repeats ignoring case'):
        read_pex_result(saved.path)


def test_digest_must_be_lowercase(saved: SavedFasterCapResult):
    rewrite_result(saved.path, lambda result: setattr(capacitance(result).inputs[0], 'sha256',
                                                 capacitance(result).inputs[0].sha256.upper()))
    with pytest.raises(ArtifactError, match='lowercase SHA256'):
        read_pex_result(saved.path)


def test_relocated_directory_still_reads(saved: SavedFasterCapResult, tmp_path: Path):
    moved = shutil.copytree(saved.path.parent, tmp_path / 'elsewhere' / 'copy')
    result = read_pex_result(moved / saved.path.name)
    assert capacitance(result).log.sha256 == sha256_file(saved.log)


def test_netlist_coefficients_do_not_depend_on_native_order(tmp_path: Path):
    # The same physical matrix solved with the conductors in another order gives the same
    # symmetrized coefficient for each pair of conductor IDs
    from kpex.common.capacitance_matrix import symmetrized_capacitance_matrix
    rows = [[3e-9, -1e-9, -0.5e-9], [-1.1e-9, 4e-9, -2e-9], [-0.4e-9, -2.2e-9, 5e-9]]
    order = [2, 0, 1]
    names = ['A', 'B', 'C']
    first = save_fastercap_result(tmp_path / 'first', rows, conductor_ids=names)
    second = save_fastercap_result(tmp_path / 'second', [[rows[i][j] for j in order] for i in order],
                                   conductor_ids=[names[i] for i in order])
    coefficients = []
    for saved in (first, second):
        matrix = symmetrized_capacitance_matrix(capacitance(read_pex_result(saved.path)).native_matrix)
        index = {name: position for position, name in enumerate(matrix.conductor_names)}
        coefficients.append({(a, b): matrix.rows[index[a]][index[b]] for a in names for b in names})
    assert coefficients[0] == coefficients[1]
