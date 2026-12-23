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

"""Compare archived numerical results without treating missing decks as verified inputs."""

import os
from pathlib import Path
import tarfile

from kpex.calibration.fit_evidence import _ignore_eigensolver_roundoff, read_verified_qualification
from kpex.calibration.prepared_input import read_preparation
from kpex.calibration.qualification import (
    METHOD_VERSION, QualificationEvaluation, _case_collection_ids, _qualify_case, _validate_case_selections,
)
from kpex.calibration.qualification_evidence import (
    QualificationMeasurement, QualificationRun, read_collection, read_measurement, verify_collected_case,
)
from kpex.common.artifacts import read_message, sha256_file, verify_artifacts
from kpex_protobuf.kpex.calibration.qualification_pb2 import CalibrationQualificationReport, CalibrationQualificationStudy
from kpex_protobuf.kpex.calibration.solving_pb2 import CalibrationCollection, CalibrationRunManifest
from kpex_protobuf.kpex.result.solver_run_pb2 import SolverRunCheckpoint
from kpex_protobuf.kpex.pex25d.pex25d_scene_pb2 import PEX25DScene


STUDY_ROOT = Path(__file__).resolve().parents[2] / 'calibration/sky130A/nominal/magic-compatible'
FULL_ARCHIVES = os.environ.get('KPEX_CALIBRATION_ARCHIVES')


def unpack_study_archive(path: Path, destination: Path):
    # The first sidewall pilot already ships with its complete solver inputs.
    if FULL_ARCHIVES and path.parent.name != 'fastercap-initial-mesh':
        folder, evidence, *parts = path.relative_to(STUDY_ROOT).parts
        assert evidence == 'evidence'
        # The checksum file records the original names of the local archives.
        path = Path(FULL_ARCHIVES) / '--'.join([f'sky130-{folder}', *parts])
        manifest = STUDY_ROOT / 'full-archives.sha256'
        key = path.name
    else:
        manifest = next(parent / 'SHA256SUMS' for parent in path.parents if (parent / 'SHA256SUMS').is_file())
        key = path.relative_to(manifest.parent).as_posix()
    assert f'{sha256_file(path)}  {key}' in manifest.read_text(encoding='utf-8').splitlines()
    with tarfile.open(path, 'r:*') as archive:
        archive.extractall(destination, filter='data')


def archived_collection(path: Path, digest: str) -> QualificationRun:
    if FULL_ARCHIVES:
        return read_collection(path, digest)
    # Check every retained artifact. Only solver geometry inputs identified by
    # BOTH manifests may be absent. Their digests still identify fixed meshes.
    assert sha256_file(path) == digest
    collection = read_message(path, CalibrationCollection())
    manifest_path = path.parent / collection.run_manifest.path
    assert sha256_file(manifest_path) == collection.run_manifest.sha256
    manifest = read_message(manifest_path, CalibrationRunManifest())
    prepared = read_preparation(manifest_path.parent / manifest.preparation.path)
    assert prepared.sha256 == manifest.preparation.sha256
    hashes = {a.path: a.sha256 for a in collection.artifacts}
    excluded = set()
    for case in manifest.cases:
        for item in case.inputs:
            name = (manifest_path.parent / item.path).relative_to(path.parent).as_posix()
            assert hashes[name] == item.sha256
            if name.endswith(('.msh', '.geo')) and not (path.parent / name).exists():
                excluded.add(name)
    verify_artifacts(path.parent, [a for a in collection.artifacts if a.path not in excluded])
    return QualificationRun(path.parent, collection.run_manifest.sha256, collection, manifest,
                            prepared.manifest, prepared.technology, hashes)


def archived_measurement(run: QualificationRun, case_id: str) -> QualificationMeasurement:
    if FULL_ARCHIVES:
        return read_measurement(run, case_id)
    index = [item.case_id for item in run.manifest.cases].index(case_id)
    case = run.manifest.cases[index]
    pattern = run.preparation.cases[index]
    record = run.collection.cases[index]
    assert case_id == record.case_id == pattern.id
    root = (run.root / run.collection.run_manifest.path).parent
    checkpoint = read_message(run.artifact(root / case.checkpoint_path), SolverRunCheckpoint())
    assert record.execution == checkpoint.execution
    verify_collected_case(run.manifest, case, checkpoint, pattern, root, record)
    prepared = (root / run.manifest.preparation.path).parent
    scene = PEX25DScene.FromString(run.artifact(prepared / pattern.scene).read_bytes())
    scene.ClearField('metadata')
    inputs = tuple(sorted((item.path, item.sha256) for item in case.inputs))
    return QualificationMeasurement(run, pattern, record, scene, inputs)


def replay_study(path: Path, report_path: Path) -> QualificationEvaluation:
    if FULL_ARCHIVES:
        return read_verified_qualification(path, report_path)[1]
    study = read_message(path, CalibrationQualificationStudy())
    saved = read_message(report_path, CalibrationQualificationReport())
    assert saved.study == study and saved.study_sha256 == sha256_file(path)
    assert saved.qualification_method_version == METHOD_VERSION
    runs = {item.id: archived_collection(path.parent / item.collection.path, item.collection.sha256)
            for item in study.collections}
    _validate_case_selections(study, runs)
    references = {}
    report = CalibrationQualificationReport()
    report.CopyFrom(saved)
    report.ClearField('cases')
    for case in study.cases:
        measurements = {key: archived_measurement(runs[key], case.case_id) for key in _case_collection_ids(case)}
        report.cases.append(_qualify_case(case, measurements, study.tolerance))
        references[case.case_id] = measurements[case.reference_collection_id]
    _ignore_eigensolver_roundoff(saved)
    _ignore_eigensolver_roundoff(report)
    assert report == saved
    return QualificationEvaluation(report, references)
