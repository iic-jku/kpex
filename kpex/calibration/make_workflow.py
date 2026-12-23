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

"""Runtime helpers for generated Makefiles; scientific inputs remain protobuf messages."""

import argparse
import hashlib
from pathlib import Path
import re
import shutil
from typing import List

from kpex.common.artifacts import ArtifactError, artifact_path, read_message, sha256_file, write_message, verify_artifacts
from kpex.common.memory_limits import ResourceLimitError, check_memory_limit
from kpex.calibration.validation import CalibrationError
from kpex.version import __version__
from kpex_protobuf.kpex.calibration.qualification_pb2 import CalibrationQualificationStudy


def bind_inputs(output: Path, inputs: List[Path], settings: List[str]):
    """Refuse changed recipes or settings under an existing evidence directory."""
    digest = hashlib.sha256()
    for value in [__version__, *settings]:
        data = value.encode('utf-8')
        digest.update(len(data).to_bytes(8, 'big'))
        digest.update(data)
    for path in inputs:
        data = path.read_bytes()
        digest.update(len(data).to_bytes(8, 'big'))
        digest.update(data)
    expected = digest.hexdigest() + '\n'
    marker = output / 'inputs.sha256'
    if output.exists():
        if output.is_symlink() or not marker.is_file() or marker.read_text(encoding='ascii') != expected:
            raise CalibrationError('Inputs, settings or KPEX version changed; choose a new OUT directory. '
                                   'Existing evidence is preserved.')
    else:
        output.mkdir(parents=True)
        (output / 'inputs').mkdir()
        for index, path in enumerate(inputs):
            # Different source directories can contain the same basename. Keep
            # every input instead of overwriting an earlier snapshot silently.
            destination = output / 'inputs' / str(index) / path.name
            destination.parent.mkdir()
            shutil.copyfile(path, destination)
        marker.write_text(expected, encoding='ascii')


def check_inputs(output: Path, inputs: List[Path], settings: List[str]):
    bind_inputs(output, inputs, settings)
    for name in ('patterns', 'prepared', 'runs', 'collected', 'stamps'):
        (output / name).mkdir(exist_ok=True)
    # Success stamps use the standard sha256sum format. Verify rather than merely
    # trusting timestamps when a stage is skipped on a second invocation.
    for stamp in sorted((output / 'stamps').glob('*.sha256')):
        lines = stamp.read_text(encoding='utf-8').splitlines()
        if not lines:
            raise CalibrationError(f'Empty success stamp: {stamp}')
        for line in lines:
            match = re.fullmatch(r'([0-9a-f]{64})  (.+)', line)
            if match is None or sha256_file(artifact_path(output, match[2])) != match[1]:
                raise CalibrationError(f'Saved evidence changed at {stamp}; choose a new OUT directory')


def validate_inputs(patterns: Path, study: Path, pdk: str) -> str:
    # Use the same validators as the commands before any geometry or solver work.
    from kpex.calibration.patterns import read_patterns
    from kpex.calibration.qualification import _validated_study
    from kpex.pdk_config import PDK
    from kpex.tech_catalog import load_technology_catalog
    specification = read_patterns(patterns)
    plan = read_message(study, CalibrationQualificationStudy())
    _validated_study(plan)
    if {case.case_id for case in plan.cases} != {case.case_id for case in specification.patterns}:
        raise CalibrationError('Study cases must match the pattern specification')
    technology = PDK.from_string(pdk)
    resolved = load_technology_catalog(Path(technology.config.tech_catalog_path), 'nominal', str(technology))
    # NOTE: the resolved technology identity of the manifests, which no protobuf runtime changes (#1079)
    return resolved.selection.resolved_technology_sha256


def mark_success(output: Path, artifact: Path, stamp: Path):
    paths = [artifact]
    if artifact.name == 'manifest.json':
        from kpex_protobuf.kpex.calibration.preparation_pb2 import CalibrationManifest
        message = read_message(artifact, CalibrationManifest())
        paths.extend(verify_artifacts(artifact.parent, message.artifacts))
    elif artifact.name == 'collection.pb.json':
        from kpex_protobuf.kpex.calibration.solving_pb2 import CalibrationCollection
        message = read_message(artifact, CalibrationCollection())
        paths.extend(verify_artifacts(artifact.parent, message.artifacts))
    lines = []
    for path in paths:
        relative = path.relative_to(output).as_posix()
        lines.append(f'{sha256_file(artifact_path(output, relative))}  {relative}\n')
    with stamp.open('x', encoding='utf-8') as stream:
        stream.writelines(lines)


def write_study(source: Path, destination: Path):
    message = read_message(source, CalibrationQualificationStudy())
    for item in message.collections:
        item.collection.sha256 = sha256_file(artifact_path(destination.parent, item.collection.path))
    write_message(destination, message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    check = commands.add_parser('check')
    check.add_argument('--out-dir', required=True, type=Path)
    check.add_argument('--input', action='append', required=True, type=Path)
    check.add_argument('--setting', action='append', default=[])
    check.add_argument('--pdk', required=True)
    check.add_argument('--residual-budget-f', type=float)
    limits = commands.add_parser('limits')
    limits.add_argument('--maximum-bytes', required=True, type=int)
    mark = commands.add_parser('mark')
    mark.add_argument('--out-dir', required=True, type=Path)
    mark.add_argument('--artifact', required=True, type=Path)
    mark.add_argument('--stamp', required=True, type=Path)
    study = commands.add_parser('study')
    study.add_argument('--source', required=True, type=Path)
    study.add_argument('--destination', required=True, type=Path)
    args = parser.parse_args()
    try:
        if args.command == 'check':
            technology_hash = validate_inputs(Path('patterns.pb.json'), Path('study.pb.json'), args.pdk)
            if args.residual_budget_f is not None:
                from .validation import validate_number
                validate_number(args.residual_budget_f, 'residual_budget_f', 0)
                args.setting.append(f'residual_budget_f={args.residual_budget_f!r}')
            check_inputs(args.out_dir, args.input, [*args.setting, technology_hash])
        elif args.command == 'limits':
            memory = check_memory_limit(maximum_bytes=args.maximum_bytes)
            if memory.version == 1:
                print(f'Verified memory.limit_in_bytes={memory.limit_bytes}, '
                      f'memory.memsw.limit_in_bytes={memory.limit_bytes}, memory.swappiness=0, no host swap')
            else:
                print(f'Verified memory.max={memory.limit_bytes}, memory.swap.max=0')
        elif args.command == 'mark':
            mark_success(args.out_dir, args.artifact, args.stamp)
        elif args.command == 'study':
            write_study(args.source, args.destination)
        else:
            raise NotImplementedError(args.command)
    except (CalibrationError, ArtifactError, ResourceLimitError, OSError, ValueError) as exc:
        if args.command == 'limits' and args.maximum_bytes > 0:
            gib = 1024 ** 3
            cap = f'{args.maximum_bytes // gib}g' if args.maximum_bytes % gib == 0 else str(args.maximum_bytes)
            parser.exit(2, f'{exc}\nRun make in a Linux container with --memory={cap} --memory-swap={cap}. '
                        'On cgroup v1 also set --memory-swappiness=0 and disable host swap.\n')
        parser.exit(2, f'{exc}\n')


if __name__ == '__main__':
    main()
