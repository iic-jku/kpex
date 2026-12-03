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

"""FasterCap calibration input preparation and process arguments."""

from dataclasses import dataclass
import math
from pathlib import Path
import platform
import shutil
from tempfile import TemporaryDirectory
from typing import Any, List, Optional, Tuple

from ..calibration.artifacts import artifact_path, sha256_file
from ..calibration.execution_options import SolveOptions
from ..calibration.validation import CalibrationError, validate_number
from ..plugin.calibration_registry import FASTERCAP_BACKEND_NAME
from ..calibration.run_artifacts import output_for_role
from ..util.number_range import DELAUNAY_B_MAX, RELATIVE_ERROR
from kpex_protobuf.kpex.calibration.solving_pb2 import CalibrationSolveOptions, CalibrationRunCase
from kpex_protobuf.kpex.fastercap.calibration_pb2 import CalibrationControls
from kpex_protobuf.kpex.result.solver_execution_pb2 import SolverIdentity, SolverArtifactRole as Role
from .calibration_backend import controls_message

MAX_MESH_MIN_ANGLE_DEG = math.degrees(math.asin(DELAUNAY_B_MAX / 2))


@dataclass(frozen=True)
class FasterCapSolveOptions(SolveOptions):
    automatic_tolerance: Optional[float] = None
    mesh_refinement: Optional[float] = None
    gmres_tolerance: Optional[float] = None
    mesh_max_area_um2: float = 0.0
    mesh_min_angle_deg: float = 30.0
    interaction_ratio: float = 0.5

    def __post_init__(self):
        super().__post_init__()
        validate_number(self.mesh_max_area_um2, 'mesh_max_area_um2', 0, minimum_inclusive=True)
        validate_number(self.mesh_min_angle_deg, 'mesh_min_angle_deg', 0, MAX_MESH_MIN_ANGLE_DEG, minimum_inclusive=True)
        validate_number(self.interaction_ratio, 'interaction_ratio', 0)
        manual = self.mesh_refinement is not None or self.gmres_tolerance is not None
        if manual and self.automatic_tolerance is not None:
            raise CalibrationError('Automatic tolerance cannot be combined with manual mesh/GMRES controls')
        if manual and (self.mesh_refinement is None or self.gmres_tolerance is None):
            raise CalibrationError('Manual refinement requires both mesh_refinement and gmres_tolerance')
        if manual:
            validate_number(self.mesh_refinement, 'mesh_refinement', 0)
        elif self.automatic_tolerance is None:
            object.__setattr__(self, 'automatic_tolerance', 0.05)
        for name in ('automatic_tolerance', 'gmres_tolerance'):
            value = getattr(self, name)
            if value is not None:
                validate_number(value, name, 0)
                if value not in RELATIVE_ERROR:
                    raise CalibrationError(f'{name} {RELATIVE_ERROR.error_message(str(value))}')


def options_message(options: FasterCapSolveOptions) -> CalibrationSolveOptions:
    controls = CalibrationControls(interaction_ratio=options.interaction_ratio,
                                 mesh_max_area_um2=options.mesh_max_area_um2,
                                 mesh_min_angle_deg=options.mesh_min_angle_deg)
    if options.automatic_tolerance is not None:
        controls.automatic_tolerance = options.automatic_tolerance
    else:
        controls.mesh_refinement = options.mesh_refinement
        controls.gmres_tolerance = options.gmres_tolerance
    result = CalibrationSolveOptions(jobs=options.jobs, threads_per_job=options.threads_per_job,
                                   solver_timeout_seconds=options.solver_timeout_seconds)
    result.solver_controls.Pack(controls)
    return result


def validate_options_message(message: CalibrationSolveOptions) -> FasterCapSolveOptions:
    controls = controls_message(message.solver_controls)
    if not controls.HasField('automatic_tolerance') and not controls.HasField('mesh_refinement'):
        raise CalibrationError('Saved solver options need an explicit refinement mode')
    return FasterCapSolveOptions(jobs=message.jobs, threads_per_job=message.threads_per_job,
                        solver_timeout_seconds=message.solver_timeout_seconds,
                        automatic_tolerance=controls.automatic_tolerance if controls.HasField('automatic_tolerance') else None,
                        mesh_refinement=controls.mesh_refinement if controls.HasField('mesh_refinement') else None,
                        gmres_tolerance=controls.gmres_tolerance if controls.HasField('gmres_tolerance') else None,
                        interaction_ratio=controls.interaction_ratio,
                        mesh_max_area_um2=controls.mesh_max_area_um2, mesh_min_angle_deg=controls.mesh_min_angle_deg)




def solver_identity(executable: str) -> SolverIdentity:
    from ..tool_version_constraints import Tool, effective_version_range
    resolved = shutil.which(executable)
    if resolved is None:
        raise CalibrationError(f"FasterCap executable '{executable}' was not found or is not executable")
    path = Path(resolved).resolve()
    before = sha256_file(path)
    version = Tool.FASTERCAP.detect_version(str(path))
    supported = effective_version_range(Tool.FASTERCAP)
    if version is None or version not in supported:
        raise CalibrationError(f"Calibration requires FasterCap {supported}; '{path}' reported {version or 'unknown'}")
    if sha256_file(path) != before:
        raise CalibrationError('FasterCap executable changed during version detection')
    return SolverIdentity(name=FASTERCAP_BACKEND_NAME, version=str(version), executable_path=str(path),
                          executable_sha256=before, operating_system=platform.system(),
                          architecture=platform.machine(), operating_system_release=platform.release())


def export_inputs(scene: Any, directory: Path, options: FasterCapSolveOptions) -> List[Path]:
    from ..fastercap.pex25d_exporter import FasterCapSceneExporter

    # KLayout geometry/export runs serially. A private staging directory contains partial exports.
    with TemporaryDirectory(prefix='kpex-calibration-export-') as temporary:
        staging = Path(temporary)
        # Preserve the existing b limit even if the degree conversion rounds upward.
        quality = min(DELAUNAY_B_MAX, 2 * math.sin(math.radians(options.mesh_min_angle_deg)))
        written = FasterCapSceneExporter().export(
            scene, output_dir_path=str(staging), prefix='geometry',
            options={'delaunay_amax': options.mesh_max_area_um2, 'delaunay_b': quality})
        if not written:
            raise CalibrationError('FasterCap exporter returned no solver input')
        sources = []
        seen = set()
        for returned in written:
            candidate = Path(returned)
            try:
                name = candidate.relative_to(staging).as_posix()
            except ValueError as exc:
                raise CalibrationError(f"FasterCap exporter returned an outside path '{candidate}'") from exc
            source = artifact_path(staging, name)
            if name.casefold() in seen:
                raise CalibrationError(f"FasterCap exporter repeated path '{name}'")
            seen.add(name.casefold())
            sources.append((source, directory / name))
        if sum(source.suffix == '.lst' for source, _ in sources) != 1:
            raise CalibrationError('FasterCap export must contain exactly one primary .lst file')
        paths = []
        try:
            for source, destination in sources:
                destination.parent.mkdir(parents=True, exist_ok=True)
                with source.open('rb') as src, destination.open('xb') as dst:
                    paths.append(destination)
                    shutil.copyfileobj(src, dst)
        except OSError:
            for path in reversed(paths):
                try:
                    path.unlink()
                except OSError:
                    pass
            raise
        return paths


def execution_arguments(case: CalibrationRunCase, solver: SolverIdentity, root: Path,
                        options: FasterCapSolveOptions) -> Tuple[str, ...]:
    from .fastercap_runner import fastercap_arguments

    primary = artifact_path(root, case.primary_input_path)
    specification = output_for_role(case, Role.NUMERICAL_REPORT)
    report = str(root / specification.path) if specification is not None else None
    return tuple(fastercap_arguments(
        solver.executable_path, str(primary), str(root / case.log_path), options.automatic_tolerance,
        options.interaction_ratio, 0, True, False, False, cwd=str(primary.parent),
        mesh_refinement=options.mesh_refinement, gmres_tolerance=options.gmres_tolerance,
        report_path=report))
