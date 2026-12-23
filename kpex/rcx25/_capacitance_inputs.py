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

"""Construct the analytical extractor on the validated messages of a live or saved preparation."""

from __future__ import annotations

from copy import deepcopy
from typing import Optional, TYPE_CHECKING

from ..common.artifacts import ArtifactError
from ..common.extraction_geometry import ExtractionGeometrySource, layout_bounds
from ..klayout.extraction_geometry import ExtractionGeometryRegions
from ..tech_identity import message_sha256
from ..tech_info import TechInfo
from .extraction_result import mode_setting
from .extractor import RCX25Extractor
from .pex_mode import PEXMode
from .side_halo import check_side_halo

if TYPE_CHECKING:
    from .c.device_capacitance_checks import DeviceCapacitanceChecks
    from .exclusion import Exclusions
    from .r.r_extractor import RExtractor
    from kpex_protobuf.kpex.connectivity.connectivity_snapshot_pb2 import ExtractionConnectivity
    from kpex_protobuf.kpex.layout.extraction_geometry_pb2 import ExtractionGeometry
    from kpex_protobuf.kpex.request.pex_request_pb2 import RExtractionRequest
    from kpex_protobuf.kpex.result.pex_result_pb2 import RCX25ExtractionSettings as Settings
    from kpex_protobuf.kpex.tech.tech_selection_pb2 import TechnologySelectionRecord


def _with_side_halo(selected: TechInfo, side_halo_um: float, geometry: ExtractionGeometry) -> TechInfo:
    """
    Apply the effective halo to a separate payload, leaving the catalog identity reproducible.

    :param geometry: with the database unit and the layout bounds, with or without shapes
    """
    try:
        check_side_halo(side_halo_um, geometry.database_unit_um, layout_bounds(geometry))
    except ValueError as exc:
        raise ArtifactError(str(exc)) from exc
    # A cached table can still refer to trial coefficients after the payload has been restored.
    effective = deepcopy(selected.tech)
    effective.process_parasitics.side_halo = side_halo_um
    return TechInfo(effective, selected.dielectric_filter, selection=selected.selection)


def prepare_extraction(snapshot: ExtractionConnectivity, geometry: ExtractionGeometrySource,
                       selected: TechInfo, recorded: TechnologySelectionRecord, settings: Settings,
                       *, snapshot_sha256: str, report_path: str, report_caps: bool,
                       r_extractor: Optional[RExtractor] = None,
                       r_request: Optional[RExtractionRequest] = None,
                       exclusions: Optional[Exclusions] = None,
                       device_capacitance_checks: Optional[DeviceCapacitanceChecks] = None,
                       process_count: int = 1) -> RCX25Extractor:
    """Bind the validated messages returned by the live writers or the saved input readers.

    The geometry is taken from its source as the extraction converts its layers.
    Pass the original resolved payload. The effective halo belongs to the settings,
    so check the selected coefficients before applying it to the extraction.
    """
    header = geometry.header
    if header.connectivity_snapshot_sha256 != snapshot_sha256:
        raise ArtifactError("Extraction geometry refers to another connectivity snapshot")
    if not snapshot.kpex_version or snapshot.kpex_version != header.kpex_version:
        raise ArtifactError("Inconsistent connectivity and extraction geometry producer versions")
    digest = message_sha256(selected.tech)
    if digest != recorded.resolved_technology_sha256:
        raise ArtifactError(f"Extraction inputs require technology {recorded.technology_id} "
                            f"(SHA256 {recorded.resolved_technology_sha256}), resolved data has SHA256 {digest}")
    regions = ExtractionGeometryRegions(geometry, snapshot, _with_side_halo(selected, settings.side_halo_um, header))
    if regions.blackbox_devices != settings.blackbox_devices:
        raise ArtifactError("Extraction geometry and settings disagree on device modeling")
    mode = next((mode for mode in PEXMode if mode_setting(mode) == settings.mode), None)
    if mode is None:
        raise ArtifactError(f"Unsupported extraction mode {settings.mode}")
    return RCX25Extractor(geometry=regions, recorded_technology=recorded, pex_mode=mode,
                          scale_ratio_to_fit_halo=settings.scale_ratio_to_fit_halo,
                          report_path=report_path, report_caps=report_caps, r_extractor=r_extractor,
                          r_request=r_request,
                          exclusions=exclusions, device_capacitance_checks=device_capacitance_checks,
                          process_count=process_count)
