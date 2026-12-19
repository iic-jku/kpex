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

"""Select a saved analytical input before opening any live design or technology files."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import stat
from typing import Any, Optional, TYPE_CHECKING

from .common.artifacts import ArtifactError, sha256_file
from .common.connectivity_snapshot import snapshot_top_circuit
from .pdk_config import PDK
from .netlist.coupling import CouplingPolicy
from .rcx25.extraction_result import mode_setting, port_label_policy_setting
from .rcx25.pex_mode import PEXMode

if TYPE_CHECKING:
    from kpex_protobuf.kpex.request.pex_input_pb2 import PEXInput
    from kpex_protobuf.kpex.result.pex_result_pb2 import ExtractionInputProvenance, PEXResult


class PreparationOption(argparse.Action):
    """Distinguish a requested setting, even its ordinary default, from an omitted one."""

    def __call__(self, parser: argparse.ArgumentParser, namespace: argparse.Namespace,
                 values: Any, option_string: Optional[str] = None):
        setattr(namespace, self.dest, values)
        if not hasattr(namespace, 'preparation_options'):
            namespace.preparation_options = set()
        namespace.preparation_options.add(self.option_strings[0])


def _file_digest(path: Path) -> str:
    from .common.pex_input import MAX_PEX_INPUT_BYTES

    try:
        entry = path.lstat()
    except OSError as exc:
        raise ArtifactError(f"Cannot read PEX input '{path}': {exc}") from exc
    if not stat.S_ISREG(entry.st_mode):
        raise ArtifactError(f"PEX input '{path}' must be a regular file")
    if entry.st_size > MAX_PEX_INPUT_BYTES:
        raise ArtifactError(f"PEX input '{path}' exceeds {MAX_PEX_INPUT_BYTES} bytes")
    return sha256_file(path)


@dataclass(frozen=True)
class PEXInputReplay:
    path: Path
    sha256: str
    message: PEXInput

    @classmethod
    def read(cls, path: Path) -> PEXInputReplay:
        from .common.pex_input import read_pex_input

        digest = _file_digest(path)
        message = read_pex_input(path, sha256=digest)
        return cls(path, digest, message)

    def provenance(self) -> ExtractionInputProvenance:
        from kpex_protobuf.kpex.result.pex_result_pb2 import ExtractionInputProvenance

        inputs = ExtractionInputProvenance(technology=self.message.technology_selection)
        inputs.pex_input.path = str(self.path.absolute())
        inputs.pex_input.sha256 = self.sha256
        return inputs

    def verify_file(self):
        if _file_digest(self.path) != self.sha256:
            raise ArtifactError(f"PEX input '{self.path}' changed during the run (SHA256 mismatch)")

    def select(self, args: argparse.Namespace):
        """Explicit preparation options are assertions about the file, never overrides."""
        from .common.pex_input import pex_input_technology
        from .klayout.lvsdb_extractor import PORT_LABEL_MODES, extracted_lvs_layer_names
        from .netlist.netlist_reduction import ReductionMode
        from .tech_info import TechDefError

        cell = snapshot_top_circuit(self.message.connectivity).name
        selection = self.message.technology_selection
        try:
            pdk = PDK.from_string(selection.technology_id)
        except ValueError as exc:
            raise ArtifactError(f"Unknown technology {selection.technology_id!r}, valid values: "
                                f"{', '.join(PDK)}") from exc

        settings = self.message.settings
        mode = next(m for m in PEXMode if mode_setting(m) == settings.mode)
        labels = next(p for p in PORT_LABEL_MODES if port_label_policy_setting(p) == settings.port_label_policy)
        for option, given, saved in (
                ('--pdk', args.pdk, pdk), ('--corner', args.corner, selection.scenario_id),
                ('--cell', args.cell_name, cell), ('--mode', args.pex_mode, mode),
                ('--port-labels', args.port_labels, labels), ('--halo', args.halo, settings.side_halo_um),
                ('--blackbox', args.blackbox_devices, settings.blackbox_devices),
                ('--scale', args.scale_ratio_to_fit_halo, settings.scale_ratio_to_fit_halo),
                ('--diel', args.dielectric_filter.pattern if args.dielectric_filter is not None else None,
                 settings.dielectric_filter)):
            if option in getattr(args, 'preparation_options', ()) and given != saved:
                raise ArtifactError(f"{option} {given} conflicts with the saved value {saved}")
        if mode == PEXMode.C and args.coupling_policy == CouplingPolicy.COUPLED:
            raise ArtifactError('--mode C means grounded coupling, use a CC input for coupled output')
        # NOTE: checked here rather than with the other options, as the input has the mode
        if args.reduce_mode != ReductionMode.NONE and not mode.need_resistance():
            raise ArtifactError(f"--reduce {args.reduce_mode} needs an input of --mode R or RC, "
                                f"a {mode} netlist has no nodes to reduce")
        if not mode.need_capacitance():
            for option, given in (('--coupling', args.coupling_policy is not None),
                                  ('--check-device-caps', args.device_capacitance_reference_path is not None)):
                if given:
                    raise ArtifactError(f"{option} needs an input of --mode C, CC or RC, "
                                        f"a {mode} extraction has no capacitances")

        tech = pex_input_technology(self.message)
        if args.device_capacitance_reference_path is not None:
            if not self.message.HasField('device_layer_shapes'):
                raise ArtifactError('--check-device-caps needs the device layer shapes of the layout, '
                                    'which an input prepared from --layout with --blackbox y has')
            if not args.device_capacitance_reference_path:
                try:
                    tech.selection.require_device_references()
                except TechDefError as exc:
                    raise ArtifactError(str(exc)) from exc
        # Like live extraction, both CLI replay paths require a selected layer with shapes.
        # The geometry itself may legitimately contain only auxiliary layers or empty nets.
        nonempty = (layer.lvs_layer_name for layer in self.message.extraction_geometry.layers
                    if any(shapes.polygons for shapes in layer.net_shapes))
        selected, _ = extracted_lvs_layer_names(nonempty, tech, settings.blackbox_devices)
        if not selected:
            raise ArtifactError('No extracted layers found')

        args.tech_info = tech
        args.pdk = pdk
        args.corner = selection.scenario_id
        args.effective_cell_name = cell
        args.pex_mode = mode
        args.port_labels = labels
        args.blackbox_devices = settings.blackbox_devices
        args.halo = settings.side_halo_um
        args.scale_ratio_to_fit_halo = settings.scale_ratio_to_fit_halo
        args.dielectric_filter = args.tech_info.dielectric_filter
        if args.coupling_policy is None:
            args.coupling_policy = CouplingPolicy.GROUNDED if mode == PEXMode.C else CouplingPolicy.COUPLED

    def verify_result(self, result: PEXResult):
        """Compare a result to the file the caller supplied, never to its recorded path."""
        from .common.pex_result import stale_result_problems

        if not result.inputs.HasField('pex_input'):
            raise ArtifactError('The result was not extracted from a PEX input')
        if result.inputs.pex_input.sha256 != self.sha256:
            raise ArtifactError('The result was extracted from another PEX input (SHA256 mismatch)')
        if result.inputs.technology != self.message.technology_selection:
            raise ArtifactError('The technology selection of the result differs from the PEX input')
        extraction = result.top_cell_extraction_result.rcx25_extraction
        if extraction.settings != self.message.settings:
            raise ArtifactError('The extraction settings of the result differ from the PEX input')
        if extraction.database_unit_um != self.message.extraction_geometry.database_unit_um:
            raise ArtifactError('The database unit of the result differs from the PEX input')
        if extraction.exclusion_outcome.ListFields() and not self.message.HasField('exclusions'):
            raise ArtifactError('The result records exclusions absent from the PEX input')
        # NOTE: the netlists of a result leave out the devices it removes, so they must be those of the cut cells
        cut_device_ids = sorted(removed.device_id for removed in self.message.exclusions.removed_devices)
        if sorted(extraction.exclusion_outcome.removed_device_ids) != cut_device_ids:
            raise ArtifactError('The devices the result removes differ from those of the cut cells of the PEX input')
        problems = stale_result_problems(result, self.message.connectivity)
        if problems:
            raise ArtifactError('The result differs from the PEX input: ' + ', '.join(problems))
