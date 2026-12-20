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

"""Protocol implementations for PEX25D FasterCap and FastCap2 exports.

Both solvers use the same input format. Exporter instances hold no per-scene
state; each export builds its own model. Geometry dependencies load on export.
The STL exporter builds its solids with :func:`build_fastercap_model` for now.
"""

from __future__ import annotations

from pathlib import Path
from .deck_paths import DeckPaths
from ..pex25d.electrical import write_solver_body_map
from .pcb_reference import FasterCapPCBReference
from ..plugin_api.v1 import SceneCapability, require_scene_capabilities

from dataclasses import dataclass, field, fields
import os
from typing import TYPE_CHECKING, Any, Callable, ClassVar, FrozenSet, List, Mapping, Optional

from ..plugin_api.v1 import ExportError, ExporterUnavailable, PEX25DSceneExporter
from ..util.number_range import DELAUNAY_B, DELAUNAY_B_DEFAULT, NON_NEGATIVE_MICROMETERS, \
    NON_NEGATIVE_SQUARE_MICROMETERS

if TYPE_CHECKING:
    from kpex_protobuf.kpex.pex25d.pex25d_scene_pb2 import PEX25DScene

    from .fastercap_model_generator import FasterCapModelGenerator


@dataclass(frozen=True)
class FasterCapDeck:
    """A solver input that FasterCapSceneExporter wrote."""

    paths: List[str]
    """The files written, the list file first."""

    conductor_ids: List[str]
    """
    The conductors of the input, as FasterCap labels them: a conductor of the scene
    without panels is none of them, and the solver's matrix has no axis of it.
    """

    conductor_ids_without_panels: List[str]
    """The conductors of the scene that the model has, but without panels."""

    @property
    def list_file(self) -> str:
        """The primary input, which FasterCap is run with."""
        return self.paths[0]


@dataclass
class FasterCapModelOptions:
    """
    Geometry and meshing settings of the FasterCap model.

    Raises TypeError for a value of the wrong type, and ValueError for a number out of
    the ``range`` of its field's metadata, which the command line options check too.
    """

    delaunay_amax: float = field(default=0.0, metadata={'range': NON_NEGATIVE_SQUARE_MICROMETERS})
    """Maximum triangle area; 0 leaves it to the mesher."""

    delaunay_b: float = field(default=DELAUNAY_B_DEFAULT, metadata={'range': DELAUNAY_B})
    """Minimum mesh angle as b = 2·sin(angle); 0.5 is about 14.5 degrees, 1.0 is 30 degrees."""

    field_margin_um: float = field(default=8.0, metadata={'range': NON_NEGATIVE_MICROMETERS})
    """
    How far the laterally unbounded materials — the simple bands, the films that
    cover the field, the background, the ground plane — are drawn beyond the
    geometry, rounded up to the grid. Ignored when the scene has a domain
    (DOMAIN_BOX or DOMAIN_MARGIN), which says it outright.
    """

    geometry_check: bool = False
    """Run the generator's own geometry validation before writing."""

    def __post_init__(self):
        for option in fields(self):
            value = getattr(self, option.name)
            if option.type == 'bool' and not isinstance(value, bool):
                raise TypeError(f"'{option.name}' must be a bool")
            if option.type == 'float' and (isinstance(value, bool)
                                           or not isinstance(value, (int, float))):
                raise TypeError(f"'{option.name}' must be an int or float (not bool)")
            number_range = option.metadata.get('range')
            if number_range is not None and value not in number_range:
                raise ValueError(f"'{option.name}' {number_range.error_message(repr(value))}")


@dataclass
class FasterCapExporterOptions(FasterCapModelOptions):
    """FasterCap and FastCap2 settings: the model's, and STL alongside the solver input."""

    write_stl: bool = False
    """Also dump the generated solids as STL, for looking at."""


def build_fastercap_model(scene: PEX25DScene,
                          settings: FasterCapModelOptions,
                          exporter_name: str) -> FasterCapModelGenerator:
    """Build the FasterCap model of ``scene``; KLayout loads here."""
    try:
        from .pex25d_model_builder import PEX25DFasterCapModelBuilder
    except ImportError as exc:
        raise ExporterUnavailable(
            f"The {exporter_name} exporter needs KLayout and its geometry dependencies. "
            f"Original error: {exc}") from exc

    generator = PEX25DFasterCapModelBuilder(scene, settings).build()
    if settings.geometry_check:
        generator.check()
    return generator


class FasterCapSceneExporter(PEX25DSceneExporter):
    """Write a FasterCap solver deck from a resolved PEX25D scene."""

    name: ClassVar[str] = 'fastercap'
    default_prefix: ClassVar[str] = 'FasterCap_Input_'

    @classmethod
    def supported_capabilities(cls) -> FrozenSet[SceneCapability]:
        return frozenset({
            SceneCapability.GROUND_CUTOUTS,
            SceneCapability.ELECTRICAL_IDENTITY,
            SceneCapability.CAPACITANCE_ACCOUNTING,
            SceneCapability.FINITE_REFERENCE,
            SceneCapability.DIELECTRIC_SLABS,
            SceneCapability.DIELECTRIC_SLAB_FOOTPRINTS,
        })

    def export(self,
               scene: PEX25DScene,
               *,
               output_dir_path: str,
               prefix: str = '',
               options: Optional[Mapping[str, Any]] = None) -> List[str]:
        """Build and write solver inputs, returning the primary list file first."""
        return self.export_deck(scene, output_dir_path=output_dir_path, prefix=prefix, options=options).paths

    def export_deck(self,
                    scene: PEX25DScene,
                    *,
                    output_dir_path: str,
                    prefix: str = '',
                    check_output: Optional[Callable[[Path], None]] = None,
                    options: Optional[Mapping[str, Any]] = None) -> FasterCapDeck:
        """Build and write solver inputs, as export does, with the conductors written."""
        require_scene_capabilities(self, scene, self.name)
        try:
            settings = FasterCapExporterOptions(**(options or {}))
        except (TypeError, ValueError) as exc:
            raise ExportError(f"Invalid options for '{self.name}': {exc}") from exc

        generator = build_fastercap_model(scene, settings, self.name)
        generator.check_output = check_output

        os.makedirs(output_dir_path, exist_ok=True)
        effective_prefix = prefix or self.default_prefix
        pcb = FasterCapPCBReference.from_scene(scene)
        if pcb:
            written = generator.write_fastcap(output_dir_path=output_dir_path, prefix=effective_prefix,
                                              comments=pcb.comments(scene))
        else:
            written = generator.write_fastcap(output_dir_path=output_dir_path, prefix=effective_prefix)
        if settings.write_stl:
            written.extend(generator.dump_stl(output_dir_path=output_dir_path,
                                              prefix=effective_prefix))
        paths = DeckPaths.of(Path(output_dir_path), effective_prefix)
        if check_output is not None:
            check_output(paths.body_names)
        body_map = write_solver_body_map(scene, paths.body_names, names=pcb.body_names if pcb else None)
        if body_map is not None:
            written.append(body_map)
        if scene.HasField('capacitance_accounting'):
            from ..pex25d.accounting import SceneCapacitanceMap
            if check_output is not None:
                check_output(paths.accounting)
            written.append(SceneCapacitanceMap(scene).write(paths.accounting))
        return FasterCapDeck(paths=written, conductor_ids=generator.conductor_names(),
                             conductor_ids_without_panels=generator.conductor_names_without_panels())


class FastCap2SceneExporter(FasterCapSceneExporter):
    """Write the shared solver input format with FastCap2 defaults."""

    name: ClassVar[str] = 'fastcap2'
    default_prefix: ClassVar[str] = 'FastCap_Input_'

    @classmethod
    def supported_capabilities(cls) -> FrozenSet[SceneCapability]:
        return super().supported_capabilities() - {SceneCapability.FINITE_REFERENCE,
                                                  SceneCapability.DIELECTRIC_SLABS,
                                                  SceneCapability.DIELECTRIC_SLAB_FOOTPRINTS}
