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
from __future__ import annotations

"""Pin exported surfaces to main before the shared scene-solids implementation."""

from pathlib import Path
from typing import Any, Dict

import allure
import klayout.db as kdb
import pytest

from kpex import pex25d
from kpex.klayout.pex25d_builder import PEX25DBuilder
from kpex.pdk_config import PDK
from kpex.pex25d.protobuf import pex25d_file_pb2
from kpex.tech_info import TechInfo
from tests.common.fastercap_geometry import context_from_shapes
from tests.common.exported_surfaces import exported_surface_summary, read_surface_reference

pytestmark = allure.parent_suite('Unit Tests')
REFERENCES = Path(__file__).resolve().parents[2] / 'testdata/pex25d/surface-references'


def shipped_stack_scene(pdk: PDK) -> Any:
    tech = TechInfo.from_json(pdk.config.tech_pb_json_path, dielectric_filter=None)
    layers = tech.process_metal_layers[:4]
    box = kdb.Box(0, 0, 2000, 3000)
    context = context_from_shapes({tech.gds_pair_for_layer_name[layer.name]: kdb.Region(box)
                                   for layer in layers}, box)
    builder = PEX25DBuilder(context, tech, 'four-metals')
    file = pex25d_file_pb2().PEX25DFile()
    for step in (builder.build_units, builder.build_ground_plane, builder.build_layers, builder.build_dielectrics):
        step(file)
    # Four distinct nets with partially overlapping rectangles expose interfaces
    # both above metal and on the field at every included metal level.
    for index, layer in enumerate(layers):
        name = f'wire{index}'
        file.conductors.add(name=name, net=name)
        shape = file.shapes.add(conductor=name, layer=layer.name,
                               kind=pex25d_file_pb2().ShapeRecord.SHAPE_KIND_BOX)
        shape.box.lower_left.x = builder.to_grid(index * 0.3, 'left')
        shape.box.upper_right.x = builder.to_grid(2 + index * 0.3, 'right')
        shape.box.upper_right.y = builder.to_grid(3, 'top')
    return pex25d.resolve(file)


def exported_reference_case(name: str, margin_um: float, directory: Path) -> Dict[str, str]:
    scene = (shipped_stack_scene(PDK(name)) if name not in ('website', 'gmsh') else
             pex25d.resolve(pex25d.read_text((REFERENCES/f'{name}.pex25d').read_bytes())))
    paths = pex25d.export(scene, 'fastercap', str(directory),
                         options={'write_stl': True, 'field_margin_um': margin_um})
    return {Path(path).name: Path(path).read_text(encoding='utf-8') for path in paths}


@pytest.mark.parametrize('name,margin_um', [(str(pdk), margin) for pdk in PDK for margin in (8.0, 2.5)]
                         + [('website', 8.0), ('gmsh', 8.0)])
def test_fastercap_and_stl_surfaces_match_pre_refactor_main(name: str, margin_um: float, tmp_path: Path):
    files = exported_reference_case(name, margin_um, tmp_path)
    reference = REFERENCES / f'{name}-{margin_um:g}'
    actual = exported_surface_summary(files)
    expected = read_surface_reference(Path(str(reference) + '.tsv'))
    assert actual.keys() == expected.keys()
    for key in expected:
        # Export uses 12 significant digits. Allow accumulated decimal-rounding
        # error below the 0.0001 um input grid, without pinning a triangulation.
        assert actual[key] == pytest.approx(expected[key], rel=1e-10, abs=1e-10), key
    listing, = [text for filename, text in files.items() if filename.endswith('.lst')]
    assert listing == Path(str(reference) + '.lst').read_text(encoding='utf-8')
