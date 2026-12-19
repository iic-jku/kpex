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

"""Import registered fabrication artwork into KLayout regions on a common 1 nm grid."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Dict, List, Mapping, Optional, Sequence, Set, Tuple
import xml.etree.ElementTree as ET

from kpex.klayout.native_coordinates import is_supported_native_coordinate

from .commands import GRID_UM, GerberError, normalized_artwork
from .inventory import ArtworkFile, FileMapping, GerberJob, _PackageError, inventory

if TYPE_CHECKING:
    import klayout.db as kdb


@dataclass
class BoardArtwork:
    """Copper and mask contain material inside the physical outline, including its cutouts."""

    profile: kdb.Region
    copper: Dict[int, kdb.Region]
    masks: Dict[str, kdb.Region]
    files: Tuple[ArtworkFile, ...]
    ignored_files: Tuple[str, ...]
    dbu_um: float
    job: Optional[GerberJob]


def _profile(shapes: kdb.Shapes, path: str) -> kdb.Region:
    """Join centerline strokes by endpoints, including unordered Gerber draws."""
    import klayout.db as kdb

    adjacent: Dict[kdb.Point, Set[kdb.Point]] = defaultdict(set)
    filled = kdb.Region()
    for shape in shapes.each():
        if shape.is_polygon() or shape.is_box():
            filled.insert(shape.polygon)
        elif shape.is_path():
            points = list(shape.path.each_point())
            for a, b in zip(points, points[1:]):
                if a == b:
                    continue
                if b in adjacent[a]:
                    raise GerberError(f'{path}: duplicate profile edge at {a}')
                adjacent[a].add(b)
                adjacent[b].add(a)
        else:
            raise GerberError(f'{path}: unsupported shape in board profile')
    # KLayout snaps each arc chord's origin and its displacement independently.
    # The resulting join can differ by one grid step on either axis. Pair only
    # unique, open neighbours at this known quantization limit.
    ends = {pt for pt, neighbours in adjacent.items() if len(neighbours) == 1}
    def partners(pt: kdb.Point) -> Set[kdb.Point]:
        near = {kdb.Point(pt.x + dx, pt.y + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy}
        return (near & ends) - adjacent[pt]

    for pt in sorted(ends):
        if len(adjacent[pt]) != 1:
            continue
        candidates = partners(pt)
        if len(candidates) == 1:
            other = candidates.pop()
            if partners(other) == {pt}:
                adjacent[pt].add(other)
                adjacent[other].add(pt)
    for point, neighbours in adjacent.items():
        if len(neighbours) != 2:
            raise GerberError(f'{path}: open or branching profile at {point}')
    while adjacent:
        start = next(iter(adjacent))
        loop = []
        previous, current = None, start
        while True:
            loop.append(current)
            neighbours = adjacent.pop(current)
            if previous is not None:
                neighbours.remove(previous)
            following = next(iter(neighbours))
            if following == start:
                break
            previous, current = current, following
        filled ^= kdb.Region(kdb.Polygon(loop))
    result = filled.merged()
    if result.is_empty():
        raise GerberError(f'{path}: empty board profile')
    if result.count() != 1:
        raise GerberError(f'{path}: expected a single board, found {result.count()} disjoint profiles')
    return result


def render_images(streams: Sequence[Tuple[str, str]], dbu: float, *,
                  source_lines: Optional[Sequence[List[int]]] = None) -> kdb.Layout:
    """Render normalized, attribute-neutral images at numbered layers 1..n on a common grid."""
    import klayout.db as kdb

    with TemporaryDirectory() as folder:
        root = Path(folder)
        project = ET.Element('pcb-project')
        ET.SubElement(project, 'free-layer-mapping').text = 'true'
        ET.SubElement(project, 'invert-negative-layers').text = 'false'
        ET.SubElement(project, 'dbu').text = str(dbu)
        ET.SubElement(project, 'num-circle-points').text = '128'
        ET.SubElement(project, 'cell-name').text = 'PCB'
        layout_layers = ET.SubElement(project, 'layout-layers')
        free_files = ET.SubElement(project, 'free-files')
        filenames = {}
        for index, (source, normalized) in enumerate(streams):
            name = f'layer{index + 1}.gbr'
            (root / name).write_text(normalized, encoding='utf-8')
            filenames[name] = (source, source_lines[index] if source_lines else [])
            ET.SubElement(layout_layers, 'layout-layer').text = f'{index + 1}/0'
            entry = ET.SubElement(free_files, 'free-file')
            ET.SubElement(entry, 'filename').text = name
            ET.SubElement(ET.SubElement(entry, 'layout-layers'), 'index').text = str(index)
        recipe = root / 'import.pcb'
        ET.ElementTree(project).write(recipe, encoding='utf-8', xml_declaration=True)
        layout = kdb.Layout()
        try:
            layout.read(str(recipe))
        except RuntimeError as exc:
            detail = str(exc)
            # Identify the generated member in the untouched diagnostic
            # exactly once. A source basename can itself be "layer3.gbr".
            detail = detail.replace(str(root) + '/', '').replace(str(root) + '\\', '')
            member = re.search(r'\breading file (layer\d+\.gbr)\b', detail)
            if member and member[1] in filenames:
                original, lines = filenames[member[1]]
                position = re.search(r'\bline\s+(\d+)\b', detail[:member.start()], re.I)
                detail = detail[:member.start(1)] + original + detail[member.end(1):]
                if position and 1 <= int(position[1]) <= len(lines):
                    line = lines[int(position[1]) - 1]
                    detail = detail[:position.start(1)] + str(line) + detail[position.end(1):]
                    detail = f'{original}:{line}: {detail}'
            raise GerberError(f'Cannot render fabrication artwork: {detail}') from exc

    # Check resulting extents too. Apertures and repeat offsets may extend
    # beyond the supplied drawing points even when all centres are in range.
    top = layout.top_cell()
    if top:
        for i, (source, _) in enumerate(streams, 1):
            box = top.bbox(layout.layer(i, 0))
            if not box.empty() and not all(is_supported_native_coordinate(n)
                                           for n in (box.left, box.right, box.bottom, box.top)):
                raise GerberError(f'{source}: geometry outside the supported artwork grid')
    return layout


def read_artwork(path: Path, *, mappings: Optional[Mapping[str, FileMapping]] = None) -> BoardArtwork:
    """Read one two-, four- or six-layer job. Mapping keys are paths relative to its directory or ZIP root.

    The third-party job and its original files remain untouched. Only attribute-neutral artwork
    enters KLayout's compositor (KLayout/klayout#2579). Original attribute events and source offsets
    remain available in files for electrical reconstruction. Drill/rout inputs are inventoried here.
    """
    files, ignored, job = inventory(Path(path), mappings or {})
    layers = [item for item in files if item.function.split(',')[0] in ('Copper', 'Profile', 'Soldermask')]
    source_lines: List[List[int]] = [[] for _ in layers]
    streams = [(item.path, normalized_artwork(item.text, item.path, item.function.startswith('Profile'),
                                             source_lines=source_lines[index]))
               for index, item in enumerate(layers)]
    import klayout.db as kdb
    layout = render_images(streams, GRID_UM, source_lines=source_lines)
    top = layout.top_cell()
    if top is None:
        raise _PackageError(path, 'KLayout returned no board geometry')
    profile_index = next(i for i, item in enumerate(layers, 1) if item.function.startswith('Profile'))
    profile_file = layers[profile_index - 1]
    if profile_file.polarity != 'Positive':
        raise GerberError(f'{profile_file.path}: expected a positive board profile')
    outline = _profile(top.shapes(layout.layer(profile_index, 0)), profile_file.path)
    copper: Dict[int, kdb.Region] = {}
    masks: Dict[str, kdb.Region] = {}
    for i, item in enumerate(layers, 1):
        fields = item.function.split(',')
        if fields[0] == 'Profile':
            continue
        image = kdb.Region(top.begin_shapes_rec(layout.layer(i, 0))).merged()
        if not image.is_empty() and (outline & image).is_empty():
            raise GerberError(f'{item.path}: image is disjoint from board profile, check layer registration')
        material = outline - image if item.polarity == 'Negative' else outline & image
        if fields[0] == 'Copper':
            copper[int(fields[1][1:])] = material
        else:
            masks[fields[1]] = material
    return BoardArtwork(outline, copper, masks, files, ignored, GRID_UM, job)
