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

"""Portable surface summaries of exported FasterCap and ASCII STL geometry."""

import math
from pathlib import Path
from typing import Dict, List, Mapping, Tuple

Point = Tuple[float, float, float]


def exported_surface_summary(files: Mapping[str, str]) -> Dict[str, Tuple[float, ...]]:
    """Keep physical surfaces independent of triangulation and facet ordering.

    Per file: bounding box, total area and oriented volume integral. Horizontal
    area is also retained per z plane and orientation, so a misplaced interface
    cannot hide behind an unchanged overall area and bounding box.
    """
    result = {}
    for name, text in sorted(files.items()):
        triangles: List[List[Point]] = []
        if name.endswith('.geo'):
            for line in text.splitlines():
                words = line.split()
                if words and words[0] == 'T':
                    values = list(map(float, words[2:11]))
                    triangles.append([tuple(values[i:i+3]) for i in (0, 3, 6)])
        elif name.endswith('.stl'):
            vertices = [tuple(map(float, line.split()[1:])) for line in text.splitlines()
                        if line.strip().startswith('vertex ')]
            assert len(vertices) % 3 == 0, name
            triangles = [vertices[i:i+3] for i in range(0, len(vertices), 3)]
        else:
            continue
        assert triangles, name
        points = [p for triangle in triangles for p in triangle]
        areas, volumes = [], []
        planes: Dict[Tuple[float, int], List[float]] = {}
        for a, b, c in triangles:
            u, v = [b[i]-a[i] for i in range(3)], [c[i]-a[i] for i in range(3)]
            cross = (u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0])
            area = math.sqrt(sum(x*x for x in cross)) / 2
            areas.append(area)
            volumes.append(sum(a[i]*cross[i] for i in range(3))/6)
            if a[2] == b[2] == c[2]:
                planes.setdefault((a[2], 1 if cross[2] > 0 else -1), []).append(area)
        result[name] = tuple(min(p[i] for p in points) for i in range(3)) + tuple(
            max(p[i] for p in points) for i in range(3)) + (math.fsum(areas), math.fsum(volumes))
        for (z, sign), values in sorted(planes.items()):
            result[f'{name}@z={z:.12g},normal={sign}'] = (math.fsum(values),)
    return result


def read_surface_reference(path: Path) -> Dict[str, Tuple[float, ...]]:
    return {parts[0]: tuple(map(float, parts[1:]))
            for line in path.read_text(encoding='utf-8').splitlines()
            if line and not line.startswith('#') and (parts := line.split('\t'))}
