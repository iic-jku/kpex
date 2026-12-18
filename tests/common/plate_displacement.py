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
"""Finite-plate layouts and field references shared by #729 and candidate review."""

from pathlib import Path
from typing import Dict, Optional, Tuple

import klayout.db as kdb
import numpy as np

from kpex.klayout.extraction_geometry import extraction_geometry_regions
from kpex.klayout.lvsdb_extractor import KLayoutExtractionContext
from kpex.rcx25.exclusion import Exclusions
from kpex.rcx25.extraction_results import ExtractionResults, NetCoupleKey
from kpex.rcx25.extractor import RCX25Extractor, prepare_exclusions
from kpex.rcx25.pex_mode import PEXMode
from kpex.tech_info import TechInfo
from tests.common.calibration_study_evidence import STUDY_ROOT


ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / 'testdata/rcx25/sky130A/plate_displacement'
ALIGNED_3X9 = (STUDY_ROOT / 'overlap/evidence/palace-eight-rectangles'
               / 'cases/plate_3x9/reference/terminal-C.csv')
# Lower plate A stays at [0, width]. Multipliers for the motion of the left
# and right boundaries of upper plate B, in units of the test displacement.
EDGE_MOTION = {'aligned': (0, 0), 'extended': (0, 1), 'retracted': (0, -1), 'translated': (1, 1)}
PAIRS = (('A', 'B'), ('A', 'subs'), ('B', 'subs'))
BUDGET_AF = 10.0  # Absolute model error budget used in the two finite-plate studies.
NOMINAL_HALO_UM = 8.0
WIDTH_SHIFT_NM = ((1000, 540), (3000, 200), (6000, 540))


def two_plates_extraction(tech: TechInfo, shapes: Tuple[kdb.Polygon, kdb.Polygon],
                          probes: Tuple[kdb.Point, kdb.Point], report_path: Path, *,
                          scale_ratio_to_fit_halo: bool, marker: Optional[kdb.Box] = None
                          ) -> Tuple[ExtractionResults, str]:
    """Extract the plates A on met1 and B on met2 at 1 nm DBU, as nets of their own, with their capacitances by kind."""
    context = KLayoutExtractionContext.from_isolated_plates(tech, 0.001, {
        'A': ('met1_con', shapes[0], probes[0]),
        'B': ('met2_con', shapes[1], probes[1]),
    })
    geometry = extraction_geometry_regions(context)
    exclusions = None
    if marker is not None:
        exclusions = Exclusions.from_region(kdb.Region(marker), substrate_layer_name=tech.internal_substrate_layer_name)
        prepare_exclusions(exclusions, geometry)
    extractor = RCX25Extractor(geometry=geometry, recorded_technology=None, pex_mode=PEXMode.CC,
                               scale_ratio_to_fit_halo=scale_ratio_to_fit_halo,
                               report_path=str(report_path), report_caps=False, exclusions=exclusions)
    return extractor.extract(), context.substrate_net_name


def extract_two_plates(tech: TechInfo, shapes: Tuple[kdb.Polygon, kdb.Polygon],
                       probes: Tuple[kdb.Point, kdb.Point], report_path: Path, *,
                       scale_ratio_to_fit_halo: bool, marker: Optional[kdb.Box] = None
                       ) -> Tuple[Dict[NetCoupleKey, float], str]:
    results, substrate = two_plates_extraction(tech, shapes, probes, report_path,
                                               scale_ratio_to_fit_halo=scale_ratio_to_fit_halo, marker=marker)
    return results.summarize().capacitances, substrate


def extract_pairs_af(tech: TechInfo, width: int, shift: int, motion: str, report_path: Path, *,
                     scale_ratio_to_fit_halo: bool) -> np.ndarray:
    """Extract two isolated nets at 1 nm DBU with the actual substrate and fringe halo."""
    left, right = EDGE_MOTION[motion]
    a = kdb.Box(0, 0, width, 9000)
    b = kdb.Box(left * shift, 0, width + right * shift, 9000)
    measured_ff, substrate = extract_two_plates(tech, (kdb.Polygon(a), kdb.Polygon(b)), (a.center(), b.center()),
                                                report_path, scale_ratio_to_fit_halo=scale_ratio_to_fit_halo)
    keys = [NetCoupleKey(a, substrate if b == 'subs' else b).normed() for a, b in PAIRS]
    assert set(measured_ff) == set(keys)
    values = np.array([1000 * measured_ff[key] for key in keys])
    assert np.all(np.isfinite(values)) and np.all(values > 0)
    return values


def palace_pairs_af(path: Path) -> np.ndarray:
    # Solver rows and columns are 1: subs, 2: A, 3: B. Positive circuit
    # capacitance is the negative Maxwell off-diagonal, in F in this file.
    matrix = np.loadtxt(path, skiprows=1, delimiter=',', encoding='utf-8')
    assert matrix.shape == (3, 4)
    np.testing.assert_array_equal(matrix[:, 0], [1, 2, 3])
    energy_f = matrix[:, 1:]
    np.testing.assert_array_equal(energy_f, energy_f.T)
    return -1e18 * np.array([energy_f[1, 2], energy_f[1, 0], energy_f[2, 0]])


def cartesian_pairs_af(path: Path, shift: int) -> Dict[str, np.ndarray]:
    # The grid log records positive A–B, A–subs and B–subs in aF.
    motions = {('edge', 0): 'aligned', ('edge', shift): 'extended',
               ('edge', -shift): 'retracted', ('shift', shift): 'translated'}
    reference = {}
    lines = path.read_text(encoding='utf-8').splitlines()
    for line in lines:
        fields = line.split()
        if fields and fields[0] in ('edge', 'shift') and float(fields[2]) == 9:
            motion = motions.get((fields[0], int(fields[1])))
            if motion is not None:
                assert motion not in reference
                reference[motion] = np.array(fields[9:12], dtype=float)
    assert set(reference) == set(EDGE_MOTION)
    return reference


def plate_references_af(width: int, shift: int) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    directory = EVIDENCE / f'w{width}'
    palace = {motion: palace_pairs_af(ALIGNED_3X9 if (width, motion) == (3000, 'aligned')
                                      else directory / f'{motion}.csv') for motion in EDGE_MOTION}
    cartesian = cartesian_pairs_af(directory / 'cartesian.txt', shift)
    for reference in (palace, cartesian):
        for values in reference.values():
            assert values.shape == (len(PAIRS),) and np.all(np.isfinite(values)) and np.all(values > 0)
    return palace, cartesian


def plate_totals_af(technology: TechInfo, width: int, shift: int, reports: Path) -> Dict[str, np.ndarray]:
    return {motion: extract_pairs_af(technology, width, shift, motion, reports / f'{motion}.rdb',
                                     scale_ratio_to_fit_halo=True)
            for motion in EDGE_MOTION}


def observable_af(values: Dict[str, np.ndarray], motion: str, index: int, change: bool) -> float:
    # Each solver and each extraction supplies its own aligned reference.
    value = values[motion][index]
    return float(value - values['aligned'][index] if change else value)


def within_plate_budget(actual: float, lower: float, upper: float, change: bool) -> bool:
    # Preserve the resolved direction even when the absolute budget admits zero.
    wrong_direction = change and ((lower > 0 and actual <= 0) or (upper < 0 and actual >= 0))
    return not wrong_direction and lower - BUDGET_AF <= actual <= upper + BUDGET_AF
