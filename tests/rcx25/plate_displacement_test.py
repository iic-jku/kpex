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
"""Finite-plate capacitances and changes near coincident edges (issue #729)."""

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import klayout.db as kdb
import numpy as np
import pytest

from kpex.klayout.lvsdb_extractor import KLayoutExtractionContext
from kpex.pdk_config import PDK
from kpex.rcx25.extraction_results import NetCoupleKey
from kpex.rcx25.extractor import RCX25Extractor
from kpex.rcx25.pex_mode import PEXMode
from kpex.tech_info import TechInfo
from tests.common.numeric_assertions import approx


ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / 'testdata/rcx25/sky130A/plate_displacement'
ALIGNED_3X9 = (ROOT / 'examples/calibration/sky130-overlap/evidence/palace-eight-rectangles'
               / 'cases/plate_3x9/reference/terminal-C.csv')
# Lower plate A stays at [0, width]. Multipliers for the motion of the left
# and right boundaries of upper plate B, in units of the test displacement.
EDGE_MOTION = {'aligned': (0, 0), 'extended': (0, 1), 'retracted': (0, -1), 'translated': (1, 1)}
PAIRS = (('A', 'B'), ('A', 'subs'), ('B', 'subs'))
BUDGET_AF = 10.0  # Absolute model error budget used in the two finite-plate studies.


def extract_plate_capacitances_ff(tech: TechInfo, width: int, shift: int, motion: str, report_path: Path, *,
                                 scale_ratio_to_fit_halo: bool) -> Tuple[Dict[NetCoupleKey, float], str]:
    """Extract two isolated nets at 1 nm DBU with the actual substrate and fringe halo."""
    layout = kdb.Layout()
    layout.dbu = 0.001
    top = layout.create_cell('plates')
    left, right = EDGE_MOTION[motion]
    boxes = (kdb.Box(0, 0, width, 9000), kdb.Box(left * shift, 0, width + right * shift, 9000))
    drawings = [layout.layer(*tech.gds_pair(layer)) for layer in ('met1', 'met2')]
    for drawing, box in zip(drawings, boxes):
        top.shapes(drawing).insert(box)

    lvsdb = kdb.LayoutVsSchematic(kdb.RecursiveShapeIterator(layout, top, []))
    conductors = [lvsdb.make_polygon_layer(drawing, name)
                  for drawing, name in zip(drawings, ('met1_con', 'met2_con'))]
    for conductor in conductors:
        lvsdb.connect(conductor)
    lvsdb.extract_netlist()
    for conductor, box, name in zip(conductors, boxes, ('A', 'B')):
        lvsdb.probe_net(conductor, box.center()).name = name

    context = KLayoutExtractionContext.prepare_extraction(lvsdb, top.name, tech, blackbox_devices=False)
    extractor = RCX25Extractor(pex_context=context, pex_mode=PEXMode.CC,
                               scale_ratio_to_fit_halo=scale_ratio_to_fit_halo,
                               delaunay_amax=0.0, delaunay_b=0.5, tech_info=tech,
                               report_path=str(report_path), report_caps=False)
    return extractor.extract().summarize().capacitances, context.substrate_net_name


def extract_pairs_af(tech: TechInfo, width: int, shift: int, motion: str, report_path: Path) -> np.ndarray:
    measured_ff, substrate = extract_plate_capacitances_ff(tech, width, shift, motion, report_path,
                                                          scale_ratio_to_fit_halo=True)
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


@dataclass
class PlateStudy:
    width: int
    extracted: Dict[str, np.ndarray]
    palace: Dict[str, np.ndarray]
    cartesian: Dict[str, np.ndarray]
    signed_translations: Dict[int, np.ndarray]


@pytest.fixture(scope='module')
def nominal_technology() -> TechInfo:
    return TechInfo.from_catalog(PDK.SKY130A.config.tech_catalog_path, None, scenario_id='nominal')


@pytest.fixture(scope='module')
def magic_plate_technology(nominal_technology: TechInfo) -> TechInfo:
    # Freeze the inputs to the MAGIC run independently of subsequent PDK calibration.
    tech = deepcopy(nominal_technology.tech)
    tech.process_parasitics.side_halo = 8.0
    caps = tech.process_parasitics.capacitance
    overlap = {(r.top_layer_name, r.bottom_layer_name): r for r in caps.overlaps}
    fringe = {(r.in_layer_name, r.out_layer_name): r for r in caps.sideoverlaps}
    overlap['met2', 'met1'].capacitance = 147.570
    fringe['met2', 'met1'].capacitance = 57.285
    fringe['met1', 'met2'].capacitance = 47.240
    return TechInfo(tech, dielectric_filter=None)


# Mutual capacitances in aF from MAGIC .ext records. Single-edge cases exercise
# each directional coefficient separately. Mirroring catches a missing edge.
@pytest.mark.parametrize('width,shift,motion,magic_af', [
    (1000, 0, 'aligned', 1328.13),
    (1000, 540, 'extended', 1601.61),
    (1000, 540, 'retracted', 942.574),
    (1000, 540, 'translated', 1216.06),
    (1000, -540, 'translated', 1216.06),
    (3000, 0, 'aligned', 3984.39),
    (3000, 5, 'translated', 3986.59),
    (3000, -5, 'translated', 3986.59),
    (3000, 200, 'extended', 4128.72),
    (3000, 200, 'retracted', 3893.78),
    (3000, 200, 'translated', 4038.10),
    (3000, -200, 'translated', 4038.10),
    (6000, 0, 'aligned', 7968.78),
    (6000, 540, 'extended', 8242.26),
    (6000, 540, 'retracted', 7583.22),
    (6000, 540, 'translated', 7856.71),
    (6000, -540, 'translated', 7856.71),
])
def test_mutual_plate_capacitance_matches_magic(magic_plate_technology: TechInfo, tmp_path: Path,
                                               width: int, shift: int, motion: str, magic_af: float):
    measured_ff, _ = extract_plate_capacitances_ff(magic_plate_technology, width, shift, motion,
                                                  tmp_path / 'plate.rdb', scale_ratio_to_fit_halo=False)
    mutual_af = 1000 * measured_ff[NetCoupleKey('A', 'B').normed()]
    # MAGIC uses 0.6366 for 2/pi (under 0.019 aF on the largest fringe term
    # here) and prints six significant digits (up to 0.005 aF of rounding).
    assert mutual_af == pytest.approx(magic_af, rel=0, abs=0.025)


@pytest.fixture(scope='module', params=[(1000, 540), (3000, 200), (6000, 540)],
                ids=['1um-shift540nm', '3um-shift200nm', '6um-shift540nm'])
def plates(request: pytest.FixtureRequest, nominal_technology: TechInfo,
           tmp_path_factory: pytest.TempPathFactory) -> PlateStudy:
    width, shift = request.param
    directory = EVIDENCE / f'w{width}'
    reports = tmp_path_factory.mktemp(f'plates_{width}')
    extracted = {motion: extract_pairs_af(nominal_technology, width, shift, motion, reports / f'{motion}.rdb')
                 for motion in EDGE_MOTION}
    palace = {motion: palace_pairs_af(ALIGNED_3X9 if (width, motion) == (3000, 'aligned')
                                      else directory / f'{motion}.csv') for motion in EDGE_MOTION}
    cartesian = cartesian_pairs_af(directory / 'cartesian.txt', shift)
    for reference in (palace, cartesian):
        for values in reference.values():
            assert values.shape == (len(PAIRS),) and np.all(np.isfinite(values)) and np.all(values > 0)
    translations = {0: extracted['aligned'], shift: extracted['translated']}
    offsets = (-shift, -50, -5, 5, 50) if width == 3000 else (-shift,)
    for offset in offsets:
        translations[offset] = extract_pairs_af(nominal_technology, width, offset, 'translated',
                                                 reports / f'shift_{offset}.rdb')
    return PlateStudy(width, extracted, palace, cartesian, translations)


class PlateCapacitanceMismatch(AssertionError):
    """Only physical discrepancies can be expected failures for #729."""


KNOWN_MISMATCH = pytest.mark.xfail(strict=True, raises=PlateCapacitanceMismatch,
                                   reason='#729: production plate capacitance disagrees with the 3D response')

# Each entry identifies an observed failure. A passing pair stays an active
# regression even when another pair for the same geometry is a known miss.
ALL_STUDIED_PAIRS = {1000: PAIRS, 3000: PAIRS, 6000: PAIRS}
KNOWN_TOTAL_MISSES = {
    'aligned': ALL_STUDIED_PAIRS,
    'extended': ALL_STUDIED_PAIRS,
    'retracted': {1000: PAIRS, 3000: (('A', 'B'), ('A', 'subs')), 6000: PAIRS},
    'translated': ALL_STUDIED_PAIRS,
}
KNOWN_CHANGE_MISSES = {
    'extended': ALL_STUDIED_PAIRS,
    'retracted': ALL_STUDIED_PAIRS,
    'translated': {1000: (('A', 'B'), ('A', 'subs')), 3000: (('A', 'B'),),
                   6000: (('A', 'B'), ('A', 'subs'))},
}


@pytest.mark.parametrize('pair', PAIRS, ids=['met1-met2', 'met1-substrate', 'met2-substrate'])
@pytest.mark.parametrize('motion,change', [(motion, False) for motion in EDGE_MOTION]
                         + [(motion, True) for motion in ('extended', 'retracted', 'translated')],
                         ids=['aligned', 'extended', 'retracted', 'translated',
                              'extension-change', 'retraction-change', 'translation-change'])
def test_finite_plate_coupling(plates: PlateStudy, pair: Tuple[str, str], motion: str, change: bool,
                               request: pytest.FixtureRequest):
    index = PAIRS.index(pair)

    def observable(values: Dict[str, np.ndarray]) -> float:
        value = values[motion][index]
        return value - values['aligned'][index] if change else value

    actual = observable(plates.extracted)
    lower, upper = sorted((observable(plates.palace), observable(plates.cartesian)))
    # Each solver supplies its own aligned reference for a change. The interval
    # retains their observed spread before applying the study's model budget.
    misses = KNOWN_CHANGE_MISSES if change else KNOWN_TOTAL_MISSES
    if pair in misses.get(motion, {}).get(plates.width, ()):
        request.applymarker(KNOWN_MISMATCH)
    # A resolved direction matters even for small substrate changes where the
    # absolute budget would admit a zero response or a change of the wrong sign.
    wrong_direction = change and ((lower > 0 and actual <= 0) or (upper < 0 and actual >= 0))
    if wrong_direction or not lower - BUDGET_AF <= actual <= upper + BUDGET_AF:
        raise PlateCapacitanceMismatch(
            f'{motion} {pair} {"change" if change else "total"}: extracted {actual:.3f} aF, '
            f'3D references [{lower:.3f}, {upper:.3f}] aF, budget {BUDGET_AF:g} aF')


@pytest.mark.parametrize('pair', [('A', 'B'), ('B', 'subs')], ids=['met1-met2', 'met2-substrate'])
def test_upper_plate_gains_coupling_on_extension_and_loses_it_on_retraction(plates: PlateStudy, pair: Tuple[str, str]):
    # Signs already reproduced by the extractor stay covered while several of
    # their magnitudes are known misses. The two measured changes are independent.
    index = PAIRS.index(pair)
    assert (plates.extracted['retracted'][index] < plates.extracted['aligned'][index]
            < plates.extracted['extended'][index])


def test_mirrored_translations_preserve_all_three_couplings(plates: PlateStudy):
    # A missing edge on one side also affects the two substrate couplings.
    for offset, values in plates.signed_translations.items():
        if offset > 0:
            assert values == approx(plates.signed_translations[-offset], rel=1e-12)


def test_mutual_capacitance_decreases_on_both_sides_of_alignment(plates: PlateStudy, request: pytest.FixtureRequest):
    # The 5/50/200 nm sequence at the original 3 µm width catches a correction
    # applied only at zero. A 10 aF absolute budget alone cannot resolve 5 nm.
    if plates.width == 3000:
        request.applymarker(KNOWN_MISMATCH)
    for sign in (-1, 1):
        distances = sorted(abs(d) for d in plates.signed_translations if sign * d > 0)
        values = [plates.signed_translations[sign * d][0] for d in [0, *distances]]
        for index, (inner, outer) in enumerate(zip(values, values[1:])):
            if outer >= inner:
                raise PlateCapacitanceMismatch(
                    f'At {sign * distances[index]} nm, mutual capacitance {outer:.3f} aF '
                    f'should be below the previous {inner:.3f} aF')
