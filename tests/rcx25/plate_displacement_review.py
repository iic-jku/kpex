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
"""Render the production response of a calibration review bundle against the #729 references."""

import argparse
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Tuple

from kpex.calibration.prepared_input import fitted_technology
from kpex.pdk_config import PDK
from kpex.tech_info import TechInfo
from tests.common.calibration_candidate import review_technologies
from tests.common.plate_displacement import (
    BUDGET_AF, EDGE_MOTION, NOMINAL_HALO_UM, PAIRS, WIDTH_SHIFT_NM,
    observable_af, plate_references_af, plate_totals_af, within_plate_budget,
)


def _technologies(bundle: Path) -> Tuple[TechInfo, TechInfo]:
    """
    The saved fields describe only the shipped stack and plate geometry, which the base of the review must have,
    unchanged in all data of capacitances (see fitted_technology), but it keeps its own identity
    """
    _, base, candidate = review_technologies(bundle)
    shipped = TechInfo.from_catalog(PDK.SKY130A.config.tech_catalog_path, None, scenario_id='nominal')
    if fitted_technology(base.tech) != fitted_technology(shipped.tech):
        raise ValueError('The displacement references require the shipped nominal sky130A technology')
    unchanged = deepcopy(candidate.tech)
    unchanged.process_parasitics.capacitance.CopyFrom(base.tech.process_parasitics.capacitance)
    if unchanged != base.tech or base.tech.process_parasitics.side_halo != NOMINAL_HALO_UM:
        raise ValueError('Only capacitance coefficients may differ for the displacement comparison')
    return base, candidate


def displacement_review(bundle: Path) -> str:
    """Compare totals and changes using each solver's own aligned value."""
    base, candidate = _technologies(bundle)
    lines = [
        '# Finite-plate comparison for `sky130A`',
        '',
        f'Nominal technology `{base.selection.resolved_technology_sha256}`',
        '',
        f'Review technology `{candidate.selection.resolved_technology_sha256}`',
        '',
        'Conductor `A` is the fixed `met1` plate. Conductor `B` is the moving `met2` plate. '
        'Both plates are 9 µm long. The common substrate is `subs`.',
        '',
        f'Values are in aF. The extractor uses `--scale y` and a side halo of `{NOMINAL_HALO_UM:g} µm`. '
        f'The budget extends the two-solver interval by {BUDGET_AF:g} aF on each side. '
        'Changes from alignment must also match any sign shared by both references. '
        'Residuals are prediction minus reference, in `Palace` / Cartesian order.',
    ]
    with TemporaryDirectory() as directory:
        for width, shift in WIDTH_SHIFT_NM:
            fields = plate_references_af(width, shift)
            predictions = []
            for label, tech in (('nominal', base), ('candidate', candidate)):
                reports = Path(directory) / str(width) / label
                reports.mkdir(parents=True)
                predictions.append(plate_totals_af(tech, width, shift, reports))
            lines.extend([
                '', f'## Width {width} nm, displacement {shift} nm', '',
                '| Motion | Pair | Quantity | `Palace` | Cartesian | Nominal | Residuals | Check | '
                'Candidate | Residuals | Check |',
                '|---|---|---|---:|---:|---:|---:|---|---:|---:|---|',
            ])
            for motion in EDGE_MOTION:
                for index, (first, second) in enumerate(PAIRS):
                    for change in ([False] if motion == 'aligned' else [False, True]):
                        palace, cartesian = (observable_af(v, motion, index, change) for v in fields)
                        lower, upper = sorted((palace, cartesian))
                        row = [motion, f'`{first}`–`{second}`', 'change' if change else 'total',
                               f'{palace:.3f}', f'{cartesian:.3f}']
                        for prediction in predictions:
                            value = observable_af(prediction, motion, index, change)
                            passed = within_plate_budget(value, lower, upper, change)
                            row.extend([f'{value:.3f}', f'{value - palace:+.3f} / {value - cartesian:+.3f}',
                                        'pass' if passed else 'miss'])
                        lines.append('| ' + ' | '.join(row) + ' |')
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle', type=Path, help='Review directory from kpex calibrate export-candidate')
    parser.add_argument('output', type=Path, help='New Markdown report')
    args = parser.parse_args()
    rendered = displacement_review(args.bundle)
    with args.output.open('x', encoding='utf-8') as output:
        output.write(rendered)
