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

"""
Rules for importing the `MAGIC` extraction rows of the bundled technologies.

Change a rule only with a reviewed import, and give its reason here. The corner tables of
the technology record the imported source and the projections applied after the import.
"""

from __future__ import annotations

from typing import Callable, Dict, List

from scripts.gen_tech_pb.magic_extraction import MagicExtractionRules, MagicOmission, MagicTypes


def _sky130a() -> MagicExtractionRules:
    metals = tuple((MagicTypes(f'allm{level}', f'metal{level}'), (f'met{level}',)) for level in range(1, 6))
    return MagicExtractionRules(
        style='ngspice',
        layers=(
            (MagicTypes('dnwell', 'dwell'), ('dnwell',)),
            (MagicTypes('pwell', 'well'), ('pwell',)),
            # The wells are separate KPEX layers with the same coefficients.
            (MagicTypes('nwell,pwell', 'well'), ('nwell', 'pwell')),
            # Source/drain diffusion before the diffusion projection of the corner tables. The
            # gates are below the poly, so the upstream rows over allactive (metal3) are the same layer.
            (MagicTypes('allactivenonfet', 'active'), ('diff',)),
            (MagicTypes('allactive', 'active'), ('diff',)),
            # KPEX extracts one poly layer: the conductor rows (*poly) and the rows of the
            # non-resistor poly below other conductors (allpolynonres) both apply to it.
            (MagicTypes('*poly', 'active'), ('poly',)),
            (MagicTypes('allpolynonres', 'active'), ('poly',)),
            (MagicTypes('allli', 'locali'), ('li1',)),
            *metals,
        ),
        omissions=(
            MagicOmission(('defaultareacap', 'dnwell', 'dwell'),
                          'KPEX has no deep n-well substrate row; the recipe leaves it as a TODO'),
            MagicOmission(('defaultareacap', 'nwell', 'well', 'dnwell', 'dwell'),
                          'KPEX has no n-well over deep n-well row; upstream notes that the value is not '
                          'from the PEX documents'),
        ),
    )


def _rules() -> Dict[str, Callable[[], MagicExtractionRules]]:
    return {'sky130A': _sky130a}


def technologies_with_magic_rules() -> List[str]:
    return sorted(_rules())


def magic_extraction_rules(technology_id: str) -> MagicExtractionRules:
    rules = _rules()
    if technology_id not in rules:
        raise ValueError(f"No MAGIC extraction rules for '{technology_id}'; "
                         f"available: {', '.join(technologies_with_magic_rules())}")
    return rules[technology_id]()
