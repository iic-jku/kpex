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
The parts of the capacitances that extraction results add, with their geometry, which the results themselves
don't keep: for the tests of the parts, e.g. of how the exclusion markers clip them
"""

from dataclasses import dataclass, field
from typing import List

from kpex.rcx25.extraction_results import CellExtractionResults, OverlapCap, SideOverlapCap, SidewallCap


@dataclass
class RecordingCellExtractionResults(CellExtractionResults):
    """
    Extraction results that record each part of a capacitance they add, in the order they add them
    """
    overlap_parts: List[OverlapCap] = field(default_factory=list, init=False)
    sidewall_parts: List[SidewallCap] = field(default_factory=list, init=False)
    sideoverlap_parts: List[SideOverlapCap] = field(default_factory=list, init=False)

    def add_overlap_part(self, part: OverlapCap):
        self.overlap_parts.append(part)
        super().add_overlap_part(part)

    def add_sidewall_part(self, part: SidewallCap):
        self.sidewall_parts.append(part)
        super().add_sidewall_part(part)

    def add_sideoverlap_part(self, part: SideOverlapCap):
        self.sideoverlap_parts.append(part)
        super().add_sideoverlap_part(part)
