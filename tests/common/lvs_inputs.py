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

"""The recorded inputs of an LVS run, for tests of the provenance of saved extraction inputs and results."""

from __future__ import annotations

from kpex_protobuf.kpex.klayout.lvs_input_fingerprint_pb2 import (
    FileFingerprint, LVSDeckFingerprint, LVSInputFingerprint,
)


def lvs_inputs(layout: FileFingerprint) -> LVSInputFingerprint:
    """
    :param layout: of which LVS ran
    :return: the inputs of the LVS run, with a deck of a script and a file it includes
    """
    return LVSInputFingerprint(
        format_version=1, pdk='sky130A', klayout_version='0.30.14', cell_name='nfet',
        deck=LVSDeckFingerprint(script_path='/pdk/lvs/sky130A.lvs',
                                sha256_by_relative_path={'sky130A.lvs': 'a' * 64, 'rules/devices.rb': 'b' * 64}),
        script_parameters={'lvs_sub': 'VSUBS'},
        layout=layout,
        schematic=FileFingerprint(path='/designs/nfet.spice', sha256='c' * 64))
