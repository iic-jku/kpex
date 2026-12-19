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
Checks of a resistance extraction request (`kpex.request.RExtractionRequest`) from whichever producer,
e.g. read from a saved PEX input. They need no KLayout bindings
"""

from kpex.rcx25.r._materials import RExtractionTechError, check_layers
from kpex.util.number_range import POSITIVE_NUMBER
from kpex_protobuf.kpex.request.pex_request_pb2 import RExtractionRequest


def check_request(request: RExtractionRequest):
    """
    Checks a resistance extraction request before an extraction uses it

    :raises RExtractionTechError: where the request violates its contract
    """
    if request.database_unit_um not in POSITIVE_NUMBER:
        raise RExtractionTechError(
            f"database unit {POSITIVE_NUMBER.error_message(f'{request.database_unit_um} µm')}")
    check_layers(request.layers)
    conductor_ids = {c.layer.id for c in request.layers.conductors}
    for connection in request.tap_connections:
        if connection.conductor.id not in conductor_ids:
            raise RExtractionTechError(f"tap connection of layer {connection.tap_layer.id} "
                                       f"({connection.tap_layer.lvs_layer_name or '?'}): "
                                       f"its layer {connection.conductor.id} is no conductor")
