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

"""Resolve selected plugin-owned Any payload schemas from installed metadata."""

from importlib import metadata

from google.protobuf.message import Message
from google.protobuf.descriptor_pool import Default

from ..plugin_api.v1.protobuf import PROTOBUF_MESSAGE_ENTRY_POINT_GROUP


def register_protobuf_message(full_name: str):
    """Import only the class registered for this protobuf full name.

    Entry points refer to generated Message classes, not backend factories.
    Reading saved evidence therefore requires neither a mesher nor a solver.
    Unknown names, duplicate providers and mismatched descriptors are errors.
    """
    if full_name in ('kpex.fastercap.CalibrationControls', 'kpex.fastercap.CalibrationStatistics'):
        from kpex_protobuf.kpex.fastercap import calibration_pb2
        message_type = getattr(calibration_pb2, full_name.rsplit('.', 1)[-1])
    else:
        registrations = list(metadata.entry_points(group=PROTOBUF_MESSAGE_ENTRY_POINT_GROUP, name=full_name))
        if len(registrations) != 1:
            raise ValueError(f'Protobuf message {full_name!r} needs exactly one installed schema provider; '
                             f'found {len(registrations)}')
        entry = registrations[0]
        try:
            message_type = entry.load()
        except Exception as exc:
            raise ValueError(f'Cannot load protobuf message {full_name!r} from {entry.value!r}: {exc}') from exc
    if (not isinstance(message_type, type) or not issubclass(message_type, Message)
            or message_type.DESCRIPTOR.full_name != full_name):
        raise ValueError(f'Provider for {full_name!r} must export its generated protobuf Message class')

    try:
        descriptor = Default().FindMessageTypeByName(full_name)
    except KeyError as exc:
        raise ValueError(f'Provider for {full_name!r} did not register its generated protobuf schema') from exc
    if descriptor is not message_type.DESCRIPTOR:
        raise ValueError(f'Provider for {full_name!r} exports a different protobuf descriptor')
