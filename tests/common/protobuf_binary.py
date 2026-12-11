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

"""Binary protobuf as a newer schema writes it, built without that schema."""


def unknown_varint_field(number: int, value: int = 1) -> bytes:
    """
    A varint field, as binary protobuf encodes it, for messages that lack that field number.
    Merged into a message, it becomes an unknown field of that message.
    """
    encoded = bytearray()
    for varint in (number << 3, value):
        while varint > 0x7f:
            encoded.append(varint & 0x7f | 0x80)
            varint >>= 7
        encoded.append(varint)
    return bytes(encoded)
