#
# --------------------------------------------------------------------------------
# SPDX-FileCopyrightText: 2024-2025 Martin Jan Köhler and Harald Pretl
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
import gc
import sys
from typing import Final

from .util.stdio import use_utf8_stdio

# NOTE: of new objects before Python looks for garbage. By default (700 or 2000, depending on the version), it does so
#       thousands of times while the results grow, and finds next to nothing. A higher one than this takes more memory
_GARBAGE_COLLECTION_THRESHOLD: Final[int] = 100_000

def main():
    # NOTE: here, as the garbage collection of a program that imports KPEX is up to that program
    gc.set_threshold(_GARBAGE_COLLECTION_THRESHOLD, *gc.get_threshold()[1:])

    # NOTE: not in the processes that share the extraction, each of which imports this module
    from .kpex_cli import KpexCLI

    use_utf8_stdio()
    cli = KpexCLI()
    cli.main(sys.argv)

if __name__ == '__main__':
    main()

