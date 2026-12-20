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
The memory that repeated extractions in one process retain
"""

from __future__ import annotations

from collections import Counter
import ctypes
import gc
from pathlib import Path
import platform
from typing import *

import allure
import klayout.db as kdb

from kpex.kpex_cli import KpexCLI
from tests.common.cli_runner import run_cli
from tests.common.lvsdb_fixtures import lvsdb_fixture_path
from tests.common.pdk_test_config import PDKName, PDKTestConfig


class MallInfo2(ctypes.Structure):
    """glibc's struct mallinfo2"""
    _fields_ = [(name, ctypes.c_size_t) for name in ('arena', 'ordblks', 'smblks', 'hblks', 'hblkhd',
                                                      'usmblks', 'fsmblks', 'uordblks', 'fordblks', 'keepcost')]


def glibc_heap_in_use() -> Optional[int]:
    """
    :return: the bytes allocated with glibc's malloc, also by KLayout, None without glibc's mallinfo2 (2.33)
    """
    if platform.libc_ver()[0] != 'glibc':
        return None
    mallinfo2 = getattr(ctypes.CDLL(None), 'mallinfo2', None)
    if mallinfo2 is None:
        return None
    mallinfo2.restype = MallInfo2
    info = mallinfo2()
    return info.uordblks + info.hblkhd


def live_objects() -> Counter:
    """
    :return: the numbers of objects of KPEX, KLayout and protobuf that gc tracks, by type
    """
    counts = Counter()
    for o in gc.get_objects():
        # NOTE: not a str for a type that gives its instances a __module__, e.g. Cython's metatype
        module = type(o).__module__
        if isinstance(module, str) and module.startswith(('kpex', 'klayout', 'google')):
            counts[f'{module}.{type(o).__qualname__}'] += 1
    return counts


@allure.parent_suite('Unit Tests')
@allure.tag('KPEX/2.5D', 'Memory')
def test_repeated_extractions_retain_no_memory_of_their_own(tmp_path: Path):
    # The first run fills the caches of the process, e.g. of protobuf descriptors.
    # Two more runs must keep no objects, and with glibc, no more memory than KLayout's
    # LVS database reader retains with each read (#950).
    pdk = PDKTestConfig(PDKName.IHP_SG13G2)
    lvsdb_path = lvsdb_fixture_path(pdk.name, pdk.gds_path('nmos_diode2', 'nmos_diode2.gds.gz'))

    def extract(run: int):
        code, output = run_cli(KpexCLI().main, ['kpex', 'extract', '--pdk', pdk.name, '--2.5D', '--mode', 'CC',
                                                '--lvsdb', lvsdb_path, '--out-dir', str(tmp_path / f'run{run}')])
        assert code == 0, output
        gc.collect()

    def read_lvsdb():
        lvsdb = kdb.LayoutVsSchematic()
        lvsdb.read(lvsdb_path)
        del lvsdb
        gc.collect()

    read_lvsdb()
    before_read = glibc_heap_in_use()
    read_lvsdb()
    after_read = glibc_heap_in_use()

    extract(0)
    objects = live_objects()
    start = glibc_heap_in_use()
    runs = 2
    for run in range(1, runs + 1):
        extract(run)
    end = glibc_heap_in_use()

    assert not live_objects() - objects
    if start is not None:
        # KLayout 0.30.14 retains about 300 KiB with each read of this database: an extraction reads it once.
        # The margin is for allocations that don't depend on the design, such as the log records that
        # pytest keeps: about 35 KiB per run
        read_retains = after_read - before_read
        margin = 128 * 1024
        growth = (end - start) / runs
        assert growth <= read_retains + margin, \
            (f"{growth / 1024:.0f} KiB per run, of which one read of the LVS database "
             f"retains {read_retains / 1024:.0f} KiB")
