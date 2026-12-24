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

from pathlib import Path

import allure
import pytest

from kpex.magic.magic_ext_data_structures import Alias, Device, DeviceType, Node, Port, ResNode, Resistor
from kpex.magic.magic_ext_file_parser import (
    parse_magic_ext_file, parse_magic_pex_run, parse_magic_res_ext_file,
)


@allure.parent_suite('Unit Tests')
@allure.tag('MAGIC', 'Parser')
class TestMagicExtFileParser:
    def test_ports_nodes_and_substrate_preserve_names_and_signed_coordinates(self, tmp_path: Path):
        path = tmp_path / 'chip.ext'
        path.write_text(
            'timestamp 123456\n'
            'scale 1 1 1\n'
            '  port "VDD" 2 -600 800 500 1000 m1  \n'
            'port "VSS" 3 -600 -500 500 700 m2\n'
            'node "VDD" 12 34 -500 900 m1 0 0\n'
            'substrate "VSUBS" 0 56 -20 -30 pwell 0 0\n', encoding='utf-8')
        data = parse_magic_ext_file(path)
        assert data.path == path
        assert data.ports == [Port('VDD', -600, 800, 500, 1000, 'm1'),
                              Port('VSS', -600, -500, 500, 700, 'm2')]
        assert data.nodes == [Node('VDD', 12, 34, -500, 900, 'm1'),
                              Node('VSUBS', 0, 56, -20, -30, 'pwell')]
        assert data.devices == []

    # A bus, a label in a subcell, a net that MAGIC named, and characters that end a word elsewhere
    @pytest.mark.parametrize('name', ['bl[0]', 'row_1.conn_0.bl', 'w_n600_0#', 'gnd!', 'a/b', 'x<1>', 'o p', '1'])
    def test_records_of_any_name_are_read(self, tmp_path: Path, name: str):
        path = tmp_path / 'chip.ext'
        path.write_text(
            f'port "{name}" 5 0 0 28 28 m1\n'
            f'node "{name}" 357 1.21995e+06 79972 0 m1 0 0\n'
            f'equiv "{name}" "other"\n'
            f'equiv "other" "{name}"\n', encoding='utf-8')
        data = parse_magic_ext_file(path)
        assert data.ports == [Port(name, 0, 0, 28, 28, 'm1')]
        assert data.nodes == [Node(name, 357, 1.21995e+06, 79972, 0, 'm1')]
        assert data.aliases == [Alias(name, 'other'), Alias('other', name)]

        path = tmp_path / 'chip.res.ext'
        path.write_text(
            f'rnode "{name}" 0 10993.5 0 0 0\n'
            f'rnode "{name}.n1" 0 -1.0993e+06 79972 0 0\n'
            f'resist "{name}" "{name}.n1" 357.018\n'
            f'resist "{name}.n1" "{name}" 1.5e+06\n', encoding='utf-8')
        data = parse_magic_res_ext_file(path)
        assert data.rnodes == [ResNode(name, 0, 10993.5, 0, 0), ResNode(f'{name}.n1', 0, -1.0993e+06, 79972, 0)]
        assert data.resistors == [Resistor(name, f'{name}.n1', 357.018), Resistor(f'{name}.n1', name, 1.5e+06)]

    def test_labels_that_are_not_utf_8_stay_apart(self, tmp_path: Path):
        # MAGIC writes the bytes of the layout. Names that look alike would short separate nets: µ and ° in Latin-1,
        # a label with the characters of an escape, and µ in UTF-8
        labels = [b'\xb5', b'\xb0', br'\xb5', br'\udcb5', b'\xc2\xb5']
        path = tmp_path / 'chip.ext'
        path.write_bytes(b''.join(b'port "%s" 1 0 0 10 10 m1\nnode "%s" 5 595.85 800 0 m1 0 0\n'
                                  b'equiv "%s" "conn_0.%s"\n' % (label, label, label, label) for label in labels))
        data = parse_magic_ext_file(path)
        names = [port.net for port in data.ports]
        assert len(set(names)) == len(labels) and names[-1] == 'µ'
        assert [node.net for node in data.nodes] == names
        assert [(alias.net, alias.name) for alias in data.aliases] == [(name, f'conn_0.{name}') for name in names]

        path = tmp_path / 'chip.res.ext'
        path.write_bytes(b''.join(b'rnode "%s" 0 1 2 3 0\nresist "%s" "B" 1.5\n' % (label, label) for label in labels))
        data = parse_magic_res_ext_file(path)
        assert [node.name for node in data.rnodes] == [resistor.node1 for resistor in data.resistors] == names

    # The classes that MAGIC 8.3.715 writes after "device", and one that a later version may add
    @pytest.mark.parametrize('device_type', [
        'mosfet', 'asymmetric', 'bjt', 'devres', 'devcap', 'devcaprev', 'vsource', 'diode', 'pdiode', 'ndiode',
        'subckt', 'rsubckt', 'msubckt', 'csubckt', 'dsubckt', 'veriloga', 'memristor',
    ])
    def test_device_records_preserve_type_model_and_bounds(self, tmp_path: Path, device_type: str):
        path = tmp_path / 'device.ext'
        path.write_text(f'device {device_type} test_model -100 -200 300 400 0 0\n', encoding='utf-8')
        data = parse_magic_ext_file(path)
        assert data.devices == [Device(device_type, 'test_model', -100, -200, 300, 400)]
        assert isinstance(data.devices[0].device_type, DeviceType) == (device_type != 'memristor')
        assert data.ports == []
        assert data.nodes == []

    def test_resistance_records_preserve_dotted_names_and_values(self, tmp_path: Path):
        path = tmp_path / 'chip.res.ext'
        path.write_text(
            'timestamp 123456\n'
            'rnode "wire.n1" 0 -12 -100 200 0\n'
            'rnode "wire.n1" 0 15 300 -400 0\n'
            'rnode "wire.n2" 0 0 500 600 0\n'
            'resist "wire.n1" "wire.n2" 12.75\n'
            'resist "wire.n2" "wire.n1" 0.125\n', encoding='utf-8')
        data = parse_magic_res_ext_file(path)
        assert data.path == path
        assert data.rnodes == [ResNode('wire.n1', 0, -12, -100, 200),
                               ResNode('wire.n1', 0, 15, 300, -400),
                               ResNode('wire.n2', 0, 0, 500, 600)]
        assert data.resistors == [Resistor('wire.n1', 'wire.n2', 12.75),
                                  Resistor('wire.n2', 'wire.n1', 0.125)]
        assert data.rnodes_by_name('wire.n1') == data.rnodes[:2]
        assert data.rnodes_by_name('missing') == []

    def test_run_pairs_main_and_resistance_files_by_cell_name(self, tmp_path: Path):
        (tmp_path / 'chip.v1.ext').write_text('port "A" 1 0 0 10 10 m1\n', encoding='utf-8')
        (tmp_path / 'chip.v1.res.ext').write_text('resist "A" "B" 2.5\n', encoding='utf-8')
        (tmp_path / 'other.ext').write_text('port "B" 1 20 20 30 30 m2\n', encoding='utf-8')
        (tmp_path / 'orphan.res.ext').write_text('resist "C" "D" 99.0\n', encoding='utf-8')
        (tmp_path / 'notes.txt').write_text('ignored', encoding='utf-8')
        run = parse_magic_pex_run(tmp_path)
        assert run.run_dir == tmp_path
        assert set(run.cells) == {'chip.v1', 'other'}
        assert run.cells['chip.v1'].ext_data.ports == [Port('A', 0, 0, 10, 10, 'm1')]
        assert run.cells['chip.v1'].res_ext_data.resistors == [Resistor('A', 'B', 2.5)]
        assert run.cells['other'].ext_data.ports == [Port('B', 20, 20, 30, 30, 'm2')]
        assert run.cells['other'].res_ext_data is None

    @pytest.mark.parametrize('resistance_only', [False, True])
    def test_run_without_main_extraction_files_is_rejected(self, tmp_path: Path, resistance_only: bool):
        if resistance_only:
            (tmp_path / 'chip.res.ext').write_text('resist "A" "B" 1.0\n', encoding='utf-8')
        with pytest.raises(Exception, match='Could not find any'):
            parse_magic_pex_run(tmp_path)

    def test_empty_files_produce_empty_collections(self, tmp_path: Path):
        path = tmp_path / 'empty.ext'
        path.touch()
        ext = parse_magic_ext_file(path)
        res_ext = parse_magic_res_ext_file(path)
        assert (ext.ports, ext.nodes, ext.devices, ext.aliases) == ([], [], [], [])
        assert (res_ext.rnodes, res_ext.resistors) == ([], [])
