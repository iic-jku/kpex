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
The ports of MAGIC's extraction files (.ext) against those of its netlist. The files here are cut down from
extractions with MAGIC 8.3.715, tests/magic/magic_joined_ports_test.py runs MAGIC itself.
"""

from pathlib import Path
from typing import *
from unittest import mock

import allure
import pytest

from kpex.magic.magic_ext_file_parser import parse_magic_ext_file
from kpex.magic.magic_port_check import JoinedNets, MagicJoinedPortsError, check_ports, nets_joined_with_ports
from kpex.magic.magic_runner import MagicPEXMode

pytestmark = [allure.parent_suite("Unit Tests"), allure.tag("MAGIC", "Ports")]


def write_ext(path: Path, ports: Sequence[str], nodes: Sequence[Sequence[str]]) -> Path:
    """
    :param nodes: the names of each net, starting with the one of its node
    """
    lines = [f'port "{port}" {i} 0 0 10 10 m1' for i, port in enumerate(ports, 1)]
    for node, *aliases in nodes:
        lines.append(f'node "{node}" 5 595.85 0 0 m1 0 0')
        lines += [f'equiv "{node}" "{alias}"' for alias in aliases]
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return path


@pytest.mark.parametrize('ports,nodes,expected', [
    pytest.param(['VSS', 'BL'], [['VSS', 'conn_0.bl'], ['BL', 'conn_0.bl']],
                 [JoinedNets([['BL'], ['VSS']], ['conn_0.bl'])], id='label of a subcell on both nets'),
    pytest.param(['VSS', 'BL'], [['VSS', 'conn_0.bl'], ['BL', 'conn_0.bl_uq0']],
                 [], id='label renamed by MAGIC'),
    # The ports aren't on nets with a common label, but a net without a port joins them
    pytest.param(['VSS', 'BL'], [['VSS', 'conn_0.a'], ['conn_0.a', 'conn_0.b'], ['BL', 'conn_0.b']],
                 [JoinedNets([['BL'], ['VSS']], ['conn_0.a', 'conn_0.b'])], id='via a net without a port'),
    pytest.param(['VSS', 'BL', 'VDD', 'WL', 'EN'],
                 [['VSS', 'a.x'], ['BL', 'a.x'], ['VDD', 'b.y'], ['WL', 'b.y'], ['EN', 'c.z']],
                 [JoinedNets([['BL'], ['VSS']], ['a.x']), JoinedNets([['VDD'], ['WL']], ['b.y'])], id='two shorts'),
    pytest.param(['VSS', 'BL', 'WL'], [['VSS', 'a.x', 'b.x'], ['BL', 'a.x'], ['WL', 'b.x']],
                 [JoinedNets([['BL'], ['VSS'], ['WL']], ['a.x', 'b.x'])], id='three ports'),
    # Only one of the nets has ports
    pytest.param(['VSS', 'VNB', 'BL'], [['VNB', 'VSS', 'conn_0.bl'], ['conn_0.bl'], ['BL']],
                 [JoinedNets([['VNB', 'VSS']], ['conn_0.bl'])], id='with a net without a port'),
    # A label of a subcell with the name of a port: its instance makes it another name
    pytest.param(['VSS', 'BL'], [['VSS', 'conn_0.BL'], ['BL', 'conn_0.BL']],
                 [JoinedNets([['BL'], ['VSS']], ['conn_0.BL'])], id='label like a port in a subcell on both nets'),
    pytest.param(['VSS', 'BL'], [['VSS', 'conn_0.BL'], ['BL']],
                 [], id='label like a port in a subcell on the wrong net only'),
    # A port with the name that a label of a subcell gets by flattening: there are fewer such ports than nets
    pytest.param(['BL', 'conn_0.bl'], [['BL', 'conn_0.bl'], ['conn_0.bl']],
                 [JoinedNets([['BL'], ['conn_0.bl']], ['conn_0.bl'])], id='port like a flattened label'),
    pytest.param(['BL', 'VSS', 'conn_0.bl'], [['BL', 'conn_0.bl'], ['VSS', 'conn_0.bl']],
                 [JoinedNets([['BL', 'conn_0.bl'], ['VSS']], ['conn_0.bl'])], id='port like a flattened label, others'),
    pytest.param(['conn_0.bl'], [['conn_0.bl'], ['conn_0.bl']],
                 [JoinedNets([['conn_0.bl']], ['conn_0.bl'])], id='port like a flattened label, net without a port'),
    pytest.param(['VSS', 'conn_0.bl', 'conn_0.bl'], [['VSS', 'conn_0.bl'], ['conn_0.bl']],
                 [], id='port like a flattened label on two shapes'),
    pytest.param(['VSS', 'VNB'], [['VNB', 'VSS', 'conn_0.bl']], [], id='two ports on one net'),
    # Labels of the top cell with the name of a port are one port on purpose, e.g. of unconnected supply rails
    pytest.param(['VSS', 'VSS', 'BL'], [['VSS'], ['VSS', 'conn_0.a'], ['BL']], [], id='a port on two nets'),
    pytest.param(['VSS', 'VSS', 'BL'], [['VSS'], ['BL', 'VSS']], [], id='a port on the net of another one, too'),
    # MAGIC has no port for a label of the top cell without a pin shape, which is joined on purpose nevertheless
    pytest.param(['VGND', 'VNB'], [['VGND'], ['VNB', 'VGND']], [], id='a port and a label without a pin'),
    pytest.param([], [['a', 'x'], ['b', 'x']], [], id='no ports'),
    pytest.param([], [], [], id='empty'),
])
def test_only_separate_nets_with_a_port_count_as_joined(tmp_path: Path, ports: Sequence[str],
                                                        nodes: Sequence[Sequence[str]], expected: List[JoinedNets]):
    assert nets_joined_with_ports(parse_magic_ext_file(write_ext(tmp_path / 'chip.ext', ports, nodes))) == expected


@pytest.mark.parametrize('mode,hint', [
    (MagicPEXMode.RC, '--magic-mode CC'),
    (MagicPEXMode.R, '--magic-mode CC'),
    (MagicPEXMode.CC, '--magic-unique is off'),  # MAGIC renames repeated labels in this mode otherwise
])
def test_error_names_the_ports_the_label_and_its_instance(tmp_path: Path, mode: MagicPEXMode, hint: str):
    ext = write_ext(tmp_path / 'chip.ext', ['vss', 'bl[0]'], [['vss', 'row_1.conn_0.bl'], ['bl[0]', 'row_1.conn_0.bl']])
    with pytest.raises(MagicJoinedPortsError) as failure:
        check_ports(parse_magic_ext_file(ext), ['bl[0]'], mode)
    message = str(failure.value)
    for expected in ("'bl[0]', 'vss'", "label 'bl' of cell instance 'row_1.conn_0'", hint):
        assert expected in message, message


def test_error_shortens_long_lists_of_labels(tmp_path: Path):
    # An array has the misplaced label once per instance
    labels = [f'conn_{i}.bl' for i in range(10, 42)]
    ext = write_ext(tmp_path / 'chip.ext', ['VSS', 'BL'], [['VSS', *labels], ['BL', *labels]])
    with pytest.raises(MagicJoinedPortsError) as failure:
        check_ports(parse_magic_ext_file(ext), ['BL'], MagicPEXMode.RC)
    message = str(failure.value)
    assert "'conn_10' and 31 more" in message and 'conn_11' not in message, message


@pytest.mark.parametrize('nodes,netlist_ports,expected', [
    pytest.param([['VNB', 'VSS'], ['BL']], ['VSS', 'BL'], [("'VNB'", "'VSS'")], id='left out'),
    pytest.param([['C', 'A', 'B'], ['BL']], ['C', 'BL'], [("'A'", "'C'"), ("'B'", "'C'")], id='two left out'),
    # A wire with a port at each end, which --magic-mode RC keeps with its resistance
    pytest.param([['VNB', 'VSS'], ['BL']], ['VSS', 'VNB', 'BL'], [], id='both there'),
    pytest.param([['VSS'], ['BL']], ['VSS', 'BL'], [], id='separate nets'),
    # MAGIC writes these names differently to the netlist: gnd|x:1
    pytest.param([['gnd,x=1!', 'VSS'], ['BL']], ['VSS', 'gnd|x:1', 'BL'], [], id='translated name'),
    pytest.param([['VNB', 'VSS'], ['BL']], None, [], id='no such subcircuit'),
])
def test_warning_names_the_port_left_out_and_the_one_of_its_net(tmp_path: Path, nodes: Sequence[Sequence[str]],
                                                                netlist_ports: Optional[List[str]],
                                                                expected: List[Tuple[str, str]]):
    ports = [name for names in nodes for name in names]
    ext = write_ext(tmp_path / 'chip.ext', ports, nodes)
    with mock.patch('kpex.magic.magic_port_check.warning') as warning:
        check_ports(parse_magic_ext_file(ext), netlist_ports, MagicPEXMode.RC)
    messages = [call.args[0] for call in warning.call_args_list]
    assert len(messages) == len(expected), messages
    for message, names in zip(messages, expected):
        assert all(name in message for name in (*names, 'misplaced label')), message


@pytest.mark.parametrize('netlist_ports', [['VSS', 'BL'], None])
def test_join_with_a_net_without_a_port_is_a_warning(tmp_path: Path, netlist_ports: Optional[List[str]]):
    ext = write_ext(tmp_path / 'chip.ext', ['VSS', 'BL'], [['VSS', 'conn_0.bl'], ['conn_0.bl'], ['BL']])
    with mock.patch('kpex.magic.magic_port_check.warning') as warning:
        check_ports(parse_magic_ext_file(ext), netlist_ports, MagicPEXMode.RC)
    warning.assert_called_once()
    message = warning.call_args.args[0]
    assert "'VSS'" in message and "label 'bl' of cell instance 'conn_0'" in message, message
