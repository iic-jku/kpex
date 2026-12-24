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
Checks the ports of a MAGIC extraction against those of its netlist (ext2spice), which has one port per net

After flattening, a label of a subcell is named after its instance, e.g. conn_0.bl. If two separate nets have such a
label in common, ext2spice takes them for one net: the netlist then shorts them and lacks a port. MAGIC renames
repeated labels before (extract do unique), but in the modes with resistances not those of the substrate net.
"""

from __future__ import annotations

import collections
from dataclasses import dataclass
from typing import *

from ..log import warning
from ..util.disjoint_sets import DisjointSets
from ..util.stdio import printable
from .magic_ext_data_structures import ExtData
from .magic_runner import MagicPEXMode


class MagicJoinedPortsError(Exception):
    """
    MAGIC's netlist shorts ports of separate nets
    """
    pass


@dataclass(frozen=True)
class JoinedNets:
    """Separate nets that MAGIC joins, as they have the same labels"""
    ports: List[List[str]]  # NOTE: of each net that has any
    labels: List[str]


def _names_of_nets(ext_data: ExtData) -> List[Set[str]]:
    """
    :return: the names of each net: of its node and its labels. Nets with a port in common are one net here:
             so many separate shapes labelled with the same port, e.g. supply rails, are connected outside the cell
    """
    aliases_by_node: Dict[str, Set[str]] = {}
    for alias in ext_data.aliases:
        aliases_by_node.setdefault(alias.net, set()).add(alias.name)
    # NOTE: nodes can have the same name, then the file doesn't tell which of them has the aliases
    nets = [{node.net} | aliases_by_node.pop(node.net, set()) for node in ext_data.nodes]
    nets += [{node} | names for node, names in aliases_by_node.items()]

    # A port can also have the name that a label of a subcell gets by flattening. Without a port on each of the nets,
    # it's that label that they have in common
    shapes = collections.Counter(port.net for port in ext_data.ports)
    occurrences = collections.Counter(name for net in nets for name in net)
    return _joined_by(nets, {port for port, count in shapes.items() if '.' not in port or count >= occurrences[port]})


def _joined_by(nets: List[Set[str]], names: Set[str]) -> List[Set[str]]:
    """
    :return: the names of the nets, with nets joined that have one of the given names in common
    """
    groups = DisjointSets(range(len(nets)))
    first_net: Dict[str, int] = {}
    for i, net in enumerate(nets):
        for name in net & names:
            groups.union(i, first_net.setdefault(name, i))
    joined: Dict[int, Set[str]] = {}
    for i, net in enumerate(nets):
        joined.setdefault(groups.find(i), set()).update(net)
    return list(joined.values())


def nets_joined_with_ports(ext_data: ExtData) -> List[JoinedNets]:
    """
    :return: the separate nets that MAGIC joins, if any of them has a port
    """
    ports = {port.net for port in ext_data.ports}
    nets = _names_of_nets(ext_data)
    net_of_port: Dict[str, int] = {}
    for i, net in sorted(enumerate(nets), key=lambda item: len(item[1] & ports)):
        for port in net & ports:  # NOTE: on several nets if a label has the same name, then on the one without others
            net_of_port.setdefault(port, i)
    shared = {name for name, count in collections.Counter(name for net in nets for name in net).items() if count > 1}
    result: List[JoinedNets] = []
    for joined in _joined_by(nets, shared):
        if joined & shared and joined & ports:
            ports_by_net: Dict[int, List[str]] = {}
            for port in sorted(joined & ports):
                ports_by_net.setdefault(net_of_port[port], []).append(port)
            result.append(JoinedNets(ports=list(ports_by_net.values()), labels=sorted(joined & shared)))
    return sorted(result, key=lambda j: j.ports)


def _netlist_name(name: str) -> str:
    """
    :return: the name as ext2spice writes it
    """
    return name.removesuffix('!').replace(',', '|').replace('=', ':')


def _describe_ports(joined: JoinedNets) -> str:
    return ', '.join(f"'{printable(port)}'" for port in sorted(port for ports in joined.ports for port in ports))


def _describe_labels(joined: JoinedNets) -> str:
    instances_by_label: Dict[str, List[str]] = {}
    for name in joined.labels:
        instance, _, label = name.rpartition('.')
        instances_by_label.setdefault(label, []).append(instance)
    labels: List[str] = []
    for label, instances in instances_by_label.items():
        where = f" of cell instance '{printable(instances[0])}'" if instances[0] else ''
        if len(instances) > 1:  # NOTE: of an array, whose instances all have the label
            where += f" and {len(instances) - 1} more"
        labels.append(f"label '{printable(label)}'{where}")
    return '; '.join(labels)


def check_ports(ext_data: ExtData, netlist_ports: Optional[List[str]], mode: MagicPEXMode):
    """
    Raises an error if the netlist shorts ports of separate nets. Warns if it joins the net of a port with one that
    has none, and of ports that it leaves out as another port is on the same net.

    A label of the top cell on the wrong net, with the name of another port, is not an error: in the extraction file,
    it looks the same as a port with several shapes, one of which has a second port, e.g. of a supply and its well.
    Of these two ports, the netlist leaves out one, which gives the warning.
    The same goes for a port with several shapes and the name that a label of a subcell gets by flattening.

    :param netlist_ports: None if they are not known, then without the warning of ports left out
    """
    joins = nets_joined_with_ports(ext_data)
    shorts = [joined for joined in joins if len(joined.ports) > 1]
    if shorts:
        hint = ("MAGIC renames such labels unless --magic-unique is off" if mode == MagicPEXMode.CC else
                "If you need no resistances, --magic-mode CC also keeps the nets apart")
        raise MagicJoinedPortsError(
            "MAGIC's netlist is wrong, as it shorts separate nets that have a label in common:\n"
            + '\n'.join(f"  - ports {_describe_ports(joined)}, by {_describe_labels(joined)}" for joined in shorts)
            + f"\nRemove or rename the label on the wrong net. {hint}"
        )
    for joined in joins:
        warning(f"MAGIC joins the net of port {_describe_ports(joined)} with a separate net, as both have "
                f"{_describe_labels(joined)}")
    if netlist_ports is None:
        return
    ports = {port.net for port in ext_data.ports}
    written = set(netlist_ports)
    for net in _names_of_nets(ext_data):
        kept = sorted(port for port in net & ports if _netlist_name(port) in written)
        for port in sorted(net & ports):
            if kept and port not in kept:
                warning(f"MAGIC leaves out port '{printable(port)}', which is on the same net as port "
                        f"'{printable(kept[0])}'. "
                        "If they should be separate, check for a misplaced label")
