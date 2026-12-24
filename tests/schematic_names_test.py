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

from datetime import datetime
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple
import unittest

import allure
import klayout.db as kdb

from kpex.klayout.netlist_printer import NetlistHeader, NetlistPrinter
from kpex.klayout.parasitic_device_classes import PARASITIC_CAPACITOR_CLASS_NAME
from kpex.netlist.spice_reader import SpiceReader
from kpex.schematic_names import (
    SchematicNameError, match_schematic_names, schematic_port_order_warning, schematic_port_places,
    use_schematic_device_names,
)
from tests.common.device_model_mappings import NMOS, RPPD, device_models


MODELS = device_models(NMOS, RPPD)


def layout(devices: List[Tuple[str, str, List[str], float, float]],
           ports: Dict[str, str]) -> kdb.Netlist:
    netlist = kdb.Netlist()
    for device_class, name in ((kdb.DeviceClassMOS4Transistor(), 'nmos'),
                               (kdb.DeviceClassResistor(), 'rppd')):
        device_class.name = name
        netlist.add(device_class)
    circuit = kdb.Circuit()
    circuit.name = 'TOP'
    netlist.add(circuit)
    nets: Dict[str, kdb.Net] = {}

    def net(name: str) -> kdb.Net:
        if name not in nets:
            nets[name] = circuit.create_net(name)
            nets[name].cluster_id = len(nets)
        return nets[name]

    for name, class_name, nodes, width, length in devices:
        device = circuit.create_device(netlist.device_class_by_name(class_name), name)
        device.set_parameter('W', width)
        device.set_parameter('L', length)
        for terminal, node in zip(MODELS.mapping_by_lvs_device_class_name[class_name].terminal_names, nodes):
            device.connect_terminal(terminal, net(node))
    for name, node in ports.items():
        circuit.connect_pin(circuit.create_pin(name).id(), net(node))
    return netlist


def names(netlist: kdb.Netlist) -> List[str]:
    return [device.expanded_name() for device in netlist.circuit_by_name('TOP').each_device()]


def rename(netlist: kdb.Netlist, schematic: str) -> Tuple[kdb.Netlist, List[str]]:
    """
    :return: the netlist with the schematic device names, and why devices keep their layout names
    """
    exported = netlist.dup()
    try:
        names, warnings = match_schematic_names(netlist, SpiceReader().parse(schematic), MODELS, 'TOP')
    except SchematicNameError as exc:
        return exported, [str(exc)]
    return exported, warnings + use_schematic_device_names(netlist, exported, names, MODELS, 'TOP')


def net_names(netlist: kdb.Netlist, schematic: str) -> Dict[str, str]:
    """
    :return: the schematic names of the nets, by their layout names
    """
    names = match_schematic_names(netlist, SpiceReader().parse(schematic), MODELS, 'TOP')[0].net_names
    return {net.name: names[net.cluster_id] for net in netlist.circuit_by_name('TOP').each_net()
            if net.cluster_id in names}


def device_lines(netlist: kdb.Netlist) -> List[str]:
    printer = NetlistPrinter(NetlistHeader('test', 'KPEX/2.5D', 'test', datetime(2026, 1, 1)), MODELS)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / 'extracted.cir'
        printer.write(netlist, path)
        return [line for line in path.read_text(encoding='utf-8').splitlines() if line and line[0] not in '*.']


@allure.parent_suite('Unit Tests')
@allure.tag('Netlist', 'Schematic')
class SchematicDeviceNamesTest(unittest.TestCase):
    def test_native_devices_and_wrappers_keep_stems_and_required_output_prefix(self):
        netlist = layout([('old', 'nmos', ['drain', 'gate', 'vss', 'vss'], 2.0, 1.0)],
                         {'G': 'gate', 'S': 'vss', 'D': 'drain'})
        original = netlist.to_s()
        for designator in ('X', 'M'):
            with self.subTest(designator=designator):
                exported, messages = rename(netlist, f'.subckt TOP D G S\n{designator}tail D G S S nmos w=2u l=1u\n.ends\n')
                self.assertEqual([], messages)
                self.assertEqual(['tail'], names(exported))
                self.assertTrue(device_lines(exported)[0].startswith('Xtail '))
                self.assertEqual(['G', 'S', 'D'], [pin.name() for pin in exported.circuit_by_name('TOP').each_pin()])
                self.assertEqual(original, netlist.to_s())

    def test_native_scale_and_external_wrapper_units_match_the_same_geometry(self):
        netlist = layout([('old', 'nmos', ['d', 'g', 's', 's'], 2.0, 1.0)],
                         {'d': 'd', 'g': 'g', 's': 's'})
        for device in ('Mtail d g s s nmos w=2 l=1', 'Xtail d g s s nmos w=2u l=1u'):
            with self.subTest(device=device):
                exported, messages = rename(netlist, f'.option scale=1u\n.subckt TOP d g s\n{device}\n.ends\n')
                self.assertEqual([], messages)
                self.assertEqual(['tail'], names(exported))

    def test_geometry_rounding_uses_the_existing_relative_tolerance(self):
        netlist = layout([('old', 'nmos', ['d', 'g', 's', 's'], 1.0, 0.5)],
                         {'d': 'd', 'g': 'g', 's': 's'})
        # Below, at and above the shared 1 ppm unit-conversion tolerance. This
        # must not turn a physically different device into a naming match.
        for width, matches in ((1.0000005, True), (1.000001, True), (1.000002, False)):
            with self.subTest(width=width):
                source = f'.subckt TOP d g s\nXtail d g s s nmos w={width}u l=0.5u\n.ends\n'
                exported, messages = rename(netlist, source)
                self.assertEqual(['tail'] if matches else ['old'], names(exported))
                self.assertEqual(not matches, bool(messages))

    def test_parallel_width_overflow_keeps_layout_names(self):
        netlist = layout([('old1', 'nmos', ['d', 'g', 's', 's'], 1e308, 0.5),
                          ('old2', 'nmos', ['d', 'g', 's', 's'], 1e308, 0.5)],
                         {'d': 'd', 'g': 'g', 's': 's'})
        exported, messages = rename(netlist, '.subckt TOP d g s\nXtail d g s s nmos w=1e302 l=0.5u\n.ends\n')
        self.assertEqual(names(netlist), names(exported))
        self.assertIn('not finite', messages[0])

    def test_fingers_and_multiplier_use_repeatable_zero_based_suffixes(self):
        # One, two and three fingers cover the no-suffix boundary and both sides.
        for count in (1, 2, 3):
            with self.subTest(count=count):
                netlist = layout([(f'old{i}', 'nmos', ['d', 'g', 's', 's'], 1.0, 0.5)
                                  for i in range(count)], {'d': 'd', 'g': 'g', 's': 's'})
                for geometry in (f'w={count}u l=0.5u', f'w=1u l=0.5u m={count}'):
                    source = f'.subckt TOP d g s\nXtail d g s s nmos {geometry}\n.ends\n'
                    expected = ['tail'] if count == 1 else [f'tail_{i}' for i in range(count)]
                    for _ in range(2):
                        exported, messages = rename(netlist, source)
                        self.assertEqual([], messages)
                        self.assertEqual(expected, names(exported))

    def test_hierarchical_instances_follow_connected_ports(self):
        netlist = layout([('old1', 'nmos', ['q1', 'g', 's', 's'], 1.0, 0.5),
                          ('old2', 'nmos', ['q2', 'g', 's', 's'], 1.0, 0.5)],
                         {'q1': 'q1', 'q2': 'q2', 'g': 'g', 's': 's'})
        exported, messages = rename(netlist, '''\
.subckt cell D G S
Mcore D G S S nmos w=1u l=0.5u
.ends
.subckt TOP q1 q2 g s
Xleft q1 g s cell
Xright q2 g s cell
.ends
''')
        self.assertEqual([], messages)
        self.assertEqual(['left.Mcore', 'right.Mcore'], names(exported))

    def test_resistor_name_is_matched_by_connections_and_geometry(self):
        netlist = layout([('old1', 'rppd', ['a', 'b'], 1.0, 2.0),
                          ('old2', 'rppd', ['a', 'b'], 2.0, 2.0)], {'a': 'a', 'b': 'b'})
        exported, messages = rename(netlist, '''\
.subckt TOP a b
Xwide b a rppd w=2u l=2u
Xbias a b rppd w=1u l=2u
.ends
''')
        self.assertEqual([], messages)
        self.assertEqual(['bias', 'wide'], names(exported))

    def test_removed_finger_keeps_remaining_suffix_and_does_not_rename_a_parasitic(self):
        netlist = layout([('old1', 'nmos', ['d', 'g', 's', 's'], 1.0, 0.5),
                          ('old2', 'nmos', ['d', 'g', 's', 's'], 1.0, 0.5)],
                         {'d': 'd', 'g': 'g', 's': 's'})
        source = SpiceReader().parse('.subckt TOP d g s\nXtail d g s s nmos w=2u l=0.5u\n.ends\n')
        exported = netlist.dup()
        circuit = exported.circuit_by_name('TOP')
        circuit.remove_device(list(circuit.each_device())[0])
        self.assertEqual([], use_schematic_device_names(netlist, exported, match_schematic_names(netlist, source, MODELS, 'TOP')[0],
                                                                MODELS, 'TOP'))
        self.assertEqual(['tail_1'], names(exported))

        # A white-boxed device can disappear before parasitic creation. IDs alone
        # cannot identify a modeled device in a separately constructed output.
        exported = layout([], {})
        parasitic_class = kdb.DeviceClassCapacitor()
        parasitic_class.name = PARASITIC_CAPACITOR_CLASS_NAME
        exported.add(parasitic_class)
        capacitor = exported.circuit_by_name('TOP').create_device(parasitic_class, 'ext_1')
        self.assertEqual(list(netlist.circuit_by_name('TOP').each_device())[0].id(), capacitor.id())
        self.assertEqual([], use_schematic_device_names(netlist, exported, match_schematic_names(netlist, source, MODELS, 'TOP')[0],
                                                                MODELS, 'TOP'))
        self.assertEqual(['ext_1'], names(exported))

    def test_indistinguishable_parallel_instances_retain_layout_names(self):
        netlist = layout([('old1', 'nmos', ['d', 'g', 's', 's'], 1.0, 0.5),
                          ('old2', 'nmos', ['d', 'g', 's', 's'], 1.0, 0.5)],
                         {'d': 'd', 'g': 'g', 's': 's'})
        exported, messages = rename(netlist, '''\
.subckt TOP d g s
Xleft d g s s nmos w=1u l=0.5u
Xright d g s s nmos w=1u l=0.5u
.ends
''')
        self.assertEqual(names(netlist), names(exported))
        self.assertIn('indistinguishable', messages[0])

    def test_parallel_devices_within_parameter_tolerance_remain_ambiguous(self):
        # Net correspondence alone cannot identify parallel devices. Values
        # accepted as equal by the comparer must not choose an arbitrary name.
        netlist = layout([('old1', 'rppd', ['a', 'b'], 1.0, 2.0),
                          ('old2', 'rppd', ['a', 'b'], 1.0000005, 2.0)], {'a': 'a', 'b': 'b'})
        exported, messages = rename(netlist, '''\
.subckt TOP a b
Xfirst a b rppd w=1u l=2u
Xsecond a b rppd w=1.0000005u l=2u
.ends
''')
        self.assertEqual(names(netlist), names(exported))
        self.assertTrue(all('indistinguishable' in message for message in messages))

    def test_symmetric_internal_nets_do_not_get_arbitrary_device_names(self):
        netlist = layout([('old1', 'nmos', ['internal1', 'g', 's', 's'], 1.0, 0.5),
                          ('old2', 'nmos', ['internal2', 'g', 's', 's'], 1.0, 0.5)],
                         {'g': 'g', 's': 's'})
        exported, messages = rename(netlist, '''\
.subckt TOP g s
Xleft a g s s nmos w=1u l=0.5u
Xright b g s s nmos w=1u l=0.5u
.ends
''')
        self.assertEqual(names(netlist), names(exported))
        self.assertIn('ambiguous', messages[0])

    def test_unmapped_native_component_does_not_disappear_from_the_topology(self):
        netlist = layout([('old', 'nmos', ['d', 'g', 's', 's'], 1.0, 0.5)],
                         {'d': 'd', 'g': 'g', 's': 's'})
        # Ignoring the ideal series resistor would incorrectly equate the gate
        # with its external port and give the unmatched transistor a source name.
        exported, messages = rename(netlist, '''\
.subckt TOP d g s
Xtail d internal s s nmos w=1u l=0.5u
Rseries g internal 1k
.ends
''')
        self.assertEqual(['old'], names(exported))
        self.assertIn('without a model mapping: Rseries', messages[0])

    def test_finger_suffix_collision_rejects_the_assignment_case_insensitively(self):
        netlist = layout([('old1', 'nmos', ['d', 'g', 's', 's'], 1.0, 0.5),
                          ('old2', 'nmos', ['d', 'g', 's', 's'], 1.0, 0.5),
                          ('old3', 'nmos', ['q', 'g', 's', 's'], 1.0, 0.5)],
                         {'d': 'd', 'q': 'q', 'g': 'g', 's': 's'})
        exported, messages = rename(netlist, '''\
.subckt TOP d q g s
Xtail d g s s nmos w=2u l=0.5u
XTAIL_0 q g s s nmos w=1u l=0.5u
.ends
''')
        self.assertEqual(names(netlist), names(exported))
        self.assertIn('collide', messages[0])

    def test_incomplete_or_mismatching_schematic_keeps_extraction_usable(self):
        netlist = layout([('old', 'nmos', ['d', 'g', 's', 's'], 1.0, 0.5)],
                         {'d': 'd', 'g': 'g', 's': 's'})
        for body in ('Xtail d g s s nmos w=2u l=0.5u',
                     'Xtail d g s s nmos w=1u l=0.5u m=0',
                     'Xtail d g s s nmos w=1u l=0.5u m=-1',
                     'Xtail d g s s nmos w=0 l=0.5u',
                     'Xtail d g s s nmos w=1u l=-0.5u',
                     'Xtail d g s s nmos w=1u', 'Xcell d g s unknown'):
            with self.subTest(body=body):
                exported, messages = rename(netlist, f'.subckt TOP d g s\n{body}\n.ends\n')
                self.assertEqual(names(netlist), names(exported))
                self.assertTrue(messages)
                self.assertTrue(device_lines(exported)[0].startswith('Xold '))


@allure.parent_suite('Unit Tests')
@allure.tag('Netlist', 'Schematic')
class SchematicNetNamesTest(unittest.TestCase):
    def test_nets_get_the_spelling_of_their_schematic_nets(self):
        # NOTE: the gates anchor the series devices, the internal net has no port to anchor it,
        #       and SPICE reads its two spellings as one node
        netlist = layout([('old1', 'nmos', ['d', 'g1', '$3', 's'], 1.0, 0.5),
                          ('old2', 'nmos', ['$3', 'g2', 's', 's'], 1.0, 0.5)],
                         {'D': 'd', 'G1': 'g1', 'G2': 'g2', 'S': 's'})
        self.assertEqual({'d': 'D', 'g1': 'G1', 'g2': 'G2', 's': 'S', '$3': 'Mid'}, net_names(netlist, """\
.subckt TOP D G1 G2 S
Xtop D G1 Mid S nmos w=1u l=0.5u
Xbottom MID G2 S S nmos w=1u l=0.5u
.ends
"""))

    def test_internal_nets_of_subcircuits_get_their_instance_paths(self):
        netlist = layout([('old1', 'nmos', ['d', 'g', '$3', 's'], 1.0, 0.5),
                          ('old2', 'nmos', ['$3', 'g', 's', 's'], 2.0, 0.5)],
                         {'d': 'd', 'g': 'g', 's': 's'})
        names = net_names(netlist, """\
.subckt stack D G S
Mtop D G mid S nmos w=1u l=0.5u
Mbottom mid G S S nmos w=2u l=0.5u
.ends
.subckt TOP d g s
Xleft d g s stack
.ends
""")
        self.assertEqual('Xleft.mid', names['$3'])

    def test_ground_and_global_nodes_name_no_net(self):
        # NOTE: a net named after them would connect to them outside the extracted circuit
        netlist = layout([('old', 'nmos', ['d', 'g', 's', '$4'], 1.0, 0.5)],
                         {'d': 'd', 'g': 'g', 's': 's'})
        for declaration, bulk in (('', '0'), ('.global VSUB\n', 'vsub'), ('', 'local')):
            with self.subTest(bulk=bulk):
                names = net_names(netlist, f'{declaration}.subckt TOP d g s\n'
                                           f'Xtail d g s {bulk} nmos w=1u l=0.5u\n.ends\n')
                self.assertEqual({'d', 'g', 's'} | ({'$4'} if bulk == 'local' else set()), set(names))

    def test_ambiguous_nets_reject_all_names(self):
        netlist = layout([('old1', 'nmos', ['$1', 'g', 's', 's'], 1.0, 0.5),
                          ('old2', 'nmos', ['$2', 'g', 's', 's'], 1.0, 0.5)],
                         {'g': 'g', 's': 's'})
        with self.assertRaisesRegex(SchematicNameError, 'ambiguous'):
            match_schematic_names(netlist, SpiceReader().parse("""\
.subckt TOP g s
Xleft a g s s nmos w=1u l=0.5u
Xright b g s s nmos w=1u l=0.5u
.ends
"""), MODELS, 'TOP')


@allure.parent_suite('Unit Tests')
@allure.tag('Netlist', 'Schematic')
class SchematicPortPlacesTest(unittest.TestCase):
    # NOTE: an instance of the netlist connects its ports by position, so the correspondence of LVS decides a place
    #       over the name of the port, and a place is either a port's or none (#1157)

    def test_port_of_matched_net_takes_place_of_schematic_port_whatever_its_name(self):
        # NOTE: e.g. a label sub! on the substrate, which LVS matched to the schematic port substrate,
        #       regardless of case, as SPICE reads names
        self.assertEqual([0, 1, 2], schematic_port_places(
            ports=[('vss', 1), ('sub!', 2), ('vdd', 3)], schematic_port_names=['vss', 'substrate', 'vdd'],
            schematic_net_names={1: 'vss', 2: 'SUBSTRATE', 3: 'vdd'}))

    def test_swapped_labels_take_places_of_their_matched_schematic_ports(self):
        # NOTE: every name is a schematic port, but of the other net
        self.assertEqual([1, 0], schematic_port_places(
            ports=[('A', 1), ('B', 2)], schematic_port_names=['A', 'B'], schematic_net_names={1: 'B', 2: 'A'}))

    def test_ports_without_match_take_places_of_their_names_regardless_of_case(self):
        # NOTE: e.g. where the correspondence is ambiguous, so that LVS matched no net
        self.assertEqual([1, 0, None], schematic_port_places(
            ports=[('VDD', 1), ('vss', 2), ('extra', 3)], schematic_port_names=['vss', 'vdd'],
            schematic_net_names={}))

    def test_port_of_net_matched_to_internal_schematic_net_has_no_place(self):
        # NOTE: not even the place of its name, a schematic port that no net corresponds to
        self.assertEqual([None], schematic_port_places(
            ports=[('A', 1)], schematic_port_names=['A'], schematic_net_names={1: 'n5'}))

    def test_port_named_after_schematic_port_of_another_net_has_no_place(self):
        self.assertEqual([None, 0], schematic_port_places(
            ports=[('A', 1), ('X', 2)], schematic_port_names=['A'], schematic_net_names={2: 'A'}))

    def test_ports_of_net_of_several_take_places_of_their_names(self):
        # NOTE: their net corresponds to one schematic net, A, but no other net to B, and none to Q
        self.assertEqual([1, 0, None], schematic_port_places(
            ports=[('A', 1), ('B', 1), ('Q', 1)], schematic_port_names=['B', 'A'], schematic_net_names={1: 'A'}))

    def test_port_of_several_labels_takes_first_place_of_its_names(self):
        # NOTE: e.g. a port A,B of a net of several labels, without a pin shape of each (#405)
        self.assertEqual([0], schematic_port_places(
            ports=[('A,B', 1)], schematic_port_names=['B', 'C', 'A'], schematic_net_names={}))

    def test_port_of_no_lvs_net_takes_place_of_its_name_unless_matched_to_another(self):
        # NOTE: e.g. ports of exclusion markers, which don't count as ports of the net of a label, A, either
        self.assertEqual([0, None, 2], schematic_port_places(
            ports=[('P', 0), ('Q', 0), ('A', 7)], schematic_port_names=['P', 'Q', 'B'],
            schematic_net_names={7: 'B', 8: 'Q'}))

    def test_ports_without_schematic_ports_have_no_places(self):
        self.assertEqual([None, None], schematic_port_places(
            ports=[('A', 1), ('B', 2)], schematic_port_names=[], schematic_net_names={1: 'A'}))


@allure.parent_suite('Unit Tests')
@allure.tag('Netlist', 'Schematic')
class SchematicPortOrderWarningTest(unittest.TestCase):
    # NOTE: an instance that connects the netlist by position, as one of the schematic, connects other nets from the
    #       first place on that holds another port than the schematic's. Ports after those of the schematic shift
    #       none, so the limit is a schematic pin without port before the last port of the netlist (#1157)

    def test_port_without_place_after_schematic_pins_doesnt_warn(self):
        # NOTE: e.g. a bulk or substrate port that the schematic leaves global or out
        self.assertIsNone(schematic_port_order_warning(
            ports=[('S', 0), ('G', 1), ('D', 2), ('VNB', None)], schematic_port_names=['S', 'G', 'D']))

    def test_schematic_pin_without_port_shifts_ports_after_it(self):
        # NOTE: e.g. the substrate, matched to no schematic pin, which keeps the name of the LVS script
        self.assertEqual(
            'The port order differs from the schematic from its pin substrate on, as these schematic pins have '
            'no port, so that the ports after them shift: substrate. LVS matched these ports to no schematic pin, '
            'so they follow the others: sub!',
            schematic_port_order_warning(ports=[('vss', 0), ('vdd', 2), ('sub!', None)],
                                         schematic_port_names=['vss', 'substrate', 'vdd']))

    def test_schematic_pin_without_port_warns_also_if_every_port_has_place(self):
        self.assertEqual(
            'The port order differs from the schematic from its pin B on, as these schematic pins have no port, '
            'so that the ports after them shift: B',
            schematic_port_order_warning(ports=[('A', 0), ('C', 2)], schematic_port_names=['A', 'B', 'C']))

    def test_last_schematic_pin_without_port_warns_only_with_port_in_its_place(self):
        # NOTE: no port is in the place of C, or a port without place, which KPEX can't tell C's net
        self.assertIsNone(schematic_port_order_warning(ports=[('A', 0), ('B', 1)],
                                                       schematic_port_names=['A', 'B', 'C']))
        self.assertEqual(
            'The port order differs from the schematic from its pin C on, as these schematic pins have no port, '
            'so that the ports after them shift: C. LVS matched these ports to no schematic pin, so they follow '
            'the others: X',
            schematic_port_order_warning(ports=[('A', 0), ('B', 1), ('X', None)],
                                         schematic_port_names=['A', 'B', 'C']))

    def test_port_of_net_of_several_without_place_warns_only_where_ports_shift(self):
        # NOTE: the net corresponds to the schematic pin A, its other port B follows the others
        for schematic_port_names, warns in ((['A'], False), (['A', 'C'], True)):
            with self.subTest(schematic_port_names=schematic_port_names):
                names = ['A', 'B']
                places = schematic_port_places(ports=[(name, 1) for name in names],
                                               schematic_port_names=schematic_port_names, schematic_net_names={1: 'A'})
                self.assertEqual([0, None], places)
                message = schematic_port_order_warning(ports=list(zip(names, places)),
                                                       schematic_port_names=schematic_port_names)
                self.assertEqual(warns, message is not None, message)

    def test_ports_without_schematic_dont_warn(self):
        self.assertIsNone(schematic_port_order_warning(ports=[('B', None), ('A', None)], schematic_port_names=[]))
