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
import allure
import math
import unittest

import klayout.db as kdb

from kpex.device_models import DeviceModelError, DeviceModels, rectangle_sides
from kpex.netlist.spice_netlist import SpiceElement
from tests.common.device_model_mappings import MIM, MOM, NMOS, NPN, RPPD, W_L, device_models


def netlist() -> kdb.Netlist:
    """
    A netlist with an nmos and a resistor, and a capacitor device class without devices
    """
    netlist = kdb.Netlist()
    circuit = kdb.Circuit()
    circuit.name = 'TOP'
    netlist.add(circuit)

    mos = kdb.DeviceClassMOS4Transistor()
    mos.name = 'nmos'
    netlist.add(mos)
    circuit.create_device(mos, 'M1')

    res = kdb.DeviceClassResistor()
    res.name = 'rppd'
    netlist.add(res)
    circuit.create_device(res, 'R1')
    circuit.create_device(res, 'R2')

    cap = kdb.DeviceClassCapacitor()
    cap.name = 'cap_cmim'
    netlist.add(cap)

    return netlist


@allure.parent_suite('Unit Tests')
@allure.tag('TechInfo', 'Device Models')
class Test(unittest.TestCase):
    def test_mapping_by_lvs_device_class_name(self):
        self.assertEqual(['nmos', 'rppd'], sorted(device_models(NMOS, RPPD).mapping_by_lvs_device_class_name))

    def test_vacask_subcircuits_with_m_are_the_models_of_the_mappings_that_declare_m(self):
        rfnmos = {**NMOS, 'lvs_device_class_name': 'rfnmos', 'model_name': 'sg13_lv_nmos', 'vacask_declares_m': True}
        rppd = {**RPPD, 'vacask_declares_m': True}
        self.assertEqual({'sg13_lv_nmos', 'rppd'}, device_models(NMOS, rfnmos, rppd).vacask_subcircuits_with_m)

    def test_device_classes_with_mappings_pass(self):
        # NOTE: cap_cmim has no mapping, but no devices either
        device_models(NMOS, RPPD).check_mappings(netlist())

    def test_missing_mappings_are_reported(self):
        with self.assertRaises(DeviceModelError) as ctx:
            device_models(NMOS).check_mappings(netlist())
        self.assertEqual("The device model mappings of the tech info are missing or invalid "
                         "for these LVS device classes:\n"
                         "  - rppd (2 devices): no mapping",
                         str(ctx.exception))

    def test_ignored_device_classes_need_no_mapping(self):
        device_models(NMOS).check_mappings(netlist(), ignored_device_class_names={'rppd'})

    def test_invalid_mappings_are_reported(self):
        invalid_nmos = {'lvs_device_class_name': 'nmos',
                        'terminal_names': ['D', 'G', 'S', 'X'],
                        'parameters': [{'name': 'w', 'lvs_parameter_name': 'w'},
                                       {'name': 'rfmode'}]}
        with self.assertRaises(DeviceModelError) as ctx:
            device_models(invalid_nmos, RPPD).check_mappings(netlist())
        self.assertEqual("The device model mappings of the tech info are missing or invalid "
                         "for these LVS device classes:\n"
                         "  - nmos: no SPICE prefix\n"
                         "  - nmos: no LVS terminal 'X' (terminals are S, G, D, B)\n"
                         "  - nmos: LVS terminal 'B' is missing in the terminal names\n"
                         "  - nmos: parameter 'w': no LVS parameter 'w' (parameters are L, W, AS, AD, PS, PD)\n"
                         "  - nmos: parameter 'rfmode': no value",
                         str(ctx.exception))

    def test_invalid_rectangle_sides_are_reported(self):
        rppd = {'lvs_device_class_name': 'rppd', 'spice_prefix': 'X', 'terminal_names': ['A', 'B'],
                'parameters': [{'name': 'w', 'lvs_area_perimeter_side': {'area_parameter_name': 'A',
                                                                         'perimeter_parameter_name': 'X',
                                                                         'side': 'SIDE_LONG'}},
                               {'name': 'l', 'lvs_area_perimeter_side': {'area_parameter_name': 'A',
                                                                         'perimeter_parameter_name': 'P'}}]}
        with self.assertRaises(DeviceModelError) as ctx:
            device_models(NMOS, rppd).check_mappings(netlist())
        self.assertEqual("The device model mappings of the tech info are missing or invalid "
                         "for these LVS device classes:\n"
                         "  - rppd: parameter 'w': no LVS parameter 'X' (parameters are R, L, W, A, P)\n"
                         "  - rppd: parameter 'l': no side of the rectangle",
                         str(ctx.exception))

    def test_elements_without_model_pass(self):
        # A resistor (e.g. an IHP metal resistor) and a capacitor of their values,
        # with a prefix in either case, as SPICE reads it
        nl = netlist()
        nl.circuit_by_name('TOP').create_device(nl.device_class_by_name('cap_cmim'), 'C1')
        rppd = {'lvs_device_class_name': 'rppd', 'element': 'ELEMENT_WITHOUT_MODEL', 'spice_prefix': 'R',
                'terminal_names': ['A', 'B'], 'value_lvs_parameter_name': 'R'}
        cap_cmim = {**rppd, 'lvs_device_class_name': 'cap_cmim', 'spice_prefix': 'c', 'value_lvs_parameter_name': 'C'}
        device_models(NMOS, rppd, cap_cmim).check_mappings(nl)

    def test_invalid_elements_without_model_are_reported(self):
        # NOTE: each would write a line that SPICE reads otherwise, or leave out what the mapping gives:
        #       a prefix whose element needs a model, a model or parameters an element without model doesn't take,
        #       a value of no LVS parameter, and a third terminal (of a resistor with bulk), which every other
        #       mapping may have, but a resistor of SPICE doesn't
        nl = netlist()
        res_with_bulk = kdb.DeviceClassResistorWithBulk()
        res_with_bulk.name = 'res_bulk'
        nl.add(res_with_bulk)
        nl.circuit_by_name('TOP').create_device(res_with_bulk, 'R3')
        rppd = {'lvs_device_class_name': 'rppd', 'element': 'ELEMENT_WITHOUT_MODEL', 'spice_prefix': 'X',
                'model_name': 'rppd', 'terminal_names': ['A', 'B'], 'parameters': W_L,
                'value_lvs_parameter_name': 'X'}
        res_bulk = {'lvs_device_class_name': 'res_bulk', 'element': 'ELEMENT_WITHOUT_MODEL', 'spice_prefix': 'R',
                    'terminal_names': ['A', 'B', 'W']}
        with self.assertRaises(DeviceModelError) as ctx:
            device_models(NMOS, rppd, res_bulk).check_mappings(nl)
        self.assertEqual("The device model mappings of the tech info are missing or invalid "
                         "for these LVS device classes:\n"
                         "  - rppd: SPICE prefix 'X' of an element without model (prefixes are C, L, R)\n"
                         "  - rppd: model 'rppd' of an element without model\n"
                         "  - rppd: parameters of an element without model, which takes its value only: w, l\n"
                         "  - rppd: value: no LVS parameter 'X' (parameters are R, L, W, A, P)\n"
                         "  - res_bulk: 3 terminals of an element without model, which has 2\n"
                         "  - res_bulk: no value LVS parameter of an element without model",
                         str(ctx.exception))

    def test_value_of_an_instance_of_a_model_is_reported(self):
        # NOTE: the instance of a model takes its parameters, the value would silently be left out
        with self.assertRaises(DeviceModelError) as ctx:
            device_models(NMOS, {**RPPD, 'value_lvs_parameter_name': 'R'}).check_mappings(netlist())
        self.assertIn("  - rppd: value LVS parameter 'R', which only an element without model takes",
                      str(ctx.exception))

    def test_unknown_element_is_reported(self):
        # NOTE: e.g. of a newer tech info, which the JSON parser keeps as a number
        with self.assertRaises(DeviceModelError) as ctx:
            device_models(NMOS, {**RPPD, 'element': 2}).check_mappings(netlist())
        self.assertIn("  - rppd: unknown element 2 (elements are ELEMENT_UNSPECIFIED, ELEMENT_WITHOUT_MODEL)",
                      str(ctx.exception))

    def test_rectangle_sides(self):
        self.assertEqual((2.0, 1.0), rectangle_sides(area=2.0, perimeter=6.0))
        self.assertEqual((3.0, 3.0), rectangle_sides(area=9.0, perimeter=12.0))
        self.assertEqual((5.0, 0.0), rectangle_sides(area=0.0, perimeter=10.0))

    def test_rectangle_sides_of_a_long_narrow_rectangle_are_exact(self):
        long_side, short_side = rectangle_sides(area=1e4 * 1e-4, perimeter=2 * (1e4 + 1e-4))
        self.assertAlmostEqual(1e4, long_side, delta=1e-12 * 1e4)
        self.assertAlmostEqual(1e-4, short_side, delta=1e-12 * 1e-4)

    def test_shape_without_rectangle_is_the_square_of_its_area(self):
        # NOTE: a regular octagon of side 1 has a perimeter of 8, less than 4·√area
        area = 2 * (1 + math.sqrt(2))
        self.assertEqual((math.sqrt(area), math.sqrt(area)), rectangle_sides(area=area, perimeter=8.0))

    def test_lvs_device_class_of_a_schematic_device(self):
        rfnmos = {**NMOS, 'lvs_device_class_name': 'rfnmos', 'model_name': 'sg13_lv_nmos',
                  'parameters': [{'name': 'rfmode', 'constant': 1}]}
        nmos = {**NMOS, 'model_name': 'sg13_lv_nmos'}
        models = device_models(nmos, rfnmos, RPPD)
        self.assertEqual('nmos', models.lvs_device_class_name(
            SpiceElement(name='XM1', model='SG13_LV_NMOS', parameters={'w': 1e-6})))
        # NOTE: rfnmos writes the model of nmos with rfmode=1
        self.assertEqual('rfnmos', models.lvs_device_class_name(
            SpiceElement(name='XM2', model='sg13_lv_nmos', parameters={'w': 1e-6, 'rfmode': 1})))

    def test_lvs_device_class_of_a_schematic_device_named_as_its_class(self):
        # NOTE: e.g. M1 d g s b nmos, as LVS reads it, though the mapping writes X1 d g s b sg13_lv_nmos
        models = device_models({**NMOS, 'model_name': 'sg13_lv_nmos'})
        self.assertEqual('nmos', models.lvs_device_class_name(SpiceElement(name='M1', model='NMOS')))

    def test_no_lvs_device_class_of_an_unknown_model(self):
        models = device_models(NMOS)
        self.assertIsNone(models.lvs_device_class_name(SpiceElement(name='XM1', model='pmos')))
        self.assertIsNone(models.lvs_device_class_name(SpiceElement(name='R1', value=1e3)))

    def test_lvs_device_class_of_a_schematic_device_of_a_further_model(self):
        # NOTE: e.g. a variant of the model in the schematics of a library, whose layout LVS extracts as the class
        models = device_models({**NMOS, 'schematic_model_names': ['special_nmos']}, RPPD)
        element = SpiceElement(name='X1', model='SPECIAL_NMOS', parameters={'w': 1e-6})
        self.assertEqual('nmos', models.lvs_device_class_name(element))
        self.assertEqual(['nmos'], [m.lvs_device_class_name for m in models.mappings_of_model(element)])
        # NOTE: of the SPICE prefix of the mapping only, as its model
        self.assertIsNone(models.lvs_device_class_name(SpiceElement(name='M1', model='special_nmos')))

    def test_schematic_models_of_another_device_class_are_reported(self):
        # NOTE: a schematic device of such a model would be of either class
        nmos = {**NMOS, 'schematic_model_names': ['special_nmos']}
        lvt = {**NMOS, 'lvs_device_class_name': 'nmos_lvt'}
        for name, other, problems in [
            ('another further model', {**lvt, 'schematic_model_names': ['special_nmos_lvt']}, []),
            ('its own model', {**nmos, 'schematic_model_names': ['nmos']}, []),
            ('the model of another SPICE prefix', {**lvt, 'spice_prefix': 'M', 'model_name': 'special_nmos'}, []),
            ('no SPICE prefix', {**lvt, 'spice_prefix': '', 'schematic_model_names': ['special_nmos']}, []),
            ('the model of another class', {**lvt, 'model_name': 'Special_NMOS'},
             ['the schematic model special_nmos of the device class nmos is a model of nmos_lvt too']),
            ('the further model of another class', {**lvt, 'schematic_model_names': ['SPECIAL_NMOS']},
             ['the schematic model special_nmos of the device class nmos is a model of nmos_lvt too',
              'the schematic model SPECIAL_NMOS of the device class nmos_lvt is a model of nmos too']),
            # NOTE: which a schematic device of any SPICE prefix may name (see lvs_device_class_name)
            ('the name of another class', {**RPPD, 'spice_prefix': 'R', 'lvs_device_class_name': 'special_nmos'},
             ['the schematic model special_nmos of the device class nmos is a model of special_nmos too']),
        ]:
            with self.subTest(name):
                mappings = [other] if other['lvs_device_class_name'] == 'nmos' else [nmos, other]
                self.assertEqual(problems, device_models(*mappings).schematic_model_problems())

    def test_lvs_parameters_of_a_schematic_device(self):
        for name in ('XM1', 'M1'):
            with self.subTest(name=name):
                values = DeviceModels.lvs_parameter_values(
                    device_models(NMOS).mapping_by_lvs_device_class_name['nmos'],
                    SpiceElement(name=name, model='nmos', parameters={'w': 2e-6, 'l': 0.13e-6, 'ng': 2}))
                self.assertEqual(['L', 'W'], sorted(values))
                self.assertAlmostEqual(2.0, values['W'], places=12)
                self.assertAlmostEqual(0.13, values['L'], places=12)

    def test_schematic_parameter_factors_override_only_the_given_prefix(self):
        models = device_models({**NMOS, 'parameters': [
            {'name': 'w', 'lvs_parameter_name': 'W', 'schematic_parameter_factors': {'M': 1e-6}},
            {'name': 'ad', 'lvs_parameter_name': 'AD', 'schematic_parameter_factors': {'M': 1e-12}},
        ]})
        mapping = models.mapping_by_lvs_device_class_name['nmos']
        for name, parameters in (('m1', {'w': 2e-6, 'ad': 3e-12}), ('X1', {'w': 2.0, 'ad': 3.0})):
            with self.subTest(name=name):
                values = DeviceModels.lvs_parameter_values(mapping, SpiceElement(name=name, parameters=parameters))
                self.assertEqual({'W': 2.0, 'AD': 3.0}, values)

    def test_lvs_parameters_of_a_schematic_device_are_floored_as_by_its_model(self):
        mapping = device_models(MOM).mapping_by_lvs_device_class_name['mom']
        for w, l, floored_w, floored_l in ((5e-6, 5e-6, 4.45, 4.2),
                                           (4.45e-6, 4.2e-6, 4.45, 4.2),  # NOTE: multiples remain, also as 4.199…
                                           (4.449e-6, 4.199e-6, 3.56, 3.36)):
            with self.subTest(w=w, l=l):
                values = DeviceModels.lvs_parameter_values(mapping, SpiceElement(name='XC1', model='mom',
                                                                                 parameters={'w': w, 'l': l}))
                self.assertAlmostEqual(floored_w, values['W'], places=12)
                self.assertAlmostEqual(floored_l, values['L'], places=12)

    def test_lvs_parameters_the_schematic_device_doesnt_give_are_missing(self):
        # NOTE: e.g. left to the model's default
        values = DeviceModels.lvs_parameter_values(device_models(NMOS).mapping_by_lvs_device_class_name['nmos'],
                                                   SpiceElement(name='XM1', model='nmos', parameters={'w': 2e-6}))
        self.assertEqual(['W'], sorted(values))

    def test_lvs_area_and_perimeter_of_the_sides_of_a_schematic_device(self):
        values = DeviceModels.lvs_parameter_values(device_models(MIM).mapping_by_lvs_device_class_name['mim'],
                                                   SpiceElement(name='XC1', model='mim',
                                                                parameters={'w': 4e-6, 'l': 2e-6}))
        self.assertAlmostEqual(8.0, values['A'], places=12)
        self.assertAlmostEqual(12.0, values['P'], places=12)

    def test_multiplier_lvs_parameter_name(self):
        mappings = device_models(NMOS, NPN).mapping_by_lvs_device_class_name
        self.assertEqual('NE', DeviceModels.multiplier_lvs_parameter_name(mappings['npn']))
        self.assertIsNone(DeviceModels.multiplier_lvs_parameter_name(mappings['nmos']))

    def test_model_parameters_reuse_units_constants_and_rectangle_sides(self):
        nl = netlist()
        device = next(nl.circuit_by_name('TOP').each_device())
        device.set_parameter('W', 10)
        device.set_parameter('L', 2)
        models = device_models({**NMOS, 'parameters': [*NMOS['parameters'], {'name': 'm', 'constant': 3}]})
        values = models.model_parameter_values(models.mapping_by_lvs_device_class_name['nmos'], device.parameter)
        self.assertAlmostEqual(values['w'], 10e-6, delta=1e-20)
        self.assertAlmostEqual(values['l'], 2e-6, delta=1e-20)
        self.assertEqual(values['m'], 3)
        resistor = nl.circuit_by_name('TOP').device_by_name('R1')
        resistor.set_parameter('A', 12)
        resistor.set_parameter('P', 14)
        models = device_models(MIM)
        values = models.model_parameter_values(models.mapping_by_lvs_device_class_name['mim'], resistor.parameter)
        self.assertAlmostEqual(values['w'], 4e-6, delta=1e-20)
        self.assertAlmostEqual(values['l'], 3e-6, delta=1e-20)
