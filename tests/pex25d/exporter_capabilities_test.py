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
"""Exporter capability queries and rejection before output is written."""
from __future__ import annotations

from itertools import combinations
from pathlib import Path
from typing import Any, FrozenSet, List

import pytest

from kpex import pex25d
from kpex.fastercap.pex25d_exporter import FasterCapSceneExporter, FastCap2SceneExporter
from kpex.plugin_api.v1 import PEX25DSceneExporter, SceneCapability
from kpex.plugin_api.v1.pex25d_scene_exporter import _requiring_content
from kpex.stl.pex25d_exporter import STLSceneExporter
from tests.common.pex25d_ground import GROUND_CUTOUT_TEXT
from tests.pex25d.pex25d_fixtures import buried_accounting_part_scene


@pytest.fixture
def ground_scene() -> Any:
    # Keep geometry valid so rejection specifically tests capability negotiation.
    return pex25d.resolve(pex25d.read_text(
        GROUND_CUTOUT_TEXT.replace('Z_OFFSETS 0 0.2', 'Z_OFFSETS 0.001 0.2').encode('utf-8')))


def test_class_query_does_not_require_construction_and_subclasses_can_extend():
    class GroundExporter(PEX25DSceneExporter):
        def __init__(self):
            pytest.fail('Metadata queries must not construct an exporter')

        @classmethod
        def supported_capabilities(cls) -> FrozenSet[SceneCapability]:
            return frozenset({SceneCapability.GROUND_CUTOUTS})

    class ExtendedExporter(GroundExporter):
        @classmethod
        def supported_capabilities(cls) -> FrozenSet[SceneCapability]:
            return super().supported_capabilities() | frozenset({SceneCapability.ELECTRICAL_IDENTITY})

    assert ExtendedExporter.supported_capabilities() == frozenset({
        SceneCapability.GROUND_CUTOUTS, SceneCapability.ELECTRICAL_IDENTITY})
    assert GroundExporter.supported_capabilities() == frozenset({SceneCapability.GROUND_CUTOUTS})
    assert PEX25DSceneExporter.supported_capabilities() == frozenset()


def test_builtin_classes_declare_only_implemented_contracts():
    ground = frozenset({SceneCapability.GROUND_CUTOUTS, SceneCapability.ELECTRICAL_IDENTITY})
    assert STLSceneExporter.supported_capabilities() == ground
    common = ground | {SceneCapability.CAPACITANCE_ACCOUNTING}
    assert FastCap2SceneExporter.supported_capabilities() == common
    assert FasterCapSceneExporter.supported_capabilities() == common | {
        SceneCapability.FINITE_REFERENCE, SceneCapability.DIELECTRIC_SLABS,
        SceneCapability.DIELECTRIC_SLAB_FOOTPRINTS}


# Two capabilities the ground fixture needs and one independent capability.
GROUND_EXPORT_CASES = (SceneCapability.GROUND_CUTOUTS, SceneCapability.ELECTRICAL_IDENTITY,
                       SceneCapability.CAPACITANCE_ACCOUNTING)


@pytest.mark.parametrize('supported', [
    frozenset(members) for size in range(len(GROUND_EXPORT_CASES) + 1)
    for members in combinations(GROUND_EXPORT_CASES, size)
])
def test_exact_required_subset_controls_export(
        supported: FrozenSet[SceneCapability], ground_scene: Any, tmp_path: Path):
    # All subsets exercise independent promises, partial support and extra support.
    # A capability unrelated to this scene must not compensate for a missing one.
    output = tmp_path/'output'

    class Exporter(PEX25DSceneExporter):
        @classmethod
        def supported_capabilities(cls) -> FrozenSet[SceneCapability]:
            return supported

        def export(self, scene: Any, **kwargs: Any) -> List[str]:
            output.mkdir()
            return [str(output)]

    required = frozenset({SceneCapability.GROUND_CUTOUTS, SceneCapability.ELECTRICAL_IDENTITY})
    if required <= supported:
        assert pex25d.export_with_backend(Exporter(), ground_scene, 'test', str(output)) == [str(output)]
    else:
        with pytest.raises(pex25d.ExportError, match='does not support required scene capabilities'):
            pex25d.export_with_backend(Exporter(), ground_scene, 'test', str(output))
        assert not output.exists()


def test_rejection_names_what_requires_each_missing_capability(ground_scene: Any, tmp_path: Path):
    # NOTE: no update of the field-solver plugins adds capacitance accounting, which kpex extract --cut, --exclude-net
    #       and --exclusion-markers require: the message names what in the scene requires each capability instead
    class Exporter(PEX25DSceneExporter):
        def export(self, scene: Any, **kwargs: Any) -> List[str]:
            raise AssertionError('exports')

    for scene, expected in (
            (buried_accounting_part_scene(),
             'capacitance-accounting (for what the extraction leaves out, e.g. by exclusion markers, cut cells or '
             'excluded nets)'),
            (ground_scene, 'electrical-identity (for a ground net named other than the ground plane, or a floating '
                           'conductor named like a net), ground-cutouts (for openings in the ground plane)')):
        with pytest.raises(pex25d.ExportError) as error:
            pex25d.export_with_backend(Exporter(), scene, 'test', str(tmp_path / 'output'))
        assert str(error.value) == f"Exporter 'test' does not support required scene capabilities: {expected}, " \
                                   f"so it cannot export this scene"


# NOTE: the two ways a scene needs electrical identity, and a conductor whose net differs from its name as the
#       control, which needs it not: the solver keeps net labels, and labels the ground plane and floating bodies
@pytest.mark.parametrize('ground_net,conductor,rejected', [
    ('VSS', 'pin pin', True),
    ('subs', 'subs FLOATING', True),
    ('subs', 'pin signal', False),
], ids=['ground net beside ground plane', 'floating body named like ground net', 'net beside conductor name'])
def test_electrical_identity_names_what_requires_it(tmp_path: Path, ground_net: str, conductor: str, rejected: bool):
    class Exporter(PEX25DSceneExporter):
        def export(self, scene: Any, *, output_dir_path: str, **kwargs: Any) -> List[str]:
            return [output_dir_path]

    name = conductor.split()[0]
    scene = pex25d.resolve(pex25d.read_text(
        GROUND_CUTOUT_TEXT.replace('GROUND_CUTOUT subs OUTER -1 -1 2 -1 2 2 -1 2\n', '')
        .replace('Z_OFFSETS 0 0.2', 'Z_OFFSETS 0.001 0.2')
        .replace('GROUND_PLANE subs NET VSS', f'GROUND_PLANE subs NET {ground_net}')
        .replace('CONDUCTOR pin signal', f'CONDUCTOR {conductor}')
        .replace('BOX CONDUCTOR pin', f'BOX CONDUCTOR {name}').encode('utf-8')))
    output = str(tmp_path / 'output')
    if rejected:
        with pytest.raises(pex25d.ExportError) as error:
            pex25d.export_with_backend(Exporter(), scene, 'test', output)
        assert str(error.value) == "Exporter 'test' does not support required scene capabilities: electrical-identity " \
                                   "(for a ground net named other than the ground plane, or a floating conductor " \
                                   "named like a net), so it cannot export this scene"
    else:
        assert pex25d.export_with_backend(Exporter(), scene, 'test', output) == [output]


@pytest.mark.parametrize('capability', list(SceneCapability))
def test_every_capability_names_what_requires_it(capability: SceneCapability):
    # NOTE: a capability without it would raise NotImplementedError in place of the ExportError of its rejection
    assert _requiring_content(capability)


@pytest.mark.parametrize('declaration', [
    {SceneCapability.GROUND_CUTOUTS, SceneCapability.ELECTRICAL_IDENTITY},
    [SceneCapability.GROUND_CUTOUTS, SceneCapability.ELECTRICAL_IDENTITY],
    'ground-cutouts,electrical-identity',
    frozenset({SceneCapability.GROUND_CUTOUTS, 'electrical-identity'}),
])
def test_malformed_method_result_does_not_authorize_export(declaration: Any, ground_scene: Any, tmp_path: Path):
    class Exporter(PEX25DSceneExporter):
        @classmethod
        def supported_capabilities(cls) -> Any:
            return declaration

        def export(self, scene: Any, **kwargs: Any) -> List[str]:
            pytest.fail('A malformed capability query must not authorize export')

    with pytest.raises(pex25d.ExportError, match='must return a frozenset of SceneCapability'):
        pex25d.export_with_backend(Exporter(), ground_scene, 'malformed', str(tmp_path/'output'))
    assert not (tmp_path/'output').exists()


def test_class_attribute_is_not_a_capability_method(ground_scene: Any, tmp_path: Path):
    class Exporter:
        supported_capabilities = frozenset(SceneCapability)

        def export(self, scene: Any, **kwargs: Any) -> List[str]:
            pytest.fail('A set attribute does not implement the method contract')

    with pytest.raises(pex25d.ExportError, match='as a class method'):
        pex25d.export_with_backend(Exporter(), ground_scene, 'attribute', str(tmp_path/'output'))
    assert not (tmp_path/'output').exists()


def test_query_failure_retains_plugin_context_and_cause(ground_scene: Any, tmp_path: Path):
    failure = RuntimeError('cannot determine capabilities')

    class Exporter:
        @classmethod
        def supported_capabilities(cls) -> FrozenSet[SceneCapability]:
            raise failure

        def export(self, scene: Any, **kwargs: Any) -> List[str]:
            pytest.fail('A failed capability query must not reach export')

    with pytest.raises(pex25d.ExporterExecutionError, match="Exporter 'broken' crashed") as raised:
        pex25d.export_with_backend(Exporter(), ground_scene, 'broken', str(tmp_path/'output'))
    assert raised.value.__cause__ is failure
    assert not (tmp_path/'output').exists()


def test_structural_exporter_without_query_still_accepts_ordinary_scene(ground_scene: Any, tmp_path: Path):
    ground_scene.ClearField('ground_plane')

    class OrdinaryExporter:
        def export(self, scene: Any, **kwargs: Any) -> List[str]:
            return ['ordinary-scene']

    assert pex25d.export_with_backend(
        OrdinaryExporter(), ground_scene, 'ordinary', str(tmp_path)) == ['ordinary-scene']


@pytest.fixture
def finite_reference_scene() -> Any:
    # The reference strip has the same width as the signal and shares its elevation.
    return pex25d.resolve(pex25d.read_text(b"""PEX25D 1.0 REQUIRES CAPABILITIES FINITE_REFERENCE, DIELECTRIC_SLABS
UNITS LENGTH um GRID 1
METAL copper Z_OFFSETS 0 10
DIELECTRIC_BACKGROUND air PERMITTIVITY 1
DIELECTRIC_SLAB laminate PERMITTIVITY 4.5 Z_OFFSETS -100 0
ELECTRICAL_REFERENCE NET GND EXTERIOR OPEN
CONDUCTOR A SIG
CONDUCTOR B GND
BOX CONDUCTOR A LAYER copper LL 0 0 UR 50 100
BOX CONDUCTOR B LAYER copper LL 100 0 UR 150 100
DOMAIN_MARGIN X 50 Y 50 Z 50
"""))


@pytest.mark.parametrize('supported', [
    frozenset(),
    frozenset({SceneCapability.FINITE_REFERENCE}),
    frozenset({SceneCapability.DIELECTRIC_SLABS}),
    frozenset({SceneCapability.FINITE_REFERENCE, SceneCapability.DIELECTRIC_SLABS}),
])
def test_exporter_must_support_both_pcb_contracts(
        finite_reference_scene: Any, supported: FrozenSet[SceneCapability], tmp_path: Path):
    class Exporter(PEX25DSceneExporter):
        @classmethod
        def supported_capabilities(cls) -> FrozenSet[SceneCapability]:
            return supported

        def export(self, scene: Any, **kwargs: Any) -> List[str]:
            assert scene.electrical_reference.net == 'GND'
            assert not scene.HasField('ground_plane')
            return []

    output = str(tmp_path / 'unused')
    missing = {SceneCapability.FINITE_REFERENCE, SceneCapability.DIELECTRIC_SLABS} - supported
    if missing:
        with pytest.raises(pex25d.ExportError) as error:
            pex25d.export_with_backend(Exporter(), finite_reference_scene, 'test', output)
        for capability in missing:
            assert capability.value in str(error.value)
    else:
        assert pex25d.export_with_backend(Exporter(), finite_reference_scene, 'test', output) == []


@pytest.mark.parametrize('exporter', [FastCap2SceneExporter, STLSceneExporter])
def test_builtin_exporter_rejects_pcb_before_writing(exporter: Any, finite_reference_scene: Any, tmp_path: Path):
    output = tmp_path / 'deck'
    with pytest.raises(pex25d.ExportError, match='finite-reference'):
        exporter().export(finite_reference_scene, output_dir_path=str(output))
    assert not output.exists()


def test_direct_fastercap_builder_accepts_finite_copper(finite_reference_scene: Any):
    from kpex.fastercap.pex25d_exporter import FasterCapModelOptions, build_fastercap_model

    model = build_fastercap_model(finite_reference_scene, FasterCapModelOptions(), 'fastercap')
    assert set(model.conductor_names()) == {'SIG', 'GND'}
