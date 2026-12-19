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

"""Discovery isolates unavailable plugins and defers all heavy imports."""

from dataclasses import dataclass
import subprocess
import sys
from types import SimpleNamespace

import pytest
from google.protobuf.any_pb2 import Any
from google.protobuf.json_format import MessageToJson
from google.protobuf.message import Message

from kpex_protobuf.kpex.fastercap.calibration_pb2 import CalibrationControls, CalibrationStatistics

from kpex.calibration.backend import calibration_backend
from kpex.calibration.validation import CalibrationError
from kpex.plugin.field_solver_registry import FieldSolverRegistry
from kpex.plugin_api.v1.calibration import CalibrationQualification
from kpex.plugin_api.v1.field_solver import FieldSolverBackend


@dataclass
class EntryPoint:
    name: str
    broken: bool = False
    value: str = 'example:create_backend'
    dist = SimpleNamespace(name='example-plugin', metadata={'Version': '1'})

    def load(self):
        if self.broken:
            raise ImportError('optional native library absent')
        # Supply every method; tests below exercise discovery, not numerical work.
        backend = SimpleNamespace(**{
            name: lambda *a, **k: None
            for protocol in (FieldSolverBackend, CalibrationQualification)
            for name, value in vars(protocol).items()
            if not name.startswith('_') and (callable(value) or isinstance(value, classmethod))})
        return lambda: backend


def test_discovery_does_not_import_backends():
    source = """
import sys
from kpex.plugin.field_solver_registry import FieldSolverRegistry
assert any(info.name == 'fastercap' for info in FieldSolverRegistry().plugins)
assert not any(name.startswith(('klayout', 'kpex_protobuf', 'gmsh')) for name in sys.modules)
"""
    result = subprocess.run([sys.executable, '-c', source], capture_output=True, text=True, encoding='utf-8')
    assert result.returncode == 0, result.stderr


def test_unavailable_plugin_does_not_break_builtin(monkeypatch):
    monkeypatch.setattr('kpex.plugin.registry.metadata.entry_points', lambda **kw: [EntryPoint('broken', True)])
    assert calibration_backend('fastercap').solver_name() == 'fastercap'
    with pytest.raises(CalibrationError, match='example-plugin:broken.*optional native library absent'):
        calibration_backend('broken')


def test_selected_plugin_and_qualified_collision(monkeypatch):
    monkeypatch.setattr('kpex.plugin.registry.metadata.entry_points', lambda **kw: [EntryPoint('fastercap')])
    assert calibration_backend('fastercap').solver_name() == 'fastercap'
    assert calibration_backend('example-plugin:fastercap').solver_name() is None


def test_missing_methods_rejected_before_use(monkeypatch):
    entry = EntryPoint('incomplete')
    monkeypatch.setattr(entry, 'load', lambda: lambda: SimpleNamespace(collect_result=lambda: None))
    monkeypatch.setattr('kpex.plugin.registry.metadata.entry_points', lambda **kw: [entry])
    with pytest.raises(CalibrationError, match='lacks methods:.*prepare_case'):
        calibration_backend('incomplete')


def test_missing_plugin_names_available_choices(monkeypatch):
    monkeypatch.setattr('kpex.plugin.registry.metadata.entry_points', lambda **kw: [])
    with pytest.raises(CalibrationError, match='Available field-solver backends: kpex:fastercap'):
        calibration_backend('palace')


def _failing_backend(monkeypatch, error: Exception):
    entry = EntryPoint('fails')
    original = entry.load
    def load():
        backend = original()()
        def fail():
            raise error
        backend.default_options = fail
        return lambda: backend
    monkeypatch.setattr(entry, 'load', load)
    monkeypatch.setattr('kpex.plugin.registry.metadata.entry_points', lambda **kw: [entry])


def test_backend_call_failure_names_provider_and_operation(monkeypatch):
    _failing_backend(monkeypatch, ValueError('bad native options'))
    with pytest.raises(CalibrationError, match='example-plugin:fails.*default_options.*bad native options') as exc:
        calibration_backend('fails').default_options()
    assert isinstance(exc.value.__cause__, ValueError)


def test_backend_artifact_failure_is_not_relabelled(monkeypatch):
    # A saved artifact that a backend rejects is evidence of the run, recorded as it is
    from kpex.common.artifacts import ArtifactError
    _failing_backend(monkeypatch, ArtifactError("Artifact 'report.json' has changed (SHA256 mismatch)"))
    with pytest.raises(ArtifactError, match=r"^Artifact 'report.json' has changed \(SHA256 mismatch\)$") as exc:
        calibration_backend('fails').default_options()
    assert exc.value.__cause__ is None


@pytest.mark.parametrize('selector', ['example', 'example-plugin:example'])
def test_saved_solver_identity_retains_selected_provider(monkeypatch, selector: str):
    from kpex_protobuf.kpex.result.solver_execution_pb2 import SolverIdentity
    entry = EntryPoint('example')
    backend = entry.load()()
    backend.solver_identity = lambda executable: SolverIdentity(name='example', version='1', executable_path=executable)
    monkeypatch.setattr(entry, 'load', lambda: lambda: backend)
    monkeypatch.setattr('kpex.plugin.registry.metadata.entry_points', lambda **kw: [entry])
    identity = calibration_backend(selector).solver_identity('/selected/binary')
    assert identity.name == 'example-plugin:example'
    assert identity.version == '1'
    assert identity.executable_path == '/selected/binary'


@pytest.mark.parametrize('message', [CalibrationControls(mesh_max_area_um2=4), CalibrationStatistics(input_panels=7)])
def test_builtin_payload_resolution_defers_schemas_and_avoids_native_imports(message: Message):
    # A fresh interpreter is essential: other tests may already have registered
    # the generated descriptors and would hide eager or missing schema loading.
    payload = Any()
    payload.Pack(message)
    source = f"""
import sys
from google.protobuf.any_pb2 import Any
from google.protobuf import symbol_database
from kpex.plugin.protobuf_registry import register_protobuf_message
from kpex.util.protobuf_json import parse_protobuf_json
assert not any(name.startswith('kpex_protobuf') for name in sys.modules)
parsed = parse_protobuf_json({MessageToJson(payload)!r}, Any(),
                             message_type_resolver=register_protobuf_message)
message_type = symbol_database.Default().GetSymbol({message.DESCRIPTOR.full_name!r})
restored = message_type()
assert parsed.Unpack(restored)
assert restored.SerializeToString(deterministic=True) == {message.SerializeToString(deterministic=True)!r}
assert not any(name.startswith(('klayout', 'gmsh', 'kpex.klayout', 'kpex.fastercap'))
               for name in sys.modules)
"""
    result = subprocess.run([sys.executable, '-c', source], capture_output=True, text=True, encoding='utf-8')
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize('defect', ['missing', 'duplicate', 'import', 'not-message', 'wrong-name'])
def test_protobuf_provider_failures_are_explicit(monkeypatch, defect: str):
    from google.protobuf.wrappers_pb2 import StringValue
    from kpex.plugin.protobuf_registry import register_protobuf_message
    name = 'example.Controls'
    entry = EntryPoint(name, broken=defect == 'import')
    if defect == 'not-message':
        monkeypatch.setattr(entry, 'load', lambda: object)
    elif defect == 'wrong-name':
        monkeypatch.setattr(entry, 'load', lambda: StringValue)
    registrations = [] if defect == 'missing' else [entry, entry] if defect == 'duplicate' else [entry]
    monkeypatch.setattr('kpex.plugin.protobuf_registry.metadata.entry_points', lambda **kw: registrations)
    with pytest.raises(ValueError, match='example.Controls'):
        register_protobuf_message(name)


def test_protobuf_registration_selects_only_requested_plugin_provider(monkeypatch):
    from google.protobuf.wrappers_pb2 import StringValue
    from kpex.plugin.protobuf_registry import register_protobuf_message
    requested = []
    def discover(**selection):
        requested.append(selection)
        return [SimpleNamespace(value='google.protobuf.wrappers_pb2:StringValue', load=lambda: StringValue)]
    monkeypatch.setattr('kpex.plugin.protobuf_registry.metadata.entry_points', discover)
    register_protobuf_message(StringValue.DESCRIPTOR.full_name)
    assert requested == [{'group': 'kpex.protobuf_messages.v1', 'name': 'google.protobuf.StringValue'}]



def test_protobuf_provider_must_register_the_shared_descriptor_pool(monkeypatch):
    from google.protobuf.descriptor_pb2 import FileDescriptorProto
    from google.protobuf.descriptor_pool import DescriptorPool
    from google.protobuf.message_factory import GetMessageClass
    from kpex.plugin.protobuf_registry import register_protobuf_message
    source = FileDescriptorProto(name='private_provider.proto', package='private_provider', syntax='proto3')
    source.message_type.add(name='Controls')
    pool = DescriptorPool()
    pool.Add(source)
    message_type = GetMessageClass(pool.FindMessageTypeByName('private_provider.Controls'))
    entry = SimpleNamespace(value='private_provider:Controls', load=lambda: message_type)
    monkeypatch.setattr('kpex.plugin.protobuf_registry.metadata.entry_points', lambda **kw: [entry])
    with pytest.raises(ValueError, match='did not register'):
        register_protobuf_message('private_provider.Controls')
