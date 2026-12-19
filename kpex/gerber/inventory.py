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

"""Resolve one fabrication job, keeping original path and metadata for every CAM input."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
import json
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import stat
from typing import Any, Dict, Final, List, Mapping, Optional, Tuple
import zipfile
import zlib

from .commands import Attribute, GerberError, commands, file_attributes, nc_attributes


@dataclass(frozen=True)
class FileMapping:
    """FileFunction and optional material polarity, using Gerber attribute spelling."""

    function: str
    polarity: Optional[str] = None


@dataclass(frozen=True)
class ArtworkFile:
    path: str
    function: str
    polarity: str
    text: str
    attributes: Tuple[Attribute, ...]


@dataclass(frozen=True)
class GerberJob:
    """Original fabrication job bytes for consumers of the external stackup schema."""

    path: str
    data: bytes


# The importer retains the original inputs and their positioned metadata.
# Reject oversized fabrication packages before inflating or parsing any files.
_MAX_MEMBERS: Final[int] = 4096
_MAX_UNPACKED_BYTES: Final[int] = 128 * 1024 * 1024

_COPPER_LAYERS: Final[Tuple[Tuple[int, str], ...]] = ((2, 'two'), (4, 'four'), (6, 'six'))
_COPPER_LAYER_COUNTS: Final[Tuple[int, ...]] = tuple(count for count, _ in _COPPER_LAYERS)
_COPPER_LAYER_NAME: Final = re.compile(rf'L[1-{max(_COPPER_LAYER_COUNTS)}]')
_INNER_COPPER_NAME: Final = re.compile(rf'[1-{max(_COPPER_LAYER_COUNTS) - 2}]')


def _expected_copper_layers() -> str:
    words = [word for _, word in _COPPER_LAYERS]
    return ', '.join(words[:-1]) + ' or ' + words[-1]


class _PackageError(GerberError):
    """The diagnostic already names the package or a filesystem member within it."""

    def __init__(self, path: Path, message: str):
        super().__init__(f'{path}: {message}')


def _check_size(source: Path, members: int, total: int):
    if members > _MAX_MEMBERS:
        raise _PackageError(source, f'fabrication package exceeds {_MAX_MEMBERS} members')
    if total > _MAX_UNPACKED_BYTES:
        raise _PackageError(source, f'fabrication package exceeds {_MAX_UNPACKED_BYTES} uncompressed bytes')


def _members(path: Path) -> Dict[str, bytes]:
    total = 0
    if path.is_dir():
        root = path.resolve()
        files = {}
        for member in path.rglob('*'):
            if member.is_symlink() or not member.resolve().is_relative_to(root):
                raise _PackageError(member, 'links in a fabrication directory are unsupported')
            if not member.is_dir():
                if not member.is_file():
                    raise _PackageError(member, 'expected a regular fabrication file')
                files[member.relative_to(path).as_posix()] = member
                total += member.stat().st_size
                _check_size(path, len(files), total)
        return {name: member.read_bytes() for name, member in files.items()}

    try:
        with zipfile.ZipFile(path) as archive:
            entries = {}
            _check_size(path, len(archive.infolist()), 0)
            for entry in archive.infolist():
                name = entry.filename
                relative = PurePosixPath(name)
                mode = stat.S_IFMT(entry.external_attr >> 16) if entry.create_system == 3 else 0
                expected = stat.S_IFDIR if entry.is_dir() else stat.S_IFREG
                if (not relative.parts or relative.is_absolute() or '..' in relative.parts or '\\' in name
                        or PureWindowsPath(name).drive or relative.as_posix() != name.removesuffix('/')
                        or name != entry.orig_filename or name in entries or mode not in (0, expected)):
                    raise _PackageError(path, f'duplicate or invalid ZIP member {name!r}')
                if not entry.is_dir():
                    entries[name] = entry
                    total += entry.file_size
                    _check_size(path, len(entries), total)
            # Never extract source filenames. KLayout reads generated files in a private folder.
            return {name: archive.read(entry) for name, entry in entries.items()}
    except (zipfile.BadZipFile, EOFError, RuntimeError, zlib.error, OSError, UnicodeError) as exc:
        detail = exc.strerror if isinstance(exc, OSError) and exc.filename and exc.strerror else str(exc)
        raise _PackageError(path, f'cannot read fabrication ZIP: {detail}') from exc


def is_nc_program(text: str) -> bool:
    """Gerber drill plots and NC files can use the same filename suffix."""
    return re.match(r'\s*(?:;[^\n]*\n\s*)*M48(?:\s|$)', text) is not None


def _mapping_for_name(name: str) -> Optional[str]:
    path = PurePosixPath(name.lower())
    suffix = path.suffix
    # The physical bottom layer index is resolved after inner copper is inventoried.
    ext = {'.gtl': 'Copper,L1,Top', '.gbl': 'Copper,Bot', '.gts': 'Soldermask,Top',
           '.gbs': 'Soldermask,Bot', '.gko': 'Profile', '.gm1': 'Profile',
           '.gto': 'Legend,Top', '.gbo': 'Legend,Bot', '.gtp': 'Paste,Top', '.gbp': 'Paste,Bot'}
    if suffix in ext:
        return ext[suffix]
    # .G2L and .G3L number foils from the top, including the outer copper.
    # https://docs.oshpark.com/troubleshooting/naming-pattern/
    physical = re.fullmatch(r'\.g([23])l', suffix)
    if physical:
        return f'Copper,L{physical[1]},Inr'
    inner = (re.fullmatch(rf'\.g({_INNER_COPPER_NAME.pattern})', suffix)
             or re.search(rf'(?:^|[-_.])in({_INNER_COPPER_NAME.pattern})[-_.]cu$', path.stem))
    if inner:
        return f'Copper,L{int(inner[1]) + 1},Inr'
    for face, position in (('f', 'Top'), ('b', 'Bot')):
        if re.search(rf'(?:^|[-_.]){face}[._-]cu$', path.stem):
            return 'Copper,L1,Top' if face == 'f' else 'Copper,Bot'
        if re.search(rf'(?:^|[-_.]){face}[._-]mask$', path.stem):
            return 'Soldermask,' + position
    if re.search(r'(?:^|[-_.])edge[._-]cuts$', path.stem):
        return 'Profile'
    if suffix in ('.drl', '.xnc', '.xln'):
        if re.search(r'(?:^|[-_.])npth(?:$|[-_.])', path.stem):
            return 'NonPlated'
        if re.search(r'(?:^|[-_.])pth(?:$|[-_.])', path.stem):
            return 'Plated'
    return None


def parse_job(data: bytes) -> Dict[str, Any]:
    """Decode Ucamco Gerber Job JSON for both file roles and physical stack values."""
    def unique_pairs(entries: List[Tuple[str, Any]]) -> Dict[str, Any]:
        result = {}
        for key, value in entries:
            if key in result:
                raise ValueError(f'duplicate key {key!r}')
            result[key] = value
        return result

    def invalid_number(token: str) -> float:
        raise ValueError(f'invalid JSON number {token}')

    try:
        job = json.loads(data.decode('utf-8-sig'), parse_float=Decimal, parse_constant=invalid_number,
                         object_pairs_hook=unique_pairs)
    except (RecursionError, ArithmeticError) as exc:
        raise ValueError(f'invalid Gerber Job JSON: {exc}') from exc
    if not isinstance(job, dict) or not isinstance(job.get('GeneralSpecs', {}), dict):
        raise ValueError('Gerber Job and GeneralSpecs must be objects')
    return job


def _job(members: Dict[str, bytes]) -> Tuple[Dict[str, FileMapping], Optional[int], Mapping[str, str], Optional[GerberJob]]:
    jobs = [name for name in members if name.lower().endswith('.gbrjob')]
    if len(jobs) > 1:
        raise GerberError(f'Multiple fabrication jobs: {sorted(jobs)}')
    if not jobs:
        return {}, None, {}, None
    path = jobs[0]
    try:
        doc = parse_job(members[path])
        specs = doc.get('GeneralSpecs', {})
        count = specs.get('LayerNumber')
        if count is not None and (type(count) is not int or count not in _COPPER_LAYER_COUNTS):
            raise ValueError(f'expected {_expected_copper_layers()} copper layers, got {count!r}')
        project = specs.get('ProjectId', {})
        if not isinstance(project, dict):
            raise ValueError('ProjectId must be an object')
        result = {}
        attributes = doc.get('FilesAttributes', [])
        if not isinstance(attributes, list):
            raise ValueError('FilesAttributes must be an array')
        for item in attributes:
            name = (PurePosixPath(path).parent / item['Path']).as_posix()
            if name in result or name not in members:
                raise ValueError(f'duplicate or missing member {name}')
            result[name] = FileMapping(item['FileFunction'], item.get('FilePolarity'))
        return result, count, project, GerberJob(path, members[path])
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise GerberError(f'{path}: invalid Gerber job: {exc}') from exc


def _function(name: str, values: Tuple[str, ...], role: Optional[Tuple[str, ...]]) -> str:
    descriptive = ('Other', 'OtherDrawing')
    fields = []
    if role is not None:
        # Gerber §§3.4.4 and 5.6.3. Only the free-text description can
        # contain an escaped comma. Never split the decoded fields again.
        if not role or not role[0]:
            raise GerberError(f'{name}: invalid FileFunction {role!r}')
        for index, field in enumerate(role):
            if ',' in field and not (index == 1 and role[0] in descriptive):
                raise GerberError(f'{name}: unsupported comma within a FileFunction field')
        fields.append(list(role))
    for value in values:
        if not isinstance(value, str) or not value:
            raise GerberError(f'{name}: invalid FileFunction {value!r}')
        # In a job the description is the entire remainder of the string.
        fields.append(value.split(',', 1) if value.partition(',')[0] in descriptive else value.split(','))
    for tokens in fields:
        if tokens[0] == 'SolderMask':
            tokens[0] = 'Soldermask'
        if tokens[0] == 'SolderPaste':
            tokens[0] = 'Paste'
        # Gerber §5.6.3 allows through spans in either endpoint order. Normalize
        # before comparing file attributes with job and explicit declarations.
        if tokens[0] in ('Plated', 'NonPlated') and len(tokens) >= 3 and tokens[2] == '1':
            tokens[1], tokens[2] = tokens[2], tokens[1]
    full = max(fields, key=len)
    if any(full[:len(other)] != other for other in fields):
        raise GerberError(f'{name}: conflicting FileFunction values {fields}')
    return ','.join(full)


def inventory(path: Path, mappings: Mapping[str, FileMapping]) -> Tuple[
        Tuple[ArtworkFile, ...], Tuple[str, ...], Optional[GerberJob]]:
    try:
        members = _members(path)
    except OSError as exc:
        # Directory reads can fail on a particular member.
        raise _PackageError(Path(exc.filename or path), exc.strerror or str(exc)) from exc
    unknown = mappings.keys() - members.keys()
    if unknown:
        raise GerberError(f'Unknown mapped files: {sorted(unknown)}')
    for name, mapping in mappings.items():
        if not isinstance(mapping, FileMapping):
            raise GerberError(f'{name}: expected a FileMapping for the fabrication layer')
    job, layer_count, job_project, source_job = _job(members)
    inputs = []
    ignored = []
    registrations: Dict[str, Tuple[Tuple[str, ...], str]] = {}
    for name, raw in sorted(members.items()):
        role_by_name = _mapping_for_name(name)
        suffix = PurePosixPath(name.lower()).suffix
        prefix = raw.removeprefix(b'\xef\xbb\xbf').lstrip()
        looks_like_cam = prefix.startswith((b'%FS', b'%MO', b'%TF', b'%LP', b'%AD', b'G04', b'M48', b'; #@!'))
        if not looks_like_cam and prefix.startswith(b';'):
            looks_like_cam = is_nc_program(raw.decode('utf-8-sig', errors='replace'))
        if suffix == '.gbrjob':
            continue
        if name in job and not looks_like_cam and name not in mappings and not role_by_name:
            declared = job[name].function
            if isinstance(declared, str) and declared.split(',')[0] not in (
                    'Copper', 'Profile', 'Soldermask', 'SolderMask', 'Plated', 'NonPlated'):
                ignored.append(name)
                continue
        if not (looks_like_cam or role_by_name or name in mappings or name in job
                                      or suffix in ('.gbr', '.ger', '.drl', '.xnc', '.xln')):
            ignored.append(name)
            continue
        try:
            text = raw.decode('utf-8-sig')
        except UnicodeError as exc:
            raise GerberError(f'{name}: CAM data must be UTF-8/ASCII') from exc
        is_nc = is_nc_program(text)
        attributes = tuple(nc_attributes(text)) if is_nc else tuple(
            attr for cmd in commands(text, name) if (attr := cmd.attribute()) is not None)
        header = file_attributes(attributes, name)
        role = header.get('.FileFunction')
        functions: List[str] = []
        polarities = [','.join(header['.FilePolarity'])] if '.FilePolarity' in header else []
        for source in (job, mappings):
            if name in source:
                functions.append(source[name].function)
                if source[name].polarity is not None:
                    polarities.append(source[name].polarity)
        if role_by_name and ((role is None and not functions) or
                             (is_nc and role_by_name in ('Plated', 'NonPlated'))):
            functions.append(role_by_name)
        if role is None and not functions:
            raise GerberError(f'{name}: ambiguous file role, supply a FileMapping')
        function = _function(name, tuple(functions), role)
        kind = function.split(',')[0]
        if (is_nc or kind == 'MixedPlating') and kind not in ('Plated', 'NonPlated'):
            raise GerberError(f'{name}: ambiguous or unsupported drill plating {function!r}')
        if kind not in ('Copper', 'Profile', 'Soldermask', 'Plated', 'NonPlated'):
            if name in mappings:
                raise GerberError(f'{name}: unsupported mapped FileFunction {function!r}, expected '
                                  'Copper, Profile, Soldermask, Plated or NonPlated')
            ignored.append(name)
            continue
        if '.Part' in header and header['.Part'] in (('Array',), ('FabricationPanel',)):
            raise GerberError(f'{name}: expected a single board, declared {header[".Part"][0]}')
        if any(value not in ('Positive', 'Negative') for value in polarities) or len(set(polarities)) > 1:
            raise GerberError(f'{name}: invalid or conflicting file polarity {polarities}')
        polarity = polarities[0] if polarities else ('Negative' if kind == 'Soldermask' else 'Positive')
        for attr in ('.ProjectId', '.SameCoordinates'):
            if attr not in header:
                continue
            existing, previous = registrations.setdefault(attr, (header[attr], name))
            if existing != header[attr]:
                raise GerberError(f'{name}: {attr} conflicts with {previous}')
        if '.ProjectId' in header and job_project:
            for field, value in zip(('Name', 'GUID', 'Revision'), header['.ProjectId']):
                if field in job_project and job_project[field] != value:
                    raise GerberError(f'{name}: ProjectId.{field} conflicts with the job')
        inputs.append(ArtworkFile(name, function, polarity, text, attributes))

    copper_count = sum(item.function.startswith('Copper,') for item in inputs)
    if copper_count not in _COPPER_LAYER_COUNTS or (layer_count is not None and layer_count != copper_count):
        raise GerberError(f'Expected {_expected_copper_layers()} copper layers, '
                          f'found {copper_count} (job {layer_count})')
    checked = []
    roles: Dict[str, str] = {}
    for item in inputs:
        fields = item.function.split(',')
        kind = fields[0]
        if kind == 'Copper':
            if fields == ['Copper', 'Bot']:
                fields.insert(1, f'L{copper_count}')
            if (len(fields) not in (3, 4) or not _COPPER_LAYER_NAME.fullmatch(fields[1])
                    or (len(fields) == 4 and fields[3] not in ('Plane', 'Signal', 'Mixed', 'Hatched'))):
                raise GerberError(f'{item.path}: invalid copper order {item.function!r}')
            number = int(fields[1][1:])
            face = 'Top' if number == 1 else 'Bot' if number == copper_count else 'Inr'
            if number > copper_count or fields[2] != face:
                raise GerberError(f'{item.path}: invalid copper order/face {item.function!r}')
            key = 'Copper,' + fields[1]
        elif kind == 'Soldermask':
            if fields[1:] not in (['Top'], ['Bot']):
                raise GerberError(f'{item.path}: invalid soldermask face {item.function!r}')
            key = item.function
        elif kind == 'Profile':
            if fields[1:] == ['P']:
                raise GerberError(f'{item.path}: unsupported board edge plating')
            if fields[1:] not in ([], ['NP']):
                raise GerberError(f'{item.path}: invalid Profile declaration {item.function!r}')
            key = kind
        else:
            if item.polarity != 'Positive':
                raise GerberError(f'{item.path}: drill plot needs positive finished bores')
            hole_type = 'PTH' if kind == 'Plated' else 'NPTH'
            if ((len(fields) > 1 and fields[1:3] != ['1', str(copper_count)]) or
                    (len(fields) > 3 and fields[3] != hole_type)):
                raise GerberError(f'{item.path}: expected through span 1,{copper_count},{hole_type}, '
                                  f'got {item.function!r}')
            checked.append(item)
            continue
        if key in roles:
            raise GerberError(f'{item.path}: duplicate {key} also supplied by {roles[key]}')
        roles[key] = item.path
        checked.append(ArtworkFile(item.path, ','.join(fields), item.polarity, item.text, item.attributes))
    if 'Profile' not in roles:
        raise GerberError('Missing board profile')
    return tuple(checked), tuple(ignored), source_job
