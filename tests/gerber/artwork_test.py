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

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional
import zipfile

import klayout.db as kdb
import pytest

from kpex.gerber import FileMapping, GerberError, read_artwork
from kpex.gerber.commands import GerberCoordinates, normalized_artwork
from kpex.gerber.connectivity import reconstruct_nets
from tests.common.cli_runner import run_python_script
from tests.gerber.fixtures import board, box, image, rectangle, upstream_fixture, write_job


@pytest.mark.parametrize('dialect', ['native', 'comment', 'plain'])
@pytest.mark.parametrize('restore', [False, True])
def test_clearance_across_attribute_changes(tmp_path: Path, dialect: str, restore: bool):
    source = upstream_fixture(dialect, restore)
    result = read_artwork(write_job(tmp_path, board(source)))
    expected = box(3, 3, 5, 5) + box(7, 3, 9, 5) - box(3.5, 3.5, 4.5, 4.5)
    restored = box(3.75, 3.75, 4.25, 4.25)
    if restore:
        expected += restored
    copper = result.copper[1]
    # The original failure left a full copper pad where the 1 mm² clearance was drawn.
    assert copper.area() == (7_250_000_000_000 if restore else 7_000_000_000_000)
    assert (copper ^ expected).is_empty()
    assert (copper & box(3.51, 3.51, 3.70, 3.70)).is_empty()
    assert (copper & restored).is_empty() == (not restore)
    top = next(item for item in result.files if item.path == 'top.gbr')
    events = [event for event in top.attributes if event.command in ('TD', 'TO')]
    assert [(e.command, e.name, e.values) for e in events] == (
        [] if dialect == 'plain' else [('TO', '.N', ('A',)), ('TD', '', ()),
                                       ('TO', '.N', ('B',)), ('TD', '', ())])
    for event in events:
        assert top.text[event.offset:].startswith(('%TO', '%TD', 'G04 #@!'))


def test_profiles_negative_plane_and_mask_share_registration(tmp_path: Path):
    # A nonzero profile pen and an asymmetric hole distinguish centerline and mirroring errors.
    clear = 'D10*\nX8000000Y4000000D03*'
    data = board(image('Copper,L1,Top', clear), bottom=image('Copper,L4,Bot', clear))
    data['inner2.gbr'] = image('Copper,L2,Inr', clear, polarity='Negative')
    data['inner3.gbr'] = image('Copper,L3,Inr')
    data['edge.gbr'] = image('Profile,NP', 'D10*\n' + rectangle(0, 0, 12000000, 8000000)
                             + '\n' + rectangle(1000000, 1000000, 2000000, 2000000),
                             definitions='%ADD10C,0.75*%')
    data['mask.gbr'] = image('Soldermask,Bot', clear, polarity='Negative')
    data['PTH.drl'] = 'M48\n; #@! TF.FileFunction,Plated,1,4,PTH\nMETRIC\nT01C0.5\n%\nM30\n'
    data['job.gbrjob'] = json.dumps({'GeneralSpecs': {'LayerNumber': 4}, 'FilesAttributes': [
        {'Path': 'mask.gbr', 'FileFunction': 'SolderMask,Bot', 'FilePolarity': 'Negative'},
        {'Path': 'drawing.pdf', 'FileFunction': 'FabricationDrawing'}]})
    data['drawing.pdf'] = '%PDF-1.4\n%%EOF'
    data['notes.pdf'] = '%PDF-1.6\n%%EOF'
    data['legend.GTO'] = image('Legend,Top')
    result = read_artwork(write_job(tmp_path, data, archive=True))
    outline = box(0, 0, 12, 8) - box(1, 1, 2, 2)
    pad = box(7, 3, 9, 5)
    assert (result.profile ^ outline).is_empty()
    assert (result.copper[1] ^ pad).is_empty()
    assert (result.copper[4] ^ pad).is_empty()
    assert (result.copper[2] ^ (outline - pad)).is_empty()
    assert (result.masks['Bot'] ^ (outline - pad)).is_empty()
    assert result.copper[3].is_empty()
    assert ('batch/PTH.drl', 'Plated,1,4,PTH') in [(f.path, f.function) for f in result.files]
    assert result.ignored_files == ('batch/drawing.pdf', 'batch/legend.GTO', 'batch/notes.pdf')
    assert result.job.path == 'batch/job.gbrjob'
    assert result.job.data == data['job.gbrjob'].encode('utf-8')


def test_units_macros_and_step_repeat(tmp_path: Path):
    # Rectangle macro primitive dimensions in caller units. Two repeats remain distinct.
    drawing_mm = '%SRX2Y1I2.54J0*%\nD10*\nX2540000Y2540000D03*\n%SR*%'
    drawing_in = '%SRX2Y1I0.1J0*%\nD10*\nX100000Y100000D03*\n%SR*%'
    top = image('Copper,L1,Top', drawing_mm, definitions='%AMREC*21,1,$1,$2,0,0,0*%\n%ADD10REC,1.27X0.508*%')
    bot = image('Copper,L2,Bot', drawing_in, definitions='%AMREC*21,1,$1,$2,0,0,0*%\n%ADD10REC,0.05X0.02*%',
                units='IN')
    result = read_artwork(write_job(tmp_path, board(top, bottom=bot)))
    expected = box(1.905, 2.286, 3.175, 2.794) + box(4.445, 2.286, 5.715, 2.794)
    assert (result.copper[1] ^ expected).is_empty()
    assert (result.copper[2] ^ expected).is_empty()


def test_arcs_regions_and_thermal_spokes(tmp_path: Path):
    # Right-hand semicircle of radius 2 mm. Point tests are far from the tessellated curve.
    region = 'G75*\nD10*\nG36*\nX4000000Y2000000D02*\nG03X4000000Y6000000I0J2000000D01*\nG01X4000000Y2000000D01*\nG37*'
    # Clear horizontal stripe across the half disk, restore a narrow vertical bridge.
    drawing = region + '\n%LPC*%\nD11*\nX5000000Y4000000D03*\n%LPD*%\nD12*\nX5000000Y4000000D03*'
    result = read_artwork(write_job(tmp_path, board(image('Copper,L1,Top', drawing,
        definitions='%ADD10C,0.1*%\n%ADD11R,8X0.5*%\n%ADD12R,0.4X0.7*%'))))
    region = result.copper[1]
    for occupied in (box(4.3, 4.7, 5.2, 5), box(4.9, 3.8, 5.1, 4.2)):
        assert (occupied - region).is_empty()
    for void in (box(4.3, 3.9, 4.6, 4.1), box(2.5, 2.5, 3.5, 3.5)):
        assert (void & region).is_empty()
    assert region.count() == 1


@pytest.mark.parametrize('code', ['G02', 'G03'])
def test_full_circle_arc_omitted_endpoint(tmp_path: Path, code: str):
    explicit = f'D10*\nG75*\nX2000000Y3000000D02*\n{code}X2000000Y3000000I2000000J0D01*'
    omitted = f'D10*\nG75*\nX2000000Y3000000D02*\n{code}I2000000J0D01*'
    explicit_dir = tmp_path / 'explicit'
    omitted_dir = tmp_path / 'omitted'
    explicit_dir.mkdir()
    omitted_dir.mkdir()
    expected = read_artwork(write_job(explicit_dir, board(
        image('Copper,L1,Top', explicit, definitions='%ADD10C,0.3*%')
    ))).copper[1]
    actual = read_artwork(write_job(omitted_dir, board(
        image('Copper,L1,Top', omitted, definitions='%ADD10C,0.3*%')
    ))).copper[1]
    assert actual.count() == 1
    assert (actual ^ expected).is_empty()


@pytest.mark.parametrize('code', ['G02', 'G03'])
def test_full_circle_arc_omitted_endpoint_in_region(tmp_path: Path, code: str):
    explicit = (f'G75*\nD10*\nG36*\nX2000000Y3000000D02*\n'
                f'{code}X2000000Y3000000I2000000J0D01*\nG37*')
    omitted = (f'G75*\nD10*\nG36*\nX2000000Y3000000D02*\n'
               f'{code}I2000000J0D01*\nG37*')
    explicit_dir = tmp_path / 'explicit'
    omitted_dir = tmp_path / 'omitted'
    explicit_dir.mkdir()
    omitted_dir.mkdir()
    expected = read_artwork(write_job(explicit_dir, board(
        image('Copper,L1,Top', explicit, definitions='%ADD10C,0.3*%')
    ))).copper[1]
    actual = read_artwork(write_job(omitted_dir, board(
        image('Copper,L1,Top', omitted, definitions='%ADD10C,0.3*%')
    ))).copper[1]
    assert actual.count() == 1
    assert (actual ^ expected).is_empty()


def test_zero_length_draw_omitted_endpoint(tmp_path: Path):
    explicit = 'D10*\nG01*\nX2000000Y3000000D02*\nX2000000Y3000000D01*'
    omitted = 'D10*\nG01*\nX2000000Y3000000D02*\nD01*'
    explicit_dir = tmp_path / 'explicit'
    omitted_dir = tmp_path / 'omitted'
    explicit_dir.mkdir()
    omitted_dir.mkdir()
    expected = read_artwork(write_job(explicit_dir, board(
        image('Copper,L1,Top', explicit, definitions='%ADD10C,0.3*%')
    ))).copper[1]
    actual = read_artwork(write_job(omitted_dir, board(
        image('Copper,L1,Top', omitted, definitions='%ADD10C,0.3*%')
    ))).copper[1]
    assert actual.count() == 1
    assert (actual ^ expected).is_empty()


def four_foil_files(second: str, third: str) -> Dict[str, str]:
    # Distinct pad positions expose swapped foil order even if all files import.
    edge = board(image('Copper'))['edge.gbr']
    data = {'board.gko': edge.replace('%TF.FileFunction,Profile,NP*%', '')}
    for x, name in zip((2, 4, 6, 8), ('board.gtl', second, third, 'board.gbl'), strict=True):
        pad = image('Copper', f'D10*\nX{x}000000Y4000000D03*')
        data[name] = pad.replace('%TF.FileFunction,Copper*%', '')
    return data


@pytest.mark.parametrize('second,third', [
    ('board.G2L', 'board.g3l'), ('board.g1', 'board.G2'), ('board.g2L', 'board.g2'),
    ('board-In1.Cu.gbr', 'board-In2.Cu.gbr'),
])
def test_inner_foil_filename_numbering(tmp_path: Path, second: str, third: str):
    data = four_foil_files(second, third)
    result = read_artwork(write_job(tmp_path, data, archive=True))
    for layer, x in enumerate((2, 4, 6, 8), 1):
        assert (result.copper[layer] ^ box(x - 1, 3, x + 1, 5)).is_empty()


def test_mixed_foil_names_cannot_assign_the_same_layer_twice(tmp_path: Path):
    # Both names mean L2. Treating .g2l as L3 silently accepts this job.
    with pytest.raises(GerberError, match='duplicate Copper,L2'):
        read_artwork(write_job(tmp_path, four_foil_files('board.g1', 'board.g2l')))


@pytest.mark.parametrize('suffix', ['g1l', 'g4l'])
def test_unrecognized_inner_foil_name_needs_a_declaration(tmp_path: Path, suffix: str):
    data = four_foil_files(f'board.{suffix}', 'board.g2')
    with pytest.raises(GerberError, match=rf'board\.{suffix}: ambiguous file role'):
        read_artwork(write_job(tmp_path, data))


def test_declared_foil_roles_take_precedence_over_filenames(tmp_path: Path):
    # This job uses the opposite order. The mapping and job are authoritative.
    data = four_foil_files('board.g3l', 'board.g2l')
    data['board.gbrjob'] = json.dumps({'FilesAttributes': [
        {'Path': 'board.g2l', 'FileFunction': 'Copper,L3,Inr'}]})
    source = write_job(tmp_path, data)
    mappings = {'board.g3l': FileMapping('Copper,L2,Inr')}
    result = read_artwork(source, mappings=mappings)
    assert (result.copper[2] ^ box(3, 3, 5, 5)).is_empty()
    assert (result.copper[3] ^ box(5, 3, 7, 5)).is_empty()
    mappings['board.g2l'] = FileMapping('Copper,L2,Inr')
    with pytest.raises(GerberError, match=r'board\.g2l: conflicting FileFunction'):
        read_artwork(source, mappings=mappings)


def test_mapping_and_unattributed_files(tmp_path: Path):
    art = image('Copper,L1,Top', 'D10*\nX4000000Y4000000D03*')
    data = board(art)
    data['renamed.ger'] = data.pop('top.gbr').replace('%TF.FileFunction,Copper,L1,Top*%', '')
    data['bottom.gbl'] = data.pop('bottom.gbr').replace('%TF.FileFunction,Copper,L2,Bot*%', '')
    write_job(tmp_path, data)
    with pytest.raises(GerberError, match='renamed.ger: ambiguous'):
        read_artwork(tmp_path)
    imported = read_artwork(tmp_path, mappings={'renamed.ger': FileMapping('Copper,L1,Top')})
    assert (imported.copper[1] ^ box(3, 3, 5, 5)).is_empty()


@pytest.mark.parametrize('change, expected', [
    ('%IFprivate.gbr*%', r'top.gbr:\d+: unsupported extended command IF'),
    ('G92*', r'top.gbr:\d+: unsupported command G92'),
    ('%AMTEST*99,1,1*%', r'top.gbr:\d+: unsupported macro primitive 99'),
    (r'%TF.ProjectId,\uD800*%', r'top.gbr:6: invalid Unicode escape in attribute'),
    ('%TF.FileFunction,Copper,L2,Bot*%', r'top.gbr:6: conflicting TF.FileFunction'),
])
def test_command_diagnostics(tmp_path: Path, change: str, expected: str):
    data = board(image('Copper,L1,Top', change))
    with pytest.raises(GerberError, match=expected):
        read_artwork(write_job(tmp_path, data))


@pytest.mark.parametrize('problem, message', [
    ('count', 'two, four or six copper'), ('duplicates', 'duplicate Copper'), ('profile', 'Missing board profile'),
    ('open', 'open or branching'), ('face', 'order/face'), ('coordinates', 'SameCoordinates conflicts'),
    ('polarity', 'conflicting file polarity'), ('function', 'conflicting FileFunction'),
    ('missing-file', 'missing member'), ('jobs', 'Multiple fabrication jobs'),
    ('array', 'single board'), ('profiles', 'disjoint profiles'),
])
def test_inventory_diagnostics(tmp_path: Path, problem: str, message: str):
    data = board(image('Copper,L1,Top'))
    if problem == 'count':
        del data['bottom.gbr']
    elif problem == 'duplicates':
        data['bottom.gbr'] = data['top.gbr']
    elif problem == 'profile':
        del data['edge.gbr']
    elif problem == 'open':
        data['edge.gbr'] = data['edge.gbr'].replace('X0Y0D01*', '')
    elif problem == 'face':
        data['bottom.gbr'] = data['bottom.gbr'].replace('L2,Bot', 'L2,Top')
    elif problem == 'coordinates':
        for name, origin in [('top.gbr', 'Original'), ('bottom.gbr', 'Aux')]:
            data[name] = f'%TF.SameCoordinates,{origin}*%\n' + data[name]
    elif problem in ('polarity', 'function', 'missing-file'):
        data['board.gbrjob'] = json.dumps({'FilesAttributes': [{
            'Path': 'absent' if problem == 'missing-file' else 'top.gbr',
            'FileFunction': 'Profile' if problem == 'function' else 'Copper,L1,Top',
            'FilePolarity': 'Negative' if problem == 'polarity' else 'Positive'}]})
    elif problem == 'array':
        data['top.gbr'] = '%TF.Part,Array*%\n' + data['top.gbr']
    elif problem == 'profiles':
        data['edge.gbr'] = data['edge.gbr'].replace('M02*', rectangle(14000000, 0, 18000000, 4000000) + '\nM02*')
    elif problem == 'jobs':
        data.update({'one.gbrjob': '{}', 'two.gbrjob': '{}'})
    with pytest.raises(GerberError, match=message):
        read_artwork(write_job(tmp_path, data))


def six_layer_board() -> Dict[str, str]:
    pad = 'D10*\nX2000000Y3000000D03*'
    data = board(image('Copper,L1,Top', pad), bottom=image('Copper,L6,Bot', pad))
    data['bottom.gbl'] = data.pop('bottom.gbr').replace('%TF.FileFunction,Copper,L6,Bot*%', '')
    data['inner1.g1'] = image('Copper,L2,Inr', pad).replace('%TF.FileFunction,Copper,L2,Inr*%', '')
    data['inner2.g2'] = image('Copper,L3,Inr', pad).replace('%TF.FileFunction,Copper,L3,Inr*%', '')
    data['board-In3.Cu.gbr'] = image('Copper,L4,Inr', pad).replace('%TF.FileFunction,Copper,L4,Inr*%', '')
    data['board_in4_cu.gbr'] = image('Copper,L5,Inr', pad).replace('%TF.FileFunction,Copper,L5,Inr*%', '')
    data['pth.drl'] = image('Plated,1,6,PTH', 'D10*\nX2000000Y3000000D03*', definitions='%ADD10C,0.4*%')
    data['board.gbrjob'] = json.dumps({'GeneralSpecs': {'LayerNumber': 6}, 'FilesAttributes': []})
    return data


@pytest.mark.parametrize(('scenario', 'message'), [
    ('six', None),
    ('five_with_job', r'invalid Gerber job: expected two, four or six copper layers, got 5'),
    ('five_without_job', r'Expected two, four or six copper layers, found 5 \(job None\)'),
    ('four_bad_order', 'invalid copper order/face'),
])
def test_six_layer_fabrication_job(tmp_path: Path, scenario: str, message: Optional[str]):
    if scenario == 'four_bad_order':
        pad = 'D10*\nX2000000Y3000000D03*'
        data = board(image('Copper,L1,Top', pad), bottom=image('Copper,L4,Bot', pad))
        data['inner1.gbr'] = image('Copper,L2,Inr', pad)
        data['inner4.gbr'] = image('Copper,L5,Inr', pad)
    else:
        data = six_layer_board()
        if scenario in ('five_with_job', 'five_without_job'):
            del data['board_in4_cu.gbr']
        if scenario == 'five_with_job':
            data['board.gbrjob'] = json.dumps({'GeneralSpecs': {'LayerNumber': 5}, 'FilesAttributes': []})
            data['pth.drl'] = image('Plated,1,5,PTH', 'D10*\nX2000000Y3000000D03*',
                                    definitions='%ADD10C,0.4*%')
        elif scenario == 'five_without_job':
            del data['board.gbrjob']

    if message is not None:
        with pytest.raises(GerberError, match=message):
            read_artwork(write_job(tmp_path, data))
        return

    result = read_artwork(write_job(tmp_path, data))
    assert set(result.copper) == {1, 2, 3, 4, 5, 6}
    expected_pad = box(1, 2, 3, 4)
    for layer in range(1, 7):
        assert (result.copper[layer] ^ expected_pad).is_empty()
    net = reconstruct_nets(result, plating_um=25)
    assert len(net.components) == 1
    assert set(net.components[0].copper) == {1, 2, 3, 4, 5, 6}


def test_overlapping_repeats_composite_complete_blocks_in_order(tmp_path: Path):
    # The clear feature in the first copy lies at the center of the next dark pad.
    drawing = ('D10*\n%SRX2Y1I2J0*%\n%LPD*%\nX4000000Y4000000D03*\n'
               '%LPC*%\nD11*\nX6000000Y4000000D03*\n%SR*%')
    top = image('Copper,L1,Top', drawing, definitions='%ADD10R,2X2*%\n%ADD11R,1X1*%')
    copper = read_artwork(write_job(tmp_path, board(top))).copper[1]
    assert (copper ^ box(3, 3, 7, 5)).is_empty()


def test_repeated_arcs_restore_quadrant_and_interpolation_modes(tmp_path: Path):
    # Each copy starts with the same quarter circle. The first ends in linear, multi-quadrant mode.
    drawing = ('D10*\nG74*\nG03*\nX3000000Y2000000D02*\n%SRX2Y1I5J0*%\n%LPD*%\n'
               'X2000000Y3000000I1000000J0D01*\nG01*\nG75*\n%SR*%')
    top = image('Copper,L1,Top', drawing, definitions='%ADD10C,0.2*%')
    copper = read_artwork(write_job(tmp_path, board(top))).copper[1]
    for offset in (0, 5):
        assert (box(offset + 2.69, 2.69, offset + 2.72, 2.72) - copper).is_empty()
        assert (box(offset + 2.49, 2.49, offset + 2.51, 2.51) & copper).is_empty()


def test_disjoint_copper_reports_registration_error(tmp_path: Path):
    top = image('Copper,L1,Top', 'D10*\nX99000000Y99000000D03*')
    write_job(tmp_path, board(top))
    with pytest.raises(GerberError, match='top.gbr: image is disjoint'):
        read_artwork(tmp_path)


def test_arc_stroke_profile_has_closed_quantized_chords(tmp_path: Path):
    outline = ('G75*\nD10*\nX0Y0D02*\nX8000000Y0D01*\nG03X8000000Y8000000I0J4000000D01*\n'
               'G01X0Y8000000D01*\nX0Y0D01*')
    data = board(image('Copper,L1,Top'))
    data['edge.gbr'] = image('Profile,NP', outline, definitions='%ADD10C,0.2*%')
    profile = read_artwork(write_job(tmp_path, data)).profile
    assert (box(9, 3, 11, 5) - profile).is_empty()
    assert (box(11.9, 0, 12, 0.1) & profile).is_empty()
    assert profile.bbox() == kdb.Box(0, 0, 12000000, 8000000)


def test_metadata_does_not_load_geometry_or_protobuf():
    check = run_python_script("""
from kpex.gerber import FileMapping
from kpex.gerber.inventory import parse_job
import sys
assert parse_job(b'{"GeneralSpecs":{"LayerNumber":2}}')['GeneralSpecs']['LayerNumber'] == 2
assert not {'klayout', 'kpex_protobuf'} & sys.modules.keys()
""")
    assert check.returncode == 0, check.stderr


@pytest.mark.parametrize('bad_name', ['../foreign', '/foreign', 'D:/foreign', 'a//foreign', 'a/../b'])
def test_zip_requires_unique_archive_relative_names(tmp_path: Path, bad_name: str):
    archive = write_job(tmp_path, board(image('Copper,L1,Top')), archive=True)
    with zipfile.ZipFile(archive, 'a') as z:
        z.writestr(bad_name, b'')
    with pytest.raises(GerberError, match='invalid ZIP member'):
        read_artwork(archive)


def test_archive_rejects_link_instead_of_silently_omitting_drill(tmp_path: Path):
    archive = write_job(tmp_path, board(image('Copper,L1,Top')), archive=True)
    link = zipfile.ZipInfo('batch/holes')
    link.create_system = 3
    link.external_attr = 0o120777 << 16
    with zipfile.ZipFile(archive, 'a') as z:
        z.writestr(link, b'../private')
    with pytest.raises(GerberError, match='invalid ZIP member'):
        read_artwork(archive)


def test_duplicate_zip_member_cannot_replace_board_outline(tmp_path: Path):
    archive = write_job(tmp_path, board(image('Copper,L1,Top')), archive=True)
    with zipfile.ZipFile(archive, 'a') as z, pytest.warns(UserWarning, match='Duplicate'):
        z.writestr('batch/edge.gbr', b'')
    with pytest.raises(GerberError, match='duplicate'):
        read_artwork(archive)


def test_job_with_duplicate_layer_number_is_ambiguous(tmp_path: Path):
    data = board(image('Copper,L1,Top'))
    data['board.gbrjob'] = '{"GeneralSpecs":{"LayerNumber":4,"LayerNumber":2}}'
    with pytest.raises(GerberError, match='board.gbrjob: .*duplicate.*LayerNumber'):
        read_artwork(write_job(tmp_path, data))


def test_file_role_mapping_cannot_silently_omit_a_layer(tmp_path: Path):
    data = board(image('Copper,L1,Top'))
    data['drill.ger'] = image('Plated,1,2,PTH').replace('%TF.FileFunction,Plated,1,2,PTH*%', '')
    with pytest.raises(GerberError, match='drill.ger: .*FileFunction'):
        read_artwork(write_job(tmp_path, data), mappings={'drill.ger': FileMapping('Platde,1,2,PTH')})


def test_edge_plating_needs_a_conductor_model(tmp_path: Path):
    data = board(image('Copper,L1,Top'))
    data['edge.gbr'] = data['edge.gbr'].replace('Profile,NP', 'Profile,P')
    with pytest.raises(GerberError, match='edge.gbr: .*edge plating'):
        read_artwork(write_job(tmp_path, data))


@pytest.mark.parametrize('archive', [False, True])
def test_package_limits_cover_the_entire_job(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, archive: bool):
    # Keep the archive tiny while checking both sides of each inclusive limit.
    data = board(image('Copper,L1,Top'))
    path = write_job(tmp_path, data, archive=archive)
    size = (sum(len(text.encode('utf-8')) for text in data.values()) if archive else
            sum((path / name).stat().st_size for name in data))
    monkeypatch.setattr('kpex.gerber.inventory._MAX_UNPACKED_BYTES', size)
    monkeypatch.setattr('kpex.gerber.inventory._MAX_MEMBERS', len(data))
    assert set(read_artwork(path).copper) == {1, 2}
    monkeypatch.setattr('kpex.gerber.inventory._MAX_UNPACKED_BYTES', size - 1)
    with pytest.raises(GerberError, match='uncompressed bytes'):
        read_artwork(path)
    monkeypatch.setattr('kpex.gerber.inventory._MAX_UNPACKED_BYTES', size + 1)
    monkeypatch.setattr('kpex.gerber.inventory._MAX_MEMBERS', len(data) - 1)
    with pytest.raises(GerberError, match='members'):
        read_artwork(path)


def test_repeat_limit_includes_successive_blocks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # Both blocks fit individually. Their combined six flashes must count together.
    repeat = '%SRX3Y1I3J0*%\nX2000000Y{}D03*\n%SR*%'
    data = board(image('Copper,L1,Top', 'D10*\n' + repeat.format(2000000) + '\n' + repeat.format(5000000)))
    path = write_job(tmp_path, data)
    monkeypatch.setattr('kpex.gerber.commands._MAX_REPEAT_COMMANDS', 6)
    assert read_artwork(path).copper[1].count() == 6
    monkeypatch.setattr('kpex.gerber.commands._MAX_REPEAT_COMMANDS', 5)
    with pytest.raises(GerberError, match=r'top.gbr:\d+: step-and-repeat exceeds 5'):
        read_artwork(path)


@pytest.mark.parametrize('drawing, line, message', [
    ('%LPD*', 6, 'unterminated Gerber command'),
    ('%LPD%', 6, 'extended command needs a terminating'),
    ('%LPD*LPC*%', 6, 'multiple extended commands'),
    ('%FSLAX24Y24*%', 6, 'unsupported coordinate format'),
    ('%MOIN*%', 6, 'invalid or repeated units'),
    ('%LPX*%', 6, 'unsupported polarity'),
    ('%ADD*%', 6, 'invalid aperture definition'),
    ('D04*', 6, 'unsupported command D04'),
    ('M01*', 6, 'unsupported Gerber command M01'),
    ('G36*\nG36*', 7, 'nested region'),
    ('G36*\nX0Y0D01*', 7, 'expected a move followed by region contour draws'),
    ('G37*', 6, 'unmatched region end'),
    ('G36X0Y0D02*', 6, 'combined region delimiters'),
    ('%SRX10000000Y1I2J0*%', 6, 'excessive step-and-repeat count'),
    ('%SR*%', 6, 'unsupported or unmatched step-and-repeat'),
    ('%SRX2Y1I2J0*%\n%ADD11C,0.2*%\n%SR*%', 7, 'AD definition inside step-and-repeat'),
    ('%SRX2Y1I2J0*%\nD10*\nX2000000Y3000000D03*', 6, 'unclosed SR block'),
])
def test_preflight_reports_malformed_commands_at_original_line(drawing: str, line: int, message: str):
    with pytest.raises(GerberError, match=rf'top\.gbr:{line}: {message}'):
        normalized_artwork(image('Copper,L1,Top', drawing), 'top.gbr', False)


def test_profile_requires_a_circular_aperture():
    with pytest.raises(GerberError, match=r'edge\.gbr:5: profile requires a circular drawing aperture'):
        normalized_artwork(image('Profile,NP', definitions='%ADD10R,1X2*%'), 'edge.gbr', True)


@pytest.mark.parametrize('missing', ['%FSLAX46Y46*%', '%MOMM*%', 'M02*'])
def test_empty_copper_image_still_needs_format_units_and_end(missing: str):
    source = image('Copper,L1,Top').replace(missing, '')
    with pytest.raises(GerberError, match=r'top\.gbr: expected .*FS.*MO.*M02'):
        normalized_artwork(source, 'top.gbr', False)


@pytest.mark.parametrize('missing', ['%FSLAX46Y46*%', '%MOMM*%'])
def test_drawing_before_coordinate_declarations_is_rejected(missing: str):
    source = image('Copper,L1,Top', 'X1Y2D02*').replace(missing, '')
    with pytest.raises(GerberError, match=r'top\.gbr:6: specify coordinate format .* before drawing'):
        normalized_artwork(source, 'top.gbr', False)


def test_trailing_zero_suppression_respects_signed_coordinate_width():
    # In 2.4 format both spellings mean -1.25 mm. The sign occupies no digit.
    coordinates = GerberCoordinates()
    coordinates.declare('FSTAX24Y24', 'top.gbr:1')
    coordinates.declare('MOMM', 'top.gbr:2')
    assert coordinates.decode('X', '-0125', 'top.gbr:3') == -1_250_000
    assert coordinates.decode('X', '-012500', 'top.gbr:4') == -1_250_000
    with pytest.raises(GerberError, match=r'top\.gbr:5: X-0012500 exceeds declared coordinate format'):
        coordinates.decode('X', '-0012500', 'top.gbr:5')


@pytest.mark.parametrize('x', [-2147483648, -2147483647, 2147483646, 2147483647])
def test_preflight_excludes_unsafe_native_endpoints(x: int):
    # The adjacent interior points remain usable. Avoid handing exact native
    # endpoints to a geometry operation even on regressions (KLayout #2552).
    drawing = image('Copper,L1,Top', f'D10*\nX{x}Y1D03*')
    if x in (-2147483648, 2147483647):
        with pytest.raises(GerberError, match=r'top.gbr:\d+: .*outside the supported artwork grid'):
            normalized_artwork(drawing, 'top.gbr', False)
    else:
        assert f'X{x}Y1D03*' in normalized_artwork(drawing, 'top.gbr', False)


def test_inch_coordinate_exceeds_grid_even_when_it_fits_the_format(tmp_path: Path):
    # 85 in is 2159 mm. Checking just the raw digits misses native overflow.
    top = image('Copper,L1,Top', 'D10*\nX85000000Y1D03*', units='IN')
    with pytest.raises(GerberError, match=r'top.gbr:\d+: X85000000 outside the supported artwork grid'):
        read_artwork(write_job(tmp_path, board(top)))


@pytest.mark.parametrize('definition', ['R,2X2X1', 'P,2X6X0X1'])
@pytest.mark.parametrize('clear', [True, False])
def test_unrenderable_aperture_hole_diagnosed_before_deposit_or_clear(
        tmp_path: Path, definition: str, clear: bool):
    # The transparent centre must leave whatever was under it intact.
    pad = 'X4000000Y4000000D03*'
    background = f'D11*\n{pad}\n%LPC*%\n' if clear else ''
    data = image('Copper,L1,Top', background + 'D10*\n' + pad,
                 definitions=f'%ADD10{definition}*%\n%ADD11R,4X4*%')
    with pytest.raises(GerberError, match=r'top.gbr:5: .*hole'):
        read_artwork(write_job(tmp_path, board(data)))


def test_block_with_clear_over_existing_pad_is_not_flattened(tmp_path: Path):
    # Flattening the block would leave a solid pad under the cleared centre.
    block = ('%ABD12*%\nD10*\nX0Y0D03*\n%LPC*%\nD11*\nX0Y0D03*\n%AB*%\n%LPD*%\n'
             'D10*\nX5000000Y3000000D03*\nD12*\nX5000000Y3000000D03*')
    data = image('Copper,L1,Top', block, definitions='%ADD10R,2X2*%\n%ADD11R,1X1*%')
    with pytest.raises(GerberError, match=r'top.gbr:7: .*aperture block'):
        read_artwork(write_job(tmp_path, board(data)))


@pytest.mark.parametrize('purpose', ['NonMaterial', 'Profile'])
def test_nonmaterial_marks_cannot_create_extra_conductors(tmp_path: Path, purpose: str):
    tools = f'%ADD10R,2X2*%\n%TA.AperFunction,{purpose}*%\n%ADD11C,0.2*%\n%TD*%'
    data = image('Copper,L1,Top', 'D10*\nX4000000Y4000000D03*\nD11*\n' + rectangle(0, 0, 12000000, 8000000),
                 definitions=tools)
    with pytest.raises(GerberError, match=f'top.gbr:6: .*{purpose}'):
        read_artwork(write_job(tmp_path, board(data)))


def test_wrapped_attributes_keep_members_source_offsets_and_mask(tmp_path: Path):
    data = board(image('Copper,L1,Top'))
    data['mask.gbr'] = image('Soldermask,Top', 'D10*\nX4000000Y4000000D03*',
                             polarity='Negative').replace('Soldermask', '\r\nSolder\nmask')
    data['drill.gbr'] = image('Plated,1,2,PTH', definitions='%ADD10C,0.5*%').replace('Plated,', '\nPlated,')
    art = read_artwork(write_job(tmp_path, data))
    assert (art.masks['Top'] ^ (art.profile - box(3, 3, 5, 5))).is_empty()
    assert any(item.function == 'Plated,1,2,PTH' for item in art.files)
    mask = next(item for item in art.files if item.path == 'mask.gbr')
    event = next(a for a in mask.attributes if a.name == '.FilePolarity')
    assert event.line == 6 and mask.text[event.offset:].startswith('%TF.FilePolarity')
    assert mask.text == data['mask.gbr']
    assert event.offset == data['mask.gbr'].index('%TF.FilePolarity')


@pytest.mark.parametrize('signature', ['', '\ufeff'])
def test_leading_nc_comments_do_not_hide_drill_inventory(tmp_path: Path, signature: str):
    data = board(image('Copper,L1,Top'))
    data['holes.nc'] = (signature + '; CAM\n; lot 3\nM48\n; #@! TF.FileFunction,Plated,1,2,PTH\nMETRIC\n'
                        'T01C0.4\n%\nT01\nX2.0Y4.0\nM30\n')
    result = read_artwork(write_job(tmp_path, data))
    assert ('holes.nc', 'Plated,1,2,PTH') in [(f.path, f.function) for f in result.files]


@pytest.mark.parametrize('command,line', [
    ('%LPC*%', 9), ('%LPC*%', 14), ('%LMX*%', 14), ('%TO.N,other*%', 14),
    ('G04 #@! TO.N,other*', 14), ('G54D10*', 14), ('D10*', 14), ('D03*', 14),
])
def test_region_rejects_non_contour_commands(tmp_path: Path, command: str, line: int):
    # A polarity change on either side of the contour used to erase 4 mm²
    # of the pad because the renderer applied the polarity at G37.
    square = rectangle(3000000, 3000000, 5000000, 5000000)
    top = image('Copper,L1,Top', f'D10*\nX4000000Y4000000D03*\nG36*\n{square}\nG37*',
                definitions='%ADD10R,4X4*%').splitlines()
    top.insert(line - 1, command)
    with pytest.raises(GerberError, match=rf'top\.gbr:{line}: .*region'):
        read_artwork(write_job(tmp_path, board('\n'.join(top))))


def test_plain_comment_between_region_draws_preserves_the_fill(tmp_path: Path):
    # Gerber §4.10.4.8 places G04 comments inside a contour.
    square = rectangle(3000000, 3000000, 5000000, 5000000).splitlines()
    square.insert(2, 'G04 first fully-coincident linear segment*')
    top = image('Copper,L1,Top', '\n'.join(['G36*', *square, 'G37*']))
    assert (read_artwork(write_job(tmp_path, board(top))).copper[1] ^ box(3, 3, 5, 5)).is_empty()


@pytest.mark.parametrize('mode', ['G74', 'G75'])
def test_region_accepts_quadrant_mode_before_an_arc(tmp_path: Path, mode: str):
    # Rounded corner of radius 1 mm at (4, 4), with the quadrant mode
    # declared inside the region as in rounded pads from KiCad.
    drawing = ('G36*\nX3000000Y3000000D02*\nX4000000Y3000000D01*\n'
               f'{mode}*\nG03*\nX5000000Y4000000I0J1000000D01*\nG01*\n'
               'X5000000Y5000000D01*\nX3000000Y5000000D01*\nX3000000Y3000000D01*\nG37*')
    copper = read_artwork(write_job(tmp_path, board(image('Copper,L1,Top', drawing)))).copper[1]
    # The first probe lies inside the arc but outside its straight chord.
    assert (box(4.55, 3.35, 4.65, 3.45) - copper).is_empty()
    assert (box(4.85, 3.05, 4.95, 3.15) & copper).is_empty()


@pytest.mark.parametrize('clear', [False, True])
def test_polarity_before_region_applies_to_the_whole_contour(tmp_path: Path, clear: bool):
    square = rectangle(3000000, 3000000, 5000000, 5000000)
    polarity = '%LPC*%' if clear else '%LPD*%'
    top = image('Copper,L1,Top', f'D10*\nX4000000Y4000000D03*\n{polarity}\nG36*\n{square}\nG37*\n%LPD*%',
                definitions='%ADD10R,4X4*%')
    copper = read_artwork(write_job(tmp_path, board(top))).copper[1]
    expected = box(2, 2, 6, 6)
    if clear:
        expected -= box(3, 3, 5, 5)
    assert (copper ^ expected).is_empty()


@pytest.mark.parametrize('boundary', ['next-contour', 'end-region', 'end-file'])
def test_region_requires_closed_contours_and_end_marker(tmp_path: Path, boundary: str):
    data = board(image('Copper,L1,Top'))
    contour = rectangle(0, 0, 12000000, 8000000)
    if boundary != 'end-file':
        contour = contour.rsplit('\n', 1)[0]
        if boundary == 'next-contour':
            contour += '\n' + rectangle(2000000, 2000000, 3000000, 3000000)
        contour += '\nG37*'
    data['edge.gbr'] = image('Profile,NP', 'G01*\nG36*\n' + contour, definitions='')
    with pytest.raises(GerberError, match=r'edge.gbr:\d+: .*(contour|region)'):
        read_artwork(write_job(tmp_path, data))


@pytest.mark.parametrize('member', ['top.gbr', 'holes.gbr'])
def test_metadata_after_end_cannot_reverse_material(tmp_path: Path, member: str):
    source = image('Copper,L1,Top', 'D10*\nX4000000Y4000000D03*').replace('%TF.FilePolarity,Positive*%', '')
    data = board(source)
    if member == 'holes.gbr':
        data[member] = image('Plated,1,2,PTH', definitions='%ADD10C,0.5*%').replace('%TF.FilePolarity,Positive*%', '')
    data[member] += '\n%TF.FilePolarity,Negative*%'
    with pytest.raises(GerberError, match=member + r':\d+: .*after M02'):
        read_artwork(write_job(tmp_path, data))


@pytest.mark.parametrize('role,polarity', [('Plated,1,4,PTH', 'Positive'), ('NonPlated,1,2,NPTH', 'Negative')])
def test_drill_inventory_matches_board_and_positive_polarity(tmp_path: Path, role: str, polarity: str):
    data = board(image('Copper,L1,Top'))
    data['holes.gbr'] = image(role, 'D10*\nX4000000Y4000000D03*', definitions='%ADD10C,0.5*%', polarity=polarity)
    with pytest.raises(GerberError, match=r'holes.gbr: .*(through span|positive)'):
        read_artwork(write_job(tmp_path, data))


def test_unicode_project_comparison_preserves_field_boundaries(tmp_path: Path):
    data = board(image('Copper,L1,Top'))
    for path, name in [('top.gbr', r'Board A\u002C2'), ('bottom.gbr', r'Board\U00000020A\u002C2')]:
        data[path] = f'%TF.ProjectId,{name},f81d4fae-7dec-11d0-a765-00a0c91e6bf6,1*%\n' + data[path]
    data['job.gbrjob'] = json.dumps({'GeneralSpecs': {'ProjectId': {'Name': 'Board A,2'}}})
    assert len(read_artwork(write_job(tmp_path, data)).copper) == 2


@pytest.mark.parametrize('comment', ['G04text D99', 'G04123', 'G4 note'])
def test_comment_without_space_preserves_following_flash(tmp_path: Path, comment: str):
    source = image('Copper,L1,Top', f'{comment}*\nD10*\nX4000000Y4000000D03*')
    assert (read_artwork(write_job(tmp_path, board(source))).copper[1] ^ box(3, 3, 5, 5)).is_empty()


@pytest.mark.parametrize('repeat', [False, True])
def test_render_diagnostic_points_to_original_command(tmp_path: Path, repeat: bool):
    draw = 'D99*\nX4000000Y4000000D03*'
    if repeat:
        draw = '%SRX2Y1I2J0*%\n%LPD*%\n' + draw + '\n%SR*%'
    source = image('Copper,L1,Top', 'G04 first*\nG04 second*\n' + draw)
    line = source[:source.index('D99')].count('\n') + 1
    with pytest.raises(GerberError) as err:
        read_artwork(write_job(tmp_path, board(source), archive=True))
    assert f'batch/top.gbr:{line}:' in str(err.value)
    assert 'layer3.gbr' not in str(err.value)


def test_unterminated_copper_region_does_not_vanish(tmp_path: Path):
    # Keep a valid independent profile. An unfinished copper region used
    # to produce an apparently valid board with an empty signal layer.
    draw = 'G01*\nG36*\n' + rectangle(1000000, 1000000, 3000000, 3000000)
    top = image('Copper,L1,Top', draw)
    with pytest.raises(GerberError, match=r'top.gbr:\d+: .*G37'):
        read_artwork(write_job(tmp_path, board(top)))


@pytest.mark.parametrize('role', ['Plated,1,2,NPTH', 'NonPlated,1,2,PTH',
                                  'Plated,1,2,Blind', 'NonPlated,1,2,Buried'])
def test_hole_type_agrees_with_through_span_and_plating(tmp_path: Path, role: str):
    data = board(image('Copper,L1,Top'))
    data['holes.gbr'] = image(role, 'D10*\nX2000000Y2000000D03*', definitions='%ADD10C,0.5*%')
    with pytest.raises(GerberError, match=r'holes.gbr: .*through span'):
        read_artwork(write_job(tmp_path, data))


def test_escaped_comma_cannot_supply_a_missing_copper_role_field(tmp_path: Path):
    valid = image(r'Copper,L1,T\u006Fp')
    assert set(read_artwork(write_job(tmp_path, board(valid))).copper) == {1, 2}
    with pytest.raises(GerberError, match=r'top.gbr: .*FileFunction'):
        read_artwork(write_job(tmp_path, board(image(r'Copper,L1\u002CTop'))))


@pytest.mark.parametrize('code', ['G41', 'G42'])
def test_short_comment_opcode_does_not_consume_other_commands(tmp_path: Path, code: str):
    data = image('Copper,L1,Top', f'{code}*\nD10*\nX4000000Y4000000D03*')
    with pytest.raises(GerberError, match=f'top.gbr:6: .*{code}'):
        read_artwork(write_job(tmp_path, board(data)))


@pytest.mark.parametrize('member', ['top.gbr', 'layer3.gbr', 'a-layer3.gbr'])
def test_macro_error_maps_generated_filename_once(tmp_path: Path, member: str):
    # Unknown macro names reach the native renderer. These source members
    # can themselves contain the renderer's temporary filename.
    data = board(image('Copper,L1,Top', 'D10*\nX4000000Y4000000D03*',
                       definitions='G04 one*\nG04 two*\n%ADD10MISSING,2*%'))
    data[member] = data.pop('top.gbr')
    with pytest.raises(GerberError) as error:
        read_artwork(write_job(tmp_path, data, archive=True))
    message = str(error.value)
    assert f'batch/{member}:7:' in message
    assert 'batch/batch/' not in message and 'batch/edge.gbr' not in message


@pytest.mark.parametrize('separator', ['\n', '\r\n', '\r'])
def test_member_line_uses_original_line_endings(tmp_path: Path, separator: str):
    data = image('Copper,L1,Top', 'G04 note*\nD99*\nX4000000Y4000000D03*')
    with pytest.raises(GerberError, match='batch/top.gbr:7:'):
        read_artwork(write_job(tmp_path, board(data.replace('\n', separator)), archive=True))


@pytest.mark.parametrize('role, job', [('Other', False), ('OtherDrawing', False), ('OtherDrawing', True)])
def test_auxiliary_description_keeps_escaped_comma_in_one_field(tmp_path: Path, role: str, job: bool):
    data = board(image('Copper,L1,Top', 'D10*\nX4000000Y4000000D03*'))
    data['aux.gbr'] = image(role + r',Fiducials\u002C tooling', 'D10*\nX8000000Y4000000D03*')
    if job:
        data['board.gbrjob'] = json.dumps({'FilesAttributes': [
            {'Path': 'aux.gbr', 'FileFunction': role + ',Fiducials, tooling'}]})
    result = read_artwork(write_job(tmp_path, data))
    assert result.ignored_files == ('aux.gbr',)
    assert (result.copper[1] ^ box(3, 3, 5, 5)).is_empty()
