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
import re
from typing import Dict, Optional

import klayout.db as kdb
import pytest

from kpex.gerber import GerberError, read_artwork
from kpex.gerber.connectivity import BoardConnectivity, TerminalSeed, reconstruct_nets
from tests.gerber.fixtures import board, box, image, nc, rectangle, write_job


def flash(x: int, y: int, name: Optional[str] = None) -> str:
    contents = f'D10*\nX{x * 1000000}Y{y * 1000000}D03*'
    return contents if name is None else f'%TO.N,{name}*%\n{contents}\n%TD*%'


def four_layer() -> Dict[str, str]:
    # The via at (2,3) has pads on L1/L4. L2's plane has a concentric antipad.
    # A second via is a straight plated slot. The third drill is nonplated.
    pads = '\n'.join([flash(2, 3), flash(7, 3), flash(10, 3)])
    files = board(image('Copper,L1,Top', pads + '\n' + flash(5, 6)),
                  bottom=image('Copper,L4,Bot', pads))
    files['inner2.gbr'] = image('Copper,L2,Inr', 'D10*\nX2000000Y3000000D03*\n%LPC*%\n'
                                'D11*\nX2000000Y3000000D03*', definitions='%ADD10R,3X3*%\n%ADD11C,1*%')
    files['inner3.gbr'] = image('Copper,L3,Inr', flash(2, 3))
    files['via.xnc'] = nc('Plated,1,4,PTH', 'X2Y3\nG00X6.8Y3\nM15\nG01X7.2Y3\nM16')
    files['npth.gbr'] = image('NonPlated,1,4,NPTH,Drill', flash(10, 3), definitions='%ADD10C,0.5*%')
    return files


def test_four_foil_wall_contact_slot_and_npth(tmp_path: Path):
    art = read_artwork(write_job(tmp_path, four_layer()))
    pcb = reconstruct_nets(art, plating_um=25, seeds=[
        TerminalSeed('via', 1, 2.45, 3), TerminalSeed('via', 4, 2.45, 3), TerminalSeed('via', 3, 2.45, 3),
        TerminalSeed('plane', 2, 2.65, 3), TerminalSeed('slot', 1, 7.6, 3), TerminalSeed('slot', 4, 7.6, 3)])
    nets = {c.name: c for c in pcb.components}
    assert len(nets) == 6  # via, plane, slot, two NPTH pads, one orphan island
    assert sum(not c.named for c in pcb.components) == 3
    # 128 chords leave at most r * (1 - cos(pi/128)) sagitta per side.
    barrel = nets['via'].barrel.bbox()
    assert barrel.center() == kdb.Point(2000000, 3000000)
    assert abs(barrel.width() - 550000) < 200 and abs(barrel.height() - 550000) < 200
    assert (nets['via'].barrel & pcb.bores).is_empty()
    assert (nets['via'].copper[2] ^ nets['via'].barrel).is_empty()
    assert nets['plane'].barrel.is_empty() and set(nets['plane'].copper) == {2}
    assert (nets['plane'].copper[2] & nets['via'].barrel).is_empty()
    assert nets['slot'].barrel.bbox().width() - nets['slot'].barrel.bbox().height() == pytest.approx(400000, abs=500)
    for check in [box(1.95, 2.95, 2.05, 3.05), box(6.7, 2.95, 7.3, 3.05), box(9.95, 2.95, 10.05, 3.05)]:
        assert (check - pcb.bores).is_empty()
    for c in pcb.components:
        assert all((slice_ & pcb.bores).is_empty() for slice_ in c.copper.values())


def test_overlapping_layers_remain_separate_without_drill(tmp_path: Path):
    art = read_artwork(write_job(tmp_path, board(image('Copper,L1,Top', flash(2, 3)),
                    bottom=image('Copper,L2,Bot', flash(2, 3)))))
    with pytest.raises(GerberError, match='explicitly declare'):
        reconstruct_nets(art)
    islands = reconstruct_nets(art, drill_free=True).components
    assert [(c.name, c.named, set(c.copper)) for c in islands] == [
        ('unnamed-1', False, {1}), ('unnamed-2', False, {2})]
    named = reconstruct_nets(art, drill_free=True, seeds=[TerminalSeed('unnamed-1', 2, 2, 3)]).components
    assert [(c.name, c.named) for c in named] == [('unnamed-2', False), ('unnamed-1', True)]


@pytest.mark.parametrize('bad,reason', [
    ('span', 'through span'), ('blind', 'through span'), ('plating', 'plating'), ('units', 'format'),
    ('drill-free', 'drill-free'), ('outside', 'outside'), ('mixed', 'plating'),
    ('wall', 'wall thickness'), ('touch', 'nonplated bore'), ('tool-plating', 'tool plating'),
    ('backdrill', 'partial-depth')])
def test_drill_diagnostics(tmp_path: Path, bad: str, reason: str):
    data = four_layer()
    via = data['via.xnc']
    if bad == 'span':
        via = via.replace('1,4,PTH', '1,2,PTH')
    elif bad == 'blind':
        via = via.replace('PTH', 'Blind')
    elif bad == 'plating':
        via = via.replace('Plated,1,4,PTH', 'MixedPlating,1,4')
    elif bad == 'units':
        via = via.replace('METRIC', 'METRIC,TZ').replace('X2Y3', 'X2000Y3000')
    elif bad == 'outside':
        via = via.replace('X2Y3', 'X42Y3')
    elif bad == 'mixed':
        via = via.replace('T01C', ';TYPE=NON_PLATED\nT01C')
    elif bad == 'tool-plating':
        via = via.replace('T01C', '; #@! TA.AperFunction,NonPlated,NPTH,MechanicalDrill\nT01C')
    elif bad == 'backdrill':
        via = via.replace('T01C', '; #@! TA.AperFunction,Plated,BackDrill\nT01C')
    elif bad == 'touch':
        via = via.replace('X2Y3', 'X10Y3')
    data['via.drl' if bad == 'units' else 'via.xnc'] = via
    if bad == 'units':
        del data['via.xnc']
    with pytest.raises(GerberError, match=reason):
        reconstruct_nets(read_artwork(write_job(tmp_path, data)), plating_um=None if bad == 'wall' else 25,
                         drill_free=bad == 'drill-free')


@pytest.mark.parametrize('syntax', ['native', 'comment'])
def test_names_only_follow_surviving_deposits(tmp_path: Path, syntax: str):
    # The old A flash is erased completely. B occupies the same XY after the clear.
    # C's annular remnant cannot claim an unlabelled re-deposit in its cleared centre.
    draw = (flash(2, 3, 'A') + '\n%LPC*%\n' + flash(2, 3) + '\n%LPD*%\n' + flash(2, 3, 'B') +
            '\n' + flash(8, 3, 'C') + '\n%LPC*%\nD11*\nX8000000Y3000000D03*\n'
            '%LPD*%\nD12*\nX8000000Y3000000D03*')
    if syntax == 'comment':
        draw = re.sub(r'%(T[OD][^*]*)\*%', r'G04 #@! \1*', draw)
    copper = image('Copper,L1,Top', draw, definitions='%ADD10R,2X2*%\n%ADD11R,1X1*%\n%ADD12R,0.4X0.4*%')
    nets = reconstruct_nets(read_artwork(write_job(tmp_path, board(copper))), drill_free=True).components
    assert {c.name for c in nets} == {'B', 'C', 'unnamed-1'}
    by_name = {c.name: c for c in nets}
    assert (by_name['unnamed-1'].copper[1] ^ box(7.8, 2.8, 8.2, 3.2)).is_empty()
    assert by_name['C'].copper[1].area() == 3_000_000_000_000


@pytest.mark.parametrize('problem,reason', [('short', 'Conflicting'), ('open', 'Disconnected'),
                                           ('outside', 'one copper interior'), ('edge', 'one copper interior')])
def test_names_conflict_with_actual_copper(tmp_path: Path, problem: str, reason: str):
    a = flash(2, 3, 'A')
    seeds = []
    if problem == 'open':
        a += '\n' + flash(7, 3, 'A')
    else:
        seeds = [TerminalSeed('B', 1, {'short': 2, 'outside': 9, 'edge': 3}[problem], 3)]
    with pytest.raises(GerberError, match=reason):
        reconstruct_nets(read_artwork(write_job(tmp_path, board(image('Copper,L1,Top', a)))),
                         seeds=seeds, drill_free=True)


# Draws of SIG on a 0.3 mm aperture that cover (6, 3) mm. Except for the explicit
# control, they omit X and Y and end at the current point: full circles of either
# direction around (4, 3), a circular region contour, a modal arc without a D code
# after an unnamed line, and a zero-length draw. Naming the copper, not only drawing
# it, needs the same current point in the artwork and in the net attribution.
CURRENT_POINT_DRAWS = {
    'explicit': '%TO.N,SIG*%\nG75*\nX2000000Y3000000D02*\nG02X2000000Y3000000I2000000J0D01*\n%TD*%',
    'G02': '%TO.N,SIG*%\nG75*\nX2000000Y3000000D02*\nG02I2000000J0D01*\n%TD*%',
    'G03': '%TO.N,SIG*%\nG75*\nX2000000Y3000000D02*\nG03I2000000J0D01*\n%TD*%',
    'region': '%TO.N,SIG*%\nG75*\nG36*\nX2000000Y3000000D02*\nG02I2000000J0D01*\nG37*\n%TD*%',
    'modal': 'G75*\nG01*\nX1000000Y3000000D02*\nX2000000Y3000000D01*\n%TO.N,SIG*%\nG02I2000000J0*\n%TD*%',
    'zero-length': '%TO.N,SIG*%\nG01*\nX6000000Y3000000D02*\nD01*\n%TD*%',
}


def current_point_board(tmp_path: Path, draw: str, touching: bool) -> BoardConnectivity:
    guard = '\n%TO.N,GUARD*%\nX6000000Y3000000D03*\n%TD*%' if touching else ''
    top = image('Copper,L1,Top', f'D10*\n{CURRENT_POINT_DRAWS[draw]}{guard}', definitions='%ADD10C,0.3*%')
    return reconstruct_nets(read_artwork(write_job(tmp_path, board(top))), drill_free=True)


@pytest.mark.parametrize('draw', CURRENT_POINT_DRAWS)
def test_draw_at_current_point_keeps_its_net_name(tmp_path: Path, draw: str):
    net, = current_point_board(tmp_path, draw, touching=False).components
    assert (net.name, net.named) == ('SIG', True)
    assert (box(5.9, 2.9, 5.95, 3.1) - net.copper[1]).is_empty()


@pytest.mark.parametrize('draw', CURRENT_POINT_DRAWS)
def test_draw_at_current_point_conflicts_with_touching_net(tmp_path: Path, draw: str):
    with pytest.raises(GerberError, match=r"Conflicting net names on one copper component: \['GUARD', 'SIG'\]"):
        current_point_board(tmp_path, draw, touching=True)


def test_kicad_fixed_point_inch_slot(tmp_path: Path):
    # .1 inch = 2.54 mm. A start/end G85 slot with explicit fixed-point format.
    files = board(image('Copper,L1,Top', flash(2, 3)))
    files['slots.drl'] = nc('NonPlated,1,2,NPTH', 'X1000Y1000G85X2000Y1000',
        units='INCH,TZ', header='; FORMAT={2:4 / absolute / inch / suppress leading zeros}\n', diameter='0.020')
    pcb = reconstruct_nets(read_artwork(write_job(tmp_path, files)))
    b = pcb.bores.bbox()
    assert b.center() == kdb.Point(3810000, 2540000)
    assert abs(b.width() - 3048000) < 500 and abs(b.height() - 508000) < 500


def ipc_surface(x: int) -> str:
    # Fixed-width KiCad record. Decimil quantization displaces the centre by 0.6 µm.
    return ('P UNITS CUST 0\nP  NNAMEM0001 signal-long-name\n' +
            f'327{"M0001":14}   {"U1":6}-{"1":4}       A01X{x:+07}Y+001181X0400Y0400R000 S0\n999\n')


def test_ipc356_registration_alias_and_conflict(tmp_path: Path):
    files = board(image('Copper,L1,Top', flash(2, 3)))
    art = read_artwork(write_job(tmp_path, files))
    path = tmp_path / 'board.ipc'
    path.write_text(ipc_surface(787), encoding='ascii')
    pcb = reconstruct_nets(art, drill_free=True, ipc356=path)
    assert pcb.components[0].name == 'signal-long-name'
    with pytest.raises(GerberError, match='Conflicting'):
        reconstruct_nets(art, drill_free=True, ipc356=path, seeds=[TerminalSeed('wrong', 1, 2, 3)])
    path.write_text(ipc_surface(807), encoding='ascii')
    with pytest.raises(GerberError, match='registered Gerber flash centre'):
        reconstruct_nets(art, drill_free=True, ipc356=path)


def test_through_hole_ipc_seed_matches_plated_wall(tmp_path: Path):
    art = read_artwork(write_job(tmp_path, four_layer()))
    path = tmp_path / 'fixture.ipc'
    def hole(kind: int, name: str, x: int, designation: str) -> str:
        # Fixed-width fields from the KiCad exporter. These points lie in air.
        return f'{kind}{name:14}   {"VIA":6}      D0197{designation}A00X{x:+07}Y+001181X0400Y0000R000'
    path.write_text('\n'.join(['P UNITS CUST 0', hole(317, 'VIA', 787, 'P'),
                                hole(367, 'N/C', 3937, 'U'), '999']), encoding='ascii')
    pcb = reconstruct_nets(art, plating_um=25, ipc356=path)
    via = next(c for c in pcb.components if c.name == 'VIA')
    assert set(via.copper) == {1, 2, 3, 4} and not via.barrel.is_empty()


def test_surviving_named_region_trace_and_negative_deposit(tmp_path: Path):
    # The GND plane is deposited as a clear object in a negative file. Its
    # positive counterpart includes a region and an attached trace with modal XY.
    region = 'G36*\n' + rectangle(2000000, 1000000, 4000000, 3000000) + '\nG37*'
    drawing = '%TO.N,SIG*%\nD10*\n' + region + '\nX4000000Y2000000D02*\nX6000000D01*'
    positive = image('Copper,L1,Top', drawing, definitions='%ADD10C,0.2*%')
    negative = image('Copper,L2,Bot', 'D10*\nX6000000Y4000000D03*\n%LPC*%\n'
                     '%TO.N,GND*%\nD11*\nX4000000Y4000000D03*',
                     definitions='%ADD10R,16X12*%\n%ADD11R,2X2*%', polarity='Negative')
    nets = reconstruct_nets(read_artwork(write_job(tmp_path, board(positive, bottom=negative))), drill_free=True)
    by_name = {c.name: c for c in nets.components}
    assert (by_name['GND'].copper[2] ^ box(3, 3, 5, 5)).is_empty()
    assert (box(4.05, 1.99, 5.95, 2.01) - by_name['SIG'].copper[1]).is_empty()


@pytest.mark.parametrize('mode', ['', 'G74*', 'G75*G74*', 'G75*', 'G74*G75*'])
def test_copper_arc_needs_quadrant_mode_at_the_draw(tmp_path: Path, mode: str):
    pads = flash(2, 3) + '\n' + flash(6, 3)
    path = f'{mode}D11*\nX2000000Y3000000D02*\nG02X6000000Y3000000I2000000J0D01*'
    top = image('Copper,L1,Top', pads + '\n' + path, definitions='%ADD10R,2X2*%\n%ADD11C,0.3*%')
    job = write_job(tmp_path, board(top))
    if not mode.endswith('G75*'):
        with pytest.raises(GerberError, match=r'top\.gbr:13: .*G75'):
            read_artwork(job)
        return
    net, = reconstruct_nets(read_artwork(job), drill_free=True).components
    # Clockwise from west to east goes through the top of the 2 mm radius circle.
    assert (box(3.95, 4.95, 4.05, 5.05) - net.copper[1]).is_empty()
    assert (box(3.95, 2.95, 4.05, 3.05) & net.copper[1]).is_empty()


@pytest.mark.parametrize('mode', ['', 'G74*', 'G75*'])
def test_gerber_drill_arc_with_modal_interpolation(tmp_path: Path, mode: str):
    path = f'D10*\nG03*\nX4000000Y4000000D02*\n{mode}X6000000Y4000000I1000000J0D01*'
    drill = image('Plated,1,2,PTH', path, definitions='%ADD10C,0.5*%')
    if mode != 'G75*':
        with pytest.raises(GerberError, match=r'holes\.gbr:9: .*G75'):
            drill_job(tmp_path, drill, 'gbr')
        return
    pcb = drill_job(tmp_path, drill, 'gbr')
    assert (box(4.95, 2.98, 5.05, 3.02) - pcb.bores).is_empty()
    assert any(not c.barrel.is_empty() for c in pcb.components)


@pytest.mark.parametrize('x', [3999999, 4000000, 4000001])
def test_single_quadrant_arc_at_ninety_degrees(tmp_path: Path, x: int):
    # One grid step either side of the upper endpoint changes the sweep.
    path = f'D10*\nG74*\nX2000000Y3000000D02*\nG02X{x}Y5000000I2000000J0D01*'
    top = image('Copper,L1,Top', path, definitions='%ADD10C,0.3*%')
    job = write_job(tmp_path, board(top))
    if x > 4000000:
        with pytest.raises(GerberError, match=r'top\.gbr:9: .*G74'):
            read_artwork(job)
        return
    copper = read_artwork(job).copper[1]
    # The midpoint of the quarter circle is (4 - sqrt(2), 3 + sqrt(2)).
    assert (box(2.55, 4.38, 2.62, 4.45) - copper).is_empty()


def test_counterclockwise_quarter_circle_before_inch_grid_rounding(tmp_path: Path):
    # G74 supplies the magnitude of the westward offset. Snapping first
    # makes the chord's X component 1 nm larger than the radius.
    path = 'D10*\nG74*\nX150002Y100000D02*\nG03X100001Y150001I50001J0D01*'
    top = image('Copper,L1,Top', path, definitions='%ADD10C,0.01*%', units='IN')
    copper = read_artwork(write_job(tmp_path, board(top))).copper[1]
    # Centre near (2.54, 2.54) mm and radius 1.27 mm.
    assert (box(3.41, 3.41, 3.46, 3.46) - copper).is_empty()


def test_repeat_cannot_supply_a_missing_region_arc_mode(tmp_path: Path):
    # Replaying a mixed-polarity repeat adds synthetic modal settings for
    # the renderer. Only the original stream can establish the arc mode.
    region = ('%SRX2Y1I4J0*%\n%LPD*%\nG36*\nX1000000Y3000000D02*\nX2000000Y3000000D01*\n'
              'G03*\nX1000000Y3000000I-500000J0*\nG37*\n%SR*%')
    job = write_job(tmp_path, board(image('Copper,L1,Top', region)))
    with pytest.raises(GerberError, match=r'top\.gbr:12: .*G75'):
        read_artwork(job)


def test_xnc_arc_slot_matches_independent_semicircle(tmp_path: Path):
    data = board(image('Copper,L1,Top', flash(2, 3)))
    data['arc.xnc'] = nc('NonPlated,1,2,NPTH', 'G00X4Y4\nM15\nG03X6Y4A1\nM16')
    pcb = reconstruct_nets(read_artwork(write_job(tmp_path, data)))
    # CCW from the west endpoint to east travels along the lower semicircle.
    assert (box(4.95, 2.98, 5.05, 3.02) - pcb.bores).is_empty()
    assert (box(4.95, 4.98, 5.05, 5.02) & pcb.bores).is_empty()


def test_reversed_through_span_matches_job_and_connects_both_foils(tmp_path: Path):
    # Gerber §5.6.3 allows either endpoint order, including for a rout.
    files = board(image('Copper,L1,Top', flash(2, 3)),
                  bottom=image('Copper,L2,Bot', flash(2, 3)))
    files['slot.gbr'] = image('Plated,2,1,PTH,Rout', 'D10*\nX1800000Y3000000D02*\nX2200000Y3000000D01*',
                              definitions='%ADD10C,0.5*%')
    files['board.gbrjob'] = '{"FilesAttributes":[{"Path":"slot.gbr","FileFunction":"Plated,1,2,PTH"}]}'
    pcb = reconstruct_nets(read_artwork(write_job(tmp_path, files)), plating_um=25)
    net, = pcb.components
    assert set(net.copper) == {1, 2}
    assert (box(1.7, 2.9, 2.3, 3.1) - pcb.bores).is_empty()
    assert (box(1.9, 3.255, 2.1, 3.27) - net.barrel).is_empty()


def test_xnc_can_position_a_route_before_selecting_tool(tmp_path: Path):
    # XNC §2.10 allows the first tool selection between G00 and M15.
    files = board(image('Copper,L1,Top', flash(2, 3)))
    files['slot.xnc'] = nc('NonPlated,1,2,NPTH', 'G00X2Y3\nT01\nM15\nG01X5Y3\nM16').replace('G05\nT01\n', '')
    pcb = reconstruct_nets(read_artwork(write_job(tmp_path, files)))
    assert (box(2, 2.9, 5, 3.1) - pcb.bores).is_empty()
    assert (box(2, 3.3, 5, 3.4) & pcb.bores).is_empty()


@pytest.mark.parametrize('value', ['false', 1])
def test_drill_free_must_be_boolean(tmp_path: Path, value: object):
    art = read_artwork(write_job(tmp_path, board(image('Copper,L1,Top', flash(2, 3)))))
    with pytest.raises(GerberError, match='drill_free'):
        reconstruct_nets(art, drill_free=value)


@pytest.mark.parametrize('value', [True, '25', float('nan'), 0.0009, 0.0011])
def test_wall_thickness_must_be_numeric_and_on_grid(tmp_path: Path, value: object):
    art = read_artwork(write_job(tmp_path, four_layer()))
    with pytest.raises(GerberError, match='Plating thickness'):
        reconstruct_nets(art, plating_um=value)


def test_foil_components_share_edges_but_not_a_single_vertex(tmp_path: Path):
    # The first two square pads share a 2 mm edge. The last touches only at (5,4).
    top = image('Copper,L1,Top', '\n'.join((flash(2, 3, 'A'), flash(4, 3), flash(6, 5, 'B'))))
    pcb = reconstruct_nets(read_artwork(write_job(tmp_path, board(top))), drill_free=True)
    nets = {c.name: c.copper[1] for c in pcb.components}
    assert (nets['A'] ^ box(1, 2, 5, 4)).is_empty()
    assert (nets['B'] ^ box(5, 4, 7, 6)).is_empty()


@pytest.mark.parametrize('moves, reason', [('G00X4Y4\nM15\nM16', 'empty route'),
                                           ('X2147.483648Y4', 'outside the artwork grid')])
def test_invalid_drill_data_cannot_silently_drop_a_bore(tmp_path: Path, moves: str, reason: str):
    data = board(image('Copper,L1,Top', flash(2, 3)))
    data['missing.xnc'] = nc('NonPlated,1,2,NPTH', moves)
    with pytest.raises(GerberError, match=rf'missing.xnc:\d+: .*{reason}'):
        reconstruct_nets(read_artwork(write_job(tmp_path, data)))


@pytest.mark.parametrize('seed', [TerminalSeed('A', True, 2.0, 3.0),
                                  TerminalSeed('A', 1, '2', 3.0),
                                  TerminalSeed('A', 1, 2.0, float('inf'))])
def test_terminal_seed_requires_valid_layer_and_finite_coordinates(tmp_path: Path, seed: TerminalSeed):
    art = read_artwork(write_job(tmp_path, board(image('Copper,L1,Top', flash(2, 3)))))
    with pytest.raises(GerberError, match='Invalid terminal seed'):
        reconstruct_nets(art, drill_free=True, seeds=[seed])


def test_drill_file_syntax_takes_precedence_over_extension(tmp_path: Path):
    files = board(image('Copper,L1,Top', flash(2, 3)))
    files['holes.drl'] = image('NonPlated,1,2,NPTH', flash(2, 3), definitions='%ADD10C,0.5*%')
    files['slots.gbr'] = ('; #@! TF.FileFunction,NonPlated,1,2,NPTH\n'
                          'M48\nMETRIC\nT01C0.4\n%\nG05\nT01\nX5.0Y2.4\nM30\n')
    pcb = reconstruct_nets(read_artwork(write_job(tmp_path, files)))
    assert pcb.bores.count() == 2
    for bore in (box(1.95, 2.95, 2.05, 3.05), box(4.95, 2.35, 5.05, 2.45)):
        assert (bore - pcb.bores).is_empty()


def drill_job(path: Path, drill: str, suffix: str, pad: Optional[str] = None) -> BoardConnectivity:
    files = board(image('Copper,L1,Top', flash(2, 3, pad)), bottom=image('Copper,L2,Bot', flash(2, 3)))
    files['holes.' + suffix] = drill
    return reconstruct_nets(read_artwork(write_job(path, files)), plating_um=25)


@pytest.mark.parametrize('suffix', ['gbr', 'xnc'])
@pytest.mark.parametrize('slot', [False, True])
def test_plated_object_names_its_wall_and_detects_conflicting_pad(tmp_path: Path, suffix: str, slot: bool):
    role = 'Plated,1,2,PTH'
    # The named object is empty air after drilling. Its wall must own the
    # name, even if a subsequent unlabelled hole uses the same tool.
    if suffix == 'xnc':
        moves = 'G00X2Y3\nM15\nG01X3Y3\nM16\nG05' if slot else 'X2Y3'
        drill = nc(role, f'; #@! TO.N,SIG\n{moves}\n; #@! TD\nX8Y5')
    else:
        draw = 'X2000000Y3000000D02*\nX3000000Y3000000D01*' if slot else 'X2000000Y3000000D03*'
        drill = image(role, f'D10*\n%TO.N,SIG*%\n{draw}\n%TD*%\nX8000000Y5000000D03*',
                      definitions='%ADD10C,0.5*%')
    named, other = drill_job(tmp_path, drill, suffix).components
    assert named.name == 'SIG' and not named.barrel.is_empty() and not other.named
    with pytest.raises(GerberError, match='Conflicting net names'):
        drill_job(tmp_path, drill, suffix, 'RETURN')


@pytest.mark.parametrize('suffix', ['gbr', 'xnc'])
@pytest.mark.parametrize('tool,plated', [('ViaDrill', True), ('ComponentDrill,PressFit', True),
                                          ('MechanicalDrill,Breakout', False),
                                          (r'Via\u0044rill', True),
                                          (r'ComponentDrill,Press\U00000046it', True),
                                          (r'MechanicalDrill,Break\u006Fut', False)])
def test_drill_function_must_agree_with_plating(tmp_path: Path, suffix: str, tool: str, plated: bool):
    def job(is_plated: bool) -> str:
        role = 'Plated,1,2,PTH' if is_plated else 'NonPlated,1,2,NPTH'
        if suffix == 'xnc':
            return nc(role, 'X2Y3', header=f'; #@! TA.AperFunction,{tool}\n')
        return image(role, flash(2, 3), definitions=f'%TA.AperFunction,{tool}*%\n%ADD10C,0.5*%')
    assert len(drill_job(tmp_path, job(plated), suffix).components) == (1 if plated else 2)
    with pytest.raises(GerberError, match='tool plating'):
        drill_job(tmp_path, job(not plated), suffix)


@pytest.mark.parametrize('value', ['N/C', r'N\u002FC', r'\U0000004E/C'])
def test_unconnected_name_after_escape_decoding(tmp_path: Path, value: str):
    pads = flash(2, 3, value) + '\n' + flash(7, 3, value)
    art = read_artwork(write_job(tmp_path, board(image('Copper,L1,Top', pads))))
    parts = reconstruct_nets(art, drill_free=True).components
    assert len(parts) == 2 and not any(part.named for part in parts)


def test_registered_flash_must_survive_erasure(tmp_path: Path):
    # A trace through the erased centre alone cannot register an IPC pad.
    trace = 'D11*\nX1000000Y3000000D02*\nX3000000Y3000000D01*'
    erased = flash(2, 3) + '\n%LPC*%\n' + flash(2, 3) + '\n%LPD*%\n'
    path = tmp_path / 'fixture.ipc'
    path.write_text(ipc_surface(787), encoding='ascii')
    def registration(drawing: str) -> BoardConnectivity:
        top = image('Copper,L1,Top', drawing, definitions='%ADD10R,2X2*%\n%ADD11C,0.2*%')
        art = read_artwork(write_job(tmp_path, board(top)))
        return reconstruct_nets(art, drill_free=True, ipc356=path)
    assert registration(erased + flash(2, 3)).components[0].named
    with pytest.raises(GerberError, match='registered Gerber flash centre'):
        registration(erased + trace)


def test_ipc_rejects_seventh_y_digit_before_pad_size(tmp_path: Path):
    art = read_artwork(write_job(tmp_path, board(image('Copper,L1,Top', flash(2, 3)))))
    path = tmp_path / 'fixture.ipc'
    path.write_text(ipc_surface(787).replace('Y+001181X', 'Y+0011819X'), encoding='ascii')
    with pytest.raises(GerberError, match='malformed IPC pad'):
        reconstruct_nets(art, drill_free=True, ipc356=path)


@pytest.mark.parametrize('end', ['0.12000199', '0.120002', '0.12000201'])
def test_xnc_semicircle_limit_before_grid_rounding(tmp_path: Path, end: str):
    # All endpoints round to the same grid point, but only two chords fit.
    route = f'G00X0.1Y0.15\nM15\nG03X{end}Y0.15A0.010001\nM16'
    drill = nc('NonPlated,1,2,NPTH', route, units='INCH', diameter='0.010')
    if end == '0.12000201':
        with pytest.raises(GerberError, match='chord or radius'):
            drill_job(tmp_path, drill, 'xnc')
    else:
        bores = drill_job(tmp_path, drill, 'xnc').bores
        assert (box(2.78, 3.54, 2.80, 3.57) - bores).is_empty()
        assert (box(2.78, 4.05, 2.80, 4.08) & bores).is_empty()


def test_region_is_not_a_drill_operation(tmp_path: Path):
    boundary = rectangle(1500000, 2500000, 2500000, 3500000)
    drill = image('Plated,1,2,PTH', 'D10*\nG36*\n' + boundary + '\nG37*', definitions='%ADD10C,0.5*%')
    with pytest.raises(GerberError, match=r'holes.gbr:\d+.*region'):
        drill_job(tmp_path, drill, 'gbr')


def test_gerber_tool_must_survive_the_grid(tmp_path: Path):
    def via(nm: int) -> str:
        return image('Plated,1,2,PTH', flash(2, 3), definitions=f'%ADD10C,0.00000{nm}*%')
    assert drill_job(tmp_path, via(2), 'gbr').bores.count() == 1
    with pytest.raises(GerberError, match=r'holes.gbr:\d+.*grid'):
        drill_job(tmp_path, via(1), 'gbr')


@pytest.mark.parametrize('role', ['Plated,1,2,PTH', 'NonPlated,1,2,NPTH'])
@pytest.mark.parametrize('end,closed', [
    ('G01X1.5Y2.5', True),                          # exact return
    ('M16\nG00X1.5Y3.5\nM15\nG01X1.5Y2.5', True),  # separate rout
    ('G01X1.5Y2.4', True),                          # crosses the first side
    ('G01X1.5Y2.55', True),                         # tool overlaps across the gap
    ('G01X1.5Y2.8', False),                         # material still connects through the gap
    ('M16\nG00X1.5Y2.5\nM15\nG01X1.5Y2', False),   # reposition with the tool lifted
])
def test_xnc_rout_removes_only_enclosed_material(tmp_path: Path, role: str, end: str, closed: bool):
    outline = 'G00X1.5Y2.5\nM15\nG01X2.5Y2.5\nG01X2.5Y3.5\nG01X1.5Y3.5'
    result = drill_job(tmp_path, nc(role, f'{outline}\n{end}\nM16', diameter='0.2'), 'xnc')
    # The 0.2 mm tool sweeps a 1 mm square on 2 mm pads on both foils.
    centre = box(1.7, 2.7, 2.3, 3.3)
    if not closed:
        assert (centre & result.bores).is_empty()
    else:
        assert (centre - result.bores).is_empty()
    assert (box(2.45, 2.8, 2.55, 3.2) - result.bores).is_empty()
    assert (box(2.66, 2.8, 2.8, 3.2) & result.bores).is_empty()
    if role.startswith('Plated,'):
        wall = result.components[0].barrel
        assert len(result.components) == 1
        assert (box(2.605, 2.8, 2.62, 3.2) - wall).is_empty()
        if closed:
            assert (box(1.55, 2.55, 2.45, 3.45) & wall).is_empty()
    else:
        assert len(result.components) == 2 and all(c.barrel.is_empty() for c in result.components)


@pytest.mark.parametrize('suffix', ['xnc', 'gbr'])
def test_separate_slots_can_enclose_a_cutout(tmp_path: Path, suffix: str):
    files = board(image('Copper,L1,Top', flash(2, 3)), bottom=image('Copper,L2,Bot', flash(2, 3)))
    role = 'Plated,1,2,PTH'
    if suffix == 'xnc':
        path = 'G00X1.5Y2.5\nM15\nG01X2.5Y2.5\nG01X2.5Y3.5\nG01X1.5Y3.5\nM16'
        files['first.xnc'] = nc(role, path, diameter='0.2')
        files['second.xnc'] = nc(role, 'X1.5Y3.5G85X1.5Y2.5', diameter='0.2')
    else:
        sides = rectangle(1500000, 2500000, 2500000, 3500000).splitlines()
        sides.insert(-1, 'X1500000Y3500000D02*')
        files['slots.gbr'] = image(role, 'D10*\n' + '\n'.join(sides), definitions='%ADD10C,0.2*%')
    result = reconstruct_nets(read_artwork(write_job(tmp_path, files)), plating_um=25)
    assert (box(1.7, 2.7, 2.3, 3.3) - result.bores).is_empty()
    assert len(result.components) == 1


def test_xnc_closed_rout_with_quarter_circles_and_drills(tmp_path: Path):
    # XNC 2021.11 §2.8: a 1 mm cutter, two 1 mm radius corners and a
    # straight slot and drill hits in the material that falls out.
    path = ('X8.01Y4.8\nG00X8.01Y3.825\nM15\nG01X6.54Y3.825\nM16\n'
            'G00X5.0Y2.6\nM15\nG03X6.0Y1.6A1.0\nG01X11.0Y1.6\nG01X11.0Y5.0\n'
            'G03X10.0Y6.0A1.0\nG01X5.0Y6.0\nG01X5.0Y2.6\nM16')
    result = drill_job(tmp_path, nc('NonPlated,1,2,NPTH', path, diameter='1.0'), 'xnc')
    # The lower-left corner is centred at (6, 2.6) with outer radius 1.5 mm.
    assert (box(5.1, 1.7, 10.9, 5.9) - result.bores).is_empty()
    assert (box(4.6, 1.2, 4.8, 1.4) & result.bores).is_empty()
    assert (box(7, 1.15, 8, 1.25) - result.bores).is_empty()
    assert (box(7, 0.9, 8, 1.05) & result.bores).is_empty()


def test_xnc_arcs_returning_to_an_intermediate_vertex_close_a_rout(tmp_path: Path):
    path = 'G00X1Y3\nM15\nG01X1.5Y3\nG03X2.5Y3A0.5\nG01X2.5Y3\nG03X1.5000001Y3A0.5\nM16'
    result = drill_job(tmp_path, nc('Plated,1,2,PTH', path, diameter='0.2'), 'xnc')
    assert (box(1.75, 2.75, 2.25, 3.25) - result.bores).is_empty()
    assert len(result.components) == 1


def frame_rout(role: str, end_y: int) -> str:
    path = f'G00X1Y1\nM15\nG01X11Y1\nG01X11Y7\nG01X1Y7\nG01X1Y{end_y}\nM16'
    return nc(role, path, diameter='0.2')


@pytest.mark.parametrize('role', ['NonPlated,1,2,NPTH', 'Plated,1,2,PTH'])
def test_rout_enclosing_all_surviving_copper_needs_a_profile(tmp_path: Path, role: str):
    pads = flash(2, 3) + '\n' + flash(10, 5)
    trace = 'D11*\nX2000000Y3000000D02*\nX10000000Y5000000D01*'
    top = image('Copper,L1,Top', pads + '\n' + trace, definitions='%ADD10R,2X2*%\n%ADD11C,0.3*%')
    files = board(top, bottom=image('Copper,L2,Bot', flash(2, 3)))
    # A 1 mm gap still connects the populated board to the frame.
    files['holes.xnc'] = frame_rout(role, end_y=2)
    opened = reconstruct_nets(read_artwork(write_job(tmp_path, files)), plating_um=25)
    assert any(1 in c.copper and (box(1.9, 2.9, 2.1, 3.1) - c.copper[1]).is_empty() for c in opened.components)

    # A new plated wall on the frame cannot establish that it was the board.
    files['holes.xnc'] = frame_rout(role, end_y=1)
    with pytest.raises(GerberError, match='all surviving copper.*profile'):
        reconstruct_nets(read_artwork(write_job(tmp_path, files)), plating_um=25)


@pytest.mark.parametrize('copper', ['none', 'tool-path', 'frame'])
def test_large_cutout_does_not_depend_on_an_area_ratio(tmp_path: Path, copper: str):
    # Only the frame case retains a small pad, on the opposite foil.
    top = image('Copper,L1,Top', flash(2, 3) if copper == 'frame' else '')
    bottom = image('Copper,L2,Bot')
    if copper != 'none':
        x = 500000 if copper == 'frame' else 1000000
        bottom = image('Copper,L2,Bot', f'D10*\nX{x}Y4000000D03*', definitions='%ADD10R,0.1X0.1*%')
    files = board(top, bottom=bottom)
    files['holes.xnc'] = frame_rout('NonPlated,1,2,NPTH', end_y=1)
    result = reconstruct_nets(read_artwork(write_job(tmp_path, files)))
    assert (box(1.2, 1.2, 10.8, 6.8) - result.bores).is_empty()
    if copper == 'frame':
        pad, = result.components
        assert set(pad.copper) == {2}
        assert (pad.copper[2] ^ box(0.45, 3.95, 0.55, 4.05)).is_empty()
    else:
        assert not result.components


def test_cut_splitting_board_needs_an_unambiguous_profile(tmp_path: Path):
    # The finished cut reaches opposite edges. Neither half is an
    # enclosed island, and there is no way to choose the retained board.
    path = 'G00X0.001Y4\nM15\nG01X11.999Y4\nM16'
    with pytest.raises(GerberError, match='connected board'):
        drill_job(tmp_path, nc('NonPlated,1,2,NPTH', path, diameter='0.002'), 'xnc')


def plated_rout(tmp_path: Path, path: str) -> BoardConnectivity:
    data = image('Plated,1,2,PTH,Rout', 'D10*\n' + path, definitions='%ADD10C,0.2*%')
    return drill_job(tmp_path, data, 'gbr')


@pytest.mark.parametrize('repeat', [0, 1, 2])
def test_repeated_linear_draw_keeps_open_slot_and_barrel(tmp_path: Path, repeat: int):
    # A stationary linear cut removes no extra material along this slot.
    points = ['X1800000Y3000000', 'X2000000Y3000000', 'X2200000Y3000000']
    path = [point + ('D02*' if i == 0 else 'D01*') for i, point in enumerate(points)]
    control = plated_rout(tmp_path, 'G01*\n' + '\n'.join(path))
    path.insert(repeat + 1, points[repeat] + 'D01*')
    result = plated_rout(tmp_path, 'G01*\n' + '\n'.join(path))
    assert (result.bores ^ control.bores).is_empty()
    assert len(result.components) == len(control.components) == 1
    assert (result.components[0].barrel ^ control.components[0].barrel).is_empty()


@pytest.mark.parametrize('end', ['X1800000Y3000000D01*', 'G75*\nG03*\nI200000J0D01*'])
def test_stationary_draw_keeps_history_and_full_circle_is_closed(tmp_path: Path, end: str):
    start = 'G01*\nX1800000Y3000000D02*\nX2000000Y3000000D01*\nX2000000Y3000000D01*'
    with pytest.raises(GerberError, match=r'holes.gbr:\d+: .*closed'):
        plated_rout(tmp_path, start + '\n' + end)


def test_plated_rout_must_remain_open(tmp_path: Path):
    # The last side would isolate a second plated wall on a central island.
    outline = rectangle(1500000, 2500000, 2500000, 3500000)
    open_slot = outline.rsplit('\n', 1)[0]

    assert len(plated_rout(tmp_path, open_slot).components) == 1
    # A move back to the start lifts the tool and must not close the chain.
    assert len(plated_rout(tmp_path, open_slot + '\nX1500000Y2500000D02*').components) == 1
    with pytest.raises(GerberError, match=r'holes.gbr:\d+: .*closed'):
        plated_rout(tmp_path, outline)


@pytest.mark.parametrize('scale', ['0.25', '0.5', '1', '1.00'])
def test_scale_change_cannot_silently_remove_a_drill_hit(tmp_path: Path, scale: str):
    # The first bore uses the declared diameter. Scaling only the second
    # flash to half a grid unit used to make it disappear without an error.
    draw = f'D10*\nX8000000Y5000000D03*\n%LS{scale}*%\nX2000000Y3000000D03*'
    data = image('Plated,1,2,PTH', draw, definitions='%ADD10C,0.000002*%')
    if scale in ('1', '1.00'):
        assert drill_job(tmp_path, data, 'gbr').bores.count() == 2
    else:
        with pytest.raises(GerberError, match=r'holes.gbr:\d+: .*scaling'):
            drill_job(tmp_path, data, 'gbr')
