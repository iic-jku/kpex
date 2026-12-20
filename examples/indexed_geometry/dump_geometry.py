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
List the nets and layers of an indexed extraction geometry, or print the shapes of some nets, layers or an area
of it, or all of them, as protobuf text of kpex.layout.ExtractionGeometry.
"""

import argparse
from pathlib import Path
import sys
from typing import Dict, FrozenSet, List, Optional, Sequence

from google.protobuf import text_format

from kpex.common.artifacts import ArtifactError, sha256_file
from kpex.common.connectivity_snapshot import read_connectivity_snapshot, snapshot_top_circuit
from kpex.common.indexed_extraction_geometry import GeometrySelection, IndexedExtractionGeometryReader
from kpex.common.planar_geometry import GridBox
from kpex.util.stdio import use_utf8_stdio


def list_nets_and_layers(reader: IndexedExtractionGeometryReader, net_names: Dict[int, str]):
    print(f'{reader.chunk_count} chunks')
    print('Layers:')
    for layer in reader.header.layers:
        print(f'  {layer.lvs_layer_name}: {len(reader.net_ids_of_layer(layer.id))} nets')
    print('Nets:')
    names = {layer.id: layer.lvs_layer_name for layer in reader.header.layers}
    for net_id, name in net_names.items():
        layers = reader.layer_ids_of_net(net_id)
        print(f"  {name}: {', '.join(names[layer_id] for layer_id in layers) if layers else '-'}")


def ids_of(names: Optional[List[str]], ids_by_name: Dict[str, int], what: str) -> Optional[FrozenSet[int]]:
    """
    :raise ValueError: for an unknown name, listing the valid ones
    """
    if names is None:
        return None
    unknown = [name for name in names if name not in ids_by_name]
    if unknown:
        raise ValueError(f"unknown {what} {', '.join(unknown)}, valid are: {', '.join(ids_by_name)}")
    return frozenset(ids_by_name[name] for name in names)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('geometry', type=Path, help='the indexed extraction geometry')
    parser.add_argument('--connectivity', type=Path, required=True,
                        help='the connectivity snapshot whose IDs the geometry refers to')
    parser.add_argument('--list', action='store_true', help='list the layers and nets instead of printing shapes')
    parser.add_argument('--net', action='append', metavar='NAME', help='only the shapes of this net, repeatable')
    parser.add_argument('--layer', action='append', metavar='NAME',
                        help='only the shapes on this LVS layer, repeatable')
    parser.add_argument('--window', type=int, nargs=4, metavar=('X1', 'Y1', 'X2', 'Y2'),
                        help='only the shapes whose bounds touch this box, in database units')
    args = parser.parse_args(argv)
    try:
        # NOTE: the digest of the bytes parsed, also of a snapshot replaced in between
        snapshot_sha256 = sha256_file(args.connectivity)
        snapshot = read_connectivity_snapshot(args.connectivity, sha256=snapshot_sha256)
        net_ids_by_name = {net.name: net.id for net in snapshot_top_circuit(snapshot).nets}
        with IndexedExtractionGeometryReader(args.geometry, snapshot, snapshot_sha256) as reader:
            if args.list:
                list_nets_and_layers(reader, {net_id: name for name, net_id in net_ids_by_name.items()})
                return 0
            layer_ids_by_name = {layer.lvs_layer_name: layer.id for layer in reader.header.layers}
            window = None
            if args.window is not None:
                x1, y1, x2, y2 = args.window
                window = GridBox((x1, y1), (x2, y2))
            selection = GeometrySelection(net_ids=ids_of(args.net, net_ids_by_name, 'nets'),
                                          layer_ids=ids_of(args.layer, layer_ids_by_name, 'LVS layers'),
                                          window=window)
            sys.stdout.write(text_format.MessageToString(reader.read(selection)))
    except (ArtifactError, ValueError) as exc:
        print(f'{parser.prog}: {exc}', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    use_utf8_stdio()
    sys.exit(main())
