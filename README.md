<!--
--------------------------------------------------------------------------------
SPDX-FileCopyrightText: 2024-2025 Martin Jan Köhler and Harald Pretl
Johannes Kepler University, Institute for Integrated Circuits.

This file is part of KPEX 
(see https://github.com/iic-jku/kpex).

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program. If not, see <http://www.gnu.org/licenses/>.
SPDX-License-Identifier: GPL-3.0-or-later
--------------------------------------------------------------------------------
-->
[![PyPi](https://img.shields.io/pypi/v/kpex)](https://pypi.org/project/kpex/)
[![CI](https://github.com/iic-jku/kpex/actions/workflows/ci-cd.yml/badge.svg?branch=main&event=push)](https://github.com/iic-jku/kpex/actions/workflows/ci-cd.yml?query=branch%3Amain)
[![Coverage](https://img.shields.io/badge/coverage-report-blue.svg)](https://iic-jku.github.io/kpex/pycov/)
[![GitHub issues](https://img.shields.io/badge/issue_tracking-github-blue.svg)](https://github.com/iic-jku/kpex/issues)
[![DOI](https://zenodo.org/badge/897408519.svg)](https://doi.org/10.5281/zenodo.17822625)

# KPEX

KPEX is a parasitic extraction tool for [KLayout](https://klayout.org).
There a multiple engines supported:
  - FasterCap (requires [FasterCap](https://github.com/iic-jku/FasterCap) installation)
  - Field-solver backend plugins (`--field-solver NAME`), e.g. Palace with `kpex-plugin-palace`
  - MAGIC wrapper (requires [MAGIC](https://github.com/RTimothyEdwards/magic) installation)
  - 2.5D engine (**under development**)

Check out the [documentation website](https://iic-jku.github.io/kpex-website) for more information.

## Install

`pip install kpex`

Starting with version `0.12.0`, the PyPI distribution is named `kpex`.
If upgrading an environment that already has `klayout-pex`, uninstall it
before installing `kpex`, or create a fresh environment. Both distributions
install the `kpex`, `pex25d` and `netlist` commands.

For Python callers, change imports from `klayout_pex` to `kpex` and from
`klayout_pex_protobuf` to `kpex_protobuf`. The protobuf schema names and
serialized formats stay the same.

The renamed plugin distributions use the `kpex-plugin-*` prefix. Use releases
that depend on `kpex` in the new environment. Earlier `klayout-pex-plugin-*`
releases still require `klayout-pex` and belong in a separate environment.

After that, you should be able to run `kpex --help`.

## Layout input

`kpex extract` and `kpex pex25d` read the layout of `--layout PATH`. They tell its kind by its content,
not by its suffix:

- a layout that KLayout reads, for LVS: GDS2, OASIS, CIF, DXF and LStream, LEF/DEF and MAG by suffix
- a Gerber fabrication job, a ZIP archive or directory, which `kpex pex25d` reads
  (see [PCB stackups and Gerber artwork](#pcb-stackups-and-gerber-artwork))

`--gds` and `-g` are deprecated names of `--layout`.

## Capacitance calibration

Start with the [calibration studies](calibration/README.md) and the
[nominal `sky130A` findings](calibration/sky130A/nominal/magic-compatible/README.md).
The [nominal `sky130A` walkthrough](calibration/sky130A/nominal/magic-compatible/replay.md) replays saved
3D results and fits the `met1` sidewall row offline. The optional end-to-end
catalog export requires the original solver inputs.

New calibration solves and `kpex extract --fastercap` require `FasterCap` version `6.4.0` or later
for its numerical corrections, and fail before they run an older version.
Existing `6.3` numerical reports remain collectable at their recorded precision.
Recompute those measurements with the corrected solver before fitting coefficients.

## Port labels

`kpex extract --port-labels auto` uses top-level labels for ports when the top cell has a label on a pin shape.
Otherwise, it retains ports from labels in child cells. `--port-labels top` always uses top-level labels.
Both preserve existing ports named by top-level text labels without pin shapes, and the substrate port.
Labels in child cells still name internal nets and ports of excluded device models.
The substrate is the exception: only a label in the top cell names it, not those of the cells in it
(e.g. `VNB` of each standard cell).

The default is `auto`. Supply `--layout` alongside `--lvsdb` to identify top-level labels: the LVS database has
flattened them. With `--lvsdb` alone, `auto` retains hierarchical labels, and `top` reports an error.
A label in a child cell with the PDK's name of the substrate (e.g. `sky130_gnd`) then names the substrate too.

## Nets joined by `MAGIC`

`MAGIC` joins separate nets in its netlist if they have the same label of a cell instance. It renames repeated
labels first, but in modes `R` and `RC` not those of the net that is tied to the substrate. A label on the wrong
net can then short ports, e.g. all bit lines of an array to its ground.

`kpex extract --magic` compares the labels in `MAGIC`'s extraction file with the ports:
- Ports of separate nets joined: the run fails without a netlist. The error names the ports, the label and its cell
  instance. Remove or rename the label on the wrong net, or use `--magic-mode CC` if you need no resistances
- A port's net joined with one that has no port: a warning, as all ports are there
- A port left out, as another port is on the same net: a warning. Check for a misplaced label if the ports
  should be separate

A label of the top cell on the wrong net, with the name of another port, only gives the last warning, also where
`MAGIC` shorts both nets: it looks the same as a port with several shapes, one of which has a second port.

## Devices without simulation mappings

Netlist export stops by default when a retained LVS device has no model mapping in the technology
data. To extract parasitics while keeping these devices for later model integration, opt in explicitly:

```sh
kpex extract --pdk sky130A --layout design.gds --2.5D --mode CC --unmapped-devices keep
```

`keep` uses KLayout's native LVS representation, including the class name as the model name,
terminal connections and the parameters emitted by its native writer. For native resistors and
capacitors, this includes their primary resistance or capacitance but can omit secondary geometry
parameters. Custom device classes become subcircuit calls. The log and netlist warn about unmapped
devices. Supply compatible models yourself, checking the device type, terminal
order, parameters and units: the retained representation is not necessarily directly simulatable.

Existing valid mappings still apply. Invalid existing mappings remain errors, and the option does not
bypass extraction or connectivity checks. `--unmapped-devices error` explicitly selects the default.
This controls netlists written by KPEX, not MAGIC's own netlist writer.

## Capacitance output modes

The analytical engine keeps coupled capacitance by default. Select the approximation explicitly:

| Command options | Capacitance written to the netlist |
| :--- | :--- |
| `--2.5D --mode CC` | Coupled capacitance, one node per net |
| `--2.5D --mode C` | Floating capacitance eliminated exactly, then inter-net coupling grounded |
| `--2.5D --mode CC --coupling grounded` | Same capacitance policy as `C` |
| `--2.5D --mode RC` | Coupled capacitance distributed onto the resistance networks |
| `--2.5D --mode RC --coupling grounded` | Floating capacitance eliminated exactly, then inter-net coupling grounded at distributed nodes |
| `--2.5D --mode R` | Resistance without extracted capacitance |

`--coupling coupled` explicitly selects the existing `CC` or `RC` behavior. `--mode C` requires
`grounded` if `--coupling` is also specified. No coupling threshold or switching multiplier is applied.

### Floating conductors

Conductors without a port or retained device terminal are electrically floating. For `C`, their
capacitance is eliminated by an exact capacitive star-mesh reduction before any coupling is grounded.
For example, `A` ↔ `F` = `2 fF` and `F` ↔ reference = `2 fF`, with floating `F`, produce a `1 fF`
load from `A` to reference. `F` is removed, rather than held at reference. A floating component
connected to only one retained node contributes no load there.

The log lists eliminated floating nets so an unintended disconnected rail remains visible. Ports
created by labels and exclusion blocks remain observable. Explicit exclusion-marker settings retain
their existing contract, including the treatment of floating metal inside a marker.

For `RC`, capacitor-only floating conductors are also eliminated exactly. A floating island with
extracted resistance is rejected: its frequency-dependent behavior cannot generally be represented
by a single capacitance. Use `--coupling coupled` to retain its dynamics, or `--mode C` to use the
ideal-conductor capacitance model. All retained resistors keep their values and node connections.

Exact elimination uses the shared reduction limit of 64 neighbors per eliminated node to bound
fill-in. A node still above that limit after other floating nodes are removed produces a diagnostic
that recommends coupled output. The grounded modes never replace a remaining floating conductor
with a ground tie.

### Grounded inter-net coupling

After floating-node elimination, each inter-net pair is replaced by its full capacitance to the
reference at each endpoint. For example, `A` ↔ `B` = `2 fF`, `A` ↔ reference = `1 fF` and
`B` ↔ reference = `3 fF` become `3 fF` from `A` to reference and `5 fF` from `B` to reference.

This preserves the reduced capacitance matrix's diagonal at each retained node with the other
nodes clamped to reference. It removes inter-net transfer admittance and does not represent
switching-dependent Miller effects or preserve arbitrary distributed-RC terminal impedance.
Capacitance between distributed nodes of the same net stays between those nodes, including
capacitance created by eliminating a floating conductor, so the internal RC dynamics are retained.

The reference is the layout's substrate net, including its distributed nodes, or the substrate net
the tech info names when the layout has none (e.g. `sky130_gnd`). It is not implicitly SPICE node `0`.
Existing capacitance to reference nodes stays on those nodes. New grounded loads use the substrate's
ideal net.

The policy changes CSV, SPICE, VACASK and DSPF netlists after spatial distribution and before reduction.
Reduction checks compare the approximated network with its reduced version. Geometry reports and
`--check-device-caps` continue to describe the coupled extraction.

Intentional capacitor models remain unchanged with `--blackbox y`. The default remains `--blackbox n`:
if the layout contains metal capacitors whose models would be removed, grounded output reports an
error before capacitance extraction and asks for `--blackbox y`. Bare interconnect layouts work with
either setting. This prevents grounding the intended terminal coupling of a white-boxed capacitor.

These policies apply to `--2.5D`. They do not change `MAGIC`, FasterCap or FastCap2 output.
Existing `CC`, `RC` and `R` defaults are unchanged.

### Metal-capacitor models with field solvers

`FasterCap` and `FastCap2` reject `--blackbox y` when the extracted netlist would retain a mapped
metal-capacitor model. Their field matrix contains the intrinsic plate capacitance, which would
otherwise be added in parallel with the model. Exclusion markers alone do not establish which
plate and enclosure geometry belongs to that intrinsic capacitance.

Use `--2.5D --blackbox y` to retain the compact models and extract their external coupling.
Use `--blackbox n` with a field solver when the intended result replaces those models with
full-geometry capacitance. Field-solver runs without retained metal-capacitor models remain
supported, including devices explicitly removed by `--cut`.

### Grounding an existing SPICE netlist

`netlist ground` applies the same floating elimination and grounding policy without a layout or PDK:

```sh
netlist ground coupled.spice --reference sub! --out-netlist grounded.spice
```

The reference is required. It must be a node, port or global in the selected scope, or `0`/`gnd`.
SPICE ground aliases `0` and `gnd` identify the same conductor, including distributed reference nodes.
By default, the command selects `Cext_*` and `Cgrnd_*` capacitors and uses `Rext_*` resistors to
identify distributed conductors. Resistor lines stay unchanged. Intentional devices, unselected
elements, directives and other subcircuits remain in the output.

For another extractor's naming scheme, supply explicit name patterns. Each option may be repeated
and replaces its respective defaults. Quote patterns to prevent shell expansion:

```sh
netlist ground extracted.spice --cell amplifier --reference VSS \
  --capacitor 'Cpar_*' --resistor 'Rwire_*' --keep bias_internal
```

Ports, global nodes, terminals named by retained devices or sources, and `--keep` nodes retain
their entire conductors. Other conductors are floating. Selected resistors define connectivity
within each conductor. If disconnected pieces belong to the same conductor, provide a flat JSON
node map, for example `{"OUT.1": "OUT", "OUT.2": "OUT"}`, using `--net-map nodes.json`.
The map supplies conductor identity without shorting or renaming nodes. It cannot assign different
conductors to nodes connected by selected resistors. SPICE names and patterns are case-insensitive.

Use `--cell NAME` when several subcircuits contain selected capacitors, or `--top-level` to select
elements outside subcircuits. Selected elements must be numeric two-node primitives. Symbolic
values, floating resistor islands and excessive floating elimination fail before writing output.
The default output name is `extracted_grounded.spice`; the input cannot be overwritten.

Use coupled input with intentional capacitance represented by retained devices. After white-box
extraction has mixed device capacitance with parasitics, postprocessing cannot distinguish them.
The transformation intentionally removes inter-net transfer, so an equivalence check against the
coupled input is not expected to pass. A subsequent `netlist reduce` check should use the grounded
netlist as its reference.

## PCB stackups and Gerber artwork

Start with the [masked four-layer board](examples/pcb/board/README.md).
It includes a plated via, a neighbouring trace and floating copper. These
commands import the artwork, check the geometry and write a solver deck.

```sh
kpex pex25d --layout examples/pcb/board/artwork --gerber-settings examples/pcb/board/settings.pb.json \
  --strict --out-file board.pex25d --out-scene board.pex25d.scene.pb
pex25d export board.pex25d.scene.pb --to fastercap --out-dir board-deck --prefix board
```

`kpex pex25d` reads no PDK, LVS or IC extraction options for a Gerber fabrication job. It selects the
board stack either by the `stack_preset` and `material_scenario` of the settings, or by
`--board-stack ID|PATH`, with `--board-material-scenario ID` if the stack has more than one.
`pex25d import --from gerber` imports a job without the run directory and result file of `kpex`.

For your own two-, four- or six-layer rigid board, pass the fabrication directory
or ZIP instead of the example directory. Include copper, an unplated outline
and all drill and rout files, even those missing from the `.gbrjob`.
The settings file uses `GerberCouponSettings` protobuf JSON.

| Stack preset | Plies from bottom to top in µm | Material scenarios |
|---|---|---|
| `jlcpcb-2layer-1.6mm` | Cu 35 / core 1510 / Cu 35 | `d887` |
| `JLC04161H-7628` | Cu 35 / prepreg 210.4 / Cu 15.2 / core 1065 / Cu 15.2 / prepreg 210.4 / Cu 35 | `d887`, `fabrication` |

Both presets put the lower face of `B.Cu` at zero. The nominal finished
thickness of 1.6 mm is a board designation. The copper elevations follow
the individual plies.

- The [design comparison](https://github.com/iic-jku/kpex/issues/759) uses laminate εr 4.5 and assumes a 10 µm coating with εr 3.8
- The four-layer [fabrication stack](https://jlcpcb.com/impedance) uses εr 4.4 for prepreg and 4.6 for core, with mask εr 3.8 and nominal thicknesses of 15.24 µm over copper and 30.48 µm over laminate

A two-layer example with no drills and no mask in the model uses the
following settings. Replace the sample seed coordinates with points
inside the corresponding pads. Layers are numbered from the top.

```json
{
  "stack_preset": "jlcpcb-2layer-1.6mm",
  "material_scenario": "d887",
  "bare_board": true,
  "hole_free": true,
  "air_above_um": 500,
  "air_below_um": 500,
  "electrical_reference": {"exterior": "OPEN", "net": "GND"},
  "seeds": [
    {"layer": 1, "x_um": 1000, "y_um": 2000, "net": "SIG"},
    {"layer": 2, "x_um": 3000, "y_um": 4000, "net": "GND"}
  ]
}
```

- Name copper by artwork attributes, registered `--supporting ipc356=board.ipc` pads or seeds. Unnamed islands retain separate floating identities
- For drilled boards omit `hole_free`. Supply `plating_um` for the metal wall outside each finished plated bore. The [via example](examples/pcb/via/README.md) shows a wall passing through a plane clearance
- Set `bare_board` to `true` to omit both masks. Otherwise supply both registered mask images and the coating data. Mask openings, cutouts and unfilled bores remain open. The model assumes vertical coating over copper and laminate, without sidewall wrap or tenting
- The air clearances start at the outermost material on each face. `OPEN` sets zero potential at infinity. For a finite grounded enclosure select `GROUNDED` and provide `electrical_reference.box` in integer nanometres. Its walls must contain the physical window, clear all copper and leave air above and below the board
- For a custom stack replace `stack_preset` with `--supporting stack=stack.pb.json`. Conflicting job and preset data require an explicit `stack_conflicts` choice of `PREFER_JOB` or `PREFER_PRESET`
- For four-layer jobs without `FileFunction`, [`.G2L` and `.G3L`](https://docs.oshpark.com/troubleshooting/naming-pattern/) identify `L2` and `L3`. The same foils are `.g1` and `.g2` when numbering only the inner layers
- Use archive-relative paths in `file_mappings` for missing roles, for example `{"file_mappings":{"board/front.gbr":{"file_function":"Copper,L1,Top"}}}`

The [line comparison](examples/pcb/microstrip/README.md) covers the open
coplanar limit and two- and four-layer coupons. Export prepares inputs.
Numerical results require separate solver runs and refinement checks.

## Technology and corner terminology

The technology catalog separates independently sourced inputs. Their combination is
explicit; a matching name alone does not establish correlated process variation.

| Term | Meaning in KPEX |
| --- | --- |
| Process stack | Conductor and dielectric geometry and material parameters used to construct the field-solver model |
| Resistance parameters | Sheet-resistance and per-contact/per-cut values, with any explicitly specified dimensional corrections |
| Capacitance model | Equations or coefficient tables relating geometry to capacitance, with their stated assumptions and range of validity |
| Extraction corner | An identified set of extraction parameters representing a specified process condition |
| Sensitivity analysis | Deliberately varying selected parameters while holding others fixed, without assuming a correlated process corner |
| Technology scenario | The KPEX catalog's explicit selection of resistance, capacitance, process-stack and optional device-reference datasets |

Source review establishes where parameters came from and whether they apply to the
selected process option. Numerical checks assess the implemented calculation under
their test conditions. Neither alone establishes agreement with silicon measurements.
The catalog records remaining assumptions and unsupported geometry explicitly.

Terminology references: [OpenRCX extraction and process corners](https://openroad.readthedocs.io/en/latest/main/src/rcx/README.html),
[SKY130 material dimensions](https://skywater-pdk.readthedocs.io/en/main/rules/assumptions.html),
and [GF180MCU electrical parameters](https://gf180mcu-pdk.readthedocs.io/en/latest/analog/spice/elec_specs/elec_specs.html).

## VACASK conversion

`netlist convert --to vacask circuit.spice` writes two files:

- `circuit.inc` contains the circuit, with instance parameters unchanged
- `circuit.options.inc` sets the global geometry scale from `.option` or `.options scale`

Include the circuit at the top level and its options inside the testbench's existing `control` block:

```text
include "circuit.inc"

control
  include "circuit.options.inc"
  analysis op1 op
endc
```

The scale applies to the entire simulation through compatible models, including those inside external
`X` wrappers. A later `options scale` command overrides it. Do not combine fragments requiring different
scales without first normalizing their model interfaces. The companion is rewritten even at the default
`scale=1`, so reconversion cannot leave an earlier scale active.

`--out-netlist` derives the companion name from the chosen output path. `kpex --netlist-format vacask`
also writes and reports both files. Numeric SPICE suffixes are converted to plain numbers because the
simulators interpret some suffixes differently. Parameter expressions and model libraries remain outside
the converter's supported input.

## DSPF output

`kpex --2.5D --netlist-format dspf` also writes the extracted netlist in the
Detailed Standard Parasitic Format (DSPF) 1.5, into the run directory and to `--out-netlist`.
A simulator can include it as a SPICE subcircuit, or back-annotate the parasitics of each net onto the
schematic netlist (see [DSPF back-annotation](#dspf-back-annotation)). It has the resistors and capacitors
of the SPICE netlist, grouped by net:

- `*|GROUND_NET`: the substrate net, which the capacitances to the substrate are on, and the nodes other than ports
  that SPICE reads as ground (`0`, `gnd`), which keep their names, as in the SPICE netlist, and `0` where
  `--reduce` ties nodes to it
- `*|NET`: a block per net, with its total capacitance to the ground net and to the other nets, in farads
- `*|P`: the ports on the net, of type `X`, as the extraction doesn't know their direction
- `*|I`: the device terminals on the net, as `<instance>:<terminal>`, named after the LVS terminals
  (e.g. `D`, `G`, `S`, `B`) and the device in the instance section, without the `X` of a subcircuit call
  (e.g. `M1` of `XM1`)
- `*|S`: the other nodes of the net, as `<net>:<index>`
- the locations of the nodes, in µm, where the resistor network has them
- a capacitor between two nets in the block of one of them, a capacitor to the ground net in the block
  of the other net

With `--schematic`, the nets without a label and the devices that match the schematic unambiguously
have its names (e.g. `net1` rather than `$4`), in the other netlists as well. The substrate net, and its port,
is named by a label in the top cell, else by its schematic net, else by the PDK (e.g. `sub!`).
The ports follow the order of the schematic's ports, each in the place of the schematic port that LVS matched
to its net, whatever its name, else of the one of its name. Ports without place follow the others, sorted by name.
KPEX warns where a schematic port has no port in its place, as the ports after it shift.

A device terminal is a node of its own. Where it shares its node with a port, a node SPICE reads as ground
or other terminals, a 1 mΩ resistor `Rtie_<n>` ties it to that node. The names of these resistors skip those
of the devices, regardless of case, as SPICE ignores it. The file has no `*|DATE`, so that the same extraction
gives the same file.

Names keep letters, digits and `_$!#&+.<>`. As in the SPICE netlists, `,` becomes `|` (e.g. the net `A,B`
of two labels) and other characters `\xHH`. The divider `/`, the delimiter `:`, `\` and brackets other
than those of a bus bit (e.g. `D[3]`) are escaped with `\`, and so is the first character of a name
that starts with neither a letter, a digit nor `_` (e.g. `\$1`).

With `--mode R` and `RC`, the nodes of a net are those of its resistor network. `--mode C` and `CC`
extract no resistor networks, so each net is a single node, without location: the port on the net,
otherwise `<net>:1`, or the device terminal if it is the only one on the net. The other terminals are tied
to it, and so are the ports of a net of several pin labels, one of each label (e.g. `D` and `X` of the
net `D|X`), as in every mode.

`--reduce` reduces the DSPF netlist as it reduces the SPICE netlist, with the same passes on the same nodes.
It keeps the ports, the nodes of the device terminals, the ground net and the nodes SPICE reads as ground.
The nodes it keeps stay in their nets, at their locations, and are numbered again. A floating net that it eliminates
has no block, its capacitances become capacitances between the other nets. A capacitor-only node it keeps
is tied, in the block of its net, to the ground net if that is a port, otherwise to `0`, as the SPICE netlist
ties it. The names of the elements of the reduction skip those of the devices, as in the SPICE netlist.

The DSPF netlist needs the device model mappings of all devices (`--unmapped-devices error`).

## DSPF back-annotation

`netlist annotate` adds the parasitics of a DSPF netlist to its subcircuit in a schematic netlist,
e.g. a testbench, which keeps its node and device names, and so its `.meas` statements and saved signals:

```bash
netlist annotate tb.spice --dspf inv.dspf --out-netlist tb_annotated.spice
```

The output is a SPICE netlist for ngspice and Xyce, which `netlist convert --to vacask` converts.
Every instance of the subcircuit has the parasitics.

The DSPF netlist needs the names of the schematic: its subcircuit, nets and instances, regardless of case,
e.g. of `kpex extract --schematic … --netlist-format dspf`. Names that don't match are an error that lists them,
as are instances whose terminals are on other nets than in the schematic.

- Each net of the DSPF netlist becomes its resistor network, with its capacitors
- Each instance is reconnected to its pins, in the order of its line in the instance section
- Pins of terminals that LVS matches either way are exchanged where the schematic's nets need it:
  `D` and `S` of a MOS, `A` and `B` of a resistor, capacitor or inductor
- The schematic's node of a net is its node named after the net (e.g. a port), else its first
  internal node (`*|S`), else its first instance pin (`*|I`)
- A ground net the schematic has no node of is ground (`0`), e.g. a substrate port without label
- The other nodes keep their names of the DSPF netlist, e.g. `N0:D`
- The elements of the subcircuit that the DSPF netlist has no instance of stay on their nodes,
  e.g. a voltage source that measures a current

The devices keep the parameters of the schematic, without those of the layout (e.g. `AS`, `AD`, `PS`, `PD`).

## Report of the parasitics in the layout

On request, the 2.5D engine writes a report for the marker browser of KLayout,
`<cell>_k25d_pex_report.rdb.gz` in the run directory:

- `--report-resistances y` shows each node and resistor of the resistor networks, in mode `R` or `RC`
- `--report-caps y` shows each capacitance contribution with its shapes, in mode `C`, `CC` or `RC`

In modes `R` and `RC`, the report also has the shapes, pins and devices of each net that the resistance
extraction starts from.

Both are off by default, as a report takes much memory and time on large layouts. For a digital block
with a million resistors, that is several GB. A run without a report removes that of an earlier run.

## Prepare an extraction

To separate preparation from calculation, save the circuit, geometry, selected technology and
extraction settings in one `PEXInput` file. For example, either prepare a layout and stop, or
save the input while extracting from an existing LVS database.

```bash
kpex extract --pdk sky130A --2.5D --mode CC --layout inv.gds --prepare-only --out-pex-input inv.pb
kpex extract --pdk sky130A --2.5D --mode C --lvsdb inv.lvsdb.gz --out-pex-input inv_c.pb
```

- `--prepare-only` skips the parasitic calculation, electrical result and netlists. Without an explicit
  path it writes `<cell>_k25d_pex_input.pb` in the run directory
- Give `--out-pex-input` a new path ending in `.pb` for binary protobuf or `.pb.json` for protobuf JSON
- The input has the exclusions and cut cells as prepared from the layout
- With `--schematic`, the input keeps the schematic's net and device names and port order for its netlists,
  and the schematic itself, which the extraction from it compares with its netlist (see `--check`)
- Use a separate `--out-dir` if preparing a layout would replace the LVS database of a previous result

## Netlists of a saved extraction result

Before it writes any netlist, the 2.5D engine saves its result into the run directory as
`<cell>_k25d_pex_result.pb`, or with `--pex-result-format json` as protobuf JSON, `<cell>_k25d_pex_result.pb.json`.
With a binary result, the run saves the extraction geometry a layer at a time as it exports it, and the 2.5D
engine reads the shapes of a layer from the saved file when it converts them, instead of holding the whole
geometry as one protobuf message. A JSON result and `--out-pex-input` keep that message in memory.

### Extraction from a prepared input

The first command extracts the parasitics from `inv.pb` alone. The second uses the resulting values
to write the netlists again without extracting. This example assumes the cell is named `inv`.

```bash
kpex extract --2.5D --from-pex-input inv.pb --out-dir extracted
kpex extract --2.5D --from-pex-input inv.pb --out-dir grounded \
    --from-result extracted/inv__inv/inv_k25d_pex_result.pb --coupling grounded
```

The input supplies the technology, corner, cell, mode, device handling, halo, scaling,
dielectric filter and port labels. If you give any of those options, they must match. It also supplies
the schematic it was prepared with, so `--schematic` is not accepted. The extraction compares that schematic
with its netlist, as one from the layout does.
`--check-device-caps` needs an input prepared from `--layout` with `--blackbox y`, which has the shapes
of the recognition markers. The exclusion options are those of the input, give none of them.
`C` writes grounded capacitances. `CC` also allows grounded output if the netlist keeps the
intentional capacitor models.

The input and result may move independently. Give the exact input file used to extract the result.
Even a whitespace change in protobuf JSON changes its fingerprint. KPEX reads neither the original
layout nor the LVS database or catalog. This result needs no separate geometry or connectivity files.

### Netlists from a layout-based result

For a result extracted from a layout or LVS database, give the original inputs and extraction settings.
For example, to write the netlists again in a different format, run

```bash
kpex extract --pdk sky130A --2.5D --mode RC --layout inv.gds --schematic inv.spice \
    --from-result output/inv__inv/inv_k25d_pex_result.pb --netlist-format dspf
```

- Give the inputs, technology and extraction options of the extraction: `--layout`, `--lvsdb`, `--schematic`,
  `--corner`, `--tech-catalog`, `--mode`, `--blackbox`, `--halo`, `--scale`, `--port-labels`, `--diel`
  and the exclusion options. A difference is an error that lists each saved and given value,
  before the layout is read
- The netlist options may differ, e.g. `--netlist-format`, `--coupling`, `--reduce`, `--check`
  and `--out-netlist`
- Choose output paths distinct from the saved result, including when using links to the same file.
- KPEX fingerprints the layout, schematic and LVS database before reading them. It checks them again
  before saving the extraction or writing replayed netlists, and reports an error if an input changed.
- The netlists derive from the connectivity snapshot that the extraction saved next to the result,
  `<cell>_k25d_pex_connectivity.pb` (or `.pb.json`): the circuit as prepared from the LVS database,
  which is neither read nor prepared again. Keep it next to the result, like the extraction geometry
  `<cell>_k25d_pex_geometry.pbi` (or `.pb.json`) and the LVS database of an extraction without `--lvsdb`.
  KPEX checks their SHA256. With `--cut`, it also reads the geometry, to find the devices of the cut cells
  at their terminals
- Before rebuilding the netlist, KPEX checks the cell, substrate, nets, device terminals and
  exclusion references against the saved connectivity snapshot, and that the result leaves out exactly the
  devices of the cut cells. A mismatch stops replay before any netlist is written
- The netlists are those of the extraction with the same options, byte for byte apart from the date
- It writes neither the report nor the result, and takes neither `--magic`, `--fastercap`, `--fastcap`,
  `--field-solver`, `--check-device-caps`, `--report-resistances y` nor `--report-caps y`

### Netlists from a field-solver result

`kpex extract --field-solver NAME` saves its result as `<cell>_FieldSolver_Result.pb` before any netlist,
with the scene, solver input and outputs in `FieldSolver_Run` next to it: move them together. To collect
the result again from these outputs, without running the solver, and write its netlists, run

```bash
kpex extract --pdk sky130A --field-solver palace --lvsdb output/inv__inv/inv.lvsdb.gz \
    --from-result output/inv__inv/inv_FieldSolver_Result.pb --out-dir collected
```

- Give the LVS database of the result with `--lvsdb`, here the one that the LVS of the extraction wrote,
  and the technology and `--diel` of the extraction. The scene is built from it again and must be the
  scene of the result
- Only the backend needs to be installed, not the solver. `--field-solver-exe` and `--field-solver-options`
  are not accepted, as the result records them
- `--field-solver fastercap` also collects `<cell>_FasterCap_Result.pb` of `--fastercap`, with its
  `FasterCap_Run`
- The run fails without writing a netlist if a file of the result has changed, or if the backend collects
  another result from it
- The netlists are SPICE, and `--out-netlist` may differ. The run writes nothing into `FieldSolver_Run` or
  `FasterCap_Run`, and neither writes nor removes the result

## Acknowledgements

This project is funded by the JKU/SAL [IWS Lab](https://research.jku.at/de/projects/jku-lit-sal-intelligent-wireless-systems-lab-iws-lab/), a collaboration of [Johannes Kepler University](https://jku.at) and [Silicon Austria Labs](https://silicon-austria-labs.com).

This project had been further funded by the German project [FMD-QNC (16ME0831)](https://www.elektronikforschung.de/projekte/fmd-qnc).

This project is further funded by the European project [ODE4EC-AMS](https://ode4ec.eu/projects/ams/), which has received funding from the Chips Joint Undertaking (Chips JU) under Grant Agreement No 101252962.
Funded by the European Union. Views and opinions expressed are however those of the author(s) only and do not necessarily reflect those of the European Union or the Chips Joint Undertaking. Neither the European Union nor the granting authority can be held responsible for them.

<p align="center">
  <a href="https://iic.jku.at" target="_blank">
    <img src="https://github.com/iic-jku/kpex-website/raw/main/figures/funding/iic-jku.svg" alt="Johannes Kepler University: Institute for Integrated Circuits and Quantum Computing" width="300"/>
  </a>
  &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://silicon-austria-labs.com" target="_blank">
    <img src="https://github.com/iic-jku/kpex-website/raw/main/figures/funding/silicon-austria-labs-logo.svg" alt="Silicon Austria Labs" width="300"/>
  </a>
</p>

<p align="center">
  <a href="https://www.elektronikforschung.de/projekte/fmd-qnc" target="_blank">
    <img src="https://github.com/iic-jku/kpex-website/raw/main/figures/funding/bfmtr-bund-de-logo.svg" alt="Bundesministerium für Forschung, Technologie und Raumfahrt" width="300">
  </a>
</p>

<p align="center">
  <a href="https://ode4ec.eu/projects/ams/" target="_blank">
    <img src="https://github.com/iic-jku/kpex-website/raw/main/figures/funding/eu-cofunded.svg" alt="Co-funded by the European Union" width="300"/>
  </a>
  &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://www.chips-ju.europa.eu" target="_blank">
    <img src="https://github.com/iic-jku/kpex-website/raw/main/figures/funding/chips-ju.png" alt="Chips Joint Undertaking" width="300"/>
  </a>
</p>
