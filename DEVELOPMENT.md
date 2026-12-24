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
## KPEX Extractor

### Prerequisites

- python3 with pip packages:
   - poetry (will manage additional dependencies,
     including `grpcio-tools`, which bundles the protobuf compiler `protoc`)

### Optional prerequisites

- allure (only needed for test reports)

#### Ubuntu / Debian installation

Install Python3.12 + VENV
```bash
sudo apt install python3.12-venv
python3 -m venv ~/myvenv
# also add to .bashrc / .zprofile:
source ~/myvenv/bin/activate
```

```bash
sudo apt install libcurl4-openssl-dev   # required for klayout pip module
pip3 install poetry
poetry update
```

#### Windows: symlinks in the checkout

Some PDK files are symlinks, e.g. most rule decks of `pdk/ihp-sg13cmos5l` link to `pdk/ihp-sg13g2`.
By default, git on Windows checks out a symlink as a plain text file, containing only the link target path.
As `poetry install` runs KPEX directly from your checkout (editable install),
KLayout would then fail to include those rule decks.

NOTE: Released wheels are not affected, the build backend `scripts/build/kpex_build_backend.py`
packages symlinks as regular files.

**Recommended:** use real symlinks, this requires Windows *Developer Mode* (or an administrator shell).

For a new clone:
```bash
git clone -c core.symlinks=true https://github.com/iic-jku/kpex.git
```

For an existing clone (NOTE: discards uncommitted changes in `pdk/`):
```bash
git config core.symlinks true
git checkout -- pdk
```

**Fallback** (no symlinks possible): install a non-editable copy of KPEX into the poetry venv,
built by the build backend (which resolves the symlinks):
```bash
poetry install --no-root
poetry run pip install --no-deps .
```
- run KPEX with `poetry run kpex …` (`kpex.sh` would use the checkout)
- after code changes, reinstall with `poetry run pip install --no-deps --force-reinstall .`

### Building

Calling `./gen_tech_pb.sh` will:
- create the Python Protobuffer APIs for the given schema (present in `protos`),
  i.e. `kpex_protobuf/**/*_pb2.py`, using the `protoc` bundled with `grpcio-tools`
- generate the KPEX tech info JSON files (see below)

### Package publishing

On both PyPI and TestPyPI, the GitHub Trusted Publisher for the `kpex` project
uses owner `iic-jku`, repository `kpex` and workflow filename `ci-cd.yml`. Leave
the environment field empty for the current jobs. The workflow uploads the
smoke-tested distributions to TestPyPI after a branch push covered by CI and
to PyPI after a GitHub release is published.

### Generating KPEX Tech Info JSON files

The tech info of each bundled PDK (layers, process stack, parasitics) is defined in `scripts/gen_tech_pb`.
Calling `poetry run python scripts/gen_tech_pb kpex_protobuf` (the last step of `./gen_tech_pb.sh`)
will create the JSON tech info files:
   - `kpex_protobuf/gf180mcuD_tech.pb.json`
   - `kpex_protobuf/ihp-sg13cmos5l_tech.pb.json`
   - `kpex_protobuf/ihp-sg13g2_tech.pb.json`
   - `kpex_protobuf/sky130A_tech.pb.json`

### Technology scenarios and datasets

`kpex extract` and `kpex pex25d` accept `--corner SCENARIO` and `--tech-catalog PATH`.
The catalog belongs to the selected `--pdk`; it cannot silently change the LVS deck.
Without these options, the bundled catalog's explicit default is used. All bundled catalogs
currently select only the `nominal` scenario, with the existing nominal numerical data.
Upstream corner labels do not establish a complete KPEX coefficient set or physical recipe.

A scenario names separate, complete datasets:

- `resistance`: sheet, contact and via values
- `capacitance`: all capacitance tables and their fitted `side_halo`
- `process_stack`: the ordered physical stack, including dielectric geometry and permittivity
- `device_references`: independent device-capacitance references, or explicitly unavailable

Layer mappings, device interfaces and units, substrate connectivity, exclusion markers and
device layer definitions are shared. Scenario IDs are opaque and case-sensitive. No `tt`,
`ff`, `ss`, temperature or transistor-library selection is inferred. A different conductor
connectivity needs a separate technology catalog. A corner may change dielectric films and
physical dimensions while preserving that connectivity.

The schema is `TechnologyCatalog` in `protos/kpex/tech/tech_catalog.proto`. Its `shared`
reference points to a `Technology` without the variable components. Each dataset reference
points to a typed `TechnologyDataset` and pins the exact file bytes with SHA256. Paths are
relative to and within the catalog directory. Descriptions and source evidence belong to the
catalog and dataset contents, while `TechnologyFile` identifies an exact file.

The generator also writes resolved nominal `*_tech.pb.json` snapshots. A resolved `Technology`
is the complete extraction input and supports inspecting the combined nominal data.
`ProcessStackInfo.LayerInfo.layer_type` identifies its kind with generated enum constants.
Exactly one `parameters` payload must agree with that kind. Loading rejects unspecified or
unknown types, missing payloads and mismatches before extraction. Consumers report unimplemented
variants explicitly.

Each catalog and dataset carries structured `TechnologyProvenance`:

- `data_revision`: an authored, opaque revision of this catalog or dataset
- `sources`: unique source IDs, descriptions, absolute URIs, revisions or SHA256 digests, and source-selection options
- `assumptions`: descriptions, physical reasons and references to source IDs
- `history`: dated revisions with a summary, reason, supporting source IDs and review links

History runs from oldest to newest, with the current `data_revision` matching its last entry.
Multiple revisions on one date are valid. A source needs a revision or exact hash, and every
source reference must resolve. Extraction records these references without downloading them.

When changing inputs, add new source IDs and append a history entry. Preserve earlier source
identities and entries. Component histories are independent: updating capacitance does not
invent a resistance revision. Builds never manufacture revision labels or dates from the clock.
Stable JSON output preserves file hashes when source data and metadata are unchanged.

`schema_version`, authored `data_revision`, exact-file hashes and numerical payload hashes
answer different questions. Clarifying an assumption changes file identity without changing
coefficient identity. Separate component datasets do not imply statistical independence.

The format is still under development before `1.0.0`. Regenerate schemas and JSON together
after a format change. Field numbers leave gaps for related additions; their identities and
JSON names will become compatibility contracts when the format is stabilized.

Selection resolves a fresh, complete `Technology` before `TechInfo` builds any lookup caches.
R/C table keys must match the default scenario's coverage: a missing row is not an explicit
zero. Duplicate rows, unknown layers and mismatched dataset kinds or IDs are errors.
No runtime overlays or implicit fallback to nominal values are applied.

The schema declares the unit and value domain of each R/C coefficient and the key fields of
each table row (`protos/kpex/tech/table_schema.proto`). Loading checks every value against
its own domain and names the rejected row by its key:

- Sheet, contact and via resistances and all capacitance coefficients: finite and ≥ 0.
  Zero is an explicit value, e.g. the perimeter capacitance of a MIM plate
- Fitted sidewall separation offsets: finite, of either sign. Extraction bounds the effective
  separation below by half the distance
- `side_halo`: finite and > 0

Key fields state directed roles: `top_layer_name`/`bottom_layer_name` of an overlap and
`in_layer_name`/`out_layer_name` of a fringe row. The reversed pair is a different row.

`physical_stack_matches` must be true before field-solver extraction or PEX25D export.
An analytical-only scenario may use the nominal stack for layer identities without claiming
that its geometry is corner-correct. If `device_references` is empty, `--check-device-caps`
requires an explicit reference JSON file. Explicit `--corner` or `--tech-catalog` options
cannot be combined with `--magic`, whose independently installed technology is not selected
by the KPEX catalog.

For example, a reviewed custom catalog that declares `high-r-low-c` can be used as follows:

```sh
kpex extract --pdk sky130A --2.5D --mode RC \
  --tech-catalog path/to/catalog.pb.json --corner high-r-low-c \
  --lvsdb design.lvsdb --out-dir output/high-r-low-c
```

The example ID is not a bundled PDK corner. The catalog must supply its complete datasets
and their provenance. `kpex_result.json` records the scenario, dataset IDs and content hashes.
PEX25D metadata also records `process_corner`. A separate physical-stack hash lets calibration
results remain tied to a geometry recipe independently of fitted coefficient tables.

#### Reviewing technology changes

`kpex technology diff BASE_CATALOG CANDIDATE_CATALOG` compares two validated catalogs by their
contents rather than their bytes. Each line names one added, removed or changed row or value
by its path, with the old and new values and their declared unit:

```text
changed datasets[kind='CAPACITANCE', id='nominal'].capacitance.capacitance.overlaps[top_layer_name='met2', bottom_layer_name='met1'].capacitance: 50.0 -> 51.0 aF/um2
```

Comparison rules:

- Rows match by their declared key fields, so a reversed layer pair is a removed and an added row
- Reformatted files and reordered rows of unordered tables are equal
- The order of ordered tables is data, e.g. the IC stack from the bottom up and the provenance history.
  When their key sequence changes, also by an added or removed row, the change lists the whole sequence
- Each change is classified as data, provenance or description. Everything within
  `TechnologyProvenance` is provenance, its descriptions included
- Without scenarios, datasets match by kind and ID
- With `--base-scenario` and `--candidate-scenario`, the datasets that the two scenarios select
  are compared regardless of their IDs, e.g. `low` capacitance against `nominal`

For example, the review catalog of `kpex calibrate export-candidate` adds the scenario
`calibration-candidate` to a copy of its base catalog. This lists the applied coefficients
as data changes and the replayed fit reports as new provenance sources:

```sh
kpex technology diff review/catalog.pb.json review/catalog.pb.json \
  --base-scenario nominal --candidate-scenario calibration-candidate
```

`--report PATH` saves the complete `TechnologyDiff` as protobuf JSON (`.pb.json`) or binary
(`.pb`). It records both catalogs' SHA256 digests and the complete added and removed rows.
The command exits with 0 whether or not the catalogs differ, and with 2 for an invalid catalog
or option.

#### Low/high capacitance components

The bundled catalogs for `sky130A`, `gf180mcuD`, `ihp-sg13g2` and `ihp-sg13cmos5l`
also contain complete `low` and `high` capacitance datasets. They include substrate,
overlap, fitted sidewall and directed fringe coefficients, with MIM area and edge laws
where the PDK variant supports them. Nominal datasets remain unchanged.

These are empirical capacitance components, not complete resistance/capacitance scenarios
or transistor corners. The two upstream resistance prefixes produce the same capacitance
tables for each capacitance suffix. The source revisions, preprocessing options, layer
projections and derived rows are recorded in each component's provenance. In particular,
the missing low-C `gf180mcuD` `Metal2`-to-well fringe uses the same-corner substrate
perimeter coefficient, and the `ihp-sg13g2` MIM edge law retains its literal coefficient.

For an import review, generate a fresh copy with
`poetry run python scripts/gen_tech_pb build/technology-review`. The generator compares
the imported nominal coefficients with the existing technology after diffusion projection
and MIM overrides. It reports the differences as `kpex technology diff` does.
For `low` and `high` the comparison checks coverage only, since these components have their
own fitted values.

The bundled importer copies the `extraction-table` numbers without rescaling. If declared,
the source units must agree with the area (`aF/µm²`), edge (`aF/µm`), sidewall numerator
(`aF`) and signed separation offset (`µm`) conventions in [#520](https://github.com/iic-jku/kpex/issues/520).
Separate MIM model inputs retain their own source units.

To study capacitance variation with nominal resistance, copy the entire generated catalog
directory and append an explicitly named scenario to its `scenarios` array:

```json
{
  "id": "nominal-r-low-c",
  "description": "Low capacitance with nominal resistance for sensitivity analysis",
  "resistance": "nominal",
  "capacitance": "low",
  "process_stack": "nominal",
  "physical_stack_matches": false,
  "device_references": ""
}
```

Use `--tech-catalog path/to/catalog.pb.json --corner nominal-r-low-c` with
`kpex extract --2.5D`. Use `"capacitance": "high"` and a distinct scenario ID for the high-C variant.
Keep the default scenario and its component references unchanged. Record the custom scenario
and its intended interpretation in the catalog's provenance history.

This explicit combination does not claim a correlated resistance corner, matching field-solver
geometry or matching device-capacitance references. The bundled catalogs therefore continue
to expose `nominal` as their only scenario until those independent data are qualified.

#### Exchanging `MAGIC` extraction rows

To re-import the extraction rows from a preprocessed `MAGIC` file, write a candidate catalog
to a new directory. Rules for this import exist for `sky130A`:

```sh
poetry run python -m scripts.gen_tech_pb.import_magic_extraction sky130A path/to/sky130A-extract.tech \
  --base-catalog kpex_protobuf/tech/sky130A/catalog.pb.json --out-dir build/magic-import
```

The import reads the default capacitance rows of the rules' extraction style. It reads the nominal
variant `()` and the variants that the corner tables name for `low` and `high`. It maps each type
list to KPEX layers, then applies the diffusion projection and MIM values of the corner tables.
It prints the semantic differences from the base catalog, which it leaves unchanged.

Import rules:

- Values must be given with `units microns`. Lambda-based values depend on the database unit,
  which the extraction section doesn't state
- Rows keep their direction: the first type list is the upper plate of an overlap and the edge
  of a fringe row
- Rows with explicit shielding types are rejected, as the KPEX tables cannot represent them.
  So are non-numeric values, unexpected fields and unknown statements, with their line numbers
- Every type list needs KPEX layers. Each deliberately omitted statement needs a rule with its reason
- The variants of one corner must give the same rows
- A file other than the recorded preprocessed source needs `--source-uri`, `--source-revision`
  and `--source-sha256` of its upstream file. They replace the source record of the imported datasets
- Each imported dataset of the base catalog must cite the extraction source exactly once. Without
  the source options, the base must already cite the recorded source, e.g. not a candidate of
  another file

Re-importing the recorded `sky130A` file reproduces the bundled catalog byte for byte. The
candidate keeps the data revisions. Record an accepted change in the corner tables, the recipe
and their provenance history.

The export goes the other way, for `MAGIC` runs with the coefficients of a catalog scenario, such
as a calibration candidate. It writes a copy of the extraction file with a new style:

```sh
poetry run python -m scripts.gen_tech_pb.export_magic_extraction sky130A path/to/sky130A-extract.tech \
  --catalog review/catalog.pb.json --scenario calibration-candidate \
  --style-name kpex_candidate --output build/sky130A-extract.tech
```

The new style copies the statements of one variant of the rules' style, by default the nominal
variant `()`. `--variant` selects a source variant of the `low` or `high` corner tables. The
default capacitance rows and the side halo get the scenario's values. Omitted statements keep
their upstream values. The export checks that importing the new style, with the projections of
the variant's corner, gives the scenario's table. It rejects:

- Rows that one statement sets together but that differ, including the rows of projected layers
- Rows that the scenario lacks or that no statement sets

### Running tests

We currently test KPEX and all four plugins locally on macOS. GitHub Actions
continues to run on Linux and Windows. After 6 January 2027, check whether
GitHub's hosted macOS arm64 runners reliably pick up jobs again before restoring
`macos-latest` for the KPEX build, unit tests and each plugin's tests.

- `./run_unit_tests.sh`, `./run_integration_tests.sh`: with coverage and an allure report in `build/`
- Quick runs in the poetry venv, e.g. `poetry run pytest tests/rcx25 -n 3` (pytest-xdist):
  - the workers write their extraction outputs to `output_<pdk>_worker<N>`
  - more workers gain little: the longest test takes 20 s, and a gf180mcuD LVS needs up to 1.7 GB
  - coverage needs pytest-cov's `--cov` with workers, `coverage run` only sees the main process
- Tests that need the KLayout executable have the marker `klayout_exe`, simulations with `VACASK` the marker `vacask`:
  - without the tool, they are skipped, as in the unit tests of CI, which have only the KLayout Python module
  - the integration tests of CI install both tools and run all of these tests, slow or not
  - `.github/workflows/integration-tests.yml` pins the release of `VACASK`. IIC-OSIC-TOOLS has a development
    version, so update it to the release that is closest to the one there
- Tests that run `MAGIC` are skipped where it or its files of the PDK in `PDK_ROOT` are missing:
  - on Linux, the unit tests of CI install both
  - `.github/actions/setup-magic/action.yml` pins their versions and checksums. They follow IIC-OSIC-TOOLS, so
    update them together with the image that the tests are run in
  - CI installs only the `MAGIC` files of the PDKs, as others decide whether further tests run, e.g. simulations
- Where CI installs a tool, `KPEX_TESTS_REQUIRE_<tool>=true` (`MAGIC`, `KLAYOUT`, `VACASK`) lets the tests that need it fail
  without it instead of skipping them

### Running KPEX

`kpex` is organized into subcommands. `kpex extract` runs the extraction engines;
`kpex pex25d` stops before them and writes the scene out as PEX25D, also of a Gerber fabrication job.

To quickly run a PEX example with the KPEX/2.5D and KPEX/FasterCap engines:
```bash
./kpex.sh extract \
  --pdk sky130A \
  --out-dir output_sky130A \
  --2.5D \
  --fastercap \
  --layout testdata/sky130A/test_patterns/sideoverlap_complex_li1_m1.gds.gz
```

> The older flat form without a subcommand (`./kpex.sh --pdk sky130A --layout …`) still
> works and is treated as `kpex extract …`, but it warns and will be removed.

The output options `--out-result`, `--out-netlist`, `--out-file` and `--out-scene` name files of
their own, `--out-netlist` with `--netlist-format vacask` also the options file beside it. Before
the run overwrites one, kpex rejects an option that names, also by another path, as a hard link, or
by a name that the file system doesn't tell apart, e.g. in another case on macOS and Windows, or
in another Unicode normalization on macOS:
- a file that the run reads, e.g. `--lvsdb` or `--from-result`
- another output option
- the run's own `kpex_result.json`, unless the option is `--out-result`
- a result that the run saves, or a file that it refers to: its connectivity snapshot, extraction geometry
  or LVS database
- a file that the result of `--from-result` refers to

The directory for `--out-netlist` must exist by the end of argument validation. It can be
the run directory created during validation. A missing directory stops the run before LVS or
extraction with exit code 2.

Both copies of the run metadata must leave inputs and generated files free, including the logs,
netlists, engine scripts, solver input list, active LVS cache and both encodings of saved results.
Neither copy may occupy a directory these files need. The directories of `--out-result` must also
leave the files themselves free. For example, `--out-result out/kpex_plain.log/run.json` would
prevent the next run with `--out-dir out` from opening its log.

The solver input directory of `--fastcap` reserves `.geo` and `.stl` names, and its geometry preview
directory reserves `.stl` names. `--fastercap` and `--field-solver` replace their run directories,
`FasterCap_Run` and `FieldSolver_Run`, with each run. A run directory holds the scene of its saved result.
Both directories of `--fastcap` must be readable to check for links from earlier runs.
The layout determines the individual names only during export, when they are checked again.

Metadata also leaves the named files of other engines and modes free for later runs in the
same directory, including the layout export and dummy schematic needed when switching from
`--lvsdb` to `--gds`. The `MAGIC` script flattens the selected cell before extraction, so each
`magic_<mode>` directory reserves `<cell>.ext`, plus `<cell>.res.ext` in modes `R` and `RC`.
On POSIX, the directories a writer needs include those it traverses before `..`, for example
`work` in `--cache-dir work/../cache`.

It exits with code 2 for files named on the command line and the initial logs in `--out-dir`,
and with 1 for collisions known only from the saved result or the run directory.
Standard output, `-`, takes one artifact:
`--out-file -` or `--out-scene -`, not both.

### Limiting memory and runtime

The resource guard runs any command under a memory limit, a deadline and a disk reserve,
for example a field solver, a mesher or KPEX itself. It covers the entire process tree,
including solvers in sessions of their own. It needs Python 3.12 or later and a checkout
or an installed KPEX, but none of KPEX's dependencies.

```bash
python -m kpex.common.resource_guard --memory 4G --timeout 600 --output guarded-run -- \
  palace -np 1 case.json
```

`--memory-control` selects how memory is limited. By default the guard uses a hard limit
or refuses to start:

| Control | Where | Limit |
|---|---|---|
| `cgroup` | Container started with `--memory` and an equal `--memory-swap` | Hard, verified before the start |
| `systemd` | Linux server with `cgroup v2` and a `systemd` user instance | Hard, in a scope that the guard creates without root |
| `sampled` | macOS, or a container without a memory limit | Sampled about every 200 ms, must be selected explicitly |

- With `cgroup`, `--memory` is the largest acceptable hard limit. The guard stops the command at 80 % of the actual limit, or at 90 % for the working set of the container
- With `sampled`, a process can exceed the limit between two samples. Use it only for small runs
- The limit applies to the memory of the whole process tree: the physical footprint on macOS, which Activity Monitor shows and which includes compressed memory, and RSS and swap on Linux. `resources.txt` names the measure
- On macOS, the guard misses a process in a session of its own whose parent exits before the guard has sampled it
- The guard also keeps 2 GiB of memory and `--minimum-free-disk` free, and fails if the command leaves processes running
- `resources.txt` in the output directory records the limits, the peaks and why a command was stopped, `worker.log` its output
- The exit status is that of the command, or 125 if the guard stopped it or did not start it

### Repeatable LVS runs

LVS of the same inputs gives the same LVS database and extracted netlist, whatever the load of the machine
(#1040). `KLayout` 0.30.14 alone does not ensure this
([KLayout #2591](https://github.com/KLayout/klayout/issues/2591)):

- The LVS database lists the layers by their index. The order and the numbers of nets and devices can follow it too
- A temporary layer of the LVS script frees its index once Ruby's garbage collector releases it
- `KLayout` starts the collector before an operation of the script only if 0.5 s have passed since the last time

KPEX therefore passes `kpex/klayout/repeatable_lvs.rb` with `-rm`, which `KLayout` runs before the LVS script:

- `$drc_force_gc = true` starts the collector before every operation. `-rd drc_force_gc=true` has no effect,
  as it sets a string
- Only minor collections run. The LVS scripts have 1,000 to 1,230 operations: full collections add 7 to 10 s to every
  run, minor ones 0.3 to 0.5 s. They release a layer that the script has used for longer only at the end, which
  hardly changes the peak memory (768 instead of 757 MB on `gcd`)

Remove the script once KPEX requires a `KLayout` release that orders the layers itself
([KLayout #2597](https://github.com/KLayout/klayout/pull/2597)).

KPEX also runs the LVS scripts with one thread (`thr=1`). With several, `KLayout` 0.30.14 varies the order of the
shapes within a net: `inv` of `sky130A` had 4 different databases in 200 runs with 22 threads, and 1 in 96 runs with
one. The layers and the netlist were the same. More threads didn't make LVS faster, also not for `gcd` of OpenROAD
with 33 s, and took more memory (766 instead of 646 MB).

Databases from before, in `testdata/lvsdb` and in LVS caches, keep their order until their inputs change.

### Preparing calibration patterns

Follow the [nominal calibration walkthrough](calibration/sky130A/nominal/magic-compatible/replay.md)
to check the recorded fits offline. With the original solver inputs,
you can also replay the complete workflow and review the resulting catalog
in production extraction.

`kpex calibrate prepare` creates finite 3D test patterns from the same physical stack
used by layout extraction. It needs explicit dimensions, not a layout or an LVS run.
It prepares cases for inspection and reference-solver export. It does not run a solver,
qualify numerical accuracy, fit coefficients or change installed technology data.

The input specification is the protobuf JSON encoding of `kpex.calibration.PatternSetSpecification`.
Its `oneof` selects exactly one pattern geometry. Dimensions are quoted decimal strings
so readers can preserve their exact value without a binary floating-point conversion.

For example, save this as `patterns.json` for `sky130A`:

```json
{
  "schema_version": 1,
  "grid_um": "0.0001",
  "domain_margin_um": "2",
  "patterns": [
    {
      "id": "plates",
      "width_um": "2",
      "length_um": "4",
      "role": "TRAINING",
      "parallel_plates": {
        "lower_layer": "met1",
        "upper_layer": "met2"
      }
    },
    {
      "id": "wires",
      "width_um": "0.4",
      "length_um": "8",
      "role": "VALIDATION",
      "parallel_wires": {
        "layer": "met2",
        "gap_um": "0.2"
      }
    }
  ]
}
```

```bash
kpex calibrate prepare --pdk sky130A --patterns patterns.json --out-dir calibration-cases-sky130A
pex25d validate calibration-cases-sky130A/case_plates.pex25d --strict
pex25d export calibration-cases-sky130A/case_plates.pex25d.scene.pb --to fastercap --out-dir plates-fastercap
```

The built-in FasterCap exporter writes solver input files without running the solver.
The dimensions above illustrate the input contract. A fitting campaign needs a separately
chosen range of geometries and independent validation cases.

Pattern contracts:

- Every dimension is a decimal string in µm and must be an exact integer multiple of `grid_um`
- Widths, lengths, gaps and the domain margin are positive; `directional_fringe.lateral_offset_um` is signed and permits zero
- `parallel_plates` places two aligned rectangles on distinct metal profiles with a positive vertical gap
- `parallel_wires` places two finite parallel rectangles on one profile, separated edge to edge by `gap_um`
- `substrate` places one finite rectangular conductor `A` above the substrate reference
- `directional_fringe` places edge conductor `A` and receiver `B` on distinct profiles with a positive vertical gap, in either vertical direction
- For `directional_fringe`, `A` spans `[0, width_um]` and `B` spans `[width_um + lateral_offset_um, width_um + lateral_offset_um + receiver_width_um]` along X
- A positive offset leaves a lateral gap, zero aligns the facing edges, and a negative offset permits overlap or overhang
- Both fringe conductors have the explicit `length_um` along Y; the receiving width is independently specified
- `width_um` is along X and `length_um` along Y, with conductor `A` starting at the origin
- Profiles use names from the technology's process stack, which may differ from drawing or LVS names
- The complete dielectric stack is retained, including films above the highest patterned metal
- Pattern materials use the `PEX25D` interconnect conventions
- `domain_margin_um` expands the finite geometry bounds as in `PEX25D`, with the ground plane as the lower boundary
- The requested domain and its exterior boundary condition still need numerical qualification before fitting
- `role` records an explicit `TRAINING` or `VALIDATION` split and does not certify either set
- Pattern identifiers start with a letter or digit, contain 1–64 ASCII letters, digits, underscores or hyphens, and are unique ignoring case
- A specification contains 1–1000 explicit patterns and is at most 2 MiB
- Protobuf parsing rejects unknown fields, incompatible types and conflicting pattern variants
- Repeated keys or field aliases, boolean enums and fractional integer/enum tokens are rejected
- Missing required values and unsupported enum values are rejected before technology loading
- Combined geometry, coatings and domain bounds must remain strictly inside KLayout's signed 32-bit XY interval

Targets and patterns describe separate parts of a preparation campaign. A target names an
actual row of the selected capacitance table. A pattern supplies finite physical geometry
and refers to one or more declared `target_ids`. The four target variants are:

| Target | Explicit parameters | Table key |
| --- | --- | --- |
| `substrate` | `AREA`, `PERIMETER`, or both | Canonical layer |
| `overlap` | Area coefficient | Top and bottom canonical layers |
| `sidewall` | `COEFFICIENT`, `OFFSET`, or both | Canonical layer |
| `sideoverlap` | Fringe coefficient for one edge-to-receiver layer pair | Edge and receiver canonical layers |

`fixed_inputs` declare table coefficients held constant during a fit; their values are read
from the selected technology. Only `directional_fringe` patterns accept `fixed_input_ids`,
and each referenced fixed input must select an overlap coefficient. Fringe
fitting uses one fixed overlap coefficient and two fitted fringe targets. Fixed inputs are
not independently qualified merely by being declared. An overlap target requires positive
plate overlap; a fixed overlap input can also support disjoint fringe patterns. Preparation
may include fixed inputs before fitted targets are chosen; `fit-fringe` still requires both
fringe targets and the fixed overlap input.

Each layer binding supplies both `canonical_layer` and `process_profile`. The computed-layer
mapping in the technology must prove that relationship. Equal spelling, similar names or
an arbitrary shared GDS pair are not substitutes. For example, `SKY130A` table rows use
`met3`, while a particular physical sample can use `met3_ncap`. The selected profile must
have available metal geometry. Diffusion, wells and contact/via resistance targets remain
outside this preparation flow.

A targeted `SKY130A` input can use a single-conductor substrate case and an asymmetric
fringe case. The fringe geometry refers to both fringe targets and a fixed overlap input:

```json
{
  "schema_version": 1,
  "grid_um": "0.0001",
  "domain_margin_um": "2",
  "fringe_scale_mode": "HALO_NORMALIZED",
  "targets": [
    {
      "id": "met3-substrate",
      "substrate": {
        "layer": {
          "canonical_layer": "met3",
          "process_profile": "met3_ncap"
        },
        "parameters": [
          "AREA",
          "PERIMETER"
        ]
      }
    },
    {
      "id": "met3-to-met2-fringe",
      "sideoverlap": {
        "edge": {
          "canonical_layer": "met3",
          "process_profile": "met3_ncap"
        },
        "receiver": {
          "canonical_layer": "met2",
          "process_profile": "met2"
        }
      }
    },
    {
      "id": "met2-to-met3-fringe",
      "sideoverlap": {
        "edge": {
          "canonical_layer": "met2",
          "process_profile": "met2"
        },
        "receiver": {
          "canonical_layer": "met3",
          "process_profile": "met3_ncap"
        }
      }
    }
  ],
  "fixed_inputs": [
    {
      "id": "met3-met2-area",
      "overlap": {
        "top": {
          "canonical_layer": "met3",
          "process_profile": "met3_ncap"
        },
        "bottom": {
          "canonical_layer": "met2",
          "process_profile": "met2"
        }
      }
    }
  ],
  "patterns": [
    {
      "id": "met3-substrate",
      "role": "TRAINING",
      "width_um": "2",
      "length_um": "4",
      "target_ids": [
        "met3-substrate"
      ],
      "substrate": {
        "layer": "met3_ncap"
      }
    },
    {
      "id": "met3-to-met2-overhang",
      "role": "VALIDATION",
      "width_um": "2",
      "length_um": "4",
      "target_ids": [
        "met3-to-met2-fringe",
        "met2-to-met3-fringe"
      ],
      "fixed_input_ids": [
        "met3-met2-area"
      ],
      "directional_fringe": {
        "edge_layer": "met3_ncap",
        "receiver_layer": "met2",
        "receiver_width_um": "4",
        "lateral_offset_um": "-3"
      }
    }
  ]
}
```

Declare each canonical table row once, combining its selected parameters. Targets and fixed
inputs must have distinct IDs and cannot declare the same row. Every declaration must have
a referring pattern. Unknown IDs, duplicate IDs or rows, absent rows, ambiguous rows,
unproven profile bindings and unrelated pattern references are rejected. The two fringe
references preserve which profile carries the edge and which receives its field. Both
edge-to-receiver and receiver-to-edge rows can bind the same physical pattern; the pattern's
conductor order does not restrict it to one of these table directions.

Inputs declaring targets or fixed inputs explicitly select `fringe_scale_mode`. `HALO_NORMALIZED` matches
`kpex extract --scale true`; `UNSCALED` matches `--scale false`. The manifest records this
mode and the selected technology's actual `side_halo` independently of the finite scene's
`domain_margin_um`. Untargeted preparation remains available and defaults to
`HALO_NORMALIZED`; it makes no claim to cover a parasitic table. Naming targets also does
not establish coverage, parameter identifiability, numerical accuracy or a successful fit.

The destination must be a new directory under an existing parent. All patterns are
validated before it is created. Each case gets editable `PEX25D` text and a resolved
binary scene. `manifest.json` is written last, alongside copies of the input specification
and resolved technology. Existing output paths are refused, including empty directories
and broken symlinks.

The CLI explicitly selects the bundled catalog's `nominal` scenario. It retains the catalog
and component provenance, including source revisions, assumptions and data history.
Nonnominal corner selection remains outside this preparation command.

`manifest.json` is the protobuf JSON encoding of `kpex.calibration.CalibrationManifest`.
It reuses the `PEX25D` units and diagnostic messages and the technology selection/provenance
schemas. Its exact grid coordinates use protobuf JSON's string encoding of 64-bit integers.

The manifest records target and fixed-input definitions and case references, the actual fringe halo and scale
mode, exact grid dimensions, artifact SHA256 hashes and separate identities for the physical
process stack and complete resolved technology. Changing only fitted
parasitic coefficients therefore changes the technology identity without changing the
physical-stack identity or prepared geometry. Dataset and scenario labels do not substitute
for these content hashes.

Each measurement request is a Maxwell capacitance matrix in farads, relative to the stack's
grounded substrate. Its conductor order is `A` for a substrate pattern and `A`, `B` for the
other families. For each excitation, other measured conductors are held at zero potential.
These prepared patterns contain no floating conductors. The exterior boundary condition is
explicitly unspecified until a reference solver is configured. The manifest's `stage` is
`PREPARED`.

Solver runs, collected matrices, qualification evidence and fit reports have separate
protobuf contracts. The fit commands write reports with candidate coefficients and their
validation results. They leave technology tables unchanged. `kpex calibrate export-candidate`
replays each fit and compares the shipped and candidate catalogs on the held-out layouts.
The cases of each fit must have the nominal technology of the base catalog in all data but its
device models and resistances, which no calibration pattern has or uses. A change of these keeps
the evidence valid. The reports keep the full technology selections as provenance. The nominal
scenario of the base must declare its physical stack. The base catalog must be in the JSON that
kpex writes catalogs in, so that the review catalog reproduces its digest.

A later fit must separate numerical error from model error. In particular, dividing one
finite wire's capacitance by its length mixes distributed capacitance with end effects.
Use at least three lengths to assess a relation such as `C(L) = cL + C_end`, and retain
independent validation cases. Mesh or panel refinement and domain enlargement must establish
reference accuracy before those measurements are used to update coefficients.

### Running calibration and collecting numerical reports

`kpex calibrate solve` runs the selected backend and collects its results.
The following example uses `FasterCap >= 6.4.0` and its full-precision
numerical report. Run the solve under the [resource guard](#limiting-memory-and-runtime)
after preparing `calibration-cases-sky130A`.

```bash
kpex calibrate solve \
  --manifest calibration-cases-sky130A/manifest.json \
  --solver fastercap --jobs 1 --threads-per-job 1 \
  --solver-timeout-seconds 600 \
  --fastercap-mesh-refinement 0.05 --fastercap-gmres-tolerance 1e-7 \
  --out-dir calibration-runs-sky130A

kpex calibrate collect \
  --manifest calibration-runs-sky130A/manifest.json \
  --out-dir calibration-results-sky130A
```

These controls illustrate a small manual solve, not qualified accuracy settings.
Both commands require a new output directory. `collect` runs offline, verifies the
recorded hashes and copies the declared evidence, including the native reports.
Earlier console-only saved runs remain collectable at their original precision.
A requested report that is missing, malformed or records failure cannot fall back
to a rounded console matrix, even when the process exited zero.

The report is FasterCap's external JSON contract. KPEX's run, checkpoint and result
contracts use protobuf schemas. Reports retain all solver iterations, diagnostics
and build information byte-for-byte, including partial reports from failed runs.
Only a successful final real 3D matrix is collected. Complex and 2D matrices need
different result contracts and are rejected. Execution success does not establish
numerical qualification or produce fitted coefficients.

The result's `index_convention` is `EXCITATION_ROWS`: entry `(i, j)` records charge
on conductor `j` when conductor `i` is excited. Values are converted from the
micrometre-coordinate solver scale to farads by division by `1e6`, without
transposition, symmetrization or clipping. Calibration derives the measured matrix
from the native one: the signal principal submatrix, with the explicit finite ground
conductor held at zero.
Console panel/link counts remain identified by their original source; the report's
link count excludes diagonal panel terms counted by the console.

`kpex extract --fastercap` runs the built-in FasterCap backend (see
[Field-solver backend plugins](#field-solver-backend-plugins)), which requires `FasterCap >= 6.4.0`,
and collects the same native matrix, of exactly the conductors of its solver input, from its
report. A matrix that lacks a conductor of the input, or names one twice or one the input has
not, fails the extraction. A charge-accounting part without panels is no conductor of the input.
The raw CSV file has the native matrix. The averaged CSV file has its symmetrization
`(C + Cᵀ) / 2`, a derivation for the netlist rather than a solver result. The netlist is written
from the saved netlist matrix. Reusing an extraction output directory replaces its run directory,
result and CSV outputs. A failed rerun leaves no result of the earlier run.
The integration workflow pins the `6.4.0` package and verifies its SHA256 checksum.
Saved `6.3` reports remain collectable offline with their original precision and
solver identity. Recompute earlier calibration measurements with the corrected
solver before fitting coefficients.

Before writing the netlist, extraction saves the matrix as `<cell>_FasterCap_Result.pb`,
a `kpex.result.PEXResult` with `schema_version` 1, listed as `pex_result`. It has:
- the native matrix, as collected, and its derivation `SURFACE_CHARGE`
- the netlist matrix, of the nets of the netlist in charge rows, with the transformations that give it
  from the native matrix: its symmetrization, then the aggregation of the conductors into the nets
  of the netlist, which records the capacitances that capacitance accounting and exclusions leave out
- what each conductor of the matrix is, in its order, a `kpex.result.SolverConductor`: its body, a net or
  a floating body with its name, and which part of the body it is where capacitance accounting separates
  parts: its accounting regions, its layer in a region with an exclusion of a layer pair, or the ground plane
- the solver identity, arguments, return code, duration and `OMP_NUM_THREADS`
- the controls of the backend, a `kpex.fastercap.CalibrationControls` of FasterCap, and its statistics
  of the run, e.g. the panels of FasterCap
- the physical scene, the files of the solver input (the list file first), the log and the report,
  each with its path relative to the result's directory and the SHA256 of its bytes
- the log and report that the matrix is collected from
- the inputs that the solver input derives from, in `PEXResult.inputs` as of a result of the 2.5D engine:
  the technology selection with its scenario and the SHA256 of its catalog and resolved data,
  the LVS database that the run's LVS wrote, with the inputs of that LVS run, or the fingerprint
  of the one given with `--lvsdb`, and the fingerprints of the layout and schematic, if given

The collection of the FasterCap backend can reparse the saved report or console log
without launching a solver. The case supplies the conductor IDs of its solver input
independently of the matrix. Collection checks the recorded command against the solver
and the controls, and verifies the artifact hashes. After relocation, it opens only the
referenced files under the run directory. The report argument must be an absolute
filename on the original platform. The input must agree with that run directory
as far as its recorded path permits. A relative input can omit leading directories
because the original working directory is absent.

Calibration collection and qualification also compare the recorded command
with the executable and numerical controls in the run manifest. A contradictory
case cannot supply a matrix for refinement.

The result is binary protobuf, compact and fast to read. `--pex-result-format json` saves it
as protobuf JSON instead, `<cell>_FasterCap_Result.pb.json`, which suits small results kept
under version control. A rerun removes the result of an earlier run in either encoding.
A result larger than the reader accepts in its encoding (see below) fails the run, and is not written.

The netlist matrix keeps the values that the netlist is written from, and how they derive from the
native matrix: a consumer can recompute them exactly, or derive another matrix from the native one.
The aggregation joins the conductors of a net at its potential. Before any capacitance is left out,
the coefficient of the nets `g` and `h` is the sum of the coefficients of their conductors,
`C'_gh = Σ_{i∈g} Σ_{j∈h} C_ij`. The capacitance between `g` and `h` is `−C'_gh`, as mutual coefficients
are negative. A capacitance left out goes nowhere: a coupling is not moved to the reference, and a
conductor whose capacitance to the reference (its row sum) is left out keeps its couplings.
The scene pins the physical input. Validation fingerprints the given inputs before they are read, and
the run checks them and the LVS deck again before it saves the result: an input that changes during
the run fails it without a result. The result refers to nets by name, without connectivity snapshot or extraction geometry.
The conductor map names the bodies as the scene does. A floating body is another body than a net
of the same name, e.g. `neta` and the floating metal `neta`, whose conductor has a label of its own,
e.g. `FLOATING:neta`.
`kpex.common.pex_result.read_pex_result` rejects:
- a file name without the suffix of an encoding, `.pb` or `.pb.json`
- a file that is not a valid message of its encoding, or has fields that the schema lacks
- protobuf JSON larger than 256 MiB (a matrix of about 2,500 conductors), or binary protobuf of 2 GiB or more
- another schema version, or a run that did not succeed with return code 0
- a matrix that is not finite, square and in farads, of all conductors of the solver input,
  with one native label each
- other conductors than the expected ones, listing the missing and unexpected ones
- a conductor map that lacks a conductor of the matrix, has another, or another order
- a conductor of an unknown body kind or of a body without name, with an empty or repeated accounting
  region, or a layer outside accounting regions
- two conductors that are the same part of a body, as regions are a set, or more than one ground plane,
  or a ground plane in accounting regions or of a floating body
- a netlist matrix that is missing, has other transformations than the symmetrization and then the
  aggregation, or other values or metadata than they give from the native matrix, to the last bit
- a netlist matrix that puts parts of one body into different nets
- a netlist matrix whose transformations give a coefficient beyond the range of a double
- inputs without the SHA256 of the resolved technology data or without the LVS database, a fingerprint
  without a lowercase SHA256, or a PEX input, connectivity snapshot or extraction geometry, which are
  inputs of the 2.5D engine
- LVS inputs as those of a result of the 2.5D engine: incomplete, without the SHA256 of their script,
  or of a given LVS database or of another layout than the result's
- an artifact that is missing, a symlink, outside the result's directory, listed twice or changed
- a matrix without the log or report it is collected from

The result's directory can be moved or copied as a whole.

For example, a solver input has the conductors `A` and `A#x1` of the net `A`, and `B` of the net `B`,
and the accounting rules leave out the coupling between `A#x1` and `B`. The native matrix, in fF and
excitation rows (row: the excited conductor, column: the conductor whose charge it is):

```text
         A    A#x1     B
A      5.0   -1.0   -2.0
A#x1  -1.2    4.0   -1.4
B     -2.2   -1.6    6.0
```

The symmetrization takes the charge rows and averages each coefficient with its reciprocal:
`A`–`A#x1` −1.1, `A`–`B` −2.1 and `A#x1`–`B` −1.5, with the row sums 1.8, 1.4 and 2.4, the capacitances
to the reference at infinity. The aggregation joins `A` and `A#x1`: the net `A` has 1.8 + 1.4 = 3.2 to the
reference and −2.1 to `B`, as the coupling of `A#x1` to `B` is left out, not moved. The netlist matrix:

```text
       A      B
A    5.3   -2.1
B   -2.1    4.5
```

In the netlist, the branch between the nets `g` and `h` is `-C'_gh`, 2.1 fF between `A` and `B`. The row
sum, the remaining capacitance to infinity, connects to the substrate, omitting the substrate's own.
With `B` as substrate, `A` also gets its 3.2 fF to `B`, for 5.3 fF in all. When the substrate is no
conductor, the first one is the reference. A coefficient that is not a capacitance in the netlist, e.g. a
positive mutual one, is left out with a warning. Both matrices stay in the result: a consumer can take
another reference, or derive a matrix without the omission from the native one.

### Qualifying collected measurements

`kpex calibrate qualify --study study.pb.json --out-dir qualification` consumes a
`CalibrationQualificationStudy` from `protos/kpex/calibration/qualification.proto`.
Use named `CalibrationCollection` paths relative to the study and their exact SHA-256
hashes. Each case names a common reference and the refinement series required
by the backend. For `FasterCap`, vary GMRES tolerance, initial maximum triangle
area and physical stack margin independently. Include `ADAPTIVE_MESH_REFINEMENT`
to check the solver's panel refinement parameter (`-m`) separately. The
[`Palace` workflows](calibration/sky130A/nominal/magic-compatible/overlap/README.md#experiment)
also vary exterior padding independently of physical stack margin.

An initial triangle area sweep needs increasing **input** panel counts. An adaptive
mesh sweep holds the solver input files fixed and needs increasing **final** panel
counts. The report records both counts. A study without an adaptive mesh sweep
provides no direct evidence of stabilization with respect to `-m`.

Each series needs at least three distinct levels ending at the reference. The two final entry-wise
changes must meet the declared absolute and relative budget. Physical matrix diagnostics and
signed refinement changes are recorded separately in `qualification/qualification.pb.json`.
The command returns a diagnostic error for incomplete or rejected cases after writing the report.
Review the report alongside the original study and saved collections before fitting coefficients.
Qualification can combine runs from before and after a parasitic coefficient update
when the process stack, physical scene and requested measurement agree. Job count and
time limit may differ. Use the same thread count and numerical controls except for
the control named by the refinement axis.
Regenerate reports from the saved collections when upgrading the qualification method.

### Fitting finite-length coupling

`kpex calibrate fit-length --study study.pb.json --qualification qualification/qualification.pb.json
--residual-budget-f 1e-17 --out-dir length-fit` writes `length-fit/fit-length.pb.json`.
Each wire or plate series varies only length and needs at least three training lengths
and one distinct held-out length. Use stabilized cases with the same reference solver
settings. The residual budget applies to the reference fit and to the refits at the
two recent refinement settings shared by all cases on each axis. Each refit uses its
own training and held-out solver data. A missing setting or an unusable refit is
reported as insufficient evidence for accepting the fit.

Series identity compares widths and gaps exactly in micrometers, independently of the
preparation grid. The report retains the union of bound targets without splitting otherwise
identical geometry; conflicting definitions with the same target ID reject that series.
Domain margins in both fit reports are expressed in micrometers, including the reference
setting and the two earlier settings used to check solver sensitivity.

The report includes every series and its case IDs. A series without a fit has a rejection
diagnostic and absent fitted parameters. A calculated fit also records
`validation_extends_training_range`: `true` identifies an extrapolation check, while
`false` means every held-out length lies inside the training range. The field is absent
when no fit was calculated. A held-out length must differ from every training length.

Training observations have equal weight in the least-squares fit. The residual budget
bounds each capacitance residual; it is not a statistical uncertainty or an observation
weight. The command exits with status 1 if any series is rejected, and 2 if the command
cannot read or verify the input evidence.

### Fitting an overlap coefficient

Use aligned rectangular parallel plates that share one typed overlap target, technology and
reference solver settings. Vary width and length in at least four training rectangles so
overlap area and perimeter change independently. Reserve one or more distinct rectangles
for validation. A rotated copy of a training rectangle cannot serve as a holdout.

```sh
kpex calibrate fit-overlap \
  --study study.pb.json \
  --qualification qualification/qualification.pb.json \
  --residual-budget-f 2e-17 \
  --out-dir overlap-fit
```

The fit uses the directed Maxwell coupling from the qualified measurement. It separates the
area term, the perimeter term and a signed constant offset for each observed rectangle.
The offset does not isolate a contribution from its corners. The report contains the training and holdout residuals, the shared refinement
settings and the resulting shifts in the area coefficient and validation errors.
The overlap fit uses the same residual budget check as the length fit. Passing this
check establishes agreement across the tested settings. Review
`overlap-fit/fit-overlap.pb.json` alongside the original qualification before adopting the
area coefficient into any technology table.

The report includes the technology of every case. A fit that the evidence cannot support,
for example because a case is not stabilized or the rectangles cannot separate the three
terms, has a rejection diagnostic and absent fitted coefficients. The command exits with
status 1 if the fit is rejected, and 2 if the command cannot read or verify the input evidence.

### Result file

Each run of `kpex extract` and `kpex pex25d` writes `kpex_result.json` into its run directory,
and with `--out-result PATH` also to that path, so that scripts need neither the naming of the
run directory nor the log. JSON in UTF-8, with absolute paths.

It is written:
- to `--out-result` once the command line is parsed, into the run directory once the arguments are
  checked. The missing directories at the end of `--out-result` are created, but none that its path
  leaves again with `..`. A path that can't be written fails the run with exit code 2, also one that
  names a directory, e.g. with a separator or `.` at its end, or with `..` after a name that the OS
  finds no directory for, e.g. a file, a symbolic link to nothing or a missing directory
- with `--from-result` or a destination under `--out-dir`, only once the arguments identify the
  files of the run. The same delay applies if `--out-dir` contains a directory or link, or cannot
  be listed, or if the run uses a separate LVS cache. An individual file in an earlier run can
  link to the destination or a parent outside `--out-dir`, so the check also precedes creation of
  any missing directories. If validation fails before deciding whether the destination is
  safe, kpex checks earlier runs, including linked run directories, and the active LVS cache
  for links so it can still record the failure outside `--out-dir`. If it cannot rule out a
  collision, kpex reports that `--out-result` was not updated and may contain an earlier result
- at the start of each stage, so that a run killed by the OS (e.g. for its memory) leaves the
  stage it was in, with `exit_code` `null`
- when the run ends, also if it fails. Each copy is written only if its path has passed the checks
- not for `--help`, nor for a command line with an unknown option or an invalid value (exit code 2)

Keys (`format_version` 2, which goes up when a key is removed or changes its meaning, not for new keys):
- `format_version`, `kpex_version`
- `command`: `extract` or `pex25d`, `arguments`: the command line after `kpex`
- `pdk`, `cell`, `run_dir`: `null` until known, `pdk` and `cell` also for a Gerber fabrication job
- `technology_selection`: resolved scenario, catalog byte hash and path, component IDs, structured provenance
  and canonical content hashes, and `physical_stack_matches`; `null` before resolution
- `technology_selection.resolved_technology_sha256`: hash of the selected input technology,
  before runtime overrides such as `--halo`; the effective halo is recorded separately
- `engines`: e.g. `["KPEX/2.5D"]`, as the netlists name them, `mode`: the `--mode` of the 2.5D engine
- `inputs`: `layout`, `lvsdb` and `schematic`, each a path or `null`, `gerber_settings` for a Gerber
  fabrication job and `board_stack` for its `--board-stack` file, and
  `device_capacitance_references` when `--check-device-caps` is requested,
  `pex_result` with `--from-result` and `pex_input` with `--from-pex-input`
- `stage`: the stage the run was in when it ended or was killed: `arguments`, `magic`, `lvs`,
  `fastercap`, `fastcap2`, `field-solver`, `2.5d` or `pex25d`, and `done` after exit code 0
- `exit_code`: `null` until the run ends, so also of a run that is killed or interrupted
- `halo_um`: the sidewall halo of the 2.5D engine (`--halo` or the tech info), `null` without capacitances
- `devices`: the numbers of the devices of the cell that the netlists leave to their models,
  `black_boxed` (with `--blackbox y`, e.g. MIM and MOM caps) and `excluded` (of `--cut`),
  or remove, `white_boxed` (with `--blackbox n`, their capacitances extracted)
- `check_problems`: what `--check` finds in the netlist of the 2.5D engine, also where it only warns,
  plus failed or unevaluable comparisons requested with `--check-device-caps`
- `device_capacitance_checks`: the requested device/terminal-pair comparisons, or `null` without
  `--check-device-caps`, as described below
- `peak_memory`: `process_bytes` and `largest_subprocess_bytes` (`null` on Windows), as logged
- `files`: the outputs, in the order written, each with `kind`, `path` and `engine` (`null` for those
  of the run, e.g. its log), the netlists also with `format` (`spice`, `vacask` or `dspf`), `reduced` and
  `ports`, as the `.SUBCKT` line of the cell has them (`null` for VACASK, which names them differently).
  A byte that isn't UTF-8 is an escape, e.g. `\xb5`, and a port with these characters in its name has
  the backslash doubled, `\\xb5`
  - kinds: `netlist`, `out_netlist` (`--out-netlist`), `netlist_csv`, `capacitance_matrix`, `report`
    (of the 2.5D engine only with `--report-resistances y` or `--report-caps y`), `lvsdb`, `log`,
    `pex25d_file`, `pex25d_scene`, `pex_input` (the prepared input), `pex_result` (the saved electrical
    result), `connectivity_snapshot` and `extraction_geometry`
  - not the intermediate files, e.g. the layout dumps and the solver input
- `warnings`, `errors`: as logged (`--log-level error` leaves out the warnings)
- the keys of what a run didn't get to, e.g. `devices` before LVS, or `halo_um` of MAGIC, are `null`

### Saved electrical results

`kpex extract --fastercap` and the 2.5D engine save their electrical result as a `kpex.result.PEXResult`
before writing any netlist, and their netlists derive from the result as saved (see below and
[`FasterCap`](#running-calibration-and-collecting-numerical-reports)). A result keeps apart:
- native data, as the engine computes it, without correction: the native matrix of a field solver, in
  its index convention and with its derivation, e.g. `SURFACE_CHARGE`, and the resistances and the
  capacitances between nodes of the 2.5D engine
- derived data, named and with the transformations that give it from the native data: the netlist matrix
  of a field solver. A reader recomputes it, and rejects it if it differs
- provenance: the settings and the inputs by SHA256. Both engines record the technology and the layout,
  schematic and LVS database they start from. The 2.5D engine also records its connectivity snapshot,
  a field solver its physical scene, its identity, command and files

The netlists are derived when they are written, not saved. The result keeps the names of the nets and of
the resistor network's nodes. The netlist writer chooses the format and the final spelling of the names.

A resistor network (`kpex.r.RNetwork`) is that of one net. Its parts are the sets of nodes that its resistors
connect, at any resistance, so they don't depend on resistance values, e.g. of a process corner. A network can
have several parts, e.g. of metal that LVS joins only through a tap, a well, a label or the model of an
exclusion block. A pin is no contact: one on a well, or on what the network has no conductor of (e.g. the
substrate), is a part of its own, a node without resistors, which the well or the substrate joins.
Only these join parts, without resistance:
- the ports of one name: the pins of one label, and the exclusion ports of one name, are one netlist node
- the nodes of one device terminal, which are one netlist node
- the substrate joins: of each part with such nodes, one of them goes on the node of the net. No resistance
  is written, as that through the tap, the well or the substrate is unknown. A port of an exclusion block
  whose shapes within the block are on a tap or a well has one too
- a model join: the model of the exclusion block joins its nodes

Within a network, only ports share a name, so that no name joins parts. The netlists name a node that is no
port `<net>.<node name>`, numbered if a net of the circuit, a port or a node of another network has that name
regardless of case, e.g. `A.n3$1`. Nets without a resistor network count too. They put one part on the node of
the net, with the parts that these join to it. Any other part is cut off from its net: the netlists keep its
nodes, its capacitances float, and the netlist checks (`--check`) report it, also a part of nodes without
resistors or capacitances, which the netlists leave out. Ports in parts that nothing joins are separate netlist
nodes, without finite resistance between them.

A native matrix of all conductors has a row and a column for each conductor of the solver input, in the
order of its conductor IDs, which the conductor map follows. Every conductor is retained and excited, the
floating bodies (metal on no net) too. None is grounded: the reference potential is at infinity, and the
row sum of a conductor in charge rows is its capacitance to it. Only calibration measures the grounded
principal submatrix, which leaves out the conductors held at the reference potential.

Saved results refer to nets by name. A `KPEX/2.5D` result refers to devices by the IDs of its
connectivity snapshot and records the snapshot by SHA256. If the snapshot lacks nets or devices of the
result, no netlist is written from it, so a name refers to one net of one extraction. The snapshot's net
IDs would refer to nets independently of their names, but the netlists are written from a result with its
snapshot, and use the names. Referring to both would let them contradict each other. Net names therefore
remain unique within their circuit regardless of case. A field-solver result names the bodies of its
conductors as the scene does.

`read_pex_result` accepts a result that is complete and consistent with its schema, its files and its
derived data. That is no numerical qualification: a successful solver run is not shown to be converged
with respect to its mesh and tolerances. That needs refinement series, see
[Qualifying collected measurements](#qualifying-collected-measurements). Agreement with a field solver does
not establish agreement with silicon measurements either.

`schema_version` 1 is provisional, and revised in place until the contract is declared stable. A reader
rejects another version, and fields its schema lacks rather than ignoring them. A result of an earlier kpex
can therefore fail to read, e.g. a `FasterCap` result without conductor map: extract it again.
Binary protobuf (`.pb`) and protobuf JSON (`.pb.json`) carry the same message.

### Saved result of the `KPEX/2.5D` engine

Before any netlist, the 2.5D engine saves its result as `<cell>_k25d_pex_result.pb`, or with
`--pex-result-format json` as `<cell>_k25d_pex_result.pb.json`. It is a `kpex.result.PEXResult`
with `schema_version` 1, listed as `pex_result`. The netlists of the run are written from the result
as saved. It has:
- the resistor networks of the nets, with their nodes, node locations, device terminals and resistances
  (modes `R` and `RC`)
- the capacitances distributed onto the nodes, in farads, before small capacitances are merged
  (modes `C`, `CC` and `RC`)
- the extraction settings: mode, black-boxing, side halo, scaling to fit the halo, port-label policy,
  dielectric filter and the exclusion options
- what the exclusions removed: the IDs of the devices, the floating nets, the nets only cut cells name
- the IDs of the metal capacitors that white-box mode (`--blackbox n`) removes, as the capacitances have
  them from their plates. The netlists leave these out, and keep the other devices with their models,
  but those that the exclusions removed
- the input provenance in `PEXResult.inputs` (`kpex.result.ExtractionInputProvenance`), including the
  technology selection with its `resolved_technology_sha256`

A result from `--from-pex-input` records the SHA256 of the supplied file in `inputs.pex_input`.
The recorded path is for provenance only. `--from-result` requires the caller to supply that input
again. KPEX checks its exact bytes, technology selection, extraction settings, database unit and
connectivity against the result before writing the netlists. Neither run reads the original design
files or catalog, and neither writes separate connectivity or geometry files.

A layout-based result records the fingerprints of the supplied `--layout`, `--schematic`
and `--lvsdb` files. It also records the connectivity snapshot and extraction geometry as artifacts
beside the result. When the run performed LVS it records the generated database as an artifact,
and the inputs of that LVS run (`kpex.klayout.LVSInputFingerprint`), as the LVS cache compares them:
- the PDK, the KLayout version and the LVS script parameters
- the SHA256 of each file in the directory of the LVS rule deck, the script among them
- the layout, the cell and the schematic that LVS compared it with (`--schematic` or a generated one)

A supplied LVS database has no such record, as KPEX does not know its inputs. Before publishing
the result, the run hashes the deck again and fails if it changed.

A capacitance is between two node references, one per netlist node: a net with the ID of a node
of its resistor network, or a net alone where no node of its network carries the name of the net.
That is a net without network, e.g. in modes `C` and `CC` and for the substrate, or with a network
without nodes or whose nodes are all pins, which is tied to the net.
Of a netlist node that several network nodes form, e.g. the ports of a device terminal,
it names the lowest node ID. Writing the netlists rejects any other reference.

The netlist node names, label ties, ports, the merge of small capacitances, `--coupling`, `--reduce`
and the netlist formats derive from the result when the netlist is written. A fix of a netlist writer
thus applies to saved results too. The extraction computes capacitances in femtofarads: read back,
a saved capacitance differs from them by at most one unit in the last place.
A rerun removes the result of an earlier run in either encoding, and its `KLayout` report.

Two extractions of the same inputs save the same connectivity snapshot, extraction geometry and result,
with the same node IDs, also in processes with other hash seeds. In the same encoding, the result is the
same byte for byte if it records the same input provenance, paths and digests included, as of the same
`--lvsdb` file. LVS of `--layout` can write its schematic into another output directory, and its database
with the layers in another order.

For `R` and `RC`, the result supplies the diagnostic markers of its resistor networks without
loading `KLayout`: a category of each net, with the markers of its nodes and resistors
(`kpex.result.DiagnosticCategory`, coordinates in database units).
A node marker is a box: a point location extends five database units in each direction, up to the
ends of the native coordinates, a box location keeps its bounds. A resistor marker is a path five
database units wide between the box centers of its nodes, resolved by node ID within each network
and rounded down to the database unit, as `KLayout` rounds them. Labels below 1 mΩ use milliohms
rounded to six decimal places.
Other labels use ohms rounded to three decimal places. This display rounding leaves the stored
resistance unchanged. The `KLayout` report adapter (`kpex.klayout.diagnostic_markers`) renders each
marker as a category of its title, with an item of each shape: boxes and paths as their outlines,
polygons with their holes and edges with their direction. Writing the report still runs only during extraction,
with `--report-resistances y`. The marker of a node or resistor takes about 2 kB in memory.

With `--report-caps y`, the capacitance extractors add a marker of each contribution without `KLayout`:
of each overlap, sidewall and fringe, in categories by their layers and nets, numbered in the order the
extractors find them. A polygon keeps its points and holes as they are. Only the two polygons of an
overlap have their nets. Together with `--log-level debug`, the neighborhood of each edge, as the sidewall
and fringe extraction finds it, adds its markers too. The adapter renders them after the extraction.
Unlike the markers of the resistor networks, the result does not keep them.

In modes `R` and `RC`, a report has the request of the resistance extraction in either case. Without
`--report-resistances y` and `--report-caps y`, `kpex` neither makes markers nor writes a report.

`kpex extract --2.5D --from-result PATH` writes the netlists of a result again (see the README).
For a layout-based result it checks the following before reading the layout.
- the SHA256 of the resolved technology
- each extraction setting, by its option
- the SHA256 of `--lvsdb`, `--layout` and `--schematic`, and that the run has the same inputs as the result
- the cell, once the inputs name it

It writes the netlists from the result's connectivity snapshot, without reading or preparing the LVS
database. It checks the SHA256 of the extraction geometry, and reads it only for the cut cells of
`--cut`, which needs it on the grid of the result. A result without extraction geometry is accepted
without cut cells. A result is inconsistent with its snapshot if the snapshot is of another cell or
substrate net, or lacks a net of its resistor networks or capacitances, a device or device terminal
of its nodes, or a device that the exclusions removed. It is inconsistent with the device models of
the technology if it white-boxes a device that is no metal capacitor, or in white-box mode keeps a
metal capacitor that the exclusions did not remove. Its netlists leave out the devices that it
removes, which must be those of its cut cells, each once. Like an extraction, the run finds them in
the layout, at the device terminals of the extraction geometry. Otherwise it writes no netlist.
It skips the layer dumps, the exclusions, the extraction and the report, and keeps the result.

`read_pex_result` rejects a result of the 2.5D engine:
- with an unknown mode, port-label policy or exclusion marker mode
- with a side halo or location unit that is not finite and > 0
- whose content does not match its mode: networks in mode `C` or `CC`, capacitances in mode `R`,
  or none in the other modes
- with two networks of a net, a node ID twice in a network, a resistor or join on a node its network
  lacks, or a resistance that is not finite and ≥ 0
- with two nodes of the same name in a network that are no ports, a model join of fewer than 2 nodes,
  or a node twice in the substrate joins or the model joins of a network
- with a capacitance on a node that the network of its net lacks, between a node and itself,
  twice between the same nodes, or not finite and ≥ 0
- with white-boxed devices in black-box mode, a white-boxed device twice, or one that the exclusions removed
- with missing or mixed input sources, or a missing or invalid SHA256 for the technology or any supplied file
- with LVS inputs that are incomplete, lack the SHA256 of their script, or are of a supplied LVS database
  or of another layout than the result's
- without the connectivity snapshot of a layout-based result
- whose connectivity snapshot, extraction geometry or LVS database artifact is missing, a symlink,
  outside the result's directory or changed

### Extraction connectivity

Before extracting from a layout or LVS database, the 2.5D engine saves the circuit as
`<cell>_k25d_pex_connectivity.pb`, or `.pb.json` with `--pex-result-format json`, a
`kpex.connectivity.ExtractionConnectivity` with `schema_version` 3, listed as `connectivity_snapshot`.
It is the LVS netlist as prepared for the extraction: nets named uniquely, after labels and the
schematic, and the pins of the port labels. Its netlists derive from it, also with `--from-result`.
It has, independent of KLayout's objects:
- the device classes: their names, as the device model mappings name them, their terminals and
  parameter definitions, and their type, which fixes the meaning of the leading terminals
  (e.g. the interchangeable source and drain of a MOSFET), whatever an LVS rule deck names them
- the circuits: their nets, ports in order, devices with the net of each terminal and the value of each
  parameter, and subcircuit instances with the net of each port
- the schematic names of the nets and devices of the top circuit that correspond unambiguously,
  also of nets that keep another name (e.g. of a label), which give their ports their places
  (see [Top-level port order](#top-level-port-order))
- the texts of the labels on each net of the top circuit, also of subcells (e.g. P and Q on a net P,Q),
  which tell the exclusions the nets that only labels of cut cells name
- the port labels of each net of the top circuit with several: the labels on pin shapes of the top cell
  that the net is named after (e.g. A and B of a net A,B), each a port of its own in every mode,
  tied to the net where it has no resistor network (e.g. in `--mode C` and `CC`)
- the ports of the schematic's circuit of the top circuit, in its order, which the ports of the
  netlists follow (see [Top-level port order](#top-level-port-order))
- the substrate net: a net of the top circuit, or a name the netlist lacks, which the RC netlist
  creates where a capacitance needs it

Objects are referred to by IDs, which saved results use for devices. Any positive IDs are valid,
in any order and with gaps, if unique: device classes and circuits within the snapshot, nets, ports,
devices and subcircuit instances within their circuit. The netlists and their messages keep the
snapshot's IDs and names: a device or subcircuit instance without name is named after its ID, e.g. `$3`.
They list the devices and subcircuit instances of each circuit in the order of their IDs.
Net names are unique within their circuit regardless of case, as SPICE reads them; saved results refer
to nets by name.
It has neither geometry, which the extraction geometry has, nor technology data.

`kpex.common.connectivity_snapshot.read_connectivity_snapshot`, which needs no KLayout, rejects:
- another schema version, or a file that is not a valid message of its encoding. A snapshot of
  an earlier version is to be regenerated from the original inputs, as version 1 had no schematic
  port order, and version 2 no port labels
- an ID that is 0 or not unique, or a reference to a device class, net or circuit that the snapshot lacks
- a device class without name, of an unspecified type, with fewer terminals than its type fixes,
  or with names of terminals or parameters that are empty or not unique
- a device whose terminal nets or parameter values do not match its class in number,
  or a parameter that is not finite
- a subcircuit instance whose port nets do not match its circuit in number, or a circuit that
  instantiates itself, also through others
- net names that are not unique regardless of case, or a missing or ambiguous substrate net
- labels of a net that are not each once in code point order, or labels of a net of another circuit
  than the top circuit
- port labels of a net that are not each once in code point order, that are one label, or that are
  not among the labels of the net
- a schematic port without name, or schematic port names that are not unique regardless of case

The extraction rejects a snapshot that its reader would reject, and writes none.

### Prepared extraction input

`kpex extract --2.5D` with `--out-pex-input PATH` saves one `kpex.request.PEXInput` with
`schema_version` 2 before calculating capacitances. With `--prepare-only` the run stops after
writing this input. The run metadata still lists it as `pex_input`. The suffix selects binary
protobuf (`.pb`) or protobuf JSON (`.pb.json`), independently of `--pex-result-format`.
The reader and writer accept files up to and including 256 MiB in either encoding.

A prepared input contains `ExtractionConnectivity`, `ExtractionGeometry`, the resolved
`Technology`, its `TechnologySelectionRecord` and the effective `RCX25ExtractionSettings`.
Prepared from a layout with black-box device modeling, it also contains `DeviceLayerShapes`:
the merged shapes of the layout on the tech-info device layers of its metal capacitor classes.
The device capacitance checks take the recognition markers from them, as the geometry has only
the layers of LVS.
If the settings leave anything out of the extraction, it also contains `ExtractionExclusions`:
the blocks of the exclusion markers and cut cells, and the devices of the cut cells, as prepared
from the layout, whose cells tell them. The extraction finds again what the connectivity and
geometry tell: the nets that `--exclude-net` matches, and the nets within the blocks that nothing
connects to the netlist.
For `--mode R` and `RC`, it also contains the `RExtractionRequest` of the resistance extraction,
as prepared from the LVS database: its conductors and vias, pins, devices and nets, with the names of
the nets in LVS. The nets come without their shapes, which the geometry has, and without their device
terminals, which the devices of the request have. An input with a second copy of either is rejected.
Before extracting, the replay checks that the request agrees with the geometry and technology:
its layers, its nets, the regions of the device terminals (see [physical inputs](#physical-inputs)) and
the pins, all within the layout bounds of the geometry, each shape with the coordinates of its kind,
a box or a polygon. Then `restored_r_extraction_request` adds the shapes and the device terminals of
the nets, in the order in which a preparation has them, so that the resistances are the same.
The geometry records no pins or labels, so the replay checks only the layers and bounds of the pins.
The selection records the corner and dataset identities. The resolved technology keeps its
original side halo. The engine applies the halo in the settings after validation. The layout,
schematic, LVS database and catalog paths record provenance only, as do the inputs of the LVS run
that wrote the database, if KPEX ran it (see the saved result above). Reading the input never opens them.
The input carries the bytes of the schematic, so the extraction compares the schematic with its netlist
as one with `--schematic` does.

`kpex.common.pex_input.read_pex_input` checks the message and the relationships between its parts.

- Another `schema_version` than 2 is rejected before the digest, with a request to prepare the input again
- Geometry names the SHA256 of the deterministic binary encoding of the embedded connectivity,
  including when the file uses protobuf JSON
- The resolved technology must match its recorded digest and the selected resistance,
  capacitance and process stack digests
- `content_sha256` is the SHA256 of the other set fields, in the order of their numbers. Each is the field
  number and the length of its payload, as 8-byte big-endian integers, then the payload: the `message_sha256`
  (canonical protobuf JSON) of the parts that can have maps (the technology, its selection and the LVS
  inputs), the deterministic binary encoding of the other messages, the bytes of `schematic_netlist`, or the
  UTF-8 text of a string or decimal number. Reformatting JSON, reordering map entries or reading with another
  protobuf runtime leaves this digest unchanged
- A supplied file SHA256 covers the exact bytes parsed, including JSON whitespace
- The bytes of the schematic are saved if and only if its fingerprint is, which has their SHA256
- Recorded LVS inputs need the LVS database and the layout of their run, and the SHA256 of their
  deck's script among those of the deck
- The side halo must be finite and > 0, and keep the edge search and the substrate around the
  layout bounds within `KLayout`'s coordinates and the largest extent of its boolean operations,
  2³¹ − 1 database units (#959)

The checks detect changed data and inconsistent inputs. They do not authenticate the producer.
The binary digests cover only messages without maps. Protobuf doesn't guarantee identical bytes across
implementations or schema changes: its runtimes write the entries of a map in different orders, even
deterministically (#1079).

### Extraction geometry

After the snapshot, the 2.5D engine saves the shapes of its circuit, a `kpex.layout.ExtractionGeometry`
with `schema_version` 1, listed as `extraction_geometry`. With `--pex-result-format pb`, it is the indexed
extraction geometry `<cell>_k25d_pex_geometry.pbi` (see below), which has no size limit. With `pb.json`,
it is the message in protobuf JSON, `<cell>_k25d_pex_geometry.pb.json`. It names the SHA256 of the snapshot,
whose IDs it refers to.
With a binary result, the run saves the snapshot and the geometry as it exports them, before the exclusions.
The exporter takes the shapes from the LVS database as KLayout polygons, and makes and writes the messages
of a layer at a time. The exclusions, the device capacitance checks and the capacitance engine then take
the shapes from the saved file as they convert them, so that the run never holds the messages of the whole
geometry (#995).
A JSON result, a PEX input and a replay keep the geometry in memory, as one message.
The capacitance engine takes the validated geometry, its connectivity snapshot and the resolved technology.
The geometry is a source of shapes (`kpex.common.extraction_geometry.ExtractionGeometrySource`): a message
in memory, or the reader of an indexed extraction geometry. The engine converts the net shapes of an LVS layer
when it first needs that layer, and the terminal regions of the layers that it selects.
The snapshot identifies the cell, substrate net and terminal pairs whose coupling belongs to a capacitor
model. Computing capacitances from these inputs still needs KLayout regions.
Only modes `R` and `RC` need a resistance extractor for the network and its node locations.

The live and saved calculations check the resolved technology digest before applying the effective
`--halo` from the settings. Low-level callers of `RCX25Extractor` supply the matching catalog selection
and apply the halo themselves. Empty geometry and layers filtered out by device models can legitimately
yield no capacitances.

Only callers that prepare the inputs together in memory, such as calibration, can pass
`recorded_technology=None` to `RCX25Extractor`. They must ensure that the technology matches the
LVS layers and device models.

The CLI prepares these inputs from the LVS database. It also uses the database for resistance extraction,
exclusions and device capacitance checks. `--from-result` re-emits netlists without computing capacitances.

It has, flat, with integer coordinates in database units:
- the database unit, and the layout bounds, which the substrate below the layout covers
- the device modeling: with `--blackbox`, the shapes within the devices, and the layers of device
  resistors and capacitors, are left out, as the device models have their parasitics
- for each LVS layer with shapes, by its name in the LVS rule deck: the polygons of each net of the
  top circuit, whose union is the net's area
- for each device terminal on a net: its polygons on each LVS layer

For a selected device terminal, the capacitance engine groups its polygons into physical contacts
on each LVS layer of the top circuit. Overlap or a shared edge connects pieces. A shared point alone
keeps them separate. The channel mask uses the original pieces so an intermediate union cannot
round diagonal intersections. These groups keep the device, terminal position and net of the snapshot.
They have no persistent contact ID and imply no connection across layers.

Each ring is simple, and each hole lies strictly inside its outer ring, touching no other ring, unlike the
cutlines to holes that layouts have. The exporter merges each polygon to that form on its own, which keeps
how the frontend divides the area of a net. Where a hole touches another ring at a point, it divides the
polygon further by its own points, so that the parts have exactly its area: it cuts off the triangles of
the point and the points it sees within an angle of the polygon there, of which one is less than a half
turn. It does the same at a point on the line through its neighbors, which KLayout leaves out of the
polygons of its operations, where a gap narrower than a grid unit between the parts could then fill. As
KLayout's merge leaves out such points too, it first divides the edges of a polygon at the points of the
polygon, and of the other polygons that its merge gives, that lie within them.

The geometry has no technology data: which LVS layers the extraction takes, how those of one drawing
layer combine and whether they mark the plates of capacitor devices, the technology decides as the
extraction reads them.

`kpex.common.extraction_geometry.read_extraction_geometry`, which needs no KLayout, rejects:
- another schema version, or a file that is not a valid message of its encoding
- the geometry of another snapshot
- a database unit that is not finite and > 0, missing or inverted layout bounds, or an unspecified
  device modeling
- a layer ID that is 0 or not unique, or an LVS layer name that is empty or not unique
- a reference to a net, device, device terminal or layer that the snapshot or the geometry lacks
- a region of an unconnected device terminal
- the shapes of a net, or the region of a device terminal, twice on one layer
- a ring of fewer than 3 points, or one that passes a point twice

It checks polygons only as far as takes time linear in their points: not whether edges cross.
The extraction reads them into KLayout with their points as they are, and rejects coordinates beyond
the 32 bits of KLayout.
The extraction rejects a geometry that its reader would reject, and writes none.

### Indexed files

An indexed file (`.pbi`) holds independently serialized protobuf messages: a header, data records and
an index, framed as `protos/kpex/result/indexed_file.proto` describes. Each message stays below the 2 GiB
limit of protobuf, the file has no limit. The index has each record's 64-bit offset, length and SHA256,
and its index entry, by which a reader (`kpex.common.indexed_file`) selects records without reading
the others. The file names the full types of its header, its records and their index entries, as the
kind of the file defines them.

The reader checks, when it opens the file:
- the signature and format version of the preamble, the closing signature, the trailer, and the SHA256
  of the types, the header and the index
- the types, so that it rejects a file of another kind
- records that don't overlap between the header and the index, and lengths within the limit of protobuf

When it reads a record, it checks its SHA256. Reads don't depend on each other, so that threads can share
a reader. What the messages contain, the kind of file checks.

### Indexed extraction geometry

An indexed extraction geometry is an extraction geometry as an indexed file, whose header, records and
index entries `protos/kpex/layout/indexed_extraction_geometry.proto` describes. A reader
(`kpex.common.indexed_extraction_geometry`, without KLayout) takes the shapes of some nets, LVS layers or
an area without reading the chunks that the index rules out. A 2.5D run with a binary result saves its
extraction geometry in this form.

The writer (`write_indexed_extraction_geometry_layers`) takes the header, then the shapes of a layer at
a time, in any order of the layers. It checks them as it writes them, as `read_extraction_geometry` checks
a geometry, and rejects fields unknown to the schema, which the reader would reject. A violation leaves
no file, and an earlier file is replaced only once the whole geometry is written.

- The header is the `ExtractionGeometry` without its shapes: its metadata, and the IDs and names of its layers
- A chunk, the record, has shapes of one layer: polygons of some nets, and whole terminal regions.
  The polygons of a net on a layer may continue in other chunks, each polygon whole. So the contacts of
  a terminal (see above) are grouped from one chunk
- The writer fills a chunk up to 64 KiB with nets along a Z-order curve, so that a chunk covers a compact
  area. The polygons of a net that continues in the next chunk follow the curve too. A larger polygon or
  terminal region gets a chunk of its own
- The index entry of a chunk has its layer, the bounds of its polygons, and its nets and terminals

A selection names nets, layers and a window in database units, each optional. It reads the net shapes of
the nets on the layers whose polygons have bounds that touch the window, and the terminal regions on the
layers whose terminal connects to one of the nets and whose bounds touch the window, each whole. Read whole,
the file gives the same geometry, apart from the order of the polygons of a net on a layer and the order
of the terminal regions.

Besides the checks of an indexed file, the reader checks, when it opens the file:
- the header, as `read_extraction_geometry` checks a geometry, without shapes
- the index entries: layers of the header, nets and connected device terminals of the snapshot,
  and each terminal region in one chunk only

When it reads a chunk, it checks that its layer, nets, terminals and bounds are those of its index entry,
and its polygons.

`python -m examples.indexed_geometry.dump_geometry GEOMETRY --connectivity SNAPSHOT` lists the layers and nets
of a file with `--list`, or prints a selection (`--net`, `--layer`, `--window`), or all shapes, as protobuf text.

### Analytical capacitance and shielding

The analytical engine divides into geometry operations and models. The geometry operations
run on the regions of the conductor layers in batches. Sweeps in plain Python find the overlap
patches and the neighbors of the edges. Only for sloping shapes, `KLayout` finds them in its
neighborhood visitors, which live for one pass over a layer. The models compute the capacitances
from the numbers that the operations hand over, and place them on the nodes of the resistor
networks, without `KLayout`.

| Batch | Geometry operation | Handed to the models |
|---|---|---|
| Overlap patches | Each polygon with the polygons of the layers above it that it sees | Area of each patch in DBU², and its polygons |
| Neighboring edges | Each directed edge with the polygons within the halo, in the frame of the edge | Sidewall: length, and distance at both ends of the nearest edge on the layer. Fringe: width, near and far distances of each visible part of a receiver |
| Shielding | Intervals between full-width rectangular shields, otherwise polygon subtraction of the polygons between | Visible strips and trapezoids of the receivers |
| Exclusion clipping | Boolean operations of the capacitance geometry with the blocks and the pieces of nets | Kept parts with their areas or edge intervals, and their pieces of nets |
| Placement on resistor nodes | None | Capacitance geometry and node locations |

#### Overlap patches

Where plates overlap, each one shields the plates below it from those above it, whatever
its net. For example, three plates 4 µm wide in Y:
`A` on `metal1` from 0 to 10 µm in X, `S` on `metal2` from 4 to 7 µm and `B` on `metal3`
from 4 to 14 µm.

```
x (µm)      0         4         7         10        14
metal3  B             ├─────────────────────────────┤
metal2  S             ├─────────┤
metal1  A   ├─────────────────────────────┤
```

| Patch | Bottom | Top | X | Area |
|---|---|---|---|---|
| `A`–substrate | substrate | `A` | 0–10 µm | 40 µm² |
| `B`–substrate | substrate | `B` | 10–14 µm | 16 µm² |
| `S`–`A` | `A` | `S` | 4–7 µm | 12 µm² |
| `B`–`A` | `A` | `B` | 7–10 µm | 12 µm² |
| `B`–`S` | `S` | `B` | 4–7 µm | 12 µm² |

Each patch gets the overlap coefficient of its two layers. `A` hides `S` from the substrate
entirely. `S` hides `A` from `B` between 4 and 7 µm, also if it were on the net of `A` or `B`.

So at each point, a plate couples only with the next one above it. The sweep cuts the
rectangles of all layers into parts of the layout with few of them, and finds the plates on
top of each other along X and Y in each part. All coordinates and areas are integers, so
neither the parts nor their order change a result.

`KLayout`'s visitor subtracts the shields from each pair of polygons instead. It finds the
patches on layers that have sloping shapes or are covered by some, as the points where their
edges cross others round to the grid. The sweep takes the other layers.

In `RC` mode, cutting the overlaps at the resistor nodes takes most of their time. One process
finds the overlaps of the sweep, and several cut them, `--jobs` at most, with at least 65,536
rectangles for each. A process gets 8192 rectangles at a time, all of a pair of plates together.
`kpex` adds the results in the order of the pairs, so that the sums have the same bits for any
number of processes. One process does it all in the cases named below for the edges.

#### Neighboring edges and fringe

Each directed edge has a frame of its own. The edge runs along positive X and the distance
outwards increases along Y. A grid of cells gives the rectangles near the edge, and a sweep
along the edge divides it into intervals. Beside each one, the strips of the neighbors have
the same near and far distances all along.

From the edge outwards, each layer leaves gaps between its strips, below the edge and above it
separately. The next layer is visible in the gaps of all layers before it, in integer database
units. The nearest shape on the layer of the edge ends them.

A layout with more than 2048 edges is swept in parts. The edges are halved by their place until
each part has at most that many, and get the shapes within their reach, also those of other parts.
What `kpex` looks up for each pair of nets is dropped with the part, as it would take gigabytes
for all nets of a large layout.

The parts run in several processes, `--jobs` at most, with at least 2048 edges for each:

- A process that is free gets the next part, and sends back the contributions of its edges, in `RC`
  mode with their split onto the resistor nodes. For that, each process has all resistor nodes
- To split the intervals of an edge onto the nodes, a process searches the nodes along a stretch of 1000 database
  units once, and keeps them for the other intervals on the same line. Only an interval with a border between two
  nodes, or on more than one stretch, needs a search of its own
- For `gcd` of `sky130A`, with a million edges, a process needs 130 MB in `CC` mode and 500 MB in
  `RC` mode. For `counter_top` of `ihp-sg13g2`, with 59,000 edges, it needs 50 MB and 70 MB
- `kpex` adds the parts in their order. A single process takes the same parts in the same order, so
  each sum has the same terms in the same order and the same bits for any number of processes
- The processes start anew on all platforms (`spawn`) and import neither `KLayout` nor the CLI
- Exclusions and the checks of device capacitances have regions of `KLayout`, which no other process
  can get, and a report with `--report-caps y` lists each contribution. With any of these, one process does it all

`KLayout`'s visitor finds the neighbors of a layer with sloping shapes, and of one with sloping
shapes of other layers within the halo. Partial-width shields, holes and diagonal boundaries
use polygon subtraction in `KLayout`.

For example, at 1 nm per database unit, a 4 µm edge sees a receiver from 0 to
8,001 units. A full-width shield from 1,000 to 3,000 units and an 8 µm halo leave
two strips. The fringe integral uses their unrounded near and far distances in µm.

```
y (DBU)
8001 ┤                        receiver, one unit beyond the halo
8000 ┤ · · · · · · · · · · ·  halo, where the fringe integral stops
     │ ░░░░░░░░░░░░░░░░░░░░░  visible strip
3000 ┤ █████████████████████  full-width shield
1000 ┤ ░░░░░░░░░░░░░░░░░░░░░  visible strip
   0 ┼────────────────────→   edge from 0 to 4000 along X, its plate below
```

| Visible strip along Y | Length along X | Receiver midline for `RC` placement |
|---|---|---|
| 0–1 µm | 4 µm | 0.5 µm |
| 3–8 µm | 4 µm | 5.5 µm |

The search reports the polygons within the halo, clipped one unit beyond it, so that a neighbor
at the halo itself appears. The halo is the decimal as written: 0.7 µm are 700 units of 1 nm.

Rectangles use the same integral as trapezoids with constant near and far distances.
The 0.0001 fF cutoff applies to each visible strip or remaining polygon. Reports and `RC`
placement get the parts in the original direction and position. Which shapes couple, by their
nets, layers and devices, is the same for the sweep and the visitor.

#### Data handed to the models

- Coordinates: integers in database units, in layout coordinates. The models compute in µm and fF
- Orientation: an edge runs with the metal of its plate on its right. The facing segment of
  a receiver runs in the same direction. Polygons keep their holes, unmerged, with their points
  in the order of `KLayout`'s operations: hulls clockwise, holes counterclockwise
- Identity: each polygon carries the name of its net. Pieces of nets at exclusion markers
  carry names of their own. The substrate carries the net of its well or the substrate net
- Ownership: the extraction results own the capacitances. The exclusion clipping returns
  new parts and leaves the geometry it receives unchanged
- Provenance: a capacitance keeps only the geometry that placement and clipping need, the
  polygons of a patch or the two segments of an edge capacitance, and only in `RC` mode or
  with exclusion markers. Reports receive the source polygons, receivers and lateral shields
  in `KLayout`'s types

#### Numerical conventions

Another geometry implementation has to match these conventions, or show its differences
on the fixtures and invariant tests:

- The frame of a slanted edge rounds the vertices of its neighbors to the grid, so a
  reflection or a different decomposition of the neighbors can move their boundaries
  by half a database unit. The relative change depends on the geometry and grows as
  the visible area shrinks. On the layouts of the invariant tests, it reached about
  4·10⁻⁴, while translations and quarter turns kept the capacitances to 10⁻¹⁴ relative
- The search clips the neighbors one database unit beyond the halo. The fringe and sidewall
  integrals stop at the halo, also within a slanted neighbor (#929)
- The areas of an overlap and its clipped parts are `KLayout`'s integer areas, which
  drop the half grid units of diagonal polygons
- The end points of a clipped part of a segment round to the nearest grid point, half
  a grid step to the even one
- The Voronoi split by the nodes takes each polygon of an area by itself, relative to the
  center of its bounding box, rounded down to the grid
- The bisectors with the other nodes cut the part of a node nearest first, equally distant nodes in the
  order of their coordinates, as the order of the cuts changes the rounding of the areas
- The capacitances of each kind add up separately, in a fixed order, as it changes the rounding of their sums (#500)
- A small capacitance merges into the largest one on both of its nodes. Those within 10⁻⁶ of the largest count as
  equal to it, and the first of them by name is taken, so that rounding doesn't move small capacitances between
  symmetric nodes (#1032)

`tests/common/capacitance_comparison.py` compares two implementations on the same inputs,
including the geometry of each contribution. The inputs are random layouts and those that
`kpex` prepares from the committed LVS databases, with its options.

#### Requirements for a native geometry implementation

- The batches above, with the same neighborhoods: upwards from each polygon for overlaps,
  and within the halo plus one database unit on all layers, including the other edges of
  the same polygon, for edges
- The net name of each polygon, and the layers in stack order
- The integrals of the models, rather than formulas of its own
- One pass over the native geometry per batch. Neither its neighborhoods nor its geometry
  may outlive the pass, except the geometry kept with the capacitances (#526)
- Memory bounded by the neighborhood of one polygon or edge, plus the kept capacitances

### Top-level port order

The `KPEX/2.5D` interface follows a defined order, as an instance connects it by position.
With `--schematic`, the ports follow the selected schematic's `.SUBCKT` declaration:

- A port takes the place of the schematic port that corresponds unambiguously to its net, whatever
  the port is named (e.g. a label `sub!` in the top cell on the net of the schematic port `substrate`).
  A net that corresponds to a schematic net that is no port gives its port no place
- A port of a net without such correspondence, and each port of a net of several (e.g. `A` and `B` of
  the net `A,B`), takes the place of the schematic port of its name, unless that schematic port
  corresponds to another net
- Ports without place follow afterward, sorted by name
- Without a readable, unambiguous schematic, all extracted ports are sorted by name

The correspondence is that of the comparison of the LVS netlist with the schematic, which also gives
nets without a label their schematic names. It anchors the layout pins at the schematic ports of their
names, so labels swapped between two nets fail it, and the ports take the places of their names.

KPEX warns where the order differs from the declaration before its last port. A schematic port that
no port takes the place of shifts the ports after it, and so does a port without place in its position.
The warning names that schematic port, the schematic ports without port and the ports without place.
Ports that the declaration lacks, after its ports, shift none and get no warning (e.g. a substrate
that the schematic leaves global).

Schematic selection uses the circuit named by the layout cell, ignoring case, or the sole
subcircuit that no element calls. Ambiguous selection emits a warning and the existing
schematic checks still report the problem. Names match ignoring case. Sorting compares
case-insensitive names first, then exact spelling as a tie-breaker. The connectivity snapshot
records the ports of the selected declaration and, as `Circuit.Net.schematic_name`, the schematic
net of each net of the top circuit, so `--from-result` and `--from-pex-input` keep the order
without reading the schematic or comparing it again.

Ordering preserves port membership, spelling and electrical connections. A port of several
labels (e.g. `P|Q` of a pin label and a label without pin shape) without correspondence occupies
the earliest schematic position of its names. Missing schematic pins remain
check problems rather than becoming disconnected ports. Added substrate and exclusion ports
participate in the same ordering rule.

Expanded, reduced and converted VACASK netlists retain this order. The result JSON records
the actual SPICE interface. This replaces the order inherited from KLayout, so positional
calls to earlier netlists need to be regenerated from the new `.SUBCKT` interface.

### Resistance extraction

#### Physical inputs

For modes `R` and `RC`, the selected LVS layer names grouped by GDS layer and datatype, together with the
resolved technology, determine the conductor sheets and the cuts that join them. Sheet resistance is in
Ω per square. Each contact or via specifies its lower and upper conductor and the resistance of one cut
times its area in Ω·µm². An ideal implant endpoint has exactly zero resistance.

The resistance extraction request (`kpex.request.RExtractionRequest`) carries these properties as
`RExtractionLayers`: one conductor or via per layer ID, standing for all LVS layers of its GDS pair,
which must therefore resolve to the same properties. A conductor is a wire, a well, an implant or the
substrate. The request names no extraction algorithm. Extraction rejects unknown kinds, repeated layer
IDs or ones from 2²⁴ on, which it uses itself, vias without both conductors and resistances that are
negative or not finite before any net is extracted.

Resolving and checking these properties needs no KLayout bindings. A request prepared from an LVS
database uses the layer indexes of its layout as layer IDs.

The request holds everything the extraction reads of the layout, so it runs without the LVS database:

- The database unit, positive and finite, of all coordinates
- The tap connections of the tech info whose conductor is in the request: where a conductor touches the
  tap layer, LVS joins it to the substrate or a well
- The names of all nets of the circuit, which the pieces of a net split at exclusion markers avoid
- Per net, its name in the LVS netlist where KPEX names it after labels in subcells, which decides
  the labels that name the net
- Per net, its labels that can be ports, and those in subcells that only name the ports of the models
  within exclusion markers
- Per net, its shapes on the conductors, vias and tap layers of the request, which rejects those on other
  layers, e.g. on a well without sheet resistance or on the diffusion of a tap
- Per device terminal on a net, among the devices and again among the device terminals of the net:
  its region on each layer

The region of a device terminal follows from its shapes on each LVS layer, which the extraction
geometry records as well:

- On an LVS layer of the tech info, the region is these shapes, on the layer's GDS pair. With `--blackbox`,
  the layers of device resistors and capacitors are excluded, as the device models have them
- On any other LVS layer, the region is the part of the shapes on the conductor of the net that they
  overlap most, the lowest in the process stack of equal ones. Shapes that only abut the net get the
  strip of one database unit where they abut. Shapes apart from the net get no region

#### Solver contract

The extraction splits each net at exclusion markers and hands its shapes and terminals, in database
units, with the layers to a resistance solver. Pins are point terminals, device terminals and the ports
at the cuts of exclusion markers polygon terminals. The solver returns the nodes it places, each with
its kind, layer, terminal and bounding box, and the finite resistances between them. The extraction
checks that network, with at most one node for each terminal, known by its kind, layer and index. It
joins resistors in parallel as one, and fails where their conductances cancel. Then it names, orders
and joins the nodes, so another solver gives the same result without reimplementing LVS or netlist
assembly. Splitting at exclusion markers uses KLayout's geometry operations, but only the KLayout
solver loads `klayout.pex`.

A resistance can be negative: KLayout's tessellation gives such resistances between some of its nodes.
Each terminal on the shapes of its layer needs a node. The device of a terminal without one would stay
on its net, without the resistance to it, so the extraction reports the net, the layer and the terminal.
A terminal that misses the shapes of its layer has no node, and its device stays on its net.

#### KLayout solver

The KLayout solver translates the layers and its numerical settings to KLayout's `RExtractorTech`.
Branches that KLayout returns with an infinite resistance, as they carry no current, are left out,
while their nodes remain.

By default, `R` and `RC` choose the algorithm separately for each net and conductor layer, of wires,
wells and the substrate alike. They use tessellation for sloping edges, where square counting along an
axis halves a strip at 45° (#889, #992). Separate islands of that net on the layer share the choice. An
explicit `wire_algorithm` or `substrate_algorithm` overrides it.

Square counting takes the current in each convex part of a conductor as parallel to its long axis.
It replaces each terminal and each cut by the center of its bounding box and counts the squares
between the centers (KLayout's `pexSquareCountingRExtractor.h`). Between terminals across the whole
width at both ends of a uniform strip, it therefore counts half of each terminal's length more than
the squares between them. It can project different contacts onto the same cross-section and short them
(#922). Rectilinear wires retain square counting, with the changes below and those of
[Contacts in square counting](#contacts-in-square-counting).

KLayout's convex parts come from a triangulation, which divides the corner square of a right-angle bend
diagonally into two parts of 2 ln 2 ≈ 1.39 squares together (#927). On a conductor without sloping
edges, KPEX divides the polygons into rectangles instead and counts their squares in the same way:

- From each reflex corner, a boundary between rectangles runs across the wire to the nearest edge or
  boundary. Shorter boundaries come first, and a corner with two equally short ones gets both, such as
  the inner corner of a bend of equal widths, which separates the corner square
- A boundary between two reflex corners that closes off a branch at least as deep as the boundary is
  long, such as at a T junction or a comb finger, takes precedence, so that the wire runs straight
  through the junction. At a crossing of wires of equal widths, the longer one runs through, or the
  one whose shorter side is longer
- The rectangles do not depend on the orientation, except at a crossing of wires of equal widths whose
  sides are equally long
- Between two joins of a rectangle, the current crosses each cross-section of the conductor that
  separates them, which can continue through a join beyond the rectangle, and it flows at least as
  easily as through the strip that directly joins them. A rectangle without contacts counts along the
  axis that keeps the squares between its joins within these bounds, e.g. between the sides of a piece
  of a wire wider than long between notches in either side, or of a pad between two wires. Joined on
  three or four sides, a rectangle often has no such axis. It then takes the one whose largest miss is
  smaller, and can count fewer squares between two joins than their cross-sections bound (#993)
- A rectangle without contacts that joins only one other carries no current, nor does a branch of them.
  It does not change the axis of the rectangle it joins
- A right-angle bend counts half of its corner square. In two-dimensional current flow, the corner
  square of a bend between strips of equal width counts 1 − (2/π) ln 2 ≈ 0.559 squares (L. N. Trefethen,
  Analysis and design of polygonal resistors by conformal mapping, ZAMP 35, 1984)
- Square counting also ignores how current spreads at other junctions. It counts 0.13 squares too few
  at a step from one to two widths, and 0.15 too many straight through a T junction, so bends get no
  correction of their own
- At a crossing of wires of equal widths, only the wire that runs through counts the square where they
  cross, 0.29 squares more than in two-dimensional current flow. Across it, the current of the other
  wire spreads over its whole length, up to 0.71 squares too few. The count therefore jumps where a
  change of length makes the other wire run through (#993)
- Centers off the grid stay exact, such as of a cut one database unit wide at the end of a wire, or of a
  comb finger of odd width at the spine. KLayout rounds them by half a unit, in a direction that depends
  on the orientation of the polygon
- The center of the box of a terminal can lie beyond either end of a rectangle, such as of a terminal
  over a whole U at the pads at its ends. The terminal then joins the rectangle at that end. KLayout
  counts the squares to it up to the far end, but none from it before the near end, which shorted it to
  the next contact, so mirroring a layout changed its resistances (#1044)
- KLayout still extracts the vias. The network does not depend on memory addresses, unlike
  KLayout's square counting (#951)

Tessellation gives the resistance between terminals across the whole width of uniform strips exactly,
also of strips in parallel. It contacts a cut at the center of its box. The resistance of a cut in a
sheet of finite resistance therefore depends on the mesh, while between ideal sheets cuts add up
exactly in series and in parallel with either algorithm. An explicit `wire_algorithm` of tessellation
gives only one node to polygon terminals that overlap or abut. KLayout's triangulation fails on
strips of 1 or 2 DBU width and 10⁶ DBU length, but not on those of 10⁵ DBU (KLayout 0.30.14).

If KLayout fails to tessellate a net, KPEX tessellates each of its tessellated layers on its own to
find the layers that fail. Where KPEX chose tessellation for them, it extracts the net again (#1022):

- without the parts of those layers narrower than 2 DBU, such as the spikes that clipping a sloping
  conductor can leave along an edge (`KLAYOUT_TESSELLATION_SPIKES` below). This applies only where
  each sheet of metal stays one, with its holes and not only joined at a point, without touching another
  sheet even at a point, every pin and terminal stays on the same sheet, and the metal under every cut
  stays the same
- by square counting where that does not apply or does not help, one layer after another

A warning names the net, each such layer, what replaced its tessellation and KLayout's error. Where
no layer fails alone, each layer of automatic tessellation counts as failing. Otherwise, as with an
explicit `wire_algorithm` or `substrate_algorithm` of tessellation, KPEX stops and reports the net
and the layers selected for automatic tessellation.

Automatic tessellation keeps the contact of a MIM capacitor plate across its area. As KLayout fails to
tessellate a sheet that a terminal covers, a rectilinear sheet with such a plate is counted on
rectangles. For the other device terminals, it keeps the center contact used by square counting.
If the center falls outside the overlap with metal, each separate overlap retains a contact.
A shared edge also conducts, but touching at one corner does not. Extraction fails if a terminal
has no unambiguous contact on the grid. The original terminal still owns all its connections.

Point-contact resistances depend on mesh resolution. With no requested area limit, automatic
tessellation estimates wire width as twice the metal area divided by its perimeter. The maximum
triangle area is the larger of one tenth of the squared width and one 4096th of the layer's metal
area on that net. The metal below MIM capacitor plates carries no current, so where these contact a
tessellated sheet, the metal around them gives the width and the area.

A large pad on a sheet of metal raises the average width and the area, so this limit alone is too
coarse for its narrow parts: two pins 1 square apart had down to 0.52 squares. KPEX therefore refines
the mesh where the current is not uniform, which is around the contacts and around inner corners that
turn by more than 20° (#1059):

- The local width is the length of the shortest cross-section of the metal there. Where one tenth of
  its square is below the area limit, the outline gets points a quarter of the width apart, up to
  1⅛ widths away. KLayout's triangles grow from there up to the area limit, so the size of a pad
  hardly affects their number
- The points include the ends of the cross-section through each contact. As the triangles can then
  represent the uniform current between two of them, two pins on a straight wire never have less
  resistance than the wire between them
- KLayout triangulates such a sheet, but KPEX reduces its triangles to the resistances between the
  contacts, with a sparse factorization. KLayout eliminates one vertex after another, which took 40 s
  instead of 0.5 s for a wire with 500 contacts on such a mesh
- Sheets with MIM capacitor plates that touch each other take the same path, as KLayout keeps only the
  node of one of them, while all are one node (#1070)
- So do sheets with a pin on a sloping edge or just beside it, where rounding to the grid often puts a pin
  meant to be on it. KLayout's triangulation fails up to 0.07 DBU from the edge (#1071). With a pin on the
  edge and others close by, it can refine the mesh without end, until the memory is used up (#1075, both
  with KLayout 0.30.14). KPEX makes a pin up to a quarter of a DBU from an edge a point of the outline
- Other sheets stay with KLayout's tessellation, as do layers with a requested area limit or an
  explicit algorithm
- If KLayout fails to triangulate a sheet that needs the finer mesh, KPEX tries it without its spikes as
  above, but only this sheet. If that doesn't help either, it keeps the coarse mesh and warns

A right-angle bend counts 0.44 squares on this mesh, compared to the exact 0.559.

#### Contacts in square counting

Square counting counts each rectangle along one axis, as a chain of cross-sections. Plain square
counting, as in KLayout, takes each pin, terminal and via as the center of its box and projects it onto
that axis: the squares between two contacts are those between their projections. Contacts at the same
position along the axis thus lie on one cross-section, however far apart across it, which shorts them.
So does a contact on the cross-section of a join (#922). Examples:

- **Square sheet:** pins at the middles of opposite edges of a square sheet have one square between
  them. Counted along the edges, they lay on one cross-section: 0 Ω in one orientation, 1 Ω in the
  other. With a tab at the end of a third edge, which carries no current, a pin shifted by 1 nm on a
  600 nm sheet gave 0 or 1/600 square
- **Via column on a plate:** on a 1200 nm plate with a 3 × 3 array of 60 nm vias at a pitch of 300 nm,
  the three vias of a column were one node
- **Gate end in a square pad:** a 150 nm wire that ends at the middle of the bottom of a 300 nm square
  pad, with a pin 150 nm above the end, lost the 0.5 square between them: counted along x, the pin lay
  on the cross-section of the join. The gate `Poly2` of the `gf180mcuD` `nfet_m1` counts 13.934 Ω
  rather than 12.514 Ω, for the 70 nm between the end of the 280 nm gate and the contact in its 360 nm
  pad
- **`licon` and `mcon` across `li1`:** in standard cells, a `licon` and an `mcon` often sit side by side
  across a piece of `li1`, e.g. 210 nm apart at the same position along it. They were one node

On rectilinear wires, square counting locates and separates contacts by five rules:

- **Vias as areas:** a via whose cut is a rectangle contacts a rectangle of the conductor across its
  area. Along the axis, it covers the cross-sections between its edges, so the squares count from its
  edges rather than its center. A cut of another shape, or cuts that KLayout aggregates into one via,
  stay at the center of their box. A 150 nm wire between two 60 nm vias counts 0.4 squares less. The
  gate `poly` of the `sky130A` `nfet_li1_redux` counts from the edge of the `licon` that covers its
  170 nm pad: 273.133 Ω rather than 275.969 Ω
- **MOSFET gates as lines:** a MOSFET gate, the gate poly over a rectangular channel, contacts it
  along the line from the source edge to the drain edge at half the channel width rather than at the
  center of its box. Beyond the ends of the channel width, the gate poly continues to its contact and
  its end cap or another gate, and beyond at most one of the source and drain edges, as over the drift
  region of an LDMOS. A gate of width `W` and length `L` thus counts `W/(2L)` squares over its channel
  when contacted on one side, the Elmore resistance to the far end of the gate, and `W/(4L)` when
  contacted on both. Unlike a point at the center of the channel, the line does not depend on the grid
  around it. A gate whose channel is not a rectangle, or whose poly continues beyond both its source
  and drain edges, stays a point at the center of its box, as do all other device terminals but the
  plates below
- **Plates of MIM capacitors as areas:** a rectangular plate contacts its conductor across its area, as
  one node with the pins and vias on it. The current of the capacitor is distributed over the plate, and a
  point at its center would concentrate it. The top plate thus adds nothing to its vias in parallel, and
  the bottom plate counts only the metal beside it. The top plate of the `sg13g2` `rfcmim`, 7 × 7 µm at
  13.36 Ω/sq, has 61 mΩ up to the metal above its 36 `TopVia1` of 2.2 Ω, rather than 1.485 Ω. A device of
  KLayout's capacitor classes is a MIM capacitor if the tech info has both its plates on layers of
  `KIND_DEVICE_CAPACITOR_PLATE`, and one of them on layers of `PURPOSE_MIM_CAP`
- **A grid where contacts share a cross-section:** contacts of a rectangle closer to each other along
  the axis than across it form a group, and so do all contacts of a square. A join on a side of the
  rectangle, which square counting locates at its center, joins the group of a contact in the same way.
  A via in a pad that a wire crosses would short the pad on either side of it. Where a 100 nm wire ends
  at the middle of one side of a 600 × 300 nm pad, a pin at the middle of the other side lay on the
  cross-section of the join once a pin near an end of the pad kept it along its longer side: 0.01 rather
  than at least 0.51 squares from just within the wire. Each group gets a zone along the axis, which
  takes in the contacts and joins that reach into it, with a finite-volume grid through their
  coordinates: each point and polygon contact, each edge of a via, a plate or a gate line within the
  rectangle and each join. Each node stands for the part of the rectangle nearest to it, and it joins its
  neighbors by the squares between them over the width of that part. Vias, plates, gate lines and joins
  take the nodes they cover. A node where two joins meet, as at the inner corner of a bend, stands for both,
  so the current can turn around the corner there. Distinct contacts share a node only if they touch
- **Lines of contact in a grid:** a point or polygon contact, such as a pin or a device terminal at the
  center of its box, also takes the nodes of lines through it that no other contact takes, as square
  counting contacts it across the conductor. Such a line runs across the current that leaves the
  contact. Toward each other contact and join of the rectangle, it keeps the squares beside it and
  bridges those along it, counted over the width and the length of the rectangle:
  - **One line** from side to side if it keeps at least as many squares toward each of them as it
    bridges: across the axis, or else along it, as for a pin near the far side of the pad above, across
    from the join. A line that bridges more can fall below the strip bound, the squares between two
    contacts taken for perfect conductors from side to side: that pin, 1 nm within the far side, took
    its cross-section down to a grid line that an unloaded pin had placed 1 nm above the join, 0.013
    squares from it
  - **Two lines** otherwise, across the axis and along it, as for a terminal among vias on all sides.
    Each one ends where it would bridge more squares than it keeps. A contact at a single node would
    count more squares with each via that refines the grid
  - **Shared squares:** two contacts with two lines each reach toward each other only with those lines
    that keep more than they bridge, as all four would bridge twice as much. The two lines of a pin also
    end at half of the larger distance. A pin in the middle of a 1200 nm pad among 2 × 2 vias, 260 nm
    from it along both sides, otherwise counts 0.62 of the squares on either side of it
  - **Squares without an axis:** a square counts along x, but which lines its contacts take does not
    depend on that. A line from side to side must keep more squares than it bridges, along x and along y,
    unless all contacts are pins or terminals on one diagonal. Four pins, two of them as far apart along
    x as along y, otherwise counted up to 18 times as many squares in one orientation as in another
- **Only contacts and joins as nodes:** each other node of a grid is replaced by resistors between its
  neighbors (star-mesh transformation), the one with the fewest neighbors first. That keeps the
  resistances between contacts and joins, with about as many nodes as plain square counting. The time of
  an RC extraction grows with the nodes, as each receives its part of the capacitances: with the nodes of
  the grids, `ota_top` of `sg13g2` took 443 rather than 3 s (#1084). Between contacts far apart in a long
  zone, a new resistor is left out if no resistance can rise by more than about 10⁻¹² of it: if its
  conductance times an upper bound of the resistance between its nodes is below that. All of those left out
  in a network can raise a resistance by about the sum of these products, which is limited to 10⁻⁶. A
  resistor that alone joins two parts always stays. The changes measured are up to 2 · 10⁻¹² in the test
  designs and 10⁻¹⁰ in `ota_top`
- **No negligible resistors:** on wide metal with groups of contacts and vias, whose rows are offset from
  each other, resistors of up to 10¹⁴ squares were left between contacts far apart (#1170). A looser limit
  above doesn't help: it is used up by the first nodes, when the final conductances aren't known yet. So a
  second pass over the finished network leaves out the least important resistors first:
  - A path of other resistors takes over for each one left out, along a tree of the paths with the lowest
    resistance. The conductance of the resistor times the resistance of the path is a load on each
    resistor of the path
  - No resistor takes more than 10⁻³ in total. No resistance then rises by more than about 0.1 % of it.
    Measured are up to 0.06 % in the test designs and 0.08 % in `counter_top` of `ihp-sg13g2`. In the test
    designs, the resistances between contacts are off by 9 % on average against fine grids, with and without
    these resistors
  - The tree always stays, and with it each connection
  - One total for the whole network, as above, would limit the changes as well, but keep more and larger
    resistors, the longer a rail is: up to 10⁸ rather than 4 · 10⁵ squares with 8 groups of 320 contacts
    and vias
  - A limit of 10⁻² leaves only 5 % fewer resistors in the test designs, for changes of up to 0.8 %
- **Square counting elsewhere:** outside the zones, a rectangle stays a chain of cross-sections,
  through each point and polygon contact, each edge of a via, a plate or a gate line and each join. A
  cross-section next to a zone joins each node of the zone's nearest line. Between contacts on no
  common cross-section, such as along a wire, the squares are those of square counting

One more rule chooses the axis of a rectangle with contacts:

- **One join:** a rectangle with contacts and one join, at the end of a wire or a pad, counts across the
  join if each contact faces it, no farther beyond its ends than from its side, as in the square pad
  above. Along the longer side, a contact could lie on the cross-section of the join, as at the end of
  a wire beyond a notch, and would need a grid. Otherwise, as at the corner of a bend, the current turns
  from the join along the longer side. Other rectangles with contacts count along their longer side, or
  x for a square, as in KLayout, unless that misses the bounds between two of their joins, as at a pad
  with a contact beside a narrower wire. They then take the other axis if that misses fewer squares
  between their joins and contacts

The polygons of a conductor don't depend on each other. For a large net, several processes count their
squares, `--jobs` at most, with at least 8192 points and ports of polygons for each:

- A process gets polygons with 2048 points and ports at a time, or a single larger one, and sends back
  their networks
- `kpex` adds the networks to that of the net in the order of the polygons, so the result has the same
  bits for any number of processes
- For `gcd` of `sky130A`, 8 processes take 106 s for all resistances, a single one 179 s. The power nets
  have nearly all polygons that take long. Each process needs 75 MB, as it imports `KLayout`, but no CLI
- An error in a process names the net and the polygon, as without processes

The grids cost time and resistors. On the `sky130A` `gcd`, square counting of `li1`, `met1` and `met2`
gives 735,966 nodes and 1,394,566 resistors in 67.9 s, where plain square counting gave 672,001 nodes and
645,211 resistors in 37.5 s (KLayout 0.30.14). Nearly all of the additional nodes and resistors are in the
103,039 zones of `li1`, which has 1,173,091 resistors rather than 429,501. Grids with fewer nodes are
#1002, and an equivalent contact for a large via array #1001.

Known limitations:

- The grid through the edges of the vias does not resolve how the current spreads around a small via.
  Between two vias of a column of the 3 × 3 array above, it counts 0.69 squares, where a fine
  tessellation gives 1.07. Taking the vias for conductors across the whole plate bounds it below at
  0.4 squares, the 480 nm between their rows over the 1200 nm width
- Copper added or removed near contacts can move the boundary between a zone and the cross-sections,
  and the resistance then moves the wrong way. A randomized sweep of via arrays, plates and contact pads
  found up to 0.20 squares, or 3.0 %: a pad across a 600 nm wire, next to the contacts at its end,
  leaves an end rectangle with one join, whose zone resolves how the current spreads from the join to
  the contacts
- A contact brings in a grid even when it carries no current, and the grid counts the squares around it
  otherwise than square counting. With a pin at the center of the corner square of a bend between
  150 nm wires, the bend counts 4/7 rather than half a square there, where the current in two
  dimensions counts 0.559 squares. Such a pin can also leave another with two lines of contact rather
  than one from side to side. In the pad above, a pin 1 nm within its far side and 1 nm beside the end of
  the join counts from 0.51 to 1.01 squares from the wire, depending on where the unloaded pin lies
- The lines of contact keep the strip bound between two contacts, but a third one can bridge a part of the
  squares between them. In a randomized sweep of three to six pins on a plate, 0.3 % of the pairs count
  less than the strip bound, down to 0.83 of it. A device terminal with two lines conducts along both at
  once. It counts down to 0.66 of the squares between the edges of its box and vias tied together
- A MIM capacitor sees the mean potential of its plates. As one node, a plate misses the part of its
  sheet resistance up to there (#1025):
  - With `--blackbox y`, it is left to the device model, so that it doesn't count twice.
    `sky130_fd_pr__cap_mim_m3_1` of `sky130A` has `rm3·lc/wc` for the bottom plate in series, and
    `cap_cmim` and `cap_rfcmim` of `sg13g2` have a resistor in series. `cap_mim_2f0*` of `gf180mcuD` has
    none, so its bottom plates come out too low: by 70 mΩ for the 5 × 5 µm and 128 mΩ for the 20 × 10 µm
    plate of `cap_mim_m4m5`, from a finite-volume solution
  - With `--blackbox n`, no model adds it, for any PDK. The capacitance of a plate is mostly on its node:
    the one of the `sg13g2` `cap_rfcmim_w7u_l7u_over_m4_wire` sees 123 mΩ from the pin `MINUS`, where a
    finite-volume solution up to the mean potential gives 208 mΩ
- With `--blackbox y`, the vias on the top plate of a MIM capacitor of `sky130A` count twice (#1026). The
  extraction has the cuts of the layout, and `sky130_fd_pr__cap_mim_m3_1` and `_m3_2` add `rs2`, the
  resistance of a plate full of cuts at a pitch of 0.56 µm (`via3`) or 0.73 µm (`via4`):
  - The sum is too high by `rs2` at most, e.g. for `via3` at the typical corner 11 mΩ for 18.9 × 5.1 µm and
    0.27 Ω for 2 × 2 µm. Times the capacitance of the model, these are 2.2 and 2.6 fs, and 5.0 and 6.1 fs at
    `hh`, the corner with the largest product. `via4` has about a fifth of them
  - Leaving out the extracted cuts would be much worse on a plate with few of them, as the model doesn't
    know their number. Of the 3.41 Ω of a single `via3` on 20 × 20 µm, only its 2.7 mΩ would remain
  - The PDK data can't tell the extraction to end above the vias. Without `via3_cap`, nothing connects the
    terminal on `capm` to `met4`. Without `capm` too, the terminal is on `met4`, but in several pieces, and
    the capacitances of `capm` to other nets are missing
- Current that only passes under a plate sees no resistance of the metal there. A strip of 40 × 10 µm with
  a plate over its middle half counts 2 rather than 4 squares from end to end
- Next to a plate, as elsewhere, a pin or a single via counts as a contact across the conductor. The pins
  of these two bottom plates lie at a corner of the metal, 0.8 µm from the plate. They count 48 and 5 mΩ
  up to it, where a finite-volume solution gives 97 and 95 mΩ for a contact of 280 × 280 nm around the
  pin, as far as it is on the metal (#1027)
- The lines of a grid are only the coordinates of its contacts and joins. Where the current spreads
  through it, the grid counts less than finer ones. The spreading resistance of a point or polygon
  contact whose lines end close to it still grows with each refinement (#1027)
- A MOSFET sees the mean potential of its gate over the channel, whose low-frequency resistance is
  `R_sh·W/(3L)` contacted on one side and `R_sh·W/(12L)` on both, as BSIM4 models it (B. Razavi, R.-H.
  Yan and K. F. Lee, IEEE Trans. Circuits Syst. I 41(11), 1994). The gate line thus gives
  `R_sh·W/(6L)` too much in both cases, which a series resistor of `−R_sh·W/(6L)` at the gate corrects
  (#1025). On a conductor that is not rectilinear, tessellation contacts a gate at the center of its
  box

#### Numerical settings of the KLayout solver

`KLayoutResistanceOptions` holds the settings, which the request leaves out:

- `substrate_algorithm`: square counting or tessellation for all wells, implants and the substrate, or by
  default the choice per net and layer
- `wire_algorithm`: square counting or tessellation for all wires, or by default the choice per net and
  layer
- `delaunay_b`: the minimum ratio of the shortest edge of a triangle to its circumradius, 0.5 by default
- `delaunay_amax`: the maximum area of a triangle in µm², by default 0 for the automatic limit
- `via_merge_distance`: the maximum distance of the cuts that KLayout merges, in µm, 0 by default
- `skip_simplify`: keep KLayout from simplifying the network, true by default

The area term of the automatic limit keeps refinement time down on long wires at the cost of
accuracy. On 150 nm wide meanders with 45° segments spanning 2 µm along each axis and pins at both
ends, the default mesh underestimated resistance by 0.7% for 50 segments and 4.0% for 500 segments
with KLayout 0.30.14. The reference counts centerline length divided by width, subtracting
0.44 squares for each right-angle corner, one square less the corner square of a bend.
These examples do not bound the error for other layouts. To check mesh sensitivity, pass a
smaller positive `delaunay_amax` in µm² to `KLayoutResistanceOptions`. For the 50-segment
example, a limit of 0.002 µm² reduced the error to 0.34% and increased extraction time from
0.06 s to 0.48 s in one local run.

### Device capacitance comparisons

`kpex extract --check-device-caps` compares the coupling within metal capacitor recognition
markers against nominal model values from the tech info's device mappings. Devices without a
reference are named in warnings. A layout without any supported device is an error.
`--check-device-caps references.json` instead selects only the file's device/terminal pairs,
overriding the automatic selection with explicit references and optional ratio bounds. It needs `--2.5D`, `--blackbox y`,
`--mode C`, `CC` or `RC`, and the original `--layout`. With `--from-pex-input`, the saved input must be of a mode with
capacitances and prepared from `--layout` with `--blackbox y`, which records the recognition markers.
Adding `--layout` to `--lvsdb` supplies the recognition markers without rerunning LVS. Device abstracts
in an LVS database can contain only terminal pins, so their bounding boxes do not define the recognition markers.

A tech-info `DeviceCapacitanceModel` names two LVS terminals and evaluates a capacitance in
farads using the existing mapping's exported model parameters. Its `capacitance`, local
`parameters` and optional `valid_when` predicate use ngspice expression syntax, including
SPICE suffixes. Local names cannot shadow model parameters. The formula must include the
instance multiplier exactly once. `source` and `description` record the model provenance
and nominal assumptions. Invalid expressions, unsupported parameter values and nonpositive
or nonfinite results fail before extraction. This needs no installed simulator or model library.

Bundled references cover `cap_cmomf` and `cap_cmomi` in `ihp-sg13g2` and `ihp-sg13cmos5l`.
They reproduce the nominal low-frequency mutual model capacitance, including finger-grid
rounding, feed style and instance multiplier. Substrate shunts and series resistance/inductance
are excluded. These engineering models do not characterize corner or mismatch variation.

Tech references have no default acceptance bounds: the comparison is informational.
They must come from the device model, independently of the extraction coefficients.
Add a model-admittance regression test when adding a formula or changing its source model.

The optional reference file is UTF-8 JSON:

```json
{
  "format_version": 1,
  "references": [
    {
      "device": "$1",
      "device_class": "cap_cmomf",
      "terminals": ["mim_top", "mim_btm"],
      "capacitance": "228.75f",
      "min_ratio": 0.7,
      "max_ratio": 1.0
    }
  ]
}
```

Reference semantics:

- `device` is the exact expanded LVS device name, before any output renaming
- `device_class` guards against selecting a device of another class
- `terminals` names an unordered pair of distinct, connected terminals on different nets
- `capacitance` is the positive nominal low-frequency mutual model capacitance for that instance,
  including its multiplier, in farads as a number or with SPICE suffixes as a string
- The reference must use the intended model corner, temperature and bias, with other terminals
  held at their reference potentials when obtaining mutual capacitance from an admittance matrix
- `min_ratio` and `max_ratio` are optional inclusive bounds on extracted/reference capacitance
- Without either bound, the comparison is informational, not a passed check
- The example bounds are chosen for this example, not a universal acceptance range
- Unlisted devices and terminal pairs are unchecked

The measurement observes overlap, sidewall and fringe contributions suppressed by blackboxing
between the selected terminal nets' capacitor plates inside one recognition marker. Surrounding
conductors still shield them. Coupling to routing outside that marker, unrelated nets and other
devices is not included. The extraction's coefficients, halo, normalization and fringe cutoff
remain in effect. Enabling the comparison does not add the measured coupling to the netlist.
The measurement precedes exclusion filtering: `--exclude-net`, `--cut` and exclusion markers
affect the exported netlist, not the selected device's full marker-internal comparison.

Both terminals need capacitor-plate geometry wholly within a unique marker. Missing markers,
markers shared by devices, combined devices spanning markers, partial plate geometry and missing
plate geometry for either terminal cannot be evaluated. In particular, a substrate terminal whose geometry
extends beyond the marker is not silently treated as a local plate. LVS parameters named `C`
are not used as model references, because some decks store placeholders there.

Each `device_capacitance_checks` entry contains the device, class, terminals, nets, reference and
extracted capacitance in farads, their ratio, optional bounds, and `status`. Status is
`informational`, `passed`, `failed` or `unevaluable`. The `contributions` object separates
`overlap_f`, `sidewall_f` and `fringe_f`. Unevaluable measurements have an `error` and `null`
measurement values.

Automatic comparison records also include `reference_source` and `reference_description`.
These fields are null for an explicit reference file, whose path is in `inputs`.

Failure behavior:

- Invalid reference files or incompatible options return exit code `2` before loading the layout
- Invalid device or marker selections return exit code `1` before extraction
- Failed bounds or unevaluable measurements return exit code `1` after writing the netlist,
  including with `--check n`

### Tool version checks

The Python package requires `klayout>=0.30.14`. The runtime version checks also
require KLayout `0.30.14` or later, independently for the Python module and the
executable used for LVS. An older detected version stops extraction by default.

Before `0.30.14`, a device terminal with several disjoint polygons could retain
only one polygon, producing incorrect interconnect resistance. For example, the
four emitter fingers of `npn13G2` with `Nx=4` must conduct in parallel. The regression
for #364 verifies every emitter footprint before and after serialization, and the
emitter-to-`Metal2` resistance against an independent circuit calculation and
simulation. This checks the external interconnect, not the bipolar compact model.

Regenerate affected LVS databases with the fixed executable. Reading an old
database with a new Python module cannot restore discarded geometry. The LVS
cache detects executable-version changes and rebuilds its entries; an explicitly
supplied `--lvsdb` must be regenerated by its owner. The release also includes the
terminal-lookup, memory-leak and resistance-crash fixes from `0.30.13`.

Resistance extraction tessellates conductors with sloping edges by default. Before `0.30.13`,
internal triangulation errors stopped it in the cases of
[KLayout #2111](https://github.com/KLayout/klayout/issues/2111),
[#2429](https://github.com/KLayout/klayout/issues/2429) and
[#2443](https://github.com/KLayout/klayout/issues/2443) (`KLAYOUT_TESSELLATION_FIXES`).

`KLAYOUT_TESSELLATION_SPIKES`: with `0.30.14`, refining a thin triangle still fails
([KLayout #2596](https://github.com/KLayout/klayout/issues/2596)). Clipping a sloping conductor can leave
a spike narrower than 1 DBU along an edge, which KLayout's tessellation divides into such triangles
(#1022). KPEX then extracts the net again without the spike, or by square counting (see the resistance
extraction above). No KLayout release fixes it yet, so it has no version constraint (#1029).

Extraction commands check the loaded `klayout` Python module separately from the
KLayout executable used for LVS. With `--lvsdb`, the executable is not needed or
checked. The report distinguishes required versions from recommendations.
Format-only netlist commands do not load KLayout for these checks.

`--tool-version-checks on` retains each constraint's severity, `warn` downgrades
errors to warnings, and `off` disables detection and reporting. An unknown version
is reported as unchecked and does not block the run.

The terminal-polygon correction is included in
[KLayout `0.30.14`](https://www.klayout.de/development.html#0.30.14), through
[KLayout #2545](https://github.com/KLayout/klayout/pull/2545).

## Board stack selection

Select a packaged stack or pass a `Path` to a standalone `TechnologyDataset`
in protobuf JSON. A board stack supplies material and geometry inputs
independently of IC device models and RC tables.

```python
from pathlib import Path
from google.protobuf.json_format import MessageToJson
from kpex.pcb_stackup import StackConflictPolicy, load_board_stackup

selection = load_board_stackup("JLC04161H-7628", "fabrication",
                               job=Path("board-job.gbrjob"),
                               conflicts=StackConflictPolicy.PREFER_JOB)
Path("selected.pb.json").write_text(MessageToJson(selection), encoding="utf-8")
```

Save the selected dataset with the scene for its value sources, assumptions
and job conflicts. `board_stack_sha256` identifies that dataset. The
`Gerber` importer also records the settings digest and, when present,
the job digest and conflict policy. For a rectangular maskless coupon,
`bare_board_file(selection, units, domain, reference)` builds the physical
profiles before the caller adds conductor shapes and terminals.

The [Gerber Job format, section 2.5](https://www.ucamco.com/files/downloads/file_en/435/gerber-job-format-specification-revision-2020-08_en.pdf#page=11)
orders plies top to bottom. Missing permittivities retain the chosen
scenario's values. Job foil thickness excludes added plating. Preferring
a different job value uses this base thickness for the modeled conductor
and records the assumption. A single mask thickness remains separate from
the over-copper and over-laminate dimensions. When nominal and requested
finished thicknesses differ, preferring the job requires a full set of
ply thicknesses. The selected values determine each successive elevation.

## Finite electrostatic references in `PEX25D`

A PCB coupon can use drawn copper at reference potential. Declare
`REQUIRES CAPABILITIES FINITE_REFERENCE` in the header and
`ELECTRICAL_REFERENCE NET GND EXTERIOR OPEN` in the file. The named net
must have conductor geometry. Its shape, openings and terminal names survive
resolution. Omit the `NET` clause to use the exterior alone.

`OPEN` sets zero potential at infinity. For a finite grounded enclosure, use
`ELECTRICAL_REFERENCE NET GND EXTERIOR GROUNDED LL x0 y0 z0 UR x1 y1 z1`.
The six enclosure faces enclose the physical stack window and leave
background above and below the materials and conductors. The physical window
may coincide with the enclosure when it already includes that clearance.

`DOMAIN_BOX` or `DOMAIN_MARGIN` fixes the physical window for laminate
layers. Moving an enclosure wall changes only the electrical boundary.
With a finite reference the Z margin expands both sides of the physical
stack. With an IC `GROUND_PLANE`, the plane supplies the lower bound.
To model air, declare `DIELECTRIC_BACKGROUND air PERMITTIVITY 1`.

`DIELECTRIC_SLAB core PERMITTIVITY 4.5 Z_OFFSETS 35 1545` describes a
uniform laminate across the physical stack window. Declare
`DIELECTRIC_SLABS` in the capability list. Slabs can share faces.
Their interiors must be disjoint from other dielectrics, and conductors
occupy their drawn footprint. Exporters advertise support for each
capability in `supported_capabilities()`.

A finite slab appends one or more `OUTER x y ...` rings to its `Z_OFFSETS`
record. Each `OUTER` may be followed by `HOLE x y ...` rings. The union
of the resulting polygons defines the material footprint on the declared
grid. Declare `DIELECTRIC_SLAB_FOOTPRINTS` alongside `DIELECTRIC_SLABS`.
This preserves milled edges and bore air throughout the slab height.
Slabs still occupy distinct Z intervals.

### `FasterCap` coupon decks

For a finite-reference coupon, `FasterCap` exports each equipotential net as
a matrix conductor. Distinct floating bodies keep their own axes. Use the
conductor names from the native matrix to identify each charge and excitation.
The list file records the native reference label. For every finite-reference
scene the `SolverBodyMap` in `body_names.json` records source names, solver
labels, floating bodies and the selected reference net, if any.

With an open exterior the background extends to infinity. With a grounded
exterior the list file identifies a separate conducting enclosure. Its inner
faces coincide with the specified electrical walls, including where a
laminate meets a wall. The wall extends outward by one quarter of the
shortest inner side, rounded down to at least one grid unit. The outer
surface contributes to the enclosure's self-capacitance in the raw Maxwell
matrix. Read a signal diagonal with the enclosure, finite `GND` and other
voltage-driven conductors held at zero for the grounded-cavity result.
`FasterCap` writes the input coordinates in µm. KPEX scales the raw numerical
capacitances by `10⁻⁶` to report farads.

## Exporter plugins

Install plugins into the Python environment running KPEX. Register a zero-argument
factory returning a `PEX25DSceneExporter` from `kpex.plugin_api.v1`:

```toml
[project.entry-points."klayout_pex.exporters.v1"]
example = "my_exporter.plugin:create_exporter"
```

The exporter implements:

```python
from __future__ import annotations
from typing import TYPE_CHECKING, Any, List, Mapping, Optional

if TYPE_CHECKING:
    from kpex_protobuf.kpex.pex25d.pex25d_scene_pb2 import PEX25DScene

def export(self, scene: PEX25DScene, *, output_dir_path: str,
           prefix: str = '', options: Optional[Mapping[str, Any]] = None) -> List[str]:
    ...
```

Write solver inputs from the resolved scene and return only paths written by this
call, primary input first. Do not run the solver or mutate the scene or options.
Validate option names and values; raise `ExportError` for invalid or unsupported
input and `ExporterUnavailable` for missing dependencies. Both errors come from
`kpex.plugin_api.v1`. Import optional dependencies only when needed.
The entry-point group versions the Python contract independently of the PEX25D format.
`v1` is provisional: it may still change until it is declared stable.

Use a bare entry-point name or `distribution:name`. Built-ins (`fastercap`,
`fastcap2`, `stl`) take priority for bare names; colliding plugins remain available by
qualified name. Other collisions require a qualified name. Distribution names
follow Python package normalization; exporter names are case-sensitive.
Discovery reads metadata without importing plugins. Loading creates a fresh
instance; one plugin's load failure does not prevent loading another.

```bash
pex25d plugins
pex25d exporters
pex25d export cell.pex25d --to example --out-dir solver-input
```

`pex25d plugins` shows all importers and exporters, built-ins included, with:
- the selector to pass to `--from` / `--to`
- package and version
- package summary (for a built-in, the first line of its factory's docstring)
- entry point

Plugin-specific options:
- Python: `pex25d.export(..., options={...})`
- CLI: `--option NAME=VALUE`, repeatable, for `pex25d export` and `pex25d import`.
  VALUE is read as JSON where it parses (`10`, `1e-9`, `true`, `"10"`), otherwise as text.
- The export flags `--field-margin`, `--delaunay-amax`, `--delaunay-b`, `--stl` and
  `--geo-check` are shorthands for their options; each option may be given only once.

For batches, reuse `registry = pex25d.exporter_registry()` and pass `registry=registry`
to each call; create another registry to refresh installed metadata.

`pex25d.export_with_backend(exporter, scene, target, …)` runs an already loaded
exporter. Unexpected exceptions raise `ExporterExecutionError` (CLI exit 4,
traceback with `--log-level debug`); `ExportError` and `OSError` exit 2.

### Volume meshes

Plugin API `v1` defines no mesh format and no mesh provider. It shares what a 3D
exporter needs before meshing: `scene_solids`, the solver names of electrical bodies
(`solver_body_names`, `write_solver_body_map`) and the electrostatic domain
(`kpex.plugin_api.v1.electrostatic_domain`).

`occupied_scene_solids` applies the occupancy rule to the solids of `scene_solids` and
adds the background. Its prisms are disjoint and fill the field over the physical stack,
which encloses every solid and the domain box. Without a domain, the field margin lies
above the highest solid. Where an interface crosses between grid points, a prism also
keeps its own footprint and the earlier prisms it touches, so that a mesher with exact
booleans forms the interface without rounding it to the grid. Its grid cross-section
can then be empty, for a sliver narrower than a grid unit.

The ground plane has no such footprint yet: all exporters get it on the grid, which rounds
the points where sloped edges of its cutouts cross each other or the field. KPEX decides on
the cutouts as drawn whether a conductor touches the ground. An export fails if only the
rounded ground touches it, and logs a warning if the grid changes more than 0.1 % of the
ground's area in the export field. `pex25d validate --strict` warns of both, but without
a domain it only knows the bounds of the finite geometry, not the margin of the exporter.
Both need a finer `GRID`.

Each FEM backend owns its mesh: physical
groups, element type and order, mesh sizes and refinement. Its solver input keeps the
length unit, one region per dielectric with its permittivity, one boundary per
electrical body, the exterior condition and the outward orientation of any charge
integration surfaces. A saved mapping names the conductor of each terminal.

A backend reuses a mesh only for its own runs, after checking the stored bytes and
every input that shaped them, including the mesh controls and the mesher and converter
versions. The `kpex-plugin-gmsh` mesher is also a library: the Elmer and Palace plugins
build their solver inputs on its `write_mesh`. The KQCircuits plugin meshes through
KQCircuits.

KPEX adds a mesh contract when a caller needs one: two backends using the same mesh
of one scene with a measured saving, or a solver accepting meshes from more than one
mesher.

## Reading PCB fabrication artwork

`read_artwork` reads a directory or ZIP containing one two-, four- or six-layer rigid
board. Copper, mask and profile regions share a top-view coordinate system.
The import limit is 4,096 members and 128 MiB of uncompressed data. The
step-and-repeat limit is 1,000,000 expanded block commands per image.
Directory links, edge plating, blind and buried holes, and backdrilling are
unsupported. KPEX rejects aperture blocks, rectangular or polygonal apertures
with holes, and drawing marks (`NonMaterial` or `Profile`) mixed into material
images. Each filled region must end with `G37` and contain only closed contours.
Native geometry uses a 1 nm grid. Where an oblique mask edge
crosses copper between grid points, both clipped sections use the rounded
intersection. Their union can differ slightly from the original projection.

```python
from pathlib import Path
from kpex.gerber import read_artwork

board = read_artwork(Path("fabrication.zip"))
top_copper = board.copper[1]  # physical copper layer number, starting at the top
area_mm2 = top_copper.area() * (board.dbu_um / 1000) ** 2
```

- `board.profile` is the area enclosed by the outline, excluding its cutouts
- `board.masks["Top"]` and `board.masks["Bot"]`, when present, contain remaining solder-mask material after applying the file polarity
- `board.files` holds the original CAM text, file roles and positioned attribute events, including `TD` deletions and compatibility comments
- `board.job` holds the relative path and original `.gbrjob` bytes in `path` and `data` when provided
- `mappings={"layer.art": FileMapping("Copper,L1,Top", "Positive")}` supplies missing declarations using `FileMapping` from `kpex.gerber`

A clear flash can remove copper drawn under an earlier net attribute. KPEX first composes the layer image and then uses the retained attributes as evidence for naming connected copper. The regression draws two 2 × 2 mm pads on different nets, then clears a 1 × 1 mm square in the first pad. The remaining copper area is 7 mm². The net-aware Gerber reader in `KLayout 0.30.14` flushes the earlier geometry when the net changes. [KLayout maintainer’s explanation](https://github.com/KLayout/klayout/issues/2579#issuecomment-7638769444)

### Reconstructing physical PCB nets

```python
from kpex.gerber.connectivity import TerminalSeed, reconstruct_nets

nets = reconstruct_nets(board, plating_um=25,
                        seeds=[TerminalSeed("SIG", 1, 4.0, 1.5)])
```

The example assumes 25 µm plating and a terminal at (4.0, 1.5) mm on the top
foil. Supply the board's wall thickness for plated holes. For a coupon with no
drill files, declare `drill_free=True`. A missing drill inventory otherwise
leaves through connections unknown.

Each component has a unique `name`, a `named` flag indicating electrical name
evidence, a `copper` region for each foil it occupies, and a `barrel` region
to extrude through the intervening dielectrics. `nets.bores` gives the finished
air openings. All regions use `board.dbu_um`. Copper touches across foils only
through the plated wall. An inner-layer antipad leaves the wall insulated there.

- Gerber drill/rout plots and XNC files need separate plated and nonplated file roles and a declared full-board span. Supply omitted declarations with a `FileMapping`, for example `FileMapping("Plated,1,4,PTH")`. NC diameters describe the finished opening. [XNC specification §2.3](https://www.ucamco.com/files/downloads/file_en/452/xnc-format-specification-revision-2021-11_en.pdf#page=7)
- Gerber drill plots require unscaled circular tools and open routes. Put closed cutouts in the board profile
- The NC reader accepts absolute metric or inch coordinates, circular tools, drill hits, G85 slots and routed G00/M15/G01/G02/G03/M16 paths. XNC arcs use the minor arc and an A radius. KiCad fixed-point coordinates need their explicit FORMAT header and zero convention. Mixed plating and blind or buried spans raise an error.
- Surviving X2 object net attributes and terminal seeds must identify the same physical component. Multiple names on one component or one name on disconnected copper raise errors. Unnamed copper receives a deterministic identity. Attribute-bearing aperture blocks and intentional net ties require separate handling.
- An optional `ipc356=Path("board.d356")` can name components from registered KiCad IPC-D-356A pads. The reader accepts CUST 0 decimil coordinates, aliases and records 317, 327 and 367. Surface records must match a unique flash centre on the declared foil. Hole records must match a plated or nonplated bore centre within half the IPC coordinate quantum. [KiCad IPC-D-356A exporter](https://docs.kicad.org/doxygen/export__d356_8cpp_source.html)

#### Reproducing two public fabrication imports

Download the original ZIPs as `can2usb.zip` and `charger.zip`. These checks use
25 µm as a modeling assumption for the radial wall thickness. The reference
coordinates come from matching copper flashes and drill hits in the source files.

| Public fabrication ZIP | SHA-256 | PTH / NPTH | Components / named | Registered plated via (x, y in mm) |
|---|---|---:|---:|---|
| [LibrePCB can2usb v1](https://www.ucamco.com/files/downloads/file_en/502/gerber-job-format-x3-librepcb-sample-1_en.zip) | `66268be7613e01ce2dae411dfc2f6f65da01e2956056642c99bb110b74d06c10` | 69 / 2 | 60 / 24 | `CAN_RX` (23.81225, 10.75275), both foils |
| [KiCad Li-ion charger rev. 04](https://www.ucamco.com/files/downloads/file_en/515/gerber-layer-format-x3-li-ion-charger_en.zip) | `8230075136b9a14b94d3bcdcb00beb25a043671e2f7b0da8f174c27b8d567de1` | 234 / 4 | 218 / 164 | `VDD` (54.102, −69.723), all four foils |

Both complete archives also pass `pex25d import --from gerber` and `pex25d resolve --strict`. To repeat the scene checks, use an open exterior with finite `GND`, a bare board, 25 µm plating and 500 µm air above and below. For CAN2USB select `jlcpcb-2layer-1.6mm` with `d887`. For the charger select `JLC04161H-7628`, `fabrication` and `PREFER_JOB`. The latter retains the job's four 35 µm foils and three 480.1 µm plies. Permittivities come from the selected preset. These assumed materials and plating thicknesses make the archives reproducible geometry fixtures.

```sh
poetry run python - can2usb.zip charger.zip <<'PYTHON'
from hashlib import sha256
from pathlib import Path
import sys
from kpex.gerber import read_artwork
from kpex.gerber.connectivity import reconstruct_nets

for path in map(Path, sys.argv[1:]):
    board = read_artwork(path)
    nets = reconstruct_nets(board, plating_um=25)
    walls = sum(c.barrel.count() for c in nets.components)
    print(path, sha256(path.read_bytes()).hexdigest(), walls, nets.bores.count() - walls,
          len(nets.components), sum(c.named for c in nets.components))
PYTHON
```

## Importer plugins

Importers translate another tool's scene description into one unresolved `PEX25DFile`.
Register a zero-argument factory returning a `PEX25DImporter` from
`kpex.plugin_api.v1` in the `klayout_pex.importers.v1` group.

`import_file(input_file_path, *, supporting_files, options, report)`:
- reads the primary input and the named supporting files the importer defines
  (e.g. `process_stack`)
- appends diagnostics to `report` and returns the file
- leaves resolution and validation to the caller
- raises `ImporterError` for invalid or unsupported input, `ImporterUnavailable` for
  missing dependencies, and `NotImplementedError` for what it does not implement yet

Selectors, collisions and discovery work as for exporters.

The built-in `openrcx-uf` imports OpenRCX Universal Pattern Format (UF) 3D patterns:
- rectangular wires with `LENGTH` and exactly one `GROUND_PLANE`
- other input raises `ImporterError`
- one `METAL` per wire-name prefix (`M1_w2` → `M1`), one conductor and box per wire
- the domain is `WINDOW_BBOX` extended by `SIM_WIN_EXT`, starting at the top of the
  ground plane
- dielectrics and the window below the top of the ground plane are cut off there, so
  heights from the substrate (`gen_solver_patterns -version 1`, the default) and heights
  from the top of the plane (`-version 2`) import alike
- each UF dielectric except the topmost becomes a `DIELECTRIC_SIMPLE` between anchor
  profiles at its bottom and top: an existing ground plane or metal bottom face where
  one lies at that height, otherwise a shape-less 1-grid-unit `METAL` `uf_anchor_<i>`,
  listed in `META uf_anchors`
- the topmost UF dielectric becomes the background
- `OpenRCXUFImporter.placeholder_file()` is a template for new importers: it fills
  every part of a `PEX25DFile` with placeholders

```bash
pex25d importers
pex25d import design.xyz --from example --supporting process_stack=stack.xyz -o cell.pex25d
```

`pex25d import` validates the result and writes it even if it is invalid (exit 1).
From Python, call `pex25d.import_file(path, 'example', supporting_files=...)`.
Unexpected importer exceptions, or a result that is not a `PEX25DFile`, raise
`pex25d.ImporterExecutionError`; the CLI exits 4 for them. `NotImplementedError` exits 3.

## Field-solver backend plugins

A field-solver backend prepares the solver input of a scene and collects the solver's
capacitance matrices. KPEX runs the solver process itself. Register a zero-argument factory
returning a `FieldSolverBackend` from `kpex.plugin_api.v1.field_solver`:

```toml
[project.entry-points."kpex.field_solvers.v1"]
example = "my_solver.plugin:create_backend"
```

The backend implements:
- `prepare_case`: writes the solver input of one case, declares its outputs and records the
  conductors of its native matrix
- `execution_arguments`: the command line; KPEX applies the deadline and thread limits
  and records the execution, its log and the declared outputs
- `collect_result`: reads the saved outputs without running a solver, and adds one native
  matrix per capacitance derivation, of exactly the requested conductors in the solver's order

The consumer selects grounded conductors from the native matrix, never the backend.
Calibration requires the measured signals and the reference as conductors before it runs a
case, and holds the reference at zero. Calibration qualification additionally
needs the methods of `CalibrationQualification` from `kpex.plugin_api.v1.calibration`.

`kpex extract --field-solver NAME` runs one case on the physical scene of the layout.
`kpex extract --fastercap` runs the built-in `fastercap` backend the same way, with its FasterCap
options as the controls. The backend's conductors must be the parts of that scene, apart from
those that it declares without surface in its model, e.g. a charge-accounting part inside its body:
such a part carries no charge. The backend owns its model, as it owns the matrix: the host rejects
any undeclared omission, but cannot verify a declaration. It rejects only declarations that are
wrong in any geometry: the reference, or every part of an electrical body. The run log names the
declared parts.
The saved result holds the native matrix of the backend's primary derivation, the backend's
controls and its statistics of the run, if any.
`--field-solver-options` reads the backend's complete control message as protobuf JSON,
and `--field-solver-exe` selects its executable.

`kpex extract --field-solver NAME --from-result PATH` collects a saved result of the backend
again, in a new process, from the evidence that it records, without running the solver.
It writes the SPICE netlists of the engine `KPEX/FieldSolver` again, e.g. into another `--out-netlist`. For example, after
`kpex extract --pdk sky130A --lvsdb design.lvsdb.gz --field-solver palace --out-dir out`
of the cell `TOP`:

```bash
kpex extract --pdk sky130A --lvsdb design.lvsdb.gz --field-solver palace \
  --from-result out/design__TOP/TOP_FieldSolver_Result.pb --out-dir collected
```

Before the LVS database is read, the run checks:
- that `read_pex_result` accepts the result, with the SHA256 of each file that it refers to
- that it is a result of the selected backend, with its controls. `--fastercap` runs the backend
  `fastercap`, so `--field-solver fastercap` collects its result too
- the SHA256 of the resolved technology, the cell, and the SHA256 of `--lvsdb`: the LVS database
  that the result was extracted from, given to it or written by its LVS
- the SHA256 of `--layout` and `--schematic`, if given

`--field-solver-exe` and `--field-solver-options` are refused, as the result records the executable
and the controls. `--lvsdb` is required: the run builds the scene from it, and runs no LVS.
The run then builds the physical scene from its inputs, and requires it to be the scene of the result.
It checks the conductors of the saved run against that scene as a run checks those of its case: the axes
of the native matrix and the parts that the backend declared without surface. The backend collects the
case of the result again, and the run requires the collected field-solver
result to be the saved one: the native matrix, its derivation and sources, the conductor map, the netlist
matrix and the controls. A collection that differs, e.g. of a newer version of the backend, fails the run.
The run neither removes nor writes the result or a file of its run directory, also one that the result does
not refer to, e.g. the checkpoint. Before the run creates `--out-dir` or writes any file, it reads the result,
loads its backend and finds its run directory. Each of these fails the run if it lies in that directory, also
by a symbolic link:
- `--out-dir`, and a directory that creating it creates on the way, e.g. `new` of `new/../../out` on POSIX
- `--out-result`
- The run directory below `--out-dir`, before the run creates it or moves its logs into it
- Every other output

The recorded controls are validated as recorded: the timeout of the run may be longer than this platform can
wait for. Only a new run waits for its solver, at most `threading.TIMEOUT_MAX` seconds, 4294967 on Windows.

The backend's `collect_result` then receives the case and the checkpoint that the result records, with
paths relative to its run directory: the inputs with the primary input first, the log, the execution,
and the outputs that the execution captured, each declared as required. An output that `prepare_case`
declared, but the solver did not write, is not part of them. Collection must therefore depend only on
these and the files that they name, not on state from preparation.

A backend raises `FieldSolverError` for invalid controls, unsupported input or invalid
evidence. Other exceptions name the backend and the method that raised them.
Selectors and discovery work as for exporters; the built-in `fastercap` takes priority
for its bare name.

## Debugging Hints for PyCharm

### Enable `rich` logging

In your debugging configuration, set:
- `Modify Options` > `Emulate terminal in output console`
- Add environmental variable `COLUMNS=120`

## Credits

**Thanks to**

- [Protocol Buffers](https://github.com/protocolbuffers/protobuf) for (de)serialization of data and shared data
  structures
- [grpcio-tools](https://pypi.org/project/grpcio-tools/), for bundling the protobuf compiler `protoc`
