# Qualify a SKY130 overlap experiment

These inputs compare equally sized, fully aligned `sky130A` `met1` and `met2` plates.
They exercise the calibration framework for [#684](https://github.com/iic-jku/kpex/issues/684); they do not supply accepted
replacement coefficients. The installed overlap coefficient remains `147.570 aF/µm²`.
The [pilot report](pilot-report.md) retains the results obtained with its recorded
packages and boundary conditions. The executable Palace workflow below now separates
physical stack extent from numerical exterior padding; that changed problem needs
fresh qualification. Neither study establishes agreement with silicon.

## Experiment

- Training rectangles: `2 × 4`, `2 × 10`, `4 × 4`, `4 × 10`, `6 × 8` and `6 × 12 µm`
- Held-out rectangles: `3 × 9` and `5 × 6 µm`, excluded from fitting
- Fit terms: area, perimeter and a constant offset
- Fit budget: `10 aF`, distinct from numerical qualification
- Qualification allowance: the greater of `2 aF` and `2%` of the reference entry
- Tracked native pairs: `A` ↔ `B`, `A` ↔ `subs` and `B` ↔ `subs`, in both directions

Each workflow is a `CalibrationWorkflowSpecification` encoded as protobuf JSON.
The three workflows have identical plate patterns, roles, table targets and tolerance settings.
Palace uses a `16 µm` reference physical margin, matching FasterCap's
reference scene. Its numerical padding adds background on all six sides without
growing the substrate or process dielectric slabs.

| Workflow | Reference domain margin (µm) | Size refinement |
| :--- | ---: | :--- |
| FasterCap | 16 | Physical margins `8, 12, 16 µm` |
| Palace | 16 | Physical margins `8, 12, 16 µm` and exterior padding `4, 8, 12, 16 µm`, varied separately |
| KQCircuits/Elmer | 16 | Domain margins `8, 12, 16 µm`; the physical extent and zero-flux boundary move together |

Every Palace mesh and linear-tolerance run uses `16 µm` exterior padding. Its
`EXTERIOR_PADDING` qualification series changes only that padding. The required
`DOMAIN_MARGIN` series changes physical stack extent at fixed exterior padding.
Both studies are necessary: increasing numerical padding does not establish that
the finite substrate and dielectric bands are large enough.

The exterior boundary conditions remain explicit: FasterCap uses an open domain,
Palace grounds the padded box, and the KQCircuits example uses zero normal flux on
its finite box. Equal physical geometry alone does not make these boundary
conditions equivalent. Test numerical exterior sensitivity before interpreting
differences between solvers.

## Generate repeatable runs

From the repository root, generate the FasterCap workflow without running a solver:

```sh
kpex calibrate makefile \
  --specification examples/calibration/sky130-overlap/workflow-fastercap.pb.json \
  --out-dir overlap-fastercap
make -C overlap-fastercap help
```

For Palace, generate a separate output directory:

```sh
kpex calibrate makefile \
  --specification examples/calibration/sky130-overlap/workflow-palace.pb.json \
  --out-dir overlap-palace
```

This workflow requires the core and Gmsh/Palace plugin changes that provide
`EXTERIOR_PADDING` and `exterior_padding_um`. The released `0.14.0` / `0.4.1` /
`0.3.1` packages do not provide this separation. Install the matching local
builds together for review. The Palace executable is installed separately.

The Palace refinement keeps polynomial order `3` and the maximum-to-edge mesh-length
ratio `10` fixed. Base lengths stay `0.3 / 3 µm`; `mesh_scale` values
`2`, `1.5` and `1` give edge lengths `0.6`, `0.45` and `0.3 µm`. Its independent linear
solver tolerance series is `1e-6`, `1e-8`, `1e-10`. All Palace run and placement-probe
controls explicitly set `error_estimator_tolerance = 1e-2`. This reduces diagnostic
error-estimation work on the fixed mesh without changing the potential solve.
The setting stays fixed across every refinement series and is not qualified for
adaptive mesh refinement. The released `0.4.1` pilot rerun preserved all physical
CSV outputs exactly and reduced its reference native runtime by `2.31×` in this
comparison; see the [timing evidence](pilot-report.md#fixed-mesh-performance).

The typed controls select closed integration surfaces in the dielectric around both
plates. Clearances are lateral / below / above: `0.5 / 0.5 / 0.1 µm` for `A` and
`0.5 / 0.1 / 0.5 µm` for `B`. The substrate uses a closed surface with `0.2 µm`
clearance on every side, made possible by the exterior below it. These surfaces
measure charge without changing the physical conductor geometry. Direct plate-surface
flux remains in the native CSV for diagnosis; it is not substituted or averaged into
the selected measurement.

For KQCircuits/Elmer, the pending calibration backend is required. The report uses
[plugin #11](https://github.com/iic-jku/kpex-plugin-kqcircuits/pull/11) at
`506eb3dbb31e5baeaf2fe571d0e50b97425712fd`, including the exporter fixes from #8 and #9:

```sh
python -m pip install \
  'git+https://github.com/iic-jku/kpex-plugin-kqcircuits.git@506eb3dbb31e5baeaf2fe571d0e50b97425712fd'
kpex calibrate makefile \
  --specification examples/calibration/sky130-overlap/workflow-kqcircuits.pb.json \
  --out-dir overlap-kqcircuits
```

Install KQCircuits and the native Elmer tools as described in the
[backend instructions](https://github.com/iic-jku/kpex-plugin-kqcircuits/blob/506eb3dbb31e5baeaf2fe571d0e50b97425712fd/README.md#calibration-runs).
The KQCircuits workflow keeps polynomial order `2`, uses mesh lengths
`0.6 / 6`, `0.3 / 3` and `0.15 / 1.5 µm`, using fixed base lengths
`0.15 / 1.5 µm` and `mesh_scale` values `4`, `2` and `1`. It varies the same linear tolerances.
It records unsymmetrized, three-terminal discrete-reaction matrices. KPEX rejects
qualification without independent surface-charge evidence, which this backend does
not yet supply. Its refinement results remain useful diagnostics; `make all` must
stop at qualification rather than produce an accepted fit.

The FasterCap experiment uses manual refinement `0.0001953125`, initial maximum triangle
areas `16`, `8`, `4 µm²` and linear solver tolerances `1e-4`, `1e-6`, `1e-8`.
The adaptive refinement parameter stays fixed when varying the initial mesh. Inspect
recorded panel counts; nominal settings alone do not prove a refinement sequence.

## Pilot before the full matrix

`pilot-patterns.pb.json` is a `PatternSetSpecification` containing only the `6 × 8 µm`
case at the shared physical reference margin of `16 µm`. It permits a cheap first check before
running all eight shapes.
It is not enough to fit area, perimeter and a constant offset.

After generating the Palace workflow, run the pilot with its typed options:

```sh
kpex calibrate prepare --pdk sky130A \
  --patterns examples/calibration/sky130-overlap/pilot-patterns.pb.json \
  --out-dir overlap-pilot
kpex calibrate solve --manifest overlap-pilot/manifest.json \
  --solver palace --solver-options overlap-palace/options/mesh-coarse.pb.json \
  --jobs 1 --threads-per-job 1 --solver-timeout-seconds 900 \
  --out-dir overlap-pilot-coarse
```

Replace `mesh-coarse` with `mesh-medium` and `reference`, choosing a new output directory
for every run. Direct `calibrate solve` does not enforce a memory cap: run these commands
inside the same verified containment and process-tree guard as the generated workflow.

The two surface-placement probes use `surface-nearer.pb.json` and
`surface-farther.pb.json` in this directory. They multiply every enclosing clearance
by `0.75` or `1.25`, with the physical scene and reference solver controls unchanged.
Use either file as `--solver-options` with `--solver palace` and the same pilot
manifest, writing a fresh output directory. Their results are separate diagnostics
and do not replace the required refinement axes.

## Resource and acceptance limits

- Use the existing solver container with a verified `5 GiB` hard cap and disabled swap
- Run one solve at a time and request one thread per job
- Retain the process-tree RSS guard and wall-clock deadline, including during mesh export
- Preserve native output and checkpoints when a run fails or qualification rejects it
- Do not interpret a symmetric field-energy matrix as independent reciprocity evidence
- Require surface-charge reciprocity and agreement with field energy before accepting Palace evidence
- Keep coefficients unchanged if any required qualification or fit-budget check fails

The archived Palace pilot was `STABILIZED` for its finite zero-normal-flux problem
and `24 µm` physical reference margin, including the `0.4.1` rerun. That result
does not qualify the new grounded, padded workflow. Begin with fresh pilot evidence
and do not reuse an old acceptance result for the changed boundary conditions.
The retained KQCircuits pilot has a failed
domain solve and a qualification-reporting defect, detailed in the [pilot report](pilot-report.md).

The eight-shape Palace workflow has 80 solves. The FasterCap and KQCircuits workflows
have 56 each. Begin with the pilot and inspect its qualification report before extending
to the remaining shapes. A converged linear solve alone does not establish matrix accuracy or an acceptable coefficient fit.
Numerical agreement between solvers would still not validate the technology against silicon.

Once the pilot supports proceeding, individual runs and the complete workflow are available
inside the verified resource guard:

```sh
make -C overlap-palace solve-mesh-coarse
make -C overlap-palace all
```

The KQCircuits comparison uses `calibrate solve --solver kqcircuits` and the same
saved-manifest collection path. Successful execution and a symmetric-looking reaction
matrix do not replace the missing independent surface-charge check.

Palace documents the distinction between field energy and electric surface flux in its
[postprocessing guide](https://awslabs.github.io/palace/stable/guide/postprocessing/).
Surface-charge capacitance is obtained from electric flux divided by the recorded terminal
excitation voltage; the voltage must not be assumed to be `1 V`.


## Qualified eight-rectangle study

The [complete Palace overlap study](eight-rectangle-study.md) qualifies all eight
rectangles and reports an accepted six-training/two-holdout fit. Holdout errors are
`−0.517873 aF` and `+0.095719 aF`; the maximum absolute holdout error across numerical
refinement refits is `1.600957 aF`. The separate surface-placement and directed-charge
fits reach `3.469785 aF`. The fitting budget remains `10 aF`.

That study used Palace plugin `0.4.0` and the finite zero-normal-flux problem;
its archived workflow preserves those controls. Its errors do not transfer to the
grounded, padded workflow.
The `0.4.1` pilot recheck above establishes its own performance result. Neither study
changes the shipped `147.570 aF/µm²` coefficient or qualifies a whole PDK.

The [matched fixed-stack comparison](fixed-stack-comparison.md) records the first
grounded-enclosure cross-check and its remaining solver sensitivity. It does not
qualify the new workflow or replace shipped coefficients.

The companion [single-metal substrate study](../sky130-substrate/README.md)
uses the same rectangle sizes to fit the nominal `met1` substrate area and perimeter
terms, with no upper shielding plate.

## Export a candidate for review

Use the accepted overlap fit from a study whose complete solver artifacts you
retain. Supply the catalog used to prepare the nominal cases and the exact
study and qualification files recorded in the fit.

```sh
kpex calibrate export-candidate \
  --base-catalog /path/to/nominal/catalog.pb.json \
  --overlap-fit fit/fit-overlap.pb.json \
  --study study.pb.json \
  --qualification qualified/qualification.pb.json \
  --out-dir overlap-review
```

The exporter replays qualification and the fit without launching a solver.
The fit's case membership, roles, numerical eligibility decisions and results
must agree with replay. The comparison allows floating-point roundoff on
computed results. Keep the study's referenced collections, the preparations and scenes,
run manifests, checkpoints and native outputs covered by their artifact
records. A current solver backend and its protobuf schemas are needed to
read those files. Supply archives from a source you trust. Replay checks
numerical eligibility and consistency with the base catalog. It does not
authenticate the source of the solver files or establish agreement with
silicon measurements.

The export writes a standalone `overlap-review/review/catalog.pb.json`
and a protobuf JSON change report `overlap-review/review/overlap-change.pb.json`.
The original default remains selected unless you explicitly request the
review scenario. Select it with `--corner` when running 2.5D extraction.

```sh
kpex extract --pdk sky130A --2.5D --mode CC \
  --lvsdb /path/to/layout.lvsdb \
  --tech-catalog overlap-review/review/catalog.pb.json \
  --corner calibration-overlap-candidate
```

Only the directed overlap area coefficient in a new capacitance dataset
comes from the fit. The report ties that proposal to its base and candidate
technology selections and the fit, study and qualification digests. The
committed [eight-rectangle evidence](eight-rectangle-study.md) supports
historical fit replay from native CSVs. Export requires the complete study
archive referenced in those records.
