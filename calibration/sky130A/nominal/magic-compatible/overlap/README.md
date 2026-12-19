# Qualify a SKY130 overlap experiment

This study for [#684](https://github.com/iic-jku/kpex/issues/684) compares
equally sized, fully aligned `sky130A` `met1` and `met2` plates.
The installed overlap coefficient remains `147.570 aF/µm²`.

The [grounded `Palace` study](grounded-rectangle-study.md) qualifies all
eight rectangles and fits `147.300 aF/µm²`. Keep the installed coefficient.
Changing the enclosing surfaces shifts the estimate by more than its
difference from the table, and applying only the area term increases
the production error on both holdouts.

Use the [grounded study workflow](evidence/palace-grounded-rectangles/workflow.pb.json)
for the `28 µm` stack margin and `0.603 µm` target edge size.
The examples below retain the original `16 µm` margin for comparisons
across solvers. The [grounded pilot](grounded-pilot.md) reached the
memory guard at that workflow's `0.30 µm` target edge size.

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
  --specification calibration/sky130A/nominal/magic-compatible/overlap/workflow-fastercap.pb.json \
  --out-dir overlap-fastercap
make -C overlap-fastercap help
```

For Palace, generate a separate output directory:

```sh
kpex calibrate makefile \
  --specification calibration/sky130A/nominal/magic-compatible/overlap/workflow-palace.pb.json \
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
  --specification calibration/sky130A/nominal/magic-compatible/overlap/workflow-kqcircuits.pb.json \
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
  --patterns calibration/sky130A/nominal/magic-compatible/overlap/pilot-patterns.pb.json \
  --out-dir overlap-pilot
kpex calibrate solve --manifest overlap-pilot/manifest.json \
  --solver palace --solver-options overlap-palace/options/mesh-coarse.pb.json \
  --jobs 1 --threads-per-job 1 --solver-timeout-seconds 900 \
  --out-dir overlap-pilot-coarse
```

The [original pilot](grounded-pilot.md#order-three-mesh-refinement)
also attempted `mesh-medium` and `reference` at `16 µm`. For the full
[grounded study](grounded-rectangle-study.md#reproduction), use its
own workflow and surface probes. Choose a fresh output directory for each run.
Direct `calibrate solve` does not enforce a memory cap. Use the same
verified containment and process-tree guard as for the generated workflow.

The two surface-placement probes use `surface-nearer.pb.json` and
`surface-farther.pb.json` in this directory. They multiply every enclosing clearance
by `0.75` or `1.25`, with the physical scene and reference solver controls unchanged.
Both files specify the original `0.30 µm` reference. To reproduce the
placement checks, set `mesh_scale` in copies of both files to `1.25`
for the [`16 µm` pilot](grounded-pilot.md#enclosing-surface-placement)
or `2` for the [`28 µm` pilot](grounded-pilot-28um.md#enclosing-surface-placement).
Use each copy as `--solver-options` with `--solver palace` and the matching
pilot manifest. These probes are separate diagnostics outside the required
refinement axes.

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
does not qualify the grounded, padded workflow. Review the
[grounded measurements](grounded-rectangle-study.md) separately.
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


## Earlier zero-normal-flux study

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

The companion [single-metal substrate study](../substrate/README.md)
uses the same rectangle sizes to fit the nominal `met1` substrate area and perimeter
terms, with no upper shielding plate.

## Export a candidate for review

List completed fits in a `CalibrationCandidateSpecification` and supply the
catalog used to prepare their nominal cases. Each fit input names its report
and the exact study and qualification report linked by the fit. Relative paths
are resolved beside this specification.

```json
{
  "schema_version": 1,
  "fits": [
    {
      "overlap_fit_path": "overlap/fit/fit-overlap.pb.json",
      "study_path": "overlap/study.pb.json",
      "qualification_path": "overlap/qualified/qualification.pb.json"
    },
    {
      "substrate_fit_path": "substrate/fit/fit-substrate.pb.json",
      "study_path": "substrate/study.pb.json",
      "qualification_path": "substrate/qualified/qualification.pb.json"
    }
  ]
}
```

```sh
kpex calibrate export-candidate \
  --base-catalog /path/to/nominal/catalog.pb.json \
  --specification candidate-specification.pb.json \
  --out-dir rectangle-review
```

The exporter replays qualification and each fit without launching a solver.
If replay fails, the diagnostic identifies the input by its position in
`fits` (starting at 1), the supplied report path and any available target IDs.
The positions follow the specification even when the exporter checks a
later overlap entry before a dependent fringe fit.

Each fit's case membership, roles, numerical eligibility decisions and results
must agree with replay. The comparison allows floating-point roundoff on
computed results. After verification, the exporter uses the coefficients
recorded in each accepted fit report.

Keep the study's referenced collections, the preparations and scenes,
run manifests, checkpoints and native outputs covered by their artifact
records. A current solver backend and its protobuf schemas are needed to
read those files. Supply archives from a source you trust. Replay checks
numerical eligibility and consistency with the base catalog. It does not
authenticate the source of the solver files or establish agreement with
silicon measurements.

The export writes a standalone `rectangle-review/review/catalog.pb.json`
and a protobuf JSON change report `rectangle-review/review/candidate.pb.json`.
The original default remains selected unless you explicitly request the
review scenario. Select it with `--corner` when running 2.5D extraction.

```sh
kpex extract --pdk sky130A --2.5D --mode CC \
  --lvsdb /path/to/layout.lvsdb \
  --tech-catalog rectangle-review/review/catalog.pb.json \
  --corner calibration-candidate
```

[`kpex technology diff`](../../../../../DEVELOPMENT.md#reviewing-technology-changes) lists
the changed rows and the added fit evidence of the review scenario against `nominal`.

The selected fit report determines which coefficients can change.

| Input | Applied values for an accepted fit |
| --- | --- |
| `overlap_fit_path` | Area capacitance in aF/µm² for the ordered upper and lower layers |
| `substrate_fit_path` | Area capacitance in aF/µm² and perimeter capacitance in aF/µm |
| `sidewall_fit_path` | Full facing-pair numerator in aF and signed separation offset in µm |
| `fringe_fit_path` | Both ordered edge-to-receiver capacitances in aF/µm together |

For a sidewall or directional fringe study, use the same three paths per
entry as in the example, with the corresponding fit field from the table.
The exporter checks the fixed overlap used to fit both fringe rows against
the final candidate. A different overlap changes the area subtraction and
the fringe integral. Repeat the dependent fit before proposing those rows.

A completed rejection retains its nominal rows and records the diagnostics.
All inputs must resolve to the same nominal technology selection. Two fit
inputs that claim the same table row cause the entire export to fail, even
when one would retain that row.

The report records the base and candidate selections, the specification
digest, and each fit's decision, evidence digests and row values. The
[grounded study](grounded-rectangle-study.md#offline-replay) includes the
collections and specification needed for export. The earlier
[zero-normal-flux study](eight-rectangle-study.md) supports historical
fit replay from native CSVs.

## Refitting fringe with a proposed overlap

With no `--overlap-input`, `fit-fringe` reads the fixed overlap row from
the prepared technology. A changed overlap coefficient also changes the
fringe integral. To refit against an accepted overlap from the same
nominal technology and stack, reuse the qualified fringe fields.
No geometry or dielectric parameter has changed.

Save the overlap entry from the candidate specification as a standalone
`CalibrationFitInput`, here called `overlap-input.pb.json`. Its three paths
are relative to this file.

```json
{
  "overlap_fit_path": "overlap/fit/fit-overlap.pb.json",
  "study_path": "overlap/study.pb.json",
  "qualification_path": "overlap/qualified/qualification.pb.json"
}
```

Use the original fringe holdouts and budget. This example assumes a
held-out offset of −0.92 µm and a 10 aF residual budget.

```sh
kpex calibrate fit-fringe \
  --study fringe/study.pb.json \
  --qualification fringe/qualified/qualification.pb.json \
  --overlap-input overlap-input.pb.json \
  --validation-offsets-um -0.92 --residual-budget-f 1e-17 \
  --out-dir fringe/refit
```

Include the overlap entry and a `fringe_fit_path` entry for
`fringe/refit/fit-fringe.pb.json` in the candidate specification.
The order is immaterial. The refit records the exact overlap fit,
qualification and study digests. The exporter requires all three to match
and checks the ordered layer and process-profile bindings. A numerically
equal value from different evidence cannot replace that dependency.

The dependent fit and the candidate table use the same recorded overlap
coefficient, converted to aF/µm². Fringe replay requires the fixed coefficient
and geometry, including the overlap width, to match exactly. Both directional
weights are computed from the arctangent integral and can differ by roundoff
across platforms.

Fringe acceptance is conditional on the fixed overlap. The fringe
residuals and refinement comparisons do not quantify uncertainty in
the upstream overlap coefficient.

## Comparing held-out layouts

For each holdout, `export-candidate` builds the drawn conductors on the
preparation grid and runs the production `KPEX/2.5D` extractor in `CC`
mode with the nominal catalog and the final assembled scenario. Both use the
study's fringe scale mode and technology side halo. The report records the
geometry, layer bindings, solver settings and validation dimensions.

When a fringe fit depends on an overlap fit, compare their
`holdout_comparisons` before adopting the rows. Each
`boundary_conditions.outer_boundary` records whether the solver reference
used an open domain, a grounded enclosure or a zero-normal-flux boundary.
Export allows these assumptions to differ across fits.

Multiply `domain_margin_grid` by `units.grid_numerator / units.grid_denominator`
to get the reference's physical stack margin in µm. Check `solver_options`
for any additional numerical exterior padding. The separate
`technology_side_halo_um` records the `KPEX/2.5D` search range.

Rectangle studies use the held-out shapes. Wire and fringe studies include
both the independent lengths and all lengths at the held-out gaps or signed
lateral offsets. A layout held out on both dimensions appears once with
both roles. The report includes the mutual coupling and both substrate
couplings for two conductors, and the substrate coupling for a single plate.

Each circuit coupling is compared separately with the negative off-diagonal
of the primary native Maxwell matrix in each direction. The row identifies
the charge conductor. Residuals are prediction minus solver coupling in F.
A missing circuit branch contributes zero. The `below_resolution` flag marks
solver values at or below the study's absolute floor in magnitude.

For directions tracked during qualification, `maximum_refinement_change_f`
is the largest absolute change over the last two steps of each refinement
axis. It measures observed sensitivity. `numerical_allowance_f` gives the
qualification threshold. Both fields are absent for untracked directions.

The fit decision and `residual_budget_f` concern the fitted study geometries.
The production model omits finite-length end corrections and the other
nuisance terms of the fit, so an accepted fit can
still have large extraction residuals. Review these separately before adopting
a coefficient. If extraction fails, the command publishes no review bundle.
