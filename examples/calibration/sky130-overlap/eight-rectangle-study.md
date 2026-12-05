# Qualified eight-rectangle SKY130 overlap study

Study for [#684](https://github.com/iic-jku/kpex/issues/684), recorded on 5 December 2026
with released `kpex 0.14.0`, `kpex-plugin-palace 0.4.0` and `kpex-plugin-gmsh 0.3.1`.
The subsequent `0.4.1` [pilot recheck](pilot-report.md) is a separate experiment;
its speedup is not a measurement of this complete study.

Results:

- All eight cases are `STABILIZED`
- The formal overlap fit is `ACCEPTED`
- All 16 placement probes pass the matrix checks

Primary field-energy measurements are independently checked against enclosing-surface
charge. The shipped coefficient remains `147.570 aF/µm²`. No fitted value has been installed.

Budgets:

- Numerical qualification: `max(2 aF, 2% of each reference entry)`
- Fit residual budget: `10 aF`

These are distinct checks and do not establish silicon accuracy.

## Geometry, fit and scope

Each case contains two equally sized, fully aligned rectangular plates: `A` on
`met1`, `B` on `met2`, and the explicit substrate conductor `subs`. Dimensions are
drawn width × length in micrometres. Six rectangles train the fit; the other two
remain excluded from fitting and from selecting its weights:

- Training: `2 × 4`, `2 × 10`, `4 × 4`, `4 × 10`, `6 × 8`, `6 × 12 µm`
- Held out: `3 × 9` and `5 × 6 µm`

The fitted model is `C(W,L) = c_A W L + c_P 2(W+L) + C_0`. Only `c_A` is a
candidate for the overlap table row. The perimeter coefficient and constant offset
describe finite plates in this experiment; they do not separately identify the
two directional fringe coefficients or conductor-corner capacitance.

The fitter solves an unweighted linear least-squares system using the six training
rows `[W L, 2(W+L), 1]`, with column scaling before
[`numpy.linalg.lstsq`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html).
Rank and the normalized design condition number are checked before accepting coefficients.

Prediction minus solver errors on the two holdouts are **−0.517873 aF** and
**+0.095719 aF**. The largest absolute holdout error across the formal refinement
refits is **1.600957 aF**. Across the separate surface-placement and directed-charge
diagnostic fits it is **3.469785 aF**. These answer different questions and are
reported separately below; neither a small residual nor solver agreement proves
the physical model accurate to that error on silicon.

The fitted area coefficient is `147.942231 aF/µm²`, versus the unchanged shipped
`147.570 aF/µm²`. The difference is smaller than the observed mesh-refinement
spread. Acceptance of this finite-rectangle fit is not a reason by itself to
replace the installed coefficient, nor does it qualify another table row or PDK.

All reference cases use a `24 µm` finite-domain margin and zero-normal-flux outer
boundary, polynomial order `3`, edge/maximum mesh lengths `0.3 / 3 µm`, and
potential-solver tolerance `1e-10`. Closed dielectric integration surfaces use
clearances lateral / below / above of `0.5 / 0.5 / 0.1 µm` for `A` and
`0.5 / 0.1 / 0.5 µm` for `B`. Substrate charge uses direct surface integration.
The native fixed-mesh error-estimator tolerance was `1e-6`, the `0.4.0` default;
adaptive refinement was disabled.

## Reference measurements

| Case | Role | Energy A–B (aF) | Charge −C[A,B] (aF) | Charge −C[B,A] (aF) | Max native charge reciprocity error (aF) | Max charge/energy discrepancy (aF) |
|---|---|---:|---:|---:|---:|---:|
| `plate_2x4` | training | 1476.853991 | 1487.315656 | 1488.847960 | 4.205557 | 16.188927 |
| `plate_2x10` | training | 3561.688040 | 3580.937691 | 3579.702130 | 6.022969 | 25.184295 |
| `plate_4x4` | training | 2763.149219 | 2773.250447 | 2774.908453 | 4.504047 | 16.282549 |
| `plate_4x10` | training | 6624.569575 | 6648.677754 | 6646.359617 | 9.151122 | 33.088490 |
| `plate_6x8` | training | 7807.928209 | 7832.229652 | 7830.429976 | 9.068003 | 33.243011 |
| `plate_6x12` | training | 11564.546594 | 11593.060218 | 11593.330250 | 9.622055 | 37.961434 |
| `plate_3x9` | held out | 4598.044862 | 4615.555693 | 4612.548222 | 6.062291 | 23.481708 |
| `plate_5x6` | held out | 4989.599548 | 5006.907816 | 5006.298102 | 6.130596 | 23.373350 |

## Direct versus enclosing-surface integration

Both integrations come from the same solved field. This diagnostic uses the recorded
native surface indices and excitation voltages. The enclosing surface stays inside
dielectric. The direct measurement samples the conductor boundary.

| Case | Direct reciprocity error (aF) | Enclosing reciprocity error (aF) | Direct charge/energy discrepancy (aF) | Enclosing charge/energy discrepancy (aF) |
|---|---:|---:|---:|---:|
| `plate_2x4` | 41.889013 | 4.205557 | 87.847814 | 16.188927 |
| `plate_2x10` | 71.182961 | 6.022969 | 164.366336 | 25.184295 |
| `plate_4x4` | 49.035577 | 4.504047 | 102.725095 | 16.282549 |
| `plate_4x10` | 83.240253 | 9.151122 | 195.303915 | 33.088490 |
| `plate_6x8` | 79.750331 | 9.068003 | 195.349759 | 33.243011 |
| `plate_6x12` | 92.882003 | 9.622055 | 219.583442 | 37.961434 |
| `plate_3x9` | 73.274443 | 6.062291 | 167.037866 | 23.481708 |
| `plate_5x6` | 60.341804 | 6.130596 | 137.381820 | 23.373350 |

## Native substrate reciprocity

Values below are positive coupling magnitudes, taken separately from the native matrix.
No averaging or symmetrization is applied.

| Case | Pair | Field energy (aF) | Charge −C[metal,subs] (aF) | Charge −C[subs,metal] (aF) | Absolute difference (aF) |
|---|---|---:|---:|---:|---:|
| `plate_2x4` | A–subs | 580.929806 | 584.693332 | 580.870870 | 3.822462 |
| `plate_2x4` | B–subs | 433.707251 | 437.902209 | 433.696651 | 4.205557 |
| `plate_2x10` | A–subs | 1182.024367 | 1187.959010 | 1181.936041 | 6.022969 |
| `plate_2x10` | B–subs | 779.953881 | 785.448183 | 780.001637 | 5.446546 |
| `plate_4x4` | A–subs | 882.826137 | 887.007611 | 882.699450 | 4.308160 |
| `plate_4x4` | B–subs | 583.734919 | 588.258235 | 583.754187 | 4.504047 |
| `plate_4x10` | A–subs | 1784.374640 | 1793.354952 | 1784.203830 | 9.151122 |
| `plate_4x10` | B–subs | 983.373843 | 990.822270 | 983.418324 | 7.403946 |
| `plate_6x8` | A–subs | 1985.949623 | 1994.891193 | 1985.823190 | 9.068003 |
| `plate_6x8` | B–subs | 1019.566613 | 1027.440329 | 1019.576013 | 7.864316 |
| `plate_6x12` | A–subs | 2787.629753 | 2797.077561 | 2787.455506 | 9.622055 |
| `plate_6x12` | B–subs | 1299.545347 | 1308.257958 | 1299.617048 | 8.640910 |
| `plate_3x9` | A–subs | 1358.101402 | 1364.072279 | 1358.009987 | 6.062291 |
| `plate_3x9` | B–subs | 825.773188 | 830.736184 | 825.754698 | 4.981486 |
| `plate_5x6` | A–subs | 1384.306464 | 1390.371546 | 1384.240949 | 6.130596 |
| `plate_5x6` | B–subs | 799.125246 | 804.591177 | 799.123086 | 5.468091 |

## Formal qualification

Every case is `STABILIZED` on all three required axes:

| Axis | Coarse-to-fine settings | Fixed controls |
| :--- | :--- | :--- |
| Linear-solver tolerance | `1e-6`, `1e-8`, `1e-10` | Mesh and `24 µm` margin |
| Initial mesh size | `mesh_scale = 2`, `1.5`, `1` | Size ratio `10`, order `3`, solver tolerance and `24 µm` margin |
| Domain margin | `8`, `12`, `16`, `24 µm` | Reference mesh and solver tolerance |

All matrix entries and both directions of the `A`–`B`, `A`–`subs` and `B`–`subs`
couplings are checked against `max(2 aF, 2% × |reference entry|)`. Both most recent
changes must pass. Earlier failed domain steps remain in the
[formal qualification report](evidence/palace-eight-rectangles/qualification.pb.json);
they were not dropped to obtain acceptance. This observed stabilization is not a
rigorous error bound at infinite domain size.

The [fit report](evidence/palace-eight-rectangles/fit-overlap.pb.json) is `ACCEPTED`
under its separate `10 aF` residual budget. That budget applies to reference and
refinement fits, not directly to each surface-charge/energy discrepancy below.

## Surface-placement sensitivity

Each probe changes every enclosure clearance by the stated factor and remeshes.
It leaves physical conductors unchanged. These are diagnostic probes, not a separately
qualified study.

| Case | Factor | A–B energy change (aF) | Max native energy change (aF) | Max native charge change (aF) | Matrix checks |
|---|---:|---:|---:|---:|---|
| `plate_2x4` | 0.75 | -2.055358 | 2.302445 | 9.614374 | pass |
| `plate_2x4` | 1.25 | 1.734712 | 1.959763 | 0.885703 | pass |
| `plate_2x10` | 0.75 | -3.372844 | 3.553940 | 18.096458 | pass |
| `plate_2x10` | 1.25 | 1.978811 | 2.350440 | 4.498883 | pass |
| `plate_4x4` | 0.75 | -2.556034 | 2.843252 | 11.630739 | pass |
| `plate_4x4` | 1.25 | 1.637277 | 1.838979 | 2.901482 | pass |
| `plate_4x10` | 0.75 | -3.617120 | 3.927448 | 26.750287 | pass |
| `plate_4x10` | 1.25 | 2.742738 | 2.893312 | 8.733964 | pass |
| `plate_6x8` | 0.75 | -4.357006 | 4.671144 | 25.993817 | pass |
| `plate_6x8` | 1.25 | 1.400950 | 1.672067 | 5.645781 | pass |
| `plate_6x12` | 0.75 | -4.265654 | 4.548506 | 27.415241 | pass |
| `plate_6x12` | 1.25 | 2.485944 | 2.749710 | 5.126013 | pass |
| `plate_3x9` | 0.75 | -3.030318 | 3.236920 | 15.142780 | pass |
| `plate_3x9` | 1.25 | 1.678274 | 2.116299 | 7.335354 | pass |
| `plate_5x6` | 0.75 | -3.024550 | 3.180925 | 16.833016 | pass |
| `plate_5x6` | 1.25 | 1.906916 | 2.229069 | 4.722963 | pass |

## Diagnostic fits across surface placements

Fits use only the six training rectangles. Both held-out rectangles remain excluded.
Only the formal fit report can establish acceptance under the full refinement checks.

| Measurement | Enclosure | Area (aF/µm²) | Perimeter (aF/µm) | Constant (aF) | Max training residual (aF) | 3×9 holdout error (aF) | 5×6 holdout error (aF) |
|---|---|---:|---:|---:|---:|---:|---:|
| field energy | reference | 147.942231 | 25.829207 | -16.814220 | 0.476756 | -0.517873 | 0.095719 |
| surface charge −C[A,B] | reference | 147.922775 | 26.737416 | -18.493776 | 2.818840 | 1.563451 | 0.504820 |
| surface charge −C[B,A] | reference | 148.035008 | 26.330599 | -12.861598 | 2.079670 | 3.469785 | 1.163731 |
| field energy | surface-nearer | 147.942120 | 25.730608 | -17.814743 | 0.625366 | -0.857451 | -0.052760 |
| surface charge −C[A,B] | surface-nearer | 148.033897 | 25.694817 | -12.278000 | 0.954924 | -2.641022 | 0.712339 |
| surface charge −C[B,A] | surface-nearer | 147.964726 | 25.882646 | -13.617565 | 1.807530 | -0.099687 | 2.856411 |
| field energy | surface-farther | 147.929266 | 25.895230 | -15.961208 | 1.036457 | -0.108654 | 0.105356 |
| surface charge −C[A,B] | surface-farther | 147.915158 | 26.907943 | -19.549949 | 3.228462 | 0.519833 | -0.349496 |
| surface charge −C[B,A] | surface-farther | 147.937462 | 26.837492 | -17.410056 | 3.374372 | 2.120100 | 0.825754 |

## Formal fit result

`ACCEPTED`

- Area coefficient: 147.942231 aF/µm²
- Perimeter coefficient: 25.829207 aF/µm
- Constant offset: -16.814220 aF
- Normalized design condition number: 20.139128
- Maximum training residual: 0.476756 aF

| Held-out case | Solver (aF) | Prediction (aF) | Error (aF) |
|---|---:|---:|---:|
| `plate_3x9` | 4598.044862 | 4597.526989 | -0.517873 |
| `plate_5x6` | 4989.599548 | 4989.695267 | 0.095719 |

| Axis | Setting | Area (aF/µm²) | Max training residual (aF) | 3×9 holdout error (aF) | 5×6 holdout error (aF) |
|---|---:|---:|---:|---:|---:|
| `LINEAR_SOLVER_TOLERANCE` | 1e-06 | 147.942231 | 0.476757 | -0.517872 | 0.095719 |
| `LINEAR_SOLVER_TOLERANCE` | 1e-08 | 147.942231 | 0.476756 | -0.517873 | 0.095719 |
| `INITIAL_MESH_SIZE` | 0.6 | 147.332536 | 2.668222 | 0.504146 | 1.600957 |
| `INITIAL_MESH_SIZE` | 0.45 | 147.849959 | 0.810893 | 0.515063 | 0.823535 |
| `DOMAIN_MARGIN` | 12 | 147.929992 | 0.262520 | 0.812498 | 0.473716 |
| `DOMAIN_MARGIN` | 16 | 147.965021 | 0.759653 | 0.317292 | 0.545670 |

## Resources for new guarded solves

- All 70 new solves completed successfully, without a guard stop
- Sum of guarded elapsed time: 194.037 minutes
- Peak sampled process-tree RSS: 3404.0 MiB
- Peak sampled cgroup working set: 4206.0 MiB
- Hard limit: `5 GiB`, with swap disabled
- One native solve and one thread at a time
- These totals exclude the reused 6 × 8 µm pilot and the separate estimator diagnostic


## Reproduction and evidence

The [recorded workflow](evidence/palace-eight-rectangles/workflow.pb.json) preserves
the tested `0.4.0` controls. From this example directory, generate the workflow with:

```sh
kpex calibrate makefile \
  --specification evidence/palace-eight-rectangles/workflow.pb.json \
  --out-dir overlap-palace-eight
```

Run the generated Makefile inside the existing guarded environment: verified total
`5 GiB` hard limit, swap disabled, one solve and one thread at a time. `make all`
runs the formal study and fit; individual targets allow inspection or retry of a
single stage. This is 64 formal study solves. The two surface-placement probes per
case are additional diagnostics, following the [placement-probe procedure](README.md#pilot-before-the-full-matrix).
For the recorded controls, use the archived
[`surface-nearer.pb.json`](evidence/palace-eight-rectangles/surface-nearer.pb.json) and
[`surface-farther.pb.json`](evidence/palace-eight-rectangles/surface-farther.pb.json)
instead of the newer convenience files in this directory.
The current convenience workflow uses the separately tested `0.4.1` estimator
setting; do not describe those newer controls as the ones used for this study.

The checked-in [evidence directory](evidence/palace-eight-rectangles) contains:

- Original protobuf workflow, study, qualification report and overlap fit report
- Native energy matrices, unsymmetrized surface flux, excitation voltages and typed
  terminal/surface mappings for all 64 formal runs and 16 placement probes
- [Resource receipts](evidence/palace-eight-rectangles/resources.txt) for the 70 new
  runs, excluding the ten reused pilot runs
- [SHA-256 hashes](evidence/palace-eight-rectangles/SHA256SUMS) of every included evidence file

Before publication, all source collection artifacts were verified. Qualification
and fitting were rerun from the complete saved archive and produced byte-identical
reports. The regression test recomputes reference, refinement and diagnostic fits
from these native CSVs without launching a solver.

This compact evidence is not a complete offline collection bundle. The original
collection paths and hashes are preserved in the study, while meshes, execution
checkpoints and full collections remain in the archived study. Requalifying requires
that complete archive or new runs from the workflow. No hash or execution receipt
was rewritten to make omitted artifacts appear present.

The native matrix convention is `−C[charge conductor, excited conductor]` for
positive pair coupling. Surface flux is divided by each recorded excitation voltage;
there is no assumed `1 V` excitation, averaging or symmetrization. Energy-matrix
symmetry is not independent reciprocity evidence.

Tested runtime: Python `3.12.3`, KLayout module `0.30.14` with its executable disabled,
Palace `v0.19.0-541-gbe4b5d36`, Gmsh Python `4.12.1.dev1`, Linux ARM64,
IIC-OSIC-TOOLS image `df6a8e5882c3177191e0ce61719ec3c6b53b18c9e1dfe441e2bbbf7d5316d73a`.
The independent evidence limitations of KQCircuits remain described in the
[pilot comparison](pilot-report.md#kqcircuitselmer-comparison); this study does not resolve them.
