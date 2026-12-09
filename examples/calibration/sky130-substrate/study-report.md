# SKY130 `met1`–substrate study

Study for [#684](https://github.com/iic-jku/kpex/issues/684), using released `kpex 0.14.0`,
`kpex-plugin-palace 0.4.1` and `kpex-plugin-gmsh 0.3.1`.

All 8 cases are numerically `STABILIZED`.
The formal `fit-substrate` result is **`REJECTED`** against the unchanged **10 aF** budget.

Reference holdout errors, prediction minus the solver value:

- `plate_3x9`: **-7.324868 aF** (-0.373470%)
- `plate_5x6`: **-15.709381 aF** (-0.795037%)

The largest training residual is **11.061444 aF**, and the `5 × 6 µm` holdout
also exceeds the declared budget. The maximum holdout-error shift across the formal
numerical refits is **0.915737 aF**. The residual persists with mesh, domain, linear
tolerance and surface-placement changes. This suggests a limitation of the fitted
area/perimeter/constant approximation over these dimensions, rather than a failure
of the linear solve. It does not rule out untested systematic model errors.

Keep this candidate rejected. A follow-up should establish a suitable dimensional
applicability range or review the approximation against independently chosen patterns
before considering coefficient promotion. The study does not justify relaxing its budget.

## Model and applicability

Each pattern is one isolated rectangular `met1` conductor above the explicit `subs`
reference in the nominal `sky130A` physical stack. There is no upper shielding plate.
Six independently varied rectangles train the model; the `3 × 9` and `5 × 6 µm`
rectangles remain held out, including when numerical settings are refitted.

`C(W,L) = c_A W L + c_P 2(W+L) + C_0`

The implementation solves unweighted linear least squares with column scaling using
[`numpy.linalg.lstsq`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html).
Area, perimeter and constant are algebraically identifiable for this rectangle set.
Full matrix rank does not establish that the fitted parameters isolate the physical
parallel-plate and fringe contributions.
The intended table parameters are substrate area and perimeter capacitance. The
finite-pattern fitted values must pass the physical check below before they can
be interpreted as those table coefficients. The signed constant
offset describes finite-pattern behavior and is never a technology-table coefficient.

The studied widths are `2–6 µm` and lengths `4–12 µm`. This does not establish accuracy
for minimum-width routing, other conductor environments, other layers or process corners.
Qualification assesses numerical evidence for this electrostatic model, not silicon measurements.

| Parameter | Fitted | Shipped, unchanged |
| :--- | ---: | ---: |
| Area (aF/µm²) | 30.149892 | 26.009 |
| Perimeter (aF/µm) | 42.103087 | 36.253 |
| Constant offset (aF) | 129.456303 | Not a table parameter |

No fitted value has been installed. The existing coefficients remain the production defaults.

## Physical area-capacitance check

The retained [resolved scene](evidence/palace-eight-rectangles/reference-scene.pex25d.scene.pb)
and its [text input](evidence/palace-eight-rectangles/reference.pex25d) put the substrate
surface at `z = −0.1 µm` and the `met1` bottom at `z = 1.3761 µm`.
Their separation is therefore **h = 1.4761 µm**. With no `poly` or `li1` conductor
in this pattern, the vertical dielectric sequence under the plate is:

| Dielectric | Thickness (µm) | Relative permittivity |
| :--- | ---: | ---: |
| `fox` | 0.4262 | 4.632 |
| `psg` | 0.6099 | 3.9 |
| `lint` on the field | 0.0750 | 7.3 |
| `nild2` above that film | 0.3650 | 4.05 |

For infinite parallel plates, the layers act as capacitors in series:

`c_parallel = ε₀ / Σᵢ(tᵢ / kᵢ) = 25.385140 aF/µm²`,

using `ε₀ = 8.8541878128 aF/µm`. Even replacing every dielectric except `lint`
with the largest remaining permittivity, `k = 4.632`, gives only

`c_parallel ≤ ε₀ / [(h − 0.075 µm)/4.632 + 0.075 µm/7.3] = 28.310146 aF/µm²`.

The fitted **30.149892 aF/µm²** exceeds this conservative parallel-plate bound.
This bounds the asymptotic area coefficient, not the total capacitance per area
of a finite plate, which also includes fringing fields. It rules out interpreting
this fit's `c_A` as the stack's pure area capacitance. The training widths have
only **W/h = 1.35–4.06**, and the fitted area contribution accounts for only
**28–57%** of their total coupling. Width-dependent fringing can consequently
be absorbed into the fitted area term despite a full-rank design matrix.

The empirical narrow-line expression of Sakurai and Tamaru contains an apparent
width coefficient `1.15 ε/h`.[^sakurai-tamaru] Applying that factor to this stack's
series-equivalent permittivity gives about **29.19 aF/µm²**, illustrating why a
finite-width fit can exceed the parallel-plate coefficient. This homogeneous-line
approximation is a qualitative cross-check, not an independent prediction or
acceptance criterion for these finite rectangles and layered dielectrics.

The same rectangle sizes worked better for `met1`–`met2` overlap, where the gap
is only **0.27 µm** and the training widths have **W/h = 7.4–22.2**. Reusing the
sizes does not establish equivalent physical identifiability for substrate fitting.
The next substrate study in [#684](https://github.com/iic-jku/kpex/issues/684) should
include independently varied wide plates with **both W and L much larger than
1.4761 µm**, for example dimensions beginning around `10 h` and increasing further.
Check convergence of `c_A` toward the series-layer value, retain separate narrow
patterns and holdouts, and establish the applicability of the perimeter model.
Keep the existing memory guard and qualify the coarsest affordable wide-plate
pilot before expanding the study. No budget or shipped coefficient changes follow
from this diagnostic.

[^sakurai-tamaru]: T. Sakurai and K. Tamaru, “Simple formulas for two- and
    three-dimensional capacitances,” *IEEE Transactions on Electron Devices*,
    ED-30(2), 183–185 (1983), [doi:10.1109/T-ED.1983.21093](https://doi.org/10.1109/T-ED.1983.21093).
    The narrow-line formula is also reproduced in
    [T. Wada's lecture, slide 14](https://www.ieee-jp.org/section/kansai/chapter/sscs/20011017/wada.pdf#page=14).

## Solver sensitivity

The table below gives the largest change from the reference fit across the numerical
settings included in the formal refits. These are observed sensitivities, not confidence
intervals. The domain refits use `12` and `16 µm` against the `24 µm` reference.
The earlier `8 µm` level remains in the qualification evidence below.

| Axis | Max area change (aF/µm²) | Max perimeter change (aF/µm) | Max 3×9 holdout-error change (aF) | Max 5×6 holdout-error change (aF) |
| :--- | ---: | ---: | ---: | ---: |
| `LINEAR_SOLVER_TOLERANCE` | 2.42376e-08 | 4.96482e-08 | 4.2152e-07 | 1.15471e-07 |
| `INITIAL_MESH_SIZE` | 0.0163263 | 0.0731853 | 0.285693 | 0.391486 |
| `DOMAIN_MARGIN` | 0.375515 | 0.142039 | 0.326131 | 0.915737 |

The largest absolute holdout error across formal numerical refits is **16.625118 aF**.

## Parameter resolution at the fit budget

The fitter also bounds each parameter’s response when every training observation can
vary independently by up to the declared 10 aF residual budget. This is a deterministic
sensitivity bound, separate from the measured numerical-refinement changes above.

- Area response: 1.185345 aF/µm²
- Perimeter response: 3.270474 aF/µm
- Constant-offset response: 41.522989 aF

## Reference measurements

| Case | Role | Energy A–subs (aF) | Charge −C[A,subs] (aF) | Charge −C[subs,A] (aF) | Max native charge reciprocity error (aF) | Max charge/energy discrepancy (aF) |
|---|---|---:|---:|---:|---:|---:|
| `plate_2x4` | training | 866.196839 | 865.690122 | 866.123450 | 0.433328 | 0.506716 |
| `plate_2x10` | training | 1734.932590 | 1734.069577 | 1734.878435 | 0.808858 | 0.863013 |
| `plate_4x4` | training | 1293.722426 | 1294.479131 | 1293.610050 | 0.869081 | 0.756705 |
| `plate_4x10` | training | 2524.743306 | 2525.602372 | 2524.606705 | 0.995667 | 0.859066 |
| `plate_6x8` | training | 2765.666975 | 2766.925960 | 2765.544468 | 1.381492 | 1.258985 |
| `plate_6x12` | training | 3804.898225 | 3805.867743 | 3804.779655 | 1.088088 | 0.969518 |
| `plate_3x9` | held out | 1961.302351 | 1960.237391 | 1961.186379 | 0.948988 | 1.064960 |
| `plate_5x6` | held out | 1975.930365 | 1977.152687 | 1975.863929 | 1.288758 | 1.222321 |

## Direct versus enclosing-surface integration

Both integrations come from the same solved field. This diagnostic uses the recorded native surface indices and excitation voltages. The enclosing surface stays inside dielectric; the direct measurement samples the conductor boundary.

| Case | Direct reciprocity error (aF) | Enclosing reciprocity error (aF) | Direct charge/energy discrepancy (aF) | Enclosing charge/energy discrepancy (aF) |
|---|---:|---:|---:|---:|
| `plate_2x4` | 54.580989 | 0.433328 | 54.654378 | 0.506716 |
| `plate_2x10` | 93.718637 | 0.808858 | 93.772793 | 0.863013 |
| `plate_4x4` | 66.147269 | 0.869081 | 66.259645 | 0.756705 |
| `plate_4x10` | 103.300339 | 0.995667 | 103.436941 | 0.859066 |
| `plate_6x8` | 98.415780 | 1.381492 | 98.538288 | 1.258985 |
| `plate_6x12` | 120.951864 | 1.088088 | 121.070435 | 0.969518 |
| `plate_3x9` | 93.646737 | 0.948988 | 93.762709 | 1.064960 |
| `plate_5x6` | 82.223775 | 1.288758 | 82.290212 | 1.222321 |

## Formal qualification

Each entry lists the maximum change divided by its numerical allowance at each
successive refinement step. Values at or below `1` pass that comparison.

| Case | Status | Mesh steps | Linear-tolerance steps | Domain steps |
| :--- | :--- | :--- | :--- | :--- |
| `plate_2x4` | `STABILIZED` | 0.105288, 0.128818 | 0.000106, 0.000001 | 0.394113, 0.111420, 0.062898 |
| `plate_2x10` | `STABILIZED` | 0.076686, 0.131213 | 0.000286, 0.000001 | 0.543311, 0.162247, 0.099087 |
| `plate_4x4` | `STABILIZED` | 0.098947, 0.084346 | 0.000249, 0.000002 | 0.487119, 0.136996, 0.079036 |
| `plate_4x10` | `STABILIZED` | 0.071867, 0.045694 | 0.000156, 0.000001 | 0.637241, 0.204461, 0.124049 |
| `plate_6x8` | `STABILIZED` | 0.037057, 0.093506 | 0.000068, 0.000001 | 0.660432, 0.215673, 0.133111 |
| `plate_6x12` | `STABILIZED` | 0.038485, 0.096290 | 0.000185, 0.000001 | 0.727264, 0.246287, 0.156152 |
| `plate_3x9` | `STABILIZED` | 0.095951, 0.128140 | 0.000372, 0.000002 | 0.588844, 0.178895, 0.102323 |
| `plate_5x6` | `STABILIZED` | 0.050477, 0.095607 | 0.000115, 0.000001 | 0.587096, 0.185214, 0.103336 |

## Surface-placement sensitivity

Each probe changes every enclosure clearance by the stated factor and remeshes. It leaves physical conductors unchanged. These are diagnostic probes, not a separately qualified study.

| Case | Factor | A–subs energy change (aF) | Max native energy change (aF) | Max native charge change (aF) | Matrix checks |
|---|---:|---:|---:|---:|---|
| `plate_2x4` | 0.75 | -0.166311 | 0.166311 | 0.793825 | pass |
| `plate_2x4` | 1.25 | 0.311191 | 0.311191 | 0.442284 | pass |
| `plate_2x10` | 0.75 | -0.063963 | 0.063963 | 3.342498 | pass |
| `plate_2x10` | 1.25 | 0.359469 | 0.359469 | 0.445279 | pass |
| `plate_4x4` | 0.75 | -0.335569 | 0.335569 | 0.481203 | pass |
| `plate_4x4` | 1.25 | 0.482371 | 0.482371 | 0.862280 | pass |
| `plate_4x10` | 0.75 | -0.293289 | 0.293289 | 1.921713 | pass |
| `plate_4x10` | 1.25 | 0.330236 | 0.330236 | 1.736623 | pass |
| `plate_6x8` | 0.75 | -0.071003 | 0.071003 | 1.048888 | pass |
| `plate_6x8` | 1.25 | 0.375631 | 0.375631 | 1.415605 | pass |
| `plate_6x12` | 0.75 | 0.164004 | 0.164004 | 3.207953 | pass |
| `plate_6x12` | 1.25 | 0.369487 | 0.369487 | 1.544831 | pass |
| `plate_3x9` | 0.75 | 0.037544 | 0.037544 | 2.691948 | pass |
| `plate_3x9` | 1.25 | 0.767453 | 0.767453 | 1.008346 | pass |
| `plate_5x6` | 0.75 | 0.094621 | 0.094621 | 1.076059 | pass |
| `plate_5x6` | 1.25 | 0.360410 | 0.360410 | 1.360090 | pass |

## Diagnostic fits across surface placements

Fits use only the six training rectangles. Both held-out rectangles remain excluded. Only the formal fit report can establish acceptance under the full refinement checks.

| Measurement | Enclosure | Area (aF/µm²) | Perimeter (aF/µm) | Constant (aF) | Max training residual (aF) | 3×9 holdout error (aF) | 5×6 holdout error (aF) |
|---|---|---:|---:|---:|---:|---:|---:|
| field energy | reference | 30.149892 | 42.103087 | 129.456303 | 11.061444 | -7.324868 | -15.709381 |
| surface charge −C[A,subs] | reference | 30.212112 | 41.994783 | 130.352556 | 11.569059 | -6.283025 | -16.551549 |
| surface charge −C[subs,A] | reference | 30.147966 | 42.106292 | 129.341925 | 11.042363 | -7.298349 | -15.744585 |
| field energy | surface-nearer | 30.154184 | 42.105518 | 129.124345 | 10.962019 | -7.520144 | -15.953721 |
| surface charge −C[A,subs] | surface-nearer | 30.127624 | 42.329453 | 126.831997 | 10.805560 | -6.744613 | -16.320052 |
| surface charge −C[subs,A] | surface-nearer | 30.149774 | 42.111125 | 129.014102 | 10.978316 | -7.517157 | -16.009961 |
| field energy | surface-farther | 30.150999 | 42.099353 | 129.879692 | 11.060604 | -7.728672 | -15.695353 |
| surface charge −C[A,subs] | surface-farther | 30.164264 | 42.041420 | 130.081444 | 11.076700 | -7.735066 | -15.871974 |
| surface charge −C[subs,A] | surface-farther | 30.149658 | 42.101186 | 129.780668 | 11.038946 | -7.720627 | -15.722186 |

The maximum absolute holdout error across the separate placement and directed-charge diagnostic fits is **16.551549 aF**.


## Formal fit result

`REJECTED`

- Case 'plate_4x10' exceeds the declared residual budget
- Case 'plate_6x8' exceeds the declared residual budget
- Case 'plate_6x12' exceeds the declared residual budget
- Case 'plate_5x6' exceeds the declared residual budget
- LINEAR_SOLVER_TOLERANCE at 1e-06: Maximum absolute residual 1.57094e-17 F exceeds the declared budget 1e-17 F
- LINEAR_SOLVER_TOLERANCE at 1e-08: Maximum absolute residual 1.57094e-17 F exceeds the declared budget 1e-17 F
- INITIAL_MESH_SIZE at 0.6: Maximum absolute residual 1.61009e-17 F exceeds the declared budget 1e-17 F
- INITIAL_MESH_SIZE at 0.45: Maximum absolute residual 1.53876e-17 F exceeds the declared budget 1e-17 F
- DOMAIN_MARGIN at 12: Maximum absolute residual 1.66251e-17 F exceeds the declared budget 1e-17 F
- DOMAIN_MARGIN at 16: Maximum absolute residual 1.61836e-17 F exceeds the declared budget 1e-17 F

- Area coefficient: 30.149892 aF/µm²
- Perimeter coefficient: 42.103087 aF/µm
- Constant offset: 129.456303 aF
- Normalized design condition number: 20.139128
- Maximum training residual: 11.061444 aF

| Held-out case | Solver (aF) | Prediction (aF) | Error (aF) |
|---|---:|---:|---:|
| `plate_3x9` | 1961.302351 | 1953.977483 | -7.324868 |
| `plate_5x6` | 1975.930365 | 1960.220984 | -15.709381 |

| Axis | Setting (µm for mesh/domain, dimensionless for tolerance) | Area (aF/µm²) | Perimeter (aF/µm) | Max training residual (aF) | 3×9 holdout error (aF) | 5×6 holdout error (aF) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `LINEAR_SOLVER_TOLERANCE` | 1e-06 | 30.149892 | 42.103087 | 11.061443 | -7.324867 | -15.709381 |
| `LINEAR_SOLVER_TOLERANCE` | 1e-08 | 30.149892 | 42.103087 | 11.061444 | -7.324868 | -15.709381 |
| `INITIAL_MESH_SIZE` | 0.6 | 30.166218 | 42.176273 | 11.055504 | -7.610561 | -16.100867 |
| `INITIAL_MESH_SIZE` | 0.45 | 30.144768 | 42.126756 | 11.108520 | -7.445314 | -15.387560 |
| `DOMAIN_MARGIN` | 12 | 29.774377 | 41.961048 | 11.699560 | -7.650999 | -16.625118 |
| `DOMAIN_MARGIN` | 16 | 29.999589 | 42.059978 | 11.413204 | -7.470508 | -16.183590 |

## Resource use

- All 80 solves completed successfully without a guard stop
- Sum of guarded elapsed time: 47.768 minutes
- Peak sampled process-tree RSS: 2905.6 MiB
- Peak sampled cgroup working set: 3502.5 MiB
- Peak sampled total cgroup memory: 5119.8 MiB, effectively the 5 GiB cap
- Hard limit: 5 GiB, with swap disabled
- One native solve and one thread at a time
- These totals include the pilot

The `memory.events` `max` counter increased in six runs: `plate_4x10` reference,
and `plate_6x12` reference, both linear-tolerance runs and both surface-placement
probes. The hard limit was encountered even though there was no OOM, OOM kill or
guard stop. The lower working-set peak is consistent with reclaiming file-backed
cache under that limit; the receipts do not provide a complete memory-category
breakdown. Reproduction at 5 GiB therefore has limited total-memory headroom.

The run setup recorded `kpex-plugin-palace 0.4.1`. The retained typed solver
identity proves Palace `v0.19.0-541-gbe4b5d36`, but does not record the plugin
version or source revision. The older `kpex-palace-0.4.0-release/venv` directory
name neither proves nor contradicts the installed plugin version. Treat the
plugin version as execution-context provenance, not independently verifiable
per-run evidence from this compact bundle.

## Reproduction and retained evidence

Use the [workflow instructions](README.md) to generate the repeatable Makefile and
run the formal 64-solve study plus 16 independent surface-placement probes.
The recorded study used single-case preparations with the same typed geometry and
solver settings, so the pilot could qualify before expanding to the other seven cases.

The [evidence bundle](evidence/palace-eight-rectangles) includes the original protobuf
workflow, study, qualification and fit reports, native energy and surface-flux CSVs,
excitation voltages and typed terminal/surface mappings for all 80 runs, resource
receipts, and SHA-256 checksums. No directed values were averaged or symmetrized.

The compact bundle supports direct recomputation of the published fits. Meshes,
execution checkpoints and complete collections remain in the durable full-study archive.
Requalification requires that archive or new runs from the workflow. Original collection
paths and hashes are preserved; the compact bundle is not a complete offline collection.

Numerical qualification uses `max(2 aF, 2% × |reference entry|)`. The separate fit budget
is `10 aF`. Primary measurements are field energy; independent directed charge uses
an enclosing dielectric surface around `A` and direct integration at `subs`.
The outer boundary has zero normal flux, with a reference domain margin of `24 µm`.
The surface-placement probes are diagnostics, not separately qualified fits.

Runtime: Python `3.12.3`, KLayout module `0.30.14` with its executable disabled,
Palace `v0.19.0-541-gbe4b5d36`, Gmsh Python `4.12.1.dev1`, Linux ARM64,
IIC-OSIC-TOOLS image `df6a8e5882c3177191e0ce61719ec3c6b53b18c9e1dfe441e2bbbf7d5316d73a`.
