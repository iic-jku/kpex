# Grounded `sky130A` overlap pilot at a `28 µm` stack margin

**The aligned `6 × 8 µm` rectangle passes all four numerical checks at
`28 µm` physical margin with the revised mesh series.** The original
`0.90 µm` mesh fails the charge checks. One stabilized rectangle cannot
establish an overlap coefficient or qualify the [original workflow](workflow-palace.pb.json).

The [margin series](grounded-pilot.md#larger-physical-margins-at-a-fixed-coarse-mesh)
supplies `coarse-28` as the `0.60 µm` reference. The mesh checks keep the
aligned `6 × 8 µm` plates on `met1` (`A`) and `met2` (`B`), a grounded exterior
with `16 µm` padding, polynomial order `3` and linear solver tolerance `1e-10`.
Maximum element size is ten times the target edge length.

## Mesh checks

Couplings are positive magnitudes in aF. The charge columns use enclosing
surfaces and list the charge conductor first. The last two columns give
the largest ratio of error to [allowance](grounded-pilot.md#order-three-couplings-and-charge-checks)
across the native matrix entries.
Values above `1` fail.

| Edge (µm) | `A`–`B` energy | `B`–`subs` energy | `B ← subs` charge | `subs ← B` charge | Reciprocity | Charge vs energy |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.90 | 7898.126 | 926.658 | 950.273 | 926.673 | 1.242 | 1.274 |
| 0.75 | 7876.472 | 925.433 | 941.389 | 925.415 | 0.848 | 0.862 |
| 0.675 | 7852.181 | 925.582 | 934.162 | 925.605 | 0.458 | 0.464 |
| 0.60 | 7829.611 | 924.365 | 927.056 | 924.419 | 0.142 | 0.272 |

The [initial series](evidence/palace-28um/initial-study.pb.json) used
`0.90 → 0.75 → 0.60 µm`. Both changes passed across all 16 tracked entries.
The largest fractions of the allowance were `0.479` and `0.773`. The
[rejection](evidence/palace-28um/initial-qualification.pb.json) comes from
the `0.90 µm` matrix. Its `B`–`subs` directions differ by `23.599 aF`
against `19.005 aF` allowed. The `B ← subs` charge estimate differs from
energy by `23.615 aF` against `18.533 aF` allowed.

The finer `0.525 µm` attempt (`sharp-28`, 143,226 tetrahedra) stopped after
`46.806 s` when the sampled working set reached `4662.5 MiB`, above the
`4608 MiB` guard threshold. The `5 GiB` hard limit and disabled swap were
unchanged. No new out-of-memory kill was recorded. The checkpoint remains
`RUNNING` and no partial matrix enters either study.

The [second series](evidence/palace-28um/study.pb.json) adds a post hoc
check at `0.675 µm` after that stop. It reuses the already passing endpoints
at `0.75` and `0.60 µm`. Both new steps pass the unchanged limits, reaching
`0.424` and `0.383` of the allowance. No finer result bounds the remaining
discretization error.

Across that interval the `A`–`B` energy coupling changes by `46.862 aF`.
The two charge estimates change by `105.590` and `96.661 aF`. Passing the
relative mesh checks gives no `10 aF` bound on a fit residual.

## Numerical qualification

The [revised report](evidence/palace-28um/qualification.pb.json) checks
16 entries per step using the unchanged `2 aF` floor and `2%` relative
limit. All four series end at the same run. Each number in the last
column is the largest absolute change divided by its own allowance.

| Control | Successive values | Largest fraction of allowance |
| --- | --- | --- |
| Edge size (µm) | 0.75, 0.675, 0.60 | 0.424, 0.383 |
| Physical margin (µm) | 16, 20, 24, 28 | 1.262, 0.898, 0.720 |
| Linear solver tolerance | `1e-6`, `1e-8`, `1e-10` | 0.00036, <0.00001 |
| Exterior padding (µm) | 4, 8, 12, 16 | 0.609, 0.480, 0.336 |

The first margin step fails on `B`–`subs` in both directions for both
derivations. The final two steps pass. The linear tolerance and exterior
padding checks use the new physical window. No smaller-window result
enters either series.

## Enclosing-surface placement

At `0.60 µm` target edge size, scale all enclosing-surface clearances
together. The physical conductors stay fixed. Each placement generates
a new mesh, so the comparison includes the effects of remeshing.
The two additional runs stay outside the qualification study.

| Clearance factor | `A`–`B` energy (aF) | `A ← B` charge (aF) | `B ← A` charge (aF) | `B`–`subs` reciprocity error (aF) |
| ---: | ---: | ---: | ---: | ---: |
| 0.75 | 7856.302 | 7896.765 | 7890.575 | 25.029 |
| 1.00 | 7829.611 | 7817.394 | 7824.870 | 2.636 |
| 1.25 | 7818.449 | 7810.730 | 7808.344 | 2.873 |

The nearer placement exceeds the `18.998 aF` reciprocity allowance and
fails the charge versus energy check. The other two pass. Across these
three meshes the mutual energy coupling spans `37.853 aF` and the two
charge estimates span `86.035` and `82.231 aF`. The nominal placement
alone cannot establish accuracy at the scale of the fit budget.

## Smallest and largest training rectangles

Use the same stack, controls and nominal surface clearances with the
`plate_2x4` and `plate_6x12` patterns from the workflow. These measurements
test both endpoints of the revised mesh series on other geometries.
They do not supply a second change or qualify either rectangle.

| Rectangle (µm) | Edge (µm) | `A`–`B` energy (aF) | Reciprocity | Charge vs energy | Peak tree RSS (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2 × 4 | 0.75 | 1499.414 | 1.010 | 1.041 | 2546.3 |
| 2 × 4 | 0.60 | 1484.325 | 0.077 | 0.313 | 3105.9 |
| 6 × 12 | 0.75 | 11655.859 | 0.554 | 0.570 | 3134.4 |
| 6 × 12 | 0.60 | 11593.273 | 0.064 | 0.258 | 3810.7 |

For the small rectangle at `0.75 µm` both substrate pairs fail
reciprocity. The `A`–`subs` error is `11.820 aF` against `11.706 aF`
allowed. The `B`–`subs` error is `8.293 aF` against `8.210 aF`.
The finer endpoint passes. The large rectangle passes both matrix checks
at both endpoints but its mutual energy coupling changes by `62.586 aF`.

The rejected small-rectangle matrix rules out applying this pilot mesh
series unchanged to every case. The [common mesh study](common-mesh.md)
qualified three training rectangles using a revised series starting at
`0.675 µm`. The [eight-rectangle study](grounded-rectangle-study.md)
uses a shared `0.603 µm` reference after a mesh export failed at `0.60 µm`.

## Reproduction

Use the [original pilot commands](README.md#pilot-before-the-full-matrix)
and [software and resource limits](grounded-pilot.md#offline-replay).
Change only `domain_margin_um` to `"28"` for the common preparation.
Start with the `mesh-coarse` options and set `mesh_scale` to `3`, `2.5`,
`2.25` and `2` for the completed meshes. The finer attempt used `1.75`.
Use scales `2.5` and `2` for the two additional training rectangles.
The solver, padding and surface placement checks all use scale `2`.
For the margin comparison, reuse the `16`, `20`, `24` and `28 µm` runs
at that same scale.

The [resource receipts](evidence/palace-28um/resources) cover all new
attempts. The [excluded runs](evidence/palace-28um/excluded.tar.xz)
include the stopped mesh diagnostics and the first attempt at `1e-8`.
That solve returned normally, but the monitor could not verify a
waiting state for one auxiliary thread. A fresh run at identical
settings passed the guard and supplies the middle tolerance level.

## Offline replay

Verify the [checksums](evidence/palace-28um/SHA256SUMS) from the repository root.

```sh
(cd calibration/sky130A/nominal/magic-compatible/overlap/evidence/palace-28um && shasum -a 256 -c SHA256SUMS)
```

The archived inputs predate the [node count correction](https://github.com/iic-jku/kpex-plugin-gmsh/pull/10).
Use the exported mesh or solver log for vertex counts.

For CLI replay, use the [verified full archives](../replay.md#full-replay-with-local-archives).
Extract the [earlier collections](evidence/palace-grounded-pilot/collections.tar.xz)
and [additional collections](evidence/palace-28um/collections.tar.xz)
into the same fresh directory. Copy both study files from
[`palace-28um`](evidence/palace-28um) alongside `collected/`. Run
`kpex calibrate qualify --study <study> --out-dir <out>` with a separate
output directory for each study. The initial study exits with status `1`
and reports `REJECTED`. The revised study exits with status `0` and
reports `STABILIZED`.

Run `poetry run pytest tests/calibration/overlap_study_test.py -k grounded_pilot_28um`
to check the table from the native CSVs. With the `Palace` field-solver backend
installed, this also replays the initial and [second](evidence/palace-28um/qualification.pb.json)
reports without a solver.
