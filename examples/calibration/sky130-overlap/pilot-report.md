# Independent checks of the SKY130 overlap pilot

Study for [#684](https://github.com/iic-jku/kpex/issues/684), 3 December 2026.
**Keep the shipped `147.570 aF/µm²` overlap coefficient.**

The `6 × 8 µm` `sky130A` `met1`–`met2` pilot fails the declared Palace
qualification because directed surface-charge results disagree with each other and
with field energy. A separate KQCircuits/Elmer comparison closely agrees with
Palace's energy result. It does not resolve that independent surface-flux discrepancy.

No full eight-rectangle experiment or new fit was completed. There is no new holdout
error, and these results do not qualify another PDK or capacitance-table row.

## Geometry, numerical controls and budgets

- Equally sized, fully aligned plates, with `A` on `met1`, `B` on `met2` and ground `subs`
- Same resolved nominal scene for the reference runs: SHA-256 `2f13cda252c25ca87d68b67b75fc7d74524dba812cdda29488d62daccdd41db8`
- Palace and Elmer: finite domain with `16 µm` margin and zero-normal-flux outer boundary
- FasterCap: open exterior with zero potential at infinity
- Palace reference: order `2`, mesh edge `0.15 µm`, maximum mesh length `1.5 µm`, linear tolerance `1e-10`
- Numerical qualification allowance: `max(2 aF, 2% × |reference entry|)`
- Proposed fit budget: `10 aF`, distinct from numerical qualification

The exterior conditions differ between FasterCap and the finite-element runs.
Agreement between numerical implementations is not agreement with silicon measurements.

## Palace refinement and independent surface-charge check

The seven planned pilot runs completed: three initial meshes, three linear tolerances
and three domain margins, sharing one reference run. Surface-charge capacitance is
electric flux divided by the recorded terminal voltage; this voltage is not assumed to
be `1 V`. Palace describes these outputs in its
[postprocessing guide](https://awslabs.github.io/palace/stable/guide/postprocessing/).

The table gives positive pair capacitances in aF. Paired values retain both directions
without averaging or sign repair.

| Run | Derivation | `A`–`B` | `A`–`subs` | `B`–`subs` |
| :--- | :--- | ---: | ---: | ---: |
| Coarse mesh | Field energy | 7884.065 | 1998.767 | 1017.511 |
| Medium mesh | Field energy | 7844.173 | 1991.579 | 1014.427 |
| Fine reference | Field energy | 7829.854 | 1987.832 | 1011.257 |
| Fine reference | Surface charge, both directions | 7605.818 / 7614.721 | 1873.095 / 1988.286 | 934.685 / 1011.183 |
| FasterCap reference | Surface charge, both directions | 7725.908 / 7719.281 | 1951.163 / 1951.642 | 911.131 / 906.848 |

The Palace reference is rejected:

- `A`–`B` energy/charge differences are `224.036` and `215.134 aF`, exceeding the `156.597 aF` allowance
- Substrate reciprocity differences are `115.191 aF` for `A` and `76.498 aF` for `B`
- Tightening the linear tolerance from `1e-6` to `1e-10` changes couplings by less than `0.02 aF`, so it does not explain the discrepancy
- Refining the mesh improves the discrepancy without bringing the reference into budget
- The energy matrix is symmetric by construction and is not an independent reciprocity check

Two additional diagnostics were kept separate from qualification. Order `3` on the
medium mesh reduces the `A`–`B` energy/charge discrepancy to `133.814 / 100.270 aF`,
but the `B`–`subs` reciprocity difference remains `80.507 aF`. Setting every dielectric
relative permittivity to `4`, with the same medium mesh, also leaves a substantial
energy/charge discrepancy. Dielectric contrast is therefore not the sole cause.
Neither diagnostic identifies a verified solver or exporter defect.

## KQCircuits/Elmer comparison

The exporter fixes in [plugin PR #8](https://github.com/iic-jku/kpex-plugin-kqcircuits/pull/8)
and [plugin PR #9](https://github.com/iic-jku/kpex-plugin-kqcircuits/pull/9) were tested
together. All `130` plugin tests passed, including export through the released
KQCircuits API. This is the export-only path, not a calibration execution backend.

These runs use order `2`, linear tolerance `1e-10`, one solve at a time and no adaptive
remeshing. Sidewall/global mesh limits are shown explicitly; they do not imply identical
tetrahedral meshes to Palace.

| Run | Mesh limits (µm) | `A`–`B` (aF) | `A`–`subs` (aF) | `B`–`subs` (aF) | Meshing + solve (s) | Peak process RSS (MiB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Coarse | `0.6 / 3.0` | 7871.920628 | 1994.212696 | 1015.991113 | 8.880 | 688.7 |
| Medium | `0.3 / 2.0` | 7842.326115 | 1990.393857 | 1013.626473 | 16.212 | 1096.0 |
| Fine | `0.15 / 1.5` | 7827.336742 | 1986.432496 | 1011.244068 | 41.543 | 1873.5 |

The final mesh step changes those entries by `0.192%`, `0.199%` and `0.236%`.
The fine values differ from Palace energy by only `−0.03215%`, `−0.07042%` and
`−0.00130%`, respectively. Domain and linear-tolerance refinement have not been
repeated for Elmer, so this is not a complete qualification.

KQCircuits selects Elmer's `StatElecSolveVec`, which enables symmetric capacitance
output. A separate diagnostic reused the fine mesh, disabled
`Constraint Modes Matrix Symmetric` and excited `subs` as terminal `3`. The resulting
reciprocity differences were `5.89e-9 aF`, `5.80e-9 aF` and `9.03e-8 aF` for the
three pairs. The exact SIF changes and unmodified matrix are included in `evidence/elmer-fine`.

Elmer obtains these charges by multiplying the unconstrained assembled stiffness
matrix by the potential solution and summing conductor contributions. This is a
finite-element reaction calculation, not a separate surface-field integral. Excellent
reciprocity is consistent with the symmetric discrete problem and converged linear
solves; it does not independently repeat Palace's surface-flux check. See
[StatElecSolveVec](https://github.com/ElmerCSC/elmerfem/blob/release-26.2/fem/src/modules/StatElecSolveVec.F90)
and [SolverUtils](https://github.com/ElmerCSC/elmerfem/blob/release-26.2/fem/src/SolverUtils.F90).

The ordinary Elmer run has two excitations. Palace evaluates three and records energy
plus separate surface-flux outputs. Their elapsed times are not a controlled solver
performance benchmark. Elmer automatic mesh refinement remains untested here.

## Evidence conventions and provenance

The small files under `evidence` are unmodified native solver outputs, using their
third-party formats. They permit inspection of the quoted reference comparisons, not
recollection of a complete study without its meshes, inputs and run manifests.

- Palace `terminal-C.csv`: Maxwell matrix in F, indices `1 = subs`, `2 = A`, `3 = B`
- Palace `surface-F.csv`: charge in C for each excitation; divide by the matching entry in `terminal-V.csv` to obtain F
- Elmer `capacitance.dat`: positive mutual capacitances off diagonal and capacitance to grounded `subs` on the diagonal, with order `A`, `B`
- Elmer diagnostic: order `A`, `B`, `subs`, rows are excitations; diagonal circuit capacitances are near zero because every conductor is represented and the exterior has zero flux
- FasterCap `numerical-report.json`: native matrix before KPEX's `1e-6` geometry-length conversion from µm to metres; its `units: F` label alone does not include that scale
- The diagnostic SIF and diff reference the original fine mesh; they are not standalone solver decks

Source versions:

- Core `3e82845522f42e33310c5510e75dabee2917d40b`, Palace plugin `18afbe8f0f96692fbae758e7c601c43fdc184ef6`
- Palace executable `v0.19.0-541-gbe4b5d36`, SHA-256 `1cc7492f0637a1c7fbd364f63020e6963b2ffda184330f442ac8705c5cceed08`
- FasterCap `6.4.0`, SHA-256 `4791a971ae7bc725e3ed10ea59541275f656df6066be73f0e56b386482f16533`; its native report records source revisions and a dirty FasterCap source tree
- KQCircuits plugin commits `28a9689132223dbea6a75e1dfc9d2781b3b294c3` and `8260feeeb8dc369f65b1caf556369872bceca571`, combined tree `22370cee888c718967a0b5c9b571fd0c4640af2f`
- `KQCircuits 4.9.20`, native `Gmsh 4.12.1`, `Elmer 26.2`, Python `3.12.3`, KLayout module `0.30.14`
- Elmer executable SHA-256 `7af09ebc8aa98bb4341bbd44ea137d45421fa22e391b3d2f4943d762e3dac6f5`, private native ARM64 build from the official release archive
- Existing IIC-OSIC-TOOLS image `df6a8e5882c3`, hard memory limit `5368709120` bytes and swap limit `0`

All runs used the existing process-tree guard and ran serially. No memory-limit or
OOM event occurred. Complete local inputs, checkpoints, typed collections, numerical
qualification reports, logs and resource receipts are preserved with the study.

## Remaining work

Investigate the finite-element discretization and independent surface-flux evaluation
before accepting Palace evidence. A KQCircuits calibration backend would need explicit
matrix conventions and derivation metadata, followed by domain, mesh and linear-solver
qualification. Only then extend to the held-out rectangles, other coefficient families
and additional PDK rows. This pilot supports no coefficient replacement.
