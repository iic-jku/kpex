# Independent checks of the SKY130 overlap pilot

Study for [#684](https://github.com/iic-jku/kpex/issues/684), refreshed 4–5 December 2026
with released KPEX and Palace packages and a custom build of the pending KQCircuits backend.
**Keep the shipped `147.570 aF/µm²` overlap coefficient.**

The earlier Palace matrix rejection is resolved by the enclosing-surface measurement
path. The `6 × 8 µm` pilot now passes matrix checks, mesh refinement and linear-solver
refinement. Its formal qualification is **INCOMPLETE** because domain refinement has
not stabilized under the declared rule. This is progress, but not an accepted coefficient fit.

No full eight-rectangle experiment or new fit was completed. There is no new holdout
error. A single pilot cannot identify area, perimeter and constant-offset coefficients,
and does not qualify another PDK or table row.

## Geometry, numerical controls and budgets

- Equally sized, fully aligned plates, with `A` on `met1`, `B` on `met2` and ground `subs`
- Resolved nominal scene SHA-256: `2f13cda252c25ca87d68b67b75fc7d74524dba812cdda29488d62daccdd41db8`, identical to the earlier pilot
- Palace and Elmer: finite domain, reference margin `16 µm`, zero-normal-flux outer boundary
- Retained FasterCap comparison: open exterior with zero potential at infinity
- Numerical qualification allowance: `max(2 aF, 2% × |reference entry|)`
- Proposed fit residual budget: `10 aF`, distinct from numerical qualification

The numerical allowance is a comparison criterion, not a proven error bound. Neither
solver agreement nor a small fit residual establishes agreement with silicon measurements.
The different exterior conditions also prevent interpreting the FasterCap/FEM difference
as an error against a common exact solution.

## Palace measurements

The reference uses polynomial order `3`, base mesh lengths `0.3 / 3 µm`,
`mesh_scale = 1`, and linear tolerance `1e-10`. Closed integration surfaces in the
dielectric enclose each plate, with clearances lateral / below / above:

- `A`: `0.5 / 0.5 / 0.1 µm`
- `B`: `0.5 / 0.1 / 0.5 µm`

The substrate retains direct integration. These surfaces do not replace the physical
conductors or add conducting material. Electric flux is divided by the recorded
excitation voltage to obtain capacitance; no `1 V` assumption is made. See Palace's
[boundary postprocessing documentation](https://awslabs.github.io/palace/stable/guide/postprocessing/#Boundary-postprocessing).

Values are positive pair capacitances in aF, `−C[charge conductor, excited conductor]`.
Paired values retain both directions, without averaging or sign repair.

| Pair | Field energy | Enclosing-surface charge, both directions | Direct plate-surface charge, both directions |
| :--- | ---: | ---: | ---: |
| `A` ↔ `B` | 7809.247765 | 7834.137242 / 7837.454125 | 7699.066112 / 7697.560353 |
| `A` ↔ `subs` | 1984.432573 | 1993.311140 / 1984.384112 | 1902.832783 / 1984.384112 |
| `B` ↔ `subs` | 1010.666467 | 1019.484582 / 1010.671803 | 946.020448 / 1010.671803 |

- Maximum energy/selected-charge disagreement over the reference matrix: `0.872505%`
- Maximum directed reciprocity difference: `8.927028 aF`
- Both checks pass the unchanged allowance
- Direct plate-surface diagnostics still disagree, and remain preserved in the same native CSV
- The energy matrix is symmetric by construction; its symmetry is not an independent reciprocity check

### Refinement outcome

All seven declared runs completed. Mesh refinement keeps the base lengths and
polynomial order fixed and varies only `mesh_scale`: `2`, `1.5`, `1`. Linear tolerances
are `1e-6`, `1e-8`, `1e-10`; domain margins are `8`, `12`, `16 µm`.

| Axis | Status | Largest last-step change / allowed change |
| :--- | :--- | ---: |
| Linear-solver tolerance | `STABILIZED` | 0.00000414 |
| Initial mesh size | `STABILIZED` | 0.282109 |
| Domain margin | `INCOMPLETE` | 0.707399 |

The domain's last step passes, but its previous step does not. Qualification requires
**both** most recent changes to pass for every tracked entry:

| Margin (µm) | `B`–`subs` field-energy capacitance (aF) | Change from previous (aF) |
| ---: | ---: | ---: |
| 8 | 952.355744 | — |
| 12 | 996.367585 | 44.011841 |
| 16 | 1010.666467 | 14.298882 |

The reference allowance for that entry is `20.213329 aF`. The `8 → 12 µm` change is
`2.177926` times the allowance. Do not remove the failed level, crowd the margins
closer together to force a pass, or relax the budget. Extend the domain study and
re-establish mesh and tolerance refinement at the new common reference domain.

### Surface-placement sensitivity

The same physical scene and reference solver controls are also checked with all
integration-surface clearances multiplied by `0.75` and `1.25`. These are explicit
measurement-placement diagnostics, not an additional invented qualification axis.

| Clearance multiplier | Maximum energy/charge disagreement | Maximum reciprocity difference (aF) | Largest pair shift from reference, energy / charge (aF) |
| ---: | ---: | ---: | ---: |
| 0.75 | 0.352770% | 3.984691 | 3.764654 / 24.450109 |
| 1.00 | 0.872505% | 8.927028 | 0 / 0 |
| 1.25 | 0.664292% | 6.984487 | 1.851892 / 2.986719 |

All three placements satisfy the same matrix comparisons. The largest observed
pair shifts remain within the entry-wise allowance. They are reported separately
from the `10 aF` fitting budget: the energy-derived pair changes by up to `3.765 aF`,
while the independent charge-derived pair changes by up to `24.450 aF`.
The extra integration surfaces constrain mesh partitioning, so placement changes
can also change the discretization. This is measured sensitivity, not a proof of
exact placement independence.

## KQCircuits/Elmer comparison

The custom plugin build includes pending exporter fixes
[#8](https://github.com/iic-jku/kpex-plugin-kqcircuits/pull/8),
[#9](https://github.com/iic-jku/kpex-plugin-kqcircuits/pull/9) and the calibration backend
[#11](https://github.com/iic-jku/kpex-plugin-kqcircuits/pull/11).
It uses `calibrate solve --solver kqcircuits`, standard saved-manifest collection,
explicit excitation of all three conductors, and unsymmetrized native matrices.

Polynomial order is `2`. Base mesh lengths stay `0.15 / 1.5 µm`; scales `4`, `2`, `1`
give three initial meshes. The domain and linear-tolerance series match Palace.
No adaptive remeshing is enabled.

Six of seven declared runs completed. The `8 µm` domain run exhausted 500 linear
iterations at tolerance `1e-10`, with native residual about `8.24e-6`, and exited `1`.
It is retained as `EXECUTION_FAILED`, not replaced with a successful-looking matrix.
The resource guard did not stop it and recorded no OOM event.

| Initial mesh, effective sidewall / maximum length (µm) | `A`–`B` (aF) | `A`–`subs` (aF) | `B`–`subs` (aF) |
| :--- | ---: | ---: | ---: |
| 0.6 / 6 | 7870.189180 | 1994.156134 | 1015.853567 |
| 0.3 / 3 | 7842.351339 | 1990.335201 | 1013.834848 |
| 0.15 / 1.5 | 7827.336742 | 1986.432496 | 1011.244068 |

The fine reference differs from Palace field energy by `+0.231635%` for `A`–`B`,
`+0.100781%` for `A`–`subs`, and `+0.057150%` for `B`–`subs`.
Its largest directed reciprocity difference is approximately `9.03e-8 aF`.
These are unsymmetrized discrete reactions, not a matrix made reciprocal by averaging.
The `12 → 16 µm` domain change for `B`–`subs` is `14.481662 aF`
(`996.762406 → 1011.244068 aF`), but the failed `8 µm` level prevents establishing
the required two successive changes.

Formal qualification currently exits `2` with
`KQCircuits requires typed CalibrationStatistics` and writes no report. The failed
collection legitimately has no solver statistics, but refinement requests them
before handling its failure status. This reporting defect must be fixed without
fabricating statistics, dropping the failed level or weakening collected-result
validation. The original execution failure is preserved in
[`evidence/elmer-domain-small/result.pb.json`](evidence/elmer-domain-small/result.pb.json).
Consequently no formal `STABILIZED` or `REJECTED` report is claimed for this full study.

Elmer's assembled-equation charges are `DISCRETE_REACTION` evidence. They are not
an independent surface-field integral. The current backend provides no such integral,
so its successful reference still fails the independent-evidence requirement even
when reaction results are reciprocal and agree with another solver. See the
[Elmer electrostatics implementation](https://github.com/ElmerCSC/elmerfem/blob/release-26.2/fem/src/modules/StatElecSolveVec.F90)
and [reaction calculation](https://github.com/ElmerCSC/elmerfem/blob/release-26.2/fem/src/SolverUtils.F90).

## Retained FasterCap comparison

The earlier FasterCap reference has directed `A`–`B` values `7725.908 / 7719.281 aF`,
`A`–`subs` values `1951.163 / 1951.642 aF`, and `B`–`subs` values
`911.131 / 906.848 aF`. Its scene bytes and executable hash match the saved pilot.
This run was **not rerun** for this refresh and is identified as retained evidence.
The open exterior differs from the finite-element boundary condition.

## Evidence and resources

The checked-in evidence contains native CSVs or matrices, typed input receipts and
selected `CalibrationCaseResult` records:

- [`palace-reference`](evidence/palace-reference): field energy, excitation voltages,
  selected enclosing-surface flux and direct plate flux, plus the typed terminal/surface mapping
- [`palace-surface-nearer`](evidence/palace-surface-nearer) and
  [`palace-surface-farther`](evidence/palace-surface-farther): the two placement probes
- [`palace-qualification.pb.json`](evidence/palace-qualification.pb.json): the actual
  `CalibrationQualificationReport`, including failed domain-change budgets and collection hashes
- [`elmer-coarse`](evidence/elmer-coarse), [`elmer-medium`](evidence/elmer-medium) and
  [`elmer-fine`](evidence/elmer-fine): unsymmetrized native matrices, with the fine
  run's generated deck, typed receipt and collected result
- [`elmer-domain-small`](evidence/elmer-domain-small): the failed execution result,
  native error excerpt, qualification error and resource receipt

Use `calibration-input.pb.json` to map Palace indices to conductor IDs and selected
flux surfaces. Divide each flux by its `terminal-V.csv` excitation voltage. Typed
results explicitly record the matrix convention: Palace uses charge rows, while
Elmer uses excitation rows. The saved FasterCap native report uses micrometre input
coordinates; its capacitance values require the recorded `1e-6` geometry scale to
obtain farads despite the native `F` header.

These small files support review of the quoted values and statuses. They are not a
complete offline recollection bundle: meshes, solver inputs, checkpoints and all
collection snapshots remain in the local study archive. The report's artifact paths
refer to that original archive. The workflow examples regenerate new evidence.
The former hand-edited Elmer diagnostic is replaced by the current backend's standard
three-terminal deck and collection path.

| Component | Tested version or source |
| :--- | :--- |
| KPEX | Released `0.14.0` from PyPI |
| Palace plugin | Released `0.4.0` from PyPI |
| Gmsh plugin | Released `0.3.1` from PyPI |
| KQCircuits plugin | Custom `0.4.0` wheel from pending #11 at `506eb3dbb31e5baeaf2fe571d0e50b97425712fd` |
| Python / KLayout module | `3.12.3` / `0.30.14`, without a KLayout executable |
| Palace executable | `v0.19.0-541-gbe4b5d36`, Linux ARM64 |
| KQCircuits / Elmer | `4.9.20` / `26.2-unknown`, local ARM64 Elmer build |
| Gmsh Python module | `4.12.1.dev1` |
| IIC-OSIC-TOOLS image | `df6a8e5882c3177191e0ce61719ec3c6b53b18c9e1dfe441e2bbbf7d5316d73a` |

Build SHA-256 values:

```text
kpex-0.14.0 wheel
f5238e459cba2b894884fe668d08e7f3d005927c9df4ce8db6119094ded96d86
kpex-plugin-palace-0.4.0 wheel
ec1390d148c6584a0ad55559d33328d5d89184d433dabb1cbca861cfb06c9a54
custom kpex-plugin-kqcircuits-0.4.0 wheel
0fe0d44db513c5873fddd9790a478c24e6089a179576191a46df4f5c27b398aa
Palace executable
1cc7492f0637a1c7fbd364f63020e6963b2ffda184330f442ac8705c5cceed08
ElmerSolver executable
7af09ebc8aa98bb4341bbd44ea137d45421fa22e391b3d2f4943d762e3dac6f5
retained FasterCap 6.4.0 executable
4791a971ae7bc725e3ed10ea59541275f656df6066be73f0e56b386482f16533
```

The retained FasterCap report records its source revisions and a dirty FasterCap
source tree. Its executable hash identifies the compared build; the version label
alone does not identify a pristine release build.

All new solves used the existing container with a verified total hard limit of
`5 GiB` and `memory.swap.max = 0`, one solve and one requested thread at a time.
The shared guard also enforced a `4 GiB` sampled process-tree RSS limit, a `4.5 GiB`
working-set limit and a 20-minute overall deadline; each solver had a 900-second timeout.
For the 16 selected attempts, peak sampled RSS was `2187.6 MiB`, peak cgroup working
set was `3537.0 MiB`, and peak total cgroup memory including cache was `5109.7 MiB`.
There were no guard stops or new OOM events. Fifteen completed; the one Elmer
nonconvergence is retained above.

Two initial Palace mesh runs changed the base lengths instead of `mesh_scale`, which
qualification correctly identified as changed fixed controls. They were replaced by
new runs with the intended refinement contract, with both sets preserved locally.
An initial KQCircuits setup attempt inherited the container's GUI KLayout module path;
clearing `PYTHONPATH` selected the standalone installed module and resolved that setup
failure before native solving. Neither excluded attempt is presented as valid evidence.
The workflow regression test detects the fixed-control mistake without meshing or solving.

## What full PDK calibration would require

The framework can fit all four capacitance table families. The released nominal table
audit gives the following rows with at least one selectable physical-profile binding,
versus total rows:

| PDK | Substrate | Overlap | Sidewall | Directional fringe |
| :--- | ---: | ---: | ---: | ---: |
| `sky130A` | 9 / 9 | 36 / 79 | 9 / 9 | 72 / 114 |
| `gf180mcuD` | 7 / 7 | 21 / 53 | 7 / 7 | 42 / 74 |
| `ihp-sg13g2` | 9 / 9 | 36 / 78 | 9 / 9 | 72 / 114 |
| `ihp-sg13cmos5l` | 6 / 6 | 15 / 42 | 6 / 6 | 30 / 57 |

Selectability is not qualification. Some canonical rows have multiple physical
profiles, and paired fringe directions can share a fit. These counts therefore are
not counts of independent experiments. Missing bindings include well and diffusion
layers such as `Nwell`, `Nplus`, `nwell` and `nsdm`; their physical assumptions need
review rather than treating them as ordinary metal conductors.

The next steps are:

1. Stabilize the pilot's domain study under the same budgets
2. Qualify the six training and two held-out rectangles, then report fit residuals,
   holdout errors and solver sensitivity together
3. Cover nominal SKY130 substrate, overlap, sidewall and both fringe directions,
   with representative dimensions and explicit applicability limits
4. Expand to other supported layer profiles, then the other PDKs and physically
   supported corners, reviewing coefficient changes separately

Resistance calibration is a separate extension. Completing solves across every row
would not by itself establish a qualified full-PDK coefficient set.
