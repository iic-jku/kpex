# SKY130 `met1`–substrate calibration

This study for [#684](https://github.com/iic-jku/kpex/issues/684) fits the nominal
`sky130A` substrate area and perimeter coefficients from one rectangular `met1`
conductor above the explicit `subs` reference. There is no `met2` plate or other
shielding conductor. The [study report](study-report.md) records numerical
qualification, fit errors, sensitivity and applicability limits.

The shipped values remain **26.009 aF/µm²** and **36.253 aF/µm**. Running the
workflow produces evidence and candidate parameters; it does not edit technology data.
The [archived workflow](evidence/palace-eight-rectangles/workflow.pb.json) used
64 solves with zero normal flux at the outer boundary. All eight cases were
numerically `STABILIZED`, but the fit was **`REJECTED`** at the declared `10 aF` budget.

## Run the workflow

The archived run used `kpex 0.14.0`, `kpex-plugin-palace 0.4.1` and `kpex-plugin-gmsh 0.3.1`.
For the current workflow, use core and plugin versions that support separate physical
extent and exterior padding, as described in the [Palace setup](../sky130-overlap/README.md#generate-repeatable-runs).
The workflow explicitly selects the tested fixed-mesh error-estimator tolerance of
`0.01`; it does not change the separate linear-solver tolerance.

```sh
kpex calibrate makefile \
  --specification examples/calibration/sky130-substrate/workflow-palace.pb.json \
  --out-dir met1-substrate-palace

make -C met1-substrate-palace all
```

If `fit-substrate` rejects a fit, it writes its report and exits with a nonzero
status. `make all` stops at that stage and leaves the results available for inspection.

Run inside a container with a verified total **5 GiB hard memory limit**, swap
disabled, and the existing process-tree resource guard. The generated Makefile
requires memory containment and runs one job with one thread at a time.
The recorded runs reached the total-memory cap in six cases without an OOM; see
the [resource summary](study-report.md#resource-use). Individual
stage targets allow inspection and resuming completed work without copying commands.
The formal workflow requires **88 solves** across eight rectangles and eleven settings
per rectangle. The refinement axes share one reference setting. The two
surface-placement probes per rectangle are additional diagnostics.

## What is fitted

The six training rectangles are `2 × 4`, `2 × 10`, `4 × 4`, `4 × 10`, `6 × 8` and
`6 × 12 µm`. The `3 × 9` and `5 × 6 µm` rectangles are held out. Their values do not
enter the fit or select its weights.

`fit-substrate` fits

```text
C(W, L) = c_A W L + c_P 2(W + L) + C_0
```

Both `c_A` and `c_P` map to the substrate table row. `C_0` is a signed finite-pattern
constant offset and must not be written to that row. Independently varying width
and length distinguishes all three terms algebraically, but does not isolate
their physical contributions. The fitted area coefficient exceeds the nominal
stack's conservative parallel-plate bound of **28.31 aF/µm²**; it must not be
promoted as a physical area coefficient. See the [physical check and wide-plate
follow-up](study-report.md#physical-area-capacitance-check). The fitted quantity is the explicit
native conductor–substrate coupling, not a retained diagonal that could also
contain capacitance to the exterior boundary.

Numerical qualification uses `max(2 aF, 2% × |reference entry|)`. The separate fit
budget is **10 aF**, checked against training residuals, holdouts and numerical
refits. Parameter sensitivity must also resolve both table coefficients. These
checks assess this electrostatic model over the stated dimensions; they do not
establish agreement with silicon measurements or qualify another layer or corner.

## Numerical controls and surface probes

The retained result above was produced with the archived workflow in `evidence/`.
The current workflow below requires separate physical-extent and exterior-padding
studies and a typed domain receipt. Its changed boundary and substrate charge
surface require new solver evidence; the archived result does not qualify it.

The reference uses a `24 µm` domain margin, polynomial order `3`, base edge/maximum
mesh lengths of `0.3 / 3 µm`, mesh scale `1` and linear-solver tolerance `1e-10`.
The four required refinement axes change one control at a time:

| Axis | Settings | Other controls |
| :--- | :--- | :--- |
| Initial mesh size | Scales `2`, `1.5`, `1` | Reference domain and solver tolerance |
| Linear-solver tolerance | `1e-6`, `1e-8`, `1e-10` | Reference domain and mesh |
| Physical stack extent | Domain margins `8`, `12`, `16`, `24 µm` | Reference mesh, solver tolerance and `16 µm` exterior padding |
| Numerical exterior | Padding `4`, `8`, `12`, `16 µm` | Reference mesh, solver tolerance and `24 µm` physical domain margin |

The outer boundary is grounded. The numerical exterior between that boundary
and the physical stack contains background material. Primary capacitance comes
from field energy. Independent directed charge measurements use a closed
dielectric surface around `A`, with lateral, below and above clearances of
`0.5 µm`. Substrate charge is integrated on a surface `0.2 µm` outside it on all sides.

The supplied [`surface-nearer.pb.json`](surface-nearer.pb.json) and
[`surface-farther.pb.json`](surface-farther.pb.json) multiply all three enclosure
clearances by `0.75` and `1.25`. The physical conductors remain unchanged, while
remeshing can shift both the energy and surface-charge measurements. After the formal
workflow, run these commands under the same resource guard, from the repository root:

```sh
for placement in surface-nearer surface-farther; do
  kpex calibrate solve \
    --manifest met1-substrate-palace/output/baseline/prepared/mesh-coarse/manifest.json \
    --solver palace \
    --solver-options "examples/calibration/sky130-substrate/$placement.pb.json" \
    --jobs 1 --threads-per-job 1 --solver-timeout-seconds 900 \
    --out-dir "met1-substrate-palace/output/probes/$placement"
done
```

The `24 µm` preparation is shared by the reference and the first named mesh run;
the probe options select the reference mesh size. Diagnostic fits are reported
separately from formal refinement acceptance.
