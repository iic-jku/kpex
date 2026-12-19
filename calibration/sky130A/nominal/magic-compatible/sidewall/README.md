# SKY130 `met1` sidewall calibration study

This specification for [#684](https://github.com/iic-jku/kpex/issues/684) tests the
existing sidewall capacitance model for two isolated rectangular `met1` conductors
on the nominal `sky130A` stack. The conductors share a longitudinal interval and
have separate terminals `A` and `B`. The scene includes the grounded substrate
`subs` and no other signal conductors.

The [full study](full-study.md) recorded 112 solves. All 16 geometries
stabilized, but the held-out gap exceeded the fit budget. The production
comparison retained the shipped row.

## Geometry and fit

The width is `1 µm` for both wires. The drawn gap is the transverse edge-to-edge
separation. The `0.28 µm` starting gap, width and four lengths come from the
[finite-length calibration example](../../../../../examples/calibration/length/workflow.pb.json). The additional
gaps are two, three and six times the starting gap. They sample progressively
weaker coupling, with the held-out gap between the two shortest training gaps.
All four gaps fall within the nominal `8 µm` side halo in the
[technology source](../../../../../scripts/gen_tech_pb/sky130A.py).

| Use in the gap fit | Drawn gaps (µm) |
| --- | --- |
| Training | 0.28, 0.84, 1.68 |
| Held out | 0.56 |

Each gap uses lengths `4`, `8` and `16 µm` to fit a distributed coupling and a
finite-length end correction. A distinct `12 µm` case at each gap checks that
length fit. The full `0.56 µm` series is excluded from fitting the sidewall
coefficient and separation offset. Its own length fit provides the distributed
coupling against which to check the gap prediction. The end correction is fitted
locally at each gap.

The response is the magnitude of the `A`–`B` off-diagonal Maxwell
capacitance with the substrate held at ground. The existing model for distributed
coupling is `K / max(g + offset, g / 2)`, where `g` is the drawn gap. The `met1` target
declares the full-pair numerator `K` in attofarads and a signed separation
offset in micrometres. The resulting distributed coupling is in attofarads per
micrometre. The fit retains the two native matrix directions for numerical
checks. The preparation manifest and the fit report record the `8 µm`
technology side halo and the selected `HALO_NORMALIZED` fringe scaling mode.
The latter records the extraction setting shared by the cases. The sidewall
equation above has no fringe scaling factor. The study covers this wire
width, stack and sampled gaps and lengths.

## Generate and prepare

From the repository root, use the canonical protobuf JSON specification:

```sh
kpex calibrate makefile \
  --specification calibration/sky130A/nominal/magic-compatible/sidewall/workflow-fastercap.pb.json \
  --out-dir met1-sidewall
make -C met1-sidewall prepare
```

These commands generate the workflow and resolve the finite geometry without
exporting a solver mesh or running a field solve.

## Numerical experiment

Use `FasterCap 6.4.0` or later. Its field-solver backend uses an open
electrostatic exterior with zero potential at infinity. The
[SKY130 overlap workflow](../overlap/workflow-fastercap.pb.json) provides
the starting controls. The [retained overlap comparison](../overlap/pilot-report.md#retained-fastercap-comparison)
records an open-exterior solve on the same technology. The physical stack margin
varies over `24`, `28` and `32 µm`. The initial surface mesh maximum triangle
area varies over `16`, `8` and `4 µm²`, and the GMRES tolerance over `1e-4`,
`1e-6` and `1e-8`. Each series changes only its own control. The manual
FasterCap refinement parameter `-m` stays fixed at `0.0001953125`. The seven
named runs include a shared reference and require 112 solves across 16 geometries.

The [coarse pilot report](pilot-report.md) records the initial measurements for
one geometry. The [initial mesh comparison](mesh-comparison.md) reports all
three mesh levels, the directed coupling changes and an offline qualification
replay. The [combined pilot report](pilot-qualification.md) adds the GMRES
and domain comparisons. The [enlarged-margin check](enlarged-margin.md)
exceeded the allowance from `20→24 µm`. The [32 µm reference report](reference-32um.md)
tests the same pilot geometry with the controls used by the full
workflow.
The numerical allowance is the greater of `2 aF` and `2%` of the reference
entry magnitude. The inherited `10 aF` fit budget limits the per-length
training and holdout residuals and the distributed-coupling slope error multiplied
by the longest sampled length at each gap. The same budget applies when
refitting the coupling values at the recent shared refinement settings. Parameter
sensitivity checks whether budget-sized changes leave both parameters resolved.

## Pilot and full run

Run inside a Linux cgroup with a verified `5 GiB` hard memory limit and disabled
swap. Use the existing process-tree resource guard with sampled RSS and a wall-clock
deadline, including mesh export. The generated Makefile checks the cgroup limits
and requests one job and one thread per job, with a `900 s` deadline per solver
process. For the direct pilot command,
verify the same limits with `make -C met1-sidewall limits` in the same cgroup
before starting the guard and running the commands below.

The current [pilot specification](pilot-patterns.pb.json) selects the shortest
wires (`4 µm`) at the narrowest gap (`0.28 µm`) and uses the `32 µm` reference
margin. This keeps the first run small while sampling the closest facing
sidewalls. Use the [32 µm offline replay](reference-32um.md#offline-replay) to
review the seven saved pilot runs.

### Reproduce the 32 µm qualification

Under the resource guard above, prepare the current `pilot-patterns.pb.json`
using the command below with a fresh output directory, then run the same
solve command against its manifest. The coarse mesh uses `16 µm²` at
`1e-8`. Repeat it at `8` and `4 µm²` with that same manifest, changing
only `--mesh-max-area-um2` and the output path. At `4 µm²`, repeat with
`--fastercap-gmres-tolerance` set to `1e-4` and `1e-6` in separate directories.
For the margin series, prepare separate copies of the specification with
only `domain_margin_um` changed to `"24"` or `"28"`, then run each using
`4 µm²` and `1e-8`. All three series share the `32 µm` solve with those
same fine controls. Preserve each collection and resource receipt.

### Reproduce the earlier 16 µm pilot

To reproduce the earlier saved initial-mesh series from the repository root,
prepare the [original 16 µm specification](pilot-patterns-16um.pb.json) and run
the coarse solve below. Preserve the logs and any stopped checkpoint.

```sh
kpex calibrate prepare --pdk sky130A \
  --patterns calibration/sky130A/nominal/magic-compatible/sidewall/pilot-patterns-16um.pb.json \
  --out-dir met1-sidewall-pilot
kpex calibrate solve --manifest met1-sidewall-pilot/manifest.json \
  --solver fastercap --jobs 1 --threads-per-job 1 --solver-timeout-seconds 900 \
  --mesh-max-area-um2 16 --mesh-min-angle-deg 30 \
  --fastercap-mesh-refinement 0.0001953125 --fastercap-gmres-tolerance 1e-8 \
  --fastercap-interaction-ratio 0.5 --out-dir met1-sidewall-pilot-coarse
```

The pilot directories are separate from the generated workflow and its
qualification inputs. To reproduce the finer levels under the same resource
guard, reuse `met1-sidewall-pilot/manifest.json`, change only
`--mesh-max-area-um2` to `8`, then `4`, and write to
`met1-sidewall-pilot-mesh-8` and `met1-sidewall-pilot-mesh-4`. Keep the
`16 µm` physical stack margin and the `1e-8` GMRES tolerance. Review the
coupling changes and resource use before each solve. For the saved results,
use the [offline mesh replay](mesh-comparison.md#offline-replay).

To reproduce the four additional pilot settings, use `4 µm²` as the mesh
control and reuse the saved reference. Run GMRES tolerances `1e-4` and `1e-6` at
the `16 µm` margin, then physical stack margins `8` and `12 µm` at the `1e-8`
tolerance. Change one control per series and retain the resource limits above.
The [combined offline replay](pilot-qualification.md#offline-replay) uses the
saved outputs of all seven runs.

### Run the length-and-gap study

The pilot qualification covers one geometry. The full workflow
uses `32 µm` as its shared reference and tracks both directions of all
three native coupling pairs for every geometry. The first stage is
`make -C met1-sidewall solve-mesh-coarse` under the limits above. It applies the
coarse controls to all 16 geometries in serial, including a fresh solve of
the pilot geometry.

`make -C met1-sidewall all` reuses successful stamped stages and qualifies
the collected matrices before fitting. With the [recorded results](full-study.md),
expect a `REJECTED` fit report and `make` exit status `2`. Use the
[offline walkthrough](../replay.md) to review the retained row without
repeating the solves.
