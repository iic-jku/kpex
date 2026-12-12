# Enlarged domain-margin check for the `met1` sidewall pilot

**Hold the 16-geometry sweep.** All eight tracked entries met the allowance
from `16→20 µm`. Both wire-to-wire directions exceeded it from `20→24 µm`,
so production qualification recorded the domain-margin axis as
`INCOMPLETE`. This extends the [earlier `8/12/16 µm` study](pilot-qualification.md)
for the same `1 µm × 4 µm` wire pair at a `0.28 µm` gap.
[Study](evidence/fastercap-enlarged-margin/study.pb.json) ·
[Qualification report](evidence/fastercap-enlarged-margin/qualification.pb.json)

The study reuses the saved `16 µm` run and holds the maximum initial triangle
area at `4 µm²`, GMRES tolerance at `1e-8`, and the FasterCap exterior open.
The native and grounded matrices passed physical and reciprocity checks at
each margin. The refinement test separately compares changes between levels.
The native substrate diagonal contributes to physical diagnostics. The
refinement comparison tracks the six directed off-diagonals and two grounded
diagonals shown below.

## Entry-wise changes

Off-diagonal values are positive couplings `−C[charge ← excitation]`. The
grounded diagonal entries use `C` directly. Shifts are finer minus coarser
in the same convention. Values are in aF. The allowance is the greater of
`2 aF` and `2%` of each entry magnitude at the `24 µm` reference.

| Charge ← excitation | 16 µm | 20 µm | 24 µm | Shift 16→20 | Shift 20→24 | Allowance |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `A` ← `B` | 392.309696 | 388.781437 | 379.776423 | -3.528258 | -9.005015 | 7.595528 |
| `B` ← `A` | 392.466695 | 389.089632 | 379.704948 | -3.377062 | -9.384685 | 7.594099 |
| `A` ← `subs` | 433.453701 | 434.999462 | 434.088230 | +1.545761 | -0.911232 | 8.681765 |
| `subs` ← `A` | 435.465077 | 432.653693 | 431.459860 | -2.811384 | -1.193833 | 8.629197 |
| `B` ← `subs` | 433.403675 | 436.018784 | 433.878247 | +2.615109 | -2.140538 | 8.677565 |
| `subs` ← `B` | 435.758018 | 433.545560 | 431.412433 | -2.212459 | -2.133127 | 8.628249 |
| `A` ← `A` | 843.443479 | 837.673621 | 825.023215 | -5.769859 | -12.650406 | 16.500464 |
| `B` ← `B` | 843.620304 | 838.934554 | 824.764379 | -4.685750 | -14.170175 | 16.495288 |

The limiting entry at `16→20 µm` was `A ← B`, at `46.45%` of its allowance.
At `20→24 µm`, `B ← A` limited the transition at `123.58%`. Both grounded
diagonals and all four wire–substrate directions passed both comparisons.

Each wire retained 42 input triangles with identical surface file hashes.
At both larger margins, both substrate surface files and 21 of 23 dielectric
surface files changed relative to `16 µm`. The physical stack extent and
discretization of those surfaces varied together. The results do not isolate
their effects on the coupling.

| Physical stack margin (µm) | Input panels | Refined panels | Elapsed including export and collection (s) | Peak process-tree RSS (MiB) | Peak cgroup working set (MiB) | Peak cgroup memory including cache (MiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 13,630 | 47,759 | 238.589 | 1996.0 | 4031.2 | 5119.8 |
| [20](evidence/fastercap-enlarged-margin/domain-20-resources.txt) | 17,839 | 47,140 | 239.688 | 1917.6 | 3063.2 | 5119.3 |
| [24](evidence/fastercap-enlarged-margin/domain-24-resources.txt) | 22,077 | 46,897 | 254.225 | 1873.1 | 3009.4 | 5080.0 |

Both new runs completed under the `5 GiB` hard cgroup limit with swap
disabled and no increase in OOM counters. The cgroup recorded 340 additional
`max` events at `20 µm` and none at `24 µm`. The `20 µm` run stayed below
the `4096 MiB` process-tree RSS and `4608 MiB` working-set stop thresholds,
supporting the decision to run the next level under the same guard. Both
runs retained the same two
equal-permittivity dummy-interface warnings as the
[coarse run](pilot-report.md).

The next check is a guarded domain series on this same geometry seeking
two successive transitions within budget. A new shared reference needs its
own initial-mesh and GMRES-tolerance series before launching the full
length-and-gap study.

## Offline replay

Extract the committed [initial-mesh archive](evidence/fastercap-initial-mesh/collections.tar.gz)
and the [new collections](evidence/fastercap-enlarged-margin/additional-collections.tar.gz)
into the same directory. The supplementary archive retains the two new
intact collection trees and their dependencies. The
[study](evidence/fastercap-enlarged-margin/study.pb.json) references the
same `16 µm` collection as the earlier studies, plus the two new collections,
by SHA-256. No solver is needed.

```sh
evidence=examples/calibration/sky130-sidewall/evidence
mesh="$evidence/fastercap-initial-mesh"
enlarged="$evidence/fastercap-enlarged-margin"
(cd "$mesh" && shasum -a 256 -c SHA256SUMS)
(cd "$enlarged" && shasum -a 256 -c SHA256SUMS)
replay=$(mktemp -d)
cp "$enlarged/study.pb.json" "$replay/"
python -m tarfile -e "$mesh/collections.tar.gz" "$replay" --filter data
python -m tarfile -e "$enlarged/additional-collections.tar.gz" "$replay" --filter data
qualification_exit=0
kpex calibrate qualify --study "$replay/study.pb.json" \
  --out-dir "$replay/emitted" || qualification_exit=$?
test "$qualification_exit" -eq 1 && \
  cmp "$enlarged/qualification.pb.json" "$replay/emitted/qualification.pb.json"
```

The production CLI writes the report and exits with status `1` because
the domain-margin series misses its budget and the `24 µm` reference lacks
independent initial-mesh and GMRES-tolerance series.
The archived report was emitted by KPEX `0.15.0` at commit
`c534a6f8a8bb08880b0568e2d633a44384b1cbcf`, with Python `3.14.6` and NumPy
`2.4.2` using Accelerate on macOS `26.6.2 arm64`. The byte comparison uses that
toolchain. Energy eigenvalues can differ in their last digits on other builds.
