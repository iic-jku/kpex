# Numerical qualification for the `met1` sidewall pilot

**Hold the 16-geometry sweep.** Production qualification returned an
**`INCOMPLETE`** case for the two
`1 µm × 4 µm` nominal `sky130A` `met1` wires at a `0.28 µm` drawn gap.
The initial-mesh and GMRES-tolerance axes stabilized. Both
domain-margin transitions exceeded the mutual-coupling budget. All three axes
share the `4 µm²` initial maximum triangle area, `1e-8` GMRES tolerance and
`16 µm` physical stack margin at the reference. All runs used the FasterCap
open exterior. [Combined study](evidence/fastercap-pilot-qualification/study.pb.json) ·
[Qualification report](evidence/fastercap-pilot-qualification/qualification.pb.json)

The study tests one geometry. Multiple lengths are needed to separate
distributed coupling from the finite-length end correction, and multiple
gaps to identify the sidewall coefficient and separation offset independently.
[Sidewall study design](README.md#geometry-and-fit)

## Entry-wise changes

The three off-diagonal pairs are tracked in both directions. The table shows
positive off-diagonal couplings `−C[charge ← excitation]` and the two
grounded diagonal entries `C` directly. Shifts are finer minus coarser in the
same convention. All values are in aF. The entry-wise allowance is the greater
of `2 aF` and `2%` of the magnitude at the shared reference. The limiting
entry in a transition has the highest ratio of absolute shift to allowance.

The [initial-mesh table](mesh-comparison.md) gives both shifts for every
tracked entry. The limiting entries were `B ← A` at `16→8 µm²` and
`subs ← A` at `8→4 µm²`. They used `4.58%` and `4.74%` of their allowances.

### GMRES tolerance

All 32 exported input paths and hashes matched the reference. The two
limiting changes were both `B ← subs`, at `1.12%` and `0.00313%` of its
allowance. Both transitions passed all entry-wise checks.

| Charge ← excitation | 1e-4 | 1e-6 | 1e-8 | Shift 1e-4→1e-6 | Shift 1e-6→1e-8 | Allowance |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `A` ← `B` | 392.307305 | 392.309690 | 392.309696 | +0.002385 | +0.000006 | 7.846194 |
| `B` ← `A` | 392.463814 | 392.466685 | 392.466695 | +0.002870 | +0.000010 | 7.849334 |
| `A` ← `subs` | 433.542616 | 433.453792 | 433.453701 | -0.088825 | -0.000090 | 8.669074 |
| `subs` ← `A` | 435.465748 | 435.465075 | 435.465077 | -0.000672 | +0.000001 | 8.709302 |
| `B` ← `subs` | 433.500769 | 433.403947 | 433.403675 | -0.096821 | -0.000272 | 8.668074 |
| `subs` ← `B` | 435.757438 | 435.758040 | 435.758018 | +0.000602 | -0.000022 | 8.715160 |
| `A` ← `A` | 843.439653 | 843.443486 | 843.443479 | +0.003834 | -0.000007 | 16.868870 |
| `B` ← `B` | 843.615279 | 843.620313 | 843.620304 | +0.005034 | -0.000009 | 16.872406 |

### Physical stack margin

At `8→12 µm` both mutual directions and all four wire–substrate directions
exceeded their allowances. Both grounded diagonals passed. At `12→16 µm`
both mutual directions and both grounded diagonals exceeded their allowances.
All four wire–substrate directions passed. The limiting entries were
`B ← A` and `A ← B`, at `147.71%` and `176.99%` of their allowances.

| Charge ← excitation | 8 µm | 12 µm | 16 µm | Shift 8→12 | Shift 12→16 | Allowance |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `A` ← `B` | 417.645049 | 406.196495 | 392.309696 | -11.448555 | -13.886799 | 7.846194 |
| `B` ← `A` | 417.617211 | 406.022920 | 392.466695 | -11.594291 | -13.556225 | 7.849334 |
| `A` ← `subs` | 422.317143 | 431.324668 | 433.453701 | +9.007525 | +2.129033 | 8.669074 |
| `subs` ← `A` | 424.123529 | 433.405038 | 435.465077 | +9.281509 | +2.060039 | 8.709302 |
| `B` ← `subs` | 422.602244 | 431.357721 | 433.403675 | +8.755477 | +2.045955 | 8.668074 |
| `subs` ← `B` | 424.397634 | 433.117603 | 435.758018 | +8.719969 | +2.640416 | 8.715160 |
| `A` ← `A` | 875.369991 | 860.996675 | 843.443479 | -14.373316 | -17.553195 | 16.868870 |
| `B` ← `B` | 875.568572 | 860.841072 | 843.620304 | -14.727500 | -17.220768 | 16.872406 |

Each wire retained exactly 42 input triangles with identical file hashes at
all three margins. Both substrate surface files and 21 of 23 dielectric
surface files changed at each smaller margin relative to the reference.
Changing the margin truncated and retriangulated the substrate and dielectric
surfaces. It also changed the adaptive solve's panel count. The stabilized
initial-mesh and GMRES axes at `16 µm` do not identify how much of the
smaller-margin shift comes from physical truncation or its discretization.

## Guarded runs and next check

| Setting | Input panels | Refined panels | Elapsed including export and collection (s) | Peak cgroup memory (MiB) |
| --- | ---: | ---: | ---: | ---: |
| [GMRES `1e-4`](evidence/fastercap-pilot-qualification/solver-coarse-resources.txt) | 13,630 | 47,759 | 136.862 | 5119.5 |
| [GMRES `1e-6`](evidence/fastercap-pilot-qualification/solver-medium-resources.txt) | 13,630 | 47,759 | 184.096 | 5116.9 |
| [Margin `8 µm`](evidence/fastercap-pilot-qualification/domain-small-resources.txt) | 6,990 | 54,287 | 261.066 | 5119.3 |
| [Margin `12 µm`](evidence/fastercap-pilot-qualification/domain-medium-resources.txt) | 9,544 | 48,799 | 243.917 | 4884.2 |

All four runs completed within the `5 GiB` hard cgroup limit with swap
disabled and no increase in OOM counters. The solver reported the same two
equal-permittivity dummy-interface warnings as in the
[coarse run](pilot-report.md). The native and grounded matrices passed the
physical and reciprocity checks at every level. The resource receipts include
the cgroup `max` counters.

The `12→16 µm` transition also exceeded the budget. The
[subsequent enlarged-margin check](enlarged-margin.md) tested `16`, `20`, and
`24 µm` using the same mesh and GMRES controls. The `16→20 µm` transition
passed, and the `20→24 µm` transition exceeded the budget in both mutual
coupling directions. Any new shared reference needs its own initial-mesh
and GMRES-tolerance series before the length-and-gap study can proceed.

## Offline replay

Extract the committed [initial-mesh archive](evidence/fastercap-initial-mesh/collections.tar.gz)
and the [additional collections](evidence/fastercap-pilot-qualification/additional-collections.tar.gz)
into the same fresh directory. The supplementary archive retains the four new
collection trees and their dependencies. The [combined study](evidence/fastercap-pilot-qualification/study.pb.json)
references all seven original collections by relative path and SHA-256. No
solver is needed.

```sh
evidence=examples/calibration/sky130-sidewall/evidence
mesh="$evidence/fastercap-initial-mesh"
combined="$evidence/fastercap-pilot-qualification"
(cd "$mesh" && shasum -a 256 -c SHA256SUMS)
(cd "$combined" && shasum -a 256 -c SHA256SUMS)
replay=$(mktemp -d)
cp "$combined/study.pb.json" "$replay/"
python -m tarfile -e "$mesh/collections.tar.gz" "$replay" --filter data
python -m tarfile -e "$combined/additional-collections.tar.gz" "$replay" --filter data
qualification_exit=0
kpex calibrate qualify --study "$replay/study.pb.json" \
  --out-dir "$replay/emitted" || qualification_exit=$?
test "$qualification_exit" -eq 1 && \
  cmp "$combined/qualification.pb.json" "$replay/emitted/qualification.pb.json"
```

The archived report was emitted by KPEX `0.15.0` at commit
`c02f8968930810dbdddf439cad7874b1d3afa435`, with Python `3.14.6` and NumPy
`2.4.2` using Accelerate on macOS `26.6.2 arm64`. The byte comparison uses that
toolchain. The focused replay test compares case and axis statuses, the
reference matrix and entry changes across toolchains. Energy eigenvalues can
differ in their last digits.

The production CLI exits with status `1` and writes the report because the
domain-margin axis is incomplete.
