# Initial mesh comparison for the `met1` sidewall pilot

The [pilot geometry](pilot-report.md) used two `1 µm × 4 µm` nominal `sky130A`
`met1` wires at a `0.28 µm` drawn gap. The three FasterCap runs used the same
prepared scene, `16 µm` physical stack margin, open exterior, `1e-8` GMRES
tolerance and manual refinement control `-m 0.0001953125`. Only the maximum
initial triangle area changed.

Production qualification reported the initial-mesh axis as **`STABILIZED`** for
this geometry. Both successive changes met the entry-wise allowance. The case
status is **`INCOMPLETE`** because the linear-solver-tolerance and domain-margin
series are still missing. One wire length cannot separate distributed coupling
from the finite-length end correction, and one gap cannot identify the separation
offset independently of the sidewall coefficient.
[Study](evidence/fastercap-initial-mesh/study.pb.json) ·
[Qualification](evidence/fastercap-initial-mesh/qualification.pb.json)

| Maximum initial area (µm²) | Input panels | Refined panels | Elapsed including export and collection (s) | Peak cgroup memory (MiB) |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 9,958 | 47,185 | 250.711 | 4863.8 |
| 8 | 11,343 | 47,717 | 475.601 | 5119.7 |
| 4 | 13,630 | 47,759 | 238.589 | 5119.8 |

The fine runs finished under the `5 GiB` hard cgroup limit with swap disabled
and no increase in OOM counters. The cgroup recorded 1,091 and 115 additional
`max` events at `8` and `4 µm²`, respectively. Each run reported the same two
equal-permittivity dummy-interface warnings and passed the native and grounded
matrix diagnostics. [8 µm² resource receipt](evidence/fastercap-initial-mesh/mesh-8-resources.txt) ·
[4 µm² resource receipt](evidence/fastercap-initial-mesh/mesh-4-resources.txt)

The table uses positive off-diagonal coupling, `−C[charge ← excitation]`.
Diagonal rows use `C` directly. Shifts are finer minus coarser in the same
convention. All values are in aF. The allowance is the greater of `2 aF` and
`2%` of the magnitude at `4 µm²`. The two directions are reported separately.

| Charge ← excitation | 16 µm² | 8 µm² | 4 µm² | Shift 16→8 | Shift 8→4 | Allowance |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `A` ← `B` | 392.126625 | 392.393128 | 392.309696 | +0.266504 | -0.083433 | 7.846194 |
| `B` ← `A` | 392.145235 | 392.504477 | 392.466695 | +0.359243 | -0.037783 | 7.849334 |
| `A` ← `subs` | 433.993267 | 433.695300 | 433.453701 | -0.297967 | -0.241598 | 8.669074 |
| `subs` ← `A` | 436.043807 | 435.877681 | 435.465077 | -0.166126 | -0.412604 | 8.709302 |
| `B` ← `subs` | 433.684750 | 433.512189 | 433.403675 | -0.172561 | -0.108514 | 8.668074 |
| `subs` ← `B` | 435.845695 | 436.160700 | 435.758018 | +0.315005 | -0.402681 | 8.715160 |
| `A` ← `A` | 843.454895 | 843.384510 | 843.443479 | -0.070385 | +0.058969 | 16.868870 |
| `B` ← `B` | 843.340145 | 843.465615 | 843.620304 | +0.125470 | +0.154689 | 16.872406 |

The next check is the GMRES-tolerance series at `4 µm²` and `16 µm` margin.
Reuse the existing `1e-8` reference and compare `1e-4` and `1e-6` in separate
runs under the same resource guard. The `8` and `12 µm` domain margins then
complete the independent domain series for this geometry.

## Offline replay

The archive contains the three original collection trees, including prepared
scenes, solver inputs, run manifests, checkpoints and full-precision outputs.
The study names the collections by relative path and exact SHA-256. The
archive contains regular files only and preserves their contents. Its member
order, permissions, ownership and timestamps are fixed.

From the repository root, verify the checksums in
[`SHA256SUMS`](evidence/fastercap-initial-mesh/SHA256SUMS) and extract a fresh
copy for the production qualification command. No solver is needed.

```sh
evidence=examples/calibration/sky130-sidewall/evidence/fastercap-initial-mesh
(cd "$evidence" && shasum -a 256 -c SHA256SUMS)
replay=$(mktemp -d)
cp "$evidence/study.pb.json" "$replay/"
python -m tarfile -e "$evidence/collections.tar.gz" "$replay" --filter data
qualification_exit=0
kpex calibrate qualify --study "$replay/study.pb.json" \
  --out-dir "$replay/emitted" || qualification_exit=$?
test "$qualification_exit" -eq 1 && \
  cmp "$evidence/qualification.pb.json" "$replay/emitted/qualification.pb.json"
```

Exit status `1` accompanies the written `INCOMPLETE` case because the study
omits the GMRES-tolerance and physical-stack-margin series. The archived report
was emitted by KPEX `0.15.0` at commit `1c31472775e33f235b58690bba6703904e62d2af`,
with Python `3.14.6` and NumPy `2.4.2` using Accelerate on macOS `26.6.2` `arm64`.
The byte comparison uses that toolchain. On other builds the reported energy
eigenvalues can differ in their last digits. The [coarse pilot report](pilot-report.md)
records the solver build used to generate the native matrices.
