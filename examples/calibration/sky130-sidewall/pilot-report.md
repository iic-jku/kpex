# Coarse SKY130 `met1` sidewall pilot

The [pilot specification](pilot-patterns.pb.json) prepared one nominal
`sky130A` `met1` wire pair, each `1 µm` wide and `4 µm` long, at a
`0.28 µm` drawn gap and a `16 µm` physical stack margin. FasterCap used
an open exterior and the [documented coarse controls](README.md#pilot-and-full-run).

## Native capacitance matrix

The native terminal order is `g1_subs`, `g2_A`, `g3_B`. Rows identify the
excited conductor and columns identify where charge is measured. The table shows
the signed matrix in aF, rounded for display.

| Excitation / charge | `subs` | `A` | `B` |
| --- | ---: | ---: | ---: |
| `subs` | 5265.138710 | −433.993267 | −433.684750 |
| `A` | −436.043807 | 843.454895 | −392.145235 |
| `B` | −435.845695 | −392.126625 | 843.340145 |

| Reciprocal pair | Absolute difference (aF) | Allowance (aF) |
| --- | ---: | ---: |
| `A` ↔ `B` | 0.018610 | 7.842905 |
| `A` ↔ `subs` | 2.050540 | 8.720876 |
| `B` ↔ `subs` | 2.160945 | 8.716914 |

The within-matrix reciprocity check uses the greater of `2 aF` and `2%` of
the larger entry magnitude for each pair. The check passed for all three pairs.
The minimum eigenvalue of the symmetric part of the native matrix was
`373.926588 aF`. The two skipped dielectric interfaces had equal relative
permittivity on both sides, `4.1` and `4.0` respectively.

This one coarse result measures reciprocity at one setting. Mesh, physical stack
extent and linear solver convergence remain untested. No coefficient fit or
numerical qualification was performed, and the shipped coefficients are unchanged.

## Solver and resource use

| Quantity | Observed |
| --- | ---: |
| Input panels | 9,958 |
| Refined panels | 47,185 |
| Potential estimates (native report `links` field) | 119,150,436 |
| Total links (native log) | 119,197,621 |
| Native elapsed time | 249.908 s |
| Guarded solve, including export and collection | 250.711 s |
| Peak sampled process-tree RSS | 2,019.7 MiB |
| Peak sampled cgroup working set | 3,724.1 MiB |
| Peak sampled cgroup memory | 4,863.8 MiB |

The process tree ran in a Linux cgroup with a `5 GiB` hard limit and swap disabled.
The guard observed one native process and one actual thread, with no guard stop or
increase in the OOM counters.

## Provenance and replay

- KPEX `0.15.0` at commit `2013e16cbacd91899b11537a3d4b319afc40610e`
- KLayout Python module `0.30.14` and Python `3.12.3`
- FasterCap `6.4.0` on Linux `aarch64`, build revision `171f2462fc33b1e67e8d02227c7d141fe95ee3ee` with `source_dirty` set for FasterCap in the native report
- FasterCap binary SHA-256 `4791a971ae7bc725e3ed10ea59541275f656df6066be73f0e56b386482f16533`
- IIC-OSIC-TOOLS image ID `sha256:df6a8e5882c3177191e0ce61719ec3c6b53b18c9e1dfe441e2bbbf7d5316d73a`
- Pilot specification SHA-256 `beb50e9a187d0a89c859645d7a4999a11414457bdee946b0b5aff9e5209eedff`
- Prepared scene SHA-256 `ce5fcb8dfb801222a2adb6ce3e756112e8e0315b2f2e89f781684cd32a654a50`

The [native numerical report](evidence/fastercap-coarse/numerical-report.json)
retains the original solver values and terminal order. The
[native matrix](evidence/fastercap-coarse/native-matrix.pb.json) retains the
same signed entries and order after KPEX's `1e-6` conversion to farads for
micrometre input coordinates. These files suffice to check the matrix and
reciprocity independently. The [native log](evidence/fastercap-coarse/solver-log.txt)
records the warnings, panel counts and elapsed time. The
[guard receipt](evidence/fastercap-coarse/resources.txt) uses a portable
interpreter name for the recorded command.
[SHA-256 hashes](evidence/fastercap-coarse/SHA256SUMS) cover these archived files.

The compact archive omits the prepared scene and technology snapshot, exported
solver inputs, run manifest and execution checkpoint. To run `kpex calibrate collect`,
regenerate the complete preparation and solve directories with the
[documented pilot commands](README.md#pilot-and-full-run), or use an intact
saved run. Offline collection of the intact run reproduced its original
collection byte for byte.
