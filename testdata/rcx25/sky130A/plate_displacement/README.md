# Finite-plate references for issue #729

## 3D field solutions

The `sky130A` nominal stack has a 0.27 µm dielectric gap between these plates. Both plates span 9 µm in y. In x, `A` on `met1` spans [0, W]. The four x intervals of `B` on `met2` are [0, W], [0, W + d], [0, W − d] and [d, W + d]. Each geometry has independent 3D solutions for interplate coupling and both couplings to the substrate. [Extractor discrepancy #729](https://github.com/iic-jku/kpex/issues/729)

| Directory | W (µm) | d (µm) | Cartesian 3D solve | Palace edge / maximum mesh size (µm) |
| --- | ---: | ---: | --- | --- |
| `w1000` | 1 | 0.54 | Integrated trilinear finite elements, 10 December 2026 | 0.3 / 3 |
| `w3000` | 3 | 0.20 | Fine finite-volume grid, 9 December 2026 | 0.3 / 3 |
| `w6000` | 6 | 0.54 | Integrated trilinear finite elements, 10 December 2026 | 0.6 / 6 |

The CSV files are the unmodified `Palace` field-energy matrices from the displacement studies. The CSV row index and the three capacitance columns use terminal order `subs`, `A`, `B`. Entries are in farads. The aligned 3 × 9 µm matrix comes from the [eight-rectangle study](../../../../examples/calibration/sky130-overlap/evidence/palace-eight-rectangles/cases/plate_3x9/reference/terminal-C.csv). The displacement runs used `kpex 0.14.0`, `kpex-plugin-palace 0.4.1`, `kpex-plugin-gmsh 0.3.1` and `Palace v0.19.0-541-gbe4b5d36` with polynomial order 3, 24 µm nominal margin and zero normal flux on the outer boundary.

Each `cartesian.txt` is the original common-grid solver output. Its header records the stack, dimensions and mesh settings. The `edge` rows change the right boundary of the upper plate. The `shift` rows move the whole plate. Columns `mutual_A_B_aF`, `A_sub_aF` and `B_sub_aF` give positive circuit capacitances in attofarads.

For the 3D comparisons, the production extractor uses a 1 nm database unit, the nominal 8 µm halo and the scaling used by `--scale y`. The 3 µm case reproduces the reported dimensions. The 1 and 6 µm cases bracket the widths studied at the same 0.54 µm displacement. Reflected translations test all three couplings. At 3 µm width, the 5, 50 and 200 nm translations also check that the mutual capacitance decreases at successive sampled distances from alignment.

The field-solver comparisons use the interval between the two 3D values plus the study's 10 aF absolute model-error budget on either side. For changes, each solver supplies its own aligned baseline. The interval accounts for observed numerical spread. For example, at 6 µm width the coarse tetrahedral and trilinear translation changes are −383.50 and −367.58 aF. When the solvers agree on the sign of a change, the extracted change must also have that sign. These checks cover isolated plates in the nominal stack.

Run the production comparisons with `poetry run pytest tests/rcx25/plate_displacement_test.py --runxfail` to see each discrepancy. The default run treats the known numerical misses individually as strict expected failures. An improved entry produces a strict unexpected pass so its mark can be removed.

## `MAGIC` compatibility

`test_mutual_plate_capacitance_matches_magic` compares the production extractor with the mutual capacitance in each `MAGIC` output record (`cap "A" "B"`, in aF). It runs with `--scale false` and an 8 µm halo. At 3 µm width, the 200 nm translation changes the `MAGIC` result from 3984.39 to 4038.10 aF. The 5 nm translations probe the first grid step on each side of alignment. Only the three interlayer coefficients were matched for this comparison.

To reproduce the references, copy the `sky130A.tech` deck from `open_pdks` revision `792ef67037d74c8c51811eab3ce23cf793491296` and set the three nominal `ngspice()` rows as shown below.

```text
defaultoverlap     allm2 metal2 allm1 metal1 147.570
defaultsideoverlap allm2 metal2 allm1 metal1 57.285
defaultsideoverlap allm1 metal1 allm2 metal2 47.240
```

In an empty directory, run `magic -dnull -noconsole -rcfile /dev/null -T /path/to/sky130A.tech /path/to/magic_plates.tcl` and read the mutual records with `grep -H '^cap ' plate_*.ext`. The two reference versions, `MAGIC 8.3.486` and `8.3.712`, give the same printed mutual capacitances. The `8.3.712` defaults use `fringehalo` with `corners` disabled. [Reference layout script](magic_plates.tcl)

Run the standalone compatibility check with `poetry run pytest tests/rcx25/plate_displacement_test.py -k matches_magic`. It uses the recorded values and requires neither a `MAGIC` executable nor a field solver.
