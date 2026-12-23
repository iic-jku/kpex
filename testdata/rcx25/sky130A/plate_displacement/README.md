# Finite-plate references for issue #729

## 3D field solutions

The `sky130A` nominal stack has a 0.27 µm dielectric gap between these plates. Both plates span 9 µm in y. In x, `A` on `met1` spans [0, W]. The four x intervals of `B` on `met2` are [0, W], [0, W + d], [0, W − d] and [d, W + d]. Each geometry has independent 3D solutions for interplate coupling and both couplings to the substrate. [Extractor discrepancy #729](https://github.com/iic-jku/kpex/issues/729)

| Directory | W (µm) | d (µm) | Cartesian 3D solve | Palace edge / maximum mesh size (µm) |
| --- | ---: | ---: | --- | --- |
| `w1000` | 1 | 0.54 | Integrated trilinear finite elements, 10 December 2026 | 0.3 / 3 |
| `w3000` | 3 | 0.20 | Fine finite-volume grid, 9 December 2026 | 0.3 / 3 |
| `w6000` | 6 | 0.54 | Integrated trilinear finite elements, 10 December 2026 | 0.6 / 6 |

The CSV files are the unmodified `Palace` field-energy matrices from the displacement studies. The CSV row index and the three capacitance columns use terminal order `subs`, `A`, `B`. Entries are in farads. The aligned 3 × 9 µm matrix comes from the [eight-rectangle study](../../../../calibration/sky130A/nominal/magic-compatible/overlap/evidence/palace-eight-rectangles/cases/plate_3x9/reference/terminal-C.csv). The displacement runs used `kpex 0.14.0`, `kpex-plugin-palace 0.4.1`, `kpex-plugin-gmsh 0.3.1` and `Palace v0.19.0-541-gbe4b5d36` with polynomial order 3, 24 µm nominal margin and zero normal flux on the outer boundary.

Each `cartesian.txt` is the original common-grid solver output. Its header records the stack, dimensions and mesh settings. The `edge` rows change the right boundary of the upper plate. The `shift` rows move the whole plate. Columns `mutual_A_B_aF`, `A_sub_aF` and `B_sub_aF` give positive circuit capacitances in attofarads.

For the 3D comparisons, the production extractor uses a 1 nm database unit, the nominal 8 µm halo and the scaling used by `--scale y`. The 3 µm case reproduces the reported dimensions. The 1 and 6 µm cases bracket the widths studied at the same 0.54 µm displacement. Reflected translations test all three couplings. At 3 µm width, the 5, 50 and 200 nm translations also check that the mutual capacitance decreases at successive sampled distances from alignment.

The field-solver comparisons use the interval between the two 3D values plus the study's 10 aF absolute model-error budget on either side. For changes, each solver supplies its own aligned baseline. The interval accounts for observed numerical spread. For example, at 6 µm width the coarse tetrahedral and trilinear translation changes are −383.50 and −367.58 aF. When the solvers agree on the sign of a change, the extracted change must also have that sign. These checks cover isolated plates in the nominal stack.

For a 200 nm translation at 3 µm width, the two 3D solutions predict increases of 3.058 and 3.142 aF in `met1`–substrate capacitance. The `MAGIC` model predicts zero change because `met2` lies above both conductors. Integrating past the halo previously added 0.013878 aF, enough to pass the direction check within the 10 aF budget. [Halo clipping issue #739](https://github.com/iic-jku/kpex/issues/739)

Run the production comparisons with `poetry run pytest tests/rcx25/plate_displacement_test.py --runxfail` to see each discrepancy. The default run treats the known numerical misses individually as strict expected failures. An improved entry produces a strict unexpected pass so its mark can be removed.

## `MAGIC` compatibility

`test_plate_capacitance_matches_magic` compares all three couplings with `MAGIC` using `--scale false`. In these `.ext` files the fourth field of `cap "A" "B"` gives mutual capacitance. The fourth fields of `node "A"` and `node "B"` give the respective capacitances to the implicit substrate. All three are in aF.

For the 3 × 9 µm plates, translating `met2` by 200 nm changes the `MAGIC` mutual capacitance from 3984.39 to 4038.10 aF. The `met1`–substrate capacitance stays at 1669.74 aF and the `met2`–substrate capacitance rises from 906.24 to 922.621 aF. The 5 nm translations probe the first grid step on each side of alignment.

`MAGIC` starts with the full substrate perimeter capacitance and subtracts the shielded part. With `--scale false`, `KPEX/2.5D` integrates the visible fringe out to the halo. At 8 µm this leaves the raw substrate capacitances 7.1–11.8% lower for `met1` and 19.7–23.1% lower for `met2` across these geometries. [Perimeter contribution](https://github.com/RTimothyEdwards/magic/blob/6d316aa60e5aa61e6b2bfe884223d0a1c8dc8c6b/extract/ExtBasic.c#L5869-L5871) · [Shield subtraction](https://github.com/RTimothyEdwards/magic/blob/6d316aa60e5aa61e6b2bfe884223d0a1c8dc8c6b/extract/ExtCouple.c#L1888-L1908)

The test uses the same 0.025 aF absolute tolerance for each pair at both halo distances.

- At 8 µm it compares mutual capacitance directly. For each substrate reference it subtracts the unshielded fringe beyond the halo, $P c_p [1 - (2/\pi) \arctan(0.02\,c_a h)]$. Here $P$ is the actual plate perimeter in µm, $c_p$ and $c_a$ are its substrate coefficients in aF/µm and aF/µm², and $h$ is the halo in µm. All fringe shielding in these isolated layouts ends within 0.54 µm. Extension and retraction change the perimeter of `B`, while translation preserves it
- At 200,000 µm it compares all three raw capacitances directly. Even the largest omitted substrate contribution is below 0.011 aF

`MAGIC` rounds to six significant digits (up to 0.005 aF here) and uses 0.6366 for $2/\pi$ (under 0.019 aF on mutual capacitance and 0.002 aF on substrate shielding).

`KPEX/2.5D` integrates fringe up to the requested halo even when the edge search returns geometry beyond it. Extending `met2` enlarges the substrate bounding box, but the fixed `met1` plate still sees the same area and perimeter contributions with either setting of `--scale`.

To reproduce the references, copy the `sky130A.tech` deck from `open_pdks` revision `792ef67037d74c8c51811eab3ce23cf793491296`. Check the four substrate coefficients and set the three interlayer coefficients in the nominal `ngspice()` style to match the following rows.

```text
defaultareacap     allm1 metal1 25.78
defaultperimeter   allm1 metal1 40.57
defaultareacap     allm2 metal2 17.50
defaultperimeter   allm2 metal2 37.76
defaultoverlap     allm2 metal2 allm1 metal1 147.570
defaultsideoverlap allm2 metal2 allm1 metal1 57.285
defaultsideoverlap allm1 metal1 allm2 metal2 47.240
```

In an empty directory, run `magic -dnull -noconsole -rcfile /dev/null -T /path/to/sky130A.tech /path/to/magic_plates.tcl` and read the records with `grep -HE '^(cap|node) ' plate_*.ext`. For the large halo, insert `extract halo 40000000i` after `extract no resistance` in a copy of the script and rerun in a fresh directory. One internal unit is 5 nm. Both `MAGIC 8.3.486` and `8.3.712` give identical printed capacitances for both halos across all 17 geometries. The `8.3.712` defaults use `fringehalo` with `corners` disabled. [Reference layout script](magic_plates.tcl)

Run the standalone compatibility check with `poetry run pytest tests/rcx25/plate_displacement_test.py -k matches_magic`. It uses the recorded values and requires neither a `MAGIC` executable nor a field solver.

## Comparing an exported candidate

Run this from the source checkout with the directory written by
`kpex calibrate export-candidate` and a new Markdown output path.

```sh
poetry run python -m tests.rcx25.plate_displacement_review \
  rectangle-review/review plate-comparison.md
```

The report compares the nominal and candidate scenarios of the review with the
same archived fields and names the technologies the review recorded. Both must
match their recorded selections. The nominal scenario must have the layers,
physical stack, side halo and capacitances of the shipped nominal `sky130A`
technology. The candidate may differ from it only in capacitance coefficients.
The displacement experiment always uses `--scale y`, independently of the
fit's scale mode. Keep the matched-coefficient `MAGIC` test separate.

For each width and pair, read the absolute values alongside the changes
from alignment. The two residuals subtract the corresponding `Palace` and
Cartesian values separately. The checks use unrounded values, the observed
solver interval, the 10 aF budget and the sign rule above. A miss remains
visible even for an accepted fit. The report characterizes the model on the
archived layouts and makes no decision about numerical qualification or
adopting the candidate.
