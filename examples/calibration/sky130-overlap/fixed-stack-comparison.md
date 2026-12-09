# Matched fixed-stack comparison

SKY130 aligned `met1` (`A`) / `met2` (`B`) plates, 6 × 8 µm. All coupling values below are positive magnitudes in aF.
Finite physical materials are unchanged. The background has relative permittivity 2.94.
Both solvers use the same grounded rectangular exterior 16 µm beyond the fixed stack window.

| Run | A–B | B–A | A–substrate | substrate–A | B–substrate | substrate–B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| palace-coarse energy | 7827.652657 | 7827.652657 | 1959.933499 | 1959.933499 | 871.851214 | 871.851214 |
| palace-coarse charge | 7814.444102 | 7810.671481 | 1963.000577 | 1959.789010 | 875.504736 | 872.275837 |
| palace-medium energy | 7807.818083 | 7807.818083 | 1958.346860 | 1958.346860 | 871.345042 | 871.345042 |
| palace-medium charge | 7810.663376 | 7813.302232 | 1961.650770 | 1958.456693 | 873.829902 | 871.674861 |
| palace-fine energy | 7808.066351 | 7808.066351 | 1958.034824 | 1958.034824 | 871.237280 | 871.237280 |
| palace-fine charge | 7822.819443 | 7826.343617 | 1962.647884 | 1958.035194 | 875.948187 | 871.634309 |
| fastercap-coarse (18341 panels) | 7608.641735 | 7608.184639 | 1933.553191 | 1935.254783 | 775.273215 | 819.327618 |
| fastercap-fine (18606 panels) | 7608.678387 | 7608.242667 | 1930.412491 | 1933.183456 | 771.216062 | 815.397674 |
| fastercap-intermediate (32847 panels) | 7676.249358 | 7676.396543 | 1926.404990 | 1927.174855 | 837.151837 | 856.769778 |
| fastercap-final (59727 panels) | 7719.647085 | 7726.647334 | 1931.101122 | 1926.473815 | 867.553884 | 872.148986 |

Finest Palace energy/independent-charge maximum entry difference: 63.419821 aF.
Palace A–B energy change from mesh scale 2 to 1.25: 19.586306 aF.
Palace A–B final mesh step (1.5 to 1.25): 0.248268 aF.
FasterCap A–B/B–A final mesh step: 43.397727 / 50.250790 aF.
FasterCap A–B / B–A difference from Palace energy: -1.132409% / -1.042755%.
FasterCap interior row-sum residuals (should vanish for the closed enclosure): 101.236445 aF, 7.150659 aF, -10.900508 aF.

The enclosure is an additional FasterCap conductor. Holding its voltage at zero selects
the original 3×3 principal block; no matrix symmetrization or row-sum repair was applied.
This is a numerical diagnostic, not a fully qualified study or evidence of agreement with silicon.
The stronger FasterCap refinement was stopped by the resource guard before producing
a matrix. Its execution log and guard receipt are retained.

## Interpretation and reproducibility

This fixed physical stack has bounds `(-16.03, -16.03, -0.43)` to
`(22.03, 24.03, 18.3661) µm`. The grounded numerical box has bounds
`(-32.03, -32.03, -16.43)` to `(38.03, 40.03, 34.3661) µm`.
The original scene SHA-256 is
`2f13cda252c25ca87d68b67b75fc7d74524dba812cdda29488d62daccdd41db8`.
The unchanged physical slabs plus background padding match in both solvers.

The [native evidence](evidence/fixed-stack-comparison/) retains typed Palace
inputs/results, raw charge/energy CSV files, the original scene, FasterCap
numerical reports, one complete native enclosure input and resource receipts.
Meshes and redundant copies of the FasterCap geometry are omitted. Each native
experiment file records its refinement controls. No result was symmetrized or
repaired to enforce charge conservation.

- Palace mesh scales are `2`, `1.5`, `1.25`; its independent directed A–B/B–A charge changes by `12.156067 / 13.041385 aF` in the last step
- At the finest mesh, those charge estimates differ from energy by `14.753092 / 18.277266 aF`; energy symmetry by construction does not independently establish reciprocity
- FasterCap has `18341`, `18606`, `32847`, `59727` panels; its last coupling shift remains larger than the `10 aF` fitting budget
- The stronger `129190`-panel FasterCap attempt stopped at the guard's working-set threshold before producing a matrix
- No replacement coefficient or fully qualified study is claimed by this diagnostic

All solves ran serially, with one thread, in the existing IIC-OSIC-TOOLS container:
`5 GiB` total hard memory limit, no swap, and an earlier process-tree/working-set
stop. No OOM or OOM kill occurred. The finest completed Palace solve took
`119.149 s`; the finest completed FasterCap solve took `376.338 s`.

Versions and provenance:

- Core library code matches `64fe5c34524d1e4ad9e3cdf523513990c5548fdf` (same library as `53763483193c71df8398dc22759e40e6d0f7946a`)
- Gmsh library code matches `7c929f8ff9e7694c884664a345183f4371534670` (same library as `c79887fc75eb019f67d79e917a5f987034a79427`)
- Palace review source is `af087f26c5bca1ff13dfc8189f94125f1cd46f5b`; these revision references identify the reviewed implementation, not a per-run provenance record
- FasterCap `6.4.0`, source `171f2462fc33b1e67e8d02227c7d141fe95ee3ee`, clean native build
- FasterCap executable SHA-256 `d2998d5b00eda13f18d8794ef2085be6a143cea85dc8c19bd6c38513b32a3ed0`
- Palace `v0.19.0-541-gbe4b5d36`, executable SHA-256 `1cc7492f0637a1c7fbd364f63020e6963b2ffda184330f442ac8705c5cceed08`
- Python `3.12.3`, KLayout module `0.30.14` with its executable disabled, Gmsh `4.12.1.dev1`
- IIC-OSIC-TOOLS image `sha256:df6a8e5882c3177191e0ce61719ec3c6b53b18c9e1dfe441e2bbbf7d5316d73a`

The producing scripts and environment setup are retained under
[`evidence/fixed-stack-comparison/producers`](evidence/fixed-stack-comparison/producers).
They record the original execution paths and need those inputs to rerun. The guard
receipts identify the commands used; the runs did not record source revisions in a
typed receipt, so the revision references above must not be interpreted as that proof.

The directory names retain their execution-time labels. In increasing panel count,
the completed FasterCap sequence is `fastercap-coarse`, `fastercap-fine`,
`fastercap-intermediate`, then `fastercap-final`. Here `fine` names the second level,
not the strongest completed solve. The stopped `fastercap-refined/solver.log`
records `129190` panels and no completed capacitance matrix.
