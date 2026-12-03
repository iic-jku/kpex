# Qualify a SKY130 overlap experiment

These inputs compare equally sized, fully aligned `sky130A` `met1` and `met2` plates.
They exercise the calibration framework for [#684](https://github.com/iic-jku/kpex/issues/684); they do not supply accepted
replacement coefficients. The installed overlap coefficient remains `147.570 aF/µm²`.
The [pilot report](pilot-report.md) records the rejected Palace qualification and the
additional KQCircuits/Elmer comparison. Neither establishes agreement with silicon.

## Experiment

- Training rectangles: `2 × 4`, `2 × 10`, `4 × 4`, `4 × 10`, `6 × 8` and `6 × 12 µm`
- Held-out rectangles: `3 × 9` and `5 × 6 µm`, excluded from fitting
- Fit terms: area, perimeter and a constant offset
- Fit budget: `10 aF`, distinct from numerical qualification
- Qualification allowance: the greater of `2 aF` and `2%` of the reference entry
- Tracked native pairs: `A` ↔ `B`, `A` ↔ `subs` and `B` ↔ `subs`, in both directions

Each workflow is a `CalibrationWorkflowSpecification` encoded as protobuf JSON.
The two workflows have identical patterns, roles, table targets and tolerance settings.
Each changes one numerical control per refinement series. Their finite dielectric domain
margins are `8`, `12` and `16 µm`.

The exterior boundary conditions differ: FasterCap uses an open exterior with the reference
potential at infinity, while this Palace experiment uses zero normal flux on a finite
exterior box. Increasing the domain margin checks the effect of this truncation. Equal
geometry alone does not establish that the boundary conditions are equivalent.

## Generate repeatable runs

From the repository root, generate the FasterCap workflow without running a solver:

```sh
kpex calibrate makefile \
  --specification examples/calibration/sky130-overlap/workflow-fastercap.pb.json \
  --out-dir overlap-fastercap
make -C overlap-fastercap help
```

For Palace, generate a separate output directory:

```sh
kpex calibrate makefile \
  --specification examples/calibration/sky130-overlap/workflow-palace.pb.json \
  --out-dir overlap-palace
```

This needs the
Palace calibration backend and its protobuf controls (`kpex 0.14.0` and
`kpex-plugin-palace 0.4.0`, or their corresponding development sources until published).

The Palace refinement keeps polynomial order `2` and the maximum-to-edge mesh-length
ratio `10` fixed. Edge lengths are `0.6`, `0.3` and `0.15 µm`. Its independent linear
solver tolerance series is `1e-6`, `1e-8`, `1e-10`.

The FasterCap experiment uses manual refinement `0.0001953125`, initial maximum triangle
areas `16`, `8`, `4 µm²` and linear solver tolerances `1e-4`, `1e-6`, `1e-8`.
The adaptive refinement parameter stays fixed when varying the initial mesh. Inspect
recorded panel counts; nominal settings alone do not prove a refinement sequence.

## Pilot before the full matrix

`pilot-patterns.pb.json` is a `PatternSetSpecification` containing only the `6 × 8 µm`
case at `16 µm` margin. It permits a cheap first check before running all eight shapes.
It is not enough to fit area, perimeter and a constant offset.

After generating the Palace workflow, run the pilot with its typed options:

```sh
kpex calibrate prepare --pdk sky130A \
  --patterns examples/calibration/sky130-overlap/pilot-patterns.pb.json \
  --out-dir overlap-pilot
kpex calibrate solve --manifest overlap-pilot/manifest.json \
  --solver palace --solver-options overlap-palace/options/mesh-coarse.pb.json \
  --jobs 1 --threads-per-job 1 --solver-timeout-seconds 900 \
  --out-dir overlap-pilot-coarse
```

Replace `mesh-coarse` with `mesh-medium` and `reference`, choosing a new output directory
for every run. Direct `calibrate solve` does not enforce a memory cap: run these commands
inside the same verified containment and process-tree guard as the generated workflow.

## Resource and acceptance limits

- Use the existing solver container with a verified `5 GiB` hard cap and disabled swap
- Run one solve at a time and request one thread per job
- Retain the process-tree RSS guard and wall-clock deadline, including during mesh export
- Preserve native output and checkpoints when a run fails or qualification rejects it
- Do not interpret a symmetric field-energy matrix as independent reciprocity evidence
- Require surface-charge reciprocity and agreement with field energy before accepting Palace evidence
- Keep coefficients unchanged if any required qualification or fit-budget check fails

A complete eight-shape workflow has 56 solves. Begin with the pilot: the current Palace
pilot fails substrate reciprocity and energy/charge agreement even though all solves
converge. Running the remaining shapes cannot repair that failed prerequisite.
Numerical agreement between solvers would still not validate the technology against silicon.

Once the pilot supports proceeding, individual runs and the complete workflow are available
inside the verified resource guard:

```sh
make -C overlap-palace solve-mesh-coarse
make -C overlap-palace all
```

The KQCircuits comparison in the report uses its export-only plugin and Elmer run scripts.
It is not a `calibrate solve --solver kqcircuits` workflow and has not passed the full
domain, mesh and linear-solver qualification sequence.

Palace documents the distinction between field energy and electric surface flux in its
[postprocessing guide](https://awslabs.github.io/palace/stable/guide/postprocessing/).
Surface-charge capacitance is obtained from electric flux divided by the recorded terminal
excitation voltage; the voltage must not be assumed to be `1 V`.
