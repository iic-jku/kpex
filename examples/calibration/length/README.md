# Repeat a finite-length calibration study

Generate an editable workflow without preparing geometry or running solvers:

```sh
kpex calibrate makefile --specification examples/calibration/length/workflow.pb.json --out-dir study
cd study
make help
make all
```

The specification is a `CalibrationWorkflowSpecification` protobuf message encoded as JSON.
It selects four `sky130A` `met1` lengths, seven named refinement runs, qualification tolerances
and a `10 aF` fit budget. These settings are an experiment, not a promise of stabilization
on every platform or approval to replace a shipped coefficient.

Targets:
- `prepare` writes the finite patterns for each distinct domain margin
- `solve` runs the named refinements sequentially
- `solve-reference` runs one named experiment
- `collect-reference` recollects its saved evidence without a solver
- `collect`, `study`, `qualify` and `fit` are offline stages
- `all` executes the complete sequence and stops on a failed stage

Use GNU Make 3.81 or later with a POSIX shell and KPEX on the Python path. Solves require
an enclosing Linux cgroup with a hard memory cap at most the specification's limit and
zero swap. For the example, configure the container with `--memory=5g --memory-swap=5g`.
The workflow verifies these limits before solving and always uses one job and one thread.
It does not provision a container or silently fall back to an unbounded host run.

Successful stages have checksums of their declared evidence. Repeating a target verifies
those bytes and reuses the result. Failed or interrupted stages retain their output without
a success stamp. Inspect and archive that output before retrying, or choose another output:

```sh
make OUT=output/experiment-2 all
make REPORT=budget-20af RESIDUAL_BUDGET_F=2e-17 fit
```

The second command reuses saved solves and creates separate collection, qualification and
fit reports. Scientific inputs or solver settings belong in the protobuf specification;
edit it and regenerate into a new directory. No target deletes previous evidence.
