# Review a nominal `sky130A` capacitance candidate

The [combined review](combined-review/README.md) applies the accepted
overlap fit alongside the retained sidewall, substrate and directional
fringe rows. The overlap change increases the worst mutual error for
both plates and fringe layouts. Keep the shipped default.

Start with the [compact checks](#check-the-compact-evidence) to inspect
the decisions offline. The [Makefile walkthrough](#prepare-the-study)
replays the `met1` sidewall rejection from 112 saved `FasterCap` solves.
The [nominal row inventory](../../../nominal-capacitance-coverage.md) identifies
the five `sky130A` targets and remaining coverage gaps.

## Check the compact evidence

Run these tests from the repository root with the [source build](../../../../DEVELOPMENT.md#building).
The tests read local files and start no field solver. Install the matching
`Palace` plugin for the checks that parse its solver metadata.

```sh
poetry run pytest tests/calibration/sidewall_example_test.py \
  tests/calibration/fringe_example_test.py tests/calibration/fringe_charge_test.py \
  tests/calibration/grounded_fringe_test.py tests/calibration/overlap_study_test.py \
  tests/calibration/substrate_study_test.py tests/calibration/combined_review_test.py
```

The compact archives preserve native numerical results, controls,
reports and resource records. Their `SHA256SUMS` files identify the
committed bytes. For the pilot and sidewall collections, the tests
recompute qualification from the retained outputs and compare the
recorded input hashes. For the newer batches, they check the native CSVs
and recompute the reported fit bounds. Neither check needs a network
connection or gives the compact files the status of complete solver runs.

## Full replay with local archives

**The 37 original archives (290 MB) are local only and have not been
published.** The [compact checks](#check-the-compact-evidence) run from
this checkout alone. Full replay and catalog export also require the
original `Gmsh` meshes and `FasterCap` panels. The production commands
verify every input digest, so regenerated geometry cannot replace them.

If you have the originals, run the following commands from the `KPEX`
repository root to verify the [checksums](full-archives.sha256) before
extraction. The example assumes a sibling `kpex-evidence` directory.
For another location, set `KPEX_CALIBRATION_ARCHIVES` to its absolute path.

```sh
export KPEX_CALIBRATION_ARCHIVES="$PWD/../kpex-evidence/dist/sky130a-2026-12-16"
receipts="$PWD/calibration/sky130A/nominal/magic-compatible/full-archives.sha256"
(cd "$KPEX_CALIBRATION_ARCHIVES" && shasum -a 256 -c "$receipts") || exit 1
```

With this variable set, the same tests use the complete collections
where available, including the production candidate export for overlap.
A missing or changed original fails the check. Unset the variable to
return to compact evidence.

[Rebuilding both combined candidates](combined-review/README.md#rebuild-both-candidates-from-complete-collections)
also requires the full substrate and fringe batch returns, separate
from the 37 archives. The following walkthrough uses only the three full
sidewall study archives and requires no field solver.

## Prepare the study

After verifying the local originals, run from the repository root
in one POSIX shell with GNU Make 3.81 or later.

```sh
set -eu
sidewall="$PWD/calibration/sky130A/nominal/magic-compatible/sidewall"
evidence="$sidewall/evidence/fastercap-full-study"
work=$(mktemp -d)
echo "$work"
flow="$work/sidewall"
out="$flow/output/baseline"
analysis="$out/analysis/replay"

(cd "$evidence" && shasum -a 256 -c SHA256SUMS)
poetry run python -m kpex calibrate makefile \
  --specification "$sidewall/workflow-fastercap.pb.json" --out-dir "$flow"
poetry run make -C "$flow" help
poetry run make -C "$flow" prepare
```

The specification fixes the geometry, technology, holdouts, tolerances
and fit budget. The 16 geometries share three preparations at physical
stack margins of `24`, `28` and `32 µm`.
The [study report](sidewall/full-study.md)
records the controls, platform, versions and executable digest.

## Collect and fit offline

Restore each run's own preparation, inputs, checkpoints and native outputs
under its run ID. Use the offline targets below. The default `all` target
includes live solves.

```sh
for bundle in mesh solver domain
do
  tar -xJf "$KPEX_CALIBRATION_ARCHIVES/sky130-sidewall--fastercap-full-study--$bundle.tar.xz" -C "$work"
done
for run in mesh-coarse mesh-medium reference solver-coarse solver-medium domain-small domain-medium
do
  cp -R "$work/collected/$run/runs" "$out/runs/$run"
done
poetry run make -C "$flow" REPORT=replay qualify
cmp "$evidence/study.pb.json" "$analysis/study.pb.json"
```

The generated `study.pb.json` in `$flow` is a template. The one in
`$analysis` binds the actual collections by relative path and SHA-256.
Check that `cmp` succeeds and that all 16 cases are `STABILIZED`
in `$analysis/qualification/qualification.pb.json`. Then run the fit.

```sh
fit_status=0
poetry run make -C "$flow" REPORT=replay fit || fit_status=$?
test "$fit_status" -eq 2
test -s "$analysis/fit/fit-sidewall.pb.json"
```

Expect `fit-sidewall` to return `1` and `make` to return `2`. Inspect
`$analysis/fit/fit-sidewall.pb.json` before continuing. This completed
fit is `REJECTED` because the predicted coupling exceeds the solver value
by `12.341 aF` at the withheld `0.56 µm` gap and `16 µm` length, above
the `10 aF` budget. A missing report or unverifiable evidence stops review.

## Export and compare

Place the [candidate specification](../../../../protos/kpex/calibration/candidate.proto)
next to the study so that its paths resolve to this replay.

```sh
cat > "$analysis/candidate-specification.pb.json" <<'JSON'
{
  "schema_version": 1,
  "fits": [{
    "study_path": "study.pb.json",
    "qualification_path": "qualification/qualification.pb.json",
    "sidewall_fit_path": "fit/fit-sidewall.pb.json"
  }]
}
JSON
poetry run python -m kpex calibrate export-candidate \
  --specification "$analysis/candidate-specification.pb.json" \
  --base-catalog "$PWD/kpex_protobuf/tech/sky130A/catalog.pb.json" \
  --out-dir "$work/export"
```

The standalone `$work/export/review/catalog.pb.json` preserves the
`nominal` default and adds the opt-in `calibration-candidate` scenario.
Read `$work/export/review/candidate.pb.json` for the decision and its effect.

- `RETAIN_BASE_COEFFICIENTS` keeps the full-pair coefficient `45.56 aF` and signed separation offset `+0.268 µm`
- `holdout_comparisons` contains seven layouts and 42 directed comparisons, including both substrate couplings
- Both catalogs predict `880.386 aF` for `A ← B` at the failing geometry, a residual of `−77.150 aF` against the solver

The fit includes local end corrections that the production formula omits.
Report fit residuals and production residuals separately. For accepted rows,
review `APPLY_FITTED_COEFFICIENTS` and the [combined catalog predictions](overlap/README.md#comparing-held-out-layouts).
If overlap changes, [refit the dependent fringe rows](overlap/README.md#refitting-fringe-with-a-proposed-overlap)
before export. The source catalog stays unchanged.

For a matched-coefficient `MAGIC` comparison, [write the candidate scenario as a
`MAGIC` extraction style](../../../../DEVELOPMENT.md#exchanging-magic-extraction-rows):

```sh
poetry run python -m scripts.gen_tech_pb.export_magic_extraction sky130A sky130A-extract.tech \
  --catalog "$work/export/review/catalog.pb.json" --scenario calibration-candidate \
  --style-name kpex_candidate --output "$work/export/sky130A-extract.tech"
```

For the combined case, compare the [two exported scenarios on the
production holdouts](combined-review/README.md#production-holdouts).
The [offline checks](combined-review/README.md#inspect-without-solver-archives)
also cover plate displacement and the independent `MAGIC` baseline.

## Starting new measurements

The [overlap pilot](overlap/README.md#pilot-before-the-full-matrix)
shows how to prepare one case and run the coarsest setting first. Verify
the hard memory limit for the whole process tree before running. The
overlap pilot uses `5 GiB`. The [finer fringe study](fringe/grounded-study.md#common-reference-workflow)
uses `8 GiB`. For live Makefile runs, disable swap and use the resource
guard with sampled RSS and a wall-clock deadline through export and
solving. Use one job and one thread per job.
Use a fresh `OUT` for new runs and a fresh `REPORT` for another analysis.
The [workflow guide](../../../../examples/calibration/length/README.md) explains stage reuse and retry.

All backends share the [execution records](../../../../protos/kpex/result/solver_execution.proto)
and [matrix conventions](../../../../protos/kpex/result/capacitance_matrix.proto).
Keep the complete run and analysis trees together.

- `solve` writes a run manifest, per-case checkpoints and an automatic collection
- A completion record can include failed cases
- `collect` checks the declared files and hashes offline
- `COLLECTED` means the backend could read the raw result
- `qualify` checks physical diagnostics and independent refinement series, including the requested native pair directions

The grounded, padded `Palace` workflows require 80 solves for
[overlap](overlap/README.md) and 88 per plate range for
[substrate](substrate/README.md), plus 16 surface-placement probes
per study. Both vary physical stack extent and exterior padding separately.
The [grounded overlap fit](overlap/grounded-rectangle-study.md)
passes the fit budget. Applying its area coefficient alone increases the
production error on both holdouts. The [grounded substrate studies](substrate/grounded-rectangle-study.md)
qualified all 16 plates and retained the nominal `met1` row. The [minimum
worst errors](substrate/surface-probes.md#lower-bound-on-the-worst-absolute-residual)
exceed `10 aF` at the reference and both probe placements in each range.
The [stack margin extension](substrate/stack-margins.md)
raises the narrow minimum to `11.938 aF` at `64 µm` and the wide minimum
to `16.624 aF` at `128 µm`. The [grounded fringe study](fringe/grounded-study.md)
stabilized all 16 layouts at a common `0.540 µm` reference using
144 measurements. Both fringe fits exceed the budget.
Even the best possible pair of coefficients misses at least one of the
nine training cases by more than `126 aF`.

The compact 64-solve archives used zero normal flux. They support historical
fit checks from native CSVs, including the [accepted overlap](overlap/eight-rectangle-study.md)
and [rejected substrate](substrate/study-report.md) fits. They cannot
qualify the grounded workflows or supply the complete collections required
for export.
