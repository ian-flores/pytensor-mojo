# Reproducing the benchmarks

Run these commands from the repository root in Bash with Pixi, a C/C++ toolchain
and Rust installed. Use the same source revision and patch on each host. Leave
each host idle apart from the experiment, keep it on AC power, and run one
section at a time. Save the output directory with the raw records. Use a fresh
directory for a new experiment and reuse it only to resume the same experiment.

| Machine | Experiments |
|---|---|
| Apple M1 Pro | All CPU protocols, gallery including PMF, GPU datasets in float32 |
| Linux x86-64 with AVX-512 | All CPU protocols and gallery |
| Linux x86-64 with AVX2 only | SIMD sweep |
| Linux ARM64 with Neoverse V2 | SIMD sweep and disassembly, five-model comparison, gallery and posteriordb |
| NVIDIA L4 on Linux | GPU datasets in float32 and float64 |

The standalone posteriordb, baseline, single-thread and large-model runners
record the checkout revision, a digest of the local sources, the sampler
binary digest and package versions. A different build or source edit needs
a fresh output path. This also applies to posteriordb `--merge`. Older
records without that information remain available for inspection with
`--tables-only` or plain baseline `tables`, but cannot be resumed or used
for strict paired reports. Use a copy for `--tables-only`, which reapplies
the current reference checks and writes the results back.

Linux needs glibc 2.34 or newer. For NVIDIA use a compatible driver as described
in the [GPU guide](gpu.md#which-gpus-work). These commands run on the current host.
They do not provision machines.

```bash
set -euo pipefail
OUT="$PWD/.cache/measurements/$(uname -s)-$(uname -m)-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
pixi install --locked
pixi run --locked build
pixi run --locked build-sampler
if [ -e .git ]; then
  git rev-parse HEAD > "$OUT/revision.txt"
  git status --short >> "$OUT/revision.txt"
else
  echo "Source archive" > "$OUT/revision.txt"
fi
pixi run --locked python -c 'import hashlib, pathlib
for name in ("pixi.lock", "pytensor_mojo/ndcodegen.py", "sampler/src/lib.rs"):
    print(name, hashlib.sha256(pathlib.Path(name).read_bytes()).hexdigest())' >> "$OUT/revision.txt"
pixi run --locked mojo --version >> "$OUT/revision.txt"
if command -v lscpu >/dev/null; then lscpu > "$OUT/cpu.txt"; fi
echo "$OUT"
```

## CPU width and unrolling

Use GNU binutils on Linux or the Xcode command-line tools on macOS. Seven
configurations per model include the existing 8-lane loop as a control. Unroll
1 means one explicit vector operation per loop iteration. The compiler may
unroll further. Each candidate must agree with the control on logp and gradient
at two points before timing. Rust times the evaluations in shuffled rounds.

```bash
pixi run --locked python bench/simd_sweep.py \
  --models hlr poisson studentt --widths 4 8 16 --unroll 2 4 \
  --reps 7 --evals 20000 --out "$OUT/simd.json" --asm-dir "$OUT/asm" \
  | tee "$OUT/simd.md"
```

For [#85](https://github.com/ian-flores/pytensor-mojo/issues/85), confirm
`avx2` without `avx512f` on one CPU and `avx512f` on the other. Compare
medians and ranges by model before changing defaults. For
[#65](https://github.com/ian-flores/pytensor-mojo/issues/65), compare
`asm/sweep_poisson_8_1.asm` with the other widths and the Mac control.
Look in the hot loop for vector instructions (NEON v registers or SVE z
registers), stack spills and scalar math calls. Check that a suspect instruction
sequence changes with a measured speed difference. A slow aggregate timing
alone cannot establish the cause.

## Five or eight models

The five-model run includes PyMC on all three CPU platforms. The eight-model
comparison adds the large models, nutpie with JAX, NumPyro and Stan on the M1 Pro
and on Linux x86-64. The Stan check compares log densities up to an additive
constant at ten points per model. The Mojo check compares log densities and
gradients with PyMC at 20 points per model. Both checks use the full datasets.
They can establish agreement at the checked points even on a busy host. Keep
the two timing protocols in separate files.

The Linux check in `bench/baselines/checks_linux_x86_64.json` covers all
eight models, including both million-row regressions. All 160 Mojo points
and 80 Stan points passed. The file records the package versions used on
the shared host. It omits Stan compilation times because some programs were
already cached. Only the Stan worker builds the additional CmdStan inputs.

```bash
pixi install --locked -e baselines
FIVE=hier_regression,poisson_glm,robust_studentt,beta_binomial,eight_schools
EIGHT="$FIVE,poisson_glm_large,hier_regression_large,geo_mmm_large"
baseline() { pixi run --locked -e baselines python bench/baselines/run.py "$@"; }
baseline run --resume --model "$FIVE" --sampler mojo,nutpie,pymc \
  --chains 4 --tune 1000 --draws 1000 --reps 5 --blas-threads 1 --out "$OUT/five.jsonl"
baseline tables --protocol five --out "$OUT/five.jsonl" > "$OUT/five.md"
```

```bash
pixi run --locked -e baselines python bench/baselines/check_mojo.py \
  --models "$EIGHT" --out "$OUT/mojo-check.jsonl"
pixi run --locked -e baselines python bench/baselines/check_stan.py \
  --models "$EIGHT" --points 10 --json "$OUT/stan-check.json"
baseline run --resume --model "$EIGHT" --sampler mojo,nutpie,nutpie-jax,pymc,numpyro,stan \
  --chains 4 --tune 1000 --draws 10000 --reps 5 --blas-threads 1 --out "$OUT/eight.jsonl"
baseline tables --protocol eight --out "$OUT/eight.jsonl" > "$OUT/eight.md"
```

Expect 75 and 240 records respectively. A failed fit is reported and can be
retried with the same command. Each protocol requires at least five distinct
seeds per model shared by every sampler, default dataset sizes, single-threaded
BLAS settings, consistent machine and version information, and finite diagnostics.
When the worker can inspect BLAS thread pools, the report also checks each
reported thread count. On Apple Accelerate only the settings may be visible.
Keep each machine's records in a separate file. To inspect a partial run, omit
`--protocol`. A row with any missing reference seed or BLAS setting is marked
incomplete. Check posterior agreement, R-hat, divergences,
effective sample size and process cleanup before interpreting times. XLA
compilation counts toward NumPyro sampling time. Use total time for a cold fit
including imports. See [the six-sampler pilot](benchmarks-full.md#six-samplers-on-eight-schools).

## Single-thread and large fits

The one-thread comparison starts with the media mix model and covers all four
small builders. The large run compares full fits including compilation, with
four chains per fit and one BLAS thread per chain. Keep the adjacent
`large_summaries` directory for the paired posterior checks. Both commands
skip completed sampler and seed pairs when repeated.

```bash
pixi run --locked python bench/launch_bench.py single-thread --reps 5 \
  --out "$OUT/single.jsonl" | tee "$OUT/single.log"
pixi run --locked python bench/launch_bench.py large --reps 5 \
  --chains 4 --tune 1000 --draws 10000 --out "$OUT/large.jsonl" | tee "$OUT/large.log"
pixi run --locked python bench/launch_bench.py large-report "$OUT/large.jsonl" > "$OUT/large.md"
```

The final tables in these logs should have five runs per row. Expect 40 and
30 records. To measure one-thread times on the three large builders as well,
add `--size large` to the single-thread command and choose a new output path.

For [#91](https://github.com/ian-flores/pytensor-mojo/issues/91), run
`large-report` separately for the M1 Pro and Linux x86-64 results. It reads
the saved fits without sampling again. The full `large` run uses the same
checks before printing its table. Each of the three models needs at least
five distinct seeds shared by both samplers, matching machine and cold-cache
settings, and a posterior summary for every fit. Keep the JSONL file and
its adjacent `<stem>_summaries` directory together when moving results.

Read the median and range alongside the worst diagnostics and the largest
paired difference in posterior means. Review the load averages and the host
logs for competing work. The records alone cannot establish that the machine
was idle or that the chains converged.

## Gallery and posteriordb

The gallery executes third-party notebooks from pinned checkouts. Use an
isolated environment without private credentials. The gallery environment is
locked for all three platforms. On Linux ARM64 the pinned `ripser` package
is unavailable, so the topological posterior predictive checks notebook can
fail at import. Keep exclusions visible.

```bash
pixi install --locked -e gallery
pixi run --locked -e gallery gallery-fetch
pixi run --locked -e gallery python bench/gallery/timing.py \
  --out "$OUT/gallery.jsonl" --budget 7200 --reps 5
pixi run --locked -e gallery python bench/gallery/timing.py \
  --out "$OUT/gallery.jsonl" --table-only
```

Each tier-A call runs on PyMC, nutpie, pytensor-mojo and NumPyro with the
notebook's draw settings and again with four chains, 1,000 tuning steps and
1,000 draws. Repetition seeds start at 100. The notebook receives its first
trace. Setup time is the time outside reported sampling, which can include
conversion and a cache hit. Timed calls share one notebook process. The
adjacent Markdown file lists incomplete comparisons and failed checks.
The JSONL contains load averages and individual diagnostics.

Rerunning skips completed notebook attempts including timeouts. Each checkpoint
records the notebook contents and the environment, including local source
edits and the sampler binary, by digest. Use a fresh output path after a
change. Older records still work with `--table-only`. To retry a
slow notebook use a separate path and three repetitions at the original
settings. Allow a separate overnight run for probabilistic matrix factorization.

```bash
pixi run --locked -e gallery python bench/gallery/timing.py \
  --notebooks probabilistic_matrix_factorization --as-written-only \
  --budget 43200 --reps 3 --out "$OUT/pmf.jsonl"
pixi run --locked python bench/posteriordb/sweep.py --fetch
pixi run --locked python bench/posteriordb/sweep.py --reps 5 --out "$OUT/posteriordb.json"
```

Review all 28 posteriordb reference comparisons and load averages in the JSON. An explicit
`--out` keeps the new coverage and ranking tables beside their records and
preserves the previous published sweep.

### MovieLens diagnostic

To check the 26,250-parameter MovieLens model by itself, run the following
command from a fresh, isolated gallery environment after `gallery-fetch` and
`build-sampler`. It executes the pinned notebook in the current Python process.
It replaces the single sampling call with four Mojo chains, checks the log
density and gradient against PyMC at 20 points, and keeps the notebook's 500
warmup and 500 retained draws. The report includes diagnostics for both factor
matrices and the notebook's prediction errors. Keep this separate from the
multi-sampler comparison. The notebook expects an xarray Dataset for its
prediction step, so the runner gives it the posterior group of the DataTree
as a Dataset with the original chain and draw axes.

```bash
pixi run --locked -e gallery python bench/gallery/pmf.py --seed 100 --out "$OUT/pmf.json"
```

The separate Linux run in `bench/gallery/pmf_linux_x86_64.json` reached the
last cell. Test RMSE was 0.9201 for the posterior predictions and 1.1406 for
the notebook's maximum a posteriori estimate. **The latent factors did not
mix well.** There were no divergences, but the largest R-hat across their
26,250 coordinates was 3.72 and the smallest bulk ESS was 4.4. Prediction
error alone cannot establish convergence.

This single run used a shared AMD EPYC VM and a cached model library.
Sampling took 336.55 seconds. The Python sampling call took 337.52 seconds
including trace conversion. Both exclude the separate diagnostics and the
prediction loop. The historical gallery tables still describe the original
timed-out attempt. There is no paired timing for this notebook yet.

#### Check how rotation affects predictions

The model has zero-centered isotropic priors. Applying the same orthogonal
matrix to both sets of factors leaves their prior densities and every dot
product unchanged. Chains can disagree on a coordinate while predicting
the same rating. Compare the raw diagnostics with the following checks.

```bash
pixi run --locked -e gallery python bench/gallery/pmf.py --seed 100 \
  --mixing-only --out "$OUT/pmf-mixing.json"
```

This stops after sampling. It aligns each draw to the first retained draw of
chain 0 with one joint orthogonal Procrustes transform for users and movies.
Alignment is reference-dependent and used only to diagnose rotations.
The row lengths and held-out dot products are invariant to this choice.
The calculation uses blocks of up to 64 rows or ratings. It keeps chain and draw
axes separate and leaves the original draws unchanged.

The conditional means are dot products **before** adding noise or clipping
to the rating scale. Their errors differ from the notebook's posterior
prediction errors above. Each chain's mean prediction had a test RMSE
between 0.9278 and 0.9284. For an individual rating the largest spread
between chain means was 0.742 stars. The 95th percentile was 0.186 stars.

The [seed-100 rerun](https://github.com/ian-flores/pytensor-mojo/blob/main/bench/gallery/pmf_mixing_linux_x86_64.json)
reproduced the original worst raw diagnostics. No chain diverged or hit
maximum tree depth. R-hat here is the rank-normalized split statistic.
The ESS column is the minimum bulk effective sample size over four chains.

| Quantity | Count | R-hat ≥ 1.01 | Worst R-hat | Min bulk ESS |
|---|---:|---:|---:|---:|
| Raw coordinates | 26,250 | 25,835 | 3.717 | 4.4 |
| Aligned coordinates | 26,250 | 9,107 | 1.542 | 7.2 |
| Factor row lengths | 2,625 | 213 | 1.196 | 14.1 |
| Held-out conditional means | 10,000 | 2,843 | 1.313 | 10.0 |
| Test RMSE per draw | 1 | 0 | 1.002 | 1,321.3 |

**Aggregate error hides disagreement on individual ratings.** Rotation
explains part of the coordinate disagreement, yet 28.43% of held-out
conditional means still cross the R-hat threshold. Of those 10,000
predictions, 1,588 have bulk ESS below 400. This single seed does not
establish convergence or isolate a backend defect. Keep the run out of the
timing comparison.

#### Longer MovieLens chains

**Longer chains helped. The blocked sampler cleared both prediction checks
on two seeds.** With four chains, extending each NUTS chain from 500 to
2,000 retained draws reduced the number of held-out conditional means with
R-hat of at least 1.01 from 2,843 to 855. The first 500 draws of the longer
run reproduced the earlier prediction diagnostics exactly.

| Sampler | Seed | Draws per chain | R-hat ≥ 1.01 | Worst R-hat | Bulk ESS < 400 | Min bulk ESS | Largest chain gap in stars |
|---|---:|---:|---:|---:|---:|---:|---:|
| NUTS | 100 | 500 | 2,843 | 1.3128 | 1,588 | 10 | 0.742 |
| NUTS | 100 | 2,000 | 855 | 1.1516 | 432 | 18 | 0.636 |
| Blocked Gibbs | 100 | 2,000 | 1,518 | 1.2410 | 819 | 12 | 0.676 |
| Overrelaxed, one sweep | 100 | 2,000 | 53 | 1.0343 | 23 | 141 | 0.375 |
| Overrelaxed, 16 sweeps | 100 | 2,000 | 0 | 1.0017 | 0 | 1,902 | 0.082 |
| Overrelaxed, 16 sweeps | 101 | 2,000 | 0 | 1.0019 | 0 | 1,987 | 0.069 |

Counts cover all 10,000 held-out ratings. The last column gives the largest
range across four chain means for a single rating. Ordinary blocked Gibbs
did worse than longer NUTS. Moving across each conditional mean with
correlation −0.8 helped substantially at the same number of Gibbs sweeps.
The last two rows do 16 times as many post-warmup sweeps, retaining every
sixteenth state. These runs assess mixing at different computational budgets.

This sampler relies on the pinned model's Gaussian conditionals and
isotropic priors. The standard NUTS path and gallery comparison are
unchanged. See the [method and reproduction commands](https://github.com/ian-flores/pytensor-mojo/blob/main/bench/gallery/pmf_study.md)
and [aggregate results](https://github.com/ian-flores/pytensor-mojo/blob/main/bench/gallery/pmf_study_linux_x86_64.json).

## Equal-sized GPU datasets

Run float32 on the M1 Pro and L4. Repeat with float64 only on the L4.
Each measurement compares a single batch of HMC chains to separate CPU NUTS
fits. Check every dataset's posterior, warmup and divergences as well as the
medians. Keep the driver and device details with the L4 records.

```bash
pixi run --locked python gpu/datasets_check.py --counts 1 8 32 128 \
  --rows 32 --dtype float32 --reps 5 > "$OUT/datasets-f32.jsonl"
# NVIDIA L4 only
nvidia-smi > "$OUT/nvidia.txt"
pixi run --locked python gpu/datasets_check.py --counts 1 8 32 128 \
  --rows 32 --dtype float64 --reps 5 > "$OUT/datasets-f64.jsonl"
```

## Local checks under load

The gallery pilot in `bench/gallery/timing_m1_pilot.jsonl` ran both calls of
`GLM-robust` twice at each setting. All 32 fits passed the checks with zero
divergences. The three-repeat posteriordb pilot in `bench/posteriordb/pilot_m1.json`
matched the eight-schools reference posterior. These check the procedure only.
To reproduce the small runs after fetching the pinned data, use separate paths.

```bash
pixi run --locked -e gallery python bench/gallery/timing.py --notebooks GLM-robust \
  --offline --budget 900 --reps 2 --out "$OUT/gallery-pilot.jsonl"
pixi run --locked python bench/posteriordb/sweep.py \
  --models eight_schools-eight_schools_noncentered --reps 3 --out "$OUT/pilot.json"
```

## Reviewing results

Check for throttling, competing workloads, missing records and mismatches
before adding new measurements to the published tables. Preserve each
machine's raw records under a separate name in `bench/`. Regenerate and
check the site after updating the table inputs in `docs/gen/build_assets.py`.

```bash
pixi run --locked docs-assets
pixi run --locked python docs/gen/build_assets.py --check
pixi run --locked -e docs docs-build
```

## Resuming long runs on an idle Mac

For the three large models alone, use the default environment and sampler
from the setup at the top of this page. Start from a clean checkout and a
fresh output directory. This skips the Stan, gallery and posteriordb setup.

```bash
pixi run --locked python bench/idle.py --large-only --out "$OUT"
pixi run --locked python bench/launch_bench.py large-report "$OUT/large.jsonl" > "$OUT/large.md"
```

To resume, reuse the same output directory and keep `--large-only`. The full
queue uses its own directory. Both modes apply the power and idle checks below.

### Running the full queue

Start with the environment setup above, a clean checkout, the pinned notebook and
posteriordb data, and an isolated environment without personal credentials.
Choose a fresh output directory under `.cache` and keep using it when restarting.

```bash
pixi install --locked -e baselines
pixi install --locked -e gallery
pixi run --locked -e gallery gallery-fetch
pixi run --locked python bench/posteriordb/sweep.py --fetch
pixi run --locked python bench/idle.py --out "$OUT"
```

The queue waits for AC power, five minutes without input and less than 15% CPU
use over five seconds. It runs one protocol at a time. Input or loss of AC power
stops the active fit or notebook at the next five-second check. The next idle
period restarts that unit from scratch. The other completed fits, notebooks
and posteriordb models remain on disk. The Mac can sleep between jobs.

Inspect `$OUT/queue.json` for the source revision, current step and completed
steps. The adjacent logs record each command's output. A failed stage skips
its dependents and leaves independent protocols in the queue. Review the
failure log and restart with the same command. A different revision requires
a fresh directory. Use Ctrl-C to stop or add `--once` to exit when busy.
Review individual records for timeouts, convergence and competing workloads
before publishing any timing. Finishing a command does not certify its results.
