# Plan: replicate the PyMC example gallery and benchmark it

Status: draft, 2026-11-29. Owner: pytensor-mojo maintainers.

## 1. Goal

Run every example in the [PyMC example gallery](https://www.pymc.io/projects/examples/en/latest/gallery.html)
(150 notebooks in 16 sections) through pytensor-mojo and four baselines, on Apple Silicon
Macs and on a Linux cluster. For every model, record whether it runs, whether it is correct,
and how fast it is.

The deliverable is a regenerated, test-checked coverage and benchmark report in the docs, in
the same style as the posteriordb page. Behind it is a harness that anyone can re-run.

### Success criteria

1. **Classification.** Every one of the 150 notebooks has a status, with a reason for every
   non-success.
2. **Correctness.** Every model that our backend runs passes the correctness gates in
   section 5 before any of its timings is published.
3. **Benchmarks.** Every timing in the report follows the protocol in section 6 and can be
   reproduced from one command per machine class.
4. **Roadmap.** The missing ops are ranked by how many gallery models each one would
   unblock, and that ranking feeds the roadmap.

## 2. Baselines

| Baseline | How it runs | What it tells us |
|---|---|---|
| PyMC default NUTS | `pm.sample()`, C backend | What gallery users actually experience |
| nutpie (numba) | `nutpie.sample(compile_pymc_model(...))` | The same nuts-rs sampler as ours, so it isolates the logp/gradient code |
| NumPyro / BlackJAX | `pm.sample(nuts_sampler="numpyro" / "blackjax")` | The JAX alternative; on CPU on Macs, and on GPU on Linux GPU nodes |
| Published notebook outputs | Parsed from the stored notebook outputs | Whether we reproduce what each example reports |

The comparisons differ in what they hold constant, and the report says so for each one.

- **Against nutpie**, the comparison is like for like: same sampler, same settings. This is
  the headline number.
- **Against PyMC default and NumPyro/BlackJAX**, the samplers, adaptation and defaults all
  differ, so we compare ESS per second and wall time, not raw draws.
- **NumPyro/BlackJAX on GPU against our CPU backend** is not apples to apples. It is reported
  separately until pytensor-mojo has a GPU path. See "Apple GPU many-chain sampler" on the
  roadmap.

## 3. Inventory and classification

From the gallery as of 2026-11-29, pinned to one pymc-examples commit:

| Section | n | Expected first-pass tier |
|---|---:|---|
| Introductory, Library Fundamentals | 6 | A (mostly); 4 are hosted on the PyMC docs site, not in pymc-examples |
| How to | 13 | mixed: A/B, plus C (black-box/JAX likelihoods, ModelBuilder, debugging) |
| Generalized Linear Models | 16 | A; B for truncated/censored (CDFs) and rolling regression (GaussianRandomWalk) |
| Case Studies | 17 | mixed: A/B (SEM/CFA need linalg; SSM and RL need Scan) |
| Causal Inference | 14 | A mostly; B where GPs or BART appear |
| Gaussian Processes | 18 | B: linalg (landed in #6), HSGP, Kronecker, sparse approximations |
| Time Series | 9 | B: Scan (in progress), GaussianRandomWalk, SDE |
| Spatial Analysis | 3 | B: CAR/ICAR (sparse or dense precision) |
| Diagnostics and Model Criticism | 4 | A; Bayes factors uses SMC (C) |
| BART | 4 | C: PGBART is not a gradient sampler |
| Mixture Models | 6 | B: marginalized mixtures, DiscreteMarkovChain; DP mixtures |
| Survival Analysis | 5 | A/B: censoring needs CDFs (erf/erfc, incomplete gamma) |
| ODE Models | 4 | B: Scan, or C for the `pm.ode` / black-box gradient variants |
| MCMC (samplers) | 7 | C: SMC, ABC, DEMetropolis(Z), compound and custom steps; A for the JAX/Numba page |
| Variational Inference | 5 | C for the inference method; the model's logp is still benchmarkable |
| Statistical Rethinking Lectures | 19 | A mostly; B for GPs, social networks and measurement error |

Tiers:

- **A: runs today.** NUTS-eligible, and `missing_ops()` is empty.
- **B: needs ops.** NUTS-eligible, but blocked on missing ops. We record which ops.
- **C: not a backend workload.** Non-gradient samplers, black-box Ops, or VI-only content. We
  still run the baselines, and we benchmark the logp/gradient kernel wherever a `pm.Model`
  exists. Sampling is marked N/A, with the reason.
- **X: broken upstream.** The notebook fails on our pinned PyMC version with the baselines
  alone. We record it and don't count it against us.

The tier column above is a guess. Phase 1 replaces it with measured tiers.

## 4. Harness design

**Principle: run the notebooks themselves; don't hand-port 150 models.** Hand-porting worked
for 28 posteriordb models but does not scale, and it drifts from the source.

1. **Source.** Pin a pymc-examples commit (plus the PyMC docs core notebooks). Convert each
   notebook to a script with jupytext and run it headless with nbclient in a pinned pixi env.
2. **Interception.** A plugin patches `pm.sample`, `pm.sample_smc`, `pm.fit` and
   `nutpie.sample` before the notebook runs. On each call it:
   - records the model, the sampler kwargs (chains, tune, draws, target_accept, init) and the
     call site (cell number);
   - runs the same model under each selected backend and baseline, using the notebook's
     settings;
   - hands back the baseline trace, so the rest of the notebook (plots, posterior
     predictive) runs unchanged and failures downstream are not ours.
3. **Plotting and runtime control.** A headless matplotlib backend is used. A per-notebook
   wall-clock budget turns "takes 3 hours" into a recorded timeout instead of a stuck job.
4. **Data.** Notebooks load data with `pm.get_data` or URLs. A caching shim fetches each file
   once into a content-addressed cache (sha256), and cluster jobs read only from the cache.
   The cache is git-ignored and stores provenance (URL, hash, date) per file. Data licences
   are checked before anything is redistributed.
5. **Outputs.** There is one record per (notebook, model call, backend, rep). It holds:
   - status and error class;
   - compile time and sampling wall time;
   - ESS bulk and tail, R-hat, divergences and gradient evaluations;
   - peak RSS;
   - machine and environment fingerprint;
   - logp/dlogp check results.

   Records are written as JSON lines and gathered into Parquet. The docs tables and figures
   are generated from that file, and a test fails if they are stale.
6. **Reuse.** `missing_ops()`, `pytensor_mojo.sample`, the posteriordb `--merge` and
   per-model `rtol` machinery, and the docs-asset generator are all reused.

## 5. Correctness gates (before any timing is published)

For each model our backend runs:

1. **logp and gradient.** These must match PyMC `compile_logp`/`compile_dlogp` at rtol 1e-10
   on 20 points. A looser tolerance is allowed only per model, with the documented
   sensitivity argument from Phase 9 (for example, ill-conditioned GP covariances).
2. **Posterior against PyMC default NUTS.**
   - Means must be within 4.5 combined MCSE.
   - Standard deviations must be within 20%.
   - R-hat must be below 1.01, with ESS reported.
   - Multimodal models may differ, and those cases are documented.
3. **Against the published notebook.** Where the notebook stores an `az.summary` table or
   key printed estimates, those are parsed and compared within MCSE plus rounding. This
   check is advisory, because published runs used older PyMC versions and different seeds.
4. **Failures.** Any failure blocks that model's timing, files an issue, and goes on the
   ranked fix list.

## 6. Benchmark protocol

- **Settings.** Each model runs with the notebook's own chains/tune/draws/target_accept,
  identical across backends. A second run uses a normalized 4x1000+1000 setting, so models
  can be compared with each other.
- **What is timed.** Compile time and sampling time are measured separately, and sampling is
  the headline. nutpie is timed sampler-only, as on our existing benchmarks page.
- **Repetitions.** Five, with fixed seeds 100-104. We report the median and min/max.
- **Speed metric.** ESS-bulk per second is the speed metric. Raw wall time is shown
  alongside it.
- **Environment.**
  - Machines are dedicated: one job per node, no co-scheduled work.
  - Load average is recorded before and after each run.
  - Mac runs check for thermal throttling (`pmset -g therm`) and are rerun if throttled.
- **Variance.** Before the full run, a pilot measures run-to-run spread. Any reported
  speedup inside that spread is labelled "parity".

## 7. Infrastructure

### Apple Silicon Macs (development and first results)

The harness runs locally under pixi exactly as it does in CI today. For more than one Mac, a
small job queue spreads jobs across them: a GitHub Actions self-hosted runner pool, or a
plain SSH queue.

### Linux cluster (scale)

A Linux build is a prerequisite. It does not exist today: `pixi.toml` targets only
`osx-arm64`, and `build.sh` emits `.dylib`. The Linux port (Phase 3) covers:

- adding `linux-64` (and `linux-aarch64` if the nodes need it) to pixi, and making builds
  emit `.so`;
- checking libm differences. glibc's `exp`, `lgamma` and `erf` are not Apple's, so the
  correctly rounded fallback paths and the rtol 1e-10 tests have to be re-validated on
  Linux;
- adding a Linux CI job, so every PR is checked on both platforms.

Then the cluster runner:

- **Image.** One container image with the pinned pixi env, the pymc-examples checkout and
  the data cache.
- **Jobs.** One job per (notebook, backend, rep), as a Kubernetes Job array or a Slurm
  array, depending on the cluster. Each job has its own CPU set and memory limit. No
  hyperthreading siblings are shared between benchmark jobs.
- **Results.** JSON lines go to shared storage or an object store, and an aggregator job
  builds the Parquet file and the report.
- **GPU nodes,** if any: NumPyro/BlackJAX run on GPU as a separate baseline column. Our
  backend runs on the same node's CPU until a GPU path exists.

## 8. Phases and milestones

Each phase ends with a verifiable artifact, and the next phase does not start until it is
checked.

| Phase | Scope | Done when |
|---|---|---|
| 0. Pilot | Harness plus interception on one Mac, 10 notebooks (one per major section) | All 10 run end to end on all baselines and on ours where tier A, with records and a draft table |
| 1. Census | All 150 notebooks, baselines only, no timings | Measured tier for every notebook; X list; missing-op ranking for tier B |
| 2. Correctness | Our backend on all tier A models | Every tier A model passes section 5, or has a filed issue and reason |
| 3. Linux port | pixi linux platforms, `.so` builds, Linux CI | CI green on macOS and Linux; full suite plus posteriordb fast subset on Linux |
| 4. Cluster runner | Container, job arrays, aggregator | A one-command full run on the cluster reproduces Phase 2 results within noise |
| 5. Full benchmark | Section 6 protocol on Mac and Linux | Report published in the docs, regenerated from Parquet, with a drift test |
| 6. Gap-closing loop | Implement top-ranked missing ops (Scan, CDFs, sparse CAR, HSGP pieces) | Each op PR re-runs the affected notebooks and updates the report |

Phases 3 and 4 can run in parallel with 1 and 2, because they don't depend on each other.

## 9. Risks

- **Notebook rot.** Many notebooks target older PyMC versions. The X tier and the pinned
  commit contain this. We don't patch upstream notebooks, except for minimal, recorded
  compatibility shims.
- **Runtime.** Some notebooks take hours, multiplied by 5 backends and 5 reps. Mitigations:
  per-notebook budgets, a separate timing-only rerun of the sampling call, and the cluster.
- **Fairness.** Differing samplers and adaptation make cross-sampler comparisons noisy, so
  the headline stays the like-for-like nutpie comparison.
- **Data access.** Some datasets are downloaded at runtime and may vanish or carry
  licences. The cache provides provenance, and we redistribute nothing without checking.
- **Small models.** Many gallery models are small. As posteriordb showed, sampler overhead
  dominates there, so expect parity rather than speedups, and say so.
- **Platform numerics.** The Linux libm can shift results at the ulp level, so the
  tolerances are re-validated rather than assumed.

## 10. Open questions

1. **Cluster details:** scheduler (Kubernetes or Slurm), node CPU types (x86 or ARM), core
   counts, and whether GPU nodes are available. This decides the Linux build targets and the
   JAX GPU column.
2. **Mac fleet:** which chips and how many. Each machine class gets its own column; results
   are never mixed across chips.
3. **Budget:** cluster hours for Phase 5. A rough estimate is possible after the Phase 1
   census measures per-notebook baseline runtimes.
4. **Publishing:** whether per-notebook results go in the public docs, or only aggregates.
