# Plan: replicate the PyMC example gallery and benchmark it

Status: draft, 2026-11-29. Owner: pytensor-mojo maintainers.

## 1. Goal

Run every example in the [PyMC example gallery](https://www.pymc.io/projects/examples/en/latest/gallery.html)
(150 notebooks in 16 sections) through pytensor-mojo and four baselines, on one machine: an
Apple M1 Pro (8 performance + 2 efficiency cores, 16 GB). For every model, record whether it runs, whether it is correct,
and how fast it is.

The deliverable is a regenerated, test-checked coverage and benchmark report in the docs, in
the same style as the posteriordb page. Behind it is a harness that anyone can re-run.

### Success criteria

1. **Classification.** Every one of the 150 notebooks has a status, with a reason for every
   non-success.
2. **Correctness.** Every model that our backend runs passes the correctness gates in
   section 5 before any of its timings is published.
3. **Benchmarks.** Every timing in the report follows the protocol in section 6 and can be
   reproduced from one command.
4. **Roadmap.** The missing ops are ranked by how many gallery models each one would
   unblock, and that ranking feeds the roadmap.

## 2. Baselines

| Baseline | How it runs | What it tells us |
|---|---|---|
| PyMC default NUTS | `pm.sample()`, C backend | What gallery users actually experience |
| nutpie (numba) | `nutpie.sample(compile_pymc_model(...))` | The same nuts-rs sampler as ours, so it isolates the logp/gradient code |
| NumPyro / BlackJAX | `pm.sample(nuts_sampler="numpyro" / "blackjax")` | The JAX alternative, on CPU (JAX's Apple GPU support is experimental, so there is no JAX GPU column) |
| Published notebook outputs | Parsed from the stored notebook outputs | Whether we reproduce what each example reports |

The comparisons differ in what they hold constant, and the report says so for each one.

- **Against nutpie**, the comparison is like for like: same sampler, same settings. This is
  the headline number.
- **Against PyMC default and NumPyro/BlackJAX**, the samplers, adaptation and defaults all
  differ, so we compare ESS per second and wall time, not raw draws.
- **GPU.** The only GPU is the M1 Pro's. A GPU column is added only when pytensor-mojo's
  Apple GPU many-chain sampler (on the roadmap) exists, and it is reported separately from the
  CPU comparisons.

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
   once into a content-addressed cache (sha256), and benchmark runs read only from the cache.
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
  - One job at a time on a quiet machine, with no other heavy work running.
  - Load average is recorded before and after each run.
  - Runs check for thermal throttling (`pmset -g therm`) and are rerun if throttled.
- **Variance.** Before the full run, a pilot measures run-to-run spread. Any reported
  speedup inside that spread is labelled "parity".

## 7. Infrastructure

Everything runs on one Apple M1 Pro under pixi, exactly as in CI today. There is no cluster.

- **Runs.** The full benchmark runs as one long job, overnight, on a quiet machine: no other
  heavy processes, with load average and thermal state recorded. Jobs run one at a time,
  never concurrently.
- **Resumability.** Each (notebook, backend, rep) record is written as it finishes, so a run
  can stop and resume without redoing finished work.
- **Budget.** The cost is machine-hours on this Mac. Phase 1 measures each notebook's baseline
  runtime, and the budget and any per-notebook caps are set from that.
- **Linux.** A Linux build is still useful for users and CI, but it is not needed for this
  benchmark, so it is off the critical path. It stays on the general roadmap.

## 8. Phases and milestones

Each phase ends with a verifiable artifact, and the next phase does not start until it is
checked.

| Phase | Scope | Done when |
|---|---|---|
| 0. Pilot | Harness plus interception, 10 notebooks (one per major section) | All 10 run end to end on all baselines and on ours where tier A, with records and a draft table |
| 1. Census | All 150 notebooks, baselines only, single run | Measured tier for every notebook; X list; missing-op ranking for tier B; per-notebook runtimes and a total time budget |
| 2. Correctness | Our backend on all tier A models | Every tier A model passes section 5, or has a filed issue and reason |
| 3. Full benchmark | Section 6 protocol, overnight runs on a quiet machine | Per-notebook results published in the docs, regenerated from Parquet, with a drift test |
| 4. Gap-closing loop | Implement top-ranked missing ops (Scan, CDFs, sparse CAR, HSGP pieces) | Each op PR re-runs the affected notebooks and updates the report |

## 9. Risks

- **Notebook rot.** Many notebooks target older PyMC versions. The X tier and the pinned
  commit contain this. We don't patch upstream notebooks, except for minimal, recorded
  compatibility shims.
- **Runtime.** Some notebooks take hours, multiplied by 5 backends and 5 reps, all on one
  machine. Mitigations: per-notebook budgets, a separate timing-only rerun of the sampling
  call, resumable runs, and fewer reps for the slowest notebooks, where that is labelled.
- **Fairness.** Differing samplers and adaptation make cross-sampler comparisons noisy, so
  the headline stays the like-for-like nutpie comparison.
- **Data access.** Some datasets are downloaded at runtime and may vanish or carry
  licences. The cache provides provenance, and we redistribute nothing without checking.
- **Small models.** Many gallery models are small. As posteriordb showed, sampler overhead
  dominates there, so expect parity rather than speedups, and say so.
- **One machine.** Results describe an M1 Pro only. Other chips may differ, and the report
  says so.

## 10. Decisions

1. **Hardware:** one Apple M1 Pro, with no cluster and no Linux runs for this benchmark.
2. **GPU:** no JAX GPU column. A pytensor-mojo Apple GPU column comes only once that sampler
   exists.
3. **Budget:** set after Phase 1 measures the per-notebook runtimes.
4. **Publishing:** per-notebook results go in the public docs.

## Phase 0 results (pilot, 2026-11-29)

One Apple M1 Pro, one rep per backend, the notebooks' own settings. This was a harness
shakedown, not the benchmark: other jobs shared the machine (1-minute load average 3.8 to
16.3 during the runs), so the timings below only show orders of magnitude.

### What was built

- **Notebooks.** `python bench/gallery/harness.py --fetch` makes a shallow, sparse clone of
  pymc-examples at `ab4b347e` (2026-11-13) in `.cache/pymc-examples` and records the SHA.
  Only notebooks, helper modules, style files and the bundled data are checked out. Nothing
  from the clone runs except the notebooks themselves, inside the pixi env.
- **Environment.** A separate `gallery` pixi environment adds pinned versions of what the
  notebooks and baselines need: jupytext, nbclient, ipykernel, watermark, seaborn, statsmodels,
  scikit-learn, networkx, numpyro, blackjax, pymc-bart, preliz and bambi. The default
  environment's lock entries are unchanged.
- **Harness** (`bench/gallery/harness.py`, `pixi run -e gallery gallery-pilot`).
  - Each notebook runs in its own child process group under a wall-clock budget (default
    2400 s), and the whole group is killed when the budget runs out.
  - The child reads the notebook with jupytext, prepends a setup cell that installs the
    interception and the Agg backend, and runs it with nbclient in the notebook's own
    directory.
  - Every notebook is then run a second time without interception (the "plain run"). That
    run gives the notebook's baseline wall time, which becomes the Phase 1 budget input. When
    the intercepted run fails, it also shows whether the failure is upstream (tier X).
- **Interception** (`bench/gallery/intercept.py`).
  - `pm.sample` is patched in the kernel. For each call the harness records the kwargs
    (draws, tune, chains, target_accept, nuts_sampler, init, step, seed), the model's free
    variables and shapes, and the notebook cell.
  - The call is classified with `assign_step_methods` (no compilation) and `missing_ops` on
    the frozen model (`freeze_dims_and_data`).
  - logp/dlogp are checked against PyMC at rtol 1e-10 on 20 points, reusing
    `bench/posteriordb/sweep.py`.
  - The call is then re-run on PyMC default NUTS, Mojo, nutpie (numba), NumPyro and BlackJAX.
    The trace handed back is the one from the sampler the notebook asked for: PyMC by default,
    NumPyro in `weibull_aft` and `GP-Marginal`.
  - `pm.sample_smc`, `pm.fit` and direct `nutpie.sample` calls are recorded and run once, as
    written. Their kernels are still classified.
  - To make the Mojo runs follow the notebook settings, `pytensor_mojo.sample` and
    `mojo-nuts` gained `target_accept`.
- **Checks.**
  - The posterior gate follows section 5.2: means within 4.5 combined MCSE, sds within 20 %,
    and R-hat below 1.01, all against the PyMC default run.
  - The published check (section 5.3, advisory) parses `az.summary` tables from the stored
    outputs and compares them with the run, within MCSE plus rounding.
- **Records.** There is one JSON line per (notebook, call, backend, rep), with the section
  4.5 fields: status and error class, compile, sampling and wall time, ESS bulk and tail,
  R-hat, divergences, gradient evaluations, peak RSS, load average before and after, and the
  logp and posterior checks.
  - An `env` record holds the fingerprint: chip, OS version, package versions and the repo
    SHA. There is no host name, user name or path, and `slim()` scrubs paths out of error
    strings.
  - `data` records hold data provenance, and `notebook` records hold status and wall time.
  - The full records, executed notebooks and logs stay in `.cache/gallery/`. A slim copy (no
    per-element summaries or tracebacks) is committed as `bench/gallery_pilot.jsonl`.
- **Data shim** (`bench/gallery/datacache.py`). `pm.get_data` is served from the pinned
  checkout. Any `http(s)` URL given to `pandas.read_csv` or `read_table` is fetched once into
  `.cache/gallery/data/blobs/<sha256>`, with an index of URL, hash, size and date. In
  `--offline` mode a cache miss raises an error.

### Pilot table

Column notes:

- Calls: model calls (A/B/C).
- Logp match: tier-A calls whose logp and gradient match PyMC at rtol 1e-10.
- Posterior match: Mojo against PyMC default, by the section 5.2 gate (nutpie against the
  same gate in brackets).
- Published: advisory.
- Plain run: wall time of the notebook without interception.
- Backend columns: total sampling seconds over the notebook's calls / median over its calls of
  min-ESS-bulk per second.

| notebook | status | calls (A/B/C) | tier | missing ops | logp match | posterior match | published (adv.) | plain run s | pymc s / ESS/s | mojo s / ESS/s | nutpie s / ESS/s | numpyro s / ESS/s | blackjax |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GLM-poisson-regression | error (TypeError) | 1 (1/0/0) | A / X | - | 1/1 | 1/1 (0/1) | PyMC 0/2, Mojo 0/2 | 8.57 (error) | 1.93 / 269 | 0.59 / 975 | 0.91 / 672 | 3.45 / 228 | err |
| GLM-robust | ok | 2 (2/0/0) | A | - | 2/2 | 2/2 (2/2) | - | 8.51 | 1.57 / 3170 | 0.07 / 52681 | 0.13 / 21343 | 3.07 / 1124 | err |
| GLM-truncated-censored-regression | ok | 4 (2/2/0) | B | `Erfcx` | 2/2 | 2/2 (4/4) | - | 11.2 | 2.84 / 15469 | 0.03 / 372197 | 0.58 / 99246 | 7.60 / 2261 | err |
| hierarchical_partial_pooling | ok | 1 (1/0/0) | A | - | 1/1 | 1/1 (0/1) | - | 6.94 | 1.52 / 691 | 0.07 / 12588 | 0.14 / 707 | 2.02 / 363 | err |
| BEST | ok | 1 (1/0/0) | A | - | 1/1 | 1/1 (1/1) | PyMC 1/1, Mojo 1/1 | 6.67 | 0.41 / 7550 | 0.03 / 103149 | 0.06 / 35368 | 1.26 / 2380 | err |
| weibull_aft | ok | 3 (3/0/0) | A | - | 3/3 | 3/3 (3/3) | - | 13.8 | 2.62 / 5260 | 0.63 / 21288 | 1.06 / 11381 | 5.04 / 1845 | err |
| GP-Marginal | error (KeyError) | 1 (1/0/0) | A / X | - | 1/1 | 1/1 (1/1) | - | 17.9 (error) | 2.88 / 65 | 5.29 / 41 | 1.82 / 99 | 6.52 / 44 | err |
| AR | ok | 3 (3/0/0) | A | - | 3/3 | 3/3 (3/3) | - | 8.12 | 1.71 / 6759 | 0.17 / 41882 | 0.20 / 39837 | 2.95 / 2706 | err |
| bart_introduction | ok | 3 (0/0/3) | C | - | 0/0 | - | - | 84.3 | 61.0 / 32 (PGBART, as written) | N/A | N/A | N/A | N/A |
| 12-Multilevel_Models | error (TypeError) | 20 (20/0/0) | A / X | - | 20/20 | 19/20 (19/20) | - | 19.6 (error) | 11.7 / 7526 | 0.54 / 154182 | 2.05 / 43249 | 42.2 / 1891 | err |
| multilevel_modeling (swapped out) | error (AttributeError) | 0 | X | - | - | - | - | 4.28 (error) | - | - | - | - | - |

`A / X` means every recorded call is tier A, but the notebook fails later with an upstream
error. The plain run fails in the same cell with the same error.

### Measured tiers

| notebook | expected | measured | why |
|---|---|---|---|
| GLM-poisson-regression | A | A, then X | Cell 34: `np.exp(idata.posterior)` on a DataTree |
| GLM-robust | A | A | |
| GLM-truncated-censored-regression | B | B | `pm.Censored` needs `Erfcx` (2 of its 4 calls); the `pm.Truncated` calls run |
| hierarchical_partial_pooling | A | A | |
| BEST | A | A | |
| weibull_aft | B | **A** | The log survival functions in `pm.Potential` are all supported |
| GP-Marginal | B | **A**, then X | Exact marginal GP runs on the Phase 9 linalg; cell 15 fails: `y_pred_samples.sel(sample=1)` on ArviZ 1.x stacked samples |
| AR | B (Scan) | **A** | PyMC 6.4's `pm.AR` logp has no Scan |
| bart_introduction | C | C | PGBART step; the three calls run as written |
| 12-Multilevel_Models | A | A, then X | Cell 23: `az.hdi(..., hdi_prob=)` was renamed in arviz-stats 1.0 |
| multilevel_modeling | A | X | Cell 25: `prior.squeeze()` on a DataTree, before the first `pm.sample` |

As the plan asked, `multilevel_modeling` was swapped for `GLM-truncated-censored-regression`,
because it fails upstream before its first `pm.sample`. Its record is kept, and the reason is
in `bench/gallery/notebooks.py::SWAPPED`. `weibull_aft` stands in for `survival_analysis`.

### Findings

- **Correctness.** All 34 tier-A calls match PyMC logp and dlogp at rtol 1e-10. The largest
  relative logp error is 1.5e-14.
  - 33 of 34 Mojo posteriors pass the section 5.2 gate.
  - The exception is `12-Multilevel_Models` call 0, where R-hat is 1.015 against the 1.01
    bound on default settings. Its means and sds pass, and nutpie fails the same call on R-hat
    too (1.012).
  - nutpie fails the gate on 3 of 34 calls: R-hat 1.012 to 1.051, and once on the sd rule.
    The gate is about as strict for the like-for-like baseline as for Mojo.
- **Speed (one rep, noisy).** Mojo against nutpie on sampling time, over the 34 calls that
  ran on both: median 3.5x, range 0.34x to 4.3x.
  - The one slowdown is GP-Marginal: 5.3 s against 1.8 s, with similar gradient-evaluation
    counts, so the cost is per evaluation, in the exact-GP Cholesky path. It is the first
    lead for the linalg work.
  - Against PyMC default NUTS the median is about 20x. Most of these models are small, so
    process and adaptation overhead dominates.
- **Upstream rot is the largest gap.** 4 of the 11 notebooks run fail on PyMC 6.4 /
  ArviZ 1.x: `DataTree` instead of `InferenceData`, and renamed arviz-stats arguments. The
  failure always comes after or between sampler calls, so the X tier hides tier-A or tier-B
  calls that never ran. Phase 1 should either count them per call, or apply the
  "minimal, recorded compatibility shims" from section 9 (for example a `hdi_prob` to
  `prob` alias) and say so.
- **Missing ops.** Only `Erfcx` (from `pm.Censored` with a Normal likelihood). The expected
  Scan blocker did not show up in the AR notebook.

### What broke in the harness (and how it was fixed or left)

- **BlackJAX is unusable** with PyMC 6.4 and BlackJAX 1.7.1. PyMC passes `progress_bar`
  through `window_adaptation` into the NUTS kernel, which raises a TypeError (1.6.2 fails the
  same way). Dropping that keyword then fails with a shape error in `squeeze`. After two
  attempts the shim was removed. BlackJAX is attempted once per notebook and then disabled for
  that notebook, with the reason recorded. A real fix belongs upstream or in a version pin
  pair.
- **Cell attribution** first used IPython's `execution_count`, which was off by one inside
  nbclient. It now counts `pre_run_cell` events against the list of non-empty code cells.
- **Error cell.** The failing cell is now taken from the error output whose `ename` matches
  the raised exception. Display-formatter errors (graphviz) also leave error outputs without
  stopping the run, and they were picked up first.
- **Graphviz.** pixi skips graphviz's post-link script, so `dot` had no layout plugins and
  every `pm.model_to_graphviz` cell printed a formatter error. The harness now runs `dot -c`
  first.
- **Missing inputs looked like X.** The first pass had no `*.mplstyle` files in the sparse
  checkout and no networkx. `12-Multilevel_Models` then failed in both the intercepted and the
  plain run, and so looked like tier X. The classification cannot tell a missing input from
  upstream rot. Phase 1 should check the error class (FileNotFoundError, OSError,
  ModuleNotFoundError) before assigning X.
- **The 20 % sd gate and the 1.01 R-hat bound are strict for one-rep, default-length runs.**
  nutpie fails the sd rule on `hierarchical_partial_pooling` (`kappa_log`, 38 % off, with
  R-hat 1.051), and nutpie and Mojo each fail on R-hat alone in one call. The records also
  carry an MCSE(sd)-based alternative (`sds_match_mcse`). Every Mojo and nutpie call passes it.
  The one failure among the 106 backend comparisons is NumPyro on
  GLM-truncated-censored-regression call 3, at 12 MCSE; that call was not investigated.
  Section 5.2 should decide on the alternative before Phase 2.
- **The published check misfires.** It compared GLM-poisson-regression's
  `az.summary(np.exp(posterior))` with the untransformed posterior (0/2). Only 3 tables were
  found in 11 notebooks, because ArviZ 1.x `kind="stats"` tables have no MCSE or R-hat
  columns, and most notebooks show plots rather than tables. The check stays advisory.
- **One Mojo compile per call.** Symbols are per call, so the 20 calls of the
  `12-Multilevel_Models` loop compiled 20 libraries of the same graph (about 1.8 s each, with
  a warm build cache). Keying the symbol on a graph hash would build each library once.
- **Small calls are timed mostly as overhead.** Many calls sample in under 0.1 s on Mojo, so
  ESS/s there is dominated by fixed costs. Phase 3's normalized 4x1000+1000 rerun is needed
  before any ranking.
- **Data shim coverage.** Only one pilot notebook used `pm.get_data`. The others read
  relative paths (the run's working directory is the notebook's directory in the pinned
  clone) or simulate data. No URL downloads happened, so the URL path is covered only by unit
  tests.
- **`repo_sha` in the committed records** is the branch's pre-rebase snapshot, not a commit
  on main.

### Not done in Phase 0

- No multi-rep timing, no normalized-settings rerun and no variance pilot.
- No Parquet aggregation or docs table generator with a staleness test. The draft table is
  `bench/gallery/pilot_table.md`, from `--table-only`.
- Peak RSS is per process (kernel and children), and it never decreases within a notebook, so
  per-backend memory is not separated.
- No compatibility shims for ArviZ 1.x rot. Notebooks that fail upstream stop at the first
  error.
