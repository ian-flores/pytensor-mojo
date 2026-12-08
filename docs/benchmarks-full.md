# Benchmarks: full results

This page has every measurement and how it was taken. The short version is on the
[Benchmarks](benchmarks.md) page.

pytensor-mojo is built and tested on three kinds of machine. The detailed results on this
page come from the Apple laptop; the five-model benchmark was repeated on the two Linux
servers.

| Platform | Machine | Test suite | Benchmarked |
|---|---|---|---|
| macOS, Apple Silicon | Apple M1 Pro laptop, 10 cores | passes | yes |
| Linux, x86-64 | Google Cloud c4-standard-16 (Intel Xeon 8581C), 16 cores | passes, with one known difference (below) | yes |
| Linux, ARM64 | Google Cloud c4a-standard-16 (Arm Neoverse-V2), 16 cores | passes | yes |
| NVIDIA GPU | Google Cloud g2-standard-8 (NVIDIA L4) | GPU tests pass, 32-bit and 64-bit | yes, experimental ([below](#gpus)) |
| Apple GPU | Apple M1 Pro | GPU tests pass, 32-bit only | no |

The known difference on x86-64: one test documents a failure of nutpie's default sampler
tuning on a particular model and random seed. On x86-64 that seed happens not to trigger
it, so the test does not apply there.

Three samplers are compared. All three run the same algorithm (NUTS) on the same PyMC model:

- **PyMC**: `pm.sample` with PyMC's own sampler, the default when nothing else is installed;
- **nutpie**: the fastest widely used sampler for PyMC models, written in Rust;
- **pytensor-mojo**: this project. It uses nutpie's NUTS code with nutpie's default
  settings, so any difference from nutpie comes from how fast the model itself is evaluated.

Unless a section says otherwise, times are for sampling only and exclude compiling the
model. [Whole fits, compile time included](#whole-fits-compile-time-included) measures what
that leaves out, and [Large models](#large-models) covers fits that take minutes.

## How fast is it?

### Five models, measured carefully

4 chains, 1000 warmup + 1000 draws, median of 5 runs, with nothing else running.

<figure class="ds-figure" markdown>
--8<-- "fig-seconds.svg"
<figcaption>Sampling time in seconds. Lower is better.</figcaption>
</figure>

--8<-- "speed_table.md"

Both samplers produce the same number of effective samples in these runs (within 8%), so
faster sampling means the same result sooner.

**Why the range?** pytensor-mojo speeds up the evaluation of the model, not the sampler
around it. A model with 10,000 observations spends nearly all its time in that evaluation,
so it gains a lot. Eight schools has 8 observations: evaluating it takes about 50
nanoseconds, the sampler's own work about 700 per step, and there is nothing left to speed up.

PyMC's own sampler was not part of this benchmark.

### The same five models on three machines

Each cell shows nutpie's time, then pytensor-mojo's, on that machine. The x86 server appears
twice, for two settings of nutpie's linear-algebra library (explained below the table).

--8<-- "machines_table.md"

**Why the x86 server has two columns.** nutpie's compiled model calls a linear-algebra
library (BLAS) for matrix products. On this server the library is Intel MKL, as installed
from conda-forge, and by default it starts its own threads inside each of the four chains.
The chains then get in each other's way: four chains of the robust StudentT regression use
29 seconds of CPU time to do 2.9 seconds of work, and take 1.9 s where one chain alone
takes 0.8 s. With the library limited to one thread (`MKL_NUM_THREADS=1`,
`OMP_NUM_THREADS=1`) nutpie is about 2.5 times faster on the three models with matrix
products. pytensor-mojo does not call BLAS and is unaffected.

Both columns are real. The first is nutpie at its best, and the fair comparison: 3.5x to
3.6x. The second is what a user gets from a default conda-forge install on Linux: 3.5x to
7.3x. The record of nutpie alone with 1, 2, 4 and 8 chains is in
`bench/gcp/x86-blas1/nutpie_chain_scaling.jsonl`
([#90](https://github.com/ian-flores/pytensor-mojo/issues/90)).

The gain is smallest on the ARM server, where pytensor-mojo's own code runs about half as
fast as on the other two machines
([#65](https://github.com/ian-flores/pytensor-mojo/issues/65)). The ARM column was taken
with BLAS threads at their default, and the Poisson GLM there shows the same pattern as on
x86, so that speedup is probably overstated too; it has not been rerun. Eight schools is
about the same as nutpie or slower everywhere, for the reason given above.

### 196 real models from PyMC's example notebooks

Every `pm.sample` call in the PyMC example notebooks that pytensor-mojo can compile was
sampled with all three samplers.

--8<-- "gallery_speed.md"

"About the same" means within 25% either way. Read this table as a survey, not a precise
measurement: each call was timed once, on a machine that was busy with other work. Most of
these models are small (the median nutpie time is 0.07 s).

**Where it is slower than nutpie.** Mostly Gaussian-process models, 2x to 6x slower. Their
time goes into Cholesky factorizations and matrix products, which pytensor-mojo computes with
plain loops where nutpie calls an optimized BLAS library.

## Whole fits, compile time included

The tables above time sampling alone. A user waits for more than that: the model has to be
compiled first. Here each fit runs in a new Python process and is timed from the moment the
model object exists to the moment the draws are in an `InferenceData`, at `pm.sample`'s
defaults (4 chains, 1000 warmup + 1000 draws).

!!! note "x86-64 times for nutpie on this page"
    The x86-64 tables in this section were taken with nutpie's linear-algebra threads at
    their default, which slows nutpie down on that server (see
    [the five-model table](#the-same-five-models-on-three-machines)). They have not been
    rerun with one thread yet
    ([#91](https://github.com/ian-flores/pytensor-mojo/issues/91)), so read nutpie's x86-64
    times here as an upper bound.

- **First run**: every compile cache is empty (pytensor-mojo's compiled models, PyTensor's C
  modules, Numba).
- **Later runs**: the same script again, with the caches from the first run.

Linux x86-64 server (Google Cloud c4-standard-8, Intel Xeon 8581C, 4 cores), nothing else
running, median of 5:

--8<-- "launch_end_to_end_x86.md"

Apple M1 Pro laptop, median of 3, with other programs running:

--8<-- "launch_end_to_end.md"

On the first run pytensor-mojo is level with nutpie on eight schools and faster on the other
three models. Both spend most of a first run compiling: on the server, 4 to 6 seconds for
pytensor-mojo and 4 to 18 seconds for nutpie. From the second run on, pytensor-mojo loads the
compiled model from disk in about a second, while nutpie still spends 2 to 4 seconds
compiling in every new process. Starting Python, importing the libraries and building the
model add 1 to 3 seconds for every sampler and are not included.

The benchmark is `bench/launch_bench.py end-to-end`; the records are in `bench/launch/` and
`bench/gcp/launch-x86/`.

## Large models

Three models that take minutes to fit: two regressions with a million rows, and a media mix
model with 50 regions, 156 weeks and 6 channels (geometric adstock over 12 weeks, a
saturation curve, and channel effects that vary by region; 382 parameters). 4 chains, 1000
warmup + 10,000 draws, compile time included.

!!! note "x86-64 times for nutpie on this page"
    The x86-64 tables in this section were taken with nutpie's linear-algebra threads at
    their default, which slows nutpie down on that server (see
    [the five-model table](#the-same-five-models-on-three-machines)). They have not been
    rerun with one thread yet
    ([#91](https://github.com/ian-flores/pytensor-mojo/issues/91)), so read nutpie's x86-64
    times here as an upper bound.

Linux x86-64 server, nothing else running:

--8<-- "launch_large_x86.md"

Apple M1 Pro laptop, with other programs running:

--8<-- "launch_large.md"

"Min. ESS" is the smallest bulk effective sample size over all parameters, and "Max.
MCSE/SD" the largest Monte Carlo standard error of a posterior mean, as a fraction of that
parameter's posterior standard deviation.

**How much to trust the ratios.** Each large fit was run once or twice. On the server, two
runs of the same pytensor-mojo fit of the varying-intercept model took 14 min 0 s and 15 min
49 s, so a single time is good to about 10%. The gain at a million rows is larger on the
laptop than on the server; with one run per machine we cannot say how much of that is the
machines and how much is noise.

**The media mix model was slower than nutpie when first measured** (1.4x slower on the
laptop, 1.5x on the server). Its innermost array axis is the 6 channels, shorter than the 8 numbers
pytensor-mojo processes per step, so every loop ran one element at a time, and each adstock
sum stored a four-dimensional intermediate array. Both are fixed: short axes are processed 4
and 2 numbers at a time, and a product that is only summed is never stored. The earlier
records are kept in `before-fix/` next to the current ones.

The benchmark is `bench/launch_bench.py large`, and the models are in
`bench/launch_models.py`.

## GPUs

Experimental. There are two ways to use a GPU, both generated from the PyMC model
([guide](gpu.md)):

- **Large data.** `sample(model, device="gpu")` keeps the data on the GPU and runs the
  model's long loops over the rows there; the NUTS sampler stays on the CPU.
- **Many chains.** `gpu_chains.sample_chains(model)` runs thousands of HMC chains of a small
  model entirely on the GPU.

### Large data

**Sampling a million rows.** Four chains, 1,000 warmup draws and 10,000 kept draws per chain,
on a Google Cloud g2-standard-8: one NVIDIA L4 against four threads of the same machine's
Intel Xeon. The GPU kernels are generated from the PyMC model.

| Model | CPU, 4 threads | GPU, 32-bit | | GPU, 64-bit | |
|---|---:|---:|---:|---:|---:|
| Poisson regression, 5 predictors | 334 s | 56 s | 6.0x | 144 s | 2.3x |
| Varying intercept (50 groups), normal | 464 s | 66 s | 7.0x | 191 s | 2.4x |
| Varying intercept (50 groups), Poisson | 715 s | 91 s | 7.9x | 260 s | 2.8x |
| Two crossed group effects (50 and 20 levels) | 683 s | 52 s | 13x | 211 s | 3.2x |

A second run with more kinds of model, same machine and settings:

| Model | CPU, 4 threads | GPU, 32-bit | | GPU, 64-bit | |
|---|---:|---:|---:|---:|---:|
| Logistic regression, 4 predictors | 434 s | 46 s | 9.4x | 487 s | 0.9x |
| Logistic regression, varying intercept (40 groups) | 1,183 s | 89 s | 13x | not run | |
| Negative binomial regression | 3,101 s | 156 s | 20x | 1,554 s | 2.0x |
| Varying intercept and slope (30 groups), normal | 640 s | 41 s | 15x | not run | |

In 64-bit the L4 is slow at the exponentials and logarithms these models are made of: the
logistic regression is no faster than the CPU there.

**Smaller data gains less.** At 100,000 rows the 32-bit GPU run is 1.1x to 2.9x faster for
the three group models and 2.8x slower for the Poisson regression (54 s against 19 s). Each
call to the GPU has a fixed cost, and all four chains share one GPU and take turns on it.

**The posteriors match.** In 64-bit the GPU run takes exactly the same number of steps as the
CPU run and its posterior means are the same to four decimal places. In 32-bit, means differ
from the CPU run by at most 0.015 posterior standard deviations and standard deviations by
at most 3%, which is the size of the Monte Carlo error. Every run has R-hat of at most 1.001, no
divergences and an effective sample size above 50,000.

**One evaluation.** Time for one log-probability and gradient at a million rows, against one
CPU thread, copies to and from the GPU included:

| Model | CPU | GPU, 32-bit | | GPU, 64-bit | |
|---|---:|---:|---:|---:|---:|
| Poisson regression | 8.4 ms | 0.36 ms | 23x | 0.92 ms | 8.8x |
| Varying intercept, normal | 6.3 ms | 0.22 ms | 29x | 0.62 ms | 10x |
| Varying intercept, Poisson | 9.5 ms | 0.29 ms | 33x | 0.84 ms | 12x |
| Two crossed group effects | 8.9 ms | 0.17 ms | 53x | 0.69 ms | 13x |

Sampling gains less than one evaluation does because the comparison there is against four
CPU threads, and the four chains queue for the one GPU.

**Models that run on the GPU but gain little or nothing.** One evaluation at a million rows,
32-bit, against one CPU thread:

| Model | CPU | GPU | | Why |
|---|---:|---:|---:|---|
| Weibull regression | 60 ms | 0.60 ms | 100x | |
| Gamma regression | 12 ms | 0.96 ms | 13x | |
| Probit regression | 17 ms | 6.6 ms | 2.6x | |
| Beta-Binomial, one probability per row | 23 ms | 7.1 ms | 3.2x | a million parameters go up and a million gradient entries come back on every call |
| Poisson, one random effect per row | 6.3 ms | 6.4 ms | 1.0x | the same |
| Ordered logistic regression | 169 ms | 171 ms | 1.0x | most of the work is in steps between the loops, which stay on the CPU |
| Normal mixture, 2 components | 67 ms | 70 ms | 1.0x | the same |
| Cell mean `A[i, j]`, 240 cells | 5.4 ms | 9.4 ms | 0.6x | not investigated yet |

### Many chains

4,096 chains, 300 warmup transitions and 200 kept draws per chain (819,200 draws), on the same
L4, in 32-bit. These runs predate the warmup schedule of
[#98](https://github.com/ian-flores/pytensor-mojo/pull/98) and have not been repeated since. The CPU column is NUTS with 4 chains of 10,000 draws (40,000 draws) on 4 threads
of that machine, for scale; the two are different samplers.

| Model | GPU warmup | GPU sampling | Smallest effective sample size | CPU NUTS | Smallest effective sample size |
|---|---:|---:|---:|---:|---:|
| Eight schools | 0.04 s | 0.03 s | 319,000 | 0.37 s | 21,000 |
| Beta-Binomial, 200 groups | 2.7 s | 0.87 s | 190,000 | 0.93 s | 23,000 |
| Poisson regression, 10,000 rows | 13.8 s | 0.95 s | 908,000 | 2.1 s | 47,000 |
| Robust Student-t regression, 5,000 rows | 20.2 s | 0.87 s | 519,000 | 1.7 s | 26,000 |
| Hierarchical linear regression, 10,000 rows | 45.7 s | 1.8 s | 287,000 | 2.5 s | 72,000 |

With 65,536 chains, eight schools produces 13.1 million draws in 0.37 s of sampling after
0.38 s of warmup. In 64-bit the same runs take 2x (eight schools) to 12x (the regressions)
longer.

In these runs warmup dominates for the three models with thousands of rows: the warmup of the
time set its step size by the narrowest parameter until the first mass-matrix estimate, at 30%
of warmup, so transitions ran at the cap of 64 leapfrog steps, and each step evaluates every
row for every chain. Warmup now estimates the mass matrix from 5% of warmup and searches for
the step size after each estimate; on the M1 Pro that made warmup 2x to 9x faster for these
models ([details](gpu.md#limits)). The L4 has not been re-measured. With thousands of rows the
CPU may still reach a usable posterior sooner; the GPU path is for small models.

**The posteriors match.** Against the CPU NUTS run, posterior means differ by at most 0.015
posterior standard deviations and standard deviations by at most 2%, for all five models in
both precisions. R-hat across the GPU chains is at most 1.018 (Beta-Binomial) and 1.011 for
the others.

### The five benchmark models on a GPU

The five models of [the benchmark above](#five-models-measured-carefully), with the same
priors and data generators, at sizes where a GPU can help. Four of them have a loop over the
data that `sample(model, device="gpu")` moves to the GPU once it has 2,048 rows or more (groups,
for the Beta-Binomial, which has one parameter per group; at the 200 groups of the benchmark
above it stays on the CPU). Eight schools has 8 rows: the large-data path refuses it with
`NotImplementedError`, and it is sampled with the many-chain path instead. All tables here
are generated from the records of `gpu/generated_check.py` (`gpu/l4_run.py` runs every step);
a GPU with no record has no row or column.

**The posteriors match.** The GPU run against pytensor-mojo's CPU run of the same model and
data:

--8<-- "gpu_match.md"

**Where the GPU starts to win.** One log-probability-and-gradient evaluation, GPU against the
generated CPU kernel:

--8<-- "gpu_crossover.md"

The Apple M1 Pro was busy with other programs during these measurements (load average below
each table), which slows both the CPU and the GPU timings by amounts that were not measured:
its crossovers are approximate.

--8<-- "gpu_sweep.md"

**Against nutpie on the same machine.** Sampling the same model and data with the GPU,
with pytensor-mojo on the CPU and with nutpie:

--8<-- "gpu_nutpie.md"

No machine has a record of this comparison on the page yet. A run on the Apple M1 Pro
(`bench/gpu-m1pro/issue56/compare_busy.jsonl`) was taken while unrelated programs kept the load
average between 11 and 195, so its times are not shown.

**Limits.** Measured on one NVIDIA GPU model (L4), one Apple GPU and synthetic data. In the large-data and
many-chain tables the CPU columns are pytensor-mojo on the GPU machine's own Xeon; nutpie was
not run for those. Apple GPUs work in 32-bit only
and are slower per call, so the large-data path pays off later there (from a few hundred
thousand rows). The many-chain sampler is HMC with a fixed trajectory length, not NUTS. The
logs are in `bench/gcp/gpu-l4/`, and progress is tracked in
[issue #56](https://github.com/ian-flores/pytensor-mojo/issues/56).

## Does it give the same answers as PyMC?

**The function.** For every model, the compiled log-probability and gradient are compared
with PyMC's at 20 points. They agree to 10 significant digits. Two Gaussian-process models
with nearly singular covariance matrices agree to 6 to 8 digits instead.

**The posterior.** Each model is also sampled and compared with a reference. "Same" means
every parameter's mean and standard deviation agree within Monte Carlo error and the chains
converged.

| Test set | Reference | Sampler calls | Same posterior |
|---|---|---:|---:|
| PyMC example notebooks | PyMC's own sampler | 199 | 184 |
| [posteriordb](https://github.com/stan-dev/posteriordb) | published Stan reference draws | 28 | 25 |

The 15 notebook calls that do not match:

- 11 are models **no sampler converges on**, PyMC included, so there is no answer to compare with;
- 3 are borderline: one passes with another random seed, one has two modes that no sampler
  moves between, and in one every sampler reports thousands of divergences;
- 1 ran out of time.

The 3 posteriordb models: two are known to be hard to sample and fail the convergence check
(their means agree with the reference), and one ODE model uses a simpler integrator than
Stan's, so it cannot match exactly. nutpie misses that one by as much.

## How much of PyMC does it cover?

PyMC's example gallery has 151 notebooks. 92 no longer run on current PyMC at all (old PyMC3,
Theano or ArviZ code). Of the 59 that do run:

| Outcome | Notebooks |
|---|---:|
| every model compiles with pytensor-mojo | 41 |
| some model uses an operation pytensor-mojo does not have yet | 5 |
| uses a sampler other than NUTS (discrete variables, BART), which is out of scope | 12 |
| unclassified | 1 |

## Software versions

Mojo 1.2.0, Python 3.12, PyMC 6.4.0, PyTensor 3.3.8, nutpie 0.16.11 (numba backend), nuts-rs
0.18.3 on both sides. The benchmark scripts and raw results are in the repository's `bench/`
folder.
