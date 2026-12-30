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
| Apple GPU | Apple M1 Pro | GPU tests pass, 32-bit only | the five GPU benchmark models, 32-bit ([below](#the-five-benchmark-models-on-a-gpu)) |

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
x86, so that speedup is probably overstated too; it has not been rerun. Eight Schools took
about as long as nutpie or longer on all three machines in this sampling-only comparison.

### SIMD width and unrolling on an AMD EPYC

The default CPU loop handles eight doubles at a time and leaves unrolling to
the compiler (8 lanes, unroll 1). We varied both settings on a Linux x86-64
virtual machine with nine logical CPUs and an AMD EPYC 9V74 with AVX-512.
Each cell gives the median and range in microseconds for **one log density
and gradient evaluation**. The Rust driver calls the compiled kernel on one
thread. Compilation, adaptation and sampling are outside the timer.

Each sweep ran seven shuffled rounds. Each measurement averaged 20,000
evaluations after 1,000 warmup calls. The two sweeps used the same fixed
shuffle seed. The host was virtualized and timings varied within each sweep.

**Keep the current default.** In both sweeps the lowest median came from
four lanes for the hierarchical regression and eight lanes for Poisson and
Student-t. The winning unroll factor changed between sweeps for every model.
For example, unrolling the eight-lane Poisson loop four times reduced the
median by about 10% in the first sweep and increased it by about 11% in the
second. Sixteen lanes never gave the lowest median. A four-lane build on
this host still has access to AVX-512. The AVX2-only measurements for
[#85](https://github.com/ian-flores/pytensor-mojo/issues/85) remain open.

--8<-- "simd_epyc.md"

Each of the 21 kernels passed the [PyMC reference check](https://github.com/ian-flores/pytensor-mojo/blob/main/bench/posteriordb/sweep.py)
at the same 20 random points for its model. The checks use PyMC's log density
and gradient, with the gradient tolerance scaled as in the posteriordb sweep.
The [raw timings and checks](https://github.com/ian-flores/pytensor-mojo/tree/main/bench/simd_epyc_9v74)
used Mojo 1.2.0, PyMC 6.4.0, PyTensor 3.3.8 and NumPy 2.5.5 from Python
wheels, with the Linux x86-64 sampler from the
[tested revision](https://github.com/ian-flores/pytensor-mojo/commit/d8eb7477d8b93edda097383311a39a9163f06f6c).

To repeat the checks, follow the [CPU benchmark setup](reproduce.md#cpu-width-and-unrolling)
and run the following command separately from the two timing sweeps.

```bash
pixi run --locked python bench/simd_sweep.py --check-pymc --out "$OUT/simd-pymc.json"
```

For the AVX2-only comparison, use a Linux x86-64 machine with AVX2 and no
AVX-512. The flag below checks the features reported by Linux before any
kernels are built. It cannot detect features hidden by a hypervisor. Confirm
the CPU model on the host as well. Changing compiler flags on an AVX-512
machine does not establish timings on a different processor.

```bash
pixi run --locked python bench/simd_sweep.py --require-avx2-only --check-pymc --out "$OUT/avx2-pymc.json"
for run in first second; do
    pixi run --locked python bench/simd_sweep.py --require-avx2-only \
        --reps 7 --evals 20000 --out "$OUT/avx2-$run.json" --asm-dir "$OUT/asm-$run"
done
```

### 196 real models from PyMC's example notebooks

Every `pm.sample` call in the PyMC example notebooks that pytensor-mojo can compile was
sampled with all three samplers.

--8<-- "gallery_speed.md"

"About the same" means within 25% either way. Read this table as a survey, not a precise
measurement: each call was timed once, on a machine that was busy with other work. Most of
these models are small (the median nutpie time is 0.07 s).

**Where the original gallery survey was slower.** Gaussian-process fits took
2 to 6 times as long as nutpie. That survey predates blocked Cholesky
factorization and changes to trace collection.

### Two warm fits on Linux

A follow-up timed five pairs of fits per model on a shared Linux AMD EPYC
9V74 VM. Each fit ran four chains with 1,000 warmup and 1,000 retained draws.
The timer started with a compiled model and stopped when the ArviZ trace was
ready. For Mojo we also recorded time in the sampler. The last column is
the median of the per-fit differences, including process startup, JSON,
extra array construction in the benchmark helper and trace conversion.

| Model | Mojo wall time, median [range] | nutpie wall time, median [range] | Mojo time outside sampler |
|---|---:|---:|---:|
| Eight Schools | 102 ms [88–182] | 202 ms [163–468] | 80 ms |
| GP marginal, 100 observations | 8.44 s [6.44–9.19] | 8.55 s [7.49–11.95] | 67 ms |

All ten pairs passed posterior checks on their free parameters with zero
divergences. The host was busy and the timing boundary differs from the
gallery survey. These two models cannot establish a general speed ranking.
See the [settings and per-seed data](https://github.com/ian-flores/pytensor-mojo/blob/main/bench/warm_fits.md)
for the exact method.

A [separate Eight Schools experiment](https://github.com/ian-flores/pytensor-mojo/blob/main/bench/warm_fits.md#eight-schools-trace-conversion)
compared the old and updated trace paths on the same shared Linux VM.
Across 20 pairs with identical draws and sampler statistics, median time
outside sampling fell from 63.8 to 38.8 ms. Median wall time for the warm
fit fell from 81.6 to 55.5 ms. The sampler itself was unchanged.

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

## One thread, 4,000 draws

One chain runs 1,000 warmup steps and then retains 4,000 draws. Both samplers use
one core, with OpenMP, BLAS, Numba and Rayon limited to one thread. The wall clock
starts with a compiled model and stops when the ArviZ trace is ready. It includes
warmup and conversion to the trace. Cold compilation is timed separately. The table
reports median wall time (minimum–maximum), the median of each run's minimum bulk ESS
divided by its wall time, and total divergences.

--8<-- "launch_single.md"

These are the **small** models in `bench/launch_models.py`. This laptop was busy.
The numbers illustrate the cost under load and should not be used to rank samplers.
Divergences flag unreliable draws. A single chain cannot provide a between-chain
R-hat. For an idle-machine repeat, run `pixi run bench-single` in a fresh results
directory using `--out PATH`.

## Six samplers on eight schools

A single trial of each sampler on a busy M1 Pro checks that all six can fit the
same model. Each chain ran 1,000 warmup steps and kept 10,000 draws. The four
chains ran with one BLAS thread each. One-minute load averages ranged from
66 to 102 on ten logical cores. All six reported divergences. Their
posterior means passed the comparison in `bench/baselines/run.py`, but this
pilot cannot establish relative performance or rule out sampling bias.

--8<-- "baselines_pilot.md"

Sampling includes warmup. Stan reports the slowest chain and excludes CSV I/O.
NumPyro includes XLA compilation in sampling. For PyMC and pytensor-mojo the
compile estimate is the fit time outside the reported sampling interval. Total
time includes starting Python, building the model and computing diagnostics.
In a separate check, Stan and PyMC log densities agreed up to an additive
constant on ten test points per model, including the three full-size large
models. The largest relative discrepancy was 6.73e-11. See
`bench/baselines/stan_check_m1.json` and the
[reproduction instructions](reproduce.md) for the eight-model protocol.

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
parameter's posterior standard deviation. For repeated fits the table gives median
total time, median ESS per second calculated per run, and the worst diagnostics
across runs. The range covers all recorded fit times.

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

The large-data path is meant for a few hundred thousand rows or more. Below that the CPU is
faster, often much faster.

### The five benchmark models on a GPU

The five models of [the benchmark above](#five-models-measured-carefully), with the same
priors and data generators. Four of them have a loop over the data that
`sample(model, device="gpu")` moves to the GPU once it has 2,048 rows or more (groups, for the
Beta-Binomial, which has one parameter per group; at the 200 groups of the benchmark above it
stays on the CPU). Eight schools has 8 rows: the large-data path refuses it with
`NotImplementedError`, and it is sampled with the many-chain path instead. All tables here
are generated from the records of `gpu/generated_check.py` (`gpu/l4_run.py` runs every step);
a GPU with no record has no row or column. The NVIDIA L4 is a Google Cloud g2-standard-8 with
an 8-thread Intel Xeon; nothing else ran on it.

**Where the GPU starts to win.** One log-probability-and-gradient evaluation, GPU against the
generated CPU kernel:

--8<-- "gpu_crossover.md"

On the L4 the GPU beats four CPU threads from 120,000 to 250,000 rows in 32-bit and from
440,000 to 1,400,000 rows in 64-bit. The Beta-Binomial, which sends its parameters up and its
gradient back on every call, does not beat four threads by 3,000,000 groups in either
precision. The Apple M1 Pro was busy with other programs during these measurements (load
average below each table), which slows both the CPU and the GPU timings by amounts that were
not measured: its crossovers are approximate.

**Sampling a million rows, against nutpie on the same machine.** The GPU, pytensor-mojo on
the CPU and nutpie, same model, data and settings:

--8<-- "gpu_nutpie.md"

In 32-bit the GPU sampled the three regressions 6.8x to 7.8x faster than pytensor-mojo on four
CPU threads, and 11x to 39x faster than nutpie with one BLAS thread. In 64-bit it was 2.6x to
2.7x faster than the CPU for the hierarchical and Poisson regressions and slower for the robust
Student-t regression (411 s against 305 s). On the CPU, pytensor-mojo was 1.6x to 5.0x faster
than nutpie with one BLAS thread. nutpie is shown at both BLAS settings, as in
[the five-model benchmark](#five-models-measured-carefully): at the default, MKL starts 4
threads inside each of the 4 chains on this 8-thread machine, and nutpie took 1.35x to 1.9x
longer than with one BLAS thread. A run on the Apple M1 Pro
(`bench/gpu-m1pro/issue56/compare_busy.jsonl`) was taken while unrelated programs kept the load
average between 11 and 195, so its times are not shown.

**The posteriors match at a million rows.** The GPU run against pytensor-mojo's CPU run of the
same model and data. The rounding error of 32-bit grows with the number of rows (about 0.07 in
a logp of -1.9e6 at a million rows of the Poisson regression), so this is the size that tests
it:

--8<-- "gpu_match_large.md"

Rows marked "timing run" are the runs of the table above: the posterior summaries saved with
each run are compared the same way as the other rows. The Apple M1 Pro runs had other programs
running beside them (load average 3.8 at the start, 5.4 to 5.7 during); there the GPU sampled
the hierarchical regression slower than the M1 Pro's CPU (93 s against 69 s) and the other two
1.8x and 2.3x faster.

**Detail: time per evaluation.**

--8<-- "gpu_sweep.md"

**Correctness check at the benchmark sizes.** The same comparison at the sizes of the
five-model benchmark (5,000 to 10,000 rows, 4,096 groups for the Beta-Binomial, 8 schools).
These sizes are below the crossover, so the GPU is much slower here than the CPU (column
"Seconds"): on the L4, 9.5 to 19.5 times in 32-bit and 26 to 89 times in 64-bit for the four
large-data models. The check is that the answers agree, not the speed.

--8<-- "gpu_match.md"

The 64-bit rows with a largest |z| of 0.0 (the Poisson and Student-t regressions here, the
hierarchical regression at a million rows) are runs whose GPU and CPU posterior summaries are
identical. The other 64-bit runs differ from the CPU's by amounts within the Monte Carlo error. Eight schools runs on the
many-chain path (HMC with a fixed number of leapfrog steps, 1,024 chains) and is compared with
CPU NUTS: on the L4 it had 207 (32-bit) and 194 (64-bit) divergent transitions in 204,800
draws, about 0.1%, against 32 in 40,000 draws (0.08%) for CPU NUTS.

### Large data: more models

**Sampling a million rows.** Four chains, 1,000 warmup draws and 10,000 kept draws per chain,
on the same L4: the GPU against four threads of the machine's Intel Xeon. An earlier run, with
the generator as it was before
[#63](https://github.com/ian-flores/pytensor-mojo/issues/63).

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

In 64-bit the L4 is much slower than in 32-bit: the logistic regression is no faster than the
CPU there.

**Smaller data gains less.** At 100,000 rows the 32-bit GPU run is 1.1x to 2.9x faster for
the three group models and 2.8x slower for the Poisson regression (54 s against 19 s). Each
call to the GPU has a fixed cost, and all four chains share one GPU and take turns on it.

**The posteriors match.** In these runs, in 64-bit the GPU run took exactly the same number of
steps as the CPU run and its posterior means are the same to four decimal places. In 32-bit,
means differ from the CPU run by at most 0.015 posterior standard deviations and standard
deviations by at most 3%, which is the size of the Monte Carlo error. Every run has R-hat of at
most 1.001, no divergences and an effective sample size above 50,000. That does not hold for every
model: in the five-model runs above, some 64-bit GPU runs gave the CPU's posterior summaries
exactly and others differed from them within Monte Carlo error; why they part was not
investigated.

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
L4, in 32-bit, with the warmup schedule of
[#98](https://github.com/ian-flores/pytensor-mojo/pull/98). "Before" is the same run before
#98. The CPU columns are NUTS with 4 chains of 10,000 draws (40,000 draws) on 4 threads of that
machine, for scale; the two are different samplers.

| Model | GPU warmup, before / now | GPU sampling, before / now | Smallest ESS, now | Divergent transitions, now | CPU NUTS | Smallest ESS |
|---|---:|---:|---:|---:|---:|---:|
| Eight schools | 0.04 s / 0.04 s | 0.03 s / 0.03 s | 313,000 | 787 | 0.47 s | 21,000 |
| Beta-Binomial, 200 groups | 2.7 s / 0.94 s | 0.87 s / 0.81 s | 193,000 | 7 | 0.88 s | 23,000 |
| Poisson regression, 10,000 rows | 13.8 s / 1.2 s | 0.95 s / 0.61 s | 915,000 | 0 | 2.1 s | 47,000 |
| Robust Student-t regression, 5,000 rows | 20.2 s / 1.6 s | 0.87 s / 0.82 s | 508,000 | 0 | 1.7 s | 26,000 |
| Hierarchical linear regression, 10,000 rows | 45.7 s / 6.8 s | 1.8 s / 1.3 s | 314,000 | 0 | 2.5 s | 72,000 |

Warmup is now 2.9x to 12x faster on the L4 for the four models with more than eight rows. The
old warmup set its step size by the narrowest parameter until the first mass-matrix estimate,
at 30% of warmup, so transitions ran at the cap of 64 leapfrog steps, and each step evaluates
every row for every chain; warmup now estimates the mass matrix from 5% of warmup and searches
for the step size after each estimate ([details](gpu.md#limits)). With thousands of rows the
CPU still reaches a usable posterior sooner: CPU NUTS takes 1.7 s to 2.5 s for 40,000 draws of
the three regressions, less than the GPU warmup of the hierarchical regression alone. The
many-chain path is for small models.

In 64-bit the same runs take 1.5x (eight schools) to 10x (Poisson regression) longer to warm
up and 2.0x to 10x longer to sample. With 65,536 chains, before #98, eight schools produced
13.1 million draws in 0.37 s of sampling after 0.38 s of warmup.

**The posteriors match.** Against the CPU NUTS run, posterior means differ by at most 0.015
posterior standard deviations and standard deviations by at most 2%, for all five models in
both precisions. R-hat across the GPU chains is at most 1.018 (Beta-Binomial) and 1.011 for
the others. Eight schools (non-centered) had 787 divergent transitions in 32-bit and 795 in
64-bit, 0.1% of the 819,200 draws; the Beta-Binomial had 7 in 32-bit and none in 64-bit.

**Limits.** Measured on one NVIDIA GPU model (L4), one Apple GPU and synthetic data. In the
"Large data: more models" and many-chain tables the CPU columns are pytensor-mojo on the GPU
machine's own Xeon; nutpie was not run for those. Apple GPUs work in 32-bit only and are slower
per call, so the large-data path pays off later there (from a few hundred thousand rows). The
many-chain sampler is HMC with a fixed trajectory length, not NUTS. The logs are in
`bench/gcp/gpu-l4/`, and progress is tracked in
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
| classified separately in the original NUTS census (see the [discrete model recheck](guide/discrete.md)) | 12 |
| unclassified | 1 |

## Software versions

Mojo 1.2.0, Python 3.12, PyMC 6.4.0, PyTensor 3.3.8, nutpie 0.16.11 (numba backend), nuts-rs
0.18.3 on both sides. The benchmark scripts and raw results are in the repository's `bench/`
folder.
