# Sampling on a GPU

Experimental. There are two ways to use a GPU, for two different situations. Both generate
the GPU code from the PyMC model; neither needs hand-written kernels.

| | Large data | Many chains |
|---|---|---|
| **Use it when** | one evaluation of the model is expensive: 100,000 rows or more | the model is small and you want many chains or many datasets |
| **Call** | `sample(model, device="gpu")` | `gpu_chains.sample_chains(model, chains=4096)` |
| **What runs on the GPU** | the model's long loops over the data | the whole model and the sampler's transitions, one GPU thread per chain |
| **Sampler** | NUTS (`mojo-nuts`), on the CPU | HMC with a fixed number of steps, on the GPU |
| **Returns** | the same DataTree as `sample()` | unconstrained draws, or a DataTree on request |

NVIDIA GPUs run both in 64-bit or 32-bit floating point. Apple GPUs have no 64-bit floating
point, so on a Mac both run in 32-bit. Measurements are on the
[full benchmark results](benchmarks-full.md#gpus).

## Large data

```python
from pytensor_mojo.sample import sample

idata = sample(model, device="gpu")                       # float32 on macOS, float64 elsewhere
idata = sample(model, device="gpu", gpu_dtype="float32")  # faster, less precise
```

The data are copied to the GPU once. On every evaluation the long loops of the model run
there and send back partial sums, one per 256 rows (for long loops a second kernel first folds
them into 256 per sum), which the CPU adds in 64-bit; everything else (priors, short
loops, the sampler) stays on the CPU. A loop moves to the GPU when it has at least 2,048 rows
and does only these things:

- adds up per-row terms (a likelihood, the column sums of a gradient);
- looks up a group value, `a[group]` or `A[i, j]`, with indices that are data;
- stores one value per row for a later loop;
- reads one parameter per row (a model with a random effect for every observation);
- calls the math functions in the table below.

If no loop qualifies, `sample` raises `NotImplementedError` with the reason for each loop.
Group lookups need about 16 rows per group or more: with fewer, the GPU would do less work
per thread than it costs to start one.

Models checked against the CPU on every run of the test suite: Poisson, logistic, probit,
negative binomial, gamma, Weibull, robust Student-t and ordered logistic regression; normal
mixtures; varying intercepts, varying slopes and crossed group effects; a cell mean `A[i, j]`;
Beta-Binomial and Poisson models with one parameter per row.

**When it pays off.** Each call to the GPU has a fixed cost, and the four chains of a NUTS
run share the one GPU. On an NVIDIA L4 the smallest call measured (a Poisson regression with
10,000 rows) takes 0.11 ms in 32-bit and 0.32 ms in 64-bit, nearly all of it in the kernel; on
an Apple M1 Pro it takes 0.37 to 0.47 ms (see
[Where a GPU call spends its time](#where-a-gpu-call-spends-its-time)). Below some number of
rows the CPU is faster. For four of the five benchmark models, measured
([details](benchmarks-full.md#the-five-benchmark-models-on-a-gpu)):

--8<-- "gpu_crossover.md"

On the L4, one evaluation on the GPU is faster than on four CPU threads from 120,000 to
250,000 rows in 32-bit and from 440,000 to 1,400,000 rows in 64-bit. The Beta-Binomial does not
get there by 3,000,000 groups in either precision: at 3,000,000 groups the GPU takes 20.6 ms
against 18.1 ms on four threads in 32-bit, and 28.0 ms against 26.9 ms in 64-bit.

The Apple M1 Pro numbers were measured on a busy machine (other programs ran at the same
time; the load averages are on the benchmark page), so its crossovers are approximate.

**Below the crossover the GPU is slower, by a lot.** At the sizes of the standard benchmark
(5,000 to 10,000 rows; 4,096 groups for the Beta-Binomial), sampling on the L4 took 9.5 to 19.5
times as long as on the same machine's CPU in 32-bit, and 26 to 89 times as long in 64-bit. The
hierarchical linear regression took 28 s on the GPU against 2.5 s on the CPU; the
Beta-Binomial took 300 s in 32-bit and 1,138 s in 64-bit against 26 to 27 s. At a million rows
it is the other way round: in 32-bit the GPU sampled the three regressions in 39 to 80 s
against 305 to 547 s on four CPU threads (6.8x to 7.8x faster), and 11x to 39x faster than
nutpie with one BLAS thread ([table](benchmarks-full.md#the-five-benchmark-models-on-a-gpu)).
In 64-bit the robust Student-t regression was still slower on the GPU than on the CPU at a
million rows (411 s against 305 s). At a million rows the GPU posteriors match the CPU's,
on the L4 in both precisions and on the M1 Pro in 32-bit: the largest |z| is 2.2, against
limits of 4.3 to 4.6.

A model with one parameter per row (the Beta-Binomial here) gains least, because its
parameters and gradient cross between CPU and GPU on every evaluation. On the L4 most of that
cost is on the CPU side: for a Poisson model with one random effect per row
(`row_effects` below), at a million rows in 32-bit, packing the per-row values for the copy
takes 1.2 ms and unpacking the gradient 1.1 ms, against 0.34 ms and 0.31 ms for the copies
themselves and 0.23 ms for the kernel.

## Many chains

```python
from pytensor_mojo import gpu_chains

draws, info = gpu_chains.sample_chains(model, chains=4096, tune=300, draws=200)
draws.shape        # (4096, 200, dim): unconstrained values, in the order of model.value_vars
info["step_size"], info["n_leapfrog"], info["mean_accept"], info["n_divergent"]

idata, info = gpu_chains.sample_chains(model, chains=256, return_inferencedata=True)
```

Every chain is one GPU thread that evaluates the whole model. One launch moves all chains by
one HMC transition; chain positions, log-probabilities and gradients stay on the GPU, so a
transition with L leapfrog steps evaluates the model L times. During warmup the CPU adapts one
step size and one diagonal mass matrix for all chains, from the acceptance rate and the spread
of the chains. The mass matrix is re-estimated at 5%, 10%, 20%, 35%, 50% and 70% of warmup;
after each estimate a few one-step transitions double or halve the step size until the
acceptance rate crosses the target, and before the first estimate trajectories are capped at
8 leapfrog steps.

Differences from `sample()`:

- **HMC, not NUTS.** Every transition takes the same number of leapfrog steps, set from
  `path_length` and the adapted step size. Posteriors that need very different trajectory
  lengths in different regions (strong funnels) mix more slowly than under NUTS.
- **Divergences are counted, not located.** A trajectory that leaves the support, or whose
  energy error is not finite or above 1000, is rejected and counted on the GPU.
  `info["n_divergent"]` is the total after warmup and `info["divergent_per_chain"]` the count
  per chain; which draws diverged is not recorded, so the DataTree's `diverging` is all false
  and the total is in its attributes. With 512 chains and 100 draws each, centered eight
  schools reports about 2,400 divergent transitions (4.7%) and the non-centered model about 55
  (0.1%).
- **Short chains.** The default is 200 draws per chain after 300 warmup transitions. The
  precision comes from the number of chains.
- **The DataTree is optional**, because building it evaluates the model once per draw on the
  CPU, which for a million draws takes longer than the sampling did.

It suits models with little data per evaluation: every chain repeats the full loop over the
data, so a model with 10,000 rows and 4,096 chains does 41 million row evaluations per
leapfrog step. Models that need matrix routines larger than the code generator unrolls, or a
function missing from the table below, are refused with `NotImplementedError`.

**Scope of the many-chain GPU path.** `gpu_chains.sample_chains` is for running thousands of
short HMC chains of a small model at once, one GPU thread per chain. Its precision comes from
the number of chains rather than their length. It suits ensemble and SMC-style methods, prior
and simulation-based checks, and quick posteriors of models with up to a few thousand data
rows. On Apple GPUs it runs in 32-bit floating point, because the hardware has no 64-bit. It
is not a replacement for `sample()`: it runs HMC with a fixed number of leapfrog steps, not
NUTS. It counts divergent transitions but has no other divergence diagnostics, and it is not
meant for large-data models; use
`sample(model, device="gpu")` for those, or the CPU. Supported: any model whose whole logp
and gradient the generator can emit as one device function, using the math functions listed
on this page and small unrolled matrices. Other models are refused with
`NotImplementedError`. Tested on every run where a GPU is present: in 32-bit, the device logp
and gradient of five benchmark models and an LKJ model agree with the 64-bit CPU kernel to
2e-5 relative; the eight-schools and Beta-Binomial posteriors agree with CPU NUTS within
0.06 posterior sd (in 32-bit on Apple, 64-bit on NVIDIA). Out of scope: 64-bit on Apple, NUTS on the GPU, divergence diagnostics,
models with sharp posteriors that need 64-bit, and the hand-written eight-schools
prototypes, which the generator replaces.

### Fitting many datasets together

For a simulation study, put the inputs that vary across fits in `pm.Data`. Pass a dictionary
of stacked arrays to `sample_chains`, keyed by their names. Here each dataset has 32 observations.

```python
import numpy as np
import pymc as pm
from pytensor_mojo import gpu_chains

rng = np.random.default_rng(42)
means = np.linspace(-2, 2, 64)
ys = rng.normal(means[:, None], 1, size=(64, 32))
with pm.Model() as model:
    y = pm.Data("y", ys[0])
    mu = pm.Normal("mu", np.float64(0), np.float64(2))
    pm.Normal("response", mu, np.float64(1), observed=y)

samples, info = gpu_chains.sample_chains(
    model, datasets={"y": ys}, chains=64, tune=300, draws=200
)
samples.shape                         # (64 datasets, 64 chains, 200 draws, 1 parameter)
posterior_means = samples[..., 0].mean(axis=(1, 2))
info["step_size"], info["inv_mass"], info["n_divergent"]  # one entry per dataset
```

Each array needs the same leading dataset count and the exact trailing shape of its
`pm.Data`. For different sizes, group the datasets by shape and make a separate call
for each size. Padding would add observations to the likelihood. Omitted inputs keep
their current values, and sampling leaves the original model unchanged. Direct integer
group indices must be nonnegative and in range. Data-dependent shapes and computed
dataset indices are unsupported.

The model is compiled once. One kernel launch advances **all** datasets by one HMC
transition. Each contiguous group of `chains` threads reads its own data, step size, leapfrog
count and diagonal inverse mass. Each group adapts from its own acceptance rates and
positions during warmup. Use at least two chains per group, preferably dozens or more
for a useful variance estimate. All groups start around the model's initial point unless
you pass `start` with shape `(datasets, dim)`. Draws are unconstrained. Batched fits do
not support `return_inferencedata=True`. Check acceptance and divergences separately
for each dataset. Timings in `info` cover the whole batch.

For testing without a GPU, `target="cpu"` runs the same kernels sequentially. The tests
compare each regression in a batch with an independent CPU NUTS fit. To time a batch
against separate CPU fits, run `pixi run python gpu/datasets_check.py` after
`pixi run build-sampler`. The script reports warmup plus sampling and the largest
posterior discrepancies across datasets. Each sampler retains 4,096 draws per fit by
default, with 32 short GPU HMC chains or four longer CPU NUTS chains.

An M1 Pro pilot used normal means, 32 observations per dataset, 300 warmup transitions
and three repetitions. These medians include warmup and sampling. They exclude model
compilation, CPU process startup and output serialization.

| Datasets | One GPU batch, float32 (s) | Separate CPU fits, float64 (s) |
| ---: | ---: | ---: |
| 1 | 1.020 | 0.021 |
| 8 | 1.678 | 0.179 |
| 32 | 1.391 | 0.709 |
| 128 | 1.415 | 2.917 |

The machine was busy, with one-minute load averages of 55 to 63 before timing.
Treat this as a check on the experiment. A reliable crossover estimate needs idle
hardware and a comparison of effective sample sizes. The worst mean difference
across these fits was 0.088 CPU posterior standard deviations. Neither sampler reported
divergences. The raw records are in `gpu/datasets_m1_pilot.jsonl`. To reproduce the
settings, run the script with `--counts 1 8 32 --reps 3` and then
`--counts 128 --reps 3`. Both precisions compile for an NVIDIA L4. Timing on
the L4 remains open.

## Math functions on the GPU

GPU kernels cannot call the C math library, and the CPU generator's own 64-bit SIMD routines
do not carry over to 32-bit. Kernels use `pytensor_mojo.gpu_math` instead. `gpu/math_survey.py`
compiles every function into a kernel, runs it on the GPU and compares with SciPy; the table
is its output on the three combinations available to us.

--8<-- "gpu_math_table.md"

"std" is Mojo's `std.math` called directly; "device" is what generated kernels call. Not
available on the GPU: inverse error functions, Bessel functions, incomplete gamma and beta,
Owen's T and the hypergeometric function. A loop or model that needs one stays on the CPU.

## Which GPUs work

Tested on one NVIDIA GPU (L4) and one Apple GPU (M1 Pro). Mojo 1.2 compiles for the NVIDIA
architectures below; only the L4 was tried.

| NVIDIA architecture | Examples | Status |
|---|---|---|
| sm_52 (Maxwell) | | untested |
| sm_60, sm_61 (Pascal) | P100, P4 | untested; on Google Cloud needs the driver change below |
| sm_70 (Volta) | V100 | **does not work**: Mojo 1.2 stops with `GPU architecture 'nvidia:sm_70' is not supported` |
| sm_75 (Turing) | T4 | untested |
| sm_80, sm_86 (Ampere) | | untested |
| sm_89 (Ada) | L4 | tested: GPU tests pass in 32-bit and 64-bit |
| sm_90 (Hopper) and newer | H100 | untested |

On Google Cloud, a `g2-standard-8` machine (one L4) with the deep-learning image family
`common-cu129-ubuntu-2404-nvidia-580` works as shipped. That image uses NVIDIA's open kernel
driver, which does not support the V100 or Pascal cards: the driver does not load
(`probe with driver nvidia failed`, with a GSP firmware message). On a V100, installing
`linux-modules-nvidia-580-server-gcp` and reloading the `nvidia` module fixed the driver
(Mojo still rejects the card); a P4 or P100 would need the same change. Steps to run the GPU
tests on such a machine are in
[CONTRIBUTING.md](https://github.com/ian-flores/pytensor-mojo/blob/main/CONTRIBUTING.md#running-the-gpu-tests-on-google-cloud).

## Where a GPU call spends its time

`gpu/roundtrip_stages.py` times one logp-and-gradient call of the large-data path and one
many-chain transition, stage by stage
([#63](https://github.com/ian-flores/pytensor-mojo/issues/63)). For the stages it builds the
library a second time with `profile=True`, which waits for the GPU after every stage. Results
are in `bench/gpu-roundtrip/`. The numbers below are the fastest of 200 calls: on an Apple M1
Pro in 32-bit, with other GPU work running on the machine, where differences under about 20%
mean little; and on an NVIDIA L4 (Google Cloud g2-standard-8, no other work) in 32-bit and
64-bit.

Large data, time per call in ms. `poisson` is a Poisson regression with 6 parameters (sums
only come back); `row_effects` has one parameter per row, so the parameters go up and the
gradient comes back on every call. "Before" is the generator as it was before #63.

| Model | Rows | M1 Pro, before | M1 Pro, now | L4 32-bit, before | L4 32-bit, now | L4 64-bit, before | L4 64-bit, now |
|---|---:|---:|---:|---:|---:|---:|---:|
| poisson | 10,000 | 0.66 to 0.80 | 0.37 to 0.47 | 0.11 | 0.11 | 0.32 | 0.32 |
| poisson | 100,000 | 0.99 to 1.00 | 0.54 to 0.69 | 0.32 | 0.32 | 0.82 | 0.81 |
| poisson | 1,000,000 | 1.79 to 1.89 | 0.73 to 0.99 | 0.36 | 0.32 | 0.91 | 0.84 |
| row_effects | 10,000 | 1.35 | 0.71 | 0.15 | 0.14 | 0.33 | 0.30 |
| row_effects | 100,000 | 3.64 | 2.99 | 0.73 | 0.67 | 1.46 | 1.20 |
| row_effects | 1,000,000 | 23.2 | 20.9 | 5.46 | 5.04 | 7.96 | 6.91 |

For `poisson` on the M1 Pro the ranges are the fastest call in each of two runs at different
times; the machine was shared, and the read-back speed below varied by more than a factor of
two within one run.

Stages on the Apple GPU:

- Waiting for the GPU with nothing to do (`synchronize`) takes 0.1 to 0.2 ms. A call waits
  once.
- Copies to the GPU cost about 0.15 ms each in fixed cost, plus about 0.1 ns per byte (4 MB of
  per-row parameters in 0.2 to 0.4 ms).
- The kernel, from launch to finish: 0.3 to 0.45 ms at 10,000 rows, 0.5 to 0.65 ms at 100,000
  and 0.85 to 0.9 ms at a million for the Poisson model.
- Copies back cost the same fixed amount, but the CPU then reads memory the GPU wrote at about
  2 to 4.6 ns per byte. The partial sums of a million-row Poisson loop (125 KB) took 0.8 to
  0.9 ms; the per-row gradient of `row_effects` at a million rows (4 MB) takes 7.5 to 19 ms.
- Adding the partial sums on the CPU, packing parameters and the ctypes call are each under
  0.01 ms.

Stages on the L4:

- Waiting for the GPU with nothing to do takes 0.001 ms.
- Copying the parameters up, copying the partial sums back and the ctypes call take about
  0.008 ms each. Everything outside the kernel adds up to 0.014 to 0.022 ms per `poisson`
  call.
- The kernel is almost the whole call. For the Poisson model in 32-bit it takes 0.10 ms at
  10,000 rows and 0.30 ms at both 100,000 and 1,000,000 rows; in 64-bit 0.30, 0.79 and 0.82 ms.
  Why the kernel time hardly grows from 100,000 to 1,000,000 rows has not been investigated.
- Per-row arrays (`row_effects` at a million rows, 4 MB each way in 32-bit): the copies take
  0.34 ms up and 0.31 ms back, but packing them on the CPU takes 1.2 ms, unpacking 1.1 ms,
  copying out of the host buffer 0.39 ms and the CPU part of the model 1.6 ms. The kernel takes
  0.23 ms.

What changed:

- **Host buffers.** Copies go through buffers created by the device context
  (`enqueue_create_host_buffer`) instead of plain host memory. This saves 0.1 to 0.2 ms per
  copy and cuts the call time at 10,000 rows by about 40 to 45%. The CPU writes these buffers at full speed
  but reads them slowly, so results are copied out of them in one block before they are read.
- **Sums folded on the GPU.** A second kernel folds the partial sums into 256 per sum (thread
  `t` adds partials `t`, `t + 256`, ...), and the CPU adds those in 64-bit. At a million rows
  that is 8 KB back instead of 125 KB. The second launch costs about 0.05 ms; it is used for
  loops with at least 2,048 partial sums (`gpucodegen.DEVICE_REDUCE_MIN`, about 65,000 rows
  for a loop with 8 sums). At a million rows it saves 0.55 to 0.8 ms per call. Adding everything
  into one 32-bit total on the GPU, as a first version did, was as fast but up to 3 times less accurate in absolute terms,
  which matters to NUTS: at 3 million rows the logp is about -5.6e6 and one 32-bit step there
  is 0.5. With the 256 partials the absolute logp error is that of the CPU reduction (at 20
  points near the posterior mode of a Poisson regression, at most 0.008, 0.07 and 0.26 at
  100,000, 1 million and 3 million rows). Loops with group lookups still add their per-group
  sums on the CPU, and so do the logp loops of group models.
- **Unchanged inputs.** The data and the group index tables are copied to the GPU once, when
  the library is loaded; per call only the parameters, and arrays with one value per row that
  change with the parameters, go up. The many-chain sampler copied the inverse mass matrix
  before every transition; it now copies it only when it changes (at the start and at each
  re-estimate during warmup). For eight schools this saves 0.13 to 0.25 ms per transition.
- Staging the many-chain read-backs (positions, acceptance) through host buffers was slower
  (the CPU reads that memory value by value at about 70 ns each) and was dropped.

Many chains, eight schools, 8 leapfrog steps per transition: on the M1 Pro, with 4,096
chains a transition takes 0.55 to 0.8 ms to run and 0.28 to 0.4 ms to bring back the
acceptance rates; with 65,536 chains, 2.8 to 3.0 ms and 1.4 to 1.5 ms, and copying back the
positions (2.6 MB) takes 11 to 12 ms. On the L4 in 32-bit: 0.12 ms and 0.018 ms with 4,096
chains; 1.78 ms and 0.09 ms with 65,536 chains, and 0.63 ms for the positions. In 64-bit: 0.23
ms and 0.022 ms; 2.1 to 2.2 ms and 0.17 ms, and 1.09 ms for the positions (5.2 MB).

**The same three changes on the L4.** Fastest call of 200, ms, 32-bit / 64-bit:

| Change | Model, size | Without | With |
|---|---|---:|---:|
| Sums folded on the GPU (host buffers on) | poisson, 1,000,000 rows | 0.333 / 0.880 | 0.319 / 0.843 |
| Sums folded on the GPU (host buffers on) | poisson, 100,000 rows | 0.317 / 0.812 | 0.319 / 0.816 |
| Sums folded on the GPU, forced (host buffers on) | poisson, 10,000 rows | 0.112 / 0.314 | 0.113 / 0.322 |
| Host buffers | poisson, 1,000,000 rows | 0.355 / 0.909 | 0.333 / 0.880 |
| Host buffers | row_effects, 100,000 rows | 0.734 / 1.459 | 0.669 / 1.196 |
| Host buffers | row_effects, 1,000,000 rows | 5.46 / 7.96 | 5.11 / 7.00 |
| Mass matrix copied only when it changes (one transition) | eight schools, 4,096 chains | 0.121 / 0.230 | 0.119 / 0.228 |

- Folding the sums on the GPU saves 0.014 ms (32-bit) and 0.037 ms (64-bit) at a million rows,
  about 4% of the call. At 100,000 rows, where `DEVICE_REDUCE_MIN = 2048` first switches it on
  for this model (3,128 partial sums), it makes no measurable difference; forced on at 10,000
  rows it costs up to 0.008 ms. The threshold is right on the L4 too, in the sense that the
  fold never costs anything measurable where it is used. With and without the fold, the median
  32-bit logp errors differ by at most 11% at 100,000 to 3,000,000 rows; the largest errors
  differ most for the logistic regression at 3,000,000 rows (0.055 with the fold, 0.032
  without, on a logp of -1.8e6), and the 64-bit errors agree to two digits (`accuracy_nvidia_l4_*.json`).
- Host buffers are never slower in these runs. They save 1% to 6% of a call for `poisson` and
  5% to 18% for `row_effects`, much less than the 40% to 45% on the M1 Pro, because a copy on
  the L4 costs about 0.008 ms rather than 0.15 ms. Keeping them on by default is right on the
  L4 too.
- Copying the inverse mass matrix only when it changes saves about 0.002 ms per transition on
  the L4 (nothing measurable with 65,536 chains), against 0.13 to 0.25 ms on the M1 Pro. It
  costs nothing, so it stays.

On the L4, what would make the large-data path faster is a faster kernel, not cheaper copies.

## Limits

- See [Which GPUs work](#which-gpus-work): one NVIDIA and one Apple GPU tested, no V100.
- 32-bit runs add rounding error to every evaluation: about 1e-7 relative in the
  log-probability and 1e-6 in the gradient. On the models measured the posterior is the same
  within Monte Carlo error; a model with a very sharp posterior may need 64-bit.
- 64-bit on the L4 is several times slower than 32-bit: one evaluation at a million rows takes
  1.7x (Beta-Binomial) to 11x (robust Student-t regression) as long. At a million rows the
  robust Student-t regression samples slower in 64-bit on the GPU than on four CPU threads
  (411 s against 305 s), and in an earlier run a logistic regression was no faster (487 s
  against 434 s).
- With `device="gpu"` each long loop is a separate launch. A model with several long loops
  pays the fixed cost several times per evaluation. See
  [Where a GPU call spends its time](#where-a-gpu-call-spends-its-time).
- Copying an array back from an Apple GPU is slow, whatever the copy method: about 2 to 4.6 ns
  per byte in our runs. A model with one parameter per row sends its gradient back on every
  evaluation: 7.5 to 19 ms of a 21 to 22 ms call at a million rows.
- Many-chain warmup was slow for models with thousands of rows. On the L4, before the warmup
  change described here, it took 14 s to 46 s for the benchmark models with 5,000 to 10,000
  rows; after it, 1.2 s to 6.8 s in 32-bit and 12 s to 30 s in 64-bit (4,096 chains, 300
  warmup transitions). Measured on the M1 Pro for the Poisson regression, 94% of warmup was leapfrog steps (9,001
  steps at 1.8 ms each, of 17.5 s): until the first mass-matrix estimate, at 30% of warmup, the
  step size was set by the narrowest parameter, so transitions ran at the 64-step cap. Host
  adaptation and mass-matrix copies took under 0.1%, and compilation (6 s) is not counted in
  warmup. Warmup now estimates the mass matrix from 5% of warmup and searches for the step size
  after each estimate. On the M1 Pro, 4,096 chains and 300 warmup transitions: Poisson
  regression (10,000 rows) 17.1 s before, 1.9 s after; robust Student-t regression (5,000 rows)
  23.4 s before, 2.6 s after; hierarchical linear regression (10,000 rows) 255 s before, 27 s
  after; Beta-Binomial 7.7 s before, 3.4 s after. For the hierarchical regression the old
  warmup also ended with a poor mass matrix (31 leapfrog steps per draw, R-hat 1.07 across
  chains), so its sampling went from 93 s to 6.5 s too. Posterior means still agree with CPU
  NUTS within 0.016 posterior sd for all five models (0.015 before); on the L4 after the change,
  within 0.016 sd in both precisions. With thousands of rows the CPU still reaches a usable
  posterior sooner: on the L4, CPU NUTS takes 1.7 s to 2.5 s for 40,000 draws of these three
  models, while the many-chain warmup alone takes 1.2 s to 6.8 s in 32-bit.
- No GPU runs in continuous integration: the tests that run kernels on a GPU are skipped where
  no GPU is present. Two checks there need none: the NVIDIA build of the kernels is compiled,
  and their logic runs in 64-bit on the CPU, built as a loop over the GPU threads. Neither
  checks device copies, launches, timing or the GPU's own math; see "Testing the GPU paths" in
  [CONTRIBUTING.md](https://github.com/ian-flores/pytensor-mojo/blob/main/CONTRIBUTING.md#testing-the-gpu-paths).

Progress and open questions are in
[issue #56](https://github.com/ian-flores/pytensor-mojo/issues/56).
