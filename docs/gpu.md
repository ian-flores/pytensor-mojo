# Sampling on a GPU

Experimental. There are two ways to use a GPU, for two different situations. Both generate
the GPU code from the PyMC model; neither needs hand-written kernels.

| | Large data | Many chains |
|---|---|---|
| **Use it when** | one evaluation of the model is expensive: 100,000 rows or more | the model is small and you want thousands of chains |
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
there and send back partial sums, which the CPU adds in 64-bit; everything else (priors, short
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

**When it pays off.** Each call to the GPU has a fixed cost (about 0.2 ms on an NVIDIA L4,
0.8 ms on an Apple M1 Pro), and the four chains of a NUTS run share the one GPU. Expect a
gain from roughly 100,000 rows on NVIDIA and a few hundred thousand on Apple; below that the
CPU is faster. A model with one parameter per row gains least, because its parameters and
gradient cross between CPU and GPU on every evaluation.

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

## Limits

- See [Which GPUs work](#which-gpus-work): one NVIDIA and one Apple GPU tested, no V100.
- 32-bit runs add rounding error to every evaluation: about 1e-7 relative in the
  log-probability and 1e-6 in the gradient. On the models measured the posterior is the same
  within Monte Carlo error; a model with a very sharp posterior may need 64-bit.
- 64-bit on the L4 is slow at `exp` and `log`: a logistic regression with a million rows
  samples no faster than on four CPU threads.
- With `device="gpu"` each long loop is a separate launch. A model with several long loops
  pays the fixed cost several times per evaluation. Where the fixed cost and the copy time go
  has not been broken down yet
  ([#63](https://github.com/ian-flores/pytensor-mojo/issues/63)).
- Many-chain warmup is slow for models with thousands of rows. On the L4, measured before the
  warmup change described here, it took 14 s to 46 s for the benchmark models with 5,000 to
  10,000 rows. Measured on the M1 Pro for the Poisson regression, 94% of warmup was leapfrog steps (9,001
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
  NUTS within 0.016 posterior sd for all five models (0.015 before). The L4 has not been
  re-measured. With thousands of rows the CPU may still reach a usable posterior sooner.
- No GPU runs in continuous integration: the GPU tests are skipped where no GPU is present.

Progress and open questions are in
[issue #56](https://github.com/ian-flores/pytensor-mojo/issues/56).
