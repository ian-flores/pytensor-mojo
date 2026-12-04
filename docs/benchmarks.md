# Benchmarks

pytensor-mojo is built and tested on three kinds of machine. The detailed results on this
page come from the Apple laptop; the five-model benchmark was repeated on the two Linux
servers.

| Platform | Machine | Test suite | Benchmarked |
|---|---|---|---|
| macOS, Apple Silicon | Apple M1 Pro laptop, 10 cores | passes | yes |
| Linux, x86-64 | Google Cloud c4-standard-16 (Intel Xeon 8581C), 16 cores | passes, with one known difference (below) | yes |
| Linux, ARM64 | Google Cloud c4a-standard-16 (Arm Neoverse-V2), 16 cores | passes | yes |
| NVIDIA GPU | Google Cloud g2-standard-8 (NVIDIA L4) | one hand-written test kernel only ([below](#gpus)) | no sampling yet |
| Apple GPU | Apple M1 Pro | the same test kernel, float32 only | no sampling yet |

The known difference on x86-64: one test documents a failure of nutpie's default sampler
tuning on a particular model and random seed. On x86-64 that seed happens not to trigger
it, so the test does not apply there.

Three samplers are compared. All three run the same algorithm (NUTS) on the same PyMC model:

- **PyMC**: `pm.sample` with PyMC's own sampler, the default when nothing else is installed;
- **nutpie**: the fastest widely used sampler for PyMC models, written in Rust;
- **pytensor-mojo**: this project. It uses nutpie's NUTS code with nutpie's default
  settings, so any difference from nutpie comes from how fast the model itself is evaluated.

Times are for sampling only; compiling the model (a few seconds, once) is excluded for all
three.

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

Each cell shows nutpie's time, then pytensor-mojo's, on that machine.

--8<-- "machines_table.md"

The gain is largest on the x86 server and smallest on the ARM server, where pytensor-mojo's
own code runs about half as fast as on the other two machines. Eight schools is slower
than nutpie everywhere, for the reason given above.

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

## GPUs

pytensor-mojo cannot sample on a GPU yet. What exists is one hand-written test: the eight
schools model evaluated at a million points at once, one GPU thread per point. It shows
that Mojo's GPU support works on these machines and how accurate it is, nothing more.

| GPU | Precision | Time per point | Largest error against the CPU |
|---|---|---:|---:|
| NVIDIA L4 | 32-bit | 0.36 ns | 1.7e-6 |
| NVIDIA L4 | 64-bit | 1.21 ns | 1.2e-11 |
| Apple M1 Pro | 32-bit | 2.4 ns | 1.7e-6 |

One CPU thread takes 90 to 200 ns per point on these machines. Apple GPUs have no 64-bit
numbers. The times cover the GPU computation only, not moving data to and from the GPU, and
nothing here is generated from a PyMC model. Sampling on a GPU is tracked in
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
| PyMC example notebooks | PyMC's own sampler | 199 | 183 |
| [posteriordb](https://github.com/stan-dev/posteriordb) | published Stan reference draws | 28 | 25 |

The 16 notebook calls that do not match:

- 11 are models **no sampler converges on**, PyMC included, so there is no answer to compare with;
- 3 are borderline: one passes with another random seed, one has two modes that no sampler
  moves between, and in one every sampler reports thousands of divergences;
- 1 is a real problem with the default settings, shared with nutpie: the sampler fails to
  tune itself on a survival model. `sample(model, mass_matrix="draw")` fixes it;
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
