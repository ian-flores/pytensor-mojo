# Benchmarks

pytensor-mojo and [nutpie](https://github.com/pymc-devs/nutpie) share a NUTS
implementation. Model evaluation, sampler setup and collecting the trace can
all affect the time you wait. The figure below covers sampling alone.

<figure class="ds-figure" markdown>
--8<-- "fig-seconds.svg"
<figcaption>Time to sample 4 chains of 1000 warmup + 1000 draws, compile time excluded. Median of 5 runs on an Apple M1 Pro laptop. Lower is better.</figcaption>
</figure>

--8<-- "speed_table.md"

## What the original benchmarks measured

| Your model | Against nutpie |
|---|---|
| Thousands of observations or more (regressions, hierarchical models) | 2 to 5 times faster |
| A few observations, such as eight schools | about the same, sometimes slightly slower |
| Gaussian processes and other models dominated by matrix factorizations | 2 to 6 times slower |

The gain comes from evaluating the model in one pass over the data. A model with little
data spends more of its time on setup and collecting draws. The figures for
Eight Schools and Gaussian processes predate changes to trace collection and
Cholesky factorization. A [Linux follow-up](benchmarks-full.md#two-warm-fits-on-linux)
measures where the time goes on two models.

Against PyMC's own sampler the gain is larger: about 20 times on the median model from
PyMC's example notebooks.

## Compile time

The first run of a model compiles it, which takes 4 to 6 seconds. Later runs load the
compiled model from disk in about a second. Counting compile time, a first run is as fast
as nutpie's or faster on the models measured.

## Are the results the same?

- The compiled log-probability and gradient match PyMC's to 10 significant digits on every
  model tested.
- 184 of 199 sampler calls from PyMC's example notebooks give the same posterior as PyMC.
  Of the other 15, 11 are models no sampler converges on, PyMC included.
- 25 of 28 [posteriordb](https://github.com/stan-dev/posteriordb) models match the published
  reference draws.

## On a GPU

Experimental ([GPU page](gpu.md)). With a million rows, sampling three regression models on
an NVIDIA L4 in 32-bit took 39 to 80 s, against 305 to 547 s for pytensor-mojo on four CPU
threads and 768 to 1,511 s for nutpie with one BLAS thread, with the same posterior. Smaller
data does not pay: one evaluation on the GPU beats four CPU threads only from 120,000 to
250,000 rows in 32-bit (440,000 to 1,400,000 in 64-bit), and at the 5,000 to 10,000 rows of the
benchmark above sampling on the GPU takes 9.5 to 89 times as long as on the CPU. Tables:
[GPUs](benchmarks-full.md#gpus).

## Repeating the comparisons

The [one-thread pilot](benchmarks-full.md#one-thread-4000-draws) measures wall time
for 4,000 draws. The [six-sampler pilot](benchmarks-full.md#six-samplers-on-eight-schools)
includes NumPyro and Stan. Both ran on a busy laptop. See the
[reproduction instructions](reproduce.md) for the idle-machine protocols.

## Full results

[Benchmarks: full results](benchmarks-full.md) has every table: the same models on Linux
x86-64 and ARM64 servers, 196 models from PyMC's example notebooks, whole fits with compile
time, million-row models, GPUs, the models that do not match and why, and the software
versions. The scripts and raw records are in the repository's
[`bench/`](https://github.com/ian-flores/pytensor-mojo/tree/main/bench) folder.
