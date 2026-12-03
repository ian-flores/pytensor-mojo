# Results

What has been measured so far, in plain words. Each section links to the pages with the
method and the full tables. All of it was run on one Apple M1 Pro laptop.

## Does it give the same answers as PyMC?

Yes, on every model it can compile. This is checked in two ways.

**The function itself.** For every model below, the compiled log-probability and its
gradient are compared with PyMC's own at 20 points. They agree to 10 significant digits
(two Gaussian-process models with nearly singular covariance matrices are held to 6 to 8
digits instead, and the reason is documented).

**The posterior.** Agreeing at 20 points does not prove the sampler ends up in the same
place, so each model is also sampled and its posterior compared with PyMC's:

| Test set | Models | Same posterior as the reference | Details |
|---|---:|---:|---|
| PyMC example gallery: every sampler call in the notebooks that run | 199 calls | 183 | [Gallery](benchmarks/gallery-census.md#does-it-give-the-same-answers-as-pymc) |
| posteriordb: Stan models with published reference posteriors | 28 | 25 | [posteriordb](benchmarks/posteriordb.md) |

"Same posterior" means every parameter's posterior mean and standard deviation agree within
Monte Carlo error (4.5 standard errors), and the chains have converged.

**The 16 gallery calls that do not count as a match:**

- 11 are models that **no sampler converges on**, PyMC included, so there is no trustworthy
  answer to compare with;
- 3 are borderline: one passes when re-run with another random seed, one is a two-peaked
  posterior that no sampler moves between reliably, and in one every sampler reports
  thousands of divergences;
- 1 (`survival_analysis`) is a **real problem** with the default settings: the sampler we
  share with nutpie fails to tune itself on this model while PyMC's own sampler succeeds.
  nutpie fails the same way. The cause is the default mass-matrix estimate; with
  `mass_matrix="draw"` our sampler converges and matches PyMC (#29);
- 1 notebook ran out of time before our sampler's turn.

**The 3 posteriordb models that do not count as a match:** two (eight schools, centered,
and a two-component mixture) agree with the reference means, but our chains do not pass the
convergence check; both are known to be hard to sample. The third, an ODE model, uses a
simpler integrator than Stan's, so it cannot match Stan's reference exactly; nutpie misses it
by as much.

## How fast is it?

It depends on how much work one evaluation of the model takes.

**Models with a lot of data are 2x to 5.5x faster than nutpie.** Same sampler core and
settings on both sides, 4 chains, median of 5 runs:

--8<-- "results_home.md"

**Small models are about as fast as nutpie, sometimes slower.** On eight schools (10
parameters, 8 data points), one model evaluation takes about 50 ns, while the sampler's own
work per step takes about 700 ns and is identical on both sides, so there is nothing to win.

The posteriordb set is mostly small models. When it was last timed (26 Nov 2026), the median
speed was 0.91x nutpie's (range 0.21x to 2.51x). That run predates two code-generation
speedups that were measured on individual models since, so it understates the current speed.
A full re-timing on an otherwise idle machine is planned.

Details: [Sampling performance](benchmarks.md), [posteriordb](benchmarks/posteriordb.md#speed).

## How much of real-world PyMC does it cover?

The [PyMC example gallery](https://www.pymc.io/projects/examples/en/latest/gallery.html) has
151 notebooks. Run as written on a current PyMC:

| Outcome | Notebooks |
|---|---:|
| run, and every sampler call compiles with pytensor-mojo | 41 |
| run, but some model uses an operation pytensor-mojo does not have yet | 5 |
| run, but use a sampler other than NUTS (discrete variables, BART, explicit step methods), which pytensor-mojo does not replace | 12 |
| **do not run on current PyMC at all**: old PyMC3, Theano or ArviZ code | 92 |
| unclassified | 1 |

So of the 59 notebooks that still run and use a sampler, pytensor-mojo compiles every model
in 41 and some of the models in 5 more.

Details: [Gallery census](benchmarks/gallery-census.md).

## How accurate are the special functions?

Functions such as `lgamma`, `digamma` and `erf` are written in Mojo. They are tested against
40-digit reference values: in the default build the largest error measured is under 4 units in the last place of
a float64, and the common ones (`exp`, `log`, `erf`) are under 1.
Details: [Special-function accuracy](accuracy.md).
