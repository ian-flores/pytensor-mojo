# PyMC example gallery

!!! summary "In short"
    We ran all 151 notebooks of the PyMC example gallery on one laptop.
    92 no longer run on current PyMC (old PyMC3, Theano or ArviZ code). Of the rest,
    41 have models that pytensor-mojo compiles in full. Across their 199 sampler calls,
    **184 give the same posterior as PyMC**. The other 15 are explained
    [below](#does-it-give-the-same-answers-as-pymc): models no sampler handles reliably
    (three of them borderline fails) and one time-out. `survival_analysis`, where nutpie's sampler fails, passes since the
    mass-matrix guard (#29). Speed across the whole gallery has not been timed on a
    quiet machine yet (the next phase); a first 10-notebook pilot measured a median 3.5x
    over nutpie. Terms: [glossary](../glossary.md).

## What we did

The [PyMC example gallery](https://www.pymc.io/projects/examples/en/latest/gallery.html) is
PyMC's own collection of worked examples: 151 Jupyter notebooks covering regression,
hierarchical models, Gaussian processes, time series, mixtures and more. They are a fair
sample of how people really use PyMC, so we use them as a test set.

We ran every notebook as written, on one Apple M1 Pro, with a harness that intercepts each
call to `pm.sample`. For each call it compiles the model with pytensor-mojo, checks the
compiled function against PyMC, then samples the model three ways: with PyMC's own sampler
(the reference), with nutpie, and with pytensor-mojo. The notebook then carries on with PyMC's
result, so it runs as its authors intended.

This page has the results first and the method at the end. Timing every notebook is the
next step.

## Does it give the same answers as PyMC?

--8<-- "gallery_correctness_summary.md"

How to read this:

- **pass**: same posterior as PyMC. Every parameter's mean and standard deviation agree within
  Monte Carlo error, and the chains converged about as well as PyMC's and nutpie's did;
- **pass (nutpie)**: agrees with nutpie but not with PyMC, where nutpie also disagrees with
  PyMC (so PyMC's run is the odd one out), or where PyMC's own run crashed;
- **unconverged**: no sampler, PyMC included, gets chains that agree. There is no reliable
  answer to compare with, so these are not judged;
- **fail**: does not match. **fail (nutpie too)**: does not match, and nutpie fails the same
  way, which points at the sampler both share rather than at the compiled model;
- **not-reached**: the notebook ran out of time before our sampler's turn.

Why the three failures fail:

- **conditional_autoregressive_priors, call 2: chance.** Its convergence score (R-hat) came out
  at 1.053, just over the line. Re-run with a different random seed, it passes (1.009), as do
  the notebook's other two calls.
- **empirical-approx-overview, call 0: no sampler can do this one reliably.** The posterior
  has two separate peaks, far apart. Every sampler only occasionally jumps between them, so
  whether a run passes is luck. Over 8 runs of 40,000 draws each, pytensor-mojo jumped a median
  of 10 times per run and nutpie 9, and both estimated the size of the smaller peak about
  equally well.
- **putting_workflow, call 2: every sampler breaks.** PyMC, nutpie and pytensor-mojo all report
  1,000 to 2,000 divergences, a sign the results cannot be trusted. pytensor-mojo's answer agrees
  with PyMC's; it counts as a fail only because nutpie's convergence score happened to look
  better.

**survival_analysis, call 0: fixed by the mass-matrix guard.** This call used to fail: the
sampler pytensor-mojo shares with nutpie (nuts-rs) estimates the mass matrix from the
variance of the gradients, and on this model's flat exponential tails (vague
`Gamma(0.01, 0.01)` hazards with no events) that estimate blows up, so the chains froze in
different places (R-hat 5.5 for pytensor-mojo, 13.2 for nutpie). pytensor-mojo now detects
the blow-up and falls back to the draw variance, as PyMC does: R-hat 1.007 and bulk ESS 731
(PyMC 1.007 and 774), and the call passes
([#29](https://github.com/ian-flores/pytensor-mojo/issues/29)). nutpie still fails it. The
guard also fires on putting_workflow call 2, which stays a fail (R-hat 1.736 against 1.744
before). On every other call it leaves the draws exactly as they were.

Every call that did not pass outright:

--8<-- "gallery_correctness_calls.md"

Results per notebook:

--8<-- "gallery_correctness_notebooks.md"

## Which notebooks run?

--8<-- "gallery_census_summary.md"

Most of the gallery (92 notebooks, tier **X**) no longer runs on current PyMC at all: the
notebooks still use PyMC3 or Theano, or ArviZ functions that have since been removed. That is
a problem in the gallery, not in pytensor-mojo; those notebooks fail the same way with plain
`pm.sample`. Of the rest:

- **tier A** (41): every sampler call compiles with pytensor-mojo;
- **tier B** (5): some call needs an operation pytensor-mojo does not have yet (listed below);
- **tier C** (12): some call does not use NUTS (discrete variables, BART, explicit step
  methods), which pytensor-mojo does not replace.

These counts come from the census run of 1 Dec 2026. Some tier-B gaps have been closed since:
the [Phase 2 results](#does-it-give-the-same-answers-as-pymc) above are newer.

### Missing operations

Notebooks needing each op, and notebooks that the op alone would move to tier A.

--8<-- "gallery_census_ranking.md"

### Per notebook

The columns are:

- **calls A/B/C**: the sampler calls the run reached, by tier;
- **logp match**: tier-A calls whose logp and gradient match PyMC;
- **plain s**: wall time of the plain run;
- **PyMC / nutpie / NumPyro s**: the summed wall time of each baseline over the notebook's
  calls, compile included;
- **Phase 3 h**: the projection above. A `+` marks a lower bound, for a timed-out notebook.

--8<-- "gallery_census_notebooks.md"

!!! note
    The **logp match** column is from the census of 1 Dec 2026. GLM-discrete-choice_models
    shows 1/4 there because of a gradient bug fixed the next day; it now matches in all 4
    calls (see the Phase 2 results above).

--8<-- "gallery_census_notebooks.md"

## Method

### The census

<div class="ds-conditions" markdown>
`bench/gallery/harness.py --census` runs each notebook headless with nbclient, one at a time,
under a 20-minute wall-clock budget. A setup cell patches `pm.sample` in the kernel. For each
sampler call it:

1. classifies the call. **C** when PyMC would not use NUTS for every variable (an explicit
   non-NUTS step, discrete variables, BART), **B** when `missing_ops` is not empty or the
   codegen fails, otherwise **A**;
2. for tier A, compiles the model with `ndcodegen` and checks logp and gradient against
   PyMC at **rtol 1e-10** on 20 points. Our backend is not sampled in the census;
3. re-runs the call on PyMC default NUTS, nutpie (numba) and NumPyro with the notebook's
   settings, and hands back the trace of the sampler the notebook asked for.

Each notebook is then run again without interception (the *plain run*), which gives its
baseline wall time and tells an upstream break from a harness problem.

The harness needs the `gallery` pixi environment (`pixi run -e gallery ...`), which solves
only on macOS on Apple Silicon: some of the notebooks' pinned packages, such as
`ripser==0.6.15`, have no Linux ARM64 build. The census and the correctness run have
therefore only been done on a Mac; the backend itself runs on Linux.

A notebook that does not finish gets a failure class:

- **X-upstream**: the plain run fails as well, with an API or version error, or the notebook
  still imports PyMC3 or Theano;
- **missing-dependency**: a package or display tool is missing;
- **data-unavailable**: a data or input file cannot be read or downloaded;
- **timeout**: the 20-minute budget ran out;
- **harness-bug**: the plain run passes, or the harness itself failed.

The tier of an X-upstream notebook is **X**. For the other failures, the tier is the one of
the calls the run reached, or **?** when the run reached none.
</div>

The times were measured while other test suites ran on the same machine. They are for
budgeting the later phases only, not for comparing samplers.

The census times were measured while other test suites ran on the same machine. They are for
budgeting the later phases only, not for comparing samplers.

The Phase 3 projection assumes 5 backends, 5 reps, and two settings (the notebook's own and
the normalized 4 x 1000 + 1000), with the notebook run once. Mojo is taken to cost the same
as nutpie and BlackJAX the same as NumPyro, because neither was timed here. The normalized
run is scaled from the measured one by total draws.

### The correctness run

`harness.py --correctness` sampled every tier-A call again on three samplers:

- PyMC's default NUTS, the reference;
- nutpie, which uses the same nuts-rs sampler as pytensor-mojo;
- `pytensor_mojo.sample`, with 4 chains, PyMC's initial point plus jitter, and the notebook's
  own tune, draws and target_accept.

A call passes when all of these hold:

- logp and its gradient match PyMC at rtol 1e-10;
- every posterior mean is within 4.5 combined MCSE of PyMC's;
- every posterior sd is within 4.5 combined MCSE(sd) of PyMC's;
- our max R-hat is below 1.01, or at most 0.02 above the worse of PyMC's and nutpie's. A
  fixed 1.01 cut measures the model rather than the backend: in this run it would have
  failed 9% of PyMC's own calls and 18% of nutpie's. Across the 192 calls that both nutpie and
  we sampled, our median min-ESS is 0.99 x nutpie's and our R-hat is higher in half of them;
- our divergences are no more than twice the larger baseline's count plus 10.

**pass (nutpie)** marks a call that fails against PyMC but passes against nutpie, while
nutpie itself disagrees with PyMC. In those cases PyMC's run is the outlier. It also marks a
call whose PyMC run errored, judged against nutpie alone.

**unconverged** marks a call where every baseline has R-hat of 1.05 or more. No run is a
trustworthy reference there, so the call is not judged.

**fail (nutpie too)** marks a fail where nutpie fails against PyMC as well. nutpie runs the
same nuts-rs sampler as ours, so these point at the sampler rather than the generated code.

This is one run on a shared machine: it checks correctness, not speed.

### Data

Data files served by the harness's data shim: from the pinned checkout, or downloaded once
into the content-addressed cache. Files are kept in the git-ignored `.cache/` and are not
redistributed.

--8<-- "gallery_census_data.md"
