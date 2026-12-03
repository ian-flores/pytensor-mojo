# PyMC example gallery

!!! summary "In short"
    We ran all 151 notebooks of the PyMC example gallery on one laptop.
    92 no longer run on current PyMC (old PyMC3, Theano or ArviZ code). Of the rest,
    41 have models that pytensor-mojo compiles in full. Across their 199 sampler calls,
    **183 give the same posterior as PyMC**. The other 16 are explained
    [below](#correctness-of-our-backend-phase-2); one of them (`survival_analysis`) is a real
    sampler problem that nutpie shares. Speed across the whole gallery has not been timed on a
    quiet machine yet (the next phase); a first 10-notebook pilot measured a median 3.5x
    over nutpie. Terms: [glossary](../glossary.md).


A census of the [PyMC example gallery](https://www.pymc.io/projects/examples/en/latest/gallery.html):
every notebook in pymc-examples at a pinned commit, plus the core notebooks hosted on the
PyMC docs site, run as written on one Apple M1 Pro. This is Phase 1 of the
[gallery benchmark plan](../plans/pymc-gallery-benchmark.md). It classifies each notebook and
measures how long it takes; it is not a benchmark.

## Method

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

## Summary

--8<-- "gallery_census_summary.md"

The Phase 3 projection assumes 5 backends, 5 reps, and two settings (the notebook's own and
the normalized 4 x 1000 + 1000), with the notebook run once. Mojo is taken to cost the same
as nutpie and BlackJAX the same as NumPyro, because neither was timed here. The normalized
run is scaled from the measured one by total draws.

## Missing ops (tier B)

Notebooks needing each op, and notebooks that the op alone would move to tier A.

--8<-- "gallery_census_ranking.md"

## Per notebook

The columns are:

- **calls A/B/C**: the sampler calls the run reached, by tier;
- **logp match**: tier-A calls whose logp and gradient match PyMC;
- **plain s**: wall time of the plain run;
- **PyMC / nutpie / NumPyro s**: the summed wall time of each baseline over the notebook's
  calls, compile included;
- **Phase 3 h**: the projection above. A `+` marks a lower bound, for a timed-out notebook.

--8<-- "gallery_census_notebooks.md"

## Data read through the cache

Data files served by the harness's data shim: from the pinned checkout, or downloaded once
into the content-addressed cache. Files are kept in the git-ignored `.cache/` and are not
redistributed.

--8<-- "gallery_census_data.md"

## Correctness of our backend (Phase 2)

Every sampler call that the census found to be tier A was sampled again, by
`harness.py --correctness`, on three samplers:

- PyMC default NUTS, the reference;
- nutpie, which uses the same nuts-rs sampler as ours;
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

--8<-- "gallery_correctness_summary.md"

What the calls that still fail come down to:

- **conditional_autoregressive_priors call 2** (R-hat 1.053): noise. Rerun with a second
  seed, all three of the notebook's calls pass (R-hat 1.009).
- **empirical-approx-overview call 0** (R-hat about 1.05 on two seeds): a two-component
  mixture whose modes are 8 sd apart. No sampler mixes on it: over 8 seeds and 4 x 10,000
  draws, ours switches mode a median 10 times per run and nutpie 9, with the same scatter in
  the left mode's weight around its true 0.2. Which run passes is luck.
- **putting_workflow call 2**: every sampler is broken here (1,000 to 2,000 divergences
  each, PyMC R-hat 1.54). Ours agrees with PyMC on means and sds (z 1.1 and 0.9); only
  nutpie's R-hat of 1.019 makes it a fail.
- **survival_analysis call 0** (fail, nutpie too): nuts-rs, which both nutpie and our
  backend use, does not adapt to this piecewise-exponential model. Every transition hits max
  tree depth and R-hat is 5.5 (13.2 for nutpie), while PyMC's own NUTS converges. This is a
  sampler issue, not a code generation one.

Calls that did not pass outright:

--8<-- "gallery_correctness_calls.md"

Per notebook:

--8<-- "gallery_correctness_notebooks.md"
