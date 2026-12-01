# PyMC gallery census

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
