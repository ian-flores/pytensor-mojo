# Glossary

Terms this site uses, in plain words.

**ArviZ.** The Python library PyMC uses to store and summarize samples. Many old gallery
notebooks call ArviZ functions that no longer exist, which is why they no longer run.

**C ABI.** A way for programs written in different languages to call each other's functions.
pytensor-mojo exports the compiled model through one, so a sampler in Rust can call code
written in Mojo without going through Python.

**Divergence.** A warning from NUTS that it could not follow the posterior's shape at some
point. A few are common; thousands mean the samples cannot be trusted.

**ESS (effective sample size).** How many independent draws a set of correlated samples is
worth. Higher is better; "ESS per second" is the usual measure of sampler speed.

**Gradient.** How fast the log-probability changes as each parameter changes. NUTS needs it at
every step; PyTensor derives it automatically from the model.

**logp (log-probability).** The function NUTS evaluates over and over: how plausible a set of
parameter values is, given the model and the data, on a log scale. pytensor-mojo compiles
this function and its gradient.

**MCSE (Monte Carlo standard error).** The uncertainty in a posterior mean that comes from
using a finite number of samples. Two runs agree when their means differ by a few MCSEs at
most; this site uses 4.5.

**Mojo.** A programming language from Modular with Python-like syntax that compiles to fast
native code, including SIMD.

**NUTS (No-U-Turn Sampler).** The algorithm PyMC uses by default to draw posterior samples.

**nutpie.** A fast NUTS sampler for PyMC. Its core is a Rust library, nuts-rs; pytensor-mojo
uses the same core, so speed comparisons with nutpie isolate the cost of the model function.

**nuts-rs.** The Rust NUTS implementation inside nutpie, and inside pytensor-mojo's
`mojo-nuts` sampler.

**posteriordb.** A public collection of Stan models with reference posteriors computed by
long Stan runs. Used here as an outside check that the posterior is right.

**PyTensor.** The library under PyMC that turns a model into a computation graph and
optimizes it. pytensor-mojo takes that optimized graph and writes Mojo code from it.

**R-hat.** A convergence check that compares several chains. Values near 1.00 mean the chains
agree; above about 1.01 they may not have converged.

**rtol 1e-10.** Relative tolerance: two numbers agree when they differ by less than one part in
ten billion, about 10 significant digits.

**SIMD.** Processing several numbers with one CPU instruction. The generated loops handle 8
float64 values per iteration. Most of the speed-up on large models comes from it.

**Tiers (gallery census).** How a gallery notebook was classified:
**A**, every model compiles; **B**, some model needs an operation not supported yet;
**C**, the notebook uses a sampler other than NUTS; **X**, the notebook no longer runs on
current PyMC at all.

**Unconverged.** A gallery call where no sampler, PyMC included, gets chains that agree (every
R-hat at or above 1.05). Such calls are not counted as passes or failures, because there is
no trustworthy answer to compare with.
