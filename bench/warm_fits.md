# Where the time goes in two warm fits

The older Eight Schools and Gaussian process results in [#67](https://github.com/ian-flores/pytensor-mojo/issues/67)
predate changes to trace collection and Cholesky. This check separates the NUTS
driver from everything else between a compiled model and an ArviZ trace.

On Eight Schools the median time outside the Mojo driver was **80 ms**,
compared with **22 ms** in the driver. The remaining time includes process
startup, data transfer, JSON, the extra unconstrained array built by the
benchmark helper, and posterior conversion. These measurements cannot say
how much each part costs. For the GP the corresponding medians were **67 ms**
and **8.35 s**. Optimizing trace conversion has much more room to help the
small model. The GP needs a kernel or sampler profile.

## Shared Linux host, diagnostic only

[Per-fit records](warm_fits_linux.jsonl) from revision `51f3c5e` plus the
runner in this directory. The machine was a shared AMD EPYC 9V74 VM with
concurrent work. Keep these results separate from idle-machine tables.
Python 3.12.16, Mojo 1.2.0, PyMC 6.5.1, PyTensor 3.4.1, NumPy 2.5.5,
nutpie 0.16.11 with Numba 0.67.0, arviz-stats 1.4.0. The environment was
assembled from wheels. The following command reproduces the protocol with
the repository lockfile.

```bash
pixi run --locked build-sampler
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  pixi run --locked python bench/warm_fits.py --out .cache/warm.jsonl
```

| Model | Backend | Wall seconds, median [min, max] | Lowest bulk ESS | Highest R-hat | Divergences |
|---|---|---:|---:|---:|---:|
| Eight Schools | Mojo | 0.102 [0.088, 0.182] | 1743 | 1.0049 | 0 |
| Eight Schools | nutpie | 0.202 [0.163, 0.468] | 1758 | 1.0031 | 0 |
| GP marginal | Mojo | 8.437 [6.439, 9.194] | 1194 | 1.0053 | 0 |
| GP marginal | nutpie | 8.549 [7.492, 11.952] | 1389 | 1.0034 | 0 |

Both log densities and gradients passed 20 comparisons per model with PyMC
at relative tolerance 1e-10. All ten pairs passed the project's mean and
standard deviation checks for the free parameters. Seeds 100 through 104
alternate which backend goes first. Each call runs four chains on four
cores, with 1,000 warmup and 1,000 retained draws per chain. The first call
after compilation counts. The timer stops before the summary and comparison.

Eight Schools uses the non-centered reference model and target acceptance
0.95. The GP uses the 100 observations and priors from cells 6 and 7 of
[GP-Marginal](https://github.com/pymc-devs/pymc-examples/blob/ab4b347e91b648c84d4dd763625e0bb54ac4cdd5/examples/gaussian_processes/GP-Marginal.ipynb)
with target acceptance 0.8. The notebook itself runs one chain with different
draw counts. Each backend uses its native initialization. These timings
cannot be substituted for a notebook run or a cold fit.
