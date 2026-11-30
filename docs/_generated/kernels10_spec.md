| Parameter | Baseline | Before | After | Unit | Speedup |
|---|---|---:|---:|---|---:|
| logp + gradient per evaluation, Beta-Binomial G=200 (psi, lgamma) | main before Phase 10 (--before-root) | 2.63 | 2.62 | us | 1.00x |
| logp + gradient per evaluation, probit regression N=5k (erfc) | main before Phase 10 (--before-root) | 62.5 | 63.1 | us | 0.99x |
| logp + gradient per evaluation, censored normal N=5k (erfc, erfcx) | this tree, PYTENSOR_MOJO_LIBM=1 | 432 | 258 | us | 1.67x |
