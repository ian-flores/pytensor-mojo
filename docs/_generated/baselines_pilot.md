| Model | Sampler | Runs | Compile (s) | Sampling (s) | Total (s) | Min. bulk ESS | Min. tail ESS | Bulk ESS/s | Max. R-hat | Divergences | Agrees with pytensor-mojo |
|---|---|---|---|---|---|---|---|---|---|---|---|
| eight_schools | pytensor-mojo | 1 | 28.3 | 0.09 | 69.2 | 18,789 | 15,077 | 214,327 | 1.000 | 20 | (reference) |
|  | nutpie (numba) | 1 | 24.7 | 1.07 | 45.8 | 19,368 | 15,972 | 18,075 | 1.000 | 26 | yes |
|  | nutpie (JAX) | 1 | 6.38 | 47.5 | 64.8 | 20,961 | 16,387 | 442 | 1.000 | 45 | yes |
|  | PyMC | 1 | 7.43 | 45.9 | 61.0 | 20,588 | 15,967 | 448 | 1.000 | 45 | yes |
|  | NumPyro | 1 | 22.1 | 9.77 | 44.6 | 19,845 | 15,676 | 2,031 | 1.000 | 3 | yes |
|  | Stan (CmdStan) | 1 | 21.7 | 0.20 | 30.0 | 23,645 | 18,466 | 118,818 | 1.000 | 5 | yes |

Settings (chains, tune, draws): (4, 1000, 10000). Machines: Apple M1 Pro. Cells: median (min..max) over runs.
