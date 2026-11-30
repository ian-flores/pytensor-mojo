| notebook | status | calls (A/B/C) | tier | missing ops | logp match | posterior match | published (adv.) | plain run s | pymc s / ESS/s | mojo s / ESS/s | nutpie s / ESS/s | numpyro s / ESS/s | blackjax s / ESS/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GLM-poisson-regression | error (TypeError) | 1 (1/0/0) | A / X | - | 1/1 | 1/1 (nutpie 0/1) | PyMC 0/2, Mojo 0/2 | 8.57 (error) | 1.93 / 269 | 0.59 / 975 | 0.91 / 672 | 3.45 / 228 | err (1) |
| GLM-robust | ok | 2 (2/0/0) | A | - | 2/2 | 2/2 (nutpie 2/2) | - | 8.51 | 1.57 / 3170 | 0.07 / 52681 | 0.13 / 21343 | 3.07 / 1124 | err (1) |
| GLM-truncated-censored-regression | ok | 4 (2/2/0) | B | `Erfcx` | 2/2 | 2/2 (nutpie 4/4) | - | 11.2 | 2.84 / 15469 | 0.03 / 372197 | 0.58 / 99246 | 7.60 / 2261 | err (1) |
| hierarchical_partial_pooling | ok | 1 (1/0/0) | A | - | 1/1 | 1/1 (nutpie 0/1) | - | 6.94 | 1.52 / 691 | 0.07 / 12588 | 0.14 / 707 | 2.02 / 363 | err (1) |
| BEST | ok | 1 (1/0/0) | A | - | 1/1 | 1/1 (nutpie 1/1) | PyMC 1/1, Mojo 1/1 | 6.67 | 0.41 / 7550 | 0.03 / 103149 | 0.06 / 35368 | 1.26 / 2380 | err (1) |
| weibull_aft | ok | 3 (3/0/0) | A | - | 3/3 | 3/3 (nutpie 3/3) | - | 13.8 | 2.62 / 5260 | 0.63 / 21288 | 1.06 / 11381 | 5.04 / 1845 | err (1) |
| GP-Marginal | error (KeyError) | 1 (1/0/0) | A / X | - | 1/1 | 1/1 (nutpie 1/1) | - | 17.9 (error) | 2.88 / 65 | 5.29 / 41 | 1.82 / 99 | 6.52 / 44 | err (1) |
| AR | ok | 3 (3/0/0) | A | - | 3/3 | 3/3 (nutpie 3/3) | - | 8.12 | 1.71 / 6759 | 0.17 / 41882 | 0.20 / 39837 | 2.95 / 2706 | err (1) |
| bart_introduction | ok | 3 (0/0/3) | C | - | 0/0 | 0/0 | - | 84.3 | 61.0 / 32 | - | - | - | - |
| 12-Multilevel_Models | error (TypeError) | 20 (20/0/0) | A / X | - | 20/20 | 19/20 (nutpie 19/20) | - | 19.6 (error) | 11.7 / 7526 | 0.54 / 154182 | 2.05 / 43249 | 42.2 / 1891 | err (1) |
| multilevel_modeling | error (AttributeError) | 0 (0/0/0) | X | - | 0/0 | 0/0 | - | 4.28 (error) | - | - | - | - | - |
