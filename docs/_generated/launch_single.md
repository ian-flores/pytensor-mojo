| Model | Sampler | Runs | Cold compile (s) | Min. bulk ESS/s | 4,000 draws (s) | Divergences |
|---|---|---:|---:|---:|---:|---:|
| Eight schools | pytensor-mojo | 3 | 2.971 | 1,630 | 1.066 (1.056–1.953) | 1 |
| Eight schools | nutpie | 3 | 4.170 | 25,380 | 0.073 (0.069–0.102) | 5 |
| Poisson regression, 10,000 rows | pytensor-mojo | 3 | 4.511 | 1,842 | 2.688 (2.358–10.090) | 0 |
| Poisson regression, 10,000 rows | nutpie | 3 | 9.999 | 1,474 | 3.446 (2.553–4.256) | 0 |
| Varying-intercept regression, 10,000 rows, 20 groups | pytensor-mojo | 3 | 4.392 | 2,591 | 2.804 (2.509–3.420) | 0 |
| Varying-intercept regression, 10,000 rows, 20 groups | nutpie | 3 | 10.607 | 1,086 | 6.025 (5.579–6.497) | 0 |
| Media mix model, 5 regions, 104 weeks, 4 channels | pytensor-mojo | 3 | 12.951 | 14 | 32.363 (16.743–41.350) | 25 |
| Media mix model, 5 regions, 104 weeks, 4 channels | nutpie | 3 | 54.200 | 8.4 | 53.536 (42.735–89.533) | 28 |

Apple M1 Pro (Darwin). One-minute load average ranged from 37.0 to 105.3.
