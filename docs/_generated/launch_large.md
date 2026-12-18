| Model | Sampler | Total time | Min. ESS | ESS per second | Max. R-hat | Max. MCSE/SD | Divergences | Runs | Time range | vs nutpie |
|---|---|---|---|---|---|---|---|---|---|---|
| Poisson regression, 1,000,000 rows | pytensor-mojo | 7 min 55 s | 46,217 | 97 | 1.000 | 0.005 | 0 | 1 | — | 2.8x faster |
| | nutpie | 22 min 13 s | 47,204 | 35 | 1.000 | 0.005 | 0 | 1 | — | |
| Varying-intercept regression, 1,000,000 rows, 200 groups | pytensor-mojo | 11 min 35 s | 51,150 | 74 | 1.001 | 0.004 | 0 | 1 | — | 3.2x faster |
| | nutpie | 37 min 22 s | 52,856 | 24 | 1.001 | 0.004 | 0 | 1 | — | |
| Media mix model, 50 regions, 156 weeks, 6 channels | pytensor-mojo | 9 min 8 s | 4,242 | 7.7 | 1.001 | 0.015 | 0 | 1 | — | 2.0x faster |
| | nutpie | 18 min 28 s | 4,546 | 4.1 | 1.001 | 0.015 | 0 | 1 | — | |

Poisson regression, 1,000,000 rows: the two samplers' posterior means differ by at most 0.01 posterior standard deviations.

Varying-intercept regression, 1,000,000 rows, 200 groups: the two samplers' posterior means differ by at most 0.02 posterior standard deviations.

Media mix model, 50 regions, 156 weeks, 6 channels: the two samplers' posterior means differ by at most 0.03 posterior standard deviations.
