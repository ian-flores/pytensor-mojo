| Model | Sampler | Total time | Min. ESS | ESS per second | Max. R-hat | Max. MCSE/SD | Divergences | Runs | Time range | vs nutpie |
|---|---|---|---|---|---|---|---|---|---|---|
| Poisson regression, 1,000,000 rows | pytensor-mojo | 11 min 33 s | 46,217 | 67 | 1.000 | 0.005 | 0 | 2 | 11 min 25 s–11 min 41 s | 1.8x faster |
| | nutpie | 20 min 20 s | 47,348 | 39 | 1.000 | 0.005 | 0 | 1 | — | |
| Varying-intercept regression, 1,000,000 rows, 200 groups | pytensor-mojo | 14 min 55 s | 51,150 | 57 | 1.001 | 0.004 | 0 | 2 | 14 min 0 s–15 min 49 s | 1.3x faster |
| | nutpie | 19 min 3 s | 52,305 | 46 | 1.001 | 0.004 | 0 | 1 | — | |
| Media mix model, 50 regions, 156 weeks, 6 channels | pytensor-mojo | 9 min 53 s | 4,643 | 7.8 | 1.001 | 0.015 | 0 | 1 | — | 2.1x faster |
| | nutpie | 20 min 28 s | 4,650 | 3.8 | 1.001 | 0.015 | 0 | 1 | — | |

Poisson regression, 1,000,000 rows: the two samplers' posterior means differ by at most 0.01 posterior standard deviations.

Varying-intercept regression, 1,000,000 rows, 200 groups: the two samplers' posterior means differ by at most 0.02 posterior standard deviations.

Media mix model, 50 regions, 156 weeks, 6 channels: the two samplers' posterior means differ by at most 0.02 posterior standard deviations.
