| Model | GPU | Path | Size | Largest \|z\| (limit) | Largest mean difference | Largest sd difference | R-hat, GPU / CPU | Smallest ESS, GPU / CPU | Divergences, GPU / CPU | Agree |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Hierarchical linear regression | Apple M1 Pro, 32-bit | large data | 10,000 | 2.7 (4.6) | 0.027 sd | 4.1% | 1.002 / 1.003 | 14,884 / 15,317 | 0 / 0 | yes |
| Poisson GLM | Apple M1 Pro, 32-bit | large data | 10,000 | 1.7 (4.3) | 0.024 sd | 2.2% | 1.001 / 1.000 | 9,675 / 9,606 | 0 / 0 | yes |
| Robust Student-t regression | Apple M1 Pro, 32-bit | large data | 5,000 | 1.8 (4.3) | 0.024 sd | 1.7% | 1.001 / 1.001 | 5,294 / 5,448 | 0 / 0 | yes |
| Beta-Binomial | Apple M1 Pro, 32-bit | large data | 4,096 | 3.5 (5.6) | 0.047 sd | 7.7% | 1.004 / 1.004 | 4,757 / 4,578 | 0 / 0 | yes |
| Eight schools | Apple M1 Pro, 32-bit | many chains | 8 | 1.6 (4.4) | 0.018 sd | 2.2% | 1.010 / 1.001 | 78,968 / 3,549 | 205 / 3 | yes |

Size: rows, or groups for the Beta-Binomial. z is the difference of the two posterior means divided by their combined Monte Carlo standard error, per coordinate; the limit is the Bonferroni bound for 1 false alarm in 10,000 checks over all coordinates. The mean difference is in CPU posterior standard deviations. "Agree": every |z| under the limit and every sd within 20%. Many-chain divergences (`n_divergent`): transitions that left the support or had an energy error that was not finite or above 1,000. Runs: Apple M1 Pro, 32-bit: 4 chains, 1,000 warmup + 2,000 draws; Apple M1 Pro, 32-bit: GPU 1,024 chains x 200 draws, CPU 4 x 2,000.
