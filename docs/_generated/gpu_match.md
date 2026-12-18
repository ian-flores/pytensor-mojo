| Model | GPU | Path | Size | Chains x (warmup + draws) | Largest \|z\| (limit) | Largest mean difference | Largest sd difference | R-hat, GPU / CPU | Smallest ESS, GPU / CPU | Divergences, GPU / CPU | Seconds, GPU / CPU | Agree |
|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| Hierarchical linear regression | Apple M1 Pro, 32-bit | large data | 10,000 | 4 x (1,000 + 2,000) | 2.7 (4.6) | 0.027 sd | 4.1% | 1.002 / 1.003 | 14,884 / 15,317 | 0 / 0 | 47.7 / 0.45 | yes |
| Poisson GLM | Apple M1 Pro, 32-bit | large data | 10,000 | 4 x (1,000 + 2,000) | 1.7 (4.3) | 0.024 sd | 2.2% | 1.001 / 1.000 | 9,675 / 9,606 | 0 / 0 | 24.2 / 0.49 | yes |
| Robust Student-t regression | Apple M1 Pro, 32-bit | large data | 5,000 | 4 x (1,000 + 2,000) | 1.8 (4.3) | 0.024 sd | 1.7% | 1.001 / 1.001 | 5,294 / 5,448 | 0 / 0 | 37.1 / 0.39 | yes |
| Beta-Binomial | Apple M1 Pro, 32-bit | large data | 4,096 | 4 x (1,000 + 2,000) | 3.5 (5.6) | 0.047 sd | 7.7% | 1.004 / 1.004 | 4,757 / 4,578 | 0 / 0 | 431 / 6.32 | yes |
| Eight schools | Apple M1 Pro, 32-bit | many chains | 8 | GPU 1,024 x (300 + 200), CPU 4 x (1,000 + 2,000) | 1.6 (4.4) | 0.018 sd | 2.2% | 1.010 / 1.001 | 78,968 / 3,549 | 205 / 3 | 0.46 / 0.03 | yes |
| Hierarchical linear regression | NVIDIA L4, 32-bit | large data | 10,000 | 4 x (1,000 + 10,000) | 2.2 (4.6) | 0.010 sd | 1.9% | 1.001 / 1.000 | 76,527 / 76,372 | 0 / 0 | 28.1 / 2.46 | yes |
| Hierarchical linear regression | NVIDIA L4, 64-bit | large data | 10,000 | 4 x (1,000 + 10,000) | 1.2 (4.6) | 0.005 sd | 0.9% | 1.001 / 1.000 | 78,704 / 76,372 | 0 / 0 | 73.5 / 2.44 | yes |
| Poisson GLM | NVIDIA L4, 32-bit | large data | 10,000 | 4 x (1,000 + 10,000) | 2.1 (4.3) | 0.012 sd | 1.0% | 1.000 / 1.000 | 48,396 / 48,889 | 0 / 0 | 18.9 / 1.98 | yes |
| Poisson GLM | NVIDIA L4, 64-bit | large data | 10,000 | 4 x (1,000 + 10,000) | 0.0 (4.3) | 0.000 sd | 0.0% | 1.000 / 1.000 | 48,889 / 48,889 | 0 / 0 | 52.7 / 1.99 | yes |
| Robust Student-t regression | NVIDIA L4, 32-bit | large data | 5,000 | 4 x (1,000 + 10,000) | 1.2 (4.3) | 0.011 sd | 1.3% | 1.000 / 1.000 | 25,780 / 24,564 | 0 / 0 | 31.7 / 1.63 | yes |
| Robust Student-t regression | NVIDIA L4, 64-bit | large data | 5,000 | 4 x (1,000 + 10,000) | 0.0 (4.3) | 0.000 sd | 0.0% | 1.000 / 1.000 | 24,564 / 24,564 | 0 / 0 | 144 / 1.62 | yes |
| Beta-Binomial | NVIDIA L4, 32-bit | large data | 4,096 | 4 x (1,000 + 10,000) | 4.3 (5.6) | 0.025 sd | 2.6% | 1.001 / 1.001 | 23,468 / 22,915 | 0 / 0 | 300 / 27.0 | yes |
| Beta-Binomial | NVIDIA L4, 64-bit | large data | 4,096 | 4 x (1,000 + 10,000) | 2.5 (5.6) | 0.014 sd | 2.6% | 1.001 / 1.001 | 23,094 / 22,915 | 0 / 0 | 1,138 / 26.1 | yes |
| Eight schools | NVIDIA L4, 32-bit | many chains | 8 | GPU 1,024 x (300 + 200), CPU 4 x (1,000 + 10,000) | 2.0 (4.4) | 0.010 sd | 0.8% | 1.010 / 1.000 | 78,103 / 20,191 | 207 / 32 | 0.04 / 0.47 | yes |
| Eight schools | NVIDIA L4, 64-bit | many chains | 8 | GPU 1,024 x (300 + 200), CPU 4 x (1,000 + 10,000) | 1.8 (4.4) | 0.009 sd | 1.0% | 1.010 / 1.000 | 78,963 / 20,191 | 194 / 32 | 0.07 / 0.41 | yes |

Size: rows, or groups for the Beta-Binomial. z is the difference of the two posterior means divided by their combined Monte Carlo standard error, per coordinate; the limit is the Bonferroni bound for 1 false alarm in 10,000 checks over all coordinates. The mean difference is in CPU posterior standard deviations. "Agree": every |z| under the limit and every sd within 20%. Many-chain divergences (`n_divergent`): transitions that left the support or had an energy error that was not finite or above 1,000. Seconds: sampling time with warmup, without compilation; for many chains the two runs have different numbers of draws.
