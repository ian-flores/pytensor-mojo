**Apple M1 Pro, 32-bit.** Time per evaluation.

| Model | Rows | GPU | 1 CPU thread | 4 CPU threads, per evaluation |
|---|---:|---:|---:|---:|
| Hierarchical linear regression | 10,000 | 647 µs | 24 µs | 12 µs |
| Hierarchical linear regression | 20,000 | 634 µs | 45 µs | 14 µs |
| Hierarchical linear regression | 50,000 | 718 µs | 119 µs | 32 µs |
| Hierarchical linear regression | 100,000 | 784 µs | 244 µs | 64 µs |
| Hierarchical linear regression | 200,000 | 855 µs | 506 µs | 164 µs |
| Hierarchical linear regression | 500,000 | 1.23 ms | 1.25 ms | 459 µs |
| Hierarchical linear regression | 1,000,000 | 1.51 ms | 2.63 ms | 1.04 ms |
| Hierarchical linear regression | 2,000,000 | 2.67 ms | 5.19 ms | 2.19 ms |
| Hierarchical linear regression | 3,000,000 | 3.89 ms | 7.89 ms | 3.33 ms |
| Poisson GLM | 10,000 | 549 µs | 42 µs | 12 µs |
| Poisson GLM | 20,000 | 570 µs | 79 µs | 21 µs |
| Poisson GLM | 50,000 | 683 µs | 200 µs | 51 µs |
| Poisson GLM | 100,000 | 829 µs | 404 µs | 110 µs |
| Poisson GLM | 200,000 | 730 µs | 836 µs | 257 µs |
| Poisson GLM | 500,000 | 916 µs | 2.08 ms | 793 µs |
| Poisson GLM | 1,000,000 | 1.04 ms | 4.17 ms | 1.67 ms |
| Poisson GLM | 2,000,000 | 1.71 ms | 10.07 ms | 3.86 ms |
| Poisson GLM | 3,000,000 | 1.64 ms | 15.91 ms | 6.76 ms |
| Robust Student-t regression | 10,000 | 793 µs | 57 µs | 22 µs |
| Robust Student-t regression | 20,000 | 869 µs | 134 µs | 38 µs |
| Robust Student-t regression | 50,000 | 1.14 ms | 311 µs | 116 µs |
| Robust Student-t regression | 100,000 | 1.12 ms | 599 µs | 159 µs |
| Robust Student-t regression | 200,000 | 1.08 ms | 1.24 ms | 323 µs |
| Robust Student-t regression | 500,000 | 1.13 ms | 2.60 ms | 809 µs |
| Robust Student-t regression | 1,000,000 | 1.05 ms | 5.10 ms | 1.48 ms |
| Robust Student-t regression | 2,000,000 | 1.32 ms | 10.84 ms | 3.35 ms |
| Robust Student-t regression | 3,000,000 | 1.45 ms | 17.56 ms | 4.59 ms |
| Beta-Binomial | 10,000 | 1.92 ms | 163 µs | 50 µs |
| Beta-Binomial | 20,000 | 2.24 ms | 304 µs | 102 µs |
| Beta-Binomial | 50,000 | 4.01 ms | 805 µs | 299 µs |
| Beta-Binomial | 100,000 | 6.58 ms | 3.05 ms | 859 µs |
| Beta-Binomial | 200,000 | 8.62 ms | 4.74 ms | 2.27 ms |
| Beta-Binomial | 500,000 | 20.60 ms | 13.27 ms | 6.33 ms |
| Beta-Binomial | 1,000,000 | 34.51 ms | 29.08 ms | 15.86 ms |
| Beta-Binomial | 2,000,000 | 60.08 ms | 65.55 ms | 15.76 ms |
| Beta-Binomial | 3,000,000 | 93.51 ms | 110.06 ms | 69.46 ms |

CPU: Apple M1 Pro. Load average during the run: 11.2 to 57.8. No other GPU work; unrelated CPU jobs ran at times; load average 14.41 at the start of this step.
