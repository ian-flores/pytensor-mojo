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

**NVIDIA L4, 32-bit.** Time per evaluation.

| Model | Rows | GPU | 1 CPU thread | 4 CPU threads, per evaluation |
|---|---:|---:|---:|---:|
| Hierarchical linear regression | 10,000 | 92 µs | 37 µs | 22 µs |
| Hierarchical linear regression | 20,000 | 97 µs | 68 µs | 24 µs |
| Hierarchical linear regression | 50,000 | 134 µs | 153 µs | 42 µs |
| Hierarchical linear regression | 100,000 | 194 µs | 297 µs | 83 µs |
| Hierarchical linear regression | 200,000 | 213 µs | 697 µs | 152 µs |
| Hierarchical linear regression | 500,000 | 244 µs | 2.44 ms | 656 µs |
| Hierarchical linear regression | 1,000,000 | 263 µs | 6.56 ms | 1.76 ms |
| Hierarchical linear regression | 2,000,000 | 293 µs | 14.00 ms | 3.46 ms |
| Hierarchical linear regression | 3,000,000 | 901 µs | 21.12 ms | 5.20 ms |
| Poisson GLM | 10,000 | 113 µs | 55 µs | 21 µs |
| Poisson GLM | 20,000 | 130 µs | 101 µs | 27 µs |
| Poisson GLM | 50,000 | 247 µs | 233 µs | 58 µs |
| Poisson GLM | 100,000 | 325 µs | 451 µs | 114 µs |
| Poisson GLM | 200,000 | 325 µs | 921 µs | 225 µs |
| Poisson GLM | 500,000 | 325 µs | 3.48 ms | 938 µs |
| Poisson GLM | 1,000,000 | 325 µs | 8.00 ms | 2.15 ms |
| Poisson GLM | 2,000,000 | 727 µs | 16.33 ms | 4.37 ms |
| Poisson GLM | 3,000,000 | 1.05 ms | 24.84 ms | 6.64 ms |
| Robust Student-t regression | 10,000 | 172 µs | 65 µs | 18 µs |
| Robust Student-t regression | 20,000 | 172 µs | 125 µs | 32 µs |
| Robust Student-t regression | 50,000 | 181 µs | 301 µs | 78 µs |
| Robust Student-t regression | 100,000 | 194 µs | 590 µs | 153 µs |
| Robust Student-t regression | 200,000 | 192 µs | 1.20 ms | 320 µs |
| Robust Student-t regression | 500,000 | 194 µs | 2.97 ms | 753 µs |
| Robust Student-t regression | 1,000,000 | 194 µs | 5.95 ms | 1.64 ms |
| Robust Student-t regression | 2,000,000 | 194 µs | 12.76 ms | 3.10 ms |
| Robust Student-t regression | 3,000,000 | 204 µs | 18.70 ms | 4.95 ms |
| Beta-Binomial | 10,000 | 361 µs | 174 µs | 47 µs |
| Beta-Binomial | 20,000 | 438 µs | 351 µs | 88 µs |
| Beta-Binomial | 50,000 | 941 µs | 852 µs | 219 µs |
| Beta-Binomial | 100,000 | 1.35 ms | 1.72 ms | 449 µs |
| Beta-Binomial | 200,000 | 1.77 ms | 3.26 ms | 1.02 ms |
| Beta-Binomial | 500,000 | 3.10 ms | 10.10 ms | 2.92 ms |
| Beta-Binomial | 1,000,000 | 5.85 ms | 20.46 ms | 5.91 ms |
| Beta-Binomial | 2,000,000 | 13.68 ms | 41.96 ms | 11.98 ms |
| Beta-Binomial | 3,000,000 | 20.60 ms | 63.42 ms | 18.10 ms |

CPU: Intel(R) Xeon(R) CPU @ 2.20GHz. Load average during the run: 1.0 to 2.8.

**NVIDIA L4, 64-bit.** Time per evaluation.

| Model | Rows | GPU | 1 CPU thread | 4 CPU threads, per evaluation |
|---|---:|---:|---:|---:|
| Hierarchical linear regression | 10,000 | 240 µs | 37 µs | 23 µs |
| Hierarchical linear regression | 20,000 | 274 µs | 72 µs | 25 µs |
| Hierarchical linear regression | 50,000 | 547 µs | 169 µs | 43 µs |
| Hierarchical linear regression | 100,000 | 623 µs | 302 µs | 82 µs |
| Hierarchical linear regression | 200,000 | 628 µs | 680 µs | 151 µs |
| Hierarchical linear regression | 500,000 | 642 µs | 2.42 ms | 656 µs |
| Hierarchical linear regression | 1,000,000 | 672 µs | 6.63 ms | 1.72 ms |
| Hierarchical linear regression | 2,000,000 | 926 µs | 14.21 ms | 3.59 ms |
| Hierarchical linear regression | 3,000,000 | 1.38 ms | 21.19 ms | 5.10 ms |
| Poisson GLM | 10,000 | 319 µs | 56 µs | 22 µs |
| Poisson GLM | 20,000 | 367 µs | 107 µs | 26 µs |
| Poisson GLM | 50,000 | 716 µs | 243 µs | 58 µs |
| Poisson GLM | 100,000 | 819 µs | 475 µs | 114 µs |
| Poisson GLM | 200,000 | 819 µs | 951 µs | 239 µs |
| Poisson GLM | 500,000 | 819 µs | 3.53 ms | 986 µs |
| Poisson GLM | 1,000,000 | 876 µs | 8.11 ms | 2.21 ms |
| Poisson GLM | 2,000,000 | 1.47 ms | 16.76 ms | 4.25 ms |
| Poisson GLM | 3,000,000 | 2.17 ms | 24.90 ms | 6.42 ms |
| Robust Student-t regression | 10,000 | 773 µs | 64 µs | 18 µs |
| Robust Student-t regression | 20,000 | 884 µs | 129 µs | 36 µs |
| Robust Student-t regression | 50,000 | 1.82 ms | 298 µs | 77 µs |
| Robust Student-t regression | 100,000 | 2.08 ms | 604 µs | 161 µs |
| Robust Student-t regression | 200,000 | 2.08 ms | 1.14 ms | 299 µs |
| Robust Student-t regression | 500,000 | 2.08 ms | 2.95 ms | 743 µs |
| Robust Student-t regression | 1,000,000 | 2.08 ms | 6.05 ms | 1.55 ms |
| Robust Student-t regression | 2,000,000 | 2.09 ms | 12.66 ms | 3.03 ms |
| Robust Student-t regression | 3,000,000 | 2.13 ms | 18.50 ms | 4.92 ms |
| Beta-Binomial | 10,000 | 1.22 ms | 174 µs | 44 µs |
| Beta-Binomial | 20,000 | 1.51 ms | 342 µs | 91 µs |
| Beta-Binomial | 50,000 | 3.27 ms | 826 µs | 211 µs |
| Beta-Binomial | 100,000 | 3.95 ms | 1.59 ms | 426 µs |
| Beta-Binomial | 200,000 | 4.44 ms | 3.34 ms | 1.04 ms |
| Beta-Binomial | 500,000 | 6.12 ms | 9.80 ms | 2.85 ms |
| Beta-Binomial | 1,000,000 | 9.89 ms | 20.73 ms | 5.37 ms |
| Beta-Binomial | 2,000,000 | 18.94 ms | 43.38 ms | 11.95 ms |
| Beta-Binomial | 3,000,000 | 28.02 ms | 65.67 ms | 26.85 ms |

CPU: Intel(R) Xeon(R) CPU @ 2.20GHz. Load average during the run: 1.2 to 2.3.
