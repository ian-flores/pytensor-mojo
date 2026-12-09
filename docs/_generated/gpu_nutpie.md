**NVIDIA L4.** Sampling time in seconds (smallest bulk ESS in brackets).

| Model | Rows | Chains x (warmup + draws) | nutpie, 1 BLAS thread | nutpie, BLAS default | pytensor-mojo, CPU | pytensor-mojo, GPU 32-bit | pytensor-mojo, GPU 64-bit |
|---|---:|---|---:|---:|---:|---:|---:|
| Hierarchical linear regression | 1,000,000 | 4 x (1,000 + 10,000) | 899 (72,319) | 1,214 (78,305) | 547 (74,551) | 80.1 (79,186) | 206 (74,551) |
| Poisson GLM | 1,000,000 | 4 x (1,000 + 10,000) | 768 (55,813) | 1,429 (54,868) | 364 (55,819) | 50.9 (59,900) | 140 (57,395) |
| Robust Student-t regression | 1,000,000 | 4 x (1,000 + 10,000) | 1,511 (25,112) | 2,521 (25,278) | 305 (25,116) | 39.2 (25,413) | 411 (25,859) |

CPU: Intel(R) Xeon(R) CPU @ 2.20GHz, 8 threads; the CPU runs use one thread per chain. Load average during the run: 1.0 to 13.1. Beta-Binomial not run: its draws (1,000,002 parameters x 40,000) would take more than 2 GB.
