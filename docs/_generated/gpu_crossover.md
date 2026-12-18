| Model | Apple M1 Pro, 32-bit: vs 1 CPU thread | vs 4 CPU threads | NVIDIA L4, 32-bit: vs 1 CPU thread | vs 4 CPU threads | NVIDIA L4, 64-bit: vs 1 CPU thread | vs 4 CPU threads |
|---|---:|---:|---:|---:|---:|---:|
| Hierarchical linear regression | about 490,000 | not up to 3,000,000 | about 39,000 | about 250,000 | about 190,000 | about 490,000 |
| Poisson GLM | about 180,000 | about 590,000 | about 55,000 | about 250,000 | about 170,000 | about 440,000 |
| Robust Student-t regression | about 180,000 | about 700,000 | about 28,000 | about 120,000 | about 360,000 | about 1,400,000 |
| Beta-Binomial | about 1,600,000 | not up to 3,000,000 | about 61,000 | not up to 3,000,000 | about 280,000 | not up to 3,000,000 |

Rows (groups for the Beta-Binomial) from which one log-probability-and-gradient evaluation is faster on the GPU than on the CPU and stays faster, interpolated between the measured sizes (10,000 to 3,000,000). Time per evaluation is the fastest of 5 repeats, copies to and from the GPU included. "4 CPU threads" is the time per evaluation with four threads evaluating at once, which is what four NUTS chains get; the four chains share the one GPU.
