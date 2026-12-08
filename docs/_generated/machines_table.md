| Model | Apple M1 Pro (macOS, 10 cores) | Intel Xeon 8581C (Linux x86-64, 16 cores), BLAS on one thread | Intel Xeon 8581C, BLAS threads at their default | Arm Neoverse-V2 (Linux ARM64, 16 cores) |
|---|---:|---:|---:|---:|
| Hierarchical linear regression, N=10k, G=20, K=5 | 1.61 s &rarr; 0.29 s<br>**5.5x faster** | 0.78 s &rarr; 0.22 s<br>**3.6x faster** | 1.54 s &rarr; 0.21 s<br>**7.3x faster** | 1.89 s &rarr; 0.48 s<br>**3.9x faster** |
| Poisson GLM, log link, N=10k, K=5 | 1.06 s &rarr; 0.33 s<br>**3.2x faster** | 0.72 s &rarr; 0.21 s<br>**3.5x faster** | 1.73 s &rarr; 0.31 s<br>**5.6x faster** | 1.57 s &rarr; 0.48 s<br>**3.2x faster** |
| Robust StudentT regression, N=5000, nu free | 0.64 s &rarr; 0.26 s<br>**2.4x faster** | 0.74 s &rarr; 0.20 s<br>**3.6x faster** | 1.93 s &rarr; 0.32 s<br>**6.1x faster** | 0.71 s &rarr; 0.45 s<br>**1.6x faster** |
| Hierarchical Beta-Binomial, G=200 | 0.21 s &rarr; 0.100 s<br>**2.1x faster** | 0.32 s &rarr; 0.088 s<br>**3.6x faster** | 0.32 s &rarr; 0.091 s<br>**3.5x faster** | 0.29 s &rarr; 0.15 s<br>**2.0x faster** |
| Eight schools, non-centered | 0.015 s &rarr; 0.018 s<br>1.2x slower | 0.058 s &rarr; 0.065 s<br>1.1x slower | 0.069 s &rarr; 0.062 s<br>**1.1x faster** | 0.045 s &rarr; 0.060 s<br>1.3x slower |
