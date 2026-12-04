| Model | Parameters | nutpie | pytensor-mojo | pytensor-mojo is |
|---|---:|---:|---:|---:|
| Hierarchical linear regression, N=10k, G=20, K=5 | 28 | 1.611 s | 0.294 s | **5.5x faster** |
| Poisson GLM, log link, N=10k, K=5 | 6 | 1.058 s | 0.330 s | **3.2x faster** |
| Robust StudentT regression, N=5000, nu free | 6 | 0.636 s | 0.260 s | **2.4x faster** |
| Hierarchical Beta-Binomial, G=200 | 202 | 0.213 s | 0.1000 s | **2.1x faster** |
| Eight schools, non-centered | 10 | 0.0148 s | 0.0176 s | 1.2x slower |
