| Parameter | Conditions | n | Mean | Max | Unit | Within 0.5 ulp | Max rel. error |
|---|---|---:|---:|---:|---|---:|---:|
| psi error | log-uniform [1e-300, 1e300] | 2,000,000 | 0.132 | 1.470 | ulp | 99.92% | 1.9e-16 |
| psi error | uniform (0, 12) | 4,000,000 | 0.282 | 1.888 | ulp | 89.27% | 2.5e-16 |
| psi error | near root 1.4616 (log-spaced offsets 1e-16..0.3) | 1,000,000 | 0.335 | 1.653 | ulp | 75.85% | 2.4e-16 |
| psi error | piece boundaries 1, 2, 10 | 1,002,000 | 0.363 | 1.920 | ulp | 74.48% | 2.5e-16 |
| psi error | negative, >= 1e-3 from poles | 2,000,000 | 2.955 | 1068249.372 | ulp | 51.94% | 1.2e-10 |
| erf error | uniform (-6, 6) | 4,000,000 | 0.250 | 0.812 | ulp | 98.62% | 1.4e-16 |
| erf error | uniform (-1, 1) | 2,000,000 | 0.255 | 0.800 | ulp | 94.51% | 1.4e-16 |
| erf error | tiny |x| (1e-300..1e-3), both signs | 2,000,000 | 0.259 | 0.796 | ulp | 92.74% | 1.4e-16 |
| erf error | piece boundaries 0.84375, 1.25, 2.857, 6, both signs | 2,000,000 | 0.215 | 0.795 | ulp | 96.30% | 1.1e-16 |
| erfc error | uniform (-6, 1) | 2,000,000 | 0.254 | 1.500 | ulp | 96.88% | 2.6e-16 |
| erfc error | uniform (1, 5) | 2,000,000 | 0.277 | 1.700 | ulp | 87.89% | 2.6e-16 |
| erfc error | deep tail (5, 27.3), incl. subnormal results | 3,000,000 | 0.267 | 1.307 | ulp | 90.82% | 1.0e+00 |
| erfc error | tiny |x| (1e-300..1e-3), both signs | 1,000,000 | 0.012 | 0.500 | ulp | 100.00% | 1.1e-16 |
| erfc error | piece boundaries 0.25, 0.84375, 1.25, 2.857, both signs | 2,000,000 | 0.284 | 1.642 | ulp | 87.85% | 3.0e-16 |
| erfcx error | uniform (-26.5, 1.25) | 2,500,000 | 0.272 | 1.379 | ulp | 88.51% | 2.1e-16 |
| erfcx error | uniform (1.25, 28) | 2,500,000 | 0.256 | 1.155 | ulp | 93.83% | 1.8e-16 |
| erfcx error | log-uniform (28, 1e300) | 2,000,000 | 0.261 | 1.486 | ulp | 90.66% | 2.8e-16 |
| erfcx error | tiny |x| (1e-300..1e-3), both signs | 1,000,000 | 0.012 | 0.500 | ulp | 100.00% | 1.1e-16 |
| erfcx error | piece boundaries 0.84375, 1.25, 2.857, 28 | 2,000,000 | 0.287 | 1.389 | ulp | 86.94% | 2.4e-16 |
