| Parameter | Conditions | n | Mean | Max | Unit | Within 0.5 ulp | Max rel. error |
|---|---|---:|---:|---:|---|---:|---:|
| i0e error | uniform (-8, 8) (Taylor piece) | 60,000 | 0.551 | 2.944 | ulp | 53.44% | 4.5e-16 |
| i0e error | uniform 8 < abs(x) < 60, both signs | 60,000 | 0.535 | 2.185 | ulp | 53.26% | 3.0e-16 |
| i0e error | log-uniform abs(x) in (60, 1e300), both signs | 40,000 | 0.482 | 2.055 | ulp | 58.04% | 2.8e-16 |
| i0e error | tiny abs(x) (1e-300..1e-3), both signs | 20,000 | 0.018 | 1.842 | ulp | 99.08% | 2.0e-16 |
| i0e error | piece boundary abs(x) = 8, both signs | 20,000 | 0.468 | 2.124 | ulp | 60.22% | 4.1e-16 |
| i1e error | uniform (-8, 8) (Taylor piece) | 60,000 | 0.573 | 2.924 | ulp | 51.24% | 5.2e-16 |
| i1e error | uniform 8 < abs(x) < 60, both signs | 60,000 | 0.408 | 1.758 | ulp | 66.64% | 2.5e-16 |
| i1e error | log-uniform abs(x) in (60, 1e300), both signs | 40,000 | 0.477 | 1.692 | ulp | 58.45% | 2.4e-16 |
| i1e error | tiny abs(x) (1e-300..1e-3), both signs | 20,000 | 0.018 | 1.745 | ulp | 98.58% | 2.6e-16 |
| i1e error | piece boundary abs(x) = 8, both signs | 20,000 | 0.431 | 2.361 | ulp | 65.18% | 4.9e-16 |
| i0 error | uniform (-8, 8) (Taylor piece) | 60,000 | 0.416 | 2.906 | ulp | 68.54% | 3.8e-16 |
| i0 error | uniform 8 < abs(x) < 700, both signs | 60,000 | 0.589 | 2.979 | ulp | 50.22% | 3.9e-16 |
| i0 error | near overflow, abs(x) in (700, 713.98) | 40,000 | 0.543 | 2.450 | ulp | 53.17% | 3.4e-16 |
| i0 error | tiny abs(x) (1e-300..1e-3), both signs | 20,000 | 0.005 | 0.499 | ulp | 100.00% | 1.1e-16 |
| i0 error | piece boundary abs(x) = 8, both signs | 20,000 | 0.625 | 2.728 | ulp | 47.14% | 3.6e-16 |
| i1 error | uniform (-8, 8) (Taylor piece) | 60,000 | 0.477 | 3.456 | ulp | 60.38% | 4.4e-16 |
| i1 error | uniform 8 < abs(x) < 700, both signs | 60,000 | 0.485 | 2.422 | ulp | 58.79% | 3.3e-16 |
| i1 error | near overflow, abs(x) in (700, 713.98) | 40,000 | 0.425 | 2.012 | ulp | 64.95% | 2.8e-16 |
| i1 error | tiny abs(x) (1e-300..1e-3), both signs | 20,000 | 0.008 | 1.382 | ulp | 99.41% | 1.8e-16 |
| i1 error | piece boundary abs(x) = 8, both signs | 20,000 | 0.582 | 2.737 | ulp | 49.94% | 3.9e-16 |
| ive2 error | uniform (-8, 8) (Taylor piece) | 60,000 | 0.763 | 4.202 | ulp | 40.83% | 4.9e-16 |
| ive2 error | uniform 8 < abs(x) < 60, both signs | 60,000 | 0.609 | 2.819 | ulp | 48.20% | 3.7e-16 |
| ive2 error | log-uniform abs(x) in (60, 1e300), both signs | 40,000 | 0.485 | 2.444 | ulp | 57.67% | 3.5e-16 |
| ive2 error | tiny abs(x) (1e-300..1e-3), both signs | 20,000 | 0.144 | 2.248 | ulp | 97.56% | 1.0e+00 |
| ive2 error | piece boundary abs(x) = 8, both signs | 20,000 | 0.823 | 3.700 | ulp | 36.13% | 4.7e-16 |
| trigamma error | log-uniform [1e-300, 1e300] | 40,000 | 0.193 | 1.101 | ulp | 99.08% | 2.0e-16 |
| trigamma error | uniform (0, 13) | 80,000 | 0.394 | 1.976 | ulp | 68.70% | 3.3e-16 |
| trigamma error | recurrence boundary 12 | 20,000 | 0.385 | 1.504 | ulp | 69.05% | 2.4e-16 |
| trigamma error | negative, >= 1e-3 from poles | 60,000 | 0.826 | 4.400 | ulp | 36.99% | 6.3e-16 |
| gamma error | uniform (0, 171.6) | 80,000 | 0.263 | 0.828 | ulp | 90.45% | 1.3e-16 |
| gamma error | uniform (0, 3) | 40,000 | 0.250 | 0.678 | ulp | 98.12% | 1.3e-16 |
| gamma error | tiny x (1e-300..1e-3) | 20,000 | 0.248 | 0.602 | ulp | 99.82% | 1.1e-16 |
| gamma error | negative, >= 1e-3 from poles | 60,000 | 0.556 | 3.385 | ulp | 52.82% | 4.5e-16 |
| exp2 error | uniform (-1074, 1024) | 100,000 | 0.251 | 0.511 | ulp | 99.83% | 3.3e-01 |
| exp2 error | uniform (-1, 1) | 100,000 | 0.251 | 0.509 | ulp | 99.82% | 1.1e-16 |
| erfinv error | uniform (-1, 1) | 80,000 | 0.312 | 2.450 | ulp | 82.64% | 2.9e-16 |
| erfinv error | near +-1: 1 - abs(y) log-uniform (1e-16, 0.5) | 60,000 | 0.249 | 1.722 | ulp | 97.98% | 2.7e-16 |
| erfinv error | tiny abs(y) (1e-300..1e-3), both signs | 20,000 | 0.275 | 1.096 | ulp | 89.22% | 1.4e-16 |
| erfinv error | piece boundary abs(y) = 1/2, both signs | 40,000 | 0.505 | 2.447 | ulp | 58.04% | 2.8e-16 |
| erfcinv error | uniform (0, 2) | 60,000 | 0.311 | 2.450 | ulp | 82.70% | 2.9e-16 |
| erfcinv error | log-uniform z (1e-320, 0.5), incl. subnormal z | 60,000 | 0.250 | 1.006 | ulp | 99.83% | 1.9e-16 |
| erfcinv error | near 2: 2 - z, z log-uniform (2.3e-16, 0.5) | 40,000 | 0.248 | 1.676 | ulp | 97.91% | 2.5e-16 |
| erfcinv error | piece boundaries 0.5, 1.5 | 40,000 | 0.508 | 2.335 | ulp | 57.74% | 2.7e-16 |
| polygamma2 error | log-uniform [1e-300, 1e50] | 40,000 | 0.116 | 1.695 | ulp | 98.08% | 2.8e-16 |
| polygamma2 error | uniform (0, 30) | 80,000 | 0.435 | 2.174 | ulp | 65.33% | 4.0e-16 |
| polygamma2 error | negative, >= 1e-3 from poles | 80,000 | 1.181 | 9362.985 | ulp | 66.06% | 1.1e-12 |
| polygamma5 error | log-uniform [1e-300, 1e50] | 40,000 | 0.112 | 2.692 | ulp | 91.14% | 3.5e-16 |
| polygamma5 error | uniform (0, 30) | 80,000 | 0.546 | 4.881 | ulp | 58.79% | 6.2e-16 |
| polygamma5 error | negative, >= 1e-3 from poles | 80,000 | 0.419 | 4.313 | ulp | 65.97% | 5.1e-16 |
