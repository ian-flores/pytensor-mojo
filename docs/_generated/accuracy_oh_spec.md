| Parameter | Conditions | n | Median rel. error | Max rel. error | SciPy max rel. error |
|---|---|---:|---:|---:|---:|
| owens_t error | h in (-5, 5), a in (-1, 1) | 6,000 | 2.1e-16 | 2.5e-13 | 2.5e-13 |
| owens_t error | h in (-5, 5), |a| in (1, 1e3) | 5,000 | 3.4e-16 | 1.5e-14 | 1.5e-14 |
| owens_t error | tails: |h| in (5, 37), a in (1e-3, 1e2) | 5,000 | 9.7e-15 | 1.8e-13 | 2.3e-13 |
| owens_t error | small h in (1e-6, 0.1), a in (1e-3, 1e4) | 4,000 | 4.7e-17 | 3.4e-16 | 3.4e-16 |
| hyp2f1 error | |z| < 0.5, a, b in (-10, 10), c in (0.5, 10) | 4,000 | 2.5e-16 | 1.3e-13 | 1.2e-13 |
| hyp2f1 error | z in (0.5, 0.9), a, b in (-5, 5), c in (0.5, 10) | 3,000 | 2.7e-16 | 1.6e-11 | 1.6e-11 |
| hyp2f1 error | z in (0.9, 0.99), a, b in (-5, 5), c in (0.5, 10) | 3,000 | 8.8e-16 | 1.2e-10 | 1.1e-10 |
| hyp2f1 error | z in (0.9, 0.99), integer c - a - b (digamma expansion) | 947 | 7.4e-16 | 6.1e-13 | 8.5e-13 |
| hyp2f1 error | z in (-1, -0.5), a, b in (-5, 5), c in (0.5, 10) | 3,000 | 2.7e-16 | 9.3e-13 | 9.6e-13 |
| hyp2f1 error | z in (-50, -1), a, b in (-5, 5), c in (0.5, 10) | 3,000 | 5.0e-16 | 5.4e-12 | 6.4e-11 |
| hyp2f1 error | polynomials: a in {-1, ..., -20}, b in (-10, 10), c in (0.5, 10), z in (-5, 1) | 1,000 | 4.3e-16 | 3.4e-13 | 3.4e-13 |
| hyp2f1 error | negative non-integer c in (-10, -0.5), a, b in (-5, 5), |z| < 0.9 | 1,000 | 2.9e-16 | 9.5e-14 | 1.7e-10 |
| hyp2f1 error | z in (-50, -1), b - a an integer or within 1e-2 of one, a in (-5, 5), c in (0.5, 10) | 2,000 | 1.4e-15 | 1.5e-11 | inf |
| hyp2f1 error | z in (-1000, -50), a, b in (-5, 5), c in (0.5, 10) | 2,000 | 5.0e-16 | 4.2e-13 | 4.5e-12 |
| hyp2f1 error | wide: a, b, c in (-12, 12), z in (-50, -1) | 2,000 | 1.1e-15 | 8.5e-12 | 1.7e-09 |
| hyp2f1 error | wide: a, b in (-12, 12), c in (-12, 0), |z| < 1 | 2,000 | 4.2e-16 | 6.4e-11 | 1.4e-04 |
| hyp2f1 error | wide: a, b in (-12, 12), c in (0, 12), |z| < 1 | 2,000 | 3.6e-16 | 5.7e-03 | 4.9e-03 |
