| Parameter | Conditions | n | Mean | Max | Max, result >= 1e-20 | Unit | Max rel. error | SciPy max rel. error |
|---|---|---:|---:|---:|---:|---|---:|---:|
| gammainc error | a in (1e-3, 1e3), x = a e^U(-2, 2) | 12,000 | 9.51 | 1109.3 | 151.8 | ulp | 2.1e-13 | 1.0e+00 |
| gammainc error | tails: a in (1e-3, 1e2), x = a e^U(-6, 6) | 6,000 | 2.16 | 110.8 | 72.6 | ulp | 1.6e-14 | 8.7e-14 |
| gammainc error | x <= 1.1 (Q series), a in (1e-3, 2) | 6,000 | 1.33 | 12.8 | 12.8 | ulp | 2.1e-15 | 1.2e-14 |
| gammainc error | tiny a (1e-12, 1e-3), x in (1e-4, 10) | 4,000 | 1.08 | 7.3 | 7.3 | ulp | 8.1e-16 | 5.3e-15 |
| gammainc error | a in (7, 200), x within 3 sqrt(a) of a | 6,000 | 1.73 | 38.1 | 38.1 | ulp | 5.0e-15 | 3.0e-14 |
| gammainc error | large a (200, 1e5), x within 5 sqrt(a) of a | 6,000 | 4.16 | 49.6 | 49.6 | ulp | 8.4e-15 | 1.2e-14 |
| gammaincc error | a in (1e-3, 1e3), x = a e^U(-2, 2) | 12,000 | 13.42 | 1973.1 | 121.6 | ulp | 2.5e-13 | 1.0e+00 |
| gammaincc error | tails: a in (1e-3, 1e2), x = a e^U(-6, 6) | 6,000 | 8.05 | 1053.1 | 67.2 | ulp | 1.5e-13 | 1.0e+00 |
| gammaincc error | x <= 1.1 (Q series), a in (1e-3, 2) | 6,000 | 1.67 | 23.2 | 23.2 | ulp | 3.0e-15 | 7.5e-14 |
| gammaincc error | tiny a (1e-12, 1e-3), x in (1e-4, 10) | 4,000 | 1.49 | 63.1 | 63.1 | ulp | 8.4e-15 | 1.5e-14 |
| gammaincc error | a in (7, 200), x within 3 sqrt(a) of a | 6,000 | 1.24 | 15.5 | 15.5 | ulp | 1.9e-15 | 3.4e-14 |
| gammaincc error | large a (200, 1e5), x within 5 sqrt(a) of a | 6,000 | 2.64 | 45.2 | 45.2 | ulp | 5.6e-15 | 7.1e-15 |
| betainc error | a, b in (0.1, 100), x in (0, 1) | 12,000 | 2.71 | 159.7 | 102.4 | ulp | 1.9e-14 | 2.5e-14 |
| betainc error | small a or b: a, b in (1e-3, 2), x in (0, 1) | 6,000 | 1.77 | 34.0 | 34.0 | ulp | 5.0e-15 | 2.3e-15 |
| betainc error | one small, one large: a in (1e-2, 5), b in (200, 1e5), x = a/b e^U(-3, 3) | 6,000 | 0.99 | 14.6 | 14.6 | ulp | 1.7e-15 | 4.0e-15 |
| betainc error | a, b in (7, 1e4), x within 4 sd of the mean | 8,000 | 5.22 | 201.1 | 201.1 | ulp | 4.1e-14 | 5.1e-13 |
| betainc error | tails: a, b in (0.5, 50), x log-uniform (1e-8, 1) or 1 - that | 8,000 | 2.11 | 93.9 | 47.7 | ulp | 1.2e-14 | 1.0e+00 |
