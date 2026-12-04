| Parameter | Conditions | n | Mean | Max | Unit | Within 1 ulp | SciPy max |
|---|---|---:|---:|---:|---|---:|---:|
| j0 error | uniform (-8, 8) | 30,000 | 0.783 | 5.745 | ulp | 69.70% | 1.26e+04 |
| j0 error | first two zeros +- 1e-3 | 10,000 | 0.898 | 4.917 | ulp | 63.46% | 1.14e+07 |
| j0 error | first two zeros, relative +- 1e-12 | 10,000 | 0.884 | 4.884 | ulp | 64.10% | 4.96e+15 |
| j0 error | uniform 8 < abs(x) < 100, both signs | 20,000 | 0.509 | 3.490 | ulp | 87.17% | 19.4 |
| j0 error | log-uniform abs(x) in (100, 1e300), both signs | 10,000 | 0.370 | 2.946 | ulp | 94.31% | 2.29 |
| j0 error | tiny abs(x) (1e-300..1e-3), both signs | 10,000 | 0.004 | 0.494 | ulp | 100.00% | 1.87 |
| j0 error | piece boundaries abs(x) = 1, 8 | 10,000 | 0.598 | 4.203 | ulp | 80.92% | 18.1 |
| j1 error | uniform (-8, 8) | 30,000 | 0.896 | 5.666 | ulp | 64.11% | 6.08e+04 |
| j1 error | first two zeros +- 1e-3 | 10,000 | 1.013 | 5.718 | ulp | 57.15% | 4.85e+07 |
| j1 error | first two zeros, relative +- 1e-12 | 10,000 | 1.014 | 5.770 | ulp | 57.09% | 1.08e+16 |
| j1 error | uniform 8 < abs(x) < 100, both signs | 20,000 | 0.550 | 3.523 | ulp | 84.27% | 20.5 |
| j1 error | log-uniform abs(x) in (100, 1e300), both signs | 10,000 | 0.372 | 2.367 | ulp | 94.06% | 3.08 |
| j1 error | tiny abs(x) (1e-300..1e-3), both signs | 10,000 | 0.005 | 0.744 | ulp | 100.00% | 495 |
| j1 error | piece boundaries abs(x) = 1, 8 | 10,000 | 1.005 | 5.969 | ulp | 63.83% | 12 |
| jv2 error | uniform 0 < abs(x) <= 2 (series), both signs | 20,000 | 0.614 | 4.384 | ulp | 80.99% | 26.3 |
| jv2 error | tiny abs(x) (1e-300..1e-3) | 5,000 | 0.135 | 1.280 | ulp | 99.88% | 8.96e+15 |
| jv2 error | uniform 2 < abs(x) < 102 (recurrence), both signs | 30,000 | 0.540 | 3.290 | ulp | 84.94% | 20 |
| jv2 error | log-uniform x in (102, 1e300) | 20,000 | 0.373 | 3.237 | ulp | 94.03% | 1.66e+16 |
| jv-3 error | uniform 0 < abs(x) <= 2 (series), both signs | 20,000 | 0.656 | 3.915 | ulp | 78.09% | 38.1 |
| jv-3 error | tiny abs(x) (1e-300..1e-3) | 5,000 | 0.118 | 1.330 | ulp | 99.90% | 8.78e+15 |
| jv-3 error | uniform 2 < x < 3 (continued fraction) | 25,000 | 1.251 | 7.683 | ulp | 48.49% | 5.99 |
| jv-3 error | uniform 3 < abs(x) < 103 (recurrence), both signs | 30,000 | 0.576 | 4.489 | ulp | 82.72% | 20.5 |
| jv-3 error | log-uniform x in (103, 1e300) | 20,000 | 0.373 | 2.514 | ulp | 94.33% | 1.69e+16 |
| jv10 error | uniform 0 < abs(x) <= 2 (series), both signs | 20,000 | 0.606 | 3.287 | ulp | 81.32% | 113 |
| jv10 error | tiny abs(x) (1e-300..1e-3) | 5,000 | 0.033 | 1.444 | ulp | 99.86% | 8.94e+15 |
| jv10 error | uniform 2 < x < 10 (continued fraction) | 25,000 | 1.611 | 10.741 | ulp | 39.45% | 24.9 |
| jv10 error | uniform 10 < abs(x) < 110 (recurrence), both signs | 30,000 | 0.688 | 10.514 | ulp | 76.13% | 71.1 |
| jv10 error | log-uniform x in (110, 1e300) | 20,000 | 0.380 | 2.954 | ulp | 93.77% | 1.66e+16 |
| jv50 error | uniform 0 < abs(x) <= 2 (series), both signs | 20,000 | 0.713 | 4.018 | ulp | 73.88% | 659 |
| jv50 error | tiny abs(x) (1e-300..1e-3) | 5,000 | 0.003 | 1.230 | ulp | 99.94% | 7.98e+15 |
| jv50 error | uniform 2 < x < 50 (continued fraction) | 25,000 | 3.304 | 36.715 | ulp | 21.44% | 377 |
| jv50 error | uniform 50 < abs(x) < 150 (recurrence), both signs | 30,000 | 1.354 | 16.717 | ulp | 48.98% | 474 |
| jv50 error | log-uniform x in (150, 1e300) | 20,000 | 0.403 | 9.408 | ulp | 92.52% | 1.66e+16 |
| kve0 error | log-uniform x in (1e-300, 1) | 15,000 | 0.398 | 2.935 | ulp | 98.61% | 2.93 |
| kve0 error | uniform (0, 1] | 20,000 | 0.784 | 3.736 | ulp | 68.92% | 5.1 |
| kve0 error | uniform (1, 4] | 20,000 | 0.598 | 2.547 | ulp | 82.17% | 27.6 |
| kve0 error | uniform (4, 100) | 20,000 | 0.421 | 1.874 | ulp | 94.62% | 4.58 |
| kve0 error | log-uniform x in (100, 1e300) | 15,000 | 0.526 | 1.896 | ulp | 88.06% | inf |
| kve0 error | piece boundaries x = 1, 4 | 10,000 | 0.554 | 2.914 | ulp | 85.44% | 4.8 |
| kve1 error | log-uniform x in (1e-300, 1) | 15,000 | 0.264 | 2.065 | ulp | 99.15% | 2.85 |
| kve1 error | uniform (0, 1] | 20,000 | 0.635 | 3.424 | ulp | 79.45% | 5.43 |
| kve1 error | uniform (1, 4] | 20,000 | 0.468 | 2.102 | ulp | 91.42% | 11.4 |
| kve1 error | uniform (4, 100) | 20,000 | 0.444 | 2.191 | ulp | 93.19% | 4.51 |
| kve1 error | log-uniform x in (100, 1e300) | 15,000 | 0.687 | 2.160 | ulp | 76.49% | inf |
| kve1 error | piece boundaries x = 1, 4 | 10,000 | 0.597 | 3.866 | ulp | 82.57% | 5.97 |
| kve2 error | log-uniform x in (1e-300, 1) | 15,000 | 0.290 | 2.731 | ulp | 92.59% | inf |
| kve2 error | uniform (0, 1] | 20,000 | 0.735 | 3.765 | ulp | 72.32% | 4.98 |
| kve2 error | uniform (1, 4] | 20,000 | 0.525 | 2.742 | ulp | 87.62% | 8.38 |
| kve2 error | uniform (4, 100) | 20,000 | 0.477 | 2.254 | ulp | 90.56% | 4.36 |
| kve2 error | log-uniform x in (100, 1e300) | 15,000 | 0.528 | 1.896 | ulp | 87.82% | inf |
| kve2 error | piece boundaries x = 1, 4 | 10,000 | 0.612 | 2.588 | ulp | 80.63% | 5.4 |
| kve7 error | log-uniform x in (1e-300, 1) | 15,000 | 0.186 | 5.499 | ulp | 92.19% | inf |
| kve7 error | uniform (0, 1] | 20,000 | 1.355 | 6.943 | ulp | 44.65% | 13.3 |
| kve7 error | uniform (1, 4] | 20,000 | 0.958 | 5.182 | ulp | 60.37% | 14.3 |
| kve7 error | uniform (4, 100) | 20,000 | 0.588 | 3.688 | ulp | 82.60% | 7.45 |
| kve7 error | log-uniform x in (100, 1e300) | 15,000 | 0.696 | 2.455 | ulp | 75.92% | inf |
| kve7 error | piece boundaries x = 1, 4 | 10,000 | 1.174 | 6.871 | ulp | 54.54% | 13.6 |
| kve50 error | log-uniform x in (1e-300, 1) | 15,000 | 0.057 | 22.004 | ulp | 98.71% | inf |
| kve50 error | uniform (0, 1] | 20,000 | 3.236 | 27.077 | ulp | 21.50% | 310 |
| kve50 error | uniform (1, 4] | 20,000 | 2.932 | 26.710 | ulp | 24.04% | 305 |
| kve50 error | uniform (4, 100) | 20,000 | 1.718 | 21.115 | ulp | 39.46% | 282 |
| kve50 error | log-uniform x in (100, 1e300) | 15,000 | 0.565 | 11.688 | ulp | 86.17% | inf |
| kve50 error | piece boundaries x = 1, 4 | 10,000 | 2.742 | 25.637 | ulp | 26.55% | 319 |
| kve0.5 error | log-uniform x in (1e-300, 1) | 15,000 | 0.530 | 1.840 | ulp | 87.64% | 2.72 |
| kve0.5 error | uniform (0, 1] | 20,000 | 0.526 | 1.835 | ulp | 88.20% | 2.6 |
| kve0.5 error | uniform (1, 4] | 20,000 | 0.525 | 1.830 | ulp | 88.39% | 2.78 |
| kve0.5 error | uniform (4, 100) | 20,000 | 0.499 | 1.816 | ulp | 90.09% | 2.59 |
| kve0.5 error | log-uniform x in (100, 1e300) | 15,000 | 0.530 | 1.920 | ulp | 87.77% | inf |
| kve0.5 error | piece boundaries x = 1, 4 | 10,000 | 0.472 | 1.526 | ulp | 92.58% | 2.25 |
| kve2.5 error | log-uniform x in (1e-300, 1) | 15,000 | 0.275 | 3.516 | ulp | 90.52% | inf |
| kve2.5 error | uniform (0, 1] | 20,000 | 0.675 | 3.443 | ulp | 76.50% | 6.14 |
| kve2.5 error | uniform (1, 4] | 20,000 | 0.619 | 3.697 | ulp | 80.53% | 4.6 |
| kve2.5 error | uniform (4, 100) | 20,000 | 0.560 | 2.326 | ulp | 84.56% | 3.23 |
| kve2.5 error | log-uniform x in (100, 1e300) | 15,000 | 0.533 | 1.925 | ulp | 87.51% | inf |
| kve2.5 error | piece boundaries x = 1, 4 | 10,000 | 0.529 | 2.194 | ulp | 86.79% | 3.52 |
| kve-4.5 error | log-uniform x in (1e-300, 1) | 15,000 | 0.191 | 3.983 | ulp | 92.28% | inf |
| kve-4.5 error | uniform (0, 1] | 20,000 | 0.835 | 4.609 | ulp | 66.72% | 9.17 |
| kve-4.5 error | uniform (1, 4] | 20,000 | 0.736 | 4.649 | ulp | 72.26% | 7.21 |
| kve-4.5 error | uniform (4, 100) | 20,000 | 0.623 | 2.849 | ulp | 79.50% | 4.23 |
| kve-4.5 error | log-uniform x in (100, 1e300) | 15,000 | 0.534 | 2.234 | ulp | 87.39% | inf |
| kve-4.5 error | piece boundaries x = 1, 4 | 10,000 | 0.697 | 3.204 | ulp | 74.19% | 7.11 |
| kve49.5 error | log-uniform x in (1e-300, 1) | 15,000 | 0.037 | 10.989 | ulp | 98.77% | inf |
| kve49.5 error | uniform (0, 1] | 20,000 | 2.270 | 23.185 | ulp | 30.59% | inf |
| kve49.5 error | uniform (1, 4] | 20,000 | 2.196 | 23.130 | ulp | 31.18% | 320 |
| kve49.5 error | uniform (4, 100) | 20,000 | 1.578 | 17.372 | ulp | 41.12% | 276 |
| kve49.5 error | log-uniform x in (100, 1e300) | 15,000 | 0.564 | 9.275 | ulp | 86.01% | inf |
| kve49.5 error | piece boundaries x = 1, 4 | 10,000 | 2.768 | 28.936 | ulp | 24.56% | 291 |
