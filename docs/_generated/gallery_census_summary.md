| measure | value |
|---|---:|
| notebooks | 151 |
| tier A | 41 |
| tier B | 5 |
| tier C | 12 |
| tier X | 92 |
| tier ? | 1 |
| failure: X-upstream | 92 |
| failure: data-unavailable | 1 |
| failure: timeout | 2 |
| model calls reached (A / B / C) | 198 / 15 / 42 |
| tier-A calls matching PyMC logp/dlogp at rtol 1e-10 | 195 / 198 |
| plain wall time, notebooks that ran (h) | 1.1 (n=56, 53 estimated) |
| projected Phase 3, 5 backends x 5 reps x 2 settings (h) | 30.5 |
| projected Phase 3 with a 2 h cap per notebook (h) | 21.1 (2 capped) |
| notebooks whose projection is a lower bound (timed out) | 2 |
