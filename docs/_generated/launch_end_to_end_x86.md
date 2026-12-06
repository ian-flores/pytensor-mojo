| Model | Sampler | First run (s) | Later runs (s) | Later runs vs nutpie |
|---|---|---|---|---|
| Eight schools | pytensor-mojo | 4.4 | 0.7 | 3.4x faster |
| | nutpie | 4.1 | 2.3 | |
| | PyMC | 5.1 | 3.3 | 1.5x slower |
| Poisson regression, 10,000 rows | pytensor-mojo | 4.6 | 0.8 | 4.8x faster |
| | nutpie | 7.5 | 4.0 | |
| | PyMC | 8.6 | 5.0 | 1.3x slower |
| Varying-intercept regression, 10,000 rows, 20 groups | pytensor-mojo | 4.8 | 1.0 | 4.5x faster |
| | nutpie | 8.1 | 4.4 | |
| | PyMC | 9.2 | 5.5 | 1.2x slower |
| Media mix model, 5 regions, 104 weeks, 4 channels | pytensor-mojo | 8.9 | 4.4 | 2.7x faster |
| | nutpie | 26.6 | 11.6 | |
| | PyMC | 27.9 | 12.9 | 1.1x slower |
