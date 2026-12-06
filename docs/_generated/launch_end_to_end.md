| Model | Sampler | First run (s) | Later runs (s) | Later runs vs nutpie |
|---|---|---|---|---|
| Eight schools | pytensor-mojo | 4.7 | 0.7 | 2.6x faster |
| | nutpie | 4.1 | 1.8 | |
| | PyMC | 5.4 | 3.6 | 2.0x slower |
| Poisson regression, 10,000 rows | pytensor-mojo | 5.0 | 1.0 | 3.1x faster |
| | nutpie | 6.8 | 3.2 | |
| | PyMC | 8.3 | 4.7 | 1.5x slower |
| Varying-intercept regression, 10,000 rows, 20 groups | pytensor-mojo | 5.2 | 1.2 | 3.1x faster |
| | nutpie | 7.4 | 3.6 | |
| | PyMC | 8.8 | 5.2 | 1.4x slower |
| Media mix model, 5 regions, 104 weeks, 4 channels | pytensor-mojo | 10.7 | 4.9 | 1.6x faster |
| | nutpie | 21.3 | 7.8 | |
| | PyMC | 23.2 | 10.7 | 1.4x slower |
