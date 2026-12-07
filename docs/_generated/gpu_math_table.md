| Function | Apple M1 Pro, 32-bit: std | device | NVIDIA L4, 32-bit: std | device | NVIDIA L4, 64-bit: std | device |
|---|---:|---:|---:|---:|---:|---:|
| `exp` | 3e-7 | 3e-7 | 3e-7 | 3e-7 | 8e-12 | 8e-12 |
| `log` | 8e-8 | 8e-8 | 4e-7 | 4e-7 | 2e-16 | 2e-16 |
| `log1p` | 8e-8 | 8e-8 | 8e-8 | 8e-8 | 2e-16 | 2e-16 |
| `expm1` | 7e-8 | 7e-8 | 7e-8 | 7e-8 | 2e-16 | 2e-16 |
| `sqrt` | 8e-8 | 8e-8 | 8e-8 | 8e-8 | exact | exact |
| `sin` | 1e-7 | 1e-7 | 3e-5 | 1e-7 | **does not compile** | 1e-16 |
| `cos` | 7e-8 | 7e-8 | 3e-5 | 7e-8 | **does not compile** | 1e-16 |
| `tan` | 4e-8 | 4e-8 | 4e-8 | 4e-8 | 2e-16 | 2e-16 |
| `tanh` | 2e-7 | 8e-8 | 5e-6 | 8e-8 | **1e-7** | 2e-16 |
| `sinh` | 1e-7 | 1e-7 | 1e-7 | 1e-7 | 2e-16 | 2e-16 |
| `cosh` | 2e-7 | 2e-7 | 2e-7 | 2e-7 | 8e-12 | 8e-12 |
| `atan` | 7e-8 | 7e-8 | 7e-8 | 7e-8 | exact | exact |
| `asin` | 2e-7 | 9e-8 | 2e-7 | 9e-8 | **does not compile** | 2e-16 |
| `acos` | 9e-8 | 9e-8 | 9e-8 | 7e-8 | **does not compile** | 2e-16 |
| `erf` | 9e-8 | 9e-8 | 9e-8 | 9e-8 | 2e-16 | 2e-16 |
| `erfc` | 7e-8 | 7e-8 | 7e-8 | 7e-8 | 4e-16 | 4e-16 |
| `lgamma` | 9e-8 | 9e-8 | 9e-8 | 9e-8 | 2e-15 | 2e-15 |
| `gamma` | 1e-7 | 1e-7 | 1e-7 | 1e-7 | 4e-16 | 4e-16 |
| `log2` | 8e-8 | 7e-8 | 5e-7 | 5e-7 | **1e-9** | 2e-16 |
| `log10` | 8e-8 | 8e-8 | 8e-8 | 8e-8 | exact | exact |
| `floor` | exact | exact | exact | exact | exact | exact |
| `ceil` | exact | exact | exact | exact | exact | exact |
| `erfcx` | none | 2e-6 | none | 2e-6 | none | 1e-11 |
| `psi` | none | 8e-6 | none | 1e-5 | none | 1e-14 |
| `trigamma` | none | 2e-7 | none | 2e-7 | none | 4e-16 |
| `asinh` | none | 7e-8 | none | 7e-8 | none | 2e-16 |
| `acosh` | none | 9e-8 | none | 9e-8 | none | 2e-16 |
| `atanh` | none | 4e-7 | none | 4e-7 | none | 1e-15 |
| `exp2` | none | 2e-7 | none | 1e-7 | none | 6e-12 |
| `trunc` | none | exact | none | exact | none | exact |
| `round` | none | exact | none | exact | none | exact |
| `rint` | none | exact | none | exact | none | exact |
| `log1mexp` | none | 3e-7 | none | 3e-7 | none | 1e-11 |
| `sign` | none | exact | none | exact | none | exact |

Largest relative error against SciPy in 64-bit over a grid of arguments (absolute error where the true value is near zero). Bold: wrong beyond rounding (above 2e-4 in 32-bit, 1e-9 in 64-bit) or does not compile. "none": `std.math` has no such function.
