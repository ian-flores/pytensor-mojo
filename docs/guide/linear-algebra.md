# Dense linear algebra on the CPU

Use `MOJO_ND` with real `float64` matrices. The generated Mojo code runs on the CPU
without calling BLAS or LAPACK. A single compiled function can handle several matrix
sizes when its input has a dynamic shape.

```python
import numpy as np
import pytensor
import pytensor.tensor as pt
from pytensor_mojo.ndlinker import MOJO_ND

x = pt.dmatrix("x")
w, v = pt.linalg.eigh(x)
u, s, vt = pt.linalg.svd(x, full_matrices=False)
decompose = pytensor.function([x], [w, v, u, s, vt], mode=MOJO_ND)

a = np.array([[3., 1.], [1., 2.]])
w, v, u, s, vt = decompose(a)
np.testing.assert_allclose(a @ v, v * w)
np.testing.assert_allclose((u * s) @ vt, a)
```

## Choosing a decomposition

| PyTensor call | Result | Algorithm |
| --- | --- | --- |
| `pt.linalg.cholesky(a)` | Lower triangular factor of a positive definite matrix. Set `lower=False` for the upper factor. | Panels of 32 columns, with SIMD updates across the rows of a column. Positive definite solves use the same factorization. |
| `pt.linalg.eigh(a)` | Ascending eigenvalues and corresponding columns of orthonormal eigenvectors. | Cyclic Jacobi rotations of a real symmetric matrix. |
| `pt.linalg.eigh(a, b)` | Eigenpairs satisfying `a @ v = (b @ v) * w` and `v.T @ b @ v = I`. | Cholesky factorization of positive definite `b`, two triangular solves, a symmetric eigendecomposition and a backsolve. |
| `pt.linalg.eigvalsh(a, b=None)` | Ascending eigenvalues alone. | Same reduction as `eigh`, skipping vector accumulation. |
| `pt.linalg.svd(a)` | `u, s, vt` in descending order of singular value. Use `compute_uv=False` for just `s`. | One-sided Jacobi rotations orthogonalize columns directly. Wide matrices use the transposed problem. |

For an `m × n` matrix and `k = min(m, n)`, reduced SVD (`full_matrices=False`)
returns shapes `(m, k)`, `(k,)`, `(k, n)`. Full SVD returns shapes `(m, m)`,
`(k,)`, `(n, n)`. Full output and zero singular values require additional orthogonal
vectors. The kernel projects coordinate vectors onto the remaining subspace twice.

These operations also accept leading batch axes through PyTensor's `Blockwise`.
A batch axis declared with size one broadcasts. Other batch sizes must agree.
Cholesky and symmetric eigenproblems read just the triangle named by `lower`,
including for `b`. The eigenvalue `driver` setting does not select a LAPACK
routine in Mojo. Nonsymmetric `eig`, complex inputs and QR remain unsupported.

## Accuracy and failure handling

Vector signs can differ across backends. Repeated eigenvalues or singular
values also admit different orthonormal bases. Check reconstruction and
orthogonality as in the example above. Eigenvector and singular-vector
gradients can be undefined at repeated values. Use distinct values when
comparing gradients. The tests cover a dynamic eigenvector gradient and the
gradient of the sum of squared singular values. PyTensor restricts gradients
of full SVD with vectors.

Use finite inputs. A nonpositive or NaN Cholesky pivot fills the factor with
NaNs. A failed positive definite reduction, nonfinite input to the Jacobi
iteration or failure to converge within 80 sweeps fills that decomposition's
outputs with NaNs. This can differ from NumPy or SciPy raising an exception.
The kernels scale the matrix by its largest absolute entry before rotations.
A column that is subnormal after scaling is treated as zero in SVD. Very
ill-conditioned problems can lose relative accuracy in the smallest values.

## Reproducing the Cholesky measurements

Run the commands below from the checkout. The benchmark first checks each
factor against NumPy. Each reported time is the median per-call time across
seven runs of at least 100 ms. It includes the PyTensor call and output
allocation and excludes compilation and matrix generation.

```bash
pixi run --locked pytest -q tests/test_linalg_spectral.py
pixi run --locked python bench/bench_cholesky.py
```

For the baseline, run the same script under `bench/` in a checkout of
`637aef4`. These local measurements used an Apple M1 Pro, Python 3.12.16,
PyTensor 3.3.8 and Mojo 1.2.0. The host was shared, so repeat on an idle
target before drawing performance conclusions.

| Matrix side | Original scalar loop (µs) | Blocked SIMD (µs) |
| ---: | ---: | ---: |
| 40 | 28.91 | 21.40 |
| 128 | 254.96 | 104.78 |
| 256 | 2251.29 | 631.98 |
| 512 | 21032.08 | 5002.40 |

The small case is sensitive to host load. A second baseline run at size 40
measured 20.18 µs. At size 512 the two baseline medians were 21.03 and
20.76 ms. The table measures Cholesky alone. It gives no estimate of the
speed of sampling, eigendecomposition or SVD.
