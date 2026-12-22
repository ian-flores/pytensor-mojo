| Tensor op | Notes |
|---|---|
| `AdvancedIncSubtensor` | 1-D scatter-add inc_subtensor(a[idx], v); fused as a run-length register accumulator |
| `AdvancedSubtensor` | 1-D gather a[idx]; inlined into fused loops (splat when all lanes share an index) |
| `All` | CAReduce AND; fused as a SIMD bool accumulator |
| `Alloc` | broadcast fill; sizes static or integer expressions of shapes and int64 inputs |
| `CheckAndRaise` | CheckParameterValue: failed condition returns status 1 |
| `DimShuffle` | view (transpose, expand, squeeze); no copy |
| `Dot` | 2-D/1-D combinations; mat-vec fused into loops (row dot inlined, X^T w accumulated, also through broadcast-dim views); otherwise SIMD dot / axpy loops, no BLAS |
| `Elemwise` | N-d broadcasting; 1-D loops fused with producers/consumers and emitted as SIMD (W=8) + scalar tail |
| `Join` | any constant axis, N-d inputs (copies into strided views) |
| `MakeVector` | bool vectors folded into All; float vectors materialized |
| `Reshape` | static target shape (constant or -1); zero-copy view of C-contiguous input, else one copy; lifted through elementwise chains before fusion |
| `ScalarFromTensor` | view |
| `Shape_i` | run-time dim length as an Int expression (sizes, loop bounds, shape checks) |
| `Subtensor` | view, constant integer index or slice; slice bounds may be integer expressions of shapes and int64 inputs, constant steps on any dim |
| `Sum` | all axes or given axes; fused as a SIMD accumulator when it consumes a 1-D loop |
| `TensorFromScalar` | view |
| `ARange` | int64 `arange(n)` for shape expressions and integer inputs, including triangular masks (`ndcodegen_ext`) |
| `AdvancedSubtensor / AdvancedIncSubtensor (N-d)` | int index arrays of any rank (0-d included) broadcast together, consecutive or separated by full slices (NumPy placement); get, set and inc, duplicates accumulate; constant indices on every dim become a fused 1-D gather, row gathers x[idx] are read in place and row scatter-adds fuse with their Elemwise producer; a constant bool mask (from data) becomes its `np.nonzero` integer indices, a data-dependent mask is not supported (`ndcodegen_ext`, `fusion_rewrites`) |
| `All (N-d)` | AND over a materialized bool array of ndim >= 2 (`ndcodegen_ext`) |
| `AllocDiag` | zero matrix with a 1-D diagonal, any offset (`ndcodegen_ext`) |
| `AllocEmpty` | zero-filled workspace (`ndcodegen_ext`) |
| `ArgSortOp` | argsort along one axis, NumPy's stable order (ties keep input order), NaN last; also the gradient of sort (`ndcodegen_ext`) |
| `ArgSortOp (permutation)` | argsort of a `PivotToPermutations` result, its inverse permutation (`ndcodegen_ext`) |
| `BatchedDot` | (k, n, p) x (k, p, m) as row axpys per batch (`ndcodegen_ext`) |
| `Blockwise (linalg)` | batch dims of Cholesky, Eigh, Eigvalsh, SVD, SolveTriangular, Solve, CholeskySolve, MatrixInverse, Det, SLogDet, LUFactor, PivotToPermutations, AllocDiag, integer argsort and row gathers: the core op in a loop over the batch (`ndcodegen_ext`) |
| `BranchFence` | identity (alias) that keeps elemwise fusion from merging work across an IfElse branch boundary (`ndcodegen_ifelse`) |
| `CAReduce[AND] (some axes)` | all() over some axes, as a packed 0/1 buffer (`ndcodegen_ext`) |
| `CAReduce[Maximum/Minimum]` | max / min over all or some axes (`ndcodegen_ext`) |
| `CAReduce[Mul/MulWithoutZeros]` | prod over all or some axes; the zero-skipping product of Prod's gradient (`ndcodegen_ext`) |
| `CAReduce[OR]` | any() over all axes (`ndcodegen_scan`) |
| `Cholesky` | blocked SIMD Cholesky, lower or upper; NaN factor when not positive definite, as PyTensor (`ndcodegen_ext`) |
| `CholeskySolve` | two triangular solves with the given factor, reads its stated triangle (`ndcodegen_ext`) |
| `CumOp` | cumsum / cumprod along one axis or flattened (`ndcodegen_ext`) |
| `DeepCopyOp` | view (`ndcodegen_ext`) |
| `Det` | sign * exp(sum log |U[j, j]|) from the LU, as NumPy; 0 when singular (`ndcodegen_ext`) |
| `Eigh / Eigvalsh` | symmetric eigendecomposition, selected triangle, optional positive definite B, ascending values (`ndcodegen_spectral`) |
| `ExtractDiag` | strided view, any offset and axis pair (`ndcodegen_ext`) |
| `Eye` | float64 or bool identity matrix, integer size and offset expressions (`ndcodegen_ext`) |
| `IfElse` | lazy: each branch's exclusive subgraph is emitted inside a Mojo `if`/`else` (scalar condition, float64/bool 0-d and float64 tensor outputs; `ndcodegen_ifelse`) |
| `IncSubtensor` | set/inc into a copy of the base, constant int indices and constant slices (`ndcodegen_ext`) |
| `LUFactor` | getrf: unblocked LU with partial pivoting, 0-based swaps; NaN factor on a zero pivot, as PyTensor (`ndcodegen_ext`) |
| `MatrixInverse` | LU with partial pivoting and n right-hand sides; NaN when exactly singular, where NumPy raises (`ndcodegen_ext`) |
| `OpFromGraph` | inlined when every inner op is supported (`ndcodegen_ext`) |
| `PivotToPermutations` | row swaps to a permutation or its inverse (`ndcodegen_ext`) |
| `SLogDet` | (sign, log |det|) from the LU, as NumPy; (0, -inf) when singular (`ndcodegen_ext`) |
| `SVD` | one-sided Jacobi for square or rectangular matrices, full or reduced vectors or values only (`ndcodegen_spectral`) |
| `Scan` | n_steps static or read at run time from shapes / int64 inputs, float64 states: sequences, sit-sot, mit-sot, mit-mot (gradient scans), nit-sot, untraced sit-sot, non-sequences; while-loops (`until`) with outputs cut to the steps done; inner graph emitted as the loop body (`ndcodegen_scan`) |
| `Solve` | assume_a gen / sym / her: LU with partial pivoting (sym reads one triangle); pos: Cholesky; 1 or 2-D `b`; NaN when singular / not positive definite, as PyTensor (`ndcodegen_ext`) |
| `SolveTriangular` | forward / back substitution, lower or upper, unit diagonal, 1 or 2-D `b`; NaN on a zero pivot (`ndcodegen_ext`) |
| `SortOp` | sort along one axis (axis=None flattens first), float64 or int input, NaN last; stable merge sort (`ndcodegen_ext`) |
| `SpecifyShape` | no-op view (`ndcodegen_ext`) |
| `Split` | constant split sizes, as views along the axis (`ndcodegen_scan`) |
| `Subtensor (stepped)` | non-unit constant step on static dims, as a strided view (`ndcodegen_ext`) |

| Scalar op | Implementation |
|---|---|
| `AND` | inline SIMD on bools; on integers, in the integer's own width |
| `Abs` | inline SIMD |
| `Add` | inline SIMD |
| `ArcCos` | libm `acos` per lane |
| `ArcCosh` | libm `acosh` per lane |
| `ArcSin` | libm `asin` per lane |
| `ArcSinh` | libm `asinh` per lane |
| `ArcTan` | libm `atan` per lane |
| `ArcTan2` | libm `atan2` per lane |
| `ArcTanh` | libm `atanh` per lane |
| `BetaInc` | uniform expansion for shapes ≥ 1e7, otherwise I_x(a, b): power series, DiDonato-Morris BFRAC for a, b > 1, Cephes continued fractions otherwise; exact x or 1 - x throughout (`mojo_incomplete`) |
| `Cast` | inline SIMD: to int truncates (libm `trunc`), narrow ints wrap, float32 rounds, bool is != 0 |
| `Ceil` | libm `ceil` per lane |
| `Clip` | inline SIMD |
| `Cos` | libm `cos` per lane |
| `Cosh` | libm `cosh` per lane |
| `EQ` | inline SIMD |
| `Erf` | vectorized fdlibm erf, pieces selected per lane (`mojo_math`) |
| `Erfc` | vectorized fdlibm erfc, pieces selected per lane, double-double where erfc is small (`mojo_math`) |
| `Erfcinv` | vectorized erfcinv: asymptotic guess and Halley steps on erfc / erfcx (`mojo_math`) |
| `Erfcx` | vectorized erfcx: exp(x^2) erfc(x) below 0.25, fitted polynomial to 1.25, fdlibm erfc rationals with the x^2 terms cancelled, asymptotic series (`mojo_math`) |
| `Erfinv` | vectorized erfinv: series or asymptotic guess and Halley steps on erf / erfc (`mojo_math`) |
| `Exp` | vectorized fdlibm-style exp (`mojo_math`, <= 1 ulp) |
| `Exp2` | libm `exp2` per lane |
| `Expm1` | vectorized fdlibm-style expm1 (`mojo_math`, <= 1 ulp) |
| `Floor` | libm `floor` per lane |
| `GE` | inline SIMD |
| `GT` | inline SIMD |
| `Gamma` | libm `tgamma` per lane |
| `GammaInc` | uniform expansion for shapes ≥ 1e7, otherwise P(a, x): Cephes igam branches (power series, 1 - continued fraction), Stirling-remainder prefactor; NaN if not converged (`mojo_incomplete`) |
| `GammaIncC` | uniform expansion for shapes ≥ 1e7, otherwise Q(a, x): Cephes igamc branches (continued fraction, small-x series), Stirling-remainder prefactor; NaN if not converged (`mojo_incomplete`) |
| `GammaLn` | vectorized: Chebyshev kernel at the zeros, recurrence, Stirling (`mojo_math`); libm for x <= 0 |
| `Hyp2F1` | own per-lane implementation, Cephes hyp2f1 with compensated direct and Pfaff series, recurrences and Euler and AMS 15.3.6 / 15.3.7 transformations (`mojo_owens_hyp`) |
| `I0` | vectorized I0: Taylor series below abs(x) = 8, fitted polynomial times a scaled exp above (<= 3 ulp) (`mojo_math`) |
| `I0e` | vectorized I0e: Taylor series below abs(x) = 8, fitted polynomial in 8/x above (<= 3 ulp) (`mojo_math`) |
| `I1` | vectorized I1: Taylor series below abs(x) = 8, fitted polynomial times a scaled exp above (<= 4 ulp) (`mojo_math`) |
| `I1e` | vectorized I1e: Taylor series below abs(x) = 8, fitted polynomial in 8/x above (<= 3 ulp) (`mojo_math`) |
| `Identity` | inline SIMD |
| `IntDiv` | libm `floor` / `fmod` per sign case (C backend semantics); integers: exact, zero divisor gives 0 |
| `Invert` | inline SIMD on bools; on integers, in the integer's own width |
| `IsInf` | inline SIMD |
| `IsNan` | inline SIMD |
| `Ive` | vectorized Ive for constant integer orders -2..2 (order checked at compile time), via the I0e / I1e / I2e kernels (`mojo_math`) |
| `J0` | vectorized J0: Taylor series below abs(x) = 1, five zeros factored out to 8, Hankel P, Q above (libm sin, cos per lane) (`mojo_bessel`) |
| `J1` | vectorized J1: Taylor series below abs(x) = 1, five zeros factored out to 8, Hankel P, Q above (libm sin, cos per lane) (`mojo_bessel`) |
| `Jv` | Jv for constant integer orders -50..50 (checked at compile time): the vectorized J0 / J1 kernels for orders 0, +-1, otherwise per lane: series, recurrences and a continued fraction (`mojo_bessel`) |
| `Kve` | vectorized Kve for constant integer or half-integer orders -50..50 (checked at compile time): upward recurrence from K0e, K1e or the closed forms of orders 1/2, 3/2 (`mojo_bessel`) |
| `LE` | inline SIMD |
| `LT` | inline SIMD |
| `Log` | vectorized fdlibm-style log (`mojo_math`, <= 1 ulp) |
| `Log10` | libm `log10` per lane |
| `Log1mexp` | Maechler (2012) piecewise, libm |
| `Log1p` | vectorized fdlibm-style log1p (`mojo_math`, <= 1 ulp) |
| `Log2` | libm `log2` per lane |
| `Maximum` | inline SIMD |
| `Minimum` | inline SIMD |
| `Mod` | libm `fmod`, sign of the divisor (C backend semantics); integers: exact, zero divisor gives 0 |
| `Mul` | inline SIMD |
| `NEQ` | inline SIMD |
| `Neg` | inline SIMD |
| `OR` | inline SIMD on bools; on integers, in the integer's own width |
| `Owens_t` | own per-lane implementation, Patefield-Tandy (SciPy / Boost owens_t): series T1-T4, Gauss rule T5 or T6 by a table on (h, a) (`mojo_owens_hyp`) |
| `PolyGamma` | own per-lane implementation: (-1)^(n+1) n! zeta(n+1, x), compensated sum and Euler-Maclaurin tail; n = 0, 1 use psi, trigamma |
| `Pow` | libm `pow` per lane |
| `Psi` | vectorized psi: Horner kernel on [1, 2), compensated recurrence, asymptotic series; vectorized reflection for x <= 0 (`mojo_math`) |
| `Reciprocal` | inline SIMD |
| `RoundHalfAwayFromZero` | libm `round` per lane |
| `RoundHalfToEven` | libm `rint` per lane |
| `ScalarLoop` | per-lane while loop over the inner scalar graph (finished lanes keep their state); gradients of GammaInc, GammaIncC, BetaInc and Hyp2F1 (differentiated Pfaff series for eligible negative z) |
| `Second` | inline SIMD |
| `Sigmoid` | vectorized fdlibm-style exp (`mojo_math`, <= 1 ulp) (inside formula) |
| `Sign` | inline SIMD |
| `Sin` | libm `sin` per lane |
| `Sinh` | libm `sinh` per lane |
| `Softplus` | vectorized fdlibm-style log1p (`mojo_math`, <= 1 ulp) (inside formula) |
| `Sqr` | inline SIMD |
| `Sqrt` | Mojo `std.math`, SIMD (accuracy-tested, <= 1 ulp) |
| `Sub` | inline SIMD |
| `Switch` | inline SIMD |
| `Tan` | libm `tan` per lane |
| `Tanh` | inline SIMD |
| `TriGamma` | vectorized trigamma: double-double recurrence, asymptotic series; reflection for x <= 0 (`mojo_math`) |
| `TrueDiv` | inline SIMD |
| `Trunc` | libm `trunc` per lane |
| `XOR` | inline SIMD on bools; on integers, in the integer's own width |
