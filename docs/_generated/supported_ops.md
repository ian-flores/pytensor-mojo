| Tensor op | Notes |
|---|---|
| `AdvancedIncSubtensor` | 1-D scatter-add inc_subtensor(a[idx], v); fused as a run-length register accumulator |
| `AdvancedSubtensor` | 1-D gather a[idx]; inlined into fused loops (splat when all lanes share an index) |
| `All` | CAReduce AND; fused as a SIMD bool accumulator |
| `Alloc` | broadcast fill |
| `CheckAndRaise` | CheckParameterValue: failed condition returns status 1 |
| `DimShuffle` | view (transpose, expand, squeeze); no copy |
| `Dot` | 2-D/1-D combinations; mat-vec fused into loops (row dot inlined, X^T w accumulated, also through broadcast-dim views); otherwise SIMD dot / axpy loops, no BLAS |
| `Elemwise` | N-d broadcasting; 1-D loops fused with producers/consumers and emitted as SIMD (W=8) + scalar tail |
| `Join` | any constant axis, N-d inputs (copies into strided views) |
| `MakeVector` | bool vectors folded into All; float vectors materialized |
| `Reshape` | static target shape (constant or -1); zero-copy view of C-contiguous input, else one copy; lifted through elementwise chains before fusion |
| `ScalarFromTensor` | view |
| `Subtensor` | view, constant integer index or slice (step 1; other constant steps when the dim length is known at codegen) |
| `Sum` | all axes or given axes; fused as a SIMD accumulator when it consumes a 1-D loop |
| `TensorFromScalar` | view |
| `AdvancedSubtensor / AdvancedIncSubtensor (N-d)` | int index arrays of any rank (0-d included) broadcast together, consecutive or separated by full slices (NumPy placement); get, set and inc, duplicates accumulate; constant indices on every dim become a fused 1-D gather, row gathers x[idx] are read in place and row scatter-adds fuse with their Elemwise producer (`ndcodegen_ext`, `fusion_rewrites`) |
| `All (N-d)` | AND over a materialized bool array of ndim >= 2 (`ndcodegen_ext`) |
| `AllocDiag` | zero matrix with a 1-D diagonal, any offset (`ndcodegen_ext`) |
| `AllocEmpty` | zero-filled workspace (`ndcodegen_ext`) |
| `CAReduce[AND] (some axes)` | all() over some axes, as a packed 0/1 buffer (`ndcodegen_ext`) |
| `CAReduce[Maximum/Minimum]` | max / min over all or some axes (`ndcodegen_ext`) |
| `CAReduce[Mul/MulWithoutZeros]` | prod over all or some axes; the zero-skipping product of Prod's gradient (`ndcodegen_ext`) |
| `CAReduce[OR]` | any() over all axes (`ndcodegen_scan`) |
| `Cholesky` | unblocked left-looking Cholesky, lower or upper; NaN factor when not positive definite, as PyTensor (`ndcodegen_ext`) |
| `CumOp` | cumsum / cumprod along one axis or flattened (`ndcodegen_ext`) |
| `DeepCopyOp` | view (`ndcodegen_ext`) |
| `ExtractDiag` | strided view, any offset and axis pair (`ndcodegen_ext`) |
| `IncSubtensor` | set/inc into a copy of the base, constant int indices and constant slices (`ndcodegen_ext`) |
| `OpFromGraph` | inlined when every inner op is supported (`ndcodegen_ext`) |
| `Scan` | static n_steps, float64 states: sequences, sit-sot, mit-sot, mit-mot (gradient scans), nit-sot, non-sequences; inner graph emitted as the loop body (`ndcodegen_scan`) |
| `SolveTriangular` | forward / back substitution, lower or upper, unit diagonal, 1 or 2-D `b`; NaN on a zero pivot (`ndcodegen_ext`) |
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
| `Cast` | inline SIMD: to int truncates (libm `trunc`), narrow ints wrap, float32 rounds, bool is != 0 |
| `Ceil` | libm `ceil` per lane |
| `Clip` | inline SIMD |
| `Cos` | libm `cos` per lane |
| `Cosh` | libm `cosh` per lane |
| `EQ` | inline SIMD |
| `Erf` | vectorized fdlibm erf, pieces selected per lane (`mojo_math`) |
| `Erfc` | vectorized fdlibm erfc, pieces selected per lane, double-double where erfc is small (`mojo_math`) |
| `Erfcx` | vectorized erfcx: exp(x^2) erfc(x) below 0.25, fitted polynomial to 1.25, fdlibm erfc rationals with the x^2 terms cancelled, asymptotic series (`mojo_math`) |
| `Exp` | vectorized fdlibm-style exp (`mojo_math`, <= 1 ulp) |
| `Expm1` | vectorized fdlibm-style expm1 (`mojo_math`, <= 1 ulp) |
| `Floor` | libm `floor` per lane |
| `GE` | inline SIMD |
| `GT` | inline SIMD |
| `GammaLn` | vectorized: Chebyshev kernel at the zeros, recurrence, Stirling (`mojo_math`); libm for x <= 0 |
| `Identity` | inline SIMD |
| `IntDiv` | libm `floor` / `fmod` per sign case (C backend semantics); integers: exact, zero divisor gives 0 |
| `Invert` | inline SIMD on bools; on integers, in the integer's own width |
| `IsInf` | inline SIMD |
| `IsNan` | inline SIMD |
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
| `Pow` | libm `pow` per lane |
| `Psi` | vectorized psi: Horner kernel on [1, 2), compensated recurrence, asymptotic series; vectorized reflection for x <= 0 (`mojo_math`) |
| `Reciprocal` | inline SIMD |
| `RoundHalfAwayFromZero` | libm `round` per lane |
| `RoundHalfToEven` | libm `rint` per lane |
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
| `Tanh` | libm `tanh` per lane |
| `TrueDiv` | inline SIMD |
| `Trunc` | libm `trunc` per lane |
| `XOR` | inline SIMD on bools; on integers, in the integer's own width |
