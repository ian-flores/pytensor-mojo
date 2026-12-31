# One conditional half-sweep for the pinned ten-factor MovieLens example.
# Rows of X are contiguous. Offsets index the observed entries in each row.
from std.collections import Array
from std.math import isfinite, sqrt

comptime K = 10
comptime F = Pointer[Float64, MutAnyOrigin]
comptime I = Pointer[Int64, MutAnyOrigin]


@export
def pmf_update(
    n: Int64, offsets: I, indices: I, ratings: F,
    prior: Float64, alpha: Float64, rho: Float64,
    x: F, other: F, noise: F,
) abi("C") -> Int32:
    var sd = sqrt(1.0 - rho * rho)
    for i in range(Int(n)):
        var gram = Array[Float64, K * K](fill=0.0)
        var b = Array[Float64, K](fill=0.0)
        var lo = Int(offsets[unsafe_offset=i])
        var hi = Int(offsets[unsafe_offset=i + 1])
        for obs in range(lo, hi):
            var y = ratings[unsafe_offset=obs]
            var z = other.unsafe_offset(K * Int(indices[unsafe_offset=obs]))
            comptime for j in range(K):
                var a = z[unsafe_offset=j]
                b[j] += a * y
                comptime for k in range(j + 1):
                    gram[j * K + k] += a * z[unsafe_offset=k]

        # L L^T = prior * I + alpha * Z^T Z. Overwrite the lower triangle.
        # Solve L b = alpha * Z^T y and combine with the Gaussian innovation.
        var rhs = Array[Float64, K](fill=0.0)
        comptime for j in range(K):
            var t = alpha * b[j]
            comptime for k in range(j + 1):
                var p = alpha * gram[j * K + k]
                comptime for h in range(k):
                    p -= gram[j * K + h] * gram[k * K + h]
                comptime if k == j:
                    var diag = sqrt(p + prior)
                    gram[j * K + j] = diag
                    b[j] = t / diag
                else:
                    var c = p / gram[k * K + k]
                    gram[j * K + k] = c
                    t -= c * b[k]
            rhs[j] = (1.0 - rho) * b[j] + sd * noise[unsafe_offset=i * K + j]

        # x' = rho*x + L^{-T} rhs. Use the solved vector, not x', in the solve.
        comptime for r in range(K):
            comptime j = K - 1 - r
            var t = rhs[j]
            comptime for k in range(j + 1, K):
                t -= gram[k * K + j] * rhs[k]
            rhs[j] = t / gram[j * K + j]
            var out = rho * x[unsafe_offset=i * K + j] + rhs[j]
            if not isfinite(out):
                return 1
            x[unsafe_offset=i * K + j] = out
    return 0
