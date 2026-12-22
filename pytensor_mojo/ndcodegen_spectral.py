"""Emit real float64 symmetric eigendecomposition and SVD in Mojo.

Use local Mojo functions so that the compiler sees the numerical loops only
for graphs that use them. Pointers refer to the ndcodegen per-call arena.
"""

from . import ndcodegen as nd
from .ndcodegen_ext import (
    _T,
    _cho_factor_emit,
    _materialize,
    _nan_if,
    _sdim,
    _tri_inplace,
)


def _function(cg, name, source):
    """Give an emitted local Mojo function a unique name, including inside Blockwise."""
    fn = cg.fresh(name)
    for line in source.strip().replace("def kernel", f"def {fn}").splitlines():
        cg.emit(line)
    return fn


# Orthogonal rotation diagonalizing [[a,b],[b,d]]. Use the smaller root of
# t^2 + 2*tau*t - 1 = 0, avoiding cancellation and overflow in tau^2.
_ROTATION = """
    def tangent(a: Float64, b: Float64, d: Float64) -> Float64:
        var tau = (d - a) / (2.0 * b)
        if abs(tau) > 1.0e150:
            return 0.5 / tau
        var t = 1.0 / (abs(tau) + sqrt(1.0 + tau * tau))
        return -t if tau < 0.0 else t
"""

_EIGH = """
def kernel[o: MutOrigin](
    w: Pointer[Float64, o], n: Int, vectors: Bool
) -> Bool:
""" + _ROTATION + """
    var a = w.unsafe_offset(n)
    var v = a.unsafe_offset(n*n) if vectors else a
    var scale = Float64(0.0)
    for i in range(n):
        for j in range(n):
            var x = abs(a[unsafe_offset=i*n+j])
            if not Bool(x < POS_INF):
                return False
            scale = max(scale, x)
            if vectors:
                v[unsafe_offset=i*n+j] = 1.0 if i == j else 0.0
    if scale == 0.0:
        scale = 1.0
    for i in range(n*n):
        a[unsafe_offset=i] /= scale

    var converged = False
    for sweep in range(80):
        var changed = False
        for p in range(n):
            for q in range(p+1, n):
                var app = a[unsafe_offset=p*n+p]
                var aqq = a[unsafe_offset=q*n+q]
                var apq = a[unsafe_offset=p*n+q]
                if abs(apq) <= 2.220446049250313e-16 * (abs(app) + abs(aqq)):
                    continue
                changed = True
                var t = tangent(app, apq, aqq)
                var c = 1.0 / sqrt(1.0 + t*t)
                var s = t*c
                a[unsafe_offset=p*n+p] = app - t*apq
                a[unsafe_offset=q*n+q] = aqq + t*apq
                a[unsafe_offset=p*n+q] = 0.0
                a[unsafe_offset=q*n+p] = 0.0
                for i in range(n):
                    if i != p and i != q:
                        var x = a[unsafe_offset=i*n+p]
                        var y = a[unsafe_offset=i*n+q]
                        a[unsafe_offset=i*n+p] = c*x - s*y
                        a[unsafe_offset=p*n+i] = c*x - s*y
                        a[unsafe_offset=i*n+q] = s*x + c*y
                        a[unsafe_offset=q*n+i] = s*x + c*y
                    if vectors:
                        var x = v[unsafe_offset=i*n+p]
                        var y = v[unsafe_offset=i*n+q]
                        v[unsafe_offset=i*n+p] = c*x - s*y
                        v[unsafe_offset=i*n+q] = s*x + c*y
        if not changed:
            converged = True
            break
    if not converged:
        return False

    for i in range(n):
        w[unsafe_offset=i] = a[unsafe_offset=i*n+i] * scale
    for i in range(n):
        var p = i
        for j in range(i+1, n):
            if w[unsafe_offset=j] < w[unsafe_offset=p]:
                p = j
        if i != p:
            var tmp = w[unsafe_offset=i]
            w[unsafe_offset=i] = w[unsafe_offset=p]
            w[unsafe_offset=p] = tmp
            if vectors:
                for j in range(n):
                    var x = v[unsafe_offset=j*n+i]
                    v[unsafe_offset=j*n+i] = v[unsafe_offset=j*n+p]
                    v[unsafe_offset=j*n+p] = x
    return True
"""


def eigh(cg, node):
    """Mirror the selected triangle, reduce A v = w B v if needed, then diagonalize."""
    a = node.inputs[0]
    A = _materialize(cg, a)
    n = _sdim(a, A, 0)
    lower = node.op.lower
    vectors = len(node.outputs) == 2
    if not lower:
        A = _T(A)
    fn = _function(cg, "eigh", _EIGH)
    # Pass one workspace pointer to the kernel. Mojo tracks the whole static
    # arena as one mutable origin, including disjoint slices of its stack array.
    nn = nd._mul(n, n)
    w = cg.alloc("float64", [f"({n}) + {2 if vectors else 1} * ({nn})"])
    X = cg.fresh("x")
    cg.emit(f"var {X} = {w}.unsafe_offset({n})")
    Xb = nd.Buf(X, "float64", [n, n], [n, "1"])
    if vectors:
        V = cg.fresh("v")
        cg.emit(f"var {V} = {X}.unsafe_offset({nn})")
        Vb = nd.Buf(V, "float64", [n, n], [n, "1"])
    ok, i, j = cg.fresh("ok"), cg.fresh("i"), cg.fresh("j")
    cg.emit(f"var {ok} = ({A.shape[0]} == {A.shape[1]})")
    generalized = len(node.inputs) == 2
    if generalized:
        B = _materialize(cg, node.inputs[1])
        L, Lb, posdef = _cho_factor_emit(cg, B, n, lower)
        cg.emit(f"{ok} = {ok} and {posdef}")
        # An infinite diagonal gives a positive Cholesky pivot, but dividing
        # by it would produce a zero, unnormalizable generalized eigenvector.
        cg.emit(f"for {i} in range({n}):")
        cg.emit(f"    {ok} = {ok} and Bool({L}[unsafe_offset={Lb.index([i, i])}] < POS_INF)")
    cg.emit(f"if {ok}:")
    cg.ind += 1
    cg.emit(f"for {i} in range({n}):")
    cg.emit(f"    for {j} in range({i} + 1):")
    cg.emit(f"        {X}[unsafe_offset={Xb.index([i, j])}] = {cg.scalar_of(A, [i, j])}")
    cg.emit(f"        {X}[unsafe_offset={Xb.index([j, i])}] = {X}[unsafe_offset={Xb.index([i, j])}]")
    if generalized:
        # L^-1 (L^-1 A)^T = L^-1 A L^-T. Only roundoff breaks symmetry.
        _tri_inplace(cg, X, Xb, L, Lb, n, n, lower=True, unit=False)
        tmp = cg.fresh("s")
        cg.emit(f"for {i} in range({n}):")
        cg.emit(f"    for {j} in range({i}):")
        cg.emit(f"        var {tmp} = {X}[unsafe_offset={Xb.index([i, j])}]")
        cg.emit(f"        {X}[unsafe_offset={Xb.index([i, j])}] = {X}[unsafe_offset={Xb.index([j, i])}]")
        cg.emit(f"        {X}[unsafe_offset={Xb.index([j, i])}] = {tmp}")
        _tri_inplace(cg, X, Xb, L, Lb, n, n, lower=True, unit=False)
    cg.emit(f"{ok} = {fn}({w}, {n}, {vectors})")
    if generalized and vectors:
        cg.emit(f"if {ok}:")
        cg.ind += 1
        _tri_inplace(cg, V, Vb, L, _T(Lb), n, n, lower=False, unit=False)
        cg.ind -= 1
    cg.ind -= 1
    _nan_if(cg, f"not {ok}", w, n)
    cg.vals[node.outputs[0]] = nd.Buf(w, "float64", [n], ["1"])
    if vectors:
        _nan_if(cg, f"not {ok}", V, nd._mul(n, n))
        cg.vals[node.outputs[1]] = Vb


# Work on k contiguous columns of the taller of A and A.T, stored as rows
# of z. Rotations orthogonalize those columns directly (no Gram matrix).
# r accumulates the matching rotations from the identity, also by rows.
_SVD = """
def kernel[o: MutOrigin](
    w: Pointer[Float64, o], k: Int, d: Int, vectors: Bool, full: Bool
) -> Bool:
""" + _ROTATION + """
    def norm(x: Pointer[Float64, _], n: Int) -> Float64:
        var peak = Float64(0.0)
        for i in range(n):
            peak = max(peak, abs(x[unsafe_offset=i]))
        # A subnormal residual cannot sustain relative orthogonalization.
        if peak < 2.2250738585072014e-308:
            return 0.0
        var ss = Float64(0.0)
        for i in range(n):
            var y = x[unsafe_offset=i] / peak
            ss += y*y
        return peak * sqrt(ss)

    var z = w.unsafe_offset(k)
    var r = z.unsafe_offset(d*(d if full else k)) if vectors else z
    var scale = Float64(0.0)
    for i in range(k*d):
        var x = abs(z[unsafe_offset=i])
        if not Bool(x < POS_INF):
            return False
        scale = max(scale, x)
    if scale == 0.0:
        scale = 1.0
    for i in range(k*d):
        z[unsafe_offset=i] /= scale
    if vectors:
        for i in range(k):
            for j in range(k):
                r[unsafe_offset=i*k+j] = 1.0 if i == j else 0.0

    var converged = False
    for sweep in range(80):
        var changed = False
        for p in range(k):
            for q in range(p+1, k):
                var np = norm(z.unsafe_offset(p*d), d)
                var nq = norm(z.unsafe_offset(q*d), d)
                if np == 0.0 or nq == 0.0:
                    continue
                var dot = Float64(0.0)
                for i in range(d):
                    dot += (z[unsafe_offset=p*d+i]/np) * (z[unsafe_offset=q*d+i]/nq)
                if abs(dot) <= 1.7763568394002505e-15:
                    continue
                var a = np / max(np, nq)
                var b = nq / max(np, nq)
                var off = a*b*dot
                if off == 0.0:
                    continue
                changed = True
                var t = tangent(a*a, off, b*b)
                var c = 1.0 / sqrt(1.0 + t*t)
                var s = t*c
                for i in range(d):
                    var x = z[unsafe_offset=p*d+i]
                    var y = z[unsafe_offset=q*d+i]
                    z[unsafe_offset=p*d+i] = c*x - s*y
                    z[unsafe_offset=q*d+i] = s*x + c*y
                if vectors:
                    for i in range(k):
                        var x = r[unsafe_offset=p*k+i]
                        var y = r[unsafe_offset=q*k+i]
                        r[unsafe_offset=p*k+i] = c*x - s*y
                        r[unsafe_offset=q*k+i] = s*x + c*y
        if not changed:
            converged = True
            break
    if not converged:
        return False

    for i in range(k):
        w[unsafe_offset=i] = norm(z.unsafe_offset(i*d), d)
    for i in range(k):
        var p = i
        for j in range(i+1, k):
            if w[unsafe_offset=j] > w[unsafe_offset=p]:
                p = j
        if p != i:
            var tmp = w[unsafe_offset=i]
            w[unsafe_offset=i] = w[unsafe_offset=p]
            w[unsafe_offset=p] = tmp
            if vectors:
                for j in range(d):
                    var x = z[unsafe_offset=i*d+j]
                    z[unsafe_offset=i*d+j] = z[unsafe_offset=p*d+j]
                    z[unsafe_offset=p*d+j] = x
                for j in range(k):
                    var x = r[unsafe_offset=i*k+j]
                    r[unsafe_offset=i*k+j] = r[unsafe_offset=p*k+j]
                    r[unsafe_offset=p*k+j] = x
    if vectors:
        for i in range(d if full else k):
            var length = w[unsafe_offset=i] if i < k else Float64(0.0)
            if length == 0.0:
                # A zero singular value or a full null space needs a basis.
                # Pick the least represented axis, then reorthogonalize.
                var best = POS_INF
                var axis = 0
                for j in range(d):
                    var used = Float64(0.0)
                    for p in range(i):
                        var x = z[unsafe_offset=p*d+j]
                        used += x*x
                    if used < best:
                        best = used
                        axis = j
                for j in range(d):
                    z[unsafe_offset=i*d+j] = 1.0 if j == axis else 0.0
                for attempt in range(2):
                    for p in range(i):
                        var dot = Float64(0.0)
                        for j in range(d):
                            dot += z[unsafe_offset=i*d+j] * z[unsafe_offset=p*d+j]
                        for j in range(d):
                            z[unsafe_offset=i*d+j] -= dot * z[unsafe_offset=p*d+j]
                length = norm(z.unsafe_offset(i*d), d)
                if not Bool(length > 0.0):
                    return False
            for j in range(d):
                z[unsafe_offset=i*d+j] /= length
    for i in range(k):
        w[unsafe_offset=i] *= scale
    return True
"""


def svd(cg, node):
    """Use the two outputs directly as transposed U and V workspaces.

    For wide inputs, solve the transposed problem with their roles reversed.
    For singular values only the workspace is m*n, even in full mode.
    """
    a = node.inputs[0]
    A = _materialize(cg, a)
    m, n = (_sdim(a, A, axis) for axis in (0, 1))
    k, d = f"min({m}, {n})", f"max({m}, {n})"
    vectors, full = bool(node.op.compute_uv), bool(node.op.full_matrices)
    fn = _function(cg, "svd", _SVD)
    zsize = nd._mul(d, d if vectors and full else k)
    rsize = nd._mul(k, k) if vectors else "0"
    w = cg.alloc("float64", [f"{k} + ({zsize}) + ({rsize})"])
    z = cg.fresh("z")
    cg.emit(f"var {z} = {w}.unsafe_offset({k})")
    if vectors:
        ucols, vrows = (m, n) if full else (k, k)
        U, Vt, r = cg.fresh("u"), cg.fresh("v"), cg.fresh("r")
        cg.emit(f"var {r} = {z}.unsafe_offset({zsize})")
        cg.emit(f"var {U} = {z} if {m} >= {n} else {r}")
        cg.emit(f"var {Vt} = {r} if {m} >= {n} else {z}")
    i, j = cg.fresh("i"), cg.fresh("j")
    cg.emit(f"for {i} in range({k}):")
    cg.emit(f"    for {j} in range({d}):")
    x, xt = cg.scalar_of(A, [i, j]), cg.scalar_of(A, [j, i])
    cg.emit(f"        {z}[unsafe_offset={i}*{d}+{j}] = {xt} if {m} >= {n} else {x}")
    ok = cg.fresh("ok")
    cg.emit(f"var {ok} = {fn}({w}, {k}, {d}, {vectors}, {full})")
    _nan_if(cg, f"not {ok}", w, k)
    cg.vals[node.outputs[int(vectors)]] = nd.Buf(w, "float64", [k], ["1"])
    if vectors:
        _nan_if(cg, f"not {ok}", U, nd._mul(m, ucols))
        _nan_if(cg, f"not {ok}", Vt, nd._mul(vrows, n))
        cg.vals[node.outputs[0]] = nd.Buf(U, "float64", [m, ucols], ["1", m])
        cg.vals[node.outputs[2]] = nd.Buf(Vt, "float64", [vrows, n], [n, "1"])
