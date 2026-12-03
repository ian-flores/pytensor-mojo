"""Extension ops for ``ndcodegen`` (added by the posteriordb sweep).

Kept in a separate module so that adding ops does not touch the existing dispatch in
``ndcodegen.Codegen.node``. ``ndcodegen`` consults this module in three places:

- ``Codegen.node`` calls :func:`claims` first and, when it returns True, :func:`emit`;
- ``Codegen.scalar_expr`` merges :func:`scalar_table` into its scalar-op table;
- ``missing_ops`` treats claimed nodes and :func:`scalar_table` ops as supported.

Ops handled here:

- ``IncSubtensor`` / ``SetSubtensor`` with constant integer indices and constant slices
  (the gradient of ``beta[i]``, ``x[a:b]`` and PyMC's ordered transform);
- ``Subtensor`` with a non-unit constant step (``x[::-1]``, the gradient of ``cumsum``) on
  static dims; unit-step Subtensor stays in ``ndcodegen``;
- ``CumOp`` (cumsum / cumprod) along one axis or flattened;
- ``AllocEmpty`` (zero-filled workspace);
- ``SpecifyShape`` (a no-op view);
- ``CAReduce`` with ``Maximum`` / ``Minimum`` (``max`` / ``min``, used by ``logsumexp``);
- ``All`` over a materialized N-d (ndim >= 2) bool array, e.g. the parameter check of a
  Bernoulli likelihood with matrix-shaped data (1-D ``All`` is fused by ``ndcodegen``);
- the scalar op ``Second`` (``second(a, b) = b`` broadcast to ``a``).

Linear algebra (Phase 9; MvNormal, LKJCholeskyCov, exact GPs), core 2-D ops only (no
``Blockwise`` batch dims), float64, unblocked algorithms:

- ``Cholesky`` (lower or upper): left-looking Cholesky-Crout with a division per entry. A
  non-positive or NaN pivot fills the whole factor with NaN, which is what PyTensor's
  ``perform`` does when LAPACK ``potrf`` reports ``info != 0``;
- ``SolveTriangular`` (lower / upper, unit diagonal, ``b_ndim`` 1 or 2): forward or back
  substitution. An exactly zero diagonal entry fills the result with NaN (LAPACK ``trtrs``
  ``info > 0``);
- ``ExtractDiag`` (any offset and axis pair), as a strided view, and ``AllocDiag`` (1-D input);
- ``AdvancedSubtensor`` / ``AdvancedIncSubtensor`` / ``AdvancedSetSubtensor`` with 1-D integer
  index arrays on consecutive dims and full slices elsewhere, beyond the 1-D gather /
  scatter-add that ``ndcodegen`` fuses (``x[idx, idx]`` diagonals, row gathers, PyMC's
  ``fill_triangular``);
- ``OpFromGraph`` (inlined when every inner op is supported) and ``DeepCopyOp`` (a view);
- the scalar op ``Clip``.

Sorting (issue #25): ``SortOp`` / ``ArgSortOp`` along one constant axis (``axis=None`` is a
flatten before the op, so it arrives here as axis 0), float64 or integer input. Each row is
sorted by a stable bottom-up merge sort of an index permutation, NaN last, so ``sort`` matches
NumPy for every ``kind`` and ``argsort`` matches NumPy's stable order (``kind="stable"``, and
``"quicksort"`` whenever the row has no ties). The gradient of ``sort`` (argsort of the
argsort, then advanced indexing) uses the same kernel.
"""
from __future__ import annotations

import os

import numpy as np
from pytensor.compile.builders import OpFromGraph
from pytensor.compile.ops import DeepCopyOp
from pytensor.graph.basic import Constant
from pytensor.scalar import basic as ps
from pytensor.tensor.basic import AllocDiag, AllocEmpty, ExtractDiag
from pytensor.tensor.elemwise import CAReduce
from pytensor.tensor.math import MulWithoutZeros
from pytensor.tensor.extra_ops import CumOp
from pytensor.tensor.shape import SpecifyShape
from pytensor.tensor.sort import ArgSortOp, SortOp
from pytensor.tensor.linalg.decomposition.cholesky import Cholesky
from pytensor.tensor.linalg.solvers.triangular import SolveTriangular
from pytensor.tensor import subtensor as _st
from pytensor.tensor.subtensor import (AdvancedIncSubtensor, AdvancedSubtensor, IncSubtensor, Subtensor,
                                       indices_from_subtensor)

AdvancedSubtensor1 = getattr(_st, "AdvancedSubtensor1", AdvancedSubtensor)
AdvancedIncSubtensor1 = getattr(_st, "AdvancedIncSubtensor1", AdvancedIncSubtensor)

# Set PYTENSOR_MOJO_NO_EXT=1 to disable every op in this module (baseline census).
DISABLED = os.environ.get("PYTENSOR_MOJO_NO_EXT", "0") == "1"

# Tensor ops handled here, with a note for the generated docs table.
TENSOR_NOTES = {
    "IncSubtensor": "set/inc into a copy of the base, constant int indices and constant slices (`ndcodegen_ext`)",
    "Subtensor (stepped)": "non-unit constant step on static dims, as a strided view (`ndcodegen_ext`)",
    "CumOp": "cumsum / cumprod along one axis or flattened (`ndcodegen_ext`)",
    "AllocEmpty": "zero-filled workspace (`ndcodegen_ext`)",
    "SpecifyShape": "no-op view (`ndcodegen_ext`)",
    "CAReduce[Maximum/Minimum]": "max / min over all or some axes (`ndcodegen_ext`)",
    "CAReduce[AND] (some axes)": "all() over some axes, as a packed 0/1 buffer (`ndcodegen_ext`)",
    "CAReduce[Mul/MulWithoutZeros]": "prod over all or some axes; the zero-skipping product of Prod's gradient (`ndcodegen_ext`)",
    "All (N-d)": "AND over a materialized bool array of ndim >= 2 (`ndcodegen_ext`)",
    "Cholesky": "unblocked left-looking Cholesky, lower or upper; NaN factor when not positive definite, as PyTensor (`ndcodegen_ext`)",
    "SolveTriangular": "forward / back substitution, lower or upper, unit diagonal, 1 or 2-D `b`; NaN on a zero pivot (`ndcodegen_ext`)",
    "ExtractDiag": "strided view, any offset and axis pair (`ndcodegen_ext`)",
    "AllocDiag": "zero matrix with a 1-D diagonal, any offset (`ndcodegen_ext`)",
    "AdvancedSubtensor / AdvancedIncSubtensor (N-d)": "int index arrays of any rank (0-d included) broadcast together, consecutive or separated by full slices (NumPy placement); get, set and inc, duplicates accumulate; constant indices on every dim become a fused 1-D gather, row gathers x[idx] are read in place and row scatter-adds fuse with their Elemwise producer (`ndcodegen_ext`, `fusion_rewrites`)",
    "OpFromGraph": "inlined when every inner op is supported (`ndcodegen_ext`)",
    "DeepCopyOp": "view (`ndcodegen_ext`)",
    "SortOp": "sort along one axis (axis=None flattens first), float64 or int input, NaN last; stable merge sort (`ndcodegen_ext`)",
    "ArgSortOp": "argsort along one axis, NumPy's stable order (ties keep input order), NaN last; also the gradient of sort (`ndcodegen_ext`)",
}

# ------------------------------------------------------------------ scalar ops
_SCALAR = {
    ps.Second: lambda w: (lambda a, b: b),
    # clip(x, lo, hi) = x < lo ? lo : (x > hi ? hi : x), as PyTensor's C code (NaN x stays NaN)
    ps.Clip: lambda w: (lambda x, lo, hi: f"{x}.lt({lo}).select({lo}, {x}.gt({hi}).select({hi}, {x}))"),
}


def scalar_table(w):
    """Extra scalar-op templates, keyed by PyTensor scalar op class (same shape as ``_sop_table``)."""
    if DISABLED:
        return {}
    return {cls: f(w) for cls, f in _SCALAR.items()}


# ------------------------------------------------------------------ claiming
def _const_int(v):
    if v is None:
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, Constant):
        return int(v.data)
    try:
        return int(v)
    except TypeError:
        return None


def _indices_static(x, idx):
    """True if every index is a constant int or a slice of constants (None allowed)."""
    for it in idx:
        if isinstance(it, slice):
            for b in (it.start, it.stop, it.step):
                if b is not None and _const_int(b) is None:
                    return False
        elif _const_int(it) is None:
            return False
    return True


def _has_step(idx):
    return any(isinstance(it, slice) and _const_int(it.step) not in (None, 1) for it in idx)


def _stepped_dims_static(x, idx):
    return all(x.type.shape[d] is not None for d, it in enumerate(idx)
               if isinstance(it, slice) and _const_int(it.step) not in (None, 1))


def claims(node) -> bool:
    """Whether this module emits ``node`` (checked before ``ndcodegen``'s own dispatch)."""
    if DISABLED:
        return False
    op = node.op
    if isinstance(op, Cholesky):
        return node.inputs[0].type.ndim == 2 and node.inputs[0].type.dtype == "float64"
    if isinstance(op, SolveTriangular):
        a, b = node.inputs
        return a.type.ndim == 2 and b.type.ndim == op.b_ndim and a.type.dtype == b.type.dtype == "float64"
    if isinstance(op, ExtractDiag):
        return node.inputs[0].type.ndim >= 2
    if isinstance(op, AllocDiag):
        return node.inputs[0].type.ndim == 1 and node.inputs[0].type.dtype == "float64"
    if isinstance(op, DeepCopyOp):
        return True
    if isinstance(op, OpFromGraph):
        return _ofg_ok(op)
    if isinstance(op, (AdvancedSubtensor, AdvancedSubtensor1)):
        return _adv_claims(node, inc=False)
    if isinstance(op, (AdvancedIncSubtensor, AdvancedIncSubtensor1)):
        return _adv_claims(node, inc=True)
    if isinstance(op, IncSubtensor):
        idx = indices_from_subtensor(node.inputs[2:], op.idx_list)
        x = node.inputs[0]
        return x.type.dtype == "float64" and _indices_static(x, idx) and _stepped_dims_static(x, idx)
    if isinstance(op, Subtensor):
        idx = indices_from_subtensor(node.inputs[1:], op.idx_list)
        x = node.inputs[0]
        return _has_step(idx) and _indices_static(x, idx) and _stepped_dims_static(x, idx)
    if isinstance(op, CumOp):
        return op.mode in ("add", "mul") and node.inputs[0].type.dtype == "float64"
    if isinstance(op, AllocEmpty):
        return op.dtype == "float64"
    if isinstance(op, SpecifyShape):
        return True
    if isinstance(op, (SortOp, ArgSortOp)):
        dt = node.inputs[0].type.dtype
        return isinstance(op.axis, (int, np.integer)) and (dt == "float64" or dt.startswith(("int", "uint")))
    if isinstance(op, CAReduce) and isinstance(op.scalar_op, (ps.Maximum, ps.Minimum, ps.Mul, MulWithoutZeros)):
        return node.inputs[0].type.dtype == "float64"
    if isinstance(op, CAReduce) and isinstance(op.scalar_op, ps.AND):
        x = node.inputs[0]
        partial = op.axis is not None and len(op.axis) < x.type.ndim
        return partial or (x.type.ndim >= 2 and (op.axis is None or len(op.axis) == x.type.ndim))
    return False


def emit(cg, node):
    op = node.op
    if isinstance(op, Cholesky):
        return _cholesky(cg, node)
    if isinstance(op, SolveTriangular):
        return _solve_triangular(cg, node)
    if isinstance(op, ExtractDiag):
        return _extract_diag(cg, node)
    if isinstance(op, AllocDiag):
        return _alloc_diag(cg, node)
    if isinstance(op, DeepCopyOp):
        cg.vals[node.outputs[0]] = cg.vals[node.inputs[0]]
        return None
    if isinstance(op, OpFromGraph):
        return _inline_ofg(cg, node)
    if isinstance(op, (AdvancedSubtensor, AdvancedSubtensor1, AdvancedIncSubtensor, AdvancedIncSubtensor1)):
        return _advanced(cg, node)
    if isinstance(op, IncSubtensor):
        return _inc_subtensor(cg, node)
    if isinstance(op, Subtensor):
        return _stepped_subtensor(cg, node)
    if isinstance(op, CumOp):
        return _cumop(cg, node)
    if isinstance(op, AllocEmpty):
        return _alloc_empty(cg, node)
    if isinstance(op, SpecifyShape):
        cg.vals[node.outputs[0]] = cg.vals[node.inputs[0]]
        return None
    if isinstance(op, (SortOp, ArgSortOp)):
        return _sort(cg, node)
    if isinstance(op, CAReduce) and isinstance(op.scalar_op, ps.AND):
        return _reduce_all_nd(cg, node)
    if isinstance(op, CAReduce):
        return _reduce_maxmin(cg, node)
    raise NotImplementedError(f"ndcodegen_ext: {op}")


# ------------------------------------------------------------------ helpers
def _nd():
    from . import ndcodegen as nd
    return nd


def _materialize(cg, var):
    """Return a Buf for ``var`` (Scal / Bcast values are written into a fresh buffer)."""
    nd = _nd()
    val = cg.vals[var]
    if isinstance(val, nd.Buf):
        return val
    shape = ["1"] * var.type.ndim
    ptr = cg.alloc("float64", shape)
    b = nd.Buf(ptr, "float64", shape, cg.c_strides(shape))
    cg.copy_into(b, val, shape)
    return b


def _view(cg, val, x, idx):
    """(shape, strides, offset) of ``val[idx]`` for constant indices; ``val`` is a Buf of ``x``."""
    nd = _nd()
    shape, st, off = [], [], val.offset
    d = 0
    for it in idx:
        n = val.shape[d]
        stride = val.strides[d]
        if isinstance(it, slice):
            start, stop, step = (_const_int(b) for b in (it.start, it.stop, it.step))
            if step in (None, 1):
                s0 = "0" if start is None else (str(start) if start >= 0 else f"({n} - {-start})")
                s1 = n if stop is None else (str(stop) if stop >= 0 else f"({n} - {-stop})")
                if x.type.shape[d] is not None:
                    a, b, _ = slice(start, stop, 1).indices(int(x.type.shape[d]))
                    s0, s1 = str(a), str(max(b, a))
                off = nd._add(off, nd._mul(s0, stride))
                shape.append(f"({s1} - {s0})" if s0 != "0" else s1)
                st.append(stride)
            else:
                ns = int(x.type.shape[d])
                a, b, s = slice(start, stop, step).indices(ns)
                length = len(range(a, b, s))
                off = nd._add(off, nd._mul(str(a), stride))
                shape.append(str(length))
                st.append(nd._mul(f"({s})", stride))
        else:
            i = _const_int(it)
            ie = str(i) if i >= 0 else f"({n} - {-i})"
            off = nd._add(off, nd._mul(ie, stride))
        d += 1
    shape += list(val.shape[d:])
    st += list(val.strides[d:])
    return shape, st, off


def _loop(cg, shape):
    idx = [cg.fresh("j") for _ in shape]
    for ix, n in zip(idx, shape):
        cg.emit(f"for {ix} in range({n}):")
        cg.ind += 1
    return idx


def _src_expr(cg, yvar, yval, out_ndim, idx):
    """Read ``y`` broadcast to the view's shape at loop indices ``idx``."""
    nd = _nd()
    if not isinstance(yval, nd.Buf):
        return cg.scalar_of(yval)
    pad = out_ndim - yval.ndim
    own = idx[pad:]
    use = ["0" if yvar.type.shape[d] == 1 else i for d, i in enumerate(own)]
    return cg.scalar_of(yval, use)


# ------------------------------------------------------------------ ops
def _inc_subtensor(cg, node):
    nd = _nd()
    x, y = node.inputs[:2]
    idx = indices_from_subtensor(node.inputs[2:], node.op.idx_list)
    xb = _materialize(cg, x)
    shape = [str(s) if s is not None else e for s, e in zip(x.type.shape, xb.shape)]
    ptr = cg.alloc("float64", shape)
    out = nd.Buf(ptr, "float64", shape, cg.c_strides(shape))
    cg.copy_into(out, xb, shape)
    vshape, vst, voff = _view(cg, out, x, idx)
    yval = cg.vals[y]
    opr = "=" if node.op.set_instead_of_inc else "+="
    view = nd.Buf(ptr, "float64", vshape, vst, voff)
    if not vshape:
        cg.emit(f"{ptr}[unsafe_offset={voff}] {opr} {cg.scalar_of(yval) if not isinstance(yval, nd.Buf) else cg.scalar_of(yval, ['0'] * yval.ndim)}")
    else:
        li = _loop(cg, vshape)
        cg.emit(f"{ptr}[unsafe_offset={view.index(li)}] {opr} {_src_expr(cg, y, yval, len(vshape), li)}")
        cg.ind -= len(vshape)
    cg.vals[node.outputs[0]] = out


def _stepped_subtensor(cg, node):
    nd = _nd()
    x = node.inputs[0]
    val = cg.vals[x]
    if not isinstance(val, nd.Buf):
        raise NotImplementedError("stepped Subtensor of non-buffer")
    idx = indices_from_subtensor(node.inputs[1:], node.op.idx_list)
    shape, st, off = _view(cg, val, x, idx)
    o = node.outputs[0]
    if not shape:
        s = cg.fresh("s")
        cg.emit(f"var {s} = {val.ptr}[unsafe_offset={off}]")
        cg.vals[o] = nd.Scal(s, val.dtype)
    else:
        cg.vals[o] = nd.Buf(val.ptr, val.dtype, shape, st, off, mask=val.mask)


def _cumop(cg, node):
    nd = _nd()
    (x,), (o,) = node.inputs, node.outputs
    xb = _materialize(cg, x)
    axis = node.op.axis
    if axis is None:
        n = nd._prod(xb.shape) if xb.shape else "1"
        shape = [str(o.type.shape[0]) if o.type.shape[0] is not None else n]
        ptr = cg.alloc("float64", shape)
        # C-order flatten of x into the output, then a running sum / product
        tmp = nd.Buf(ptr, "float64", list(xb.shape), cg.c_strides(list(xb.shape)))
        cg.copy_into(tmp, xb, list(xb.shape))
        out = nd.Buf(ptr, "float64", shape, ["1"])
        ax, oshape = 0, shape
    else:
        oshape = [str(s) if s is not None else e for s, e in zip(o.type.shape, xb.shape)]
        ptr = cg.alloc("float64", oshape)
        out = nd.Buf(ptr, "float64", oshape, cg.c_strides(oshape))
        cg.copy_into(out, xb, oshape)
        ax = axis % len(oshape)
    opr = "+=" if node.op.mode == "add" else "*="
    li = _loop(cg, oshape)
    prev = list(li)
    prev[ax] = f"({li[ax]} - 1)"
    cg.emit(f"if {li[ax]} > 0:")
    cg.emit(f"    {ptr}[unsafe_offset={out.index(li)}] {opr} {ptr}[unsafe_offset={out.index(prev)}]")
    cg.ind -= len(oshape)
    cg.vals[o] = out


def _sort(cg, node):
    """Sort / argsort along ``op.axis``: a stable bottom-up merge sort of an index permutation
    per row, NaN last (NumPy's order). Results are stored as float64; argsort indices are exact
    integers, read back with ``Int(...)`` by the indexing ops."""
    nd = _nd()
    (x,), (o,) = node.inputs, node.outputs
    xb = _materialize(cg, x)
    nd_ = x.type.ndim
    ax = int(node.op.axis) % nd_
    shape = [str(s) if s is not None else _sdim(x, xb, d) for d, s in enumerate(o.type.shape)]
    n = shape[ax]
    ptr = cg.alloc("float64", shape)
    out = nd.Buf(ptr, "float64", shape, cg.c_strides(shape))
    perm, tmp = cg.alloc("float64", [n]), cg.alloc("float64", [n])
    rest = [d for d in range(nd_) if d != ax]
    li = _loop(cg, [shape[d] for d in rest])
    full = [None] * nd_
    for d, i in zip(rest, li):
        full[d] = i

    def at(k):                      # x[..., perm[k], ...] as Float64
        f = list(full)
        f[ax] = f"Int({perm}[unsafe_offset={k}])"
        return f"Float64({cg.scalar_of(xb, f)})"

    k, wd, lo, mid, hi, a, b, t, tb, va, vb = (cg.fresh(p) for p in ("k", "wd", "lo", "mid", "hi", "a", "b", "t",
                                                                     "tb", "va", "vb"))
    e = cg.emit
    e(f"for {k} in range({n}):")
    e(f"    {perm}[unsafe_offset={k}] = Float64({k})")
    e(f"var {wd} = 1")
    e(f"while {wd} < {n}:")
    cg.ind += 1
    e(f"var {lo} = 0")
    e(f"while {lo} < {n}:")
    cg.ind += 1
    e(f"var {mid} = min({lo} + {wd}, {n})")
    e(f"var {hi} = min({lo} + 2 * {wd}, {n})")
    e(f"var {a} = {lo}")
    e(f"var {b} = {mid}")
    e(f"for {t} in range({lo}, {hi}):")
    cg.ind += 1
    e(f"var {tb} = {a} >= {mid}")
    e(f"if not {tb} and {b} < {hi}:")
    e(f"    var {va} = {at(a)}")
    e(f"    var {vb} = {at(b)}")
    # take the right run's head only when strictly smaller (stable); NaN sorts last
    e(f"    {tb} = Bool({vb} < {va}) or (Bool(_isnan[1]({va})) and not Bool(_isnan[1]({vb})))")
    e(f"if {tb}:")
    e(f"    {tmp}[unsafe_offset={t}] = {perm}[unsafe_offset={b}]")
    e(f"    {b} += 1")
    e("else:")
    e(f"    {tmp}[unsafe_offset={t}] = {perm}[unsafe_offset={a}]")
    e(f"    {a} += 1")
    cg.ind -= 1
    e(f"{lo} = {hi}")
    cg.ind -= 1
    t2 = cg.fresh("t")
    e(f"for {t2} in range({n}):")
    e(f"    {perm}[unsafe_offset={t2}] = {tmp}[unsafe_offset={t2}]")
    e(f"{wd} *= 2")
    cg.ind -= 1
    k2 = cg.fresh("k")
    oi = list(full)
    oi[ax] = k2
    e(f"for {k2} in range({n}):")
    val = f"{perm}[unsafe_offset={k2}]" if isinstance(node.op, ArgSortOp) else at(k2)
    e(f"    {ptr}[unsafe_offset={out.index(oi)}] = {val}")
    cg.ind -= len(li)
    cg.vals[o] = out


def _alloc_empty(cg, node):
    nd = _nd()
    o = node.outputs[0]
    shape = []
    for d, s in zip(node.inputs, o.type.shape):
        if s is not None:
            shape.append(str(s))
        else:
            c = _const_int(d)
            shape.append(str(c) if c is not None else f"Int({cg.scalar_of(cg.vals[d])})")
    ptr = cg.alloc("float64", shape)
    b = nd.Buf(ptr, "float64", shape, cg.c_strides(shape))
    if shape:
        li = _loop(cg, shape)
        cg.emit(f"{ptr}[unsafe_offset={b.index(li)}] = 0.0")
        cg.ind -= len(shape)
        cg.vals[o] = b
    else:
        s = cg.fresh("s")
        cg.emit(f"var {s} = Float64(0)")
        cg.vals[o] = nd.Scal(s, "float64")


def _reduce_maxmin(cg, node):
    nd = _nd()
    (x,), (o,) = node.inputs, node.outputs
    val = cg.vals[x]
    sop = node.op.scalar_op
    if isinstance(sop, (ps.Mul, MulWithoutZeros)):
        init = "1.0"
        if isinstance(sop, MulWithoutZeros):     # zeros are skipped (identity 1)
            def comb(a, v):
                return f"({a} if {v} == 0.0 else ({v} if {a} == 0.0 else {a} * {v}))"
        else:
            def comb(a, v):
                return f"{a} * {v}"
    else:
        fn, init = ("max", "NEG_INF") if isinstance(sop, ps.Maximum) else ("min", "POS_INF")

        def comb(a, v):
            return f"{fn}({a}, {v})"
    if not isinstance(val, nd.Buf):
        if isinstance(sop, (ps.Mul, MulWithoutZeros)) and isinstance(val, nd.Bcast):
            raise NotImplementedError("ndcodegen_ext: prod of a broadcast scalar")
        cg.vals[o] = val if isinstance(val, nd.Scal) else val.scal
        return
    ndim = val.ndim
    axis = node.op.axis
    axes = tuple(range(ndim)) if axis is None else tuple(a % ndim for a in axis)
    keep = [d for d in range(ndim) if d not in axes]
    if not keep:
        s = cg.fresh("s")
        cg.emit(f"var {s} = Float64({init})")
        li = _loop(cg, val.shape)
        cg.emit(f"{s} = {comb(s, cg.scalar_of(val, li))}")
        cg.ind -= ndim
        cg.vals[o] = nd.Scal(s, "float64")
        return
    oshape = [val.shape[d] for d in keep]
    ptr = cg.alloc("float64", oshape)
    ob = nd.Buf(ptr, "float64", oshape, cg.c_strides(oshape))
    li = _loop(cg, oshape)
    cg.emit(f"{ptr}[unsafe_offset={ob.index(li)}] = Float64({init})")
    cg.ind -= len(oshape)
    li = _loop(cg, val.shape)
    oi = ob.index([li[d] for d in keep])
    cg.emit(f"{ptr}[unsafe_offset={oi}] = {comb(f'{ptr}[unsafe_offset={oi}]', cg.scalar_of(val, li))}")
    cg.ind -= ndim
    cg.vals[o] = ob


def _reduce_all_nd(cg, node):
    nd = _nd()
    (x,), (o,) = node.inputs, node.outputs
    val = cg.vals[x]
    axis = node.op.axis
    if axis is not None and len(axis) < x.type.ndim:
        return _reduce_all_axes(cg, node, val)
    if not isinstance(val, nd.Buf):
        cg.vals[o] = val if isinstance(val, nd.Scal) else val.scal
        return
    s = cg.fresh("s")
    cg.emit(f"var {s} = True")
    li = _loop(cg, val.shape)
    cg.emit(f"if not Bool({cg.scalar_of(val, li)}):")
    cg.emit(f"    {s} = False")
    cg.ind -= val.ndim
    r = cg.fresh("s")
    cg.emit(f"var {r} = SIMD[DType.bool, 1]({s})")
    cg.vals[o] = nd.Scal(r, "bool")


def _reduce_all_axes(cg, node, val):
    """``all`` over some axes (Phase 13): a packed bool (0/1 float64) buffer of the kept dims."""
    nd = _nd()
    (x,), (o,) = node.inputs, node.outputs
    ndim = x.type.ndim
    axes = tuple(a % ndim for a in node.op.axis)
    keep = [d for d in range(ndim) if d not in axes]
    if isinstance(val, nd.Scal):
        cg.vals[o] = nd.Bcast(val, len(keep))
        return
    if isinstance(val, nd.Bcast):
        cg.vals[o] = nd.Bcast(val.scal, len(keep))
        return
    if not isinstance(val, nd.Buf):
        raise NotImplementedError("ndcodegen_ext: all over some axes of a fused value")
    oshape = [_sdim(x, val, d) for d in keep]
    ptr = cg.alloc("float64", oshape)
    ob = nd.Buf(ptr, "float64", oshape, cg.c_strides(oshape), mask=True)
    li = _loop(cg, oshape)
    cg.emit(f"{ptr}[unsafe_offset={ob.index(li)}] = 1.0")
    cg.ind -= len(oshape)
    li = _loop(cg, [_sdim(x, val, d) for d in range(ndim)])
    cg.emit(f"if not Bool({cg.scalar_of(val, li)}):")
    cg.emit(f"    {ptr}[unsafe_offset={ob.index([li[d] for d in keep])}] = 0.0")
    cg.ind -= ndim
    cg.vals[o] = ob


# ------------------------------------------------------------------ linear algebra
def _sdim(var, val, d):
    """Static extent of dim ``d`` of ``var`` as a literal, else the value's shape expression."""
    s = var.type.shape[d]
    return str(s) if s is not None else val.shape[d]


def _T(b):
    """Transposed view of a 2-D Buf."""
    nd = _nd()
    return nd.Buf(b.ptr, b.dtype, [b.shape[1], b.shape[0]], [b.strides[1], b.strides[0]], b.offset, mask=b.mask)


def _fill(cg, ptr, size, value):
    q = cg.fresh("j")
    cg.emit(f"for {q} in range({size}):")
    cg.emit(f"    {ptr}[unsafe_offset={q}] = {value}")


def _row_loop(cg, X, dst, src, m, s, kind):
    """Over a contiguous row of m entries: ``X[dst + c] -= s * X[src + c]`` (axpy) or
    ``X[dst + c] /= s`` (div). W lanes at a time plus a scalar tail; each element sees the
    same operations in the same order either way, so the result does not depend on W."""
    add = _nd()._add

    def body(w, c):
        r = add(dst, c)
        if w == "1":
            if kind == "axpy":
                return f"{X}[unsafe_offset={r}] -= {s} * {X}[unsafe_offset={add(src, c)}]"
            return f"{X}[unsafe_offset={r}] = {X}[unsafe_offset={r}] / {s}"
        cur = f"{X}.unsafe_offset({r}).unsafe_load[width=W]()"
        if kind == "axpy":
            new = f"{cur} - SIMD[DType.float64, W]({s}) * {X}.unsafe_offset({add(src, c)}).unsafe_load[width=W]()"
        else:
            new = f"{cur} / SIMD[DType.float64, W]({s})"
        return f"{X}.unsafe_offset({r}).unsafe_store({new})"
    if m == "1":
        cg.emit(body("1", "0"))
        return
    c = cg.fresh("c")
    cg.emit(f"var {c} = 0")
    cg.emit(f"while {c} + W <= {m}:")
    cg.emit(f"    {body('W', c)}")
    cg.emit(f"    {c} += W")
    cg.emit(f"while {c} < {m}:")
    cg.emit(f"    {body('1', c)}")
    cg.emit(f"    {c} += 1")


def _cholesky(cg, node):
    """Unblocked left-looking Cholesky-Crout.

    ``L[j, j] = sqrt(A[j, j] - sum_k L[j, k]^2)`` and
    ``L[i, j] = (A[i, j] - sum_k L[i, k] L[j, k]) / L[j, j]``, k ascending. Only the lower
    triangle of A is read (the upper one for ``lower=False``, through a transposed view; that
    factor is returned as a transposed view). A pivot that is not > 0, NaN included, makes
    the whole factor NaN, as PyTensor's ``Cholesky.perform`` does when ``potrf`` fails.
    """
    nd = _nd()
    (a,), (o,) = node.inputs, node.outputs
    A = _materialize(cg, a)
    n = _sdim(o, A, 0)
    if not node.op.lower:
        A = _T(A)
    nn = nd._mul(n, n)
    L = cg.alloc("float64", [n, n])
    Lb = nd.Buf(L, "float64", [n, n], [n, "1"])
    _fill(cg, L, nn, "0.0")
    ok, j, k, i, s, t, d = (cg.fresh(p) for p in ("ok", "j", "j", "j", "s", "s", "s"))
    rd = cg.scalar_of
    cg.emit(f"var {ok} = True")
    cg.emit(f"for {j} in range({n}):")
    cg.ind += 1
    cg.emit(f"var {s} = {rd(A, [j, j])}")
    cg.emit(f"for {k} in range({j}):")
    cg.emit(f"    {s} -= {L}[unsafe_offset={Lb.index([j, k])}] * {L}[unsafe_offset={Lb.index([j, k])}]")
    cg.emit(f"if not Bool({s} > 0.0):")
    cg.emit(f"    {ok} = False")
    cg.emit("    break")
    cg.emit(f"var {d} = sqrt({s})")
    cg.emit(f"{L}[unsafe_offset={Lb.index([j, j])}] = {d}")
    cg.emit(f"for {i} in range({j} + 1, {n}):")
    cg.ind += 1
    cg.emit(f"var {t} = {rd(A, [i, j])}")
    cg.emit(f"for {k} in range({j}):")
    cg.emit(f"    {t} -= {L}[unsafe_offset={Lb.index([i, k])}] * {L}[unsafe_offset={Lb.index([j, k])}]")
    cg.emit(f"{L}[unsafe_offset={Lb.index([i, j])}] = {t} / {d}")
    cg.ind -= 2
    cg.emit(f"if not {ok}:")
    cg.ind += 1
    _fill(cg, L, nn, "NAN")
    cg.ind -= 1
    cg.vals[o] = Lb if node.op.lower else nd.Buf(L, "float64", [n, n], ["1", n])


def _solve_triangular(cg, node):
    """x = A^-1 b by forward (lower) or back (upper) substitution, one row at a time.

    ``x[i, :] = (b[i, :] - sum_k A[i, k] x[k, :]) / A[i, i]``, with k running over the rows
    already solved, in the order they were solved. Only the stated triangle of A is read. An
    exactly zero diagonal entry (non-unit) makes the result NaN, as ``trtrs`` with
    ``info > 0`` does in PyTensor's ``SolveTriangular.perform``.
    """
    nd = _nd()
    a, b = node.inputs
    o = node.outputs[0]
    op = node.op
    A, B = _materialize(cg, a), _materialize(cg, b)
    n = _sdim(a, A, 0)
    if op.b_ndim == 1:
        B = nd.Buf(B.ptr, B.dtype, [B.shape[0], "1"], [B.strides[0], "0"], B.offset, mask=B.mask)
        m = "1"
    else:
        m = _sdim(o, B, 1)
    X = cg.alloc("float64", [n, m])
    Xb = nd.Buf(X, "float64", [n, m], [m, "1"] if m != "1" else ["1", "0"])
    rd = cg.scalar_of
    ok, ii, i, k, c, aik, dv = (cg.fresh(p) for p in ("ok", "j", "i", "j", "j", "s", "s"))
    cg.emit(f"var {ok} = True")
    if not op.unit_diagonal:
        cg.emit(f"for {ii} in range({n}):")
        cg.emit(f"    if Bool({rd(A, [ii, ii])} == 0.0):")
        cg.emit(f"        {ok} = False")
    cg.emit(f"for {ii} in range({n}):")
    cg.ind += 1
    cg.emit(f"var {i} = {ii}" if op.lower else f"var {i} = {n} - 1 - {ii}")
    cg.emit(f"for {c} in range({m}):")
    cg.emit(f"    {X}[unsafe_offset={Xb.index([i, c])}] = {rd(B, [i, c])}")
    cg.emit(f"for {k} in range({i}):" if op.lower else f"for {k} in range({i} + 1, {n}):")
    cg.ind += 1
    cg.emit(f"var {aik} = {rd(A, [i, k])}")
    _row_loop(cg, X, Xb.index([i, "0"]), Xb.index([k, "0"]), m, aik, "axpy")
    cg.ind -= 1
    if not op.unit_diagonal:
        cg.emit(f"var {dv} = {rd(A, [i, i])}")
        _row_loop(cg, X, Xb.index([i, "0"]), None, m, dv, "div")
    cg.ind -= 1
    cg.emit(f"if not {ok}:")
    cg.ind += 1
    _fill(cg, X, nd._mul(n, m), "NAN")
    cg.ind -= 1
    cg.vals[o] = nd.Buf(X, "float64", [n], ["1"]) if op.b_ndim == 1 else Xb


def _extract_diag(cg, node):
    """numpy.diagonal as a view: drop axis1 and axis2, append the diagonal with stride s1 + s2."""
    nd = _nd()
    (x,), (o,) = node.inputs, node.outputs
    val = cg.vals[x]
    if not isinstance(val, nd.Buf):
        sc = val if isinstance(val, nd.Scal) else val.scal
        cg.vals[o] = nd.Bcast(sc, o.type.ndim) if o.type.ndim else sc
        return
    a1, a2, k = node.op.axis1 % x.type.ndim, node.op.axis2 % x.type.ndim, node.op.offset
    n1, n2 = _sdim(x, val, a1), _sdim(x, val, a2)
    s1, s2 = val.strides[a1], val.strides[a2]
    if k >= 0:
        off = nd._add(val.offset, nd._mul(str(k), s2)) if k else val.offset
        length = f"max(min({n1}, {n2} - {k}), 0)"
    else:
        off = nd._add(val.offset, nd._mul(str(-k), s1))
        length = f"max(min({n1} - {-k}, {n2}), 0)"
    if o.type.shape[-1] is not None:
        length = str(o.type.shape[-1])
    keep = [d for d in range(x.type.ndim) if d not in (a1, a2)]
    shape = [val.shape[d] for d in keep] + [length]
    st = [val.strides[d] for d in keep] + ["0" if length == "1" else nd._add(s1, s2)]
    cg.vals[o] = nd.Buf(val.ptr, val.dtype, shape, st, off, mask=val.mask)


def _alloc_diag(cg, node):
    """Zero (n + |offset|)-square matrix with the 1-D input on the given diagonal."""
    nd = _nd()
    (x,), (o,) = node.inputs, node.outputs
    k = node.op.offset
    xv = _materialize(cg, x)
    n = _sdim(x, xv, 0)
    N = str(o.type.shape[0]) if o.type.shape[0] is not None else f"({n} + {abs(k)})"
    ptr = cg.alloc("float64", [N, N])
    ob = nd.Buf(ptr, "float64", [N, N], [N, "1"])
    _fill(cg, ptr, nd._mul(N, N), "0.0")
    i = cg.fresh("j")
    r = f"({i} + {-k})" if k < 0 else i
    c = f"({i} + {k})" if k > 0 else i
    cg.emit(f"for {i} in range({n}):")
    cg.emit(f"    {ptr}[unsafe_offset={ob.index([r, c])}] = {cg.scalar_of(xv, [i])}")
    cg.vals[o] = ob


# ------------------------------------------------------------------ advanced indexing (N-d)
def _adv_parse(node, inc):
    """``(x, entries)`` for ``x[entries]``, or None when unsupported.

    Entries (one per dim of x) are None (a full slice) or integer index variables of any rank,
    0-d included. Several index arrays broadcast together (NumPy rules). Phase 13 generalized
    this from 1-D index arrays on consecutive dims.
    """
    op = node.op
    x = node.inputs[0]
    rest = node.inputs[2:] if inc else node.inputs[1:]
    il = getattr(op, "idx_list", None)
    idx = indices_from_subtensor(rest, il) if il is not None else list(rest)
    ents = []
    for it in idx:
        if isinstance(it, slice):
            if any(b is not None for b in (it.start, it.stop, it.step)):
                return None
            ents.append(None)
        elif getattr(it, "type", None) is not None and it.type.dtype.startswith(("int", "uint")):
            ents.append(it)
        else:
            return None
    if len(ents) > x.type.ndim:
        return None
    ents += [None] * (x.type.ndim - len(ents))
    if not any(e is not None for e in ents):
        return None
    return x, ents


def _adv_layout(x, ents):
    """``(B, first)``: the static broadcast shape of the index arrays (None if not static) and
    where it goes in the result (the first index dim when the arrays are consecutive, else 0)."""
    arrs = [e for e in ents if e is not None]
    pos = [d for d, e in enumerate(ents) if e is not None]
    consecutive = pos == list(range(pos[0], pos[0] + len(pos)))
    nb = max(e.type.ndim for e in arrs)
    B = []
    for j in range(nb):
        ext = set()
        for e in arrs:
            jj = j - (nb - e.type.ndim)
            if jj >= 0:
                ext.add(e.type.shape[jj])
        if None in ext:
            return None, None
        ext.discard(1)
        if len(ext) > 1:
            return None, None
        B.append(ext.pop() if ext else 1)
    return B, (pos[0] if consecutive else 0)


def _adv_claims(node, inc):
    r = _adv_parse(node, inc)
    if r is None:
        return False
    x, ents = r
    if x.type.dtype != "float64" or node.outputs[0].type.dtype != "float64":
        return False
    arrs = [e for e in ents if e is not None]
    if all(e.type.ndim == 1 for e in arrs) and _consecutive(ents):
        ok = True                              # 1-D arrays: lengths may be runtime (as before)
    else:
        ok = _adv_layout(x, ents)[0] is not None
    if not ok:
        return False
    simple = x.type.ndim == 1 and len(arrs) == 1 and arrs[0].type.ndim == 1
    if inc:                                    # 1-D gather / scatter-add stay in ndcodegen (fused)
        return node.op.set_instead_of_inc or not simple
    return not simple


def _consecutive(ents):
    pos = [d for d, e in enumerate(ents) if e is not None]
    return pos == list(range(pos[0], pos[0] + len(pos)))


def _nonneg_const(v):
    if not isinstance(v, Constant):
        return False
    d = np.asarray(v.data)
    return d.size > 0 and d.min() >= 0


def _advanced(cg, node):
    nd = _nd()
    inc = isinstance(node.op, (AdvancedIncSubtensor, AdvancedIncSubtensor1))
    x, ents = _adv_parse(node, inc)
    X = _materialize(cg, x)
    arrs = [e for e in ents if e is not None]
    Is = [cg.vals[e] for e in arrs]
    if (not inc and ents[0] is not None and len(arrs) == 1 and arrs[0].type.ndim == 1 and x.type.ndim >= 2
            and _nonneg_const(arrs[0]) and isinstance(Is[0], nd.Buf) and not X.mask):
        # x[idx] over rows: a lazy view, read in place by Elemwise loops (Phase 14)
        o = node.outputs[0]
        shape = [str(s) if s is not None else e
                 for s, e in zip(o.type.shape, [Is[0].shape[0]] + [_sdim(x, X, d) for d in range(1, x.type.ndim)])]
        cg.vals[o] = nd.RowGather(X, Is[0], shape)
        return
    xs = [_sdim(x, X, d) for d in range(x.type.ndim)]
    if all(e.type.ndim == 1 for e in arrs) and _consecutive(ents):
        L = next((str(e.type.shape[0]) for e in arrs if e.type.shape[0] not in (None, 1)), None)
        if L is None:
            L = next((I.shape[0] for e, I in zip(arrs, Is) if e.type.shape[0] != 1), "1")
        B, first = [L], ents.index(arrs[0])
    else:
        Bs, first = _adv_layout(x, ents)
        B = [str(b) for b in Bs]
    slice_dims = [d for d, e in enumerate(ents) if e is None]
    if first == ents.index(arrs[0]) and _consecutive(ents):
        p = first
        vshape = xs[:p] + B + xs[p + len(arrs):]
        rest_dims = list(range(p)) + list(range(p + len(arrs), len(ents)))
        rest_pos = list(range(p)) + list(range(p + len(B), len(vshape)))
    else:                                      # separated index arrays: broadcast dims first
        vshape = B + [xs[d] for d in slice_dims]
        rest_dims = slice_dims
        rest_pos = list(range(len(B), len(vshape)))
    bpos = [i for i in range(len(vshape)) if i not in rest_pos]
    if inc:
        ptr = cg.alloc("float64", xs)
        out = nd.Buf(ptr, "float64", xs, cg.c_strides(xs))
        cg.copy_into(out, X, xs)
    else:
        o = node.outputs[0]
        vshape = [str(s) if s is not None else e for s, e in zip(o.type.shape, vshape)]
        ptr = cg.alloc("float64", vshape)
        out = nd.Buf(ptr, "float64", vshape, cg.c_strides(vshape))
    li = _loop(cg, vshape)
    full = [None] * len(ents)
    for d, i in zip(rest_dims, rest_pos):
        full[d] = li[i]
    bl = [li[i] for i in bpos]                 # loop indices over the broadcast shape B
    for d, e, I in zip([d for d, e in enumerate(ents) if e is not None], arrs, Is):
        q = cg.fresh("q")
        if e.type.ndim == 0 or not isinstance(I, nd.Buf):
            cg.emit(f"var {q} = Int({cg.scalar_of(I)})")
        else:
            own = bl[len(bl) - e.type.ndim:]
            use = ["0" if e.type.shape[j] == 1 else own[j] for j in range(e.type.ndim)]
            cg.emit(f"var {q} = Int({cg.scalar_of(I, use)})")
        if not _nonneg_const(e):
            cg.emit(f"if {q} < 0:")
            cg.emit(f"    {q} += {xs[d]}")
        full[d] = q
    if inc:
        y = node.inputs[1]
        opr = "=" if node.op.set_instead_of_inc else "+="
        cg.emit(f"{ptr}[unsafe_offset={out.index(full)}] {opr} {_src_expr(cg, y, cg.vals[y], len(vshape), li)}")
    else:
        cg.emit(f"{ptr}[unsafe_offset={out.index(li)}] = {cg.scalar_of(X, full)}")
    cg.ind -= len(vshape)
    cg.vals[node.outputs[0]] = out


# ------------------------------------------------------------------ OpFromGraph
def _ofg_ok(op):
    if isinstance(op, AllocDiag):
        return False
    fg = op.fgraph
    for n in fg.apply_nodes:
        if any(isinstance(v, Constant) and v.type.ndim > 0 for v in n.inputs):
            return False    # array constants would need a slot in the kernel's table
    mt, ms = _nd().missing_ops(fg)
    return not mt and not ms


def _inline_ofg(cg, node):
    fg = node.op.fgraph
    for iv, ov in zip(fg.inputs, node.inputs):
        cg.vals[iv] = cg.vals[ov]
    for n in fg.toposort():
        cg.node(n)
    for io, oo in zip(fg.outputs, node.outputs):
        cg.ensure(io)
        cg.vals[oo] = cg.vals[io]
