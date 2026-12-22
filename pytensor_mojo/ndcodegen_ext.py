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

Linear algebra (Phase 9; MvNormal, LKJCholeskyCov, exact GPs; issue #23), float64:

- ``Cholesky`` (lower or upper): blocked SIMD Cholesky-Crout with a division per entry. A
  non-positive or NaN pivot fills the whole factor with NaN, which is what PyTensor's
  ``perform`` does when LAPACK ``potrf`` reports ``info != 0``;
- ``Eigh``, ``Eigvalsh`` and ``SVD`` via cyclic Jacobi rotations. See ``ndcodegen_spectral``;
- ``SolveTriangular`` (lower / upper, unit diagonal, ``b_ndim`` 1 or 2): forward or back
  substitution. An exactly zero diagonal entry fills the result with NaN (LAPACK ``trtrs``
  ``info > 0``);
- ``Solve`` (assume_a gen / sym / her / pos), ``CholeskySolve``, ``MatrixInverse``, ``Det``,
  ``SLogDet``, ``LUFactor`` and ``PivotToPermutations``: LU with partial pivoting in LAPACK
  ``getf2`` order (pos: Cholesky). Singular input gives what PyTensor gives (NaN solve, zero
  det, (0, -inf) slogdet, NaN LU factor) except ``MatrixInverse``, NaN where NumPy raises.
  ``ArgSortOp`` of a permutation (the gradient of an LU solve) is its inverse permutation;
- ``Blockwise`` of all the linear algebra ops here: a loop over the batch dims around the core
  emitter on strided views (static batch extent 1 broadcasts); and ``BatchedDot``;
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
from pytensor.tensor import subtensor as _st
from pytensor.tensor.basic import AllocDiag, AllocEmpty, ARange, ExtractDiag, Eye
from pytensor.tensor.blas import BatchedDot
from pytensor.tensor.blockwise import Blockwise
from pytensor.tensor.elemwise import CAReduce
from pytensor.tensor.extra_ops import CumOp
from pytensor.tensor.linalg.decomposition.cholesky import Cholesky
from pytensor.tensor.linalg.decomposition.eigen import Eigh, Eigvalsh
from pytensor.tensor.linalg.decomposition.lu import LUFactor, PivotToPermutations
from pytensor.tensor.linalg.decomposition.svd import SVD
from pytensor.tensor.linalg.inverse import MatrixInverse
from pytensor.tensor.linalg.solvers.general import Solve
from pytensor.tensor.linalg.solvers.psd import CholeskySolve
from pytensor.tensor.linalg.solvers.triangular import SolveTriangular
from pytensor.tensor.linalg.summary import Det, SLogDet
from pytensor.tensor.math import MulWithoutZeros
from pytensor.tensor.shape import SpecifyShape
from pytensor.tensor.sort import ArgSortOp, SortOp
from pytensor.tensor.subtensor import (
    AdvancedIncSubtensor,
    AdvancedSubtensor,
    IncSubtensor,
    Subtensor,
    indices_from_subtensor,
)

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
    "ARange": "int64 `arange(n)` for shape expressions and integer inputs, including triangular masks (`ndcodegen_ext`)",
    "Eye": "float64 or bool identity matrix, integer size and offset expressions (`ndcodegen_ext`)",
    "Cholesky": "blocked SIMD Cholesky, lower or upper; NaN factor when not positive definite, as PyTensor (`ndcodegen_ext`)",
    "Eigh / Eigvalsh": "symmetric eigendecomposition, selected triangle, optional positive definite B, ascending values (`ndcodegen_spectral`)",
    "SVD": "one-sided Jacobi for square or rectangular matrices, full or reduced vectors or values only (`ndcodegen_spectral`)",
    "SolveTriangular": "forward / back substitution, lower or upper, unit diagonal, 1 or 2-D `b`; NaN on a zero pivot (`ndcodegen_ext`)",
    "Solve": "assume_a gen / sym / her: LU with partial pivoting (sym reads one triangle); pos: Cholesky; 1 or 2-D `b`; NaN when singular / not positive definite, as PyTensor (`ndcodegen_ext`)",
    "CholeskySolve": "two triangular solves with the given factor, reads its stated triangle (`ndcodegen_ext`)",
    "MatrixInverse": "LU with partial pivoting and n right-hand sides; NaN when exactly singular, where NumPy raises (`ndcodegen_ext`)",
    "Det": "sign * exp(sum log |U[j, j]|) from the LU, as NumPy; 0 when singular (`ndcodegen_ext`)",
    "SLogDet": "(sign, log |det|) from the LU, as NumPy; (0, -inf) when singular (`ndcodegen_ext`)",
    "LUFactor": "getrf: unblocked LU with partial pivoting, 0-based swaps; NaN factor on a zero pivot, as PyTensor (`ndcodegen_ext`)",
    "PivotToPermutations": "row swaps to a permutation or its inverse (`ndcodegen_ext`)",
    "ArgSortOp (permutation)": "argsort of a `PivotToPermutations` result, its inverse permutation (`ndcodegen_ext`)",
    "Blockwise (linalg)": "batch dims of Cholesky, Eigh, Eigvalsh, SVD, SolveTriangular, Solve, CholeskySolve, MatrixInverse, Det, SLogDet, LUFactor, PivotToPermutations, AllocDiag, integer argsort and row gathers: the core op in a loop over the batch (`ndcodegen_ext`)",
    "BatchedDot": "(k, n, p) x (k, p, m) as row axpys per batch (`ndcodegen_ext`)",
    "ExtractDiag": "strided view, any offset and axis pair (`ndcodegen_ext`)",
    "AllocDiag": "zero matrix with a 1-D diagonal, any offset (`ndcodegen_ext`)",
    "AdvancedSubtensor / AdvancedIncSubtensor (N-d)": "int index arrays of any rank (0-d included) broadcast together, consecutive or separated by full slices (NumPy placement); get, set and inc, duplicates accumulate; constant indices on every dim become a fused 1-D gather, row gathers x[idx] are read in place and row scatter-adds fuse with their Elemwise producer; a constant bool mask (from data) becomes its `np.nonzero` integer indices, a data-dependent mask is not supported (`ndcodegen_ext`, `fusion_rewrites`)",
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


def _indices_static(x, idx, run_time_bounds=False):
    """True if every index is a constant int or a slice of constants (None allowed).

    With ``run_time_bounds``, slice start / stop and scalar indices may also be integer
    expressions of shapes and integer inputs (``ndcodegen.int_expr_ok``), for example the
    ``:n_steps`` of a Scan buffer or ``x[i]`` with an int64 input ``i`` (#28).
    """
    for it in idx:
        if isinstance(it, slice):
            for k, b in enumerate((it.start, it.stop, it.step)):
                if b is not None and _const_int(b) is None and not (
                        run_time_bounds and k < 2 and _nd().int_expr_ok(b)):
                    return False
        elif _const_int(it) is None and not (run_time_bounds and _nd().int_expr_ok(it)):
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
    if isinstance(op, ARange):
        start, stop, step = node.inputs
        return (op.dtype == "int64" and all(_nd()._is_int0(x) for x in node.inputs)
                and _const_int(start) == 0 and _const_int(step) == 1 and _nd().int_expr_ok(stop))
    if isinstance(op, Eye):
        return (op.dtype in ("bool", "float64")
                and all(_nd()._is_int0(x) and _nd().int_expr_ok(x) for x in node.inputs))
    if isinstance(op, (Eigh, Eigvalsh, SVD)):
        return all(x.type.ndim == 2 and x.type.dtype == "float64" for x in node.inputs)
    if isinstance(op, Cholesky):
        return node.inputs[0].type.ndim == 2 and node.inputs[0].type.dtype == "float64"
    if isinstance(op, SolveTriangular):
        a, b = node.inputs
        return a.type.ndim == 2 and b.type.ndim == op.b_ndim and a.type.dtype == b.type.dtype == "float64"
    if isinstance(op, (Solve, CholeskySolve)):
        a, b = node.inputs
        if isinstance(op, Solve) and op.assume_a not in ("gen", "sym", "her", "pos"):
            return False
        return a.type.ndim == 2 and b.type.ndim == op.b_ndim and a.type.dtype == b.type.dtype == "float64"
    if isinstance(op, (MatrixInverse, Det, SLogDet, LUFactor)):
        return node.inputs[0].type.ndim == 2 and node.inputs[0].type.dtype == "float64"
    if isinstance(op, PivotToPermutations):
        return node.inputs[0].type.ndim == 1
    if isinstance(op, ArgSortOp) and _is_perm(node.inputs[0]):
        return node.inputs[0].type.ndim == 1
    if isinstance(op, Blockwise):
        return _bw_claims(node)
    if isinstance(op, BatchedDot):
        return all(x.type.dtype == "float64" for x in node.inputs)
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
        return x.type.dtype == "float64" and _indices_static(x, idx, run_time_bounds=True)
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
    if isinstance(op, ARange):
        return _arange(cg, node)
    if isinstance(op, Eye):
        return _eye(cg, node)
    if isinstance(op, (Eigh, Eigvalsh, SVD)):
        from . import ndcodegen_spectral

        return ndcodegen_spectral.svd(cg, node) if isinstance(op, SVD) else ndcodegen_spectral.eigh(cg, node)
    if isinstance(op, Cholesky):
        return _cholesky(cg, node)
    if isinstance(op, SolveTriangular):
        return _solve_triangular(cg, node)
    if isinstance(op, Solve):
        return _solve_general(cg, node)
    if isinstance(op, CholeskySolve):
        return _cholesky_solve(cg, node)
    if isinstance(op, MatrixInverse):
        return _matrix_inverse(cg, node)
    if isinstance(op, Det):
        return _det(cg, node)
    if isinstance(op, SLogDet):
        return _slogdet(cg, node)
    if isinstance(op, LUFactor):
        return _lu_factor(cg, node)
    if isinstance(op, PivotToPermutations):
        return _pivot_to_perm(cg, node)
    if isinstance(op, ArgSortOp) and _is_perm(node.inputs[0]):
        return _argsort_perm(cg, node)
    if isinstance(op, Blockwise):
        return _blockwise(cg, node)
    if isinstance(op, BatchedDot):
        return _batched_dot(cg, node)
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


def _mm():
    from . import mojo_math as mm
    return mm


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
    """(shape, strides, offset) of ``val[idx]`` for constant or ``int_expr`` indices and bounds; ``val`` is a Buf of ``x``."""
    nd = _nd()
    shape, st, off = [], [], val.offset
    d = 0
    for it in idx:
        n = val.shape[d]
        stride = val.strides[d]
        if isinstance(it, slice):
            start, stop, step = (_const_int(b) for b in (it.start, it.stop, it.step))
            sym = [b is not None and _const_int(b) is None for b in (it.start, it.stop)]
            if any(sym) or (step not in (None, 1) and x.type.shape[d] is None):
                # run-time bounds or length: Python slice semantics as Int expressions
                bnd = [cg.size_expr(b, "IncSubtensor") if y else c
                       for b, y, c in zip((it.start, it.stop), sym, (start, stop))]
                a, ln = nd.slice_len(bnd[0], bnd[1], step or 1, n)
                off = nd._add(off, nd._mul(a, stride))
                shape.append(ln)
                st.append(nd._mul(str(step or 1), stride))
            elif step in (None, 1):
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
            if i is None:
                # run-time index (#28): Python negative indexing; out of range sets status 1
                # and writes to element 0 instead of outside the buffer
                e = cg.int_expr(it)
                if e is None:
                    raise NotImplementedError(_nd().INC_INDEX_MSG)
                ie = cg.fresh("q")
                cg.emit(f"var {ie} = Int({e})")
                cg.emit(f"if {ie} < 0:")
                cg.emit(f"    {ie} += {n}")
                cg.emit(f"if {ie} < 0 or {ie} >= {n}:")
                cg.emit("    status = Int32(1)          # index out of range")
                cg.emit(f"    {ie} = 0")
            else:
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
            shape.append(cg.size_expr(d, "AllocEmpty"))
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
def _arange(cg, node):
    """Index vector for a dynamic triangular mask in the Eigh pullback."""
    n = f"max({cg.size_expr(node.inputs[1], 'ARange')}, 0)"
    ptr = cg.alloc("float64", [n])
    i = cg.fresh("i")
    cg.emit(f"for {i} in range({n}):")
    cg.emit(f"    {ptr}[unsafe_offset={i}] = Float64({i})")
    cg.vals[node.outputs[0]] = _nd().Buf(ptr, "float64", [n], ["1"])


def _eye(cg, node):
    """Diagonal mask, including the boolean eye of eigenvector gradients."""
    n, m, k = [cg.size_expr(x, "Eye") for x in node.inputs]
    shape = [n, m]
    ptr = cg.alloc("float64", shape)
    out = _nd().Buf(ptr, "float64", shape, cg.c_strides(shape), mask=node.op.dtype == "bool")
    i, j = _loop(cg, shape)
    cg.emit(f"{ptr}[unsafe_offset={out.index([i, j])}] = 1.0 if {j} - {i} == {k} else 0.0")
    cg.ind -= 2
    cg.vals[node.outputs[0]] = out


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
    (a,), (o,) = node.inputs, node.outputs
    A = _materialize(cg, a)
    n = _sdim(o, A, 0)
    L, Lb, ok = _cho_factor_emit(cg, A, n, node.op.lower)
    _nan_if(cg, f"not {ok}", L, _nd()._mul(n, n))
    cg.vals[o] = Lb if node.op.lower else _T(Lb)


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


# ------------------------------------------------------------------ LU-based linear algebra (issue #23)
def _alloc_i64(cg, shape):
    """An Int64 workspace carved out of the float64 arena (same element size)."""
    p = cg.alloc("float64", shape)
    q = cg.fresh("wi")
    cg.emit(f"var {q} = {p}.unsafe_bitcast[Int64]()")
    return q


def _lu_core(cg, A, n, sym_lower=None):
    """Emit LU with partial pivoting of the n x n view ``A`` (LAPACK ``getf2`` order).

    Returns ``(LU, LUb, piv, info)``: a fresh row-major factor (unit lower L below the diagonal,
    U on and above it), an Int64 buffer of 0-based row swaps (row j was swapped with piv[j], as
    ``getrf`` / ``scipy.linalg.lu_factor``), and an Int variable that is 0, or j + 1 for the
    first exactly zero pivot U[j, j] (``getrf`` ``info > 0``; elimination carries on, as in
    LAPACK). The pivot is the first entry of largest magnitude in the column (``idamax``).
    With ``sym_lower`` True / False only the lower / upper triangle of A is read and mirrored
    (``assume_a="sym"``; LAPACK ``sysv`` reads one triangle too).
    """
    nd = _nd()
    LU = cg.alloc("float64", [n, n])
    LUb = nd.Buf(LU, "float64", [n, n], [n, "1"])
    piv = _alloc_i64(cg, [n])
    rd = cg.scalar_of
    if sym_lower is None:
        cg.copy_into(LUb, A, [n, n])
    else:
        r, c = cg.fresh("j"), cg.fresh("j")
        cg.emit(f"for {r} in range({n}):")
        cg.emit(f"    for {c} in range({n}):")
        cond = f"{r} >= {c}" if sym_lower else f"{r} <= {c}"
        cg.emit(f"        if {cond}:")
        cg.emit(f"            {LU}[unsafe_offset={LUb.index([r, c])}] = {rd(A, [r, c])}")
        cg.emit("        else:")
        cg.emit(f"            {LU}[unsafe_offset={LUb.index([r, c])}] = {rd(A, [c, r])}")
    info, j, p, mx, i, v, c2, t, d, rc, l = (cg.fresh(x) for x in ("info", "j", "p", "s", "j", "s", "j", "s", "s", "s", "s"))
    at = lambda a, b: f"{LU}[unsafe_offset={LUb.index([a, b])}]"  # noqa: E731
    cg.emit(f"var {info} = 0")
    cg.emit(f"for {j} in range({n}):")
    cg.ind += 1
    cg.emit(f"var {p} = {j}")
    cg.emit(f"var {mx} = abs({at(j, j)})")
    cg.emit(f"for {i} in range({j} + 1, {n}):")
    cg.emit(f"    var {v} = abs({at(i, j)})")
    cg.emit(f"    if Bool({v} > {mx}):")
    cg.emit(f"        {mx} = {v}")
    cg.emit(f"        {p} = {i}")
    cg.emit(f"{piv}[unsafe_offset={j}] = Int64({p})")
    cg.emit(f"if Bool({at(p, j)} != 0.0):")
    cg.ind += 1
    cg.emit(f"if {p} != {j}:")
    cg.emit(f"    for {c2} in range({n}):")
    cg.emit(f"        var {t} = {at(j, c2)}")
    cg.emit(f"        {at(j, c2)} = {at(p, c2)}")
    cg.emit(f"        {at(p, c2)} = {t}")
    cg.emit(f"var {d} = {at(j, j)}")
    # getf2: multiply by the reciprocal unless the pivot is tiny (then divide)
    cg.emit(f"if Bool(abs({d}) >= 2.2250738585072014e-308):")
    cg.emit(f"    var {rc} = 1.0 / {d}")
    cg.emit(f"    for {i} in range({j} + 1, {n}):")
    cg.emit(f"        {at(i, j)} = {at(i, j)} * {rc}")
    cg.emit("else:")
    cg.emit(f"    for {i} in range({j} + 1, {n}):")
    cg.emit(f"        {at(i, j)} = {at(i, j)} / {d}")
    cg.ind -= 1
    cg.emit(f"elif {info} == 0:")
    cg.emit(f"    {info} = {j} + 1")
    i2 = cg.fresh("j")
    cg.emit(f"for {i2} in range({j} + 1, {n}):")
    cg.ind += 1
    cg.emit(f"var {l} = {at(i2, j)}")
    _row_loop(cg, LU, LUb.index([i2, f"({j} + 1)"]), LUb.index([j, f"({j} + 1)"]), f"({n} - {j} - 1)", l, "axpy")
    cg.ind -= 2
    return LU, LUb, piv, info


def _tri_inplace(cg, X, Xb, T, Tb, n, m, lower, unit):
    """X <- T^-1 X in place for the stated triangle of the strided n x n factor T (X is a
    row-major n x m buffer). Same row-axpy order as ``_solve_triangular``."""
    ii, i, k, dv = cg.fresh("j"), cg.fresh("i"), cg.fresh("j"), cg.fresh("s")
    cg.emit(f"for {ii} in range({n}):")
    cg.ind += 1
    cg.emit(f"var {i} = {ii}" if lower else f"var {i} = {n} - 1 - {ii}")
    cg.emit(f"for {k} in range({i}):" if lower else f"for {k} in range({i} + 1, {n}):")
    cg.ind += 1
    _row_loop(cg, X, Xb.index([i, "0"]), Xb.index([k, "0"]), m, f"{T}[unsafe_offset={Tb.index([i, k])}]", "axpy")
    cg.ind -= 1
    if not unit:
        cg.emit(f"var {dv} = {T}[unsafe_offset={Tb.index([i, i])}]")
        _row_loop(cg, X, Xb.index([i, "0"]), None, m, dv, "div")
    cg.ind -= 1


def _rhs_copy(cg, B, n, m, b_ndim):
    """A fresh row-major n x m copy of the right-hand side (m = 1 for a vector)."""
    nd = _nd()
    X = cg.alloc("float64", [n, m])
    Xb = nd.Buf(X, "float64", [n, m], [m, "1"] if m != "1" else ["1", "0"])
    if b_ndim == 1:
        cg.copy_into(nd.Buf(X, "float64", [n], ["1"]), B, [n])
    else:
        cg.copy_into(Xb, B, [n, m])
    return X, Xb


def _lu_solve_inplace(cg, LU, LUb, piv, X, Xb, n, m):
    """X <- A^-1 X from getrf's factor: row swaps, unit-lower forward, upper back substitution."""
    j, p, c, t = cg.fresh("j"), cg.fresh("p"), cg.fresh("j"), cg.fresh("s")
    cg.emit(f"for {j} in range({n}):")
    cg.emit(f"    var {p} = Int({piv}[unsafe_offset={j}])")
    cg.emit(f"    if {p} != {j}:")
    cg.emit(f"        for {c} in range({m}):")
    cg.emit(f"            var {t} = {X}[unsafe_offset={Xb.index([j, c])}]")
    cg.emit(f"            {X}[unsafe_offset={Xb.index([j, c])}] = {X}[unsafe_offset={Xb.index([p, c])}]")
    cg.emit(f"            {X}[unsafe_offset={Xb.index([p, c])}] = {t}")
    _tri_inplace(cg, X, Xb, LU, LUb, n, m, lower=True, unit=True)
    _tri_inplace(cg, X, Xb, LU, LUb, n, m, lower=False, unit=False)


def _nan_if(cg, cond, ptr, size):
    cg.emit(f"if {cond}:")
    cg.ind += 1
    _fill(cg, ptr, size, "NAN")
    cg.ind -= 1


def _solve_general(cg, node):
    """``Solve`` (assume_a gen / sym / her / pos), ``b_ndim`` 1 or 2.

    gen: LU with partial pivoting (``gesv``); sym / her (real, so the same): LU with partial
    pivoting of the matrix mirrored from the ``lower`` triangle (scipy uses ``sysv``,
    Bunch-Kaufman; the two agree to rounding on well-conditioned systems); pos: Cholesky of the
    ``lower`` triangle and two triangular solves (``posv``). When scipy raises LinAlgError
    (an exactly zero pivot; a non positive definite matrix for pos) PyTensor's ``perform``
    returns NaN, and so does this.
    """
    nd = _nd()
    a, b = node.inputs
    o = node.outputs[0]
    op = node.op
    A, B = _materialize(cg, a), _materialize(cg, b)
    n = _sdim(a, A, 0)
    m = "1" if op.b_ndim == 1 else _sdim(o, B, 1)
    if op.assume_a == "pos":
        return _cho_solve_emit(cg, node, A, B, n, m, op.lower, factor=True)
    LU, LUb, piv, info = _lu_core(cg, A, n, None if op.assume_a == "gen" else bool(op.lower))
    X, Xb = _rhs_copy(cg, B, n, m, op.b_ndim)
    _lu_solve_inplace(cg, LU, LUb, piv, X, Xb, n, m)
    _nan_if(cg, f"{info} != 0", X, nd._mul(n, m))
    cg.vals[o] = nd.Buf(X, "float64", [n], ["1"]) if op.b_ndim == 1 else Xb


def _cho_factor_emit(cg, A, n, lower):
    """Return a column-major lower Cholesky factor and its success flag.

    Factor 32 columns at a time. For each remaining column j subtract the
    panel's contribution L[j:, k] * L[j, k] in ascending k order. Storing
    columns contiguously lets _row_loop vectorize across independent rows
    without reordering a pivot sum. Read only the selected input triangle.
    """
    nd = _nd()
    if not lower:
        A = _T(A)
    L = cg.alloc("float64", [n, n])
    Lb = nd.Buf(L, "float64", [n, n], ["1", n])
    ok, base, end, i, j, k, t, d = (cg.fresh(p) for p in ("ok", "j", "j", "j", "j", "j", "s", "s"))
    _fill(cg, L, nd._mul(n, n), "0.0")
    cg.emit(f"var {ok} = ({A.shape[0]} == {n} and {A.shape[1]} == {n})")
    cg.emit(f"if {ok}:")
    cg.emit(f"    for {j} in range({n}):")
    cg.emit(f"        for {i} in range({j}, {n}):")
    cg.emit(f"            {L}[unsafe_offset={Lb.index([i, j])}] = {cg.scalar_of(A, [i, j])}")
    cg.emit(f"var {base} = 0")
    cg.emit(f"while {ok} and {base} < {n}:")
    cg.ind += 1
    cg.emit(f"var {end} = min({base} + 32, {n})")
    cg.emit(f"for {j} in range({base}, {n}):")
    cg.ind += 1
    cg.emit(f"for {k} in range({base}, min({j}, {end})):")
    cg.ind += 1
    cg.emit(f"var {t} = {L}[unsafe_offset={Lb.index([j, k])}]")
    diag = Lb.index([j, j])
    _row_loop(cg, L, diag, Lb.index([j, k]), f"{n} - {j}", t, "axpy")
    cg.ind -= 1
    cg.emit(f"if {j} < {end}:")
    cg.ind += 1
    cg.emit(f"if not Bool({L}[unsafe_offset={diag}] > 0.0):")
    cg.emit(f"    {ok} = False")
    cg.emit("    break")
    cg.emit(f"var {d} = sqrt({L}[unsafe_offset={diag}])")
    cg.emit(f"{L}[unsafe_offset={diag}] = {d}")
    _row_loop(cg, L, nd._add(diag, "1"), None, f"{n} - {j} - 1", d, "div")
    cg.ind -= 2
    cg.emit(f"{base} = {end}")
    cg.ind -= 1
    return L, Lb, ok


def _cho_solve_emit(cg, node, A, B, n, m, lower, factor):
    """x = (C C^T)^-1 b. ``factor``: C is the Cholesky factor of A (Solve pos), else A already is
    the factor C (lower) or C^T (upper), as ``CholeskySolve`` / ``potrs``; only that triangle
    is read."""
    nd = _nd()
    o = node.outputs[0]
    b_ndim = node.op.b_ndim
    if factor:
        L, Lb, ok = _cho_factor_emit(cg, A, n, lower)
    else:
        Cv = A if lower else _T(A)
        L = cg.alloc("float64", [n, n])
        Lb = nd.Buf(L, "float64", [n, n], [n, "1"])
        r, c = cg.fresh("j"), cg.fresh("j")
        cg.emit(f"for {r} in range({n}):")
        cg.emit(f"    for {c} in range({n}):")
        cg.emit(f"        {L}[unsafe_offset={Lb.index([r, c])}] = {cg.scalar_of(Cv, [r, c])} if {r} >= {c} else 0.0")
        ok = None
    X, Xb = _rhs_copy(cg, B, n, m, b_ndim)
    _tri_inplace(cg, X, Xb, L, Lb, n, m, lower=True, unit=False)
    LT = _T(Lb)
    _tri_inplace(cg, X, Xb, L, LT, n, m, lower=False, unit=False)
    if ok is not None:
        _nan_if(cg, f"not {ok}", X, nd._mul(n, m))
    cg.vals[o] = nd.Buf(X, "float64", [n], ["1"]) if b_ndim == 1 else Xb


def _cholesky_solve(cg, node):
    a, b = node.inputs
    o = node.outputs[0]
    A, B = _materialize(cg, a), _materialize(cg, b)
    n = _sdim(a, A, 0)
    m = "1" if node.op.b_ndim == 1 else _sdim(o, B, 1)
    _cho_solve_emit(cg, node, A, B, n, m, node.op.lower, factor=False)


def _matrix_inverse(cg, node):
    """inv(A) by LU and n right-hand sides of the identity (``np.linalg.inv`` uses ``gesv`` the
    same way). An exactly zero pivot makes numpy raise LinAlgError; here the result is NaN."""
    nd = _nd()
    (a,), (o,) = node.inputs, node.outputs
    A = _materialize(cg, a)
    n = _sdim(a, A, 0)
    LU, LUb, piv, info = _lu_core(cg, A, n)
    X = cg.alloc("float64", [n, n])
    Xb = nd.Buf(X, "float64", [n, n], [n, "1"])
    nn = nd._mul(n, n)
    _fill(cg, X, nn, "0.0")
    q = cg.fresh("j")
    cg.emit(f"for {q} in range({n}):")
    cg.emit(f"    {X}[unsafe_offset={Xb.index([q, q])}] = 1.0")
    _lu_solve_inplace(cg, LU, LUb, piv, X, Xb, n, n)
    _nan_if(cg, f"{info} != 0", X, nn)
    cg.vals[o] = Xb


def _slogdet_core(cg, A, n):
    """(sign, logabsdet) variables as numpy's ``slogdet``: from getrf's factor, the sign of the
    permutation times the signs of U's diagonal, and the sum of log |U[j, j]|; an exactly zero
    pivot gives (0, -inf)."""
    LU, LUb, piv, info = _lu_core(cg, A, n)
    sg, ld, j, u = cg.fresh("s"), cg.fresh("s"), cg.fresh("j"), cg.fresh("s")
    cg.emit(f"var {sg} = Float64(1.0)")
    cg.emit(f"var {ld} = Float64(0.0)")
    cg.emit(f"for {j} in range({n}):")
    cg.emit(f"    if Int({piv}[unsafe_offset={j}]) != {j}:")
    cg.emit(f"        {sg} = -{sg}")
    cg.emit(f"    var {u} = {LU}[unsafe_offset={LUb.index([j, j])}]")
    cg.emit(f"    if Bool({u} < 0.0):")
    cg.emit(f"        {sg} = -{sg}")
    cg.emit(f"    {ld} += {_mm().call('log', '1', f'abs({u})')}")
    cg.emit(f"if {info} != 0:")
    cg.emit(f"    {sg} = 0.0")
    cg.emit(f"    {ld} = NEG_INF")
    return sg, ld


def _det(cg, node):
    """det(A) = sign * exp(logabsdet), which is how numpy's ``det`` computes it."""
    nd = _nd()
    (a,), (o,) = node.inputs, node.outputs
    A = _materialize(cg, a)
    sg, ld = _slogdet_core(cg, A, _sdim(a, A, 0))
    r = cg.fresh("s")
    cg.emit(f"var {r} = {sg} * {_mm().call('exp', '1', ld)}")
    cg.vals[o] = nd.Scal(r, "float64")


def _slogdet(cg, node):
    nd = _nd()
    (a,) = node.inputs
    A = _materialize(cg, a)
    sg, ld = _slogdet_core(cg, A, _sdim(a, A, 0))
    cg.vals[node.outputs[0]] = nd.Scal(sg, "float64")
    cg.vals[node.outputs[1]] = nd.Scal(ld, "float64")


def _lu_factor(cg, node):
    """``LUFactor``: (LU, pivots) as ``getrf``; the factor is all NaN when a pivot is exactly zero,
    as PyTensor's ``perform``. Pivots are held as Int64 (PyTensor types them int32)."""
    nd = _nd()
    (a,) = node.inputs
    A = _materialize(cg, a)
    n = _sdim(a, A, 0)
    LU, LUb, piv, info = _lu_core(cg, A, n)
    _nan_if(cg, f"{info} != 0", LU, nd._mul(n, n))
    cg.vals[node.outputs[0]] = LUb
    cg.vals[node.outputs[1]] = nd.Buf(piv, "int64", [n], ["1"])


def _pivot_to_perm(cg, node):
    """Row swaps -> permutation: apply the swaps to arange(n) (``inverse=True``) and invert that
    for ``inverse=False`` (PyTensor uses argsort; for a permutation that is the inverse)."""
    nd = _nd()
    (p,), (o,) = node.inputs, node.outputs
    P = cg.vals[p]
    n = _sdim(p, P, 0)
    q = _alloc_i64(cg, [n])
    j, k, t = cg.fresh("j"), cg.fresh("p"), cg.fresh("p")
    cg.emit(f"for {j} in range({n}):")
    cg.emit(f"    {q}[unsafe_offset={j}] = Int64({j})")
    cg.emit(f"for {j} in range({n}):")
    cg.emit(f"    var {k} = Int({cg.scalar_of(P, [j])})")
    cg.emit(f"    var {t} = {q}[unsafe_offset={j}]")
    cg.emit(f"    {q}[unsafe_offset={j}] = {q}[unsafe_offset={k}]")
    cg.emit(f"    {q}[unsafe_offset={k}] = {t}")
    if not node.op.inverse:
        q = _invert_perm(cg, q, n)
    cg.vals[o] = nd.Buf(q, "int64", [n], ["1"])


def _invert_perm(cg, q, n):
    r = _alloc_i64(cg, [n])
    j = cg.fresh("j")
    cg.emit(f"for {j} in range({n}):")
    cg.emit(f"    {r}[unsafe_offset=Int({q}[unsafe_offset={j}])] = Int64({j})")
    return r


def _is_perm(v):
    """Whether ``v`` is the output of ``PivotToPermutations`` (batched or not)."""
    if v.owner is None:
        return False
    op = v.owner.op
    return isinstance(op, PivotToPermutations) or (isinstance(op, Blockwise) and isinstance(op.core_op, PivotToPermutations))


def _argsort_perm(cg, node):
    """argsort of a permutation (from ``PivotToPermutations``) is its inverse."""
    nd = _nd()
    (p,), (o,) = node.inputs[:1], node.outputs
    P = cg.vals[p]
    n = _sdim(p, P, 0)
    src = P.ptr if (P.strides == ["1"] and P.offset == "0" and P.dtype == "int64") else None
    if src is None:
        src = _alloc_i64(cg, [n])
        j = cg.fresh("j")
        cg.emit(f"for {j} in range({n}):")
        cg.emit(f"    {src}[unsafe_offset={j}] = Int64(Int({cg.scalar_of(P, [j])}))")
    cg.vals[o] = nd.Buf(_invert_perm(cg, src, n), "int64", [n], ["1"])


# ------------------------------------------------------------------ Blockwise (batched) linear algebra
_BATCHABLE = (Cholesky, Eigh, Eigvalsh, SVD, SolveTriangular, Solve, CholeskySolve, MatrixInverse, Det, SLogDet, LUFactor,
              PivotToPermutations, AllocDiag, ArgSortOp, AdvancedSubtensor)


def _bw_core(node):
    """``(core_node, batch_ndims, in_dims, out_dims)`` for a Blockwise node: the core op applied
    to dummy inputs of the core type (static core extents kept), the number of leading batch
    dims of the output, and the gufunc dim names per input / output."""
    from pytensor.tensor.type import TensorType
    from pytensor.tensor.utils import _parse_gufunc_signature
    op = node.op
    in_dims, out_dims = _parse_gufunc_signature(op.signature)
    core_in = [TensorType(x.type.dtype, shape=x.type.shape[x.type.ndim - len(d):])()
               for x, d in zip(node.inputs, in_dims)]
    core = op.core_op.make_node(*core_in)
    nb = node.outputs[0].type.ndim - len(out_dims[0])
    return core, nb, in_dims, out_dims


def _bw_claims(node):
    if not isinstance(node.op.core_op, _BATCHABLE):
        return False
    try:
        core, nb, in_dims, out_dims = _bw_core(node)
    except Exception:  # noqa: BLE001 (core op refuses the core types)
        return False
    if isinstance(core.op, ArgSortOp):          # 1-D integer argsort (permutation inverses)
        x = core.inputs[0]
        if not (x.type.ndim == 1 and x.type.dtype.startswith(("int", "uint")) and core.op.axis in (0, -1)
                and _is_perm(node.inputs[0])):
            return False
    elif isinstance(core.op, AdvancedSubtensor):  # x[perm] on the leading core dim
        if not _row_gather_ok(core):
            return False
    elif not claims(core):
        return False
    # every core output dim is named by some input or static (AllocDiag's n + |offset|)
    named = {n for d in in_dims for n in d}
    if isinstance(core.op, SVD):
        named.add("k")  # min(m, n)
    return nb >= 1 and all(n in named or co.type.shape[j] is not None
                           for co, d in zip(core.outputs, out_dims) for j, n in enumerate(d))


def _blockwise(cg, node):
    """Loop over the batch dims and emit the core op once inside the loop, on strided views of
    the inputs; each core result is copied into its slice of the batched output. Batch dims
    of static extent 1 broadcast; other batch dims are taken as equal across inputs
    (PyTensor's Blockwise does not broadcast at runtime either)."""
    nd = _nd()
    core, nb, in_dims, out_dims = _bw_core(node)
    vals = [_materialize(cg, x) for x in node.inputs]
    dimexpr = {}
    for x, v, d in zip(node.inputs, vals, in_dims):
        k = x.type.ndim - len(d)
        for j, name in enumerate(d):
            dimexpr.setdefault(name, _sdim(x, v, k + j))
    if isinstance(core.op, SVD):
        dimexpr["k"] = f"min({dimexpr['m']}, {dimexpr['n']})"
    o0 = node.outputs[0]
    bshape = []
    for d in range(nb):
        e = str(o0.type.shape[d]) if o0.type.shape[d] is not None else None
        if e is None:
            for x, v, din in zip(node.inputs, vals, in_dims):
                pad = nb - (x.type.ndim - len(din))
                if d >= pad and x.type.shape[d - pad] != 1:
                    e = v.shape[d - pad]
                    break
        bshape.append(e or "1")
    outs = []
    for o, co, d in zip(node.outputs, core.outputs, out_dims):
        cshape = [dimexpr[n] if n in dimexpr else str(co.type.shape[j]) for j, n in enumerate(d)]
        shape = bshape + cshape
        if o.type.dtype == "float64":
            ptr = cg.alloc("float64", shape)
        else:
            ptr = _alloc_i64(cg, shape)
        outs.append(nd.Buf(ptr, "float64" if o.type.dtype == "float64" else "int64", shape, cg.c_strides(shape)))
    bi = _loop(cg, bshape)
    for x, v, din, cv in zip(node.inputs, vals, in_dims, core.inputs):
        k = x.type.ndim - len(din)
        pad = nb - k
        off = v.offset
        for d in range(k):
            if x.type.shape[d] != 1:
                off = nd._add(off, nd._mul(bi[pad + d], v.strides[d]))
        cg.vals[cv] = nd.Buf(v.ptr, v.dtype, v.shape[k:], v.strides[k:], off, mask=v.mask)
    if isinstance(core.op, ArgSortOp):
        _argsort_int_stable(cg, core)
    elif isinstance(core.op, AdvancedSubtensor):
        _row_gather(cg, core)
    else:
        emit(cg, core)
    for co, ob in zip(core.outputs, outs):
        cval = cg.vals[co]
        off = "0"
        for d in range(nb):
            off = nd._add(off, nd._mul(bi[d], ob.strides[d]))
        dst = nd.Buf(ob.ptr, ob.dtype, ob.shape[nb:], ob.strides[nb:], off)
        cg.copy_into(dst, cval, ob.shape[nb:])
    cg.ind -= nb
    for o, ob in zip(node.outputs, outs):
        cg.vals[o] = ob


def _batched_dot(cg, node):
    """``BatchedDot`` (k, n, p) x (k, p, m) -> (k, n, m) (the gradient of batched Cholesky): per
    batch, out[i, :] = sum_q x[i, q] * y[q, :], q ascending, as row axpys."""
    nd = _nd()
    (x, y), (o,) = node.inputs, node.outputs
    X, Y = _materialize(cg, x), _materialize(cg, y)
    k = next((s for s in (o.type.shape[0], x.type.shape[0], y.type.shape[0]) if s not in (None, 1)), None)
    k = str(k) if k is not None else (X.shape[0] if x.type.shape[0] != 1 else Y.shape[0])
    n, p, m = _sdim(x, X, 1), _sdim(x, X, 2), _sdim(y, Y, 2)
    ptr = cg.alloc("float64", [k, n, m])
    ob = nd.Buf(ptr, "float64", [k, n, m], cg.c_strides([k, n, m]))
    _fill(cg, ptr, nd._mul(k, nd._mul(n, m)), "0.0")
    b, i, q, c, s = cg.fresh("j"), cg.fresh("j"), cg.fresh("j"), cg.fresh("j"), cg.fresh("s")
    xb = "0" if x.type.shape[0] == 1 else b
    yb = "0" if y.type.shape[0] == 1 else b
    cg.emit(f"for {b} in range({k}):")
    cg.emit(f"    for {i} in range({n}):")
    cg.emit(f"        for {q} in range({p}):")
    cg.emit(f"            var {s} = {cg.scalar_of(X, [xb, i, q])}")
    cg.emit(f"            for {c} in range({m}):")
    cg.emit(f"                {ptr}[unsafe_offset={ob.index([b, i, c])}] += {s} * {cg.scalar_of(Y, [yb, q, c])}")
    cg.vals[o] = ob


def _argsort_int_stable(cg, node):
    """Stable insertion argsort of a 1-D integer vector (inside a batched ``Blockwise``, where
    the input's producer is not visible). On distinct values, a permutation from
    ``PivotToPermutations`` included, this is exactly NumPy's argsort; O(n^2) worst case."""
    nd = _nd()
    (x,), (o,) = node.inputs, node.outputs
    X = cg.vals[x]
    n = _sdim(x, X, 0)
    q = _alloc_i64(cg, [n])
    i, j, key, kv = cg.fresh("j"), cg.fresh("j"), cg.fresh("p"), cg.fresh("p")
    cg.emit(f"for {i} in range({n}):")
    cg.emit(f"    {q}[unsafe_offset={i}] = Int64({i})")
    cg.emit(f"for {i} in range(1, {n}):")
    cg.emit(f"    var {key} = {q}[unsafe_offset={i}]")
    cg.emit(f"    var {kv} = Int64({cg.scalar_of(X, [f'Int({key})'])})")
    cg.emit(f"    var {j} = {i} - 1")
    cg.emit(f"    while {j} >= 0 and Int64({cg.scalar_of(X, [f'Int({q}[unsafe_offset={j}])'])}) > {kv}:")
    cg.emit(f"        {q}[unsafe_offset={j} + 1] = {q}[unsafe_offset={j}]")
    cg.emit(f"        {j} -= 1")
    cg.emit(f"    {q}[unsafe_offset={j} + 1] = {key}")
    cg.vals[o] = nd.Buf(q, "int64", [n], ["1"])


def _row_gather_ok(node):
    r = _adv_parse(node, inc=False)
    if r is None:
        return False
    x, ents = r
    return (x.type.dtype == "float64" and ents[0] is not None and ents[0].type.ndim == 1
            and all(e is None for e in ents[1:]))


def _row_gather(cg, node):
    """out[i, ...] = x[idx[i], ...] (negative indices wrap), the core of a batched permutation."""
    nd = _nd()
    x, ents = _adv_parse(node, inc=False)
    idx = ents[0]
    o = node.outputs[0]
    X, I = _materialize(cg, x), cg.vals[idx]
    rows = _sdim(idx, I, 0)
    shape = [rows] + [_sdim(x, X, d) for d in range(1, x.type.ndim)]
    ptr = cg.alloc("float64", shape)
    ob = nd.Buf(ptr, "float64", shape, cg.c_strides(shape))
    li = _loop(cg, shape)
    q = cg.fresh("q")
    cg.emit(f"var {q} = Int({cg.scalar_of(I, [li[0]])})")
    cg.emit(f"if {q} < 0:")
    cg.emit(f"    {q} += {_sdim(x, X, 0)}")
    cg.emit(f"{ptr}[unsafe_offset={ob.index(li)}] = {cg.scalar_of(X, [q] + li[1:])}")
    cg.ind -= len(shape)
    cg.vals[o] = ob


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
    """``(B, first)``: the broadcast shape of the index arrays and where it goes in the result
    (the first index dim when the arrays are consecutive, else 0). Each entry of ``B`` is an int,
    or None when it is known only at run time (#28). ``(None, None)`` when two static extents
    other than 1 differ (the arrays cannot broadcast)."""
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
        ext.discard(1)
        static = ext - {None}
        if len(static) > 1:
            return None, None
        if static:
            B.append(static.pop())
        else:
            B.append(None if None in ext else 1)
    return B, (pos[0] if consecutive else 0)


def _adv_bshape(cg, arrs, Is, Bs):
    """Int expressions of the broadcast shape ``Bs`` (from ``_adv_layout``) and, per index
    array, a function giving its read index along each of its dims from the loop indices.

    A run-time extent is the max of the arrays' extents there (NumPy broadcasting: each is 1 or
    the common length). An array whose extent is known only at run time and that shares the
    dim with another array reads element 0 when its extent is 1."""
    nd = _nd()
    nb = len(Bs)
    B, read = [], []
    for j, b in enumerate(Bs):
        exts = []
        for e, I in zip(arrs, Is):
            jj = j - (nb - e.type.ndim)
            if jj < 0 or e.type.shape[jj] == 1:
                continue
            if e.type.shape[jj] is not None:
                exts.append(str(e.type.shape[jj]))
            elif isinstance(I, nd.Buf):
                exts.append(I.shape[jj])
            else:
                raise NotImplementedError("MojoND: advanced index array without a buffer and with a "
                                          "run-time shape; give the index array a static shape")
        if b is not None:
            B.append(str(b))
        elif len(exts) == 1:
            B.append(exts[0])
        else:
            e0 = exts[0]
            for e1 in exts[1:]:
                e0 = f"max({e0}, {e1})"
            B.append(e0)
        read.append(exts)

    def index(e, I, own):
        """Read index of array ``e`` along its dims, ``own`` its loop indices."""
        out = []
        for jj in range(e.type.ndim):
            j = jj + nb - e.type.ndim
            s = e.type.shape[jj]
            if s == 1:
                out.append("0")
            elif s is None and len(read[j]) > 1:
                out.append(f"({own[jj]} if ({I.shape[jj]}) != 1 else 0)")
            else:
                out.append(own[jj])
        return out
    return B, index


def _adv_claims(node, inc):
    r = _adv_parse(node, inc)
    if r is None:
        return False
    x, ents = r
    if x.type.dtype != "float64" or node.outputs[0].type.dtype != "float64":
        return False
    arrs = [e for e in ents if e is not None]
    if _adv_layout(x, ents)[0] is None:        # extents may be run-time (#28), not conflicting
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
    Bs, first = _adv_layout(x, ents)
    B, read_index = _adv_bshape(cg, arrs, Is, Bs)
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
            cg.emit(f"var {q} = Int({cg.scalar_of(I, read_index(e, I, own))})")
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
