"""PyTensor FunctionGraph -> Mojo C-ABI shared library (Phase 3 codegen).

Buffer model
------------
Every array is a typed pointer plus a shape, strides and an element offset; each of
these is a Mojo expression string. Static dims (known from the PyTensor type) are
emitted as literals and runtime dims are read from a shape table. Views
(DimShuffle, Squeeze, Subtensor with constant indices, ScalarFromTensor,
CheckParameterValue) never copy. 0-d values are Mojo locals; arrays whose dims
are all broadcastable and whose value is a scalar are "Bcast" values.

Fusion
------
For each Elemwise node E whose output is 1-D of length n, a loop over n is emitted
that also absorbs, when they have no other clients:
  * producers: AdvancedSubtensor gather src[idx[i]], and the row mat-vec
    Squeeze(Dot(A(n,K), ExpandDims(b))), evaluated per element;
  * consumers: Sum over all axes, Squeeze(Dot(AT(K,n), ExpandDims(out))) (K
    accumulators) and AdvancedIncSubtensor scatter-add (accumulated into a zeroed
    temp; base + acc is added when the node is reached), seen through
    CheckParameterValue.
The loop body is emitted twice: at SIMD width W and at width 1 for the tail.

ABI of the generated library <m>
--------------------------------
  int32 <m>_run(int64* tab, int64* shp)          generic, used by MojoNDLinker
      tab: buffer addresses [inputs..., array constants..., outputs...]
      shp: dims of each input, then of each output, concatenated
  int32 <m>_dim(const double* data)              sampler ABI (flat 1-D input x)
  int32 <m>_logp_grad(const double* data, const double* x, double* grad, double* logp)
      data: [n_const, offset_1 .. offset_n, payload...] as float64 slots.
            Int64 values are stored bitwise. Offsets may repeat for read-only data.
Return status: 0 ok, 1 a CheckParameterValue / non-finite condition failed.
"""
from __future__ import annotations

import importlib  # noqa: F401
import math
import os
import re
import subprocess
from dataclasses import dataclass, field

import numpy as np
from pytensor.graph.basic import Constant
from pytensor.raise_op import CheckAndRaise
from pytensor.scalar import basic as ps
from pytensor.scalar import math as psm
from pytensor.scalar.loop import ScalarLoop
from pytensor.tensor import subtensor as _st
from pytensor.tensor.basic import (
    Alloc,
    Join,
    MakeVector,
    ScalarFromTensor,
    TensorFromScalar,
)
from pytensor.tensor.elemwise import CAReduce, DimShuffle, Elemwise
from pytensor.tensor.math import Dot, Sum
from pytensor.tensor.shape import Reshape, Shape_i
from pytensor.tensor.subtensor import AdvancedIncSubtensor, AdvancedSubtensor, Subtensor

from . import mojo_math as mm
from ._paths import (
    atomic_write_text,
    build_hint,
    default_cache_dir,
    find_mojo,
    lib_name,
    mojo_env,
    source_digest,
)

# PyTensor 3.x folded the *1 variants into the general ops; keep both names when present.
AdvancedSubtensor1 = getattr(_st, "AdvancedSubtensor1", AdvancedSubtensor)
AdvancedIncSubtensor1 = getattr(_st, "AdvancedIncSubtensor1", AdvancedIncSubtensor)

CACHE = default_cache_dir()
W = int(os.environ.get("PYTENSOR_MOJO_SIMD", "8"))
UNROLL = int(os.environ.get("PYTENSOR_MOJO_UNROLL", "1"))
if UNROLL not in (1, 2, 4):
    raise ValueError("PYTENSOR_MOJO_UNROLL must be 1, 2 or 4")
COLDOT_MAX_K = 64   # max SIMD accumulators of one fused column-dot (X^T @ w)
# Opt-in: x / splat(s) -> x * splat(1 / s) inside SIMD loops (changes rounding by <= 1-2 ulp).
RECIP = os.environ.get("PYTENSOR_MOJO_RECIP", "0") == "1"
# exp/log/log1p/expm1/gammaln come from pytensor_mojo.mojo_math (vectorized; PYTENSOR_MOJO_LIBM=1
# switches them back to per-lane libm). PYTENSOR_MOJO_STDEXP is retired (Mojo std exp ~1e-12 rel).

MTYPE = {"float64": "Float64", "int64": "Int64", "bool": "Bool"}
# Elemwise outputs stored in float64 workspace buffers: bool as 0/1 masks, and integers
# (including PyTensor 3.4 ScalarLoop step counts, exact for magnitudes below 2**53).
_F64_STORED = ("float64", "bool", "int8", "int16", "int32", "int64")
DT = {"float64": "DType.float64", "int64": "DType.int64", "bool": "DType.bool"}


def _hyp2f1_partials(sop):
    """Match PyTensor's Grad2F1Loop even after unused derivatives were pruned.

    Each retained partial uses a reciprocal of its parameter plus the step
    counter. Leave unfamiliar graphs to the ordinary ScalarLoop implementation.
    """
    if not isinstance(sop, psm.Grad2F1Loop):
        return ()
    from pytensor.graph.traversal import ancestors

    fg = sop.fgraph
    n, rem = divmod(len(fg.outputs) - 5, 3)
    if rem or not 1 <= n <= 3 or len(fg.inputs) != 3 * n + 9:
        return ()
    params = {v: i for i, v in enumerate(fg.inputs[-5:-2])}
    indices = []
    for out in fg.outputs[:n]:
        idx = {
            params[v]
            for t in ancestors([out])
            if t.owner and isinstance(t.owner.op, ps.Reciprocal)
            for v in ancestors(t.owner.inputs)
            if v in params
        }
        if len(idx) != 1:
            return ()
        indices.append(idx.pop())
    return indices


def _flit(v) -> str:
    v = float(v)
    if math.isnan(v):
        return "NAN"
    if math.isinf(v):
        return "POS_INF" if v > 0 else "NEG_INF"
    return repr(v)


def _static_int(e):
    """Value of a shape expression made only of integer literals, + - * // ( ) and max, else None."""
    import re
    e = str(e)
    if not re.fullmatch(r"(?:[0-9+\-*() ,<]|//|max|min|if|else)+", e):
        return None
    try:
        return int(eval(e, {"__builtins__": {}, "max": max, "min": min}))
    except Exception:  # noqa: BLE001
        return None


# ---------------------------------------------------------------- run-time integer sizes
_INT_DTYPES = ("int8", "int16", "int32", "int64", "uint8", "uint16", "uint32")
_INT_FREE: set = set()   # graph inputs an integer size may read (set by missing_ops and Codegen)


def _is_int0(v):
    return getattr(v.type, "ndim", 0) == 0 and str(v.type.dtype) in _INT_DTYPES


def _is_ib0(v):
    """0-d integer or bool (shape predicates, e.g. slice-length checks of a gradient)."""
    return getattr(v.type, "ndim", 0) == 0 and str(v.type.dtype) in _INT_DTYPES + ("bool",)


def _int_sop(sop, args):
    """Outputs of scalar op ``sop`` on Int expressions ``args``, as Int expressions, or None."""
    if isinstance(sop, ps.Composite):
        # per output: an Int expression, or None for outputs that are not integer arithmetic
        # (a fused Composite can mix an int size with a float cast of it)
        env = dict(zip(sop.fgraph.inputs, args))
        for n in sop.fgraph.toposort():
            a = []
            for x in n.inputs:
                if env.get(x) is not None:
                    a.append(env[x])
                elif isinstance(x, Constant) and _is_int0(x):
                    a.append(str(int(x.data)))
                elif isinstance(x, Constant) and _is_ib0(x):
                    a.append("True" if x.data else "False")
                else:
                    a = None
                    break
            r = None if a is None else _int_sop(n.op, a)
            if r is None or not all(_is_ib0(o) for o in n.outputs):
                r = [None] * len(n.outputs)
            env.update(zip(n.outputs, r))
        out = [env.get(o) for o in sop.fgraph.outputs]
        return None if all(e is None for e in out) else out
    if isinstance(sop, ps.Add):
        return ["(" + " + ".join(args) + ")"]
    if isinstance(sop, ps.Mul):
        return ["(" + " * ".join(args) + ")"]
    if isinstance(sop, ps.Sub):
        return [f"({args[0]} - {args[1]})"]
    if isinstance(sop, ps.Neg):
        return [f"(-{args[0]})"]
    if isinstance(sop, ps.IntDiv):
        return [f"({args[0]} // {args[1]})"]
    if isinstance(sop, ps.Minimum):
        return [f"min({args[0]}, {args[1]})"]
    if isinstance(sop, ps.Maximum):
        return [f"max({args[0]}, {args[1]})"]
    cmp = {ps.EQ: "==", ps.NEQ: "!=", ps.LT: "<", ps.GT: ">", ps.LE: "<=", ps.GE: ">="}
    if type(sop) in cmp:
        return [f"({args[0]} {cmp[type(sop)]} {args[1]})"]
    if isinstance(sop, (ps.OR, ps.AND)):
        return ["(" + (" or " if isinstance(sop, ps.OR) else " and ").join(args) + ")"]
    if isinstance(sop, ps.Invert):
        return [f"(not {args[0]})"]
    if isinstance(sop, ps.Switch):
        return [f"({args[1]} if {args[0]} else {args[2]})"]
    if isinstance(sop, (ps.Identity, ps.Cast)) and str(getattr(sop, "o_type", "int64")) in _INT_DTYPES + ("int64",):
        return [args[0]]
    return None


def int_expr(var, leaf):
    """Int expression (valid Mojo and Python) of a 0-d integer variable, or None.

    The expression only reads integer literals and the names ``leaf`` returns for ``Shape_i``
    outputs and graph inputs, all defined before the workspace arena, so buffer sizes and loop
    bounds built from it can be hoisted, and the Python caller can evaluate output shapes.
    """
    if isinstance(var, Constant):
        if _is_int0(var):
            return str(int(var.data))
        return ("True" if var.data else "False") if _is_ib0(var) else None
    if not _is_ib0(var):
        return None
    own = var.owner
    if own is None or isinstance(own.op, Shape_i):
        return leaf(var) if _is_int0(var) else None
    if isinstance(own.op, (ScalarFromTensor, TensorFromScalar)):
        return int_expr(own.inputs[0], leaf)
    if isinstance(own.op, Elemwise):
        args = [int_expr(x, leaf) for x in own.inputs]
        if any(a is None for a in args):
            return None
        r = _int_sop(own.op.scalar_op, args)
        return None if r is None else r[own.outputs.index(var)]
    return None


def int_expr_ok(var):
    """Static form of ``int_expr`` for ``missing_ops``: free inputs must be top-level graph inputs."""
    return int_expr(var, lambda v: "n" if v.owner is not None or v in _INT_FREE else None) is not None


def slice_len(start, stop, step, n):
    """(offset, length) Int expressions of ``range(n)[start:stop:step]``; bounds are ints, Int
    expressions (str) or None, ``step`` a nonzero int. Python slice semantics."""
    def norm(e, lo, hi):
        if isinstance(e, int):
            return f"min(max({e} + {n}, {lo}), {hi})" if e < 0 else f"min({e}, {hi})"
        return f"min(max(({e}) + ({n}) if ({e}) < 0 else ({e}), {lo}), {hi})"
    if step > 0:
        a = "0" if start is None else norm(start, 0, n)
        b = n if stop is None else norm(stop, 0, n)
    else:
        a = f"({n} - 1)" if start is None else norm(start, -1, f"({n} - 1)")
        b = "(-1)" if stop is None else norm(stop, -1, f"({n} - 1)")
    if step == 1:
        return a, (b if a == "0" else f"max({b} - {a}, 0)")
    if step > 0:
        return a, f"max(({b} - {a} + {step - 1}) // {step}, 0)"
    return a, f"max(({a} - {b} + {-step - 1}) // {-step}, 0)"


def _real_strides(shape):
    """Row-major strides of ``shape`` (extent-1 dims keep their true stride)."""
    st, acc = [], "1"
    for d in reversed(shape):
        st.append(acc)
        acc = _mul(acc, d)
    return list(reversed(st))


def _c_contiguous(b) -> bool:
    """True when ``b`` is laid out row-major without gaps (extent-1 dims are ignored)."""
    for n, st, want in zip(b.shape, b.strides, _real_strides(b.shape)):
        if str(n) == "1" or _static_int(n) == 1:
            continue
        if st == want:
            continue
        a, w = _static_int(st), _static_int(want)
        if a is None or w is None or a != w:
            return False
    return True


def reshape_target(node):
    """Static output shape of a Reshape node as a list of ints, or None when not static."""
    o, sh = node.outputs[0], node.inputs[1]
    if all(d is not None for d in o.type.shape):
        return [int(d) for d in o.type.shape]
    if not isinstance(sh, Constant):
        return None
    want = [int(v) for v in np.asarray(sh.data).ravel()]
    xs = node.inputs[0].type.shape
    if any(d is None for d in xs):
        return None
    total = int(np.prod(xs)) if xs else 1
    if want.count(-1) == 1:
        rest = int(np.prod([v for v in want if v != -1])) if len(want) > 1 else 1
        want[want.index(-1)] = total // rest if rest else 0
    return want if int(np.prod(want)) == total else None


def reshape_target_items(node):
    """The target shape of a Reshape node as a list of int constants and 0-d integer variables,
    or None when it is neither a constant nor a ``MakeVector`` of scalars."""
    sh = node.inputs[1]
    if isinstance(sh, Constant):
        return [int(v) for v in np.asarray(sh.data).ravel()]
    if sh.owner is not None and isinstance(sh.owner.op, MakeVector):
        return [int(x.data) if isinstance(x, Constant) else x for x in sh.owner.inputs]
    return None


def reshape_runtime_ok(node):
    """Static form of ``Codegen.reshape``'s run-time target: every entry a constant or an
    ``int_expr`` of input shapes and integer inputs."""
    items = reshape_target_items(node)
    return items is not None and all(isinstance(x, int) or int_expr_ok(x) for x in items)


def _shape_vector_only(fgraph, var):
    """True when every client of ``var`` reads it as a Reshape target shape."""
    cl = fgraph.clients.get(var, [])
    return bool(cl) and all(isinstance(getattr(c, "op", None), Reshape) and i == 1 for c, i in cl)


RESHAPE_MSG = ("MojoND: unsupported op Reshape[shape from a computed value]: the target shape "
               "must be constants or integer expressions of input shapes and int64 inputs "
               "(e.g. (x.shape[0] // 2, -1) or (n, -1)); give the reshape a static shape instead "
               "(constant sizes, or pt.specify_shape on its input)")


_SIZE_HINT = "compute them from int64 inputs or shapes, or give the value a static shape"

INC_INDEX_MSG = ("MojoND: unsupported op IncSubtensor[index from a computed value]: set_subtensor / "
                 "inc_subtensor indices and slice bounds must be constants or integer expressions "
                 "of input shapes and int64 inputs (e.g. x[i], x[n:], x[:x.shape[0] - 1]); for an "
                 "index computed from float data, build an int64 index array and use "
                 "x[pt.as_tensor([i])] (advanced indexing) instead")


def _prod(xs):
    xs = [x for x in xs if x != "1"]
    return " * ".join(f"({x})" for x in xs) if xs else "1"


def _add(a, b):
    if a == "0":
        return b
    if b == "0":
        return a
    return f"{a} + {b}"


def _mul(a, b):
    if a == "0" or b == "0":
        return "0"
    if a == "1":
        return b
    if b == "1":
        return a
    return f"({a}) * ({b})"


# ---------------------------------------------------------------- values
@dataclass
class Buf:
    ptr: str
    dtype: str
    shape: list
    strides: list
    offset: str = "0"
    mask: bool = False   # float64 storage holding 0/1, read as bool (packed bool constants)

    @property
    def ndim(self):
        return len(self.shape)

    def index(self, idx):
        e = self.offset
        for i, s in zip(idx, self.strides):
            e = _add(e, _mul(i, s))
        return e


@dataclass
class Scal:
    expr: str      # Mojo expression of width-1 SIMD (Float64/SIMD[bool,1])
    dtype: str


@dataclass
class Bcast:       # array of given ndim whose every element is a scalar value
    scal: Scal
    ndim: int


@dataclass
class ScalList:    # MakeVector of bool scalars (only consumed by All)
    items: list
    dtype: str


@dataclass
class Virtual:     # value consumed entirely inside a fused loop; never materialized
    pass


@dataclass
class RowGather:   # src[idx] along dim 0 (idx 1-D, non-negative), read in place by N-d Elemwise loops
    src: Buf
    idx: Buf
    shape: list

    @property
    def ndim(self):
        return len(self.shape)


# ---------------------------------------------------------------- scalar ops
def _truediv(w):
    pre = f"SIMD[DType.float64, {w}]("

    def f(a, b):
        if RECIP and w != "1" and b.startswith(pre) and b.endswith(")") and b[len(pre):-1].isidentifier():
            return f"({a} * {pre}Float64(1.0) / {b[len(pre):-1]}))"
        return f"({a} / {b})"
    return f


def _ive(w, v, a):
    """Ive(v, x): the order is checked at compile time by ``ive_order_problem`` (a constant
    integer with |v| <= 2), so every lane carries the same order and sive runs one kernel."""
    return f"sive[{w}]({v}, {a})"


def _const_scalar(x):
    """Value of a constant (scalar or tensor whose elements are all equal), else None."""
    if isinstance(x, Constant):
        d = np.asarray(x.data)
        if d.size >= 1 and np.all(d == d.flat[0]):
            return float(d.flat[0])
    return None


def _order_ok(val):
    return val is not None and val == int(val) and abs(val) <= 2


def _jv_order_ok(val):
    return val is not None and val == int(val) and abs(val) <= mm.JV_MAX_ORDER


def _kve_order_ok(val):
    return val is not None and 2 * val == int(2 * val) and abs(val) <= mm.KV_MAX_ORDER


# Scalar ops whose first input (the order) must be a compile-time constant: op -> (check, reason).
# The generated kernels read the order from lane 0 and run one branch for all lanes.
_ORDER_OPS = {
    psm.Ive: (_order_ok, "Ive[order not a constant integer in -2..2]"),
    psm.Jv: (_jv_order_ok, f"Jv[order not a constant integer in -{mm.JV_MAX_ORDER}..{mm.JV_MAX_ORDER}]"),
    psm.Kve: (_kve_order_ok, (f"Kve[order not a constant integer or half-integer in "
                             f"-{mm.KV_MAX_ORDER}..{mm.KV_MAX_ORDER}]")),
}


def ive_order_problem(node):
    """Description of an unsupported Ive / Jv / Kve order in Elemwise ``node``, or None if all
    are fine.

    Ive(v, x) is emitted only for a compile-time constant integer order |v| <= 2 (I_-n = I_n),
    Jv for a constant integer order and Kve for a constant integer or half-integer order (see
    ``mojo_bessel``). Inside a Composite the order is either an inner constant or an outer input
    that is a constant.
    """
    sop = getattr(node.op, "scalar_op", None)
    if type(sop) in _ORDER_OPS:
        ok, why = _ORDER_OPS[type(sop)]
        return None if ok(_const_scalar(node.inputs[0])) else why
    if not isinstance(sop, ps.Composite):
        return None
    outer = dict(zip(sop.fgraph.inputs, node.inputs))
    for nd in sop.fgraph.apply_nodes:
        if isinstance(nd.op, ps.Composite):
            acc = set()
            _scalar_ops_of(nd.op, acc)
            for cls in _ORDER_OPS:
                if cls in acc:
                    return f"{cls.__name__}[inside a nested Composite]"
        if type(nd.op) in _ORDER_OPS:
            ok, why = _ORDER_OPS[type(nd.op)]
            v = nd.inputs[0]
            val = float(v.data) if isinstance(v, ps.ScalarConstant) else _const_scalar(outer.get(v))
            if not ok(val):
                return why
    return None


def _pymc_bessel(w):
    """PyMC's own scaled Bessel scalar ops (pymc.distributions.dist_math.I0e / I1e), used by the
    VonMises and Rice logp. Keyed by class, so only present when PyMC is importable."""
    try:
        from pymc.distributions import dist_math as _dm
    except ImportError:   # pragma: no cover - PyMC is a test dependency
        return {}
    return {_dm.I0e: lambda a: mm.call("i0e", w, a), _dm.I1e: lambda a: mm.call("i1e", w, a)}


def _sop_table(w):
    F = f"SIMD[DType.float64, {w}]"
    return {
        ps.Add: lambda *a: "(" + " + ".join(a) + ")",
        ps.Mul: lambda *a: "(" + " * ".join(a) + ")",
        ps.Sub: lambda a, b: f"({a} - {b})",
        ps.TrueDiv: _truediv(w),
        ps.Neg: lambda a: f"(-{a})",
        ps.Sqr: lambda a: f"({a} * {a})",
        ps.Sqrt: lambda a: f"sqrt({a})",
        ps.Exp: lambda a: mm.call("exp", w, a),
        ps.Log: lambda a: mm.call("log", w, a),
        ps.Log1p: lambda a: mm.call("log1p", w, a),
        ps.Reciprocal: lambda a: f"({F}(1.0) / {a})",
        ps.Identity: lambda a: a,
        ps.Abs: lambda a: f"abs({a})",
        ps.Maximum: lambda a, b: f"max({a}, {b})",
        ps.Minimum: lambda a, b: f"min({a}, {b})",
        psm.Sigmoid: lambda a: f"({F}(1.0) / ({F}(1.0) + {mm.call('exp', w, '-' + a)}))",
        psm.Softplus: lambda a: f"(max({a}, {F}(0.0)) + {mm.call('log1p', w, mm.call('exp', w, '-abs(' + a + ')'))})",
        ps.GE: lambda a, b: f"{a}.ge({b})",
        ps.GT: lambda a, b: f"{a}.gt({b})",
        ps.LE: lambda a, b: f"{a}.le({b})",
        ps.LT: lambda a, b: f"{a}.lt({b})",
        ps.EQ: lambda a, b: f"{a}.eq({b})",
        ps.NEQ: lambda a, b: f"{a}.ne({b})",
        ps.AND: lambda a, b: f"({a} & {b})",
        ps.OR: lambda a, b: f"({a} | {b})",
        ps.Invert: lambda a: f"(~{a})",
        ps.Switch: lambda c, a, b: f"{c}.select({a}, {b})",
        # Phase 4 special functions
        psm.GammaLn: lambda a: mm.call("gammaln", w, a),
        psm.Psi: lambda a: mm.call("psi", w, a),
        psm.Erf: lambda a: mm.call("erf", w, a),
        psm.Erfc: lambda a: mm.call("erfc", w, a),
        psm.Erfcx: lambda a: mm.call("erfcx", w, a),
        psm.I0: lambda a: mm.call("i0", w, a),
        psm.I1: lambda a: mm.call("i1", w, a),
        psm.Ive: lambda v, a: _ive(w, v, a),
        # issue #19: Bessel J, K (mojo_bessel.py); orders checked by ive_order_problem
        psm.J0: lambda a: mm.call("j0", w, a),
        psm.J1: lambda a: mm.call("j1", w, a),
        psm.Jv: lambda v, a: f"sjv[{w}]({v}, {a})",
        psm.Kve: lambda v, a: f"skve[{w}]({v}, {a})",
        psm.TriGamma: lambda a: mm.call("trigamma", w, a),
        psm.PolyGamma: lambda n, a: f"vpolygamma[{w}]({n}, {a})",
        psm.Erfinv: lambda a: mm.call("erfinv", w, a),
        psm.Erfcinv: lambda a: mm.call("erfcinv", w, a),
        psm.Gamma: lambda a: f'vlibm1["tgamma", {w}]({a})',
        ps.Exp2: lambda a: f'vlibm1["exp2", {w}]({a})',
        # issue #20: regularized incomplete gamma / beta (per-lane kernels, mojo_incomplete.py)
        psm.GammaInc: lambda k, x: f"vgammainc[{w}]({k}, {x})",
        psm.GammaIncC: lambda k, x: f"vgammaincc[{w}]({k}, {x})",
        psm.BetaInc: lambda a, b, x: f"vbetainc[{w}]({a}, {b}, {x})",
        # issue #21: Owen's T and Gauss 2F1 (per-lane kernels, mojo_owens_hyp.py)
        psm.Owens_t: lambda h, a: f"vowens_t[{w}]({h}, {a})",
        psm.Hyp2F1: lambda a, b, c, z: f"vhyp2f1[{w}]({a}, {b}, {c}, {z})",
        **_pymc_bessel(w),
        ps.Expm1: lambda a: mm.call("expm1", w, a),
        psm.Log1mexp: lambda a: f"vlog1mexp[{w}]({a})",
        ps.Pow: lambda a, b: f"vpow[{w}]({a}, {b})",
        ps.Sign: lambda a: f"vsign[{w}]({a})",
        ps.IsInf: lambda a: f"({a}.eq(SIMD[DType.float64, {w}](POS_INF)) | {a}.eq(SIMD[DType.float64, {w}](NEG_INF)))",
        ps.IsNan: lambda a: f"_isnan[{w}]({a})",   # bit test; SIMD .ne() is ordered
        ps.Floor: lambda a: f'vlibm1["floor", {w}]({a})',
        ps.Ceil: lambda a: f'vlibm1["ceil", {w}]({a})',
        ps.Log2: lambda a: f'vlibm1["log2", {w}]({a})',
        ps.Log10: lambda a: f'vlibm1["log10", {w}]({a})',
        ps.Tanh: lambda a: mm.call("tanh", w, a),
        ps.Cos: lambda a: f'vlibm1["cos", {w}]({a})',
        ps.Sin: lambda a: f'vlibm1["sin", {w}]({a})',
        ps.Tan: lambda a: f'vlibm1["tan", {w}]({a})',
        ps.Sinh: lambda a: f'vlibm1["sinh", {w}]({a})',
        ps.Cosh: lambda a: f'vlibm1["cosh", {w}]({a})',
        ps.ArcSin: lambda a: f'vlibm1["asin", {w}]({a})',
        ps.ArcCos: lambda a: f'vlibm1["acos", {w}]({a})',
        ps.ArcTan: lambda a: f'vlibm1["atan", {w}]({a})',
        ps.ArcSinh: lambda a: f'vlibm1["asinh", {w}]({a})',
        ps.ArcCosh: lambda a: f'vlibm1["acosh", {w}]({a})',
        ps.ArcTanh: lambda a: f'vlibm1["atanh", {w}]({a})',
        ps.ArcTan2: lambda a, b: f'vlibm2["atan2", {w}]({a}, {b})',
        # rint rounds half to even in the default rounding mode (= PyTensor's npy_rint code)
        ps.RoundHalfToEven: lambda a: f'vlibm1["rint", {w}]({a})',
        ps.RoundHalfAwayFromZero: lambda a: f'vlibm1["round", {w}]({a})',
        ps.Trunc: lambda a: f'vlibm1["trunc", {w}]({a})',
        # float operands; integer operands are dispatched by _typed_sop
        ps.Mod: lambda a, b: f"vfmod_py[{w}]({a}, {b})",
        ps.IntDiv: lambda a, b: f"vfloordiv[{w}]({a}, {b})",
        ps.XOR: lambda a, b: f"({a} ^ {b})",
        ps.Cast: lambda a: a,
    }


# Mojo DType of each integer dtype (bitwise ops and narrowing casts wrap in the real width).
_INT_DT = {t: f"DType.{t}" for t in ("int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64")}


def _typed_sop(sop, args, w, types, otype):
    """Scalar ops whose code depends on operand dtypes. Integer values are packed as float64
    inside kernels (exact below 2**53), bools are SIMD bool. None: use the plain table."""
    F = f"SIMD[DType.float64, {w}]"
    if isinstance(sop, ps.Cast):
        (a,), src, dst = args, types[0], otype
        if src == dst:
            return a
        if dst == "bool":
            return f"({a}).ne({F}(0))"
        if src == "bool":
            a = f"({a}).select({F}(1), {F}(0))"
            src = "int8"
        if dst == "float64":
            return a
        if dst == "float32":
            return f"({a}).cast[DType.float32]().cast[DType.float64]()"
        if dst == "int64" and src.startswith("float"):
            return f'vlibm1["trunc", {w}]({a})'      # C cast truncates toward zero
        if dst == "int64" or (dst in _INT_DT and src in _INT_DT
                              and np.iinfo(src).min >= np.iinfo(dst).min and np.iinfo(src).max <= np.iinfo(dst).max):
            return a                                  # widening integer cast
        if dst in _INT_DT:                            # narrowing: wrap as C does
            return f"({a}).cast[DType.int64]().cast[{_INT_DT[dst]}]().cast[DType.float64]()"
        raise NotImplementedError(f"MojoND: Cast {src} -> {dst}")
    if not types or not all(t in _INT_DT or t == "bool" for t in types) or otype not in _INT_DT:
        return None
    if isinstance(sop, ps.Mod):
        return f"vimod[{w}]({args[0]}, {args[1]})"
    if isinstance(sop, ps.IntDiv):
        return f"vidiv[{w}]({args[0]}, {args[1]})"
    bit = {ps.AND: "&", ps.OR: "|", ps.XOR: "^"}.get(type(sop))
    if bit is not None or isinstance(sop, ps.Invert):
        D = _INT_DT[otype]

        def ii(a, t):
            if t == "bool":
                a = f"({a}).select({F}(1), {F}(0))"
            return f"({a}).cast[DType.int64]().cast[{D}]()"
        if bit is None:
            return f"(~{ii(args[0], types[0])}).cast[DType.float64]()"
        return f"({ii(args[0], types[0])} {bit} {ii(args[1], types[1])}).cast[DType.float64]()"
    return None


HEADER = """# Generated by pytensor_mojo.ndcodegen -- do not edit.
from std.math import log, log1p, sqrt
from std.ffi import external_call
from std.memory.alloc import unsafe_alloc
from std.collections import Array

comptime W = {W}
comptime POS_INF = Float64(1.0) / Float64(0.0)
comptime NEG_INF = Float64(-1.0) / Float64(0.0)
comptime NAN = Float64(0.0) / Float64(0.0)


@always_inline
def vexp[w: Int](x: SIMD[DType.float64, w]) -> SIMD[DType.float64, w]:
    # libm exp per lane: std.math.exp(Float64) is ~1e-12 off in Mojo 1.2.
    var r = SIMD[DType.float64, w]()
    comptime for l in range(w):
        r[l] = external_call["exp", Float64](x[l])
    return r


# ---- special functions (Phase 4). libm where it is accurate; psi implemented here.
comptime PI = 3.14159265358979323846264338327950288
comptime PSI_ROOT = 1.4616321449683622  # positive root of digamma, nearest double
comptime PSI_ROOT_C0 = -9.241265521729427e-17  # psi(PSI_ROOT) (root is not exactly representable)
# Taylor coefficients of psi about PSI_ROOT, highest order first: polygamma(n, root) / n!, n = 25..1
comptime PSI_C = [5.178575795222089e-05, -7.569179582195077e-05, 0.0001106337276874743, -0.00016170622091974825, 0.00023635601564027086, -0.0003454680251063082, 0.0005049532658346026, -0.000738070938996006, 0.0010788252019162975, -0.0015769367714301987, 0.00230512632673493, -0.0033698016554393312, 0.004926781395729858, -0.007204534386356875, 0.010538791616612182, -0.015424765904948968, 0.022597648232218125, -0.033161126474847376, 0.048804288164143145, -0.07219956125645476, 0.10782405069126239, -0.16394270544240658, 0.2584997609556512, -0.44276316898359214, 0.9676722454476214]


@always_inline
def _lgamma(x: Float64) -> Float64:
    # reentrant lgamma_r: plain lgamma writes the global signgam (data race across chains)
    var sg = Int32(0)
    return external_call["lgamma_r", Float64](x, Pointer(to=sg))


# Digamma. Reflection for x <= 0; Taylor series about the positive root for
# |x - root| < 0.25 (keeps relative accuracy where psi crosses zero); otherwise the
# recurrence psi(x) = psi(x + 1) - 1/x up to y >= 10 and the asymptotic series
# log(y) - 1/(2y) - sum B_2k / (2k y^2k) through B_14 (same as Cephes / PyTensor).
def _psi(x0: Float64) -> Float64:
    var x = x0
    if x <= 0.0:
        if x == external_call["floor", Float64](x):
            if x == 0.0:
                return NEG_INF if 1.0 / x > 0.0 else POS_INF  # scipy: psi(+0) = -inf, psi(-0) = +inf
            return NAN
        # psi(x) = psi(1 - x) - pi / tan(pi x), using exact sinpi/cospi argument reduction
        var c = external_call["__cospi", Float64](x) / external_call["__sinpi", Float64](x)
        return _psi(1.0 - x) - PI * c
    var d = x - PSI_ROOT
    if abs(d) < 0.25:
        var r = Float64(0)
        comptime for k in range(25):
            comptime ck = PSI_C[k]
            r = r * d + ck
        return r * d + PSI_ROOT_C0
    # Compensated recurrence: sum 1/y in double-double (TwoSum, plus the exact FMA residual
    # of each reciprocal), so the final cancellation log(y) - sum stays accurate.
    var s_hi = Float64(0)
    var s_lo = Float64(0)
    var y = x
    while y < 10.0:
        var r = 1.0 / y
        var r_lo = (-r).fma(y, 1.0) / y      # (1 - r*y) / y, exact numerator via fma
        var t = s_hi + r
        var bb = t - s_hi
        s_lo += ((s_hi - (t - bb)) + (r - bb)) + r_lo
        s_hi = t
        y += 1.0
    var R = 1.0 / y
    var R2 = R * R
    var ser = R2 * (1.0 / 12.0 - R2 * (1.0 / 120.0 - R2 * (1.0 / 252.0 - R2 * (1.0 / 240.0
        - R2 * (1.0 / 132.0 - R2 * (691.0 / 32760.0 - R2 / 12.0))))))
    return (log(y) - s_hi) + ((-0.5 * R - ser) - s_lo)


@always_inline
def vlgamma[w: Int](x: SIMD[DType.float64, w]) -> SIMD[DType.float64, w]:
    var r = SIMD[DType.float64, w]()
    comptime for l in range(w):
        r[l] = _lgamma(x[l])
    return r


@always_inline
def vpsi[w: Int](x: SIMD[DType.float64, w]) -> SIMD[DType.float64, w]:
    var r = SIMD[DType.float64, w]()
    comptime for l in range(w):
        r[l] = _psi(x[l])
    return r


@always_inline
def vlibm1[name: StaticString, w: Int](x: SIMD[DType.float64, w]) -> SIMD[DType.float64, w]:
    var r = SIMD[DType.float64, w]()
    comptime for l in range(w):
        r[l] = external_call[name, Float64](x[l])
    return r


@always_inline
def vlibm2[name: StaticString, w: Int](x: SIMD[DType.float64, w], y: SIMD[DType.float64, w]) -> SIMD[DType.float64, w]:
    var r = SIMD[DType.float64, w]()
    comptime for l in range(w):
        r[l] = external_call[name, Float64](x[l], y[l])
    return r


# Mod / IntDiv as PyTensor's C code: the result of % takes the sign of the divisor and //
# floors. Float operands: x % 0 = NaN, x // 0 = x / 0. Integer operands (packed as float64,
# exact below 2**53): the remainder from fmod is exact, so (x - r) / y is an exact integer;
# a zero divisor gives 0 (NumPy) where PyTensor's C code raises ZeroDivisionError.
@always_inline
def _fmod_py(x: Float64, y: Float64) -> Float64:
    var r = external_call["fmod", Float64](x, y)
    if r != 0.0 and ((r < 0.0) != (y < 0.0)):
        r += y
    return r


@always_inline
def vfmod_py[w: Int](x: SIMD[DType.float64, w], y: SIMD[DType.float64, w]) -> SIMD[DType.float64, w]:
    var r = SIMD[DType.float64, w]()
    comptime for l in range(w):
        r[l] = _fmod_py(x[l], y[l])
    return r


@always_inline
def vfloordiv[w: Int](x: SIMD[DType.float64, w], y: SIMD[DType.float64, w]) -> SIMD[DType.float64, w]:
    var r = SIMD[DType.float64, w]()
    comptime for l in range(w):
        var a = x[l]
        var b = y[l]
        if b == 0.0 or ((a < 0.0) == (b < 0.0)):
            r[l] = external_call["floor", Float64](a / b)
        else:
            # mixed signs: -floor(|a| / |b|) - (fmod(a, b) != 0), as the C backend
            var q = external_call["floor", Float64]((-a) / b)
            r[l] = -q - (1.0 if external_call["fmod", Float64](a, b) != 0.0 else 0.0)
    return r


@always_inline
def vimod[w: Int](x: SIMD[DType.float64, w], y: SIMD[DType.float64, w]) -> SIMD[DType.float64, w]:
    var r = SIMD[DType.float64, w]()
    comptime for l in range(w):
        r[l] = 0.0 if y[l] == 0.0 else _fmod_py(x[l], y[l])
    return r


@always_inline
def vidiv[w: Int](x: SIMD[DType.float64, w], y: SIMD[DType.float64, w]) -> SIMD[DType.float64, w]:
    var r = SIMD[DType.float64, w]()
    comptime for l in range(w):
        var b = y[l]
        r[l] = 0.0 if b == 0.0 else (x[l] - _fmod_py(x[l], b)) / b
    return r


@always_inline
def vpow[w: Int](x: SIMD[DType.float64, w], y: SIMD[DType.float64, w]) -> SIMD[DType.float64, w]:
    var r = SIMD[DType.float64, w]()
    comptime for l in range(w):
        r[l] = external_call["pow", Float64](x[l], y[l])
    return r


@always_inline
def vlog1mexp[w: Int](x: SIMD[DType.float64, w]) -> SIMD[DType.float64, w]:
    # log(1 - exp(x)) for x <= 0 (Maechler 2012): log(-expm1(x)) near 0, log1p(-exp(x)) otherwise
    var r = SIMD[DType.float64, w]()
    comptime for l in range(w):
        var v = x[l]
        if v > -0.6931471805599453:
            r[l] = log(-external_call["expm1", Float64](v))
        else:
            r[l] = log1p(-external_call["exp", Float64](v))
    return r


@always_inline
def vsign[w: Int](x: SIMD[DType.float64, w]) -> SIMD[DType.float64, w]:
    comptime F = SIMD[DType.float64, w]
    return x.gt(F(0)).select(F(1), x.lt(F(0)).select(F(-1), x))


@always_inline
def _p64(tab: Pointer[Int64, MutAnyOrigin], k: Int) -> Pointer[Float64, MutAnyOrigin]:
    return Pointer[Float64, MutAnyOrigin](unsafe_from_address=Int(tab[unsafe_offset=k]))


@always_inline
def _pi64(tab: Pointer[Int64, MutAnyOrigin], k: Int) -> Pointer[Int64, MutAnyOrigin]:
    return Pointer[Int64, MutAnyOrigin](unsafe_from_address=Int(tab[unsafe_offset=k]))

"""


@dataclass
class Plan:
    """Fusion plan for one 1-D Elemwise node."""
    node: object
    n: str = ""
    inlined: dict = field(default_factory=dict)     # input var -> ("gather"|"rowdot", producer nodes, info)
    sums: dict = field(default_factory=dict)        # out idx -> Sum node(s)
    ands: dict = field(default_factory=dict)        # out idx -> All (CAReduce AND) node(s)
    coldots: dict = field(default_factory=dict)     # out idx -> (Squeeze node, Dot node, AT var)
    scatters: dict = field(default_factory=dict)    # out idx -> AdvancedIncSubtensor node
    materialize: set = field(default_factory=set)   # out idx that must be stored


def _is_all(op):
    return isinstance(op, CAReduce) and isinstance(op.scalar_op, ps.AND)


def _clients(fg, v):
    return [c for c, _ in fg.clients[v]]


def _is_output(fg, v):
    return any(isinstance(c.op, str) or c == "output" for c, _ in fg.clients[v])


def _ds_is(node, op_pred):
    return node is not None and isinstance(node.op, DimShuffle) and op_pred(node.op)


def _expand1(op):   # (n,) -> (n, 1)
    return tuple(op.new_order) == (0, "x")


def _squeeze1(op):  # (m, 1) -> (m,)
    return tuple(op.new_order) == (0,) and op.input_ndim == 2


class Codegen:
    def __init__(self, fgraph, name, simd=W):
        self.fg = fgraph
        self.name = name
        self.W = simd
        self.narrow_steps = True     # False: every SIMD loop is a W-wide loop plus a scalar tail
        self.lines = []
        self.vals = {}
        self.nbuf = 0
        self.consts = []          # (var, order) array constants in tab order
        self.const_order = {}     # var -> "C" | "F"
        self.frees = []
        self.n = 0
        self.done = set()         # nodes already produced by a fused loop
        self.skip = set()         # producer nodes inlined into a loop (never emitted)
        self.plans = {}
        self.shape_vars = []      # (input/output index, dim) -> name
        self.arena_sizes = []
        self.input_shape_names = []
        self.input_int_names = []    # per input: Int name of a 0-d integer input (sizes, loop bounds), or None
        self.int_inputs = {}
        self.output_shape_exprs = []
        self.ind = 1
        self._regions = {}        # id(fgraph) -> {node: IfElse region} (ndcodegen_ifelse)
        # Run-time Ints set mid-function (a while-loop's step count and output lengths): name ->
        # an upper bound in input names. Declared at the top (``hoisted``); buffers whose size
        # reads one are heap-allocated where they are needed instead of in the arena.
        self.dyn_ints = {}
        self.hoisted = []
        self.dyn_bufs = []
        self.dyn_out = []         # (output index, shp slot) of outputs whose shape is only known at run time

    def regions_of(self, fg):
        r = self._regions.get(id(fg))
        if r is None:
            r = self._regions[id(fg)] = _ifelse.regions(fg)
        return r

    # ------------------------------------------------------------ helpers
    def fresh(self, p="t"):
        self.n += 1
        return f"{p}{self.n}"

    def emit(self, s):
        self.lines.append("    " * self.ind + s)

    def dyn_int(self, prefix, bound):
        """Declare a run-time Int (hoisted, initially 0) bounded above by ``bound``."""
        nm = self.fresh(prefix)
        self.hoisted.append(f"var {nm} = 0")
        self.dyn_ints[nm] = self.dyn_bound(bound)
        return nm

    def refs_dyn(self, expr):
        return bool(self.dyn_ints) and any(re.search(rf"\b{n}\b", str(expr)) for n in self.dyn_ints)

    def dyn_bound(self, expr):
        """``expr`` with every run-time Int replaced by its bound (input names only)."""
        expr = str(expr)
        for n, b in self.dyn_ints.items():
            expr = re.sub(rf"\b{n}\b", f"({b})", expr)
        return expr

    def alloc(self, dtype, shape):
        """Carve a float64 workspace buffer out of one per-call arena (allocated at the top).

        Shape expressions normally only reference input shape variables, which are defined
        before the arena, so every size can be hoisted. Sizes are rounded up to 8 elements.
        A size that reads a run-time Int set by a while-loop is allocated on the heap at this
        point instead (grown when needed, freed at the end of the call).
        """
        if dtype != "float64":
            raise NotImplementedError("non-float64 workspace")
        p = self.fresh("w")
        if any(self.refs_dyn(d) for d in shape):
            h = self.fresh("heap")
            self.hoisted += [f"var {h} = unsafe_alloc[Float64](8)", f"var {h}_cap = 8"]
            self.dyn_bufs.append(h)
            need = f"((max({_prod(shape)}, 1) + 7) // 8 * 8)"
            self.emit(f"if {h}_cap < {need}:")
            self.emit(f"    {h}.unsafe_free()")
            self.emit(f"    {h} = unsafe_alloc[Float64]({need})")
            self.emit(f"    {h}_cap = {need}")
            self.emit(f"var {p} = {h}")
            return p
        off = " + ".join(self.arena_sizes) if self.arena_sizes else "0"
        self.emit(f"var {p} = arena.unsafe_offset({off})")
        size = f"((max({_prod(shape)}, 1) + 7) // 8 * 8)"
        # fold the literal part of the running offset, so offsets stay short in big graphs
        # (a Scan gradient body allocates hundreds of slots)
        lit = [t for t in self.arena_sizes + [size] if _static_int(t) is not None]
        dyn = [t for t in self.arena_sizes + [size] if _static_int(t) is None]
        n = sum(_static_int(t) for t in lit)
        self.arena_sizes = dyn + ([str(n)] if lit else [])
        return p

    @staticmethod
    def c_strides(shape):
        st, acc = [], "1"
        for d in reversed(shape):
            st.append("0" if d == "1" else acc)   # extent-1 dims broadcast when read
            acc = _mul(acc, d)
        return list(reversed(st))

    def bshape(self, v, given):
        """Shape exprs for var v: static dims as literals, else the given runtime exprs."""
        return [str(s) if s is not None else g for s, g in zip(v.type.shape, given)]

    def scalar_of(self, val, idx_exprs=None):
        if isinstance(val, Scal):
            return val.expr
        if isinstance(val, Bcast):
            return val.scal.expr
        if isinstance(val, Buf):
            e = f"{val.ptr}[unsafe_offset={val.index(idx_exprs or ['0'] * val.ndim)}]"
            return f"{e}.ne(Float64(0))" if val.mask else e
        raise RuntimeError(f"cannot read {val}")

    def raw_of(self, val, idx_exprs=None):
        """Like scalar_of, but packed bool masks read as their float64 0/1 (for sums)."""
        if isinstance(val, Buf) and val.mask:
            return f"{val.ptr}[unsafe_offset={val.index(idx_exprs or ['0'] * val.ndim)}]"
        return self.scalar_of(val, idx_exprs)

    # ------------------------------------------------------------ planning
    def plan(self):
        fg = self.fg
        reg = self.regions_of(fg)
        for node in fg.toposort():
            if not isinstance(node.op, Elemwise) or node.outputs[0].type.ndim != 1:
                continue
            if node.outputs[0].type.shape[0] == 1:
                continue
            p = Plan(node)
            for x in node.inputs:
                if x.owner is None or len(_clients(fg, x)) != 1 or _is_output(fg, x):
                    continue
                o = x.owner
                if o in self.done or o in self.skip:
                    continue  # already claimed by an earlier fused loop
                if reg[o] != reg[node]:
                    continue  # never move work across an IfElse branch boundary
                if isinstance(o.op, (AdvancedSubtensor, AdvancedSubtensor1)) and len(o.inputs) == 2 \
                        and o.inputs[0].type.ndim == 1 and o.inputs[1].type.ndim == 1 \
                        and o.inputs[1].type.dtype.startswith("int"):
                    p.inlined[x] = ("gather", [o], (o.inputs[0], o.inputs[1]))
                elif _ds_is(o, _squeeze1) and o.inputs[0].owner is not None \
                        and isinstance(o.inputs[0].owner.op, Dot) and len(_clients(fg, o.inputs[0])) == 1:
                    dot = o.inputs[0].owner
                    A, b2 = dot.inputs
                    # the row dot unrolls over K: a K known only at run time (#28) leaves the
                    # Dot to the unfused mat-vec loop
                    if A.type.ndim == 2 and A.type.shape[1] is not None and _ds_is(b2.owner, _expand1) \
                            and len(_clients(fg, b2)) == 1:
                        p.inlined[x] = ("rowdot", [o, dot, b2.owner], (A, b2.owner.inputs[0]))
                        if isinstance(A, Constant):
                            self.const_order[A] = "F"
            for k, o in enumerate(node.outputs):
                if _is_output(fg, o):
                    p.materialize.add(k)
                    continue
                for c in _clients(fg, o):
                    tgt = o
                    if reg.get(c, ()) != reg[node]:
                        # c runs under a different IfElse guard: fusing it into this loop would
                        # hoist branch-only work out of (or into) the if
                        p.materialize.add(k)
                        continue
                    if isinstance(c.op, CheckAndRaise) and c.inputs[0] is o:
                        # look through Check: its clients must all be Sums
                        cc = _clients(fg, c.outputs[0])
                        if cc and all(isinstance(z.op, Sum) and z.op.axis is None and reg.get(z) == reg[node]
                                      for z in cc) \
                                and not _is_output(fg, c.outputs[0]):
                            p.sums.setdefault(k, []).extend(cc)
                            continue
                        p.materialize.add(k)
                        continue
                    if isinstance(c.op, Sum) and (c.op.axis is None or tuple(c.op.axis) == (0,)):
                        p.sums.setdefault(k, []).append(c)
                        continue
                    if _is_all(c.op) and (c.op.axis is None or tuple(c.op.axis) == (0,)):
                        p.ands.setdefault(k, []).append(c)
                        continue
                    if isinstance(c.op, (AdvancedIncSubtensor, AdvancedIncSubtensor1)) and len(c.inputs) == 3 \
                            and c.inputs[1] is o and c.inputs[0].type.ndim == 1 \
                            and c.inputs[0].type.shape[0] is not None and not c.op.set_instead_of_inc \
                            and c.inputs[2].type.ndim == 1:
                        p.scatters.setdefault(k, []).append(c)
                        continue
                    if _ds_is(c, _expand1):
                        dcl = _clients(fg, c.outputs[0])
                        if len(dcl) == 1 and isinstance(dcl[0].op, Dot) and dcl[0].inputs[1] is c.outputs[0] \
                                and reg.get(dcl[0]) == reg[node]:
                            dot = dcl[0]
                            sq = _clients(fg, dot.outputs[0])
                            kdim = dot.inputs[0].type.shape[0] if dot.inputs[0].type.ndim == 2 else None
                            # cap the accumulator count: a large K (e.g. X @ w over a short loop)
                            # would emit K SIMD accumulators; leave those to row-dot / matvec
                            if len(sq) == 1 and _ds_is(sq[0], _squeeze1) and kdim is not None \
                                    and kdim <= COLDOT_MAX_K and reg.get(sq[0]) == reg[node]:
                                p.coldots.setdefault(k, []).append((c, dot, sq[0]))
                                continue
                    p.materialize.add(k)
                    _ = tgt
            self.plans[node] = p
            for (kind, prods, _info) in p.inlined.values():
                self.skip.update(prods)
            for lst in p.sums.values():
                self.done.update(lst)
            for lst in p.ands.values():
                self.done.update(lst)
            for lst in p.coldots.values():
                for c, dot, sq in lst:
                    self.done.update([c, dot, sq])

    # ------------------------------------------------------------ binding
    def bind_tab(self, v, k, shape_exprs, dt=None):
        dt = dt or v.type.dtype
        if dt not in MTYPE:
            raise NotImplementedError(f"dtype {dt}")
        ptr = f"b{k}"
        fn = "_pi64" if dt == "int64" else "_p64"
        if dt == "bool":
            raise NotImplementedError("bool array inputs")
        self.emit(f"var {ptr} = {fn}(tab, {k})")
        order = self.const_order.get(v, "C")
        if order == "F":
            st = list(reversed(self.c_strides(list(reversed(shape_exprs)))))
        else:
            st = self.c_strides(shape_exprs)
        st = ["0" if v.type.shape[d] == 1 else s for d, s in enumerate(st)]
        b = Buf(ptr, dt, shape_exprs, st)
        if v.type.ndim == 0:
            s = self.fresh("s")
            self.emit(f"var {s} = {ptr}[unsafe_offset=0]")
            return Scal(s, dt)
        return b

    # ------------------------------------------------------------ main
    def generate(self):
        global _INT_FREE
        fg = self.fg
        _INT_FREE = set(fg.inputs)      # for the static checks (Scan reasons, extension claims)
        for g in [fg] + _scan.inner_graphs(fg):
            for node in g.apply_nodes:
                bad = ive_order_problem(node)
                if bad:
                    raise NotImplementedError(f"MojoND: unsupported scalar op {bad}")
        self.plan()
        # tab layout: inputs, array constants, outputs
        consts = []
        seen = set()
        const_fg = {}   # constant -> the graph whose clients decide its packing
        for g in [fg] + _scan.inner_graphs(fg):   # Scan inner graphs bind their constants too
            for node in g.toposort():
                for x in node.inputs:
                    if isinstance(x, Constant) and x.type.ndim > 0 and x not in seen:
                        seen.add(x)
                        consts.append(x)
                        const_fg[x] = g
        self.consts = consts
        nin, nc = len(fg.inputs), len(consts)
        self.emit("var status = Int32(0)")
        sidx = 0
        for i, v in enumerate(fg.inputs):
            names = []
            for d in range(v.type.ndim):
                nm = f"sh{i}_{d}"
                self.emit(f"var {nm} = Int(shp[unsafe_offset={sidx}])")
                names.append(nm)
                sidx += 1
            self.input_shape_names.append(names)
            self.vals[v] = self.bind_tab(v, i, self.bshape(v, names))
            iv = None
            if _is_int0(v) and v.type.dtype == "int64":
                # a 0-d integer input may size buffers or bound loops: an Int defined before the arena
                iv = f"iv{i}"
                self.emit(f"var {iv} = Int({self.vals[v].expr})")
                self.int_inputs[v] = iv
            self.input_int_names.append(iv)
        # Array constants: integer arrays used only as gather/scatter indices stay int64;
        # everything else (float32 data, integer observations used in arithmetic) is packed
        # as float64 (exact for |v| < 2**53), so the kernel computes in float64 throughout.
        self.const_dtype = {}
        for c in consts:
            kind = np.asarray(c.data).dtype.kind
            index_only = all(
                (isinstance(cl.op, (AdvancedSubtensor, AdvancedSubtensor1)) and i >= 1) or
                (isinstance(cl.op, (AdvancedIncSubtensor, AdvancedIncSubtensor1)) and i >= 2) or
                (isinstance(cl.op, Reshape) and i == 1)     # target shape: read from the constant itself
                for cl, i in const_fg[c].clients[c] if not isinstance(cl, str))
            self.const_dtype[c] = "int64" if kind in "iu" and index_only else ("bool" if kind == "b" else "float64")
        for j, c in enumerate(consts):
            dt = self.const_dtype[c]
            v = self.bind_tab(c, nin + j, [str(s) for s in c.data.shape], "float64" if dt == "bool" else dt)
            if dt == "bool" and isinstance(v, Buf):
                v.mask = True       # bool constants are packed as float64 0/1
            self.vals[c] = v
        self.out_base = nin + nc
        arena_at = len(self.lines)
        # IfElse branch-only work is emitted inside its if / else block (ndcodegen_ifelse)
        _ifelse.emit_nodes(self, fg, self._scatter_first_order(fg.toposort()))
        # outputs
        for j, o in enumerate(fg.outputs):
            self.ensure(o)
            if isinstance(self.vals[o], RowGather):     # a lazy row gather returned as-is
                self.vals[o] = self.materialize_rows(self.vals[o])
            val = self.vals[o]
            k = self.out_base + j
            fn = "_p64"
            if o.type.dtype != "float64":
                raise NotImplementedError("non-float64 outputs")
            ob = f"o{j}"
            self.emit(f"var {ob} = {fn}(tab, {k})")
            shape = self.shape_of(o)
            if not any(self.refs_dyn(d) for d in shape):
                self.output_shape_exprs.append(shape)
                self.copy_into(Buf(ob, "float64", shape, self.c_strides(shape)), val, shape)
                continue
            # shape known only after a while-loop: the caller passes the buffer's capacity in
            # shp[slot]; the kernel reports the shape in shp[slot + 1 ..] and writes the output
            # only when it fits (status 3 otherwise, and the caller retries with a bigger buffer)
            slot = sidx + sum(1 + len(self.output_shape_exprs[jj]) for jj, _ in self.dyn_out)
            self.dyn_out.append((j, slot))
            self.output_shape_exprs.append([self.dyn_bound(d) for d in shape])
            for d, e in enumerate(shape):
                self.emit(f"shp[unsafe_offset={slot + 1 + d}] = Int64({e})")
            self.emit(f"if Int(shp[unsafe_offset={slot}]) < {_prod(shape)}:")
            self.emit("    status = Int32(3)")
            self.emit("else:")
            self.ind += 1
            self.copy_into(Buf(ob, "float64", shape, self.c_strides(shape)), val, shape)
            self.ind -= 1
        for h in self.dyn_bufs:
            self.emit(f"{h}.unsafe_free()")
        total = " + ".join(self.arena_sizes) if self.arena_sizes else "8"
        try:
            static_total = int(eval(total, {"max": max}))
        except NameError:
            static_total = None
        if static_total is not None and static_total <= 8192:
            # small static workspace: stack array, no malloc per call
            self.lines[arena_at:arena_at] = [
                "    " + f"var arena_s = Array[Float64, {static_total}](uninitialized=True)",
                "    " + "var arena = arena_s.unsafe_ptr()",
            ]
        else:
            self.lines.insert(arena_at, "    " + f"var arena = unsafe_alloc[Float64]({total})")
            self.emit("arena.unsafe_free()")
        self.lines[arena_at:arena_at] = ["    " + h for h in self.hoisted]
        self.emit("return status")
        return "\n".join(self.lines) + "\n"

    def int_expr(self, var):
        """Hoistable Int expression of a 0-d integer variable (see ``int_expr``), or None."""
        def leaf(v):
            if v.owner is None:
                return self.int_inputs.get(v)
            x, d = v.owner.inputs[0], v.owner.op.i
            if x.type.shape[d] is not None:
                return str(x.type.shape[d])
            val = self.vals.get(x)
            return val.shape[d] if isinstance(val, Buf) else None
        return int_expr(var, leaf)

    def size_expr(self, var, what):
        """Int expression of a size / bound ``var``: a literal, or ``int_expr``; else raise."""
        c = self.const_int(var)
        if c is not None:
            return str(c)
        e = self.int_expr(var)
        if e is None:
            raise NotImplementedError(f"MojoND: unsupported op {what}[size from a computed value]: sizes "
                                      f"and bounds must be constants or integer expressions of input "
                                      f"shapes and int64 inputs; {_SIZE_HINT}")
        return e

    def ensure(self, v):
        if v in self.vals:
            return
        if isinstance(v, Constant) and v.type.ndim == 0:
            dt = v.type.dtype
            if dt == "bool":
                self.vals[v] = Scal("True" if v.data else "False", "bool")
            else:
                # integer 0-d constants only ever feed float arithmetic here (index constants
                # are read from v.data directly by Subtensor), so render them as Float64
                self.vals[v] = Scal(f"Float64({_flit(v.data)})", "float64")
            return
        raise RuntimeError(f"value not computed: {v} (owner {v.owner})")

    def shape_of(self, v):
        val = self.vals[v]
        if isinstance(val, Buf):
            return list(val.shape)
        if isinstance(val, Scal):
            return []
        if isinstance(val, Bcast):
            return ["1"] * val.ndim
        raise RuntimeError(v)

    def copy_into(self, dst: Buf, val, shape):
        def stored(idx=None):
            # Array masks already store 0/1. A scalar bool being broadcast
            # (e.g. a marginalized Binomial parameter check) still needs packing.
            expr = self.raw_of(val, idx)
            source = val.scal if isinstance(val, Bcast) else val
            if isinstance(source, Scal) and source.dtype == "bool":
                return f"SIMD[DType.bool, 1]({expr}).select(Float64(1), Float64(0))"
            return expr

        if not shape:
            self.emit(f"{dst.ptr}[unsafe_offset={dst.offset}] = {stored()}")
            return
        idx = [self.fresh("j") for _ in shape]
        for d, (ix, n) in enumerate(zip(idx, shape)):
            self.emit(f"for {ix} in range({n}):")
            self.ind += 1
        self.emit(f"{dst.ptr}[unsafe_offset={dst.index(idx)}] = {stored(idx)}")
        self.ind -= len(shape)

    # ------------------------------------------------------------ dispatch
    def node(self, node):
        op = node.op
        inl = self.plans[node].inlined if node in self.plans else {}
        for x in node.inputs:
            if x not in inl:
                self.ensure(x)
        # a lazy row gather is read in place only by unfused N-d Elemwise loops (Phase 14)
        lazy_ok = isinstance(op, Elemwise) and node not in self.plans \
            and not all(o.type.ndim == 0 or all(d == 1 for d in o.type.shape) for o in node.outputs)
        for x in node.inputs:
            if isinstance(self.vals.get(x), RowGather) and not lazy_ok:
                self.vals[x] = self.materialize_rows(self.vals[x])
        if isinstance(op, _ifelse.IfElse):
            raise RuntimeError("IfElse nodes are emitted by ndcodegen_ifelse.emit_nodes")  # noqa: TRY004 - internal compiler invariant
        if isinstance(op, _ifelse.BranchFence):
            self.vals[node.outputs[0]] = self.vals[node.inputs[0]]
            return
        if isinstance(op, Shape_i) or (isinstance(op, Elemwise) and node not in self.plans
                                         and all(o.type.ndim == 0 and o.type.dtype in ("int64", "bool")
                                                 for o in node.outputs)):
            # integer sizes and shape predicates: Shape_i and int64 / bool scalar arithmetic over
            # shapes and integer inputs, evaluated as Int / Bool expressions
            es = [self.int_expr(o) for o in node.outputs]
            if all(e is not None for e in es):
                for o, e in zip(node.outputs, es):
                    t = self.fresh("t")
                    b = o.type.dtype == "bool"
                    self.emit(f"var {t} = SIMD[DType.bool, 1]({e})" if b else f"var {t} = Int64({e})")
                    self.vals[o] = Scal(t, o.type.dtype)
                return
            if isinstance(op, Shape_i):
                raise NotImplementedError("MojoND: unsupported op Shape_i of a fused value")
        if _scan.claims(node):  # Scan, Split, CAReduce[OR] (ndcodegen_scan)
            return _scan.emit(self, node)
        if _ext.claims(node):   # extension ops (ndcodegen_ext), checked first
            return _ext.emit(self, node)
        if isinstance(op, Elemwise):
            return self.elemwise(node)
        if isinstance(op, DimShuffle):
            return self.dimshuffle(node)
        if isinstance(op, Subtensor):
            return self.subtensor(node)
        if isinstance(op, _st.IncSubtensor) and node.inputs[0].type.dtype == "float64" \
                and _size_gaps(node):
            raise NotImplementedError(INC_INDEX_MSG)   # the extension module emits the rest
        if isinstance(op, CheckAndRaise):
            return self.check(node)
        if isinstance(op, (ScalarFromTensor, TensorFromScalar)):
            self.vals[node.outputs[0]] = self.as_scal(self.vals[node.inputs[0]], node.inputs[0].type.dtype)
            return
        if isinstance(op, Sum) or (isinstance(op, CAReduce) and isinstance(op.scalar_op, ps.Add)):
            return self.reduce_sum(node)
        if isinstance(op, Dot):
            return self.dot(node)
        if isinstance(op, (AdvancedSubtensor, AdvancedSubtensor1)):
            return self.gather(node)
        if isinstance(op, (AdvancedIncSubtensor, AdvancedIncSubtensor1)):
            return self.scatter(node)
        if isinstance(op, Join):
            return self.join(node)
        if isinstance(op, Reshape):
            return self.reshape(node)
        if isinstance(op, Alloc):
            return self.alloc_op(node)
        if _is_all(op):
            return self.reduce_all(node)
        if isinstance(op, MakeVector):
            return self.make_vector(node)
        raise NotImplementedError(f"MojoND: unsupported op {op} ({type(op).__name__})")

    def as_scal(self, val, dtype):
        if isinstance(val, Scal):
            return val
        if isinstance(val, Bcast):
            return val.scal
        if isinstance(val, Buf):
            s = self.fresh("s")
            self.emit(f"var {s} = {self.scalar_of(val)}")
            return Scal(s, dtype)
        raise RuntimeError(val)

    # ------------------------------------------------------------ views
    def dimshuffle(self, node):
        (x,), (o,) = node.inputs, node.outputs
        val = self.vals[x]
        order = node.op.new_order
        if isinstance(val, (Scal, Bcast)):
            if o.type.ndim == 0:
                self.vals[o] = val if isinstance(val, Scal) else val.scal
            else:
                self.vals[o] = Bcast(val if isinstance(val, Scal) else val.scal, o.type.ndim)
            return
        if isinstance(val, Virtual):
            self.vals[o] = Virtual()
            return
        shape, st = [], []
        for d in order:
            if d == "x":
                shape.append("1"); st.append("0")
            else:
                shape.append(val.shape[d]); st.append(val.strides[d])
        if not shape:
            self.vals[o] = Scal(self.scalar_of(val), val.dtype)
            s = self.fresh("s")
            self.emit(f"var {s} = {self.vals[o].expr}")
            self.vals[o] = Scal(s, val.dtype)
            return
        self.vals[o] = Buf(val.ptr, val.dtype, shape, st, val.offset, mask=val.mask)

    def subtensor(self, node):
        x = node.inputs[0]
        val = self.vals[x]
        if not isinstance(val, Buf):
            raise NotImplementedError("Subtensor of non-buffer")
        from pytensor.tensor.subtensor import indices_from_subtensor
        idx = indices_from_subtensor(node.inputs[1:], node.op.idx_list)
        shape, st, off = [], [], val.offset
        d = 0
        for it in idx:
            if isinstance(it, slice):
                start, stop, step = (self.const_int(v) for v in (it.start, it.stop, it.step))
                sym = [b is not None and not isinstance(b, int) and self.const_int(b) is None
                       for b in (it.start, it.stop)]
                if it.step is not None and step is None:
                    raise NotImplementedError("MojoND: unsupported op Subtensor[symbolic step]")
                n = val.shape[d]
                if any(sym) or (step not in (None, 1) and _static_int(n) is None):
                    # run-time bounds or length: Python slice semantics as Int expressions
                    bnd = [self.size_expr(b, "Subtensor") if y else c
                           for b, y, c in zip((it.start, it.stop), sym, (start, stop))]
                    a, ln = slice_len(bnd[0], bnd[1], step or 1, n)
                    off = _add(off, _mul(a, val.strides[d]))
                    shape.append(ln)
                    st.append(_mul(str(step or 1), val.strides[d]))
                    d += 1
                    continue
                if step not in (None, 1):
                    # constant step on a dim whose length is literal arithmetic (e.g. Scan buffers,
                    # typed (?,) but sized by the codegen): exact Python slice normalization
                    nl = _static_int(n)
                    a, b_, c = slice(start, stop, step).indices(nl)
                    ln = len(range(a, b_, c))
                    off = _add(off, _mul(str(a), val.strides[d]))
                    shape.append(str(ln))
                    st.append(_mul(str(c), val.strides[d]))
                    d += 1
                    continue
                s0 = "0" if start is None else (str(start) if start >= 0 else f"({n} - {-start})")
                s1 = n if stop is None else (str(stop) if stop >= 0 else f"({n} - {-stop})")
                off = _add(off, _mul(s0, val.strides[d]))
                shape.append(f"({s1} - {s0})" if s0 != "0" else s1)
                st.append(val.strides[d])
            else:
                i = self.const_int(it)
                if i is None:
                    e = self.int_expr(it)
                    if e is None:
                        raise NotImplementedError("MojoND: unsupported op Subtensor[symbolic index]: an index computed "
                                                  "from float data; use an int64 input or an integer "
                                                  "expression of shapes, or an index array (x[idx])")
                    n = val.shape[d]
                    ie = f"(({e}) + ({n}) if ({e}) < 0 else ({e}))"     # Python negative indexing
                else:
                    ie = str(i) if i >= 0 else f"({val.shape[d]} - {-i})"
                off = _add(off, _mul(ie, val.strides[d]))
            d += 1
        shape += val.shape[d:]
        st += val.strides[d:]
        o = node.outputs[0]
        shape = [str(s) if s is not None else e for s, e in zip(o.type.shape, shape)]
        if not shape:
            s = self.fresh("s")
            self.emit(f"var {s} = {val.ptr}[unsafe_offset={off}]")
            self.vals[o] = Scal(s, val.dtype)
        else:
            self.vals[o] = Buf(val.ptr, val.dtype, shape, st, off, mask=val.mask)

    @staticmethod
    def const_int(v):
        if v is None:
            return None
        if isinstance(v, (int, np.integer)):
            return int(v)
        if isinstance(v, Constant):
            return int(v.data)
        return None

    def check(self, node):
        x, *conds = node.inputs
        for c in conds:
            cv = self.vals[c]
            e = self.scalar_of(cv) if not isinstance(cv, Buf) or cv.ndim == 0 else None
            if e is None:
                raise NotImplementedError("array-valued Check condition")
            self.emit(f"if not Bool({e}):")
            self.emit("    status = Int32(1)")
        self.vals[node.outputs[0]] = self.vals.get(x, Virtual())

    # ------------------------------------------------------------ elemwise
    def elemwise(self, node):
        out = node.outputs
        if node in self.plans:
            return self.fused_loop(self.plans[node])
        if all(o.type.ndim == 0 or all(s == 1 for s in o.type.shape) for o in out):
            args = [self.scalar_of(self.vals[x]) if not isinstance(self.vals[x], Buf)
                    else self.scalar_of(self.vals[x], ["0"] * self.vals[x].ndim) for x in node.inputs]
            # int64 inputs are read as Int64; arithmetic runs on float64-packed integers
            args = [f"Float64({a})" if self._is_int64(self.vals[x]) else a for a, x in zip(args, node.inputs)]
            res = self.scalar_expr(node.op.scalar_op, args, "1", [x.type.dtype for x in node.inputs], node.outputs[0].type.dtype)
            for o, e in zip(out, res):
                s = self.fresh("s")
                self.emit(f"var {s} = {e}")
                sc = Scal(s, o.type.dtype)
                self.vals[o] = sc if o.type.ndim == 0 else Bcast(sc, o.type.ndim)
            return
        return self.nd_elemwise(node)

    def inner_graph(self, fgraph, env, w):
        """Emit the scalar nodes of an inner graph (Composite, ScalarLoop body); ``env`` maps
        its inputs to Mojo expressions. Returns the expressions of its outputs."""
        env = dict(env)
        for nd in fgraph.toposort():
            ins = []
            for x in nd.inputs:
                if x in env:
                    ins.append(env[x])
                elif isinstance(x, ps.ScalarConstant):
                    if x.type.dtype == "bool":
                        ins.append(f"SIMD[DType.bool, {w}](fill={'True' if x.data else 'False'})")
                    else:
                        ins.append(f"SIMD[DType.float64, {w}]({_flit(x.data)})")
                else:
                    raise RuntimeError(x)
            outs = self.scalar_expr(nd.op, ins, w, [x.type.dtype for x in nd.inputs], nd.outputs[0].type.dtype)
            for o, e in zip(nd.outputs, outs):
                t = self.fresh("t")
                self.emit(f"var {t} = {e}")
                env[o] = t
        return [env[o] if o in env else self.inner_graph_const(o, w) for o in fgraph.outputs]

    @staticmethod
    def inner_graph_const(o, w):
        if isinstance(o, ps.ScalarConstant):
            if o.type.dtype == "bool":
                return f"SIMD[DType.bool, {w}](fill={'True' if o.data else 'False'})"
            return f"SIMD[DType.float64, {w}]({_flit(o.data)})"
        raise RuntimeError(o)

    def scalar_loop(self, sop, args, w, types):
        """PyTensor ScalarLoop (the gradients of GammaInc, GammaIncC, BetaInc): a per-lane
        while loop. Every lane runs the inner graph until its ``until`` output is true or it has
        done n_steps steps; finished lanes keep their state (``select``) while the others go on,
        and the loop ends when no lane is active. Integer carries (step counters) are held in
        float64 lanes like all integer data here (exact below 2^53). Outputs: the final
        carries, then (while loops) ``until`` of the last step taken, False if no step was taken
        (n_steps <= 0), as ScalarLoop.perform and its C code return (the class docstring says
        True)."""
        F, B = f"SIMD[DType.float64, {w}]", f"SIMD[DType.bool, {w}]"
        fg = sop.fgraph
        n_upd = len(fg.outputs) - (1 if sop.is_while else 0)
        n_steps, *rest = args
        names = []
        for j, (v, e) in enumerate(zip(fg.inputs, rest)):
            src_t = types[j + 1] if types else v.type.dtype
            if src_t == "bool" and v.type.dtype != "bool":
                e = f"{e}.cast[DType.float64]()"
            nm = self.fresh("lc" if j < n_upd else "lk")
            self.emit(f"var {nm} = {e}")
            names.append(nm)
        carries = names[:n_upd]
        ns, act, it = self.fresh("ln"), self.fresh("la"), self.fresh("li")
        self.emit(f"var {ns} = {n_steps}")
        self.emit(f"var {act} = {F}(0).lt({ns})")
        self.emit(f"var {it} = {F}(0)")
        done = None
        if sop.is_while:
            done = self.fresh("ld")
            self.emit(f"var {done} = {B}(fill=False)")
            if partials := _hyp2f1_partials(sop):
                # Evaluate negative z in transformed coordinates. Retire only
                # successful lanes, keeping PyTensor's skip and fallback cases.
                g = self.fresh("hg")
                inputs = ", ".join(f"{name}[l]" for name in names[-5:-1])
                self.emit(f"comptime for l in range({w}):")
                self.emit(f"    if {act}[l] and {names[-1]}[l] < 0.0:")
                self.emit(f"        var {g} = _hy_grad_neg({inputs})")
                self.emit(f"        if {g}[3]:")
                for carry, idx in zip(carries, partials):
                    self.emit(f"            {carry}[l] = {g}[{idx}]")
                self.emit(f"            {done}[l] = True")
                self.emit(f"            {act}[l] = False")
        self.emit(f"while {act}.reduce_or():")
        self.ind += 1
        outs = self.inner_graph(fg, dict(zip(fg.inputs, names)), w)
        # stage every new value before assigning: an update may read another carry (identity)
        staged = []
        for c, e in zip(carries, outs[:n_upd]):
            t = self.fresh("ls")
            self.emit(f"var {t} = {act}.select({e}, {c})")
            staged.append(t)
        for c, t in zip(carries, staged):
            self.emit(f"{c} = {t}")
        self.emit(f"{it} += {F}(1)")
        if sop.is_while:
            until = outs[-1]
            self.emit(f"{done} = {act}.select({until}, {done})")
            self.emit(f"{act} = {act} & (~{until}) & {it}.lt({ns})")
        else:
            self.emit(f"{act} = {act} & {it}.lt({ns})")
        self.ind -= 1
        return carries + ([done] if sop.is_while else [])

    def scalar_expr(self, sop, args, w, types=None, otype=None):
        tbl = {**_sop_table(w), **_ext.scalar_table(w)}
        if isinstance(sop, ps.Composite):
            return self.inner_graph(sop.fgraph, dict(zip(sop.fgraph.inputs, args)), w)
        if isinstance(sop, ScalarLoop):
            return self.scalar_loop(sop, args, w, types)
        fn = tbl.get(type(sop))
        if fn is None:
            raise NotImplementedError(f"MojoND: unsupported scalar op {type(sop).__name__}")
        typed = _typed_sop(sop, args, w, types, otype) if types else None
        if typed is not None:
            return [typed]
        if otype == "bool" and isinstance(sop, (ps.Mul, ps.Add)):
            # PyTensor: Mul / Add of bools are logical and / or
            return ["(" + (" & " if isinstance(sop, ps.Mul) else " | ").join(args) + ")"]
        if isinstance(sop, ps.Switch) and types and types[0] != "bool":
            # PyTensor: a nonzero numeric condition is true (integer data is packed as float64)
            args = [f"({args[0]}).ne(SIMD[DType.float64, {w}](0))", *args[1:]]
        if types and otype and otype.startswith("float"):
            # PyTensor upcasts bool operands of arithmetic ops to float
            args = [f"{a}.cast[DType.float64]()" if t == "bool" and not (isinstance(sop, ps.Switch) and j == 0)
                    else a for j, (a, t) in enumerate(zip(args, types))]
        return [fn(*args)]

    @staticmethod
    def _is_int64(val):
        v = val.scal if isinstance(val, Bcast) else val
        return isinstance(v, (Buf, Scal)) and v.dtype == "int64" and not getattr(v, "mask", False)

    def loader(self, val, i, w, dtype="float64", raw=False):
        """Return a Mojo expression for elements [i, i+w) of a 1-D value along its only dim.

        int64 values (inputs, Shape results) load as Int64 and are converted, so Elemwise
        arithmetic always sees float64-packed integers (exact below 2**53)."""
        if not raw and dtype != "bool" and self._is_int64(val):
            if isinstance(val, Buf):
                return f"{self.loader(val, i, w, 'int64', raw=True)}.cast[DType.float64]()"
            return f"SIMD[DType.float64, {w}](Float64({(val.scal if isinstance(val, Bcast) else val).expr}))"
        if isinstance(val, Buf) and val.mask:
            raw = self.loader(Buf(val.ptr, "float64", val.shape, val.strides, val.offset), i, w, "float64")
            return f"{raw}.ne(SIMD[DType.float64, {w}](0))"
        F = f"SIMD[{DT[dtype]}, {w}]"
        if isinstance(val, Scal):
            return f"{F}({val.expr})"
        if isinstance(val, Bcast):
            return f"{F}({val.scal.expr})"
        if isinstance(val, Buf):
            st = val.strides[-1]
            base = val.index(["0"] * (val.ndim - 1) + [i])
            if st == "0" or val.shape[-1] == "1":   # a length-1 dim broadcasts (e.g. the view q[1:] of shape (1,))
                return f"{F}({val.ptr}[unsafe_offset={val.index(['0'] * val.ndim)}])"
            if st == "1":
                return f"{val.ptr}.unsafe_offset({base}).unsafe_load[width={w}]()"
            g = self.fresh("g")
            self.emit(f"var {g} = {F}()")
            self.emit(f"comptime for l in range({w}):")
            self.emit(f"    {g}[l] = {val.ptr}[unsafe_offset={val.index(['0'] * (val.ndim - 1) + [f'({i} + l)'])}]")
            return g
        raise RuntimeError(val)

    def fused_loop(self, p: Plan):
        node = p.node
        o0 = node.outputs[0]
        # loop length: first non-broadcast 1-D input or inlined producer
        n = None
        for x in node.inputs:
            if x in p.inlined:
                kind, _, info = p.inlined[x]
                n = self.vals[info[1]].shape[0] if kind == "gather" else self.vals[info[0]].shape[0]
            else:
                v = self.vals[x]
                if isinstance(v, Buf) and v.shape[0] != "1":
                    n = v.shape[0]
            if n:
                break
        if o0.type.shape[0] is not None:
            n = str(o0.type.shape[0])
        if n is None and any(isinstance(self.vals.get(x), Buf) and self.vals[x].shape[0] == "1"
                             for x in node.inputs if x not in p.inlined):
            # every array input has length 1 (e.g. Neg(q[:1]) typed (?,)): so does the output
            n = "1"
        if n is None:
            raise NotImplementedError("cannot infer loop length")
        # materialized outputs
        outbufs = {}
        for k in sorted(p.materialize):
            o = node.outputs[k]
            if o.type.dtype not in _F64_STORED:
                raise NotImplementedError(f"materialized {o.type.dtype} elemwise output")
            ptr = self.alloc("float64", [n])   # bool outputs are stored as float64 0/1 masks
            outbufs[k] = ptr
            self.vals[o] = Buf(ptr, "float64", [n], ["1"], mask=o.type.dtype == "bool")
        # accumulators
        accs = {}
        for k, lst in p.sums.items():
            a = self.fresh("acc")
            self.emit(f"var {a} = SIMD[DType.float64, W](0)")
            self.emit(f"var {a}_t = Float64(0)")
            accs[k] = a
        aaccs = {}
        for k, lst in p.ands.items():
            a = self.fresh("and")
            self.emit(f"var {a} = SIMD[DType.bool, W](fill=True)")
            self.emit(f"var {a}_t = True")
            aaccs[k] = a
        colacc = {}
        for k, lst in p.coldots.items():
            for (c, dot, sq) in lst:
                AT = self.vals[dot.inputs[0]]
                K = AT.shape[0]
                if not K.isdigit():
                    raise NotImplementedError("runtime K in fused coldot")
                names = [self.fresh("ca") for _ in range(int(K))]
                for nm in names:
                    self.emit(f"var {nm} = SIMD[DType.float64, W](0)")
                    self.emit(f"var {nm}_t = Float64(0)")
                colacc[(k, sq)] = (AT, names)
        scat = {}
        for k, lst in p.scatters.items():
            for c in lst:
                L = str(c.inputs[0].type.shape[0])
                ptr = self.alloc("float64", [L])
                self.emit(f"for j in range({L}):")
                self.emit(f"    {ptr}[unsafe_offset=j] = 0.0")
                scat[(k, c)] = (ptr, c.inputs[2])
        rowdot_k = {}
        for x, (kind, prods, info) in p.inlined.items():
            if kind == "rowdot":
                A, b = info
                K = self.vals[A].shape[1]
                if not K.isdigit():
                    raise NotImplementedError("runtime K in fused rowdot")
                bv = self.vals[b]
                names = []
                for kk in range(int(K)):
                    nm = self.fresh("bk")
                    self.emit(f"var {nm} = {self.scalar_of(bv, [str(kk)])}")
                    names.append(nm)
                rowdot_k[x] = names

        runs = {}
        for key in scat:
            rq, ra = self.fresh("rq"), self.fresh("ra")
            self.emit(f"var {rq} = -1")
            self.emit(f"var {ra} = SIMD[DType.float64, W](0)")
            runs[key] = (rq, ra)
        lane_cache = {}

        def idx_lanes(idxv, w, i):
            """SIMD-load W contiguous int64 indices once per chunk; None if not applicable."""
            if w == "1":
                return None
            idx = self.vals[idxv]
            # int64 storage only: computed indices (argsort) are stored as float64, read per lane
            if not (isinstance(idx, Buf) and idx.ndim == 1 and idx.strides[0] == "1" and idx.dtype == "int64"):
                return None
            if idxv not in lane_cache:
                ivec, same = self.fresh("iv"), self.fresh("same")
                self.emit(f"var {ivec} = {idx.ptr}.unsafe_offset({idx.index([i])}).unsafe_load[width={w}]()")
                self.emit(f"var {same} = {ivec}.eq(SIMD[DType.int64, {w}]({ivec}[0])).reduce_and()")
                lane_cache[idxv] = (ivec, same)
            return lane_cache[idxv]

        def body(w, i):
            lane_cache.clear()
            args = []
            for x in node.inputs:
                if x in p.inlined:
                    kind, _, info = p.inlined[x]
                    if kind == "gather":
                        src, idx = (self.vals[v] for v in info)
                        g = self.fresh("g")
                        F = f"SIMD[DType.float64, {w}]"
                        lanes = idx_lanes(info[1], w, i)
                        if lanes is not None:
                            ivec, same = lanes
                            se0 = src.index([f"Int({ivec}[0])"])
                            self.emit(f"var {g} = {F}({src.ptr}[unsafe_offset={se0}])")
                            self.emit(f"if not {same}:")
                            self.emit(f"    comptime for l in range({w}):")
                            sel = src.index([f"Int({ivec}[l])"])
                            self.emit(f"        {g}[l] = {src.ptr}[unsafe_offset={sel}]")
                        else:
                            self.emit(f"var {g} = {F}()")
                            self.emit(f"comptime for l in range({w}):")
                            ie = idx.index([f"({i} + l)"])
                            se = src.index([f"Int({idx.ptr}[unsafe_offset={ie}])"])
                            self.emit(f"    {g}[l] = {src.ptr}[unsafe_offset={se}]")
                        args.append(g)
                    else:
                        A = self.vals[info[0]]
                        e = self.fresh("rd")
                        F = f"SIMD[DType.float64, {w}]"
                        self.emit(f"var {e} = {F}(0)")
                        for kk, bn in enumerate(rowdot_k[x]):
                            col = Buf(A.ptr, A.dtype, [A.shape[0]], [A.strides[0]], _add(A.offset, _mul(str(kk), A.strides[1])))
                            ld = self.loader(col, i, w)
                            self.emit(f"{e} += {ld} * {F}({bn})")
                        args.append(e)
                else:
                    # Numeric constants and intermediate arrays may already be packed as
                    # float64, even when their graph dtype is int64. Only raw buffers
                    # should load Int64, which loader handles from the storage dtype.
                    dtype = "bool" if x.type.dtype == "bool" else "float64"
                    args.append(self.loader(self.vals[x], i, w, dtype))
            res = self.scalar_expr(node.op.scalar_op, args, w, [x.type.dtype for x in node.inputs], node.outputs[0].type.dtype)
            for k, ptr in outbufs.items():
                v = res[k]
                if node.outputs[k].type.dtype == "bool":
                    v = f"{v}.select(SIMD[DType.float64, {w}](1), SIMD[DType.float64, {w}](0))"
                self.emit(f"{ptr}.unsafe_offset({i}).unsafe_store({v})" if w != "1"
                          else f"{ptr}[unsafe_offset={i}] = {v}")
            for k, a in accs.items():
                v = res[k]
                if node.outputs[k].type.dtype == "bool":     # sum of a bool (e.g. counting zeros)
                    v = f"{v}.select(SIMD[DType.float64, {w}](1), SIMD[DType.float64, {w}](0))"
                self.emit(f"{a} += {v}" if w != "1" else f"{a}_t += {v}")
            for k, a in aaccs.items():
                self.emit(f"{a} = {a} & {res[k]}" if w != "1" else f"{a}_t = {a}_t and Bool({res[k]})")
            for (k, sq), (AT, names) in colacc.items():
                for kk, nm in enumerate(names):
                    row = Buf(AT.ptr, AT.dtype, [AT.shape[1]], [AT.strides[1]], _add(AT.offset, _mul(str(kk), AT.strides[0])))
                    ld = self.loader(row, i, w)
                    self.emit(f"{nm} += {ld} * {res[k]}" if w != "1" else f"{nm}_t += {ld} * {res[k]}")
            for (k, c), (ptr, idxv) in scat.items():
                idx = self.vals[idxv]
                tv = self.fresh("sv")
                self.emit(f"var {tv} = {res[k]}")
                lanes = idx_lanes(idxv, w, i)
                if lanes is not None:
                    # Run-length accumulate: when all lanes hit one index (sorted groups),
                    # keep the partial sum in a register and flush when the index changes.
                    ivec, same = lanes
                    rq, ra = runs[(k, c)]
                    self.emit(f"var {tv}_q = Int({ivec}[0])")
                    self.emit(f"if {same} and {tv}_q == {rq}:")
                    self.emit(f"    {ra} += {tv}")
                    self.emit("else:")
                    self.emit(f"    if {rq} >= 0:")
                    self.emit(f"        {ptr}[unsafe_offset={rq}] += {ra}.reduce_add()")
                    self.emit(f"    {rq} = -1")
                    self.emit(f"    if {same}:")
                    self.emit(f"        {rq} = {tv}_q")
                    self.emit(f"        {ra} = {tv}")
                    self.emit("    else:")
                    self.emit(f"        comptime for l in range({w}):")
                    self.emit(f"            {ptr}[unsafe_offset=Int({ivec}[l])] += {tv}[l]")
                else:
                    self.emit(f"comptime for l in range({w}):")
                    self.emit(f"    var q = Int({idx.ptr}[unsafe_offset={idx.index([f'({i} + l)'])}])")
                    self.emit(f"    {ptr}[unsafe_offset=q] += {tv}[l]")

        iv = self.fresh("i")
        self.emit(f"var {iv} = 0")
        # The GPU generators parse the classic vector loop followed by its
        # scalar tail. Keep their source unchanged for every CPU tuning.
        if self.narrow_steps and UNROLL > 1:
            self.emit(f"while {iv} + {UNROLL} * W <= {n}:")
            self.ind += 1
            self.emit(f"comptime for u in range({UNROLL}):")
            self.ind += 1
            body("W", iv)
            self.emit(f"{iv} += W")
            self.ind -= 2
        self.emit(f"while {iv} + W <= {n}:")
        self.ind += 1
        body("W", iv)
        self.emit(f"{iv} += W")
        self.ind -= 1
        for key, (rq, ra) in runs.items():
            self.emit(f"if {rq} >= 0:")
            self.emit(f"    {scat[key][0]}[unsafe_offset={rq}] += {ra}.reduce_add()")
        self.emit(f"while {iv} < {n}:")
        self.ind += 1
        body("1", iv)
        self.emit(f"{iv} += 1")
        self.ind -= 1
        # finalize
        for k, lst in p.sums.items():
            s = self.fresh("s")
            self.emit(f"var {s} = {accs[k]}.reduce_add() + {accs[k]}_t")
            for snode in lst:
                self.vals[snode.outputs[0]] = Scal(s, "float64")
        for k, lst in p.ands.items():
            s = self.fresh("s")
            self.emit(f"var {s} = SIMD[DType.bool, 1]({aaccs[k]}.reduce_and() and {aaccs[k]}_t)")
            for snode in lst:
                self.vals[snode.outputs[0]] = Scal(s, "bool")
        for (k, sq), (AT, names) in colacc.items():
            ptr = self.alloc("float64", [str(len(names))])
            for kk, nm in enumerate(names):
                self.emit(f"{ptr}[unsafe_offset={kk}] = {nm}.reduce_add() + {nm}_t")
            self.vals[sq.outputs[0]] = Buf(ptr, "float64", [str(len(names))], ["1"])
        self.scatter_acc = getattr(self, "scatter_acc", {})
        for (k, c), (ptr, _) in scat.items():
            self.scatter_acc[c] = ptr
        for k, o in enumerate(node.outputs):
            if k not in outbufs:
                self.vals[o] = Virtual()

    def materialize_rows(self, rg):
        """Write a RowGather into a fresh C-contiguous buffer."""
        shape = list(rg.shape)
        ptr = self.alloc("float64", shape)
        out = Buf(ptr, "float64", shape, self.c_strides(shape))
        idx = [self.fresh("j") for _ in shape]
        for ix, n in zip(idx, shape):
            self.emit(f"for {ix} in range({n}):")
            self.ind += 1
        q = self.fresh("q")
        self.emit(f"var {q} = Int({self.scalar_of(rg.idx, [idx[0]])})")
        self.emit(f"{ptr}[unsafe_offset={out.index(idx)}] = {self.scalar_of(rg.src, [q] + idx[1:])}")
        self.ind -= len(shape)
        return out

    def nd_elemwise(self, node):
        """Unfused N-d Elemwise with broadcasting: nested loops, SIMD innermost dim."""
        o0 = node.outputs[0]
        nd = o0.type.ndim
        shape = []
        for d in range(nd):
            e = str(o0.type.shape[d]) if o0.type.shape[d] is not None else None
            if e is None:
                for x in node.inputs:
                    v = self.vals[x]
                    if isinstance(v, (Buf, RowGather)) and x.type.shape[d] != 1:
                        e = v.shape[d]
                        break
            if e is None:
                e = "1"
            shape.append(e)
        red = self._axis_sum_consumer(node)  # Elemwise -> Sum(axes): one pass, nothing stored
        scat = None if red is not None else self._row_scatter_consumer(node)   # Elemwise -> rows +=
        outs = []
        for o in ([] if red is not None or scat is not None else node.outputs):
            if o.type.dtype not in _F64_STORED:
                raise NotImplementedError(f"materialized {o.type.dtype} elemwise output")
            ptr = self.alloc("float64", shape)   # bool outputs stored as float64 0/1 masks
            b = Buf(ptr, "float64", shape, self.c_strides(shape), mask=o.type.dtype == "bool")
            self.vals[o] = b
            outs.append(b)
        va = nd - 1                          # SIMD along the last axis
        odims = [d for d in range(nd) if d != va]
        outer = [self.fresh("j") for _ in odims]
        for ix, d in zip(outer, odims):
            self.emit(f"for {ix} in range({shape[d]}):")
            self.ind += 1

        rows = {}

        def sub(val):
            if isinstance(val, RowGather):   # row q = idx[j0] of the source, read in place
                key = id(val)
                if key not in rows:
                    q = self.fresh("q")
                    self.emit(f"var {q} = Int({self.scalar_of(val.idx, [outer[0]])})")
                    rows[key] = q
                src = val.src
                off = _add(src.offset, _mul(rows[key], src.strides[0]))
                for ix, s_ in zip(outer[1:], src.strides[1:-1]):
                    off = _add(off, _mul(ix, s_))
                return Buf(src.ptr, src.dtype, [src.shape[-1]], [src.strides[-1]], off, mask=src.mask)
            if isinstance(val, Buf):
                st = val.strides
                off = val.offset
                for ix, d in zip(outer, odims):
                    off = _add(off, _mul(ix, st[d]))
                return Buf(val.ptr, val.dtype, [val.shape[va]], [st[va]], off, mask=val.mask)
            return val

        ins = [sub(self.vals[x]) for x in node.inputs]
        osub = [sub(b) for b in outs]
        n = shape[va]
        if scat is not None:
            sbuf, sidx = scat
            sq = self.fresh("q")
            self.emit(f"var {sq} = Int({self.scalar_of(sidx, [outer[0]])})")
            soff = sbuf.offset
            soff = _add(soff, _mul(sq, sbuf.strides[0]))
            for ix, s_ in zip(outer[1:], sbuf.strides[1:-1]):
                soff = _add(soff, _mul(ix, s_))
            srow = Buf(sbuf.ptr, "float64", [sbuf.shape[-1]], [sbuf.strides[-1]], soff)
        rrow = None
        if red is not None:
            _rnode, rptr, rbuf, raxes = red
            rkeep = [ix for ix, d in zip(outer, odims) if d not in raxes]
            if va in raxes:                  # last axis summed: accumulate, add to one output cell
                acc = self.fresh("acc")
                self.emit(f"var {acc} = SIMD[DType.float64, W](0)")
                self.emit(f"var {acc}_t = Float64(0)")
            else:                            # last axis kept: add each chunk into the output row
                roff = rbuf.offset
                for ix, s_ in zip(rkeep, rbuf.strides[:-1]):
                    roff = _add(roff, _mul(ix, s_))
                rrow = Buf(rbuf.ptr, "float64", [rbuf.shape[-1]], [rbuf.strides[-1]], roff)

        def add_into(row, i, w, e):
            at = row.index([i])
            if w == "1":
                self.emit(f"{row.ptr}[unsafe_offset={at}] += {e}")
            else:
                self.emit(f"{row.ptr}.unsafe_offset({at}).unsafe_store("
                          f"{row.ptr}.unsafe_offset({at}).unsafe_load[width={w}]() + {e})")

        def body(w, i):
            args = [self.loader(v, i, w) for v in ins]
            res = self.scalar_expr(node.op.scalar_op, args, w, [x.type.dtype for x in node.inputs], node.outputs[0].type.dtype)
            if red is not None:
                if rrow is not None:
                    add_into(rrow, i, w, res[0])
                elif w == "W":
                    self.emit(f"{acc} += {res[0]}")
                else:
                    self.emit(f"{acc}_t += {res[0]}" if w == "1" else f"{acc}_t += ({res[0]}).reduce_add()")
                return
            if scat is not None:
                add_into(srow, i, w, res[0])
                return
            for b, e in zip(osub, res):
                if b.mask:
                    e = f"{e}.select(SIMD[DType.float64, {w}](1), SIMD[DType.float64, {w}](0))"
                if w == "1":
                    self.emit(f"{b.ptr}[unsafe_offset={b.index([i])}] = {e}")
                else:
                    self.emit(f"{b.ptr}.unsafe_offset({b.index([i])}).unsafe_store({e})")

        iv = self.fresh("i")
        self.emit(f"var {iv} = 0")
        for w, step in self._simd_steps(n):
            self.emit(f"while {iv} + {step} <= {n}:" if step != "1" else f"while {iv} < {n}:")
            self.ind += 1
            body(w, iv)
            self.emit(f"{iv} += {step}")
            self.ind -= 1
        if red is not None and rrow is None:
            self.emit(f"{rptr}[unsafe_offset={rbuf.index(rkeep)}] += {acc}.reduce_add() + {acc}_t")
        self.ind -= len(outer)

    def _simd_steps(self, n):
        """(width, step) of the loops over an axis of length ``n``: full SIMD width, then 4 and
        2 lanes, then single elements. For a static length only the loops that can run are
        emitted, so an axis shorter than the SIMD width (6 channels, say) is still vectorized."""
        classic = [("W", "W"), ("1", "1")]
        if not self.narrow_steps:        # the GPU generators rewrite loops of this shape by pattern
            return classic
        try:
            m = int(n)
        except (TypeError, ValueError):
            return classic
        steps = []
        if m >= self.W:
            steps.append(("W", "W"))
            m %= self.W
        for k in (4, 2):
            if k < self.W and m >= k:
                steps.append((str(k), str(k)))
                m %= k
        if m:
            steps.append(("1", "1"))
        return steps

    def _scatter_first_order(self, order):
        """Stable reorder: for ``inc_subtensor(base[idx], v)`` with ``v`` from an Elemwise, emit
        the base's pending ancestors before ``v``'s producer (when the base does not depend on
        it), so the row-scatter fusion finds the base computed. Phase 14."""
        from pytensor.graph.traversal import ancestors
        pos = {n: i for i, n in enumerate(order)}
        pull = {}                               # value producer -> nodes to emit before it
        for c in order:
            if not isinstance(c.op, (AdvancedIncSubtensor, AdvancedIncSubtensor1)) or len(c.inputs) != 3:
                continue
            base, v = c.inputs[:2]
            prod = v.owner
            if prod is None or not isinstance(prod.op, Elemwise) or base.owner is None:
                continue
            anc = [a.owner for a in ancestors([base]) if a.owner is not None]
            if prod in anc:
                continue
            late = sorted({a for a in anc if pos[a] > pos[prod]}, key=pos.get)
            if late:
                pull.setdefault(prod, []).extend(late)
        # a fused loop also reads the other operand of its column dots (X.T in X.T @ r) and of
        # its row dots (A, b): emit their pending ancestors first (#28: X.T of an input matrix
        # was read before it was computed)
        for node, p in self.plans.items():
            if node not in pos:
                continue
            operands = [dot.inputs[0] for lst in p.coldots.values() for (_c, dot, _sq) in lst]
            operands += [v for kind, _prods, info in p.inlined.values() if kind == "rowdot" for v in info]
            anc = {a.owner for a in ancestors(operands) if a.owner is not None and a.owner in pos}
            if node in anc:
                continue
            late = sorted({a for a in anc if pos[a] > pos[node]}, key=pos.get)
            if late:
                pull.setdefault(node, []).extend(late)
        if not pull:
            return order
        out, seen = [], set()
        for n in order:
            for a in pull.get(n, []):
                if a not in seen:
                    seen.add(a)
                    out.append(a)
            if n not in seen:
                seen.add(n)
                out.append(n)
        return out

    def _row_scatter_consumer(self, node):
        """(target Buf, idx Buf) when ``node``'s only use is ``inc_subtensor(base[idx], node)``
        over rows (idx 1-D non-negative constant on dim 0, value shaped like the selected rows).

        The base is copied to a fresh buffer and each SIMD chunk of the Elemwise result is
        added straight into its row, so the N-d value is never stored. Phase 14.
        """
        if node.outputs[0] not in self.fg.clients:
            return None                       # e.g. a Scan inner-graph node: outer-graph fusions only
        if len(node.outputs) != 1:
            return None
        o = node.outputs[0]
        if o.type.ndim < 2 or o.type.dtype != "float64" or _is_output(self.fg, o):
            return None
        cl = self.fg.clients[o]
        if len(cl) != 1 or isinstance(cl[0][0], str) or cl[0][1] != 1:
            return None
        c = cl[0][0]
        if not isinstance(c.op, (AdvancedIncSubtensor, AdvancedIncSubtensor1)) or c.op.set_instead_of_inc \
                or len(c.inputs) != 3 or c in self.plans:
            return None
        base, _, idx = c.inputs
        if getattr(c.op, "idx_list", None) not in (None, (0,)) and str(getattr(c.op, "idx_list", "")) != "(0,)":
            return None
        if not (isinstance(idx, Constant) and idx.type.ndim == 1 and idx.type.dtype.startswith(("int", "uint"))):
            return None
        d = np.asarray(idx.data)
        if d.size == 0 or d.min() < 0:
            return None
        if base.type.ndim != o.type.ndim or base.type.shape[1:] != o.type.shape[1:] \
                or any(v is None for v in base.type.shape) or base.type.dtype != "float64":
            return None
        if base not in self.vals and not isinstance(base, Constant):
            return None                       # base not computed yet at this point of the order
        self.ensure(base)
        bv = self.vals[base]
        if isinstance(bv, RowGather):
            bv = self.vals[base] = self.materialize_rows(bv)
        shape = [str(v) for v in base.type.shape]
        ptr = self.alloc("float64", shape)
        out = Buf(ptr, "float64", shape, self.c_strides(shape))
        self.copy_into(out, bv, shape)
        self.ensure(idx)
        self.vals[c.outputs[0]] = out
        self.done.add(c)
        return out, self.vals[idx]

    def _axis_sum_consumer(self, node):
        """(sum node, ptr, Buf, axes) when ``node``'s only use is a Sum over some (not all) of
        its axes, else None.

        The sums are accumulated in the Elemwise loop itself, so the N-d Elemwise result (e.g.
        U[i] * V[j] in matrix factorization, or spend[g, t, lag, c] * weight[lag, c] in a media
        mix model's adstock) is never written to memory. The output buffer is zeroed here and
        the loop adds into it. Phase 14 (last axis); any axes since the launch benchmarks.
        """
        if node.outputs[0] not in self.fg.clients:
            return None                       # e.g. a Scan inner-graph node: outer-graph fusions only
        if len(node.outputs) != 1:
            return None
        o = node.outputs[0]
        nd_ = o.type.ndim
        if nd_ < 2 or o.type.dtype != "float64" or _is_output(self.fg, o):
            return None
        cl = _clients(self.fg, o)
        if len(cl) != 1:
            return None
        c = cl[0]
        if isinstance(c, str) or not isinstance(c.op, Sum) or c in self.plans:
            return None
        ax = c.op.axis
        if ax is None or c.outputs[0].type.dtype != "float64":
            return None
        axes = tuple(sorted({a % nd_ for a in ax}))
        if not axes or len(axes) == nd_ or any(v is None for v in o.type.shape):
            return None
        shape = [str(o.type.shape[d]) for d in range(nd_) if d not in axes]
        ptr = self.alloc("float64", shape)
        b = Buf(ptr, "float64", shape, self.c_strides(shape))
        z = self.fresh("j")
        self.emit(f"for {z} in range({_prod([int(v) for v in shape])}):")
        self.emit(f"    {ptr}[unsafe_offset={z}] = 0.0")
        self.vals[c.outputs[0]] = b
        self.done.add(c)
        return c, ptr, b, axes

    # ------------------------------------------------------------ other ops
    def reduce_sum(self, node):
        (x,), (o,) = node.inputs, node.outputs
        val = self.vals[x]
        axis = node.op.axis
        if isinstance(val, (Scal, Bcast)):
            if o.type.ndim != 0:
                raise NotImplementedError("Sum over Bcast to array")
            self.vals[o] = val if isinstance(val, Scal) else val.scal
            return
        if isinstance(val, Virtual):
            raise RuntimeError("Sum of virtual value not fused")  # noqa: TRY004 - internal compiler invariant
        nd = val.ndim
        axes = tuple(range(nd)) if axis is None else tuple(a % nd for a in axis)
        if isinstance(val, Buf) and nd >= 1 and val.dtype == "float64" and val.strides[-1] == "1" \
                and val.shape[-1] != "1":
            return self._reduce_sum_simd(o, val, axes)
        if len(axes) == nd:
            s = self.fresh("s")
            self.emit(f"var {s} = Float64(0)")
            idx = [self.fresh("j") for _ in range(nd)]
            for ix, n in zip(idx, val.shape):
                self.emit(f"for {ix} in range({n}):")
                self.ind += 1
            self.emit(f"{s} += {self.raw_of(val, idx)}")
            self.ind -= nd
            self.vals[o] = Scal(s, "float64")
            return
        keep = [d for d in range(nd) if d not in axes]
        oshape = [val.shape[d] for d in keep]
        ptr = self.alloc("float64", oshape)
        ob = Buf(ptr, "float64", oshape, self.c_strides(oshape))
        oidx = [self.fresh("j") for _ in keep]
        for ix, n in zip(oidx, oshape):
            self.emit(f"for {ix} in range({n}):")
            self.ind += 1
        self.emit(f"{ptr}[unsafe_offset={ob.index(oidx)}] = 0.0")
        self.ind -= len(oidx)
        idx = [self.fresh("j") for _ in range(nd)]
        for ix, n in zip(idx, val.shape):
            self.emit(f"for {ix} in range({n}):")
            self.ind += 1
        self.emit(f"{ptr}[unsafe_offset={ob.index([idx[d] for d in keep])}] += {self.raw_of(val, idx)}")
        self.ind -= nd
        self.vals[o] = ob

    def _reduce_sum_simd(self, o, val, axes):
        """Sum of a float64 buffer whose last axis is contiguous, read in SIMD chunks.

        Last axis summed: each row is accumulated in registers and added to its output cell
        (or to the one total). Last axis kept: each row is added to its output row. Either way
        no running sum goes through memory one element at a time."""
        nd = val.ndim
        va = nd - 1
        full = len(axes) == nd
        src = Buf(val.ptr, "float64", val.shape, val.strides, val.offset)   # masks read as 0/1
        if not full:
            keep = [d for d in range(nd) if d not in axes]
            oshape = [val.shape[d] for d in keep]
            ptr = self.alloc("float64", oshape)
            ob = Buf(ptr, "float64", oshape, self.c_strides(oshape))
            z = [self.fresh("j") for _ in keep]
            for ix, n in zip(z, oshape):
                self.emit(f"for {ix} in range({n}):")
                self.ind += 1
            self.emit(f"{ptr}[unsafe_offset={ob.index(z)}] = 0.0")
            self.ind -= len(z)
        row_acc = va in axes
        acc = self.fresh("acc")
        if full:
            self.emit(f"var {acc} = SIMD[DType.float64, W](0)")
            self.emit(f"var {acc}_t = Float64(0)")
        outer = [self.fresh("j") for _ in range(nd - 1)]
        for ix, n in zip(outer, val.shape[:-1]):
            self.emit(f"for {ix} in range({n}):")
            self.ind += 1
        off = src.offset
        for ix, st in zip(outer, src.strides[:-1]):
            off = _add(off, _mul(ix, st))
        row = Buf(src.ptr, "float64", [src.shape[va]], ["1"], off)
        if not full:
            kidx = [ix for ix, d in zip(outer, range(nd - 1)) if d not in axes]
            if row_acc:
                self.emit(f"var {acc} = SIMD[DType.float64, W](0)")
                self.emit(f"var {acc}_t = Float64(0)")
            else:
                ooff = ob.offset
                for ix, st in zip(kidx, ob.strides[:-1]):
                    ooff = _add(ooff, _mul(ix, st))
                orow = Buf(ob.ptr, "float64", [ob.shape[-1]], [ob.strides[-1]], ooff)
        n = src.shape[va]
        iv = self.fresh("i")
        self.emit(f"var {iv} = 0")
        for w, step in self._simd_steps(n):
            self.emit(f"while {iv} + {step} <= {n}:" if step != "1" else f"while {iv} < {n}:")
            self.ind += 1
            e = self.loader(row, iv, w)
            if full or row_acc:
                if w == "W":
                    self.emit(f"{acc} += {e}")
                else:
                    self.emit(f"{acc}_t += {row.ptr}[unsafe_offset={row.index([iv])}]" if w == "1"
                              else f"{acc}_t += ({e}).reduce_add()")
            else:
                at = orow.index([iv])
                if w == "1":
                    self.emit(f"{orow.ptr}[unsafe_offset={at}] += {row.ptr}[unsafe_offset={row.index([iv])}]")
                else:
                    self.emit(f"{orow.ptr}.unsafe_offset({at}).unsafe_store("
                              f"{orow.ptr}.unsafe_offset({at}).unsafe_load[width={w}]() + {e})")
            self.emit(f"{iv} += {step}")
            self.ind -= 1
        if not full and row_acc:
            self.emit(f"{ptr}[unsafe_offset={ob.index(kidx)}] += {acc}.reduce_add() + {acc}_t")
        self.ind -= len(outer)
        if full:
            sv = self.fresh("s")
            self.emit(f"var {sv} = {acc}.reduce_add() + {acc}_t")
            self.vals[o] = Scal(sv, "float64")
        else:
            self.vals[o] = ob

    def reduce_all(self, node):
        """All over a bool value: scalars/broadcasts/MakeVector lists only (arrays are fused)."""
        (x,), (o,) = node.inputs, node.outputs
        val = self.vals[x]
        if isinstance(val, Scal):
            self.vals[o] = val
        elif isinstance(val, Bcast):
            self.vals[o] = val.scal
        elif isinstance(val, ScalList):
            s = self.fresh("s")
            e = " and ".join(f"Bool({v.expr})" for v in val.items) or "True"
            self.emit(f"var {s} = SIMD[DType.bool, 1]({e})")
            self.vals[o] = Scal(s, "bool")
        else:
            raise NotImplementedError("MojoND: All over a materialized bool array")

    def make_vector(self, node):
        o = node.outputs[0]
        if o.type.dtype not in ("bool", "float64") and _shape_vector_only(self.fg, o):
            self.vals[o] = Virtual()       # a Reshape target: read from the graph by reshape()
            return
        items = [self.as_scal(self.vals[x], x.type.dtype) for x in node.inputs]
        if o.type.dtype == "bool":
            self.vals[o] = ScalList(items, "bool")
            return
        if o.type.dtype != "float64":
            raise NotImplementedError(f"MakeVector of {o.type.dtype}")
        n = str(len(items))
        ptr = self.alloc("float64", [n])
        for k, it in enumerate(items):
            self.emit(f"{ptr}[unsafe_offset={k}] = Float64({it.expr})")
        self.vals[o] = Buf(ptr, "float64", [n], ["1"])

    def dot(self, node):
        a, b = node.inputs
        A, B = self.vals[a], self.vals[b]

        def as2(v, var, is_left):
            if isinstance(v, Buf) and v.ndim == 2:
                return v
            if isinstance(v, Buf) and v.ndim == 1:
                return Buf(v.ptr, v.dtype, ["1", v.shape[0]] if is_left else [v.shape[0], "1"],
                           ["0", v.strides[0]] if is_left else [v.strides[0], "0"], v.offset)
            raise NotImplementedError(f"Dot operand {var}")

        A2, B2 = as2(A, a, True), as2(B, b, False)
        M, K, P = A2.shape[0], A2.shape[1], B2.shape[1]
        o = node.outputs[0]
        oshape = [M, P] if o.type.ndim == 2 else ([M] if a.type.ndim == 2 else [P]) if o.type.ndim == 1 else []
        full = [M, P]
        ptr = self.alloc("float64", full)
        i, j, k = self.fresh("j"), self.fresh("j"), self.fresh("j")
        acc = self.fresh("s")
        a_k, b_k, a_i = A2.strides[1], B2.strides[0], A2.strides[0]
        if a_k == "1" and b_k == "1" and K != "1":
            # SIMD dot over k (both operands contiguous along k): W-lane partial sums + tail
            kk = self.fresh("k")
            self.emit("# dot: simd over k")
            self.emit(f"for {i} in range({M}):")
            self.emit(f"    for {j} in range({P}):")
            self.emit(f"        var {acc} = SIMD[DType.float64, W](0)")
            self.emit(f"        var {acc}_t = Float64(0)")
            self.emit(f"        var {kk} = 0")
            self.emit(f"        while {kk} + W <= {K}:")
            self.emit(f"            {acc} += {A2.ptr}.unsafe_offset({A2.index([i, kk])}).unsafe_load[width=W]()"
                      f" * {B2.ptr}.unsafe_offset({B2.index([kk, j])}).unsafe_load[width=W]()")
            self.emit(f"            {kk} += W")
            self.emit(f"        while {kk} < {K}:")
            self.emit(f"            {acc}_t += {self.scalar_of(A2, [i, kk])} * {self.scalar_of(B2, [kk, j])}")
            self.emit(f"            {kk} += 1")
            self.emit(f"        {ptr}[unsafe_offset={_add(_mul(i, P), j)}] = {acc}.reduce_add() + {acc}_t")
        elif a_i == "1" and P == "1" and M != "1":
            # A contiguous along i, matrix-vector: axpy over i, out[i:i+W] += A[i:i+W, k] * b[k]
            ii = self.fresh("i")
            self.emit("# dot: simd axpy over i")
            self.emit(f"for {i} in range({M}):")
            self.emit(f"    {ptr}[unsafe_offset={i}] = 0.0")
            self.emit(f"for {k} in range({K}):")
            self.emit(f"    var {acc} = {self.scalar_of(B2, [k, '0'])}")
            self.emit(f"    var {ii} = 0")
            self.emit(f"    while {ii} + W <= {M}:")
            self.emit(f"        {ptr}.unsafe_offset({ii}).unsafe_store({ptr}.unsafe_offset({ii}).unsafe_load[width=W]()"
                      f" + {A2.ptr}.unsafe_offset({A2.index([ii, k])}).unsafe_load[width=W]() * SIMD[DType.float64, W]({acc}))")
            self.emit(f"        {ii} += W")
            self.emit(f"    while {ii} < {M}:")
            self.emit(f"        {ptr}[unsafe_offset={ii}] += {self.scalar_of(A2, [ii, k])} * {acc}")
            self.emit(f"        {ii} += 1")
        elif B2.strides[1] == "1" and P != "1":
            # B contiguous along j (matrix-matrix, C order): out[i, j:j+W] += A[i, k] * B[k, j:j+W]
            jj = self.fresh("i")
            self.emit("# dot: simd axpy over j")
            self.emit(f"for {i} in range({M}):")
            self.emit(f"    for {j} in range({P}):")
            self.emit(f"        {ptr}[unsafe_offset={_add(_mul(i, P), j)}] = 0.0")
            self.emit(f"    for {k} in range({K}):")
            self.emit(f"        var {acc} = {self.scalar_of(A2, [i, k])}")
            self.emit(f"        var {jj} = 0")
            self.emit(f"        while {jj} + W <= {P}:")
            row = _add(_mul(i, P), jj)
            self.emit(f"            {ptr}.unsafe_offset({row}).unsafe_store({ptr}.unsafe_offset({row}).unsafe_load[width=W]()"
                      f" + {B2.ptr}.unsafe_offset({B2.index([k, jj])}).unsafe_load[width=W]() * SIMD[DType.float64, W]({acc}))")
            self.emit(f"            {jj} += W")
            self.emit(f"        while {jj} < {P}:")
            self.emit(f"            {ptr}[unsafe_offset={_add(_mul(i, P), jj)}] += {acc} * {self.scalar_of(B2, [k, jj])}")
            self.emit(f"            {jj} += 1")
        else:
            self.emit("# dot: generic scalar")
            self.emit(f"for {i} in range({M}):")
            self.emit(f"    for {j} in range({P}):")
            self.emit(f"        var {acc} = Float64(0)")
            self.emit(f"        for {k} in range({K}):")
            self.emit(f"            {acc} += {self.scalar_of(A2, [i, k])} * {self.scalar_of(B2, [k, j])}")
            self.emit(f"        {ptr}[unsafe_offset={_add(_mul(i, P), j)}] = {acc}")
        if o.type.ndim == 0:
            s = self.fresh("s")
            self.emit(f"var {s} = {ptr}[unsafe_offset=0]")
            self.vals[o] = Scal(s, "float64")
        else:
            self.vals[o] = Buf(ptr, "float64", oshape, self.c_strides(oshape))

    def gather(self, node):
        src, idx = node.inputs[0], node.inputs[1]
        S, I = self.vals[src], self.vals[idx]
        if any(getattr(i, "type", None) is not None and i.type.dtype == "bool" for i in node.inputs[1:]):
            raise NotImplementedError(_MASK_MSG.format(op="AdvancedSubtensor"))
        if len(node.inputs) != 2 or not idx.type.dtype.startswith(("int", "uint")):
            raise NotImplementedError(f"MojoND: unsupported op AdvancedSubtensor[{idx.type.dtype} index]")
        if not (isinstance(S, Buf) and S.ndim == 1 and isinstance(I, Buf) and I.ndim == 1):
            raise NotImplementedError("only 1-D gather src[idx]")
        n = I.shape[0]
        ptr = self.alloc("float64", [n])
        j = self.fresh("j")
        self.emit(f"for {j} in range({n}):")
        self.emit(f"    {ptr}[unsafe_offset={j}] = {S.ptr}[unsafe_offset={S.index([f'Int({I.ptr}[unsafe_offset={I.index([j])}])'])}]")
        self.vals[node.outputs[0]] = Buf(ptr, "float64", [n], ["1"])

    def scatter(self, node):
        if any(getattr(i, "type", None) is not None and i.type.dtype == "bool" for i in node.inputs[2:]):
            raise NotImplementedError(_MASK_MSG.format(op="AdvancedIncSubtensor"))
        if len(node.inputs) != 3 or not node.inputs[2].type.dtype.startswith(("int", "uint")):
            raise NotImplementedError("MojoND: unsupported op AdvancedIncSubtensor (several indices)")
        base, vals, idx = node.inputs
        B = self.vals[base]
        L = self.shape_of(base)
        if len(L) != 1 or idx.type.ndim != 1:
            # the loop below reads one index per element of a 1-D index array: anything else
            # would scatter only part of the values (#28)
            raise NotImplementedError("MojoND: unsupported op AdvancedIncSubtensor[N-d target or "
                                      "index array]: give the index array a static shape")
        ptr = self.alloc("float64", L)
        bb = Buf(ptr, "float64", L, ["1"])
        self.copy_into(bb, B, L)
        acc = getattr(self, "scatter_acc", {}).get(node)
        j = self.fresh("j")
        if acc is not None:
            self.emit(f"for {j} in range({L[0]}):")
            self.emit(f"    {ptr}[unsafe_offset={j}] += {acc}[unsafe_offset={j}]")
        else:
            if node.op.set_instead_of_inc:
                raise NotImplementedError("AdvancedSetSubtensor")
            V, I = self.vals[vals], self.vals[idx]
            n = I.shape[0]
            self.emit(f"for {j} in range({n}):")
            self.emit(f"    {ptr}[unsafe_offset=Int({I.ptr}[unsafe_offset={I.index([j])}])] += {self.scalar_of(V, [j]) if isinstance(V, Buf) else self.scalar_of(V)}")
        self.vals[node.outputs[0]] = bb

    def join(self, node):
        if hasattr(node.op, "axis") and isinstance(node.op.axis, (int, np.integer)):
            ax, parts = int(node.op.axis), node.inputs      # PyTensor 3: Join{axis=k}
        else:
            ax, parts = self.const_int(node.inputs[0]), node.inputs[1:]
        o = node.outputs[0]
        nd_ = o.type.ndim
        if ax is None:
            raise NotImplementedError("Join with a symbolic axis")
        ax %= nd_
        shapes = [self.shape_of(p) for p in parts]
        lens = [sh[ax] for sh in shapes]
        total = " + ".join(f"({x})" for x in lens)
        shape = [str(o.type.shape[d]) if o.type.shape[d] is not None else
                 (total if d == ax else shapes[0][d]) for d in range(nd_)]
        ptr = self.alloc("float64", shape)
        st = self.c_strides(shape)
        # strides of the destination views must be the real row strides (c_strides gives
        # extent-1 dims stride 0, which is only right for reading)
        real, acc = [], "1"
        for d in reversed(shape):
            real.append(acc)
            acc = _mul(acc, d)
        real = list(reversed(real))
        off = "0"
        for p, sh, L in zip(parts, shapes, lens):
            psh = list(shape)
            psh[ax] = L
            self.copy_into(Buf(ptr, "float64", psh, real, off), self.vals[p], psh)
            off = _add(off, _mul(f"({L})", real[ax]))
        self.vals[o] = Buf(ptr, "float64", shape, st, mask=o.type.dtype == "bool")

    def reshape(self, node):
        """Reshape: a zero-copy view of a C-contiguous buffer, else a copy.

        The target shape is static, or (#28) known at run time as integer expressions of input
        shapes and int64 inputs, with at most one -1; a size mismatch sets status 1."""
        x, o = node.inputs[0], node.outputs[0]
        shape = reshape_target(node)
        val = self.vals[x]
        if shape is None:
            shape = self._reshape_runtime_target(node, val)
        if isinstance(val, Scal):          # one element: 0-d or all-1 shape
            self.vals[o] = val if not shape else Bcast(val, len(shape))
            return
        if isinstance(val, Bcast):         # every element equal, any shape
            self.vals[o] = val.scal if not shape else Bcast(val.scal, len(shape))
            return
        if not isinstance(val, Buf):
            raise NotImplementedError(f"MojoND: Reshape of a fused value {val}")
        new = [str(d) for d in shape]
        if not new:
            sname = self.fresh("s")
            self.emit(f"var {sname} = {self.scalar_of(val)}")
            self.vals[o] = Scal(sname, val.dtype)
            return
        if not _c_contiguous(val):
            if val.dtype != "float64":
                raise NotImplementedError("MojoND: Reshape of a non-contiguous integer array")
            src_shape = list(val.shape)
            ptr = self.alloc("float64", src_shape)
            dst = Buf(ptr, "float64", src_shape, _real_strides(src_shape), mask=val.mask)
            self.copy_into(dst, val, src_shape)
            val = dst
        self.vals[o] = Buf(val.ptr, val.dtype, new, self.c_strides(new), val.offset, mask=val.mask)

    def _reshape_runtime_target(self, node, val):
        """Int expressions of a Reshape target known only at run time (see ``reshape``)."""
        items = reshape_target_items(node)
        if items is None:
            raise NotImplementedError(RESHAPE_MSG)
        es = []
        for it, s in zip(items, node.outputs[0].type.shape):
            if s is not None:
                es.append(str(s))
            elif isinstance(it, int):
                es.append(str(it))
            else:
                e = self.int_expr(it)
                if e is None:
                    raise NotImplementedError(RESHAPE_MSG)
                es.append(f"({e})")
        if isinstance(val, (Scal, Bcast)):
            return es                           # one value repeated: the sizes are not read
        total = _prod(self.shape_of(node.inputs[0]))
        if es.count("-1") > 1:
            raise NotImplementedError("MojoND: Reshape with more than one -1")
        if "-1" in es:
            k = es.index("-1")
            rest = _prod([e for j, e in enumerate(es) if j != k])
            es[k] = f"(({total}) // max({rest}, 1))"
        t = self.fresh("t")
        self.emit(f"var {t} = {_prod(es)} != {total}")
        self.emit(f"if {t}:")
        self.emit("    status = Int32(1)          # Reshape: the total size changed")
        return es

    def alloc_op(self, node):
        v, *dims = node.inputs
        shape = []
        for d, s in zip(dims, node.outputs[0].type.shape):
            if s is not None:
                shape.append(str(s))
            else:
                shape.append(self.size_expr(d, "Alloc"))
        ptr = self.alloc("float64", shape)
        b = Buf(ptr, "float64", shape, self.c_strides(shape), mask=v.type.dtype == "bool")
        if isinstance(self.vals[v], Buf):
            self._bcast_copy(b, self.vals[v], v, shape)
        else:
            self.copy_into(b, self.vals[v], shape)
        self.vals[node.outputs[0]] = b

    def _bcast_copy(self, dst, src, var, shape):
        pad = len(shape) - src.ndim
        st = ["0"] * pad + ["0" if var.type.shape[d] == 1 else s for d, s in enumerate(src.strides)]
        sb = Buf(src.ptr, src.dtype, list(shape), st, src.offset)
        self.copy_into(dst, sb, shape)


# ---------------------------------------------------------------- building
def build_library(fgraph, name, flat_input_dim=None, simd=W):
    """Generate Mojo source for a FunctionGraph and compile it to a shared library.

    Parameters
    ----------
    fgraph : FunctionGraph
        Optimized graph (see ``ndlinker.QUERY`` for the rewrites used).
    name : str
        Symbol prefix of the exported functions.
    flat_input_dim : int, optional
        When given, the graph must have one flat 1-D input and two outputs (logp, grad), and
        the library also exports the sampler ABI ``<name>_dim`` / ``<name>_logp_grad``.
    simd : int
        SIMD width (float64 lanes) of the main loops.

    Returns
    -------
    so_path : pathlib.Path
        Library path, cached by a hash of the source.
    info : dict
        ``consts`` (constant, layout, dtype), output shape expressions, ``source``, ``src_path``.
    """
    from . import fusion_rewrites
    fgraph = fusion_rewrites.prepare(fgraph)   # clone + sink broadcast dims, re-fuse (Phase 8)
    cg = Codegen(fgraph, name, simd)
    body = cg.generate()
    nin = len(fgraph.inputs)
    src = HEADER.replace("{W}", str(simd)) + mm.prelude()
    src += f"\ndef _run_{name}(tab: Pointer[Int64, MutAnyOrigin], shp: Pointer[Int64, MutAnyOrigin]) -> Int32:\n" + body
    src += f"""

@export
def {name}_run(tab: Pointer[Int64, MutAnyOrigin], shp: Pointer[Int64, MutAnyOrigin]) abi("C") -> Int32:
    return _run_{name}(tab, shp)
"""
    nconst = len(cg.consts)
    nout = len(fgraph.outputs)
    if flat_input_dim is not None:
        # sampler ABI: one flat 1-D input x of static length, outputs (scalar logp, grad vector)
        assert nin == 1 and nout == 2
        if cg.dyn_out:
            raise NotImplementedError("MojoND: sampler outputs with a run-time (while-loop) shape")
        src += f"""

@export
def {name}_dim(data: Pointer[Float64, MutAnyOrigin]) abi("C") -> Int32:
    return Int32({flat_input_dim})


@export
def {name}_logp_grad(
    data: Pointer[Float64, MutAnyOrigin],
    x: Pointer[Float64, MutAnyOrigin],
    grad: Pointer[Float64, MutAnyOrigin],
    lp: Pointer[Float64, MutAnyOrigin],
) abi("C") -> Int32:
    var tab_s = Array[Int64, {1 + nconst + 2}](fill=0)
    var shp_s = Array[Int64, 1](fill=Int64({flat_input_dim}))
    var tab = tab_s.unsafe_ptr()
    var shp = shp_s.unsafe_ptr()
    tab[unsafe_offset=0] = Int64(Int(x))
    var hdr = data.unsafe_bitcast[Int64]()
    for c in range({nconst}):
        tab[unsafe_offset=1 + c] = Int64(Int(data.unsafe_offset(Int(hdr[unsafe_offset=1 + c]))))
    tab[unsafe_offset={1 + nconst}] = Int64(Int(lp))
    tab[unsafe_offset={2 + nconst}] = Int64(Int(grad))
    var rc = _run_{name}(
        Pointer[Int64, MutAnyOrigin](unsafe_from_address=Int(tab)),
        Pointer[Int64, MutAnyOrigin](unsafe_from_address=Int(shp)),
    )
    if rc == 0 and not (lp[unsafe_offset=0] == lp[unsafe_offset=0] and abs(lp[unsafe_offset=0]) < POS_INF):
        rc = Int32(1)
    return rc
"""
    so, srcf = _compile_source(name, src)
    consts = [(c, cg.const_order.get(c, "C"), cg.const_dtype[c]) for c in cg.consts]
    info = {"consts": consts, "out_shapes": cg.output_shape_exprs, "in_shape_names": cg.input_shape_names,
                "in_int_names": cg.input_int_names, "dyn_out": cg.dyn_out,
                "source": src, "src_path": srcf}
    return so, info


def _compile_source(name, src):
    """Build and cache generated CPU source shared by continuous and mixed models."""
    digest = source_digest(src)
    CACHE.mkdir(parents=True, exist_ok=True)
    so = CACHE / lib_name(f"{name}_{digest}")
    srcf = CACHE / f"{name}_{digest}.mojo"
    if not so.exists():
        atomic_write_text(srcf, src)
        mojo = find_mojo()
        tmp = so.with_name(f"{so.name}.{os.getpid()}.tmp")
        r = subprocess.run([mojo, "build", str(srcf), "--emit", "shared-lib", "-o", str(tmp)],
                           check=False, capture_output=True, text=True, env=mojo_env(mojo))
        if r.returncode == 0 and tmp.exists():
            os.replace(tmp, so)
        if r.returncode != 0 or not so.exists():
            raise RuntimeError(f"mojo build failed for {srcf}:\n{r.stdout[-4000:]}\n{r.stderr[-4000:]}"
                               + build_hint(r.stdout + r.stderr))
    return so, srcf


def const_array(c, order, dtype="float64"):
    # "bool" constants are packed as float64 0/1 and read back with .ne(0)
    a = np.asarray(c.data).astype(np.int64 if dtype == "int64" else np.float64)
    return np.asfortranarray(a) if order == "F" else np.ascontiguousarray(a)


def pack_data(consts, *, share=False):
    """Pack array constants into the float64 ``data`` buffer of the sampler ABI.

    The count, offsets and int64 payloads are stored bitwise in float64 slots.
    Continuous CPU kernels read each offset independently, so identical payloads
    can share storage. Leave other layouts alone, in particular the GPU's
    extra data starts after the full, unshared payload.
    """
    n = len(consts)
    head = 1 + n
    offsets = []
    payloads = []
    previous = {}
    end = head
    for c, order, dtype in consts:
        # A column-major design matrix and its row-major transpose have
        # the same bytes. Compare after conversion, including signed zeros
        # and NaN payloads. Only probe one candidate per size and dtype so
        # a model with many equal-length arrays still takes linear work.
        a = np.asarray(c.data, dtype=np.int64 if dtype == "int64" else np.float64, order=order)
        bits = a.ravel(order="K").view(np.int64)
        if share:
            key = (dtype, bits.size)
            if key in previous:
                off, other = previous[key]
                if np.array_equal(bits, other):
                    offsets.append(off)
                    continue
            previous[key] = end, bits
        offsets.append(end)
        payloads.append((end, bits))
        end += bits.size
    buf = np.empty(end, dtype=np.float64)
    iv = buf.view(np.int64)
    iv[0] = n
    iv[1:head] = offsets
    for off, bits in payloads:
        iv[off:off + bits.size] = bits
    return buf


# ---------------------------------------------------------------- static op census
_MASK_MSG = ("MojoND: unsupported op {op}[data-dependent bool mask]: the mask is computed at run time, "
             "so the number of selected elements is not known when compiling. Constant masks (from "
             "data, e.g. x[~np.isnan(data)]) are supported; use pt.switch / a weighted sum instead, "
             "or build the mask from NumPy data")

_TENSOR_OK = (Elemwise, DimShuffle, Subtensor, CheckAndRaise, ScalarFromTensor, TensorFromScalar, MakeVector,
              Dot, AdvancedSubtensor, AdvancedSubtensor1, AdvancedIncSubtensor, AdvancedIncSubtensor1,
              Join, Alloc, Reshape, Shape_i)


def _size_gaps(node):
    """Run-time sizes / slice bounds of ``node`` that are not ``int_expr`` expressions."""
    from pytensor.tensor.basic import AllocEmpty
    op = node.op
    if isinstance(op, (Alloc, AllocEmpty)):
        dims = node.inputs[1:] if isinstance(op, Alloc) else node.inputs
        if any(s is None and not int_expr_ok(d) for d, s in zip(dims, node.outputs[0].type.shape)):
            return {f"{type(op).__name__}[size from a computed value]"}
    if isinstance(op, (Subtensor, _st.IncSubtensor)):
        from pytensor.tensor.subtensor import indices_from_subtensor
        k = 1 if isinstance(op, Subtensor) else 2
        name = type(op).__name__
        for it in indices_from_subtensor(node.inputs[k:], op.idx_list):
            if isinstance(it, slice):
                if any(b is not None and not isinstance(b, (int, np.integer, Constant)) and not int_expr_ok(b)
                       for b in (it.start, it.stop)):
                    return {f"{name}[slice bound from a computed value]"}
                if it.step is not None and not isinstance(it.step, (int, np.integer, Constant)):
                    return {f"{name}[symbolic step]"}
            elif not isinstance(it, (int, np.integer, Constant)) and not int_expr_ok(it):
                return {f"{name}[symbolic index]"}
    return set()


def _scalar_ops_of(sop, acc):
    if isinstance(sop, (ps.Composite, ScalarLoop)):
        for nd in sop.fgraph.apply_nodes:
            _scalar_ops_of(nd.op, acc)
    else:
        acc.add(type(sop))


def missing_ops(fgraph, const_masks=True, inner=False):
    """Return (missing tensor op names, missing scalar op names) that Codegen cannot emit.

    Mirrors the dispatch in Codegen.node and the scalar table, without generating code, so a
    census can list every gap of a graph in one pass instead of stopping at the first error.
    Constant boolean masks are checked as the integer indices ``fusion_rewrites.prepare`` turns
    them into, unless ``const_masks`` is False. ``inner`` marks a Scan inner graph: its free
    inputs cannot size buffers.
    """
    global _INT_FREE
    known_scalar = set(_sop_table("1")) | set(_ext.scalar_table("1")) | {ps.Cast}
    miss_t, miss_s = set(), set()
    from . import fusion_rewrites
    # const_masks=False for graphs compiled without fusion_rewrites.prepare (Scan inner graphs)
    if const_masks and any(fusion_rewrites.has_const_mask(nd) or fusion_rewrites.has_constant_gather(nd)
                           for nd in fgraph.apply_nodes):
        fgraph = fgraph.clone()
        fusion_rewrites.fold_constant_gathers(fgraph)
        fusion_rewrites.const_mask_to_index(fgraph)
    if not inner:                                # after the clone: its inputs are new variables
        _INT_FREE = set(fgraph.inputs)
    for node in fgraph.apply_nodes:
        op = node.op
        if _scan.claims(node):
            t, sc = _scan.missing(node)
            miss_t |= t
            miss_s |= sc
            continue
        gaps = _size_gaps(node)
        if gaps:
            miss_t |= gaps
            continue
        if _ext.claims(node):
            continue
        if isinstance(op, _ifelse.IfElse):
            miss_t |= _ifelse.missing(node)
            continue
        if isinstance(op, _ifelse.BranchFence):
            continue
        if isinstance(op, CAReduce) and isinstance(op.scalar_op, ps.AND) and op.axis is not None \
                and len(op.axis) < node.inputs[0].type.ndim:
            miss_t.add("CAReduce[AND] over some axes")      # only full reductions are emitted
            continue
        if isinstance(op, Sum) or (isinstance(op, CAReduce) and isinstance(op.scalar_op, (ps.Add, ps.AND))):
            continue
        # a bool mask computed at run time selects a data-dependent number of elements: not
        # supported (constant masks were turned into integer indices above)
        if isinstance(op, (AdvancedSubtensor, AdvancedSubtensor1, AdvancedIncSubtensor, AdvancedIncSubtensor1)) \
                and any(getattr(i, "type", None) is not None and i.type.dtype == "bool"
                        for i in node.inputs[(2 if isinstance(op, (AdvancedIncSubtensor, AdvancedIncSubtensor1)) else 1):]):
            miss_t.add(f"{type(op).__name__}[data-dependent bool mask]")
            continue
        # the core gather / scatter handle a 1-D source with one 1-D index array; the extension
        # module (checked above) claims its own N-d subset
        if isinstance(op, (AdvancedSubtensor, AdvancedSubtensor1)) and not (
                len(node.inputs) == 2 and node.inputs[0].type.ndim == 1 and node.inputs[1].type.ndim == 1):
            miss_t.add("AdvancedSubtensor[N-d source or several index arrays]")
            continue
        if isinstance(op, (AdvancedIncSubtensor, AdvancedIncSubtensor1)) and not (
                len(node.inputs) == 3 and node.inputs[0].type.ndim == 1 and node.inputs[2].type.ndim == 1):
            miss_t.add("AdvancedIncSubtensor[N-d target or several index arrays]")
            continue
        if isinstance(op, CAReduce):
            miss_t.add(f"CAReduce[{type(op.scalar_op).__name__}]")
            continue
        if not isinstance(op, _TENSOR_OK):
            miss_t.add(type(op).__name__)
            continue
        if isinstance(op, Reshape) and reshape_target(node) is None and not reshape_runtime_ok(node):
            miss_t.add("Reshape[shape from a computed value]")
            continue
        if isinstance(op, MakeVector) and node.outputs[0].type.dtype not in ("bool", "float64") \
                and not _shape_vector_only(fgraph, node.outputs[0]):
            miss_t.add(f"MakeVector[{node.outputs[0].type.dtype}]")
            continue
        if isinstance(op, Elemwise) and all(o.type.ndim == 0 and o.type.dtype in ("int64", "bool")
                                            for o in node.outputs) and all(int_expr_ok(o) for o in node.outputs):
            continue    # integer sizes / shape predicates, evaluated as Int expressions
        if isinstance(op, Elemwise):
            acc = set()
            _scalar_ops_of(op.scalar_op, acc)
            miss_s |= {t.__name__ for t in acc - known_scalar}
            bad = ive_order_problem(node)
            if bad:
                miss_s.add(bad)
    return sorted(miss_t), sorted(miss_s)


from . import ndcodegen_ext as _ext  # noqa: E402  (extension ops; imported last, it uses this module)
from . import ndcodegen_ifelse as _ifelse  # noqa: E402  (IfElse: lazy if / else blocks)
from . import ndcodegen_scan as _scan  # noqa: E402  (Scan / Split / CAReduce[OR])
