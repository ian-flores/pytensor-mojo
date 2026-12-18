"""Compile the two conditional densities for finite discrete Gibbs updates.

The ordinary logp/gradient ABI sees only the continuous coordinates. A private
int64 prefix of each chain's packed data stores the discrete values and bounds.
One extra entry point scores the complete support of one coordinate. There is
one scoring graph per discrete tensor, restricted to its dependent logp terms.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytensor
import pytensor.tensor as pt
from pytensor.compile.mode import Mode
from pytensor.graph.replace import graph_replace
from pytensor.graph.rewriting.utils import rewrite_graph
from pytensor.graph.traversal import ancestors
from pytensor.tensor.random.basic import (
    BernoulliRV,
    BetaBinomialRV,
    BinomialRV,
    CategoricalRV,
    HyperGeometricRV,
)

from . import fusion_rewrites
from . import ndcodegen as nd
from .ndlinker import QUERY, _Capture, value_shapes


def _bound(expr, rv):
    """Only a fixed bound, never a random draw from a symbolic parameter."""
    from pymc.exceptions import NotConstantValueError
    from pymc.pytensorf import constant_fold
    try:
        (val,) = constant_fold([expr])
        return int(np.asarray(val).item())
    except (ValueError, TypeError, NotConstantValueError) as exc:
        raise NotImplementedError(f"{rv.name} needs fixed scalar support bounds") from exc


def _support(rv):
    from pymc.distributions.discrete import DiscreteUniformRV

    op = rv.owner.op
    args = rv.owner.inputs
    if isinstance(op, BernoulliRV):
        return 0, 2
    if isinstance(op, CategoricalRV):
        return 0, _bound(args[-1].shape[-1], rv)
    if isinstance(op, DiscreteUniformRV):
        lo, hi = (_bound(a, rv) for a in args[-2:])
        return lo, hi - lo + 1
    if isinstance(op, BinomialRV):
        return 0, _bound(args[-2], rv) + 1
    if isinstance(op, BetaBinomialRV):
        return 0, _bound(args[-3], rv) + 1
    if isinstance(op, HyperGeometricRV):
        good, bad, n = (_bound(a, rv) for a in args[-3:])
        lo = max(0, n - bad)
        return lo, min(good, n) - lo + 1
    raise NotImplementedError(
        f"no finite Gibbs support for {rv.name} ({op}); use a supported finite distribution "
        "with fixed support or use pm.sample")


@dataclass
class MixedLayout:
    continuous: np.ndarray
    discrete: np.ndarray
    bounds: list[tuple[int, int]]

    def set_start(self, data, point):
        """Set the chain's discrete start and return the NUTS start vector."""
        n = self.discrete.size
        z = point[self.discrete]
        lo, size = data.view(np.int64)[1+n:1+3*n].reshape(2, n)
        if not np.all((z >= lo) & (z < lo + size) & (z == np.floor(z))):
            raise ValueError("initial discrete values are outside their finite support")
        data.view(np.int64)[1:1+n] = z
        return point[self.continuous]

    def restore(self, raw):
        """Return mixed draws in the model's original value_vars order."""
        indices = np.concatenate((self.continuous, self.discrete)).argsort()
        for chain in raw["chains"]:
            draws = np.asarray(chain["draws"]).reshape(chain["n_draws"], raw["dim"])
            chain["draws"] = draws[:, indices].ravel().tolist()


def _graph(inputs, outputs, name, offset, shapes, consts):
    _Capture.sink.clear()
    pytensor.function(inputs, outputs, mode=Mode(_Capture(), QUERY), on_unused_input="ignore")
    cg = nd.Codegen(fusion_rewrites.prepare(_Capture.sink.pop()), name, nd.W)
    body = cg.generate()
    if cg.dyn_out:
        raise NotImplementedError("Gibbs kernels need fixed output shapes")
    n = len(inputs)
    tab = ["x"] + [f"data.unsafe_offset({i})" for i in offset]
    for c in cg.consts:
        tab.append(f"header.unsafe_offset(Int(hdr[unsafe_offset={1 + len(consts)}]))")
        consts.append((c, cg.const_order.get(c, "C"), cg.const_dtype[c]))
    tab.append("lp")
    if len(outputs) == 2:
        tab.append("grad")
    assert len(tab) == n + len(cg.consts) + len(outputs)
    tab_code = "\n".join(f"    tab[unsafe_offset={i}] = Int64(Int({a}))" for i, a in enumerate(tab))
    dims = [int(d) for s in shapes for d in s]
    shape_code = "\n".join(f"    shp[unsafe_offset={i}] = {d}" for i, d in enumerate(dims))
    return f"""
def _run_{name}(tab: Pointer[Int64, MutAnyOrigin], shp: Pointer[Int64, MutAnyOrigin]) -> Int32:
{body}

def _call_{name}(
    data: Pointer[Float64, MutAnyOrigin],
    x: Pointer[Float64, MutAnyOrigin],
    grad: Pointer[Float64, MutAnyOrigin],
    lp: Pointer[Float64, MutAnyOrigin],
) -> Int32:
    var tab_s = Array[Int64, {len(tab)}](fill=0)
    var shp_s = Array[Int64, {len(dims)}](fill=0)
    var tab = tab_s.unsafe_ptr()
    var shp = shp_s.unsafe_ptr()
    var header = data.unsafe_offset(1 + 3 * Int(data.unsafe_bitcast[Int64]()[unsafe_offset=0]))
    var hdr = header.unsafe_bitcast[Int64]()
{tab_code}
{shape_code}
    return _run_{name}(
        Pointer[Int64, MutAnyOrigin](unsafe_from_address=Int(tab)),
        Pointer[Int64, MutAnyOrigin](unsafe_from_address=Int(shp)),
    )
"""


def compile_mixed(model, name):
    """Compile a frozen PyMC model to a NUTS kernel and Gibbs scoring kernels."""
    continuous, discrete, z_shapes, supports = [], [], [], []
    ci, zi, start = [], [], 0
    for v, shape in zip(model.value_vars, value_shapes(model)):
        size = int(np.prod(shape))
        if v.dtype == "int64":
            lo, count = _support(model.values_to_rvs[v])
            if size == 0 or count < 1 or max(abs(lo), abs(lo + count - 1)) >= 2**53:
                raise ValueError(f"{v.name} needs a nonempty support of exactly representable integers")
            supports.append((lo, count))
            discrete.append(v)
            z_shapes.append(shape)
            zi.extend(range(start, start + size))
        elif v.dtype == "float64":
            continuous.append((v, shape, size))
            ci.extend(range(start, start + size))
        else:
            raise NotImplementedError(f"Gibbs: {v.name} has unsupported dtype {v.dtype}")
        start += size
    dim, nz = len(ci), len(zi)
    if not dim or not nz:
        raise NotImplementedError("Gibbs sampling requires both continuous and finite discrete variables")
    q = pt.dvector("q", shape=(dim,))
    replacements = {}
    i = 0
    for v, shape, size in continuous:
        replacements[v] = q[i:i + size].reshape(shape) if shape else q[i]
        i += size
    terms = model.logp(sum=False)
    lp = sum(t.sum() for t in terms)
    cost = rewrite_graph(lp, include=("canonicalize", "stabilize"))
    grad = pt.concatenate([g.ravel() for g in pt.grad(cost, list(replacements))])
    sizes = [int(np.prod(s)) for s in z_shapes]
    offsets = np.cumsum([1, *sizes[:-1]])
    consts = []

    def graph(outputs, suffix):
        return _graph([q, *discrete], graph_replace(outputs, replacements, strict=False),
                      name + suffix, offsets, [(dim,), *z_shapes], consts)

    src = nd.HEADER.replace("{W}", str(nd.W)) + nd.mm.prelude()
    src += graph([lp, grad], "")
    dependencies = [set(ancestors([t])) for t in terms]
    branches = []
    for i, (v, off, size) in enumerate(zip(discrete, offsets, sizes)):
        factors = [t.sum() for t, deps in zip(terms, dependencies) if v in deps]
        src += graph([sum(factors, pt.constant(0.0, dtype="float64"))], f"_z{i}")
        branches.append(f"""        {"if" if i == 0 else "elif"} slot < {off - 1 + size}:
            rc = _call_{name}_z{i}(data, x, x, scores.unsafe_offset(k))""")
    dispatch = "\n".join(branches)
    packed = nd.pack_data(consts)
    # Cross-check the file layout with compiled dimensions before the Rust
    # driver allocates scores or passes the buffer to a generated kernel.
    checks = []
    for (lo, count), off, size in zip(supports, offsets, sizes):
        checks.append(f"""    for j in range({off}, {off + size}):
        if d[unsafe_offset={nz} + j] != {lo} or d[unsafe_offset={2*nz} + j] != {count}:
            return Int32(1)""")
    for i, value in enumerate(packed.view(np.int64)[:1 + len(consts)]):
        checks.append(f"""    if d[unsafe_offset={1 + 3*nz + i}] != {value}:
        return Int32(1)""")
    validate = "\n".join(checks)
    src += f"""
@export
def {name}_gibbs_check(data: Pointer[Float64, MutAnyOrigin], length: Int) abi("C") -> Int32:
    if length != {1 + 3*nz + packed.size}:
        return Int32(1)
    var d = data.unsafe_bitcast[Int64]()
    if d[unsafe_offset=0] != {nz}:
        return Int32(1)
{validate}
    return Int32(0)


@export
def {name}_dim(data: Pointer[Float64, MutAnyOrigin]) abi("C") -> Int32:
    return Int32({dim})


@export
def {name}_logp_grad(
    data: Pointer[Float64, MutAnyOrigin],
    x: Pointer[Float64, MutAnyOrigin],
    grad: Pointer[Float64, MutAnyOrigin],
    lp: Pointer[Float64, MutAnyOrigin],
) abi("C") -> Int32:
    var rc = _call_{name}(data, x, grad, lp)
    if rc == 0 and not (abs(lp[unsafe_offset=0]) < POS_INF):
        return Int32(1)
    return rc


@export
def {name}_gibbs(
    data: Pointer[Float64, MutAnyOrigin],
    x: Pointer[Float64, MutAnyOrigin],
    slot: Int,
    scores: Pointer[Float64, MutAnyOrigin],
) abi("C") -> Int32:
    var d = data.unsafe_bitcast[Int64]()
    if slot < 0 or slot >= {nz} or d[unsafe_offset=0] != {nz}:
        return Int32(1)
    var old = d[unsafe_offset=1 + slot]
    for k in range(Int(d[unsafe_offset={1 + 2*nz} + slot])):
        d[unsafe_offset=1 + slot] = d[unsafe_offset={1 + nz} + slot] + Int64(k)
        var rc = Int32(1)
{dispatch}
        if rc != 0:
            scores[unsafe_offset=k] = -POS_INF
    d[unsafe_offset=1 + slot] = old
    return Int32(0)
"""
    so, _ = nd._compile_source(name, src)
    bounds = np.repeat(supports, sizes, axis=0).T
    header = np.r_[nz, np.zeros(nz, dtype=np.int64), bounds.ravel()]
    data = np.concatenate((header.view(np.float64), packed))
    layout = MixedLayout(np.array(ci), np.array(zi), supports)
    return so, data, dim, layout
