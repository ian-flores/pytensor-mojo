"""IfElse (lazy conditional) for the Mojo code generator.

``pytensor.ifelse.ifelse(c, then, else)`` is an ``IfElse`` node whose inputs are
``[c, *then_values, *else_values]``. Its branches are ordinary subgraphs of the same
FunctionGraph, so laziness is a scheduling question: a node may only be emitted inside the
Mojo ``if`` block of the branch that needs it.

Regions
-------
Each apply node gets a *region*: a tuple of ``(ifelse_node, branch)`` guards (branch 0 is
"then", 1 is "else"), outermost first. A node used by a graph output, or by any op other than
an IfElse branch input, inherits its client's region; a node used as branch ``b`` input of an
IfElse ``n`` gets ``region(n) + ((n, b),)``. With several clients the node takes the longest
common prefix of what they need, so work shared by both branches (or used outside them) is
computed before the ``if``, and work needed by only one branch is emitted inside it. Nested
conditionals follow from the same rule.

Emission
--------
``emit_nodes`` walks a topological order and emits only the nodes of the current region; when
it reaches an IfElse it emits::

    var r = <zero>                  # 0-d outputs, declared before the if
    var w = arena.unsafe_offset(..) # tensor outputs: one buffer, shaped like the then-value
    if <cond>:
        <then region>
        r = <then value>; copy then value -> w
    else:
        <else region>
        r = <else value>; copy else value -> w

Every node of a branch region comes before its IfElse in topological order and its region-()
dependencies before that, so all of them are in scope. Values bound inside a branch (a Mojo
block scope) are dropped from ``Codegen.vals`` when the branch closes. ``Codegen.plan`` uses
``regions`` so fused loops never absorb a consumer from a different region.

Supported: scalar condition of any dtype (nonzero is true, as in PyTensor), any number of
outputs, float64 and bool 0-d outputs, float64 tensor outputs. A tensor output whose else-value
has a different runtime shape than its then-value sets status 1.

Fences
------
PyTensor's elemwise fusion (``FusionOptimizer``, optdb position 49, re-run by
``fusion_rewrites.prepare``) would merge a branch-only Elemwise with a shared one into a single
multi-output Composite, which then runs before the ``if``. It also merges siblings that only share an input. ``fence_branches``
(registered in optdb at position 48.95 under the tag ``mojo_ifelse_fence``, which ``MOJO_ND``
includes) routes every non-constant input of a branch-region Elemwise that comes from outside
its region through a ``BranchFence`` identity, so fusion stays within one region. Codegen treats the fence as an alias of its input.
"""
from __future__ import annotations

import itertools
from typing import ClassVar

from pytensor.graph.basic import Apply, Constant
from pytensor.graph.fg import Output
from pytensor.graph.op import Op
from pytensor.graph.rewriting.basic import GraphRewriter
from pytensor.tensor.elemwise import Elemwise

try:   # PyTensor 3
    from pytensor.conditional.op import IfElse
except ImportError:  # pragma: no cover  (PyTensor 2)
    from pytensor.ifelse import IfElse

__all__ = [
    "TENSOR_NOTES",
    "BranchFence",
    "IfElse",
    "emit_nodes",
    "fence_branches",
    "missing",
    "regions",
    "register",
]
FENCE_TAG = "mojo_ifelse_fence"

TENSOR_NOTES = {
    "IfElse": "lazy: each branch's exclusive subgraph is emitted inside a Mojo `if`/`else` "
              "(scalar condition, float64/bool 0-d and float64 tensor outputs; `ndcodegen_ifelse`)",
    "BranchFence": "identity (alias) that keeps elemwise fusion from merging work across an IfElse "
                   "branch boundary (`ndcodegen_ifelse`)",
}


class BranchFence(Op):
    """Identity view that elemwise fusion cannot see through (inserted by ``fence_branches``).

    ``region`` is a number unique to the branch region the fence feeds, so the merge pass
    (optdb position 49) cannot merge the fences of two branches back into one value.
    """

    __props__ = ("region",)
    view_map: ClassVar[dict] = {0: [0]}

    def __init__(self, region=0):
        self.region = region

    def make_node(self, x):
        return Apply(self, [x], [x.type()])

    def perform(self, node, inputs, outputs):
        outputs[0][0] = inputs[0]

    def infer_shape(self, node, shapes):
        return [shapes[0]]

    def pullback(self, inputs, outputs, grads):
        return grads

    def __str__(self):
        return f"BranchFence{{{self.region}}}"


_region_ids = itertools.count(1)


class _FenceBranches(GraphRewriter):
    """Fence every non-constant input of a branch-region Elemwise that comes from outside the region.

    Fusion merges Elemwise nodes along edges and also siblings that share an input (e.g.
    ``exp(x)`` used by both branches and ``x ** 2`` used by one), so graph inputs are fenced too.
    One fence per (value, region), so nodes of the same branch still fuse with each other.
    """

    def apply(self, fgraph):
        if not any(isinstance(n.op, IfElse) for n in fgraph.apply_nodes):
            return
        reg = regions(fgraph)
        made, rid = {}, {}
        for node in fgraph.toposort():
            if not isinstance(node.op, Elemwise):
                continue
            if not reg[node]:
                continue
            for i, x in enumerate(node.inputs):
                if isinstance(x, Constant) or (x.owner is not None and reg[x.owner] == reg[node]):
                    continue
                key = (x, reg[node])
                if key not in made:
                    if reg[node] not in rid:
                        rid[reg[node]] = next(_region_ids)
                    made[key] = BranchFence(rid[reg[node]])(x)
                fgraph.change_node_input(node, i, made[key], reason="fence_branches")


fence_branches = _FenceBranches()


def register():
    """Register ``fence_branches`` in optdb (idempotent); MOJO_ND includes ``FENCE_TAG``."""
    from pytensor.compile import optdb
    if "fence_ifelse_branches" not in optdb.__db__:
        optdb.register("fence_ifelse_branches", fence_branches, FENCE_TAG, position=48.95)


def _nd():
    from . import ndcodegen
    return ndcodegen


def _lcp(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return a[:n]


def regions(fg):
    """Map every apply node of ``fg`` to its region (tuple of ``(IfElse node, branch)``)."""
    reg = {}
    for node in reversed(fg.toposort()):
        r = None
        for out in node.outputs:
            for c, i in fg.clients[out]:
                if isinstance(c.op, Output):
                    ru = ()
                elif isinstance(c.op, IfElse) and i > 0:
                    ru = reg[c] + ((c, 0 if i <= c.op.n_outs else 1),)
                else:
                    ru = reg[c]
                r = ru if r is None else _lcp(r, ru)
                if not r:
                    break
            if r == ():
                break
        reg[node] = r if r is not None else ()
    return reg


def missing(node):
    """Names of the unsupported parts of an IfElse node (empty when supported)."""
    r = set()
    for o in node.outputs:
        if o.type.ndim == 0:
            if o.type.dtype not in ("float64", "bool"):
                r.add(f"IfElse[{o.type.dtype} output]")
        elif o.type.dtype != "float64":
            r.add(f"IfElse[{o.type.dtype} tensor output]")
    return r


def emit_nodes(cg, fg, order):
    """Emit ``order`` (a topological order of ``fg``), placing IfElse branch work inside ``if``s."""
    reg = cg.regions_of(fg)
    groups = {}
    for n in order:
        groups.setdefault(reg.get(n, ()), []).append(n)
    _emit_region(cg, groups, ())


def _emit_region(cg, groups, key):
    for n in groups.get(key, []):
        if n in cg.skip or n in cg.done:
            continue
        if isinstance(n.op, IfElse):
            _emit_ifelse(cg, n, groups, key)
        elif isinstance(n.op, BranchFence):
            cg.ensure(n.inputs[0])
            cg.vals[n.outputs[0]] = cg.vals[n.inputs[0]]
        else:
            cg.node(n)


# bool results are SIMD[DType.bool, 1] (not Bool) so later ops can call .select on them
_MT = {"float64": "Float64", "bool": "SIMD[DType.bool, 1]"}
_ZERO = {"float64": "Float64(0)", "bool": "SIMD[DType.bool, 1](False)"}


def _emit_ifelse(cg, node, groups, key):
    nd = _nd()
    bad = missing(node)
    if bad:
        raise NotImplementedError("MojoND: unsupported op " + ", ".join(sorted(bad)))
    cond = node.inputs[0]
    cg.ensure(cond)
    cv = cg.vals[cond]
    if isinstance(cv, nd.RowGather):
        cv = cg.vals[cond] = cg.materialize_rows(cv)
    ce = cg.scalar_of(cv)
    ce = f"Bool({ce})" if cond.type.dtype == "bool" else f"Bool(({ce}) != 0)"
    n_outs = node.op.n_outs
    cg.emit(f"# ifelse '{node.op.name or ''}': {n_outs} output(s)")
    res = []
    for o in node.outputs:
        if o.type.ndim == 0:
            r = cg.fresh("r")
            cg.emit(f"var {r}: {_MT[o.type.dtype]} = {_ZERO[o.type.dtype]}")
            res.append(nd.Scal(r, o.type.dtype))
        else:
            res.append(None)
    decl_at = len(cg.lines)        # tensor output buffers are declared here, before the if
    for b in (0, 1):
        cg.emit(f"if {ce}:" if b == 0 else "else:")
        saved = dict(cg.vals)
        cg.ind += 1
        n0 = len(cg.lines)
        _emit_region(cg, groups, key + ((node, b),))
        for k, o in enumerate(node.outputs):
            v = node.inputs[1 + k + b * n_outs]
            cg.ensure(v)
            val = cg.vals[v]
            if isinstance(val, nd.RowGather):
                val = cg.vals[v] = cg.materialize_rows(val)
            if o.type.ndim == 0:
                cg.emit(f"{res[k].expr} = {_MT[o.type.dtype]}({cg.scalar_of(val)})")
                continue
            shape = cg.shape_of(v)
            if len(shape) != o.type.ndim:     # a 0-d-like value broadcast to the output rank
                shape = ["1"] * o.type.ndim
            shape = [str(s) if s is not None else e for s, e in zip(o.type.shape, shape)]
            if res[k] is None:
                # the buffer must outlive the if: move its arena line before the if
                at = len(cg.lines)
                ptr = cg.alloc("float64", shape)
                line = cg.lines.pop(at)
                cg.lines.insert(decl_at, "    " * (cg.ind - 1) + line.strip())
                decl_at += 1
                res[k] = nd.Buf(ptr, "float64", shape, cg.c_strides(shape))
                cg.copy_into(res[k], val, shape)
                continue
            dst = res[k]
            diff = [f"({a}) != ({e})" for a, e in zip(dst.shape, shape) if a != e]
            if diff:
                cg.emit(f"if {' or '.join(diff)}:")
                cg.emit("    status = Int32(1)")
                cg.emit("else:")
                cg.ind += 1
                cg.copy_into(dst, val, list(dst.shape))
                cg.ind -= 1
            else:
                cg.copy_into(dst, val, list(dst.shape))
        if len(cg.lines) == n0:
            cg.emit("pass")
        cg.ind -= 1
        cg.vals.clear()
        cg.vals.update(saved)
    for o, r in zip(node.outputs, res):
        cg.vals[o] = r
