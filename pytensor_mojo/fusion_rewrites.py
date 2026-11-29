"""Graph rewrites applied to the optimized FunctionGraph before Mojo code generation (Phase 8).

PyTensor's ``local_dimshuffle_lift`` pushes DimShuffles toward the inputs, so an elementwise
expression that ends in a broadcast against a column often comes out as a 2-D Elemwise on
``(n, 1)`` operands::

    Dot(X.T, true_div(ExpandDims{axis=1}(r), ExpandDims{axes=(0, 1)}(sigma2)))

ndcodegen fuses 1-D loops over the data axis, so these 2-D nodes fell back to scalar Dot loops.
``sink_broadcast_dims`` moves inserted size-1 dims to the outputs instead::

    Elemwise(x1, ..., xk)  with every input of extent 1 on axes D
    ->  ExpandDims_D(Elemwise(squeeze_D(x1), ..., squeeze_D(xk)))

which is exact (broadcasting over extent-1 axes is the identity). Afterwards PyTensor's merge
and elemwise-fusion passes are re-run, so the now 1-D nodes join the loop that produced their
inputs, and the existing fused row-dot / column-dot / reduction planning applies.
"""
from __future__ import annotations

from pytensor.graph.rewriting.basic import MergeOptimizer
from pytensor.tensor.elemwise import DimShuffle, Elemwise
from pytensor.tensor.rewriting.elemwise import FusionOptimizer


def _squeeze(x, axes):
    """Drop extent-1 ``axes`` of ``x``, collapsing a DimShuffle that only inserted them."""
    keep = [i for i in range(x.type.ndim) if i not in axes]
    o = x.owner
    if o is not None and isinstance(o.op, DimShuffle):
        order = o.op.new_order
        new = [order[i] for i in keep]
        if all(order[i] == "x" for i in axes):
            if list(new) == list(range(o.inputs[0].type.ndim)):
                return o.inputs[0]                      # the DimShuffle only added these axes
            return o.inputs[0].dimshuffle(new)
    return x.dimshuffle(keep)


def _sinkable_axes(node):
    out = node.outputs[0]
    if out.type.ndim < 1:
        return ()
    axes = tuple(d for d in range(out.type.ndim)
                 if all(inp.type.shape[d] == 1 for inp in node.inputs))
    return axes


def sink_broadcast_dims(fgraph) -> int:
    """Rewrite Elemwise nodes whose inputs are all extent-1 on some axes. Returns #rewrites."""
    n = 0
    changed = True
    while changed:
        changed = False
        for node in fgraph.toposort():
            if not isinstance(node.op, Elemwise) or node not in fgraph.apply_nodes:
                continue
            axes = _sinkable_axes(node)
            if not axes:
                continue
            ins = [_squeeze(x, axes) for x in node.inputs]
            new_outs = node.op.make_node(*ins).outputs
            nd = node.outputs[0].type.ndim
            order, j = [], 0
            for d in range(nd):
                if d in axes:
                    order.append("x")
                else:
                    order.append(j)
                    j += 1
            repl = []
            for old, new in zip(node.outputs, new_outs):
                expanded = new.dimshuffle(order)
                if expanded.type != old.type:            # keep static shapes / dtype identical
                    expanded = old.type.filter_variable(expanded)
                repl.append((old, expanded))
            fgraph.replace_all(repl, reason="sink_broadcast_dims")
            n += 1
            changed = True
            break
    return n


def prepare(fgraph):
    """Clone ``fgraph`` and apply the pre-codegen rewrites; returns the new graph."""
    fg = fgraph.clone()
    if sink_broadcast_dims(fg):
        MergeOptimizer().rewrite(fg)
        FusionOptimizer().rewrite(fg)
        MergeOptimizer().rewrite(fg)
    return fg
