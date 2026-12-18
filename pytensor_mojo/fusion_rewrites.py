"""Graph rewrites applied to the optimized FunctionGraph before Mojo code generation (Phase 8).

PyTensor's ``local_dimshuffle_lift`` pushes DimShuffles toward the inputs, so an elementwise
expression that ends in a broadcast against a column often comes out as a 2-D Elemwise on
``(n, 1)`` operands::

    Dot(X.T, true_div(ExpandDims{axis=1}(r), ExpandDims{axes=(0, 1)}(sigma2)))

ndcodegen fuses 1-D loops over the data axis, so these 2-D nodes fell back to scalar Dot loops.
``sink_broadcast_dims`` moves inserted size-1 dims to the outputs instead::

    Elemwise(x1, ..., xk)  with every input of extent 1 on axes D
    ->  ExpandDims_D(Elemwise(squeeze_D(x1), ..., squeeze_D(xk)))

which is exact (broadcasting over extent-1 axes is the identity). ``lift_reshape`` (Phase 12)
does the same for Reshape, which otherwise ends a fused loop::

    Reshape_S(Elemwise(x1, ..., xk))  ->  Elemwise(Reshape_S(x1), ..., Reshape_S(xk))

when every input has the Elemwise's full static shape (or is extent 1 everywhere, a scalar
broadcast) and the Elemwise output has no other client. The reshapes end up on graph inputs
and constants, where codegen makes them zero-copy views. ``flatten_const_index`` (Phase 14)
turns advanced indexing that integer-indexes every dim with constant arrays, e.g.
``x[idx, k]`` or ``P[r, c]``, into a 1-D gather / scatter-add on ``x.reshape(-1)`` with a
precomputed flat index, which the planner fuses like any 1-D gather. Afterwards PyTensor's merge
and elemwise-fusion passes are re-run, so the now 1-D nodes join the loop that produced their
inputs, and the existing fused row-dot / column-dot / reduction planning applies.

``const_mask_to_index`` (issue #24) runs first: a constant boolean mask index, e.g.
``x[~np.isnan(data)]`` with ``data`` a NumPy array, becomes the integer index arrays of
``np.nonzero(mask)`` (exactly NumPy's meaning of a bool index), so the output shape is static
and the integer gather / scatter paths (including ``flatten_const_index``) take over. A mask
computed from model variables has a data-dependent size and is left alone (unsupported).
"""
from __future__ import annotations

import numpy as np
from pytensor.graph.basic import Constant
from pytensor.graph.fg import FunctionGraph
from pytensor.graph.rewriting.basic import MergeOptimizer
from pytensor.graph.traversal import graph_inputs
from pytensor.tensor.blockwise import Blockwise
from pytensor.tensor.elemwise import DimShuffle, Elemwise
from pytensor.tensor.rewriting.basic import topo_unconditional_constant_folding
from pytensor.tensor.rewriting.elemwise import FusionOptimizer
from pytensor.tensor.shape import Reshape
from pytensor.tensor.subtensor import (
    AdvancedIncSubtensor,
    AdvancedSubtensor,
    advanced_inc_subtensor,
    advanced_set_subtensor,
    indices_from_subtensor,
)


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


def _liftable(fgraph, node):
    """The Elemwise under Reshape ``node`` if the reshape can move to its inputs, else None."""
    x, o = node.inputs[0], node.outputs[0]
    e = x.owner
    if e is None or not isinstance(e.op, Elemwise) or len(e.outputs) != 1:
        return None
    if any(d is None for d in x.type.shape) or any(d is None for d in o.type.shape):
        return None
    if len(fgraph.clients[x]) != 1:
        return None                     # other consumers would need the unreshaped value too
    for inp in e.inputs:
        if inp.type.shape != x.type.shape and not all(d == 1 for d in inp.type.shape):
            return None                 # partial broadcast: the reshape does not commute
    return e


def lift_reshape(fgraph) -> int:
    """Move static Reshapes above single-client Elemwise nodes. Returns #rewrites."""
    n = 0
    changed = True
    while changed:
        changed = False
        for node in fgraph.toposort():
            if not isinstance(node.op, Reshape) or node not in fgraph.apply_nodes:
                continue
            e = _liftable(fgraph, node)
            if e is None:
                continue
            o = node.outputs[0]
            shape = tuple(int(d) for d in o.type.shape)
            ins = []
            for inp in e.inputs:
                if inp.type.shape == e.outputs[0].type.shape:
                    ins.append(inp.reshape(shape))
                else:                    # extent 1 everywhere: same element, new rank
                    ins.append(_squeeze(inp, tuple(range(inp.type.ndim))).dimshuffle(["x"] * len(shape))
                               if inp.type.ndim else inp)
            new = e.op.make_node(*ins).outputs[0]
            if new.type != o.type:
                new = o.type.filter_variable(new)
            fgraph.replace_all([(o, new)], reason="lift_reshape")
            n += 1
            changed = True
            break
    return n


def _const_flat_index(node, inc):
    """Flat int64 index for ``x[i1, ..., in]`` (every dim indexed by an integer constant), else None."""
    x = node.inputs[0]
    rest = node.inputs[2:] if inc else node.inputs[1:]
    il = getattr(node.op, "idx_list", None)
    idx = indices_from_subtensor(rest, il) if il is not None else list(rest)
    if len(idx) != x.type.ndim or x.type.ndim < 2 or any(d is None for d in x.type.shape):
        return None
    arrs = []
    for it, n in zip(idx, x.type.shape):
        if isinstance(it, slice) or not isinstance(it, Constant) or not it.type.dtype.startswith(("int", "uint")):
            return None
        a = np.asarray(it.data).astype(np.int64)
        if a.size and (a.min() < -n or a.max() >= n):
            return None                  # out of range: leave it to the runtime error path
        arrs.append(np.where(a < 0, a + n, a))
    try:
        B = np.broadcast_shapes(*[a.shape for a in arrs])
    except ValueError:
        return None
    flat = np.ravel_multi_index(tuple(np.broadcast_to(a, B) for a in arrs), x.type.shape)
    return B, np.ascontiguousarray(flat.ravel(), dtype=np.int64)


def flatten_const_index(fgraph) -> int:
    """Rewrite constant multi-array advanced indexing to 1-D gathers / scatter-adds. Returns #rewrites."""
    n = 0
    for node in list(fgraph.toposort()):
        op = node.op
        inc = isinstance(op, AdvancedIncSubtensor)
        if not (inc or isinstance(op, AdvancedSubtensor)) or node not in fgraph.apply_nodes:
            continue
        x, o = node.inputs[0], node.outputs[0]
        if x.type.dtype != "float64" or o.type.dtype != "float64":
            continue
        r = _const_flat_index(node, inc)
        if r is None:
            continue
        B, flat = r
        xf = x.reshape((-1,))
        if inc:
            v = node.inputs[1]
            if tuple(v.type.shape) != tuple(B):
                v = _bcast(v, B)
            vf = v.reshape((-1,))
            f = advanced_set_subtensor if op.set_instead_of_inc else advanced_inc_subtensor
            new = f(xf, vf, flat).reshape(x.type.shape)
        else:
            new = xf[flat].reshape(B) if len(B) != 1 else xf[flat]
        if new.type != o.type:
            new = o.type.filter_variable(new)
        fgraph.replace_all([(o, new)], reason="flatten_const_index")
        n += 1
    return n


def _is_const_mask(v):
    return isinstance(v, Constant) and getattr(v.type, "dtype", None) == "bool" and v.type.ndim >= 1


def _adv_index_entries(node, inc):
    rest = node.inputs[2:] if inc else node.inputs[1:]
    il = getattr(node.op, "idx_list", None)
    return indices_from_subtensor(rest, il) if il is not None else list(rest)


def has_const_mask(node) -> bool:
    """Whether advanced-indexing ``node`` has at least one constant boolean mask index."""
    op = node.op
    inc = isinstance(op, AdvancedIncSubtensor)
    if not (inc or isinstance(op, AdvancedSubtensor)):
        return False
    return any(_is_const_mask(v) for v in (node.inputs[2:] if inc else node.inputs[1:]))


def const_mask_to_index(fgraph) -> int:
    """Rewrite constant boolean-mask indices to ``np.nonzero`` integer arrays. Returns #rewrites."""
    import pytensor.tensor as pt
    n = 0
    for node in list(fgraph.toposort()):
        if node not in fgraph.apply_nodes or not has_const_mask(node):
            continue
        op = node.op
        inc = isinstance(op, AdvancedIncSubtensor)
        x, o = node.inputs[0], node.outputs[0]
        idx = []
        for it in _adv_index_entries(node, inc):
            if not isinstance(it, slice) and _is_const_mask(it):
                idx.extend(pt.constant(np.ascontiguousarray(a, dtype=np.int64))
                           for a in np.nonzero(np.asarray(it.data)))
            else:
                idx.append(it)
        view = x[tuple(idx)]
        if inc:
            f = pt.set_subtensor if op.set_instead_of_inc else pt.inc_subtensor
            new = f(view, node.inputs[1])
        else:
            new = view
        if new.type != o.type:
            new = o.type.filter_variable(new)
        fgraph.replace_all([(o, new)], reason="const_mask_to_index")
        n += 1
    return n


def _bcast(v, B):
    import pytensor.tensor as pt
    return pt.broadcast_to(v, B)


def has_constant_gather(node):
    return (isinstance(node.op, Blockwise) and isinstance(node.op.core_op, AdvancedSubtensor)
            and all(isinstance(v, Constant) for v in graph_inputs(node.inputs)))


def fold_constant_gathers(fgraph):
    """Fold batched constant categorical probabilities left by graph vectorization.

    pymc-extras enumerates a vector Categorical with a Blockwise gather whose
    indices are broadcast constants. The ordinary optimizer preserves Alloc
    views instead of materializing them. Fold only when all leaves are fixed.
    """
    for node in list(fgraph.apply_nodes):
        if node not in fgraph.apply_nodes or not has_constant_gather(node):
            continue
        (out,) = node.outputs
        tmp = FunctionGraph(outputs=[out], clone=True)
        topo_unconditional_constant_folding.apply(tmp)
        if isinstance(tmp.outputs[0], Constant):
            fgraph.replace(out, tmp.outputs[0], reason="fold_constant_gathers")


def prepare(fgraph):
    """Clone ``fgraph`` and apply the pre-codegen rewrites; returns the new graph."""
    fg = fgraph.clone()
    fold_constant_gathers(fg)
    if const_mask_to_index(fg) + sink_broadcast_dims(fg) + flatten_const_index(fg) + lift_reshape(fg):
        MergeOptimizer().rewrite(fg)
        FusionOptimizer().rewrite(fg)
        MergeOptimizer().rewrite(fg)
    return fg
