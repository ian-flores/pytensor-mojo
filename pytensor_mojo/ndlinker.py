"""MojoNDLinker (pytensor.function backend) and PyMC model -> sampler C-ABI library."""
from __future__ import annotations

import ctypes
import hashlib
from typing import ClassVar

import numpy as np
import pytensor
import pytensor.tensor as pt
from pytensor.compile.mode import Mode
from pytensor.graph.replace import graph_replace
from pytensor.graph.rewriting.db import RewriteDatabaseQuery
from pytensor.link.basic import JITLinker

from .ndcodegen import build_library, const_array, pack_data
from .ndcodegen_ifelse import FENCE_TAG
from .ndcodegen_ifelse import register as _register_ifelse_fence

_register_ifelse_fence()   # keeps elemwise fusion inside IfElse branches (ndcodegen_ifelse)
QUERY = RewriteDatabaseQuery(include=["fast_run", FENCE_TAG], exclude=["cxx_only", "BlasOpt", "inplace", "numba"])


def _name_for(fgraph):
    return "m" + hashlib.sha256(str(fgraph).encode() + str(id(fgraph)).encode()).hexdigest()[:10]


class _Runner:
    """Python callable around a generated library's <m>_run."""

    def __init__(self, fgraph, name=None):
        self.name = name or _name_for(fgraph)
        self.so, self.info = build_library(fgraph, self.name)
        self.lib = ctypes.CDLL(str(self.so))
        self.fn = getattr(self.lib, f"{self.name}_run")
        self.fn.restype = ctypes.c_int32
        self.fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self.consts = [const_array(c, o, dt) for c, o, dt in self.info["consts"]]
        self.nin = len(fgraph.inputs)
        self.in_types = [v.type for v in fgraph.inputs]
        self.out_dtypes = [o.type.dtype for o in fgraph.outputs]

    def __call__(self, *inputs):
        arrs = []
        env = {}
        shp = []
        for k, (x, t) in enumerate(zip(inputs, self.in_types)):
            a = np.ascontiguousarray(x, dtype=t.dtype)
            if a.ndim != t.ndim:
                a = a.reshape(a.shape if a.ndim else ())
            arrs.append(a)
            for d, nm in enumerate(self.info["in_shape_names"][k]):
                env[nm] = a.shape[d]
                shp.append(a.shape[d])
            iv = self.info["in_int_names"][k]
            if iv is not None:
                env[iv] = int(a.reshape(-1)[0])
        shapes = [tuple(max(int(eval(s, {"max": max, "min": min, "Int": int}, env)), 0)
                        for s in e) for e in self.info["out_shapes"]]
        dyn = dict(self.info.get("dyn_out", []))   # output index -> shp slot (while-loop shapes)
        shp = shp + [0] * sum(1 + len(shapes[j]) for j in dyn)
        for _ in range(2):
            # dynamic outputs: a flat buffer of a guessed capacity; the kernel reports the
            # real shape and returns status 3 when it does not fit (then retry once, exact)
            outs = [np.empty(int(np.prod(sh)) if j in dyn else sh, dtype=np.float64)
                    for j, sh in enumerate(shapes)]
            shp_a = np.array(shp + [0], dtype=np.int64)
            for j, slot in dyn.items():
                shp_a[slot] = outs[j].size
            bufs = arrs + self.consts + outs
            tab = np.array([b.ctypes.data for b in bufs], dtype=np.int64)
            rc = self.fn(tab.ctypes.data, shp_a.ctypes.data)
            for j, slot in dyn.items():
                shapes[j] = tuple(int(v) for v in shp_a[slot + 1:slot + 1 + len(shapes[j])])
            if rc != 3 or not dyn:
                break
        if rc != 0:
            raise ValueError(f"MojoND kernel returned status {rc} (parameter check failed)")
        for j in dyn:
            outs[j] = outs[j][:int(np.prod(shapes[j]))].reshape(shapes[j])
        return [o if o.ndim else np.array(o[()]) for o in outs]


class MojoNDLinker(JITLinker):
    """PyTensor ``JITLinker`` that compiles a FunctionGraph with ``ndcodegen``.

    Each compiled function becomes one generated Mojo library, called through ``ctypes``.
    Use it through the :data:`MOJO_ND` mode: ``pytensor.function(..., mode=MOJO_ND)``.
    """

    required_rewrites = ("minimum_compile",)
    incompatible_rewrites = ("cxx_only", "BlasOpt", "inplace", "numba")

    def fgraph_convert(self, fgraph, **kwargs):
        r = _Runner(fgraph)
        r.mojo_source = r.info["source"]
        return r

    def jit_compile(self, fn):
        return fn

    def create_thunk_inputs(self, storage_map):
        return [storage_map[n] for n in self.fgraph.inputs]


MOJO_ND = Mode(MojoNDLinker(), QUERY)
"""PyTensor ``Mode``: ``MojoNDLinker`` plus backend-neutral ``fast_run`` rewrites (no C/BLAS/inplace)."""


# ----------------------------------------------------------- sampler path
def value_shapes(model):
    """Static shape of every value variable, in ``model.value_vars`` order.

    A transformed value variable can lose the static shape of its random variable (for
    example ``HalfStudentT(..., dims=...)`` gives a log value of type shape ``(None,)`` even
    when the dims are fixed). Such shapes are taken from the model's initial point, which
    PyMC computes from the same graph. Raises ``NotImplementedError`` when that is not
    possible either.
    """
    vv = model.value_vars
    shapes = [tuple(v.type.shape) for v in vv]
    if any(d is None for s in shapes for d in s):
        try:
            ip = model.initial_point()
        except Exception as e:
            names = [v.name for v, s in zip(vv, shapes) if any(d is None for d in s)]
            raise NotImplementedError(
                f"value vars need static shapes: the shape of {', '.join(names)} is not known "
                f"at compile time and the model's initial point failed ({type(e).__name__}: {e}). "
                f"{_SHAPE_HINT}") from e
        shapes = [s if all(d is not None for d in s) else tuple(np.shape(ip[v.name])) for v, s in zip(vv, shapes)]
        for v, s in zip(vv, shapes):
            if len(s) != v.ndim:
                raise NotImplementedError(f"value var {v.name} needs a static shape. {_SHAPE_HINT}")
    return [tuple(int(d) for d in s) for s in shapes]


_SHAPE_HINT = ("Give it a shape of integers or of dims (pm.Data and mutable dims are frozen "
               "at compile time), or freeze the model with "
               "pymc.model.transform.optimization.freeze_dims_and_data.")


def frozen(model):
    """``model`` with pm.Data and mutable dim lengths replaced by their current values.

    Shared variables cannot be inputs of the generated kernel, and freezing gives every shape
    that depends on them a static size. Data of a new size therefore means a new compile (the
    library cache is keyed by the generated source, so going back to a size seen before reuses
    its library). Models without shared variables are returned unchanged.
    """
    from pytensor.compile.sharedvalue import SharedVariable
    if not any(isinstance(v, SharedVariable)
               for v in list(model.data_vars) + list(model.dim_lengths.values())):
        return model
    from pymc.model.transform.optimization import freeze_dims_and_data
    return freeze_dims_and_data(model)


def flat_logp_grad(model):
    """Build logp and its gradient over one flat unconstrained vector.

    Parameters
    ----------
    model : pymc.Model
        Model whose value variables have static shapes, or shapes its initial point fixes
        (see ``value_shapes``). pm.Data and mutable dims are frozen first (see ``frozen``).

    Returns
    -------
    q : TensorVariable
        Flat float64 vector of length ``dim``, the value variables in ``model.value_vars`` order.
    logp : TensorVariable
        ``model.logp(jacobian=True)`` with the value variables replaced by slices of ``q``.
    grad : TensorVariable
        Gradient of ``logp`` with respect to ``q``.
    dim : int
        Length of ``q``.
    """
    names = [v.name for v in model.value_vars]
    return _flat_logp_grad(frozen(model), names)


def _flat_logp_grad(model, names, *, data_replacements=None):
    """Assemble the flat graph, optionally binding static-shape inputs for batched GPU data."""
    # freeze_dims_and_data can reorder value_vars: keep the caller's order for q
    order = sorted(range(len(names)), key=lambda k: names.index(model.value_vars[k].name))
    vv = [model.value_vars[k] for k in order]
    shapes = value_shapes(model)
    shapes = [shapes[k] for k in order]
    sizes = [int(np.prod(s)) if s else 1 for s in shapes]
    dim = int(sum(sizes))
    q = pt.dvector("q", shape=(dim,))
    parts, i = [], 0
    for v, n, shp in zip(vv, sizes, shapes):
        parts.append(q[i] if v.ndim == 0 else q[i:i + n].reshape(shp))
        i += n
    from pytensor.graph.rewriting.utils import rewrite_graph
    lp = model.logp(jacobian=True)
    if data_replacements:
        from pytensor.graph.replace import clone_replace
        # Replace before optimizing, otherwise equal-valued data can be merged or folded away.
        lp = clone_replace(lp, replace=data_replacements, rebuild_strict=False)
    # Stabilize before differentiating, as pm.Model.dlogp does (rewrite_pregrad), so that
    # log(softmax(x)) becomes log_softmax(x) and its gradient stays finite where softmax
    # underflows to 0. Not rewrite_pregrad itself: it also runs pregrad_inner_graphs, and
    # with it fast_run's Scan inner-graph rewrite (local_greedy_distributor) does not finish
    # on the RK4 ODE posteriordb ports, though the graph it returns is the same as this one.
    cost = rewrite_graph(lp, include=("canonicalize", "stabilize"))
    outs = graph_replace([lp, *pt.grad(cost, vv)], dict(zip(vv, parts)), strict=False)
    g = pt.concatenate([pt.atleast_1d(o).ravel() for o in outs[1:]])
    return q, outs[0], g, dim


# Scan inner graphs are rewritten with the compiling mode's optimizer (PyTensor's
# ``scan_inner_graph`` pass, ``cvm_rewrite_scan_inner_graph`` for any PerformLinker). For our
# linkers that pass skips ``local_greedy_distributor``: on large unrolled bodies (the RK4
# gradient scans of the posteriordb ODE ports) it took most of the compile time (33 s of 38 s
# for one_comp_mm_elim_abs) for a body that is otherwise the same up to the order of a few
# multiplications. Outer graphs keep the full fast_run rewrites. See #26.
INNER_EXCLUDE = ("local_greedy_distributor",)


def _register_scan_inner_rewrite(*linkers):
    from pytensor.scan.rewriting.inner_graph import (
        cvm_rewrite_scan_inner_graph,
        rewrite_scan_inner_graph,
    )

    def rewrite(linker, op, node, inner, *, mode):
        return cvm_rewrite_scan_inner_graph(linker, op, node, inner, mode=mode.excluding(*INNER_EXCLUDE))

    for lk in linkers:
        rewrite_scan_inner_graph.register(lk)(rewrite)


class _Capture(JITLinker):
    """Linker that only records the optimized FunctionGraph (pytensor clones linkers)."""
    required_rewrites = MojoNDLinker.required_rewrites
    incompatible_rewrites = MojoNDLinker.incompatible_rewrites
    sink: ClassVar[list] = []

    def fgraph_convert(self, fgraph, **kwargs):
        _Capture.sink.append(fgraph)
        return lambda *a: [np.zeros(()) for _ in fgraph.outputs]

    def jit_compile(self, fn):
        return fn

    def create_thunk_inputs(self, storage_map):
        return [storage_map[n] for n in self.fgraph.inputs]


_register_scan_inner_rewrite(MojoNDLinker, _Capture)


def compile_model_capi(model, name):
    """Compile a PyMC model's logp and gradient into a C-ABI shared library.

    Parameters
    ----------
    model : pymc.Model
        Model to compile. Free variables need static shapes, and every op of the optimized
        graph must be supported (see ``missing_ops``). pm.Data and mutable dims are frozen at
        their current values (see ``frozen``): after ``pm.set_data`` with a new size, compile
        again.
    name : str
        Symbol prefix: the library exports ``<name>_dim``, ``<name>_logp_grad`` and
        ``<name>_run``.

    Returns
    -------
    so_path : pathlib.Path
        The compiled library, cached by a hash of the generated source.
    data : numpy.ndarray
        float64 buffer of packed constants to pass as the ``data`` argument.
    dim : int
        Length of the unconstrained parameter vector.
    info : dict
        ``source`` (generated Mojo), ``src_path``, ``consts`` and shape metadata.
    """
    q, lp, g, dim = flat_logp_grad(model)
    _Capture.sink.clear()
    pytensor.function([q], [lp, g], mode=Mode(_Capture(), QUERY))
    so, info = build_library(_Capture.sink[-1], name, flat_input_dim=dim)
    data = pack_data(info["consts"], share=True)
    return so, data, dim, info


class CapiModel:
    """Call a library's ``<name>_logp_grad`` from Python through ``ctypes``.

    Calling the object with a float64 vector ``x`` returns ``(status, logp, grad)``.

    Parameters
    ----------
    so : path-like
        Library from :func:`compile_model_capi`.
    name : str
        Symbol prefix used at compile time.
    data : numpy.ndarray
        The packed data buffer returned by :func:`compile_model_capi`.
    """

    def __init__(self, so, name, data):
        self.lib = ctypes.CDLL(str(so))
        self.f = getattr(self.lib, f"{name}_logp_grad")
        self.f.restype = ctypes.c_int32
        self.dim = getattr(self.lib, f"{name}_dim")(None)
        self.data = np.ascontiguousarray(data)

    def __call__(self, x):
        x = np.ascontiguousarray(x, dtype=np.float64)
        g = np.empty(self.dim)
        lp = np.empty(1)
        P = ctypes.c_void_p
        rc = self.f(P(self.data.ctypes.data), P(x.ctypes.data), P(g.ctypes.data), P(lp.ctypes.data))
        return rc, lp[0], g
