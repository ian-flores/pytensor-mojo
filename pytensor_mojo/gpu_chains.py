"""Many chains on the GPU, generated from a PyMC model: one GPU thread per chain.

The other GPU path (``gpucodegen``) spreads one evaluation of a large-data model over the GPU.
This one is for small models and many chains: the whole logp-and-gradient function the CPU
generator emits is turned into a device function, and a kernel runs one HMC transition per chain
per launch (momentum draw, leapfrog steps, accept or reject). Chain states stay on the device;
the host launches, adapts the step size and a diagonal mass matrix from statistics across the
chains during warmup, and copies positions back when it wants draws.

The device function is the scalar form of the CPU code with its storage replaced: the parameter
vector, gradient and work arrays are slices of one per-chain block of a device buffer, and the
model's constants are in device buffers shared by each dataset's chains. Models whose code needs something
with no device form (linear algebra helpers, special functions outside ``gpu_math``, dynamic
shapes) are refused with ``NotImplementedError``.

Experimental; see issue #56. HMC with a fixed number of leapfrog steps, not NUTS.
"""
from __future__ import annotations

import contextlib
import ctypes
import re
import sys
import time

import numpy as np

from . import gpu_math
from . import gpucodegen as gcg
from . import mojo_math as mm
from . import ndcodegen as nd
from .gpucodegen import _rewrite_loads

_TEMPLATE = r'''__IMPORTS__
from std.math import exp, log, log1p, sqrt
from std.memory.alloc import unsafe_alloc
__MATH__
comptime W = 1
comptime D = __D__
comptime WS = __WS__
comptime BLOCK = __BLOCK__
comptime NF = __NF__
comptime NI = __NI__
comptime GPOS_INF = T(1.0) / T(0.0)
comptime GNEG_INF = T(-1.0) / T(0.0)
comptime GNAN = T(0.0) / T(0.0)


def _lg(
    gx: Pointer[T, MutAnyOrigin],
    ggrad: Pointer[T, MutAnyOrigin],
    glp: Pointer[T, MutAnyOrigin],
    gdata: Pointer[T, MutAnyOrigin],
    gidata: Pointer[Int32, MutAnyOrigin],
    gscr: Pointer[T, MutAnyOrigin],
) -> Int32:
__BODY__


@always_inline
def _uniform(a: UInt32, b: UInt32, c: UInt32, d: UInt32) -> T:
    # counter-based: hash (seed, iteration, chain, stream) to a float in (0, 1)
    var x = a * 0x9E3779B1 + b
    x = (x ^ (x >> 16)) * 0x85EBCA6B
    x = (x + c) * 0xC2B2AE35
    x = (x ^ (x >> 13)) * 0x27D4EB2F
    x = (x + d) * 0x165667B1
    x = x ^ (x >> 16)
    x = x * 0x9E3779B1
    x = x ^ (x >> 15)
    return (T(x >> 8) + T(0.5)) * T(5.9604644775390625e-08)


@always_inline
def _std_normal(u: T) -> T:
    # Inverse normal CDF (Acklam's rational approximation, relative error about 1e-9): needs
    # only log and sqrt.
    var q = u - T(0.5)
    if q > T(-0.47575) and q < T(0.47575):
        var r = q * q
        return (((((T(-39.69683028665376) * r + T(220.9460984245205)) * r + T(-275.9285104469687)) * r
                  + T(138.3577518672690)) * r + T(-30.66479806614716)) * r + T(2.506628277459239)) * q / (
            ((((T(-54.47609879822406) * r + T(161.5858368580409)) * r + T(-155.6989798598866)) * r
              + T(66.80131188771972)) * r + T(-13.28068155288572)) * r + T(1))
    var t = u if q < T(0) else T(1) - u
    var r = sqrt(T(-2) * log(t))
    var x = (((((T(-0.007784894002430293) * r + T(-0.3223964580411365)) * r + T(-2.400758277161838)) * r
               + T(-2.549732539343734)) * r + T(4.374664141464968)) * r + T(2.938163982698783)) / (
        (((T(0.007784695709041462) * r + T(0.3224671290700398)) * r + T(2.445134137142996)) * r
          + T(3.754408661907416)) * r + T(1))
    return x if q < T(0) else -x


__KERNELS__

struct _State(Movable):
    var ctx: DeviceContext
    var qb: DeviceBuffer[GDT]
    var lb: DeviceBuffer[GDT]
    var gb: DeviceBuffer[GDT]
    var db: DeviceBuffer[DType.int32]
    var ab: DeviceBuffer[GDT]
    var mb: DeviceBuffer[GDT]
    var tuning: DeviceBuffer[GDT]
    var wb: DeviceBuffer[GDT]
    var fd: DeviceBuffer[GDT]
    var id: DeviceBuffer[DType.int32]
    var n: Int
    var group_size: Int32

    def __init__(out self, n: Int, groups: Int, fdata: Pointer[T, MutAnyOrigin], idata: Pointer[Int32, MutAnyOrigin]) raises:
        self.ctx = DeviceContext()
        self.qb = self.ctx.enqueue_create_buffer[GDT](n * D)
        self.lb = self.ctx.enqueue_create_buffer[GDT](n)
        self.gb = self.ctx.enqueue_create_buffer[GDT](n * D)
        self.db = self.ctx.enqueue_create_buffer[DType.int32](n)
        self.ab = self.ctx.enqueue_create_buffer[GDT](n)
        self.mb = self.ctx.enqueue_create_buffer[GDT](groups * D)
        self.tuning = self.ctx.enqueue_create_buffer[GDT](groups * 2)
        self.wb = self.ctx.enqueue_create_buffer[GDT](n * WS)
        self.fd = self.ctx.enqueue_create_buffer[GDT](groups * NF)
        self.id = self.ctx.enqueue_create_buffer[DType.int32](groups * NI)
        self.fd.enqueue_copy_from(fdata)
        self.id.enqueue_copy_from(idata)
        self.ctx.synchronize()
        self.n = n
        self.group_size = Int32(n // groups)


@export
def __NAME___mc_init(n: Int32, groups: Int32, fdata: Pointer[T, MutAnyOrigin], idata: Pointer[Int32, MutAnyOrigin]) abi("C") -> Int:
    try:
        var p = unsafe_alloc[_State](1)
        p.unsafe_write(_State(Int(n), Int(groups), fdata, idata))
        return Int(p)
    except:
        return 0


@export
def __NAME___mc_set_state(handle: Int, q: Pointer[T, MutAnyOrigin]) abi("C") -> Int32:
    var st = Pointer[_State, MutAnyOrigin](unsafe_from_address=handle)
    var n = st[].n
    try:
        st[].qb.enqueue_copy_from(q)
        __LAUNCH_EVAL__
        st[].ctx.synchronize()
        return 0
    except:
        return 1


@export
def __NAME___mc_step(handle: Int, eps: T, n_leap: Int32, iteration: UInt32, seed: UInt32,
                     inv_mass: Pointer[T, MutAnyOrigin], count_div: Int32,
                     tuning: Pointer[T, MutAnyOrigin]) abi("C") -> Int32:
    var st = Pointer[_State, MutAnyOrigin](unsafe_from_address=handle)
    var n = st[].n
    try:
        if Int(inv_mass) != 0:  # null: the inverse mass matrix on the device is unchanged
            st[].mb.enqueue_copy_from(inv_mass)
        if Int(tuning) != 0:
            st[].tuning.enqueue_copy_from(tuning)
        __LAUNCH_STEP__
        return 0
    except:
        return 1


@export
def __NAME___mc_get(handle: Int, which: Int32, dst: Pointer[T, MutAnyOrigin]) abi("C") -> Int32:
    # which: 0 positions (n x D), 1 accept probabilities (n), 2 logp (n), 3 work blocks (n x WS)
    var st = Pointer[_State, MutAnyOrigin](unsafe_from_address=handle)
    try:
        if which == 0:
            st[].qb.enqueue_copy_to(dst)
        elif which == 1:
            st[].ab.enqueue_copy_to(dst)
        elif which == 2:
            st[].lb.enqueue_copy_to(dst)
        else:
            st[].wb.enqueue_copy_to(dst)
        st[].ctx.synchronize()
        return 0
    except:
        return 1


@export
def __NAME___mc_divergent(handle: Int, dst: Pointer[Int32, MutAnyOrigin]) abi("C") -> Int32:
    # divergent transitions counted per chain since the last set_state (n int32)
    var st = Pointer[_State, MutAnyOrigin](unsafe_from_address=handle)
    try:
        st[].db.enqueue_copy_to(dst)
        st[].ctx.synchronize()
        return 0
    except:
        return 1


@export
def __NAME___mc_sync(handle: Int) abi("C") -> Int32:
    var st = Pointer[_State, MutAnyOrigin](unsafe_from_address=handle)
    try:
        st[].ctx.synchronize()
        return 0
    except:
        return 1


@export
def __NAME___mc_free(handle: Int) abi("C"):
    var st = Pointer[_State, MutAnyOrigin](unsafe_from_address=handle)
    st.unsafe_deinit_pointee()
    st.unsafe_free()
'''


# The two kernels, one thread per chain: parameters and the body both targets share
# (gpucodegen.kernel_source).
_MC_EVAL_PARAMS = [
    "qb: Pointer[T, MutAnyOrigin]", "lpb: Pointer[T, MutAnyOrigin]", "gb: Pointer[T, MutAnyOrigin]",
    "db: Pointer[Int32, MutAnyOrigin]", "wb: Pointer[T, MutAnyOrigin]",
    "fdata: Pointer[T, MutAnyOrigin]", "idata: Pointer[Int32, MutAnyOrigin]", "group_size: Int32", "n: Int32",
]
_MC_EVAL_BODY = r'''    # logp and gradient at every chain's position, kept for the next transition (the gradient
    # is also left in the work block); clears the divergence counts
    var c = g_bx * g_bd + g_tx
    if c >= Int(n):
        return
    var ds = c // Int(group_size)
    var gdata = fdata.unsafe_offset(ds * NF)
    var gidata = idata.unsafe_offset(ds * NI)
    var q = wb.unsafe_offset(c * WS)
    for k in range(D):
        q[unsafe_offset=k] = qb[unsafe_offset=c * D + k]
    var rc = _lg(q, q.unsafe_offset(2 * D), q.unsafe_offset(3 * D), gdata, gidata, q.unsafe_offset(3 * D + 1))
    lpb[unsafe_offset=c] = q[unsafe_offset=3 * D] if rc == 0 else GNAN
    for k in range(D):
        gb[unsafe_offset=c * D + k] = q[unsafe_offset=2 * D + k]
    db[unsafe_offset=c] = 0
'''

_MC_STEP_PARAMS = [
    "qb: Pointer[T, MutAnyOrigin]", "lpb: Pointer[T, MutAnyOrigin]", "gb: Pointer[T, MutAnyOrigin]",
    "db: Pointer[Int32, MutAnyOrigin]", "accb: Pointer[T, MutAnyOrigin]",
    "masses: Pointer[T, MutAnyOrigin]", "wb: Pointer[T, MutAnyOrigin]", "fdata: Pointer[T, MutAnyOrigin]",
    "idata: Pointer[Int32, MutAnyOrigin]", "group_size: Int32", "tuning: Pointer[T, MutAnyOrigin]",
    "single_eps: T", "single_leap: Int32", "iteration: UInt32",
    "seed: UInt32", "count_div: Int32", "n: Int32",
]
_MC_STEP_BODY = r'''    var c = g_bx * g_bd + g_tx
    if c >= Int(n):
        return
    var ds = c // Int(group_size)
    var gdata = fdata.unsafe_offset(ds * NF)
    var gidata = idata.unsafe_offset(ds * NI)
    var minv = masses.unsafe_offset(ds * D)
    var eps0 = single_eps
    var n_leap = Int(single_leap)
    if group_size != n:
        eps0 = tuning[unsafe_offset=2 * ds]
        n_leap = Int(tuning[unsafe_offset=2 * ds + 1])
    var cu = UInt32(c)
    var q = wb.unsafe_offset(c * WS)
    var p = q.unsafe_offset(D)
    var g = q.unsafe_offset(2 * D)
    var lpv = q.unsafe_offset(3 * D)
    var scr = q.unsafe_offset(3 * D + 1)
    # start from the stored position, logp and gradient: no evaluation needed. A NaN logp marks
    # a starting point the model rejects.
    for k in range(D):
        q[unsafe_offset=k] = qb[unsafe_offset=c * D + k]
        g[unsafe_offset=k] = gb[unsafe_offset=c * D + k]
    var lp0 = lpb[unsafe_offset=c]
    var bad = Bool(lp0 != lp0)
    # step size jittered per chain and iteration, so no chain sits on a resonant trajectory
    var eps = eps0 * (T(0.8) + T(0.4) * _uniform(seed, iteration, cu, UInt32(D)))
    # momentum p ~ N(0, 1 / minv), then the first half step
    var kin = T(0)
    for k in range(D):
        var m = minv[unsafe_offset=k]
        var pk = _std_normal(_uniform(seed, iteration, cu, UInt32(k))) / sqrt(m)
        kin += pk * pk * m
        p[unsafe_offset=k] = pk + g[unsafe_offset=k] * (T(0.5) * eps)
    var h0 = -lp0 + T(0.5) * kin
    var lp = lp0
    for i in range(Int(n_leap)):
        for k in range(D):
            q[unsafe_offset=k] = q[unsafe_offset=k] + p[unsafe_offset=k] * minv[unsafe_offset=k] * eps
        if _lg(q, g, lpv, gdata, gidata, scr) != 0:
            bad = True
        lp = lpv[unsafe_offset=0]
        var step = eps if i + 1 < Int(n_leap) else T(0.5) * eps
        for k in range(D):
            p[unsafe_offset=k] = p[unsafe_offset=k] + g[unsafe_offset=k] * step
    kin = T(0)
    for k in range(D):
        kin += p[unsafe_offset=k] * p[unsafe_offset=k] * minv[unsafe_offset=k]
    var dh = h0 - (-lp + T(0.5) * kin)
    var a = T(0)
    if not bad and dh == dh:  # an invalid point or NaN (a divergent trajectory) is rejected
        a = T(1) if dh >= T(0) else exp(dh)
    # divergent: the trajectory left the support, or the energy error is not finite or above 1000
    if count_div != 0 and (bad or not (dh > T(-1000))):
        db[unsafe_offset=c] = db[unsafe_offset=c] + 1
    accb[unsafe_offset=c] = a
    if _uniform(seed, iteration, cu, UInt32(D + 1)) < a:
        lpb[unsafe_offset=c] = lp
        for k in range(D):
            qb[unsafe_offset=c * D + k] = q[unsafe_offset=k]
            gb[unsafe_offset=c * D + k] = g[unsafe_offset=k]
'''


def _device_body(cg, body, dim, T, gdt, data):
    """The CPU function body as a device function body. Returns (lines, work size, float consts,
    int consts): the constants concatenated in the order the body addresses them."""
    nin, nconst = len(cg.fg.inputs), len(cg.consts)
    if nin != 1 + len(data) or len(cg.fg.outputs) != 2 or cg.dyn_out:
        raise NotImplementedError("many-chain GPU: needs a flat input, static data and (logp, grad) outputs")
    prelude = set(re.findall(r"^def (\w+)", nd.HEADER + mm.prelude(), flags=re.MULTILINE)) - {"_p64", "_pi64"}
    groups = len(data[0]) if data else 1
    if not groups or any(len(a) != groups for a in data):
        raise ValueError("all data inputs must have the same positive dataset count")
    fparts, iparts, foff, ioff = [], [], {}, {}

    def bind(slot, a):
        if a.dtype == np.int64:
            if a.size and (a.min() < -2**31 or a.max() >= 2**31):
                raise NotImplementedError("many-chain GPU: integer data outside the int32 range")
            ioff[slot] = sum(x.shape[1] for x in iparts)
            iparts.append(a.astype(np.int32))
        else:
            foff[slot] = sum(x.shape[1] for x in fparts)
            fparts.append(a)

    shapes = [dim]
    for j, (v, a) in enumerate(zip(cg.fg.inputs[1:], data), 1):
        if v.type.shape != a.shape[1:] or v.type.dtype != a.dtype:
            raise ValueError(f"unexpected shape or dtype for dataset input {v}")
        shapes.extend(a.shape[1:])
        if cg.const_order.get(v) == "F":
            a = a.transpose(0, *range(a.ndim - 1, 0, -1))
        bind(j, a.reshape(groups, -1))
    for j, c in enumerate(cg.consts):
        a = nd.const_array(c, cg.const_order.get(c, "C"), cg.const_dtype[c]).ravel(order="K")
        bind(nin + j, np.broadcast_to(a, (groups, a.size)))
    out, skip, arena = [], None, 0
    for ln in body.split("\n"):
        if skip:                                   # inside a vector loop: the scalar tail does all rows
            if ln == skip:
                skip = None
            continue
        m = re.match(r"(\s*)while (i\d+) \+ W <= .+:$", ln)
        if m:
            skip = f"{m.group(1)}    {m.group(2)} += W"
            continue
        m = re.match(r"\s*var arena(_s)? = (?:Array\[Float64, (\d+)\]\(uninitialized=True\)|unsafe_alloc\[Float64\]\((\d+)\))$", ln)
        if m:
            arena = int(m.group(2) or m.group(3))
            if not m.group(1):
                out.append("    var arena = gscr")
            continue
        if ln.strip() == "var arena = arena_s.unsafe_ptr()":
            out.append("    var arena = gscr")
            continue
        if ln.strip() == "arena.unsafe_free()":
            continue
        ln = re.sub(r"shp\[unsafe_offset=(\d+)\]", lambda m: str(shapes[int(m[1])]), ln)

        def tab(m):
            k = int(m.group(2))
            if m.group(1) == "_pi64":
                return f"gidata.unsafe_offset({ioff[k]})"
            if k == 0:
                return "gx"
            if k in foff:
                return f"gdata.unsafe_offset({foff[k]})"
            return {nin + nconst: "glp", nin + nconst + 1: "ggrad"}[k]
        ln = re.sub(r"\b(_p64|_pi64)\(tab, (\d+)\)", tab, _rewrite_loads(ln))
        try:
            ln = gpu_math.rewrite_calls(ln, prelude)
        except gpu_math.NoDeviceFunction as e:
            raise NotImplementedError(f"many-chain GPU: no device implementation of {e}")
        if re.search(r"\b(tab|shp|unsafe_alloc|unsafe_free|external_call)\b", ln):
            raise NotImplementedError(f"many-chain GPU: cannot run on the device: {ln.strip()[:80]}")
        ln = ln.replace("DType.float64", gdt).replace("Float64", T)
        out.append(re.sub(r"\b(NEG_INF|POS_INF|NAN)\b", r"G\1", ln))
    fdata = np.concatenate(fparts, axis=1) if fparts else np.zeros((groups, 0))
    idata = np.concatenate(iparts, axis=1) if iparts else np.zeros((groups, 0), np.int32)
    return out, arena, fdata, idata


def build_chain_library(fgraph, name, dim, dtype="float64", *, target="gpu", data=()):
    """Compile the many-chain HMC library for a flat logp-and-gradient graph.

    Returns ``(so_path, info)`` with the constants (``fdata`` in the device precision, ``idata``
    int32) that ``<name>_mc_init`` takes. ``target`` is for testing: ``"cpu"`` builds the same
    kernels as a loop over the chains on the CPU, with the same C ABI (``gpucodegen.TARGETS``).
    For a batched graph, ``data`` holds one stacked array for each input after the parameter
    vector. The returned buffers then have one row per dataset. The group count is supplied
    at initialization so the same library can serve different batch sizes.
    """
    from . import fusion_rewrites
    gcg.check_target(target)
    fgraph = fusion_rewrites.prepare(fgraph)
    if data:
        _check_indices(fgraph, data)
    cg = nd.Codegen(fgraph, name, nd.W)
    cg.narrow_steps = False              # _device_body drops W-wide loops and keeps the scalar tails
    T = {"float32": "Float32", "float64": "Float64"}[dtype]
    lines, arena, fdata, idata = _device_body(cg, cg.generate(), dim, T, f"DType.{dtype}", data)
    ws = 3 * dim + 1 + arena
    math = gpu_math.source(dtype)
    if target == "cpu":
        check = _TEMPLATE[_TEMPLATE.index("def _lg("):_TEMPLATE.index("__KERNELS__")]
        gcg.check_sequential("device function", check.replace("__BODY__", "\n".join(lines)))
        gcg.check_sequential("gpu_math", math)
    kernels = "\n\n".join(gcg.kernel_source(k, p, b.rstrip("\n").split("\n"), target) for k, p, b in (
        ("_mc_eval", _MC_EVAL_PARAMS, _MC_EVAL_BODY), ("_mc_step", _MC_STEP_PARAMS, _MC_STEP_BODY)))
    grid = "(n + BLOCK - 1) // BLOCK"
    ptrs = "st[].qb.unsafe_ptr(), st[].lb.unsafe_ptr(), st[].gb.unsafe_ptr(), st[].db.unsafe_ptr()"
    tail = "st[].fd.unsafe_ptr(), st[].id.unsafe_ptr(), st[].group_size"
    launch_eval = gcg.launch(target, "st[].ctx", "_mc_eval", f"{ptrs}, st[].wb.unsafe_ptr(), {tail}, Int32(n)",
                             grid, "BLOCK")
    launch_step = gcg.launch(target, "st[].ctx", "_mc_step",
                             f"{ptrs}, st[].ab.unsafe_ptr(), st[].mb.unsafe_ptr(), st[].wb.unsafe_ptr(), {tail}, "
                             "st[].tuning.unsafe_ptr(), eps, n_leap, iteration, seed, count_div, Int32(n)", grid, "BLOCK")
    src = (_TEMPLATE.replace("__IMPORTS__", gcg.target_imports(target).strip("\n").replace(
               "DeviceBuffer, HostBuffer", "DeviceBuffer"))
           .replace("__KERNELS__", kernels).replace("__LAUNCH_EVAL__", launch_eval)
           .replace("__LAUNCH_STEP__", launch_step)
           .replace("__MATH__", math).replace("__BODY__", "\n".join(lines))
           .replace("__NAME__", name).replace("__D__", str(dim)).replace("__WS__", str(ws))
           .replace("__NF__", str(max(fdata.shape[1], 1))).replace("__NI__", str(max(idata.shape[1], 1)))
           .replace("__BLOCK__", "64").replace("GDT", f"DType.{dtype}"))
    so, srcf = gcg.build_library(src, f"{name}_mc", target)
    if not data:  # preserve the original single-dataset API
        fdata, idata = fdata[0], idata[0]
    return so, {"dim": dim, "work": ws, "fdata": fdata.astype(dtype), "idata": idata, "dtype": dtype, "src_path": srcf,
                    "target": target}


def _batch_inputs(model, datasets):
    """Keep varying pm.Data as explicit, fixed-shape graph inputs; freeze everything else."""
    from collections.abc import Mapping

    import pytensor.tensor as pt
    from pymc.model.transform.optimization import freeze_dims_and_data

    from .ndlinker import _flat_logp_grad

    if not isinstance(datasets, Mapping) or not datasets:
        raise ValueError("datasets must map pm.Data names to stacked arrays")
    fixed = [v.name for v in model.data_vars if v.name not in datasets]
    partial = freeze_dims_and_data(model, data=fixed)
    replacements, data = {}, []
    for key, values in datasets.items():
        if key not in partial.named_vars or not hasattr(partial[key], "get_value"):
            raise ValueError(f"datasets: {key!r} is not a mutable pm.Data variable")
        v = partial[key]
        original = v.get_value(borrow=True)
        a = np.asarray(values)
        if a.ndim != original.ndim + 1 or a.shape[1:] != original.shape or not len(a):
            raise ValueError(f"datasets: {key!r} needs shape (datasets, *{original.shape}) with at least one dataset")
        if data and len(a) != len(data[0]):
            raise ValueError("datasets: every array must have the same number of datasets")
        if original.dtype.kind in "iu":
            bounds = np.iinfo(original.dtype)
            if a.dtype.kind not in "iu" or (a.size and (a.min() < bounds.min or a.max() > bounds.max)):
                raise ValueError(f"datasets: {key!r} must contain integers representable as {original.dtype}")
            a = a.astype(np.int64, copy=False)
        elif original.dtype.kind == "f" and a.dtype.kind in "fiu":
            a = a.astype(original.dtype, copy=False).astype(np.float64, copy=False)
        else:
            raise ValueError(f"datasets: {key!r} needs real or integer data compatible with {original.dtype}")
        replacements[v] = pt.tensor(name=key, dtype=str(a.dtype), shape=original.shape)
        data.append(a)
    graph = _flat_logp_grad(partial, [v.name for v in model.value_vars], data_replacements=replacements)
    return graph, list(replacements.values()), data


def _check_indices(fg, data):
    """The device does unchecked gathers and scatters. Check varying indices before upload."""
    from pytensor.graph.traversal import ancestors
    from pytensor.tensor.subtensor import IncSubtensor, Subtensor

    arrays = dict(zip(fg.inputs[1:], data))
    for node in fg.toposort():
        if isinstance(node.op, (nd.AdvancedSubtensor, nd.AdvancedSubtensor1, Subtensor)):
            indices = node.inputs[1:]
        elif isinstance(node.op, (nd.AdvancedIncSubtensor, nd.AdvancedIncSubtensor1, IncSubtensor)):
            indices = node.inputs[2:]
        else:
            continue
        for axis, idx in enumerate(indices):
            if not any(v in arrays for v in ancestors([idx])):
                continue
            if idx not in arrays or isinstance(node.op, (Subtensor, IncSubtensor)):
                raise NotImplementedError("many-chain GPU: computed dataset indices are not supported")
            size = node.inputs[0].type.shape[axis]
            a = arrays[idx]
            if size is None or (a.size and (a.min() < 0 or a.max() >= size)):
                raise ValueError(f"datasets: {idx} needs nonnegative indices below {size}")


def _chain_graph(model, datasets):
    import pytensor
    from pytensor.compile.mode import Mode

    from .ndlinker import QUERY, _Capture, flat_logp_grad
    if datasets is None:
        (q, lp, g, dim), inputs, data = flat_logp_grad(model), [], []
    else:
        (q, lp, g, dim), inputs, data = _batch_inputs(model, datasets)
    _Capture.sink.clear()
    pytensor.function([q, *inputs], [lp, g], mode=Mode(_Capture(), QUERY))
    return _Capture.sink[-1], dim, data


def compile_model_chains(model, name, dtype=None, *, target="gpu", datasets=None):
    """Compile a PyMC model for many-chain HMC on the GPU; returns a ``ChainModel``.

    ``dtype`` is the device precision (default: float32 on macOS, where the GPU has no float64,
    float64 elsewhere). ``target="cpu"`` is for testing (see ``build_chain_library``).
    For ``datasets`` see ``sample_chains``. Positions are still a 2-D matrix, with contiguous,
    equally sized groups of chains in dataset order.
    """
    dtype = dtype or ("float32" if target == "gpu" and sys.platform == "darwin" else "float64")
    fg, dim, data = _chain_graph(model, datasets)
    so, info = build_chain_library(fg, name, dim, dtype, target=target, data=data)
    return ChainModel(so, name, info)


class ChainModel:
    """A many-chain library loaded for use: ``start(q)``, ``step(...)``, ``positions()``."""

    def __init__(self, so, name, info):
        self.dim, self.work, self.dtype = info["dim"], info["work"], np.dtype(info["dtype"])
        self.datasets = np.atleast_2d(info["fdata"]).shape[0]
        self._fdata = np.ascontiguousarray(info["fdata"] if info["fdata"].size else np.zeros(self.datasets, self.dtype))
        self._idata = np.ascontiguousarray(info["idata"] if info["idata"].size else np.zeros(self.datasets, np.int32))
        L = self._lib = ctypes.CDLL(str(so))
        real = ctypes.c_float if self.dtype == np.float32 else ctypes.c_double
        f = lambda s: getattr(L, f"{name}_mc_{s}")  # noqa: E731
        self._init, self._set, self._step, self._get, self._div, self._free, self._sync = (
            f(s) for s in ("init", "set_state", "step", "get", "divergent", "free", "sync"))
        self._init.restype = ctypes.c_void_p
        self._init.argtypes = [ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p]
        self._set.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self._step.argtypes = [ctypes.c_void_p, real, ctypes.c_int32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
                               ctypes.c_int32, ctypes.c_void_p]
        self._get.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p]
        self._div.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self._free.argtypes = [ctypes.c_void_p]
        self._sync.argtypes = [ctypes.c_void_p]
        self._h, self.chains, self._mass, self._tuning = None, 0, None, None
        self._pending = []  # keep async copies alive through the next synchronization

    def start(self, q):
        """Put one chain at each row of ``q`` (chains x dim); clears the divergence counts."""
        q = np.ascontiguousarray(q, self.dtype)
        if q.ndim != 2 or q.shape[1] != self.dim:
            raise ValueError(f"expected (chains, {self.dim}) positions, got {q.shape}")
        if not 0 < len(q) < 2**31 or len(q) % self.datasets:
            raise ValueError(f"expected a positive equal number of chains for each of {self.datasets} datasets")
        if self._h is None or q.shape[0] != self.chains:
            self.close()
            self.chains = q.shape[0]
            self._h = self._init(self.chains, self.datasets, self._fdata.ctypes.data, self._idata.ctypes.data)
            if not self._h:
                raise RuntimeError("no GPU context")
        if self._set(self._h, q.ctypes.data):
            raise RuntimeError("GPU launch failed")
        self._pending.clear()

    def step(self, eps, n_leapfrog, iteration, seed, inv_mass, count_divergent=False, resend=False):
        """Enqueue one HMC transition of every chain (returns before the GPU is done). With
        ``count_divergent`` each chain counts its divergent transitions on the device (see
        ``divergent``). The inverse mass matrix is copied to the device only when it differs
        from the one sent last (issue #63), or always with ``resend=True``. With multiple
        datasets, eps, n_leapfrog and inv_mass may each have a leading dataset axis."""
        if not self._h:
            raise RuntimeError("call start before step")
        m = np.broadcast_to(np.asarray(inv_mass, self.dtype), (self.datasets, self.dim))
        tuning_ptr = None
        if self.datasets > 1:
            tuning = np.empty((self.datasets, 2), self.dtype)
            tuning[:, 0], tuning[:, 1] = eps, n_leapfrog
            if resend or not np.array_equal(tuning, self._tuning):
                self._tuning = tuning
                self._pending.append(tuning)
                tuning_ptr = tuning.ctypes.data
            eps, n_leapfrog = 0, 0  # per-dataset values on device
        else:
            eps, n_leapfrog = np.asarray(eps).item(), np.asarray(n_leapfrog).item()
        if not resend and self._mass is not None and np.array_equal(m, self._mass):
            ptr = None
        else:
            self._mass = m.copy()          # kept alive: the copy to the device may run later
            self._pending.append(self._mass)
            ptr = self._mass.ctypes.data
        if self._step(self._h, float(eps), int(n_leapfrog), int(iteration), int(seed) & 0xFFFFFFFF, ptr,
                      int(bool(count_divergent)), tuning_ptr):
            raise RuntimeError("GPU launch failed")

    def sync(self):
        """Wait until the GPU has finished the enqueued work."""
        if self._sync(self._h):
            raise RuntimeError("GPU synchronize failed")
        self._pending.clear()

    def divergent(self):
        """Divergent transitions per chain since ``start``, among those stepped with
        ``count_divergent``: the trajectory left the support, or its energy error was not finite
        or above 1000."""
        out = np.empty(self.chains, np.int32)
        if self._div(self._h, out.ctypes.data):
            raise RuntimeError("GPU copy failed")
        self._pending.clear()
        return out

    def _read(self, which, shape, out=None):
        out = np.empty(shape, self.dtype) if out is None else out
        if out.shape != shape or out.dtype != self.dtype or not out.flags.c_contiguous or not out.flags.writeable:
            raise ValueError(f"expected a writable contiguous {self.dtype} output of shape {shape}")
        if self._get(self._h, which, out.ctypes.data):
            raise RuntimeError("GPU copy failed")
        self._pending.clear()
        return out

    def positions(self, out=None):
        return self._read(0, (self.chains, self.dim), out)

    def accept(self):
        return self._read(1, (self.chains,))

    def logp(self):
        """logp at each chain's position (not finite where the model rejects the point)."""
        return self._read(2, (self.chains,))

    def logp_grad(self, q):
        """logp and gradient at every row of ``q``, evaluated on the device."""
        self.start(q)
        w = self._read(3, (self.chains, self.work))
        return self.logp(), w[:, 2 * self.dim:3 * self.dim].copy()

    def close(self):
        if self._h:
            if self._pending:
                self.sync()
            self._free(self._h)
            self._h = None
            self._mass = self._tuning = None

    def __del__(self):
        # Finalization can run after a constructor error or device shutdown.
        with contextlib.suppress(AttributeError, RuntimeError, OSError):
            self.close()


def sample_chains(model, chains=1024, tune=300, draws=200, *, seed=1, dtype=None, target_accept=0.8,
                  path_length=1.5, max_leapfrog=64, name=None, start=None, return_inferencedata=False,
                  datasets=None, target="gpu"):
    """Sample a PyMC model with many HMC chains on the GPU.

    Returns ``(draws, info)``: ``draws`` is a (chains, draws, dim) float64 array in the
    unconstrained space, in the order of ``model.value_vars``; ``info`` has the adapted step size,
    the inverse mass matrix, timings, the mean acceptance and ``n_divergent``, the number of
    divergent transitions after warmup summed over chains (``divergent_per_chain`` has the
    counts per chain). A transition is divergent when its trajectory leaves the support or its
    energy error is not finite or above 1000; it is counted on the device, with no extra copy
    per transition. ``path_length`` is the trajectory length in units of the adapted scale of
    each parameter.

    With ``return_inferencedata=True`` the first element is an ArviZ DataTree laid out like
    ``sample``'s instead (constrained values, deterministics). That conversion evaluates the
    model once per draw on the CPU, which for a million draws takes longer than the sampling.

    To fit many equal-size datasets at once, pass ``datasets={"y": ys, ...}`` with one extra
    leading axis on each named pm.Data array. ``chains`` is then per dataset, the result has
    shape (datasets, chains, draws, dim), and adaptation and diagnostics are per dataset.
    ``start`` may also have a leading dataset axis. Batched draws are unconstrained only.
    ``target="cpu"`` runs the same generated kernels on the CPU for testing.
    """
    from .sample import _needs_freeze, _symbol, initial_point, raw_to_datatree
    source = model
    batched = datasets is not None
    if batched and return_inferencedata:
        raise ValueError("datasets returns unconstrained draws only; pass return_inferencedata=False")
    if batched and chains < 2:
        raise ValueError("mass adaptation requires at least two chains per dataset")
    if not batched and _needs_freeze(model):
        from pymc.model.transform.optimization import freeze_dims_and_data
        model = freeze_dims_and_data(model)
    cm = compile_model_chains(model, name or f"{_symbol(model)}_mc", dtype, target=target, datasets=datasets)
    dt, D, groups = cm.dtype, cm.dim, cm.datasets
    total = groups * chains
    rng = np.random.default_rng(seed)
    x0 = initial_point(model) if start is None else np.asarray(start, np.float64)
    x0 = np.broadcast_to(x0, (groups, D))
    q = (x0[:, None, :] + rng.uniform(-1, 1, size=(groups, chains, D))).astype(dt).reshape(total, D)

    def mean_accept():
        return cm.accept().reshape(groups, chains).mean(axis=1).astype(np.float64)

    try:
        cm.start(q)
        lp = cm.logp()
        bad = ~np.isfinite(lp)
        for _ in range(20):                       # redraw starting points the model rejects
            if not bad.any():
                break
            centers = x0[np.flatnonzero(bad) // chains]
            q[bad] = (centers + rng.uniform(-1, 1, size=centers.shape)).astype(dt)
            cm.start(q)
            bad = ~np.isfinite(cm.logp())
        if bad.any():
            failed = np.unique(np.flatnonzero(bad) // chains)
            where = f" in datasets {failed.tolist()}" if batched else ""
            raise RuntimeError(f"{int(bad.sum())} of {total} chains have no valid starting point{where}")
        inv_mass = np.ones((groups, D), dt)
        log_eps, it = np.full(groups, np.log(0.05)), 0

        def n_leap():
            return np.clip(np.rint(path_length / np.exp(log_eps)), 1, max_leapfrog).astype(int)

        def find_step_size(log_eps, it):
            # double or halve the step size with one-leapfrog transitions until the mean
            # acceptance crosses the target; returns the last one at or above it. These are real
            # transitions, so they also move the chains.
            above = None
            searching = np.ones(groups, bool)
            for _ in range(12):
                cm.step(np.exp(log_eps), 1, it, seed, inv_mass)
                it += 1
                now = mean_accept() > target_accept
                if above is not None:
                    # Hold each group's step size once it crosses the target. Its chains
                    # continue taking valid one-step transitions while other groups search.
                    crossed = searching & (now != above)
                    log_eps[crossed & ~now] -= np.log(2)
                    searching[crossed] = False
                    if not searching.any():
                        break
                above = now
                log_eps[searching] += np.where(now[searching], np.log(2), -np.log(2))
            return log_eps, it

        # The mass matrix is re-estimated from the spread of the chains early and often: with
        # thousands of chains the spread is a usable estimate after a few transitions, and until
        # the first estimate the scale of each parameter is unknown, so the step size is set by
        # the narrowest one and trajectories are capped at 8 leapfrog steps.
        mass_updates = sorted({int(tune * f) for f in (0.05, 0.1, 0.2, 0.35, 0.5, 0.7)})
        first_update = mass_updates[0]
        t0 = time.perf_counter()
        log_eps, it = find_step_size(log_eps, it)
        since, warm_leap = 0, np.zeros(groups, int)
        for w in range(tune):
            L = np.minimum(n_leap(), 8) if w <= first_update else n_leap()
            cm.step(np.exp(log_eps), L, it, seed, inv_mass)
            it += 1
            warm_leap += L
            # step size: stochastic approximation toward the target mean acceptance, restarted
            # whenever the mass matrix changes (the right step size changes with it)
            log_eps += (mean_accept() - target_accept) * 2.0 / (since + 10) ** 0.6
            since += 1
            if w in mass_updates:
                # diagonal mass matrix from the spread of the chains themselves
                positions = cm.positions().reshape(groups, chains, D)
                inv_mass = np.maximum(positions.var(axis=1, dtype=np.float64), 1e-10).astype(dt)
                since = 0
                log_eps, it = find_step_size(log_eps, it)
        warm_s = time.perf_counter() - t0
        warm_steps = it
        eps, L = np.exp(log_eps), n_leap()
        out = np.empty((draws, total, D), dt)
        acc = np.zeros(groups)
        t0 = time.perf_counter()
        for d in range(draws):
            cm.step(eps, L, it, seed, inv_mass, count_divergent=True)
            it += 1
            cm.positions(out[d])
            if d % 10 == 0:
                acc += mean_accept()
        div = cm.divergent().reshape(groups, chains)
        draw_s = time.perf_counter() - t0
        U = np.ascontiguousarray(out.transpose(1, 0, 2), np.float64).reshape(groups, chains, draws, D)

        def per_dataset(values):
            return values if batched else values[0].item()

        info = {"chains": chains, "tune": tune, "draws": draws, "dim": D, "dtype": str(dt),
                    "step_size": per_dataset(eps), "n_leapfrog": per_dataset(L),
                    "mean_accept": per_dataset(acc / max(len(range(0, draws, 10)), 1)), "warmup_seconds": warm_s,
                    "warmup_transitions": warm_steps, "warmup_leapfrog_steps": per_dataset(warm_leap + warm_steps - tune),
                    "sampling_seconds": draw_s, "n_divergent": per_dataset(div.sum(axis=1)),
                    "divergent_per_chain": div if batched else div[0],
                    "inv_mass": (inv_mass if batched else inv_mass[0]).astype(np.float64).tolist()}
        if batched:
            return U, dict(info, datasets=groups)
        U, L = U[0], int(L[0])
        if not return_inferencedata:
            return U, info
        raw = {"dim": D, "sample_seconds": draw_s,
                   "chains": [{"draws": U[c], "n_draws": draws, "diverging": [False] * draws, "n_steps": [L] * draws}
                           for c in range(chains)]}
        tree = raw_to_datatree(model, raw, source_model=source, tuning_steps=tune)
        tree.attrs["sampler"] = f"many-chain HMC on the {target.upper()} (pytensor_mojo.gpu_chains)"
        tree.attrs["device"] = f"{target} ({dt})"
        tree.attrs["n_divergent"] = int(div.sum())  # per-draw flags are not recorded on the device
        return tree, info
    finally:
        cm.close()
