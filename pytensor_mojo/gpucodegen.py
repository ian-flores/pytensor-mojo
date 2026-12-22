"""GPU code generation for large data: run a model's fused data loops on the GPU.

The CPU generator (``ndcodegen``) turns the per-row work of a model into fused loops. Here each
long loop becomes a GPU kernel: every GPU thread runs the scalar loop body over a chunk of rows
and writes its partial sums (added on the device first when there are many, see
``DEVICE_REDUCE_MIN``); the host adds them in float64 and carries on with the rest
of the generated code unchanged. Array constants (the data) live on the device, repacked so that
everything a row reads is adjacent (one row-major table per loop, with identical columns stored
once); per call the host uploads the loop's scalar inputs.

What a loop may do:

* accumulate (sums, column dots, all());
* look up a group value, ``a[idx]`` or ``A[i, j]`` with constant indices, and scatter-add the
  matching gradient. The rows are sorted by group on the device and cut into chunks that never
  cross a group boundary, so a lookup is one value per GPU thread and a scatter-add is one more
  partial sum that the host adds to its group;
* store one value per row. The array stays on the device for the loops that read it next and is
  copied back only if host code reads it (a gradient with one entry per row, for example);
* read a host array row by row (the parameter vector of a model with one parameter per row):
  it is uploaded on every call;
* call the math functions of ``gpu_math``.

Loops shorter than ``MIN_ROWS``, of dynamic length, or needing anything else stay on the CPU,
and ``info["kept_on_cpu"]`` says why. Experimental; see issue #56. ``gpu_chains`` is the other
GPU path: many chains of a small model.
"""
from __future__ import annotations

import hashlib
import os
import re
import subprocess

import numpy as np

from . import gpu_math
from . import mojo_math as mm
from . import ndcodegen as nd
from ._paths import (
    atomic_write_text,
    build_hint,
    find_mojo,
    gpu_build_flags,
    gpu_source_digest,
    lib_name,
    mojo_env,
    source_digest,
)

CHUNK = 256      # rows per GPU thread: fewer, larger chunks mean less to copy back
BLOCK = 256
MIN_ROWS = 2048  # shorter loops are not worth a launch
MIN_CHUNK = 16   # refuse group lookups that leave fewer rows than this per GPU thread on average
# Add the partial sums on the device when a loop has at least this many (threads x partials):
# below it the second launch costs more than copying the partials back (issue #63, Apple M1 Pro).
DEVICE_REDUCE_MIN = 2048

# Stages of one GPU loop timed by a library built with ``profile=True`` (issue #63). Each GPU
# stage ends with a synchronize, so a profiled call is slower than a plain one.
STAGES = ("pack_params", "h2d_params", "pack_rows", "h2d_rows", "kernel", "device_reduce",
          "d2h_partials", "d2h_rows", "copy_out", "host_reduce", "unpack_rows")


class NotGpu(Exception):
    """This loop stays on the CPU; the message says why."""


# ---------------------------------------------------------------------- targets
# Every kernel is emitted once, as ``<kernel>_body`` taking the block index, the block size and
# the thread index as plain Int arguments (g_bx, g_bd, g_tx), plus one thin wrapper per target:
#
# * "gpu" (the default): ``<kernel>`` passes the GPU's intrinsics to the body and is launched
#   with ``ctx.enqueue_function``;
# * "cpu": ``<kernel>_cpu`` loops over every block and thread and calls the body in turn. The
#   source imports CPU_PRELUDE instead of ``max.gpu``: stand-ins for the device context and
#   buffers on host memory, copies are memcpy, synchronize does nothing.
#
# The CPU target is a testing device (CONTRIBUTING.md, "Testing the GPU paths"): it runs the
# kernel logic in float64 on any machine with only ``mojo``, so kernels can be checked without a
# float64 GPU. It runs no device code, copies, driver calls or asynchrony.
TARGETS = ("gpu", "cpu")
_KERNEL_INDEX = "g_bx: Int, g_bd: Int, g_tx: Int"

# Constructs a sequential loop over the threads of a launch cannot run as the GPU does: threads
# waiting for each other (barriers), memory shared by the threads of a block, atomics and warp
# operations, or a body reading the GPU's thread index itself instead of g_bx, g_bd, g_tx.
_NOT_SEQUENTIAL = re.compile(
    r"\b(barrier|syncwarp|named_barrier|mbarrier\w*|async_copy\w*|AddressSpace|SHARED|shared|"
    r"stack_allocation|Atomic|atomic\w*|warp|shuffle\w*|lane_id|block_idx|thread_idx|block_dim|"
    r"grid_dim|global_idx|cluster\w*)\b")

CPU_PRELUDE = '''
# ---- CPU target (testing only): host stand-ins for the device context and buffers this code uses.
# A launch is a loop over blocks and threads (the <kernel>_cpu wrappers), so nothing runs
# asynchronously: synchronize has nothing to wait for and a copy is a memcpy.
from std.memory import unsafe_memcpy as _cpu_memcpy


struct _CpuBuffer[dt: DType](Movable):
    # owns n values (at least one) of host memory, released when the buffer is destroyed
    var p: Pointer[Scalar[Self.dt], MutUntrackedOrigin]
    var n: Int

    def __init__(out self, n: Int):
        self.n = n
        self.p = unsafe_alloc[Scalar[Self.dt]](max(n, 1))

    def __deinit__(deinit self):
        self.p.unsafe_free()

    def unsafe_ptr(self) -> Pointer[Scalar[Self.dt], MutAnyOrigin]:
        return Pointer[Scalar[Self.dt], MutAnyOrigin](unsafe_from_address=Int(self.p))

    def enqueue_copy_from(self, src: _CpuBuffer[Self.dt]):
        _cpu_memcpy(dest=self.unsafe_ptr(), src=src.unsafe_ptr(), count=self.n)

    def enqueue_copy_from(self, src: Pointer[Scalar[Self.dt], _]):
        _cpu_memcpy(dest=self.unsafe_ptr(), src=Pointer[Scalar[Self.dt], MutAnyOrigin](unsafe_from_address=Int(src)),
                    count=self.n)

    def enqueue_copy_to(self, dst: _CpuBuffer[Self.dt]):
        _cpu_memcpy(dest=dst.unsafe_ptr(), src=self.unsafe_ptr(), count=self.n)

    def enqueue_copy_to(self, dst: Pointer[Scalar[Self.dt], _]):
        _cpu_memcpy(dest=Pointer[Scalar[Self.dt], MutAnyOrigin](unsafe_from_address=Int(dst)), src=self.unsafe_ptr(),
                    count=self.n)


struct _CpuContext(Movable):
    def __init__(out self):
        pass

    def enqueue_create_buffer[dt: DType](self, n: Int) -> _CpuBuffer[dt]:
        return _CpuBuffer[dt](n)

    def enqueue_create_host_buffer[dt: DType](self, n: Int) -> _CpuBuffer[dt]:
        return _CpuBuffer[dt](n)

    def synchronize(self):
        pass


comptime DeviceContext = _CpuContext
comptime DeviceBuffer = _CpuBuffer
comptime HostBuffer = _CpuBuffer
'''


def check_target(target):
    if target not in TARGETS:
        raise ValueError(f"target must be one of {TARGETS}, got {target!r}")


def check_sequential(what, text):
    """Refuse code that a sequential loop over the threads of a launch would run differently
    from the GPU (the CPU target)."""
    m = _NOT_SEQUENTIAL.search(re.sub(r"#.*", "", text))
    if m:
        raise NotImplementedError(
            f"CPU target: {what} uses {m.group(1)!r}; the CPU target runs the threads of a launch one "
            "after another, which cannot honour barriers, shared memory, atomics or warp operations")


def target_imports(target):
    """What the generated source imports for the device API: ``max.gpu`` or the CPU stand-ins."""
    if target == "gpu":
        return ("from max.gpu import thread_idx, block_idx, block_dim\n"
                "from max.gpu.host import DeviceContext, DeviceBuffer, HostBuffer\n")
    return CPU_PRELUDE


def kernel_source(name, params, body, target):
    """Kernel ``name`` for ``target``: the shared body and that target's wrapper.

    ``params`` are the kernel's parameters (``"x: Pointer[...]"``); ``body`` its lines, indented
    by four spaces, which read the launch position only through ``g_bx`` (block index), ``g_bd``
    (block size) and ``g_tx`` (thread index in the block).
    """
    text = "\n".join(body)
    if target == "cpu":
        check_sequential(f"kernel {name}", text)
    args = ", ".join(p.split(":")[0].strip() for p in params)
    out = ["@always_inline", f"def {name}_body({', '.join(params)}, {_KERNEL_INDEX}):", text, "", ""]
    if target == "gpu":
        out += [f"def {name}({', '.join(params)}):",
                f"    {name}_body({args}, Int(block_idx.x), Int(block_dim.x), Int(thread_idx.x))"]
    else:
        out += [f"def {name}_cpu({', '.join(params)}, g_grid: Int, g_block: Int):",
                "    for g_b in range(g_grid):",
                "        for g_t in range(g_block):",
                f"            {name}_body({args}, g_b, g_block, g_t)"]
    return "\n".join(out) + "\n"


def launch(target, ctx, name, args, grid, block):
    """One launch of kernel ``name`` over ``grid`` blocks of ``block`` threads."""
    if target == "gpu":
        return f"{ctx}.enqueue_function[{name}]({args}, grid_dim={grid}, block_dim={block})"
    return f"{name}_cpu({args}, {grid}, {block})"


def library_key(src, target):
    """Cache stem and ``mojo build`` arguments of a generated library for ``target``.

    The GPU target keys by `gpu_source_digest` and builds with `gpu_build_flags` (so
    ``PYTENSOR_MOJO_GPU_TARGET`` applies). The CPU target ignores that variable: its source
    imports no GPU code, there is no accelerator to target, and it is built for this machine's
    CPU like any CPU library; its file names carry ``cpu`` so it never shares a cache entry with
    a GPU build of the same model.
    """
    if target == "gpu":
        return gpu_source_digest(src), gpu_build_flags()
    return "cpu_" + source_digest(src), []


def build_library(src, stem, target):
    """Write and build generated GPU-path source into the cache: ``(so, src_path)``."""
    digest, flags = library_key(src, target)
    nd.CACHE.mkdir(parents=True, exist_ok=True)
    so = nd.CACHE / lib_name(f"{stem}_{digest}")
    srcf = nd.CACHE / f"{stem}_{digest}.mojo"
    if not so.exists():
        atomic_write_text(srcf, src)
        mojo = find_mojo()
        tmp = so.with_name(f"{so.name}.{os.getpid()}.tmp")
        r = subprocess.run([mojo, "build", str(srcf), "--emit", "shared-lib", "-o", str(tmp), *flags],
                           check=False, capture_output=True, text=True, env=mojo_env(mojo))
        if r.returncode == 0 and tmp.exists():
            os.replace(tmp, so)
        if r.returncode != 0 or not so.exists():
            raise RuntimeError(f"mojo build failed for {srcf}:\n{r.stdout[-4000:]}\n{r.stderr[-4000:]}"
                               + build_hint(r.stdout + r.stderr))
    return so, srcf


def _prelude_defs():
    return set(re.findall(r"^def (\w+)", nd.HEADER + mm.prelude(), flags=re.MULTILINE))


def _rewrite_loads(line):
    """``p.unsafe_offset(E).unsafe_load[width=1]()`` -> ``p[unsafe_offset=E]`` (E may nest parens)."""
    key = ".unsafe_offset("
    out, i = "", 0
    while True:
        j = line.find(key, i)
        if j < 0:
            return out + line[i:]
        k, depth = j + len(key), 1
        while depth:
            depth += {"(": 1, ")": -1}.get(line[k], 0)
            k += 1
        tail = ".unsafe_load[width=1]()"
        if line.startswith(tail, k):
            out += line[i:j] + "[unsafe_offset=" + line[j + len(key):k - 1] + "]"
            i = k + len(tail)
        else:
            out += line[i:k]
            i = k


class GpuCodegen(nd.Codegen):
    def __init__(self, fgraph, name, dtype="float64", chunk=CHUNK, min_rows=MIN_ROWS, *, profile=False,
                 device_reduce=None, host_buffers=True, target="gpu"):
        super().__init__(fgraph, name, nd.W)
        check_target(target)
        self.profile, self.device_reduce, self.host_buffers = profile, device_reduce, host_buffers
        self.target = target
        self.narrow_steps = False        # loops are rewritten by pattern: keep the classic shape
        self.T = {"float32": "Float32", "float64": "Float64"}[dtype]
        self.gdt = f"DType.{dtype}"
        self.chunk, self.min_rows = chunk, min_rows
        self.kernels = []        # dicts: id, source, slots, n_scalars, n_threads, n_partials, ...
        self.extra = []          # int64 tables appended to the data buffer (row order, chunks)
        self.kept_on_cpu = []    # reasons
        self.dev = {}            # arrays stored by a GPU loop: name -> kernel, slot, ...
        self._perms = {}         # kernel id -> row order (None: as in the model)
        self._prelude = _prelude_defs()

    def fused_loop(self, p):
        start = len(self.lines)
        super().fused_loop(p)
        try:
            self._to_gpu(start)
        except NotGpu as e:
            self.kept_on_cpu.append(str(e))

    def _lookups(self, body, iv):
        """Take group lookups and scatter-adds out of the scalar loop body.

        ``g = src[idx[i]]`` becomes a read of the chunk's group value and ``tgt[idx[i]] += v`` a
        partial sum ``gsk``; returns the body, ``(host expression of element g_j, j)`` per lookup, ``(tgt, j)`` per
        scatter-add and the index constants, ``j`` counting those.
        """
        out, gathers, scatters, idx = [], [], [], []

        def slot(name):
            if name not in idx:
                idx.append(name)
            return idx.index(name)

        i = 0
        while i < len(body):
            three = body[i:i + 3]
            if len(three) == 3:
                m0 = re.fullmatch(r"var (g\d+) = SIMD\[DType\.float64, 1\]\(\)", three[0])
                m2 = re.fullmatch(rf"    (\w+)\[l\] = (\w+)\[unsafe_offset=(?:(\d+) \+ )?Int\((\w+)\[unsafe_offset=\({iv} \+ l\)\]\)\]", three[2])
                if m0 and m2 and three[1] == "comptime for l in range(1):" and m2.group(1) == m0.group(1):
                    j = slot(m2.group(4))
                    key = (f"{m2.group(2)}[unsafe_offset={m2.group(3) or 0} + g_j]", j)
                    if key not in gathers:
                        gathers.append(key)
                    out.append(f"var {m0.group(1)} = SIMD[DType.float64, 1](gsc[unsafe_offset="
                               f"__GOFF{gathers.index(key)}__ + gq{j}])")
                    i += 3
                    continue
                m1 = re.fullmatch(rf"    var q = Int\((\w+)\[unsafe_offset=\({iv} \+ l\)\]\)", three[1])
                m2 = re.fullmatch(r"    (\w+)\[unsafe_offset=q\] \+= (\w+)\[l\]", three[2])
                if m1 and m2 and three[0] == "comptime for l in range(1):":
                    scatters.append((m2.group(1), slot(m1.group(1))))
                    out.append(f"gsk{len(scatters) - 1} = gsk{len(scatters) - 1} + {m2.group(2)}[0]")
                    i += 3
                    continue
            out.append(body[i])
            i += 1
        return out, gathers, scatters, idx

    def _chunks(self, idx_names, host, n):
        """Sort the rows by group and cut them into chunks of at most ``chunk`` rows within a group.

        Returns the row order, the chunk starts (one more than chunks) and each chunk's groups.
        """
        nin = len(self.fg.inputs)
        cols = []
        for name in idx_names:
            m = re.fullmatch(r"_pi64\(tab, (\d+)\)", host.get(name, ""))
            if not m:
                raise NotGpu(f"lookup index {name} is not a constant")
            a = np.asarray(self.consts[int(m.group(1)) - nin].data)
            if a.ndim != 1 or a.size != n or a.min() < 0:
                raise NotGpu(f"lookup index {name} is not one non-negative index per row")
            cols.append(a.astype(np.int64))
        keys = np.stack(cols, axis=1)
        perm = np.lexsort(keys.T[::-1]).astype(np.int64)
        keys = keys[perm]
        new = np.r_[True, np.any(keys[1:] != keys[:-1], axis=1)]
        run_start = np.maximum.accumulate(np.where(new, np.arange(n), 0))
        starts = np.flatnonzero(new | ((np.arange(n) - run_start) % self.chunk == 0))
        if n // len(starts) < MIN_CHUNK:
            raise NotGpu(f"group lookups leave {n / len(starts):.1f} rows per GPU thread")
        return perm, np.r_[starts, n].astype(np.int64), keys[starts]

    @staticmethod
    def _offset(expr, iv):
        """The constant ``c`` of a row access ``c + i`` (as the CPU generator writes it), or None."""
        if expr == iv:
            return 0
        m = re.fullmatch(rf"(\d+) \+ {iv}", expr)
        if m:
            return int(m.group(1))
        m = re.fullmatch(rf"\((\d+)\) \* \((\d+)\) \+ {iv}", expr)
        return int(m.group(1)) * int(m.group(2)) if m else None

    def _arrays(self, kb, consts, uploads, devs, iv, n, perm):
        """Point every array read of the loop body at device memory.

        Constants: the CPU loop reads ``b[c * n + i]``, column ``c`` of a constant, far from
        column ``c + 1``. On the device each row's values sit together, ``gdat[i * R + slot]``,
        and columns with equal contents (the data matrix appears once for the mean and once for
        the gradient) share a slot. Host arrays (the parameter vector, arrays a CPU loop wrote)
        are uploaded on every call into ``gup``, laid out the same way. Arrays an earlier GPU
        loop stored are read where that loop left them, through a row map when the two loops
        visit the rows in different orders.

        Returns the body, the constant slots ``(table index, column)``, the uploads
        ``(name, offset)`` and the earlier kernels read ``{kernel id: row map or None}``.
        """
        nin = len(self.fg.inputs)
        tabk = dict(consts)
        flat = {}
        slots, seen, ups, srcs, pending = [], {}, [], {}, []
        names = list(tabk) + list(uploads) + list(devs)
        if not names:
            return kb, slots, ups, srcs
        pat = re.compile(r"\b({})\[unsafe_offset=".format("|".join(map(re.escape, names))))

        def place(name, expr):
            off = self._offset(expr, iv)
            if off is None:
                raise NotGpu(f"loop reads {name} at {expr}, not at a row offset")
            if name in devs:
                d = self.dev[name]
                if off:
                    raise NotGpu(f"loop reads {name} at {expr}, not at a row offset")
                A = d["kid"]
                if A not in srcs:
                    pa = self._perms.get(A)
                    same = (pa is None and perm is None) or (pa is not None and perm is not None and np.array_equal(pa, perm))
                    if same:
                        srcs[A] = None
                    else:
                        pos = np.arange(n, dtype=np.int64)
                        if pa is not None:
                            pos = np.empty(n, dtype=np.int64)
                            pos[pa] = np.arange(n)
                        srcs[A] = pos if perm is None else pos[perm]
                row = iv if srcs[A] is None else f"Int(gmap{A}[unsafe_offset={iv}])"
                return f"gin{A}[unsafe_offset={row} * {d['K']} + {d['slot']}]"
            if name in uploads:
                if (name, off) not in ups:
                    ups.append((name, off))
                return f"gup[unsafe_offset={iv} * __U__ + {ups.index((name, off))}]"
            if off % n:
                raise NotGpu(f"loop reads {name} at {expr}, not at a row offset")
            c, k = off // n, tabk[name]
            if k not in flat:
                v = self.consts[k - nin]
                a = nd.const_array(v, self.const_order.get(v, "C"), self.const_dtype[v])
                flat[k] = np.asarray(a, dtype=np.float64).ravel(order="K")
            col = flat[k][c * n:(c + 1) * n]
            if col.size != n:
                raise NotGpu(f"loop reads {name} past its end")
            key = hashlib.sha256(col.tobytes()).digest()
            if key not in seen:
                seen[key] = len(slots)
                slots.append((k, c))
            return f"gdat[unsafe_offset={iv} * __R__ + {seen[key]}]"

        out = []
        for ln in kb:
            res, i = "", 0
            while True:
                m = pat.search(ln, i)
                if not m:
                    res += ln[i:]
                    break
                j, depth = m.end(), 1
                while depth:
                    depth += {"[": 1, "]": -1}.get(ln[j], 0)
                    j += 1
                pending.append((m.group(1), ln[m.end():j - 1]))
                res += ln[i:m.start()] + f"__A{len(pending) - 1}__"
                i = j
            out.append(res)
        done = [place(name, expr) for name, expr in pending]
        out = [re.sub(r"__A(\d+)__", lambda m: done[int(m.group(1))], ln)
               .replace("__R__", str(len(slots))).replace("__U__", str(len(ups))) for ln in out]
        return out, slots, ups, srcs

    # ------------------------------------------------------------------ one loop
    def _to_gpu(self, start):
        seg = self.lines[start:]
        a = next((i for i, ln in enumerate(seg) if re.match(r"\s*while i\d+ \+ W <= .+:$", ln)), None)
        if a is None:
            raise NotGpu("no fused loop found")
        m = re.match(r"(\s*)while (i\d+) \+ W <= (.+):$", seg[a])
        ind, iv, n = m.group(1), m.group(2), m.group(3)
        if not n.isdigit() or int(n) < self.min_rows:
            raise NotGpu(f"loop of length {n}: too short or not static")
        if seg[a - 1].strip() != f"var {iv} = 0":
            raise NotGpu("unexpected loop preamble")
        w_end = next(i for i in range(a + 1, len(seg)) if seg[i] == f"{ind}    {iv} += W")
        b = next((i for i in range(w_end + 1, min(w_end + 12, len(seg))) if seg[i] == f"{ind}while {iv} < {n}:"), None)
        between = seg[w_end + 1:b] if b else [""]
        if any(not re.match(r"\s*(if rq\d+ >= 0:|\w+\[unsafe_offset=rq\d+\] \+= ra\d+\.reduce_add\(\))$", ln)
               for ln in between):
            raise NotGpu("unexpected code between the vector loop and its tail")
        c = next(i for i in range(b + 1, len(seg)) if seg[i] == f"{ind}    {iv} += 1")
        body = [_rewrite_loads(ln[len(ind) + 4:]) for ln in seg[b + 1:c]]
        body, gathers, scatters, idx_names = self._lookups(body, iv)

        host = {}
        for ln in self.lines[:start + a - 1]:
            d = re.match(r"\s*var (\w+) = (.*)$", ln)
            if d:
                host[d.group(1)] = d.group(2)
        # stores of one value per row: they stay on the device (gout)
        stores = []
        for q, ln in enumerate(body):
            d = re.fullmatch(rf"(\w+)\[unsafe_offset={iv}\] = (.+)", ln)
            if d and host.get(d.group(1), "").startswith("arena.unsafe_offset("):
                if d.group(1) in stores:
                    raise NotGpu(f"loop stores {d.group(1)} twice")
                stores.append(d.group(1))
                body[q] = f"gout[unsafe_offset={iv} * __K__ + {len(stores) - 1}] = {d.group(2)}"
        body = [ln.replace("__K__", str(len(stores))) for ln in body]
        text = "\n".join(body)
        tokens = set(re.findall(r"\b[A-Za-z_]\w*\b", text))
        local = set(re.findall(r"^\s*var (\w+)", text, flags=re.MULTILINE))
        sums = [x for x in dict.fromkeys(re.findall(r"^(\w+) \+= ", text, flags=re.MULTILINE)) if x not in local]
        ands = [x for x in dict.fromkeys(re.findall(r"^(\w+) = \1 and ", text, flags=re.MULTILINE)) if x not in local]
        if re.search(r"^\s*(?!gout\[)\w+(\[|\.unsafe_offset\().*\)? = |unsafe_store", text, flags=re.MULTILINE):
            raise NotGpu("loop stores an array output that is not one value per row")
        for bad in ("arena", "tab", "shp", "status"):
            if bad in tokens:
                raise NotGpu(f"loop body uses {bad}")
        try:
            body = [gpu_math.rewrite_calls(ln, self._prelude) for ln in body]
        except gpu_math.NoDeviceFunction as e:
            raise NotGpu(f"no device implementation of {e}")
        nin = len(self.fg.inputs)
        n_int = int(n)
        bufs, uploads, devs, scalars = [], [], [], []
        for t in sorted(tokens & set(host) - local - set(sums) - set(ands) - {iv}):
            rhs = host[t]
            if rhs.startswith("_p64(tab, "):
                k = int(rhs[len("_p64(tab, "):-1])
                if k < nin:
                    uploads.append(t)
                else:
                    bufs.append((t, k))
            elif rhs.startswith("arena.unsafe_offset("):
                if t in stores:
                    raise NotGpu(f"loop reads {t}, which it also stores")
                (devs if t in self.dev and self.dev[t]["rows"] == n_int else uploads).append(t)
            elif rhs.startswith("_pi64(") or "arena" in rhs or "unsafe_alloc" in rhs:
                raise NotGpu(f"loop reads {t}, which is not a float64 array")
            elif rhs.startswith(("Int(", "SIMD[DType.bool", "True", "False")):
                raise NotGpu(f"loop reads the non-float scalar {t}")
            else:
                scalars.append(t)

        kid = len(self.kernels)
        T = self.T
        nt = (n_int + self.chunk - 1) // self.chunk
        J = len(idx_names)
        keys = perm = x_perm = None
        if J:
            perm, starts, keys = self._chunks(idx_names, host, n_int)
            nt = len(starts) - 1
        P = len(sums) + len(ands) + len(scatters)
        # gathered host arrays ride in the scalar buffer, after the scalars
        goff, ns = [], len(scalars)
        for src, j in gathers:
            goff.append(ns)
            ns += int(keys[:, j].max()) + 1
        body = [re.sub(r"__GOFF(\d+)__", lambda m: str(goff[int(m.group(1))]), ln) for ln in body]
        # ---- the kernel
        kb = []
        for ln in body:
            ln = ln.replace("DType.float64", self.gdt).replace("Float64", T)
            ln = re.sub(r"\b(NEG_INF|POS_INF|NAN)\b", r"G\1", ln)
            kb.append(ln)
        kb, slots, ups, srcs = self._arrays(kb, bufs, uploads, devs, iv, n_int, perm)
        # nothing below can refuse the loop: record what it leaves behind
        if J:
            x_perm = sum(a.size for a in self.extra)
            self.extra += [perm, starts, keys.ravel()]
        maps = {}
        for A, pos in srcs.items():
            if pos is not None:
                maps[A] = sum(a.size for a in self.extra)
                self.extra.append(pos)
        self._perms[kid] = perm
        for q, w in enumerate(stores):
            self.dev[w] = {"kid": kid, "slot": q, "K": len(stores), "rows": n_int}
        params = [f"gdat: Pointer[{T}, MutAnyOrigin]"] if slots else []
        params += ["gch: Pointer[Int32, MutAnyOrigin]"] if J else []
        params += [f"gup: Pointer[{T}, MutAnyOrigin]"] if ups else []
        for A in srcs:
            params += [f"gin{A}: Pointer[{T}, MutAnyOrigin]"]
            params += [f"gmap{A}: Pointer[Int32, MutAnyOrigin]"] if A in maps else []
        params += [f"gout: Pointer[{T}, MutAnyOrigin]"] if stores else []
        params += [f"gsc: Pointer[{T}, MutAnyOrigin]", f"gres: Pointer[{T}, MutAnyOrigin]", "g_nt: Int32"]
        k = ["    var g_t = g_bx * g_bd + g_tx",
             "    if g_t >= Int(g_nt):",
             "        return"]
        k += [f"    var {s} = gsc[unsafe_offset={j}]" for j, s in enumerate(scalars)]
        k += [f"    var {s} = {T}(0)" for s in sums] + [f"    var {s} = True" for s in ands]
        k += [f"    var gsk{m} = {T}(0)" for m in range(len(scatters))]
        if J:
            k += [f"    var {iv} = Int(gch[unsafe_offset=g_t])",
                  "    var g_end = Int(gch[unsafe_offset=g_t + 1])"]
            k += [f"    var gq{j} = Int(gch[unsafe_offset={nt + 1} + g_t * {J} + {j}])" for j in range(J)]
        else:
            k += [f"    var {iv} = g_t * {self.chunk}",
                  f"    var g_end = min({iv} + {self.chunk}, {n_int})"]
        k += [f"    while {iv} < g_end:"]
        k += ["        " + ln for ln in kb] + [f"        {iv} += 1"]
        k += [f"    gres[unsafe_offset=g_t * {P} + {j}] = {s}" for j, s in enumerate(sums)]
        k += [f"    gres[unsafe_offset=g_t * {P} + {len(sums) + j}] = {T}(1) if {s} else {T}(0)"
              for j, s in enumerate(ands)]
        k += [f"    gres[unsafe_offset=g_t * {P} + {len(sums) + len(ands) + m}] = gsk{m}" for m in range(len(scatters))]
        # device reduction (issue #63): a second kernel folds the partial sums of each column
        # into BLOCK partials (thread t adds rows t, t + BLOCK, ...), and the host adds those in
        # float64. Only BLOCK numbers per sum come back instead of one per chunk, and the
        # float32 rounding stays that of short sums: one device total of a million-row
        # likelihood would carry an absolute error of several float32 ulps of the logp.
        # Loops with scatter-adds keep the host reduction.
        Q = len(sums) + len(ands)
        want = self.device_reduce if self.device_reduce is not None else nt * P >= DEVICE_REDUCE_MIN
        dred = bool(want and Q and not scatters)
        src = kernel_source(f"_gk{kid}", params, k, self.target)
        if dred:
            src += "\n\n" + kernel_source(
                f"_gr{kid}", [f"gres: Pointer[{T}, MutAnyOrigin]", f"gsum: Pointer[{T}, MutAnyOrigin]", "g_nt: Int32"],
                ["    var g_t = g_tx",
                 "    var g_c = g_bx",
                 f"    var g_s = {T}(0)",
                 "    var g_i = g_t",
                 "    while g_i < Int(g_nt):",
                 f"        g_s += gres[unsafe_offset=g_i * {P} + g_c]",
                 f"        g_i += {BLOCK}",
                 f"    gsum[unsafe_offset=g_c * {BLOCK} + g_t] = g_s"], self.target)
        self.kernels.append({"id": kid, "source": src, "slots": slots, "n_scalars": max(ns, 1),
                                 "n_threads": nt, "n_partials": max(P, 1), "rows": n_int, "lookups": J, "x_perm": x_perm,
                                 "uploads": len(ups), "stores": list(stores), "maps": maps, "device_reduce": Q if dred else 0})
        # ---- the host side, in place of the two loops
        g = f"gst{kid}"
        hb = "b" if self.host_buffers else "h"      # copy from/to HostBuffers or plain host memory
        row = "g_p"

        def stage(name, sync=True):
            if not self.profile:
                return []
            s = 1 + kid * len(STAGES) + STAGES.index(name)
            return ([f"    {g}[].ctx.synchronize()"] if sync else []) + [f"    _gprof({g}[].prof, {s})"]

        h = [f"var {g} = Pointer[_GpuState, MutAnyOrigin](unsafe_from_address=Int(tab[unsafe_offset=__GPU_SLOT__]))"]
        if J and (ups or stores):
            h += [f"var gperm{kid} = Pointer[Int64, MutAnyOrigin](unsafe_from_address={g}[].data + 8 * (__XBASE__ + {x_perm}))"]
            row = f"Int(gperm{kid}[unsafe_offset=g_p])"
        h += ["try:"]
        h += [f"    {g}[].prof[unsafe_offset=0] = Int64(perf_counter_ns())"] if self.profile else []
        h += [f"    {g}[].hsc{kid}[unsafe_offset={j}] = {T}({s})" for j, s in enumerate(scalars)]
        for (src, j), off in zip(gathers, goff):
            h += [f"    for g_j in range({int(keys[:, j].max()) + 1}):",
                  f"        {g}[].hsc{kid}[unsafe_offset={off} + g_j] = {T}({src})"]
        h += stage("pack_params", sync=False)
        h += [f"    {g}[].dsc{kid}.enqueue_copy_from({g}[].{hb}sc{kid})"]
        h += stage("h2d_params")
        if ups:
            h += [f"    for g_p in range({n_int}):"]
            h += [f"        {g}[].hup{kid}[unsafe_offset=g_p * {len(ups)} + {u}] = {T}({name}[unsafe_offset={off} + {row}])"
                  for u, (name, off) in enumerate(ups)]
            h += stage("pack_rows", sync=False)
            h += [f"    {g}[].dup{kid}.enqueue_copy_from({g}[].{hb}up{kid})"]
            h += stage("h2d_rows")
        args = [f"{g}[].drow{kid}.unsafe_ptr()"] if slots else []
        args += [f"{g}[].dch{kid}.unsafe_ptr()"] if J else []
        args += [f"{g}[].dup{kid}.unsafe_ptr()"] if ups else []
        for A in srcs:
            args += [f"{g}[].dout{A}.unsafe_ptr()"]
            args += [f"{g}[].dmap{kid}_{A}.unsafe_ptr()"] if A in maps else []
        args += [f"{g}[].dout{kid}.unsafe_ptr()"] if stores else []
        if scatters:
            h += [(f"    var gkeys{kid} = Pointer[Int64, MutAnyOrigin](unsafe_from_address={g}[].data + 8 * "
                  f"(__XBASE__ + {x_perm + n_int + nt + 1}))")]
        args += [f"{g}[].dsc{kid}.unsafe_ptr()", f"{g}[].dres{kid}.unsafe_ptr()", f"Int32({nt})"]
        h += ["    " + launch(self.target, f"{g}[].ctx", f"_gk{kid}", ", ".join(args), (nt + BLOCK - 1) // BLOCK, BLOCK)]
        h += stage("kernel")
        if dred:
            h += ["    " + launch(self.target, f"{g}[].ctx", f"_gr{kid}",
                                f"{g}[].dres{kid}.unsafe_ptr(), {g}[].dsum{kid}.unsafe_ptr(), Int32({nt})", Q, BLOCK)]
            h += stage("device_reduce")
            h += [f"    {g}[].dsum{kid}.enqueue_copy_to({g}[].{hb}sum{kid})"]
        else:
            h += [f"    {g}[].dres{kid}.enqueue_copy_to({g}[].{hb}res{kid})"]
        h += stage("d2h_partials")
        h += [f"    __RBCOPY{kid}__"] if stores else []
        h += stage("d2h_rows") if stores else []
        h += [] if self.profile else [f"    {g}[].ctx.synchronize()"]   # profiled: the last stage synchronized
        if self.host_buffers:
            # the CPU reads host-buffer memory slowly (uncached on Apple GPUs): one bulk copy out
            tag, size = ("sum", Q * BLOCK) if dred else ("res", nt * max(P, 1))
            h += [f"    unsafe_memcpy(dest={g}[].h{tag}{kid}, src={g}[].b{tag}{kid}.unsafe_ptr(), count={size})"]
            h += [f"    __RBMEMCPY{kid}__"] if stores else []
            h += stage("copy_out", sync=False)
        if dred:
            # an all() column holds 1 per thread that passed: true when they add up to nt
            h += [f"    var gand{kid}_{j} = Float64(0)" for j in range(len(ands))]
            h += [f"    for g_t in range({BLOCK}):"]
            h += [f"        {s} += Float64({g}[].hsum{kid}[unsafe_offset={j * BLOCK} + g_t])" for j, s in enumerate(sums)]
            h += [f"        gand{kid}_{j} += Float64({g}[].hsum{kid}[unsafe_offset={(len(sums) + j) * BLOCK} + g_t])"
                  for j in range(len(ands))]
            h += [f"    {s} = {s} and gand{kid}_{j} == Float64({nt})" for j, s in enumerate(ands)]
        else:
            h += [f"    for g_t in range({nt}):"]
            h += [f"        {s} += Float64({g}[].hres{kid}[unsafe_offset=g_t * {P} + {j}])" for j, s in enumerate(sums)]
            h += [f"        {s} = {s} and {g}[].hres{kid}[unsafe_offset=g_t * {P} + {len(sums) + j}] != {T}(0)"
                  for j, s in enumerate(ands)]
            h += [f"        {tgt}[unsafe_offset=Int(gkeys{kid}[unsafe_offset=g_t * {J} + {j}])] += "
                  f"Float64({g}[].hres{kid}[unsafe_offset=g_t * {P} + {len(sums) + len(ands) + m}])"
                  for m, (tgt, j) in enumerate(scatters)]
            h += ["        pass"] if not P else []
        h += stage("host_reduce", sync=False)
        if stores:
            h += [f"    for g_p in range({n_int}):"]
            h += [f"        __RB{kid}_{q}__ {w}[unsafe_offset={row}] = Float64({g}[].hout{kid}[unsafe_offset=g_p * {len(stores)} + {q}])"
                  for q, w in enumerate(stores)]
            h += ["        pass"]
            h += stage("unpack_rows", sync=False)
        h += ["except:", "    status = Int32(4)"]
        self.lines[start + a - 1:start + c + 1] = [ind + ln for ln in h]

    def finish(self, body):
        """Copy a stored array back to the host only when host code reads it."""
        lines = body.split("\n")
        arena = {}
        for ln in lines:
            d = re.match(r"\s*var (\w+) = (arena\.unsafe_offset\(.*\))$", ln)
            if d:
                arena.setdefault(d.group(2), set()).add(d.group(1))
        decl = {w: rhs for rhs, ws in arena.items() for w in ws}
        for kern in self.kernels:
            kid, back = kern["id"], []
            for q, w in enumerate(kern["stores"]):
                names = arena.get(decl.get(w), {w})
                pat = re.compile(r"\b({})\b".format("|".join(map(re.escape, names))))
                used = any(pat.search(ln) and f"__RB{kid}_" not in ln and not re.match(r"\s*var \w+ = arena\.", ln)
                           for ln in lines)
                back.append(used)
                tag = f"__RB{kid}_{q}__ "
                lines = [ln.replace(tag, "") if used else None if tag in ln else ln for ln in lines]
                lines = [ln for ln in lines if ln is not None]
            kern["readback"] = back
            hb = "b" if self.host_buffers else "h"
            copy = f"gst{kid}[].dout{kid}.enqueue_copy_to(gst{kid}[].{hb}out{kid})"
            mc = (f"unsafe_memcpy(dest=gst{kid}[].hout{kid}, src=gst{kid}[].bout{kid}.unsafe_ptr(), "
                  f"count={kern['rows'] * len(kern['stores'])})")
            lines = [(ln.replace(f"__RBMEMCPY{kid}__", mc) if any(back) else None) if f"__RBMEMCPY{kid}__" in ln else ln
                     for ln in lines]
            lines = [ln for ln in lines if ln is not None]
            lines = [(ln.replace(f"__RBCOPY{kid}__", copy) if any(back) else None) if f"__RBCOPY{kid}__" in ln else ln
                     for ln in lines]
            lines = [ln for ln in lines if ln is not None]
        return "\n".join(lines)


# ---------------------------------------------------------------------- library
def _host_tags(kern):
    """Host staging buffers of one GPU loop and their sizes: sc scalars up, up per-row arrays up,
    res partial sums back (sum: their totals, with device reduction), out stored rows back."""
    t = {"sc": kern["n_scalars"],
         "res": kern["n_threads"] * kern["n_partials"]}
    if kern["uploads"]:
        t["up"] = kern["rows"] * kern["uploads"]
    if kern["stores"]:
        t["out"] = kern["rows"] * len(kern["stores"])
    if kern["device_reduce"]:
        t["sum"] = kern["device_reduce"] * BLOCK
    return t


def _state_source(cg, name, flat_dim):
    T, gdt = cg.T, cg.gdt
    nin = len(cg.fg.inputs)
    f = ["struct _GpuState(Movable):", "    var ctx: DeviceContext", "    var data: Int"]
    f += ["    var prof: Pointer[Int64, MutUntrackedOrigin]"] if cg.profile else []
    f += [f"    var drow{kern['id']}: DeviceBuffer[{gdt}]" for kern in cg.kernels if kern["slots"]]
    f += [f"    var dch{kern['id']}: DeviceBuffer[DType.int32]" for kern in cg.kernels if kern["lookups"]]
    for kern in cg.kernels:
        i = kern["id"]
        for tag in _host_tags(kern):
            f += [f"    var d{tag}{i}: DeviceBuffer[{gdt}]", f"    var h{tag}{i}: Pointer[{T}, MutUntrackedOrigin]"]
            f += [f"    var b{tag}{i}: HostBuffer[{gdt}]"] if cg.host_buffers else []
        f += [f"    var dmap{i}_{A}: DeviceBuffer[DType.int32]" for A in kern["maps"]]
    f += ["", "    def __init__(out self, data: Pointer[Float64, MutAnyOrigin]) raises:",
          "        self.data = Int(data)", "        self.ctx = DeviceContext()",
          "        var hdr = data.unsafe_bitcast[Int64]()"]
    for kern in cg.kernels:
        i, n, R = kern["id"], kern["rows"], len(kern["slots"])
        row = "i"
        if kern["lookups"]:
            m = kern["n_threads"] + 1 + kern["n_threads"] * kern["lookups"]
            row = f"Int(hdr[unsafe_offset=__XBASE__ + {kern['x_perm']} + i])"
            f += [f"        self.dch{i} = self.ctx.enqueue_create_buffer[DType.int32]({m})",
                  f"        var tch{i} = unsafe_alloc[Int32]({m})",
                  f"        for i in range({m}):",
                  f"            tch{i}[unsafe_offset=i] = Int32(hdr[unsafe_offset=__XBASE__ + {kern['x_perm'] + n} + i])",
                  f"        self.dch{i}.enqueue_copy_from(tch{i})",
                  "        self.ctx.synchronize()",
                  f"        tch{i}.unsafe_free()"]
        for A, x in kern["maps"].items():
            f += [f"        self.dmap{i}_{A} = self.ctx.enqueue_create_buffer[DType.int32]({n})",
                  f"        var tmap{i}_{A} = unsafe_alloc[Int32]({n})",
                  f"        for i in range({n}):",
                  f"            tmap{i}_{A}[unsafe_offset=i] = Int32(hdr[unsafe_offset=__XBASE__ + {x} + i])",
                  f"        self.dmap{i}_{A}.enqueue_copy_from(tmap{i}_{A})",
                  "        self.ctx.synchronize()",
                  f"        tmap{i}_{A}.unsafe_free()"]
        if not R:
            continue
        f += [f"        self.drow{i} = self.ctx.enqueue_create_buffer[{gdt}]({n * R})",
              f"        var tmp{i} = unsafe_alloc[{T}]({n * R})"]
        for slot, (k, c) in enumerate(kern["slots"]):
            f += [f"        var src{i}_{slot} = data.unsafe_offset(Int(hdr[unsafe_offset={1 + k - nin}]) + {c * n})",
                  f"        for i in range({n}):",
                  f"            tmp{i}[unsafe_offset=i * {R} + {slot}] = {T}(src{i}_{slot}[unsafe_offset={row}])"]
        f += [f"        self.drow{i}.enqueue_copy_from(tmp{i})",
              "        self.ctx.synchronize()",
              f"        tmp{i}.unsafe_free()"]
    for kern in cg.kernels:
        i = kern["id"]
        for tag, size in _host_tags(kern).items():
            f += [f"        self.d{tag}{i} = self.ctx.enqueue_create_buffer[{gdt}]({size})"]
            if cg.host_buffers:
                f += [f"        self.b{tag}{i} = self.ctx.enqueue_create_host_buffer[{gdt}]({size})"]
            if cg.host_buffers and tag in ("sc", "up"):     # written by the CPU: in place
                f += [f"        self.h{tag}{i} = Pointer[{T}, MutUntrackedOrigin](unsafe_from_address=Int(self.b{tag}{i}.unsafe_ptr()))"]
            else:                                          # read by the CPU: a plain copy
                f += [f"        self.h{tag}{i} = unsafe_alloc[{T}]({size})"]
    if cg.profile:
        f += [f"        self.prof = unsafe_alloc[Int64]({1 + len(cg.kernels) * len(STAGES) + 1})",
              f"        for i in range({1 + len(cg.kernels) * len(STAGES) + 1}):",
              "            self.prof[unsafe_offset=i] = 0"]
    f += ["        self.ctx.synchronize()"] if cg.host_buffers else []
    nconst = len(cg.consts)
    frees = "".join(f"    st[].h{tag}{k['id']}.unsafe_free()\n" for k in cg.kernels for tag in _host_tags(k)
                    if not (cg.host_buffers and tag in ("sc", "up")))
    frees += "    st[].prof.unsafe_free()\n" if cg.profile else ""
    nprof = 1 + len(cg.kernels) * len(STAGES)
    profile = f"""

@always_inline
def _gprof(p: Pointer[Int64, MutUntrackedOrigin], k: Int):
    var now = Int64(perf_counter_ns())
    p[unsafe_offset=k] += now - p[unsafe_offset=0]
    p[unsafe_offset=0] = now


@export
def {name}_gpu_profile(handle: Int, dst: Pointer[Int64, MutAnyOrigin], reset: Int32) abi("C") -> Int32:
    # accumulated ns per (loop, stage) after slot 0, then the whole logp_grad call; slot 0 is scratch
    var st = Pointer[_GpuState, MutAnyOrigin](unsafe_from_address=handle)
    for k in range({nprof + 1}):
        dst[unsafe_offset=k] = st[].prof[unsafe_offset=k]
        if reset != 0:
            st[].prof[unsafe_offset=k] = 0
    return Int32({nprof + 1})


@export
def {name}_gpu_sync_ns(handle: Int, reps: Int32) abi("C") -> Int64:
    # mean time of a synchronize with nothing enqueued
    var st = Pointer[_GpuState, MutAnyOrigin](unsafe_from_address=handle)
    try:
        st[].ctx.synchronize()
        var t0 = perf_counter_ns()
        for _ in range(Int(reps)):
            st[].ctx.synchronize()
        return Int64((perf_counter_ns() - t0) // max(Int(reps), 1))
    except:
        return -1
""" if cg.profile else ""
    t_in = "    var g_t0 = Int64(perf_counter_ns())\n" if cg.profile else ""
    t_out = f"    st[].prof[unsafe_offset={nprof}] += Int64(perf_counter_ns()) - g_t0\n" if cg.profile else ""
    return "\n".join(f) + profile + f"""


@export
def {name}_dim(data: Pointer[Float64, MutAnyOrigin]) abi("C") -> Int32:
    return Int32({flat_dim})


@export
def {name}_gpu_init(data: Pointer[Float64, MutAnyOrigin]) abi("C") -> Int:
    try:
        var p = unsafe_alloc[_GpuState](1)
        p.unsafe_write(_GpuState(data))
        return Int(p)
    except:
        return 0


@export
def {name}_gpu_free(handle: Int) abi("C"):
    var st = Pointer[_GpuState, MutAnyOrigin](unsafe_from_address=handle)
{frees}    st.unsafe_deinit_pointee()
    st.unsafe_free()


@export
def {name}_logp_grad(
    handle: Pointer[Float64, MutAnyOrigin],
    x: Pointer[Float64, MutAnyOrigin],
    grad: Pointer[Float64, MutAnyOrigin],
    lp: Pointer[Float64, MutAnyOrigin],
) abi("C") -> Int32:
    var st = Pointer[_GpuState, MutAnyOrigin](unsafe_from_address=Int(handle))
{t_in}    var data = Pointer[Float64, MutAnyOrigin](unsafe_from_address=st[].data)
    var tab_s = Array[Int64, {1 + nconst + 3}](fill=0)
    var shp_s = Array[Int64, 1](fill=Int64({flat_dim}))
    var tab = tab_s.unsafe_ptr()
    var shp = shp_s.unsafe_ptr()
    tab[unsafe_offset=0] = Int64(Int(x))
    var hdr = data.unsafe_bitcast[Int64]()
    for c in range({nconst}):
        tab[unsafe_offset=1 + c] = Int64(Int(data.unsafe_offset(Int(hdr[unsafe_offset=1 + c]))))
    tab[unsafe_offset={1 + nconst}] = Int64(Int(lp))
    tab[unsafe_offset={2 + nconst}] = Int64(Int(grad))
    tab[unsafe_offset={3 + nconst}] = Int64(Int(handle))
    var rc = _run_{name}(
        Pointer[Int64, MutAnyOrigin](unsafe_from_address=Int(tab)),
        Pointer[Int64, MutAnyOrigin](unsafe_from_address=Int(shp)),
    )
    if rc == 0 and not (lp[unsafe_offset=0] == lp[unsafe_offset=0] and abs(lp[unsafe_offset=0]) < POS_INF):
        rc = Int32(1)
{t_out}    return rc
"""


def build_gpu_library(fgraph, name, flat_input_dim, dtype="float64", chunk=CHUNK, min_rows=MIN_ROWS, **opts):
    """Like ``ndcodegen.build_library`` with the sampler ABI, but long fused loops run on the GPU.

    Returns ``(so_path, info)``; ``info["gpu_kernels"]`` lists the loops moved to the GPU and
    ``info["kept_on_cpu"]`` why the others were not. Raises ``NotImplementedError`` when no loop
    qualifies.

    Options (keywords; issue #63): ``profile=True`` times every stage of every GPU loop
    (``GpuModel.profile``). ``device_reduce`` adds the partial sums on the device and copies back
    only the totals: ``None`` (default) does so for loops with at least ``DEVICE_REDUCE_MIN``
    partial sums, ``True``/``False`` for every loop or none. ``host_buffers`` (default ``True``)
    stages copies through host buffers of the device context instead of plain host memory.
    ``target`` (default ``"gpu"``) is for testing: ``"cpu"`` builds the same kernel bodies as a
    loop over the threads on the CPU, with the same C ABI and options, so that the kernel logic
    can be checked in float64 on a machine without a float64 GPU (see ``TARGETS``).
    """
    from . import fusion_rewrites
    fgraph = fusion_rewrites.prepare(fgraph)
    cg = GpuCodegen(fgraph, name, dtype, chunk, min_rows, **opts)
    body = cg.finish(cg.generate())
    if not cg.kernels:
        raise NotImplementedError("MojoND GPU: no loop can run on the GPU: " + "; ".join(cg.kept_on_cpu or ["no fused loop"]))
    if len(fgraph.inputs) != 1 or len(fgraph.outputs) != 2 or cg.dyn_out:
        raise NotImplementedError("MojoND GPU: needs one flat input and (logp, grad) outputs")
    T = cg.T
    body = body.replace("__GPU_SLOT__", str(1 + len(cg.consts) + 2))
    consts = [(c, cg.const_order.get(c, "C"), cg.const_dtype[c]) for c in cg.consts]
    xbase = 1 + len(consts) + sum(int(np.asarray(c.data).size) for c, _, _ in consts)
    src = nd.HEADER.replace("{W}", str(nd.W)) + mm.prelude()
    math = gpu_math.source(dtype)
    if cg.target == "cpu":
        check_sequential("gpu_math", math)
    src += "\n" + target_imports(cg.target) + f"""from std.memory import unsafe_memcpy
from std.time import perf_counter_ns
from std.math import exp
{math}
comptime GPOS_INF = {T}(1.0) / {T}(0.0)
comptime GNEG_INF = {T}(-1.0) / {T}(0.0)
comptime GNAN = {T}(0.0) / {T}(0.0)

"""
    src += "\n\n".join(k["source"] for k in cg.kernels) + "\n\n"
    state = _state_source(cg, name, flat_input_dim)
    i = state.index("\n\n\n@export")
    src += state[:i] + "\n"
    src += f"\ndef _run_{name}(tab: Pointer[Int64, MutAnyOrigin], shp: Pointer[Int64, MutAnyOrigin]) -> Int32:\n" + body
    src += state[i:]
    src = src.replace("__XBASE__", str(xbase))
    so, srcf = build_library(src, f"{name}_gpu", cg.target)
    extra = np.concatenate(cg.extra).view(np.float64) if cg.extra else np.zeros(0)
    info = {"consts": consts, "extra": extra, "xbase": xbase, "source": src, "src_path": srcf, "kept_on_cpu": cg.kept_on_cpu,
                "options": {"profile": cg.profile, "device_reduce": cg.device_reduce, "host_buffers": cg.host_buffers,
                             "target": cg.target},
                "gpu_kernels": [{k: v for k, v in kern.items() if k != "source"} for kern in cg.kernels]}
    return so, info


def compile_model_gpu(model, name, dtype="float64", chunk=CHUNK, min_rows=MIN_ROWS, **opts):
    """Compile a PyMC model's logp and gradient with its long data loops on the GPU.

    Same returns as ``ndlinker.compile_model_capi``: ``(so_path, data, dim, info)``. The library
    exports the sampler ABI with ``<name>_gpu_init`` (see ``docs/guide/c-abi.md``), so ``mojo-nuts``
    samples it directly. ``dtype`` is the device precision: Apple GPUs need ``"float32"``.
    ``opts`` are the options of ``build_gpu_library``, including ``target`` (``"cpu"``: for testing
    the kernels without a GPU).
    """
    import pytensor
    from pytensor.compile.mode import Mode

    from .ndlinker import QUERY, _Capture, flat_logp_grad
    q, lp, g, dim = flat_logp_grad(model)
    _Capture.sink.clear()
    pytensor.function([q], [lp, g], mode=Mode(_Capture(), QUERY))
    so, info = build_gpu_library(_Capture.sink[-1], name, dim, dtype, chunk, min_rows, **opts)
    data = nd.pack_data(info["consts"])
    assert info["extra"].size == 0 or data.size == info["xbase"]
    return so, np.concatenate([data, info["extra"]]), dim, info


class GpuModel:
    """A library from ``compile_model_gpu`` loaded for direct calls: ``m(x) -> (status, logp, grad)``."""

    def __init__(self, so, name, data, dim):
        import ctypes
        self.lib, self.dim = ctypes.CDLL(str(so)), dim
        self.data = np.ascontiguousarray(data)
        init = getattr(self.lib, f"{name}_gpu_init")
        init.restype, init.argtypes = ctypes.c_void_p, [ctypes.c_void_p]
        self.f = getattr(self.lib, f"{name}_logp_grad")
        self.f.restype, self.f.argtypes = ctypes.c_int32, [ctypes.c_void_p] * 4
        self._free = getattr(self.lib, f"{name}_gpu_free")
        self._free.argtypes = [ctypes.c_void_p]
        self.handle = init(self.data.ctypes.data)
        if not self.handle:
            raise RuntimeError("no GPU context")
        self._prof = getattr(self.lib, f"{name}_gpu_profile", None)
        if self._prof is not None:
            self._prof.restype, self._prof.argtypes = ctypes.c_int32, [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32]
            self._sync = getattr(self.lib, f"{name}_gpu_sync_ns")
            self._sync.restype, self._sync.argtypes = ctypes.c_int64, [ctypes.c_void_p, ctypes.c_int32]

    def profile(self, reset=True):
        """Nanoseconds spent per stage since the last reset, for a library built with ``profile=True``.

        Returns ``(stages, call)``: ``stages[k][s]`` for GPU loop ``k`` and stage ``STAGES[s]``,
        and the time inside ``logp_grad`` (the GPU loops plus the model's CPU code).
        """
        if self._prof is None:
            raise RuntimeError("library was not built with profile=True")
        buf = np.zeros(4096, np.int64)
        n = self._prof(self.handle, buf.ctypes.data, int(reset))
        return buf[1:n - 1].reshape(-1, len(STAGES)), int(buf[n - 1])

    def sync_ns(self, reps=200):
        """Mean time of a ``synchronize`` with nothing enqueued (``profile=True`` libraries)."""
        return int(self._sync(self.handle, reps))

    def __call__(self, x):
        x = np.ascontiguousarray(x, dtype=np.float64)
        g, lp = np.empty(self.dim), np.empty(1)
        rc = self.f(self.handle, x.ctypes.data, g.ctypes.data, lp.ctypes.data)
        return rc, lp[0], g

    def close(self):
        if self.handle:
            self._free(self.handle)
            self.handle = None
