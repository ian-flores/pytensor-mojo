"""Poisson regression logp + gradient with the data on the GPU (gpu/poisson_glm_gpu.mojo),
checked and timed against the generated CPU kernel for the same PyMC model.

For each data size N: the largest error against the CPU kernel (float64) over a few points,
and the time per evaluation on the GPU (launch, copies and host reduction included) and on
one CPU thread.

Usage: python gpu/data_parallel_check.py [--float64] [N ...]
"""
import ctypes
import pathlib
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "gpu")]
from pytensor_mojo._paths import lib_name  # noqa: E402

SRC = ROOT / "gpu" / "poisson_glm_gpu.mojo"
K = 5


def kernel_source(dtype, src=SRC):
    """Path of a kernel source for `dtype`. float64 is derived from the float32 file."""
    if dtype == "float32":
        return src
    text = (src.read_text().replace("DType.float32", "DType.float64").replace("Float32", "Float64")
            .replace("comptime BYTES = 4", "comptime BYTES = 8"))
    out = pathlib.Path(tempfile.gettempdir()) / f"pytensor_mojo_{src.stem}64.mojo"
    if not out.exists() or out.read_text() != text:
        out.write_text(text)
    return out


def make_data(n, seed=0):
    r = np.random.default_rng(seed)
    X = r.normal(scale=0.3, size=(n, K))
    y = r.poisson(np.exp(1.0 + X @ r.normal(scale=0.5, size=K)))
    return X, y


def cpu_model(X, y):
    """The generated CPU kernel for the same model, as a callable q -> (rc, logp, grad)."""
    import pymc as pm

    from pytensor_mojo.ndlinker import CapiModel, compile_model_capi
    f64 = np.float64
    with pm.Model() as m:
        a = pm.Normal("a", f64(0), f64(2))
        b = pm.Normal("b", f64(0), f64(1), shape=K)
        pm.Poisson("y", mu=pm.math.exp(a + X @ b), observed=y)
    name = f"pglm_cpu_{len(y)}"
    so, data = compile_model_capi(m, name)[:2]
    return CapiModel(so, name, data)


class GpuPoisson:
    def __init__(self, X, y, dtype="float32"):
        src = kernel_source(dtype, SRC)
        lib = pathlib.Path(tempfile.gettempdir()) / lib_name(f"pytensor_mojo_pglm_{dtype}")
        if not lib.exists() or lib.stat().st_mtime < SRC.stat().st_mtime:
            r = subprocess.run(["mojo", "build", str(src), "--emit", "shared-lib", "-o", str(lib)],
                               check=False, capture_output=True, text=True)
            if r.returncode != 0 or not lib.exists():
                raise RuntimeError(f"mojo build failed:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
        self.lib = ctypes.CDLL(str(lib))
        self.lib.pglm_init.restype = ctypes.c_void_p
        self.lib.pglm_init.argtypes = [ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p]
        self.lib.pglm_eval.argtypes = [ctypes.c_void_p] * 4
        self.lib.pglm_free.argtypes = [ctypes.c_void_p]
        Xd, yd = np.ascontiguousarray(X, dtype=dtype), np.ascontiguousarray(y, dtype=dtype)
        self.handle = self.lib.pglm_init(len(yd), Xd.ctypes.data, yd.ctypes.data)
        if not self.handle:
            raise RuntimeError("no GPU context")
        self.g, self.lp = np.empty(K + 1), np.empty(1)

    def __call__(self, q):
        q = np.ascontiguousarray(q, dtype=np.float64)
        rc = self.lib.pglm_eval(self.handle, q.ctypes.data, self.g.ctypes.data, self.lp.ctypes.data)
        return rc, self.lp[0], self.g.copy()

    def close(self):
        if self.handle:
            self.lib.pglm_free(self.handle)
            self.handle = None


def _time(f, q, min_s=0.3):
    f(q)
    reps, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < min_s:
        f(q); reps += 1
    return (time.perf_counter() - t0) / reps


def run(n, dtype="float32", seed=0):
    X, y = make_data(n, seed)
    cpu, gpu = cpu_model(X, y), GpuPoisson(X, y, dtype)
    try:
        lp_err = g_err = 0.0
        for s in range(4):
            q = np.random.default_rng(100 + s).normal(scale=0.3, size=K + 1) + np.r_[1.0, np.zeros(K)]
            rc1, l1, g1 = cpu(q)
            rc2, l2, g2 = gpu(q)
            assert rc1 == 0 and rc2 == 0
            lp_err = max(lp_err, abs(l2 - l1) / abs(l1))
            g_err = max(g_err, float(np.max(np.abs(g2 - g1)) / np.max(np.abs(g1))))
        q = np.r_[1.0, np.zeros(K)] + 0.1
        return {"n": n, "dtype": dtype, "lp_rel_err": lp_err, "grad_rel_err": g_err,
                    "gpu_us": _time(gpu, q) * 1e6, "cpu_us": _time(cpu, q) * 1e6}
    finally:
        gpu.close()


if __name__ == "__main__":
    dtype = "float64" if "--float64" in sys.argv else "float32"
    ns = [int(float(a)) for a in sys.argv[1:] if not a.startswith("--")] or [10_000, 100_000, 1_000_000, 10_000_000]
    for n in ns:
        r = run(n, dtype)
        print(f"N={r['n']:>9,}  GPU {r['gpu_us']:9.1f} us  CPU {r['cpu_us']:9.1f} us  "
              f"GPU is {r['cpu_us'] / r['gpu_us']:5.2f}x  logp err {r['lp_rel_err']:.1e}  grad err {r['grad_rel_err']:.1e}", flush=True)
