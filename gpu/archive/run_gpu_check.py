"""Run the GPU eight-schools kernel (float32, or float64 on NVIDIA) and compare to the float64
CPU Mojo reference.

Usage: python gpu/run_gpu_check.py [--float64] [n ...]
"""
import pathlib
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "mojo_src")]
import eight_schools as es  # noqa: E402

from pytensor_mojo._paths import lib_name  # noqa: E402
from pytensor_mojo.eight_schools_ref import SIGMA, J, Y  # noqa: E402

D = J + 2
SRC = ROOT / "gpu" / "eight_schools_gpu.mojo"


CAPI_SRC = ROOT / "gpu" / "es8_gpu_capi.mojo"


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


class GpuBatch:
    """The batched kernel as a library that stays loaded: one GPU context, called once per
    batch. `eval(Q)` copies Q to the GPU, runs the kernel and copies logp and gradient back."""

    def __init__(self, n, dtype="float32"):
        import ctypes
        src = kernel_source(dtype, CAPI_SRC)
        lib = pathlib.Path(tempfile.gettempdir()) / lib_name(f"pytensor_mojo_es8gpu_{dtype}")
        if not lib.exists() or lib.stat().st_mtime < CAPI_SRC.stat().st_mtime:
            r = subprocess.run(["mojo", "build", str(src), "--emit", "shared-lib", "-o", str(lib)],
                               check=False, capture_output=True, text=True)
            if r.returncode != 0 or not lib.exists():
                raise RuntimeError(f"mojo build failed:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
        self.lib, self.n, self.dtype = ctypes.CDLL(str(lib)), n, np.dtype(dtype)
        self.lib.es8gpu_init.restype = ctypes.c_void_p
        self.lib.es8gpu_init.argtypes = [ctypes.c_int32]
        self.lib.es8gpu_eval.argtypes = [ctypes.c_void_p] * 4
        self.lib.es8gpu_free.argtypes = [ctypes.c_void_p]
        self.handle = self.lib.es8gpu_init(n)
        if not self.handle:
            raise RuntimeError("no GPU context")
        self.lp = np.empty(n, self.dtype)
        self.g = np.empty((n, D), self.dtype)

    def eval(self, Q):
        assert Q.shape == (self.n, D) and Q.dtype == self.dtype and Q.flags.c_contiguous
        if self.lib.es8gpu_eval(self.handle, Q.ctypes.data, self.lp.ctypes.data, self.g.ctypes.data) != 0:
            raise RuntimeError("GPU evaluation failed")
        return self.lp, self.g

    def close(self):
        if self.handle:
            self.lib.es8gpu_free(self.handle)
            self.handle = None


def cpu_ref(Q64):
    n = len(Q64)
    G = np.empty_like(Q64); L = np.empty(n)
    t = time.perf_counter()
    es.logp_dlogp_batch(Q64.ctypes.data, G.ctypes.data, L.ctypes.data, Y.ctypes.data, SIGMA.ctypes.data, J, n)
    return L, G, time.perf_counter() - t


def run(n, scale=1.0, seed=0, dtype="float32"):
    # `mojo run`, not a built executable: older Linux conda environments could not link one
    # (a glibc 2.28 sysroot; fixed in pixi.toml for #60), and `mojo run` works everywhere.
    src = kernel_source(dtype)
    Q32 = (np.random.default_rng(seed).normal(size=(n, D)) * scale).astype(dtype)
    with tempfile.TemporaryDirectory() as d:
        d = pathlib.Path(d)
        Q32.tofile(d / "q"); 
        out = subprocess.run(["mojo", "run", str(src), str(d / "q"), str(d / "lp"), str(d / "g"), str(n)],
                             check=True, capture_output=True, text=True).stdout.strip()
        L32 = np.fromfile(d / "lp", dtype=dtype)
        G32 = np.fromfile(d / "g", dtype=dtype).reshape(n, D)
    # Reference evaluated at exactly the same (float32-rounded) points, in float64.
    L, G, cpu_s = cpu_ref(Q32.astype(np.float64))
    lp_rel = np.abs(L32 - L) / np.abs(L)
    g_rel = np.max(np.abs(G32 - G), axis=1) / np.maximum(np.max(np.abs(G), axis=1), 1e-300)
    return {"n": n, "scale": scale, "dtype": dtype, "gpu": out, "cpu_ns_per_point": cpu_s / n * 1e9,
                "lp_max_rel": float(lp_rel.max()), "lp_median_rel": float(np.median(lp_rel)),
                "g_max_normrel": float(g_rel.max()), "finite": bool(np.isfinite(L32).all() and np.isfinite(G32).all())}


if __name__ == "__main__":
    dtypes = ["float64" if "--float64" in sys.argv else "float32"]
    ns = [int(a) for a in sys.argv[1:] if not a.startswith("--")] or [1_000, 1_000_000]
    for n in ns:
        for scale in (0.5, 1.0, 3.0):
            print(run(n, scale, dtype=dtypes[0]))
