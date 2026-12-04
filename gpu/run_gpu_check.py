"""Run the GPU eight-schools kernel (float32, or float64 on NVIDIA) and compare to the float64
CPU Mojo reference.

Usage: python gpu/run_gpu_check.py [--float64] [n ...]
"""
import pathlib, subprocess, sys, tempfile, time
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "mojo_src")]
import eight_schools as es  # noqa: E402
from pytensor_mojo.eight_schools_ref import J, SIGMA, Y  # noqa: E402

D = J + 2
SRC = ROOT / "gpu" / "eight_schools_gpu.mojo"


def kernel_source(dtype):
    """Path of the kernel source for `dtype`. float64 is derived from the float32 file."""
    if dtype == "float32":
        return SRC
    text = (SRC.read_text().replace("DType.float32", "DType.float64").replace("Float32", "Float64")
            .replace("comptime BYTES = 4", "comptime BYTES = 8"))
    out = pathlib.Path(tempfile.gettempdir()) / "pytensor_mojo_eight_schools_gpu64.mojo"
    if not out.exists() or out.read_text() != text:
        out.write_text(text)
    return out


def cpu_ref(Q64):
    n = len(Q64)
    G = np.empty_like(Q64); L = np.empty(n)
    t = time.perf_counter()
    es.logp_dlogp_batch(Q64.ctypes.data, G.ctypes.data, L.ctypes.data, Y.ctypes.data, SIGMA.ctypes.data, J, n)
    return L, G, time.perf_counter() - t


def run(n, scale=1.0, seed=0, dtype="float32"):
    # `mojo run`, not a built executable: `mojo build` cannot link an executable in the Linux
    # conda environment (its linker predates the glibc the Mojo runtime needs).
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
    return dict(n=n, scale=scale, dtype=dtype, gpu=out, cpu_ns_per_point=cpu_s / n * 1e9,
                lp_max_rel=float(lp_rel.max()), lp_median_rel=float(np.median(lp_rel)),
                g_max_normrel=float(g_rel.max()), finite=bool(np.isfinite(L32).all() and np.isfinite(G32).all()))


if __name__ == "__main__":
    dtypes = ["float64" if "--float64" in sys.argv else "float32"]
    ns = [int(a) for a in sys.argv[1:] if not a.startswith("--")] or [1_000, 1_000_000]
    for n in ns:
        for scale in (0.5, 1.0, 3.0):
            print(run(n, scale, dtype=dtypes[0]))
