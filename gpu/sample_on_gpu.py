"""Sample the Poisson regression model with mojo-nuts, logp + gradient evaluated on the GPU
(gpu/poisson_glm_gpu.mojo through the sampler ABI), and compare with the CPU path.

Usage: python gpu/sample_on_gpu.py [--float64] [--chains 4] [--tune 500] [--draws 500] [N ...]
"""
import argparse
import pathlib
import subprocess
import sys
import tempfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "gpu")]
import data_parallel_check as dp  # noqa: E402

from nuts_bench.runners import run_mojo  # noqa: E402
from pytensor_mojo._paths import lib_name  # noqa: E402


def gpu_library(dtype):
    src = dp.kernel_source(dtype, dp.SRC)
    lib = pathlib.Path(tempfile.gettempdir()) / lib_name(f"pytensor_mojo_pglm_{dtype}")
    if not lib.exists() or lib.stat().st_mtime < dp.SRC.stat().st_mtime:
        r = subprocess.run(["mojo", "build", str(src), "--emit", "shared-lib", "-o", str(lib)],
                           check=False, capture_output=True, text=True)
        if r.returncode != 0 or not lib.exists():
            raise RuntimeError(f"mojo build failed:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
    return lib


def run(n, dtype="float32", chains=4, tune=500, draws=500, seed=1):
    """Sample on the GPU and on the CPU; return both results and a comparison."""
    X, y = dp.make_data(n)
    packed = np.concatenate([[float(n)], X.ravel(), y.astype(np.float64)])
    gpu = run_mojo(gpu_library(dtype), "pglm", chains=chains, tune=tune, draws=draws, seed=seed, data=packed)
    name = f"pglm_cpu_{n}"
    from pytensor_mojo.ndlinker import compile_model_capi
    so, data = compile_model_capi(_model(X, y), name)[:2]
    cpu = run_mojo(so, name, chains=chains, tune=tune, draws=draws, seed=seed, data=data)
    g, c = gpu["draws"].reshape(-1, dp.K + 1), cpu["draws"].reshape(-1, dp.K + 1)
    return {"n": n, "dtype": dtype, "chains": chains, "tune": tune, "draws": draws,
                "gpu_seconds": gpu["sample_seconds"], "cpu_seconds": cpu["sample_seconds"],
                "gpu_steps": gpu["n_steps_total"], "cpu_steps": cpu["n_steps_total"],
                "gpu_divergences": gpu["divergences"], "cpu_divergences": cpu["divergences"],
                "mean_diff_in_sd": float(np.max(np.abs(g.mean(0) - c.mean(0)) / c.std(0))),
                "sd_ratio_off": float(np.max(np.abs(g.std(0) / c.std(0) - 1)))}


def _model(X, y):
    import pymc as pm
    f64 = np.float64
    with pm.Model() as m:
        a = pm.Normal("a", f64(0), f64(2))
        b = pm.Normal("b", f64(0), f64(1), shape=dp.K)
        pm.Poisson("y", mu=pm.math.exp(a + X @ b), observed=y)
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--float64", action="store_true")
    ap.add_argument("--chains", type=int, default=4)
    ap.add_argument("--tune", type=int, default=500)
    ap.add_argument("--draws", type=int, default=500)
    ap.add_argument("n", nargs="*", type=float, default=[100_000])
    a = ap.parse_args()
    for n in a.n:
        r = run(int(n), "float64" if a.float64 else "float32", a.chains, a.tune, a.draws)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
