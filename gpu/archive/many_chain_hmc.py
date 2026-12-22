"""Many-chain HMC for eight schools with every chain on the GPU (gpu/es8_hmc_gpu.mojo).

The host only launches one kernel per HMC transition and adapts the step size and the diagonal
mass matrix during warmup from statistics across chains; chain states stay on the GPU.

Usage: python gpu/many_chain_hmc.py [--chains 4096] [--warmup 300] [--draws 200] [--float64]
"""
import argparse
import ctypes
import pathlib
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "gpu")]
from run_gpu_check import D, kernel_source  # noqa: E402

from pytensor_mojo._paths import lib_name  # noqa: E402

SRC = ROOT / "gpu" / "es8_hmc_gpu.mojo"


def load(dtype):
    src = kernel_source(dtype, SRC)
    lib = pathlib.Path(tempfile.gettempdir()) / lib_name(f"pytensor_mojo_es8hmc_{dtype}")
    if not lib.exists() or lib.stat().st_mtime < SRC.stat().st_mtime:
        r = subprocess.run(["mojo", "build", str(src), "--emit", "shared-lib", "-o", str(lib)],
                           check=False, capture_output=True, text=True)
        if r.returncode != 0 or not lib.exists():
            raise RuntimeError(f"mojo build failed:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
    L = ctypes.CDLL(str(lib))
    real = ctypes.c_float if dtype == "float32" else ctypes.c_double
    L.es8hmc_init.restype = ctypes.c_void_p
    L.es8hmc_init.argtypes = [ctypes.c_int32]
    L.es8hmc_set_state.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    L.es8hmc_step.argtypes = [ctypes.c_void_p, real, ctypes.c_int32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p]
    L.es8hmc_get_state.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    L.es8hmc_get_accept.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    L.es8hmc_free.argtypes = [ctypes.c_void_p]
    return L


def sample(chains=4096, warmup=300, draws=200, seed=1, dtype="float32", target_accept=0.8,
           path_length=1.5, max_leapfrog=64):
    """Returns (draws x chains x D array of unconstrained draws, info dict)."""
    lib = load(dtype)
    dt = np.dtype(dtype)
    h = lib.es8hmc_init(chains)
    if not h:
        raise RuntimeError("no GPU context")
    try:
        rng = np.random.default_rng(seed)
        q = rng.uniform(-1, 1, size=(chains, D)).astype(dt)
        acc = np.empty(chains, dt)
        inv_mass = np.ones(D, dt)
        assert lib.es8hmc_set_state(h, q.ctypes.data) == 0
        log_eps, it = np.log(0.05), 0
        n_leap = lambda: int(np.clip(round(path_length / np.exp(log_eps)), 1, max_leapfrog))  # noqa: E731
        mass_updates = {int(warmup * f) for f in (0.3, 0.5, 0.7)}
        t0 = time.perf_counter()
        for w in range(warmup):
            assert lib.es8hmc_step(h, float(np.exp(log_eps)), n_leap(), it, seed, inv_mass.ctypes.data) == 0
            it += 1
            assert lib.es8hmc_get_accept(h, acc.ctypes.data) == 0
            # step size: stochastic approximation toward the target mean acceptance
            log_eps += (float(acc.mean()) - target_accept) * 2.0 / (w + 10) ** 0.6
            if w in mass_updates:
                # diagonal mass matrix from the spread of the chains themselves
                assert lib.es8hmc_get_state(h, q.ctypes.data) == 0
                inv_mass = q.astype(np.float64).var(axis=0).astype(dt)
        warm_s = time.perf_counter() - t0
        eps, L = float(np.exp(log_eps)), n_leap()
        out = np.empty((draws, chains, D), dt)
        acc_sum = 0.0
        t0 = time.perf_counter()
        for d in range(draws):
            assert lib.es8hmc_step(h, eps, L, it, seed, inv_mass.ctypes.data) == 0
            it += 1
            assert lib.es8hmc_get_state(h, out[d].ctypes.data) == 0
        draw_s = time.perf_counter() - t0
        assert lib.es8hmc_get_accept(h, acc.ctypes.data) == 0
        acc_sum = float(acc.mean())
        return out, {"chains": chains, "warmup": warmup, "draws": draws, "dtype": dtype, "step_size": eps, "n_leapfrog": L,
                         "last_accept": acc_sum, "warmup_seconds": warm_s, "sampling_seconds": draw_s,
                         "inv_mass": inv_mass.tolist()}
    finally:
        lib.es8hmc_free(h)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--chains", type=int, default=4096)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--float64", action="store_true")
    a = ap.parse_args()
    x, info = sample(a.chains, a.warmup, a.draws, dtype="float64" if a.float64 else "float32")
    flat = x.reshape(-1, D).astype(np.float64)
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in info.items() if k != "inv_mass"})
    print("mean", np.round(flat.mean(0), 3))
    print("sd  ", np.round(flat.std(0), 3))
    print("finite", bool(np.isfinite(flat).all()))
