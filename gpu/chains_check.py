"""Many-chain HMC on the GPU, generated from PyMC models (pytensor_mojo.gpu_chains), against
NUTS on the CPU for the same model.

Models: the five benchmark models (eight schools, hierarchical linear regression, robust
Student-t regression, Poisson regression, hierarchical Beta-Binomial). For each: the largest
difference between the two posterior means in posterior standard deviations and in Monte Carlo
standard errors, the largest relative difference of the standard deviations, R-hat across the
GPU chains, and the times.

Usage: python gpu/chains_check.py [--float64] [--chains 4096] [--tune 300] [--draws 200]
       [--cpu-draws 10000] [--models a,b]
"""
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "bench")]


def models():
    import phase4_sampling as p4

    from pytensor_mojo import eight_schools_ref as es
    from pytensor_mojo import hlr_ref
    return {
        "eight_schools": lambda: es.build_model(),
        "hierarchical_logistic": lambda: hlr_ref.build_model(hlr_ref.make_data()),
        "robust_studentt": p4.robust_regression,
        "poisson_glm": p4.poisson_glm,
        "beta_binomial": p4.beta_binomial,
    }


def kernel_errors(which, dtype, points=64, target="gpu"):
    """Largest relative logp and gradient error of the device function against the CPU kernel
    (``target="cpu"``: of its CPU-target build, for testing)."""
    from pytensor_mojo import gpu_chains as gc
    from pytensor_mojo.ndlinker import CapiModel, compile_model_capi
    m = models()[which]()
    cm = gc.compile_model_chains(m, f"mck_{which}_{dtype}" + ("_cpu" if target == "cpu" else ""), dtype,
                                 target=target)
    cso, cdata = compile_model_capi(m, f"mckc_{which}")[:2]
    cpu = CapiModel(cso, f"mckc_{which}", cdata)
    Q = np.random.default_rng(0).normal(scale=0.3, size=(points, cm.dim))
    try:
        lp, g = cm.logp_grad(Q)
    finally:
        cm.close()
    el = eg = 0.0
    for i in range(points):
        rc, l, gr = cpu(Q[i])
        assert rc == 0
        el = max(el, abs(lp[i] - l) / abs(l))
        eg = max(eg, float(np.max(np.abs(g[i] - gr)) / np.max(np.abs(gr))))
    return el, eg


def compare(which, dtype, chains=4096, tune=300, draws=200, cpu_draws=10000, seed=1):
    import arviz as az

    from nuts_bench.runners import run_mojo
    from pytensor_mojo import gpu_chains as gc
    from pytensor_mojo.ndlinker import compile_model_capi
    m = models()[which]()
    t0 = time.perf_counter()
    G, info = gc.sample_chains(m, chains, tune, draws, seed=seed, dtype=dtype, name=f"mcs_{which}_{dtype}")
    wall = time.perf_counter() - t0
    dim = info["dim"]
    cso, cdata = compile_model_capi(m, f"mcsc_{which}")[:2]
    c = run_mojo(cso, f"mcsc_{which}", chains=4, tune=1000, draws=cpu_draws, seed=seed, data=cdata)
    C = c["draws"]
    gm, cmn = G.reshape(-1, dim).mean(0), C.reshape(-1, dim).mean(0)
    gs, cs = G.reshape(-1, dim).std(0), C.reshape(-1, dim).std(0)
    # between-chain R-hat on a subset keeps this quick; every chain enters the means above
    sub = G[:: max(chains // 256, 1)]
    se = np.sqrt(np.asarray(az.mcse(sub)) ** 2 * (sub.shape[0] / chains) + np.asarray(az.mcse(C)) ** 2)
    return {"model": which, "dtype": dtype, "dim": dim, "chains": chains, "tune": tune, "draws": draws,
                "gpu_draws": chains * draws, "step_size": round(info["step_size"], 4), "n_leapfrog": info["n_leapfrog"],
                "mean_accept": round(info["mean_accept"], 3),
                "gpu_warmup_seconds": round(info["warmup_seconds"], 3),
                "gpu_warmup_leapfrog_steps": info["warmup_leapfrog_steps"], "gpu_n_divergent": info["n_divergent"],
                "gpu_sampling_seconds": round(info["sampling_seconds"], 3), "gpu_wall_seconds": round(wall, 2),
                "cpu_nuts_draws": 4 * cpu_draws, "cpu_nuts_seconds": round(c["sample_seconds"], 3),
                "max_mean_diff_in_sd": round(float(np.max(np.abs(gm - cmn) / cs)), 4),
                "max_mean_diff_in_mcse": round(float(np.max(np.abs(gm - cmn) / se)), 2),
                "max_sd_ratio_off": round(float(np.max(np.abs(gs / cs - 1))), 4),
                "gpu_max_rhat": round(float(np.max(az.rhat(sub))), 4),
                "gpu_min_ess": round(float(np.min(az.ess(sub))) * chains / sub.shape[0]),
                "cpu_min_ess": round(float(np.min(az.ess(C))))}


if __name__ == "__main__":
    import argparse
    import json
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--float64", action="store_true")
    ap.add_argument("--chains", type=int, default=4096)
    ap.add_argument("--tune", type=int, default=300)
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--cpu-draws", type=int, default=10000)
    ap.add_argument("--models", default=",".join(models()))
    ap.add_argument("--kernel", action="store_true", help="only check logp and gradient against the CPU")
    a = ap.parse_args()
    dtype = "float64" if a.float64 else "float32"
    for w in a.models.split(","):
        if a.kernel:
            el, eg = kernel_errors(w, dtype)
            print(f"{w:<22} {dtype}  logp err {el:.1e}  grad err {eg:.1e}", flush=True)
        else:
            print(json.dumps(compare(w, dtype, a.chains, a.tune, a.draws, a.cpu_draws)), flush=True)
