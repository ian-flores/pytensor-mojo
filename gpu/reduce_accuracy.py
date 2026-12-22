"""Accuracy of the large-data GPU path with and without the device reduction (issue #63).

For each model and row count: 20 points spread like sampler positions (the mode found with
L-BFGS on the 64-bit CPU kernel, plus normal noise scaled by the diagonal curvature there), then
the absolute and relative logp error and the largest absolute gradient error of the GPU library
against the 64-bit CPU kernel, with ``device_reduce=False`` and ``True`` at the same points.
NUTS feels absolute noise in the energy, so the absolute logp error is the number to watch.

Usage: python gpu/reduce_accuracy.py [--float64] [--models poisson,logistic]
       [--rows 100000 1000000 3000000] [--points 20] [--json out.json]
"""
import argparse
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "gpu")]


def points(model, cpu, k, seed=0):
    from scipy.optimize import minimize

    from pytensor_mojo.sample import initial_point

    def f(x):
        rc, l, g = cpu(x)
        return (-l, -g) if rc == 0 else (1e300, np.zeros_like(x))
    xm = minimize(f, initial_point(model), jac=True, method="L-BFGS-B").x
    h = np.empty(xm.size)
    for i in range(xm.size):
        e = np.zeros(xm.size)
        e[i] = 1e-4
        h[i] = (f(xm + e)[1][i] - f(xm - e)[1][i]) / 2e-4
    return xm + np.random.default_rng(seed).normal(size=(k, xm.size)) / np.sqrt(np.maximum(h, 1e-12))


def run(which, n, dtype, k):
    import generated_check as gcheck

    from pytensor_mojo import gpucodegen as gc
    from pytensor_mojo.ndlinker import CapiModel, compile_model_capi
    m = gcheck.MODELS[which](n)
    cso, cdata = compile_model_capi(m, f"racc_c_{which}_{n}")[:2]
    cpu = CapiModel(cso, f"racc_c_{which}_{n}", cdata)
    P = points(m, cpu, k)
    ref = [cpu(p) for p in P]
    out = []
    for dred in (False, True):
        name = f"racc_g_{which}_{n}_{dtype}_{dred}"
        so, data, dim, info = gc.compile_model_gpu(m, name, dtype, device_reduce=dred)
        g = gc.GpuModel(so, name, data, dim)
        try:
            ea, er, eg = [], [], []
            for p, (rc1, l1, g1) in zip(P, ref):
                rc2, l2, g2 = g(p)
                assert rc1 == rc2 == 0, (rc1, rc2)
                ea.append(abs(l2 - l1))
                er.append(abs(l2 - l1) / abs(l1))
                eg.append(float(np.max(np.abs(g2 - g1))))
        finally:
            g.close()
        out.append({"model": which, "rows": n, "dtype": dtype, "device_reduce": dred,
                        "reduced_loops": [k_["device_reduce"] > 0 for k_ in info["gpu_kernels"]],
                        "logp_median": float(np.median([r[1] for r in ref])),
                        "abs_logp_err_median": float(np.median(ea)), "abs_logp_err_max": float(np.max(ea)),
                        "rel_logp_err_max": float(np.max(er)), "grad_abs_err_max": float(np.max(eg))})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--float64", action="store_true")
    ap.add_argument("--models", default="poisson,logistic")
    ap.add_argument("--rows", nargs="+", type=lambda a: int(float(a)), default=[100_000, 1_000_000, 3_000_000])
    ap.add_argument("--points", type=int, default=20)
    ap.add_argument("--json")
    a = ap.parse_args()
    dtype = "float64" if a.float64 else "float32"
    res = []
    for w in a.models.split(","):
        for n in a.rows:
            for r in run(w, n, dtype, a.points):
                res.append(r)
                print(f"{w:<16} N={n:>9,} device_reduce={r['device_reduce']!s:<5} logp {r['logp_median']:.4g}  "
                      f"abs err median {r['abs_logp_err_median']:.3g} max {r['abs_logp_err_max']:.3g}  "
                      f"rel max {r['rel_logp_err_max']:.2g}  grad abs max {r['grad_abs_err_max']:.3g}", flush=True)
    if a.json:
        pathlib.Path(a.json).write_text(json.dumps({"issue": 63, "dtype": dtype, "points": a.points, "results": res}, indent=1) + "\n")


if __name__ == "__main__":
    main()
