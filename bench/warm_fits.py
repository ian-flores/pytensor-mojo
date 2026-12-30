"""Paired warm fits for the two CPU bottlenecks in #67. No notebook execution."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nuts_bench import runners  # noqa: E402


def marginal():
    """The 100-point Matern-5/2 model in GP-Marginal, including its legacy RNG."""
    import pymc as pm

    rng = np.random.RandomState(1)
    x = np.linspace(0, 10, 100)[:, None]
    covariance = 3.0 ** 2 * pm.gp.cov.Matern52(1, 1.0)
    y = rng.multivariate_normal(np.zeros(len(x)), covariance(x).eval() + 1e-8 * np.eye(len(x)), 1).flatten()
    y += 2.0 * rng.randn(len(x))
    with pm.Model() as model:
        ell = pm.Gamma("ell", alpha=2, beta=1)
        eta = pm.HalfCauchy("eta", beta=5)
        gp = pm.gp.Marginal(cov_func=eta ** 2 * pm.gp.cov.Matern52(1, ell))
        sigma = pm.HalfCauchy("sigma", beta=5)
        gp.marginal_likelihood("y", X=x, y=y, sigma=sigma)
    return model


def summarize(trace, names, wall):
    samples = trace["posterior"]
    stats = trace["sample_stats"]
    post = runners.summarize({k: samples[k].values for k in names})
    return {"wall_s": wall, "divergences": int(stats["diverging"].values.sum()),
            "draw_steps": int(stats["n_steps"].values.sum()),
            "min_ess": min(s["ess_bulk"] for s in post.values()),
            "max_rhat": max(s["rhat"] for s in post.values()), "params": post}


def pairs(name, model, seeds, target):
    import nutpie

    from bench.posteriordb.sweep import check_vs_pymc
    from pytensor_mojo.ndlinker import compile_model_capi
    from pytensor_mojo.sample import raw_to_datatree

    sym = "warm_" + name
    lib, data, dim, _ = compile_model_capi(model, sym)
    check = check_vs_pymc(model, lib, sym, data, dim)
    if not check["match"] or check["n_finite"] != 20 or check["n_nonfinite_grad"]:
        raise ValueError(f"{name}: {check}")
    cm, _ = runners.compile_nutpie(model)
    names = [v.name for v in model.free_RVs]
    print(f"{name}: compiled and checked", flush=True)
    for i, seed in enumerate(seeds):
        settings = {"chains": 4, "cores": 4, "tune": 1000, "draws": 1000, "seed": seed}
        order = ["mojo", "nutpie"] if i % 2 == 0 else ["nutpie", "mojo"]
        row = dict(model=name, **settings, order=order, target_accept=target, pymc=check,
                   cpu=runners.cpu_name(), load_before=os.getloadavg())
        for backend in order:
            start = time.perf_counter()
            if backend == "mojo":
                raw = runners.run_mojo(lib, sym, data=data, extra=("--target-accept", str(target)),
                                       trace_dim=dim, **settings)
                trace = raw_to_datatree(model, raw, tuning_steps=settings["tune"])
            else:
                trace = nutpie.sample(cm, target_accept=target, progress_bar=False, **settings)
            wall = time.perf_counter() - start
            row[backend] = summarize(trace, names, wall)
            if backend == "mojo":
                row["mojo"]["driver_sample_s"] = raw["sample_seconds"]
        row["differences"] = runners.posterior_disagreements(row["mojo"]["params"], row["nutpie"]["params"])
        row["load_after"] = os.getloadavg()
        yield row


def main():
    from pytensor_mojo.eight_schools_ref import build_model

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", choices=["eight_schools", "gp_marginal", "both"], default="both")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        for name, build, target in (("eight_schools", build_model, 0.95), ("gp_marginal", marginal, 0.8)):
            if args.model not in ("both", name):
                continue
            for row in pairs(name, build(), range(100, 105), target):
                print(json.dumps(row, allow_nan=False), file=f, flush=True)
                print(name, row["seed"], row["mojo"]["wall_s"], row["nutpie"]["wall_s"],
                      row["differences"], flush=True)


if __name__ == "__main__":
    main()
