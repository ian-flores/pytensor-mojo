"""Fit many normal-mean models in one HMC batch vs separate CPU NUTS fits (#105).

Run with 'pixi run python gpu/datasets_check.py --counts 1 8 32 128 --reps 5'.
Each side keeps the same number of draws per dataset. Timings include adaptation and
sampling, excluding graph compilation, initialization, and CPU driver startup/JSON.
"""
import argparse
import json
import os
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def compare(counts, *, rows=32, chains=32, tune=300, draws=128, reps=5, seed=42, dtype=None):
    import pymc as pm

    from nuts_bench.runners import cpu_name, run_mojo
    from pytensor_mojo.gpu_chains import sample_chains
    from pytensor_mojo.ndlinker import compile_model_capi

    if min(*counts, rows, tune, draws, reps) < 1 or chains < 2 or (chains * draws) % 4:
        raise ValueError("use positive counts, >=2 chains and a multiple of 4 total draws per dataset")
    y = np.random.default_rng(seed).normal(size=(max(counts), rows))
    y += np.sin(np.arange(len(y)))[:, None]
    with pm.Model() as model:
        obs = pm.Data("obs", y[0])
        mu = pm.Normal("mu", np.float64(0), np.float64(2))
        pm.Normal("response", mu, np.float64(1), observed=obs)

    cpu_draws = chains * draws // 4
    cpu_models = []
    for n in counts:
        for row in y[len(cpu_models):n]:
            pm.set_data({"obs": row}, model=model)
            cpu_models.append(compile_model_capi(model, "mds_cpu")[:2])
        runs = []
        load = os.getloadavg()
        for rep in range(reps):
            batch, info = sample_chains(model, chains=chains, tune=tune, draws=draws, dtype=dtype,
                                        seed=seed + rep, name="mds", datasets={"obs": y[:n]})
            gpu = batch.reshape(n, -1)
            cpu = np.empty_like(gpu)
            cpu_s, cpu_div = 0.0, 0
            for i, (so, data) in enumerate(cpu_models[:n]):
                fit = run_mojo(so, "mds_cpu", chains=4, draws=cpu_draws, tune=tune,
                               seed=seed + (rep + 1) * len(y) + i, data=data)
                cpu_s += fit["sample_seconds"]
                cpu_div += fit["divergences"]
                cpu[i] = fit["draws"].ravel()
            sd = cpu.std(axis=1)
            runs.append({
                "gpu_seconds": info["warmup_seconds"] + info["sampling_seconds"],
                "cpu_seconds": cpu_s,
                "gpu_divergences": int(info["n_divergent"].sum()),
                "cpu_divergences": cpu_div,
                "max_mean_diff_in_sd": float(np.max(np.abs(gpu.mean(1) - cpu.mean(1)) / sd)),
                "max_sd_ratio_off": float(np.max(np.abs(gpu.std(1) / sd - 1))),
            })
        yield {
            "datasets": n, "rows": rows, "seed": seed, "tune": tune, "reps": reps, "gpu_dtype": info["dtype"],
            "gpu_chains": chains, "gpu_draws": draws, "cpu_chains": 4, "cpu_draws": cpu_draws,
            "cpu": cpu_name(), "load_average_before": load,
            "median_gpu_seconds": float(np.median([r["gpu_seconds"] for r in runs])),
            "median_cpu_seconds": float(np.median([r["cpu_seconds"] for r in runs])),
            "runs": runs,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counts", type=int, nargs="+", default=[1, 8, 32, 128])
    parser.add_argument("--rows", type=int, default=32)
    parser.add_argument("--chains", type=int, default=32)
    parser.add_argument("--tune", type=int, default=300)
    parser.add_argument("--draws", type=int, default=128)
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dtype", choices=("float32", "float64"))
    for record in compare(**vars(parser.parse_args())):
        print(json.dumps(record, allow_nan=False), flush=True)
