"""Shared CmdStan compilation and log-density checks for benchmark ports."""
from __future__ import annotations

import pathlib
import shutil
import tempfile

import numpy as np


def compile_stan(stan_file, out_dir):
    """Build a CmdStanModel, reusing the executable while the source is unchanged."""
    from cmdstanpy import CmdStanModel
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / stan_file.name
    if not dst.exists() or dst.read_text() != stan_file.read_text():
        shutil.copyfile(stan_file, dst)
    return CmdStanModel(stan_file=str(dst))


def random_points(model, n, seed=0, scale=0.5):
    """``n`` points: PyMC's initial point plus N(0, scale) noise in the unconstrained space.
    Returns (list of value-var dicts, list of constrained free-RV dicts)."""
    rng = np.random.default_rng(seed)
    ip = model.initial_point()
    # free RVs written as functions of the value variables (the backward transforms)
    outs = model.replace_rvs_by_values(model.free_RVs)
    to_constrained = model.compile_fn(outs, inputs=model.value_vars, on_unused_input="ignore", point_fn=False)
    unc, con = [], []
    for _ in range(n):
        u = {k: np.asarray(v + rng.normal(scale=scale, size=np.shape(v)), dtype=np.float64) for k, v in ip.items()}
        vals = to_constrained(*[u[v.name] for v in model.value_vars])
        unc.append(u)
        con.append({rv.name: np.asarray(x) for rv, x in zip(model.free_RVs, vals)})
    return unc, con


def compare_logp(model, sm, stan_data, *, points=10, seed=0, rtol=1e-8):
    """Check PyMC and Stan log densities including Jacobians, up to an additive constant."""
    from cmdstanpy import write_stan_json
    logp = model.compile_logp(jacobian=True)
    unc, con = random_points(model, points, seed)
    lp_pymc = np.array([float(logp(u)) for u in unc])
    lp_stan = []
    with tempfile.TemporaryDirectory() as d:
        data = pathlib.Path(d) / "data.json"
        write_stan_json(str(data), stan_data)
        for c in con:
            r = sm.log_prob(params={k: v.tolist() for k, v in c.items()}, data=str(data), jacobian=True,
                            sig_figs=18)
            lp_stan.append(float(r["lp__"].iloc[0]))
    lp_stan = np.array(lp_stan)
    diff = lp_pymc - lp_stan
    # discrepancy of each point's difference from the first point's, relative to |log density|
    scale = np.maximum(np.abs(lp_pymc), 1.0)
    rel = np.abs(diff - diff[0]) / scale
    return {"points": points, "constant": float(diff[0]),
                "max_abs": float(np.max(np.abs(diff - diff[0]))), "max_rel": float(rel.max()),
                "lp_range": [float(lp_pymc.min()), float(lp_pymc.max())], "ok": bool(rel.max() <= rtol)}
