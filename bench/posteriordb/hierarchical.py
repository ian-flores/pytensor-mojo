"""Check the ten Minnesota radon hierarchies against PyMC and independent CmdStan runs.

The pinned posteriordb revision includes the Stan programs and data but no reference
draws for these models. Keep this diagnostic separate from the published-reference sweep.

    pixi run --locked python bench/posteriordb/sweep.py --fetch
    pixi run --locked -e baselines python bench/posteriordb/hierarchical.py --out radon.json
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys

import models as M
import numpy as np
import sweep

sys.path.insert(0, str(M.ROOT / "bench"))
from stan_utils import compare_logp, compile_stan

CHAINS = 4
SEED = 1


def check(name, *, tune, draws, target_accept):
    from pytensor_mojo.sample import sample

    port = M.HIERARCHICAL[name]
    result = sweep.run_one(name, do_sample=False, port=port)
    if not result["matches_pymc"]:
        raise RuntimeError(f"PyMC comparison failed for {name}: {result}")
    data = M.load_data(name)
    model = port.build(data)
    stan_file = M.pdb_root() / "models" / "stan" / f"{M.posterior_info(name)['model_name']}.stan"
    stan = compile_stan(stan_file, M.ROOT / ".cache" / "stan" / "posteriordb")
    density = compare_logp(model, stan, data, points=10, seed=SEED, rtol=port.rtol)
    if not density["ok"]:
        raise RuntimeError(f"Stan density mismatch for {name}: {density}")

    tree = sample(model, chains=CHAINS, cores=2, tune=tune, draws=draws, seed=SEED,
                  target_accept=target_accept, name=result["symbol"])
    post = sweep._post_from_tree(tree)
    fit = stan.sample(data=data, chains=CHAINS, parallel_chains=2, iter_warmup=tune, iter_sampling=draws,
                      seed=SEED, adapt_delta=target_accept, show_progress=False, sig_figs=18)
    samples = fit.draws()
    ref = {k: samples[:, :, i].T for i, k in enumerate(fit.column_names) if not k.endswith("__")}
    if post.keys() != ref.keys():
        raise ValueError(f"Parameter mismatch for {name}: {post.keys() ^ ref.keys()}")
    ref_summ = sweep._summ(ref)
    comparison = sweep.compare_reference(post, ref_summ)
    stan_rhat = max(s["rhat"] for s in ref_summ.values())
    mojo_div = int(np.asarray(tree["sample_stats"]["diverging"]).sum())
    stan_div = int(fit.method_variables()["divergent__"].sum())
    return {
        "posterior": name, "dim": result["dim"], "mojo_vs_pymc": result["pymc_check"], "pymc_vs_stan": density,
        "mojo_vs_stan": comparison, "mojo_divergences": mojo_div, "stan_divergences": stan_div,
        "stan_max_rhat": stan_rhat, "stan_min_ess_bulk": min(s["ess_bulk"] for s in ref_summ.values()),
        "ok": comparison["match"] and stan_rhat < sweep.RHAT_TOL and mojo_div == stan_div == 0,
    }


def main():
    import cmdstanpy

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=pathlib.Path)
    parser.add_argument("--models", nargs="+", choices=M.HIERARCHICAL, default=list(M.HIERARCHICAL))
    parser.add_argument("--draws", type=int, default=1000)
    parser.add_argument("--tune", type=int, default=1000)
    parser.add_argument("--target-accept", type=float, default=0.9)
    args = parser.parse_args()
    head = subprocess.check_output(["git", "-C", str(M.pdb_root()), "rev-parse", "HEAD"], text=True).strip()
    if head != sweep.PINNED_SHA:
        parser.error("Expected the pinned posteriordb checkout. Run sweep.py --fetch first.")
    record = {
        "posteriordb_sha": head, "comparison": "fresh local CmdStan draws", "cmdstan": cmdstanpy.cmdstan_version(),
        "chains": CHAINS, "tune": args.tune, "draws": args.draws, "seed": SEED, "target_accept": args.target_accept,
        "z_tol": sweep.Z_TOL, "rhat_tol": sweep.RHAT_TOL, "results": [],
    }
    for name in args.models:
        result = check(name, tune=args.tune, draws=args.draws, target_accept=args.target_accept)
        print(name, "OK" if result["ok"] else "check diagnostics", flush=True)
        record["results"].append(result)
        args.out.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    return 0 if all(r["ok"] for r in record["results"]) else 1


if __name__ == "__main__":
    sys.exit(main())
