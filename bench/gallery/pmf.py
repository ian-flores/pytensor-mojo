"""Run the pinned MovieLens example end to end with pytensor-mojo alone (#35).

This diagnostic has no cross-sampler timing or posterior agreement claim.
Run in a fresh gallery process without credentials, after gallery-fetch.
"""

import argparse
import contextlib
import json
import os
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import harness
import intercept
import notebooks
import numpy as np

NAME = "probabilistic_matrix_factorization"
PATH = Path("examples/case_studies") / f"{NAME}.ipynb"
FILES = [PATH, Path("examples/data/ml_100k_u.data"), Path("examples/data/ml_100k_u.item")]


def notebook(root):
    """Check the revision and the actual notebook and bundled data before executing."""
    git = ["git", "-C", str(root)]
    revision = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    if revision != notebooks.PINNED_SHA or subprocess.run(
        [*git, "diff", "--quiet", "HEAD", "--", *FILES], check=False
    ).returncode or not all((root / p).is_file() for p in FILES):
        raise ValueError("Expected the pinned PMF notebook and MovieLens inputs. Check gallery-fetch.")
    return root / PATH


def checked_model(model):
    with patch.dict(intercept.STATE, notebook=NAME):
        info = intercept.classify_and_compile(model, 0)
    frozen = info.pop("_frozen", None)
    check = info.get("logp_check") or {}
    if (info.get("tier") != "A" or frozen is None or info.get("dim") != 26250
            or not check.get("match") or check.get("n_finite") != 20 or check.get("n_nonfinite_grad") != 0):
        raise ValueError(f"PMF kernel did not pass the full-size PyMC checks: {info}")
    return frozen, info


def diagnostics(trace):
    """Process the factors in slices so the diagnostics need no full-size trace copy."""
    import arviz_stats as azs

    rhat, ess = [], []
    for name, size in (("U", 943), ("V", 1682)):
        x = trace.posterior[name].values
        if x.shape != (4, 500, size, 10):
            raise ValueError(f"unexpected {name} shape {x.shape}")
        for i in range(0, size, 32):
            values = x[:, :, i:i + 32, :]
            rhat.append(np.max(azs.rhat(values)))
            ess.append(np.min(azs.ess(values, method="bulk")))
    return {"max_rhat": float(np.max(rhat)), "min_bulk_ess": float(np.min(ess)),
            "divergences": int(trace.sample_stats["diverging"].sum().item())}


def notebook_trace(trace):
    """The pinned notebook calls .stack on an InferenceData-style posterior Dataset."""
    posterior = trace.posterior
    if hasattr(posterior, "to_dataset"):
        posterior = posterior.to_dataset()
    return SimpleNamespace(posterior=posterior)


def run(path, seed):
    import matplotlib
    matplotlib.use("Agg")
    import pymc as pm
    from IPython.core.interactiveshell import InteractiveShell

    from pytensor_mojo.sample import sample

    record = {"notebook": NAME, "examples_revision": notebooks.PINNED_SHA,
              "backend": "mojo", "seed": seed, "environment": intercept.fingerprint()}

    def sample_once(**kwargs):
        if "kernel" in record or kwargs != {"draws": 500, "tune": 500}:
            raise ValueError("expected one PMF call with 500 warmup and 500 retained draws")
        model, info = checked_model(pm.modelcontext(None))
        record.update(kernel=info, chains=4, load_before=os.getloadavg(), **kwargs)
        start = time.perf_counter()
        trace = sample(model, chains=4, cores=4, random_seed=seed, progressbar=False,
                       compute_convergence_checks=False, name=info["symbol"], **kwargs)
        record.update(wall_s=time.perf_counter() - start, sample_s=float(trace.attrs["sampling_time"]),
                      load_after=os.getloadavg(), **diagnostics(trace))
        print("PMF before predictions:", json.dumps(record, allow_nan=False), flush=True)
        return notebook_trace(trace)

    shell = InteractiveShell.instance()
    nb = harness.read_notebook(path)
    with contextlib.chdir(path.parent), patch.object(pm, "sample", sample_once):
        for i, cell in enumerate(nb.cells):
            if cell.cell_type == "code":
                print(f"PMF cell {i}", flush=True)
                shell.run_cell(cell.source, store_history=True).raise_error()
    if "sample_s" not in record:
        raise ValueError("PMF did not reach sampling")
    for key in ("final_train_rmse", "final_test_rmse", "pmf_map_rmse"):
        record[key] = float(shell.user_ns[key])
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=100)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("use a fresh --out file for each run")
    path = notebook(harness.EXAMPLES)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result = run(path, args.seed)
    payload = json.dumps(result, allow_nan=False, indent=2)
    with args.out.open("x") as f:
        print(payload, file=f)


if __name__ == "__main__":
    main()
