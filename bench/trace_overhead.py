"""Time the old and current Eight Schools trace paths on paired draws (#67)."""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from unittest.mock import patch

import arviz_base

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pytensor_mojo.sample as sampling  # noqa: E402
from bench.posteriordb.sweep import check_vs_pymc  # noqa: E402
from nuts_bench import runners  # noqa: E402
from pytensor_mojo.eight_schools_ref import build_model  # noqa: E402


def paired_runs(seeds):
    model = build_model()
    symbol = "warm_eight_schools"
    lib, data, dim, _ = sampling.compile_model_capi(model, symbol)
    check = check_vs_pymc(model, lib, symbol, data, dim)
    if not check["match"] or check["n_finite"] != 20 or check["n_nonfinite_grad"]:
        raise ValueError(f"failed kernel check: {check}")
    settings = {"chains": 4, "cores": 4, "tune": 1000, "draws": 1000}
    paths = {"inline": (None, arviz_base.from_dict), "packed": (dim, sampling._trace_tree)}
    # One unreported pair warms Python imports and the filesystem on both paths.
    for i, seed in enumerate([99, *seeds]):
        order = ["inline", "packed"] if i % 2 else ["packed", "inline"]
        row = {"seed": seed, "order": order, "load": os.getloadavg()}
        traces = {}
        for name in order:
            trace_dim, convert = paths[name]
            with patch.object(sampling, "_trace_tree", convert):
                start = time.perf_counter()
                raw = runners.run_mojo(lib, symbol, data=data, extra=("--target-accept", "0.95"),
                                       seed=seed, trace_dim=trace_dim, **settings)
                returned = time.perf_counter()
                traces[name] = sampling.raw_to_datatree(model, raw, tuning_steps=settings["tune"])
                end = time.perf_counter()
            if ("_packed_draws" in raw) != (name == "packed"):
                raise ValueError("expected a driver with --draws-out support")
            driver = raw["sample_seconds"]
            row[name] = {"wall_s": end - start, "driver_s": driver,
                         "transfer_s": returned - start - driver, "conversion_s": end - returned}
            del raw
        a, b = traces["inline"], traces["packed"]
        if a.groups != b.groups or any(not a[g].to_dataset().equals(b[g].to_dataset()) for g in a.groups):
            raise ValueError(f"different trace at seed {seed}")
        row["divergences"] = int(a.sample_stats["diverging"].sum().item())
        if i:
            yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        for row in paired_runs(range(100, 120)):
            print(json.dumps(row, allow_nan=False), file=f, flush=True)


if __name__ == "__main__":
    main()
