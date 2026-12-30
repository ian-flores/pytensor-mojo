"""Check generated log densities and gradients before the baseline fits (#89, #91).

Run from the checkout with python bench/baselines/check_mojo.py --out checks.jsonl.
Uses the same full-sized PyMC builders as the workers. No sampling or timing.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "bench")]

from baselines import models  # noqa: E402
from posteriordb.sweep import check_vs_pymc  # noqa: E402

from pytensor_mojo.ndlinker import compile_model_capi  # noqa: E402


def check(name):
    model = models.build(name, include_stan_data=False).model
    symbol = f"baseline_{name}"
    lib, data, dim, _ = compile_model_capi(model, symbol)
    result = check_vs_pymc(model, lib, symbol, data, dim, n_points=20, seed=42, rtol=1e-10)
    ok = result["match"] and result["n_finite"] == 20 and result["n_nonfinite_grad"] == 0
    return {"model": name, "size": "full", "dim": dim, "seed": 42, "ok": ok, **result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", default=",".join(models.MODELS), help="comma-separated model names")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    names = args.models.split(",")
    if len(names) != len(set(names)) or set(names) - models.MODELS.keys():
        parser.error("--models must list distinct baseline models")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    failed = []
    with args.out.open("x") as output:
        for name in names:
            result = check(name)
            print(json.dumps(result, allow_nan=False), file=output, flush=True)
            print(name, "OK" if result["ok"] else "FAIL", flush=True)
            if not result["ok"]:
                failed.append(name)
    if failed:
        raise SystemExit(f"PyMC checks failed for {failed}")


if __name__ == "__main__":
    main()
