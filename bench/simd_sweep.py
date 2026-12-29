"""Time generated CPU kernels with different vector widths and unroll factors.

Run on each host with pixi run python bench/simd_sweep.py --out FILE [--asm-dir DIR].
Keep the default (8, 1) as a control. One set of builds, then interleaved timing
rounds from Rust with no interpreter or compilation time in the measured loop.
Use --check-pymc with a separate output file to check all kernels against PyMC
at 20 random points per model without taking timings.
"""

import argparse
import json
import os
import pathlib
import platform
import random
import statistics
import subprocess
import sys
import tempfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nuts_bench.runners import BIN, cpu_name  # noqa: E402

MODELS = ("hlr", "poisson", "studentt")


def host():
    flags = set()
    if sys.platform == "linux":
        for line in pathlib.Path("/proc/cpuinfo").read_text().splitlines():
            key, _, val = line.partition(":")
            if key.strip().lower() in ("flags", "features"):
                flags.update(val.split())
                break
    return {
        "cpu": cpu_name(),
        "platform": platform.platform(),
        "features": sorted(flags),
        "mojo": subprocess.check_output(["mojo", "--version"], text=True).strip(),
    }


def require_avx2_only():
    """Check the features exposed to Linux on every CPU, independently of compiler flags."""
    if sys.platform != "linux" or platform.machine() != "x86_64":
        raise ValueError("the AVX2-only protocol requires Linux x86-64")
    flags = [line.partition(":")[2].split() for line in pathlib.Path("/proc/cpuinfo").read_text().splitlines()
             if line.partition(":")[0].strip() == "flags"]
    if not flags or any("avx2" not in row or "avx512f" in row for row in flags):
        raise ValueError("the AVX2-only protocol requires avx2 without avx512f on every CPU")


def make_model(name):
    import phase4_sampling as p4

    from pytensor_mojo import hlr_ref

    return {
        "hlr": lambda: hlr_ref.build_model(hlr_ref.make_data()),
        "poisson": p4.poisson_glm,
        "studentt": p4.robust_regression,
    }[name]()


def build(models, directory):
    from pytensor_mojo import ndcodegen as nd
    from pytensor_mojo.ndlinker import CapiModel, compile_model_capi

    result = {}
    for name in models:
        model = make_model(name)
        symbol = f"sweep_{name}_{nd.W}_{nd.UNROLL}"
        so, data, dim, info = compile_model_capi(model, symbol)
        if nd.UNROLL > 1 and f"comptime for u in range({nd.UNROLL})" not in info["source"]:
            raise RuntimeError(f"{name} has no unrolled loop")
        fp = directory / f"{symbol}.f64"
        data.astype("<f8").tofile(fp)
        fn = CapiModel(so, symbol, data)
        checks = []
        for q in (np.full(dim, 0.1), np.random.default_rng(17).normal(scale=0.2, size=dim)):
            rc, lp, g = fn(q)
            if rc or not np.isfinite(lp) or not np.isfinite(g).all():
                raise ValueError(f"invalid evaluation in {symbol}")
            checks.append([lp, *g])
        result[name] = {"lib": str(so), "symbol": symbol, "data": str(fp), "dim": dim, "checks": checks}
    print("RESULT " + json.dumps(result))


def compile_all(a, directory):
    controls = {}
    combos = list(dict.fromkeys([(8, 1)] + [(w, u) for w in a.widths for u in a.unroll]))
    kernels = {}
    for w, u in combos:
        env = dict(os.environ, PYTENSOR_MOJO_SIMD=str(w), PYTENSOR_MOJO_UNROLL=str(u))
        cmd = [
            sys.executable,
            str(pathlib.Path(__file__).resolve()),
            "--build",
            str(directory),
            "--models",
            *a.models,
        ]
        stdout = subprocess.check_output(cmd, env=env, text=True)
        for name, k in json.loads(stdout.split("RESULT ")[-1]).items():
            np.testing.assert_allclose(
                k["checks"], controls.setdefault(name, k["checks"]), rtol=1e-10, atol=1e-9, err_msg=k["symbol"]
            )
            if a.asm_dir:
                a.asm_dir.mkdir(parents=True, exist_ok=True)
                with (a.asm_dir / (k["symbol"] + ".asm")).open("w") as f:
                    subprocess.run(["objdump", "-d", k["lib"]], stdout=f, check=True)
            kernels[name, w, u] = k
        print(f"Checked width {w}, unroll {u}", file=sys.stderr, flush=True)
    return kernels


def check_pymc(a, directory):
    """Compare each width and unroll directly to PyMC, including the control."""
    import pymc
    import pytensor
    from posteriordb.sweep import check_vs_pymc

    kernels = compile_all(a, directory)
    models = {name: make_model(name) for name in a.models}
    checks = []
    for (name, width, unroll), k in kernels.items():
        result = check_vs_pymc(models[name], k["lib"], k["symbol"], np.fromfile(k["data"], dtype="<f8"),
                               k["dim"], n_points=20, seed=42, rtol=1e-10)
        checks.append(dict(model=name, width=width, unroll=unroll, **result))
    return {
        "host": host(),
        "versions": {"pymc": pymc.__version__, "pytensor": pytensor.__version__, "numpy": np.__version__},
        "seed": 42,
        "checks": checks,
    }


def sweep(a, directory):
    env = host()
    kernels = compile_all(a, directory)
    samples = {key: [] for key in kernels}
    order = list(kernels)
    rng = random.Random(0)
    for _ in range(a.reps):
        rng.shuffle(order)
        for key in order:
            k = kernels[key]
            cmd = [
                str(BIN),
                "--lib",
                k["lib"],
                "--model",
                k["symbol"],
                "--data",
                k["data"],
                "--bench-evals",
                str(a.evals),
            ]
            r = json.loads(subprocess.check_output(cmd, text=True))
            if not np.isfinite(r["checksum"]) or not r["ns_per_eval"] > 0:
                raise RuntimeError(f"invalid timing for {key}")
            samples[key].append(r["ns_per_eval"] / 1000)
    return {
        "host": env,
        "evals": a.evals,
        "load_1min": os.getloadavg()[0],
        "runs": [{"model": m, "width": w, "unroll": u, "us": xs} for (m, w, u), xs in samples.items()],
    }


def table(doc):
    out = [
        doc["host"]["cpu"],
        "",
        "| Model | Lanes | Unroll | Median (µs) | Min–max (µs) |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in sorted(doc["runs"], key=lambda r: (r["model"], r["width"], r["unroll"])):
        us = r["us"]
        out.append(
            f"| {r['model']} | {r['width']} | {r['unroll']} | {statistics.median(us):.3f} | "
            f"{min(us):.3f}–{max(us):.3f} |"
        )
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    ap.add_argument("--widths", type=int, nargs="+", choices=(4, 8, 16), default=[4, 8, 16])
    ap.add_argument("--unroll", type=int, nargs="+", choices=(1, 2, 4), default=[2, 4])
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--evals", type=int, default=20000)
    ap.add_argument("--out", type=pathlib.Path)
    ap.add_argument("--asm-dir", type=pathlib.Path)
    ap.add_argument("--check-pymc", action="store_true", help="check against PyMC instead of timing")
    ap.add_argument("--require-avx2-only", action="store_true",
                    help="require Linux x86-64 with avx2 and without avx512f before building")
    ap.add_argument("--build", type=pathlib.Path, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.require_avx2_only:
        try:
            require_avx2_only()
        except ValueError as exc:
            ap.error(str(exc))
    if a.build:
        return build(a.models, a.build)
    if a.reps < 1 or a.evals < 1 or not a.out:
        ap.error("provide --out and positive --reps and --evals")
    with tempfile.TemporaryDirectory() as d:
        doc = (check_pymc if a.check_pymc else sweep)(a, pathlib.Path(d))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(doc, indent=2) + "\n")
    if a.check_pymc:
        failed = [(c["model"], c["width"], c["unroll"]) for c in doc["checks"]
                  if not c["match"] or c["n_finite"] != c["n_points"] or c["n_nonfinite_grad"]]
        if failed:
            raise SystemExit(f"Failed PyMC checks (model, width, unroll): {failed}")
        print(f"All {len(doc['checks'])} kernels matched PyMC at 20 points each.")
    else:
        print(table(doc))


if __name__ == "__main__":
    main()
