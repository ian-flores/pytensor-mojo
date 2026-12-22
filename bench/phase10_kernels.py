"""Phase 10: logp+grad kernel time per evaluation, before vs after vectorized psi/erf/erfc/erfcx.

"Before" is a source tree given by --before-root (for example an export of the previous
release: `git archive <rev> pytensor_mojo bench | tar -x -C DIR`), compiled in a fresh process.
A model the before tree cannot compile (the censored normal needs Erfcx, which Phase 10 adds)
is compared against this tree with PYTENSOR_MOJO_LIBM=1 instead, i.e. per-lane libm erf/erfc
and a per-lane erfcx; the "baseline" field records which. Without --before-root every model
uses that LIBM baseline. The libraries are timed from Rust (mojo-nuts --bench-evals) in
alternation, 7 rounds, so both see the same machine load; min and median are reported.
Writes bench/phase10_kernels.json.

Usage: python bench/phase10_kernels.py [--before-root DIR] [--rounds 7]
"""
import argparse
import json
import os
import pathlib
import statistics
import subprocess
import sys
import tempfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODELS = ["beta_binomial_G200", "probit_N5000", "censored_normal_N5000"]


def probit(N=5000, K=3, seed=0):
    """Probit regression: Bernoulli with p = invprobit(X b), i.e. 0.5 erfc(-X b / sqrt 2)."""
    import pymc as pm
    r = np.random.default_rng(seed)
    X = r.normal(size=(N, K))
    y = (X @ np.array([0.8, -0.5, 0.3]) + r.normal(size=N) > 0).astype("int64")
    with pm.Model() as m:
        b = pm.Normal("b", np.float64(0), np.float64(1), shape=K)
        pm.Bernoulli("y", p=pm.math.invprobit(pm.math.dot(X, b)), observed=y)
    return m


def censored_normal(N=5000, seed=0):
    """Normal observations censored to [-1, 1.5]: normal logcdf / logccdf (erfc, erfcx) per row."""
    import pymc as pm
    r = np.random.default_rng(seed)
    y = np.clip(r.normal(0.3, 1.2, size=N), -1.0, 1.5)
    with pm.Model() as m:
        mu = pm.Normal("mu", np.float64(0), np.float64(2))
        sigma = pm.HalfNormal("sigma", np.float64(2))
        pm.Censored("y", pm.Normal.dist(mu, sigma), lower=np.float64(-1), upper=np.float64(1.5), observed=y)
    return m


CHILD = r'''
import sys, json
sys.path[:0] = [{root!r}, {root!r} + "/bench", {here!r} + "/bench"]
from pytensor_mojo.ndlinker import compile_model_capi
import phase4_sampling as p4
import phase10_kernels as p10
builders = {{"beta_binomial_G200": p4.MODELS["beta_binomial_G200"], "probit_N5000": p10.probit,
             "censored_normal_N5000": p10.censored_normal}}
out = {{}}
for key in {models!r}:
    sym = "k10_" + key.split("_")[0] + "_" + {tag!r}
    try:
        so, data, dim, _ = compile_model_capi(builders[key](), sym)
    except NotImplementedError as e:
        out[key] = None
        continue
    dpath = {scratch!r} + "/" + sym + ".f64"
    data.astype("<f8").tofile(dpath)
    out[key] = [str(so), sym, dpath, int(len(data) > 1000)]
print("RESULT " + json.dumps(out))
'''


def build(root, libm, tag, scratch, models):
    env = dict(os.environ, PYTENSOR_MOJO_LIBM="1" if libm else "0")
    code = CHILD.format(root=str(root), here=str(ROOT), models=models, tag=tag, scratch=scratch)
    r = subprocess.run([sys.executable, "-c", code], check=False, env=env, capture_output=True, text=True, cwd=root)
    line = [l for l in r.stdout.splitlines() if l.startswith("RESULT ")]
    if not line:
        raise SystemExit(r.stdout[-2000:] + r.stderr[-3000:])
    return json.loads(line[0][7:])


def bench_evals(so, sym, dpath, big):
    binp = ROOT / "sampler" / "target" / "release" / "mojo-nuts"
    n = "20000" if big else "200000"
    out = subprocess.run([str(binp), "--lib", so, "--model", sym, "--data", dpath, "--bench-evals", n],
                         capture_output=True, text=True, check=True).stdout
    return json.loads(out)["ns_per_eval"] / 1e3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--before-root", default=None)
    ap.add_argument("--rounds", type=int, default=7)
    a = ap.parse_args()
    with tempfile.TemporaryDirectory() as scratch:
        after = build(ROOT, False, "after", scratch, MODELS)
        libm = build(ROOT, True, "libm", scratch, MODELS)
        before, baseline = dict(libm), {k: "this tree, PYTENSOR_MOJO_LIBM=1" for k in MODELS}
        if a.before_root:
            prev = build(pathlib.Path(a.before_root).resolve(), False, "before", scratch, MODELS)
            for k, v in prev.items():
                if v is not None:
                    before[k], baseline[k] = v, "main before Phase 10 (--before-root)"
        t = {k: {"before": [], "after": []} for k in MODELS}
        for _ in range(a.rounds):
            for k in MODELS:
                t[k]["before"].append(bench_evals(*before[k]))
                t[k]["after"].append(bench_evals(*after[k]))
    res = {}
    for k in MODELS:
        b, f = min(t[k]["before"]), min(t[k]["after"])
        res[k] = {"before_us": b, "after_us": f, "speedup": b / f, "baseline": baseline[k],
                      "before_median_us": statistics.median(t[k]["before"]),
                      "after_median_us": statistics.median(t[k]["after"])}
    (ROOT / "bench" / "phase10_kernels.json").write_text(json.dumps(res, indent=1))
    print("| model | baseline | before, min (median) us | after, min (median) us | speedup (min) |")
    print("|---|---|---|---|---|")
    for k, v in res.items():
        print(f"| {k} | {v['baseline']} | {v['before_us']:.3f} ({v['before_median_us']:.3f}) | "
              f"{v['after_us']:.3f} ({v['after_median_us']:.3f}) | {v['speedup']:.2f}x |")


if __name__ == "__main__":
    main()
