"""Compile time of the large Scan bodies: the posteriordb ODE ports (RK4 in a Scan, #26).

Times what ``compile_model_capi`` does, stage by stage, ``--reps`` times per port:

* ``rewrites``: ``pytensor.function`` with the MojoND rewrites (this includes PyTensor's
  rewrite of every Scan inner graph);
* ``mojo``: code generation plus ``mojo build`` into a fresh cache directory (no cache hit);
* ``total``: both, plus building the logp / gradient graph.

Compile times are noisy when other builds run on the machine: medians of several repetitions
are reported, with the 1-minute load average. Results are merged into
``bench/scan_compile_time.json`` under ``--label``.

    python bench/scan_compile_time.py --reps 5 --label after
"""
import argparse
import json
import os
import pathlib
import statistics
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "bench" / "posteriordb")]

PORTS = ["hudson_lynx_hare-lotka_volterra", "one_comp_mm_elim_abs-one_comp_mm_elim_abs"]


def once(name):
    import models as M
    import pytensor
    from pytensor.compile.mode import Mode

    from pytensor_mojo import ndcodegen
    from pytensor_mojo.ndlinker import QUERY, _Capture, flat_logp_grad
    t0 = time.perf_counter()
    model = M.MODELS[name].build(M.load_data(name))
    q, lp, g, dim = flat_logp_grad(model)
    t1 = time.perf_counter()
    _Capture.sink.clear()
    pytensor.function([q], [lp, g], mode=Mode(_Capture(), QUERY))
    t2 = time.perf_counter()
    with tempfile.TemporaryDirectory() as d:
        was, ndcodegen.CACHE = ndcodegen.CACHE, pathlib.Path(d)
        try:
            _, info = ndcodegen.build_library(_Capture.sink[-1], "pdbode", flat_input_dim=dim)
        finally:
            ndcodegen.CACHE = was
    t3 = time.perf_counter()
    return {"graph": t1 - t0, "rewrites": t2 - t1, "mojo": t3 - t2, "total": t3 - t0}, info["source"].count("\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--label", default="latest")
    ap.add_argument("--out", default=str(ROOT / "bench" / "scan_compile_time.json"))
    ap.add_argument("--ports", nargs="*", default=PORTS)
    a = ap.parse_args()
    res = {}
    for name in a.ports:
        runs, loads = [], []
        for _ in range(a.reps):
            r, lines = once(name)
            runs.append(r)
            loads.append(round(os.getloadavg()[0], 1))
        res[name] = {k: {"median_s": round(statistics.median(x[k] for x in runs), 2),
                             "runs_s": [round(x[k], 2) for x in runs]} for k in runs[0]}
        res[name].update(source_lines=lines, load_avg_1m=loads)
        print(name, json.dumps({k: v["median_s"] if isinstance(v, dict) else v for k, v in res[name].items()}),
              flush=True)
    p = pathlib.Path(a.out)
    allres = json.loads(p.read_text()) if p.exists() else {}
    allres[a.label] = res
    p.write_text(json.dumps(allres, indent=1) + "\n")


if __name__ == "__main__":
    main()
