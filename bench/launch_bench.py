"""Launch benchmarks: what a user waits for, not sampling time alone.

USAGE
  python bench/launch_bench.py end-to-end [--reps 3] [--models a,b] [--impls mojo,nutpie,pymc]
  python bench/launch_bench.py large      [--models geo_mmm,poisson_glm] [--impls mojo,nutpie]
  python bench/launch_bench.py tables
  python bench/launch_bench.py worker --impl mojo --model poisson_glm --size small

end-to-end
    Small models at pm.sample's defaults (4 chains, 1000 warmup + 1000 draws). Every fit runs
    in a new Python process and is timed from "the model object exists" to "the draws are in
    an InferenceData": compiling the model is included. Each repetition does a first run with
    empty compile caches (Mojo, PyTensor C, Numba) and a second run that reuses them.
large
    Models people wait for: a region-level media mix model and regressions with a million
    rows. 4 chains, 1000 warmup + 10,000 draws, compile time included, with effective sample
    size, R-hat and Monte Carlo error, and a check that the samplers agree on the posterior.
tables
    Print both tables from the recorded results (bench/launch/*.jsonl).

Runs are sequential: nothing here runs two fits at once.
"""
import argparse, json, os, pathlib, subprocess, sys, tempfile, time

T_START = time.perf_counter()

import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "bench" / "launch"
IMPLS = {"mojo": "pytensor-mojo", "nutpie": "nutpie", "pymc": "PyMC"}


# ---------------------------------------------------------------- one fit, in this process
def _fit(impl, model, tune, draws, chains, seed):
    """Compile and sample. Returns (idata, seconds spent sampling or None)."""
    if impl == "mojo":
        from pytensor_mojo.sample import sample
        idata = sample(model, draws, tune=tune, chains=chains, cores=chains, random_seed=seed,
                       progressbar=False, quiet=True, compute_convergence_checks=False)
        return idata, float(idata.attrs["sampling_time"])
    if impl == "nutpie":
        import nutpie
        compiled = nutpie.compile_pymc_model(model)
        t = time.perf_counter()
        idata = nutpie.sample(compiled, draws=draws, tune=tune, chains=chains, cores=chains, seed=seed,
                              progress_bar=False)
        return idata, time.perf_counter() - t
    if impl == "pymc":
        import pymc as pm
        idata = pm.sample(draws, model=model, tune=tune, chains=chains, cores=chains, random_seed=seed,
                          progressbar=False, compute_convergence_checks=False)
        return idata, None
    raise ValueError(f"unknown impl {impl!r}")


def _summary(idata, model):
    """Per scalar of every free variable: name, mean, sd, mcse, bulk ESS, R-hat."""
    from nuts_bench.runners import summarize
    post = idata["posterior"]
    rows = summarize({v.name: np.asarray(post[v.name].values) for v in model.free_RVs})
    names = list(rows)
    return names, {k: np.array([rows[n][k] for n in names]) for k in ("mean", "sd", "mcse", "ess_bulk", "rhat")}


def worker(a):
    sys.path[:0] = [str(ROOT), str(ROOT / "bench")]
    import pymc as pm  # noqa: F401
    import launch_models
    if a.impl == "mojo":
        import pytensor_mojo.sample  # noqa: F401
    elif a.impl == "nutpie":
        import nutpie  # noqa: F401
    import_s = time.perf_counter() - T_START
    t = time.perf_counter()
    model = launch_models.build(a.model, a.size)
    build_model_s = time.perf_counter() - t
    t = time.perf_counter()
    idata, sample_s = _fit(a.impl, model, a.tune, a.draws, a.chains, a.seed)
    fit_s = time.perf_counter() - t
    names, s = _summary(idata, model)
    if a.summary:
        np.savez(a.summary, names=np.array(names), **s)
    stats = idata["sample_stats"]
    rec = dict(impl=a.impl, model=a.model, size=a.size, tune=a.tune, draws=a.draws, chains=a.chains, seed=a.seed,
               dim=int(sum(np.size(v) for v in model.initial_point().values())),
               import_s=import_s, build_model_s=build_model_s, fit_s=fit_s, sample_s=sample_s,
               compile_s=None if sample_s is None else fit_s - sample_s,
               min_ess=float(s["ess_bulk"].min()), max_rhat=float(s["rhat"].max()),
               max_mcse_sd=float((s["mcse"] / s["sd"]).max()),
               divergences=int(np.asarray(stats["diverging"].values).sum()) if "diverging" in stats else None)
    print(json.dumps(rec))


# ---------------------------------------------------------------- one fit, in a new process
def cache_env(cache_dir, base=None):
    """Environment that keeps every compile cache (Mojo libraries, PyTensor's C modules,
    Numba) under ``cache_dir``: an empty directory gives a first run, a reused one a later run."""
    cache_dir = pathlib.Path(cache_dir)
    env = dict(os.environ if base is None else base)
    env["PYTENSOR_MOJO_CACHE"] = str(cache_dir / "mojo")
    env["NUMBA_CACHE_DIR"] = str(cache_dir / "numba")
    flags = [f for f in env.get("PYTENSOR_FLAGS", "").split(",") if f and not f.startswith("base_compiledir=")]
    env["PYTENSOR_FLAGS"] = ",".join(flags + [f"base_compiledir={cache_dir / 'pytensor'}"])
    return env


def run_worker(impl, model, size, *, tune=1000, draws=1000, chains=4, seed=1, cache_dir=None, summary_path=None,
               timeout=None):
    """Fit in a new Python process; returns the worker's record plus ``process_s``, the wall
    time of the whole process (interpreter start, imports, building the model, the fit and
    the summary statistics)."""
    cmd = [sys.executable, str(pathlib.Path(__file__).resolve()), "worker", "--impl", impl, "--model", model,
           "--size", size, "--tune", str(tune), "--draws", str(draws), "--chains", str(chains), "--seed", str(seed)]
    if summary_path is not None:
        cmd += ["--summary", str(summary_path)]
    env = None
    if cache_dir is not None:
        pathlib.Path(cache_dir).mkdir(parents=True, exist_ok=True)
        env = cache_env(cache_dir)
    t = time.perf_counter()
    r = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=ROOT, timeout=timeout)
    process_s = time.perf_counter() - t
    if r.returncode != 0:
        raise RuntimeError(f"{impl} {model}:{size} failed\n{r.stderr[-3000:]}")
    rec = json.loads(r.stdout.strip().splitlines()[-1])
    rec["process_s"] = process_s
    return rec


def posterior_gap(a, b):
    """Largest difference between two runs' posterior means, in posterior standard deviations."""
    if list(a["names"]) != list(b["names"]):
        raise ValueError("the two summaries describe different variables")
    sd = 0.5 * (np.asarray(a["sd"]) + np.asarray(b["sd"]))
    return float(np.max(np.abs(np.asarray(a["mean"]) - np.asarray(b["mean"])) / sd))


# ---------------------------------------------------------------- drivers
def _machine():
    import platform
    return dict(machine=platform.machine(), system=platform.system(), cpus=os.cpu_count(),
                load_1min=round(os.getloadavg()[0], 2), when=time.strftime("%Y-%m-%dT%H:%M:%S"))


def _append(path, rec):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(rec) + "\n")


def end_to_end(a):
    out = pathlib.Path(a.out or OUT / "end_to_end.jsonl")
    for model in a.models.split(","):
        for rep in range(a.reps):
            for impl in a.impls.split(","):
                with tempfile.TemporaryDirectory() as d:
                    for cache in ("cold", "warm"):
                        rec = run_worker(impl, model, a.size, tune=a.tune, draws=a.draws, chains=a.chains,
                                         seed=100 + rep, cache_dir=d)
                        rec.update(cache=cache, rep=rep, **_machine())
                        _append(out, rec)
                        print(f"{model} {impl} rep {rep} {cache}: fit {rec['fit_s']:.2f}s "
                              f"(process {rec['process_s']:.2f}s, load {rec['load_1min']})", flush=True)
    print(end_to_end_table(load(out)))


def large(a):
    out = pathlib.Path(a.out or OUT / "large.jsonl")
    sums = out.parent / "summaries"
    sums.mkdir(parents=True, exist_ok=True)
    for model in a.models.split(","):
        for impl in a.impls.split(","):
            with tempfile.TemporaryDirectory() as d:
                sp = sums / f"{model}_{a.size}_{impl}.npz"
                rec = run_worker(impl, model, a.size, tune=a.tune, draws=a.draws, chains=a.chains, seed=a.seed,
                                 cache_dir=d, summary_path=sp)
            rec.update(cache="cold", **_machine())
            _append(out, rec)
            print(f"{model} {impl}: fit {rec['fit_s']:.1f}s, min ESS {rec['min_ess']:.0f}, "
                  f"max R-hat {rec['max_rhat']:.4f}, divergences {rec['divergences']}", flush=True)
    recs = load(out)
    print(large_table(recs, gaps=gaps(recs, sums)))


def gaps(recs, sums):
    """model -> posterior_gap(pytensor-mojo, nutpie), where both summaries were saved."""
    res = {}
    for model, size in _groups(recs):
        p = [sums / f"{model}_{size}_{impl}.npz" for impl in ("mojo", "nutpie")]
        if all(q.exists() for q in p):
            res[model] = posterior_gap(np.load(p[0]), np.load(p[1]))
    return res


def load(path):
    return [json.loads(line) for line in pathlib.Path(path).read_text().splitlines() if line.strip()]


# ---------------------------------------------------------------- tables
def label(model, size):
    sys.path[:0] = [p for p in (str(ROOT / "bench"),) if p not in sys.path]
    import launch_models
    k = launch_models.MODELS[model][1][size]
    return {"eight_schools": "Eight schools",
            "poisson_glm": "Poisson regression, {N:,} rows",
            "hier_regression": "Varying-intercept regression, {N:,} rows, {G} groups",
            "geo_mmm": "Media mix model, {G} regions, {T} weeks, {C} channels"}[model].format(**k)


def _versus(nutpie_s, s):
    if nutpie_s >= s:
        return f"{nutpie_s / s:.1f}x faster"
    return f"{s / nutpie_s:.1f}x slower"


def _groups(recs):
    """(model, size) pairs present in ``recs``, in the order of launch_models.MODELS."""
    sys.path[:0] = [p for p in (str(ROOT / "bench"),) if p not in sys.path]
    import launch_models
    order = list(launch_models.MODELS)
    return sorted({(r["model"], r["size"]) for r in recs}, key=lambda k: (order.index(k[0]), k[1]))


def end_to_end_table(recs):
    """Median seconds from model object to draws, compile included: first and later runs."""
    out = ["| Model | Sampler | First run (s) | Later runs (s) | Later runs vs nutpie |", "|---|---|---|---|---|"]
    for model, size in _groups(recs):
        med = {}
        for r in recs:
            if (r["model"], r["size"]) == (model, size):
                med.setdefault((r["impl"], r["cache"]), []).append(r["fit_s"])
        med = {k: float(np.median(v)) for k, v in med.items()}
        first = True
        for impl in IMPLS:
            if (impl, "cold") not in med:
                continue
            warm = med[(impl, "warm")]
            vs = "" if impl == "nutpie" or ("nutpie", "warm") not in med else _versus(med[("nutpie", "warm")], warm)
            out.append(f"| {label(model, size) if first else ''} | {IMPLS[impl]} | {med[(impl, 'cold')]:.1f} | "
                       f"{warm:.1f} | {vs} |".replace("|  |", "| |"))
            first = False
    return "\n".join(out)


def duration(s):
    s = int(round(s))
    if s < 60:
        return f"{s} s"
    if s < 3600:
        return f"{s // 60} min {s % 60} s"
    return f"{s // 3600} h {s % 3600 // 60} min"


def _rate(x):
    return f"{x:,.0f}" if x >= 10 else f"{x:.2g}"


def large_table(recs, gaps=None):
    """Total time (compile included) and sampling quality for the large models."""
    out = ["| Model | Sampler | Total time | Min. ESS | ESS per second | Max. R-hat | Max. MCSE/SD | Divergences | "
           "vs nutpie |", "|---|---|---|---|---|---|---|---|---|"]
    for model, size in _groups(recs):
        runs = {}
        for r in recs:
            if (r["model"], r["size"]) == (model, size):
                runs.setdefault(r["impl"], []).append(r)
        # a fit run more than once: median time, diagnostics of the latest run
        by = {impl: dict(rs[-1], fit_s=float(np.median([r["fit_s"] for r in rs]))) for impl, rs in runs.items()}
        first = True
        for impl in IMPLS:
            if impl not in by:
                continue
            r = by[impl]
            vs = "" if impl == "nutpie" or "nutpie" not in by else _versus(by["nutpie"]["fit_s"], r["fit_s"])
            out.append(f"| {label(model, size) if first else ''} | {IMPLS[impl]} | {duration(r['fit_s'])} | "
                       f"{r['min_ess']:,.0f} | {_rate(r['min_ess'] / r['fit_s'])} | {r['max_rhat']:.3f} | "
                       f"{r['max_mcse_sd']:.3f} | {r['divergences']} | {vs} |".replace("|  |", "| |"))
            first = False
    for model, size in _groups(recs):
        if model in (gaps or {}):
            out += ["", f"{label(model, size)}: the two samplers' posterior means differ by at most "
                        f"{gaps[model]:.2f} posterior standard deviations."]
    return "\n".join(out)


def tables(a):
    e, l = OUT / "end_to_end.jsonl", OUT / "large.jsonl"
    if e.exists():
        print(end_to_end_table(load(e)), "\n")
    if l.exists():
        recs = load(l)
        print(large_table(recs, gaps=gaps(recs, OUT / "summaries")))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, draws, models, impls, size):
        p.add_argument("--models", default=models)
        p.add_argument("--impls", default=impls)
        p.add_argument("--size", default=size)
        p.add_argument("--tune", type=int, default=1000)
        p.add_argument("--draws", type=int, default=draws)
        p.add_argument("--chains", type=int, default=4)
        p.add_argument("--out", default=None)

    p = sub.add_parser("end-to-end")
    common(p, 1000, "eight_schools,poisson_glm,hier_regression,geo_mmm", "mojo,nutpie,pymc", "small")
    p.add_argument("--reps", type=int, default=3)
    p.set_defaults(fn=end_to_end)
    p = sub.add_parser("large")
    common(p, 10_000, "geo_mmm,poisson_glm,hier_regression", "mojo,nutpie", "large")
    p.add_argument("--seed", type=int, default=1)
    p.set_defaults(fn=large)
    p = sub.add_parser("tables")
    p.set_defaults(fn=tables)
    p = sub.add_parser("worker")
    for name in ("impl", "model", "size"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--tune", type=int, default=1000)
    p.add_argument("--draws", type=int, default=1000)
    p.add_argument("--chains", type=int, default=4)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--summary", default=None)
    p.set_defaults(fn=worker)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
