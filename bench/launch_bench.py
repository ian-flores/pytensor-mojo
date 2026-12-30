"""Launch benchmarks: what a user waits for, not sampling time alone.

USAGE
  python bench/launch_bench.py end-to-end [--reps 3] [--models a,b] [--impls mojo,nutpie,pymc]
  python bench/launch_bench.py large      [--models geo_mmm,poisson_glm] [--impls mojo,nutpie]
  python bench/launch_bench.py large-report PATH
  python bench/launch_bench.py single-thread [--reps 5] [--size small]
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
large-report
    Check a completed large-model experiment and print its table without running any fits.
single-thread
    One chain, 1000 warmup + 4000 draws. Time from the compiled model to an ArviZ
    DataTree on both sides. Measure cold compilation separately. Each worker starts
    with BLAS and OpenMP limited to one thread.
tables
    Print tables from the recorded results (bench/launch/*.jsonl).

Runs are sequential: nothing here runs two fits at once.
"""
import argparse
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import time

T_START = time.perf_counter()

import benchmark_source  # noqa: E402
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "bench" / "launch"
IMPLS = {"mojo": "pytensor-mojo", "nutpie": "nutpie", "pymc": "PyMC"}
LARGE_MODELS = ("geo_mmm", "poisson_glm", "hier_regression")
LARGE_IMPLS = ("mojo", "nutpie")
LARGE_FIT = {"size": "large", "chains": 4, "tune": 1000, "draws": 10_000}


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


def _single_fit(impl, model, seed):
    """Use the same wall-clock boundaries for both backends, including trace conversion."""
    from nuts_bench.runners import compile_nutpie, run_mojo, run_nutpie
    from pytensor_mojo.ndlinker import compile_model_capi
    from pytensor_mojo.sample import raw_to_datatree

    kw = {"tune": 1000, "draws": 4000, "chains": 1, "cores": 1, "seed": seed}
    if impl == "mojo":
        start = time.perf_counter()
        lib, data, _, _ = compile_model_capi(model, "single")
        compile_s = time.perf_counter() - start
        start = time.perf_counter()
        raw = run_mojo(lib, "single", data=data, **kw)
        idata = raw_to_datatree(model, raw, tuning_steps=kw["tune"])
        wall_s = time.perf_counter() - start
    elif impl == "nutpie":
        cm, compile_s = compile_nutpie(model)
        idata, wall_s = run_nutpie(cm, **kw)
    else:
        raise ValueError("single-thread supports mojo and nutpie")
    return idata, compile_s, wall_s


def _summary(idata, model):
    """Per scalar of every free variable: name, mean, sd, mcse, bulk ESS, R-hat."""
    from nuts_bench.runners import summarize
    post = idata["posterior"]
    rows = summarize({v.name: np.asarray(post[v.name].values) for v in model.free_RVs})
    names = list(rows)
    return names, {k: np.array([rows[n][k] for n in names]) for k in ("mean", "sd", "mcse", "ess_bulk", "rhat")}


def worker(a):
    sys.path[:0] = [str(ROOT), str(ROOT / "bench")]
    import launch_models
    import pymc as pm  # noqa: F401
    if a.impl == "mojo":
        import pytensor_mojo.sample  # noqa: F401
    elif a.impl == "nutpie":
        import nutpie  # noqa: F401
    import_s = time.perf_counter() - T_START
    t = time.perf_counter()
    model = launch_models.build(a.model, a.size)
    build_model_s = time.perf_counter() - t
    t = time.perf_counter()
    if a.single:
        if (a.chains, a.tune, a.draws) != (1, 1000, 4000):
            raise ValueError("single-thread needs 1 chain, 1000 tune and 4000 draws")
        idata, compile_s, sample_s = _single_fit(a.impl, model, a.seed)
        fit_s = compile_s + sample_s
    else:
        idata, sample_s = _fit(a.impl, model, a.tune, a.draws, a.chains, a.seed)
        fit_s = time.perf_counter() - t
        compile_s = None if sample_s is None else fit_s - sample_s
    names, s = _summary(idata, model)
    if a.summary:
        np.savez(a.summary, names=np.array(names), **s)
    stats = idata["sample_stats"]
    rec = {"impl": a.impl, "model": a.model, "size": a.size, "tune": a.tune, "draws": a.draws, "chains": a.chains, "seed": a.seed,
               "dim": int(sum(np.size(v) for v in model.initial_point().values())),
               "import_s": import_s, "build_model_s": build_model_s, "fit_s": fit_s, "sample_s": sample_s,
               "compile_s": compile_s,
               "min_ess": float(s["ess_bulk"].min()), "max_rhat": float(s["rhat"].max()) if a.chains > 1 else None,
               "max_mcse_sd": float((s["mcse"] / s["sd"]).max()),
               "divergences": int(np.asarray(stats["diverging"].values).sum()) if "diverging" in stats else None}
    print(json.dumps(rec))


# ---------------------------------------------------------------- one fit, in a new process
def cache_env(cache_dir, base=None):
    """Environment that keeps every compile cache (Mojo libraries, PyTensor's C modules,
    Numba) under ``cache_dir``: an empty directory gives a first run, a reused one a later run."""
    cache_dir = pathlib.Path(cache_dir)
    env = dict(os.environ if base is None else base)
    env["PYTENSOR_MOJO_CACHE"] = str(cache_dir / "mojo")
    env["NUMBA_CACHE_DIR"] = str(cache_dir / "numba")
    # An explicit compiledir takes precedence over base_compiledir.
    flags = [f for f in env.get("PYTENSOR_FLAGS", "").split(",")
             if f and f.partition("=")[0].strip() not in ("compiledir", "base_compiledir")]
    env["PYTENSOR_FLAGS"] = ",".join(flags + [f"base_compiledir={cache_dir / 'pytensor'}"])
    return env


def run_worker(impl, model, size, *, tune=1000, draws=1000, chains=4, seed=1, cache_dir=None, summary_path=None,
               timeout=None, single=False, blas_threads=None):
    """Fit in a new Python process; returns the worker's record plus ``process_s``, the wall
    time of the whole process (interpreter start, imports, building the model, the fit and
    the summary statistics)."""
    cmd = [sys.executable, str(pathlib.Path(__file__).resolve()), "worker", "--impl", impl, "--model", model,
           "--size", size, "--tune", str(tune), "--draws", str(draws), "--chains", str(chains), "--seed", str(seed)]
    if single:
        cmd.append("--single")
        blas_threads = 1
    if summary_path is not None:
        cmd += ["--summary", str(summary_path)]
    env = None
    if cache_dir is not None:
        pathlib.Path(cache_dir).mkdir(parents=True, exist_ok=True)
        env = cache_env(cache_dir)
    if blas_threads is not None:
        from baselines.run import blas_env
        env = blas_env(os.environ if env is None else env, str(blas_threads))
        env["NUMBA_NUM_THREADS"] = str(blas_threads)
        env["RAYON_NUM_THREADS"] = str(blas_threads)
    t = time.perf_counter()
    r = subprocess.run(cmd, check=False, capture_output=True, text=True, env=env, cwd=ROOT, timeout=timeout)
    process_s = time.perf_counter() - t
    if r.returncode != 0:
        raise RuntimeError(f"{impl} {model}:{size} failed\n{r.stderr[-3000:]}")
    rec = json.loads(r.stdout.strip().splitlines()[-1])
    rec["process_s"] = process_s
    if blas_threads is not None:
        rec["blas_threads"] = blas_threads
    return rec


def posterior_gap(a, b, *, dim=None):
    """Largest difference between two runs' posterior means, in posterior standard deviations."""
    if list(a["names"]) != list(b["names"]):
        raise ValueError("the two summaries describe different variables")
    if dim is not None and len(a["names"]) != dim:
        raise ValueError(f"expected {dim} posterior variables, found {len(a['names'])}")
    for summary in (a, b):
        n = len(summary["names"])
        for key in ("mean", "sd"):
            values = np.asarray(summary[key])
            if not n or values.shape != (n,) or not np.isfinite(values).all():
                raise ValueError(f"invalid posterior {key}")
        if np.any(np.asarray(summary["sd"]) <= 0):
            raise ValueError("nonpositive posterior sd")
    sd = 0.5 * (np.asarray(a["sd"]) + np.asarray(b["sd"]))
    return float(np.max(np.abs(np.asarray(a["mean"]) - np.asarray(b["mean"])) / sd))


# ---------------------------------------------------------------- drivers
def _machine():
    import platform
    return {"machine": platform.machine(), "system": platform.system(), "cpus": os.cpu_count(),
                "load_1min": round(os.getloadavg()[0], 2), "when": time.strftime("%Y-%m-%dT%H:%M:%S")}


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


def _checkpoints(out, chains, tune, draws, size, reps, source):
    """Resume a file by sampler and seed without double counting earlier fits."""
    sys.path.insert(0, str(ROOT))
    from nuts_bench.runners import cpu_name
    if reps <= 0:
        raise ValueError("--reps must be positive")
    if not out.exists():
        return set()
    cpu = cpu_name()
    seen = set()
    records = load(out)
    benchmark_source.check(records, source)
    for r in records:
        key = (r["model"], r["impl"], r["seed"])
        settings = (r["chains"], r["tune"], r["draws"], r["size"], r.get("blas_threads"), r.get("cpu"))
        if settings != (chains, tune, draws, size, 1, cpu):
            raise ValueError(f"incompatible records in {out}, use a new --out")
        if key in seen:
            raise ValueError(f"duplicate {key} in {out}")
        seen.add(key)
    return seen


def large(a):
    if a.chains < 2:
        raise ValueError("large requires at least two chains to report R-hat")
    sys.path.insert(0, str(ROOT))
    from nuts_bench.runners import cpu_name
    out = pathlib.Path(a.out or OUT / "large_blas1.jsonl")
    source = benchmark_source.snapshot()
    done = _checkpoints(out, a.chains, a.tune, a.draws, a.size, a.reps, source)
    sums = out.parent / (out.stem + "_summaries")
    sums.mkdir(parents=True, exist_ok=True)
    for model in a.models.split(","):
        for rep in range(a.reps):
            for impl in a.impls.split(","):
                if (model, impl, a.seed + rep) in done:
                    continue
                with tempfile.TemporaryDirectory() as d:
                    sp = sums / f"{model}_{a.size}_{impl}_{a.seed + rep}.npz"
                    rec = run_worker(impl, model, a.size, tune=a.tune, draws=a.draws, chains=a.chains,
                                     seed=a.seed + rep, cache_dir=d, summary_path=sp, blas_threads=1)
                benchmark_source.require_unchanged(source)
                rec.update(source=source, cache="cold", rep=rep, cpu=cpu_name(), **_machine())
                _append(out, rec)
                print(f"{model} {impl} rep {rep}: fit {rec['fit_s']:.1f}s, min ESS {rec['min_ess']:.0f}, "
                      f"max R-hat {rec['max_rhat']:.4f}, divergences {rec['divergences']}", flush=True)
    full_fit = all(getattr(a, k) == v for k, v in LARGE_FIT.items())
    if (full_fit and a.reps >= 5 and set(a.models.split(",")) == set(LARGE_MODELS)
            and set(a.impls.split(",")) == set(LARGE_IMPLS)):
        print(large_report(out))
    else:
        recs = load(out)
        print(large_table(recs, gaps=gaps(recs, sums)))


def gaps(recs, sums):
    """Largest posterior gap per model. Check the pairings before opening any files."""
    pairs = []
    for model, size in _groups(recs):
        rows = [r for r in recs if (r["model"], r["size"]) == (model, size)]
        seeds = [{r["seed"] for r in rows if r["impl"] == impl and "rep" in r}
                 for impl in LARGE_IMPLS]
        if all(seeds) and seeds[0] != seeds[1]:
            raise ValueError(f"unpaired seeds for {model}: {sorted(seeds[0] ^ seeds[1])}")
        suffixes = [f"_{seed}" for seed in sorted(seeds[0] & seeds[1])]
        # The original pilot saved one unnumbered pair per model.
        if all(any(r["impl"] == impl and "rep" not in r for r in rows) for impl in LARGE_IMPLS):
            suffixes.append("")
        dims = {r.get("dim") for r in rows}
        if len(dims) != 1:
            raise ValueError(f"inconsistent dimensions for {model}")
        dim = dims.pop()
        for suffix in suffixes:
            paths = [sums / f"{model}_{size}_{impl}{suffix}.npz" for impl in LARGE_IMPLS]
            pairs.append((model, dim, paths))
    res = {}
    for model, dim, (a, b) in pairs:
        with np.load(a) as left, np.load(b) as right:
            try:
                gap = posterior_gap(left, right, dim=dim)
            except (KeyError, ValueError) as exc:
                raise ValueError(f"{a.name} and {b.name}: {exc}") from exc
            res[model] = max(res.get(model, 0), gap)
    return res


def large_report(path):
    """Require the complete paired protocol for issue #91, including every summary."""
    path = pathlib.Path(path)
    recs = load(path)
    benchmark_source.check(recs)
    settings = {**LARGE_FIT, "blas_threads": 1, "cache": "cold"}
    hosts = set()
    seeds = {(m, i): set() for m in LARGE_MODELS for i in LARGE_IMPLS}
    for line, r in enumerate(recs, 1):
        key = (r.get("model"), r.get("impl"))
        seed = r.get("seed")
        if key not in seeds or type(seed) is not int or type(r.get("rep")) is not int:
            raise ValueError(f"{path}:{line}: unexpected model, sampler, seed or repetition")
        if type(r.get("dim")) is not int or r["dim"] < 1:
            raise ValueError(f"{path}:{line}: invalid dimension")
        if seed in seeds[key]:
            raise ValueError(f"duplicate {key} seed {seed}")
        seeds[key].add(seed)
        for field, expected in settings.items():
            if r.get(field) != expected:
                raise ValueError(f"{path}:{line}: expected {field}={expected}")
        host = tuple(r.get(k) for k in ("cpu", "system", "machine", "cpus"))
        if not all(host):
            raise ValueError(f"{path}:{line}: missing machine information")
        hosts.add(host)
        for field in ("fit_s", "min_ess", "max_rhat", "max_mcse_sd", "divergences", "load_1min"):
            value = r.get(field)
            if (type(value) not in (int, float) or not np.isfinite(value) or value < 0
                    or (field in ("fit_s", "min_ess", "max_rhat") and value == 0)
                    or (field == "divergences" and type(value) is not int)):
                raise ValueError(f"{path}:{line}: invalid {field}")
    if len(hosts) > 1:
        raise ValueError("use a separate file per machine")
    for (model, impl), runs in seeds.items():
        if len(runs) < 5:
            raise ValueError(f"{model} {impl}: need at least 5 distinct seeds, found {len(runs)}")
    paired = gaps(recs, path.with_name(path.stem + "_summaries"))
    cpu, system, machine, cpus = hosts.pop()
    loads = [r["load_1min"] for r in recs]
    return (f"{cpu} ({system} {machine}, {cpus} logical CPUs). One-minute load average "
            f"ranged from {min(loads):.2f} to {max(loads):.2f}.\n\n" + large_table(recs, gaps=paired))


def single_thread(a):
    sys.path.insert(0, str(ROOT))
    from nuts_bench.runners import cpu_name
    out = pathlib.Path(a.out or OUT / f"single_{a.size}.jsonl")
    source = benchmark_source.snapshot()
    done = _checkpoints(out, 1, 1000, 4000, a.size, a.reps, source)
    if a.models is None:
        a.models = "geo_mmm,poisson_glm,hier_regression" + ("" if a.size == "large" else ",eight_schools")
    if a.size == "large" and "eight_schools" in a.models.split(","):
        raise ValueError("eight_schools has no large size. Set --models geo_mmm,poisson_glm,hier_regression")
    for model in a.models.split(","):
        for rep in range(a.reps):
            for impl in ("mojo", "nutpie"):
                if (model, impl, a.seed + rep) in done:
                    continue
                with tempfile.TemporaryDirectory() as d:
                    rec = run_worker(impl, model, a.size, tune=1000, draws=4000, chains=1,
                                     seed=a.seed + rep, cache_dir=d, single=True)
                benchmark_source.require_unchanged(source)
                rec.update(source=source, cache="cold", rep=rep, cpu=cpu_name(), **_machine())
                _append(out, rec)
                print(f"{model} {impl} rep {rep}: compile {rec['compile_s']:.2f}s, "
                      f"wall {rec['sample_s']:.3f}s, load {rec['load_1min']}", flush=True)
    print(single_table(load(out)))


def single_table(recs):
    if not recs:
        return ""
    if len({(r["cpu"], r["system"]) for r in recs}) != 1:
        raise ValueError("use a separate file per machine")
    for r in recs:
        if (r["chains"], r["tune"], r["draws"], r["blas_threads"]) != (1, 1000, 4000, 1):
            raise ValueError("incompatible single-thread record")
    lines = ["| Model | Sampler | Runs | Cold compile (s) | Min. bulk ESS/s | 4,000 draws (s) | Divergences |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for model, size in _groups(recs):
        for impl in ("mojo", "nutpie"):
            rows = [r for r in recs if (r["model"], r["size"], r["impl"]) == (model, size, impl)]
            if not rows:
                continue
            sec = [r["sample_s"] for r in rows]
            rate = np.median([r["min_ess"] / r["sample_s"] for r in rows])
            comp = np.median([r["compile_s"] for r in rows])
            div = sum(r["divergences"] for r in rows)
            lines.append(f"| {label(model, size)} | {IMPLS[impl]} | {len(rows)} | {comp:.3f} | {_rate(rate)} | "
                         f"{np.median(sec):.3f} ({min(sec):.3f}–{max(sec):.3f}) | {div} |")
    load = [r["load_1min"] for r in recs]
    lines += ["", (f"{recs[0]['cpu']} ({recs[0]['system']}). One-minute load average ranged "
                   f"from {min(load):.1f} to {max(load):.1f}.")]
    return "\n".join(lines)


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
        for impl, name in IMPLS.items():
            if (impl, "cold") not in med:
                continue
            warm = med[(impl, "warm")]
            vs = "" if impl == "nutpie" or ("nutpie", "warm") not in med else _versus(med[("nutpie", "warm")], warm)
            out.append(f"| {label(model, size) if first else ''} | {name} | {med[(impl, 'cold')]:.1f} | "
                       f"{warm:.1f} | {vs} |".replace("|  |", "| |"))
            first = False
    return "\n".join(out)


def duration(s):
    s = round(s)
    if s < 60:
        return f"{s} s"
    if s < 3600:
        return f"{s // 60} min {s % 60} s"
    return f"{s // 3600} h {s % 3600 // 60} min"


def _rate(x):
    return f"{x:,.0f}" if x >= 10 else f"{x:.2g}"


def large_table(recs, gaps=None):
    """Total time (compile included) and sampling quality for the large models."""
    out = [("| Model | Sampler | Total time | Min. ESS | ESS per second | Max. R-hat | Max. MCSE/SD | Divergences | "
           "Runs | Time range | vs nutpie |"), "|---|---|---|---|---|---|---|---|---|---|---|"]
    for model, size in _groups(recs):
        runs = {}
        for r in recs:
            if (r["model"], r["size"]) == (model, size):
                runs.setdefault(r["impl"], []).append(r)
        settings = {(r["chains"], r["tune"], r["draws"], r.get("blas_threads"),
                     r.get("machine"), r.get("system")) for rows in runs.values() for r in rows}
        if len(settings) != 1:
            raise ValueError(f"incompatible machine or fit settings for {model}")
        by = {impl: float(np.median([r["fit_s"] for r in rows])) for impl, rows in runs.items()}
        first = True
        for impl, name in IMPLS.items():
            if impl not in by:
                continue
            rows = runs[impl]
            times = [r["fit_s"] for r in rows]
            span = f"{duration(min(times))}–{duration(max(times))}" if len(times) > 1 else "—"
            ess = min(r["min_ess"] for r in rows)
            rate = np.median([r["min_ess"] / r["fit_s"] for r in rows])
            rhat = max(r["max_rhat"] for r in rows)
            error = max(r["max_mcse_sd"] for r in rows)
            div = max(r["divergences"] for r in rows)
            vs = "" if impl == "nutpie" or "nutpie" not in by else _versus(by["nutpie"], by[impl])
            out.append(f"| {label(model, size) if first else ''} | {name} | {duration(by[impl])} | "
                       f"{ess:,.0f} | {_rate(rate)} | {rhat:.3f} | {error:.3f} | {div} | "
                       f"{len(rows)} | {span} | {vs} |".replace("|  |", "| |"))
            first = False
    for model, size in _groups(recs):
        if model in (gaps or {}):
            out += ["", (f"{label(model, size)}: the two samplers' posterior means differ by at most "
                        f"{gaps[model]:.2f} posterior standard deviations.")]
    return "\n".join(out)


def tables(a):
    e, l = OUT / "end_to_end.jsonl", OUT / "large.jsonl"
    if e.exists():
        print(end_to_end_table(load(e)), "\n")
    for path in sorted(OUT.glob("single_*.jsonl")):
        print(single_table(load(path)), "\n")
    fresh = OUT / "large_blas1.jsonl"
    if fresh.exists():
        print(large_report(fresh))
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
    common(p, 10_000, ",".join(LARGE_MODELS), ",".join(LARGE_IMPLS), "large")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--reps", type=int, default=5)
    p.set_defaults(fn=large)
    p = sub.add_parser("large-report")
    p.add_argument("path", type=pathlib.Path, help="large JSONL file with an adjacent <stem>_summaries directory")
    p = sub.add_parser("single-thread")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--out")
    p.add_argument("--size", choices=["tiny", "small", "large"], default="small")
    p.add_argument("--models", default=None)
    p.set_defaults(fn=single_thread)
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
    p.add_argument("--single", action="store_true")
    p.set_defaults(fn=worker)
    a = ap.parse_args()
    if a.cmd == "large-report":
        try:
            print(large_report(a.path))
        except (OSError, ValueError) as exc:
            ap.error(str(exc))
        return
    a.fn(a)


if __name__ == "__main__":
    main()
