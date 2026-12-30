"""Phase 3. Repeat tier-A calls inside each notebook, with measured and normalized settings.

    pixi run -e gallery python bench/gallery/timing.py --out .cache/gallery/timing.jsonl
    pixi run -e gallery python bench/gallery/timing.py --out .cache/gallery/pmf.jsonl \
        --notebooks probabilistic_matrix_factorization --budget 43200 --reps 3 --as-written-only

A finished notebook is a checkpoint. Interrupted notebooks restart in a fresh kernel.
--table-only regenerates the report without executing notebook code.
"""

import argparse
import json
import math
import os
import pathlib
import shutil
import statistics
import subprocess
import sys
import tempfile
from collections import defaultdict

BACKENDS = ("pymc", "nutpie", "mojo", "numpyro")
PMF = "probabilistic_matrix_factorization"


def rounds(args, kwargs, reps, as_written_only):
    """Change positional draws only in the normalized run. Seed every sampler identically."""
    for setting in ["notebook"] if as_written_only else ["notebook", "normalized"]:
        for rep in range(reps):
            kw = dict(kwargs, random_seed=100 + rep)
            pos = args
            if setting == "normalized":
                pos = ()
                kw.update(draws=1000, tune=1000, chains=4, cores=4)
            yield setting, rep, pos, kw


def throttled():
    if sys.platform != "darwin":
        return None
    p = subprocess.run(["pmset", "-g", "therm"], check=False, capture_output=True, text=True)
    for line in p.stdout.splitlines():
        if "CPU_Speed_Limit" in line:
            value = line.partition("=")[2].strip()
            if value.isdigit():
                return int(value) < 100
    return None


def _problem(r):
    if r["status"] != "ok":
        return r["status"]
    if r.get("throttled"):
        return "throttled"
    if not (r.get("logp_check") or {}).get("match"):
        return "logp or gradient"
    if r["backend"] != "pymc" and not (r.get("posterior_check") or {}).get("match"):
        return "posterior"
    rh = r.get("rhat_max")
    if rh is None or not rh < 1.01:
        return "R-hat"
    if not all(
        math.isfinite(r.get(k) or 0) and (r.get(k) or 0) > 0 for k in ("sample_s", "wall_s", "ess_bulk_per_s")
    ):
        return "missing timing or ESS"
    return None


def _cell(values):
    if any(x is None for x in values):
        return "—"
    return f"{statistics.median(values):.3g} ({min(values):.3g}–{max(values):.3g})"


def table(records, census=None):
    """Suppress incomplete or failed comparisons. Never pool calls, settings or machines."""
    groups = defaultdict(list)
    missing = []
    for r in records:
        if r["type"] == "notebook" and r["status"] != "ok":
            missing.append(f"- {r['notebook']} ({r['status']})")
        if r["type"] == "call" and "setting" in r:
            groups[r["notebook"], r["call"], r["setting"]].append(r)
    out = [
        "| Notebook / call | Setting | Sampler | Runs | Min. bulk ESS/s | Sampling (s) | Wall (s) | Setup (s) | Divergences |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in records:
        if r["type"] != "notebook" or r["status"] != "ok":
            continue
        name = r["notebook"]
        settings = ("notebook",) if r.get("as_written_only") else ("notebook", "normalized")
        for call in (census or {}).get(name, []):
            for setting in settings:
                if (name, call, setting) not in groups:
                    missing.append(f"- {name} / {call} ({setting}) — no timing records")
    for (name, call, setting), rows in sorted(groups.items()):
        tag = f"{name} / {call}"
        expected = {(b, i) for b in BACKENDS for i in range(rows[0]["timing_reps"])}
        problems = {problem for row in rows if (problem := _problem(row))}
        if len(rows) != len(expected) or {(r["backend"], r["rep"]) for r in rows} != expected:
            problems.add("missing or duplicate runs")
        if len({r["timing_reps"] for r in rows}) != 1:
            problems.add("different repetition counts")
        if len({r["env_id"] for r in rows}) != 1:
            problems.add("different environments")
        if problems:
            missing.append(f"- {tag} ({setting}) — {', '.join(sorted(problems))}")
            continue
        for b in BACKENDS:
            rs = [r for r in rows if r["backend"] == b]
            cells = [_cell([r[k] for r in rs]) for k in ("ess_bulk_per_s", "sample_s", "wall_s")]
            cells.extend(_cell([r.get(k) for r in rs]) for k in ("compile_s", "divergences"))
            out.append(f"| {tag} | {setting} | {b} | {len(rs)} | " + " | ".join(cells) + " |")
    if missing:
        out.extend(["", "### Incomplete notebooks and excluded comparisons", "", *missing])
    return "\n".join(out) + "\n"


def _check_environment(rows, env_id):
    for row in rows:
        if row.get("env_id") != env_id or (row["type"] == "env" and row["env"].get("id") != env_id):
            raise ValueError("missing or different gallery environment or source, use another --out file")


def run(a):
    import correctness
    import harness

    out = a.out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    if not a.table_only:
        if not harness.available():
            raise SystemExit("Run pixi run -e gallery gallery-fetch first")
        if a.reps < 1 or a.budget < 1:
            raise SystemExit("--reps and --budget must be positive")
        names = a.notebooks.split(",") if a.notebooks else sorted(set(correctness.census_tier_a()) - {PMF})
        if not a.notebooks:
            names.append(PMF)
        from intercept import fingerprint

        from bench.benchmark_source import digest

        env_id = fingerprint()["id"]
        done = set()
        previous = harness.load_records(out)
        _check_environment(previous, env_id)
        if previous and previous[-1]["type"] != "notebook":
            raise ValueError("incomplete gallery checkpoint, use another --out file")
        for r in previous:
            if r["type"] == "notebook":
                if r.get("notebook_sha256") != digest(harness.path_of(harness.resolve(r["notebook"]))):
                    raise ValueError("different notebook source, use another --out file")
                if (r.get("timing_reps"), r.get("as_written_only")) != (a.reps, a.as_written_only):
                    raise ValueError("different timing protocol, use another --out file")
                done.add(r["notebook"])
        for name in names:
            nb = harness.resolve(name)
            if nb.id in done:
                continue
            path = harness.path_of(nb)
            notebook_sha = digest(path)
            # The child streams to a private file. Commit only completed notebook attempts
            # to the shared results file, including explicit timeout and error records.
            with tempfile.TemporaryDirectory(dir=out.parent) as d:
                scratch = pathlib.Path(d) / "run.jsonl"
                harness.run_child(
                    nb,
                    scratch,
                    a.budget,
                    BACKENDS,
                    0,
                    a.offline,
                    timing_reps=a.reps,
                    as_written_only=a.as_written_only,
                )
                rows = harness.load_records(scratch)
                if not rows or rows[-1]["type"] != "notebook":
                    raise RuntimeError(f"{name} has no completion record")
                # Timeouts can precede kernel startup, so stamp the parent's completion
                # record even when there was no environment row from the child.
                rows[-1].update(timing_reps=a.reps, as_written_only=a.as_written_only,
                                env_id=env_id, notebook_sha256=notebook_sha)
                _check_environment(rows, env_id)
                if fingerprint()["id"] != env_id or digest(path) != notebook_sha:
                    raise ValueError("gallery source changed during the run, leaving the last checkpoint intact")
                checkpoint = pathlib.Path(d) / "checkpoint.jsonl"
                with checkpoint.open("w") as f:
                    if out.exists():
                        with out.open() as prior:
                            shutil.copyfileobj(prior, f)
                    for r in rows:
                        f.write(json.dumps(harness.slim(r)) + "\n")
                checkpoint.replace(out)
                print(nb.id, rows[-1]["status"], flush=True)
            done.add(nb.id)
    records = harness.load_records(out)
    if not records:
        raise SystemExit(f"No records in {out}")
    report = out.with_suffix(".md")
    report.write_text(table(records, correctness.census_tier_a()))
    print(f"Wrote {report}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=pathlib.Path, required=True)
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--notebooks", default="")
    p.add_argument("--budget", type=int, default=7200)
    p.add_argument("--as-written-only", action="store_true")
    p.add_argument("--table-only", action="store_true")
    p.add_argument("--offline", action="store_true")
    a = p.parse_args()
    if a.out.suffix != ".jsonl":
        p.error("--out must end in .jsonl")
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[key] = "1"
    run(a)


if __name__ == "__main__":
    main()
