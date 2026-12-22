"""PyMC example gallery harness (plan: Phase 0 pilot, Phase 1 census).

Runs the pymc-examples notebooks themselves, headless, with ``intercept`` patching the
samplers in the kernel, and writes JSON-lines records per (notebook, model call, backend,
rep).

Usage (inside ``pixi run -e gallery``)::

    python bench/gallery/harness.py --fetch                    # pinned clones: pymc-examples, PyMC core notebooks
    python bench/gallery/harness.py --pilot                    # the 10 pilot notebooks, 1 rep
    python bench/gallery/harness.py --census --skip-done       # Phase 1: every notebook, baselines only
    python bench/gallery/harness.py --notebooks AR,BEST        # by id (file stem) or path
    python bench/gallery/harness.py --table-only               # redraw the table from the records

Each notebook runs in a child process (``--run-one``) under a wall-clock budget; the
child converts it with jupytext, prepends a setup cell that installs ``intercept`` and runs
it with nbclient on a headless matplotlib backend. Executed notebooks, the full records and
the data cache live under ``.cache/gallery`` (git-ignored). A slim copy of the records,
without per-element summaries, is written to ``bench/gallery_pilot.jsonl``.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import pathlib
import shutil
import signal
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE)]
import notebooks as NB  # noqa: E402
import published  # noqa: E402

CACHE = ROOT / ".cache"
EXAMPLES = CACHE / "pymc-examples"
PYMC_DOCS = CACHE / "pymc-docs"
WORK = CACHE / "gallery"
FULL_JSONL = WORK / "records.jsonl"
SLIM_JSONL = ROOT / "bench" / "gallery_pilot.jsonl"
TABLE_MD = HERE / "pilot_table.md"
DEFAULT_BUDGET = 2400          # seconds per notebook
BACKENDS = ["pymc", "mojo", "nutpie", "numpyro", "blackjax"]
# Phase 1 census: baselines only; ours is classified and logp-checked but not sampled
CENSUS_BACKENDS = ["pymc", "nutpie", "numpyro"]
CENSUS_BUDGET = 1200
CENSUS_JSONL = WORK / "census.jsonl"
CENSUS_SLIM = ROOT / "bench" / "gallery_census.jsonl"
# Phase 2 correctness: our backend sampled (4 chains) against PyMC and nutpie on tier-A calls
CORRECTNESS_BACKENDS = ["pymc", "nutpie", "mojo"]
CORRECTNESS_JSONL = WORK / "correctness.jsonl"
CORRECTNESS_SLIM = ROOT / "bench" / "gallery_correctness.jsonl"


# ====================================================================== fetch
def fetch(dest: pathlib.Path = EXAMPLES, sha: str = NB.PINNED_SHA, repo: str = NB.REPO, sparse=NB.SPARSE,
          label: str = "pymc-examples"):
    """Shallow, sparse, blob-less clone of ``repo`` at ``sha`` (only the ``sparse`` patterns)."""
    dest = dest.resolve()
    if not (dest / ".git").exists():
        subprocess.run(["git", "clone", "--depth", "1", "--filter=blob:none", "--no-checkout", repo, str(dest)],
                       check=True)
    git = ["git", "-C", str(dest)]
    have = subprocess.run(git + ["rev-parse", "HEAD"], check=False, capture_output=True, text=True).stdout.strip()
    if have != sha:
        subprocess.run(git + ["fetch", "--depth", "1", "origin", sha], check=True)
    subprocess.run(git + ["sparse-checkout", "set", "--no-cone", *sparse], check=True)
    subprocess.run(git + ["checkout", "--detach", sha], check=True)
    head = subprocess.run(git + ["rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    assert head == sha, (head, sha)
    (dest.parent / f"{label}.sha").write_text(head + "\n")
    print(f"{label} at {head}")


def fetch_all():
    fetch()
    fetch(PYMC_DOCS, NB.PYMC_SHA, NB.PYMC_REPO, NB.PYMC_SPARSE, "pymc-docs")


def available() -> bool:
    return (EXAMPLES / "examples").is_dir()


def root_of(nbd: NB.Notebook) -> pathlib.Path:
    return PYMC_DOCS if nbd.repo == "pymc-docs" else EXAMPLES


def path_of(nbd: NB.Notebook) -> pathlib.Path:
    return root_of(nbd) / nbd.path


def census_list() -> list[NB.Notebook]:
    return NB.census(EXAMPLES, PYMC_DOCS)


def resolve(name: str) -> NB.Notebook:
    if name in NB.BY_ID:
        return NB.BY_ID[name]
    for nb in census_list():
        if name in (nb.id, nb.path):
            return nb
    raise SystemExit(f"notebook {name!r} not found under {EXAMPLES} or {PYMC_DOCS}")


# ====================================================================== notebook preparation
def read_notebook(path: pathlib.Path):
    """Read with jupytext when installed (any jupytext format), else as plain ipynb JSON."""
    try:
        import jupytext
        return jupytext.read(str(path))
    except ImportError:
        import nbformat
        return nbformat.read(str(path), as_version=4)


def setup_source(config: dict) -> str:
    return "\n".join([
        "import os, sys, json",
        "os.environ.setdefault('MPLBACKEND', 'Agg')",
        "import matplotlib",
        "matplotlib.use('Agg')",
        f"sys.path.insert(0, {str(HERE)!r})",
        "import intercept as _gallery_intercept",
        f"_gallery_intercept.install(json.loads({json.dumps(json.dumps(config))}))",
    ])


def executed_cells(nb) -> list[int]:
    """Indices of the code cells nbclient executes (it skips empty ones), in order."""
    return [i for i, c in enumerate(nb.cells) if c.cell_type == "code" and c.source.strip()]


def prepare(nb, config: dict):
    """Prepend the setup cell; return (notebook, config with the execution-count -> cell map)."""
    import nbformat
    cfg = dict(config)
    # execution count 1 is the setup cell; n >= 2 runs original code cell cell_map[n - 1]
    cfg["cell_map"] = [None] + executed_cells(nb)
    nb2 = nbformat.from_dict(json.loads(json.dumps(nb)))
    for c in nb2.cells:
        if c.cell_type == "code":
            c.outputs, c.execution_count = [], None
    nb2.cells.insert(0, nbformat.v4.new_code_cell(setup_source(cfg)))
    nb2.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return nb2, cfg


def run_nbclient(nb, cwd: pathlib.Path, budget: float):
    """Execute with nbclient; returns (executed notebook, error dict or None)."""
    from nbclient import NotebookClient
    from nbclient.exceptions import CellExecutionError, CellTimeoutError
    client = NotebookClient(nb, timeout=int(budget), kernel_name="python3", allow_errors=False,
                            resources={"metadata": {"path": str(cwd)}})
    try:
        client.execute()
        return nb, None
    except CellTimeoutError as e:
        return nb, {"status": "timeout", "error": str(e)[:500]}
    except CellExecutionError as e:
        # the cell whose error output matches the raised exception (display-formatter errors
        # also leave error outputs but do not stop the run); -1 for the setup cell
        hits = [i - 1 for i, c in enumerate(nb.cells) if c.cell_type == "code"
                for o in c.get("outputs", []) if o.get("output_type") == "error" and o.get("ename") == e.ename]
        cell = hits[-1] if hits else None
        return nb, {"status": "error", "error_class": e.ename, "error": f"{e.ename}: {e.evalue}"[:500], "cell": cell}


def strip_magics(src: str) -> str | None:
    """For the in-process runner: drop IPython line magics and shell escapes; None for cell magics."""
    if src.lstrip().startswith("%%"):
        return None
    out = []
    for ln in src.splitlines():
        s = ln.lstrip()
        out.append(ln[: len(ln) - len(s)] + "pass" if s.startswith(("%", "!")) else ln)
    return "\n".join(out)


def run_inprocess(nb, config: dict, cwd: pathlib.Path | None = None):
    """Run the code cells with ``exec`` in this process (no kernel, magics dropped).

    Used by the tests and for debugging; the pilot uses nbclient.
    """
    import intercept
    old = os.getcwd()
    if cwd:
        os.chdir(cwd)
    import matplotlib
    matplotlib.use("Agg")
    intercept.install(config)
    ns = {"__name__": "__main__"}
    err = None
    try:
        for i, c in enumerate(nb["cells"]):
            if c["cell_type"] != "code":
                continue
            src = c["source"] if isinstance(c["source"], str) else "".join(c["source"])
            src = strip_magics(src)
            if not src or not src.strip():
                continue
            intercept.set_cell(i)
            try:
                exec(compile(src, f"<cell {i}>", "exec"), ns)  # noqa: S102 (the harness's purpose)
            except Exception as e:  # noqa: BLE001 - record individual failures and continue the survey
                err = {"status": "error", "error_class": type(e).__name__, "error": f"{type(e).__name__}: {e}"[:500],
                           "cell": i}
                break
        records = list(intercept.STATE.get("records", []))
    finally:
        intercept.uninstall()
        os.chdir(old)
    return records, err


# ====================================================================== one notebook (child)
def run_one(nbid: str, out: pathlib.Path, budget: float, backends: list[str], rep: int, offline: bool,
            plain: bool = False, mojo_chains: int | None = None, timing_reps=None, as_written_only=False):
    import nbformat
    nbd = resolve(nbid)
    path = path_of(nbd)
    # a plain run (no sampler interception) writes its own records elsewhere; only its
    # notebook record goes to ``out``
    rec_out = WORK / "plain" / f"{nbd.id}.jsonl" if plain else out
    rec_out.parent.mkdir(parents=True, exist_ok=True)
    config = {"notebook": nbd.id, "out": str(rec_out), "backends": backends, "rep": rep,
                  "data_cache": str(WORK / "data"), "examples_root": str(EXAMPLES), "pinned_sha": NB.PINNED_SHA,
                  "offline": offline, "plain": plain, "mojo_chains": mojo_chains,
                  "timing_reps": timing_reps, "as_written_only": as_written_only}
    nb, _cfg = prepare(read_notebook(path), config)
    t = time.perf_counter()
    nb_out, err = run_nbclient(nb, path.parent, budget)
    wall = time.perf_counter() - t
    (WORK / "runs").mkdir(parents=True, exist_ok=True)
    nbformat.write(nb_out, str(WORK / "runs" / f"{nbd.id}.rep{rep}{'.plain' if plain else ''}.ipynb"))
    rec = {"type": "notebook", "mode": "plain" if plain else "intercepted", "notebook": nbd.id, "path": nbd.path,
               "section": nbd.section, "rep": rep,
               "status": "ok" if err is None else err["status"], "wall_s": wall, "budget_s": budget}
    if err:
        rec.update({k: v for k, v in err.items() if k != "status"})
    with open(out, "a") as f:
        f.write(json.dumps(rec) + "\n")


def run_child(nbd: NB.Notebook, out: pathlib.Path, budget: float, backends, rep, offline, plain=False,
              mojo_chains=None, timing_reps=None, as_written_only=False) -> dict:
    """Run one notebook in a child process group; kill the whole group on budget overrun."""
    cmd = [sys.executable, str(pathlib.Path(__file__).resolve()), "--run-one", nbd.id, "--out", str(out),
           "--budget", str(budget), "--backends", ",".join(backends), "--rep", str(rep)]
    if offline:
        cmd.append("--offline")
    if plain:
        cmd.append("--plain")
    if timing_reps:
        cmd += ["--timing-reps", str(timing_reps)]
        if as_written_only:
            cmd.append("--as-written-only")
    if mojo_chains:
        cmd += ["--mojo-chains", str(mojo_chains)]
    mode = "plain" if plain else "intercepted"
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONWARNINGS="ignore")
    log = WORK / "logs" / f"{nbd.id}.rep{rep}.{mode}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    t = time.perf_counter()
    with open(log, "w") as lf:
        p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True, env=env)
        try:
            p.wait(timeout=budget + 120)
        except subprocess.TimeoutExpired:
            _kill_tree(p)
            rec = {"type": "notebook", "mode": mode, "notebook": nbd.id, "path": nbd.path, "section": nbd.section, "rep": rep,
                       "status": "timeout", "wall_s": time.perf_counter() - t, "budget_s": budget,
                       "error": f"wall-clock budget {budget:.0f} s exceeded"}
            with open(out, "a") as f:
                f.write(json.dumps(rec) + "\n")
            return rec
    if p.returncode != 0:
        rec = {"type": "notebook", "mode": mode, "notebook": nbd.id, "path": nbd.path, "section": nbd.section, "rep": rep,
                   "status": "harness-error", "wall_s": time.perf_counter() - t, "budget_s": budget,
                   "error": f"child exited {p.returncode}; see the log under .cache/gallery/logs"}
        with open(out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        return rec
    return {"status": "done"}


def _kill_tree(p):
    try:
        import psutil
    except ImportError:
        pass  # The process group below still covers the notebook worker.
    else:
        with contextlib.suppress(psutil.NoSuchProcess):
            for c in psutil.Process(p.pid).children(recursive=True):
                with contextlib.suppress(psutil.NoSuchProcess, psutil.AccessDenied):
                    c.kill()
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    p.wait()


# ====================================================================== post-processing
def load_records(path=FULL_JSONL) -> list[dict]:
    if not pathlib.Path(path).exists():
        return []
    return [json.loads(ln) for ln in pathlib.Path(path).read_text().splitlines() if ln.strip()]


def published_checks(nbid: str, records: list[dict], nb_json) -> list[dict]:
    """Assign each stored az.summary table to the latest model call at or before its cell and
    compare the PyMC-default and Mojo runs with it (advisory)."""
    tables = published.summaries_in_notebook(nb_json)
    calls = sorted({(r["cell"], r["call"]) for r in records
                    if r.get("type") == "call" and r.get("notebook") == nbid and r.get("cell") is not None})
    out = []
    for t in tables:
        prior = [c for c in calls if c[0] <= t["cell"]]
        if not prior:
            continue
        _cell, call = prior[-1]
        for r in records:
            if (r.get("type") == "call" and r.get("notebook") == nbid and r["call"] == call
                    and r.get("backend") in ("pymc", "mojo", "notebook") and r.get("summary")):
                out.append(dict(type="published", notebook=nbid, call=call, table_cell=t["cell"],
                                backend=r["backend"], rep=r.get("rep", 0),
                                **published.compare(t["rows"], r["summary"])))
    return out


def _scrub(x):
    """Replace local paths in strings (error messages) with placeholders."""
    if isinstance(x, str):
        for p, tag in ((str(EXAMPLES), "<pymc-examples>"), (str(PYMC_DOCS), "<pymc-docs>"), (str(ROOT), "<repo>"),
                       (str(pathlib.Path.home()), "~")):
            x = x.replace(p, tag)
        return x
    if isinstance(x, dict):
        return {k: _scrub(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_scrub(v) for v in x]
    return x


def slim(rec: dict) -> dict:
    """The published record: no per-element summaries or tracebacks, no local paths."""
    return _scrub({k: v for k, v in rec.items() if k not in ("summary", "traceback")})


# ====================================================================== table
def _fmt_s(x):
    return "-" if x is None else (f"{x:.1f}" if x >= 10 else f"{x:.2f}")


def notebook_tier(nb_rec, calls, plain=None):
    """Measured tier: B if any NUTS call needs ops, A if all NUTS calls run, C if there is no
    NUTS call. A failed notebook is X when the uninstrumented run fails too (upstream), and
    "harness" when only the intercepted run fails."""
    nuts = [c for c in calls if c.get("tier") in ("A", "B")]
    tiers = [c["tier"] for c in calls]
    failed = bool(nb_rec and nb_rec["status"] != "ok")
    upstream = plain is None or plain.get("status") != "ok"
    if failed and not upstream:
        return "harness"
    if failed and not calls:
        return "X"
    if any(t == "B" for t in tiers):
        t = "B"
    elif nuts:
        t = "A"
    elif tiers:
        t = "C"
    else:
        t = "?"
    if nb_rec and nb_rec["status"] != "ok":
        t += " / X"
    return t


def table(records: list[dict]) -> str:
    nbs = [r for r in records if r.get("type") == "notebook"]
    order = [nb.id for nb in NB.PILOT] + sorted({r["notebook"] for r in nbs} - set(NB.BY_ID))
    hdr = ("| notebook | status | calls (A/B/C) | tier | missing ops | logp match | posterior match | "
           "published (adv.) | plain run s | " + " | ".join(f"{b} s / ESS/s" for b in BACKENDS) + " |")
    out = [hdr, "|" + "---|" * (9 + len(BACKENDS))]
    for nbid in order:
        nb_rec = next((r for r in nbs if r["notebook"] == nbid and r.get("mode", "intercepted") == "intercepted"),
                      None)
        plain = next((r for r in nbs if r["notebook"] == nbid and r.get("mode") == "plain"), None)
        if nb_rec is None:
            continue
        crs = [r for r in records if r.get("type") == "call" and r.get("notebook") == nbid]
        calls = {r["call"]: r for r in crs}
        cl = list(calls.values())
        n = {t: sum(c.get("tier") == t for c in cl) for t in "ABC"}
        miss = sorted({o for c in cl if c.get("tier") == "B" for o in c.get("missing_ops") or []})
        a_calls = [c for c in cl if c.get("tier") == "A"]
        lm = sum(bool((c.get("logp_check") or {}).get("match")) for c in a_calls)
        mj = [r for r in crs if r.get("backend") == "mojo" and r.get("status") == "ok"]
        pm_ = sum(bool((r.get("posterior_check") or {}).get("match")) for r in mj)
        nu = [r for r in crs if r.get("backend") == "nutpie" and r.get("status") == "ok"]
        pn = sum(bool((r.get("posterior_check") or {}).get("match")) for r in nu)
        post = f"{pm_}/{len(mj)}" + (f" (nutpie {pn}/{len(nu)})" if nu else "")
        pubs = []
        for who, keys in (("PyMC", ("pymc", "notebook")), ("Mojo", ("mojo",))):
            pub = [r for r in records if r.get("type") == "published" and r.get("notebook") == nbid
                   and r.get("backend") in keys]
            if pub:
                pubs.append(f"{who} {sum(p['match'] for p in pub)}/{len(pub)}")
        pubs = ", ".join(pubs) or "-"
        cells = []
        for b in BACKENDS:
            ok = [r for r in crs if r.get("backend") == b and r.get("status") == "ok"]
            if b == "pymc":
                ok += [r for r in crs if r.get("backend") == "notebook" and r.get("status") == "ok"
                       and r.get("kind") == "pm.sample"]
            err = [r for r in crs if r.get("backend") == b and r.get("status") == "error"]
            if not ok:
                cells.append(f"err ({len(err)})" if err else "-")
                continue
            tot = sum(r.get("sample_s") or 0 for r in ok)
            es = sorted(r["ess_bulk_per_s"] for r in ok if r.get("ess_bulk_per_s"))
            med = es[len(es) // 2] if es else None
            e = f" (+{len(err)} err)" if err else ""
            cells.append(f"{_fmt_s(tot)} / {('-' if med is None else f'{med:.0f}')}{e}")
        status = nb_rec["status"]
        if status != "ok":
            status += f" ({nb_rec.get('error_class') or ''})".replace(" ()", "")
        pw = "-" if plain is None else (_fmt_s(plain["wall_s"]) + ("" if plain["status"] == "ok"
                                                                  else f" ({plain['status']})"))
        out.append(f"| {nbid} | {status} | {len(cl)} ({n['A']}/{n['B']}/{n['C']}) | "
                   f"{notebook_tier(nb_rec, cl, plain)} | "
                   f"{', '.join(f'`{o}`' for o in miss) or '-'} | {lm}/{len(a_calls)} | {post} | {pubs} | "
                   f"{pw} | "
                   + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"


# ====================================================================== main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--census", action="store_true",
                    help="all gallery notebooks; records in .cache/gallery/census.jsonl, tables in docs/_generated")
    ap.add_argument("--correctness", action="store_true",
                    help="Phase 2: tier-A notebooks from the census, PyMC + nutpie + Mojo (4 chains)")
    ap.add_argument("--mojo-chains", type=int, default=None, help="chains for the Mojo run (default: notebook's)")
    ap.add_argument("--skip-done", action="store_true", help="skip notebooks that already have a record (resume)")
    ap.add_argument("--plain-on-failure", action="store_true",
                    help="run the uninstrumented notebook only when the intercepted run fails")
    ap.add_argument("--notebooks", default="")
    ap.add_argument("--run-one", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--out", default=None)
    ap.add_argument("--budget", type=float, default=DEFAULT_BUDGET)
    ap.add_argument("--backends", default=",".join(BACKENDS))
    ap.add_argument("--rep", type=int, default=0)
    ap.add_argument("--timing-reps", type=int, help=argparse.SUPPRESS)
    ap.add_argument("--as-written-only", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--offline", action="store_true", help="read data only from the cache")
    ap.add_argument("--plain", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--no-plain", action="store_true", help="skip the uninstrumented run of each notebook")
    ap.add_argument("--fresh", action="store_true", help="truncate the record file first")
    ap.add_argument("--table-only", action="store_true")
    ap.add_argument("--annotate", action="store_true", help="with --table-only: write failure classes into --out")
    a = ap.parse_args()
    if a.fetch:
        fetch_all()
        return
    if a.census and a.backends == ",".join(BACKENDS):
        a.backends = ",".join(CENSUS_BACKENDS)
    if (a.census or a.correctness) and a.budget == DEFAULT_BUDGET:
        a.budget = CENSUS_BUDGET
    if a.correctness:
        if a.backends == ",".join(BACKENDS):
            a.backends = ",".join(CORRECTNESS_BACKENDS)
        a.mojo_chains = a.mojo_chains or 4
        a.no_plain = True
    backends = [b for b in a.backends.split(",") if b]
    out = pathlib.Path(a.out or (CENSUS_JSONL if a.census else CORRECTNESS_JSONL if a.correctness
                                 else FULL_JSONL)).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    if a.run_one:
        run_one(a.run_one, out, a.budget, backends, a.rep, a.offline, a.plain, a.mojo_chains,
                a.timing_reps, a.as_written_only)
        return
    if not a.table_only:
        if not available():
            raise SystemExit("pymc-examples not found; run with --fetch first")
        if a.notebooks:
            names = [n for n in a.notebooks.split(",") if n]
        elif a.correctness:
            import correctness
            names = correctness.notebooks_to_run()
        elif a.census:
            names = [nb.path for nb in census_list()]
        elif a.pilot:
            names = [nb.id for nb in NB.PILOT]
        else:
            names = [n for n in a.notebooks.split(",") if n]
        if a.fresh and out.exists():
            out.unlink()
        if shutil.which("dot"):
            # pixi skips graphviz's post-link script, so its layout plugins are unregistered and
            # pm.model_to_graphviz cells print a formatter error; "dot -c" registers them
            subprocess.run(["dot", "-c"], check=False)
        for name in names:
            nbd = resolve(name)
            if a.skip_done and any(r.get("type") == "notebook" and r.get("notebook") == nbd.id
                                   and r.get("mode", "intercepted") == "intercepted" for r in load_records(out)):
                continue
            # drop earlier records of this notebook and rep, so a rerun replaces them
            keep = [r for r in load_records(out) if not (r.get("notebook") == nbd.id and r.get("rep", 0) == a.rep)]
            out.write_text("".join(json.dumps(r) + "\n" for r in keep))
            t = time.perf_counter()
            run_child(nbd, out, a.budget, backends, a.rep, a.offline, mojo_chains=a.mojo_chains)
            recs = load_records(out)
            st = next((r for r in recs if r.get("type") == "notebook" and r.get("notebook") == nbd.id), {})
            failed = st.get("status") != "ok"
            if not a.no_plain and (failed or not a.plain_on_failure):
                # the notebook as written, without interception: its baseline wall time (the
                # run budget for later phases) and, if the intercepted run failed, the check
                # that the failure is upstream (tier X) rather than ours
                run_child(nbd, out, a.budget, backends, a.rep, a.offline, plain=True)
                recs = load_records(out)
            if out == CENSUS_JSONL.resolve():
                import census
                recs = census.annotate(recs)
                out.write_text("".join(json.dumps(r) + "\n" for r in recs))
                st = next((r for r in recs if r.get("type") == "notebook" and r.get("notebook") == nbd.id
                           and r.get("mode", "intercepted") == "intercepted"), st)
            nb_json = json.loads(path_of(nbd).read_text())
            pubs = published_checks(nbd.id, recs, nb_json)
            with open(out, "a") as f:
                f.writelines(json.dumps(p) + "\n" for p in pubs)
            print(f"{nbd.id}: {st.get('status')} {st.get('failure_class') or ''} {st.get('error', '')[:120]} "
                  f"({time.perf_counter() - t:.0f}s)",
                  flush=True)
    recs = load_records(out)
    if out == CORRECTNESS_JSONL.resolve():
        import correctness
        CORRECTNESS_SLIM.write_text("".join(json.dumps(slim(r)) + "\n" for r in recs))
        correctness.write_tables(load_records(CORRECTNESS_SLIM))
        print(correctness.summary(load_records(CORRECTNESS_SLIM)))
        return
    if out == CENSUS_JSONL.resolve():
        import census
        recs = census.annotate(recs)
        if not a.table_only or a.annotate:
            # the full record file gets the failure classes too (not while a census run appends)
            out.write_text("".join(json.dumps(r) + "\n" for r in recs))
        CENSUS_SLIM.write_text("".join(json.dumps(slim(r)) + "\n" for r in recs))
        census.write_tables(load_records(CENSUS_SLIM))
        print(census.summary(load_records(CENSUS_SLIM)))
        return
    md = table(recs)
    if out == FULL_JSONL.resolve():
        # only the pilot run owns the committed pilot files; an ad-hoc --out run just prints
        SLIM_JSONL.write_text("".join(json.dumps(slim(r)) + "\n" for r in recs))
        TABLE_MD.write_text(md)
    print(md)


if __name__ == "__main__":
    main()
