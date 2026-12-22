"""Phase 1 census: classify every gallery notebook from the harness records and draw the tables.

Inputs are the slim records in ``bench/gallery_census.jsonl`` (written by
``harness.py --census``). Outputs are the generated docs tables
``docs/_generated/gallery_census_*.md``; ``tests/test_docs_generated.py`` fails when they
are stale.

Classification of one notebook:

- **tier** (``A``/``B``/``C``/``X``/``?``). ``X`` when the failure class is ``X-upstream``.
  Otherwise the tier of the model calls the run reached: ``B`` if any NUTS call needs ops,
  ``A`` if every NUTS call is supported, ``C`` if the calls are not gradient-sampler work.
  ``?`` when a run failed for another reason before any call.
- **failure class**, for a notebook whose intercepted run did not finish:
  ``missing-dependency`` (a package or display tool is missing), ``data-unavailable`` (a data
  or input file could not be read or downloaded), ``timeout`` (wall-clock budget),
  ``harness-bug`` (the plain run passes, or the harness child crashed) and ``X-upstream``
  (the plain run, without interception, fails too, with an API or version error).
"""
from __future__ import annotations

import pathlib
import re
from collections import Counter, defaultdict

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GEN = ROOT / "docs" / "_generated"
SLIM = ROOT / "bench" / "gallery_census.jsonl"
REPS = 5                                    # Phase 3 protocol
PHASE3_BACKENDS = ("pymc", "mojo", "nutpie", "numpyro", "blackjax")
NORMALIZED_DRAWS = 4 * (1000 + 1000)        # 4 chains x (1000 tune + 1000 draws)

DEP_ERRORS = {"ModuleNotFoundError", "ImportError", "ExecutableNotFound", "PackageNotFoundError"}
DATA_ERRORS = {"FileNotFoundError", "HTTPError", "URLError", "ConnectionError", "gaierror", "SSLError",
               "EmptyDataError", "RemoteDisconnected", "IncompleteRead", "ContentTooShortError"}
_DATA_MSG = re.compile(r"No such file|Errno 2|not a valid package style|HTTP Error|urlopen error|"
                       r"offline and not cached|Name or service not known|nodename nor servname", re.IGNORECASE)
_DEP_MSG = re.compile(r"No module named|failed to execute .*dot|ExecutableNotFound|graphviz executables|"
                      r"MovieWriter \(ffmpeg\) not available", re.IGNORECASE)
# modules that no longer exist in this stack: the notebook targets an older API
_LEGACY = re.compile(r"No module named '(pymc3|theano|aesara|aeppl|pymc4|arviz\.preview|pymc\.sampling_jax)")
FAILURE_CLASSES = ("X-upstream", "missing-dependency", "data-unavailable", "timeout", "harness-bug", "unconfirmed")


def input_class(rec) -> str | None:
    """missing-dependency / data-unavailable from a failed notebook record, else None."""
    e, msg = rec.get("error_class") or "", rec.get("error") or ""
    if _LEGACY.search(msg):
        return None      # a notebook still written for PyMC3 / Theano: an upstream version break
    if e in DEP_ERRORS or (e in ("CalledProcessError", "RuntimeError", "OSError") and _DEP_MSG.search(msg)):
        return "missing-dependency"
    if e in DATA_ERRORS or (e in ("OSError", "ValueError", "RuntimeError") and _DATA_MSG.search(msg)):
        return "data-unavailable"
    return None


def failure_class(nb, plain) -> str | None:
    if nb is None or nb.get("status") == "ok":
        return None
    if nb["status"] == "harness-error":
        return "harness-bug"
    if nb["status"] == "timeout":
        return "timeout"
    k = input_class(nb)
    if k:
        return k
    if plain is None:
        return "unconfirmed"
    if plain["status"] == "ok":
        return "harness-bug"
    if plain["status"] == "timeout":
        return "timeout"
    return input_class(plain) or "X-upstream"


def annotate(records) -> list[dict]:
    """Set ``failure_class`` on every intercepted notebook record (None when it finished)."""
    plain = {r["notebook"]: r for r in records if r.get("type") == "notebook" and r.get("mode") == "plain"}
    for r in records:
        if r.get("type") == "notebook" and r.get("mode", "intercepted") == "intercepted":
            r["failure_class"] = failure_class(r, plain.get(r["notebook"]))
    return records


def op_label(op, rec) -> str:
    """Missing-op label; a bare ``codegen-error`` from older records gets its reason added."""
    if op != "codegen-error":
        return op
    err = rec.get("classify_error") or ""
    if "mojo build failed" in err:
        return "codegen-error: mojo build"
    return "codegen-error: " + err.replace(":", "", 1)[:80].strip() if err else op


def calls_tier(calls) -> str | None:
    tiers = {c.get("tier") for c in calls}
    if "B" in tiers:
        return "B"
    if "A" in tiers:
        return "A"
    if "C" in tiers:
        return "C"
    return None


# ---------------------------------------------------------------- per notebook
def notebooks(records):
    """One dict per notebook with its classification, calls, times and projections."""
    nbrec = defaultdict(dict)
    calls = defaultdict(list)
    for r in records:
        if r.get("type") == "notebook":
            nbrec[r["notebook"]][r.get("mode", "intercepted")] = r
        elif r.get("type") == "call":
            calls[r["notebook"]].append(r)
    out = []
    for nbid, modes in nbrec.items():
        nb, plain = modes.get("intercepted"), modes.get("plain")
        if nb is None:
            continue
        crs = calls[nbid]
        by_call = defaultdict(dict)
        for r in crs:
            by_call[r["call"]][r["backend"]] = r
        one = [next(iter(d.values())) for _, d in sorted(by_call.items())]
        fc = failure_class(nb, plain)
        proj = projection(nb, plain, by_call)
        ct = calls_tier(one)
        tier = "X" if fc == "X-upstream" else (ct or ("?" if fc else "C"))
        if not one and not fc:
            tier = "C"          # ran to the end without any sampler call: nothing for the backend
        miss = sorted({op_label(o, c) for c in one if c.get("tier") == "B" for o in c.get("missing_ops") or []})
        a_calls = [c for c in one if c.get("tier") == "A"]
        lp_ok = sum(bool((c.get("logp_check") or {}).get("match")) for c in a_calls)
        walls = {b: sum((d.get(b) or {}).get("wall_s") or 0.0 for d in by_call.values()
                        if (d.get(b) or {}).get("status") == "ok")
                 for b in ("pymc", "nutpie", "numpyro", "notebook")}
        path = nb.get("path") or ""
        section = "core_notebooks" if "/core_notebooks/" in path else (path.split("/")[1] if "/" in path else "")
        out.append(dict(notebook=nbid, section=section, path=nb.get("path"), tier=tier,
                        calls_tier=ct, failure=fc, status=nb["status"], error_class=nb.get("error_class"),
                        error=(nb.get("error") or "")[:140], cell=nb.get("cell"),
                        plain_status=(plain or {}).get("status") or (None if proj["plain_estimate_s"] is None
                                                                      else "estimated"),
                        plain_wall_s=(plain or {}).get("wall_s", proj["plain_estimate_s"]),
                        wall_s=nb.get("wall_s"), n_calls=len(one),
                        n={"A": sum(c.get("tier") == "A" for c in one), "B": sum(c.get("tier") == "B" for c in one),
                               "C": sum(c.get("tier") == "C" for c in one)},
                        missing_ops=miss, logp_ok=lp_ok, n_a=len(a_calls), walls=walls, **proj))
    return sorted(out, key=lambda d: (d["section"] or "", d["notebook"]))


def projection(nb, plain, by_call) -> dict:
    """Phase 3 time for one notebook on this machine, in seconds.

    - ``sample1``: one rep of every re-run call on all five Phase 3 backends. Measured walls
      (compile included) for PyMC, nutpie and NumPyro; Mojo is taken equal to nutpie and
      BlackJAX equal to NumPyro (neither was timed in the census). Non-NUTS calls count once,
      as the notebook ran them, and have no normalized run.
    - ``overhead``: the notebook without its sampler calls (plain wall minus the handed-back
      sampler's walls; from the intercepted wall when there is no plain run).
    - ``phase3`` = overhead + REPS x sample1 x (1 + normalized), where ``normalized`` scales the
      notebook-settings run to the 4 x (1000 + 1000) setting by total draws.
    A timed-out notebook gets its budget as a lower bound and ``projected_lower_bound``.
    """
    sample1 = norm = handed = 0.0
    for d in by_call.values():
        r0 = next(iter(d.values()))
        if r0.get("tier") == "C" or "notebook" in d:
            w = (d.get("notebook") or {}).get("wall_s") or 0.0
            sample1 += w          # re-timed as written; no normalized run for non-NUTS work
            handed += w
            continue
        w = {b: (d.get(b) or {}).get("wall_s") for b in ("pymc", "nutpie", "numpyro")}
        w = {b: v for b, v in w.items() if v is not None}
        if not w:
            continue
        fill = max(w.values())
        nut, npy = w.get("nutpie", fill), w.get("numpyro", fill)
        one = w.get("pymc", fill) + nut + nut + npy + npy
        kw = r0.get("kwargs") or {}
        drawn = max(1, int(kw.get("chains") or 4) * (int(kw.get("tune") or 0) + int(kw.get("draws") or 0)))
        sample1 += one
        norm += one * NORMALIZED_DRAWS / drawn
        want = kw.get("nuts_sampler") or "pymc"
        handed += w.get(want, w.get("pymc", fill))
    base = (plain or {}).get("wall_s") if (plain or {}).get("status") == "ok" else None
    if base is not None:
        overhead = max(0.0, base - handed)
    else:
        overhead = max(0.0, (nb.get("wall_s") or 0.0) - sum(
            (r.get("wall_s") or 0.0) for d in by_call.values() for r in d.values()))
    lower = nb.get("status") == "timeout"
    if lower:
        overhead = max(overhead, nb.get("budget_s") or 0.0)
    phase3 = overhead + REPS * (sample1 + norm)
    est = None if base is not None or nb.get("status") != "ok" else overhead + handed
    return {"sample1_s": sample1, "normalized1_s": norm, "overhead_s": overhead, "phase3_s": phase3,
                "projected_lower_bound": lower, "plain_estimate_s": est}


# ---------------------------------------------------------------- aggregates
def ranking(nbs):
    """Missing ops of tier-B notebooks: notebooks needing each op, and notebooks it unblocks alone."""
    blocked = {d["notebook"]: set(d["missing_ops"]) for d in nbs if d["missing_ops"]}
    need, alone = Counter(), Counter()
    for ops in blocked.values():
        need.update(ops)
        if len(ops) == 1:
            alone.update(ops)
    rows = sorted(need, key=lambda o: (-alone[o], -need[o], o))
    return [{"op": o, "notebooks": need[o], "unblocks_alone": alone[o],
                 "names": sorted(n for n, ops in blocked.items() if o in ops)} for o in rows]


def data_sources(records):
    seen = {}
    for r in records:
        if r.get("type") != "data":
            continue
        key = (r.get("url"), r.get("sha256"))
        ent = seen.setdefault(key, {"url": r.get("url"), "source": r.get("source"), "path": r.get("path"),
                                        "sha256": r.get("sha256"), "bytes": r.get("bytes"), "fetched": r.get("fetched"),
                                        "notebooks": set(), "cache": set()})
        ent["notebooks"].add(r.get("notebook"))
        ent["cache"].add(r.get("cache"))
    return sorted(seen.values(), key=lambda e: (e["source"] or "", e["url"] or ""))


def summary_numbers(nbs):
    tiers = Counter(d["tier"] for d in nbs)
    fails = Counter(d["failure"] for d in nbs if d["failure"])
    calls = Counter()
    for d in nbs:
        calls.update(d["n"])
    lp = sum(d["logp_ok"] for d in nbs), sum(d["n_a"] for d in nbs)
    plain = [d["plain_wall_s"] for d in nbs if d["plain_wall_s"] is not None
             and d["plain_status"] in ("ok", "estimated")]
    p3 = sum(d["phase3_s"] for d in nbs)
    return {"n": len(nbs), "tiers": tiers, "failures": fails, "calls": calls, "logp": lp, "plain_total_s": sum(plain),
                "n_plain": len(plain), "phase3_total_s": p3, "n_lower_bound": sum(d["projected_lower_bound"] for d in nbs)}


def cap_recommendation(nbs, cap_s=2 * 3600):
    """Notebooks whose projected Phase 3 time exceeds ``cap_s``, and the total with them capped."""
    over = sorted((d for d in nbs if d["phase3_s"] > cap_s), key=lambda d: -d["phase3_s"])
    capped = sum(min(d["phase3_s"], cap_s) for d in nbs)
    return over, capped


# ---------------------------------------------------------------- tables
def _s(x):
    if x is None:
        return "-"
    return f"{x:.0f}" if x >= 100 else (f"{x:.1f}" if x >= 10 else f"{x:.2f}")


def _h(x):
    return f"{x / 3600:.1f}"


def table_summary(nbs, records) -> str:
    s = summary_numbers(nbs)
    over, capped = cap_recommendation(nbs)
    t = ["| measure | value |", "|---|---:|", f"| notebooks | {s['n']} |"]
    for k in ("A", "B", "C", "X", "?"):
        t.append(f"| tier {k} | {s['tiers'].get(k, 0)} |")
    for k in FAILURE_CLASSES:
        if s["failures"].get(k):
            t.append(f"| failure: {k} | {s['failures'][k]} |")
    t.append(f"| model calls reached (A / B / C) | {s['calls']['A']} / {s['calls']['B']} / {s['calls']['C']} |")
    t.append(f"| tier-A calls matching PyMC logp/dlogp at rtol 1e-10 | {s['logp'][0]} / {s['logp'][1]} |")
    n_est = sum(d["plain_status"] == "estimated" for d in nbs)
    t.append(f"| plain wall time, notebooks that ran (h) | {_h(s['plain_total_s'])} "
             f"(n={s['n_plain']}, {n_est} estimated) |")
    t.append(f"| projected Phase 3, 5 backends x 5 reps x 2 settings (h) | {_h(s['phase3_total_s'])} |")
    t.append(f"| projected Phase 3 with a 2 h cap per notebook (h) | {_h(capped)} ({len(over)} capped) |")
    t.append(f"| notebooks whose projection is a lower bound (timed out) | {s['n_lower_bound']} |")
    return "\n".join(t) + "\n"


def table_notebooks(nbs) -> str:
    t = [("| section | notebook | tier | failure | calls A/B/C (tier reached) | missing ops | logp match | "
         "plain s | PyMC / nutpie / NumPyro s | Phase 3 h | error |"),
         "|---|---|---|---|---|---|---|---:|---|---:|---|"]
    for d in nbs:
        w = d["walls"]
        base = w["pymc"] + w["notebook"]
        err = ""
        if d["failure"]:
            err = f"cell {d['cell']}: " if d["cell"] is not None else ""
            err += (d["error"] or d["status"]).replace("|", "/").replace("\n", " ")[:90]
        miss = ", ".join(f"`{o}`" for o in d["missing_ops"]) or "-"
        reached = f" ({d['calls_tier']})" if d["calls_tier"] and d["tier"] in ("X", "?") else ""
        p3 = _h(d["phase3_s"]) + ("+" if d["projected_lower_bound"] else "")
        plain = _s(d["plain_wall_s"]) + {"ok": "", None: "", "estimated": " (est.)"}.get(
            d["plain_status"], f" ({d['plain_status']})")
        t.append(f"| {d['section']} | {d['notebook']} | {d['tier']} | {d['failure'] or '-'} | "
                 f"{d['n']['A']}/{d['n']['B']}/{d['n']['C']}{reached} | {miss} | {d['logp_ok']}/{d['n_a']} | "
                 f"{plain} | {_s(base or None)} / {_s(w['nutpie'] or None)} / {_s(w['numpyro'] or None)} | {p3} | "
                 f"{err or '-'} |")
    return "\n".join(t) + "\n"


def table_ranking(nbs) -> str:
    rows = ranking(nbs)
    if not rows:
        return "No tier-B notebooks.\n"
    t = ["| op | notebooks needing it | notebooks it unblocks alone | notebooks |", "|---|---:|---:|---|"]
    for r in rows:
        t.append(f"| `{r['op']}` | {r['notebooks']} | {r['unblocks_alone']} | {', '.join(r['names'])} |")
    return "\n".join(t) + "\n"


def table_data(records) -> str:
    rows = data_sources(records)
    if not rows:
        return "No data files were read through the cache.\n"
    t = ["| source | file or URL | sha256 (12) | bytes | notebooks |", "|---|---|---|---:|---|"]
    for e in rows:
        where = e["path"] if e["source"] == "pinned-checkout" else e["url"]
        t.append(f"| {e['source']} | `{where}` | `{(e['sha256'] or '')[:12]}` | {e['bytes']} | "
                 f"{', '.join(sorted(n for n in e['notebooks'] if n))} |")
    return "\n".join(t) + "\n"


def tables(records) -> dict:
    nbs = notebooks(records)
    return {"gallery_census_summary.md": table_summary(nbs, records),
            "gallery_census_notebooks.md": table_notebooks(nbs),
            "gallery_census_ranking.md": table_ranking(nbs),
            "gallery_census_data.md": table_data(records)}


def write_tables(records, gen=GEN):
    gen.mkdir(parents=True, exist_ok=True)
    for name, md in tables(records).items():
        (gen / name).write_text(md)


def stale(records, gen=GEN) -> list[str]:
    return [n for n, md in tables(records).items() if not (gen / n).exists() or (gen / n).read_text() != md]


def summary(records) -> str:
    return table_summary(notebooks(records), records)
