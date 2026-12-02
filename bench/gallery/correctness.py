"""Phase 2: correctness of our backend on every tier-A gallery call.

``harness.py --correctness`` re-runs every notebook in which the Phase 1 census found a
tier-A sampler call. It runs the calls on PyMC default NUTS (the reference), nutpie (the same
nuts-rs sampler as ours) and ``pytensor_mojo.sample``. Our backend uses 4 chains and the
notebook's own tune, draws and target_accept. This module turns the records
(``bench/gallery_correctness.jsonl``) into a verdict per call, and into the tables in
``docs/_generated/gallery_correctness_*.md``.

The gate for each call follows plan section 5, with sds judged by MCSE:

- logp and gradient match PyMC at rtol 1e-10. If not, our backend is not sampled
  (``blocked``);
- every posterior mean is within 4.5 combined MCSE of PyMC's;
- every posterior sd is within 4.5 combined MCSE(sd) of PyMC's;
- the max R-hat of our run is below 1.01, or no more than RHAT_SLACK above the worse of the
  two baselines (PyMC, nutpie). A fixed 1.01 cut judges the model, not the backend: on the
  Phase 2 run it failed 9% of PyMC's and 18% of nutpie's own calls;
- our divergences are not more than 2 x the larger baseline's + 10.

Other verdicts:

- ``pass (nutpie)``: the call fails against PyMC but passes against nutpie on means and sds,
  and nutpie itself disagrees with PyMC (PyMC's run is the outlier), or PyMC's run errored
  and nutpie is the only reference;
- ``unconverged``: every baseline that ran has R-hat >= UNCONVERGED, so no run is a
  trustworthy reference and the call cannot be judged;
- ``fail (nutpie too)``: a fail where nutpie fails against PyMC as well. nutpie runs the same
  nuts-rs sampler as ours, so this points at the sampler, not at our generated code.
"""
from __future__ import annotations

import json
import pathlib
from collections import Counter, defaultdict

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GEN = ROOT / "docs" / "_generated"
SLIM = ROOT / "bench" / "gallery_correctness.jsonl"
CENSUS = ROOT / "bench" / "gallery_census.jsonl"
Z_TOL = 4.5
RHAT_TOL = 1.01
RHAT_SLACK = 0.02   # R-hat noise between runs of the same sampler on these models
UNCONVERGED = 1.05
# calls excluded on purpose, with the reason
KNOWN = {"GLM-discrete-choice_models": "known backend bug: NaN softmax gradient at extreme points "
                                       "(an ndcodegen fix is in progress)"}
VERDICTS = ("pass", "pass (nutpie)", "fail", "fail (nutpie too)", "unconverged", "known-bug", "logp-fail", "error", "not-tier-A", "not-reached")


def _load(path):
    p = pathlib.Path(path)
    return [json.loads(ln) for ln in p.read_text().splitlines() if ln.strip()] if p.exists() else []


def census_tier_a(census_records=None):
    """{notebook: sorted tier-A call indices} from the Phase 1 census records."""
    recs = census_records if census_records is not None else _load(CENSUS)
    out = defaultdict(set)
    for r in recs:
        if r.get("type") == "call" and r.get("tier") == "A":
            out[r["notebook"]].add(r["call"])
    return {k: sorted(v) for k, v in out.items()}


def notebooks_to_run(census_records=None):
    recs = census_records if census_records is not None else _load(CENSUS)
    paths = {r["notebook"]: r.get("path") for r in recs if r.get("type") == "notebook" and r.get("path")}
    return [paths.get(n, n) for n in sorted(census_tier_a(recs))]


def _baseline_ok(r):
    return bool(r) and r.get("status") == "ok"


def _reasons(rec, by, pc=None, vs=""):
    """Why our run ``rec`` fails, judged by posterior check ``pc`` (default: against PyMC)."""
    pc = rec.get("posterior_check") or {} if pc is None else pc
    out = []
    if not pc.get("means_match"):
        out.append(f"mean z {pc.get('max_z', float('nan')):.1f}{vs} ({pc.get('worst_z')})")
    if (pc.get("max_z_sd") or 0) >= Z_TOL:
        out.append(f"sd z {pc['max_z_sd']:.1f}{vs} ({pc.get('worst_sd')})")
    rh = rec.get("rhat_max")
    base = {b: (by.get(b) or {}).get("rhat_max") for b in ("pymc", "nutpie") if _baseline_ok(by.get(b))}
    base = {b: x for b, x in base.items() if x is not None}
    if rh is not None and rh >= RHAT_TOL and rh > max(base.values(), default=RHAT_TOL) + RHAT_SLACK:
        names = {"pymc": "PyMC", "nutpie": "nutpie"}
        ref = ", ".join(f"{names[b]} {x:.3f}" for b, x in base.items())
        out.append(f"R-hat {rh:.3f}" + (f" ({ref})" if ref else ""))
    base_div = max([(by.get(b) or {}).get("divergences") or 0 for b in ("pymc", "nutpie")] or [0])
    div = rec.get("divergences") or 0
    if div > 2 * base_div + 10:
        out.append(f"divergences {div} vs {base_div}")
    return out


def _judge(m, by):
    """(verdict, reasons) for our ok run ``m`` given the baseline records ``by``."""
    pymc, nut = by.get("pymc"), by.get("nutpie")
    pn = m.get("posterior_check_nutpie") or {}
    if not _baseline_ok(pymc):
        if not _baseline_ok(nut):
            return "error", ["no baseline run finished"]
        rs = _reasons(m, by, pc=pn, vs=" vs nutpie")
        return ("pass (nutpie)" if not rs else "fail"), rs
    rhats = [r.get("rhat_max") for r in (pymc, nut) if _baseline_ok(r) and r.get("rhat_max") is not None]
    if rhats and min(rhats) >= UNCONVERGED:
        return "unconverged", [f"every baseline has R-hat >= {UNCONVERGED} "
                               f"(min {min(rhats):.3f}); ours {m.get('rhat_max') or float('nan'):.3f}"]
    rs = _reasons(m, by)
    if not rs:
        return "pass", rs
    npc = (nut or {}).get("posterior_check") or {}
    nut_agrees_with_pymc = bool(npc) and npc.get("means_match") and (npc.get("max_z_sd") or 0) < Z_TOL
    if (pn.get("means_match") and (pn.get("max_z_sd") or 0) < Z_TOL and npc and not nut_agrees_with_pymc
            and all(not r.startswith(("R-hat", "divergences")) for r in rs)):
        return "pass (nutpie)", rs
    if npc and not nut_agrees_with_pymc:
        return "fail (nutpie too)", rs
    return "fail", rs


def verdicts(records, census_records=None):
    """One dict per expected tier-A call (census) or reached call (this run)."""
    expected = census_tier_a(census_records)
    calls = defaultdict(dict)
    nbstat = {}
    for r in records:
        if r.get("type") == "call":
            calls[(r["notebook"], r["call"])][r["backend"]] = r
        elif r.get("type") == "notebook":
            nbstat[r["notebook"]] = r
    keys = set(calls) | {(n, c) for n, cs in expected.items() for c in cs}
    out = []
    for nb, c in sorted(keys):
        by = calls.get((nb, c), {})
        m = by.get("mojo")
        any_rec = next(iter(by.values()), {})
        row = dict(notebook=nb, call=c, census_tier_a=c in expected.get(nb, []), tier=any_rec.get("tier"),
                   dim=any_rec.get("dim"), reasons=[], kwargs=any_rec.get("kwargs") or {})
        if not by:
            st = nbstat.get(nb, {})
            row.update(verdict="not-reached",
                       reasons=[f"notebook {st.get('status', 'not run')} before this call"])
        elif any_rec.get("tier") != "A":
            if not row["census_tier_a"]:
                continue            # never a tier-A call: not part of Phase 2
            row.update(verdict="not-tier-A", reasons=[f"tier {any_rec.get('tier')}: {any_rec.get('missing_ops')}"])
        elif m is None or m.get("status") == "blocked":
            if nb in KNOWN:
                row.update(verdict="known-bug", reasons=[KNOWN[nb]])
            elif m is None and (any_rec.get("logp_check") or {}).get("match"):
                st = nbstat.get(nb, {}).get("status", "stopped")
                row.update(verdict="not-reached", reasons=[f"notebook {st} before our backend ran"])
            else:
                lc = any_rec.get("logp_check") or {}
                row.update(verdict="logp-fail", reasons=(lc.get("mismatch") or [m.get("reason") if m else "no record"])[:2])
        elif m.get("status") != "ok":
            row.update(verdict="error", reasons=[(m.get("error") or m.get("reason") or m.get("status"))[:120]])
        else:
            verdict, rs = _judge(m, by)
            row.update(verdict=verdict, reasons=rs, rhat=m.get("rhat_max"), ess_bulk=m.get("ess_bulk_min"),
                       divergences=m.get("divergences"),
                       ref_divergences=(by.get("pymc") or {}).get("divergences"),
                       max_z=(m.get("posterior_check") or {}).get("max_z"),
                       max_z_sd=(m.get("posterior_check") or {}).get("max_z_sd"),
                       chains=m.get("chains_run") or (m.get("kwargs") or {}).get("chains"))
        out.append(row)
    return out


# ---------------------------------------------------------------- tables
def _f(x, fmt="{:.2f}"):
    return "-" if x is None else fmt.format(x)


def table_summary(vs) -> str:
    n = Counter(v["verdict"] for v in vs)
    nbs = defaultdict(Counter)
    for v in vs:
        nbs[v["notebook"]][v["verdict"]] += 1
    all_pass = sum(1 for c in nbs.values() if set(c) <= {"pass", "pass (nutpie)"})
    t = ["| measure | value |", "|---|---:|", f"| tier-A calls (census or this run) | {len(vs)} |"]
    for k in VERDICTS:
        if n.get(k):
            t.append(f"| {k} | {n[k]} |")
    sampled = [v for v in vs if v["verdict"] in ("pass", "pass (nutpie)", "fail", "fail (nutpie too)", "unconverged")]
    t.append(f"| calls our backend sampled | {len(sampled)} |")
    t.append(f"| notebooks with every sampled call passing | {all_pass} / {len(nbs)} |")
    return "\n".join(t) + "\n"


def table_calls(vs) -> str:
    """Every call that did not pass outright, then a per-notebook roll-up."""
    t = ["| notebook | call | verdict | reasons | R-hat | min ESS bulk | div. (ours / PyMC) | max mean z | max sd z |",
         "|---|---:|---|---|---:|---:|---|---:|---:|"]
    for v in vs:
        if v["verdict"] == "pass":
            continue
        rs = "; ".join(v["reasons"]).replace("|", "/") or "-"
        t.append(f"| {v['notebook']} | {v['call']} | {v['verdict']} | {rs} | {_f(v.get('rhat'), '{:.3f}')} | "
                 f"{_f(v.get('ess_bulk'), '{:.0f}')} | {_f(v.get('divergences'), '{}')} / "
                 f"{_f(v.get('ref_divergences'), '{}')} | {_f(v.get('max_z'), '{:.1f}')} | "
                 f"{_f(v.get('max_z_sd'), '{:.1f}')} |")
    if len(t) == 2:
        t.append("| - | - | every call passed | - | - | - | - | - | - |")
    return "\n".join(t) + "\n"


def table_notebooks(vs) -> str:
    nbs = defaultdict(list)
    for v in vs:
        nbs[v["notebook"]].append(v)
    t = ["| notebook | tier-A calls | pass | pass (nutpie) | fail | other |", "|---|---:|---:|---:|---:|---|"]
    for nb, rows in sorted(nbs.items()):
        c = Counter(r["verdict"] for r in rows)
        other = ", ".join(f"{k} {c[k]}" for k in VERDICTS[3:] if c.get(k)) or "-"
        t.append(f"| {nb} | {len(rows)} | {c['pass']} | {c['pass (nutpie)']} | {c['fail']} | {other} |")
    return "\n".join(t) + "\n"


def tables(records, census_records=None) -> dict:
    vs = verdicts(records, census_records)
    return {"gallery_correctness_summary.md": table_summary(vs),
            "gallery_correctness_calls.md": table_calls(vs),
            "gallery_correctness_notebooks.md": table_notebooks(vs)}


def write_tables(records, gen=GEN, census_records=None):
    gen.mkdir(parents=True, exist_ok=True)
    for name, md in tables(records, census_records).items():
        (gen / name).write_text(md)


def stale(records, gen=GEN, census_records=None) -> list[str]:
    return [n for n, md in tables(records, census_records).items()
            if not (gen / n).exists() or (gen / n).read_text() != md]


def summary(records) -> str:
    return table_summary(verdicts(records))
