"""Parse the ``az.summary`` tables stored in a notebook's outputs and compare with a run.

The comparison is advisory (plan section 5.3): the published runs used older PyMC versions
and other seeds. A row matches when ``|mean - published mean|`` is within 4.5 combined MCSEs
plus half a unit of the published rounding.
"""
from __future__ import annotations

import math
import re

__all__ = ["compare", "parse_summary_text", "summaries_in_notebook"]

Z_TOL = 4.5
_NUM = re.compile(r"^[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?$|^nan$|^NaN$")


def _decimals(tok: str) -> int:
    t = tok.lower().split("e")[0]
    return len(t.split(".", 1)[1]) if "." in t else 0


def parse_summary_text(text: str):
    """Parse the plain-text repr of an ``az.summary`` DataFrame.

    Returns ``{label: {column: value, ..., "_dec": decimals of the mean}}`` or ``None`` when
    the text is not a summary table. Labels may contain spaces (``a[x, y]``), so each row is
    split as label + the last ``len(columns)`` numeric tokens.
    """
    lines = [ln.rstrip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return None
    head = lines[0].split()
    extra = {"r_hat", "ess_bulk", "mcse_mean"}
    if "mean" not in head or "sd" not in head or not (
            extra & set(head) or any(h.startswith(("hdi", "eti")) for h in head)):
        return None
    ncol = len(head)
    rows = {}
    for ln in lines[1:]:
        toks = ln.split()
        if len(toks) <= ncol or not all(_NUM.match(t) for t in toks[-ncol:]):
            if ln.lstrip().startswith("[") and "rows" in ln:   # "[12 rows x 9 columns]"
                break
            continue
        label = " ".join(toks[:-ncol])
        vals = toks[-ncol:]
        row = {c: float(v) for c, v in zip(head, vals)}
        row["_dec"] = _decimals(vals[head.index("mean")])
        rows[label] = row
    return rows or None


def summaries_in_notebook(nb) -> list[dict]:
    """``[{"cell": index, "rows": {...}}]`` for every summary table in the stored outputs."""
    out = []
    for i, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") != "code":
            continue
        for o in cell.get("outputs", []):
            data = o.get("data", {}) if o.get("output_type") in ("execute_result", "display_data") else {}
            txt = data.get("text/plain") if data else (o.get("text") if o.get("output_type") == "stream" else None)
            if isinstance(txt, list):
                txt = "".join(txt)
            if not txt:
                continue
            rows = parse_summary_text(txt)
            if rows:
                out.append({"cell": i, "rows": rows})
    return out


def compare(published_rows: dict, ours: dict) -> dict:
    """Compare published rows with ``ours = {label: {"mean", "sd", "mcse_mean"}}``.

    Only labels present in both are compared; the share of matched labels is reported.
    """
    zs, bad = {}, []
    for lab, p in published_rows.items():
        o = ours.get(lab)
        if o is None:
            continue
        unit = 10.0 ** -p.get("_dec", 2)
        mc_p = p.get("mcse_mean")
        if mc_p is None or not math.isfinite(mc_p):
            ess = p.get("ess_bulk")
            mc_p = p["sd"] / math.sqrt(ess) if ess and ess > 0 else 0.0
        den = math.hypot(o["mcse_mean"], max(mc_p, unit / 2))
        z = max(0.0, abs(o["mean"] - p["mean"]) - unit / 2) / den if den > 0 else float("inf")
        zs[lab] = z
        if z > Z_TOL:
            bad.append(lab)
    worst = max(zs, key=zs.get) if zs else None
    return {"n_published": len(published_rows), "n_compared": len(zs), "match": bool(zs) and not bad,
                "max_z": zs[worst] if worst else None, "worst": worst, "n_bad": len(bad), "bad": bad[:10]}
