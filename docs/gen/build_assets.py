"""Generate data-derived documentation assets so the site cannot drift from code and results.

Writes into docs/_generated/:
  results_home.md       headline results table (all sampled models, 4 chains)
  bench_spec.md         datasheet spec tables (Min / Typ / Max over the 5 benchmark reps)
  accuracy_spec.md      special-function accuracy spec table
  accuracy7_spec.md     vectorized exp/log/log1p/expm1/lgamma accuracy (10M points each)
  kernels7_spec.md      kernel time, libm per lane vs vectorized transcendentals
  accuracy10_spec.md    vectorized psi/erf/erfc/erfcx accuracy (10M points each)
  kernels10_spec.md     kernel time before vs after vectorized psi/erf/erfc/erfcx
  accuracy_sf_spec.md   Bessel I, trigamma, polygamma, gamma, exp2, erfinv, erfcinv accuracy (200k points each)
  accuracy_bjk_spec.md  Bessel J0, J1, Jv, Kve accuracy (100k points each)
  accuracy_inc_spec.md  incomplete gamma P, Q and beta I_x accuracy (40k points each)
  accuracy_oh_spec.md   Owen's T and 2F1 accuracy (20k and 28,947 points)
  supported_ops.md      tensor and scalar op tables, read from ndcodegen's dispatch and op table
                        (and the extension ops in ndcodegen_ext)
  posteriordb_*.md      posteriordb coverage and missing-op ranking, from bench/posteriordb_results.json
  distributions.md      distribution / transform table, from the Phase 4 census (missing_ops)
  fig-speedup.svg       Figure: sampling speedup vs nutpie, per model (min..max whiskers)
  fig-seconds.svg       Figure: sampling time in seconds, nutpie and pytensor-mojo side by side
  speed_table.md        the same as a table
  baselines_pilot.md   six-sampler eight-schools pilot
  launch_single.md      median one-thread sampling wall time for 4,000 draws
  gallery_speed.md      speed against PyMC and nutpie over the gallery correctness run
  machines_table.md     the five-model benchmark on each machine (bench/gcp/{x86,arm} for Linux)
  simd_epyc.md          two AVX-512 sweeps of logp and gradient kernel timings
  gpu_math_table.md     math functions inside GPU kernels, per GPU and precision (bench/gpu-math)
  gpu_match.md          five benchmark models: GPU posterior against the CPU's (bench/<machine>/issue56/match.jsonl)
  gpu_crossover.md      five benchmark models: rows from which the GPU evaluates faster (.../sweep.jsonl)
  gpu_sweep.md          the evaluation times behind gpu_crossover.md
  gpu_nutpie.md         sampling time, GPU against CPU and nutpie on the same machine (.../compare.jsonl)
  fig-kernel.svg        Figure: logp+grad time per evaluation, generated Mojo vs numba graph
  fig-arch.svg          Figure: architecture

Run from the repo root in the default pixi env:  pixi run docs-assets
Check mode (used by tests/test_docs_generated.py):  python docs/gen/build_assets.py --check
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "_generated"
BENCH = ROOT / "bench"

PAPER, PAPER2, INK, RULE = "#f4ecdc", "#fbf6ec", "#2b1f12", "#dcc8a4"
CLAY, SAGE, OCHRE, DUSK = "#bf5a36", "#7c8a4e", "#d4a03c", "#3f5d72"
MONO = "Space Mono, ui-monospace, Menlo, monospace"

MODEL_LABELS = {
    "hlr": "Hierarchical linear regression, N=10k, G=20, K=5",
    "es8": "Eight schools, non-centered",
    "poisson_glm_N10000": "Poisson GLM, log link, N=10k, K=5",
    "robust_studentt_N5000": "Robust StudentT regression, N=5000, nu free",
    "beta_binomial_G200": "Hierarchical Beta-Binomial, G=200",
}
SHORT = {"hlr": "HLR N=10k", "es8": "Eight schools", "poisson_glm_N10000": "Poisson GLM N=10k",
         "robust_studentt_N5000": "StudentT reg. N=5k", "beta_binomial_G200": "Beta-Binomial G=200"}
DIMS = {"hlr": 28, "es8": 10}


# ------------------------------------------------------------------ results
def load_runs(base=None):
    """Per model: per-rep (mojo_s, nutpie_s, mojo_ess, nutpie_ess, ...) for 4 chains."""
    base = base or BENCH
    models = []
    p3 = json.loads((base / "phase3_results.json").read_text())
    for r in sorted(p3, key=lambda r: 0 if r["model"] == "hlr" else 1):
        rows = r["runs"]["4"]
        gen = [x for x in rows if x["impl"] == "generated-mojo+nuts-rs"]
        nut = [x for x in rows if x["impl"].startswith("nutpie")]
        models.append({"key": r["model"], "dim": DIMS[r["model"]],
                           "mojo_s": [x["seconds"] for x in gen], "nut_s": [x["seconds_raw_trace"] for x in nut],
                           "mojo_ess": [x["min_ess_bulk"] for x in gen], "nut_ess": [x["min_ess_bulk"] for x in nut],
                           "mojo_grad": [x["grad_evals"] for x in gen], "nut_grad": [x["grad_evals"] for x in nut],
                           "mojo_rhat": [x["max_rhat"] for x in gen], "mojo_div": [x["divergences"] for x in gen],
                           "nut_div": [x["divergences"] for x in nut],
                           "gen_kernel_us": r["gen_kernel_us"], "numba_kernel_us": r["numba_kernel_us"]})
    p4 = json.loads((base / "phase4_results.json").read_text())
    for r in p4:
        gen = [x for x in r["rows"] if x["impl"] == "generated-mojo+nuts-rs"]
        nut = [x for x in r["rows"] if x["impl"] == "nutpie-numba"]
        models.append({"key": r["model"], "dim": r["dim"],
                           "mojo_s": [x["seconds"] for x in gen], "nut_s": [x["seconds"] for x in nut],
                           "mojo_ess": [x["min_ess"] for x in gen], "nut_ess": [x["min_ess"] for x in nut],
                           "mojo_grad": [x["grad_evals"] for x in gen], "nut_grad": [x["grad_evals"] for x in nut],
                           "mojo_rhat": [x["max_rhat"] for x in gen], "mojo_div": [x["divergences"] for x in gen],
                           "nut_div": [x["divergences"] for x in nut],
                           "gen_kernel_us": r["gen_kernel_us"], "numba_kernel_us": r["numba_kernel_us"]})
    for m in models:
        m["speedups"] = [n / g for g, n in zip(m["mojo_s"], m["nut_s"])]
    order = ["hlr", "poisson_glm_N10000", "robust_studentt_N5000", "beta_binomial_G200", "es8"]
    return sorted(models, key=lambda m: order.index(m["key"]))


def fmt_s(x):
    return f"{x:.3f}" if x >= 0.1 else f"{x:.4f}"


def results_home(models):
    lines = ["| Model | dim | Mojo + nuts-rs (s) | nutpie (s) | Speedup (median of runs) | Min ESS bulk, Mojo / nutpie |",
             "|---|---:|---:|---:|---:|---:|"]
    for m in models:
        ms, ns = np.median(m["mojo_s"]), np.median(m["nut_s"])
        sp = np.median(m["speedups"])  # median of per-repetition ratios (same as the figures)
        lines.append(f"| {MODEL_LABELS[m['key']]} | {m['dim']} | {fmt_s(ms)} | {fmt_s(ns)} | "
                     f"{sp:.2f}x | {np.median(m['mojo_ess']):.0f} / {np.median(m['nut_ess']):.0f} |")
    return "\n".join(lines) + "\n"


def bench_spec(models):
    out = []
    for k, m in enumerate(models, 1):
        def row(param, cond, vals, unit, fmt="{:.3f}", mn=True, mx=True):
            v = np.asarray(vals, float)
            lo = fmt.format(v.min()) if mn else "-"
            hi = fmt.format(v.max()) if mx else "-"
            return f"| {param} | {cond} | {lo} | {fmt.format(np.median(v))} | {hi} | {unit} |"
        f3 = "{:.4f}" if np.median(m["mojo_s"]) < 0.1 else "{:.3f}"
        out += [f"### {MODEL_LABELS[m['key']]}", "",
                "| Parameter | Conditions | Min | Typ | Max | Unit |", "|---|---|---:|---:|---:|---|",
                row("Sampling time, generated Mojo + nuts-rs", "4 chains, 1000 tune + 1000 draws", m["mojo_s"], "s", f3),
                row("Sampling time, nutpie (numba)", "same; sampler only (`return_raw_trace`)", m["nut_s"], "s", f3),
                row("Speedup vs nutpie", "per repetition, same seed", m["speedups"], "x", "{:.2f}"),
                row("Min ESS bulk, Mojo", "over all unconstrained coordinates", m["mojo_ess"], "-", "{:.0f}"),
                row("Min ESS bulk, nutpie", "same", m["nut_ess"], "-", "{:.0f}"),
                row("Gradient evaluations, Mojo", "warmup + draws, all chains", m["mojo_grad"], "-", "{:.0f}"),
                row("Max R-hat, Mojo", "4 chains", m["mojo_rhat"], "-", "{:.4f}", mn=False),
                row("Divergences, Mojo", "4000 draws", m["mojo_div"], "-", "{:.0f}"),
                row("Divergences, nutpie", "4000 draws", m["nut_div"], "-", "{:.0f}"),
                f"| logp + gradient per evaluation, generated Mojo | timed from Rust, 20k-2M evals | - | {m['gen_kernel_us']:.3g} | - | us |",
                f"| logp + gradient per evaluation, PyTensor numba graph | `jit_fn` called from Python | - | {m['numba_kernel_us']:.3g} | - | us |",
                ""]
    return "\n".join(out)


def accuracy7_spec():
    p = BENCH / "phase7_accuracy.json"
    rows = json.loads(p.read_text())
    lines = ["| Parameter | Conditions | n | Mean | Max | Unit | Within 0.5 ulp |",
             "|---|---|---:|---:|---:|---|---:|"]
    for r in rows:
        lines.append(f"| {r['func']} error | {r['set']} | {r['n']:,} | {r['mean_ulp']:.3f} | {r['max_ulp']:.3f} | ulp | "
                     f"{100 * r['frac_le_half']:.2f}% |")
    return "\n".join(lines) + "\n"


def kernels7_spec():
    res = json.loads((BENCH / "phase7_kernels.json").read_text())
    order = ["poisson_glm_N10000", "robust_studentt_N5000", "beta_binomial_G200", "hlr", "es8"]
    lines = ["| Parameter | Conditions | libm per lane | Vectorized | Unit | Speedup |",
             "|---|---|---:|---:|---|---:|"]
    for k in order:
        v = res[k]
        lines.append(f"| logp + gradient per evaluation, {SHORT[k]} | from Rust, min of 7 alternating rounds | "
                     f"{v['libm_us']:.3g} | {v['simd_us']:.3g} | us | {v['speedup']:.2f}x |")
    return "\n".join(lines) + "\n"


def accuracy10_spec():
    rows = json.loads((BENCH / "phase10_accuracy.json").read_text())
    lines = ["| Parameter | Conditions | n | Mean | Max | Unit | Within 0.5 ulp | Max rel. error |",
             "|---|---|---:|---:|---:|---|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['func']} error | {r['set']} | {r['n']:,} | {r['mean_ulp']:.3f} | {r['max_ulp']:.3f} | ulp | "
                     f"{100 * r['frac_le_half']:.2f}% | {r['max_rel']:.1e} |")
    return "\n".join(lines) + "\n"


def accuracy_sf_spec():
    rows = json.loads((BENCH / "special_fns_accuracy.json").read_text())
    lines = ["| Parameter | Conditions | n | Mean | Max | Unit | Within 0.5 ulp | Max rel. error |",
             "|---|---|---:|---:|---:|---|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['func']} error | {r['set']} | {r['n']:,} | {r['mean_ulp']:.3f} | {r['max_ulp']:.3f} | ulp | "
                     f"{100 * r['frac_le_half']:.2f}% | {r['max_rel']:.1e} |")
    return "\n".join(lines) + "\n"


def accuracy_bjk_spec():
    rows = json.loads((BENCH / "bessel_jk_accuracy.json").read_text())
    lines = ["| Parameter | Conditions | n | Mean | Max | Unit | Within 1 ulp | SciPy max |",
             "|---|---|---:|---:|---:|---|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['func']} error | {r['set']} | {r['n']:,} | {r['mean_ulp']:.3f} | {r['max_ulp']:.3f} | ulp | "
                     f"{100 * r['frac_le_1']:.2f}% | {r['scipy_max_ulp']:.3g} |")
    return "\n".join(lines) + "\n"


def accuracy_inc_spec():
    rows = json.loads((BENCH / "incomplete_accuracy.json").read_text())
    lines = ["| Parameter | Conditions | n | Mean | Max | Max, result >= 1e-20 | Unit | Max rel. error | SciPy max rel. error |",
             "|---|---|---:|---:|---:|---:|---|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['func']} error | {r['set']} | {r['n']:,} | {r['mean_ulp']:.2f} | {r['max_ulp']:.1f} | "
                     f"{r['max_ulp_bulk']:.1f} | ulp | {r['max_rel']:.1e} | {r['scipy_max_rel']:.1e} |")
    return "\n".join(lines) + "\n"


def accuracy_oh_spec():
    rows = json.loads((BENCH / "owens_hyp_accuracy.json").read_text())
    lines = ["| Parameter | Conditions | n | Median rel. error | Max rel. error | SciPy max rel. error |",
             "|---|---|---:|---:|---:|---:|"]
    for r in rows:
        conditions = r["set"].replace("|", r"\|")
        lines.append(f"| {r['func']} error | {conditions} | {r['n']:,} | {r['median_rel']:.1e} | "
                     f"{r['max_rel']:.1e} | {r['scipy_max_rel']:.1e} |")
    return "\n".join(lines) + "\n"


K10_LABEL = {"beta_binomial_G200": "Beta-Binomial G=200 (psi, lgamma)",
             "probit_N5000": "probit regression N=5k (erfc)",
             "censored_normal_N5000": "censored normal N=5k (erfc, erfcx)"}


def kernels10_spec():
    res = json.loads((BENCH / "phase10_kernels.json").read_text())
    lines = ["| Parameter | Baseline | Before | After | Unit | Speedup |",
             "|---|---|---:|---:|---|---:|"]
    for k, v in res.items():
        lines.append(f"| logp + gradient per evaluation, {K10_LABEL[k]} | {v['baseline']} | "
                     f"{v['before_us']:.3g} | {v['after_us']:.3g} | us | {v['speedup']:.2f}x |")
    return "\n".join(lines) + "\n"


def accuracy_spec():
    rows = json.loads((BENCH / "phase4_accuracy.json").read_text())
    ref = {"gammaln": "40-digit Decimal", "psi": "40-digit Decimal", "erfc": "40-digit Decimal"}
    lines = ["| Parameter | Conditions | Reference | Typ | Max | Unit | Max rel. error | SciPy max rel. error |",
             "|---|---|---|---:|---:|---|---:|---:|"]
    for r in rows:
        op = r["op"]
        refn = ref.get(op, "numpy" if op in ("expm1", "pow", "log1mexp", "log", "log1p") or "std.math" in op else "scipy.special")
        sr = f"{r['scipy_rel']:.1e}" if r["scipy_rel"] is not None else "-"
        lines.append(f"| {op} error | {r['range']}, n={r['n']} | {refn} | {r['median_ulp']:.0f} | {r['max_ulp']:.0f} | ulp | "
                     f"{r['max_rel']:.1e} | {sr} |")
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ ops / distributions
TENSOR_NOTES = {
    "Elemwise": "N-d broadcasting; 1-D loops fused with producers/consumers and emitted as SIMD (W=8) + scalar tail",
    "DimShuffle": "view (transpose, expand, squeeze); no copy",
    "Subtensor": "view, constant integer index or slice; slice bounds may be integer expressions of shapes and int64 inputs, constant steps on any dim",
    "CheckAndRaise": "CheckParameterValue: failed condition returns status 1",
    "ScalarFromTensor": "view",
    "TensorFromScalar": "view",
    "MakeVector": "bool vectors folded into All; float vectors materialized",
    "Dot": "2-D/1-D combinations; mat-vec fused into loops (row dot inlined, X^T w accumulated, also through broadcast-dim views); otherwise SIMD dot / axpy loops, no BLAS",
    "AdvancedSubtensor": "1-D gather a[idx]; inlined into fused loops (splat when all lanes share an index)",
    "AdvancedSubtensor1": "alias of AdvancedSubtensor in PyTensor 3",
    "AdvancedIncSubtensor": "1-D scatter-add inc_subtensor(a[idx], v); fused as a run-length register accumulator",
    "AdvancedIncSubtensor1": "alias of AdvancedIncSubtensor in PyTensor 3",
    "Join": "any constant axis, N-d inputs (copies into strided views)",
    "Reshape": "static target shape (constant or -1); zero-copy view of C-contiguous input, else one copy; lifted through elementwise chains before fusion",
    "Alloc": "broadcast fill; sizes static or integer expressions of shapes and int64 inputs",
    "Shape_i": "run-time dim length as an Int expression (sizes, loop bounds, shape checks)",
    "Sum": "all axes or given axes; fused as a SIMD accumulator when it consumes a 1-D loop",
    "All": "CAReduce AND; fused as a SIMD bool accumulator",
}


# Scalar ops whose code depends on operand dtypes (``ndcodegen._typed_sop``).
_BITS = "inline SIMD on bools; on integers, in the integer's own width"
SCALAR_NOTES = {
    "AND": _BITS, "OR": _BITS, "XOR": _BITS, "Invert": _BITS,
    "Cast": "inline SIMD: to int truncates (libm `trunc`), narrow ints wrap, float32 rounds, bool is != 0",
}


def _impl_of(fn, arity):
    e = fn(*["x", "y", "z", "u"][:arity])
    if "slgamma" in e:
        return "vectorized: Chebyshev kernel at the zeros, recurrence, Stirling (`mojo_math`); libm for x <= 0"
    for k, nm in (("sexpm1", "expm1"), ("slog1p", "log1p"), ("sexp", "exp"), ("slog", "log")):
        if k in e:
            return f"vectorized fdlibm-style {nm} (`mojo_math`, <= 1 ulp)" + (" (inside formula)" if not e.startswith(k) else "")
    for k, nm in (("spsi", ("psi: Horner kernel on [1, 2), compensated recurrence, asymptotic series; "
                             "vectorized reflection for x <= 0")),
                  ("serfcx", "erfcx: exp(x^2) erfc(x) below 0.25, fitted polynomial to 1.25, fdlibm erfc rationals with the x^2 terms cancelled, asymptotic series"),
                  ("serfc", "fdlibm erfc, pieces selected per lane, double-double where erfc is small"),
                  ("serf", "fdlibm erf, pieces selected per lane")):
        if k + "[" in e:
            return f"vectorized {nm} (`mojo_math`)"
    for k, nm in (("sjv[", ("Jv for constant integer orders -50..50 (checked at compile time): the vectorized J0 / J1 "
                           "kernels for orders 0, +-1, otherwise per lane: series, recurrences and a continued fraction")),
                  ("skve[", ("vectorized Kve for constant integer or half-integer orders -50..50 (checked at compile time): "
                            "upward recurrence from K0e, K1e or the closed forms of orders 1/2, 3/2")),
                  ("sj0[", ("vectorized J0: Taylor series below abs(x) = 1, five zeros factored out to 8, Hankel P, Q above "
                           "(libm sin, cos per lane)")),
                  ("sj1[", ("vectorized J1: Taylor series below abs(x) = 1, five zeros factored out to 8, Hankel P, Q above "
                           "(libm sin, cos per lane)"))):
        if k in e:
            return f"{nm} (`mojo_bessel`)"
    for k, nm in (("sive[", "Ive for constant integer orders -2..2 (order checked at compile time), via the I0e / I1e / I2e kernels"),
                  ("sive0", "I0e: Taylor series below abs(x) = 8, fitted polynomial in 8/x above (<= 3 ulp)"),
                  ("sive1", "I1e: Taylor series below abs(x) = 8, fitted polynomial in 8/x above (<= 3 ulp)"),
                  ("sbi0", "I0: Taylor series below abs(x) = 8, fitted polynomial times a scaled exp above (<= 3 ulp)"),
                  ("sbi1", "I1: Taylor series below abs(x) = 8, fitted polynomial times a scaled exp above (<= 4 ulp)"),
                  ("strigamma", "trigamma: double-double recurrence, asymptotic series; reflection for x <= 0"),
                  ("serfcinv", "erfcinv: asymptotic guess and Halley steps on erfc / erfcx"),
                  ("serfinv", "erfinv: series or asymptotic guess and Halley steps on erf / erfc")):
        if k in e:
            return f"vectorized {nm} (`mojo_math`)"
    for k, nm in (("vgammaincc", ("Q(a, x): Cephes igamc branches (continued fraction, small-x series), "
                                 "Stirling-remainder prefactor; NaN if not converged")),
                  ("vgammainc", ("P(a, x): Cephes igam branches (power series, 1 - continued fraction), "
                                "Stirling-remainder prefactor; NaN if not converged")),
                  ("vbetainc", ("I_x(a, b): power series, DiDonato-Morris BFRAC for a, b > 1, Cephes continued "
                               "fractions otherwise; exact x or 1 - x throughout"))):
        if k + "[" in e:
            return f"uniform expansion for shapes ≥ 1e7, otherwise {nm} (`mojo_incomplete`)"
    for k, nm in (("vowens_t", ("Patefield-Tandy (SciPy / Boost owens_t): series T1-T4, Gauss rule T5 or T6 "
                               "by a table on (h, a)")),
                  ("vhyp2f1", ("Cephes hyp2f1 with compensated direct and Pfaff series, recurrences "
                              "and Euler and AMS 15.3.6 / 15.3.7 transformations"))):
        if k + "[" in e:
            return f"own per-lane implementation, {nm} (`mojo_owens_hyp`)"
    if "vpolygamma" in e:
        return "own per-lane implementation: (-1)^(n+1) n! zeta(n+1, x), compensated sum and Euler-Maclaurin tail; n = 0, 1 use psi, trigamma"
    if "vpsi" in e:
        return "own implementation (reflection, root Taylor series, compensated recurrence + asymptotic)"
    if "vlgamma" in e:
        return "libm `lgamma_r` per lane"
    if "vexp" in e:
        return "libm `exp` per lane" + (" (inside formula)" if not e.startswith("vexp") else "")
    if "vlibm1" in e:
        name = e.split('"')[1]
        return f"libm `{name}` per lane"
    if "vlibm2" in e:
        name = e.split('"')[1]
        return f"libm `{name}` per lane"
    if "vfmod_py" in e:
        return "libm `fmod`, sign of the divisor (C backend semantics); integers: exact, zero divisor gives 0"
    if "vfloordiv" in e:
        return "libm `floor` / `fmod` per sign case (C backend semantics); integers: exact, zero divisor gives 0"
    if "vpow" in e:
        return "libm `pow` per lane"
    if "vlog1mexp" in e:
        return "Maechler (2012) piecewise, libm"
    if "log1p(" in e or e.startswith("log(") or "sqrt(" in e:
        return "Mojo `std.math`, SIMD (accuracy-tested, <= 1 ulp)"
    return "inline SIMD"


def supported_ops():
    sys.path.insert(0, str(ROOT))
    from pytensor_mojo import ndcodegen as nd
    from pytensor_mojo import ndcodegen_ext as ext
    from pytensor_mojo import ndcodegen_ifelse as ifelse
    from pytensor_mojo import ndcodegen_scan as scan
    tbl = {**nd._sop_table("1"), **ext.scalar_table("1")}
    rows = []
    for cls, fn in tbl.items():
        ar = fn.__code__.co_argcount if fn.__code__.co_argcount else 2
        if fn.__code__.co_flags & 0x04:  # *args
            ar = 2
        rows.append((cls.__name__, SCALAR_NOTES.get(cls.__name__) or _impl_of(fn, ar)))
    rows += [("ScalarLoop", ("per-lane while loop over the inner scalar graph (finished lanes keep their "
                            "state); gradients of GammaInc, GammaIncC, BetaInc and Hyp2F1 (differentiated Pfaff series for eligible negative z)"))]
    rows.sort()
    tensor = sorted({c.__name__ for c in nd._TENSOR_OK} | {"Sum", "All"})
    missing = [t for t in tensor if t not in TENSOR_NOTES]
    if missing:
        raise SystemExit(f"add TENSOR_NOTES for: {missing}")
    out = ["| Tensor op | Notes |", "|---|---|"] + [f"| `{t}` | {TENSOR_NOTES[t]} |" for t in tensor]
    out += [f"| `{t}` | {n} |" for t, n in sorted({**ext.TENSOR_NOTES, **scan.TENSOR_NOTES, **ifelse.TENSOR_NOTES}.items())]
    out += ["", "| Scalar op | Implementation |", "|---|---|"] + [f"| `{n}` | {i} |" for n, i in rows]
    return "\n".join(out) + "\n"


def posteriordb_tables():
    """Coverage and missing-op ranking tables from bench/posteriordb_results.json."""
    import importlib.util
    import json
    res = BENCH / "posteriordb_results.json"
    if not res.exists():
        return {}
    spec = importlib.util.spec_from_file_location("pdb_sweep", BENCH / "posteriordb" / "sweep.py")
    sw = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sw)
    results = json.loads(res.read_text())["results"]
    return {"posteriordb_coverage.md": sw.coverage_table(results), "posteriordb_ranking.md": sw.ranking(results)}


def distributions():
    sys.path[:0] = [str(ROOT), str(BENCH)]
    import phase4_census as pc

    from pytensor_mojo.ndcodegen import missing_ops
    out = ["| Distribution | Role | Default transform | Status |", "|---|---|---|---|"]
    for role, builders in (("likelihood (observed)", pc.obs_models()), ("prior", pc.prior_models())):
        for name, b in builders.items():
            mod = b()
            mt, ms = missing_ops(pc.census_graph(mod))
            status = "supported" if not (mt or ms) else "missing: " + ", ".join(mt + ms)
            out.append(f"| {name} | {role} | {pc.transforms(mod)} | {status} |")
    return "\n".join(out) + "\n"


# ------------------------------------------------------------------ figures
def _svg(w, h, body, title):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img" aria-label="{title}" '
            f'class="ds-figure-svg" font-family="{MONO}">\n<title>{title}</title>\n'
            f'<rect x="0" y="0" width="{w}" height="{h}" fill="{PAPER2}"/>\n{body}\n</svg>\n')


def fig_speedup(models):
    w, left, top, bh, gap = 580, 172, 34, 22, 14
    xmax = 7.0
    h = top + len(models) * (bh + gap) + 30
    sx = lambda v: left + (w - left - 30) * v / xmax  # noqa: E731
    b = []
    for t in range(8):
        x = sx(t)
        b.append(f'<line x1="{x:.1f}" y1="{top - 8}" x2="{x:.1f}" y2="{h - 40}" stroke="{RULE}" stroke-width="1"/>')
        b.append(f'<text x="{x:.1f}" y="{h - 24}" font-size="12" fill="{INK}" text-anchor="middle">{t}x</text>')
    b.append(f'<line x1="{sx(1):.1f}" y1="{top - 12}" x2="{sx(1):.1f}" y2="{h - 40}" stroke="{INK}" stroke-width="1.2" stroke-dasharray="3 3"/>')
    b.append(f'<text x="{sx(1) + 4:.1f}" y="{top - 16}" font-size="11" fill="{INK}">nutpie = 1x</text>')
    for i, m in enumerate(models):
        y = top + i * (bh + gap)
        s = np.asarray(m["speedups"])
        typ, lo, hi = np.median(s), s.min(), s.max()
        b.append(f'<text x="{left - 10}" y="{y + bh * 0.7:.1f}" font-size="12.5" fill="{INK}" text-anchor="end">{SHORT[m["key"]]}</text>')
        b.append(f'<rect x="{left}" y="{y}" width="{sx(typ) - left:.1f}" height="{bh}" fill="{CLAY}"/>')
        b.append(f'<line x1="{sx(lo):.1f}" y1="{y + bh / 2}" x2="{sx(hi):.1f}" y2="{y + bh / 2}" stroke="{INK}" stroke-width="1.4"/>')
        for xv in (lo, hi):
            b.append(f'<line x1="{sx(xv):.1f}" y1="{y + 5}" x2="{sx(xv):.1f}" y2="{y + bh - 5}" stroke="{INK}" stroke-width="1.4"/>')
        b.append(f'<text x="{sx(hi) + 8:.1f}" y="{y + bh * 0.7:.1f}" font-size="12.5" fill="{INK}" font-weight="700">{typ:.2f}x</text>')
    return _svg(w, h, "\n".join(b), "Sampling speedup vs nutpie per model")


def fig_seconds(models):
    """Sampling time in seconds, nutpie and pytensor-mojo side by side, one pair of bars per model."""
    w, left, top, bh, gap = 660, 172, 40, 15, 20
    xmax = 1.8
    h = top + len(models) * (2 * bh + gap) + 34
    sx = lambda v: left + (w - left - 150) * v / xmax  # noqa: E731
    b = []
    for t in (0, 0.5, 1.0, 1.5):
        x = sx(t)
        b.append(f'<line x1="{x:.1f}" y1="{top - 8}" x2="{x:.1f}" y2="{h - 34}" stroke="{RULE}" stroke-width="1"/>')
        b.append(f'<text x="{x:.1f}" y="{h - 18}" font-size="12" fill="{INK}" text-anchor="middle">{t:g} s</text>')
    b.append(f'<rect x="{left}" y="10" width="11" height="11" fill="{DUSK}"/>'
             f'<text x="{left + 16}" y="20" font-size="12" fill="{INK}">nutpie</text>'
             f'<rect x="{left + 80}" y="10" width="11" height="11" fill="{CLAY}"/>'
             f'<text x="{left + 96}" y="20" font-size="12" fill="{INK}">pytensor-mojo</text>')
    for i, m in enumerate(models):
        y = top + i * (2 * bh + gap)
        ns, ms, sp = np.median(m["nut_s"]), np.median(m["mojo_s"]), np.median(m["speedups"])
        b.append(f'<text x="{left - 10}" y="{y + bh + 4:.1f}" font-size="12.5" fill="{INK}" text-anchor="end">{SHORT[m["key"]]}</text>')
        for j, (v, col) in enumerate(((ns, DUSK), (ms, CLAY))):
            yy = y + j * bh
            b.append(f'<rect x="{left}" y="{yy}" width="{max(sx(v) - left, 1.5):.1f}" height="{bh - 2}" fill="{col}"/>')
            b.append(f'<text x="{sx(v) + 6:.1f}" y="{yy + bh - 4.5:.1f}" font-size="11.5" fill="{INK}">{fmt_s(v)} s</text>')
        b.append(f'<text x="{w - 12}" y="{y + bh + 4:.1f}" font-size="13" fill="{INK}" font-weight="700" text-anchor="end">'
                 f'{(f"{sp:.1f}x faster" if sp >= 1 else f"{1 / sp:.1f}x slower")}</text>')
    return _svg(w, h, "\n".join(b), "Sampling time in seconds per model, nutpie and pytensor-mojo")


def speed_table(models):
    """The controlled benchmark as one plain table: seconds per sampler, then the ratio."""
    lines = ["| Model | Parameters | nutpie | pytensor-mojo | pytensor-mojo is |", "|---|---:|---:|---:|---:|"]
    for m in models:
        ns, ms, sp = np.median(m["nut_s"]), np.median(m["mojo_s"]), np.median(m["speedups"])
        verdict = f"**{sp:.1f}x faster**" if sp >= 1.05 else (f"{1 / sp:.1f}x slower" if sp <= 0.95 else "the same")
        lines.append(f"| {MODEL_LABELS[m['key']]} | {m['dim']} | {fmt_s(ns)} s | {fmt_s(ms)} s | {verdict} |")
    return "\n".join(lines) + "\n"


# The x86-64 server appears twice: nutpie's model function calls BLAS (MKL from conda-forge
# there), and by default MKL starts its own threads inside each chain (issue #90).
MACHINES = (("Apple M1 Pro (macOS, 10 cores)", None),
            ("Intel Xeon 8581C (Linux x86-64, 16 cores), BLAS on one thread", BENCH / "gcp" / "x86-blas1"),
            ("Intel Xeon 8581C, BLAS threads at their default", BENCH / "gcp" / "x86"),
            ("Arm Neoverse-V2 (Linux ARM64, 16 cores)", BENCH / "gcp" / "arm"))


def machines_table():
    """Seconds for nutpie -> pytensor-mojo and the ratio, per model and machine."""
    runs = [(label, {m["key"]: m for m in load_runs(base)}) for label, base in MACHINES]
    out = ["| Model | " + " | ".join(label for label, _ in runs) + " |", "|---|" + "---:|" * len(runs)]
    for key in [m["key"] for m in load_runs()]:
        cells = []
        for _, by in runs:
            m = by[key]
            ns, ms = np.median(m["nut_s"]), np.median(m["mojo_s"])
            sp = ns / ms  # ratio of the two medians shown in the cell
            verdict = (f"**{sp:.1f}x faster**" if sp >= 1.05 else
                       f"{1 / sp:.1f}x slower" if sp <= 0.95 else "about the same")
            sec = lambda v: f"{v:.2f}" if v >= 0.1 else f"{v:.3f}"  # noqa: E731
            cells.append(f"{sec(ns)} s &rarr; {sec(ms)} s<br>{verdict}")
        out.append(f"| {MODEL_LABELS[key]} | " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"


def simd_epyc():
    """Show the two sweeps separately. Check every timed kernel against its PyMC record."""
    base = BENCH / "simd_epyc_9v74"
    checks = json.loads((base / "pymc.json").read_text())
    labels = {"hlr": "Hierarchical", "poisson": "Poisson", "studentt": "Student-t"}
    configs = [(8, 1)] + [(w, u) for w in (4, 8, 16) for u in (2, 4)]
    keys = [(model, w, u) for model in labels for w, u in configs]
    passed = [(r["model"], r["width"], r["unroll"]) for r in checks["checks"]
              if r["match"] and r["n_finite"] == r["n_points"] == 20 and not r["n_nonfinite_grad"]]
    if sorted(passed) != sorted(keys) or len(checks["checks"]) != len(keys):
        raise ValueError("incomplete or failed SIMD reference checks")
    sweeps = []
    for name in ("first", "second"):
        doc = json.loads((base / f"{name}.json").read_text())
        times = {(r["model"], r["width"], r["unroll"]): r["us"] for r in doc["runs"]}
        if (doc["host"] != checks["host"] or doc["evals"] != 20_000 or len(doc["runs"]) != len(keys)
                or set(times) != set(keys)):
            raise ValueError(f"incompatible SIMD sweep: {name}")
        sweeps.append(times)
    lines = ["| Model | Lanes | Unroll | First sweep (µs) | Second sweep (µs) |",
             "|---|---:|---:|---:|---:|"]
    for key in keys:
        model, w, u = key
        cells = []
        for times in sweeps:
            us = times[key]
            if len(us) != 7 or not np.isfinite(us).all() or min(us) <= 0:
                raise ValueError(f"invalid SIMD timing: {key}")
            cells.append(f"{np.median(us):.2f} ({min(us):.2f}–{max(us):.2f})")
        lines.append(f"| {labels[model]} | {w} | {u} | {cells[0]} | {cells[1]} |")
    return "\n".join(lines) + "\n"


def gallery_speed():
    """Three-way sampling times from the gallery correctness run (one run per call, machine not idle)."""
    by = {}
    for line in (BENCH / "gallery_correctness.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r.get("type") == "call" and r.get("status") == "ok" and r.get("sample_s"):
            by.setdefault((r["notebook"], r["call"]), {})[r["backend"]] = r["sample_s"]
    full = [v for v in by.values() if {"pymc", "nutpie", "mojo"} <= set(v)]
    n = len(full)
    out = ["| Compared with | Median speedup | Faster on | About the same on | Slower on |", "|---|---:|---:|---:|---:|"]
    for other, label in (("pymc", "PyMC's own sampler"), ("nutpie", "nutpie")):
        r = np.array([v[other] / v["mojo"] for v in full])
        out.append(f"| {label} | **{np.median(r):.1f}x** | {int((r >= 1.25).sum())} of {n} | "
                   f"{int(((r >= 0.8) & (r < 1.25)).sum())} | {int((r < 0.8).sum())} |")
    return "\n".join(out) + "\n"


def fig_kernel(models):
    w, left, top, bh = 720, 190, 30, 12
    rows = len(models)
    h = top + rows * 38 + 56
    lo_e, hi_e = -2, 3  # 0.01 us .. 1000 us
    sx = lambda v: left + (w - left - 40) * (np.log10(v) - lo_e) / (hi_e - lo_e)  # noqa: E731
    b = []
    for e in range(lo_e, hi_e + 1):
        x = sx(10.0 ** e)
        b.append(f'<line x1="{x:.1f}" y1="{top - 6}" x2="{x:.1f}" y2="{h - 46}" stroke="{RULE}"/>')
        lab = {-2: "0.01", -1: "0.1", 0: "1", 1: "10", 2: "100", 3: "1000"}[e]
        b.append(f'<text x="{x:.1f}" y="{h - 30}" font-size="11" fill="{INK}" text-anchor="middle">{lab}</text>')
    for i, m in enumerate(models):
        y = top + i * 38
        b.append(f'<text x="{left - 10}" y="{y + 15}" font-size="11.5" fill="{INK}" text-anchor="end">{SHORT[m["key"]]}</text>')
        for j, (v, col, lab) in enumerate(((m["gen_kernel_us"], CLAY, "Mojo"), (m["numba_kernel_us"], DUSK, "numba"))):
            yy = y + j * (bh + 2)
            b.append(f'<rect x="{left}" y="{yy}" width="{sx(v) - left:.1f}" height="{bh}" fill="{col}"/>')
            b.append(f'<text x="{sx(v) + 6:.1f}" y="{yy + 10}" font-size="10" fill="{INK}">{v:.3g} us</text>')
    ly = h - 14
    b.append(f'<rect x="{left}" y="{ly - 9}" width="10" height="10" fill="{CLAY}"/><text x="{left + 14}" y="{ly}" font-size="10.5" fill="{INK}">generated Mojo (from Rust)</text>')
    b.append(f'<rect x="{left + 210}" y="{ly - 9}" width="10" height="10" fill="{DUSK}"/><text x="{left + 224}" y="{ly}" font-size="10.5" fill="{INK}">PyTensor numba graph (from Python)</text>')
    b.append(f'<text x="{w - 40}" y="16" font-size="10.5" fill="{INK}" text-anchor="end">us / evaluation, log scale</text>')
    return _svg(w, h, "\n".join(b), "logp and gradient time per evaluation")


def fig_arch():
    w, h = 720, 250
    boxes = [("PyMC model", "pm.Model"), ("PyTensor graph", "logp + grad,\nflat vector"),
             ("ndcodegen", "fuse, SIMD,\nC ABI"), ("model library", "mojo build,\n.dylib / .so"), ("mojo-nuts", "nuts-rs NUTS")]
    bw, bh, y = 118, 74, 60
    gapx = (w - 40 - len(boxes) * bw) / (len(boxes) - 1)
    b = []
    for i, (t, sub) in enumerate(boxes):
        x = 20 + i * (bw + gapx)
        stroke = CLAY if t == "ndcodegen" else INK
        b.append(f'<rect x="{x:.1f}" y="{y}" width="{bw}" height="{bh}" fill="{PAPER}" stroke="{stroke}" stroke-width="{1.8 if t == "ndcodegen" else 1.1}"/>')
        b.append(f'<text x="{x + bw / 2:.1f}" y="{y + 24}" font-size="12.5" fill="{INK}" text-anchor="middle" font-weight="700">{t}</text>')
        for k, line in enumerate(sub.split("\n")):
            b.append(f'<text x="{x + bw / 2:.1f}" y="{y + 44 + k * 14}" font-size="10.5" fill="{INK}" text-anchor="middle">{line}</text>')
        if i < len(boxes) - 1:
            x1, x2 = x + bw, x + bw + gapx
            b.append(f'<line x1="{x1:.1f}" y1="{y + bh / 2}" x2="{x2 - 6:.1f}" y2="{y + bh / 2}" stroke="{INK}" stroke-width="1.2"/>')
            b.append(f'<path d="M{x2 - 7:.1f},{y + bh / 2 - 4} L{x2:.1f},{y + bh / 2} L{x2 - 7:.1f},{y + bh / 2 + 4} Z" fill="{INK}"/>')
    # data path + draws path
    x3 = 20 + 2 * (bw + gapx)
    x5 = 20 + 4 * (bw + gapx)
    b.append(f'<path d="M{x3 + bw / 2:.1f},{y + bh} V{y + bh + 40} H{x5 + bw / 2:.1f} V{y + bh + 6}" fill="none" stroke="{DUSK}" stroke-width="1.2" stroke-dasharray="4 3"/>')
    b.append(f'<path d="M{x5 + bw / 2 - 4:.1f},{y + bh + 12} L{x5 + bw / 2:.1f},{y + bh + 4} L{x5 + bw / 2 + 4:.1f},{y + bh + 12} Z" fill="{DUSK}"/>')
    b.append(f'<text x="{(x3 + x5) / 2 + bw / 2:.1f}" y="{y + bh + 34}" font-size="10.5" fill="{DUSK}" text-anchor="middle">packed model data (X, y, indices) as float64 / int64</text>')
    b.append(f'<text x="20" y="30" font-size="10.5" fill="{INK}">Python, compile time</text>')
    b.append(f'<line x1="{20 + 3 * (bw + gapx) - gapx / 2:.1f}" y1="18" x2="{20 + 3 * (bw + gapx) - gapx / 2:.1f}" y2="{h - 20}" stroke="{RULE}" stroke-width="1"/>')
    b.append(f'<text x="{20 + 3 * (bw + gapx) - gapx / 2 + 8:.1f}" y="30" font-size="10.5" fill="{INK}">native, per gradient: no Python</text>')
    b.append(f'<text x="20" y="{h - 8}" font-size="10.5" fill="{INK}">int32 &lt;m&gt;_logp_grad(const double* data, const double* x, double* grad, double* logp)</text>')
    return _svg(w, h, "\n".join(b), "Architecture")


# ------------------------------------------------------------------ GPU math
GPU_MATH_RUNS = [("apple_m1pro_float32", "Apple M1 Pro, 32-bit"), ("nvidia_l4_float32", "NVIDIA L4, 32-bit"),
                 ("nvidia_l4_float64", "NVIDIA L4, 64-bit")]


def gpu_math_table():
    """One row per function: largest relative error against SciPy of std.math and of the device
    function, on each GPU and precision surveyed by gpu/math_survey.py."""
    runs, names = [], []
    for stem, _ in GPU_MATH_RUNS:
        cells = {}
        for r in json.loads((BENCH / "gpu-math" / f"{stem}.json").read_text()):
            if r["source"] in ("std", "device"):
                cells[(r["function"], r["source"])] = r
                if r["function"] not in names:
                    names.append(r["function"])
        runs.append(cells)

    def cell(r):
        if r is None:
            return "none"
        if r["status"] == "no":
            return "**does not compile**"
        e = r["max_rel_err"]
        txt = "exact" if e == 0 else f"{e:.0e}".replace("e-0", "e-")
        return txt if r["status"] == "ok" else f"**{txt}**"

    head = "| Function | " + " | ".join(f"{label}: std | device" for _, label in GPU_MATH_RUNS) + " |"
    rows = [head, "|---|" + "---:|" * (2 * len(GPU_MATH_RUNS))]
    for n in names:
        rows.append(f"| `{n}` | " + " | ".join(f"{cell(c.get((n, 'std')))} | {cell(c.get((n, 'device')))}"
                                               for c in runs) + " |")
    note = ("\nLargest relative error against SciPy in 64-bit over a grid of arguments (absolute error where "
            "the true value is near zero). Bold: wrong beyond rounding (above 2e-4 in 32-bit, 1e-9 in 64-bit) "
            "or does not compile. \"none\": `std.math` has no such function.\n")
    return "\n".join(rows) + "\n" + note


# ------------------------------------------------------------------ GPU, five benchmark models
# Records of gpu/generated_check.py --match / --sweep / --compare (gpu/l4_run.py runs all three),
# per machine. A machine whose directory is missing is left out of every table.
GPU5_RUNS = [("gpu-m1pro/issue56", "Apple M1 Pro"), ("gcp/gpu-l4/issue56", "NVIDIA L4")]
GPU5_LABELS = {"hlr": "Hierarchical linear regression", "poisson_glm": "Poisson GLM",
               "robust_studentt": "Robust Student-t regression", "beta_binomial": "Beta-Binomial",
               "eight_schools": "Eight schools"}
BITS = {"float32": "32-bit", "float64": "64-bit"}


def _gpu5_records(kind):
    """(machine label, records) for each machine that has ``<kind>.jsonl``; the last record per
    key wins."""
    out = []
    for d, label in GPU5_RUNS:
        p = BENCH / d / f"{kind}.jsonl"
        if p.exists():
            recs = {}
            for line in p.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    recs[r["key"]] = r
            out.append((label, list(recs.values())))
    return out


def _rows_txt(n):
    return f"{n:,}"


def _us(x):
    return f"{x / 1000:.2f} ms" if x >= 1000 else f"{x:.0f} µs"


LARGE_MATCH_N = 100_000  # match records at this size or more go to gpu_match_large.md


def _match_records():
    """(machine label, match records): ``--match`` records, plus a record derived from each pair
    of ``--compare`` GPU and CPU runs that carry posterior summaries (same checks)."""
    sys.path[:0] = [p for p in (str(ROOT / "gpu"), str(BENCH)) if p not in sys.path]
    from generated_check import match_from_compare
    by = {label: list(recs) for label, recs in _gpu5_records("match")}
    for label, recs in _gpu5_records("compare"):
        cpu = {(r["model"], r["n"], r["chains"], r["tune"], r["draws"]): r for r in recs if r["impl"] == "cpu"}
        for r in recs:
            c = cpu.get((r["model"], r["n"], r["chains"], r["tune"], r["draws"]))
            if r["impl"] == "gpu" and "sampling_s" in r and c is not None:
                m = match_from_compare(r, c)
                if m is not None:
                    by.setdefault(label, []).append(m)
    return [(label, by[label]) for _, label in GPU5_RUNS if label in by]


def gpu5_match_tables():
    head = ("| Model | GPU | Path | Size | Chains x (warmup + draws) | Largest \\|z\\| (limit) | Largest mean difference "
            "| Largest sd difference | R-hat, GPU / CPU | Smallest ESS, GPU / CPU | Divergences, GPU / CPU "
            "| Seconds, GPU / CPU | Agree |")
    sep = "|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|"
    tables = {"gpu_match.md": [head, sep], "gpu_match_large.md": [head, sep]}
    timing = set()
    for label, recs in _match_records():
        for r in sorted(recs, key=lambda r: (list(GPU5_LABELS).index(r["model"]), r["dtype"], r["gpu"]["draws"])):
            g, c = r["gpu"], r["cpu"]
            path = "large data" if r["path"] == "large-data" else "many chains"
            run = lambda x: f"{x['chains']:,} x ({x['tune']:,} + {x['draws']:,})"  # noqa: E731
            how = run(c) if run(g) == run(c) else f"GPU {run(g)}, CPU {run(c)}"
            name = "gpu_match_large.md" if r["n"] >= LARGE_MATCH_N else "gpu_match.md"
            if r.get("source") == "compare":
                how += ", timing run"
                timing.add(name)
            # many-chain: warmup and draws are timed apart; NUTS times both together
            g_s = g["sampling_s"] + g.get("warmup_s", 0.0)
            t = tables[name]
            t.append(f"| {GPU5_LABELS[r['model']]} | {label}, {BITS[r['dtype']]} | {path} | {_rows_txt(r['n'])} "
                     f"| {how} | {r['max_abs_z']:.1f} ({r['z_limit']:.1f}) | {r['max_mean_diff_sd']:.3f} sd "
                     f"| {100 * r['max_sd_rel_diff']:.1f}% | {g['max_rhat']:.3f} / {c['max_rhat']:.3f} "
                     f"| {g['min_ess_bulk']:,.0f} / {c['min_ess_bulk']:,.0f} "
                     f"| {'' if g.get('divergences') is None else g['divergences']} / {c['divergences']} "
                     f"| {_sec(g_s)} / {_sec(c['sampling_s'])} "
                     f"| {'yes' if r['passed'] else '**no**'} |")
    def note(k):
        return ("\nSize: rows, or groups for the Beta-Binomial. z is the difference of the two posterior means "
                "divided by their combined Monte Carlo standard error, per coordinate; the limit is the Bonferroni "
                "bound for 1 false alarm in 10,000 checks over all coordinates. The mean difference is in CPU "
                "posterior standard deviations. \"Agree\": every |z| under the limit and every sd within 20%. "
                "Many-chain divergences (`n_divergent`): transitions that left the support or had an energy "
                "error that was not finite or above 1,000. Seconds: sampling time with warmup, without "
                "compilation; for many chains the two runs have different numbers of draws."
                + (" \"Timing run\": the GPU and CPU runs of the sampling-time comparison against nutpie, "
                   "checked from their posterior summaries." if k in timing else "") + "\n")
    return {k: ("\n".join(v) + "\n" + note(k) if len(v) > 2 else "") for k, v in tables.items()}


def _crossover_txt(c):
    if c is None:
        return ""
    if "below" in c:
        return f"below {_rows_txt(c['below'])}"
    if "above" in c:
        return f"not up to {_rows_txt(c['above'])}"
    return f"about {_rows_txt(c['n'])}"


def gpu5_crossover_tables():
    """gpu_crossover.md: per model, the row count from which the GPU evaluates faster, per
    machine and precision; gpu_sweep.md: the times it comes from."""
    sys.path[:0] = [p for p in (str(ROOT / "gpu"),) if p not in sys.path]
    from generated_check import crossover
    cols = []
    for label, recs in _gpu5_records("sweep"):
        for dt in ("float32", "float64"):
            by = {}
            for r in recs:
                if r["dtype"] == dt and "gpu_us_min" in r:
                    by.setdefault(r["model"], []).append(r)
            if by:
                cols.append((f"{label}, {BITS[dt]}", by))
    if not cols:
        return {"gpu_crossover.md": "", "gpu_sweep.md": ""}
    models = [m for m in GPU5_LABELS if any(m in by for _, by in cols)]
    head = "| Model | " + " | ".join(f"{c}: vs 1 CPU thread | vs 4 CPU threads" for c, _ in cols) + " |"
    rows = [head, "|---|" + "---:|" * (2 * len(cols))]
    for m in models:
        cells = []
        for _, by in cols:
            rs = by.get(m, [])
            cells += [_crossover_txt(crossover(rs, "cpu1")) if rs else "", _crossover_txt(crossover(rs, "cpu4")) if rs else ""]
        rows.append(f"| {GPU5_LABELS[m]} | " + " | ".join(cells) + " |")
    sizes = sorted({r["n"] for _, by in cols for rs in by.values() for r in rs})
    note = (f"\nRows (groups for the Beta-Binomial) from which one log-probability-and-gradient evaluation is "
            f"faster on the GPU than on the CPU and stays faster, interpolated between the measured sizes "
            f"({_rows_txt(sizes[0])} to {_rows_txt(sizes[-1])}). Time per evaluation is the fastest of "
            f"{max(r['repeats'] for _, by in cols for rs in by.values() for r in rs)} repeats, copies to and from "
            f"the GPU included. \"4 CPU threads\" is the time per evaluation with four threads evaluating at once, "
            f"which is what four NUTS chains get; the four chains share the one GPU.\n")
    detail = []
    for c, by in cols:
        detail += [f"**{c}.** Time per evaluation.", "",
                   "| Model | Rows | GPU | 1 CPU thread | 4 CPU threads, per evaluation |", "|---|---:|---:|---:|---:|"]
        for m in models:
            for r in sorted(by.get(m, []), key=lambda r: r["n"]):
                detail.append(f"| {GPU5_LABELS[m]} | {_rows_txt(r['n'])} | {_us(r['gpu_us_min'])} | "
                              f"{_us(r['cpu1_us_min'])} | {_us(r['cpu4_us_min'])} |")
        loads = [r["machine"]["load_1min"] for rs in by.values() for r in rs if r.get("machine")]
        notes = sorted({r["machine"]["note"] for rs in by.values() for r in rs if r.get("machine", {}).get("note")})
        detail += ["", f"CPU: {next(r['machine']['cpu'] for rs in by.values() for r in rs)}. "
                   f"Load average during the run: {min(loads):.1f} to {max(loads):.1f}."
                   + (" " + " ".join(n.rstrip('.') + "." for n in notes) if notes else ""), ""]
    return {"gpu_crossover.md": "\n".join(rows) + "\n" + note, "gpu_sweep.md": "\n".join(detail)}


def _sec(x):
    return f"{x:,.0f}" if x >= 100 else f"{x:.1f}" if x >= 10 else f"{x:.2f}"


def gpu5_compare_table():
    """Sampling time at the same size on one machine: nutpie (both BLAS settings), pytensor-mojo
    on the CPU, and the GPU. Columns with no record are left out."""
    secs = []
    for label, recs in _gpu5_records("compare"):
        cols = [("nutpie", "1", "nutpie, 1 BLAS thread"), ("nutpie", "default", "nutpie, BLAS default"),
                ("cpu", None, "pytensor-mojo, CPU"), ("gpu", "float32", "pytensor-mojo, GPU 32-bit"),
                ("gpu", "float64", "pytensor-mojo, GPU 64-bit")]
        cell = {}
        for r in recs:
            if r["impl"] == "skipped" or "sampling_s" not in r:
                continue
            opt = r.get("blas_threads") if r["impl"] == "nutpie" else (r.get("dtype") if r["impl"] == "gpu" else None)
            cell[(r["model"], r["n"], r["chains"], r["tune"], r["draws"], r["impl"], opt)] = r
        runs = sorted({k[:5] for k in cell}, key=lambda k: (list(GPU5_LABELS).index(k[0]), k[1]))
        if not runs:
            continue
        cols = [c for c in cols if any(k[5:] == c[:2] for k in cell)]
        out = [f"**{label}.** Sampling time in seconds (smallest bulk ESS in brackets).", "",
               "| Model | Rows | Chains x (warmup + draws) | " + " | ".join(c[2] for c in cols) + " |",
               "|---|---:|---|" + "---:|" * len(cols)]
        for run in runs:
            vals = []
            for impl, opt, _ in cols:
                r = cell.get((*run, impl, opt))
                vals.append(f"{_sec(r['sampling_s'])} ({r['min_ess_bulk']:,.0f})" if r else "")
            out.append(f"| {GPU5_LABELS[run[0]]} | {_rows_txt(run[1])} | {run[2]} x ({run[3]:,} + {run[4]:,}) | "
                       + " | ".join(vals) + " |")
        skipped = sorted({(r["model"], r["reason"]) for r in recs if r["impl"] == "skipped"})
        ms = [r["machine"] for r in recs if r.get("machine")]
        notes = sorted({m["note"] for m in ms if m.get("note")})
        out += ["", f"CPU: {ms[0]['cpu']}, {ms[0]['cpus']} threads; the CPU runs use one thread per chain. "
                    f"Load average during the run: {min(m['load_1min'] for m in ms):.1f} to "
                    f"{max(m['load_1min'] for m in ms):.1f}."
                + (" " + " ".join(n.rstrip('.') + "." for n in notes) if notes else "")
                + "".join(f" {GPU5_LABELS[m]} not run: {why}." for m, why in skipped), ""]
        secs.append("\n".join(out))
    return "\n".join(secs)


# ------------------------------------------------------------------ main
def launch_tables():
    """End-to-end (compile included) and large-model benchmarks: the laptop's results from
    bench/launch/ and the Linux x86-64 server's from bench/gcp/launch-x86/."""
    sys.path[:0] = [p for p in (str(ROOT), str(BENCH)) if p not in sys.path]
    import launch_bench as lb
    from baselines import run as baseline
    out = {"baselines_pilot.md": baseline.table(baseline.load(BENCH / "baselines" / "m1_pilot.jsonl")) + "\n"}
    for suffix, base in (("", BENCH / "launch"), ("_x86", BENCH / "gcp" / "launch-x86")):
        e2e, large = lb.load(base / "end_to_end.jsonl"), lb.load(base / "large.jsonl")
        out[f"launch_end_to_end{suffix}.md"] = lb.end_to_end_table(e2e) + "\n"
        out[f"launch_large{suffix}.md"] = lb.large_table(large, gaps=lb.gaps(large, base / "summaries")) + "\n"
    out["launch_single.md"] = lb.single_table(lb.load(BENCH / "launch" / "single_small_m1_pilot.jsonl")) + "\n"
    return out


def build():
    models = load_runs()
    return {
        "results_home.md": results_home(models),
        "bench_spec.md": bench_spec(models),
        "accuracy_spec.md": accuracy_spec(),
        "accuracy7_spec.md": accuracy7_spec(),
        "kernels7_spec.md": kernels7_spec(),
        "accuracy10_spec.md": accuracy10_spec(),
        "kernels10_spec.md": kernels10_spec(),
        "accuracy_sf_spec.md": accuracy_sf_spec(),
        "accuracy_inc_spec.md": accuracy_inc_spec(),
        "accuracy_bjk_spec.md": accuracy_bjk_spec(),
        "accuracy_oh_spec.md": accuracy_oh_spec(),
        "supported_ops.md": supported_ops(),
        "distributions.md": distributions(),
        **posteriordb_tables(),
        **launch_tables(),
        "fig-speedup.svg": fig_speedup(models),
        "fig-seconds.svg": fig_seconds(models),
        "speed_table.md": speed_table(models),
        "gallery_speed.md": gallery_speed(),
        "machines_table.md": machines_table(),
        "simd_epyc.md": simd_epyc(),
        "gpu_math_table.md": gpu_math_table(),
        **gpu5_match_tables(),
        **gpu5_crossover_tables(),
        "gpu_nutpie.md": gpu5_compare_table(),
        "fig-kernel.svg": fig_kernel(models),
        "fig-arch.svg": fig_arch(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="fail if committed assets differ")
    a = ap.parse_args()
    files = build()
    stale = []
    for name, text in files.items():
        p = OUT / name
        if a.check:
            if not p.exists() or p.read_text() != text:
                stale.append(name)
        else:
            OUT.mkdir(parents=True, exist_ok=True)
            p.write_text(text)
    if a.check and stale:
        raise SystemExit(f"stale generated docs (run `pixi run docs-assets`): {stale}")
    print("ok" if a.check else f"wrote {len(files)} files to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
