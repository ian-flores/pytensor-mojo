"""IfElse (lazy conditional) in generated Mojo code vs the C backend, and in a PyMC model."""
import pathlib
import sys

import numpy as np
import pymc as pm
import pytensor
import pytensor.tensor as pt
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pymc.blocking import DictToArrayBijection, RaveledVars  # noqa: E402

from pytensor_mojo.ndcodegen import missing_ops  # noqa: E402
from pytensor_mojo.ndcodegen_ifelse import IfElse, regions  # noqa: E402
from pytensor_mojo.ndlinker import MOJO_ND, CapiModel, compile_model_capi  # noqa: E402

try:
    from pytensor.conditional.op import ifelse
except ImportError:  # PyTensor 2
    from pytensor.ifelse import ifelse

rng = np.random.default_rng(27)
f64 = np.float64


def same_as_c(ins, outs, cases):
    f = pytensor.function(ins, outs, mode=MOJO_ND)
    g = pytensor.function(ins, outs)
    for vals in cases:
        for a, b in zip(f(*vals), g(*vals)):
            np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-13)
    return f


def _src(f):
    return f.vm.jit_fn.mojo_source


def _if_blocks(src):
    """(then lines, else lines, lines outside every ifelse) of the generated kernel."""
    lines = src.split("def _run_")[1].split("@export")[0].splitlines()
    inside, outside = {"then": [], "else": []}, []
    k = 0
    while k < len(lines):
        ln = lines[k]
        if ln.lstrip().startswith("if Bool(") and k > 0 and any("# ifelse" in p for p in lines[max(0, k - 8):k]):
            ind = len(ln) - len(ln.lstrip())
            which = "then"
            k += 1
            while k < len(lines) and (len(lines[k]) - len(lines[k].lstrip()) > ind
                                      or lines[k].strip() == "else:"):
                if lines[k].strip() == "else:" and len(lines[k]) - len(lines[k].lstrip()) == ind:
                    which = "else"
                else:
                    inside[which].append(lines[k])
                k += 1
            continue
        outside.append(ln)
        k += 1
    return inside["then"], inside["else"], outside


def test_scalar_branches_value_and_grad():
    x = pt.dvector("x", shape=(37,))
    a = pt.dscalar("a")
    y = ifelse(a > 0, pt.exp(x).sum(), (x ** 2).sum())
    xv = rng.normal(size=37)
    same_as_c([x, a], [y, pytensor.grad(y, x)], [(xv, 1.0), (xv, -1.0)])


def test_multiple_tensor_outputs_value_and_grad():
    """Two vector outputs and a matrix output; the else-branch matrix is built differently."""
    x = pt.dvector("x", shape=(19,))
    M = pt.dmatrix("M", shape=(3, 4))
    c = pt.dscalar("c")
    u, v, W = ifelse(c > 0.5,
                     [pt.log1p(x ** 2), x * c, pt.exp(M)],
                     [pt.sin(x), x[::-1] * 2.0, M.T.T * M])
    cost = (u * v).sum() + W.sum() * c
    ins = [x, M, c]
    outs = [u, v, W, cost, *pytensor.grad(cost, ins)]
    xv, Mv = rng.normal(size=19), rng.normal(size=(3, 4))
    same_as_c(ins, outs, [(xv, Mv, 0.9), (xv, Mv, 0.1)])


def test_runtime_shape_outputs():
    x = pt.dvector("x")
    c = pt.dscalar("c")       # float64 condition: nonzero is true
    y = ifelse(c, pt.exp(x), x * 3.0)
    for n in (5, 17):
        xv = rng.normal(size=n)
        same_as_c([x, c], [y, y.sum()], [(xv, 2.5), (xv, 0.0)])


def test_nested_and_shared_work():
    """Nested conditionals; ``s`` is used by both branches so it is computed before the if."""
    x = pt.dvector("x", shape=(16,))
    a, b = pt.dscalars("a", "b")
    s = (x * a).sum()
    inner = ifelse(b > 0, s + pt.log(pt.exp(x).sum()), s * 2.0)
    y = ifelse(a > 0, inner, s - (x ** 3).sum())
    ins = [x, a, b]
    xv = rng.normal(size=16)
    same_as_c(ins, [y, *pytensor.grad(y, ins)],
              [(xv, av, bv) for av in (0.7, -0.7) for bv in (0.3, -0.3)])


def test_bool_and_scalar_outputs_feed_later_ops():
    x = pt.dvector("x", shape=(9,))
    a = pt.dscalar("a")
    flag, val = ifelse(a > 0, [pt.all(x > -10), x.max()], [pt.any(x > 10), x.min()])
    y = pt.switch(flag, val * 2.0, val - 1.0)
    xv = rng.normal(size=9)
    same_as_c([x, a], [y], [(xv, 1.0), (xv, -1.0)])


def test_untaken_branch_is_not_evaluated():
    """A failing check in the untaken branch must not fire (eager evaluation would return
    status 1); the C backend's lazy VM agrees."""
    from pytensor.raise_op import Assert
    x = pt.dvector("x", shape=(8,))
    a = pt.dscalar("a")
    checked = Assert("x must be positive")(pt.log(x).sum(), pt.all(x > 0))
    y = ifelse(a > 0, checked, (x ** 2).sum())
    f = pytensor.function([x, a], y, mode=MOJO_ND)
    xneg = -np.abs(rng.normal(size=8)) - 0.1
    np.testing.assert_allclose(f(xneg, -1.0), (xneg ** 2).sum(), rtol=1e-12)
    with pytest.raises(ValueError, match="status 1"):
        f(xneg, 1.0)
    xpos = -xneg
    np.testing.assert_allclose(f(xpos, 1.0), np.log(xpos).sum(), rtol=1e-12)


def test_branch_only_work_is_emitted_inside_the_if():
    """Branch-exclusive loops (and their fused sums) sit inside the if/else, shared work before.

    ``exp(x)`` is used by both outputs, ``log(x)`` only by the then-branch and ``x ** 3`` only by
    the else-branch. Without the branch fences PyTensor's fusion would put all three into one
    eager Composite loop, and the planner would fuse branch sums into the shared loop.
    """
    x = pt.dvector("x", shape=(40,))
    a = pt.dscalar("a")
    e = pt.exp(x)
    y = ifelse(a > 0, pt.log(x).sum() + e.sum(), (x ** 3).sum() - e.sum())
    xv = np.abs(rng.normal(size=40)) + 0.1
    f = same_as_c([x, a], [y, e], [(xv, 1.0), (xv, -1.0)])
    then, els, outside = _if_blocks(_src(f))
    assert any("slog[" in ln for ln in then), "\n".join(then)
    assert not any("slog[" in ln for ln in els + outside)
    # x ** 3 is evaluated only in the else block, as a loop with its sum fused in; outside
    # there is one loop (exp, SIMD body + scalar tail)
    assert any(ln.strip().startswith("acc") and "+=" in ln for ln in els), "\n".join(els)
    assert sum(ln.strip().startswith("while ") for ln in outside) == 2, "\n".join(outside)
    assert any("sexp[" in ln for ln in outside)
    assert not any("sexp[" in ln for ln in then + els)


def test_regions_shared_vs_exclusive():
    from pytensor.graph.fg import FunctionGraph
    x = pt.dvector("x")
    a = pt.dscalar("a")
    sh = pt.exp(x)
    t = pt.log(x)
    y = ifelse(a > 0, (sh + t).sum(), sh.sum())
    fg = FunctionGraph([x, a], [y], clone=False)
    reg = regions(fg)
    ie = y.owner
    assert reg[ie] == ()
    assert reg[sh.owner] == ()
    assert reg[t.owner] == ((ie, 0),)


def test_ifelse_in_scan_body_value_and_grad():
    """A regime-switching recurrence: the step's branch depends on the sign of the state."""
    e = pt.dvector("e", shape=(30,))
    rho = pt.dscalar("rho")

    def step(et, h, rho):
        return ifelse(h > 0, rho * h + et, pt.tanh(h) * 0.5 + et ** 2 * rho)

    hs, _ = pytensor.scan(step, sequences=[e], outputs_info=[pt.constant(f64(0.1))], non_sequences=[rho])
    cost = (hs ** 2).sum()
    ev = rng.normal(size=30)
    f = same_as_c([e, rho], [hs, cost, *pytensor.grad(cost, [e, rho])], [(ev, 0.6), (ev, -0.4)])
    assert "if Bool(" in _src(f)


def test_ifelse_in_scan_body_with_vector_state():
    e = pt.dmatrix("e", shape=(12, 3))
    s0 = pt.dvector("s0", shape=(3,))

    def step(et, s):
        return ifelse(s.sum() > 0, s * 0.9 + et, pt.exp(-s) + et)

    ss, _ = pytensor.scan(step, sequences=[e], outputs_info=[s0])
    cost = (ss[-1] ** 2).sum()
    same_as_c([e, s0], [ss, cost, *pytensor.grad(cost, [e, s0])],
              [(rng.normal(size=(12, 3)), rng.normal(size=3)) for _ in range(2)])


def test_missing_ops_accepts_ifelse_and_reports_int_outputs():
    from pytensor.compile.mode import Mode

    from pytensor_mojo.ndlinker import QUERY
    x = pt.dvector("x")
    a = pt.dscalar("a")
    k = pt.lscalar("k")
    for y, expect in ((ifelse(a > 0, x.sum(), x.prod()), []),
                      (ifelse(a > 0, k, k * 2), ["IfElse[int64 output]"])):
        f = pytensor.function([x, a, k], y, mode=Mode("py", QUERY), on_unused_input="ignore")
        assert any(isinstance(n.op, IfElse) for n in f.maker.fgraph.apply_nodes)
        t, s = missing_ops(f.maker.fgraph)
        assert t == expect and s == [], (t, s)


# ------------------------------------------------------------------ PyMC model
def regime_model(N=40):
    """Observations follow a Normal when ``mu > 0`` and a StudentT otherwise; the observation
    scale vector is chosen by a tensor-valued ifelse on ``tau``."""
    y = rng.normal(loc=0.3, size=N)
    w = np.linspace(0.5, 1.5, N)
    with pm.Model() as m:
        mu = pm.Normal("mu", f64(0), f64(1))
        s = pm.HalfNormal("s", f64(1))
        tau = pm.Normal("tau", f64(0), f64(1))
        scale = ifelse(tau > 0, s * w, s * pt.ones(N) + tau ** 2)
        lp = ifelse(mu > 0,
                    pm.logp(pm.Normal.dist(mu, scale), y).sum(),
                    pm.logp(pm.StudentT.dist(nu=f64(4), mu=mu, sigma=scale), y).sum())
        pm.Potential("lik", lp)
    return m


def test_regime_model_matches_pymc():
    model = regime_model()
    sym = "ifelse_regime"
    so, data, dim, info = compile_model_capi(model, sym)
    assert "if Bool(" in info["source"]
    cm = CapiModel(so, sym, data)
    lpf, dlf = model.compile_logp(), model.compile_dlogp()
    ip = model.initial_point()
    pinfo = DictToArrayBijection.map({v.name: ip[v.name] for v in model.value_vars}).point_map_info
    r = np.random.default_rng(4)
    signs = set()
    for s in np.repeat([0.1, 0.5, 1.0, 2.0], 6):  # 24 points
        x = r.normal(scale=s, size=dim)
        p = DictToArrayBijection.rmap(RaveledVars(x, pinfo))
        signs.add((p["mu"] > 0, p["tau"] > 0))
        rc, lp, g = cm(x)
        lp_ref, g_ref = lpf(p), dlf(p)
        assert rc == 0
        np.testing.assert_allclose(lp, lp_ref, rtol=1e-10)
        np.testing.assert_allclose(g, g_ref, rtol=1e-10, atol=1e-9 * max(1.0, np.max(np.abs(g_ref))))
    assert len(signs) == 4, signs     # every branch combination was exercised


def test_planner_keeps_branch_sum_out_of_shared_loop():
    """``exp(x)`` is a graph output (computed eagerly); its sum is needed only by the then-branch.
    The fusion planner would otherwise accumulate that sum inside the eager exp loop."""
    x = pt.dvector("x", shape=(24,))
    a = pt.dscalar("a")
    e = pt.exp(x)
    y = ifelse(a > 0, e.sum(), x[0] * 2.0)
    f = same_as_c([x, a], [y, e], [(rng.normal(size=24), 1.0), (rng.normal(size=24), -1.0)])
    then, _els, outside = _if_blocks(_src(f))
    assert not any(ln.strip().startswith("acc") for ln in outside), "\n".join(outside)
    assert any("+=" in ln for ln in then), "\n".join(then)
