"""Owen's T and the Gauss hypergeometric function 2F1 (issue #21).

* accuracy subsets of bench/owens_hyp_accuracy.py against the Decimal references in
  bench/hiprec_ref.py, including the compensated direct and Pfaff series for 2F1 (#84);
* points where Cephes / SciPy lose digits (#84), and d 2F1 / dz for z < -1;
* agreement with scipy.special on wide random arguments, including where SciPy returns inf
  (z > 1, poles in c) or NaN, and special values;
* gradients: Owen's T has closed-form partials; d 2F1 / da, db, dc come from PyTensor's
  Grad2F1Loop (a ScalarLoop). Both must match the Python backend;
* two models through the C ABI against PyMC: a right-censored skew-normal whose survival
  term uses owens_t, and a censored Student-t whose CDF is written with hyp2f1 (checked
  against PyMC's own pm.Censored(StudentT), which uses betainc).
"""
import pathlib
import sys

import numpy as np
import pymc as pm
import pytensor
import pytensor.tensor as pt
import pytest
import scipy.special as sp
from pytensor.compile.mode import Mode

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "bench")]
import owens_hyp_accuracy as acc  # noqa: E402
from pymc.blocking import DictToArrayBijection, RaveledVars  # noqa: E402

from pytensor_mojo.ndcodegen import missing_ops  # noqa: E402
from pytensor_mojo.ndlinker import MOJO_ND, CapiModel, compile_model_capi  # noqa: E402

PY = Mode(linker="py", optimizer="fast_compile")

# max relative error per point set (keys: start of the set label)
REL = {
    "owens_t": {"h in (-5, 5), a in (-1, 1)": 1e-12, "h in (-5, 5), |a|": 1e-13, "tails": 1e-12,
                "small h": 1e-15},
    # z in (-50, -1) includes the wide parameters and near-integer differences (#84).
    "hyp2f1": {"|z| < 0.5": 5e-13, "z in (0.5, 0.9)": 3e-13, "z in (0.9, 0.99), a, b": 3e-13,
               "z in (0.9, 0.99), integer": 3e-13, "z in (-1, -0.5)": 3e-13,
               "z in (-50, -1), a, b": 1e-13, "polynomials": 1e-12,
               "negative non-integer c": 3e-13,
               "z in (-50, -1), b - a": 1e-13, "z in (-1000, -50)": 2e-12,
               "wide: a, b, c in (-12, 12), z in (-50": 1e-13,
               "wide: a, b in (-12, 12), c in (-12, 0)": 3e-13,
               "wide: a, b in (-12, 12), c in (0, 12)": 3e-13},
}

# Largest error in units of cond * eps (cond: condition number of 2F1 at the point, see
# bench/hiprec_ref.hyp2f1_cond) among the points above 1e-13.
COND_EPS = {"z in (-1000, -50)": 300, "wide: a, b in (-12, 12)": 300}


@pytest.mark.parametrize("name", list(REL))
def test_accuracy_subset(name):
    rows = acc.measure(name, 1500, workers=4, cond=("",))
    for r in rows:
        lim = next(v for k, v in REL[name].items() if r["set"].startswith(k))
        assert r["max_rel"] <= lim, r
        assert r["max_rel"] <= max(3 * r["scipy_max_rel"], 1e-13), r
        lim = next((v for k, v in COND_EPS.items() if r["set"].startswith(k)), None)
        if lim is not None:
            assert r["max_rel_per_cond_eps"] <= lim, r


# (a, b, c, z, limit). Include the old maxima, a near-zero and two cases
# where SciPy reports inf at a regular point (c - b within 1e-15 of -1).
_HYP_POINTS = [
    (4.092766636370227, 1.0942014454431581, 8.95765620860131, -2.115403799942854, 1e-14),
    (-1.0581647371853165, -4.338146107650066, 8.950009664118227, -21.096515831687583, 1e-13),
    (-4.7330938846870545, -6.7330938846870545, 9.905218166454125, -19.83896967235247, 1e-13),
    (-4.5909446915596845, -4.590944693841459, 8.112429882463358, -12.37009352993278, 1e-13),
    (10.960290706955853, 11.398144322619764, -9.982222604360459, -0.004973808131697233, 1e-14),
    (9.117454818095325, -6.336939671748178, -11.226972032128973, -0.7394768502809332, 1e-13),
    (-11.225819202380038, 11.628720601553415, 4.457107341299782, 0.9867135050770353, 1e-13),
    (-8.700884464470581, -9.260226523317726, -9.549209045287423, 0.7305516664468752, 1e-13),
    (4.885576163186869, 4.198150712325753, 2.9905236926111227, -45.83917955316512, 1e-13),
    (4.808924731218738, 8.346724457862624, 7.346724457862623, -10.42605248811671, 1e-13),
    (2.699114420276736, 8.552175055095706, 7.552175055095707, -39.2093388334429, 1e-13),
    # Slow convergence near 1 and d within 2e-9 of an integer.
    (-1.829434117029363, 6.998738519560512, 7.169304403951492, 0.9992302374551283, 1e-13),
    (-7.164330373296502, 2.611948247112252, -4.5523821261748445, 0.9988347874930034, 1e-13),
]


def test_hyp2f1_points_fixed_in_84():
    import hiprec_ref as hp
    a, b, c, z, lim = (np.array(col) for col in zip(*_HYP_POINTS))
    got = _hyp()(a, b, c, z)
    ref = np.array([float(hp.hyp2f1_D(*p[:4])) for p in _HYP_POINTS])
    rel = np.abs(got - ref) / np.abs(ref)
    assert np.all(rel <= lim), rel


def test_hyp2f1_near_integer_d():
    """Near 1, the two terms in 15.3.6 can cancel for d = c - a - b close to an integer."""
    import hiprec_ref as hp
    points = [(a, b, a + b + d + offset, z)
              for a, b, d in [(-11.25, 11.625, 4), (10.25, -9.75, -4), (-8.75, -9.5, 8)]
              for offset in (0, -1e-10, 1e-10) for z in (0.95, 0.99)]
    ref = np.array([float(hp.hyp2f1_D(*p)) for p in points])
    a, b, c, z = np.array(points).T
    f = _hyp()
    np.testing.assert_allclose(f(a, b, c, z), ref, rtol=1e-13, atol=0)
    np.testing.assert_allclose(f(b, a, c, z), ref, rtol=1e-13, atol=0)


def test_hyp2f1_dz_below_minus_one():
    """d2F1/dz = (a b / c) 2F1(a + 1, b + 1; c + 1; z) at z in (-50, -1) against the Decimal
    reference. Before #84 the error was up to 2.2e-12 on these points."""
    import hiprec_ref as hp
    A, B, C, Z = pt.dvectors("a", "b", "c", "z")
    g = np.random.default_rng(84)
    n = 200
    a, b, c = g.uniform(-5, 5, n), g.uniform(-5, 5, n), g.uniform(0.5, 10, n)
    z = -np.exp(g.uniform(0, np.log(50), n))
    dz = pytensor.function([A, B, C, Z], pytensor.grad(pt.sum(pt.hyp2f1(A, B, C, Z)), Z), mode=MOJO_ND)(a, b, c, z)
    ref = np.array([float(hp.hyp2f1_D(*q)) for q in zip(a + 1, b + 1, c + 1, z)]) * a * b / c
    rel = np.abs(dz - ref) / np.abs(ref)
    assert rel.max() < 3e-13, rel.max()


def _owens():
    h, a = pt.dvectors("h", "a")
    return pytensor.function([h, a], pt.owens_t(h, a), mode=MOJO_ND)


def _hyp():
    a, b, c, z = pt.dvectors("a", "b", "c", "z")
    return pytensor.function([a, b, c, z], pt.hyp2f1(a, b, c, z), mode=MOJO_ND)


def test_owens_t_special_values():
    inf, nan = np.inf, np.nan
    h = np.array([nan, 1, inf, -inf, 1, 1, inf, 0, 0, 0, -0.0, 3, -3, 40, 1e-300, 1e300, 0.5, 2, -2])
    a = np.array([1, nan, 1, 1, inf, -inf, inf, 0, 1, inf, -1, 1, -2, 0.5, 1e300, 1e-300, 0, 1e-300, -1e300])
    np.testing.assert_allclose(_owens()(h, a), sp.owens_t(h, a), rtol=1e-15, atol=0)


def test_owens_t_matches_scipy_wide():
    rng = np.random.default_rng(7)
    n = 3001
    h = rng.normal(0, 6, n) * np.exp(rng.uniform(-6, 1, n))
    a = rng.normal(0, 1, n) * np.exp(rng.uniform(-8, 8, n))
    got, ref = _owens()(h, a), sp.owens_t(h, a)
    # same algorithm; only erf / erfc differ (ours: serf / serfc, SciPy: Cephes)
    np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-300)


def test_hyp2f1_special_values():
    inf, nan = np.inf, np.nan
    rows = [(nan, 1, 1, .5), (1, nan, 1, .5), (1, 1, nan, .5), (1, 1, 1, nan), (nan, 1, 1, 0),
            (1, 1, 2, 1), (1, 1, 3, 1), (1, 1, 2, 1.5), (1, 1, 2, -1), (1, 1, 2, -inf), (1, 1, 2, inf),
            (-2, 1, 2, 5), (1, 1, -2, .5), (-1, 1, -2, .5), (-3, 1, -2, .5), (1, 1, 0, .5), (0, 1, 0, .5),
            (0, 3, 2, 7), (-1, 3, 2, 7), (2, 3, 3, .3), (2, 3, 2, .3), (-3, 2, -3, .4), (inf, 1, 2, .5),
            (1, 1, inf, .5), (1, 2, 3, -inf), (2, -4, 1.5, 3.5), (.5, .5, 1, 1 - 1e-12), (1.5, 1.5, 2, -1),
            (1, 2, 3, 1), (2, 3, 4, 1), (0.25, 0.75, 1.0, 1.0), (1, 2, 3.5, 0.0), (1.5, 2.5, 2, -1e6)]
    a, b, c, z = (np.array(col, dtype=float) for col in zip(*rows))
    with np.errstate(all="ignore"):
        np.testing.assert_allclose(_hyp()(a, b, c, z), sp.hyp2f1(a, b, c, z), rtol=1e-13, atol=0)


def test_hyp2f1_matches_scipy_wide():
    """Check the domain against SciPy and resolve discrepancies with the Decimal series."""
    import hiprec_ref as hp
    rng = np.random.default_rng(8)
    n = 4001
    a, b = rng.uniform(-12, 12, (2, n))
    c = rng.uniform(-12, 12, n)
    z = np.concatenate([rng.uniform(-1, 1, n // 2), rng.normal(0, 30, n - n // 2)])
    # integer-valued parameters and z = +-1 exercise the special branches
    k = rng.random(n)
    a = np.where(k < 0.1, np.round(a), a)
    c = np.where((k > 0.9), np.round(c), c)
    b = np.where((k > 0.4) & (k < 0.5), c + rng.integers(-2, 3, n), b)
    z = np.where((k > 0.6) & (k < 0.63), np.sign(z), z)
    with np.errstate(all="ignore"):
        got, ref = _hyp()(a, b, c, z), sp.hyp2f1(a, b, c, z)
    assert (np.isnan(got) == np.isnan(ref)).all()
    # SciPy may report a pole from a transformed parameter c - b near -1.
    # These inputs are ordinary real points with finite results. Check each
    # against the independent reference and keep the domain test everywhere else.
    for i in np.flatnonzero(np.isposinf(ref) & (z < -1) & (c > 0) & (np.abs(c - b + 1) < 1e-14)):
        ref[i] = float(hp.hyp2f1_D(a[i], b[i], c[i], z[i]))
        np.testing.assert_allclose(got[i], ref[i], rtol=1e-13, atol=0)
    assert (np.isposinf(got) == np.isposinf(ref)).all() and (np.isneginf(got) == np.isneginf(ref)).all()
    fin = np.isfinite(ref)
    rel = np.abs(got[fin] - ref[fin]) / np.maximum(np.abs(ref[fin]), 1e-300)
    # The compensated series changes the last few bits even where both methods are accurate.
    assert np.median(rel) < 1e-15, np.median(rel)
    assert np.mean(rel < 1e-11) > 0.95, np.sort(rel)[-10:]
    # Where the two disagree, neither is the reference: compare both with the true value
    # (50-digit series, bench/hiprec_ref.py). We must not be the one that is far off.
    af, bf, cf, zf, gf, rf = (v[fin] for v in (a, b, c, z, got, ref))
    table = []
    for i in np.flatnonzero((rel > 1e-11) & (zf < 1)):
        true = float(hp.hyp2f1_D(af[i], bf[i], cf[i], zf[i]))
        scale = max(abs(true), 1e-300)
        table.append((abs(gf[i] - true) / scale, abs(rf[i] - true) / scale,
                      (af[i], bf[i], cf[i], zf[i]), gf[i], rf[i], true))
    # Allow for platform differences in gamma and pow in the fallback formulas.
    bad = sorted((row for row in table if row[0] > max(3 * row[1], 1e-11)), key=lambda row: -row[0])
    report = "\n".join(f"ours {o:.2e} scipy {q:.2e} at a, b, c, z = {tuple(map(float, pt))}: "
                       f"ours {float(g)!r} scipy {float(r)!r} true {t!r}" for o, q, pt, g, r, t in bad)
    assert not bad, f"{len(bad)} of {len(table)} disagreeing points:\n{report}"


@pytest.mark.parametrize("kind", ["moderate", "wide"])
def test_owens_t_gradients_vs_python_backend(kind):
    h, a = pt.dvectors("h", "a")
    n = 61
    rng = np.random.default_rng(9)
    hv, av = (rng.normal(0, 2, n), rng.normal(0, 2, n)) if kind == "moderate" else \
        (rng.normal(0, 8, n), rng.normal(0, 1, n) * np.exp(rng.uniform(-5, 5, n)))
    cost = pt.sum(pt.owens_t(h, a) * pt.arange(1, n + 1))
    outs = [cost, *pytensor.grad(cost, [h, a])]
    got = pytensor.function([h, a], outs, mode=MOJO_ND)(hv, av)
    ref = pytensor.function([h, a], outs, mode=PY)(hv, av)
    for g, r in zip(got, ref):
        np.testing.assert_allclose(g, r, rtol=1e-12, atol=1e-300)


@pytest.mark.parametrize("kind", ["inside", "negative z", "near 1", "polynomial", "outside"])
def test_hyp2f1_gradients_vs_python_backend(kind):
    """Test the shifted d/dz formula and d/da, d/db, d/dc, including PyTensor's
    convergence check and terminating series convention."""
    A, B, C, Z = pt.dvectors("a", "b", "c", "z")
    n = 37
    rng = np.random.default_rng(10)
    a, b = rng.uniform(-3, 3, (2, n))
    c = rng.uniform(0.5, 5, n)
    z = rng.uniform(-0.9, 0.9, n)
    if kind == "negative z":
        z = rng.uniform(-0.99, -0.5, n)
    elif kind == "near 1":
        z = rng.uniform(0.9, 0.97, n)
        c = a + b + rng.uniform(0.5, 3, n)   # c - a - b > 0: finite at z = 1
    elif kind == "polynomial":
        a = -rng.integers(0, 5, n).astype(float)
        z = rng.uniform(-3, 3, n)
    elif kind == "outside":
        z = np.concatenate([[0.0, 1.0, -1.0], rng.uniform(-5, -1.1, n - 3)])
    cost = pt.sum(pt.hyp2f1(A, B, C, Z) * pt.arange(1, n + 1))
    outs = [cost, *pytensor.grad(cost, [A, B, C, Z])]
    got = pytensor.function([A, B, C, Z], outs, mode=MOJO_ND)(a, b, c, z)
    ref = pytensor.function([A, B, C, Z], outs, mode=PY)(a, b, c, z)
    if kind == "negative z":
        # PyTensor misses the 50-digit reference by up to 1.26e-8 relative
        # on this set. Keep its value and d/dz, but check the three
        # transformed parameter derivatives against the Decimal reference.
        from hyp2f1_grad import reference

        partials = np.array([reference(p) for p in zip(a, b, c, z)]).T
        ref[1:4] = partials * np.arange(1, n + 1)
    # Near positive 1 the loop stopping step depends on input rounding.
    rtol = 1e-9 if kind == "near 1" else 1e-11
    for g, r in zip(got, ref):
        np.testing.assert_allclose(g, r, rtol=rtol, atol=1e-300)


def test_hyp2f1_gradient_cancellation():
    """Diagnose the ill-conditioned series in #94 without pinning an incorrect derivative."""
    from hyp2f1_grad import absolute_sums, reference

    point = (3.87, 3.11, -7.72, -0.878)
    ref = reference(point)
    np.testing.assert_allclose(ref, [-2.884415811364158, -3.492689040084792, 22.012163518646254], rtol=1e-14)
    assert np.all(absolute_sums(point) / np.abs(ref) > 1e18)


@pytest.mark.parametrize("indices", [(0, 1, 2), (0,), (1,), (2,), (0, 2)])
def test_hyp2f1_parameter_gradients(indices):
    """Pruned Grad2F1Loops, mixed-lane fallback, scalar tail and c-b a negative integer."""
    from hyp2f1_grad import reference

    points = [
        (3.87, 3.11, -7.72, -0.878),
        (0.7, 1.2, -0.5, -0.3),
        (1.5, 2.5, -3.3, 0.4),
        (8.0, 7.0, 1.3, -0.97),
        (8.0, 7.0, -7.72, -0.97),
        (1.5, 2.5, -3.5, -0.9),
        (0.7, 1.2, 2.3, 0.0),
        (-2.2, 5.5, -7.72, -0.9),
        (3.11, 3.87, -7.72, -0.99999),
    ]
    inputs = pt.dvectors("a", "b", "c", "z")
    grads = pytensor.grad(pt.hyp2f1(*inputs).sum(), [inputs[i] for i in indices])
    fn = pytensor.function(inputs, grads, mode=MOJO_ND)
    got = fn(*np.array(points).T)
    expected = np.array([reference(p) for p in points])[:, indices]
    np.testing.assert_allclose(np.array(got).T, expected, rtol=1e-12, atol=1e-14)

    # At the 1e24 cancellation guard the first case is still resolvable.
    # In the second only dc survives. In the third all partials lose too
    # many digits. In the last the compensated direct series rescues all three.
    boundary = [
        (47.0, 60.0, -31.5, -0.28),
        (47.0, 60.0, -31.5, -0.30),
        (47.0, 60.0, -31.5, -0.80),
        (-57.4, -49.5, 34.0, -0.75),
    ]
    expected = np.array([reference(p) for p in boundary])
    expected[1, :2] = np.nan
    expected[2, :] = np.nan
    got = fn(*np.array(boundary).T)
    np.testing.assert_allclose(np.array(got).T, expected[:, indices], rtol=1e-7, equal_nan=True)


def test_missing_ops_none_for_owens_t_and_hyp2f1_gradients():
    h, a, c, z = pt.dvectors("h", "a", "c", "z")
    cost = pt.sum(pt.owens_t(h, a) + pt.hyp2f1(a, h, c, z))
    fg = pytensor.function([h, a, c, z], pytensor.grad(cost, [h, a, c, z])).maker.fgraph
    assert missing_ops(fg) == ([], [])


# -- models through the C ABI --------------------------------------------------------------
_rng = np.random.default_rng(21)
_sn = 1.0 + 0.8 * np.abs(_rng.normal(size=60)) * np.where(_rng.random(60) < 0.8, 1, -1)
_SN_CUT = 2.0
_t = np.clip(_rng.standard_t(6, size=60), -1.4, 1.4)


def skew_normal_censored():
    """Right-censored skew-normal: observed values below the cut, plus the survival term
    log(1 - F(cut)) for the censored ones, F(x) = Phi(z) - 2 T(z, alpha), z = (x - mu) / sigma."""
    obs, ncens = _sn[_sn < _SN_CUT], int((_sn >= _SN_CUT).sum())
    with pm.Model() as m:
        mu = pm.Normal("mu", 0.0, 2.0)
        sigma = pm.HalfNormal("sigma", 2.0)
        alpha = pm.Normal("alpha", 0.0, 3.0)
        pm.SkewNormal("y", mu=mu, sigma=sigma, alpha=alpha, observed=obs)
        zc = (_SN_CUT - mu) / sigma
        cdf = 0.5 * pt.erfc(-zc / np.sqrt(2.0)) - 2.0 * pt.owens_t(zc, alpha)
        pm.Potential("cens", ncens * pt.log1p(-cdf))
    return m


def _student_t_logcdf_hyp(x, nu):
    # F(x) = 1/2 + x Gamma((nu + 1)/2) 2F1(1/2, (nu + 1)/2; 3/2; -x^2/nu) / (sqrt(pi nu) Gamma(nu/2))
    f = 0.5 + x * pt.exp(pt.gammaln((nu + 1) / 2) - pt.gammaln(nu / 2)) / pt.sqrt(np.pi * nu) \
        * pt.hyp2f1(0.5, (nu + 1) / 2, 1.5, -x ** 2 / nu)
    return pt.log(f)


def censored_student_t(hyp: bool):
    """Student-t censored at -1 and 1 (nu > 2, so -x^2 / nu stays inside (-1, 0) where
    PyTensor's 2F1 gradient converges); the censored terms through hyp2f1, or PyMC's own
    pm.Censored (betainc)."""
    lo, hi = -1.0, 1.0
    y = np.clip(_t, lo, hi)
    with pm.Model() as m:
        nu = pm.Gamma("nu_m2", 2.0, 0.2) + 2.0
        if not hyp:
            pm.Censored("y", pm.StudentT.dist(nu=nu, mu=0.0, sigma=1.0), lower=lo, upper=hi, observed=y)
            return m
        inside = y[(y > lo) & (y < hi)]
        pm.StudentT("y_in", nu=nu, mu=0.0, sigma=1.0, observed=inside)
        n_lo, n_hi = int((y <= lo).sum()), int((y >= hi).sum())
        pm.Potential("lo", n_lo * _student_t_logcdf_hyp(pt.as_tensor(lo), nu))
        pm.Potential("hi", n_hi * _student_t_logcdf_hyp(pt.as_tensor(-hi), nu))   # 1 - F(hi) = F(-hi)
    return m


def _points(model, n=16, seed=42):
    ip = model.initial_point()
    info = DictToArrayBijection.map({v.name: ip[v.name] for v in model.value_vars}).point_map_info
    rng = np.random.default_rng(seed)
    for s in np.repeat([0.1, 0.5, 1.0, 1.5], n // 4):
        x = rng.normal(scale=s, size=len(DictToArrayBijection.map(ip).data))
        yield x, DictToArrayBijection.rmap(RaveledVars(x, info))


@pytest.mark.parametrize("name,builder", [("p21_skewnormal_cens", skew_normal_censored),
                                          ("p21_studentt_cens_hyp", lambda: censored_student_t(True))])
def test_model_matches_pymc(name, builder):
    model = builder()
    so, data, _, _ = compile_model_capi(model, name)
    cm = CapiModel(so, name, data)
    lpf, dlf = model.compile_logp(), model.compile_dlogp()
    for x, p in _points(model):
        rc, lp, g = cm(x)
        ref = lpf(p)
        if not np.isfinite(ref):     # a point outside the model's support: both say so
            assert rc != 0 or lp == ref
            continue
        assert rc == 0
        np.testing.assert_allclose(lp, ref, rtol=1e-10)
        gr = dlf(p)
        np.testing.assert_allclose(g, gr, rtol=1e-9, atol=1e-9 * max(1.0, np.max(np.abs(gr))))


def test_hyp2f1_student_t_cdf_matches_pymc_censored():
    """The hyp2f1 form of the Student-t CDF gives PyMC's pm.Censored(StudentT) logp (betainc)."""
    mh, mp = censored_student_t(True), censored_student_t(False)
    so, data, _, _ = compile_model_capi(mh, "p21_studentt_cens_hyp")
    cm = CapiModel(so, "p21_studentt_cens_hyp", data)
    lpf = mp.compile_logp()
    for x, p in _points(mh):
        rc, lp, _ = cm(x)
        assert rc == 0
        np.testing.assert_allclose(lp, lpf(p), rtol=1e-10)
