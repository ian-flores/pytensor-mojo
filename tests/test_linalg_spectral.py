"""Spectral identities avoid comparing the signs and bases chosen by LAPACK."""

import pathlib
import sys

import numpy as np
import pytensor
import pytensor.tensor as pt
import pytest
import scipy.linalg as sl

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from pytensor_mojo.ndcodegen import missing_ops
from pytensor_mojo.ndlinker import MOJO_ND


def compile_mojo(inputs, outputs):
    f = pytensor.function(inputs, outputs, mode=MOJO_ND)
    assert missing_ops(f.maker.fgraph) == ([], [])
    return f


def close(x, y):
    np.testing.assert_allclose(x, y, atol=2e-12, rtol=2e-12)


@pytest.mark.parametrize("lower", [True, False])
def test_eigh_selected_triangle(lower):
    x = pt.dmatrix("x")
    f = compile_mojo([x], [*pt.linalg.eigh(x, lower=lower), pt.linalg.eigvalsh(x, lower=lower)])
    rng = np.random.default_rng(45)
    for n in (1, 2, 7, 32):
        a = rng.normal(size=(n, n))
        a += a.T
        arg = a.copy()
        arg[np.triu_indices(n, 1) if lower else np.tril_indices(n, -1)] = np.nan
        w, v, w_only = f(arg)
        close(w, sl.eigvalsh(a))
        close(w_only, w)
        close(v.T @ v, np.eye(n))
        close(a @ v, v * w)
    for a in (np.eye(5), np.zeros((3, 3)), np.diag([-1.0, 2.0, 2.0])):
        w, v, _ = f(a)
        close(w, sl.eigvalsh(a))
        close(v @ np.diag(w) @ v.T, a)
    for bad in (np.diag([np.nan, 1.0]), np.diag([1.0, np.inf]), np.ones((4, 3))):
        assert all(np.isnan(t).all() for t in f(bad))


def test_eigh_generalized_batched():
    x, b = pt.dtensor3("x"), pt.dmatrix("b")
    f = compile_mojo([x, b], [*pt.linalg.eigh(x, b, lower=False), pt.linalg.eigvalsh(x, b, lower=False)])
    rng = np.random.default_rng(6)
    n = 9
    a = rng.normal(size=(3, n, n))
    a += a.transpose(0, 2, 1)
    B = rng.normal(size=(n, n))
    B = B @ B.T + np.eye(n)
    arg = B.copy()
    arg[np.tril_indices(n, -1)] = np.nan
    w, v, w_only = f(a, arg)
    close(w_only, w)
    for i in range(3):
        close(w[i], sl.eigvalsh(a[i], B))
        close(v[i].T @ B @ v[i], np.eye(n))
        close(a[i] @ v[i], B @ v[i] * w[i])
    nonfinite = B.copy()
    nonfinite[-1, -1] = np.inf
    for bad in (-B, np.eye(3), nonfinite):
        assert all(np.isnan(t).all() for t in f(a, bad))


def test_cholesky_panel_boundaries():
    x = pt.dmatrix("x")
    f = compile_mojo([x], [pt.linalg.cholesky(x), pt.linalg.cholesky(x, lower=False)])
    rng = np.random.default_rng(5)
    for n in (31, 32, 33, 64, 65):
        a = rng.normal(size=(n, n))
        a = a @ a.T / n + np.eye(n)
        lo, up = f(a)
        close(lo, sl.cholesky(a, lower=True))
        close(up, lo.T)
        a[-1, -1] = -1.0
        assert all(np.isnan(t).all() for t in f(a))


def check_svd(a, u, s, vt, full):
    m, n = a.shape
    k = min(m, n)
    assert u.shape == (m, m if full else k)
    assert vt.shape == (n if full else k, n)
    assert s.shape == (k,)
    close(s, np.linalg.svd(a, compute_uv=False))
    close(u.T @ u, np.eye(u.shape[1]))
    close(vt @ vt.T, np.eye(vt.shape[0]))
    close((u[:, :k] * s) @ vt[:k], a)


@pytest.mark.parametrize("full", [True, False])
def test_svd_rectangular_and_rank_deficient(full):
    x = pt.dmatrix("x")
    f = compile_mojo([x], [*pt.linalg.svd(x, full_matrices=full), pt.linalg.svd(x, compute_uv=False)])
    rng = np.random.default_rng(18)
    for a in (
        rng.normal(size=(6, 6)),
        rng.normal(size=(3, 10)),
        rng.normal(size=(16, 11)),
        rng.normal(size=(2, 1)),
        rng.normal(size=(1, 4)),
        np.zeros((0, 5)),
        np.zeros((4, 0)),
        np.empty((0, 0)),
        np.ones((3, 4)),
        np.zeros((3, 7)),
        np.diag([2.0, 2.0, 0.0, 1.0]),
        rng.normal(size=(10, 2)) @ rng.normal(size=(2, 5)),
    ):
        u, s, vt, s_only = f(a)
        check_svd(a, u, s, vt, full)
        close(s_only, s)
    for bad in (np.nan, np.inf):
        assert all(np.isnan(t).all() for t in f(np.array([[bad, 1.0]])))
    for scale in (1e-180, 1.0, 1e150):
        expected = np.array([1.0, 1e-12])
        _, s, _, s_only = f(np.diag(expected) * scale)
        np.testing.assert_allclose(s / scale, expected, rtol=1e-12)
        np.testing.assert_allclose(s_only / scale, expected, rtol=1e-12)


def test_svd_batched_transpose():
    x = pt.dtensor3("x")
    xt = x.dimshuffle(0, 2, 1)
    f = compile_mojo([x], [*pt.linalg.svd(xt, full_matrices=False), pt.linalg.svd(xt, compute_uv=False)])
    rng = np.random.default_rng(8)
    for shape in ((2, 3, 5), (4, 8, 3)):
        a = rng.normal(size=shape)
        u, s, vt, s_only = f(a)
        close(s_only, s)
        for i, matrix in enumerate(a):
            check_svd(matrix.T, u[i], s[i], vt[i], full=False)


def test_eigh_dynamic_gradient():
    x = pt.dmatrix("x")
    w, v = pt.linalg.eigh(x)
    cost = pt.sum(w**2) + pt.sum(v[0] ** 2 * w)
    f = compile_mojo([x], pt.grad(cost, x))
    rng = np.random.default_rng(53)
    for n in (3, 8):
        a = rng.normal(size=(n, n))
        # sum(w**2) is the squared Frobenius norm of the mirrored input.
        # (v[0]**2) @ w is the (0, 0) entry, independent of vector signs.
        expected = 4 * np.tril(a, -1) + 2 * np.diag(np.diag(a))
        expected[0, 0] += 1
        close(f(a), expected)


def test_svd_static_gradient():
    x = pt.dmatrix("x", shape=(4, 6))
    s = pt.linalg.svd(x, compute_uv=False)
    f = compile_mojo([x], pt.grad(pt.sum(s**2), x))
    a = np.random.default_rng(44).normal(size=(4, 6))
    close(f(a), 2 * a)


def test_large_dot_simd_paths():
    x, y = pt.dmatrix("x"), pt.dmatrix("y")
    f = compile_mojo([x, y], [x @ y, x @ x.T])
    rng = np.random.default_rng(42)
    a = rng.normal(size=(257, 131))
    b = rng.normal(size=(131, 195))
    ab, aat = f(a, b)
    close(ab, a @ b)
    close(aat, a @ a.T)
    assert "# dot: simd axpy over j" in f.vm.jit_fn.mojo_source
    assert "# dot: simd over k" in f.vm.jit_fn.mojo_source
