"""Blocked Gaussian updates for the pinned MovieLens model only."""

import ctypes
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

K = 10


def _kernel():
    from pytensor_mojo.ndcodegen import _compile_source

    src = Path(__file__).with_suffix(".mojo").read_text()
    so, _ = _compile_source("pmf_block", src)
    update = ctypes.CDLL(str(so)).pmf_update
    ints = np.ctypeslib.ndpointer(np.int64, ndim=1, flags=("C_CONTIGUOUS", "ALIGNED"))
    real = np.ctypeslib.ndpointer(np.float64, ndim=1, flags=("C_CONTIGUOUS", "ALIGNED"))
    matrix = np.ctypeslib.ndpointer(np.float64, ndim=2, flags=("C_CONTIGUOUS", "ALIGNED"))
    update.argtypes = [ctypes.c_int64, ints, ints, real, ctypes.c_double, ctypes.c_double,
                       ctypes.c_double, matrix, matrix, matrix]
    update.restype = ctypes.c_int32
    return update


class _Block:
    def __init__(self, data, prior, alpha, update):
        rows, cols = np.where(~np.isnan(data))
        self.offsets = np.searchsorted(rows, np.arange(len(data) + 1)).astype(np.int64)
        self.indices = cols.astype(np.int64)
        self.ratings = np.ascontiguousarray(data[rows, cols], dtype=np.float64)
        self.shape = data.shape
        self.prior = prior
        self.alpha = alpha
        self.update = update

    def step(self, x, other, noise, rho):
        n, m = self.shape
        if (x.shape != (n, K) or other.shape != (m, K) or noise.shape != (n, K)
                or not x.flags.writeable or not -1 < rho < 1):
            raise ValueError("invalid PMF block buffers or correlation")
        if self.update(n, self.offsets, self.indices, self.ratings, self.prior, self.alpha,
                       rho, x, other, noise):
            raise FloatingPointError("non-finite PMF conditional draw")


def _orientation(rng):
    # Correct the QR signs for a uniform orthogonal matrix, including reflections.
    q, r = np.linalg.qr(rng.standard_normal((K, K)))
    return q * np.where(np.diag(r) < 0, -1., 1.)


def sample(train, alpha_u, alpha_v, alpha, *, seed, tune, draws, rho, sweeps, chains=4):
    """Alternate users then movies. Each sweep visits every training rating twice."""
    if (train.ndim != 2 or not train.size or np.isinf(train).any()
            or not all(np.isfinite(p) and p > 0 for p in (alpha_u, alpha_v, alpha))
            or min(draws, chains, sweeps) < 1 or tune < 0 or not -1 < rho < 1):
        raise ValueError("invalid PMF inputs or settings")
    update = _kernel()
    users = _Block(train, alpha_u, alpha, update)
    movies = _Block(train.T, alpha_v, alpha, update)
    saved = [np.empty((chains, draws, n, K)) for n in train.shape]

    def chain(spec):
        index, stream = spec
        rng = np.random.default_rng(stream)
        u = rng.standard_normal((train.shape[0], K)) / np.sqrt(alpha_u)
        v = rng.standard_normal((train.shape[1], K)) / np.sqrt(alpha_v)
        for step in range(tune + draws * sweeps):
            users.step(u, v, rng.standard_normal(u.shape), rho)
            movies.step(v, u, rng.standard_normal(v.shape), rho)
            if step >= tune and (step - tune + 1) % sweeps == 0:
                # An exact symmetry of both priors and all likelihood terms.
                # Apply to the live chain, preserving every dot product.
                q = _orientation(rng)
                u, v = u @ q, v @ q
                j = (step - tune) // sweeps
                saved[0][index, j], saved[1][index, j] = u, v

    streams = np.random.SeedSequence(seed).spawn(chains)
    with ThreadPoolExecutor(max_workers=chains) as pool:
        list(pool.map(chain, enumerate(streams)))
    return tuple(saved)


def check_conditionals(model, train, alpha_u, alpha_v, alpha):
    """Verify each row's conditional center and whitening against PyMC's gradient."""
    if {x.name for x in model.value_vars} != {"U", "V"}:
        raise ValueError("unexpected PMF value variables")
    grad = model.compile_dlogp(vars=[model["U"], model["V"]])
    update = _kernel()
    rng = np.random.default_rng(827)
    center_error, energy_error = 0., 0.
    for key, data, prior in (("U", train, alpha_u), ("V", train.T, alpha_v)):
        block = _Block(data, prior, alpha, update)

        def score(x, other, key=key):
            u, v = (x, other) if key == "U" else (other, x)
            g = grad({"U": u, "V": v})
            return (g[:u.size] if key == "U" else g[u.size:]).reshape(x.shape)

        for _ in range(20):
            other = rng.standard_normal((data.shape[1], K))
            center = np.zeros((data.shape[0], K))
            block.step(center, other, np.zeros_like(center), 0.)
            residual = score(center, other)
            np.testing.assert_allclose(residual, 0., atol=1e-10, rtol=0)
            center_error = max(center_error, float(np.abs(residual).max()))
            # For P = L L^T and x = mu + L^{-T} z, the conditional score
            # is -P (x - mu), hence -(x - mu)^T score = z^T z.
            z = rng.standard_normal(center.shape)
            draw = center.copy()
            block.step(draw, other, z, 0.)
            energy = -np.sum((draw - center) * score(draw, other), axis=1)
            expected = np.sum(z * z, axis=1)
            np.testing.assert_allclose(energy, expected, atol=0, rtol=1e-10)
            energy_error = max(energy_error, float(np.max(np.abs(energy - expected) / expected)))
    return {"points_per_block": 20, "max_abs_center_gradient": center_error,
            "max_rel_whitening_error": energy_error}
