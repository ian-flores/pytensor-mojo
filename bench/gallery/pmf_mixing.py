"""Rotation-invariant diagnostics for the pinned MovieLens PMF example.

All arrays start with (chain, draw). Never form a dense user-by-movie
posterior or change the trace handed back to the notebook.
"""

import numpy as np


def summarize_blocks(blocks):
    import arviz_stats as azs

    rhat, ess = [], []
    for values in blocks:
        if not np.isfinite(values).all():
            raise ValueError("non-finite PMF values")
        rhat.append(np.ravel(azs.rhat(values)))
        ess.append(np.ravel(azs.ess(values, method="bulk")))
    r, e = np.concatenate(rhat), np.concatenate(ess)
    if not np.isfinite(r).all() or not np.isfinite(e).all():
        raise ValueError("non-finite PMF diagnostics")
    return {
        "count": int(r.size),
        "median_rhat": float(np.median(r)),
        "p95_rhat": float(np.quantile(r, 0.95)),
        "max_rhat": float(r.max()),
        "rhat_ge_1_01": int(np.sum(r >= 1.01)),
        "min_bulk_ess": float(e.min()),
        "median_bulk_ess": float(np.median(e)),
        "bulk_ess_lt_400": int(np.sum(e < 400)),
    }


def _rotations(u, v):
    # Orthogonal Procrustes with the first retained draw as a fixed reference.
    # The same transform (including possible reflections) applies to both matrices.
    cross = u.swapaxes(-1, -2) @ u[0, 0] + v.swapaxes(-1, -2) @ v[0, 0]
    left, _, right = np.linalg.svd(cross, full_matrices=False)
    return left @ right


def mixing(u, v, test, block=64):
    """Compare consistently oriented factors, row lengths and held-out signals."""
    predictions = held_out(u, v, test, block)

    def rows():
        for factors in (u, v):
            for start in range(0, factors.shape[2], block):
                yield factors[:, :, start:start + block, :]

    norms = summarize_blocks(np.linalg.norm(x, axis=-1) for x in rows())
    rotations = _rotations(u, v)
    aligned = summarize_blocks(x @ rotations for x in rows())
    return {"factor_row_norms": norms, "aligned_coordinates": aligned, **predictions}


def held_out(u, v, test, block=64):
    """Compute the same predictive checks without needing any coordinate diagnostics."""
    if (u.ndim != 4 or v.ndim != 4 or u.shape[:2] != v.shape[:2] or u.shape[-1] != v.shape[-1]
            or test.shape != (u.shape[2], v.shape[2]) or block < 1):
        raise ValueError("incompatible PMF shapes or block size")
    users, items = np.where(~np.isnan(test))
    ratings = test[users, items]
    if not ratings.size or not np.isfinite(ratings).all():
        raise ValueError("expected finite held-out ratings")

    chain_sse = np.zeros(u.shape[0])
    draw_sse = np.zeros(u.shape[:2])
    spreads = []

    def signals():
        for start in range(0, ratings.size, block):
            part = slice(start, start + block)
            # The likelihood mean before adding noise or clipping to [1, 5].
            pred = np.einsum("...k,...k->...", u[:, :, users[part]], v[:, :, items[part]])
            means = pred.mean(axis=1)
            spreads.append(np.ptp(means, axis=0))
            chain_sse[:] += np.square(means - ratings[part]).sum(axis=-1)
            draw_sse[:] += np.square(pred - ratings[part]).sum(axis=-1)
            yield pred

    summary = summarize_blocks(signals())
    spread = np.concatenate(spreads)
    summary.update(chain_mean_rmse=np.sqrt(chain_sse / ratings.size).tolist(),
                   max_chain_mean_range=float(spread.max()),
                   p95_chain_mean_range=float(np.quantile(spread, 0.95)))
    return {"held_out_means": summary, "draw_rmse": summarize_blocks([np.sqrt(draw_sse / ratings.size)])}
