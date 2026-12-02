"""Sample a PyMC model end to end: compile to Mojo, run mojo-nuts, return an ArviZ DataTree.

```python
from pytensor_mojo.sample import sample
idata = sample(model, chains=4, tune=1000, draws=1000, seed=1)
```
"""
from __future__ import annotations

import json
import os
import pathlib
import re
import shutil
import subprocess
import tempfile

import numpy as np

from .ndlinker import compile_model_capi, value_shapes

__all__ = ["sample", "find_sampler", "raw_to_datatree", "initial_point"]

INITS = ("jitter+adapt_diag", "adapt_diag", "uniform")

_REPO = pathlib.Path(__file__).resolve().parents[1]


def find_sampler() -> pathlib.Path:
    """Locate the mojo-nuts binary.

    Order: the ``PYTENSOR_MOJO_SAMPLER`` environment variable, ``mojo-nuts`` on ``PATH``,
    then ``sampler/target/release/mojo-nuts`` in this repository (``pixi run build-sampler``).
    """
    env = os.environ.get("PYTENSOR_MOJO_SAMPLER")
    if env:
        return pathlib.Path(env)
    on_path = shutil.which("mojo-nuts")
    if on_path:
        return pathlib.Path(on_path)
    local = _REPO / "sampler" / "target" / "release" / "mojo-nuts"
    if local.exists():
        return local
    raise FileNotFoundError("mojo-nuts not found: run `pixi run build-sampler` or set PYTENSOR_MOJO_SAMPLER")


def _symbol(model) -> str:
    base = re.sub(r"[^a-z0-9]", "", (model.name or "model").lower()) or "model"
    return f"pm_{base}"


def initial_point(model) -> np.ndarray:
    """PyMC's initial point (support points, transformed) as the flat unconstrained vector.

    Same ordering as the generated kernel's input (``model.value_vars``, each raveled).
    """
    from pymc.blocking import DictToArrayBijection
    ip = model.initial_point()
    return DictToArrayBijection.map({v.name: ip[v.name] for v in model.value_vars}).data.astype("<f8")


def sample(model, *, chains: int = 4, tune: int = 1000, draws: int = 1000, seed: int = 1,
           cores: int | None = None, target_accept: float = 0.8, name: str | None = None,
           init: str = "jitter+adapt_diag", return_raw: bool = False):
    """Compile ``model`` with ``ndcodegen`` and sample it with ``mojo-nuts``.

    Parameters
    ----------
    model : pymc.Model
        Model whose free variables all have static shapes.
    chains : int
        Number of chains.
    tune : int
        Warmup draws per chain.
    draws : int
        Post-warmup draws per chain.
    seed : int
        Base random seed.
    cores : int, optional
        Worker threads; defaults to ``chains``. Other NUTS settings follow nutpie's defaults
        (diagonal mass matrix, maxdepth 10).
    target_accept : float
        Target acceptance rate for step-size adaptation (default 0.8, as in nutpie).
    name : str, optional
        Symbol prefix for the generated library (default derived from the model name).
    init : {"jitter+adapt_diag", "adapt_diag", "uniform"}
        Starting points, in the unconstrained space. ``"jitter+adapt_diag"`` (default, as in
        ``pm.sample``): PyMC's initial point plus uniform(-1, 1) jitter per chain, redrawn up
        to 10 times while logp is not finite. ``"adapt_diag"``: PyMC's initial point without
        jitter. ``"uniform"``: every coordinate uniform in (-2, 2), the behaviour before rev 0.2.
        The mass matrix is adapted (diagonal) in every case.
    return_raw : bool
        Return the decoded JSON result of ``mojo-nuts`` (unconstrained draws) instead.

    Returns
    -------
    xarray.DataTree
        ArviZ DataTree with ``posterior`` (constrained variables and deterministics) and
        ``sample_stats`` (``diverging``, ``n_steps``) groups, plus the sampling time in the
        ``sampling_time`` attribute.
    """
    if init not in INITS:
        raise ValueError(f"init must be one of {INITS}, got {init!r}")
    sym = name or _symbol(model)
    so, data, dim, _ = compile_model_capi(model, sym)
    with tempfile.TemporaryDirectory() as d:
        dp = pathlib.Path(d) / "data.f64"
        out = pathlib.Path(d) / "out.json"
        np.ascontiguousarray(data, dtype="<f8").tofile(dp)
        cmd = [str(find_sampler()), "--lib", str(so), "--model", sym, "--data", str(dp),
               "--chains", str(chains), "--tune", str(tune), "--draws", str(draws),
               "--seed", str(seed), "--cores", str(cores or chains), "--out", str(out),
               "--target-accept", repr(float(target_accept))]
        if init != "uniform":
            ip = pathlib.Path(d) / "init.f64"
            x0 = initial_point(model)
            if x0.size != dim:
                raise ValueError(f"initial point has {x0.size} values, kernel dim is {dim}")
            x0.tofile(ip)
            cmd += ["--init", str(ip), "--init-jitter", "1" if init == "jitter+adapt_diag" else "0"]
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        raw = json.loads(out.read_text())
    if return_raw:
        return raw
    return raw_to_datatree(model, raw)


def raw_to_datatree(model, raw):
    """Convert a mojo-nuts JSON result (unconstrained draws) to an ArviZ DataTree.

    Unconstrained draws are mapped back to the constrained space, and deterministics are
    evaluated, with a compiled PyMC point function (``model.unobserved_value_vars``).
    """
    import arviz_base
    import pytensor

    dim = raw["dim"]
    U = np.stack([np.asarray(c["draws"]).reshape(c["n_draws"], dim) for c in raw["chains"]])
    vv = model.value_vars
    # unobserved_value_vars is [value var per free RV] + [back-transformed RV per transformed
    # free RV] + [deterministics]. Keep the constrained values. Name them from the model, not
    # from the outputs: a deterministic that wraps a named variable (pm.Deterministic("std_T",
    # stds)) can carry the wrapped variable's name after freeze_dims_and_data; its key in
    # model.named_vars still holds the name the user gave. There the two can even be one
    # object under two keys, listed twice in model.deterministics: give each occurrence the
    # next unused key (both carry the same values).
    keys = {}
    for k, v in model.named_vars.items():
        keys.setdefault(id(v), []).append(k)

    def name(v):
        ks = keys.get(id(v))
        return ks.pop(0) if ks else v.name

    transformed = [rv for rv in model.free_RVs if model.rvs_to_transforms[rv] is not None]
    names_all = ([None if model.rvs_to_transforms[rv] is not None else name(rv) for rv in model.free_RVs]
                 + [name(rv) for rv in transformed] + [name(d) for d in model.deterministics])
    all_outs = model.unobserved_value_vars
    assert len(all_outs) == len(names_all), (len(all_outs), len(names_all))
    outs = [o for o, n in zip(all_outs, names_all) if n is not None]
    names = [n for n in names_all if n is not None]
    f = pytensor.function(vv, outs, on_unused_input="ignore")
    shapes = value_shapes(model)
    sizes = [int(np.prod(s)) if s else 1 for s in shapes]
    nc, nd = U.shape[:2]
    acc = {n: [] for n in names}
    for c in range(nc):
        for t in range(nd):
            x, parts, i = U[c, t], [], 0
            for n_, shp in zip(sizes, shapes):
                parts.append(x[i:i + n_].reshape(shp))
                i += n_
            for n, val in zip(names, f(*parts)):
                acc[n].append(np.asarray(val))
    post = {n: np.stack(v).reshape((nc, nd) + np.asarray(v[0]).shape) for n, v in acc.items()}
    stats = {"diverging": np.array([c["diverging"] for c in raw["chains"]], dtype=bool),
             "n_steps": np.array([c["n_steps"] for c in raw["chains"]], dtype=np.int64)}
    dt = arviz_base.from_dict({"posterior": post, "sample_stats": stats})
    dt.attrs["sampling_time"] = raw["sample_seconds"]
    dt.attrs["sampler"] = "mojo-nuts (nuts-rs 0.18.3)"
    return dt
