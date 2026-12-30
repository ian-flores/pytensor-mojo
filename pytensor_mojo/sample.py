"""Sample a PyMC model end to end: compile to Mojo, run mojo-nuts, return an ArviZ DataTree.

```python
from pytensor_mojo.sample import sample
idata = sample(model, chains=4, tune=1000, draws=1000, random_seed=1)
```

``sample`` takes ``pm.sample``'s arguments, so ``with model: sample(draws=..., random_seed=...)``
works where ``pm.sample(...)`` did (see its docstring for what is ignored or rejected).
"""
from __future__ import annotations

import json
import os
import pathlib
import re
import subprocess
import tempfile

import numpy as np

from ._paths import find_sampler
from .ndlinker import compile_model_capi, value_shapes

__all__ = ["STAT_DTYPES", "find_sampler", "initial_point", "raw_to_datatree", "sample"]

# Pack traces from 256 KiB up, including four 1,000-draw Eight Schools chains.
# The raw result API keeps its list representation.
_BINARY_DRAW_VALUES = 32_768

INITS = ("jitter+adapt_diag", "adapt_diag", "uniform")
MASS_MATRICES = ("diag", "draw", "low_rank")

# mojo-nuts per-draw statistics (already under pm.sample's names) and their pm.sample dtypes.
# n_steps stays int64 (pm.sample: float64, nutpie: uint64): it counts leapfrog steps.
STAT_DTYPES = {
    "diverging": bool,
    "n_steps": np.int64,
    "lp": np.float64,
    "energy": np.float64,
    "energy_error": np.float64,
    "max_energy_error": np.float64,
    "acceptance_rate": np.float64,
    "step_size": np.float64,
    "step_size_bar": np.float64,
    "tree_depth": np.int64,
    "reached_max_treedepth": bool,
    "index_in_trajectory": np.int64,
}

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


class _Unset:
    def __repr__(self):
        return "<unset>"


_UNSET = _Unset()

# pm.sample arguments that have no counterpart here, with their pm.sample defaults. A
# non-default value is accepted and ignored with a UserWarning naming the argument.
_IGNORED_DEFAULTS = {
    "progressbar_theme": None,
    "jitter_max_retries": 10,
    "n_init": 200_000,
    "mp_ctx": None,
    "blas_cores": "auto",
    "backend": None,
    "compile_kwargs": None,
    "keep_warning_stat": False,
}
_IGNORED_WHY = {
    "progressbar_theme": "mojo-nuts shows no progress bar",
    "jitter_max_retries": "mojo-nuts always redraws the jitter up to 10 times",
    "n_init": "it only applies to ADVI initialization, which is not available",
    "mp_ctx": "chains run on threads inside mojo-nuts",
    "blas_cores": "the generated kernel does not call BLAS through PyTensor",
    "backend": "the model is always compiled to Mojo",
    "compile_kwargs": "the model is always compiled to Mojo",
    "keep_warning_stat": "mojo-nuts has no 'warning' statistic",
}
# NUTS options accepted in nuts={...} / nuts_sampler_kwargs / **kwargs (pm.sample spellings
# on the left).
_NUTS_KEYS = {"target_accept": "target_accept", "max_treedepth": "maxdepth",
              "maxdepth": "maxdepth", "max_energy_error": "max_energy_error",
              "mass_matrix": "mass_matrix", "mass_matrix_guard": "mass_matrix_guard"}
_DEFAULTS = {"target_accept": 0.8, "maxdepth": 10, "max_energy_error": 1000.0, "mass_matrix": "diag",
             "mass_matrix_guard": 1e6}


def _resolve_seed(random_seed, seed) -> int:
    """One non-negative base seed for mojo-nuts from pm.sample's ``random_seed`` or ``seed``."""
    if random_seed is not _UNSET and seed is not _UNSET:
        raise ValueError("pass either random_seed or seed (an alias), not both")
    value = seed if seed is not _UNSET else random_seed
    if value is _UNSET:
        return 1                                  # the default before random_seed existed
    if isinstance(value, np.random.RandomState):
        raise TypeError("random_seed: legacy np.random.RandomState is not supported (as in pm.sample)")
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"random_seed must be an int, a Generator, a sequence of ints or None, got {value!r}")
    if isinstance(value, (int, np.integer)):
        if value < 0:
            raise ValueError(f"random_seed must be >= 0, got {value!r}")
        return int(value)
    if value is None or isinstance(value, (np.random.Generator, np.random.SeedSequence, list, tuple,
                                           np.ndarray)):
        rng = value if isinstance(value, np.random.Generator) else np.random.default_rng(value)
        return int(rng.integers(2**62))
    raise TypeError(f"random_seed must be an int, a Generator, a sequence of ints or None, got {value!r}")


def _nuts_options(explicit, nuts, nuts_sampler_kwargs, kwargs):
    """Merge NUTS options given as arguments, in ``nuts=``, ``nuts_sampler_kwargs=`` or **kwargs."""
    if nuts is not None and nuts_sampler_kwargs is not None:
        raise ValueError("Cannot pass both `nuts_sampler_kwargs` and `nuts=`. Use `nuts=` only.")
    extra = dict(nuts if nuts is not None else nuts_sampler_kwargs or {})
    unknown = sorted(k for k in kwargs if k not in _NUTS_KEYS)
    if unknown:
        raise TypeError(f"sample() got unexpected keyword arguments: {', '.join(unknown)}")
    opts = {k: v for k, v in explicit.items() if v is not None}
    ignored = []
    for src in (extra, kwargs):
        for k, v in src.items():
            if k not in _NUTS_KEYS:
                ignored.append(k)
                continue
            key = _NUTS_KEYS[k]
            if key in opts and opts[key] != v:
                raise ValueError(f"`{key}` was given twice ({opts[key]!r} and {v!r} as `{k}`)")
            opts[key] = v
    if ignored:
        import warnings
        warnings.warn(f"NUTS options {sorted(ignored)} are not supported by mojo-nuts and are ignored; "
                      f"supported: {sorted(set(_NUTS_KEYS))}", UserWarning, stacklevel=3)
    return {k: opts.get(k, d) for k, d in _DEFAULTS.items()}


def _needs_freeze(model) -> bool:
    """True when the model holds shared variables (pm.Data, mutable dim lengths)."""
    from pytensor.compile.sharedvalue import SharedVariable
    return any(isinstance(v, SharedVariable)
               for v in list(model.data_vars) + list(model.dim_lengths.values()))


def _start_point(model, initvals) -> np.ndarray:
    """PyMC's initial point with ``initvals`` overrides, as the flat unconstrained vector."""
    if initvals is None:
        return initial_point(model)
    from pymc.blocking import DictToArrayBijection
    from pymc.initial_point import make_initial_point_fn
    ip = make_initial_point_fn(model=model, overrides=initvals, jitter_rvs=set(),
                               return_transformed=True)(0)
    return DictToArrayBijection.map({v.name: ip[v.name] for v in model.value_vars}).data.astype("<f8")


def sample(model=None, draws: int = 1000, *, tune: int | None = 1000, chains: int | None = 4,
           cores: int | None = None, random_seed=_UNSET, seed=_UNSET,
           target_accept: float | None = None, init: str = "jitter+adapt_diag", initvals=None,
           var_names=None, idata_kwargs: dict | None = None, progressbar=True, quiet: bool = False,
           compute_convergence_checks: bool = True, return_inferencedata: bool = True,
           discard_tuned_samples: bool = True, step=None, callback=None, trace=None,
           nuts: dict | None = None, nuts_sampler_kwargs: dict | None = None,
           nuts_sampler: str | None = None, maxdepth: int | None = None,
           max_energy_error: float | None = None, mass_matrix: str | None = None,
           mass_matrix_guard: float | bool | None = None, name: str | None = None, return_raw: bool = False,
           progressbar_theme=None, jitter_max_retries: int = 10, n_init: int = 200_000,
           mp_ctx=None, blas_cores="auto", backend=None, compile_kwargs=None,
           keep_warning_stat: bool = False, device: str = "cpu", gpu_dtype: str | None = None,
           discrete: str | None = None, **kwargs):
    """Compile ``model`` with ``ndcodegen`` and sample it with ``mojo-nuts``.

    Takes ``pm.sample``'s arguments, so an existing call switches by changing the function:
    ``pm.sample(draws=500, random_seed=1, var_names=["mu"])`` becomes
    ``sample(draws=500, random_seed=1, var_names=["mu"])`` (inside the model context, or with
    ``model=``). Arguments that only make sense for PyMC's own sampler are accepted and
    ignored with a warning, or rejected with a message, as ``pm.sample`` itself does for
    ``nuts_sampler="nutpie"``. PyMC 6.4 has no way to register a new ``nuts_sampler`` name,
    so ``pm.sample(nuts_sampler="mojo")`` is not available.

    Parameters
    ----------
    model : pymc.Model, optional
        Model to sample; defaults to the model on the context stack (as ``pm.sample``). Free
        variables need static shapes once ``pm.Data`` and dims are frozen (done here).
        An int in this position is taken as ``draws``, as in ``pm.sample(500)``.
    draws : int
        Post-warmup draws per chain (default 1000).
    tune : int
        Warmup draws per chain (default 1000; ``None`` also means 1000).
    chains : int
        Number of chains (default 4). ``None`` follows ``pm.sample``: ``max(2, cores)``.
    cores : int, optional
        Worker threads; defaults to ``chains``.
    random_seed : int, Generator, sequence of int or None
        Base random seed. An int is passed to mojo-nuts as is; a Generator, sequence or
        ``None`` (fresh entropy) is turned into one int. When neither ``random_seed`` nor
        ``seed`` is given the seed is 1, so a call without a seed is reproducible (unlike
        ``pm.sample``). The seed used is stored in the ``random_seed`` attribute.
    seed : int
        Alias of ``random_seed`` (the name used before); pass one or the other.
    target_accept : float
        Target acceptance rate for step-size adaptation (default 0.8, as in nutpie and
        ``pm.sample``).
    init : {"jitter+adapt_diag", "auto", "adapt_diag", "uniform"}
        Starting points, in the unconstrained space. ``"jitter+adapt_diag"`` (default, as in
        ``pm.sample``; ``"auto"`` is the same): PyMC's initial point plus uniform(-1, 1)
        jitter per chain, redrawn up to 10 times while logp is not finite. ``"adapt_diag"``:
        PyMC's initial point without jitter. ``"uniform"``: every coordinate uniform in
        (-2, 2), the behaviour before rev 0.2. The mass matrix is adapted in every case (see
        ``mass_matrix``). Other ``pm.sample`` inits (ADVI, ``adapt_full``) are rejected.
    initvals : dict or sequence of dicts, optional
        Initial values by variable name (constrained space), as in ``pm.sample``; they
        replace PyMC's initial point for those variables, and jitter is still added with
        ``init="jitter+adapt_diag"``. Use one dict for all chains or one dict per chain
        in chain order. A None entry uses PyMC's initial point. Per-chain starts require
        diagonal adaptation (``diag`` or ``draw``) and continuous variables.
    var_names : list of str, optional
        Keep only these variables in ``posterior`` (free variables and deterministics).
    idata_kwargs : dict, optional
        ``log_likelihood=True`` (or a list of observed names) adds a ``log_likelihood`` group
        computed with ``pm.compute_log_likelihood``; ``include_transformed=True`` adds the
        unconstrained values (``sigma_log__``) to ``posterior``; ``coords`` / ``dims`` update
        the model's. Other keys are ignored with a warning.
    progressbar : bool or str
        Accepted for compatibility; mojo-nuts shows no progress bar.
    quiet : bool
        Do not log the convergence warnings.
    compute_convergence_checks : bool
        After sampling, check R-hat, effective sample size, divergences and tree depth with
        PyMC's own checks and log the same warnings as ``pm.sample`` (default True).
    return_inferencedata : bool
        Must be True: like PyMC's other external samplers, there is no ``MultiTrace``.
    discard_tuned_samples : bool
        Must be True: mojo-nuts does not return warmup draws.
    step, callback, trace
        ``step`` is ignored with a warning; ``callback`` and ``trace`` are rejected, as
        ``pm.sample`` does with ``nuts_sampler="nutpie"``.
    nuts, nuts_sampler_kwargs : dict, optional
        NUTS options as in ``pm.sample(nuts={...})``: ``target_accept``, ``max_treedepth``
        (or ``maxdepth``), ``max_energy_error``, ``mass_matrix``. Other keys are ignored with
        a warning. The same options may be given as keyword arguments.
    nuts_sampler : {None, "mojo"}
        Accepted so a ``pm.sample`` call can be reused unchanged; any other value is rejected.
    maxdepth : int
        Maximum tree depth (default 10, as in nutpie and ``pm.sample``): at most about
        ``2**maxdepth`` leapfrog steps per draw. Draws that hit it have
        ``reached_max_treedepth`` set.
    max_energy_error : float
        Energy error above which a trajectory counts as divergent (default 1000, as in nutpie
        and ``pm.sample``).
    mass_matrix : {"diag", "draw", "low_rank"}
        Mass-matrix adaptation. ``"diag"`` (default): diagonal, nutpie's default, estimated
        as ``sqrt(var(draws) / var(gradients))``, with a guard: on posteriors with flat,
        exponential tails in the unconstrained space (log-scale rates under
        ``Gamma(0.01, 0.01)`` priors with little data) the gradient is nearly constant and
        that estimate blows up, freezing the chains (issue #29). When an update's estimate
        exceeds the draw variance by more than 1e6 times in some coordinate (it can never
        exceed it in the population), that chain switches to the draw-variance estimate for
        the rest of warmup. Chains that never trip it sample exactly as nutpie's ``Diag``;
        ``sample_stats.attrs["mass_matrix_guard_fallback_chains"]`` counts those that did.
        ``"draw"``: diagonal from the draw variance only, as PyMC's and Stan's NUTS (nutpie's
        ``adaptation="draw_diag"``), for the whole warmup.
        ``"low_rank"``: nutpie's low-rank plus diagonal adaptation
        (``nutpie.sample(..., low_rank_modified_mass_matrix=True)``), for posteriors with
        strong correlations. A dense mass matrix is not available (nuts-rs 0.18.3 has none).
    mass_matrix_guard : float or False
        The guard ratio of ``mass_matrix="diag"`` (default 1e6); ``False`` turns the guard
        off, giving nutpie's unguarded estimate (same draws as nutpie for the same settings).
    name : str, optional
        Symbol prefix for the generated library (default derived from the model name).
    device : {"cpu", "gpu"}
        ``"gpu"`` (experimental) evaluates the model's long data loops on the GPU: the data
        stays on the device and each logp-and-gradient call launches one kernel per loop. It
        pays off from roughly 100,000 rows per loop on an NVIDIA GPU; below that the fixed
        cost per call makes it slower than the CPU. Models whose loops cannot move
        (``pytensor_mojo.gpucodegen`` says why) raise ``NotImplementedError``. Chains share
        the device, one evaluation at a time.
    gpu_dtype : {"float32", "float64"}, optional
        Precision of the device arithmetic with ``device="gpu"``. Default: ``"float64"``, and
        ``"float32"`` on Apple GPUs, which have no float64. Partial sums are always added in
        float64 on the host. ``"float32"`` is 2x to 3x faster on NVIDIA GPUs.
    discrete : {None, "gibbs"}
        Opt into experimental mixed CPU sampling. After each NUTS transition,
        draw each finite discrete coordinate from its full conditional, including
        during warmup. Uses a draw-based diagonal metric and dual averaging.
        With the default None, marginalize discrete variables before sampling.
    return_raw : bool
        Return the decoded JSON result of ``mojo-nuts`` (unconstrained draws) instead.
    progressbar_theme, jitter_max_retries, n_init, mp_ctx, blas_cores, backend, compile_kwargs, keep_warning_stat
        ``pm.sample`` arguments without a counterpart here: a non-default value is ignored
        with a warning.

    Returns
    -------
    xarray.DataTree
        Laid out like ``pm.sample``'s: ``posterior`` (constrained variables and
        deterministics, with the model's coords and dims), ``sample_stats``,
        ``observed_data`` and ``constant_data`` (when the model has them), and
        ``log_likelihood`` on request. ``sample_stats`` has one value per draw of
        ``diverging``, ``n_steps``, ``lp``, ``energy``, ``energy_error``,
        ``max_energy_error``, ``acceptance_rate``, ``step_size``, ``step_size_bar``,
        ``tree_depth``, ``reached_max_treedepth`` and ``index_in_trajectory``, under
        ``pm.sample``'s names (see ``STAT_DTYPES``). ``posterior`` and ``sample_stats`` carry
        ``sampling_time`` and ``tuning_steps`` attributes as in ``pm.sample``; the root
        carries ``sampling_time``, ``sampler`` and ``random_seed``.
    """
    import warnings

    import pymc as pm

    if isinstance(model, (int, np.integer)) and not isinstance(model, bool):
        if draws != 1000:
            raise TypeError("draws given twice (positionally and by keyword)")
        model, draws = None, int(model)
    model = pm.modelcontext(model)
    if nuts_sampler not in (None, "mojo"):
        raise ValueError(f"nuts_sampler={nuts_sampler!r}: this is pytensor-mojo's sampler; pass "
                         "nuts_sampler=None or 'mojo', or call pm.sample for other samplers")
    if init == "auto":
        init = "jitter+adapt_diag"
    if init not in INITS:
        raise ValueError(f"init must be one of {INITS + ('auto',)}, got {init!r}")
    if not return_inferencedata:
        raise ValueError("return_inferencedata=False is not supported: mojo-nuts returns an "
                         "ArviZ DataTree only (as pm.sample's other external samplers)")
    if not discard_tuned_samples:
        raise ValueError("discard_tuned_samples=False is not supported: mojo-nuts does not "
                         "return warmup draws")
    if trace is not None:
        raise ValueError("a custom `trace` backend is not supported by mojo-nuts")
    if callback is not None:
        raise ValueError("`callback` is not supported: mojo-nuts does not call back per draw")
    if step is not None:
        warnings.warn("the `step` argument is ignored: mojo-nuts always uses NUTS",
                      UserWarning, stacklevel=2)
    given = {"progressbar_theme": progressbar_theme, "jitter_max_retries": jitter_max_retries,
                 "n_init": n_init, "mp_ctx": mp_ctx, "blas_cores": blas_cores, "backend": backend,
                 "compile_kwargs": compile_kwargs, "keep_warning_stat": keep_warning_stat}
    for k, v in given.items():
        if v is not _IGNORED_DEFAULTS[k] and v != _IGNORED_DEFAULTS[k]:
            warnings.warn(f"`{k}` is ignored by pytensor-mojo: {_IGNORED_WHY[k]}",
                          UserWarning, stacklevel=2)
    opts = _nuts_options({"target_accept": target_accept, "maxdepth": maxdepth,
                              "max_energy_error": max_energy_error, "mass_matrix": mass_matrix,
                              "mass_matrix_guard": mass_matrix_guard},
                         nuts, nuts_sampler_kwargs, kwargs)
    target_accept, maxdepth = opts["target_accept"], opts["maxdepth"]
    max_energy_error, mass_matrix = opts["max_energy_error"], opts["mass_matrix"]
    if mass_matrix not in MASS_MATRICES:
        raise ValueError(f"mass_matrix must be one of {MASS_MATRICES}, got {mass_matrix!r}")
    guard = opts["mass_matrix_guard"]
    if guard is True:
        guard = _DEFAULTS["mass_matrix_guard"]
    if guard is not False and not (isinstance(guard, (int, float, np.number)) and guard >= 1):
        raise ValueError(f"mass_matrix_guard must be a ratio >= 1 or False, got {guard!r}")
    if not (isinstance(maxdepth, (int, np.integer)) and 1 <= maxdepth <= 30):
        raise ValueError(f"maxdepth must be an integer in [1, 30], got {maxdepth!r}")
    if not max_energy_error > 0:
        raise ValueError(f"max_energy_error must be > 0, got {max_energy_error!r}")
    if not 0 < target_accept < 1:
        raise ValueError(f"target_accept must be in (0, 1), got {target_accept!r}")
    if tune is None:
        tune = 1000
    if chains is None:
        chains = max(2, cores or min(4, os.cpu_count() or 1))
    if isinstance(initvals, (list, tuple)):
        if len(initvals) != chains:
            raise ValueError(f"per-chain initvals must have {chains} entries, got {len(initvals)}")
        for i, iv in enumerate(initvals):
            if iv is not None and not isinstance(iv, dict):
                raise TypeError(f"initvals[{i}] must be a dict or None")
        if all(iv is None for iv in initvals):
            initvals = None
        elif mass_matrix == "low_rank" or discrete == "gibbs":
            raise ValueError("per-chain initvals require continuous diagonal NUTS. "
                             "Pass a single dict for low_rank or Gibbs")
    if initvals is not None and init == "uniform":
        raise ValueError("initvals cannot be combined with init='uniform'")
    idata_kwargs = dict(idata_kwargs or {})
    log_likelihood = idata_kwargs.pop("log_likelihood", False)
    include_transformed = idata_kwargs.pop("include_transformed", False)
    coords, dims = idata_kwargs.pop("coords", None), idata_kwargs.pop("dims", None)
    if idata_kwargs:
        warnings.warn(f"`idata_kwargs` keys {sorted(idata_kwargs)} are ignored by pytensor-mojo",
                      UserWarning, stacklevel=2)
    del progressbar                               # accepted; mojo-nuts has no progress bar
    base_seed = _resolve_seed(random_seed, seed)

    discrete_names = [v.name for v in model.free_RVs if v.dtype.startswith(("int", "uint", "bool"))]
    if discrete not in (None, "gibbs"):
        raise ValueError("discrete must be None or 'gibbs'")
    if discrete_names and discrete is None:
        raise NotImplementedError(
            f"discrete parameters are not supported: {', '.join(discrete_names)}. NUTS needs "
            "continuous parameters; marginalize, opt into discrete='gibbs' for finite support, "
            "or use pm.sample")
    if discrete == "gibbs":
        if device != "cpu":
            raise NotImplementedError("Gibbs sampling requires device='cpu'")
        if mass_matrix == "low_rank" or mass_matrix_guard is not None:
            raise ValueError("Gibbs uses draw-based diagonal adaptation without a mass-matrix guard")
        mass_matrix = "draw"

    # pm.Data and mutable dims are shared variables, which the generated kernel cannot take
    # as inputs: sample a frozen copy (same names), and read data/coords from the original.
    cmodel = model
    if _needs_freeze(model):
        from pymc.model.transform.optimization import freeze_dims_and_data
        cmodel = freeze_dims_and_data(model)
    if var_names is not None:
        var_names = [var_names] if isinstance(var_names, str) else list(var_names)
        known = set(cmodel.named_vars)
        missing = [v for v in var_names if v not in known]
        if missing:
            raise ValueError(f"var_names not in the model: {missing}")

    sym = name or _symbol(cmodel)
    layout = None
    if discrete == "gibbs":
        from .discrete import compile_mixed
        so, data, dim, layout = compile_mixed(cmodel, sym)
        x0 = layout.set_start(data, _start_point(cmodel, initvals))
    elif device == "gpu":
        import sys

        from .gpucodegen import compile_model_gpu
        gpu_dtype = gpu_dtype or ("float32" if sys.platform == "darwin" else "float64")
        sym = f"{sym}_gpu_{gpu_dtype}"
        so, data, dim, _ = compile_model_gpu(cmodel, sym, gpu_dtype)
    elif device == "cpu":
        so, data, dim, _ = compile_model_capi(cmodel, sym)
    else:
        raise ValueError(f"device must be 'cpu' or 'gpu', got {device!r}")
    with tempfile.TemporaryDirectory() as d:
        dp = pathlib.Path(d) / "data.f64"
        out = pathlib.Path(d) / "out.json"
        np.ascontiguousarray(data, dtype="<f8").tofile(dp)
        cmd = [str(find_sampler()), "--lib", str(so), "--model", sym, "--data", str(dp),
               "--chains", str(chains), "--tune", str(tune), "--draws", str(draws),
               "--seed", str(base_seed), "--cores", str(cores or chains), "--out", str(out),
               "--target-accept", repr(float(target_accept))]
        binary = not return_raw and layout is None and dim * draws * chains >= _BINARY_DRAW_VALUES
        draws_file = pathlib.Path(d) / "draws.f64"
        if binary:
            cmd += ["--draws-out", str(draws_file)]
        if layout is not None:
            cmd += ["--gibbs"]
        if maxdepth != 10:
            cmd += ["--maxdepth", str(int(maxdepth))]
        if max_energy_error != 1000.0:
            cmd += ["--max-energy-error", repr(float(max_energy_error))]
        if mass_matrix != "diag":
            cmd += ["--mass-matrix", {"draw": "draw", "low_rank": "low-rank"}[mass_matrix]]
        if guard is False:
            cmd += ["--mass-matrix-guard", "off"]
        elif guard != _DEFAULTS["mass_matrix_guard"]:
            cmd += ["--mass-matrix-guard", repr(float(guard))]
        if init != "uniform":
            ip = pathlib.Path(d) / "init.f64"
            if isinstance(initvals, (list, tuple)):
                with ip.open("wb") as f:
                    for i, iv in enumerate(initvals):
                        point = _start_point(cmodel, iv)
                        if point.size != dim:
                            raise ValueError(f"initvals[{i}] has {point.size} values, kernel dim is {dim}")
                        if not np.isfinite(point).all():
                            raise ValueError(f"initvals[{i}] is not finite after transformation")
                        point.tofile(f)
                cmd += ["--init-per-chain"]
            else:
                if layout is None:
                    x0 = _start_point(cmodel, initvals)
                if x0.size != dim:
                    raise ValueError(f"initial point has {x0.size} values, kernel dim is {dim}")
                x0.tofile(ip)
            cmd += ["--init", str(ip), "--init-jitter", "1" if init == "jitter+adapt_diag" else "0"]
        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True)
        except subprocess.CalledProcessError as e:
            if layout is None:
                raise
            raise RuntimeError(f"mojo-nuts Gibbs sampling failed: {e.stderr.strip()}") from e
        raw = json.loads(out.read_text())
        if binary:
            _read_draws(raw, draws_file, chains, draws, dim)
        if layout is not None:
            if raw["settings"].get("sampler") != "nuts_gibbs":
                raise RuntimeError("This mojo-nuts binary lacks Gibbs support; rebuild the sampler")
            layout.restore(raw)
    if return_raw:
        return raw
    dt = raw_to_datatree(cmodel, raw, source_model=model, include_transformed=include_transformed,
                         coords=coords, dims=dims, tuning_steps=tune)
    dt.attrs["random_seed"] = base_seed
    dt.attrs["device"] = device if device == "cpu" else f"gpu ({gpu_dtype})"
    if log_likelihood:
        dt = pm.compute_log_likelihood(dt, var_names=None if log_likelihood is True else log_likelihood,
                                       model=model, extend_inferencedata=True, progressbar=False)
    if var_names is not None:
        keep = set(var_names)
        if include_transformed:
            keep |= {cmodel.rvs_to_values[cmodel[v]].name for v in var_names
                     if cmodel[v] in cmodel.rvs_to_transforms
                     and cmodel.rvs_to_transforms[cmodel[v]] is not None}
        post = dt["posterior"].to_dataset()
        dt["posterior"] = post[[v for v in post.data_vars if v in keep]]
    if compute_convergence_checks:
        from pymc.stats.convergence import log_warnings, run_convergence_checks
        warns = run_convergence_checks(dt, model)
        if not quiet:
            log_warnings(warns)
    return dt


def _read_draws(raw, path, chains, draws, dim):
    """Validate the driver response before handing a packed trace to ArviZ."""
    records = raw["chains"]
    if raw["dim"] != dim or len(records) != chains or any(c["n_draws"] != draws for c in records):
        raise ValueError("unexpected sampler trace shape")
    if not path.exists():
        # Older drivers ignore unknown flags and return all draws inline.
        if all(len(c["draws"]) == draws * dim for c in records):
            return
        raise ValueError("missing binary sampler draws")
    if any(len(c["draws"]) for c in records):
        raise ValueError("ambiguous inline and binary sampler draws")
    if path.stat().st_size != chains * draws * dim * 8:
        raise ValueError("incorrect binary sampler trace length")
    raw["_packed_draws"] = np.fromfile(path, dtype="<f8").reshape(chains, draws, dim)


def _batch_posterior(draws, inputs, shapes, outputs, names):
    """Handle only direct values and their PyTensor exp / sigmoid transforms.

    Match the actual output graph, not variable names or distribution classes.
    Return None for anything else, including transforms that couple coordinates.
    """
    import pytensor.tensor as pt
    from scipy.special import expit

    columns = {}
    start = 0
    for v, shape in zip(inputs, shapes, strict=True):
        end = start + int(np.prod(shape))
        columns[v] = draws[..., start:end].reshape(draws.shape[:2] + shape)
        start = end
    plan = []
    for out in outputs:
        if out in columns:
            plan.append((out, None))
            continue
        node = out.owner
        if node is None or (node.op is not pt.exp and node.op is not pt.sigmoid):
            return None
        x = node.inputs[0]
        if x not in columns or x.dtype != "float64" or out.dtype != "float64":
            return None
        plan.append((x, np.exp if node.op is pt.exp else expit))

    # Materialize independent arrays, just as stacking the pointwise outputs does.
    post = {}
    with np.errstate(over="ignore", under="ignore"):
        for name, (x, transform) in zip(names, plan, strict=True):
            if transform is None:
                post[name] = columns[x].astype(x.dtype, order="C", copy=True)
            else:
                post[name] = transform(columns[x].astype(x.dtype, copy=False))
    return post


def raw_to_datatree(model, raw, *, source_model=None, include_transformed: bool = False,
                    coords: dict | None = None, dims: dict | None = None,
                    tuning_steps: int | None = None):
    """Convert a mojo-nuts JSON result (unconstrained draws) to an ArviZ DataTree.

    Unconstrained draws are mapped back to the constrained space, and deterministics are
    evaluated, using ``model.unobserved_value_vars``. Direct values and simple exponential
    and sigmoid transforms are handled in batches, with a compiled point function
    for other graphs. Like ``pm.sample``, the result has ``posterior`` and ``sample_stats``
    with the model's coords and dims, plus ``observed_data`` and ``constant_data``.

    Parameters
    ----------
    model : pymc.Model
        The model that was sampled (its ``value_vars`` match the draws).
    raw : dict
        Decoded ``mojo-nuts`` JSON output.
    source_model : pymc.Model, optional
        Model to read coords, dims, observed and constant data from, when ``model`` is a
        frozen copy (``freeze_dims_and_data``) of it. Defaults to ``model``.
    include_transformed : bool
        Also put the unconstrained values of transformed variables (``sigma_log__``) in
        ``posterior``, as ``pm.sample(idata_kwargs={"include_transformed": True})``.
    coords, dims : dict, optional
        Update the model's coords and dims (as ``idata_kwargs`` in ``pm.sample``).
    tuning_steps : int, optional
        Stored as the ``tuning_steps`` attribute of ``posterior`` and ``sample_stats``.
    """
    import arviz_base
    import pytensor
    from pymc.backends.arviz import (
        coords_and_dims_for_inferencedata,
        find_constants,
        find_observations,
    )

    import pytensor_mojo

    dim = raw["dim"]
    U = raw.get("_packed_draws")
    if U is None:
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
    # The first block holds the value variables: unconstrained for transformed RVs (kept
    # only with include_transformed, under the value variable's name).
    names_all = ([(model.rvs_to_values[rv].name if include_transformed else None)
                  if model.rvs_to_transforms[rv] is not None else name(rv) for rv in model.free_RVs]
                 + [name(rv) for rv in transformed] + [name(d) for d in model.deterministics])
    all_outs = model.unobserved_value_vars
    assert len(all_outs) == len(names_all), (len(all_outs), len(names_all))
    outs = [o for o, n in zip(all_outs, names_all) if n is not None]
    names = [n for n in names_all if n is not None]
    shapes = value_shapes(model)
    post = _batch_posterior(U, vv, shapes, outs, names)
    if post is None:
        f = pytensor.function(vv, outs, on_unused_input="ignore")
        sizes = [int(np.prod(s)) if s else 1 for s in shapes]
        nc, nd = U.shape[:2]
        acc = {n: [] for n in names}
        for c in range(nc):
            for t in range(nd):
                x, parts, i = U[c, t], [], 0
                for v, n_, shp in zip(vv, sizes, shapes):
                    parts.append(x[i:i + n_].reshape(shp).astype(v.dtype, copy=False))
                    i += n_
                for n, val in zip(names, f(*parts)):
                    acc[n].append(np.asarray(val))
        post = {n: np.stack(v).reshape((nc, nd) + np.asarray(v[0]).shape) for n, v in acc.items()}
    # diverging and n_steps sit on each chain; the rest under "stats" (older mojo-nuts builds
    # wrote only the first two).
    per_chain = [{"diverging": c["diverging"], "n_steps": c["n_steps"], **c.get("stats", {})}
                 for c in raw["chains"]]
    stats = {k: np.array([pc[k] for pc in per_chain], dtype=dt)
             for k, dt in STAT_DTYPES.items() if all(k in pc for pc in per_chain)}
    src = model if source_model is None else source_model
    all_coords, all_dims = coords_and_dims_for_inferencedata(src)
    all_coords.update(coords or {})
    all_dims.update(dims or {})
    groups = {"posterior": post, "sample_stats": stats}
    for g, found in (("observed_data", find_observations(src)), ("constant_data", find_constants(src))):
        if found:
            groups[g] = {k: np.asarray(v) for k, v in found.items()}
    run = {"sampling_time": raw["sample_seconds"]}
    if tuning_steps is not None:
        run["tuning_steps"] = tuning_steps
    attrs = {g: arviz_base.make_attrs(run if g in ("posterior", "sample_stats") else None,
                                      inference_library=pytensor_mojo)
             for g in groups}
    guard = raw.get("mass_matrix_guard") or {}
    if guard.get("threshold") is not None:     # absent from older builds; None: guard unused
        attrs["sample_stats"]["mass_matrix_guard_fallback_chains"] = int(guard["fallback_chains"])
    dt = _trace_tree(groups, coords=all_coords, dims=all_dims,
                     sample_dims=["chain", "draw"], attrs=attrs)
    dt.attrs["sampling_time"] = raw["sample_seconds"]
    dt.attrs["sampler"] = "mojo-nuts (nuts-rs 0.18.3)"
    if raw.get("settings", {}).get("sampler") == "nuts_gibbs":
        dt.attrs["sampler"] += " + Gibbs"
    return dt


def _trace_tree(groups, *, coords, dims, sample_dims, attrs):
    """Build the shared chain/draw indexes once for all scalar sampler stats."""
    import arviz_base

    stats = groups["sample_stats"]
    # Preserve ArviZ semantics when a caller defines dimensions for a stat.
    if len(stats) < 2 or stats.keys() & dims.keys():
        return arviz_base.from_dict(groups, coords=coords, dims=dims, sample_dims=sample_dims, attrs=attrs)
    first = next(iter(stats))
    tree = arviz_base.from_dict({**groups, "sample_stats": {first: stats[first]}},
                                coords=coords, dims=dims, sample_dims=sample_dims, attrs=attrs)
    # ArviZ sets index origin, coordinates and group attributes on the first
    # variable. The other stats share its dimensions and need no alignment.
    group = tree["sample_stats"]
    group.dataset = group.to_dataset().assign(
        {k: (sample_dims, v) for k, v in stats.items() if k != first}
    )
    return tree
