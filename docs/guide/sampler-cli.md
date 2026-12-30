# The mojo-nuts sampler

`mojo-nuts` is the program that does the sampling. `sample()` runs it for you, so you only
need this page if you want to call it directly: from the command line, from another language,
or to sample a compiled model without Python.

It is a small Rust program (`sampler/`) that loads a compiled model library and samples it
with [nuts-rs](https://github.com/pymc-devs/nuts-rs) 0.18.3, the same NUTS core, and the same
version, that nutpie 0.16.11 uses.

## Settings

The settings are nutpie's `PyNutsSettings.Diag` defaults: a diagonal, gradient-based mass
matrix adaptation, maxdepth 10, target accept 0.8, max energy error 1000, and the same
adaptation windows. A test (`tests/test_nuts.py::test_settings_match_nutpie_defaults`) asserts
that the serialized settings equal nutpie's, apart from chains, tune, draws and seed.

`--mass-matrix low-rank` switches to nutpie's `PyNutsSettings.LowRank` defaults instead (a
low-rank plus diagonal mass matrix, what `nutpie.sample(..., low_rank_modified_mass_matrix=True)`
uses), checked the same way by `test_low_rank_settings_match_nutpie_defaults`. It can help on
posteriors with strong correlations. `--mass-matrix draw` keeps the diagonal defaults but
estimates the mass matrix from the draw variance only, as PyMC and Stan do (nutpie's
`adaptation="draw_diag"`; checked by `test_rust_driver_draw_mass_matrix_is_nutpie_draw_diag`).
Use it for flat exponential tails, where the default estimate blows up (#29). nuts-rs 0.18.3 has no dense mass matrix and no
normalizing-flow adaptation here, so neither is offered. `--maxdepth` and `--max-energy-error`
change the matching nuts-rs settings; the adaptation windows are nutpie's and not exposed.

Starting points: with `--init FILE`, each chain starts at the point in `FILE` plus
uniform(-J, J) jitter (`--init-jitter J`, default 1), redrawn up to 10 times while the
log-probability is not finite; this is `pm.sample`'s default start, and what `sample()` passes
from PyMC's initial point (with `initvals` applied, if given). Without `--init`, every
coordinate starts uniform in (-2, 2).

For diagonal NUTS, `--init-per-chain` changes the layout of the `--init` file.
Write one unconstrained point per chain, in chain order, as a row-major array of
shape `(chains, dim)`. The sampler applies jitter independently to each row.
The flag requires `--mass-matrix diag` or `draw` and is unavailable with `--gibbs`.

`sample()` passes `random_seed` (or `seed`) as `--seed` when it is an int; a NumPy
Generator, a sequence of ints or `None` is first turned into one int. The other `pm.sample`
arguments `sample()` accepts (`var_names`, `idata_kwargs`, convergence checks, ...) act on
the result in Python and do not change the command line.

## Options

| Option | Default | Meaning |
|---|---|---|
| `--lib PATH` | required | Shared library exporting `<NAME>_dim` and `<NAME>_logp_grad` |
| `--model NAME` | required | Symbol prefix in the library |
| `--data FILE` | none | Little-endian float64 data buffer (from `compile_model_capi`) |
| `--chains N` | 4 | Number of chains |
| `--tune N` | 1000 | Warmup draws per chain |
| `--draws N` | 1000 | Post-warmup draws per chain |
| `--seed N` | 1 | Base random seed |
| `--cores N` | chains | Worker threads |
| `--out FILE` | stdout | Where to write the JSON result |
| `--draws-out FILE` | off | Write unconstrained draws to a new binary file and keep statistics in JSON |
| `--target-accept X` | 0.8 | Step-size adaptation target; higher means smaller steps and fewer divergences |
| `--maxdepth N` | 10 | Maximum tree depth (1 to 30): at most about 2^N leapfrog steps per draw |
| `--max-energy-error X` | 1000 | Energy error above which a trajectory counts as divergent |
| `--mass-matrix M` | `diag` | `diag` (nutpie's default, `sqrt(var(draws) / var(gradients))`), `draw` (diagonal from `var(draws)`, as PyMC and Stan; for flat exponential tails, see [Troubleshooting](troubleshooting.md)) or `low-rank` mass-matrix adaptation |
| `--init FILE` | none | Little-endian float64 starting point, `dim` values, unconstrained space |
| `--init-per-chain` | off | Read `chains` consecutive starting points from `--init` |
| `--init-jitter J` | 1 | Jitter half-width around `--init`; 0 starts every chain exactly there |
| `--gibbs` | off | [Finite discrete updates](discrete.md) for a mixed CPU library and its own packed data |
| `--repeat N` | 1 | Sample N times in-process (seeds `seed .. seed+N-1`); all timings go to `repeat_seconds` |
| `--bench-evals N` | none | Time N logp + gradient evaluations at `x = 0.1` and exit |
| `--help` | | Print usage |

## Output

| Field | Meaning |
|---|---|
| `dim` | Parameter dimension |
| `chains[i].draws` | Post-warmup draws, row-major `(n_draws, dim)`, unconstrained space |
| `chains[i].diverging`, `chains[i].n_steps` | Per post-warmup draw |
| `chains[i].stats` | More per post-warmup draw statistics, see below |
| `chains[i].divergences`, `n_steps_draws`, `n_steps_total`, `step_size` | Per-chain summaries |
| `sample_seconds` | Wall time from sampler start to finished traces |
| `grad_evals` | Total leapfrog steps over all chains, warmup + draws |
| `settings` | The nuts-rs settings used, serialized |

With `--draws-out`, the JSON `draws` arrays are empty. Read the separate file as
little-endian float64 with no header and shape `(chains, draws, dim)` in C order.
The file must be new and distinct from `--out`. Use both files only after a successful
exit. The sampler still collects draws in memory. This option reduces the memory
needed to transfer them to Python.

The Python wrapper selects this format for continuous traces with at least one
million scalar values. It checks the chain counts, shapes and byte length before
building the trace. Older drivers can still supply inline draws. Gibbs sampling
and `return_raw=True` keep the inline format.

For the default inline JSON, `pytensor_mojo.sample.raw_to_datatree(model, result)` maps the draws back to the constrained
space and returns an ArviZ `DataTree`. Its `sample_stats` group holds `diverging`, `n_steps`
and every field of `chains[i].stats`, one value per draw.

For `--gibbs`, the library dimension and `--init` count continuous coordinates only.
The JSON dimension includes the discrete coordinates appended to each continuous draw.
The Python `sample` wrapper restores model order before returning raw draws or converting
to a DataTree. The driver reports its mixed settings with `settings.sampler = "nuts_gibbs"`.
See the [mixed model ABI](c-abi.md#mixed-cpu-models).

### Per-draw statistics

`chains[i].stats` uses the names `pm.sample` gives these statistics in its `sample_stats`,
so ArviZ's energy plot and BFMI work on the result. The nuts-rs name is in brackets where it
differs.

| Field | dtype in `sample_stats` | Meaning |
|---|---|---|
| `lp` [`logp`] | float64 | Log density at the draw, unconstrained space (Jacobian included) |
| `energy` | float64 | Hamiltonian at the draw; used by the energy plot and BFMI |
| `energy_error` | float64 | Energy change from the start of the trajectory to the draw |
| `max_energy_error` | float64 | Largest absolute energy change within the trajectory |
| `acceptance_rate` [`mean_tree_accept`] | float64 | Mean acceptance probability over the trajectory |
| `step_size` | float64 | Step size used for the draw (nuts-rs jitters it around `step_size_bar`) |
| `step_size_bar` | float64 | Adapted (dual-averaging) step size |
| `tree_depth` [`depth`] | int64 | Number of completed tree doublings |
| `reached_max_treedepth` [`maxdepth_reached`] | bool | The trajectory stopped at `--maxdepth` |
| `index_in_trajectory` | int64 | Position of the draw in its trajectory |

`diverging` is bool and `n_steps` int64 (`pm.sample` stores `n_steps` as float64). nuts-rs
counts `tree_depth` as completed doublings, so a draw can take up to `2^(tree_depth+1) - 1`
leapfrog steps (the last, rejected doubling included), where PyMC's bound is
`2^tree_depth - 1`. PyMC's `largest_eigval`, `smallest_eigval` and timing statistics have no
nuts-rs counterpart and are not reported.

## Measuring trace collection

The default diagonal and draw-based mass matrices use the nuts-rs chain interface
directly. Each chain has an independent seeded stream. The driver discards warmup
positions, counts their leapfrog steps and writes each retained position and its
diagnostics directly to the output buffers. Low-rank sampling still uses the
nuts-rs Arrow trace collector.

Compare both collectors on eight schools from the repository root.

```bash
pixi run --locked build
cargo test --release --manifest-path sampler/Cargo.toml --test es8 compare_collection -- --ignored --nocapture
```

The test alternates execution order, discards a warmup pair, and compares all draws,
statistics, guard counts and gradient counts on 15 seed pairs. It reports the median
and range for four chains with 1,000 warmup and 1,000 retained draws per chain.
The timer excludes JSON serialization and Python conversion.
