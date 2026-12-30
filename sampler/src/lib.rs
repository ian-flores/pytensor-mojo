//! nuts-rs driver for Mojo models exported through a small C ABI.
//!
//! A model library (`lib<name>.dylib` on macOS, `lib<name>.so` on Linux) exports:
//!   int32_t <name>_dim(const double* data)
//!   int32_t <name>_logp_grad(const double* data, const double* x, double* grad, double* logp)
//! `logp_grad` returns 0 on success and nonzero if the point is invalid (recoverable).

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Result, anyhow};
use arrow::array::{Array, AsArray, RecordBatch};
use arrow::compute::cast;
use arrow::datatypes::{DataType, Float64Type};
use nuts_rs::{
    ArrowConfig, CpuLogpFunc, CpuMath, CpuMathError, DiagNutsSettings, LogpError,
    LowRankNutsSettings, Model, Sampler, SamplerWaitResult, Settings,
};
use nuts_storable::HasDims;

mod diagonal;
mod gibbs;
pub use gibbs::run_gibbs;
mod guard;
pub use guard::{DEFAULT_GUARD_RATIO, GuardStats, GuardedMath, SharedGuardStats};
use rand::{Rng, RngExt};
use serde::Serialize;
use thiserror::Error;

type DimFn = unsafe extern "C" fn(*const f64) -> i32;
type LogpGradFn = unsafe extern "C" fn(*const f64, *const f64, *mut f64, *mut f64) -> i32;
type GpuInitFn = unsafe extern "C" fn(*const f64) -> usize;
type GpuFreeFn = unsafe extern "C" fn(usize);

/// State of a model whose `logp_grad` runs on a GPU: the context handle returned by
/// `<name>_gpu_init`, and a lock, because one GPU context serves every chain.
struct GpuState {
    handle: usize,
    free: Option<GpuFreeFn>,
    lock: std::sync::Mutex<()>,
}

/// A loaded Mojo model: the library handle, the two symbols and the model data buffer.
pub struct MojoLib {
    _lib: libloading::Library,
    logp_grad: LogpGradFn,
    data: Vec<f64>,
    dim: usize,
    gpu: Option<GpuState>,
}

impl Drop for MojoLib {
    fn drop(&mut self) {
        if let Some(g) = &self.gpu
            && let Some(free) = g.free
        {
            // SAFETY: the handle came from this library's `_gpu_init` and is freed once.
            unsafe { free(g.handle) }
        }
    }
}

impl MojoLib {
    /// Load `path`, resolve `<name>_dim` and `<name>_logp_grad`, and bind `data`.
    ///
    /// A library that also exports `<name>_gpu_init(data) -> handle` keeps its data on a GPU:
    /// it is initialized once here, `logp_grad` then receives the handle in place of `data`,
    /// and calls from different chains are serialized. `<name>_gpu_free(handle)` is optional.
    pub fn load(path: &str, name: &str, data: Vec<f64>) -> Result<Self> {
        // SAFETY: loading a library we built ourselves; symbols have the documented ABI.
        unsafe {
            let lib = libloading::Library::new(path)?;
            let dim_fn: DimFn = *lib.get::<DimFn>(format!("{name}_dim").as_bytes())?;
            let logp_grad: LogpGradFn =
                *lib.get::<LogpGradFn>(format!("{name}_logp_grad").as_bytes())?;
            let dptr = if data.is_empty() {
                std::ptr::null()
            } else {
                data.as_ptr()
            };
            let dim = dim_fn(dptr);
            if dim <= 0 {
                return Err(anyhow!("{name}_dim returned {dim}"));
            }
            let gpu = match lib.get::<GpuInitFn>(format!("{name}_gpu_init").as_bytes()) {
                Ok(init) => {
                    let handle = (*init)(dptr);
                    if handle == 0 {
                        return Err(anyhow!("{name}_gpu_init failed (no GPU context?)"));
                    }
                    let free = lib
                        .get::<GpuFreeFn>(format!("{name}_gpu_free").as_bytes())
                        .ok()
                        .map(|f| *f);
                    Some(GpuState {
                        handle,
                        free,
                        lock: std::sync::Mutex::new(()),
                    })
                }
                Err(_) => None,
            };
            Ok(Self {
                _lib: lib,
                logp_grad,
                data,
                dim: dim as usize,
                gpu,
            })
        }
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Evaluate logp and gradient at `x`. Returns (status, logp).
    pub fn eval(&self, x: &[f64], grad: &mut [f64]) -> (i32, f64) {
        assert_eq!(x.len(), self.dim);
        assert_eq!(grad.len(), self.dim);
        let mut lp = 0.0f64;
        if let Some(g) = &self.gpu {
            let _one_at_a_time = g.lock.lock().unwrap_or_else(|e| e.into_inner());
            // SAFETY: as below; the handle stands in for the data pointer by the GPU ABI.
            let rc = unsafe {
                (self.logp_grad)(
                    g.handle as *const f64,
                    x.as_ptr(),
                    grad.as_mut_ptr(),
                    &mut lp,
                )
            };
            return (rc, lp);
        }
        let dptr = if self.data.is_empty() {
            std::ptr::null()
        } else {
            self.data.as_ptr()
        };
        // SAFETY: buffers have length dim as checked above; data outlives the call.
        let rc = unsafe { (self.logp_grad)(dptr, x.as_ptr(), grad.as_mut_ptr(), &mut lp) };
        (rc, lp)
    }
}

#[derive(Debug, Error)]
pub enum MojoLogpError {
    #[error("model returned status {0} (non-finite logp)")]
    BadPoint(i32),
}

impl LogpError for MojoLogpError {
    fn is_recoverable(&self) -> bool {
        true
    }
}

/// Per-chain logp function handed to nuts-rs.
///
/// Gradient evaluations are not counted here: a shared atomic counter across chains
/// caused measurable cache-line contention (the kernel is ~33 ns). Use the `n_steps`
/// sampler statistic instead, which is also what nutpie reports.
#[derive(Clone)]
pub struct MojoLogp {
    lib: Arc<MojoLib>,
}

impl HasDims for MojoLogp {
    fn dim_sizes(&self) -> HashMap<String, u64> {
        HashMap::from([
            ("unconstrained_parameter".to_string(), self.lib.dim as u64),
            ("dim".to_string(), self.lib.dim as u64),
        ])
    }
}

impl CpuLogpFunc for MojoLogp {
    type LogpError = MojoLogpError;
    type FlowParameters = ();
    type ExpandedVector = Vec<f64>;

    fn dim(&self) -> usize {
        self.lib.dim
    }

    fn logp(&mut self, x: &[f64], grad: &mut [f64]) -> Result<f64, Self::LogpError> {
        let (rc, lp) = self.lib.eval(x, grad);
        if rc != 0 {
            return Err(MojoLogpError::BadPoint(rc));
        }
        Ok(lp)
    }

    fn expand_vector<R: Rng + ?Sized>(
        &mut self,
        _rng: &mut R,
        array: &[f64],
    ) -> Result<Self::ExpandedVector, CpuMathError> {
        Ok(array.to_vec())
    }
}

/// How chains choose their starting point (unconstrained space).
#[derive(Clone, Debug)]
pub enum Init {
    /// Every coordinate uniform in (-2, 2), the original behaviour.
    Uniform,
    /// `point` plus uniform(-jitter, jitter) per coordinate, redrawn up to `max_retries`
    /// times while logp is not finite. With `point` = PyMC's initial point and jitter 1 this
    /// is pm.sample's default `jitter+adapt_diag` start. The diagonal driver in
    /// [`run_options`] also accepts one point per chain, concatenated in chain order.
    Jitter {
        point: Vec<f64>,
        jitter: f64,
        max_retries: usize,
    },
}

/// A logp function, a start strategy and the mass-matrix guard, as a nuts-rs [`Model`].
struct GuardedModel<F> {
    logp: F,
    init: Init,
    /// Guard ratio for the gradient-based diagonal estimate; `None` turns the guard off.
    guard: Option<f64>,
    guard_stats: SharedGuardStats,
}

impl<F> Model for GuardedModel<F>
where
    F: CpuLogpFunc<ExpandedVector = Vec<f64>> + Clone + Send + Sync + 'static,
{
    type Math<'model>
        = GuardedMath<F>
    where
        Self: 'model;

    fn math<R: Rng + ?Sized>(&self, _rng: &mut R) -> Result<Self::Math<'_>> {
        Ok(GuardedMath::new(
            CpuMath::new(self.logp.clone()),
            self.guard,
            self.guard_stats.clone(),
        ))
    }

    fn init_position<R: Rng + ?Sized>(&self, rng: &mut R, position: &mut [f64]) -> Result<()> {
        // The generic nuts-rs Model hook does not receive a chain ID.
        self.init_chain_position(rng, position, 0, 1)
    }
}

impl<F: CpuLogpFunc + Clone> GuardedModel<F> {
    fn init_chain_position<R: Rng + ?Sized>(
        &self,
        rng: &mut R,
        position: &mut [f64],
        id: usize,
        chains: usize,
    ) -> Result<()> {
        match &self.init {
            Init::Uniform => {
                for p in position.iter_mut() {
                    *p = rng.random_range(-2.0..2.0);
                }
            }
            Init::Jitter {
                point,
                jitter,
                max_retries,
            } => {
                let dim = position.len();
                let point = if point.len() == dim {
                    point.as_slice()
                } else if id < chains && dim.checked_mul(chains) == Some(point.len()) {
                    // Index by chain, including retries, regardless of which worker runs it.
                    &point[id * dim..(id + 1) * dim]
                } else {
                    return Err(anyhow!(
                        "init has {} values for {chains} chains with model dim {dim}",
                        point.len()
                    ));
                };
                let mut logp = self.logp.clone();
                let mut grad = vec![0.0; position.len()];
                for _ in 0..=*max_retries {
                    for (p, &c) in position.iter_mut().zip(point) {
                        *p = if *jitter > 0.0 {
                            c + rng.random_range(-*jitter..*jitter)
                        } else {
                            c
                        };
                    }
                    // A model error (MojoLogp: nonzero status) counts as an invalid point.
                    if let Ok(lp) = logp.logp(position, &mut grad)
                        && lp.is_finite()
                        && grad.iter().all(|g| g.is_finite())
                    {
                        break;
                    }
                }
            }
        }
        Ok(())
    }
}

#[derive(Serialize, Default)]
pub struct ChainOut {
    /// Post-warmup draws, row-major (draws, dim), unconstrained space.
    pub draws: Vec<f64>,
    pub n_draws: usize,
    pub divergences: u64,
    /// Leapfrog steps summed over post-warmup draws (one gradient each).
    pub n_steps_draws: u64,
    /// Leapfrog steps summed over warmup and draws.
    pub n_steps_total: u64,
    pub step_size: f64,
    /// Per post-warmup draw: whether the trajectory diverged.
    pub diverging: Vec<bool>,
    /// Per post-warmup draw: leapfrog steps.
    pub n_steps: Vec<u64>,
    /// Further per post-warmup draw statistics, under ArviZ / PyMC names.
    pub stats: DrawStats,
}

/// Per post-warmup draw sampler statistics, named as in `pm.sample`'s `sample_stats`
/// (nuts-rs name in brackets where it differs).
#[derive(Serialize, Default)]
pub struct DrawStats {
    /// Log density at the draw [logp].
    pub lp: Vec<f64>,
    /// Hamiltonian at the draw (for the energy plot and BFMI).
    pub energy: Vec<f64>,
    /// Energy change from the start of the trajectory to the draw.
    pub energy_error: Vec<f64>,
    /// Largest absolute energy change in the trajectory.
    pub max_energy_error: Vec<f64>,
    /// Mean Metropolis acceptance probability over the trajectory [mean_tree_accept].
    pub acceptance_rate: Vec<f64>,
    /// Step size used for the draw.
    pub step_size: Vec<f64>,
    /// Dual-averaging step size [step_size_bar].
    pub step_size_bar: Vec<f64>,
    /// Tree depth [depth].
    pub tree_depth: Vec<u64>,
    /// Whether the tree hit maxdepth [maxdepth_reached].
    pub reached_max_treedepth: Vec<bool>,
    /// Position of the draw in its trajectory.
    pub index_in_trajectory: Vec<i64>,
}

#[derive(Serialize)]
pub struct RunOut {
    pub dim: usize,
    pub chains: Vec<ChainOut>,
    /// Wall time from starting the sampler to having all traces, seconds.
    pub sample_seconds: f64,
    /// Leapfrog steps (= gradient evaluations) across chains, warmup + draws.
    pub grad_evals: u64,
    pub settings: serde_json::Value,
    /// Sampling wall times of all in-process repeats (first entry is this run).
    pub repeat_seconds: Vec<f64>,
    /// How often the mass-matrix guard replaced a gradient-based estimate (see [`guard`]).
    pub mass_matrix_guard: GuardStats,
}

/// Settings matching nutpie 0.16.11 `PyNutsSettings.Diag` defaults (checked via `as_dict()`).
pub fn nutpie_like_settings(chains: usize, tune: u64, draws: u64, seed: u64) -> DiagNutsSettings {
    let mut s = DiagNutsSettings {
        num_chains: chains,
        num_tune: tune,
        num_draws: draws,
        seed,
        maxdepth: 10,
        max_energy_error: 1000.0,
        ..Default::default()
    };
    s.adapt_options.step_size_settings.target_accept = 0.8;
    s
}

/// Mass-matrix adaptation: diagonal (nutpie's `Diag`, the default, estimated as
/// sqrt(var(draws) / var(gradients))), diagonal from the draw variance only (nutpie's
/// `adaptation="draw_diag"`, as PyMC and Stan), or low-rank plus diagonal (nutpie's
/// `LowRank`, `low_rank_modified_mass_matrix=True`). nuts-rs 0.18.3 has no dense one.
///
/// On posteriors with flat exponential tails (log-scale rates under Gamma(0.01, 0.01)
/// priors) the gradient is nearly constant early in warmup and the plain `Diag` estimate
/// blows up, freezing the chains (issue #29). `Diag` is therefore guarded by default (see
/// [`guard`] and [`NutsOptions::guard`]): a chain whose estimate becomes implausible falls
/// back to the draw variance for the rest of warmup. `Draw` uses the draw variance throughout.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MassMatrix {
    #[default]
    Diag,
    Draw,
    LowRank,
}

impl std::str::FromStr for MassMatrix {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        match s {
            "diag" => Ok(Self::Diag),
            "draw" => Ok(Self::Draw),
            "low-rank" | "low_rank" => Ok(Self::LowRank),
            _ => Err(anyhow!(
                "mass matrix must be diag, draw or low-rank, got {s:?}"
            )),
        }
    }
}

/// Settings matching nutpie 0.16.11 `PyNutsSettings.LowRank` defaults (checked via `as_dict()`).
pub fn nutpie_like_low_rank_settings(
    chains: usize,
    tune: u64,
    draws: u64,
    seed: u64,
) -> LowRankNutsSettings {
    let mut s = LowRankNutsSettings {
        num_chains: chains,
        num_tune: tune,
        num_draws: draws,
        seed,
        maxdepth: 10,
        max_energy_error: 1000.0,
        ..Default::default()
    };
    s.adapt_options.step_size_settings.target_accept = 0.8;
    s
}

/// Everything the CLI can set. [`Default`] is nutpie's diagonal defaults (4 chains, 1000 + 1000).
#[derive(Clone, Debug)]
pub struct NutsOptions {
    pub chains: usize,
    pub tune: u64,
    pub draws: u64,
    pub seed: u64,
    pub target_accept: f64,
    pub maxdepth: u64,
    pub max_energy_error: f64,
    pub mass_matrix: MassMatrix,
    /// Guard ratio for the `Diag` estimate: when an update's gradient-based variance exceeds
    /// the draw variance by more than this factor in some coordinate, that chain uses the
    /// draw variance for the rest of warmup. `None` is nutpie's unguarded estimate. Ignored
    /// by `Draw` and `LowRank`.
    pub guard: Option<f64>,
}

impl Default for NutsOptions {
    fn default() -> Self {
        Self {
            chains: 4,
            tune: 1000,
            draws: 1000,
            seed: 1,
            target_accept: 0.8,
            maxdepth: 10,
            max_energy_error: 1000.0,
            mass_matrix: MassMatrix::Diag,
            guard: Some(DEFAULT_GUARD_RATIO),
        }
    }
}

impl NutsOptions {
    fn diagonal_settings(&self) -> (DiagNutsSettings, Option<f64>) {
        let mut st = nutpie_like_settings(self.chains, self.tune, self.draws, self.seed);
        let grad_based = self.mass_matrix == MassMatrix::Diag;
        st.adapt_options.mass_matrix_options.use_grad_based_estimate = grad_based;
        st.adapt_options.step_size_settings.target_accept = self.target_accept;
        st.maxdepth = self.maxdepth;
        st.max_energy_error = self.max_energy_error;
        let guard = if grad_based { self.guard } else { None };
        (st, guard)
    }

    /// Reject values nuts-rs would misbehave on.
    pub fn validate(&self) -> Result<()> {
        if !(self.target_accept > 0.0 && self.target_accept < 1.0) {
            return Err(anyhow!("target_accept must be in (0, 1)"));
        }
        if !(1..=30).contains(&self.maxdepth) {
            return Err(anyhow!("maxdepth must be in 1..=30"));
        }
        if self.max_energy_error.is_nan() || self.max_energy_error <= 0.0 {
            return Err(anyhow!("max_energy_error must be > 0"));
        }
        if let Some(g) = self.guard
            && (g.is_nan() || g < 1.0)
        {
            return Err(anyhow!("mass-matrix guard ratio must be >= 1"));
        }
        Ok(())
    }
}

/// Validate `opts`, build the matching nuts-rs settings and run them.
pub fn run_options(
    lib: Arc<MojoLib>,
    opts: &NutsOptions,
    cores: usize,
    init: Init,
) -> Result<RunOut> {
    if opts.mass_matrix == MassMatrix::LowRank {
        return run_logp_options(MojoLogp { lib }, opts, cores, init);
    }
    opts.validate()?;
    diagonal::run(MojoLogp { lib }, opts, cores, init)
}

/// [`run_options`] for any CPU logp function (the Rust tests use plain Rust densities).
pub fn run_logp_options<F>(logp: F, opts: &NutsOptions, cores: usize, init: Init) -> Result<RunOut>
where
    F: CpuLogpFunc<ExpandedVector = Vec<f64>> + Clone + Send + Sync + 'static,
{
    opts.validate()?;
    let (c, t, d, s) = (opts.chains, opts.tune, opts.draws, opts.seed);
    match opts.mass_matrix {
        MassMatrix::Diag | MassMatrix::Draw => {
            let (st, guard) = opts.diagonal_settings();
            run_logp(logp, st, cores, init, guard)
        }
        MassMatrix::LowRank => {
            let mut st = nutpie_like_low_rank_settings(c, t, d, s);
            st.adapt_options.step_size_settings.target_accept = opts.target_accept;
            st.maxdepth = opts.maxdepth;
            st.max_energy_error = opts.max_energy_error;
            run_logp(logp, st, cores, init, None)
        }
    }
}

/// Read a column as flat f64 values (scalar columns, or list columns flattened row-major).
fn get_f64(batch: &RecordBatch, k: &str) -> Result<Vec<f64>> {
    let col = batch.column_by_name(k).ok_or_else(|| {
        let names: Vec<_> = batch
            .schema()
            .fields()
            .iter()
            .map(|f| f.name().clone())
            .collect();
        anyhow!("missing column {k}; have {names:?}")
    })?;
    let values = match col.data_type() {
        DataType::List(_) => col.as_list::<i32>().values().clone(),
        DataType::LargeList(_) => col.as_list::<i64>().values().clone(),
        DataType::FixedSizeList(_, _) => col.as_fixed_size_list().values().clone(),
        _ => col.clone(),
    };
    let f = cast(&values, &DataType::Float64)?;
    Ok(f.as_primitive::<Float64Type>().values().to_vec())
}

/// Run NUTS with `cores` worker threads and return draws plus summary stats.
pub fn run(lib: Arc<MojoLib>, settings: DiagNutsSettings, cores: usize) -> Result<RunOut> {
    run_with_init(lib, settings, cores, Init::Uniform)
}

/// [`run`] with an explicit starting-point strategy (and the default mass-matrix guard).
pub fn run_with_init<S: Settings>(
    lib: Arc<MojoLib>,
    settings: S,
    cores: usize,
    init: Init,
) -> Result<RunOut> {
    run_logp(
        MojoLogp { lib },
        settings,
        cores,
        init,
        Some(DEFAULT_GUARD_RATIO),
    )
}

/// Sample `logp` with `settings`. `guard` is the ratio of the mass-matrix guard (`None`:
/// off); it only acts on the gradient-based diagonal estimate.
pub fn run_logp<F, S>(
    logp: F,
    settings: S,
    cores: usize,
    init: Init,
    guard: Option<f64>,
) -> Result<RunOut>
where
    F: CpuLogpFunc<ExpandedVector = Vec<f64>> + Clone + Send + Sync + 'static,
    S: Settings,
{
    let dim = logp.dim();
    let guard_stats: SharedGuardStats = Arc::new(Mutex::new(GuardStats {
        threshold: guard,
        ..Default::default()
    }));
    let model = GuardedModel {
        logp,
        init,
        guard,
        guard_stats: guard_stats.clone(),
    };
    let settings_json = serde_json::to_value(settings)?;
    let start = Instant::now();
    let mut sampler = Some(Sampler::new(
        model,
        settings,
        ArrowConfig::default(),
        cores,
        None,
    )?);
    let traces = loop {
        let s = sampler.take().expect("sampler present");
        match s.wait_timeout(Duration::from_secs(3600)) {
            SamplerWaitResult::Trace(t) => break t,
            SamplerWaitResult::Timeout(s) => sampler = Some(s),
            SamplerWaitResult::Err(e, _) => return Err(e),
        }
    };
    let sample_seconds = start.elapsed().as_secs_f64();

    let mut chains = Vec::new();
    for tr in traces.iter() {
        let st = &tr.sample_stats;
        let tuning = get_f64(st, "tuning")?;
        let diverging = get_f64(st, "diverging")?;
        let n_steps = get_f64(st, "n_steps")?;
        let step = get_f64(st, "step_size")?;
        let draws = get_f64(&tr.posterior, "value")
            .or_else(|_| get_f64(&tr.posterior, "unconstrained_parameter"))?;
        let total = tuning.len();
        if draws.len() != total * dim {
            return Err(anyhow!("draws len {} != {} x {}", draws.len(), total, dim));
        }
        let keep: Vec<usize> = (0..total).filter(|&i| tuning[i] == 0.0).collect();
        let pick = |k: &str| -> Result<Vec<f64>> {
            let v = get_f64(st, k)?;
            if v.len() != total {
                return Err(anyhow!("stat {k} has {} values, expected {total}", v.len()));
            }
            Ok(keep.iter().map(|&i| v[i]).collect())
        };
        let stats = DrawStats {
            lp: pick("logp")?,
            energy: pick("energy")?,
            energy_error: pick("energy_error")?,
            max_energy_error: pick("max_energy_error")?,
            acceptance_rate: pick("mean_tree_accept")?,
            step_size: pick("step_size")?,
            step_size_bar: pick("step_size_bar")?,
            tree_depth: pick("depth")?.iter().map(|&x| x as u64).collect(),
            reached_max_treedepth: pick("maxdepth_reached")?
                .iter()
                .map(|&x| x != 0.0)
                .collect(),
            index_in_trajectory: pick("index_in_trajectory")?
                .iter()
                .map(|&x| x as i64)
                .collect(),
        };
        let mut out = Vec::with_capacity(keep.len() * dim);
        for &i in &keep {
            out.extend_from_slice(&draws[i * dim..(i + 1) * dim]);
        }
        chains.push(ChainOut {
            n_draws: keep.len(),
            divergences: keep.iter().map(|&i| diverging[i] as u64).sum(),
            n_steps_draws: keep.iter().map(|&i| n_steps[i] as u64).sum(),
            n_steps_total: n_steps.iter().map(|&x| x as u64).sum(),
            step_size: keep.last().map(|&i| step[i]).unwrap_or(f64::NAN),
            diverging: keep.iter().map(|&i| diverging[i] != 0.0).collect(),
            n_steps: keep.iter().map(|&i| n_steps[i] as u64).collect(),
            stats,
            draws: out,
        });
    }
    let grad_evals = chains.iter().map(|c| c.n_steps_total).sum();
    Ok(RunOut {
        dim,
        chains,
        sample_seconds,
        grad_evals,
        settings: settings_json,
        repeat_seconds: vec![sample_seconds],
        mass_matrix_guard: guard_stats.lock().expect("guard stats").clone(),
    })
}
