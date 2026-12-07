//! The mass-matrix guard (issue #29) on plain Rust densities, no Mojo library needed.
use std::collections::HashMap;
use std::sync::Arc;

use mojo_nuts::{
    DEFAULT_GUARD_RATIO, GuardedMath, Init, MassMatrix, NutsOptions, RunOut, SharedGuardStats,
    run_logp_options,
};
use nuts_rs::{CpuLogpFunc, CpuMath, CpuMathError, HasDims, LogpError};
use rand::Rng;

#[derive(Debug, thiserror::Error)]
#[error("never")]
struct NoError;

impl LogpError for NoError {
    fn is_recoverable(&self) -> bool {
        true
    }
}

fn dims(d: usize) -> HashMap<String, u64> {
    HashMap::from([
        ("unconstrained_parameter".to_string(), d as u64),
        ("dim".to_string(), d as u64),
    ])
}

/// Independent x_j ~ N(mu_j, sd_j^2), sd_j spread over three decades.
#[derive(Clone)]
struct Gaussian {
    mu: Vec<f64>,
    sd: Vec<f64>,
}

impl Gaussian {
    fn new(n: usize) -> Self {
        Self {
            mu: (0..n).map(|j| j as f64 - 1.0).collect(),
            sd: (0..n)
                .map(|j| 10f64.powf(-1.0 + 3.0 * j as f64 / (n - 1) as f64))
                .collect(),
        }
    }
}

impl HasDims for Gaussian {
    fn dim_sizes(&self) -> HashMap<String, u64> {
        dims(self.mu.len())
    }
}

impl CpuLogpFunc for Gaussian {
    type LogpError = NoError;
    type FlowParameters = ();
    type ExpandedVector = Vec<f64>;

    fn dim(&self) -> usize {
        self.mu.len()
    }

    fn logp(&mut self, x: &[f64], grad: &mut [f64]) -> Result<f64, NoError> {
        let mut lp = 0.0;
        for (i, (m, s)) in self.mu.iter().zip(&self.sd).enumerate() {
            let z = (x[i] - m) / s;
            lp -= 0.5 * z * z;
            grad[i] = -z / s;
        }
        Ok(lp)
    }

    fn expand_vector<R: Rng + ?Sized>(
        &mut self,
        _rng: &mut R,
        array: &[f64],
    ) -> Result<Vec<f64>, CpuMathError> {
        Ok(array.to_vec())
    }
}

/// A piecewise-exponential survival model like the gallery's `survival_analysis`, with
/// aggregated data: baseline log-hazards u_j = log(lambda_j), lambda_j ~ Gamma(0.01, 0.01),
/// and one treatment effect beta ~ N(0, 1000^2); in interval j and group g (0, 1), d_jg events
/// over exposure E_jg at rate exp(u_j + g beta). Late intervals have little exposure and no
/// events, so their u_j have flat exponential left tails: logp ~ 0.01 u, a gradient that is
/// constant to machine precision once exp(u) is negligible.
#[derive(Clone)]
struct Piecewise {
    events: Vec<[f64; 2]>,
    exposure: Vec<[f64; 2]>,
}

impl Piecewise {
    fn new(intervals: usize) -> Self {
        let exposure: Vec<[f64; 2]> = (0..intervals)
            .map(|j| {
                let e = 20.0 * (-(j as f64) / 6.0).exp();
                [e, 0.8 * e]
            })
            .collect();
        // About 5% of the exposure fails in group 0 and 12.5% in group 1, rounded down: no
        // events in the late intervals.
        let events = exposure
            .iter()
            .map(|e| [(0.05 * e[0]).floor(), (0.125 * e[1]).floor()])
            .collect();
        Self { events, exposure }
    }
}

impl HasDims for Piecewise {
    fn dim_sizes(&self) -> HashMap<String, u64> {
        dims(self.events.len() + 1)
    }
}

impl CpuLogpFunc for Piecewise {
    type LogpError = NoError;
    type FlowParameters = ();
    type ExpandedVector = Vec<f64>;

    fn dim(&self) -> usize {
        self.events.len() + 1
    }

    fn logp(&mut self, x: &[f64], grad: &mut [f64]) -> Result<f64, NoError> {
        let nj = self.events.len();
        let beta = x[nj];
        let mut lp = -0.5 * (beta / 1000.0).powi(2);
        grad[nj] = -beta / 1e6;
        for j in 0..nj {
            let u = x[j];
            let eu = u.exp();
            lp += 0.01 * u - 0.01 * eu;
            grad[j] = 0.01 - 0.01 * eu;
            for g in 0..2 {
                let eta = u + g as f64 * beta;
                let mu = self.exposure[j][g] * eta.exp();
                let d = self.events[j][g];
                lp += d * eta - mu;
                grad[j] += d - mu;
                if g == 1 {
                    grad[nj] += d - mu;
                }
            }
        }
        Ok(lp)
    }

    fn expand_vector<R: Rng + ?Sized>(
        &mut self,
        _rng: &mut R,
        array: &[f64],
    ) -> Result<Vec<f64>, CpuMathError> {
        Ok(array.to_vec())
    }
}

fn opts(mass_matrix: MassMatrix, guard: Option<f64>, seed: u64) -> NutsOptions {
    NutsOptions {
        chains: 4,
        tune: 1000,
        draws: 1000,
        seed,
        mass_matrix,
        guard,
        ..Default::default()
    }
}

fn run<F>(model: &F, o: &NutsOptions) -> RunOut
where
    F: CpuLogpFunc<ExpandedVector = Vec<f64>> + Clone + Send + Sync + 'static,
{
    run_logp_options(model.clone(), o, 4, Init::Uniform).expect("run")
}

/// Classic (non-split) Gelman-Rubin R-hat of coordinate `i`, and its pooled mean and sd.
fn rhat_mean_sd(out: &RunOut, i: usize) -> (f64, f64, f64) {
    let dim = out.dim;
    let chains: Vec<Vec<f64>> = out
        .chains
        .iter()
        .map(|c| c.draws.chunks(dim).map(|row| row[i]).collect())
        .collect();
    let n = chains[0].len() as f64;
    let m = chains.len() as f64;
    let means: Vec<f64> = chains.iter().map(|c| c.iter().sum::<f64>() / n).collect();
    let grand = means.iter().sum::<f64>() / m;
    let b = n / (m - 1.0) * means.iter().map(|x| (x - grand).powi(2)).sum::<f64>();
    let w = chains
        .iter()
        .zip(&means)
        .map(|(c, mu)| c.iter().map(|x| (x - mu).powi(2)).sum::<f64>() / (n - 1.0))
        .sum::<f64>()
        / m;
    let var = (n - 1.0) / n * w + b / n;
    let sd = chains
        .iter()
        .flatten()
        .map(|x| (x - grand).powi(2))
        .sum::<f64>()
        / (n * m - 1.0);
    ((var / w).sqrt(), grand, sd.sqrt())
}

fn max_rhat(out: &RunOut) -> f64 {
    (0..out.dim)
        .map(|i| rhat_mean_sd(out, i).0)
        .fold(0.0, f64::max)
}

#[test]
fn guard_is_silent_and_bit_identical_on_a_gaussian() {
    let model = Gaussian::new(12);
    for seed in [7, 8] {
        let guarded = run(
            &model,
            &opts(MassMatrix::Diag, Some(DEFAULT_GUARD_RATIO), seed),
        );
        let plain = run(&model, &opts(MassMatrix::Diag, None, seed));
        let g = &guarded.mass_matrix_guard;
        assert!(!g.triggered(), "guard fired on a Gaussian: {g:?}");
        assert!(g.updates > 0, "the guard saw no update: {g:?}");
        // The population ratio is 1; window noise stays far below the guard ratio.
        assert!(g.max_ratio < 100.0, "max ratio {}", g.max_ratio);
        assert_eq!(plain.mass_matrix_guard.updates, 0);
        for (a, b) in guarded.chains.iter().zip(&plain.chains) {
            assert_eq!(a.draws, b.draws, "the guard changed the draws");
            assert_eq!(a.n_steps, b.n_steps);
            assert_eq!(a.stats.step_size, b.stats.step_size);
        }
    }
}

#[test]
fn guard_ignores_draw_and_low_rank() {
    let model = Piecewise::new(20);
    for mm in [MassMatrix::Draw, MassMatrix::LowRank] {
        let out = run(&model, &opts(mm, Some(DEFAULT_GUARD_RATIO), 3));
        assert_eq!(out.mass_matrix_guard.updates, 0, "{mm:?}");
        assert_eq!(out.mass_matrix_guard.threshold, None, "{mm:?}");
    }
}

// The estimator on a constructed warmup window (issue #64). No sampling, no random numbers
// and no libm: the window's values are exact binary fractions and the estimators only add,
// subtract, multiply, divide and take square roots, which IEEE 754 rounds the same way on
// every CPU. The results are therefore identical on x86-64 and arm64, and the assertions
// leave margins of many orders of magnitude on top of that.

/// Draws in the window, as in nuts-rs's second mass-matrix window.
const WINDOW: usize = 20;
/// nuts-rs's clamp on the diagonal mass-matrix variance.
const CLAMP: (f64, f64) = (1e-20, 1e20);

/// A coordinate of a constructed window: draw and gradient at draw `k`.
type Coord = fn(usize) -> (f64, f64);

/// Flat exponential tail (`logp ~ 0.01 u`, issue #29): draws spread over 190 units, the
/// gradient exactly 0.01 at every draw.
fn flat_constant(k: usize) -> (f64, f64) {
    (-50.0 - 10.0 * k as f64, 0.01)
}

/// The same tail where the gradient moves by two units in the last place on every other draw
/// (`0.01 - 0.01 exp(u)` just short of underflowing to 0.01).
fn flat_rounding(k: usize) -> (f64, f64) {
    let ulp2 = 2f64.powi(-58);
    (-50.0 - 10.0 * k as f64, 0.01 + (k % 2) as f64 * ulp2)
}

/// N(1, 2^2): the gradient is -(x - 1) / 4 and the gradient-based estimate is sound.
fn healthy(k: usize) -> (f64, f64) {
    let x = 1.0 + 0.375 * (k as f64 - 9.5);
    (x, -(x - 1.0) / 4.0)
}

/// Population variance of a coordinate's draws over the window, computed directly.
fn draw_variance(c: Coord) -> f64 {
    let xs: Vec<f64> = (0..WINDOW).map(|k| c(k).0).collect();
    let m = xs.iter().sum::<f64>() / WINDOW as f64;
    xs.iter().map(|x| (x - m).powi(2)).sum::<f64>() / WINDOW as f64
}

/// The draw variance nuts-rs's draw-based update uses for a coordinate: its running sum
/// `var += (x - mean_before) ^ 2` (with the mean before the update, so somewhat above the
/// sample sum of squares) over the window size.
fn nuts_draw_variance(c: Coord) -> f64 {
    let mut mean = c(0).0;
    let mut sum = 0.0;
    for k in 1..WINDOW {
        let d = c(k).0 - mean;
        mean += d * ((k + 1) as f64).recip();
        sum += d * d;
    }
    sum / WINDOW as f64
}

/// Runs one window through `math` the way nuts-rs's diagonal adaptation does (its
/// `RunningVariance` for draws and for gradients, then the gradient-based update of a unit
/// mass matrix) and returns the resulting mass-matrix variances, one per coordinate. Windows
/// have three coordinates, the dimension of the (never evaluated) model behind `math`.
fn adapt_once<M: nuts_rs::Math>(math: &mut M, coords: &[Coord], n: usize) -> Vec<f64> {
    let column = |math: &mut M, k: usize, grad: bool| {
        let vals: Vec<f64> = coords
            .iter()
            .map(|c| if grad { c(k).1 } else { c(k).0 })
            .collect();
        let mut v = math.new_array();
        math.read_from_slice(&mut v, &vals);
        v
    };
    let (mut draw_mean, mut draw_var) = (math.new_array(), math.new_array());
    let (mut grad_mean, mut grad_var) = (math.new_array(), math.new_array());
    for k in 0..n {
        let (x, g) = (column(math, k, false), column(math, k, true));
        if k == 0 {
            math.copy_into(&x, &mut draw_mean);
            math.copy_into(&g, &mut grad_mean);
        } else {
            let s = ((k + 1) as f64).recip();
            math.array_update_variance(&mut draw_mean, &mut draw_var, &x, s);
            math.array_update_variance(&mut grad_mean, &mut grad_var, &g, s);
        }
    }
    let (mut inv_std, mut std) = (math.new_array(), math.new_array());
    math.fill_array(&mut inv_std, 1.0);
    math.fill_array(&mut std, 1.0);
    math.array_update_var_inv_std_draw_grad(
        &mut inv_std,
        &mut std,
        &draw_var,
        &grad_var,
        None,
        CLAMP,
    );
    let mut out = vec![0.0; coords.len()];
    math.write_to_slice(&std, &mut out);
    out.iter().map(|s| s * s).collect()
}

fn guarded(threshold: Option<f64>) -> (GuardedMath<Gaussian>, SharedGuardStats) {
    let stats = SharedGuardStats::default();
    let math = GuardedMath::new(
        CpuMath::new(Gaussian::new(3)),
        threshold,
        Arc::clone(&stats),
    );
    (math, stats)
}

const FLAT_WINDOW: [Coord; 3] = [flat_constant, flat_rounding, healthy];

#[test]
fn unguarded_estimate_ignores_or_explodes_on_a_flat_tail_window() {
    // nuts-rs's own estimator (#29). If this fails, nuts-rs has changed its diagonal
    // estimate: recheck #29, the guard and the `mass_matrix` docs.
    let var = adapt_once(&mut CpuMath::new(Gaussian::new(3)), &FLAT_WINDOW, WINDOW);
    let draw_var = draw_variance(flat_constant);
    assert!((draw_var - 3325.0).abs() < 1e-9, "{draw_var}");
    // Exactly constant gradient: var(grad) = 0, the estimate is infinite and the update
    // keeps the old unit variance although the draws have variance 3325.
    assert_eq!(var[0], 1.0, "{var:?}");
    // Constant up to rounding: sqrt(var(x) / var(g)) ~ 3.6e19, ~1e16 times the draw
    // variance (the population bound is 1 times).
    assert!(var[1] > 1e12 * draw_var && var[1] <= CLAMP.1, "{var:?}");
    // The healthy coordinate's estimate is its true variance 4, up to rounding.
    assert!((var[2] - 4.0).abs() < 1e-12, "{var:?}");
}

#[test]
fn guard_falls_back_to_draw_variance_on_a_flat_tail_window() {
    let (mut math, stats) = guarded(Some(DEFAULT_GUARD_RATIO));
    let var = adapt_once(&mut math, &FLAT_WINDOW, WINDOW);
    {
        let g = stats.lock().unwrap();
        // One update, done with the draw-based estimate: counted once in `updates`.
        assert_eq!(
            (g.fallback_chains, g.fallback_updates, g.updates),
            (1, 1, 1),
            "{g:?}"
        );
        // Infinite from the exactly constant gradient; the guard ratio is 1e6.
        assert_eq!(g.max_ratio, f64::INFINITY, "{g:?}");
    }
    for (i, c) in FLAT_WINDOW.iter().enumerate() {
        let want = nuts_draw_variance(*c);
        assert!(
            (var[i] / want - 1.0).abs() < 1e-12,
            "coord {i}: {} vs draw variance {want}",
            var[i]
        );
    }
    // Latched: the next update of this chain is draw-based too, even from a healthy window.
    let var = adapt_once(&mut math, &[healthy, healthy, healthy], WINDOW);
    let g = stats.lock().unwrap();
    assert_eq!(
        (g.fallback_chains, g.fallback_updates, g.updates),
        (1, 2, 2),
        "{g:?}"
    );
    assert!(
        (var[0] / nuts_draw_variance(healthy) - 1.0).abs() < 1e-12,
        "{var:?}"
    );

    // Only the rounding-level window: finite ratio, still about 1e16 above the bound of 1.
    let (mut math, stats) = guarded(Some(DEFAULT_GUARD_RATIO));
    adapt_once(&mut math, &[flat_rounding, healthy, healthy], WINDOW);
    let g = stats.lock().unwrap();
    assert_eq!(
        (g.fallback_chains, g.fallback_updates, g.updates),
        (1, 1, 1),
        "{g:?}"
    );
    assert!(g.max_ratio.is_finite() && g.max_ratio > 1e12, "{g:?}");
}

#[test]
fn guard_is_silent_on_healthy_and_short_windows() {
    // Healthy window: the guard reads, does not fire, and leaves nuts-rs's result untouched.
    let window: [Coord; 3] = [healthy, healthy, healthy];
    let plain = adapt_once(&mut CpuMath::new(Gaussian::new(3)), &window, WINDOW);
    let (mut math, stats) = guarded(Some(DEFAULT_GUARD_RATIO));
    assert_eq!(adapt_once(&mut math, &window, WINDOW), plain);
    {
        let g = stats.lock().unwrap();
        assert_eq!((g.fallback_chains, g.updates), (0, 1), "{g:?}");
        assert!(g.max_ratio > 0.5 && g.max_ratio < 2.0, "{g:?}");
    }
    // A flat tail in a window of fewer than 10 draws is not judged.
    let plain = adapt_once(&mut CpuMath::new(Gaussian::new(3)), &FLAT_WINDOW, 9);
    let (mut math, stats) = guarded(Some(DEFAULT_GUARD_RATIO));
    assert_eq!(adapt_once(&mut math, &FLAT_WINDOW, 9), plain);
    let g = stats.lock().unwrap();
    assert_eq!((g.fallback_chains, g.max_ratio), (0, 0.0), "{g:?}");
}

/// End to end on a real nuts-rs run, which the constructed windows above do not cover: nuts-rs's
/// own adaptation reaches the guard with the window counts it needs (looked up by buffer
/// address), the guard fires on every chain, and the guarded chains then agree with the
/// draw-based reference. That the unguarded sampler collapses is not asserted: it depends on
/// the seed and on libm rounding (2 of seeds 1-100 converged on arm64, #64), and the
/// estimator's weakness is pinned without sampling by
/// `unguarded_estimate_ignores_or_explodes_on_a_flat_tail_window`.
///
/// The bounds are statistical. Over seeds 1-100 on arm64 (a different CPU's rounding acts like
/// a different seed) the guard fired on all 4 chains every time, and the largest values seen
/// were: guarded max R-hat 1.035 and reference max R-hat 1.032 (bound 1.1), |mean difference|
/// 0.12 sd and |sd ratio - 1| 0.17 (bound 0.35). No seed came within half of any bound, so the
/// chance that a seed gets even halfway is below 3% (95% upper bound, rule of three); the
/// false-failure probability at the bounds themselves is smaller still (a normal fit to the
/// 100 values puts every bound 12 or more sd out), but that far tail is not measured.
#[test]
fn guard_fixes_flat_exponential_tails() {
    let model = Piecewise::new(40);
    let beta = 40;
    let reference = run(&model, &opts(MassMatrix::Draw, None, 11));
    assert!(max_rhat(&reference) < 1.1);
    for seed in [1, 2] {
        let guarded = run(
            &model,
            &opts(MassMatrix::Diag, Some(DEFAULT_GUARD_RATIO), seed),
        );
        let g = &guarded.mass_matrix_guard;
        let rg = max_rhat(&guarded);
        eprintln!("seed {seed}: guarded max R-hat {rg:.4}; {g:?}");
        assert_eq!(g.fallback_chains, 4, "{g:?}");
        assert!(g.max_ratio > 1e6, "{g:?}");
        assert!(rg < 1.1, "guarded max R-hat {rg}");
        // The treatment effect and the data-informed early log-hazards agree with the
        // draw-based reference.
        for i in [0, 1, 2, beta] {
            let (_, m, s) = rhat_mean_sd(&guarded, i);
            let (_, mr, sr) = rhat_mean_sd(&reference, i);
            assert!(
                (m - mr).abs() < 0.35 * sr,
                "coord {i}: mean {m} vs {mr} (sd {sr})"
            );
            assert!((s / sr - 1.0).abs() < 0.35, "coord {i}: sd {s} vs {sr}");
        }
    }
}
