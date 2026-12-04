//! The mass-matrix guard (issue #29) on plain Rust densities, no Mojo library needed.
use std::collections::HashMap;

use mojo_nuts::{DEFAULT_GUARD_RATIO, Init, MassMatrix, NutsOptions, RunOut, run_logp_options};
use nuts_rs::{CpuLogpFunc, CpuMathError, HasDims, LogpError};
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

#[test]
fn guard_fixes_flat_exponential_tails() {
    let model = Piecewise::new(40);
    let beta = 40;
    let reference = run(&model, &opts(MassMatrix::Draw, None, 11));
    assert!(max_rhat(&reference) < 1.05);
    for seed in [1, 2] {
        let plain = run(&model, &opts(MassMatrix::Diag, None, seed));
        let guarded = run(
            &model,
            &opts(MassMatrix::Diag, Some(DEFAULT_GUARD_RATIO), seed),
        );
        let g = &guarded.mass_matrix_guard;
        let (rp, rg) = (max_rhat(&plain), max_rhat(&guarded));
        eprintln!("seed {seed}: max R-hat unguarded {rp:.3e}, guarded {rg:.4}; {g:?}");
        assert!(rp > 1.5, "the unguarded estimate converged (R-hat {rp})");
        assert_eq!(g.fallback_chains, 4, "{g:?}");
        assert!(g.max_ratio > 1e6, "{g:?}");
        assert!(rg < 1.05, "guarded max R-hat {rg}");
        // The treatment effect and the data-informed early log-hazards agree with the
        // draw-based reference.
        for i in [0, 1, 2, beta] {
            let (_, m, s) = rhat_mean_sd(&guarded, i);
            let (_, mr, sr) = rhat_mean_sd(&reference, i);
            assert!(
                (m - mr).abs() < 0.2 * sr,
                "coord {i}: mean {m} vs {mr} (sd {sr})"
            );
            assert!((s / sr - 1.0).abs() < 0.2, "coord {i}: sd {s} vs {sr}");
        }
    }
}
