//! NUTS conditional on finite latent values, followed by an exact Gibbs sweep.
//!
//! nuts-rs 0.18 caches the logp and gradient at the last endpoint. Changing z
//! invalidates both. Start a fresh fixed-step trajectory at each sweep, with
//! the scale and step size learned *across* sweeps during warmup. In particular
//! the initial gradient must never determine the metric after warmup.
use super::*;
use anyhow::ensure;
use nuts_rs::{Chain, StepSizeAdaptMethod};
use rand::{SeedableRng, rngs::StdRng};

type CheckFn = unsafe extern "C" fn(*const f64, usize) -> i32;
type ScoreFn = unsafe extern "C" fn(*mut f64, *const f64, usize, *mut f64) -> i32;

struct Conditional<'a> {
    lib: &'a MojoLib,
    data: &'a [f64],
}

impl HasDims for Conditional<'_> {
    fn dim_sizes(&self) -> HashMap<String, u64> {
        HashMap::from([("unconstrained_parameter".to_string(), self.lib.dim as u64)])
    }
}

impl CpuLogpFunc for Conditional<'_> {
    type LogpError = MojoLogpError;
    type FlowParameters = ();
    type ExpandedVector = Vec<f64>;

    fn dim(&self) -> usize {
        self.lib.dim
    }

    fn logp(&mut self, x: &[f64], grad: &mut [f64]) -> Result<f64, Self::LogpError> {
        assert_eq!(x.len(), self.dim());
        assert_eq!(grad.len(), self.dim());
        let mut lp = 0.;
        // SAFETY: same model ABI and buffers as MojoLib::eval, with chain-local data.
        let rc = unsafe {
            (self.lib.logp_grad)(self.data.as_ptr(), x.as_ptr(), grad.as_mut_ptr(), &mut lp)
        };
        if rc != 0 {
            return Err(MojoLogpError::BadPoint(rc));
        }
        if !lp.is_finite() || !grad.iter().all(|g| g.is_finite()) {
            return Err(MojoLogpError::BadPoint(1));
        }
        Ok(lp)
    }

    fn expand_vector<R: Rng + ?Sized>(
        &mut self,
        _rng: &mut R,
        x: &[f64],
    ) -> Result<Vec<f64>, CpuMathError> {
        Ok(x.to_vec())
    }
}

fn categorical(scores: &mut [f64], rng: &mut impl Rng) -> Result<usize> {
    let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    ensure!(max.is_finite(), "no finite Gibbs conditional probability");
    let mut total = 0.;
    for p in scores.iter_mut() {
        *p = (*p - max).exp();
        total += *p;
    }
    ensure!(
        total.is_finite(),
        "non-finite Gibbs conditional probability"
    );
    let u = rng.random::<f64>() * total;
    let mut cdf = 0.;
    for (idx, p) in scores.iter().enumerate() {
        cdf += *p;
        if u < cdf {
            return Ok(idx);
        }
    }
    Ok(scores.iter().rposition(|&p| p > 0.).unwrap())
}

// Standard dual averaging with a restart after the diagonal metric update.
struct StepSize {
    step: f64,
    mu: f64,
    count: f64,
    error: f64,
    log_avg: f64,
}

impl StepSize {
    fn new(step: f64) -> Self {
        Self {
            step,
            mu: (10. * step).ln(),
            count: 0.,
            error: 0.,
            log_avg: step.ln(),
        }
    }

    fn update(&mut self, error: f64) {
        self.count += 1.;
        self.error += error;
        let log_step =
            (self.mu - self.count.sqrt() / 0.05 * self.error / (self.count + 10.)).clamp(-30., 5.);
        self.log_avg += self.count.powf(-0.75) * (log_step - self.log_avg);
        self.step = log_step.exp();
    }
}

struct Mixed<'a> {
    lib: &'a MojoLib,
    score: ScoreFn,
    bounds: Vec<(i64, usize)>,
    opts: &'a NutsOptions,
    init: Init,
}

impl Mixed<'_> {
    fn chain(&self, chain: usize) -> Result<ChainOut> {
        let opts = self.opts;
        let mut rng = StdRng::seed_from_u64(opts.seed.wrapping_add(chain as u64));
        let mut data = self.lib.data.clone();
        let dim = self.lib.dim;
        let mut x = vec![0.; dim].into_boxed_slice();
        let mut grad = vec![0.; dim];
        let mut scores = Vec::new();
        scores.try_reserve_exact(self.bounds.iter().map(|b| b.1).max().unwrap_or(0))?;
        let mut out = ChainOut::default();
        let mut scale: Arc<[f64]> = vec![1.; dim].into();
        let mut step = StepSize::new(0.25 / (dim as f64).powf(0.25));
        let guard = SharedGuardStats::default();
        let mut mean = vec![0.; dim];
        let mut m2 = vec![0.; dim];
        let mut settings = nutpie_like_settings(1, 1, 1, opts.seed);
        settings.maxdepth = opts.maxdepth;
        settings.max_energy_error = opts.max_energy_error;
        settings
            .adapt_options
            .mass_matrix_options
            .use_grad_based_estimate = false;
        // The only trajectory uses fixed parameters. No nuts-rs mass adaptation.
        settings.adapt_options.step_size_window = 1.;
        let mut initial = Conditional {
            lib: self.lib,
            data: &data,
        };
        let max_retries = match self.init {
            Init::Uniform => 10,
            Init::Jitter { max_retries, .. } => max_retries,
        };
        for retry in 0..=max_retries {
            for (i, p) in x.iter_mut().enumerate() {
                *p = match &self.init {
                    Init::Uniform => rng.random_range(-2.0..2.0),
                    Init::Jitter { point, jitter, .. } => {
                        point[i] + jitter * rng.random_range(-1.0..1.0)
                    }
                }
            }
            if initial.logp(&x, &mut grad).is_ok() {
                break;
            }
            ensure!(
                retry != max_retries,
                "invalid initial point for Gibbs; supply valid initvals"
            );
        }
        for draw in 0..opts.tune + opts.draws {
            let conditional = Conditional {
                lib: self.lib,
                data: &data,
            };
            let math = GuardedMath::new(CpuMath::new(conditional), None, guard.clone())
                .with_fixed_std(scale.clone());
            settings
                .adapt_options
                .step_size_settings
                .adapt_options
                .method = StepSizeAdaptMethod::Fixed(step.step);
            let mut nuts = settings.new_chain(chain as u64, math, &mut rng);
            nuts.set_position(&x)?;
            let (next, _, stats, progress) = nuts.expanded_draw()?;
            drop(nuts);
            x = next;
            out.n_steps_total += progress.num_steps;
            for (i, &(lo, count)) in self.bounds.iter().enumerate() {
                scores.resize(count, 0.);
                // SAFETY: integer header and score capacity validated in run_gibbs.
                // This chain exclusively owns data. The kernel restores z[i] on exit.
                let rc =
                    unsafe { (self.score)(data.as_mut_ptr(), x.as_ptr(), i, scores.as_mut_ptr()) };
                ensure!(rc == 0, "Gibbs score kernel returned status {rc}");
                let z = lo + categorical(&mut scores, &mut rng)? as i64;
                data[i + 1] = f64::from_bits(z as u64);
            }
            let s = stats.adapt.step_size;
            if draw < opts.tune {
                let n = draw + 1;
                let accept = if s.mean_tree_accept.is_finite() {
                    s.mean_tree_accept
                } else {
                    0.
                };
                step.update(opts.target_accept - accept);
                // Welford variance in the first half of warmup. Regularize
                // weakly toward 1e-3, then re-tune step size with fixed metric.
                if n <= opts.tune / 2 {
                    for i in 0..dim {
                        let delta = x[i] - mean[i];
                        mean[i] += delta / n as f64;
                        m2[i] += delta * (x[i] - mean[i]);
                    }
                    if n == opts.tune / 2 && n >= 25 {
                        scale = m2
                            .iter()
                            .map(|m| ((m + 0.005) / (n + 4) as f64).sqrt())
                            .collect();
                        step = StepSize::new(0.25);
                    }
                }
                if n == opts.tune {
                    step.step = step.log_avg.exp();
                }
                continue;
            }
            out.n_draws += 1;
            out.draws.extend_from_slice(&x);
            out.draws.extend(
                data[1..=self.bounds.len()]
                    .iter()
                    .map(|v| v.to_bits() as i64 as f64),
            );
            out.n_steps_draws += progress.num_steps;
            out.divergences += u64::from(progress.diverging);
            out.diverging.push(progress.diverging);
            out.n_steps.push(progress.num_steps);
            out.step_size = step.step;
            let lp = Conditional {
                lib: self.lib,
                data: &data,
            }
            .logp(&x, &mut grad)?;
            out.stats.lp.push(lp);
            out.stats.step_size.push(step.step);
            out.stats.step_size_bar.push(step.step);
            out.stats.energy.push(stats.point.energy);
            out.stats.energy_error.push(stats.point.energy_error);
            out.stats.max_energy_error.push(s.max_energy_error);
            out.stats.tree_depth.push(stats.depth);
            out.stats.reached_max_treedepth.push(stats.maxdepth_reached);
            out.stats.acceptance_rate.push(s.mean_tree_accept);
            out.stats
                .index_in_trajectory
                .push(stats.point.index_in_trajectory);
        }
        Ok(out)
    }
}

/// Run the mixed CPU model. Each data buffer starts with the count of discrete
/// coordinates, initial values, lower bounds and support sizes (all int64).
pub fn run_gibbs(
    lib: Arc<MojoLib>,
    name: &str,
    opts: &NutsOptions,
    cores: usize,
    init: Init,
) -> Result<RunOut> {
    opts.validate()?;
    ensure!(
        cores > 0 && opts.chains > 0 && opts.draws > 0,
        "cores, chains and draws must be positive"
    );
    ensure!(
        opts.mass_matrix != MassMatrix::LowRank,
        "Gibbs requires diagonal adaptation"
    );
    ensure!(lib.gpu.is_none(), "Gibbs requires a CPU model");
    ensure!(
        opts.tune.checked_add(opts.draws).is_some(),
        "too many draws"
    );
    if let Init::Jitter { point, .. } = &init {
        ensure!(point.len() == lib.dim, "wrong initial dimension");
    }
    // SAFETY: the library stays loaded until all chains finish.
    let score = unsafe {
        *lib._lib
            .get::<ScoreFn>(format!("{name}_gibbs").as_bytes())?
    };
    let data = &lib.data;
    // Check the exact compiled buffer size, offsets and support sizes before
    // trusting --data to allocate a score vector or running a gradient kernel.
    // SAFETY: check reads at most data.len() slots, including for empty input.
    let status = unsafe {
        let check = lib
            ._lib
            .get::<CheckFn>(format!("{name}_gibbs_check").as_bytes())?;
        check(data.as_ptr(), data.len())
    };
    ensure!(status == 0, "invalid Gibbs data buffer for this model");
    let nz = data
        .first()
        .ok_or_else(|| anyhow!("missing discrete data"))?
        .to_bits() as usize;
    ensure!(
        nz > 0 && nz <= (data.len() - 1) / 3,
        "invalid discrete buffer length"
    );
    let mut bounds = Vec::with_capacity(nz);
    for i in 1..=nz {
        let z = data[i].to_bits() as i64;
        let lo = data[nz + i].to_bits() as i64;
        let count = data[2 * nz + i].to_bits() as i64;
        ensure!(
            count > 0
                && z >= lo
                && z < lo
                    .checked_add(count)
                    .ok_or_else(|| anyhow!("support overflow"))?,
            "invalid discrete support"
        );
        bounds.push((lo, count as usize));
    }
    let mixed = &Mixed {
        lib: &lib,
        score,
        bounds,
        opts,
        init,
    };
    let start = Instant::now();
    let mut chains = Vec::new();
    for first in (0..opts.chains).step_by(cores) {
        std::thread::scope(|scope| -> Result<()> {
            let jobs: Vec<_> = (first..first.saturating_add(cores).min(opts.chains))
                .map(|c| scope.spawn(move || mixed.chain(c)))
                .collect();
            for job in jobs {
                chains.push(job.join().map_err(|_| anyhow!("Gibbs worker panicked"))??);
            }
            Ok(())
        })?;
    }
    let sample_seconds = start.elapsed().as_secs_f64();
    Ok(RunOut {
        dim: lib.dim + nz,
        grad_evals: chains.iter().map(|c| c.n_steps_total).sum(),
        sample_seconds,
        repeat_seconds: vec![sample_seconds],
        settings: serde_json::json!({"sampler":"nuts_gibbs","num_tune":opts.tune,"num_draws":opts.draws,"num_chains":opts.chains,"seed":opts.seed,"target_accept":opts.target_accept,"maxdepth":opts.maxdepth,"max_energy_error":opts.max_energy_error,"mass_matrix":"draw"}),
        mass_matrix_guard: GuardStats::default(),
        chains,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stable_conditional_draws() {
        let mut rng = StdRng::seed_from_u64(13);
        let mut n = [0; 3];
        for _ in 0..10000 {
            let mut scores = [10000., f64::NEG_INFINITY, 10000. + 3f64.ln()];
            n[categorical(&mut scores, &mut rng).unwrap()] += 1;
        }
        assert_eq!(n[1], 0);
        assert!((2350..2650).contains(&n[0]), "{n:?}");
        assert!(categorical(&mut [f64::NEG_INFINITY; 2], &mut rng).is_err());
        assert!(categorical(&mut [0., f64::NAN], &mut rng).is_err());
    }
}
