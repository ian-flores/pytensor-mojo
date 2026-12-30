//! Collect the CLI's diagonal NUTS output directly. MojoLogp's expansion is the
//! identity and consumes no RNG, so warmup needs neither expansion nor storage.
use super::*;
use nuts_rs::Chain;
use rand::{SeedableRng, rngs::ChaCha8Rng};
use std::sync::atomic::{AtomicUsize, Ordering};

fn sample_chain(
    model: &GuardedModel<MojoLogp>,
    settings: &DiagNutsSettings,
    id: u64,
) -> Result<ChainOut> {
    // Match nuts-rs Sampler's independent RNG streams and initialization retries.
    let mut rng = ChaCha8Rng::seed_from_u64(settings.seed);
    rng.set_stream(id + 1);
    let math = model.math(&mut rng)?;
    let mut chain = settings.new_chain(id, math, &mut rng);
    let dim = model.logp.dim();
    let mut point = vec![0.; dim];
    for attempt in 1..=500 {
        model.init_chain_position(&mut rng, &mut point, id as usize, settings.num_chains)?;
        match chain.set_position(&point) {
            Ok(()) => break,
            Err(e) if attempt == 500 => return Err(e.context("All initialization points failed")),
            Err(_) => continue,
        }
    }
    let n = usize::try_from(settings.num_draws)?;
    let mut out = ChainOut {
        step_size: f64::NAN,
        ..Default::default()
    };
    out.draws.try_reserve_exact(
        n.checked_mul(dim)
            .ok_or_else(|| anyhow!("too many draws"))?,
    )?;
    for _ in 0..settings.num_tune {
        let (_, progress) = chain.draw()?;
        out.n_steps_total += progress.num_steps;
    }
    for _ in 0..n {
        let (position, _, stats, progress) = chain.expanded_draw()?;
        out.n_draws += 1;
        out.draws.extend_from_slice(&position);
        out.n_steps_total += progress.num_steps;
        out.n_steps_draws += progress.num_steps;
        out.divergences += u64::from(progress.diverging);
        out.diverging.push(progress.diverging);
        out.n_steps.push(progress.num_steps);
        out.step_size = progress.step_size;
        let s = stats.adapt.step_size;
        out.stats.lp.push(stats.point.logp);
        out.stats.step_size.push(progress.step_size);
        out.stats.step_size_bar.push(s.step_size_bar);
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

pub(super) fn run(logp: MojoLogp, opts: &NutsOptions, cores: usize, init: Init) -> Result<RunOut> {
    let workers = cores.min(opts.chains);
    if opts.tune == 0 {
        return Err(anyhow!(
            "diagonal adaptation requires at least one warmup draw"
        ));
    }
    if workers == 0 {
        return Err(anyhow!("cores and chains must be positive"));
    }
    let (settings, guard) = opts.diagonal_settings();
    let model = GuardedModel {
        logp,
        init,
        guard,
        guard_stats: Arc::new(Mutex::new(GuardStats {
            threshold: guard,
            ..Default::default()
        })),
    };
    let start = Instant::now();
    let next = AtomicUsize::new(0);
    let worker = || -> Result<Vec<_>> {
        let mut results = Vec::new();
        loop {
            let id = next.fetch_add(1, Ordering::Relaxed);
            if id >= opts.chains {
                return Ok(results);
            }
            results.push((id, sample_chain(&model, &settings, id as u64)?));
        }
    };
    // The caller runs one worker. Schedule the rest dynamically since chain
    // durations can differ substantially even with the same number of draws.
    let mut results = std::thread::scope(|scope| -> Result<Vec<_>> {
        let handles: Vec<_> = (1..workers).map(|_| scope.spawn(worker)).collect();
        let mut results = worker()?;
        for handle in handles {
            results.extend(
                handle
                    .join()
                    .map_err(|_| anyhow!("chain worker panicked"))??,
            );
        }
        Ok(results)
    })?;
    results.sort_unstable_by_key(|(id, _)| *id);
    let chains: Vec<_> = results.into_iter().map(|(_, chain)| chain).collect();
    let sample_seconds = start.elapsed().as_secs_f64();
    Ok(RunOut {
        dim: model.logp.dim(),
        grad_evals: chains.iter().map(|c| c.n_steps_total).sum(),
        chains,
        sample_seconds,
        settings: serde_json::to_value(settings)?,
        repeat_seconds: vec![sample_seconds],
        mass_matrix_guard: model.guard_stats.lock().expect("guard stats").clone(),
    })
}
