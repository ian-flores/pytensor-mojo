//! CLI: mojo-nuts --lib PATH --model NAME [--data FILE.f64] [--chains 4] [--tune 1000]
//!                [--draws 1000] [--seed 1] [--cores N] [--out out.json] [--repeat 1]
//!                [--target-accept 0.8] [--init FILE.f64] [--init-jitter 1]
//!                [--maxdepth 10] [--max-energy-error 1000] [--mass-matrix diag|draw|low-rank]
//!                [--mass-matrix-guard RATIO|off] [--bench-evals N]
use std::io::{BufWriter, Write};
use std::sync::Arc;

use anyhow::{Result, anyhow};
use mojo_nuts::{Init, MassMatrix, MojoLib, NutsOptions, run_gibbs, run_options};

const USAGE: &str = "\
usage: mojo-nuts --lib PATH --model NAME [options]

Samples a Mojo C-ABI model library (<NAME>_dim / <NAME>_logp_grad) with nuts-rs NUTS,
using nutpie's default settings (diagonal mass matrix, maxdepth 10, target_accept 0.8).
The JSON result has per-draw sampler statistics for each chain (diverging, n_steps, and
under `stats`: lp, energy, energy_error, max_energy_error, acceptance_rate, step_size,
step_size_bar, tree_depth, reached_max_treedepth, index_in_trajectory).

options:
  --lib PATH         shared library exporting <NAME>_dim and <NAME>_logp_grad
  --model NAME       symbol prefix inside the library
  --data FILE        little-endian float64 model data buffer (from compile_model_capi)
  --chains N         number of chains (default 4)
  --tune N           warmup draws per chain (default 1000)
  --draws N          post-warmup draws per chain (default 1000)
  --seed N           base random seed (default 1)
  --cores N          worker threads (default: chains)
  --out FILE         write the JSON result here (default: stdout)
  --draws-out FILE   create a separate little-endian float64 file, ordered by chain,
                     draw and coordinate. Leaves draws arrays empty in the JSON.
  --target-accept X  step-size adaptation target (default 0.8)
  --maxdepth N       maximum tree depth, at most 2^N - 1 leapfrog steps per draw (default 10)
  --max-energy-error X
                     energy error above which a step counts as divergent (default 1000)
  --mass-matrix M    diag (default): diagonal, sqrt(var(draws) / var(gradients)) as nutpie,
                     guarded (see --mass-matrix-guard); draw: diagonal from var(draws)
                     only, as PyMC and Stan (nutpie's draw_diag); low-rank: nutpie's
                     low-rank plus diagonal adaptation
  --mass-matrix-guard R
                     with diag: when a mass-matrix update (window of 10+ draws) has a
                     gradient-based variance more than R times the draw variance (at most
                     1x in the population; it happens on flat exponential tails, issue #29),
                     that chain uses the draw variance for the rest of warmup (default 1e6).
                     off: nutpie's unguarded estimate. Chains that never trip the guard
                     sample exactly as with off. The JSON result reports it under
                     mass_matrix_guard.
  --init FILE        little-endian float64 starting point (unconstrained, dim values); each
                     chain starts at it plus uniform(-J, J) jitter, redrawn up to 10 times
                     while logp is not finite (pm.sample's jitter+adapt_diag start).
                     Without --init, every coordinate starts uniform in (-2, 2).
  --init-per-chain   --init holds chains x dim values in chain order (diag or draw, no Gibbs)
  --init-jitter J    jitter half-width for --init (default 1, 0 for exact starts)
  --gibbs            use a mixed model library, with finite discrete conditional updates
  --repeat N         sample N times in-process (seeds seed..seed+N-1), report all timings
  --bench-evals N    time N logp+grad evaluations at x = 0.1 and exit
  --help             show this message
";

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 || args.iter().any(|a| a == "--help" || a == "-h") {
        print!("{USAGE}");
        return Ok(());
    }
    let get = |k: &str| -> Option<String> {
        args.iter()
            .position(|a| a == k)
            .and_then(|i| args.get(i + 1).cloned())
    };
    let draws_path = get("--draws-out");
    if let Some(path) = &draws_path
        && (get("--out").as_ref() == Some(path) || std::path::Path::new(path).exists())
    {
        return Err(anyhow!("--draws-out needs a new file distinct from --out"));
    }
    let lib_path = get("--lib").ok_or_else(|| anyhow!("--lib required"))?;
    let model = get("--model").ok_or_else(|| anyhow!("--model required"))?;
    let chains: usize = get("--chains").map_or(Ok(4), |v| v.parse())?;
    let tune: u64 = get("--tune").map_or(Ok(1000), |v| v.parse())?;
    let draws: u64 = get("--draws").map_or(Ok(1000), |v| v.parse())?;
    let seed: u64 = get("--seed").map_or(Ok(1), |v| v.parse())?;
    let cores: usize = get("--cores").map_or(Ok(chains), |v| v.parse())?;
    let defaults = NutsOptions::default();
    let mut opts = NutsOptions {
        chains,
        tune,
        draws,
        seed,
        target_accept: get("--target-accept").map_or(Ok(defaults.target_accept), |v| v.parse())?,
        maxdepth: get("--maxdepth").map_or(Ok(defaults.maxdepth), |v| v.parse())?,
        max_energy_error: get("--max-energy-error")
            .map_or(Ok(defaults.max_energy_error), |v| v.parse())?,
        mass_matrix: get("--mass-matrix").map_or(Ok(defaults.mass_matrix), |v| v.parse())?,
        guard: match get("--mass-matrix-guard").as_deref() {
            None => defaults.guard,
            Some("off") => None,
            Some(v) => Some(v.parse()?),
        },
    };
    opts.validate()?;
    let read_f64 = |p: String| -> Result<Vec<f64>> {
        let bytes = std::fs::read(&p)?;
        let (values, remainder) = bytes.as_chunks::<8>();
        if !remainder.is_empty() {
            return Err(anyhow!("{p} contains a partial float64 value"));
        }
        Ok(values.iter().map(|c| f64::from_le_bytes(*c)).collect())
    };
    let data = match get("--data") {
        Some(p) => read_f64(p)?,
        None => Vec::new(),
    };
    let jitter: f64 = get("--init-jitter").map_or(Ok(1.0), |v| v.parse())?;
    if !(jitter >= 0.0 && jitter.is_finite()) {
        return Err(anyhow!("--init-jitter must be finite and >= 0"));
    }
    let per_chain = args.iter().any(|s| s == "--init-per-chain");
    let gibbs = args.iter().any(|s| s == "--gibbs");
    if per_chain && (gibbs || opts.mass_matrix == MassMatrix::LowRank) {
        return Err(anyhow!(
            "--init-per-chain requires diagonal NUTS without Gibbs"
        ));
    }
    let init = match get("--init") {
        Some(p) => Init::Jitter {
            point: read_f64(p)?,
            jitter,
            max_retries: 10,
        },
        None if per_chain => return Err(anyhow!("--init-per-chain requires --init")),
        None => Init::Uniform,
    };
    let lib = Arc::new(MojoLib::load(&lib_path, &model, data)?);
    if let Init::Jitter { point, .. } = &init
        && lib.dim().checked_mul(if per_chain { chains } else { 1 }) != Some(point.len())
    {
        return Err(anyhow!(
            "--init has {} values, model dim is {}, expected {} point(s)",
            point.len(),
            lib.dim(),
            if per_chain { chains } else { 1 }
        ));
    }
    if let Some(n) = get("--bench-evals") {
        // Kernel-only timing from Rust: logp+grad at x = 0.1 repeated n times.
        let n: usize = n.parse()?;
        let x = vec![0.1f64; lib.dim()];
        let mut g = vec![0.0f64; lib.dim()];
        let mut acc = 0.0;
        for _ in 0..n.min(1000) {
            acc += lib.eval(&x, &mut g).1;
        }
        let t = std::time::Instant::now();
        for _ in 0..n {
            acc += lib.eval(std::hint::black_box(&x), &mut g).1;
        }
        let ns = t.elapsed().as_secs_f64() * 1e9 / n as f64;
        println!("{{\"ns_per_eval\": {ns}, \"checksum\": {acc}}}");
        return Ok(());
    }
    let repeat: usize = get("--repeat").map_or(Ok(1), |v| v.parse())?;
    // Repeat in-process (seed + i) to separate warm-process timing from process start-up.
    let mut times = Vec::new();
    let mut out = None;
    for i in 0..repeat {
        opts.seed = seed + i as u64;
        let r = if gibbs {
            run_gibbs(lib.clone(), &model, &opts, cores, init.clone())?
        } else {
            run_options(lib.clone(), &opts, cores, init.clone())?
        };
        times.push(r.sample_seconds);
        if i == 0 {
            out = Some(r);
        }
    }
    let mut out = out.ok_or_else(|| anyhow!("--repeat must be >= 1"))?;
    out.repeat_seconds = times;
    if let Some(path) = draws_path {
        let file = std::fs::File::create_new(&path)?;
        // Catch aliases such as ./result and result before writing either stream.
        if let Some(json) = get("--out")
            && std::fs::canonicalize(json).ok() == Some(std::fs::canonicalize(&path)?)
        {
            std::fs::remove_file(path)?;
            return Err(anyhow!("--draws-out and --out refer to the same file"));
        }
        let mut writer = BufWriter::with_capacity(64 * 1024, file);
        for chain in &mut out.chains {
            for value in std::mem::take(&mut chain.draws) {
                writer.write_all(&value.to_le_bytes())?;
            }
        }
        writer.flush()?;
    }
    if let Some(path) = get("--out") {
        let mut writer = BufWriter::new(std::fs::File::create(path)?);
        serde_json::to_writer(&mut writer, &out)?;
        writer.flush()?;
    } else {
        println!("{}", serde_json::to_string(&out)?);
    }
    eprintln!(
        "sampled {} chains in {:.4}s, {} grad evals",
        out.chains.len(),
        out.sample_seconds,
        out.grad_evals
    );
    let g = &out.mass_matrix_guard;
    if g.triggered() {
        eprintln!(
            "mass-matrix guard: {} of {} chains fell back to the draw-based estimate \
             ({} of {} updates; largest grad/draw variance ratio {:.3e})",
            g.fallback_chains,
            out.chains.len(),
            g.fallback_updates,
            g.updates,
            g.max_ratio
        );
    }
    Ok(())
}
