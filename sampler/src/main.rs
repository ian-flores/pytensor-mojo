//! CLI: mojo-nuts --lib PATH --model NAME [--data FILE.f64] [--chains 4] [--tune 1000]
//!                [--draws 1000] [--seed 1] [--cores N] [--out out.json] [--repeat 1]
//!                [--target-accept 0.8] [--init FILE.f64] [--init-jitter 1]
//!                [--bench-evals N]
use std::sync::Arc;

use anyhow::{Result, anyhow};
use mojo_nuts::{Init, MojoLib, nutpie_like_settings, run_with_init};

const USAGE: &str = "\
usage: mojo-nuts --lib PATH --model NAME [options]

Samples a Mojo C-ABI model library (<NAME>_dim / <NAME>_logp_grad) with nuts-rs NUTS,
using nutpie's default settings (diagonal mass matrix, maxdepth 10, target_accept 0.8).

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
  --target-accept X  step-size adaptation target (default 0.8)
  --init FILE        little-endian float64 starting point (unconstrained, dim values); each
                     chain starts at it plus uniform(-J, J) jitter, redrawn up to 10 times
                     while logp is not finite (pm.sample's jitter+adapt_diag start).
                     Without --init, every coordinate starts uniform in (-2, 2).
  --init-jitter J    jitter half-width for --init (default 1; 0 starts every chain at FILE)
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
    let lib_path = get("--lib").ok_or_else(|| anyhow!("--lib required"))?;
    let model = get("--model").ok_or_else(|| anyhow!("--model required"))?;
    let chains: usize = get("--chains").map_or(Ok(4), |v| v.parse())?;
    let tune: u64 = get("--tune").map_or(Ok(1000), |v| v.parse())?;
    let draws: u64 = get("--draws").map_or(Ok(1000), |v| v.parse())?;
    let seed: u64 = get("--seed").map_or(Ok(1), |v| v.parse())?;
    let cores: usize = get("--cores").map_or(Ok(chains), |v| v.parse())?;
    let target_accept: f64 = get("--target-accept").map_or(Ok(0.8), |v| v.parse())?;
    if !(target_accept > 0.0 && target_accept < 1.0) {
        return Err(anyhow!("--target-accept must be in (0, 1)"));
    }
    let read_f64 = |p: String| -> Result<Vec<f64>> {
        Ok(std::fs::read(p)?
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| f64::from_le_bytes(*c))
            .collect())
    };
    let data = match get("--data") {
        Some(p) => read_f64(p)?,
        None => Vec::new(),
    };
    let jitter: f64 = get("--init-jitter").map_or(Ok(1.0), |v| v.parse())?;
    if !(jitter >= 0.0 && jitter.is_finite()) {
        return Err(anyhow!("--init-jitter must be finite and >= 0"));
    }
    let init = match get("--init") {
        Some(p) => Init::Jitter {
            point: read_f64(p)?,
            jitter,
            max_retries: 10,
        },
        None => Init::Uniform,
    };
    let lib = Arc::new(MojoLib::load(&lib_path, &model, data)?);
    if let Init::Jitter { point, .. } = &init
        && point.len() != lib.dim()
    {
        return Err(anyhow!(
            "--init has {} values, model dim is {}",
            point.len(),
            lib.dim()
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
        let mut settings = nutpie_like_settings(chains, tune, draws, seed + i as u64);
        settings.adapt_options.step_size_settings.target_accept = target_accept;
        let r = run_with_init(lib.clone(), settings, cores, init.clone())?;
        times.push(r.sample_seconds);
        if i == 0 {
            out = Some(r);
        }
    }
    let mut out = out.ok_or_else(|| anyhow!("--repeat must be >= 1"))?;
    out.repeat_seconds = times;
    let json = serde_json::to_string(&out)?;
    match get("--out") {
        Some(p) => std::fs::write(p, json)?,
        None => println!("{json}"),
    }
    eprintln!(
        "sampled {} chains in {:.4}s, {} grad evals",
        out.chains.len(),
        out.sample_seconds,
        out.grad_evals
    );
    Ok(())
}
