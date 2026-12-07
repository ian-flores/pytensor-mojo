//! Integration test: load the Mojo eight-schools library and sample a short run.
use std::path::PathBuf;
use std::sync::Arc;

use mojo_nuts::{
    Init, MassMatrix, MojoLib, NutsOptions, nutpie_like_settings, run, run_options, run_with_init,
};

fn lib_path() -> Option<String> {
    // libes8.dylib on macOS, libes8.so on Linux (as build.sh names it).
    let name = format!("libes8{}", std::env::consts::DLL_SUFFIX);
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../mojo_capi")
        .join(name);
    p.exists().then(|| p.to_string_lossy().into_owned())
}

#[test]
fn es8_gradient_matches_finite_differences() {
    let Some(path) = lib_path() else { return };
    let lib = MojoLib::load(&path, "es8", Vec::new()).expect("load");
    assert_eq!(lib.dim(), 10);
    let x: Vec<f64> = (0..10).map(|i| 0.1 * i as f64 - 0.3).collect();
    let mut g = vec![0.0; 10];
    let (rc, _) = lib.eval(&x, &mut g);
    assert_eq!(rc, 0);
    let h = 1e-6;
    let mut tmp = vec![0.0; 10];
    for i in 0..10 {
        let (mut xp, mut xm) = (x.clone(), x.clone());
        xp[i] += h;
        xm[i] -= h;
        let fd = (lib.eval(&xp, &mut tmp).1 - lib.eval(&xm, &mut tmp).1) / (2.0 * h);
        assert!(
            (fd - g[i]).abs() < 1e-5 * (1.0 + g[i].abs()),
            "i={i} fd={fd} g={}",
            g[i]
        );
    }
}

#[test]
fn es8_short_run_produces_draws() {
    let Some(path) = lib_path() else { return };
    let lib = Arc::new(MojoLib::load(&path, "es8", Vec::new()).expect("load"));
    let out = run(lib, nutpie_like_settings(2, 200, 100, 3), 2).expect("run");
    assert_eq!(out.chains.len(), 2);
    for c in &out.chains {
        assert_eq!(c.n_draws, 100);
        assert_eq!(c.draws.len(), 100 * 10);
        assert!(c.draws.iter().all(|v| v.is_finite()));
    }
    assert!(out.grad_evals > 0);
}

#[test]
fn es8_jitter_init_runs_and_checks_dim() {
    let Some(path) = lib_path() else { return };
    let lib = Arc::new(MojoLib::load(&path, "es8", Vec::new()).expect("load"));
    let init = Init::Jitter {
        point: vec![0.0; lib.dim()],
        jitter: 1.0,
        max_retries: 10,
    };
    let out =
        run_with_init(lib.clone(), nutpie_like_settings(2, 200, 100, 5), 2, init).expect("run");
    assert_eq!(out.chains.len(), 2);
    assert!(
        out.chains
            .iter()
            .all(|c| c.draws.iter().all(|v| v.is_finite()))
    );
    let bad = Init::Jitter {
        point: vec![0.0; lib.dim() + 1],
        jitter: 1.0,
        max_retries: 10,
    };
    assert!(run_with_init(lib, nutpie_like_settings(1, 10, 10, 5), 1, bad).is_err());
}

#[test]
fn es8_draw_stats_are_consistent() {
    let Some(path) = lib_path() else { return };
    let lib = Arc::new(MojoLib::load(&path, "es8", Vec::new()).expect("load"));
    let out = run(lib.clone(), nutpie_like_settings(2, 200, 100, 3), 2).expect("run");
    let mut g = vec![0.0; lib.dim()];
    for c in &out.chains {
        let s = &c.stats;
        for v in [
            &s.lp,
            &s.energy,
            &s.energy_error,
            &s.max_energy_error,
            &s.acceptance_rate,
            &s.step_size,
            &s.step_size_bar,
        ] {
            assert_eq!(v.len(), c.n_draws);
        }
        assert_eq!(s.tree_depth.len(), c.n_draws);
        assert_eq!(s.reached_max_treedepth.len(), c.n_draws);
        assert_eq!(s.index_in_trajectory.len(), c.n_draws);
        for i in 0..c.n_draws {
            // lp is the model log density at the stored draw
            let (rc, lp) = lib.eval(&c.draws[i * lib.dim()..(i + 1) * lib.dim()], &mut g);
            assert_eq!(rc, 0);
            assert!(
                (lp - s.lp[i]).abs() < 1e-9 * (1.0 + lp.abs()),
                "{lp} {}",
                s.lp[i]
            );
            // nuts-rs counts completed doublings: a draw at depth d took at most
            // 2^(d+1) - 1 leapfrog steps (the last, rejected doubling included)
            assert!(c.n_steps[i] < 1u64 << (s.tree_depth[i] + 1));
            assert!((0.0..=1.0).contains(&s.acceptance_rate[i]));
            assert!(s.energy[i].is_finite() && s.energy[i] >= -s.lp[i] - 1e-9);
            // nuts-rs jitters the step size per draw around the adapted step_size_bar
            assert!(s.step_size[i] > 0.0 && s.step_size[i].is_finite());
            assert_eq!(s.step_size_bar[i], s.step_size_bar[0]);
        }
    }
}

#[test]
fn es8_default_options_match_nutpie_like_settings_bitwise() {
    let Some(path) = lib_path() else { return };
    let lib = Arc::new(MojoLib::load(&path, "es8", Vec::new()).expect("load"));
    let opts = NutsOptions {
        chains: 2,
        tune: 200,
        draws: 100,
        seed: 11,
        ..Default::default()
    };
    let a = run_options(lib.clone(), &opts, 2, Init::Uniform).expect("run");
    let b = run(lib, nutpie_like_settings(2, 200, 100, 11), 2).expect("run");
    assert_eq!(a.settings, b.settings);
    for (x, y) in a.chains.iter().zip(&b.chains) {
        assert_eq!(x.draws, y.draws);
    }
}

#[test]
fn es8_low_rank_and_maxdepth_options() {
    let Some(path) = lib_path() else { return };
    let lib = Arc::new(MojoLib::load(&path, "es8", Vec::new()).expect("load"));
    let opts = NutsOptions {
        chains: 2,
        tune: 200,
        draws: 100,
        mass_matrix: MassMatrix::LowRank,
        maxdepth: 3,
        ..Default::default()
    };
    let out = run_options(lib.clone(), &opts, 2, Init::Uniform).expect("run");
    let mm = &out.settings["adapt_options"]["mass_matrix_options"];
    assert!(mm.get("eigval_cutoff").is_some(), "{mm}");
    assert_eq!(out.settings["maxdepth"], 3);
    for c in &out.chains {
        assert!(c.draws.iter().all(|v| v.is_finite()));
        assert!(c.stats.tree_depth.iter().all(|&d| d <= 3));
    }
    let bad = NutsOptions {
        maxdepth: 0,
        ..Default::default()
    };
    assert!(run_options(lib, &bad, 1, Init::Uniform).is_err());
    assert!("dense".parse::<MassMatrix>().is_err());
}

#[test]
fn es8_draw_mass_matrix_turns_off_grad_based_estimate() {
    // Issue #29: `draw` is the default diagonal adaptation estimated from var(draws) only.
    let Some(path) = lib_path() else { return };
    let lib = Arc::new(MojoLib::load(&path, "es8", Vec::new()).expect("load"));
    let base = NutsOptions {
        chains: 2,
        tune: 200,
        draws: 100,
        seed: 5,
        ..Default::default()
    };
    let draw = NutsOptions {
        mass_matrix: MassMatrix::Draw,
        ..base.clone()
    };
    let a = run_options(lib.clone(), &base, 2, Init::Uniform).expect("run");
    let b = run_options(lib, &draw, 2, Init::Uniform).expect("run");
    let flag = |o: &mojo_nuts::RunOut| {
        o.settings["adapt_options"]["mass_matrix_options"]["use_grad_based_estimate"].clone()
    };
    assert_eq!(flag(&a), true);
    assert_eq!(flag(&b), false);
    assert_eq!("draw".parse::<MassMatrix>().unwrap(), MassMatrix::Draw);
    for c in &b.chains {
        assert!(c.draws.iter().all(|v| v.is_finite()));
    }
    // only the estimator differs
    let (mut sa, mut sb) = (a.settings.clone(), b.settings.clone());
    sa["adapt_options"]["mass_matrix_options"]["use_grad_based_estimate"] = false.into();
    sb["adapt_options"]["mass_matrix_options"]["use_grad_based_estimate"] = false.into();
    assert_eq!(sa, sb);
}
