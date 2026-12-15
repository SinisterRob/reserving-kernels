use reserving_kernels::datasets::genins;
#[allow(unused_imports)]
use reserving_kernels::prelude::*;
use reserving_kernels::stochastic::bootstrap_odp::fit_odp;
use reserving_kernels::validate::MonotonicityPolicy;

#[test]
fn bayesian_odp_flat_prior_recovers_chain_ladder_and_odp_msep() {
    let tri = genins();
    let odp = fit_odp(&tri.view(), 1.0, MonotonicityPolicy::Strict).expect("odp");

    let opts = BayesianOdpOptions {
        prior_sd: 1.0e4,
        ..BayesianOdpOptions::default()
    };
    let bayes = bayesian_odp_laplace(&tri.view(), &opts).expect("bayesian odp");
    assert!(bayes.converged);

    let rel_err_res = (bayes.total_reserve - odp.total_reserve).abs() / odp.total_reserve;
    assert!(
        rel_err_res < 1e-8,
        "bayes={} odp={} rel={rel_err_res}",
        bayes.total_reserve,
        odp.total_reserve
    );

    let rel_err_pe = (bayes.prediction_error - odp.analytic_total_prediction_error).abs()
        / odp.analytic_total_prediction_error;
    assert!(
        rel_err_pe < 1e-4,
        "bayes_pe={} odp_pe={} rel={rel_err_pe}",
        bayes.prediction_error,
        odp.analytic_total_prediction_error
    );
}

#[test]
fn bayesian_odp_empirical_bayes_converges() {
    let tri = genins();
    let opts = BayesianOdpOptions {
        empirical_bayes: true,
        ..BayesianOdpOptions::default()
    };
    let res = bayesian_odp_laplace(&tri.view(), &opts).expect("eb odp");
    assert!(res.converged);
    assert!(res.prior_sd > 0.0 && res.total_reserve > 0.0);
    assert!(res.prediction_error > 0.0);
}

fn raa() -> reserving_kernels::types::Triangle {
    const NAN: f64 = f64::NAN;
    #[rustfmt::skip]
    let data = vec![
        5012.0,  8269.0, 10907.0, 11805.0, 13539.0, 16181.0, 18009.0, 18608.0, 18662.0, 18834.0,
         106.0,  4285.0,  5396.0, 10666.0, 13782.0, 15599.0, 15496.0, 16169.0, 16704.0,     NAN,
        3410.0,  8992.0, 13873.0, 16141.0, 18735.0, 22214.0, 22863.0, 23466.0,     NAN,     NAN,
        5655.0, 11555.0, 15766.0, 21266.0, 23425.0, 26083.0, 27067.0,     NAN,     NAN,     NAN,
        1092.0,  9565.0, 15836.0, 22169.0, 25955.0, 26180.0,     NAN,     NAN,     NAN,     NAN,
        1513.0,  6445.0, 11702.0, 12935.0, 15852.0,     NAN,     NAN,     NAN,     NAN,     NAN,
         557.0,  4020.0, 10946.0, 12314.0,     NAN,     NAN,     NAN,     NAN,     NAN,     NAN,
        1351.0,  6947.0, 13112.0,     NAN,     NAN,     NAN,     NAN,     NAN,     NAN,     NAN,
        3133.0,  5395.0,     NAN,     NAN,     NAN,     NAN,     NAN,     NAN,     NAN,     NAN,
        2063.0,     NAN,     NAN,     NAN,     NAN,     NAN,     NAN,     NAN,     NAN,     NAN,
    ];
    reserving_kernels::types::Triangle::try_new(10, 10, data).unwrap()
}

#[test]
fn meyers_lcl_and_ccl_converge_with_healthy_ess_and_monotonic_sigmas() {
    // 10x10 GenIns and RAA, both models and both prior families: the
    // adaptive SNIS must clear min_ess (fit would otherwise return Err).
    for (name, tri) in [("genins", genins()), ("raa", raa())] {
        for priors in [
            MeyersPriors::monograph_2015(),
            MeyersPriors::smooth_gaussian(),
        ] {
            for model in [MeyersModel::Lcl, MeyersModel::Ccl] {
                let opts = MeyersOptions {
                    model,
                    priors,
                    ..MeyersOptions::default()
                };
                let fit = meyers_laplace_snis(&tri.view(), &opts)
                    .unwrap_or_else(|e| panic!("{name} {model:?} {:?}: {e}", priors.family));
                eprintln!(
                    "{name} {model:?} {:?}: ess={:.1} mean={:.0} sd={:.0} rho={:.3}",
                    priors.family,
                    fit.ess,
                    fit.total_mean_reserve,
                    fit.total_sd_reserve,
                    fit.rho_map
                );
                assert!(fit.converged, "{name} {model:?}");
                assert!(!fit.laplace_fallback);
                assert!(fit.ess >= fit.min_ess, "{name} {model:?} ess={}", fit.ess);
                assert!(fit.ess >= 200.0, "{name} {model:?} ess={}", fit.ess);
                assert!(fit.total_mean_reserve > 0.0 && fit.total_sd_reserve > 0.0);
                assert!((-1.0..=1.0).contains(&fit.rho_map));
                for j in 0..(fit.sigma_map.len() - 1) {
                    assert!(fit.sigma_map[j] >= fit.sigma_map[j + 1]);
                }
            }
        }
    }
}

#[test]
fn meyers_min_ess_gate_errors_or_falls_back_to_laplace() {
    let tri = genins();
    let strict = MeyersOptions {
        n_samples: 64,
        adaptation_rounds: 0,
        min_ess_fraction: 1.0,
        ..MeyersOptions::default()
    };
    assert!(matches!(
        meyers_laplace_snis(&tri.view(), &strict),
        Err(ReservingError::InvalidParameter(_))
    ));
    let fallback = MeyersOptions {
        fallback_to_laplace: true,
        ..strict
    };
    let fit = meyers_laplace_snis(&tri.view(), &fallback).expect("fallback");
    assert!(fit.laplace_fallback);
    assert!(!fit.converged);
    assert!(fit.total_mean_reserve > 0.0);
}

#[test]
fn meyers_bivariate_ccl_captures_positive_cross_line_correlation() {
    let t1 = genins();
    // Scaled copy with deterministic jitter => strong (but not degenerate)
    // positive cross-line residual correlation. An exact scaled copy (or a
    // 2% jitter) piles the ρ_12 posterior up near 1, where the joint sampler's
    // pooled ESS falls below the documented `min_ess_fraction · n_draws` gate.
    let n = 10;
    let mut data2 = vec![f64::NAN; n * n];
    for i in 0..n {
        for j in 0..(n - i) {
            let jitter = 1.0 + 0.1 * (((i * 7 + j * 13) % 5) as f64 - 2.0);
            data2[i * n + j] = t1.get(i, j) * 1.5 * jitter;
        }
    }
    let t2 = reserving_kernels::types::Triangle::try_new(n, n, data2).unwrap();
    let opts = MeyersOptions {
        model: MeyersModel::Ccl,
        n_samples: 4096,
        seed: 42069,
        ..MeyersOptions::default()
    };
    let bi = meyers_bivariate_ccl(&t1.view(), &t2.view(), &opts).expect("bivariate ccl");
    assert!(bi.cross_line_rho > 0.5, "rho12={}", bi.cross_line_rho);
    assert_eq!(bi.n_draws, (opts.adaptation_rounds + 1) * opts.n_samples);
    assert!(bi.ess >= opts.min_ess_fraction * bi.n_draws as f64);
    assert!(bi.ess <= bi.n_draws as f64);
    assert!(bi.converged);
    assert!(bi.portfolio_mean_reserve > 0.0);
    assert!(bi.portfolio_sd_reserve > 0.0);
}

#[test]
fn meyers_ess_gate_compares_pooled_ess_with_pooled_draws() {
    let tri = genins();
    let base = MeyersOptions {
        model: MeyersModel::Lcl,
        n_samples: 256,
        adaptation_rounds: 3,
        min_ess_fraction: 0.0,
        ..MeyersOptions::default()
    };
    let fit = meyers_laplace_snis(&tri.view(), &base).expect("lcl");
    assert_eq!(fit.n_draws, 4 * 256);
    assert_eq!(fit.min_ess, 0.0);
    assert!(fit.ess > 0.0 && fit.ess <= fit.n_draws as f64);
    let frac = fit.ess / fit.n_draws as f64;
    // A threshold between the pooled fraction and the (larger) ESS / n_samples
    // ratio must reject: the gate is no longer (rounds + 1)x looser.
    assert!(fit.ess / 256.0 > 1.5 * frac);
    let gated = MeyersOptions {
        min_ess_fraction: (1.2 * frac).min(1.0),
        ..base.clone()
    };
    assert!(matches!(
        meyers_laplace_snis(&tri.view(), &gated),
        Err(ReservingError::InvalidParameter(_))
    ));
    let passing = MeyersOptions {
        min_ess_fraction: 0.8 * frac,
        ..base
    };
    let ok = meyers_laplace_snis(&tri.view(), &passing).expect("passes gate");
    assert!((ok.min_ess - 0.8 * frac * ok.n_draws as f64).abs() < 1e-9);
    assert_eq!(ok.low_ess_warning, ok.ess < 0.1 * ok.n_draws as f64);
}

#[test]
fn meyers_rejects_pooled_draw_counts_above_the_iteration_cap() {
    let tri = genins();
    let opts = MeyersOptions {
        n_samples: usize::MAX / 2,
        ..MeyersOptions::default()
    };
    assert_eq!(
        meyers_laplace_snis(&tri.view(), &opts).unwrap_err(),
        ReservingError::InvalidIterations
    );
    let opts = MeyersOptions {
        n_samples: 1 << 20,
        adaptation_rounds: usize::MAX,
        ..MeyersOptions::default()
    };
    assert_eq!(
        meyers_laplace_snis(&tri.view(), &opts).unwrap_err(),
        ReservingError::InvalidIterations
    );
}

#[test]
fn meyers_monograph_with_earned_premium() {
    // Primary Monograph 1 path: alpha_i prior centred on ln(Prem_i) + logelr.
    let tri = genins();
    let n = 10;
    let cl = fit_odp(&tri.view(), 1.0, MonotonicityPolicy::Strict).unwrap();
    // Premium with a 65% expected loss ratio on the chain-ladder ultimates.
    let premium: Vec<f64> = (0..n)
        .map(|i| (tri.get(i, n - 1 - i) + cl.origin_reserves[i]) / 0.65)
        .collect();
    for model in [MeyersModel::Lcl, MeyersModel::Ccl] {
        let opts = MeyersOptions {
            model,
            earned_premium: Some(premium.clone()),
            priors: MeyersPriors::monograph_2015(),
            n_samples: 512,
            adaptation_rounds: 3,
            ..MeyersOptions::default()
        };
        let fit = meyers_laplace_snis(&tri.view(), &opts).expect("premium fit");
        assert!(!fit.laplace_fallback, "{model:?}");
        assert!(fit.ess >= fit.min_ess, "{model:?}");
        assert!(
            (fit.log_elr_map - 0.65f64.ln()).abs() < 0.25,
            "{model:?}: logelr={}",
            fit.log_elr_map
        );
        let rel = (fit.total_mean_reserve - cl.total_reserve).abs() / cl.total_reserve;
        assert!(
            rel < 0.35,
            "{model:?}: mean={} cl={}",
            fit.total_mean_reserve,
            cl.total_reserve
        );
        assert!(fit.total_sd_reserve > 0.0);
        assert_eq!(fit.origin_mean_reserves[0], 0.0);
    }

    let bad_len = MeyersOptions {
        earned_premium: Some(vec![1.0e6; n - 1]),
        ..MeyersOptions::default()
    };
    assert_eq!(
        meyers_laplace_snis(&tri.view(), &bad_len).unwrap_err(),
        ReservingError::ShapeMismatch
    );
    let mut zero = premium.clone();
    zero[4] = 0.0;
    let bad_val = MeyersOptions {
        earned_premium: Some(zero),
        ..MeyersOptions::default()
    };
    assert!(matches!(
        meyers_laplace_snis(&tri.view(), &bad_val),
        Err(ReservingError::NonPositive(_))
    ));
}

fn pearson_dispersion_at(tri: &reserving_kernels::types::Triangle, theta: &[f64]) -> f64 {
    let n = tri.n_origins();
    let p = 2 * n - 1;
    let mut chi2 = 0.0;
    let mut n_obs = 0usize;
    for i in 0..n {
        let mut prev = 0.0;
        for j in 0..(n - i) {
            let c = tri.get(i, j);
            let y = c - prev;
            prev = c;
            let mu = (theta[i] + if j == 0 { 0.0 } else { theta[n + j - 1] }).exp();
            chi2 += (y - mu).powi(2) / mu;
            n_obs += 1;
        }
    }
    chi2 / (n_obs - p) as f64
}

#[test]
fn bayesian_odp_dispersion_is_consistent_with_the_reported_map() {
    // An informative prior makes the phi = 1 MAP differ from the final MAP;
    // the reported dispersion must be the Pearson estimate at theta_map.
    let tri = genins();
    let opts = BayesianOdpOptions {
        prior_sd: 3.0,
        ..BayesianOdpOptions::default()
    };
    let res = bayesian_odp_laplace(&tri.view(), &opts).unwrap();
    assert!(res.converged);
    let phi = pearson_dispersion_at(&tri, &res.theta_map);
    assert!(
        (res.dispersion - phi).abs() <= 1e-8 * phi,
        "reported {} vs Pearson at MAP {phi}",
        res.dispersion
    );
    assert!(
        (res.process_variance - res.dispersion * res.total_reserve).abs()
            <= 1e-6 * res.process_variance
    );

    let eb = bayesian_odp_laplace(
        &tri.view(),
        &BayesianOdpOptions {
            empirical_bayes: true,
            ..BayesianOdpOptions::default()
        },
    )
    .unwrap();
    let phi_eb = pearson_dispersion_at(&tri, &eb.theta_map);
    assert!((eb.dispersion - phi_eb).abs() <= 1e-8 * phi_eb);
}

#[test]
fn bayesian_odp_prior_mean_centres_the_shrinkage() {
    let tri = genins();
    let flat = bayesian_odp_laplace(
        &tri.view(),
        &BayesianOdpOptions {
            prior_sd: 1.0e4,
            ..BayesianOdpOptions::default()
        },
    )
    .unwrap();
    // A tight prior centred at the (flat-prior) MLE leaves the MAP in place...
    let centred = bayesian_odp_laplace(
        &tri.view(),
        &BayesianOdpOptions {
            prior_sd: 0.05,
            prior_mean: Some(flat.theta_map.clone()),
            ..BayesianOdpOptions::default()
        },
    )
    .unwrap();
    assert!(centred.converged);
    for (a, b) in centred.theta_map.iter().zip(&flat.theta_map) {
        assert!((a - b).abs() < 1e-6, "{a} vs {b}");
    }
    assert!((centred.total_reserve - flat.total_reserve).abs() < 1e-5 * flat.total_reserve);
    // ...and shrinks the parameter uncertainty.
    assert!(centred.estimation_variance < 0.5 * flat.estimation_variance);

    // The same tight prior around zero (default mean) drags the fit away.
    let zero_centred = bayesian_odp_laplace(
        &tri.view(),
        &BayesianOdpOptions {
            prior_sd: 0.05,
            ..BayesianOdpOptions::default()
        },
    );
    if let Ok(z) = zero_centred {
        assert!((z.total_reserve - flat.total_reserve).abs() > 0.01 * flat.total_reserve);
    }

    let bad = BayesianOdpOptions {
        prior_mean: Some(vec![0.0; 18]),
        ..BayesianOdpOptions::default()
    };
    assert_eq!(
        bayesian_odp_laplace(&tri.view(), &bad).unwrap_err(),
        ReservingError::ShapeMismatch
    );
    let nan = BayesianOdpOptions {
        prior_mean: Some(vec![f64::NAN; 19]),
        ..BayesianOdpOptions::default()
    };
    assert_eq!(
        bayesian_odp_laplace(&tri.view(), &nan).unwrap_err(),
        ReservingError::NotFinite
    );
}

/// Codex review (PR #14): when the `(θ_MAP, φ)` fixed point is cut off at its
/// iteration cap, the reported dispersion must be the one the posterior
/// covariance was evaluated at, and `converged` must report the cut-off.
#[test]
fn bayesian_odp_dispersion_is_consistent_with_reported_covariance() {
    let tri = Triangle::try_new(
        3,
        3,
        vec![
            1000.0,
            3000.0,
            4000.0,
            2000.0,
            6500.0,
            f64::NAN,
            1500.0,
            f64::NAN,
            f64::NAN,
        ],
    )
    .unwrap();
    let opts = BayesianOdpOptions {
        prior_sd: 1.2675,
        ..BayesianOdpOptions::default()
    };
    let r = bayesian_odp_laplace(&tri.view(), &opts).unwrap();
    // The fixed point does not settle within its cap on this triangle.
    assert!(!r.converged);
    assert!(r.dispersion.is_finite() && r.dispersion > 0.0);
    assert!(
        (r.process_variance - r.dispersion * r.total_reserve).abs()
            <= 1e-12 * r.process_variance.abs()
    );
}

#[test]
fn bayesian_odp_keeps_large_representable_means() {
    let tri = genins();
    let scale = 1e14;
    let large = Triangle::try_new(10, 10, tri.data().iter().map(|v| v * scale).collect()).unwrap();
    let mut options = BayesianOdpOptions {
        prior_sd: 1e4,
        ..Default::default()
    };
    // Translate the prior with the ten origin levels, leaving development alone.
    let base = bayesian_odp_laplace(&tri.view(), &options).unwrap();
    let mut prior = vec![0.; 19];
    prior[..10].fill(scale.ln());
    options.prior_mean = Some(prior);
    let fit = bayesian_odp_laplace(&large.view(), &options).unwrap();
    assert!(fit.converged);
    assert!((fit.total_reserve / scale / base.total_reserve - 1.).abs() < 1e-8);
    assert!((fit.prediction_error / scale / base.prediction_error - 1.).abs() < 1e-8);
}

#[test]
fn bayesian_odp_rejects_unrepresentable_precision() {
    let tri = genins();
    for prior_sd in [1e-200, 1e200] {
        let options = BayesianOdpOptions {
            prior_sd,
            ..Default::default()
        };
        assert!(matches!(
            bayesian_odp_laplace(&tri.view(), &options),
            Err(ReservingError::NotFinite)
        ));
    }
}
