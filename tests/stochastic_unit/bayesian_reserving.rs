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
    // Scaled copy with small deterministic jitter => strong (but not
    // degenerate) positive cross-line residual correlation. An exact scaled
    // copy makes the ρ_12 posterior improper (mass piles up at ρ_12 → 1).
    let n = 10;
    let mut data2 = vec![f64::NAN; n * n];
    for i in 0..n {
        for j in 0..(n - i) {
            let jitter = 1.0 + 0.02 * (((i * 7 + j * 13) % 5) as f64 - 2.0);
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
    assert!(bi.ess >= opts.min_ess_fraction * opts.n_samples as f64);
    assert!(bi.converged);
    assert!(bi.portfolio_mean_reserve > 0.0);
    assert!(bi.portfolio_sd_reserve > 0.0);
}
