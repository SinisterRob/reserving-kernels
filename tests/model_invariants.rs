//! Small independent checks on uncertainty and the units of a fit.
use reserving_kernels::prelude::*;

#[test]
fn kalman_diffuse_prior_keeps_small_observation_variances() {
    // With a diffuse prior, the missing log payment is y10 + y01 - y00.
    // Three independent observation errors and one process error enter.
    let tri = Triangle::try_from_incremental_rows(&[&[100., 60.], &[115.]]).unwrap();
    for r in [1e-10_f64, 1e-8, 1e-5] {
        let fit = tri
            .kalman_with(KalmanReservingOptions {
                observation_variance: Some(r),
                ..KalmanReservingOptions::static_log_linear()
            })
            .unwrap();
        let expected_mean = 69. * (2. * r).exp();
        let expected_se = expected_mean * (4. * r).exp_m1().sqrt();
        assert!((fit.total_reserve / expected_mean - 1.).abs() < 1e-10);
        assert!(
            (fit.total_standard_error / expected_se - 1.).abs() < 1e-9,
            "R={r}, expected {expected_se}, got {}",
            fit.total_standard_error
        );
    }
}

#[test]
fn hertig_keeps_log_links_when_a_ratio_exceeds_float_range() {
    // Every origin reaches exactly the same ultimate. Both the link and
    // its reciprocal fall outside the representable range in one direction.
    for (a, b) in [(1e-250, 1e100), (1e100, 1e-250)] {
        let t = Triangle::try_from_upper_rows(&[&[a, b, b], &[a, b], &[a]]).unwrap();
        let r = t.hertig().unwrap();
        assert!(r.mu[0].is_finite());
        assert!((r.ultimate[2] / b - 1.).abs() < 1e-12);
        assert_eq!(r.total_variance, 0.);
        assert!((r.origin_reserve_quantile(2, 0.75).unwrap() / (b - a) - 1.).abs() < 1e-12);
    }
}

#[test]
fn hertig_total_includes_shared_estimation_error() {
    let t = Triangle::try_from_upper_rows(&[&[100., 120., 140.], &[100., 150.], &[130.]]).unwrap();
    let r = t.hertig().unwrap();
    let v = (1.25_f64.ln()).powi(2) / 2.;
    let shared = 2. * r.ultimate[1] * r.ultimate[2] * v.exp_m1();
    let expected = r.variance[1] + r.variance[2] + shared;
    assert!((r.total_variance / expected - 1.).abs() < 1e-13);
}

#[test]
fn paid_incurred_mature_origin_is_exact_and_has_no_process_risk() {
    let t = Triangle::try_from_upper_rows(&[&[100., 120., 1000.], &[100., 150.], &[130.]]).unwrap();
    let fit = t.paid_incurred_chain(&t).unwrap();
    assert_eq!(fit.ultimates[0], 1000.);
    assert_eq!(fit.reserves[0], 0.);
    assert_eq!(fit.standard_error[0], 0.);
}

#[test]
fn paid_incurred_equal_precisions_keep_process_and_parameter_risk() {
    // Independent paired log links with equal known variance v. The bridge
    // measures the difference and gives no information on their average.
    // At the last link there is one historical pair, so both components
    // have variance v/2. The previous link has two historical pairs.
    let t = Triangle::try_from_upper_rows(&[&[100., 120., 140.], &[100., 150.], &[130.]]).unwrap();
    for v in [0.01, 1e-170] {
        let opt = PicOptions::default()
            .with_incurred_variances([v; 3])
            .with_paid_variances([v; 2]);
        let r = t.paid_incurred_chain_with(&t, &opt).unwrap();
        assert!((r.predictive_log_variance[1] / v - 1.).abs() < 1e-12);
        assert!((r.predictive_log_variance[2] / v - 1.75).abs() < 1e-12);
        let aggregate =
            r.msep[1] + r.msep[2] + 2. * r.ultimates[1] * r.ultimates[2] * (v / 2.).exp_m1();
        assert!((r.total_msep / aggregate - 1.).abs() < 1e-12);
    }
}

fn clark_units(exact: bool) {
    let n = 6;
    let ages: Vec<_> = (0..n * n).map(|i| (i % n) as f64 + 0.5).collect();
    for curve in [GrowthCurve::Loglogistic, GrowthCurve::Weibull] {
        for scale in [1e-12, 1., 1e8] {
            let premium: Vec<_> = (0..n).map(|i| scale * (1. + i as f64 / 10.)).collect();
            let data = ages
                .iter()
                .enumerate()
                .map(|(i, &a)| 0.7 * premium[i / n] * curve.eval(a, 1.65, 2.4))
                .collect();
            let t = Triangle::try_new(n, n, data).unwrap();
            for exposure in [None, Some(premium.as_slice())] {
                let (ok, omega, theta) = if exact {
                    let fit = clark_mle_exact_age(
                        t.data(),
                        &ages,
                        n,
                        n,
                        t.observed_counts(),
                        exposure,
                        &ClarkExactAgeOptions::new(curve),
                    )
                    .unwrap();
                    (fit.converged, fit.omega, fit.theta)
                } else {
                    let opt = ClarkOptions::new(curve);
                    let fit = match exposure {
                        None => t.clark_ldf(&opt),
                        Some(p) => t.clark_cape_cod(p, &opt),
                    }
                    .unwrap();
                    (fit.converged, fit.omega, fit.theta)
                };
                assert!(
                    ok && (omega - 1.65).abs() < 1e-5 && (theta - 2.4).abs() < 1e-5,
                    "{curve:?} scale={scale} converged={ok} omega={omega} theta={theta}"
                );
            }
        }
    }
}

#[test]
fn clark_currency_units_do_not_change_the_growth_curve() {
    clark_units(false);
}

#[test]
fn exact_age_currency_units_do_not_change_the_growth_curve() {
    clark_units(true);
}

#[test]
fn ptf_precision_units_do_not_change_information_criteria_or_covariance() {
    let t = reserving_kernels::datasets::genins();
    let fit = |weight| {
        t.ptf(&PtfOptions::default().with_dev_weights(vec![weight; 10]))
            .unwrap()
    };
    let base = fit(1.);
    for scale in [1e-40, 1e306] {
        let r = fit(scale);
        assert!((r.sigma_sq / scale - base.sigma_sq).abs() < 1e-10);
        assert!((r.r_squared - base.r_squared).abs() < 1e-10);
        assert!((r.aic - base.aic).abs() < 1e-9);
        assert!((r.bic - base.bic).abs() < 1e-9);
        assert!((r.total_msep / base.total_msep - 1.).abs() < 1e-10);
        for (a, b) in r
            .coefficient_covariance
            .iter()
            .zip(&base.coefficient_covariance)
        {
            assert!((a - b).abs() < 1e-10);
        }
    }
}

#[test]
fn mack_bf_suffix_variance_survives_a_dominant_early_period() {
    let t =
        Triangle::try_from_incremental_rows(&[&[1., 1., 1.], &[2., 1.00000001], &[3.]]).unwrap();
    let fit = t.mack_bf(APriori::Ultimates(&[1.; 3]), &[0.; 3]).unwrap();
    // The second link has two observations. The final variance follows
    // the min rule using the first two sample variances, 1 and s2.
    let diff = t.get(1, 1) - t.get(1, 0) - 1.;
    let s2 = diff * diff / 2.;
    let norm = 2. + (1. + diff / 2.) + 1.;
    let expected = (s2 / 2. + s2 * s2).sqrt() / norm;
    assert!((fit.payout_se[0] / expected - 1.).abs() < 1e-8);
    assert!((fit.payout_se[1] * norm / s2 - 1.).abs() < 1e-8);
}

#[test]
fn mack_bf_keeps_representable_covariances_and_rejects_overflow() {
    use reserving_kernels::stochastic::mack_bf::analyze_from_components;
    let model = |size, se| {
        analyze_from_components(
            &[0.; 3],
            &[size; 3],
            &[0.; 3],
            &[0.5, 0.75, 1.],
            &[se, se, 0.],
            &[0.; 3],
            0.,
        )
    };
    let fit = model(1e180, 1e-180).unwrap();
    assert!((fit.total_covariance - 2.).abs() < 1e-12);
    assert!((fit.total_msep - 4.).abs() < 1e-12);
    assert!(matches!(model(1e180, 1.), Err(ReservingError::NotFinite)));
}

#[test]
fn kalman_with_calendar_drift_matches_joint_gaussian_conditioning() {
    let payments: &[&[f64]] = &[
        &[100., 60., 30., 15.],
        &[110., 65., 28.],
        &[135., 61.],
        &[155.],
    ];
    let triangle = Triangle::try_from_incremental_rows(payments).unwrap();
    let noise = 0.03;
    let opt = KalmanReservingOptions {
        observation_variance: Some(noise),
        origin_transition_var: 0.002,
        dev_transition_var: 0.004,
        calendar_transition_var: 0.01,
        calendar_drift: 0.02,
        diffuse_prior_var: 5.,
        include_calendar_state: true,
    };
    // Form the joint distribution of all 16 log payments without filtering.
    // Each random walk shares its initial level and all steps up to the
    // earlier date. Development zero is fixed. Calendar steps start at t=2.
    let time = |k: usize| k / 4 + k % 4;
    let trend = |k| opt.calendar_drift * time(k).saturating_sub(1) as f64;
    let cov = |k: usize, l: usize| {
        let t = time(k).min(time(l));
        let mut v = 1e-10 + opt.calendar_transition_var * t.saturating_sub(1) as f64;
        if k / 4 == l / 4 {
            v += opt.diffuse_prior_var + opt.origin_transition_var * t as f64;
        }
        if k % 4 == l % 4 && !k.is_multiple_of(4) {
            v += opt.diffuse_prior_var + opt.dev_transition_var * t as f64;
        }
        if k == l {
            v += noise;
        }
        v
    };
    let (observed, future): (Vec<_>, Vec<_>) = (0..16).partition(|&k| time(k) < 4);
    let cross = |k| observed.iter().map(|&l| cov(k, l)).collect::<Vec<_>>();
    let matrix: Vec<_> = observed.iter().flat_map(|&k| cross(k)).collect();
    let residual: Vec<_> = observed
        .iter()
        .map(|&k| payments[k / 4][k % 4].ln() - trend(k))
        .collect();
    let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(a, b)| a * b).sum::<f64>();
    let mut means = [0.; 16];
    let mut weights = vec![Vec::new(); 16];
    for &k in &future {
        let row = cross(k);
        weights[k] = actuarial_core::linalg::cholesky_solve(&matrix, observed.len(), &row).unwrap();
        let mu = trend(k) + dot(&weights[k], &residual);
        let var = cov(k, k) - dot(&weights[k], &row);
        means[k] = (mu + 0.5 * var).exp();
    }
    let mut total_var = 0.;
    let mut origin_var = [0.; 4];
    for &k in &future {
        for &l in &future {
            let conditional = cov(k, l) - dot(&weights[k], &cross(l));
            let amount_cov = means[k] * means[l] * conditional.exp_m1();
            total_var += amount_cov;
            if k / 4 == l / 4 {
                origin_var[k / 4] += amount_cov;
            }
        }
    }
    let fit = triangle.kalman_with(opt).unwrap();
    for (i, row) in means.as_chunks::<4>().0.iter().enumerate().skip(1) {
        assert!((fit.reserve[i] / row.iter().sum::<f64>() - 1.).abs() < 1e-10);
        assert!((fit.standard_error[i] / origin_var[i].sqrt() - 1.).abs() < 1e-10);
    }
    assert!((fit.total_reserve / means.iter().sum::<f64>() - 1.).abs() < 1e-10);
    assert!((fit.total_standard_error / total_var.sqrt() - 1.).abs() < 1e-10);
}

#[test]
fn ptf_nonuniform_precision_and_exposure_match_weighted_line() {
    use reserving_kernels::stochastic::ptf_regression::{
        CalendarSpec, DevelopmentSpec, LogNormalMeanMode,
    };
    let triangle =
        Triangle::try_from_incremental_rows(&[&[20., 14., 6.], &[33., 15.], &[45.]]).unwrap();
    let exposure = [2., 3., 5.];
    let weights = [1., 4., 0.5];
    let fit = triangle
        .ptf(
            &PtfOptions::default()
                .with_calendar(CalendarSpec::None)
                .with_development(DevelopmentSpec::PiecewiseLinear { knots: vec![] })
                .with_dev_weights(weights)
                .with_exposure(exposure)
                .with_mean_mode(LogNormalMeanMode::FullPredictive),
        )
        .unwrap();
    // Fit the two-parameter line to log payments per exposure by centering.
    let observed = [(0, 10_f64), (1, 7.), (2, 3.), (0, 11.), (1, 5.), (0, 9.)];
    let sum = |f: &dyn Fn(f64, f64) -> f64| {
        observed
            .iter()
            .map(|&(j, y)| weights[j] * f(j as f64, y.ln()))
            .sum::<f64>()
    };
    let mass = sum(&|_, _| 1.);
    let x_bar = sum(&|x, _| x) / mass;
    let y_bar = sum(&|_, y| y) / mass;
    let xx = sum(&|x, _| (x - x_bar).powi(2));
    let slope = sum(&|x, y| (x - x_bar) * (y - y_bar)) / xx;
    let intercept = y_bar - slope * x_bar;
    let dispersion = sum(&|x, y| (y - intercept - x * slope).powi(2)) / 4.;
    let cov = |x: f64, z: f64| dispersion * (1. / mass + (x - x_bar) * (z - x_bar) / xx);
    let expected = [
        cov(0., 0.),
        -x_bar * dispersion / xx,
        -x_bar * dispersion / xx,
        dispersion / xx,
    ];
    for (actual, target) in fit.coefficient_covariance.iter().zip(expected) {
        assert!((actual - target).abs() < 1e-12);
    }
    assert!((fit.sigma_sq - dispersion).abs() < 1e-12);
    let future = [(1, 2), (2, 1), (2, 2)];
    let means = future.map(|(i, j)| {
        let x = j as f64;
        exposure[i]
            * (intercept + x * slope + f64::midpoint(cov(x, x), dispersion / weights[j])).exp()
    });
    let mut variance = 0.;
    for (a, &(_, j)) in future.iter().enumerate() {
        for (b, &(_, k)) in future.iter().enumerate() {
            let noise = if a == b { dispersion / weights[j] } else { 0. };
            variance += means[a] * means[b] * (cov(j as f64, k as f64) + noise).exp_m1();
        }
    }
    assert!((fit.total_reserve / means.iter().sum::<f64>() - 1.).abs() < 1e-12);
    assert!((fit.total_msep / variance - 1.).abs() < 1e-12);
}

#[test]
fn exact_age_clark_distinguishes_interior_fit_from_search_limit() {
    let curve = GrowthCurve::Loglogistic;
    let ages = (0..36)
        .map(|i| 1.0 + (f64::from(i % 6) - 2.5) * 0.003)
        .collect::<Vec<_>>();
    let weights = [1., 2.5, 0.25, 0.75, 3., 1.5];
    for omega in [50., 100.000_001] {
        let values: Vec<_> = ages
            .iter()
            .enumerate()
            .map(|(k, &age)| 3. * weights[k / 6] * curve.eval(age, omega, 1.))
            .collect();
        let fit = clark_mle_exact_age(
            &values,
            &ages,
            6,
            6,
            &[6, 5, 4, 3, 2, 1],
            Some(&weights),
            &ClarkExactAgeOptions::new(curve),
        )
        .unwrap();
        assert!(
            (fit.omega - omega.min(100.)).abs() < 0.001,
            "omega {}",
            fit.omega
        );
        assert_eq!(
            fit.converged,
            omega < 100.,
            "omega {} score {}",
            fit.omega,
            fit.max_grad_norm
        );
        // At a constrained solution the fitted ELR need not equal the
        // generating value. It must still balance used exposure with losses.
        let used: f64 = weights
            .iter()
            .enumerate()
            .map(|(i, w)| w * curve.eval(ages[i * 6 + 5 - i], fit.omega, fit.theta))
            .sum();
        let latest: f64 = (0..6).map(|i| values[i * 6 + 5 - i]).sum();
        assert!((fit.elr.unwrap() * used / latest - 1.).abs() < 1e-12);
        if omega < 100. {
            assert!((fit.elr.unwrap() - 3.).abs() < 1e-5);
        }
    }
}
