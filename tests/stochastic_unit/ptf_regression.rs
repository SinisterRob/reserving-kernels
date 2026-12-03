#[allow(unused_imports)]
use reserving_kernels::prelude::*;
use reserving_kernels::stochastic::ptf_regression::*;
use reserving_kernels::types::Triangle;

const NAN: f64 = f64::NAN;

#[test]
fn ptf_recovers_exact_inflation_shock_parameters_and_future_reserves() {
    // Synthetic 8x8 incremental triangle with known development curve and a
    // sharp calendar-year inflation shock at calendar year t = 4:
    //   iota_t = 0.04 for t <= 4, jumping to 0.14 (+0.10 shock) for t > 4.
    let n = 8usize;
    let alpha0 = 10.0_f64;
    let dev_cum = [0.0, 0.35, 0.15, -0.25, -0.70, -1.20, -1.75, -2.30];
    let iota_pre = 0.04_f64;
    let iota_shift = 0.10_f64;
    let knot = 4usize;

    let mut cum_data = vec![NAN; n * n];
    let mut true_reserve = 0.0;
    for i in 0..n {
        let mut running = 0.0;
        for j in 0..n {
            let t = i + j;
            let cal = iota_pre * t as f64 + iota_shift * t.saturating_sub(knot) as f64;
            let inc = (alpha0 + dev_cum[j] + cal).exp();
            if i + j < n {
                running += inc;
                cum_data[i * n + j] = running;
            } else {
                true_reserve += inc;
            }
        }
    }
    let tri = Triangle::try_new(n, n, cum_data).unwrap();
    let opts = PtfOptions {
        accident: AccidentSpec::Constant,
        development: DevelopmentSpec::PerPeriod,
        calendar: CalendarSpec::PiecewiseLinear { knots: vec![knot] },
        ..PtfOptions::default()
    };
    let res = fit_ptf(&tri.view(), &opts).expect("ptf");

    assert!(res.sigma < 1e-10, "sigma={}", res.sigma);
    assert!((res.calendar_inflation_rates[0] - iota_pre).abs() < 1e-10);
    assert!((res.calendar_inflation_rates[knot - 1] - iota_pre).abs() < 1e-10);
    assert!((res.calendar_inflation_rates[knot] - (iota_pre + iota_shift)).abs() < 1e-10);
    assert!(
        (res.total_reserve - true_reserve).abs() / true_reserve < 1e-9,
        "got {} expected {}",
        res.total_reserve,
        true_reserve
    );
}

#[test]
fn ptf_apc_reparameterization_invariance_on_future_cell_means() {
    // Kuang, Nielsen & Nielsen (2008, Biometrika 95(4)):
    // In a saturated predictor a_i + b_j + c_{i+j}, shifting
    //   (a_i, b_j, c_t) -> (a_i + d*i, b_j + d*j, c_t - d*t)
    // leaves every observed upper-triangle cell identically unchanged.
    // Under an explicit extrapolation policy:
    // 1. Reparameterized DGP triangles produce identical fitted values,
    //    identifiable calendar acceleration (ChangePointsOnly), and future
    //    cell means.
    // 2. Two equivalent design parameterizations of a linear drift
    //    (Constant accident + ConstantRate calendar vs. Linear accident +
    //    no calendar slope, extrapolated with the same declared future
    //    calendar rate) produce identical fitted upper-triangle values and
    //    identical future cell means.
    let n = 7usize;
    let alpha = [9.5, 9.65, 9.72, 9.90, 9.85, 10.05, 10.12];
    let beta = [0.0, 0.40, 0.15, -0.30, -0.80, -1.35, -1.90];
    let iota0 = 0.05_f64;
    let knot = 3usize;
    let shift = 0.09_f64;

    let build_triangle = |drift_d: f64| -> Triangle {
        let mut cum = vec![NAN; n * n];
        for i in 0..n {
            let mut running = 0.0;
            for j in 0..(n - i) {
                let t = i + j;
                let a_i = alpha[i] + drift_d * i as f64;
                let b_j = beta[j] + drift_d * j as f64;
                let c_t = (iota0 - drift_d) * t as f64 + shift * t.saturating_sub(knot) as f64;
                running += (a_i + b_j + c_t).exp();
                cum[i * n + j] = running;
            }
        }
        Triangle::try_new(n, n, cum).unwrap()
    };

    let tri_base = build_triangle(0.0);
    let tri_shifted = build_triangle(0.17);

    let opts_cp = PtfOptions {
        accident: AccidentSpec::PerOrigin,
        development: DevelopmentSpec::PerPeriod,
        calendar: CalendarSpec::ChangePointsOnly { knots: vec![knot] },
        future_calendar_rate: Some(0.06),
        ..PtfOptions::default()
    };
    let fit_base = fit_ptf(&tri_base.view(), &opts_cp).expect("fit_base");
    let fit_shifted = fit_ptf(&tri_shifted.view(), &opts_cp).expect("fit_shifted");

    // Identifiable calendar change-point rate is recovered identically.
    assert!((fit_base.calendar_inflation_rates[knot] - shift).abs() < 1e-10);
    assert!((fit_shifted.calendar_inflation_rates[knot] - shift).abs() < 1e-10);
    assert!(
        (fit_base.total_reserve - fit_shifted.total_reserve).abs() <= 1e-9 * fit_base.total_reserve
    );
    for (a, b) in fit_base
        .fitted_incremental
        .iter()
        .zip(&fit_shifted.fitted_incremental)
    {
        assert!((a - b).abs() <= 1e-9 * (1.0 + a.abs()));
    }

    // Equivalent linear-drift parameterizations on a pure-drift triangle:
    // Model A puts the linear drift in CalendarSpec::ConstantRate (d_cal = d).
    // Model B puts the same drift in AccidentSpec::PiecewiseLinear { knots: [] }
    // (linear accident slope d) with CalendarSpec::None, and projects future
    // calendar diagonals at future_calendar_rate = Some(0.0) vs Model A's
    // future_calendar_rate = Some(0.0) (note: in Model B the accident level
    // a_i = a_0 + d*i already carries d*i into future cells, while Model A
    // freezes calendar at last_obs_t and adds rate*(t - last_obs_t)).
    // When both declare the same total future cell log-drift (Model A uses
    // natural ConstantRate continuation, Model B adds no extra calendar slope
    // but carries d*i + d*j = d*t because PerPeriod absorbs +d*j!), every
    // upper-triangle fit AND every future cell mean matches identically.
    let mut pure_drift = vec![NAN; n * n];
    let d = 0.06_f64;
    for i in 0..n {
        let mut running = 0.0;
        for j in 0..(n - i) {
            let t = i + j;
            running += (9.5 + beta[j] + d * t as f64).exp();
            pure_drift[i * n + j] = running;
        }
    }
    let tri_drift = Triangle::try_new(n, n, pure_drift).unwrap();

    let opts_cal_drift = PtfOptions {
        accident: AccidentSpec::Constant,
        development: DevelopmentSpec::PerPeriod,
        calendar: CalendarSpec::ConstantRate,
        future_calendar_rate: None, // extrapolates estimated rate d into future t
        ..PtfOptions::default()
    };
    let opts_acc_drift = PtfOptions {
        accident: AccidentSpec::PiecewiseLinear { knots: vec![] },
        development: DevelopmentSpec::PerPeriod,
        calendar: CalendarSpec::None,
        future_calendar_rate: None, // linear accident d*i + shifted dev b_j + d*j = d*t
        ..PtfOptions::default()
    };

    let fit_cal = fit_ptf(&tri_drift.view(), &opts_cal_drift).expect("fit_cal");
    let fit_acc = fit_ptf(&tri_drift.view(), &opts_acc_drift).expect("fit_acc");

    assert!(fit_cal.sigma < 1e-10 && fit_acc.sigma < 1e-10);
    assert!(
        (fit_cal.total_reserve - fit_acc.total_reserve).abs() <= 1e-9 * fit_cal.total_reserve,
        "cal={} acc={}",
        fit_cal.total_reserve,
        fit_acc.total_reserve
    );
    for (a, b) in fit_cal
        .fitted_incremental
        .iter()
        .zip(&fit_acc.fitted_incremental)
    {
        assert!((a - b).abs() <= 1e-9 * (1.0 + a.abs()));
    }
}

fn genins_with(edit: impl Fn(&mut [f64], usize)) -> Triangle {
    let g = reserving_kernels::datasets::genins();
    let n = g.n_origins();
    let mut data = g.data().to_vec();
    edit(&mut data, n);
    Triangle::try_new(n, n, data).unwrap()
}

/// Design row for the default spec (Constant accident, PerPeriod development,
/// ConstantRate calendar): `[1, 1{k<=j} for k=1..n-1, i+j]`.
fn default_design_row(i: usize, j: usize, n: usize) -> Vec<f64> {
    let mut x = vec![0.0; n + 1];
    x[0] = 1.0;
    for k in 1..=j {
        x[k] = 1.0;
    }
    x[n] = (i + j) as f64;
    x
}

fn quad(x: &[f64], cov: &[f64], y: &[f64]) -> f64 {
    let p = x.len();
    let mut acc = 0.0;
    for r in 0..p {
        for c in 0..p {
            acc += x[r] * cov[r * p + c] * y[c];
        }
    }
    acc
}

#[test]
fn ptf_skips_zero_and_negative_observed_increments_as_missing() {
    let base = fit_ptf(
        &reserving_kernels::datasets::genins().view(),
        &PtfOptions::default(),
    )
    .unwrap();
    assert_eq!(base.n_observed, 55);

    // Zero late cell: origin 1, dev 8 (cumulative flat from dev 7 to dev 8).
    let zero_late = genins_with(|d, n| d[n + 8] = d[n + 7]);
    let fit = fit_ptf(&zero_late.view(), &PtfOptions::default()).expect("zero cell skipped");
    assert_eq!(fit.n_observed, 54);
    assert_eq!(fit.degrees_of_freedom, 54 - fit.n_params);
    assert!(fit.total_reserve.is_finite() && fit.total_reserve > 0.0);
    assert!(fit.total_standard_error.is_finite() && fit.total_standard_error > 0.0);

    // Additionally a negative increment (origin 2, dev 3) is skipped too.
    let neg = genins_with(|d, n| {
        d[n + 8] = d[n + 7];
        d[2 * n + 3] = d[2 * n + 2] - 1000.0;
    });
    let fit_neg = fit_ptf(&neg.view(), &PtfOptions::default()).expect("negative cell skipped");
    assert_eq!(fit_neg.n_observed, 53);

    // The skipped cell carries no information: a negative instead of a zero
    // increment in the same (last observed) cell yields the identical fit.
    let neg_late = genins_with(|d, n| d[n + 8] = d[n + 7] - 500.0);
    let fit_b = fit_ptf(&neg_late.view(), &PtfOptions::default()).unwrap();
    assert_eq!(fit_b.n_observed, 54);
    assert_eq!(fit_b.coefficients, fit.coefficients);
    assert_eq!(fit_b.sigma_sq, fit.sigma_sq);
}

#[test]
fn ptf_skipped_cell_that_identifies_a_parameter_is_a_rank_error() {
    // With PerPeriod development, gamma_{n-1} is only identified by cell (0, n-1).
    let tri = genins_with(|d, n| d[n - 1] = d[n - 2]);
    let err = fit_ptf(&tri.view(), &PtfOptions::default()).unwrap_err();
    assert!(
        matches!(err, ReservingError::InvalidParameter(_)),
        "{err:?}"
    );

    // A piecewise-linear development curve does not need that cell.
    let opts = PtfOptions::default()
        .with_development(DevelopmentSpec::PiecewiseLinear { knots: vec![2, 5] });
    let fit = fit_ptf(&tri.view(), &opts).expect("piecewise fit");
    assert_eq!(fit.n_observed, 54);
}

#[test]
fn ptf_msep_matches_documented_lognormal_moments_in_full_predictive_mode() {
    let g = reserving_kernels::datasets::genins();
    let n = g.n_origins();
    let opts = PtfOptions::default().with_mean_mode(LogNormalMeanMode::FullPredictive);
    let fit = fit_ptf(&g.view(), &opts).unwrap();
    let cov = &fit.coefficient_covariance;

    let mut cells = Vec::new();
    for i in 0..n {
        for j in 0..n {
            if i + j >= n {
                cells.push((i, j, default_design_row(i, j, n)));
            }
        }
    }
    let mut total = 0.0;
    let mut by_origin = vec![0.0; n];
    for (a, (ia, ja, xa)) in cells.iter().enumerate() {
        let mu_a = fit.fitted_incremental[ia * n + ja];
        // Predictive mean includes both process and estimation variance.
        let v_est = quad(xa, cov, xa);
        let eta = (0..xa.len())
            .map(|k| xa[k] * fit.coefficients[k])
            .sum::<f64>();
        let expected_mu = (eta + f64::midpoint(fit.sigma_sq, v_est)).exp();
        assert!((mu_a - expected_mu).abs() <= 1e-9 * expected_mu);
        let var_a = mu_a * mu_a * (fit.sigma_sq + v_est).exp_m1();
        total += var_a;
        by_origin[*ia] += var_a;
        for (ib, jb, xb) in cells.iter().skip(a + 1) {
            let mu_b = fit.fitted_incremental[ib * n + jb];
            let c = 2.0 * mu_a * mu_b * quad(xa, cov, xb).exp_m1();
            total += c;
            if ia == ib {
                by_origin[*ia] += c;
            }
        }
    }
    assert!((fit.total_msep - total).abs() <= 1e-9 * total);
    assert!((fit.total_standard_error.powi(2) - fit.total_msep).abs() <= 1e-9 * total);
    for i in 0..n {
        assert!(
            (fit.standard_error[i].powi(2) - by_origin[i]).abs() <= 1e-9 * (1.0 + by_origin[i])
        );
    }
    assert!((fit.total_cv - fit.total_standard_error / fit.total_reserve).abs() < 1e-12);
    let sum_res: f64 = fit.reserves.iter().sum();
    assert!((sum_res - fit.total_reserve).abs() <= 1e-9 * fit.total_reserve);
    for i in 0..n {
        let latest = g.view().get(i, n - 1 - i);
        assert!((fit.ultimates[i] - latest - fit.reserves[i]).abs() <= 1e-6);
    }
    assert_eq!(fit.standard_error[0], 0.0);

    // The plug-in (ProcessVariance) mode has a smaller mean and MSEP.
    let plug = fit_ptf(&g.view(), &PtfOptions::default()).unwrap();
    assert!(plug.total_reserve < fit.total_reserve);
    assert!(plug.total_msep < fit.total_msep);
    assert_eq!(plug.coefficients, fit.coefficients);
}

#[test]
fn ptf_uniform_dev_weights_are_scale_invariant_and_nonuniform_weights_matter() {
    let g = reserving_kernels::datasets::genins();
    let base = fit_ptf(&g.view(), &PtfOptions::default()).unwrap();
    let scaled = fit_ptf(
        &g.view(),
        &PtfOptions::default().with_dev_weights(vec![7.5; 10]),
    )
    .unwrap();
    for (a, b) in base.coefficients.iter().zip(&scaled.coefficients) {
        assert!((a - b).abs() <= 1e-9 * (1.0 + a.abs()));
    }
    assert!((base.total_reserve - scaled.total_reserve).abs() <= 1e-9 * base.total_reserve);
    assert!((base.total_msep - scaled.total_msep).abs() <= 1e-8 * base.total_msep);

    let w: Vec<f64> = (0..10u32).map(|j| 1.0 / (1.0 + f64::from(j))).collect();
    let weighted = fit_ptf(&g.view(), &PtfOptions::default().with_dev_weights(w)).unwrap();
    assert!((weighted.total_reserve - base.total_reserve).abs() > 1e-6 * base.total_reserve);
}

#[test]
fn ptf_exposure_offset_recovers_exposure_adjusted_trend_exactly() {
    // Noise-free data generated per unit of exposure; a Constant accident
    // level is only exact when the exposure offset is applied.
    let n = 7usize;
    let exposure = [1.0, 1.3, 0.8, 2.0, 1.7, 1.1, 2.4];
    let dev = [0.0, 0.5, 0.2, -0.3, -0.9, -1.5, -2.2];
    let iota = 0.03;
    let mut cum = vec![NAN; n * n];
    let mut true_reserve = 0.0;
    for i in 0..n {
        let mut running = 0.0;
        for j in 0..n {
            let inc = exposure[i] * (8.0 + dev[j] + iota * (i + j) as f64).exp();
            if i + j < n {
                running += inc;
                cum[i * n + j] = running;
            } else {
                true_reserve += inc;
            }
        }
    }
    let tri = Triangle::try_new(n, n, cum).unwrap();
    let with_exp = fit_ptf(&tri.view(), &PtfOptions::default().with_exposure(exposure)).unwrap();
    assert!(with_exp.sigma < 1e-10);
    assert!((with_exp.total_reserve - true_reserve).abs() <= 1e-9 * true_reserve);
    assert!((with_exp.calendar_inflation_rates[0] - iota).abs() < 1e-10);

    let without = fit_ptf(&tri.view(), &PtfOptions::default()).unwrap();
    assert!(without.sigma > 1e-3);
}

#[test]
fn ptf_piecewise_accident_and_development_specs_recover_noise_free_trends() {
    let n = 9usize;
    // Accident: slope 0.02, +0.05 after origin 4. Development: slope -0.3, -0.2 after lag 3.
    let mut cum = vec![NAN; n * n];
    let mut true_reserve = 0.0;
    for i in 0..n {
        let mut running = 0.0;
        for j in 0..n {
            let acc = 0.02 * i as f64 + 0.05 * i.saturating_sub(4) as f64;
            let devv = -0.3 * j as f64 - 0.2 * j.saturating_sub(3) as f64;
            let inc = (9.0 + acc + devv).exp();
            if i + j < n {
                running += inc;
                cum[i * n + j] = running;
            } else {
                true_reserve += inc;
            }
        }
    }
    let tri = Triangle::try_new(n, n, cum).unwrap();
    let opts = PtfOptions::default()
        .with_accident(AccidentSpec::PiecewiseLinear { knots: vec![4] })
        .with_development(DevelopmentSpec::PiecewiseLinear { knots: vec![3] })
        .with_calendar(CalendarSpec::None);
    let fit = fit_ptf(&tri.view(), &opts).unwrap();
    assert_eq!(fit.n_params, 5);
    assert_eq!(
        fit.param_names,
        [
            "intercept",
            "alpha_slope_0",
            "alpha_knot_4",
            "gamma_slope_0",
            "gamma_knot_3"
        ]
    );
    let expected = [9.0, 0.02, 0.05, -0.3, -0.2];
    for (b, e) in fit.coefficients.iter().zip(expected) {
        assert!((b - e).abs() < 1e-9, "{b} vs {e}");
    }
    assert!((fit.total_reserve - true_reserve).abs() <= 1e-9 * true_reserve);
    assert!(fit.calendar_inflation_rates.iter().all(|&r| r == 0.0));
}

#[test]
fn ptf_rejects_invalid_inputs() {
    let g = reserving_kernels::datasets::genins();
    let v = g.view();
    let small = Triangle::from_rows(&[vec![1.0, 2.0], vec![1.5]]).unwrap();
    assert!(matches!(
        fit_ptf(&small.view(), &PtfOptions::default()),
        Err(ReservingError::InvalidParameter(_))
    ));
    assert_eq!(
        fit_ptf(&v, &PtfOptions::default().with_exposure(vec![1.0; 9])),
        Err(ReservingError::ShapeMismatch)
    );
    let mut bad_exp = vec![1.0; 10];
    bad_exp[3] = 0.0;
    assert!(matches!(
        fit_ptf(&v, &PtfOptions::default().with_exposure(bad_exp)),
        Err(ReservingError::DivideByZero(_))
    ));
    assert_eq!(
        fit_ptf(&v, &PtfOptions::default().with_dev_weights(vec![1.0; 11])),
        Err(ReservingError::ShapeMismatch)
    );
    let mut nan_w = vec![1.0; 10];
    nan_w[0] = f64::NAN;
    assert_eq!(
        fit_ptf(&v, &PtfOptions::default().with_dev_weights(nan_w)),
        Err(ReservingError::NotFinite)
    );
    assert_eq!(
        fit_ptf(
            &v,
            &PtfOptions::default().with_future_calendar_rate(f64::INFINITY)
        ),
        Err(ReservingError::NotFinite)
    );
    for knots in [vec![0], vec![9], vec![4, 4], vec![5, 3]] {
        let opts = PtfOptions::default().with_calendar(CalendarSpec::PiecewiseLinear { knots });
        assert!(matches!(
            fit_ptf(&v, &opts),
            Err(ReservingError::InvalidParameter(_))
        ));
    }
    // Saturated APC design (PerOrigin + PerPeriod + ConstantRate) is collinear.
    let collinear = PtfOptions::default().with_accident(AccidentSpec::PerOrigin);
    assert!(matches!(
        fit_ptf(&v, &collinear),
        Err(ReservingError::InvalidParameter(_))
    ));
    // N <= p once zero increments are skipped (N = 4, p = 5).
    let tiny = Triangle::from_rows(&[vec![1.0, 2.0, 2.0], vec![1.2, 1.2], vec![1.4]]).unwrap();
    let opts = PtfOptions::default()
        .with_accident(AccidentSpec::PerOrigin)
        .with_calendar(CalendarSpec::None);
    assert!(matches!(
        fit_ptf(&tiny.view(), &opts),
        Err(ReservingError::InvalidParameter(_))
    ));
}
