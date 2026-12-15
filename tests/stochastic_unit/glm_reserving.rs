#[allow(unused_imports)]
use reserving_kernels::prelude::*;
use reserving_kernels::types::Triangle;

const NAN: f64 = f64::NAN;

#[test]
fn validation_error_precedence_preserved_in_single_pass() {
    // Non-monotone at (0, 1) AND NaN at (1, 1) -> must report NotFinite first.
    #[rustfmt::skip]
    let data = vec![
        200.0, 150.0, 300.0,
        100.0,   NAN,   NAN,
        120.0,   NAN,   NAN,
    ];
    let tri = TriangleView {
        n_origins: 3,
        n_devs: 3,
        data: &data,
    };
    let err = fit_glm(&tri, &GlmOptions::odp()).unwrap_err();
    assert_eq!(err, ReservingError::NotFinite);
}

#[test]
fn hoerl_gamma_and_tweedie_recover_exact_synthetic_hoerl_triangle() {
    let n = 7usize;
    let b0 = 6.0;
    let b1 = 1.25;
    let b2 = -0.65;
    let mut data = vec![NAN; n * n];
    let mut true_reserve = 0.0;
    for i in 0..n {
        let alpha_i = 0.08 * i as f64;
        let mut cum = 0.0;
        for j in 0..n {
            let d = (j + 1) as f64;
            let inc = (b0 + alpha_i + b1 * d.ln() + b2 * d).exp();
            if i + j < n {
                cum += inc;
                data[i * n + j] = cum;
            } else {
                true_reserve += inc;
            }
        }
    }
    let tri = Triangle::try_new(n, n, data).unwrap();

    for family in [
        GlmFamily::Odp,
        GlmFamily::Tweedie { power: 1.5 },
        GlmFamily::Gamma,
        GlmFamily::LogNormal,
    ] {
        let res = fit_glm(
            &tri.view(),
            &GlmOptions::new(
                family,
                GlmDesign::Hoerl {
                    per_origin_intercepts: true,
                },
            ),
        )
        .expect("hoerl fit");
        assert!(res.converged);
        assert!(
            (res.total_reserve - true_reserve).abs() / true_reserve < 1e-8,
            "family={family:?}: got {} expected {}",
            res.total_reserve,
            true_reserve
        );
        assert!(
            res.deviance < 1e-12,
            "family={family:?}: dev={}",
            res.deviance
        );
    }
}

fn genins_scaled(s: f64) -> Triangle {
    let g = reserving_kernels::datasets::genins();
    let data: Vec<f64> = g.data().iter().map(|&v| v * s).collect();
    Triangle::try_new(g.n_origins(), g.n_origins(), data).unwrap()
}

fn rel(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs().max(1e-300)
}

fn assert_glm_matches_fit_odp(tri: &Triangle, label: &str) {
    let glm = fit_glm(&tri.view(), &GlmOptions::odp()).expect(label);
    let odp = fit_odp(&tri.view(), 1.0, MonotonicityPolicy::Strict).expect(label);
    assert!(glm.converged, "{label}");
    assert_eq!(glm.n_observed, odp.n_observed, "{label}");
    assert_eq!(
        glm.structural_zero_cells, odp.structural_zero_cells,
        "{label}"
    );
    assert_eq!(glm.n_params, odp.rank, "{label}");
    assert_eq!(glm.degrees_of_freedom, odp.degrees_of_freedom, "{label}");
    assert_eq!(glm.param_names.len(), glm.n_params, "{label}");
    assert_eq!(glm.coefficients.len(), glm.n_params, "{label}");
    assert_eq!(glm.leverages.len(), 55, "{label}");
    assert!(
        rel(glm.pearson_dispersion, odp.dispersion) < 1e-7,
        "{label}"
    );
    assert!(rel(glm.total_reserve, odp.total_reserve) < 1e-8, "{label}");
    assert!(
        rel(
            glm.total_prediction_error,
            odp.analytic_total_prediction_error
        ) < 1e-7,
        "{label}: {} vs {}",
        glm.total_prediction_error,
        odp.analytic_total_prediction_error
    );
    for i in 0..10 {
        assert!(
            (glm.reserves[i] - odp.origin_reserves[i]).abs() <= 1e-8 * odp.total_reserve,
            "{label} origin {i}"
        );
        assert!(
            (glm.prediction_error[i] - odp.analytic_origin_prediction_error[i]).abs()
                <= 1e-7 * odp.analytic_total_prediction_error,
            "{label} origin {i}"
        );
    }
}

#[test]
fn odp_glm_matches_fit_odp_on_zero_final_increment_and_zero_newest_origin() {
    // Zero final-development increment: C[0][9] == C[0][8] (last LDF exactly 1).
    let g = reserving_kernels::datasets::genins();
    let mut flat = g.data().to_vec();
    flat[9] = flat[8];
    let flat = Triangle::try_new(10, 10, flat).unwrap();
    assert_glm_matches_fit_odp(&flat, "zero final increment");
    let fit = fit_glm(&flat.view(), &GlmOptions::odp()).unwrap();
    assert_eq!(fit.structural_zero_cells, 1);
    assert_eq!(fit.n_params, 18);
    assert!(!fit.param_names.iter().any(|p| p == "dev_9"));
    // Future cells in the dropped development column are exactly zero.
    for i in 1..10 {
        assert_eq!(fit.fitted_incremental[i * 10 + 9], 0.0);
    }

    // Newest origin with zero paid.
    let mut newest = g.data().to_vec();
    newest[90] = 0.0;
    let newest = Triangle::try_new(10, 10, newest).unwrap();
    assert_glm_matches_fit_odp(&newest, "zero newest origin");
    let fit = fit_glm(&newest.view(), &GlmOptions::odp()).unwrap();
    assert_eq!(fit.reserves[9], 0.0);
    assert!(!fit.param_names.iter().any(|p| p == "origin_9"));

    // The Tweedie (1 < p < 2) fast path defers to the same reduction.
    let tw = fit_glm(&flat.view(), &GlmOptions::tweedie(1.5)).expect("tweedie drop");
    assert!(tw.converged);
    assert_eq!(tw.structural_zero_cells, 1);
    assert_eq!(tw.n_params, 18);
}

#[test]
fn odp_glm_still_rejects_non_estimable_columns_with_nonzero_increments() {
    // Final column increment nets to zero with a negative increment elsewhere
    // in its support is impossible for a single-cell column, so use a
    // development column whose increments cancel: dev 9 has one cell; instead
    // build a 4x4 triangle whose dev-3 cell is negative (score mass < 0).
    #[rustfmt::skip]
    let data = vec![
        100.0, 150.0, 170.0, 160.0,
        110.0, 160.0, 185.0,   NAN,
        120.0, 175.0,   NAN,   NAN,
        130.0,   NAN,   NAN,   NAN,
    ];
    let tri = Triangle::try_new(4, 4, data).unwrap();
    let opts = GlmOptions::odp()
        .with_design(GlmDesign::Hoerl {
            per_origin_intercepts: true,
        })
        .with_policy(MonotonicityPolicy::AllowNegativeIncrements);
    // Hoerl columns are informed by every development, so this fits.
    assert!(fit_glm(&tri.view(), &opts).is_ok());
    let cross = GlmOptions::odp().with_policy(MonotonicityPolicy::AllowNegativeIncrements);
    let err = fit_glm(&tri.view(), &cross).unwrap_err();
    assert!(
        matches!(err, ReservingError::InvalidParameter(m) if m.contains("not estimable")),
        "{err:?}"
    );
}

#[test]
fn glm_results_are_scale_equivariant_from_1e_minus_6_to_1e16() {
    let designs = [
        GlmDesign::CrossClassified,
        GlmDesign::Hoerl {
            per_origin_intercepts: true,
        },
    ];
    let families = [
        GlmFamily::Odp,
        GlmFamily::Tweedie { power: 1.5 },
        GlmFamily::Gamma,
        GlmFamily::LogNormal,
    ];
    for design in &designs {
        for family in families {
            let opts = GlmOptions::new(family, design.clone());
            let base = fit_glm(&genins_scaled(1.0).view(), &opts).unwrap();
            assert!(base.converged);
            let p = match family {
                GlmFamily::Odp => 1.0,
                GlmFamily::Tweedie { power } => power,
                GlmFamily::Gamma | GlmFamily::LogNormal => 2.0,
            };
            for s in [1e-6, 1e-3, 1e3, 1e8, 1e14, 1e16] {
                let label = format!("{family:?} {design:?} s={s:e}");
                let r = fit_glm(&genins_scaled(s).view(), &opts).expect(&label);
                assert!(r.converged, "{label}");
                assert_eq!(r.eta_clamp_hits, 0, "{label}");
                assert!(
                    rel(r.total_reserve / s, base.total_reserve) < 1e-8,
                    "{label}"
                );
                assert!(
                    rel(r.total_prediction_error / s, base.total_prediction_error) < 1e-7,
                    "{label}"
                );
                assert!(rel(r.total_cv, base.total_cv) < 1e-7, "{label}");
                assert!(
                    rel(
                        r.pearson_dispersion,
                        base.pearson_dispersion * s.powf(2.0 - p)
                    ) < 1e-7,
                    "{label}"
                );
                assert!(
                    (r.coefficients[0] - base.coefficients[0] - s.ln()).abs() < 1e-7,
                    "{label}"
                );
                for (a, b) in r.coefficients[1..].iter().zip(&base.coefficients[1..]) {
                    assert!((a - b).abs() < 1e-7, "{label}");
                }
                for (a, b) in r.coefficient_se.iter().zip(&base.coefficient_se) {
                    assert!(rel(*a, *b) < 1e-6, "{label}");
                }
            }
        }
    }
}

#[test]
fn power_of_two_rescaling_is_exact_for_the_closed_form_odp_path() {
    let base = fit_glm(&genins_scaled(1.0).view(), &GlmOptions::odp()).unwrap();
    let scaled = fit_glm(&genins_scaled(1024.0).view(), &GlmOptions::odp()).unwrap();
    assert_eq!(scaled.total_reserve, base.total_reserve * 1024.0);
    assert_eq!(
        scaled.total_prediction_error,
        base.total_prediction_error * 1024.0
    );
    assert_eq!(scaled.leverages, base.leverages);
}

#[test]
fn exhausted_step_halving_keeps_previous_iterate_and_reports_non_convergence() {
    // GenIns with origin i scaled by 2^i under a Hoerl design without origin
    // levels: the first full Fisher-scoring step from the log-OLS start
    // increases the ODP deviance. With no step halving allowed it must be
    // rejected: IRLS stops after one iteration, unconverged, at the start.
    let g = reserving_kernels::datasets::genins();
    let n = 10;
    let mut d = g.data().to_vec();
    for i in 0..n {
        for j in 0..n - i {
            d[i * n + j] *= 2f64.powi(i as i32);
        }
    }
    let tri = Triangle::try_new(n, n, d).unwrap();
    let design = GlmDesign::Hoerl {
        per_origin_intercepts: false,
    };
    let full = fit_glm(&tri.view(), &GlmOptions::odp().with_design(design.clone())).unwrap();
    assert!(full.converged);

    let mut opts = GlmOptions::odp().with_design(design.clone());
    opts.max_step_halvings = 0;
    let stuck = fit_glm(&tri.view(), &opts).unwrap();
    assert!(!stuck.converged);
    assert_eq!(stuck.iterations, 1);
    assert!(stuck.deviance > full.deviance);
    // The kept iterate is the log-OLS start (= the log-normal coefficients).
    let ols = fit_glm(&tri.view(), &GlmOptions::log_normal().with_design(design)).unwrap();
    for (a, b) in stuck.coefficients.iter().zip(&ols.coefficients) {
        assert!((a - b).abs() < 1e-9, "{a} vs {b}");
    }

    // Cross-classified Gamma / Tweedie fast path: an outlying cell (0, 5)
    // makes the first full step from the log-OLS start increase the deviance.
    let mut cc = g.data().to_vec();
    let bump = 99.0 * (cc[5] - cc[4]);
    for v in &mut cc[5..10] {
        *v += bump;
    }
    let cc = Triangle::try_new(n, n, cc).unwrap();
    let ols_cc = fit_glm(&cc.view(), &GlmOptions::log_normal()).unwrap();
    for family in [GlmFamily::Gamma, GlmFamily::Tweedie { power: 1.5 }] {
        let mut o = GlmOptions::new(family, GlmDesign::CrossClassified);
        o.max_step_halvings = 0;
        let r = fit_glm(&cc.view(), &o).unwrap();
        assert!(!r.converged && r.iterations == 1, "{family:?}");
        for (a, b) in r.coefficients.iter().zip(&ols_cc.coefficients) {
            assert!((a - b).abs() < 1e-9, "{family:?}: {a} vs {b}");
        }
        let ok = fit_glm(
            &cc.view(),
            &GlmOptions::new(family, GlmDesign::CrossClassified),
        )
        .unwrap();
        assert!(ok.converged && ok.deviance < r.deviance, "{family:?}");
    }

    // Same for the general solver with a Tweedie power.
    let mut o = GlmOptions::tweedie(1.5).with_design(GlmDesign::Hoerl {
        per_origin_intercepts: false,
    });
    o.max_step_halvings = 0;
    let r = fit_glm(&tri.view(), &o).unwrap();
    assert!(!r.converged && r.iterations == 1);
}

#[test]
fn hoerl_per_origin_intercepts_recovers_exact_coefficients() {
    let n = 8usize;
    let (b0, b1, b2) = (7.0, 0.9, -0.55);
    let alpha = [0.0, 0.1, -0.05, 0.2, 0.15, 0.3, 0.25, 0.4];
    let mut data = vec![NAN; n * n];
    for i in 0..n {
        let mut cum = 0.0;
        for j in 0..(n - i) {
            let d = (j + 1) as f64;
            cum += (b0 + alpha[i] + b1 * d.ln() + b2 * d).exp();
            data[i * n + j] = cum;
        }
    }
    let tri = Triangle::try_new(n, n, data).unwrap();
    let opts = GlmOptions::odp().with_design(GlmDesign::Hoerl {
        per_origin_intercepts: true,
    });
    let r = fit_glm(&tri.view(), &opts).unwrap();
    assert_eq!(r.n_params, n + 2);
    assert_eq!(r.param_names[1], "origin_1");
    assert_eq!(r.param_names[n], "hoerl_ln_j");
    let mut expected = vec![b0];
    expected.extend_from_slice(&alpha[1..]);
    expected.extend([b1, b2]);
    for (k, (got, want)) in r.coefficients.iter().zip(&expected).enumerate() {
        assert!((got - want).abs() < 1e-8, "coef {k}: {got} vs {want}");
    }
    let h: f64 = r.leverages.iter().sum();
    assert!((h - r.n_params as f64).abs() < 1e-8, "sum(h)={h}");
}

#[test]
fn exposure_offset_in_non_saturated_hoerl_design() {
    // Without per-origin intercepts the origin level is only explained by the
    // exposure offset; noise-free data are then fitted exactly.
    let n = 7usize;
    let exposure = [1.0, 1.5, 0.7, 2.2, 1.1, 0.9, 1.8];
    let (b0, b1, b2) = (6.5, 1.1, -0.6);
    let mut data = vec![NAN; n * n];
    let mut true_reserve = 0.0;
    for i in 0..n {
        let mut cum = 0.0;
        for j in 0..n {
            let d = (j + 1) as f64;
            let inc = exposure[i] * (b0 + b1 * d.ln() + b2 * d).exp();
            if i + j < n {
                cum += inc;
                data[i * n + j] = cum;
            } else {
                true_reserve += inc;
            }
        }
    }
    let tri = Triangle::try_new(n, n, data).unwrap();
    let design = GlmDesign::Hoerl {
        per_origin_intercepts: false,
    };
    for family in [GlmFamily::Odp, GlmFamily::Gamma, GlmFamily::LogNormal] {
        let opts = GlmOptions::new(family, design.clone()).with_exposure(exposure);
        let r = fit_glm(&tri.view(), &opts).unwrap();
        assert_eq!(r.n_params, 3);
        assert!(rel(r.total_reserve, true_reserve) < 1e-8, "{family:?}");
        for (got, want) in r.coefficients.iter().zip([b0, b1, b2]) {
            assert!((got - want).abs() < 1e-7, "{family:?}: {got} vs {want}");
        }
        let without = fit_glm(&tri.view(), &GlmOptions::new(family, design.clone())).unwrap();
        assert!(without.deviance > 1e-6, "{family:?}");
    }
}

#[test]
fn glm_validation_nits() {
    // Spline knots must be >= 1 with per-origin intercepts.
    let tri = reserving_kernels::datasets::genins();
    let opts = GlmOptions::odp().with_design(GlmDesign::HoerlWithCalendarSplines {
        per_origin_intercepts: true,
        calendar_knots: vec![0.5, 4.0],
    });
    assert!(matches!(
        fit_glm(&tri.view(), &opts),
        Err(ReservingError::InvalidParameter(_))
    ));
    let ok = GlmOptions::odp().with_design(GlmDesign::HoerlWithCalendarSplines {
        per_origin_intercepts: false,
        calendar_knots: vec![0.5, 4.0],
    });
    assert!(fit_glm(&tri.view(), &ok).is_ok());

    // All-zero triangle: no positive increment to select a Tweedie power on.
    let zeros =
        Triangle::from_rows(&[vec![0.0; 4], vec![0.0; 3], vec![0.0; 2], vec![0.0]]).unwrap();
    assert!(matches!(
        select_tweedie_power(&zeros.view(), GlmDesign::CrossClassified, &[1.5]),
        Err(ReservingError::InvalidParameter(_))
    ));
    // Every listed candidate has a finite EQL score.
    let sel =
        select_tweedie_power(&tri.view(), GlmDesign::CrossClassified, &[1.0, 1.5, 2.0]).unwrap();
    assert!(sel.candidates.iter().all(|c| c.eql_score.is_finite()));
}

#[test]
fn odp_uses_only_paired_origins_even_when_the_newest_dominates() {
    // The two paired link ratios are 300/200 and 200/150.
    let tri = Triangle::from_rows(&[vec![100., 150., 200.], vec![100., 150.], vec![1e17]]).unwrap();
    let fit = fit_glm(&tri.view(), &GlmOptions::odp()).unwrap();
    assert!(fit.converged);
    assert!(rel(fit.reserves[2], 1e17) < 1e-12, "{}", fit.reserves[2]);
    assert!(rel(fit.reserves[1], 50.) < 1e-12);
    assert!(rel(fit.fitted_incremental[1], 50.) < 1e-12);
}

#[test]
fn rescaling_rejects_unrepresentable_ultimates() {
    let x = f64::MAX / 8.0;
    let tri =
        Triangle::from_rows(&[vec![x, 2. * x, 4. * x], vec![x, 2. * x], vec![4. * x]]).unwrap();
    for opts in [
        GlmOptions::odp(),
        GlmOptions::log_normal(),
        GlmOptions::gamma(),
    ] {
        assert_eq!(
            fit_glm(&tri.view(), &opts).unwrap_err(),
            ReservingError::NotFinite
        );
    }
}

#[test]
fn tweedie_just_above_one_rejects_releases_on_the_fast_path() {
    let tri = reserving_kernels::datasets::raa();
    let opts = |p| GlmOptions::tweedie(p).with_policy(MonotonicityPolicy::AllowNegativeIncrements);
    assert!(fit_glm(&tri.view(), &opts(1.0)).is_ok());
    assert_eq!(
        fit_glm(&tri.view(), &opts(1.0_f64.next_up())).unwrap_err(),
        ReservingError::Negative
    );
}

#[test]
fn dense_odp_information_reconciles_glm_and_bayesian_fits() {
    // Six observations, five coefficients. Vary the newest origin by four
    // orders of magnitude without changing either observed development link.
    for newest in [7., 70_000.] {
        let tri = Triangle::from_rows(&[vec![4., 6., 7.], vec![4., 8.], vec![newest]]).unwrap();
        let glm = fit_glm(&tri.view(), &GlmOptions::odp()).unwrap();
        let opts = BayesianOdpOptions {
            prior_sd: 100.,
            ..Default::default()
        };
        let bayes = bayesian_odp_laplace(&tri.view(), &opts).unwrap();
        assert!(glm.converged && bayes.converged);
        assert_eq!(glm.degrees_of_freedom, 1);
        // Paired ratios are 14/8 and 7/6. The implied increment shares
        // are (24, 18, 7)/49. They also determine all six observed means.
        for (i, ultimate) in [7., 8. * 7. / 6., newest * 49. / 24.]
            .into_iter()
            .enumerate()
        {
            for (j, share) in [24., 18., 7.].into_iter().enumerate() {
                assert!(rel(glm.fitted_incremental[3 * i + j], ultimate * share / 49.) < 1e-10);
            }
        }
        for (beta, cov, phi, precision, reserve, variance) in [
            (
                &glm.coefficients,
                &glm.coefficient_covariance,
                glm.pearson_dispersion,
                0.,
                glm.total_reserve,
                glm.total_parameter_se.powi(2),
            ),
            (
                &bayes.theta_map,
                &bayes.posterior_covariance,
                bayes.dispersion,
                opts.prior_sd.powi(-2),
                bayes.total_reserve,
                bayes.estimation_variance,
            ),
        ] {
            let mut info = [[0.; 5]; 5];
            let mut score = [0.; 5];
            let mut jac = [0.; 5];
            let mut projected = 0.;
            let mut chi_sq = 0.;
            for k in 0..5 {
                info[k][k] = precision;
                score[k] = -precision * beta[k];
            }
            for i in 0..3 {
                let mut prev = 0.;
                for j in 0..3 {
                    // GLM uses intercept + origin contrasts. The Bayesian
                    // parameterization uses a separate level per origin.
                    let mut x = [0.; 5];
                    if precision == 0. {
                        x[0] = 1.;
                    }
                    x[i] = 1.;
                    if j > 0 {
                        x[2 + j] = 1.;
                    }
                    let mu = x.iter().zip(beta).map(|(a, b)| a * b).sum::<f64>().exp();
                    if i + j < 3 {
                        let y = tri.get(i, j) - prev;
                        prev += y;
                        chi_sq += (y - mu).powi(2) / mu;
                        for a in 0..5 {
                            score[a] += x[a] * (y - mu) / phi;
                            for b in 0..5 {
                                info[a][b] += x[a] * x[b] * mu / phi;
                            }
                        }
                    } else {
                        projected += mu;
                        for k in 0..5 {
                            jac[k] += x[k] * mu;
                        }
                    }
                }
            }
            assert!(rel(projected, reserve) < 1e-10);
            assert!(rel(chi_sq, phi) < 1e-8);
            let mut projected_var = 0.;
            for a in 0..5 {
                assert!(score[a].abs() < 1e-8, "score {a} = {}", score[a]);
                for b in 0..5 {
                    let product = (0..5).map(|k| info[a][k] * cov[k * 5 + b]).sum::<f64>();
                    let target = if a == b { 1. } else { 0. };
                    assert!(
                        (product - target).abs() < 1e-8,
                        "information × covariance [{a},{b}] = {product}"
                    );
                    projected_var += jac[a] * jac[b] * cov[a * 5 + b];
                }
            }
            assert!(rel(projected_var, variance) < 1e-8);
        }
    }
}

#[test]
fn owned_fits_reject_extra_observed_cells_instead_of_dropping_paid_loss() {
    let tri = Triangle::from_rows(&[
        vec![100., 160., 195., 205.],
        vec![120., 190., 232., 245.],
        vec![135., 218.],
        vec![150.],
    ])
    .unwrap();
    assert_eq!(tri.chain_ladder().unwrap().reserves[1], 0.);
    assert!(matches!(
        tri.glm(&GlmOptions::odp()),
        Err(ReservingError::ShapeMismatch)
    ));
    assert!(matches!(
        tri.bayesian_odp(),
        Err(ReservingError::ShapeMismatch)
    ));
    assert!(matches!(
        tri.bayesian_odp_with(&BayesianOdpOptions::default()),
        Err(ReservingError::ShapeMismatch)
    ));
}
