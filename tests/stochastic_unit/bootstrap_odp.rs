use reserving_kernels::deterministic::chain_ladder::ChainLadderEngine;
use reserving_kernels::deterministic::ldf::DevelopmentFactorEngine;
#[allow(unused_imports)]
use reserving_kernels::prelude::*;
use reserving_kernels::stochastic::bootstrap_odp::*;
use reserving_kernels::types::Triangle;

fn triangle_4x4() -> Triangle {
    #[rustfmt::skip]
    let data = vec![
        1000.0, 1500.0, 1700.0, 1800.0,
        1200.0, 1800.0, 2000.0, f64::NAN,
        1500.0, 2100.0, f64::NAN, f64::NAN,
        1800.0, f64::NAN, f64::NAN, f64::NAN,
    ];
    Triangle::try_new(4, 4, data).unwrap()
}

#[test]
fn bootstrap_is_deterministic_for_same_seed() {
    let triangle = triangle_4x4();
    let options = OdpBootstrapOptions::england_verrall(50, 42);

    let first = bootstrap(&triangle.view(), 1.0, options).expect("bootstrap");
    let second = bootstrap(&triangle.view(), 1.0, options).expect("bootstrap");

    assert_eq!(first.simulated_totals, second.simulated_totals);
    assert_eq!(first.summary, second.summary);
}

#[test]
fn bootstrap_returns_ordered_quantiles() {
    let triangle = triangle_4x4();
    let summary = bootstrap_summary(
        &triangle.view(),
        1.0,
        OdpBootstrapOptions::england_verrall(100, 7),
    )
    .expect("summary");

    assert!(summary.mean >= 0.0);
    assert!(summary.std_dev >= 0.0);
    assert!(summary.p50 <= summary.p75);
    assert!(summary.p75 <= summary.p90);
    assert!(summary.p90 <= summary.p95);
    assert!(summary.p95 <= summary.p99);
}

#[test]
fn bootstrap_rejects_zero_iterations() {
    let triangle = triangle_4x4();
    assert_eq!(
        bootstrap(
            &triangle.view(),
            1.0,
            OdpBootstrapOptions::england_verrall(0, 1),
        ),
        Err(ReservingError::InvalidIterations)
    );
}

#[test]
fn bootstrap_base_reserve_matches_chain_ladder() {
    let triangle = triangle_4x4();
    let result = bootstrap(
        &triangle.view(),
        1.0,
        OdpBootstrapOptions::england_verrall(10, 9),
    )
    .expect("bootstrap");

    let factors = DevelopmentFactorEngine::volume_weighted(&triangle.view(), 1.0).expect("factors");
    let projection = ChainLadderEngine::project(&triangle.view(), &factors).expect("projection");
    assert!((result.base_total_reserve - projection.total_reserve).abs() < 1e-9);
}

#[test]
fn odp_fit_leverages_sum_to_rank_and_saturate_corners() {
    let triangle = triangle_4x4();
    let fit = fit_odp(&triangle.view(), 1.0, MonotonicityPolicy::Strict).expect("fit");

    assert_eq!(fit.n_observed, 10);
    assert_eq!(fit.rank, 7);
    assert_eq!(fit.degrees_of_freedom, 3);
    let h_sum: f64 = fit.residuals.iter().map(|r| r.leverage).sum();
    assert!((h_sum - 7.0).abs() < 1e-10, "sum(h_ii)={h_sum}");
    let saturated_corners: Vec<(usize, usize)> = fit
        .residuals
        .iter()
        .filter(|r| r.saturated)
        .map(|r| (r.origin, r.dev))
        .collect();
    assert_eq!(saturated_corners, vec![(0, 3), (3, 0)]);
}

#[test]
fn odp_fit_handles_flat_ldf_via_general_fallback() {
    // Last development link has LDF == 1.0 (zero incremental fitted mass in col 3).
    #[rustfmt::skip]
    let tri = Triangle::try_new(4, 4, vec![
        1000.0, 1500.0, 1700.0, 1700.0,
        1200.0, 1800.0, 2000.0, f64::NAN,
        1500.0, 2100.0, f64::NAN, f64::NAN,
        1800.0, f64::NAN, f64::NAN, f64::NAN,
    ]).unwrap();
    let fit = fit_odp(&tri.view(), 1.0, MonotonicityPolicy::Strict).expect("fallback fit");
    assert_eq!(fit.n_observed, 9);
    assert_eq!(fit.rank, 6);
    assert_eq!(fit.degrees_of_freedom, 3);
    let h_sum: f64 = fit.residuals.iter().map(|r| r.leverage).sum();
    assert!((h_sum - 6.0).abs() < 1e-10, "sum(h_ii)={h_sum}");
}
#[test]
fn odp_cdr_preserves_cash_flow_fields_and_accepts_legacy_json() {
    let triangle = reserving_kernels::datasets::genins();
    let options = OdpBootstrapOptions::england_verrall(12, 42);
    let result = bootstrap_odp_cdr(&triangle.view(), 1.0, options).unwrap();
    let mut value = serde_json::to_value(&result).unwrap();
    let restored: OdpCdrBootstrapResult = serde_json::from_value(value.clone()).unwrap();
    assert_eq!(restored, result);

    let fields = value.as_object_mut().unwrap();
    fields.remove("base_next_year_payments");
    fields.remove("simulated_total_paid");
    fields.remove("simulated_total_eoy_reserve");
    let legacy: OdpCdrBootstrapResult = serde_json::from_value(value).unwrap();
    assert_eq!(legacy.base_next_year_payments, 0.0);
    assert_eq!(legacy.simulated_total_paid, [] as [f64; 0]);
    assert_eq!(legacy.simulated_total_eoy_reserve, [] as [f64; 0]);
    assert_eq!(legacy.simulated_total_cdr, result.simulated_total_cdr);
}

fn genins_edit(edit: impl Fn(&mut [f64], usize)) -> Triangle {
    let g = reserving_kernels::datasets::genins();
    let n = g.n_origins();
    let mut data = g.data().to_vec();
    edit(&mut data, n);
    Triangle::try_new(n, n, data).unwrap()
}

/// Synthetic strictly-positive `n × n` cumulative triangle with mild noise.
fn synthetic_triangle(n: usize) -> Triangle {
    let mut data = vec![f64::NAN; n * n];
    for i in 0..n {
        let level = 1000.0 * (1.0 + 0.03 * i as f64);
        let mut cum = 0.0;
        for j in 0..(n - i) {
            let pattern = (-(j as f64) * 0.35).exp();
            let noise = 1.0 + 0.15 * ((((i * 31 + j * 17) % 7) as f64) - 3.0) / 3.0;
            cum += level * pattern * noise;
            data[i * n + j] = cum;
        }
    }
    Triangle::try_new(n, n, data).unwrap()
}

fn assert_origin_draws_sum_to_total(res: &OdpBootstrapResult) {
    assert_eq!(res.simulated_by_origin.len(), res.fit.n_origins);
    for (k, &total) in res.simulated_totals.iter().enumerate() {
        let sum: f64 = res.simulated_by_origin.iter().map(|o| o[k]).sum();
        assert!(
            (sum - total).abs() <= 1e-9 * (1.0 + total.abs()),
            "iter {k}: sum {sum} vs total {total}"
        );
    }
}

#[test]
fn totals_and_summary_match_full_draws_across_simulation_paths() {
    let genins = reserving_kernels::datasets::genins();
    let flat = genins_edit(|d, n| d[n - 1] = d[n - 2]);
    let exact = Triangle::try_new(
        3,
        3,
        vec![
            10.0,
            20.0,
            40.0,
            20.0,
            40.0,
            f64::NAN,
            30.0,
            f64::NAN,
            f64::NAN,
        ],
    )
    .unwrap();
    let heap = synthetic_triangle(20);
    let large = synthetic_triangle(46);
    for (tri, options) in [
        (&genins, OdpBootstrapOptions::england_verrall(3, 7)),
        (&genins, OdpBootstrapOptions::shapland(4, 8)),
        (&genins, OdpBootstrapOptions::england_verrall(101, 42)),
        (
            &genins,
            OdpBootstrapOptions::england_verrall(37, 1)
                .with_process_distribution(ProcessDistribution::OverDispersedPoisson),
        ),
        (
            &genins,
            OdpBootstrapOptions::shapland(17, 9)
                .with_process_distribution(ProcessDistribution::None),
        ),
        (&flat, OdpBootstrapOptions::shapland(33, 3)),
        (&exact, OdpBootstrapOptions::england_verrall(16, 0)),
        (&heap, OdpBootstrapOptions::shapland(42, 11)),
        (&large, OdpBootstrapOptions::england_verrall(7, 5)),
    ] {
        for tail in [1.0, 1.05] {
            let full = bootstrap_odp(&tri.view(), tail, options).unwrap();
            let compact = bootstrap(&tri.view(), tail, options).unwrap();
            assert_eq!(compact.base_total_reserve, full.base_total_reserve);
            assert_eq!(compact.failed_iterations, full.failed_iterations);
            assert_eq!(compact.simulated_totals.len(), full.simulated_totals.len());
            for (a, b) in compact.simulated_totals.iter().zip(&full.simulated_totals) {
                assert_eq!(a.to_bits(), b.to_bits());
            }
            assert_eq!(compact.summary, full.summary);
            assert_eq!(
                bootstrap_summary(&tri.view(), tail, options).unwrap(),
                full.summary
            );
            assert_origin_draws_sum_to_total(&full);
        }
    }
}

#[test]
fn bootstrap_rejects_iteration_counts_above_the_cap_without_allocating() {
    let tri = reserving_kernels::datasets::genins();
    assert_eq!(MAX_BOOTSTRAP_ITERATIONS, 100_000_000);
    for iterations in [usize::MAX, MAX_BOOTSTRAP_ITERATIONS + 1] {
        let opts = OdpBootstrapOptions::england_verrall(iterations, 1);
        assert_eq!(
            bootstrap_odp(&tri.view(), 1.0, opts).unwrap_err(),
            ReservingError::InvalidIterations
        );
        assert_eq!(
            bootstrap(&tri.view(), 1.0, opts).unwrap_err(),
            ReservingError::InvalidIterations
        );
        assert_eq!(
            bootstrap_summary(&tri.view(), 1.0, opts).unwrap_err(),
            ReservingError::InvalidIterations
        );
        assert_eq!(
            bootstrap_odp_cdr(&tri.view(), 1.0, opts).unwrap_err(),
            ReservingError::InvalidIterations
        );
    }
    assert_eq!(
        bootstrap_odp_cdr(&tri.view(), 1.0, OdpBootstrapOptions::england_verrall(0, 1))
            .unwrap_err(),
        ReservingError::InvalidIterations
    );
}

#[test]
fn odp_prediction_error_handles_overflow_in_sum_of_finite_variances() {
    let scaled = genins_edit(|data, _| {
        for value in data {
            *value *= 4.65e147;
        }
    });
    let fit = fit_odp(&scaled.view(), 1.0, MonotonicityPolicy::Strict).unwrap();
    let expected = fit
        .analytic_total_process_se
        .hypot(fit.analytic_total_param_se);
    assert!(expected.is_finite());
    assert!((fit.analytic_total_prediction_error / expected - 1.0).abs() < 1e-12);
}

#[test]
fn fit_odp_rejects_nonzero_increments_in_zero_mean_cells() {
    // Origin 3: non-zero history, latest cumulative falls to 0 (full salvage).
    // Its fitted row is identically 0, so the observed increments could not
    // enter the likelihood; they used to be dropped silently from N and phi.
    let tri = genins_edit(|d, n| {
        let last = n - 1 - 3;
        for j in 0..last {
            d[3 * n + j] = 10.0 * (j as f64 + 1.0);
        }
        d[3 * n + last] = 0.0;
    });
    let err = fit_odp(
        &tri.view(),
        1.0,
        MonotonicityPolicy::AllowNegativeIncrements,
    )
    .unwrap_err();
    assert!(
        matches!(err, ReservingError::InvalidParameter(m) if m.contains("zero fitted mean")),
        "{err:?}"
    );
    assert!(
        bootstrap_odp(
            &tri.view(),
            1.0,
            OdpBootstrapOptions::england_verrall(8, 1)
                .with_policy(MonotonicityPolicy::AllowNegativeIncrements),
        )
        .is_err()
    );
}

#[test]
fn fit_odp_counts_structural_zero_cells() {
    let base = fit_odp(
        &reserving_kernels::datasets::genins().view(),
        1.0,
        MonotonicityPolicy::Strict,
    )
    .unwrap();
    assert_eq!(base.structural_zero_cells, 0);
    assert_eq!(base.n_observed, 55);

    // Newest origin with zero paid: its single cell is a structural zero.
    let newest = genins_edit(|d, n| d[(n - 1) * n] = 0.0);
    let fit = fit_odp(&newest.view(), 1.0, MonotonicityPolicy::Strict).unwrap();
    assert_eq!(fit.structural_zero_cells, 1);
    assert_eq!(fit.n_observed, 54);
    assert_eq!(fit.rank, 18);
    assert_eq!(fit.residuals.len(), fit.n_observed);
    assert_eq!(fit.origin_reserves[9], 0.0);

    // Zero final development increment (last LDF exactly 1).
    let flat = genins_edit(|d, n| d[n - 1] = d[n - 2]);
    let fit = fit_odp(&flat.view(), 1.0, MonotonicityPolicy::Strict).unwrap();
    assert_eq!(fit.structural_zero_cells, 1);
    assert_eq!(fit.n_observed + fit.structural_zero_cells, 55);
}

#[test]
fn fit_odp_reports_zero_ldf_denominator_as_divide_by_zero() {
    // Development column 0 is zero for every origin that informs link 0.
    #[rustfmt::skip]
    let data = vec![
        0.0, 150.0, 170.0, 180.0,
        0.0, 180.0, 200.0, f64::NAN,
        0.0, 210.0, f64::NAN, f64::NAN,
        180.0, f64::NAN, f64::NAN, f64::NAN,
    ];
    let tri = Triangle::try_new(4, 4, data).unwrap();
    assert_eq!(
        fit_odp(&tri.view(), 1.0, MonotonicityPolicy::Strict).unwrap_err(),
        ReservingError::DivideByZero("development denominator")
    );
}

/// Dense hat-matrix leverages `h = mu x^T (X^T W X)^{-1} x` over the active
/// cells of an ODP fit (corner-coded cross-classified design).
fn dense_leverages(fit: &OdpFit) -> Vec<f64> {
    let n = fit.n_origins;
    let active_o: Vec<bool> = (0..n)
        .map(|i| fit.residuals.iter().any(|r| r.origin == i))
        .collect();
    let active_d: Vec<bool> = (0..n)
        .map(|j| fit.residuals.iter().any(|r| r.dev == j))
        .collect();
    let mut col_o = vec![None; n];
    let mut col_d = vec![None; n];
    let mut p = 1;
    let mut first = true;
    for i in 0..n {
        if active_o[i] {
            if first {
                first = false;
            } else {
                col_o[i] = Some(p);
                p += 1;
            }
        }
    }
    first = true;
    for j in 0..n {
        if active_d[j] {
            if first {
                first = false;
            } else {
                col_d[j] = Some(p);
                p += 1;
            }
        }
    }
    let row = |r: &OdpCellResidual| {
        let mut x = vec![0.0; p];
        x[0] = 1.0;
        if let Some(c) = col_o[r.origin] {
            x[c] = 1.0;
        }
        if let Some(c) = col_d[r.dev] {
            x[c] = 1.0;
        }
        x
    };
    // M = X^T W X, then Gauss-Jordan inverse.
    let mut a = vec![0.0; p * 2 * p];
    for r in &fit.residuals {
        let x = row(r);
        for u in 0..p {
            for v in 0..p {
                a[u * 2 * p + v] += r.fitted_incremental * x[u] * x[v];
            }
        }
    }
    for u in 0..p {
        a[u * 2 * p + p + u] = 1.0;
    }
    for c in 0..p {
        let piv = (c..p)
            .max_by(|&x, &y| a[x * 2 * p + c].abs().total_cmp(&a[y * 2 * p + c].abs()))
            .unwrap();
        for k in 0..2 * p {
            a.swap(c * 2 * p + k, piv * 2 * p + k);
        }
        let d = a[c * 2 * p + c];
        for k in 0..2 * p {
            a[c * 2 * p + k] /= d;
        }
        for r in 0..p {
            if r != c {
                let f = a[r * 2 * p + c];
                for k in 0..2 * p {
                    a[r * 2 * p + k] -= f * a[c * 2 * p + k];
                }
            }
        }
    }
    fit.residuals
        .iter()
        .map(|r| {
            let x = row(r);
            let mut q = 0.0;
            for u in 0..p {
                for v in 0..p {
                    q += x[u] * a[u * 2 * p + p + v] * x[v];
                }
            }
            r.fitted_incremental * q
        })
        .collect()
}

#[test]
fn general_path_hat_matrix_leverages_match_dense_computation() {
    // Zero final increment forces the general (non-tridiagonal) solver.
    let flat = genins_edit(|d, n| d[n - 1] = d[n - 2]);
    let fit = fit_odp(&flat.view(), 1.0, MonotonicityPolicy::Strict).unwrap();
    assert_eq!(fit.rank, 18);
    let dense = dense_leverages(&fit);
    for (r, h) in fit.residuals.iter().zip(&dense) {
        assert!(
            (r.leverage - h).abs() < 1e-10,
            "({}, {}): {} vs {h}",
            r.origin,
            r.dev,
            r.leverage
        );
        assert_eq!(r.saturated, 1.0 - r.leverage <= 1e-10);
    }
    let h_sum: f64 = dense.iter().sum();
    assert!((h_sum - fit.rank as f64).abs() < 1e-9);

    // ... and the fast tridiagonal path agrees with the dense formula too.
    let base = fit_odp(
        &reserving_kernels::datasets::genins().view(),
        1.0,
        MonotonicityPolicy::Strict,
    )
    .unwrap();
    for (r, h) in base.residuals.iter().zip(dense_leverages(&base)) {
        assert!((r.leverage - h).abs() < 1e-10);
    }

    // Shapland leverage bootstrap runs on the general path.
    let boot = bootstrap_odp(&flat.view(), 1.0, OdpBootstrapOptions::shapland(64, 3)).unwrap();
    assert_eq!(boot.simulated_totals.len() + boot.failed_iterations, 64);
    assert_origin_draws_sum_to_total(&boot);
}

#[test]
fn x4_gamma_fast_path_with_more_than_16_origins() {
    // n = 20 (> 16 stack lanes), N = 210 <= 1024: Gamma x4 SoA path with heap lanes.
    let tri = synthetic_triangle(20);
    let opts = OdpBootstrapOptions::england_verrall(402, 11); // 100 batches + 2 scalar
    let a = bootstrap_odp(&tri.view(), 1.0, opts).unwrap();
    let b = bootstrap_odp(&tri.view(), 1.0, opts).unwrap();
    assert_eq!(a.simulated_totals, b.simulated_totals);
    assert_eq!(a.simulated_totals.len() + a.failed_iterations, 402);
    assert_origin_draws_sum_to_total(&a);
    let rel = (a.summary.mean - a.base_total_reserve).abs() / a.base_total_reserve;
    assert!(
        rel < 0.05,
        "mean {} vs base {}",
        a.summary.mean,
        a.base_total_reserve
    );
    // Tail > 1 adds the oldest origin's tail draw to the per-origin vectors too.
    let t = bootstrap_odp(&tri.view(), 1.03, opts).unwrap();
    assert_origin_draws_sum_to_total(&t);
    assert!(t.simulated_by_origin[0].iter().any(|&r| r > 0.0));
}

#[test]
fn scalar_path_with_32_bit_index_sampler_for_pools_above_1024() {
    // n = 46: N = 1081 > 1024 residuals, so the 32-bit Lemire sampler and the
    // scalar refit path are used inside the bootstrap.
    let tri = synthetic_triangle(46);
    let fit = fit_odp(&tri.view(), 1.0, MonotonicityPolicy::Strict).unwrap();
    assert_eq!(fit.n_observed, 1081);
    let opts = OdpBootstrapOptions::england_verrall(40, 5);
    let res = bootstrap_odp(&tri.view(), 1.0, opts).unwrap();
    assert_eq!(res.simulated_totals.len() + res.failed_iterations, 40);
    assert_origin_draws_sum_to_total(&res);
    assert!(res.simulated_totals.iter().all(|v| v.is_finite()));
    let rel = (res.summary.mean - res.base_total_reserve).abs() / res.base_total_reserve;
    assert!(
        rel < 0.1,
        "mean {} vs base {}",
        res.summary.mean,
        res.base_total_reserve
    );
}

#[test]
fn per_origin_draws_sum_to_total_on_scalar_paths() {
    let tri = reserving_kernels::datasets::genins();
    for opts in [
        OdpBootstrapOptions::england_verrall(37, 2)
            .with_process_distribution(ProcessDistribution::OverDispersedPoisson),
        OdpBootstrapOptions::shapland(37, 2).with_process_distribution(ProcessDistribution::None),
        OdpBootstrapOptions::england_verrall(3, 2),
    ] {
        for tail in [1.0, 1.05] {
            let res = bootstrap_odp(&tri.view(), tail, opts).unwrap();
            assert_origin_draws_sum_to_total(&res);
        }
    }
}

#[test]
fn cdr_bootstrap_with_tail_and_against_merz_wuthrich() {
    let tri = reserving_kernels::datasets::genins();
    let tail = 1.05;
    let res = bootstrap_odp_cdr(
        &tri.view(),
        tail,
        OdpBootstrapOptions::england_verrall(500, 9),
    )
    .unwrap();
    let fit = fit_odp(&tri.view(), tail, MonotonicityPolicy::Strict).unwrap();
    assert!((res.base_total_reserve - fit.total_reserve).abs() < 1e-6);
    // Oldest origin: tail held at its deterministic value => CDR exactly 0.
    assert!(res.simulated_cdr_by_origin[0].iter().all(|&c| c == 0.0));
    let base_tail = tri.get(0, 9) * (tail - 1.0);
    for (k, &cdr) in res.simulated_total_cdr.iter().enumerate() {
        let sum: f64 = res.simulated_cdr_by_origin.iter().map(|o| o[k]).sum();
        assert!((sum - cdr).abs() <= 1e-6 * (1.0 + cdr.abs()));
        // CDR identity R0 - (paid + R1).
        let identity = res.base_total_reserve
            - (res.simulated_total_paid[k] + res.simulated_total_eoy_reserve[k]);
        assert!((identity - cdr).abs() <= 1e-6 * res.base_total_reserve);
        assert!(res.simulated_total_eoy_reserve[k] >= base_tail - 1e-6);
    }

    // CDR standard deviation vs the Merz & Wüthrich (2008) analytic one-year
    // MSEP on GenIns (~1.78M): close but not identical by construction.
    let mw = reserving_kernels::stochastic::merz_wuthrich::analyze(&tri.view()).unwrap();
    let cdr = bootstrap_odp_cdr(
        &tri.view(),
        1.0,
        OdpBootstrapOptions::england_verrall(4000, 3),
    )
    .unwrap();
    let rel =
        (cdr.summary.std_dev - mw.total_cdr_standard_error).abs() / mw.total_cdr_standard_error;
    assert!(
        rel < 0.08,
        "bootstrap CDR sd {} vs MW {}",
        cdr.summary.std_dev,
        mw.total_cdr_standard_error
    );
    // Mean is near zero but not exactly zero (documented).
    assert!(cdr.summary.mean.abs() < 0.15 * cdr.summary.std_dev);
}
