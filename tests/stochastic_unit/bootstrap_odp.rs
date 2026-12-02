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
