use reserving_kernels::deterministic::ldf::*;
#[allow(unused_imports)]
use reserving_kernels::prelude::*;
use reserving_kernels::types::Triangle;

fn triangle_3x3() -> Triangle {
    #[rustfmt::skip]
    let data = vec![
        100.0, 150.0, 180.0,
        120.0, 180.0, f64::NAN,
        140.0, f64::NAN, f64::NAN,
    ];
    Triangle::try_new(3, 3, data).unwrap()
}

fn triangle_5x5() -> Triangle {
    #[rustfmt::skip]
    let data = vec![
        100.0, 150.0, 180.0, 198.0, 207.9,
        120.0, 180.0, 216.0, 237.6, f64::NAN,
        140.0, 210.0, 252.0, f64::NAN, f64::NAN,
        160.0, 240.0, f64::NAN, f64::NAN, f64::NAN,
        180.0, f64::NAN, f64::NAN, f64::NAN, f64::NAN,
    ];
    Triangle::try_new(5, 5, data).unwrap()
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-12 * (1.0 + b.abs())
}

#[test]
fn volume_weighted_single_ldf_uses_only_observed_pairs() {
    let tri = triangle_3x3();

    let f0 = volume_weighted_ldf(tri.data(), 3, 3, 0).expect("f0");
    let f1 = volume_weighted_ldf(tri.data(), 3, 3, 1).expect("f1");

    assert!(close(f0, (150.0 + 180.0) / (100.0 + 120.0)));
    assert!(close(f1, 180.0 / 150.0));
}

#[test]
fn volume_weighted_all_ldfs_3x3() {
    let tri = triangle_3x3();
    let mut out = [0.0; 2];

    volume_weighted_ldfs(tri.data(), 3, 3, &mut out);

    assert!(close(out[0], 1.5));
    assert!(close(out[1], 1.2));
}

#[test]
fn volume_weighted_all_ldfs_5x5() {
    let tri = triangle_5x5();
    let mut out = [0.0; 4];

    volume_weighted_ldfs(tri.data(), 5, 5, &mut out);

    assert!(close(out[0], 1.5));
    assert!(close(out[1], 1.2));
    assert!(close(out[2], 1.1));
    assert!(close(out[3], 1.05));
}

#[test]
fn observed_counts_ldfs_handle_semiannual_rectangle() {
    #[rustfmt::skip]
    let cum = [
        100.0, 150.0, 180.0, 198.0,
        120.0, 180.0, f64::NAN, f64::NAN,
        140.0, f64::NAN, f64::NAN, f64::NAN,
    ];
    let observed_counts = [4, 2, 1];
    let mut out = [0.0; 3];

    volume_weighted_ldfs_observed_counts(&cum, 3, 4, &observed_counts, &mut out);

    assert!(close(out[0], (150.0 + 180.0) / (100.0 + 120.0)));
    assert!(close(out[1], 180.0 / 150.0));
    assert!(close(out[2], 198.0 / 180.0));
}

#[test]
fn cdf_kernel_uses_tail_convention() {
    let ldfs = [1.5, 1.2, 1.1];
    let mut cdfs = [0.0; 4];

    cdfs_from_ldfs(&ldfs, 1.0, &mut cdfs);

    assert!(close(cdfs[0], 1.98));
    assert!(close(cdfs[1], 1.32));
    assert!(close(cdfs[2], 1.10));
    assert!(close(cdfs[3], 1.00));
}

#[test]
fn engine_returns_factors_cdfs_and_maturity() {
    let tri = triangle_5x5();
    let factors = DevelopmentFactorEngine::volume_weighted(&tri.view(), 1.0).expect("factors");

    assert_eq!(factors.ldfs.len(), 4);
    assert_eq!(factors.cdfs.len(), 5);
    assert!(close(factors.cdfs[4], 1.0));

    let maturity = factors.maturity_percentages();
    assert!(close(maturity[4], 1.0));
    assert!(maturity[0] < maturity[1]);
}

#[test]
fn engine_supports_non_volume_weighted_selection_methods() {
    let tri = triangle_5x5();

    let simple = DevelopmentFactorEngine::simple_average(&tri.view(), 1.0).expect("simple average");
    assert_eq!(simple.ldfs, simple_average(&tri.view()));

    let median_factors = DevelopmentFactorEngine::median(&tri.view(), 1.0).expect("median factors");
    assert_eq!(median_factors.ldfs, median(&tri.view()));

    let ex_hi_lo_factors =
        DevelopmentFactorEngine::ex_hi_lo(&tri.view(), 1.0).expect("ex-hi-lo factors");
    assert_eq!(ex_hi_lo_factors.ldfs, ex_hi_lo(&tri.view()));

    let last_n = DevelopmentFactorEngine::volume_weighted_last_n(&tri.view(), 1.0, 2)
        .expect("last-n volume weighted factors");
    assert_eq!(last_n.ldfs, volume_weighted_last_n(&tri.view(), 2));

    let last_n_simple = DevelopmentFactorEngine::simple_average_last_n(&tri.view(), 1.0, 2)
        .expect("last-n simple average factors");
    assert_eq!(last_n_simple.ldfs, simple_average_last_n(&tri.view(), 2));
}

#[test]
fn latest_maturity_percentages_follow_latest_diagonal_age() {
    let cdfs = [1.98, 1.32, 1.10, 1.0];
    let mut out = [0.0; 4];

    latest_maturity_percentages(4, 4, &cdfs, &mut out).expect("maturity");

    assert!(close(out[0], 1.0));
    assert!(close(out[1], 1.0 / 1.10));
    assert!(close(out[2], 1.0 / 1.32));
    assert!(close(out[3], 1.0 / 1.98));
}

#[test]
fn diagnostics_include_numerator_denominator_and_rows() {
    let tri = triangle_3x3();
    let diagnostics = DevelopmentFactorEngine::volume_weighted_diagnostics(&tri.view(), 1.0)
        .expect("diagnostics");

    assert_eq!(diagnostics.len(), 2);
    assert_eq!(diagnostics[0].dev, 0);
    assert!(close(diagnostics[0].numerator, 330.0));
    assert!(close(diagnostics[0].denominator, 220.0));
    assert_eq!(diagnostics[0].included_rows, 2);
    assert!(close(diagnostics[0].selected_ldf, 1.5));
}

#[test]
fn engine_rejects_tail_below_one() {
    let tri = triangle_3x3();

    assert_eq!(
        DevelopmentFactorEngine::volume_weighted(&tri.view(), 0.99),
        Err(ReservingError::InvalidTail { tail: 0.99 })
    );
}

#[test]
fn engine_rejects_non_cumulative_rows() {
    #[rustfmt::skip]
    let tri = Triangle::try_new(3, 3, vec![
        100.0, 90.0, 180.0,
        120.0, 180.0, f64::NAN,
        140.0, f64::NAN, f64::NAN,
    ]).unwrap();

    assert_eq!(
        DevelopmentFactorEngine::volume_weighted(&tri.view(), 1.0),
        Err(ReservingError::NonMonotoneCumulative {
            origin: 0,
            dev: 1,
            previous: 100.0,
            value: 90.0,
        })
    );
}

#[test]
fn from_ldfs_and_with_tail_reject_cdf_overflow() {
    assert_eq!(
        DevelopmentFactors::from_ldfs(vec![1e200, 1e200]),
        Err(ReservingError::NotFinite)
    );
    let factors = DevelopmentFactors::from_ldfs(vec![1e200, 1.0]).expect("finite factors");
    assert_eq!(factors.with_tail(1e200), Err(ReservingError::NotFinite));
}

#[test]
fn l0_and_l1_kernels_guard_dimension_overflow_and_non_finite_sums() {
    assert!(!is_observed_right_triangle(usize::MAX, 1, 3));
    assert!(!is_observed_right_triangle(1, usize::MAX, 3));

    let data = [100.0, 150.0, 180.0, f64::NAN];
    let mut out = [0.0; 1];
    assert_eq!(
        volume_weighted_link_diagnostic(&data, usize::MAX, 2, 0),
        Err(ReservingError::ShapeMismatch)
    );
    assert_eq!(
        volume_weighted_link_diagnostic(&data, 2, 2, usize::MAX),
        Err(ReservingError::ShapeMismatch)
    );
    assert_eq!(
        try_volume_weighted_ldfs(&data, usize::MAX, 2, &mut out),
        Err(ReservingError::ShapeMismatch)
    );

    let inf_den = [f64::INFINITY, 150.0, 120.0, f64::NAN];
    assert!(
        volume_weighted_ldf(&inf_den, 2, 2, 0)
            .expect("ok nan")
            .is_nan()
    );
    try_volume_weighted_ldfs(&inf_den, 2, 2, &mut out).expect("ok nan");
    assert!(out[0].is_nan());
    let view = TriangleView {
        n_origins: 2,
        n_devs: 2,
        data: &inf_den,
    };
    assert!(volume_weighted(&view)[0].is_nan());
}
