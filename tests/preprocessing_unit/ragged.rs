#[allow(unused_imports)]
use reserving_kernels::prelude::*;
use reserving_kernels::preprocessing::ragged::*;

#[test]
fn observed_count_selectors_match_manual_ratios() {
    #[rustfmt::skip]
    let cum = [
        100.0, 150.0, 180.0,
        100.0, 200.0, 240.0,
        100.0, 160.0, f64::NAN,
        100.0, f64::NAN, f64::NAN,
    ];
    let counts = [3, 3, 2, 1];
    let mut out = [0.0; 2];

    simple_average_observed_counts(&cum, 4, 3, &counts, None, &mut out);
    assert!((out[0] - (1.5 + 2.0 + 1.6) / 3.0).abs() < 1e-12);
    assert!((out[1] - 1.2).abs() < 1e-12);

    simple_average_observed_counts(&cum, 4, 3, &counts, Some(2), &mut out);
    assert!((out[0] - f64::midpoint(2.0, 1.6)).abs() < 1e-12);

    ex_hi_lo_observed_counts(&cum, 4, 3, &counts, &mut out);
    assert!((out[0] - 1.6).abs() < 1e-12);

    volume_weighted_last_n_observed_counts(&cum, 4, 3, &counts, 2, &mut out);
    assert!((out[0] - (200.0 + 160.0) / 200.0).abs() < 1e-12);

    median_observed_counts(&cum, 4, 3, &counts, &mut out);
    assert!((out[0] - 1.6).abs() < 1e-12);

    geometric_average_observed_counts(&cum, 4, 3, &counts, &mut out);
    assert!((out[0] - (1.5_f64 * 2.0 * 1.6).cbrt()).abs() < 1e-12);
}

#[test]
fn shape_mismatch_fills_nan_instead_of_panicking() {
    let mut out = [0.0; 2];
    simple_average_observed_counts(&[1.0; 5], 2, 3, &[3, 2], None, &mut out);
    assert!(out.iter().all(|v| v.is_nan()));
    let mut out = [0.0; 1];
    ex_hi_lo_observed_counts(&[1.0; 6], 2, 3, &[3, 2], &mut out);
    assert!(out[0].is_nan());
}

#[test]
fn square_counts_match_square_selectors() {
    use reserving_kernels::deterministic::ldf;
    use reserving_kernels::types::TriangleView;
    #[rustfmt::skip]
    let cum = [
        100.0, 150.0, 180.0, 190.0,
        110.0, 170.0, 200.0, f64::NAN,
        120.0, 175.0, f64::NAN, f64::NAN,
        130.0, f64::NAN, f64::NAN, f64::NAN,
    ];
    let counts = [4, 3, 2, 1];
    let view = TriangleView {
        n_origins: 4,
        n_devs: 4,
        data: &cum,
    };
    let mut out = [0.0; 3];
    ex_hi_lo_observed_counts(&cum, 4, 4, &counts, &mut out);
    assert_eq!(out.to_vec(), ldf::ex_hi_lo(&view));
    simple_average_observed_counts(&cum, 4, 4, &counts, Some(2), &mut out);
    assert_eq!(out.to_vec(), ldf::simple_average_last_n(&view, 2));
    volume_weighted_last_n_observed_counts(&cum, 4, 4, &counts, 2, &mut out);
    assert_eq!(out.to_vec(), ldf::volume_weighted_last_n(&view, 2));
    median_observed_counts(&cum, 4, 4, &counts, &mut out);
    assert_eq!(out.to_vec(), ldf::median(&view));
}

#[test]
fn impossible_shapes_fill_nan_even_when_dimension_product_overflows() {
    let mut out = [0.];
    simple_average_observed_counts(&[], usize::MAX, 2, &[], None, &mut out);
    assert!(out[0].is_nan());
    median_observed_counts(&[1., 2.], 1, 2, &[3], &mut out);
    assert!(out[0].is_nan());
}
