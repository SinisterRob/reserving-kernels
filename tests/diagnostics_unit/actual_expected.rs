use reserving_kernels::diagnostics::actual_expected::*;
#[allow(unused_imports)]
use reserving_kernels::prelude::*;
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

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-9 * (1.0 + b.abs())
}

#[test]
fn expected_and_residuals_follow_selected_ldfs() {
    let tri = triangle_4x4();
    let ldfs = [1.5, 1.2, 1.1];

    let expected = expected_next_cumulative(&tri.view(), &ldfs);
    let residuals = raw_residuals(&tri.view(), &ldfs);

    assert!(close(expected[1], 1500.0));
    assert!(close(expected[2], 1800.0));
    assert!(close(residuals[2], -100.0));
    assert!(close(residuals[6], -160.0));
}

#[test]
fn actual_to_expected_and_standardized_residuals_are_computed_by_target_cell() {
    let tri = triangle_4x4();
    let ldfs = [1.5, 1.2, 1.1];
    let sigma = residual_scale_by_dev(&tri.view(), &ldfs);
    let ratios = actual_to_expected_ratios(&tri.view(), &ldfs);
    let standardized = standardized_residuals(&tri.view(), &ldfs, &sigma);

    assert!(close(ratios[1], 1.0));
    assert!(close(ratios[2], 1700.0 / 1800.0));
    assert!(standardized[2].is_finite());
    assert!(standardized[6].is_finite());
}

#[test]
fn heatmap_rows_capture_cell_level_diagnostics() {
    let tri = triangle_4x4();
    let ldfs = [1.5, 1.2, 1.1];
    let sigma = residual_scale_by_dev(&tri.view(), &ldfs);
    let rows = cell_residual_heatmap(&tri.view(), &ldfs, Some(&sigma));

    assert_eq!(rows.len(), 6);
    assert_eq!(rows[0].origin, 0);
    assert_eq!(rows[0].dev, 1);
    assert!(rows.iter().all(|row| row.expected.is_finite()));
}

#[test]
fn residual_scale_uses_n_minus_one_and_skips_single_pair_links() {
    let tri = triangle_4x4();
    let ldfs = [1.5, 1.2, 1.1];
    let sigma = residual_scale_by_dev(&tri.view(), &ldfs);
    // Link 0: ratios 1.5, 1.5, 1.4 around f = 1.5 → Σ C (F − f)² = 1500·0.01 = 15;
    // σ² = 15 / (3 − 1) = 7.5.
    assert!(close(sigma[0], 7.5_f64.sqrt()));
    // Link 1: 1500·(1700/1500 − 1.2)² + 1800·(2000/1800 − 1.2)², divided by (2 − 1).
    let s1 =
        1500.0 * (1700.0_f64 / 1500.0 - 1.2).powi(2) + 1800.0 * (2000.0_f64 / 1800.0 - 1.2).powi(2);
    assert!(close(sigma[1], s1.sqrt()));
    // Link 2 has a single pair: σ undefined.
    assert!(sigma[2].is_nan());
    let standardized = standardized_residuals(&tri.view(), &ldfs, &sigma);
    assert!(standardized[3].is_nan());
}
