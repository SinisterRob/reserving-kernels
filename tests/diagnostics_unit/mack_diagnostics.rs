use reserving_kernels::diagnostics::mack_diagnostics::*;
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
fn diagnose_splits_origin_variance() {
    let triangle = triangle_4x4();
    let diagnostics = diagnose(&triangle.view(), 1.0).expect("mack diagnostics");

    assert_eq!(diagnostics.sigma_by_age.len(), 3);
    assert_eq!(diagnostics.origin_variance.len(), 4);
    assert!(diagnostics.total_variance >= diagnostics.total_process_variance);
    assert!(diagnostics.total_variance >= diagnostics.total_parameter_variance);

    for row in &diagnostics.origin_variance {
        assert!(close(
            row.total_variance,
            row.process_variance + row.parameter_variance
        ));
        assert!(close(
            row.standard_error,
            row.total_variance.max(0.0).sqrt()
        ));
    }
}

#[test]
fn helper_vectors_match_full_diagnostics() {
    let triangle = triangle_4x4();
    let diagnostics = diagnose(&triangle.view(), 1.0).expect("mack diagnostics");

    assert_eq!(
        mack_sigma_by_age(&triangle.view(), 1.0).expect("sigma"),
        diagnostics.sigma_by_age
    );
    assert_eq!(
        mack_process_variance(&triangle.view(), 1.0).expect("process"),
        diagnostics
            .origin_variance
            .iter()
            .map(|row| row.process_variance)
            .collect::<Vec<_>>()
    );
    assert_eq!(
        mack_parameter_variance(&triangle.view(), 1.0).expect("parameter"),
        diagnostics
            .origin_variance
            .iter()
            .map(|row| row.parameter_variance)
            .collect::<Vec<_>>()
    );
    assert_eq!(
        mack_total_variance(&triangle.view(), 1.0).expect("total variance"),
        diagnostics
            .origin_variance
            .iter()
            .map(|row| row.total_variance)
            .collect::<Vec<_>>()
    );
}

#[test]
fn reserve_cv_matches_mack_engine() {
    let triangle = triangle_4x4();
    let reserve_cv = mack_reserve_cv(&triangle.view(), 1.0).expect("reserve cv");
    let diagnostics = diagnose(&triangle.view(), 1.0).expect("mack diagnostics");
    let diagnostic_cv = diagnostics
        .origin_variance
        .iter()
        .map(|row| row.coefficient_of_variation)
        .collect::<Vec<_>>();

    assert_eq!(reserve_cv.len(), diagnostic_cv.len());
    for (left, right) in reserve_cv.iter().zip(diagnostic_cv.iter()) {
        assert!(close(*left, *right));
    }
}
