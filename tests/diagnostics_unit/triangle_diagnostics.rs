use reserving_kernels::diagnostics::triangle_diagnostics::*;
#[allow(unused_imports)]
use reserving_kernels::prelude::*;
use reserving_kernels::types::Triangle;

fn triangle_4x4() -> Triangle {
    #[rustfmt::skip]
    let data = vec![
        100.0, 150.0, 170.0, 175.0,
        110.0, 165.0, 190.0, f64::NAN,
        120.0, 180.0, f64::NAN, f64::NAN,
        130.0, f64::NAN, f64::NAN, f64::NAN,
    ];
    Triangle::try_new(4, 4, data).unwrap()
}

#[test]
fn latest_and_development_age_follow_triangle_geometry() {
    let tri = triangle_4x4();

    assert_eq!(development_age_by_origin(&tri.view()), vec![3, 2, 1, 0]);
    assert_eq!(
        latest_diagonal(&tri.view()),
        vec![175.0, 190.0, 180.0, 130.0]
    );
}

#[test]
fn observed_mask_marks_only_scheduled_cells() {
    let tri = triangle_4x4();
    let mask = observed_mask(&tri.view());

    assert_eq!(mask.len(), 16);
    assert!(mask[0]);
    assert!(mask[6]);
    assert!(!mask[7]);
    assert!(!mask[15]);
}

#[test]
fn negative_increment_and_monotonicity_flags_detect_problems() {
    #[rustfmt::skip]
    let tri = Triangle::try_new(3, 3, vec![
        100.0, 90.0, 120.0,
        80.0, 100.0, f64::NAN,
        70.0, f64::NAN, f64::NAN,
    ]).unwrap();

    let neg = negative_increment_flags(&tri.view());
    assert_eq!(neg.len(), 1);
    assert_eq!((neg[0].origin, neg[0].dev), (0, 1));
    let mono = monotonicity_flags(&tri.view());
    assert_eq!(mono.len(), 1);
    assert_eq!(mono[0].origin, 0);
}

#[test]
fn analyze_counts_missing_sparse_and_zero_latest_rows() {
    #[rustfmt::skip]
    let data = vec![
        100.0, 150.0, 170.0, 0.0,
        110.0, 165.0, f64::NAN, f64::NAN,
        0.0, f64::NAN, f64::NAN, f64::NAN,
        130.0, f64::NAN, f64::NAN, f64::NAN,
    ];
    let tri = TriangleView {
        n_origins: 4,
        n_devs: 4,
        data: &data,
    };

    let diagnostics = analyze(&tri);

    assert_eq!(diagnostics.observed_count, 8);
    assert_eq!(diagnostics.missing_count, 2);
    assert_eq!(diagnostics.zero_latest_count, 2);
    assert_eq!(diagnostics.sparse_origin_count, 2);
    assert_eq!(diagnostics.latest_diagonal, vec![0.0, 165.0, 0.0, 130.0]);
}
