use reserving_kernels::deterministic::brosius::*;
#[allow(unused_imports)]
use reserving_kernels::prelude::*;
use reserving_kernels::types::Triangle;

#[test]
fn project_rejects_non_cumulative_triangle() {
    #[rustfmt::skip]
    let triangle = Triangle::try_new(3, 3, vec![
        100.0, 150.0, 180.0,
        120.0, 110.0, f64::NAN,
        140.0, f64::NAN, f64::NAN,
    ]).unwrap();

    assert!(matches!(
        project(&triangle.view(), 1.0),
        Err(ReservingError::NonMonotoneCumulative {
            origin: 1,
            dev: 1,
            previous: 120.0,
            value: 110.0,
        })
    ));
}

#[test]
fn project_rejects_invalid_tail() {
    #[rustfmt::skip]
    let triangle = Triangle::try_new(3, 3, vec![
        100.0, 150.0, 180.0,
        120.0, 180.0, f64::NAN,
        140.0, f64::NAN, f64::NAN,
    ]).unwrap();

    assert!(matches!(
        project(&triangle.view(), 0.99),
        Err(ReservingError::InvalidTail { tail: 0.99 })
    ));
}

#[test]
fn project_returns_link_diagnostics() {
    #[rustfmt::skip]
    let triangle = Triangle::try_new(3, 3, vec![
        100.0, 150.0, 180.0,
        120.0, 180.0, f64::NAN,
        140.0, f64::NAN, f64::NAN,
    ]).unwrap();

    let projection = project(&triangle.view(), 1.0).expect("brosius");

    assert_eq!(projection.diagnostics.len(), 2);
    assert_eq!(projection.diagnostics[0].n, 2);
    assert!(!projection.diagnostics[0].fallback_used);
    assert_eq!(projection.diagnostics[1].n, 1);
    assert!(projection.diagnostics[1].fallback_used);
}

#[test]
fn project_observed_counts_projects_rectangular_triangle() {
    #[rustfmt::skip]
    let data = vec![
        100.0, 150.0, 180.0, 198.0,
        120.0, 180.0, 216.0, f64::NAN,
        140.0, 210.0, f64::NAN, f64::NAN,
    ];
    let view = TriangleView {
        n_origins: 3,
        n_devs: 4,
        data: &data,
    };

    let projection = project_observed_counts(&view, &[4, 3, 2], 1.0).expect("brosius rectangular");

    assert_eq!(projection.diagnostics.len(), 3);
    assert_eq!(projection.reserve.len(), 3);
    assert!(projection.ultimate[0].is_finite());
    assert!(projection.ultimate[2] > projection.latest[2]);
    assert!(projection.diagnostics[2].fallback_used);
}

#[test]
fn project_with_policy_accepts_sub_unity_tail_when_negative_increments_allowed() {
    #[rustfmt::skip]
    let triangle = Triangle::try_new(3, 3, vec![
        100.0, 150.0, 180.0,
        120.0, 180.0, f64::NAN,
        140.0, f64::NAN, f64::NAN,
    ]).unwrap();

    assert_eq!(
        project(&triangle.view(), 0.95).unwrap_err(),
        ReservingError::InvalidTail { tail: 0.95 }
    );
    let proj = project_with_policy(
        &triangle.view(),
        0.95,
        MonotonicityPolicy::AllowNegativeIncrements,
    )
    .expect("sub-unity tail allowed");
    assert!((proj.ultimate[0] - 180.0 * 0.95).abs() < 1e-12);
    assert!(proj.reserve[0] < 0.0);
}
