#[allow(unused_imports)]
use reserving_kernels::prelude::*;
use reserving_kernels::stochastic::mack::*;

fn rectangular_data() -> Vec<f64> {
    #[rustfmt::skip]
    let data = vec![
        100.0, 150.0, 180.0, 198.0,
        120.0, 180.0, 216.0, f64::NAN,
        140.0, 210.0, f64::NAN, f64::NAN,
    ];
    data
}

#[test]
fn analyze_observed_counts_projects_rectangular_triangle() {
    let data = rectangular_data();
    let view = TriangleView {
        n_origins: 3,
        n_devs: 4,
        data: &data,
    };

    let result = analyze_observed_counts(&view, &[4, 3, 2], 1.0).expect("mack");

    assert_eq!(result.ldf.len(), 3);
    assert_eq!(result.reserve.len(), 3);
    assert_eq!(result.standard_error.len(), 3);
    assert!(result.total_reserve.is_finite());
    assert!(result.total_standard_error.is_finite());
    assert!(result.ultimate[0] >= 198.0);
    assert!(result.ultimate[2] > 210.0);
}

#[test]
fn analyze_observed_counts_rejects_bad_count() {
    let data = rectangular_data();
    let view = TriangleView {
        n_origins: 3,
        n_devs: 4,
        data: &data,
    };

    assert_eq!(
        analyze_observed_counts(&view, &[4, 5, 2], 1.0).map(|_| ()),
        Err(ReservingError::ShapeMismatch)
    );
}
