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

#[test]
fn mack_identifies_zero_to_positive_development() {
    let mut data = rectangular_data();
    data[4] = 0.0;
    let view = TriangleView {
        n_origins: 3,
        n_devs: 4,
        data: &data,
    };
    let expected = ReservingError::ZeroToPositiveDevelopment {
        origin: 1,
        from_dev: 0,
        to_dev: 1,
    };
    assert_eq!(
        analyze_observed_counts(&view, &[4, 3, 2], 1.0).unwrap_err(),
        expected
    );

    let square =
        Triangle::try_from_upper_rows(&[&[10.0, 20.0, 30.0], &[0.0, 15.0], &[5.0]]).unwrap();
    assert_eq!(analyze(&square.view(), 1.0).unwrap_err(), expected);
}

#[test]
fn ragged_mack_can_exclude_zero_to_positive_from_factor_and_variance() {
    let na = f64::NAN;
    #[rustfmt::skip]
    let data = [
        10.0, 20.0, 30.0, 35.0, 40.0,
         0.0, 15.0, 25.0,   na,   na,
        20.0, 30.0,   na,   na,   na,
        15.0,   na,   na,   na,   na,
    ];
    let counts = [5, 3, 2, 1];
    let view = TriangleView {
        n_origins: 4,
        n_devs: 5,
        data: &data,
    };
    let (result, excluded) = analyze_observed_counts_excluding_zero_to_positive(
        &view,
        &counts,
        1.0,
        MonotonicityPolicy::AllowNegativeIncrements,
    )
    .unwrap();
    assert_eq!(
        excluded,
        vec![MackExcludedPair {
            origin: 1,
            from_dev: 0,
            to_dev: 1
        }]
    );
    assert!((result.ldf[0] - 50.0 / 30.0).abs() < 1e-12);
    assert!((result.sigma_sq[0] - 5.0 / 3.0).abs() < 1e-12);
    assert!((result.ultimate[1] - result.reserve[1] - 25.0).abs() < 1e-12);
    assert_eq!(view.get(1, 0), 0.0);
    assert!(view.get(1, 3).is_nan());
}

#[test]
fn ragged_mack_exclusion_requires_two_positive_starts() {
    let na = f64::NAN;
    let data = [
        10.0, 20.0, 30.0, 35.0, 0.0, 15.0, 25.0, na, 20.0, na, na, na,
    ];
    let view = TriangleView {
        n_origins: 3,
        n_devs: 4,
        data: &data,
    };
    assert!(matches!(
        analyze_observed_counts_excluding_zero_to_positive(
            &view,
            &[4, 3, 1],
            1.0,
            MonotonicityPolicy::AllowNegativeIncrements,
        ),
        Err(ReservingError::InvalidParameter(_))
    ));
}
