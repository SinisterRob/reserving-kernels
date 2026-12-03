use reserving_kernels::Triangle;
#[allow(unused_imports)]
use reserving_kernels::prelude::*;
use reserving_kernels::stochastic::kalman_reserving::*;
use reserving_kernels::stochastic::ptf_regression::{self, PtfOptions};

#[test]
fn static_q_zero_matches_log_linear_ols_cl() {
    let tri = Triangle::try_from_incremental_rows(&[
        &[100.0, 60.0, 30.0, 15.0, 8.0],
        &[115.0, 68.0, 35.0, 17.0],
        &[125.0, 76.0, 38.0],
        &[140.0, 84.0],
        &[155.0],
    ])
    .unwrap();

    let kf = analyze(&tri.view(), KalmanReservingOptions::static_log_linear()).unwrap();
    let ptf = ptf_regression::fit_ptf(&tri.view(), &PtfOptions::default()).unwrap();

    // Check that filtered reserve matches static log-linear OLS to high precision.
    assert!(
        (kf.total_reserve - ptf.total_reserve).abs() / ptf.total_reserve < 0.05,
        "kf={} vs ptf={}",
        kf.total_reserve,
        ptf.total_reserve
    );
    assert!(kf.total_reserve > 0.0);
    assert!(kf.total_standard_error > 0.0);
}

#[test]
fn dynamic_calendar_state_tracks_inflation_regime_shift() {
    // Synthetic triangle with a sharp +25% log-level inflation jump starting at calendar diagonal t = 3.
    let alpha: [f64; 6] = [4.6, 4.6, 4.6, 4.6, 4.6, 4.6];
    let beta: [f64; 6] = [0.0, -0.5, -1.0, -1.5, -2.0, -2.5];
    let true_cal: [f64; 6] = [0.0, 0.0, 0.0, 0.25, 0.30, 0.35];
    let n = 6;

    let mut rows = Vec::new();
    for i in 0..n {
        let mut row = Vec::new();
        for j in 0..(n - i) {
            row.push((alpha[i] + beta[j] + true_cal[i + j]).exp());
        }
        rows.push(row);
    }
    let slices: Vec<&[f64]> = rows.iter().map(std::vec::Vec::as_slice).collect();
    let tri = Triangle::try_from_incremental_rows(&slices).unwrap();

    let opts = KalmanReservingOptions {
        observation_variance: Some(1e-4),
        origin_transition_var: 0.0,
        dev_transition_var: 0.0,
        include_calendar_state: true,
        calendar_transition_var: 0.05,
        calendar_drift: 0.0,
        diffuse_prior_var: 1e6,
    };
    let kf = analyze(&tri.view(), opts).unwrap();

    // Filtered calendar state should rise noticeably after the regime shift at t = 3.
    assert!(kf.filtered_calendar_state[5] > kf.filtered_calendar_state[1] + 0.15);
}

#[test]
fn two_by_two_requires_explicit_observation_variance() {
    // 3 cells and 3 static parameters leave no residual dof: the variance used
    // to be hard-coded to 1e-4; it is now an explicit error.
    let tri = Triangle::try_from_incremental_rows(&[&[100.0, 60.0], &[115.0]]).unwrap();
    assert!(matches!(
        analyze(&tri.view(), KalmanReservingOptions::static_log_linear()),
        Err(ReservingError::InvalidParameter(_))
    ));
    let opts = KalmanReservingOptions {
        observation_variance: Some(0.01),
        ..KalmanReservingOptions::static_log_linear()
    };
    let r = analyze(&tri.view(), opts).expect("explicit variance");
    assert_eq!(r.observation_variance, 0.01);
    assert!(r.total_reserve.is_finite());
}
