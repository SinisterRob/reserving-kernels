use reserving_kernels::Triangle;
#[allow(unused_imports)]
use reserving_kernels::prelude::*;
use reserving_kernels::stochastic::mack;
use reserving_kernels::stochastic::multivariate_mack::*;

#[test]
fn single_triangle_reduces_identically_to_mack() {
    let tri = Triangle::try_from_upper_rows(&[
        &[100.0, 160.0, 195.0, 210.0, 215.0],
        &[120.0, 195.0, 240.0, 255.0],
        &[135.0, 215.0, 260.0],
        &[150.0, 245.0],
        &[165.0],
    ])
    .unwrap();

    let solo = mack::analyze(&tri.view(), 1.0).unwrap();
    let mv = analyze(&[tri.view()], 1.0).unwrap();

    assert!((mv.total_reserve - solo.total_reserve).abs() < 1e-10);
    assert!((mv.total_mse - solo.total_mse).abs() < 1e-8);
    assert!((mv.total_standard_error - solo.total_standard_error).abs() < 1e-10);
    assert!(mv.diversification_benefit.abs() < 1e-10);
}

#[test]
fn identical_scaled_triangles_have_unit_correlation_and_zero_diversification() {
    let t1 = Triangle::try_from_upper_rows(&[
        &[100.0, 165.0, 200.0, 212.0, 218.0],
        &[120.0, 190.0, 238.0, 250.0],
        &[135.0, 222.0, 268.0],
        &[150.0, 240.0],
        &[160.0],
    ])
    .unwrap();
    let data2: Vec<f64> = t1.data().iter().map(|&v| v * 2.5).collect();
    let t2 = Triangle::try_new(5, 5, data2).unwrap();

    let mv = analyze(&[t1.view(), t2.view()], 1.0).unwrap();
    assert!((mv.reserve_correlation_matrix[1] - 1.0).abs() < 1e-10);
    assert!(mv.diversification_benefit.abs() < 1e-6);
    assert!((mv.total_standard_error - mv.undiversified_se).abs() < 1e-6);
}

#[test]
fn negatively_correlated_triangles_yield_positive_diversification() {
    let t1 = Triangle::try_from_upper_rows(&[
        &[100.0, 170.0, 210.0, 220.0, 225.0],
        &[100.0, 150.0, 195.0, 205.0],
        &[100.0, 175.0, 215.0],
        &[100.0, 145.0],
        &[100.0],
    ])
    .unwrap();
    let t2 = Triangle::try_from_upper_rows(&[
        &[100.0, 150.0, 195.0, 205.0, 210.0],
        &[100.0, 170.0, 210.0, 220.0],
        &[100.0, 145.0, 190.0],
        &[100.0, 175.0],
        &[100.0],
    ])
    .unwrap();

    let mv = analyze(&[t1.view(), t2.view()], 1.0).unwrap();
    assert!(mv.reserve_correlation_matrix[1] < 0.0);
    assert!(mv.diversification_benefit > 0.0);
    assert!(mv.total_standard_error < mv.undiversified_se);
}

#[test]
fn missing_braun_link_covariance_is_extrapolated_not_zeroed() {
    // Line B's origin 1 is a zero row, so link 2 has a single origin positive
    // in both lines although n_2 = 2. That covariance is now extrapolated by the
    // same sign-preserving min-rule as the last link instead of being set to 0.
    let a = Triangle::try_from_upper_rows(&[
        &[100.0, 160.0, 195.0, 210.0, 215.0],
        &[120.0, 195.0, 240.0, 255.0],
        &[135.0, 215.0, 262.0],
        &[150.0, 245.0],
        &[165.0],
    ])
    .unwrap();
    let b = Triangle::try_from_upper_rows(&[
        &[80.0, 120.0, 150.0, 158.0, 160.0],
        &[0.0, 0.0, 0.0, 0.0],
        &[90.0, 150.0, 170.0],
        &[100.0, 155.0],
        &[110.0],
    ])
    .unwrap();
    let r = analyze_with_policy(
        &[a.view(), b.view()],
        1.0,
        MonotonicityPolicy::AllowNegativeIncrements,
    )
    .unwrap();
    let cov = |k: usize| r.link_covariances[k][1];
    let bound = |k: usize| (r.marginal_mack[0].sigma_sq[k] * r.marginal_mack[1].sigma_sq[k]).sqrt();
    let (c1, c0) = (cov(1), cov(0));
    assert!(c1 != 0.0 && c0 != 0.0);
    let mag = (c1 * c1 / c0.abs()).min(c1.abs()).min(c0.abs());
    let expect2 = (c1.signum() * mag).clamp(-bound(2), bound(2));
    assert!(cov(2) != 0.0);
    assert!((cov(2) - expect2).abs() < 1e-12, "{} vs {expect2}", cov(2));
    for k in 0..4 {
        assert!(cov(k).abs() <= bound(k) * (1.0 + 1e-12), "k={k}");
    }
    assert!(r.total_standard_error.is_finite());
}
