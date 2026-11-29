use reserving_kernels::Triangle;
use reserving_kernels::deterministic::credibility_cl::*;
#[allow(unused_imports)]
use reserving_kernels::prelude::*;
use reserving_kernels::stochastic::mack;

#[test]
fn limits_recover_mack_and_pure_prior() {
    let tri = Triangle::try_from_upper_rows(&[
        &[100.0, 165.0, 200.0, 212.0, 218.0],
        &[120.0, 190.0, 238.0, 250.0],
        &[135.0, 222.0, 268.0],
        &[150.0, 240.0],
        &[160.0],
    ])
    .unwrap();

    let base = mack::analyze(&tri.view(), 1.0).unwrap();

    // Limit 1: tau_sq = +inf => alpha = 1 => exact Mack (1993).
    let prior_inf = CredibilityClPrior {
        prior_ldf: vec![1.50, 1.20, 1.05, 1.02],
        tau_sq: vec![f64::INFINITY; 4],
        sigma_sq_override: None,
        tail: 1.0,
        policy: MonotonicityPolicy::Strict,
    };
    let res_inf = analyze(&tri.view(), &prior_inf).unwrap();
    assert!((res_inf.total_reserve - base.total_reserve).abs() < 1e-10);
    assert!((res_inf.total_standard_error - base.total_standard_error).abs() < 1e-10);

    // Limit 2: tau_sq = 0 => alpha = 0 => pure prior LDF, zero parameter variance.
    let prior_zero = CredibilityClPrior {
        prior_ldf: vec![1.50, 1.20, 1.05, 1.02],
        tau_sq: vec![0.0; 4],
        sigma_sq_override: None,
        tail: 1.0,
        policy: MonotonicityPolicy::Strict,
    };
    let res_zero = analyze(&tri.view(), &prior_zero).unwrap();
    for k in 0..4 {
        assert_eq!(res_zero.credibility_weight[k], 0.0);
        assert!((res_zero.credibility_ldf[k] - prior_zero.prior_ldf[k]).abs() < 1e-12);
    }
    for i in 0..5 {
        assert_eq!(res_zero.parameter_variance[i], 0.0);
    }

    // Intermediate tau_sq shrinks LDFs strictly between prior and empirical,
    // with lower total MSEP than Mack when prior is aligned.
    let prior_mid = CredibilityClPrior {
        prior_ldf: base.ldf.clone(),
        tau_sq: vec![0.01; 4],
        sigma_sq_override: None,
        tail: 1.0,
        policy: MonotonicityPolicy::Strict,
    };
    let res_mid = analyze(&tri.view(), &prior_mid).unwrap();
    assert!(res_mid.total_standard_error < base.total_standard_error);
}

#[test]
fn collective_empirical_bayes_estimates_valid_parameters() {
    let t1 = Triangle::try_from_upper_rows(&[
        &[100.0, 160.0, 195.0, 205.0],
        &[110.0, 178.0, 216.0],
        &[120.0, 192.0],
        &[130.0],
    ])
    .unwrap();
    let t2 = Triangle::try_from_upper_rows(&[
        &[150.0, 255.0, 315.0, 335.0],
        &[160.0, 270.0, 334.0],
        &[170.0, 289.0],
        &[180.0],
    ])
    .unwrap();

    let params =
        estimate_collective_parameters(&[t1.view(), t2.view()], MonotonicityPolicy::Strict)
            .unwrap();
    assert_eq!(params.prior_ldf.len(), 3);
    assert!(params.tau_sq[0] > 0.0);
}
