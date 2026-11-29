#[allow(unused_imports)]
use reserving_kernels::prelude::*;
use reserving_kernels::stochastic::clark_mle::*;
use reserving_kernels::types::Triangle;

const NAN: f64 = f64::NAN;

#[test]
fn clark_ldf_recovers_exact_synthetic_loglogistic_and_weibull_curves() {
    for curve in [GrowthCurve::Loglogistic, GrowthCurve::Weibull] {
        let n = 8usize;
        let ages: Vec<f64> = (0..n).map(|j| j as f64 + 0.5).collect();
        let omega_true = 1.65;
        let theta_true = 2.40;
        let ultimates_true: Vec<f64> = (0..n).map(|i| 1000.0 + 120.0 * i as f64).collect();

        let mut data = vec![NAN; n * n];
        for i in 0..n {
            for j in 0..(n - i) {
                data[i * n + j] = ultimates_true[i] * curve.eval(ages[j], omega_true, theta_true);
            }
        }
        let tri = Triangle::try_new(n, n, data).unwrap();
        let res = fit_clark_ldf(&tri.view(), &ClarkOptions::new(curve)).expect("clark");

        assert!((res.omega - omega_true).abs() < 1e-5, "omega={}", res.omega);
        assert!((res.theta - theta_true).abs() < 1e-5, "theta={}", res.theta);
        assert!(res.sigma_sq < 1e-16, "sigma_sq={}", res.sigma_sq);
        for i in 0..n {
            assert!(
                (res.ultimates[i] - ultimates_true[i]).abs() < 1e-4,
                "origin {i}: {} vs {}",
                res.ultimates[i],
                ultimates_true[i]
            );
        }
    }
}

#[test]
fn clark_cape_cod_recovers_exact_elr_and_curve() {
    let n = 7usize;
    let ages: Vec<f64> = (0..n).map(|j| j as f64 + 0.5).collect();
    let omega_true = 1.4;
    let theta_true = 2.1;
    let elr_true = 0.68;
    let premium: Vec<f64> = (0..n).map(|i| 5000.0 + 300.0 * i as f64).collect();

    let mut data = vec![NAN; n * n];
    for i in 0..n {
        for j in 0..(n - i) {
            data[i * n + j] =
                premium[i] * elr_true * GrowthCurve::Weibull.eval(ages[j], omega_true, theta_true);
        }
    }
    let tri = Triangle::try_new(n, n, data).unwrap();
    let res = fit_clark_cape_cod(
        &tri.view(),
        &premium,
        &ClarkOptions::new(GrowthCurve::Weibull),
    )
    .expect("clark cc");

    assert!((res.elr.unwrap() - elr_true).abs() < 1e-6);
    assert!((res.omega - omega_true).abs() < 1e-5);
    assert!((res.theta - theta_true).abs() < 1e-5);
}
