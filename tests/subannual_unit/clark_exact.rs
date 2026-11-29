use reserving_kernels::datasets::genins;
#[allow(unused_imports)]
use reserving_kernels::prelude::*;
use reserving_kernels::stochastic::clark_mle::{
    ClarkCovariance, ClarkOptions, fit_clark_cape_cod, fit_clark_ldf,
};
use reserving_kernels::subannual::clark_exact::*;

#[test]
fn exact_age_reduces_identically_to_square_clark_mle_on_genins() {
    let tri = genins();
    let n = tri.n();
    let mut cell_ages = vec![f64::NAN; n * n];
    let mut counts = Vec::with_capacity(n);
    for i in 0..n {
        counts.push(n - i);
        for j in 0..(n - i) {
            cell_ages[i * n + j] = (j as f64) + 0.5;
        }
    }

    let sq_ldf = fit_clark_ldf(
        &tri.view(),
        &ClarkOptions::loglogistic().with_covariance(ClarkCovariance::Expected),
    )
    .unwrap();
    let ex_ldf = fit_clark_ldf_exact_age(
        tri.data(),
        &cell_ages,
        n,
        n,
        &counts,
        &ClarkExactAgeOptions::default(),
    )
    .unwrap();

    assert!((sq_ldf.omega - ex_ldf.omega).abs() < 1e-4);
    assert!((sq_ldf.theta - ex_ldf.theta).abs() < 1e-4);
    assert!((sq_ldf.total_reserve - ex_ldf.total_reserve).abs() / sq_ldf.total_reserve < 1e-5);
    assert!(
        (sq_ldf.total_se_aggregate - ex_ldf.total_se_aggregate).abs() / sq_ldf.total_se_aggregate
            < 1e-4
    );

    let prem = vec![10_000_000.0; n];
    let sq_cc = fit_clark_cape_cod(
        &tri.view(),
        &prem,
        &ClarkOptions::weibull().with_covariance(ClarkCovariance::Expected),
    )
    .unwrap();
    let mut opts = ClarkExactAgeOptions::default();
    opts.curve = GrowthCurve::Weibull;
    let ex_cc =
        fit_clark_cape_cod_exact_age(tri.data(), &cell_ages, n, n, &counts, &prem, &opts).unwrap();
    assert!((sq_cc.omega - ex_cc.omega).abs() < 1e-4);
    assert!((sq_cc.total_reserve - ex_cc.total_reserve).abs() / sq_cc.total_reserve < 1e-5);
}
