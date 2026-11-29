use reserving_kernels::datasets::genins;
#[allow(unused_imports)]
use reserving_kernels::prelude::*;
use reserving_kernels::stochastic::bootstrap_odp::fit_odp;
use reserving_kernels::subannual::grid::asymmetric_age_grid;

#[test]
fn asymmetric_odp_matches_square_fit_odp_on_genins() {
    let tri = genins();
    let n = tri.n();
    let grid = asymmetric_age_grid(n, n, 12.0, 12.0, 12.0, None).unwrap();
    let sq = fit_odp(&tri.view(), 1.0, MonotonicityPolicy::Strict).unwrap();
    let asym = fit_asymmetric_odp(tri.data(), &grid, 1.0, MonotonicityPolicy::Strict).unwrap();

    assert_eq!(sq.n_observed, asym.n_observed);
    assert_eq!(sq.rank, asym.n_params);
    assert_eq!(sq.degrees_of_freedom, asym.degrees_of_freedom);
    assert!((sq.dispersion - asym.phi).abs() < 1e-8);
    assert!((sq.total_reserve - asym.total_reserve).abs() < 1e-6);
    assert!((asym.leverage_sum - asym.n_params as f64).abs() < 1e-8);
}

#[test]
fn asymmetric_odp_bootstrap_runs_on_annual_by_semiannual_with_stub() {
    // 5 annual origins × 10 semiannual devs, valued at 6m stub -> counts = [9, 7, 5, 3, 1].
    let grid = asymmetric_age_grid(5, 10, 12.0, 6.0, 6.0, Some(6.0)).unwrap();
    assert_eq!(grid.observed_counts, vec![9, 7, 5, 3, 1]);

    let true_ldfs = [1.55, 1.32, 1.18, 1.11, 1.07, 1.04, 1.025, 1.015, 1.01];
    let mut cum = vec![f64::NAN; 5 * 10];
    for i in 0..5 {
        let mut val = 500.0 + (i as f64) * 60.0;
        for j in 0..grid.observed_counts[i] {
            if j > 0 {
                // Add deterministic small noise so phi > 0.
                let jitter = 1.0 + 0.015 * (((i * 7 + j * 13) % 5) as f64 - 2.0);
                val *= (true_ldfs[j - 1] * jitter).max(1.001);
            }
            cum[i * 10 + j] = val;
        }
    }

    let opts = OdpBootstrapOptions::shapland(250, 42069);
    let boot = asymmetric_odp_bootstrap(&cum, &grid, 1.0, opts).unwrap();
    assert!((boot.fit.leverage_sum - boot.fit.n_params as f64).abs() < 1e-8);
    assert_eq!(boot.simulated_totals.len() + boot.failed_iterations, 250);
    assert!(boot.summary.mean > 0.0);
    assert!(boot.summary.std_dev > 0.0);
}
