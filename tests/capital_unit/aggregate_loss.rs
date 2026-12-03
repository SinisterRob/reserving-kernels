use reserving_kernels::capital::aggregate_loss::*;
#[allow(unused_imports)]
use reserving_kernels::prelude::*;

#[test]
fn panjer_and_tilted_fft_agree_to_high_precision_and_match_exact_moments() {
    // Klugman, Panjer & Willmot style discrete severity on {0, 1, 2, 3}.
    let sev = [0.0, 0.5, 0.3, 0.2];
    let step = 100.0;
    let n_grid = 256usize;

    for freq in [
        FrequencyDistribution::Poisson { lambda: 3.5 },
        FrequencyDistribution::NegativeBinomial { r: 2.5, beta: 1.4 },
        FrequencyDistribution::Binomial { m: 10, q: 0.35 },
    ] {
        let panjer = panjer_recursion(freq, &sev, step, n_grid).expect("panjer");
        let fft = fft_aggregate_loss(freq, &sev, step, n_grid, None).expect("fft");

        assert!((panjer.total_mass - 1.0).abs() < 1e-10);
        assert!(
            (panjer.mean - panjer.exact_theoretical_mean).abs() / panjer.exact_theoretical_mean
                < 1e-10
        );
        assert!(
            (panjer.variance - panjer.exact_theoretical_variance).abs()
                / panjer.exact_theoretical_variance
                < 1e-9
        );

        // L_inf agreement between Panjer recursion and tilted FFT.
        let max_diff = panjer
            .pmf
            .iter()
            .zip(fft.pmf.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_diff < 1e-10, "freq={freq:?} max_diff={max_diff}");
    }
}

#[test]
fn mean_preserving_discretization_matches_exact_lev() {
    let dist = SeverityDistribution::Lognormal {
        mu: 9.0,
        sigma: 0.8,
    };
    let step = 1_000.0;
    let max_idx = 200usize;
    let pmf = discretize_mean_preserving(&dist, step, max_idx).unwrap();
    let disc_mean: f64 = pmf
        .iter()
        .enumerate()
        .map(|(k, &p)| k as f64 * step * p)
        .sum();
    let exact_lev = dist.limited_expected_value(max_idx as f64 * step).unwrap();
    assert!((disc_mean - exact_lev).abs() / exact_lev < 1e-12);
}

#[test]
fn stop_loss_premium_rejects_heavily_truncated_grids_and_matches_full_grids() {
    let sev = [0.0, 0.5, 0.3, 0.2];
    let freq = FrequencyDistribution::Poisson { lambda: 3.5 };
    let full = panjer_recursion(freq, &sev, 1.0, 256).expect("full grid");
    // Exact identity on a complete grid: E[(S - 0)_+] = E[S] = lambda * E[X].
    let mean = 3.5 * (0.5 + 0.6 + 0.6);
    assert!((full.stop_loss_premium(0.0).unwrap() - mean).abs() < 1e-9);
    let at_mean = full.stop_loss_premium(mean).unwrap();
    assert!(at_mean > 0.0 && at_mean < mean);

    // A grid truncated near the mean loses most of the upper tail: the
    // premium at a high retention must be refused rather than reported low.
    let truncated = panjer_recursion(freq, &sev, 1.0, 8).expect("truncated grid");
    assert!(truncated.missing_mass() > 0.01);
    assert!(truncated.stop_loss_premium(6.0).is_err());
    // With an explicit permissive budget the result is a lower bound.
    let lower = truncated
        .stop_loss_premium_with_tolerance(6.0, f64::MAX)
        .unwrap();
    assert!(lower <= full.stop_loss_premium(6.0).unwrap() + 1e-12);
}
