use reserving_kernels::capital::reserve_distribution::*;
#[allow(unused_imports)]
use reserving_kernels::prelude::*;

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-12 * (1.0 + b.abs())
}

#[test]
fn computes_moments_and_quantiles() {
    let values = [10.0, 20.0, 30.0, 40.0, 50.0];
    let summary = summarize(&values).expect("summary");

    assert!(close(summary.mean, 30.0));
    assert!(close(summary.variance, 250.0));
    assert!(close(summary.std_dev, 250.0_f64.sqrt()));
    assert!(close(summary.p50, 30.0));
    assert!(close(summary.p95, 50.0));
}

#[test]
fn computes_tvar_and_probability_exceeding() {
    let values = [10.0, 20.0, 30.0, 40.0, 50.0];

    assert!(close(tvar(&values, 0.8).expect("tvar"), 45.0));
    assert!(close(
        probability_exceeding(&values, 25.0).expect("probability"),
        3.0 / 5.0
    ));
}

#[test]
fn cas_monograph_15_coherent_tvar_is_subadditive_on_discrete_example() {
    // CAS Monograph 15 §3.2 discrete example (20 equiprobable slots representing
    // probs 0.90, 0.05, 0.05): Unit 1 = (0x18, 0, 10), Unit 2 = (0x18, 10, 0),
    // Total = (0x18, 10, 10).
    let mut u1 = vec![0.0; 20];
    u1[19] = 10.0;
    let mut u2 = vec![0.0; 20];
    u2[18] = 10.0;
    let tot: Vec<f64> = u1.iter().zip(u2.iter()).map(|(a, b)| a + b).collect();

    // At p = 0.90: VaR fails subadditivity (0 + 0 < 10), while coherent TVaR
    // satisfies subadditivity (5 + 5 = 10 == TVaR(total)).
    assert!(close(tvar_coherent(&u1, 0.90).unwrap(), 5.0));
    assert!(close(tvar_coherent(&u2, 0.90).unwrap(), 5.0));
    assert!(close(tvar_coherent(&tot, 0.90).unwrap(), 10.0));

    // Coherent TVaR matches RVaR(p, 1.0) identically.
    let sample = [10.0, 20.0, 30.0, 40.0, 50.0];
    assert!(close(
        tvar_coherent(&sample, 0.75).unwrap(),
        rvar(&sample, 0.75, 1.0).unwrap()
    ));
    assert!(close(tvar_coherent(&sample, 0.0).unwrap(), 30.0));
    assert!(close(tvar_coherent(&sample, 1.0).unwrap(), 50.0));
}

#[test]
fn rejects_invalid_quantile_probability() {
    let values = [1.0, 2.0, 3.0];
    assert_eq!(
        quantile(&values, 1.1),
        Err(ReservingError::InvalidProbability { value: 1.1 })
    );
}

#[test]
fn least_quantile_uses_the_empirical_cdf_boundary_and_distinguishes_neighbors() {
    for (size, rank) in [(10, 3), (100, 7), (20_000, 11_200), (100_000, 56_000)] {
        let values: Vec<f64> = (0..size).map(f64::from).rev().collect();
        let boundary = f64::from(rank) / f64::from(size);
        assert_eq!(
            var_least(&values, boundary.next_down()),
            Ok(f64::from(rank - 1))
        );
        assert_eq!(var_least(&values, boundary), Ok(f64::from(rank - 1)));
        assert_eq!(var_least(&values, boundary.next_up()), Ok(f64::from(rank)));
        assert_eq!(
            var_least_index(values.len(), boundary),
            Ok((rank - 1) as usize)
        );
        assert_eq!(
            var_least_index(values.len(), boundary.next_up()),
            Ok(rank as usize)
        );
    }
    assert_eq!(var_least_index(20_000, 0.0), Ok(0));
    assert_eq!(var_least_index(20_000, 1.0), Ok(19_999));
    assert_eq!(var_least_index(0, 0.5), Err(ReservingError::ShapeMismatch));
}

#[test]
fn empirical_scoring_rules_satisfy_exact_identities() {
    // Point forecast: CRPS reduces to |x - y|.
    let point = [100.0; 10];
    assert!(close(crps_empirical(&point, 115.0).unwrap(), 15.0));
    assert!(close(crps_empirical(&point, 100.0).unwrap(), 0.0));

    // Direct O(N^2) verification on an unsorted sample.
    let draws: [f64; 5] = [14.0, 2.0, 9.0, 20.0, 5.0];
    let y = 11.0_f64;
    let n = draws.len() as f64;
    let term1: f64 = draws.iter().map(|&x| (x - y).abs()).sum::<f64>() / n;
    let mut pair_sum = 0.0;
    for &a in &draws {
        for &b in &draws {
            pair_sum += (a - b).abs();
        }
    }
    let expected_crps = term1 - pair_sum / (2.0 * n * n);
    assert!(close(crps_empirical(&draws, y).unwrap(), expected_crps));

    // PIT: 3 of 5 draws (2, 5, 9) are <= 11.0.
    assert!(close(pit_empirical(&draws, y).unwrap(), 0.6));
    assert!(close(pit_empirical(&draws, 1.0).unwrap(), 0.0));
    assert!(close(pit_empirical(&draws, 25.0).unwrap(), 1.0));

    // Winkler interval score: sorted draws [2, 5, 9, 14, 20], alpha = 0.2 -> [q_0.1=2, q_0.9=20].
    assert!(close(interval_score(&draws, 11.0, 0.2).unwrap(), 18.0));
    assert!(close(
        interval_score(&draws, 25.0, 0.2).unwrap(),
        18.0 + (2.0 / 0.2) * 5.0
    ));
    assert_eq!(
        interval_score(&draws, 11.0, 0.0),
        Err(ReservingError::InvalidProbability { value: 0.0 })
    );
}

#[test]
fn rvar_never_panics_on_adjacent_float_bands_and_returns_an_order_statistic() {
    use reserving_kernels::capital::capital_allocation::euler_rvar_allocation;
    // Regression: when `p_low * n` and `p_high * n` round to the same integer
    // k, `lo_idx = k > hi_idx = k - 1` used to panic inside select_nth.
    let mut panics = 0usize;
    for n in [3usize, 10, 100, 1000, 4096] {
        let values: Vec<f64> = (0..n).map(|i| ((i * 7919) % n) as f64).collect();
        let other: Vec<f64> = values.iter().map(|v| 2.0 * v + 1.0).collect();
        for k in 0..n {
            let p_low = k as f64 / n as f64;
            let p_high = p_low.next_up();
            if p_high > 1.0 {
                continue;
            }
            let r = std::panic::catch_unwind(|| rvar(&values, p_low, p_high));
            let Ok(result) = r else {
                panics += 1;
                continue;
            };
            let v = result.expect("rvar on a valid tiny band");
            // A band inside one probability cell is a single order statistic.
            assert!(
                values.contains(&v),
                "n={n} k={k}: {v} is not a sample value"
            );
            let alloc = std::panic::catch_unwind(|| {
                euler_rvar_allocation(&[&values, &other], p_low, p_high)
            });
            assert!(
                alloc.is_ok(),
                "euler_rvar_allocation panicked at n={n} k={k}"
            );
        }
    }
    assert_eq!(panics, 0);
    // Exact single-cell bands return the cell's order statistic.
    let sample = [10.0, 20.0, 30.0, 40.0, 50.0];
    assert_eq!(rvar(&sample, 0.41, 0.59).unwrap(), 30.0);
    assert!(close(rvar(&sample, 0.2, 0.6).unwrap(), 25.0));
}
