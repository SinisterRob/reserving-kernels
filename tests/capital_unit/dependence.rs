use reserving_kernels::capital::dependence::*;
#[allow(unused_imports)]
use reserving_kernels::prelude::*;
use reserving_kernels::types::Triangle;

struct TestRng(u64);

impl TestRng {
    fn from_seed(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    fn next_standard_normal(&mut self) -> f64 {
        let u1 = self.next_uniform();
        let u2 = self.next_uniform();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
}

#[test]
fn iman_conover_preserves_marginals_and_induces_target_rank_correlation() {
    let mut rng = TestRng::from_seed(42069);
    let n = 4_000usize;
    // Skewed lognormal marginals (heterogeneous severities).
    let x: Vec<f64> = (0..n)
        .map(|_| (10.0 + 0.8 * rng.next_standard_normal()).exp())
        .collect();
    let y: Vec<f64> = (0..n)
        .map(|_| (11.0 + 1.1 * rng.next_standard_normal()).exp())
        .collect();
    let z: Vec<f64> = (0..n)
        .map(|_| (9.5 + 0.5 * rng.next_standard_normal()).exp())
        .collect();

    #[rustfmt::skip]
    let target = [
        1.0,  0.65, -0.30,
        0.65, 1.0,   0.20,
       -0.30, 0.20,  1.0,
    ];

    let res = iman_conover(
        &[&x, &y, &z],
        &target,
        CorrelationType::SpearmanTarget,
        12345,
    )
    .expect("iman_conover");

    // Exact multiset preservation of every empirical marginal.
    for (orig, reord) in [&x, &y, &z].iter().zip(res.reordered_columns.iter()) {
        let mut a = (*orig).clone();
        let mut b = reord.clone();
        a.sort_by(f64::total_cmp);
        b.sort_by(f64::total_cmp);
        assert_eq!(a, b);
    }

    // Permutation coherence check: reordered[col][r] == orig[col][perm[col][r]].
    for (col, orig) in [&x, &y, &z].iter().enumerate() {
        for r in 0..n {
            assert_eq!(
                res.reordered_columns[col][r],
                orig[res.permutations[col][r]]
            );
        }
    }

    // Achieved Spearman rank correlations match target within tight finite-sample tolerance.
    assert!(
        (res.achieved_spearman[1] - 0.65).abs() < 0.025,
        "rho_01={}",
        res.achieved_spearman[1]
    );
    assert!(
        (res.achieved_spearman[2] - (-0.30)).abs() < 0.025,
        "rho_02={}",
        res.achieved_spearman[2]
    );
    assert!(
        (res.achieved_spearman[5] - 0.20).abs() < 0.025,
        "rho_12={}",
        res.achieved_spearman[5]
    );
}

#[test]
fn iman_conover_rejects_non_positive_definite_matrix() {
    let a = [1.0, 2.0, 3.0, 4.0, 5.0];
    let b = [2.0, 3.0, 4.0, 5.0, 6.0];
    let c = [3.0, 4.0, 5.0, 6.0, 7.0];
    #[rustfmt::skip]
    let bad = [
        1.0,  0.9,  0.9,
        0.9,  1.0, -0.9,
        0.9, -0.9,  1.0,
    ];
    assert!(matches!(
        iman_conover(&[&a, &b, &c], &bad, CorrelationType::LatentGaussian, 1),
        Err(ReservingError::InvalidParameter(_))
    ));
}

#[test]
fn iman_conover_higham_repair_with_zero_eigenvalue_floor_still_samples() {
    use reserving_kernels::capital::correlation::{CorrelationRepair, HighamOptions};
    let a: Vec<f64> = (0..40).map(f64::from).collect();
    let b: Vec<f64> = (0..40).map(|i| f64::from((i * 7) % 40)).collect();
    let c: Vec<f64> = (0..40).map(|i| f64::from((i * 13) % 40)).collect();
    #[rustfmt::skip]
    let bad = [
        1.0,  0.9,  0.9,
        0.9,  1.0, -0.9,
        0.9, -0.9,  1.0,
    ];
    for delta in [0.0, 1e-8] {
        let opts = HighamOptions {
            min_eigenvalue: delta,
            ..HighamOptions::default()
        };
        let res = iman_conover_with_repair(
            &[&a, &b, &c],
            &bad,
            CorrelationType::LatentGaussian,
            7,
            CorrelationRepair::Higham(opts),
        )
        .unwrap_or_else(|e| panic!("δ = {delta}: repair opted in but sampling failed: {e:?}"));
        assert!(res.repair_frobenius_distance.is_some_and(|d| d > 0.0));
    }
    assert!(
        iman_conover_with_repair(
            &[&a, &b, &c],
            &bad,
            CorrelationType::LatentGaussian,
            7,
            CorrelationRepair::Reject,
        )
        .is_err()
    );
}

#[test]
fn iman_conover_reports_pearson_correlations_at_extreme_monetary_scales() {
    let base = [-2.0, -1.0, 0.0, 1.0, 2.0];
    let large = base.map(|v| v * 8e307);
    let small = base.map(|v| v * 1e-200);
    let result = ImanConover::new(&[&large, &small])
        .equicorrelated(0.5)
        .run()
        .unwrap();
    let reference = ImanConover::new(&[&base, &base])
        .equicorrelated(0.5)
        .run()
        .unwrap();
    assert_eq!(result.permutations, reference.permutations);
    assert!((result.achieved_pearson_at(0, 1) - reference.achieved_pearson_at(0, 1)).abs() < 1e-14);
    assert!((pearson_correlation(&large, &small) - 1.0).abs() < 1e-14);
}

#[test]
fn iman_conover_json_preserves_undefined_correlation_for_a_constant_line() {
    let result = ImanConover::new(&[&[1.0, 2.0, 3.0, 4.0], &[7.0; 4]])
        .equicorrelated(0.25)
        .run()
        .unwrap();
    let json = serde_json::to_value(&result).unwrap();
    assert!(json["achieved_pearson"][1].is_null());
    assert!(json["achieved_spearman"][1].is_null());
    let restored: ImanConoverResult = serde_json::from_value(json).unwrap();
    assert!(restored.achieved_pearson_at(0, 1).is_nan());
    assert!(restored.achieved_spearman_at(0, 1).is_nan());
    assert_eq!(restored.permutations, result.permutations);
    assert_eq!(restored.reordered_columns, result.reordered_columns);
}

#[test]
fn synchronized_bootstrap_preserves_positive_dependence_on_comonotonic_lines() {
    const NAN: f64 = f64::NAN;
    #[rustfmt::skip]
    let t1 = Triangle::try_new(5, 5, vec![
        1000.0, 1520.0, 1730.0, 1820.0, 1860.0,
        1150.0, 1690.0, 1980.0, 2060.0,    NAN,
        1320.0, 2090.0, 2320.0,    NAN,    NAN,
        1480.0, 2110.0,    NAN,    NAN,    NAN,
        1650.0,    NAN,    NAN,    NAN,    NAN,
    ]).unwrap();
    // Identically scaled line -> identical residual signs -> strong positive parameter correlation.
    let t2 = Triangle::try_new(
        5,
        5,
        t1.data()
            .iter()
            .map(|v| if v.is_finite() { v * 2.0 } else { NAN })
            .collect(),
    )
    .unwrap();
    let opts = OdpBootstrapOptions::shapland(400, 42069);
    let sync = synchronized_odp_bootstrap(&[t1.view(), t2.view()], &[1.0, 1.0], opts)
        .expect("synchronized bootstrap");
    let json = serde_json::to_value(&sync).unwrap();
    assert!(json["line_fits"][0]["observed_incremental"][9].is_null());
    let restored: SynchronizedBootstrapResult = serde_json::from_value(json).unwrap();
    assert!(restored.line_fits[0].observed_incremental[9].is_nan());
    assert_eq!(restored.aggregate_totals, sync.aggregate_totals);

    assert!(
        sync.achieved_spearman[1] > 0.30,
        "spearman={}",
        sync.achieved_spearman[1]
    );
    assert!(sync.std_dev_diversification_benefit >= 0.0);
    assert_eq!(sync.achieved_spearman_at(0, 1), sync.achieved_spearman[1]);
    assert!(sync.achieved_spearman_at(2, 0).is_nan());
    assert!(sync.achieved_pearson_at(0, usize::MAX).is_nan());

    for iterations in [0, SYNCHRONIZED_MAX_ITERATIONS + 1, usize::MAX] {
        let opts = OdpBootstrapOptions::shapland(iterations, 1);
        let r = std::panic::catch_unwind(|| {
            synchronized_odp_bootstrap(&[t1.view(), t2.view()], &[1.0, 1.0], opts)
        });
        assert!(
            matches!(r, Ok(Err(ReservingError::InvalidIterations))),
            "iterations = {iterations}"
        );
    }
}

#[test]
fn synchronized_parameter_draws_preserve_scale_covariance_and_tail_allocations() {
    use reserving_kernels::capital::capital_allocation::euler_tvar_allocation;
    use reserving_kernels::stochastic::bootstrap_odp::ProcessDistribution;

    let base = reserving_kernels::datasets::genins();
    let scaled = Triangle::try_new(10, 10, base.data().iter().map(|x| x * 4.0).collect()).unwrap();
    for seed in [17, 5041, 42069] {
        // With shared coordinates and no process draws the second line must
        // be four times the first for every trial, including the tail.
        let options = OdpBootstrapOptions::shapland(1024, seed)
            .with_process_distribution(ProcessDistribution::None);
        let result =
            synchronized_odp_bootstrap(&[base.view(), scaled.view()], &[1.05, 1.05], options)
                .unwrap();
        assert_eq!(result.failed_iterations, 0);
        let a = &result.line_totals[0];
        let b = &result.line_totals[1];
        let n = a.len() as f64;
        let mean = a.iter().sum::<f64>() / n;
        let mut variance = 0.0;
        let mut covariance = 0.0;
        for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
            assert!((y - 4.0 * x).abs() < 1e-6);
            assert_eq!(result.aggregate_totals[i], x + y);
            variance += (x - mean).powi(2);
            covariance += (x - mean) * (y - 4.0 * mean);
        }
        assert!((covariance / variance - 4.0).abs() < 1e-12);
        let aggregate_variance = (17.0 * variance + 2.0 * covariance) / (n - 1.0);
        assert!(
            (result.aggregate_summary.std_dev.powi(2) / aggregate_variance - 1.0).abs() < 1e-12
        );

        // Independently average the worst 5.12 observations at 99.5%.
        let mut worst = a.clone();
        worst.sort_unstable_by(|x, y| y.total_cmp(x));
        let tail = (worst[..5].iter().sum::<f64>() + 0.12 * worst[5]) / 5.12;
        let allocation = euler_tvar_allocation(&[a, b], 0.995).unwrap();
        assert!((allocation.portfolio_risk_measure / tail - 5.0).abs() < 1e-12);
        assert!((allocation.allocated_total[0] / tail - 1.0).abs() < 1e-12);
        assert!((allocation.allocated_total[1] / tail - 4.0).abs() < 1e-12);
        assert!(
            (allocation.allocated_capital.iter().sum::<f64>() / (tail - mean) - 5.0).abs() < 1e-12
        );
    }
}

#[test]
fn synchronized_bootstrap_applies_joint_failure_limit() {
    let volatile = Triangle::try_from_upper_rows(&[
        &[10.0, 40.0, 50.0, 51.0, 100.0],
        &[18.0, 20.0, 90.0, 103.0],
        &[3.0, 180.0, 181.0],
        &[110.0, 112.0],
        &[8.0],
    ])
    .unwrap();
    let options = OdpBootstrapOptions::england_verrall(2000, 42);
    let views = [volatile.view(), volatile.view()];
    let tails = [1.0, 1.0];
    let permissive = OdpNumerics {
        max_failed_fraction: 1.0,
        ..OdpNumerics::default()
    };
    let partial =
        synchronized_odp_bootstrap_with_numerics(&views, &tails, options, permissive).unwrap();
    assert!(partial.failed_iterations > 20);
    assert_eq!(
        partial.aggregate_totals.len() + partial.failed_iterations,
        options.iterations
    );
    assert!(
        partial
            .line_totals
            .iter()
            .all(|line| line.len() == partial.aggregate_totals.len())
    );
    assert!(matches!(
        synchronized_odp_bootstrap(&views, &tails, options),
        Err(ReservingError::BootstrapFailureRateExceeded {
            failed,
            attempted: 2000,
            max_failed_fraction,
            ..
        }) if failed > 20 && (max_failed_fraction - 0.01).abs() < 1e-12
    ));
    let raa = reserving_kernels::datasets::raa();
    let strict = OdpNumerics {
        max_failed_fraction: 0.0,
        exclude_zero_residuals: true,
        ..OdpNumerics::default()
    };
    let aligned = SynchronizedBootstrap::new(&[&raa, &raa])
        .iterations(100)
        .numerics(strict)
        .run()
        .unwrap();
    assert_eq!(aligned.failed_iterations, 0);
    assert_eq!(aligned.aggregate_totals.len(), 100);
}

#[test]
fn stressed_nonproportional_tail_contributions_match_empirical_rank_intervals() {
    let a = reserving_kernels::datasets::genins();
    // Different origin mix and tail. Keep the same observed coordinates.
    let mut b = a.data().to_vec();
    for (i, row) in b.as_chunks_mut::<10>().0.iter_mut().enumerate() {
        for value in row {
            *value *= 0.55 + 0.08 * i as f64;
        }
    }
    let b = Triangle::try_new(10, 10, b).unwrap();
    let sync = synchronized_odp_bootstrap(
        &[a.view(), b.view()],
        &[1., 1.03],
        OdpBootstrapOptions::shapland(512, 1729),
    )
    .unwrap();
    let columns = [&sync.line_totals[0][..], &sync.line_totals[1][..]];
    let check = |x: &[f64], y: &[f64], portfolio: &[f64], alpha: f64| {
        let n = portfolio.len() as f64;
        let mass = (1. - alpha) * n;
        let mut expected = [0.; 2];
        let weights = tvar_scenario_weights(portfolio, alpha).unwrap();
        for (r, &total) in portfolio.iter().enumerate() {
            assert_eq!(total, x[r] + y[r]);
            // Integrate each equal-loss rank interval over the upper tail.
            // This uses only pairwise comparisons, independent of sorting.
            let above = portfolio.iter().filter(|&&v| v > total).count() as f64;
            let tied = portfolio.iter().filter(|&&v| v == total).count() as f64;
            let weight = (mass - above).clamp(0., tied) / (mass * tied);
            assert!((weights[r] - weight).abs() < 1e-12);
            expected[0] += weight * x[r];
            expected[1] += weight * y[r];
        }
        let result = euler_tvar_allocation(&[x, y], alpha).unwrap();
        for (k, line) in [x, y].iter().enumerate() {
            let mean = line.iter().sum::<f64>() / n;
            assert!((result.allocated_total[k] - expected[k]).abs() < 1e-6);
            assert!((result.allocated_capital[k] - (expected[k] - mean)).abs() < 1e-6);
        }
        assert!((result.portfolio_risk_measure - expected.iter().sum::<f64>()).abs() < 1e-6);
    };
    check(columns[0], columns[1], &sync.aggregate_totals, 0.995);
    // Rounding creates ties between distinct trial compositions.
    for rho in [-0.75, 0., 0.95] {
        let stress = iman_conover(
            &columns,
            &[1., rho, rho, 1.],
            CorrelationType::LatentGaussian,
            143,
        )
        .unwrap();
        let rounded = |k: usize| {
            stress.reordered_columns[k]
                .iter()
                .map(|v| (v / 1e6).round())
                .collect::<Vec<_>>()
        };
        let (x, y) = (rounded(0), rounded(1));
        let totals = x.iter().zip(&y).map(|(a, b)| a + b).collect::<Vec<_>>();
        let cutoff = totals
            .iter()
            .enumerate()
            .filter(|&(i, t)| {
                totals
                    .iter()
                    .enumerate()
                    .any(|(j, u)| t == u && x[i] != x[j])
            })
            .map(|(_, t)| *t)
            .max_by(f64::total_cmp)
            .unwrap();
        let above = totals.iter().filter(|&&t| t > cutoff).count();
        let alpha = 1. - (above as f64 + 0.5) / totals.len() as f64;
        check(&x, &y, &totals, alpha);
        check(&x, &y, &totals, 0.995);
    }
}

#[test]
fn one_year_reserve_and_premium_risk_share_scenario_ranks() {
    // Reserve losses are adverse development. Premium losses are a separate
    // synthetic year's claims less fixed earned premium. Both can be negative.
    let cdr = reserving_kernels::datasets::genins()
        .bootstrap_odp()
        .iterations(512)
        .seed(1729)
        .shapland()
        .run_cdr()
        .unwrap();
    let reserve: Vec<_> = cdr
        .simulated_total_cdr
        .iter()
        .map(|v| (-v / 100_000.).round())
        .collect();
    let premium: Vec<_> = (0..reserve.len())
        .map(|i| {
            let claims = [48., 66., 76., 81., 102., 130., 185.][i % 7];
            claims - 90.
        })
        .collect();
    for rho in [-0.7, 0., 0.8] {
        let reordered = iman_conover(
            &[&reserve, &premium],
            &[1., rho, rho, 1.],
            CorrelationType::LatentGaussian,
            89,
        )
        .unwrap();
        let lines = [
            &reordered.reordered_columns[0][..],
            &reordered.reordered_columns[1][..],
        ];
        let totals: Vec<_> = lines[0].iter().zip(lines[1]).map(|(a, b)| a + b).collect();
        let n = totals.len() as f64;
        for (lo, hi) in [(0.995, 1.), (0.923, 0.986)] {
            // Integrate a fractional quantile band over each tie group by
            // counting ranks, independently of the library's ordering code.
            let mut expected = [0.; 2];
            for (i, &loss) in totals.iter().enumerate() {
                let left = totals.iter().filter(|&&v| v < loss).count() as f64;
                let tied = totals.iter().filter(|&&v| v == loss).count() as f64;
                let overlap = ((left + tied).min(hi * n) - left.max(lo * n)).max(0.);
                for k in 0..2 {
                    expected[k] += lines[k][i] * overlap / (tied * n * (hi - lo));
                }
            }
            let result = if hi == 1. {
                euler_tvar_allocation(&lines, lo)
            } else {
                euler_rvar_allocation(&lines, lo, hi)
            }
            .unwrap();
            for k in 0..2 {
                let mean = lines[k].iter().sum::<f64>() / n;
                assert!((result.allocated_total[k] - expected[k]).abs() < 1e-9);
                assert!((result.allocated_capital[k] + mean - expected[k]).abs() < 1e-9);
            }
            let aggregate = expected.iter().sum::<f64>();
            assert!((result.portfolio_risk_measure - aggregate).abs() < 1e-9);
            assert!((rvar(&totals, lo, hi).unwrap() - aggregate).abs() < 1e-9);
        }
    }
}
