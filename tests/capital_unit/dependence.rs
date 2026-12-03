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
