use reserving_kernels::diagnostics::mack_tests::*;
use reserving_kernels::types::Triangle;
use reserving_kernels::{ReservingError, triangle};

#[test]
fn calendar_test_detects_strong_calendar_year_inflation_shock() {
    // Construct an 8x8 triangle with a strong calendar-year inflation shock
    // on the latest two diagonals (every factor on those diagonals is high).
    let n = 8usize;
    let base_ldfs = [2.0, 1.5, 1.25, 1.15, 1.10, 1.05, 1.02];
    let make_triangle = |apply_shock| {
        let mut data = vec![f64::NAN; n * n];
        for i in 0..n {
            let mut c = 1000.0 + 50.0 * i as f64;
            data[i * n] = c;
            for j in 1..(n - i) {
                let cal = i + j;
                let shock = if apply_shock && cal >= n - 2 {
                    1.25
                } else if apply_shock && cal <= 3 {
                    0.90
                } else {
                    1.0
                };
                // Keep ratios distinct within each column without ordering all
                // development columns by origin, which would add calendar clustering.
                let jitter = 1.0 + 0.001 * ((i * (2 * j + 1) + 3 * j) % 17) as f64;
                c *= base_ldfs[j - 1] * shock * jitter;
                data[i * n + j] = c;
            }
        }
        Triangle::try_new(n, n, data).unwrap()
    };
    let control = calendar_year_effect_test(&make_triangle(false).view());
    assert!(control.lower_tail_p_value > 0.05);

    let tri = make_triangle(true);
    let cal_test = calendar_year_effect_test(&tri.view());
    let periods: Vec<_> = (0..n).flat_map(|i| (0..n).map(move |j| i + j)).collect();
    let explicit = tri
        .diagnostics()
        .mack_calendar_year_test_with_periods(&periods)
        .unwrap();
    assert_eq!(cal_test, explicit);
    assert!(cal_test.z_score < -1.96, "z={}", cal_test.z_score);
    assert!(cal_test.lower_tail_p_value < 0.025);
}

#[test]
fn rectangular_mack_tests_use_observed_links_and_explicit_calendar_periods() {
    let tri = Triangle::from_flat(
        3,
        5,
        vec![
            100.0,
            110.0,
            132.0,
            145.0,
            174.0,
            100.0,
            120.0,
            132.0,
            158.0,
            f64::NAN,
            100.0,
            130.0,
            f64::NAN,
            f64::NAN,
            f64::NAN,
        ],
    )
    .unwrap();
    let diagnostics = tri.diagnostics();
    let rank = diagnostics.mack_correlation_test();
    assert_eq!(
        rank.by_link
            .iter()
            .map(|link| (link.link, link.n_pairs))
            .collect::<Vec<_>>(),
        [(0, 2), (1, 2)]
    );
    assert_eq!(diagnostics.mack_calendar_year_test().diagonals, []);
    assert!(diagnostics.try_mack_calendar_year_test().is_err());

    // Origin periods are twice as far apart as the development periods.
    let mut periods = [0, 1, 2, 3, 4, 2, 3, 4, 5, 6, 4, 5, 6, 7, 8];
    let calendar = diagnostics
        .mack_calendar_year_test_with_periods(&periods)
        .unwrap();
    let counts: Vec<_> = calendar
        .diagonals
        .iter()
        .map(|row| (row.calendar_diagonal, row.small_count, row.large_count))
        .collect();
    assert_eq!(
        counts,
        [(1, 1, 0), (2, 0, 1), (3, 1, 0), (4, 1, 0), (5, 0, 2)]
    );
    assert!(
        diagnostics
            .mack_calendar_year_test_with_periods(&periods[..14])
            .is_err()
    );
    periods[1] = 0;
    assert!(
        diagnostics
            .mack_calendar_year_test_with_periods(&periods)
            .is_err()
    );
}

#[test]
fn calendar_test_rejects_two_observed_links_in_the_same_column_and_period() {
    let tri = triangle![[100, 110], [100, 130]].unwrap();
    let periods = [0, 2, 1, 2];
    assert!(matches!(
        tri.diagnostics()
            .mack_calendar_year_test_with_periods(&periods),
        Err(ReservingError::InvalidParameter(
            "Mack calendar-year test requires distinct ending periods within each development column"
        ))
    ));

    // The zero starting balance leaves only one usable link in the period.
    let undefined_link = triangle![[0, 110], [100, 130]].unwrap();
    let result = calendar_year_effect_test_with_periods(&undefined_link.view(), &periods).unwrap();
    assert_eq!(result.diagonals, []);
}

#[test]
fn calendar_test_skips_columns_with_unbalanced_median_ties() {
    let tri = triangle![
        [100, 100, 100, 100, 100],
        [100, 100, 100, 200],
        [100, 100, 200],
        [100, 200],
        [100],
    ]
    .unwrap();
    let result = try_calendar_year_effect_test(&tri.view()).unwrap();

    // The first two link columns each have one Large and no Small. Only
    // the third link column contributes, with one label in each of two periods.
    let counts: Vec<_> = result
        .diagonals
        .iter()
        .map(|row| (row.calendar_diagonal, row.small_count, row.large_count))
        .collect();
    assert_eq!(counts, [(3, 1, 0), (4, 0, 1)]);
    assert_eq!(result.variance_z, 0.0);
    assert!(result.lower_tail_p_value.is_nan());
}

#[test]
fn calendar_test_keeps_balanced_labels_around_tied_median() {
    let tri = triangle![
        [100, 100, 100, 100, 100],
        [100, 200, 200, 200],
        [100, 200, 200],
        [100, 300],
        [100],
    ]
    .unwrap();
    let result = try_calendar_year_effect_test(&tri.view()).unwrap();

    // The ratios [1, 2, 2, 3] retain only the two outside the median tie.
    let counts: Vec<_> = result
        .diagonals
        .iter()
        .map(|row| (row.calendar_diagonal, row.small_count, row.large_count))
        .collect();
    assert_eq!(counts, [(1, 1, 0), (4, 0, 1)]);
}

#[test]
fn calendar_test_splits_distinct_ratios_when_the_midpoint_would_round() {
    let tri =
        Triangle::from_rows(&[&[1.0, 1.0, 1.0][..], &[1.0, 1.0_f64.next_up()], &[1.0]]).unwrap();
    let result = try_calendar_year_effect_test(&tri.view()).unwrap();
    let counts: Vec<_> = result
        .diagonals
        .iter()
        .map(|row| (row.calendar_diagonal, row.small_count, row.large_count))
        .collect();
    assert_eq!(counts, [(1, 1, 0), (2, 0, 1)]);
}

#[test]
fn calendar_test_uses_macks_variance_approximation_for_dependent_diagonals() {
    let tri = triangle![[100, 200, 200, 410], [100, 100, 300], [100, 300], [100]].unwrap();
    let result = try_calendar_year_effect_test(&tri.view()).unwrap();

    // Conditional on the observed median position, the two informative
    // diagonals have equal outcomes. Their individual variances are 1/4,
    // while their sum is 0 or 2 with equal probability and has variance 1.
    assert_eq!(result.statistic_z, 0.0);
    assert!((result.expected_z - 1.0).abs() < 1e-12);
    assert!((result.variance_z - 0.5).abs() < 1e-12);
}

#[test]
fn correlation_test_reranks_matched_origins_and_weights_each_pair() {
    let tri = triangle![
        [100, 100, 300, 300, 450],
        [100, 200, 200, 400],
        [100, 300, 600],
        [100, 150],
        [100],
    ]
    .unwrap();
    let result = adjacent_factor_correlation_test(&tri.view());

    // The matched ranks [1, 2, 3] and [3, 1, 2] give -1/2. The extra
    // ratio 1.5 from the fourth origin must be dropped before ranking.
    assert_eq!(result.by_link.len(), 2);
    assert_eq!(result.by_link[0].n_pairs, 3);
    assert_eq!(result.by_link[0].weight, 2.0);
    assert!((result.by_link[0].spearman_t + 0.5).abs() < 1e-12);

    // The next pair has two origins in reverse rank order, giving -1.
    assert_eq!(result.by_link[1].n_pairs, 2);
    assert_eq!(result.by_link[1].weight, 1.0);
    assert!((result.by_link[1].spearman_t + 1.0).abs() < 1e-12);
    assert!((result.statistic_t + 2.0 / 3.0).abs() < 1e-12);
    assert!((result.null_variance - 1.0 / 3.0).abs() < 1e-12);
}

#[test]
fn correlation_test_computes_exact_null_variance() {
    let n = 6usize;
    let mut data = vec![f64::NAN; n * n];
    for i in 0..n {
        let mut c = 100.0 * (i + 1) as f64;
        data[i * n] = c;
        for j in 1..(n - i) {
            let jitter = 1.0 + 0.02 * ((i * 3 + j) % 5) as f64;
            c *= (1.4 - 0.05 * j as f64) * jitter;
            data[i * n + j] = c;
        }
    }
    let tri = Triangle::try_new(n, n, data).unwrap();
    let res = adjacent_factor_correlation_test(&tri.view());
    // Total weight for n=6: (n-2)(n-3)/2 = 4*3/2 = 6 -> Var(T) = 1/6.
    assert!((res.null_variance - 1.0 / 6.0).abs() < 1e-12);
    assert!(res.two_sided_p_value >= 0.0 && res.two_sided_p_value <= 1.0);
}

/// Published Mack (1994) Appendix G/H results on the RAA triangle (also
/// reproduced by chainladder-python): T = 0.0696 with Var(T) = 1/28 and a
/// 50% band of ±0.1275; Z = 14 with E[Z] = 12.875 and Var(Z) = 3.9785.
#[test]
fn raa_mack_appendix_g_and_h_statistics_match_published_values() {
    let raa = reserving_kernels::datasets::raa();
    let g = adjacent_factor_correlation_test(&raa.view());
    assert!(
        (g.statistic_t - 0.0696).abs() < 5e-5,
        "T = {}",
        g.statistic_t
    );
    assert!((g.null_variance - 1.0 / 28.0).abs() < 1e-12);
    assert!(
        (g.bound_50_pct - 0.1275).abs() < 5e-5,
        "bound = {}",
        g.bound_50_pct
    );

    let h = calendar_year_effect_test(&raa.view());
    assert!(
        (h.statistic_z - 14.0).abs() < 1e-12,
        "Z = {}",
        h.statistic_z
    );
    assert!((h.expected_z - 12.875).abs() < 1e-12);
    assert!(
        (h.variance_z - 3.9785).abs() < 5e-5,
        "Var(Z) = {}",
        h.variance_z
    );
}
