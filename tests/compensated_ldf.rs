//! Regression checks for compensated right-triangle development factors.
use reserving_kernels::deterministic::ldf::{
    volume_weighted_ldfs, volume_weighted_link_diagnostic,
};

#[test]
fn two_ulp_regression_matches_exact_binary_input_ratio() {
    let x = f64::NAN;
    let input = [
        9.62263e-7,
        5.58703e-7,
        3.1448499999999997e-7,
        1.22931e-7,
        7.72631e-7,
        2.74403e-7,
        2.0611e-8,
        x,
        1.41732e-7,
        9.8413e-8,
        x,
        x,
        3.8057e-8,
        x,
        x,
        x,
    ];
    let mut out = [0.; 3];
    volume_weighted_ldfs(&input, 4, 4, &mut out);
    assert_eq!(out[0], 0.496_379_672_881_010_9);
    assert_eq!(
        out[0],
        volume_weighted_link_diagnostic(&input, 4, 4, 0)
            .unwrap()
            .selected_ldf
    );
}

#[test]
fn scratch_boundaries_match_individual_links() {
    for n in [64, 65, 66, 129, 130, 201] {
        let rows = 73;
        let input: Vec<_> = (0..rows * n)
            .map(|i| {
                if i / n + i % n < n {
                    1. + (i % 37) as f64 / 9.
                } else {
                    f64::NAN
                }
            })
            .collect();
        let mut out = vec![0.; n - 1];
        volume_weighted_ldfs(&input, rows, n, &mut out);
        for (j, &v) in out.iter().enumerate() {
            assert_eq!(
                v,
                volume_weighted_link_diagnostic(&input, rows, n, j)
                    .unwrap()
                    .selected_ldf
            );
        }
    }
}

#[test]
fn volume_selectors_keep_two_small_origins_next_to_a_large_one() {
    use reserving_kernels::deterministic::ldf;
    use reserving_kernels::prelude::*;

    let a = 2.0_f64.powi(53);
    // Exact first factor (a + 4) / (a + 2) rounds to the successor of 1.
    let expected = 1. + f64::EPSILON;
    for rows in [
        vec![
            &[a, a + 2., a + 2., a + 2.][..],
            &[1., 1., 1.],
            &[1., 1.],
            &[1.],
        ],
        vec![&[a, a + 2.][..], &[2.], &[1., 1.], &[1., 1.]],
    ] {
        let t = Triangle::from_rows(&rows).unwrap();
        let view = t.view();
        let method = LdfSelectionMethod::VolumeWeighted;
        let mut result = vec![0.; t.n_devs() - 1];
        ldf::try_volume_weighted_ldfs_observed_counts(
            t.data(),
            t.n_origins(),
            t.n_devs(),
            t.observed_counts(),
            &mut result,
        )
        .unwrap();
        assert_eq!(result[0], expected);
        let d = ldf::volume_weighted_link_diagnostic_observed_counts(
            t.data(),
            t.n_origins(),
            t.n_devs(),
            t.observed_counts(),
            0,
        )
        .unwrap();
        assert_eq!(
            (d.denominator, d.numerator, d.included_rows),
            (a + 2., a + 4., 3)
        );
        assert_eq!(d.selected_ldf, expected);
        assert_eq!(ldf::volume_weighted(&view), result);
        assert_eq!(
            ldf::weighted_volume_ldfs(&view, &vec![1.; t.data().len()]).unwrap(),
            result
        );
        assert_eq!(ldf::volume_weighted_last_n(&view, 3), result);
        for selector in [
            method,
            LdfSelectionMethod::LastNVolumeWeighted { last_n: 3 },
        ] {
            assert_eq!(t.ldfs(selector).unwrap().ldfs, result);
            let diagnostics = t.diagnostics().link_ratios(selector).unwrap();
            assert_eq!(diagnostics[0].selected_factor, expected);
            assert_eq!(diagnostics[0].volume_weighted, expected);
        }
        if t.n_origins() == t.n_devs() {
            let mut raw = [0.; 3];
            volume_weighted_ldfs(t.data(), 4, 4, &mut raw);
            assert_eq!(raw.as_slice(), result);
            assert_eq!(
                ldf::DevelopmentFactorEngine::volume_weighted(&view, 1.)
                    .unwrap()
                    .ldfs,
                result
            );
        }
    }
}

#[test]
fn impossible_width_is_a_shape_error_and_padding_is_ignored() {
    use reserving_kernels::deterministic::ldf::*;
    use reserving_kernels::prelude::ReservingError;
    let cells = [1., 2., 3., f64::INFINITY];
    let mut out = [0.];
    try_volume_weighted_ldfs_observed_counts(&cells, 2, 2, &[2, 1], &mut out).unwrap();
    assert_eq!(out, [2.]);
    assert_eq!(
        try_volume_weighted_ldfs_observed_counts(&cells, 2, 2, &[2, 3], &mut out),
        Err(ReservingError::ShapeMismatch)
    );
    assert_eq!(
        volume_weighted_ldf_observed_counts(&cells, 2, 2, &[3, 1], 0),
        Err(ReservingError::ShapeMismatch)
    );
    volume_weighted_ldfs_observed_counts(&cells, 2, 2, &[3, 1], &mut out);
    assert!(out[0].is_nan());
}

#[test]
fn mack_uses_the_same_factors_with_and_without_an_explicit_schedule() {
    use reserving_kernels::prelude::*;
    use reserving_kernels::stochastic::mack::{
        MackOptions, analyze_observed_counts, analyze_with_options,
    };

    let a = 2.0_f64.powi(53);
    let tri = Triangle::from_rows(&[
        &[a, a + 2., a + 2., a + 2.][..],
        &[1., 1., 1.],
        &[1., 1.],
        &[1.],
    ])
    .unwrap();
    let expected = tri.ldfs(LdfSelectionMethod::VolumeWeighted).unwrap().ldfs;
    let count_fit = analyze_observed_counts(&tri.view(), tri.observed_counts(), 1.).unwrap();
    let masked = analyze_with_options(
        &tri.view(),
        &MackOptions::default().with_weights(vec![1.; 16]),
    )
    .unwrap();
    assert_eq!(count_fit.ldf, expected);
    assert_eq!(tri.mack().unwrap().ldf, expected);
    assert_eq!(masked.ldf, expected);
}
