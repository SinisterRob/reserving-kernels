#[allow(unused_imports)]
use reserving_kernels::prelude::*;
use reserving_kernels::preprocessing::selection::CandidateSelector;
use reserving_kernels::preprocessing::selection::backtest::*;

fn triangle_4x4() -> Triangle {
    #[rustfmt::skip]
    let data = vec![
        1000.0, 1500.0, 1700.0, 1800.0,
        1200.0, 1800.0, 2000.0, f64::NAN,
        1500.0, 2100.0, f64::NAN, f64::NAN,
        1800.0, f64::NAN, f64::NAN, f64::NAN,
    ];
    Triangle::try_new(4, 4, data).unwrap()
}

#[test]
fn latest_diagonal_holdout_removes_recent_cells() {
    let tri = triangle_4x4();
    let holdout = holdout_latest_diagonal(&tri.view());

    assert_eq!(holdout.held_out.len(), 2);
    assert!(holdout.training.data()[4 + 2].is_nan());
    assert!(holdout.training.data()[2 * 4 + 1].is_nan());
    assert!(holdout.training.data()[3 * 4].is_finite());
}

#[test]
fn invalid_targets_are_unscorable_and_cannot_reuse_training_cells() {
    let mut holdout = holdout_latest_diagonal(&triangle_4x4().view());
    holdout.held_out[0].dev = usize::MAX;
    holdout.held_out[1].dev = 0;
    let score = fit_predict_score(&holdout, CandidateSelector::VolumeWeighted, 1.0);
    assert_eq!(score.n_held_out, 0);
    assert!(score.predictions.iter().all(|v| v.is_nan()));
}

#[test]
fn backtest_errors_are_scale_equivariant_at_extreme_magnitudes() {
    for scale in [1e-200, 1e200, 1e308] {
        let mut holdout = holdout_latest_diagonal(&triangle_4x4().view());
        for cell in &mut holdout.held_out {
            cell.actual = scale;
        }
        let score = fit_predict_score(&holdout, CandidateSelector::Manual(vec![0.0; 3]), 1.0);
        assert_eq!(score.n_held_out, 2);
        assert_eq!(score.rmse, scale);
        assert_eq!(score.mean_error, -scale);
        assert_eq!(score.mape, 1.0);
    }
}

#[test]
fn fit_predict_score_returns_numeric_metrics() {
    let tri = triangle_4x4();
    let holdout = holdout_latest_diagonal(&tri.view());
    let score = fit_predict_score(&holdout, CandidateSelector::VolumeWeighted, 1.0);

    assert_eq!(score.n_held_out, 2);
    assert_eq!(score.predictions.len(), 2);
    assert!(score.mape.is_finite());
    assert!(score.rmse.is_finite());
}

fn ragged_6x4() -> Triangle {
    Triangle::from_rows(&[
        &[100.0, 150.0, 170.0, 180.0][..],
        &[110.0, 160.0, 185.0, 190.0][..],
        &[120.0, 170.0, 200.0, 215.0][..],
        &[130.0, 180.0, 220.0][..],
        &[140.0, 210.0][..],
        &[150.0][..],
    ])
    .unwrap()
}

/// No training cell may sit in a held-out calendar period (`i + j >= cutoff`).
fn assert_no_leakage(holdout: &HoldoutSet, cutoff: usize) {
    let t = &holdout.training;
    for i in 0..t.n_origins() {
        for j in 0..t.n_devs() {
            if i + j >= cutoff {
                assert!(
                    t.get(i, j).is_nan(),
                    "training cell ({i},{j}) lies in a held-out calendar period"
                );
            }
        }
        assert!(t.observed_counts()[i] <= cutoff.saturating_sub(i));
    }
}

#[test]
fn ragged_calendar_holdout_masks_latest_period_not_interior_cells() {
    let tri = ragged_6x4();
    let holdout = holdout_last_k_calendar_periods(&tri, 1);
    // Latest calendar period is 5: cells (2,3), (3,2), (4,1), (5,0).
    let held: Vec<(usize, usize)> = holdout.held_out.iter().map(|c| (c.origin, c.dev)).collect();
    assert_eq!(held, vec![(2, 3), (3, 2), (4, 1)]);
    assert_no_leakage(&holdout, 5);
    // Interior and fully developed older cells stay in training.
    assert_eq!(holdout.training.get(0, 3), 180.0);
    assert_eq!(holdout.training.get(1, 3), 190.0);
    assert_eq!(holdout.training.get(2, 2), 200.0);
    assert!(holdout.training.get(5, 0).is_nan());
    assert_eq!(holdout.training.observed_counts(), &[4, 4, 3, 2, 1, 0]);
}

#[test]
fn multi_period_holdout_masks_first_development_cells_in_window() {
    #[rustfmt::skip]
    let tri = Triangle::try_new(5, 5, vec![
        100.0, 150.0, 170.0, 180.0, 185.0,
        110.0, 168.0, 190.0, 200.0, f64::NAN,
        120.0, 175.0, 200.0, f64::NAN, f64::NAN,
        130.0, 190.0, f64::NAN, f64::NAN, f64::NAN,
        140.0, f64::NAN, f64::NAN, f64::NAN, f64::NAN,
    ]).unwrap();
    let holdout = holdout_last_k_calendar_periods(&tri, 2);
    // Periods 3 and 4 are held out, so (3,0)=130 must not be used for training.
    assert_no_leakage(&holdout, 3);
    assert!(holdout.training.get(3, 0).is_nan());
    let score = fit_predict_score(&holdout, CandidateSelector::VolumeWeighted, 1.0);
    let idx = holdout
        .held_out
        .iter()
        .position(|c| c.origin == 3 && c.dev == 1)
        .expect("(3,1) is held out");
    assert!(
        score.predictions[idx].is_nan(),
        "(3,1) has no training cell before the cutoff and must not be predicted"
    );
    // View-based API applies the same calendar masking on square views.
    assert_no_leakage(&holdout_last_k_diagonals(&tri.view(), 2), 3);
}

#[test]
fn backtest_builder_runs_on_ragged_triangles_and_rejects_empty_windows() {
    let tri = ragged_6x4();
    let report = tri
        .backtest()
        .holdout_diagonals(2)
        .run()
        .expect("ragged backtest");
    assert_eq!(report.holdout_diagonals, 2);
    assert!(report.scores.iter().any(|s| s.n_held_out > 0));
    assert_eq!(report.composite_scores.len(), report.scores.len());
    for bad in [
        CandidateSelector::VolumeWeightedLastN(0),
        CandidateSelector::SimpleAverageLastN(0),
    ] {
        assert!(tri.backtest().candidates(vec![bad]).run().is_err());
    }
}

#[test]
fn malformed_view_holdout_does_not_panic() {
    let view = TriangleView {
        n_origins: 3,
        n_devs: 3,
        data: &[100.0, 150.0],
    };
    let holdout = holdout_last_k_diagonals(&view, 2);
    let _ = fit_predict_score(&holdout, CandidateSelector::Median, 1.0);
    let _ = holdout_latest_diagonal(&view);
}

#[test]
fn family_backtest_scores_each_selector() {
    let tri = triangle_4x4();
    let scores = backtest_selector_family(
        &tri.view(),
        &[
            CandidateSelector::VolumeWeighted,
            CandidateSelector::SimpleAverage,
        ],
        1.0,
    );

    assert_eq!(scores.len(), 2);
    assert!(scores.iter().all(|score| score.n_held_out == 2));
}
