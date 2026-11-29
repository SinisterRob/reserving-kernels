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
fn fit_predict_score_returns_numeric_metrics() {
    let tri = triangle_4x4();
    let holdout = holdout_latest_diagonal(&tri.view());
    let score = fit_predict_score(&holdout, CandidateSelector::VolumeWeighted, 1.0);

    assert_eq!(score.n_held_out, 2);
    assert_eq!(score.predictions.len(), 2);
    assert!(score.mape.is_finite());
    assert!(score.rmse.is_finite());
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
