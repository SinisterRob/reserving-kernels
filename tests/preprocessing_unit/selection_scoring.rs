#[allow(unused_imports)]
use reserving_kernels::prelude::*;
use reserving_kernels::preprocessing::selection::CandidateSelector;
use reserving_kernels::preprocessing::selection::scoring::*;
use reserving_kernels::types::Triangle;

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
fn score_selector_returns_component_scores() {
    let tri = triangle_4x4();
    let score = score_selector(&tri.view(), CandidateSelector::VolumeWeighted, 1.0);

    assert_eq!(score.selected_factors.len(), 3);
    assert!(score.stability_score.is_finite());
    assert!(score.backtest_score.is_finite());
    assert!(score.smoothness_score.is_finite());
    assert!(score.outlier_penalty.is_finite());
    assert!(score.total_score.is_finite());
}

#[test]
fn score_selector_family_scores_each_candidate() {
    let tri = triangle_4x4();
    let scores = score_selector_family(
        &tri.view(),
        &[
            CandidateSelector::VolumeWeighted,
            CandidateSelector::SimpleAverage,
            CandidateSelector::ExHiLo,
        ],
        1.0,
    );

    assert_eq!(scores.len(), 3);
    assert!(scores.iter().all(|score| score.total_score.is_finite()));
}
