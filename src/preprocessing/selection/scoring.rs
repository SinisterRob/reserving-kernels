//! Numeric scoring helpers for deterministic factor selectors.

use crate::deterministic::ldf;
use crate::deterministic::ldf::LdfSelectionMethod;
use crate::diagnostics::link_ratio_diagnostics::{
    LinkRatioDiagnostics, diagnose_all, diagnose_all_selected,
};
use crate::preprocessing::selection::CandidateSelector;
use crate::preprocessing::selection::backtest::{
    BacktestScore, HoldoutSet, selector_ldfs_observed_counts,
};
use crate::types::{Triangle, TriangleView};

/// Scored selector candidate with its factor vector.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct SelectorScore {
    /// Candidate selector being scored.
    pub selector: CandidateSelector,
    /// Weighted total score.
    pub total_score: f64,
    /// Stability contribution from link-ratio CV.
    pub stability_score: f64,
    /// Holdout prediction accuracy contribution.
    pub backtest_score: f64,
    /// Smoothness contribution from adjacent-factor continuity.
    pub smoothness_score: f64,
    /// Outlier-sensitivity penalty from leave-one-out deltas.
    pub outlier_penalty: f64,
    /// Selected factor vector.
    pub selected_factors: Vec<f64>,
}

fn selector_ldfs(t: &TriangleView<'_>, selector: &CandidateSelector) -> Vec<f64> {
    match selector {
        CandidateSelector::VolumeWeighted => ldf::volume_weighted(t),
        CandidateSelector::SimpleAverage => ldf::simple_average(t),
        CandidateSelector::Median => ldf::median(t),
        CandidateSelector::ExHiLo => ldf::ex_hi_lo(t),
        CandidateSelector::VolumeWeightedLastN(n) => ldf::volume_weighted_last_n(t, *n),
        CandidateSelector::SimpleAverageLastN(n) => ldf::simple_average_last_n(t, *n),
        CandidateSelector::Manual(values) => values.clone(),
    }
}

fn stability_score(diagnostics: &[LinkRatioDiagnostics]) -> f64 {
    let mut sum = 0.0;
    let mut count = 0usize;
    for diag in diagnostics {
        if diag.coeff_var.is_finite() {
            sum += diag.coeff_var.abs();
            count += 1;
        }
    }
    if count == 0 {
        return 0.0;
    }
    let avg_cv = sum / count as f64;
    1.0 / (1.0 + avg_cv)
}

fn smoothness_score(ldfs: &[f64]) -> f64 {
    if ldfs.len() <= 1 {
        return 1.0;
    }
    let mut sum = 0.0;
    let mut count = 0usize;
    for pair in ldfs.windows(2) {
        if pair[0].is_finite() && pair[1].is_finite() {
            sum += (pair[1] - pair[0]).abs();
            count += 1;
        }
    }
    if count == 0 {
        return 0.0;
    }
    1.0 / (1.0 + sum / count as f64)
}

fn outlier_penalty(diagnostics: &[LinkRatioDiagnostics]) -> f64 {
    let mut sum = 0.0;
    let mut count = 0usize;
    for diag in diagnostics {
        if diag.selected_factor.is_finite() {
            for loo in &diag.leave_one_out_factors {
                if loo.is_finite() {
                    sum += (diag.selected_factor - loo).abs();
                    count += 1;
                }
            }
        }
    }
    if count == 0 {
        return 0.0;
    }
    sum / count as f64
}

fn backtest_component(score: &BacktestScore) -> f64 {
    if !score.mape.is_finite() {
        return 0.0;
    }
    1.0 / (1.0 + score.mape)
}

fn selector_diagnostics(
    t: &TriangleView<'_>,
    selector: &CandidateSelector,
) -> Vec<LinkRatioDiagnostics> {
    let method = match selector {
        CandidateSelector::VolumeWeighted => LdfSelectionMethod::VolumeWeighted,
        CandidateSelector::SimpleAverage => LdfSelectionMethod::SimpleAverage,
        CandidateSelector::Median => LdfSelectionMethod::Median,
        CandidateSelector::ExHiLo => LdfSelectionMethod::ExHiLo,
        CandidateSelector::VolumeWeightedLastN(last_n) => {
            LdfSelectionMethod::LastNVolumeWeighted { last_n: *last_n }
        }
        CandidateSelector::SimpleAverageLastN(last_n) => {
            LdfSelectionMethod::LastNSimpleAverage { last_n: *last_n }
        }
        // Manual factors are diagnosed against the explicit selections; a
        // length mismatch leaves no diagnostics (neutral stability score).
        CandidateSelector::Manual(values) => {
            return diagnose_all_selected(t, values).unwrap_or_default();
        }
    };
    diagnose_all(t, method).unwrap_or_default()
}

/// Score one selector using stability, holdout accuracy, smoothness, and leave-one-out sensitivity.
pub fn score_selector(
    t: &TriangleView<'_>,
    selector: CandidateSelector,
    tail: f64,
) -> SelectorScore {
    let holdout = crate::preprocessing::selection::backtest::holdout_latest_diagonal(t);
    score_selector_with_holdout(t, selector, tail, &holdout)
}

fn score_selector_with_holdout(
    t: &TriangleView<'_>,
    selector: CandidateSelector,
    tail: f64,
    holdout: &HoldoutSet,
) -> SelectorScore {
    let ldfs = selector_ldfs(t, &selector);
    let diagnostics = selector_diagnostics(t, &selector);
    combine_scores(selector, ldfs, &diagnostics, tail, holdout)
}

fn combine_scores(
    selector: CandidateSelector,
    ldfs: Vec<f64>,
    diagnostics: &[LinkRatioDiagnostics],
    tail: f64,
    holdout: &HoldoutSet,
) -> SelectorScore {
    let backtest = crate::preprocessing::selection::backtest::fit_predict_score(
        holdout,
        selector.clone(),
        tail,
    );

    let stability = stability_score(diagnostics);
    let backtest_score = backtest_component(&backtest);
    let smoothness = smoothness_score(&ldfs);
    // Manual factors are fixed by the actuary and have zero leave-one-out sensitivity.
    let outlier_penalty = if matches!(selector, CandidateSelector::Manual(_)) {
        0.0
    } else {
        outlier_penalty(diagnostics)
    };
    let total_score = stability + backtest_score + smoothness - outlier_penalty;

    SelectorScore {
        selector,
        total_score,
        stability_score: stability,
        backtest_score,
        smoothness_score: smoothness,
        outlier_penalty,
        selected_factors: ldfs,
    }
}

/// Score a family of selector candidates (reusing a single holdout split).
pub fn score_selector_family(
    t: &TriangleView<'_>,
    selectors: &[CandidateSelector],
    tail: f64,
) -> Vec<SelectorScore> {
    let holdout = crate::preprocessing::selection::backtest::holdout_latest_diagonal(t);
    selectors
        .iter()
        .cloned()
        .map(|selector| score_selector_with_holdout(t, selector, tail, &holdout))
        .collect()
}

/// Score a selector family on a (possibly ragged) triangle against a caller-supplied holdout.
///
/// Selected factors use the triangle's observed counts (the same kernels as
/// [`Triangle::ldfs`]). Link-ratio stability and leave-one-out diagnostics are
/// defined on square staircase geometry only, so for ragged or rectangular
/// triangles they are omitted (neutral stability `0`, outlier penalty `0`) and
/// the composite rests on holdout accuracy and smoothness.
pub fn score_selector_family_with_holdout(
    t: &Triangle,
    selectors: &[CandidateSelector],
    tail: f64,
    holdout: &HoldoutSet,
) -> Vec<SelectorScore> {
    let view = t.view();
    let ragged = t.is_ragged();
    selectors
        .iter()
        .cloned()
        .map(|selector| {
            let ldfs = selector_ldfs_observed_counts(
                t.data(),
                t.n_origins(),
                t.n_devs(),
                t.observed_counts(),
                &selector,
            );
            let diagnostics = if ragged {
                Vec::new()
            } else {
                selector_diagnostics(&view, &selector)
            };
            combine_scores(selector, ldfs, &diagnostics, tail, holdout)
        })
        .collect()
}
