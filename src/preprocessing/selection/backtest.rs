//! Triangle holdout and selector backtesting kernels.
//!
//! Holdouts are defined on **calendar periods**: cell `(i, j)` belongs to
//! calendar period `i + j`, and the latest observed period is
//! `max_i(i + observed_counts[i] - 1)`. Holding out `k` periods masks every
//! observed cell in the last `k` periods from the training triangle (including
//! first-development cells), so no information from the evaluation window
//! leaks into factor selection or into the starting value of a prediction.
//! Rows are read through their observed counts, so ragged and rectangular
//! triangles are handled correctly.

use crate::preprocessing::ragged::{
    ex_hi_lo_observed_counts, median_observed_counts, simple_average_observed_counts,
    volume_weighted_last_n_observed_counts,
};
use crate::preprocessing::selection::CandidateSelector;
use crate::types::{Triangle, TriangleView};
use crate::validate::MonotonicityPolicy;

/// One held-out triangle cell and its actual value.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct HoldoutCell {
    /// Origin row index.
    pub origin: usize,
    /// Development column index.
    pub dev: usize,
    /// Actual cumulative value held out from the training triangle.
    pub actual: f64,
}

/// Training triangle plus the held-out cells removed from it.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct HoldoutSet {
    /// Triangle after replacing held-out cells with `NaN`. Its observed counts
    /// are the per-row prefixes that remain available for training.
    pub training: Triangle,
    /// Cells held out for scoring (every masked cell that has an earlier
    /// training cell in its row; first-development cells are masked but not
    /// scored because they cannot be predicted from development factors).
    pub held_out: Vec<HoldoutCell>,
}

/// Backtest metrics for one selector on one holdout scheme.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct BacktestScore {
    /// Selector being evaluated.
    pub selector: CandidateSelector,
    /// Number of held-out cells scored (cells with a finite prediction).
    pub n_held_out: usize,
    /// Mean absolute percentage error.
    pub mape: f64,
    /// Root mean squared error.
    pub rmse: f64,
    /// Mean signed error.
    pub mean_error: f64,
    /// Predicted cumulative values for held-out cells in holdout order
    /// (`NaN` where a cell cannot be predicted from the training data).
    pub predictions: Vec<f64>,
}

/// Selector factors from a row-major buffer and per-row observed counts.
///
/// Uses the same counts-aware averaging kernels as
/// [`Triangle::ldfs`](crate::types::Triangle::ldfs): `LastN` windows keep the
/// `n` most recent origins with the link observed *before* undefined ratios
/// are dropped. Links without data are `NaN`. A `LastN(0)` window is invalid
/// and yields all-`NaN` factors (the backtest builder rejects it up front).
pub(crate) fn selector_ldfs_observed_counts(
    data: &[f64],
    n_origins: usize,
    n_devs: usize,
    counts: &[usize],
    selector: &CandidateSelector,
) -> Vec<f64> {
    if let CandidateSelector::Manual(ldfs) = selector {
        return ldfs.clone();
    }
    let mut out = vec![f64::NAN; n_devs.saturating_sub(1)];
    if out.is_empty() {
        return out;
    }
    match selector {
        CandidateSelector::VolumeWeighted => {
            volume_weighted_last_n_observed_counts(data, n_origins, n_devs, counts, 0, &mut out);
        }
        CandidateSelector::SimpleAverage => {
            simple_average_observed_counts(data, n_origins, n_devs, counts, None, &mut out);
        }
        CandidateSelector::Median => {
            median_observed_counts(data, n_origins, n_devs, counts, &mut out);
        }
        CandidateSelector::ExHiLo => {
            ex_hi_lo_observed_counts(data, n_origins, n_devs, counts, &mut out);
        }
        CandidateSelector::VolumeWeightedLastN(last_n) => {
            if *last_n > 0 {
                volume_weighted_last_n_observed_counts(
                    data, n_origins, n_devs, counts, *last_n, &mut out,
                );
            }
        }
        CandidateSelector::SimpleAverageLastN(last_n) => {
            if *last_n > 0 {
                simple_average_observed_counts(
                    data,
                    n_origins,
                    n_devs,
                    counts,
                    Some(*last_n),
                    &mut out,
                );
            }
        }
        CandidateSelector::Manual(_) => {}
    }
    out
}

/// Well-formed copy of a view's buffer (`NaN`-padded or truncated to
/// `n_origins * n_devs`), plus its dimensions. An overflowing shape yields an
/// empty `0 × 0` buffer.
fn well_formed_parts(t: &TriangleView<'_>) -> (usize, usize, Vec<f64>) {
    let Some(len) = t.n_origins.checked_mul(t.n_devs) else {
        return (0, 0, Vec::new());
    };
    let mut data = vec![f64::NAN; len];
    let copy = len.min(t.data.len());
    data[..copy].copy_from_slice(&t.data[..copy]);
    (t.n_origins, t.n_devs, data)
}

/// Observed prefix length per row of a view: the run of finite cells from
/// development 0, capped at the staircase width `n - i` for square views (the
/// view-based convention that cells below the anti-diagonal are unobserved).
fn inferred_counts(n_origins: usize, n_devs: usize, data: &[f64]) -> Vec<usize> {
    (0..n_origins)
        .map(|i| {
            let row = data.get(i * n_devs..(i + 1) * n_devs).unwrap_or(&[]);
            let finite = row.iter().take_while(|v| v.is_finite()).count();
            if n_origins == n_devs {
                finite.min(n_origins - i)
            } else {
                finite
            }
        })
        .collect()
}

/// Which held-out cells to mask and score.
#[derive(Clone, Copy, PartialEq, Eq)]
enum HoldoutMode {
    /// Mask every observed cell in the held-out calendar periods.
    CalendarStrict,
    /// Legacy latest-diagonal convention: skip first-development cells and the
    /// final cell of fully developed rows (neither can leak into the
    /// prediction of any other held-out cell when only one period is held out).
    LatestDiagonal,
}

fn calendar_holdout(
    n_origins: usize,
    n_devs: usize,
    mut data: Vec<f64>,
    counts: &[usize],
    k: usize,
    mode: HoldoutMode,
    monotonicity: MonotonicityPolicy,
) -> HoldoutSet {
    let latest_period = counts
        .iter()
        .enumerate()
        .filter(|(_, c)| **c > 0)
        .map(|(i, c)| i + c - 1)
        .max();
    let mut held_out = Vec::new();
    let mut training_counts: Vec<usize> = counts.to_vec();

    if let Some(latest) = latest_period
        && k > 0
    {
        // Cells with calendar period >= cutoff are held out.
        let cutoff = (latest + 1).saturating_sub(k);
        for (origin, &count) in counts.iter().enumerate() {
            let count = count.min(n_devs);
            for dev in 0..count {
                if origin + dev < cutoff {
                    continue;
                }
                let idx = origin * n_devs + dev;
                let actual = data.get(idx).copied().unwrap_or(f64::NAN);
                if mode == HoldoutMode::LatestDiagonal && (dev == 0 || dev + 1 == n_devs) {
                    continue;
                }
                if let Some(slot) = data.get_mut(idx) {
                    *slot = f64::NAN;
                }
                if dev > 0 && actual.is_finite() {
                    held_out.push(HoldoutCell {
                        origin,
                        dev,
                        actual,
                    });
                }
            }
        }
        for (origin, slot) in training_counts.iter_mut().enumerate() {
            let row = data
                .get(origin * n_devs..(origin + 1) * n_devs)
                .unwrap_or(&[]);
            *slot = row
                .iter()
                .take((*slot).min(n_devs))
                .take_while(|v| v.is_finite())
                .count();
        }
    }

    HoldoutSet {
        training: Triangle::from_parts(n_origins, n_devs, data, training_counts, monotonicity),
        held_out,
    }
}

/// Hold out the latest observed cumulative value in each origin row except
/// first-development cells and fully developed rows.
///
/// For square views, cells below the anti-diagonal are treated as unobserved;
/// for rectangular views, each row's observed prefix is its run of finite
/// cells. Prefer [`holdout_last_k_calendar_periods`] for a [`Triangle`].
pub fn holdout_latest_diagonal(t: &TriangleView<'_>) -> HoldoutSet {
    let (n_origins, n_devs, data) = well_formed_parts(t);
    let counts = inferred_counts(n_origins, n_devs, &data);
    calendar_holdout(
        n_origins,
        n_devs,
        data,
        &counts,
        1,
        HoldoutMode::LatestDiagonal,
        MonotonicityPolicy::default(),
    )
}

/// Hold out the last `k` observed calendar periods of a view.
///
/// Every observed cell in those periods is masked from the training triangle;
/// cells after the first development age are also listed for scoring. Square
/// views use staircase geometry; rectangular views use each row's finite
/// prefix. Prefer [`holdout_last_k_calendar_periods`] for a [`Triangle`].
pub fn holdout_last_k_diagonals(t: &TriangleView<'_>, k: usize) -> HoldoutSet {
    let (n_origins, n_devs, data) = well_formed_parts(t);
    let counts = inferred_counts(n_origins, n_devs, &data);
    calendar_holdout(
        n_origins,
        n_devs,
        data,
        &counts,
        k,
        HoldoutMode::CalendarStrict,
        MonotonicityPolicy::default(),
    )
}

/// Hold out the last `k` observed calendar periods of a (possibly ragged)
/// triangle, using its observed counts and keeping its monotonicity policy.
pub fn holdout_last_k_calendar_periods(t: &Triangle, k: usize) -> HoldoutSet {
    calendar_holdout(
        t.n_origins(),
        t.n_devs(),
        t.data().to_vec(),
        t.observed_counts(),
        k,
        HoldoutMode::CalendarStrict,
        t.monotonicity(),
    )
}

fn predict_holdout_cells(training: &Triangle, ldfs: &[f64], held_out: &[HoldoutCell]) -> Vec<f64> {
    let counts = training.observed_counts();
    held_out
        .iter()
        .map(|cell| {
            // A mutated target may be outside the view or already in training.
            let available = counts.get(cell.origin).copied().unwrap_or(0);
            if cell.dev >= training.n_devs() || cell.dev < available {
                return f64::NAN;
            }
            let Some(latest_dev) = (0..available)
                .rev()
                .find(|&dev| training.get(cell.origin, dev).is_finite())
            else {
                return f64::NAN;
            };
            let mut predicted = training.get(cell.origin, latest_dev);
            for link in latest_dev..cell.dev {
                match ldfs.get(link) {
                    Some(f) if f.is_finite() => predicted *= f,
                    _ => return f64::NAN,
                }
            }
            predicted
        })
        .collect()
}

/// Fit a selector on the training triangle and score predictions on the held-out cells.
///
/// Held-out cells lie inside the observed development range, so `tail` never
/// enters a prediction; it is accepted for API symmetry with the scoring
/// helpers. Cells that cannot be predicted (no earlier training cell in the
/// row, or an undefined factor on the path) get a `NaN` prediction and are
/// excluded from the metrics and from `n_held_out`.
pub fn fit_predict_score(
    holdout: &HoldoutSet,
    selector: CandidateSelector,
    _tail: f64,
) -> BacktestScore {
    let training = &holdout.training;
    let ldfs = selector_ldfs_observed_counts(
        training.data(),
        training.n_origins(),
        training.n_devs(),
        training.observed_counts(),
        &selector,
    );
    let predictions = predict_holdout_cells(training, &ldfs, &holdout.held_out);

    let mut abs_pct_sum = 0.0;
    let mut scale = 0.0;
    let mut sq_sum = 0.0;
    let mut err_sum = 0.0;
    let mut count = 0usize;
    let mut mape_count = 0usize;

    for (prediction, cell) in predictions.iter().zip(holdout.held_out.iter()) {
        if !prediction.is_finite() || !cell.actual.is_finite() {
            continue;
        }
        let error = prediction - cell.actual;
        if cell.actual != 0.0 {
            abs_pct_sum += (error / cell.actual).abs();
            mape_count += 1;
        }
        // Keep both sums in units of the largest absolute error seen so far.
        // Squaring a currency amount directly can overflow or underflow even
        // when both the mean error and RMSE are representable.
        if error.abs() > scale {
            let ratio = scale / error.abs();
            sq_sum *= ratio * ratio;
            err_sum *= ratio;
            scale = error.abs();
        }
        if scale > 0.0 {
            let normalized = error / scale;
            sq_sum += normalized * normalized;
            err_sum += normalized;
        }
        count += 1;
    }

    BacktestScore {
        selector,
        n_held_out: count,
        mape: if mape_count > 0 {
            abs_pct_sum / mape_count as f64
        } else {
            f64::NAN
        },
        rmse: if count > 0 {
            scale * (sq_sum / count as f64).sqrt()
        } else {
            f64::NAN
        },
        mean_error: if count > 0 {
            scale * (err_sum / count as f64)
        } else {
            f64::NAN
        },
        predictions,
    }
}

/// Backtest a selector family against a latest-diagonal holdout.
pub fn backtest_selector_family(
    t: &TriangleView<'_>,
    selectors: &[CandidateSelector],
    tail: f64,
) -> Vec<BacktestScore> {
    let holdout = holdout_latest_diagonal(t);
    selectors
        .iter()
        .cloned()
        .map(|selector| fit_predict_score(&holdout, selector, tail))
        .collect()
}
